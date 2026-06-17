"""Benchmark the MUSE adaptive-module forward latency on the local hardware.

Times one online inference (rolling-buffer forward, batch=1) for each
(dataset x backbone) combination, on GPU and/or CPU. This is the "adaptive
module inference time" the paper's Runtime subsection reports.

Latency is independent of the *values* fed in (fixed shapes -> fixed FLOPs, no
data-dependent control flow), so we feed correctly-shaped random tensors. The
real trained weights are loaded where available so the architecture is exactly
the deployed one (including the frozen RoNIN ResNet18 IMU encoder, which is
part of every forward pass).

  UWB  adapters (T=100, d_model=128, n_blocks=4): all 3 backbones are trained.
  GNSS adapter  (T=20,  d_model=256, n_blocks=2): only Mamba is trained; the
       Transformer/GRU rows instantiate the *same* config with the backbone
       swapped and random weights -- valid for latency (weight-independent),
       clearly flagged as untrained.

Usage:
    python bench_adapter.py --device both        # cuda + cpu (default)
    python bench_adapter.py --device cuda
    python bench_adapter.py --device cpu
"""
import argparse
import copy
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "models"))
WEIGHTS = os.path.join(HERE, "weights")
OUT = os.path.join(HERE, "out")

from theta_muse_model import ThetaMUSEModel              # noqa: E402
from theta_muse_model_gnss import ThetaMUSEModelGNSS     # noqa: E402
from bench_common import time_torch, fmt_row             # noqa: E402

# (dataset, backbone, checkpoint, trained?) -- the GNSS non-mamba rows reuse the
# v6_c checkpoint only to inherit its config (T/d_model/dims); weights are not
# loaded for those (no trained GNSS GRU/Transformer exists).
SPECS = [
    ("uwb",  "mamba",       "uwb_mamba_v43.pt",   True),
    ("uwb",  "transformer", "uwb_transformer.pt", True),
    ("uwb",  "gru",         "uwb_gru_v3.pt",      True),
    ("gnss", "mamba",       "gnss_mamba_v6_c.pt", True),
    ("gnss", "transformer", "gnss_mamba_v6_c.pt", False),
    ("gnss", "gru",         "gnss_mamba_v6_c.pt", False),
]


def build_model(dataset, backbone, ckpt_file, trained, device):
    ckpt = torch.load(os.path.join(WEIGHTS, ckpt_file),
                      map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    if not trained:
        cfg = copy.copy(cfg)
        cfg.backbone_type = backbone
        cfg.use_mamba = (backbone == "mamba")
    klass = ThetaMUSEModel if dataset == "uwb" else ThetaMUSEModelGNSS
    model = klass(cfg)
    if trained:
        model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), cfg


def make_thunk(model, cfg, dataset, device):
    B, T, L = 1, cfg.T, cfg.L_imu
    x_meas = torch.randn(B, T, cfg.d_uwb, device=device)
    x_imu = torch.randn(B, T, L, 6, device=device)
    x_odom = torch.randn(B, T, cfg.d_odom, device=device)
    if dataset == "uwb":
        return lambda: model(x_meas, x_imu, x_odom)
    last_std = torch.rand(B, 3, device=device) + 0.5  # positive receiver std (m)
    return lambda: model(x_meas, x_imu, x_odom, last_std=last_std)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["both", "cuda", "cpu"], default="both")
    ap.add_argument("--n_warmup", type=int, default=15)
    ap.add_argument("--n_iter", type=int, default=100)
    args = ap.parse_args()

    have_cuda = torch.cuda.is_available()
    devices = []
    if args.device in ("both", "cuda"):
        if have_cuda:
            devices.append("cuda")
        else:
            print("[warn] CUDA not available -- skipping GPU timing")
    if args.device in ("both", "cpu"):
        devices.append("cpu")

    if have_cuda:
        print("GPU:", torch.cuda.get_device_name(0))
    print("torch:", torch.__version__, "| devices:", devices)
    print("=" * 100)

    results = {}
    for dataset, backbone, ckpt_file, trained in SPECS:
        tag = "%s/%s%s" % (dataset, backbone, "" if trained else " (untrained*)")
        results.setdefault(dataset, {}).setdefault(backbone, {"trained": trained})
        for device in devices:
            if backbone == "mamba" and device == "cpu":
                print("%-26s cpu :  n/a  (mamba_ssm requires CUDA)" % tag)
                results[dataset][backbone]["cpu"] = None
                continue
            try:
                model, cfg = build_model(dataset, backbone, ckpt_file, trained, device)
                thunk = make_thunk(model, cfg, dataset, device)
                stats = time_torch(thunk, device, args.n_warmup, args.n_iter)
                results[dataset][backbone][device] = stats
                print("%-26s %-4s: %s" % (tag, device, fmt_row(stats)))
            except Exception as e:  # noqa: BLE001
                results[dataset][backbone][device] = {"error": repr(e)}
                print("%-26s %-4s:  ERROR  %r" % (tag, device, e))
            finally:
                if device == "cuda":
                    torch.cuda.empty_cache()
        print("-" * 100)

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "bench_adapter.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("wrote", os.path.join(OUT, "bench_adapter.json"))
    print("\n* GNSS Transformer/GRU have no trained checkpoint (only Mamba was "
          "trained); they are timed architecture-only (random weights). Latency "
          "is weight-independent, so the numbers are valid for the runtime table.")


if __name__ == "__main__":
    main()
