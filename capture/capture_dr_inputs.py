"""Capture REAL DR-solver inputs from live filter runs on the Delta server.

This runs on Delta only (it needs the full original repo + datasets). It drives
one baseline DR run per dataset (no adapter, theta>0) and monkeypatches the C++
entry point ``dr_ekf_cpp.solve_dr_mmse_tac_factored`` to record exactly what the
filter passes at each accepted update. The recorded tuples are pickled into
jetson_bench/data/, committed, and replayed on the Jetson by bench_dr.py.

We early-stop each run after N captured updates by raising a BaseException-
derived signal (the estimators only ``except Exception``, so it escapes their
solver-failure fallback and unwinds the run loop cleanly).

Usage (on Delta, dreskf env):
    python capture_dr_inputs.py --dataset both --n 130
"""
import argparse
import glob
import os
import pickle
import sys

import numpy as np

REPO = "/u/mjang1/dreskf_util"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_OUT = os.path.abspath(os.path.join(HERE, "..", "data"))

# Order matters: drekf_cpp/build first so estimators import the real module,
# then the estimation + gnss runner packages.
for p in (
    f"{REPO}/scripts/drekf_cpp/build",
    f"{REPO}/scripts/estimation",
    f"{REPO}/scripts",
    f"{REPO}/scripts/gnss_imu/runners",
    f"{REPO}/scripts/gnss_imu/estimators",
    f"{REPO}/scripts/gnss_imu/data",
    f"{REPO}/scripts/gnss_imu/common",
):
    if p not in sys.path:
        sys.path.insert(0, p)


def _load_module(name, path):
    """Load a runner module by explicit file path (avoids `main` name clashes)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class _StopCapture(BaseException):
    """Escapes the estimators' `except Exception` solver-failure handler."""


def install_recorder(n_target):
    import dr_ekf_cpp
    orig = dr_ekf_cpp.solve_dr_mmse_tac_factored
    records = []

    def wrap(*a, **k):
        if len(records) < n_target:
            APA, C, G, Q, Sv, tw, tv = a[0], a[1], a[2], a[3], a[4], a[5], a[6]
            solver = a[7] if len(a) > 7 else k.get("solver", "fw_exact")
            wq = a[8] if len(a) > 8 else k.get("warm_Q_w", None)
            wv = a[9] if len(a) > 9 else k.get("warm_Sigma_v", None)
            fw = {kk: vv for kk, vv in k.items()
                  if kk not in ("solver", "warm_Q_w", "warm_Sigma_v")}

            def cp(x):
                return None if x is None else np.ascontiguousarray(x, np.float64).copy()

            records.append(dict(
                APA=cp(APA), C=cp(np.asarray(C)),
                G_list=[cp(g) for g in G],
                Q=cp(Q), Sigma_v=cp(np.asarray(Sv)),
                theta_w=float(tw), theta_v=float(tv), solver=str(solver),
                warm_Q_w=cp(wq), warm_Sigma_v=cp(wv), fw=fw,
            ))
            if len(records) >= n_target:
                raise _StopCapture()
        return orig(*a, **k)

    dr_ekf_cpp.solve_dr_mmse_tac_factored = wrap
    return records


def capture_uwb(n):
    anchor = glob.glob(f"{REPO}/dataset/**/anchor_const1.npz", recursive=True)[0]
    csv = glob.glob(f"{REPO}/dataset/**/const1/const1-trial6-tdoa2*.csv", recursive=True)[0]
    records = install_recorder(n)
    uwb_main = _load_module("uwb_main", f"{REPO}/scripts/estimation/main.py")
    try:
        uwb_main.run_estimation(anchor, csv, filter_type="dr_eskf_tac",
                                theta_w=0.05, theta_v=0.05, dr_solver="fw_exact",
                                verbose=False)
    except _StopCapture:
        pass
    return records, {"seq": "const1-trial6-tdoa2", "theta_w": 0.05, "theta_v": 0.05}


def capture_gnss(n, seq="building02"):
    records = install_recorder(n)
    main_gnss = _load_module("main_gnss", f"{REPO}/scripts/gnss_imu/runners/main_gnss.py")
    try:
        main_gnss.run_gnss_estimation(seq, filter_type="dr_eskf_tac",
                                      theta_w=0.1, theta_v=0.1, dr_solver="fw_exact",
                                      adapter=None, use_cache=True, verbose=False)
    except _StopCapture:
        pass
    return records, {"seq": seq, "theta_w": 0.1, "theta_v": 0.1}


def save(records, meta, fname):
    os.makedirs(DATA_OUT, exist_ok=True)
    path = os.path.join(DATA_OUT, fname)
    with open(path, "wb") as f:
        pickle.dump({"samples": records, "meta": meta}, f)
    sizes = [len(r["G_list"]) for r in records]
    mb = os.path.getsize(path) / 1e6
    print("  saved %3d samples -> %s (%.1f MB) | state=%d meas=%d G_list median=%d range=[%d,%d]"
          % (len(records), path, mb, records[0]["APA"].shape[0], records[0]["C"].shape[0],
             int(np.median(sizes)), min(sizes), max(sizes)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["uwb", "gnss", "both"], default="both")
    ap.add_argument("--n", type=int, default=130)
    args = ap.parse_args()

    if args.dataset in ("uwb", "both"):
        print("[UWB] capturing DR solver inputs (const1-trial6, theta=0.05)...")
        rec, meta = capture_uwb(args.n)
        save(rec, meta, "dr_inputs_uwb.pkl")

    if args.dataset in ("gnss", "both"):
        print("[GNSS] capturing DR solver inputs (building02, theta=0.1)...")
        rec, meta = capture_gnss(args.n)
        save(rec, meta, "dr_inputs_gnss.pkl")


if __name__ == "__main__":
    main()
