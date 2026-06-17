"""Benchmark the C++ Frank-Wolfe DR covariance solve on the local hardware.

Replays REAL solver inputs captured from live DR-ESKF / DR-KF-GINS runs on the
Delta server (see capture/). Each captured tuple is exactly what the filter
passed to ``dr_ekf_cpp.solve_dr_mmse_tac_factored`` at one GNSS/UWB update:
the accumulated prior APA, the measurement Jacobian C/H, the propagated
process-noise matrices G_list (the cost driver -- one per IMU step since the
last accepted measurement), the nominal white-noise Q and measurement noise
Sigma_v, the Wasserstein radii (theta_w, theta_v), and the warm-start matrices.

This is the "C++ Frank-Wolfe DR covariance solve" time the paper reports. The
solver is single-threaded CPU C++ (Eigen), so we time on the CPU.

Usage:
    python bench_dr.py                # both datasets, default reps
    python bench_dr.py --reps 5
"""
import argparse
import glob
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "out")

# locate the locally-built pybind module
for cand in (os.path.join(HERE, "dr_solver", "build"), os.path.join(HERE, "dr_solver")):
    if glob.glob(os.path.join(cand, "dr_ekf_cpp*.so")):
        sys.path.insert(0, cand)
        break
try:
    import dr_ekf_cpp  # noqa: E402
except ImportError as e:
    sys.exit("[error] dr_ekf_cpp not importable -- build it first "
             "(cd dr_solver && bash build.sh):\n  %r" % e)

from bench_common import time_callable, fmt_row  # noqa: E402

DATASETS = {
    "uwb":  "dr_inputs_uwb.pkl",
    "gnss": "dr_inputs_gnss.pkl",
}


def make_call(s):
    """Build a no-arg closure that runs one captured DR solve."""
    APA = np.ascontiguousarray(s["APA"], dtype=np.float64)
    C = np.ascontiguousarray(s["C"], dtype=np.float64)
    G_list = [np.ascontiguousarray(g, dtype=np.float64) for g in s["G_list"]]
    Q = np.ascontiguousarray(s["Q"], dtype=np.float64)
    Sv = np.ascontiguousarray(s["Sigma_v"], dtype=np.float64)
    tw, tv = float(s["theta_w"]), float(s["theta_v"])
    solver = s.get("solver", "fw_exact")
    wq = s.get("warm_Q_w", None)
    wv = s.get("warm_Sigma_v", None)
    wq = None if wq is None else np.ascontiguousarray(wq, dtype=np.float64)
    wv = None if wv is None else np.ascontiguousarray(wv, dtype=np.float64)
    fw = s.get("fw", {}) or {}
    return lambda: dr_ekf_cpp.solve_dr_mmse_tac_factored(
        APA, C, G_list, Q, Sv, tw, tv, solver, wq, wv, **fw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5,
                    help="times to loop the full captured set (more = tighter stats)")
    args = ap.parse_args()

    results = {}
    for ds, fname in DATASETS.items():
        path = os.path.join(DATA, fname)
        if not os.path.isfile(path):
            print("[warn] %s missing -- run the capture step on Delta. Skipping %s." % (path, ds))
            continue
        with open(path, "rb") as f:
            blob = pickle.load(f)
        samples = blob["samples"]
        meta = blob.get("meta", {})

        calls = [make_call(s) for s in samples]
        # warmup on a few, then time every captured solve, repeated `reps` times
        times = []
        for c in calls[:min(5, len(calls))]:
            c()
        import time as _t
        for _ in range(args.reps):
            for c in calls:
                t0 = _t.perf_counter()
                c()
                times.append((_t.perf_counter() - t0) * 1e3)

        from bench_common import summarize
        stats = summarize(times)
        # report representative problem size
        sizes = [len(s["G_list"]) for s in samples]
        state_dim = samples[0]["APA"].shape[0]
        meas_dim = samples[0]["C"].shape[0]
        stats["n_samples"] = len(samples)
        stats["G_list_len_median"] = int(np.median(sizes))
        stats["G_list_len_range"] = [int(min(sizes)), int(max(sizes))]
        stats["state_dim"] = int(state_dim)
        stats["meas_dim"] = int(meas_dim)
        stats["solver"] = samples[0].get("solver", "fw_exact")
        stats["fw_params"] = samples[0].get("fw", {}) or {}
        stats["theta_examples"] = sorted({(float(s["theta_w"]), float(s["theta_v"]))
                                          for s in samples})[:8]
        results[ds] = stats

        print("=" * 100)
        print("[%s] from %s  (seq=%s)" % (ds.upper(), fname, meta.get("seq", "?")))
        print("  state_dim=%d  meas_dim=%d  G_list_len median=%d range=%s  solver=%s"
              % (state_dim, meas_dim, stats["G_list_len_median"],
                 stats["G_list_len_range"], stats["solver"]))
        print("  per-solve: %s" % fmt_row(stats))

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "bench_dr.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)
    print("=" * 100)
    print("wrote", os.path.join(OUT, "bench_dr.json"))
    print("Tolerance: FW solver='fw_exact', fw_exact_iters=8, fw_exact_gap_tol=1e-6, "
          "oracle_exact_tol=1e-8 (binding defaults; confirm via fw_params above).")


if __name__ == "__main__":
    main()
