"""Shared timing utilities for the Jetson runtime benchmark.

All timings are returned in milliseconds. GPU timing uses CUDA events (the
correct way to time async kernels); CPU timing uses perf_counter. Every timer
does warmup iterations first and synchronizes the device around each measured
call so the numbers reflect true wall-clock per-call latency.
"""
import statistics
import time


def summarize(times_ms):
    """Reduce a list of per-call millisecond timings to summary statistics."""
    ts = sorted(float(t) for t in times_ms)
    n = len(ts)

    def pct(p):
        if n == 1:
            return ts[0]
        i = min(n - 1, max(0, int(round(p / 100.0 * (n - 1)))))
        return ts[i]

    return {
        "n": n,
        "mean": statistics.fmean(ts),
        "std": statistics.pstdev(ts) if n > 1 else 0.0,
        "p50": pct(50),
        "p10": pct(10),
        "p90": pct(90),
        "min": ts[0],
        "max": ts[-1],
    }


def time_torch(thunk, device, n_warmup=15, n_iter=100):
    """Time a no-arg torch callable. Returns summary stats in ms.

    `thunk` must run one forward pass and return (it is called under
    inference_mode by the caller). `device` is 'cuda' or 'cpu'.
    """
    import torch

    times = []
    with torch.inference_mode():
        for _ in range(n_warmup):
            thunk()
        if device == "cuda":
            torch.cuda.synchronize()
            for _ in range(n_iter):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                thunk()
                end.record()
                torch.cuda.synchronize()
                times.append(start.elapsed_time(end))  # ms
        else:
            for _ in range(n_iter):
                t0 = time.perf_counter()
                thunk()
                times.append((time.perf_counter() - t0) * 1e3)
    return summarize(times)


def time_callable(call, n_warmup=10, n_iter=300):
    """Time a plain (CPU) no-arg callable, e.g. the C++ DR solve. Returns ms stats."""
    for _ in range(n_warmup):
        call()
    times = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        call()
        times.append((time.perf_counter() - t0) * 1e3)
    return summarize(times)


def fmt_row(stats):
    """One-line 'p50 (mean±std, p10–p90)' rendering of a stats dict."""
    return "%7.3f ms  (mean %7.3f ± %6.3f, p10 %7.3f, p90 %7.3f, n=%d)" % (
        stats["p50"], stats["mean"], stats["std"],
        stats["p10"], stats["p90"], stats["n"],
    )
