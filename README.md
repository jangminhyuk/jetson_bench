# jetson_bench — runtime latency benchmark (DR + adaptive modules)

Self-contained package to measure the **online per-update latency** of the two
runtime components of a distributionally-robust Kalman localizer, on a small
robot computer (**NVIDIA Jetson Orin Nano Super**), for **both** localization
setups: UWB–IMU and GNSS–INS.

It exists to fill the numbers in the paper's `\subsection{Runtime evaluation}`.
Everything needed is in this repo — model code, the trained weights, real DR
solver inputs, and the C++ solver source. No dataset is required (latency is
per-update).

---

## ⭐ For the agent running this on the Jetson — read this first

**Your goal:** produce a small table of **median latencies (ms)** and report it
back. Specifically these 8 numbers:

| # | component | setup | backbone |
|---|---|---|---|
| 1 | adaptive module | UWB  | Mamba |
| 2 | adaptive module | UWB  | Transformer |
| 3 | adaptive module | UWB  | GRU |
| 4 | DR Frank–Wolfe covariance solve | UWB | — |
| 5 | adaptive module | GNSS | Mamba |
| 6 | adaptive module | GNSS | Transformer |
| 7 | adaptive module | GNSS | GRU |
| 8 | DR Frank–Wolfe covariance solve | GNSS | — |

**The whole job is three commands** (after setup in the next section):

```bash
cd dr_solver && bash build.sh && cd ..     # compile the C++ DR solver
bash run_all.sh                            # runs both benchmarks, writes out/*.json
cat out/bench_adapter.json out/bench_dr.json
```

`run_all.sh` prints a table to stdout and writes `out/bench_adapter.json`
(adapter rows, GPU + CPU) and `out/bench_dr.json` (DR rows, CPU). **Use the
`p50` (median) field of each as the headline number.** Report the GPU `p50` for
the adaptive module (that is the deployment number) and the CPU `p50` for the DR
solve.

**What to report back** (paste this filled in):

```
Hardware: Jetson Orin Nano Super, JetPack <X>, CUDA <Y>, torch <Z>
Adaptive module (GPU, median ms):  UWB[mamba/transformer/gru] = a / b / c
                                   GNSS[mamba/transformer/gru] = d / e / f
DR FW solve (CPU, median ms):      UWB = g    GNSS = h
(also note CPU adapter medians, and whether Mamba built / was skipped)
```

If the **Mamba** backbone cannot be built (see Troubleshooting), that is OK —
report the Transformer and GRU rows and say Mamba was skipped. Mamba runs on the
GPU only.

---

## Background / context (so the numbers make sense)

The localizer is an error-state Kalman filter (ESKF / KF-GINS) made
*distributionally robust* (DR): at each measurement update it solves a small
minimax over Bures–Wasserstein ambiguity balls around the nominal process- and
measurement-noise covariances, via a **Frank–Wolfe** algorithm implemented in
C++ (`dr_solver/`, the `dr_ekf_cpp` module). On top of that sits an optional
neural **"adaptive module"** (a.k.a. the MUSE adapter): a small sequence model
that, from a rolling window of recent sensor/filter features, predicts the
noise parameters fed to the filter. We compare three backbones for it —
**Mamba, Transformer, GRU**.

Both of these run **online, once per measurement update**, on the robot
computer, so their wall-clock cost matters. This package measures exactly that:

- **Adaptive module latency** = one forward pass of the adapter over its rolling
  buffer (batch = 1). It **includes the frozen RoNIN ResNet18 IMU encoder**,
  which encodes the IMU chunk every update and *dominates* the cost — so the
  three backbones come out close, and that is the real story.
- **DR solve latency** = one `solve_dr_mmse_tac_factored(...)` call: the C++
  Frank–Wolfe minimax. We replay **real inputs captured from live filter runs**
  (in `data/`), so the problem sizes (especially the `G_list` length) match
  deployment.

Latency is independent of the *values* fed in (fixed tensor shapes ⇒ fixed
FLOPs, no data-dependent control flow), so the adapter is timed on
correctly-shaped tensors with the real trained weights loaded.

---

## Setup on the Jetson (JetPack 6.x / Ubuntu 22.04, aarch64)

> Check your versions first:
> ```bash
> cat /etc/nv_tegra_release        # JetPack / L4T version
> nvcc --version                   # CUDA toolkit (should exist on JetPack)
> python3 --version                # 3.10 on JetPack 6
> ```

### 1. Lock clocks for stable, best-case timings (recommended)
```bash
sudo nvpmodel -m 0      # max power mode (MAXN)
sudo jetson_clocks      # pin clocks to max
```
(If you lack sudo, the benchmark still runs; numbers will just be a bit noisier.)

### 2. PyTorch — install the **Jetson CUDA wheel** (NOT plain `pip install torch`)
The PyPI torch wheel has no Jetson CUDA support. Use NVIDIA's Jetson index,
**matching your JetPack/CUDA** (JetPack 6.x → `cu126`; adjust if different):
```bash
pip install --upgrade pip
pip install torch torchvision --index-url https://pypi.jetson-ai-lab.dev/jp6/cu126
```
Alternatives if that index is unavailable: the "PyTorch for Jetson" NVIDIA
developer-forum wheels, or run inside a `dusty-nv/jetson-containers` PyTorch
container (which often already includes torch — and sometimes `mamba_ssm`).

Verify CUDA is visible to torch (this must print `True`):
```bash
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 3. Build tools + Python deps
```bash
sudo apt update
sudo apt install -y cmake g++ python3-dev python3-pip libeigen3-dev
pip install pybind11 numpy
```
(Eigen 3.4 from `libeigen3-dev` is found automatically; numpy is usually
already present.)

### 4. Mamba backbone (optional, needed only for the two Mamba rows)
`mamba_ssm` + `causal_conv1d` are CUDA-kernel packages with **no prebuilt
aarch64 wheels**, so they compile from source. They need `nvcc` (present on
JetPack) and a fair amount of RAM:
```bash
export CUDA_HOME=/usr/local/cuda
export MAX_JOBS=2                         # 8 GB RAM — keep parallelism low
pip install --no-build-isolation causal_conv1d
pip install --no-build-isolation mamba_ssm
```
If you hit out-of-memory during the build, add swap and retry:
```bash
sudo fallocate -l 8G /swapfile && sudo chmod 600 /swapfile
sudo mkswap /swapfile && sudo swapon /swapfile
```
If Mamba still won't build, skip it — the benchmark auto-detects the missing
module and times **Transformer/GRU only** (it prints `n/a (mamba_ssm requires
CUDA)` for the Mamba rows). The Transformer and GRU backbones need only torch.

---

## Build + run

```bash
cd dr_solver && bash build.sh && cd ..    # produces dr_solver/build/dr_ekf_cpp*.so
bash run_all.sh                           # DEVICE=both (default) | cuda | cpu
```
- `run_all.sh` builds the solver automatically if you skipped the first line.
- Set the device explicitly if you want: `DEVICE=cuda bash run_all.sh`.
- Tune iteration counts if needed: `python3 bench_adapter.py --device both --n_iter 200`.

Outputs: console table + `out/bench_adapter.json`, `out/bench_dr.json`.

---

## Reading the output

Each adapter line looks like:
```
uwb/transformer            cuda:   4.580 ms  (mean   4.615 ± 0.234, p10 4.529, p90 4.652, n=100)
```
and each DR line like:
```
[GNSS] ... G_list_len median=200 ...  per-solve:  1.408 ms (mean 1.417 ± 0.103, ...)
```
**Take the first number (the median / `p50`).** Fill the paper sentence:

```latex
For UWB--IMU, the adaptive module inference time is <UWB_mamba> ms with Mamba,
<UWB_transformer> ms with Transformer, and <UWB_gru> ms with GRU; the C++
Frank--Wolfe DR covariance solve takes <UWB_dr> ms per update at tolerance 1e-6.
For GNSS--INS, the corresponding times are <GNSS_mamba>, <GNSS_transformer>, and
<GNSS_gru> ms for the adaptive module, and <GNSS_dr> ms for the DR covariance solve.
```

The DR tolerance `[TOL]` is the Frank–Wolfe duality-gap tolerance **1e-6**
(`solver='fw_exact'`, 8 exact iterations, Bures–Wasserstein oracle tol 1e-8).

### What to expect (sanity check — Delta A100 reference medians, ms)
The Jetson will be **slower** than these (Orin GPU/CPU ≪ A100), but the *shape*
should hold: GPU adapter rows cluster together (RoNIN-dominated), and the GNSS
DR solve (~ms) ≫ UWB DR solve (tens of µs).

| component | UWB | GNSS |
|---|---:|---:|
| adapter Mamba (GPU) | 5.5 | 5.2 |
| adapter Transformer (GPU / CPU) | 4.6 / 42 | 4.7 / 13 |
| adapter GRU (GPU / CPU) | 4.2 / 62 | 5.3 / 16 |
| DR FW solve (CPU) | 0.03 | 1.4 |

If a GPU adapter row is, say, 10–40 ms on the Orin, that is plausible; if it is
sub-millisecond, something is wrong (probably CUDA fell back to CPU — re-check
step 2).

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `torch.cuda.is_available()` is `False` | Wrong torch wheel — reinstall the Jetson CUDA wheel (Setup §2), matching your JetPack/CUDA. |
| `import dr_ekf_cpp` fails in `bench_dr.py` | Build it: `cd dr_solver && bash build.sh`. Check the `.so` is in `dr_solver/build/`. |
| CMake can't find `pybind11` | `pip install pybind11`; `build.sh` passes its cmake dir automatically. Ensure you run `build.sh` in the same Python env as torch. |
| CMake can't find Eigen | `sudo apt install -y libeigen3-dev` (provides Eigen 3.4). |
| `Python.h: No such file` while building | `sudo apt install -y python3-dev`. |
| `mamba_ssm`/`causal_conv1d` build fails / OOM | Add swap (Setup §4) and `MAX_JOBS=1`; or skip Mamba (Transformer/GRU still report). |
| Mamba rows show `n/a (mamba_ssm requires CUDA)` on CPU | Expected — Mamba has no CPU kernel; its number comes from the `cuda` row. |
| Numbers are noisy / vary run-to-run | `sudo nvpmodel -m 0 && sudo jetson_clocks`; close other GPU users; increase `--n_iter`. |

---

## Methodology, provenance, caveats

- **Timing harness** (`bench_common.py`): warmup iterations, then per-call timing
  with `torch.cuda.synchronize()` / CUDA events on GPU and `perf_counter` on CPU;
  reports median, mean±std, p10, p90 over many calls.
- **Weights** (`weights/`) are the canonical deployed checkpoints: UWB v43 (Mamba),
  GRU v3, Transformer (all three trained, `d_model=128, n_blocks=4, T=100`); GNSS
  Phase-12 v6_c (Mamba, `d_model=256, n_blocks=2, T=20`). The frozen RoNIN
  ResNet18 IMU-encoder weights are baked into each checkpoint, so no external
  RoNIN file is needed.
- **GNSS Transformer/GRU are untrained** — only the GNSS Mamba adapter was trained.
  Those two rows instantiate the *same* config with the backbone swapped and
  random weights, and are flagged `(untrained*)` in the output. Forward latency
  is weight-independent, so the numbers are valid for the runtime table.
- **DR solver inputs** (`data/dr_inputs_{uwb,gnss}.pkl`) were captured from real
  baseline DR runs (UWB const1-trial6 @ θ=0.05; GNSS building02 @ θ=0.1),
  recording the exact `solve_dr_mmse_tac_factored` arguments at each accepted
  update. UWB `G_list` length ≈ 2 (TDoA fires every ~2 IMU steps → tiny solve);
  GNSS ≈ 200 (200 Hz IMU / 1 Hz GNSS → ~1–2 ms). The DR solve time is dominated
  by the fixed FW iteration count and the `G_list` reduction, not the θ value.
  (`capture/` holds the Delta-only script that generated these — not needed on
  the Jetson.)
- The C++ solver builds **MOSEK-free** (`ENABLE_MOSEK=OFF`); only the Frank–Wolfe
  path the paper measures is compiled. The `mosek_sdp_solver.h` header is kept
  but compiles to nothing without the flag.
- **Input shapes timed** (batch = 1): UWB `x_uwb (1,100,16)`, `x_imu (1,100,200,6)`,
  `x_odom (1,100,19)`; GNSS `x_gnss (1,20,16)`, `x_imu (1,20,200,6)`,
  `x_odom (1,20,22)`, `last_std (1,3)`.

---

## Repo layout

```
jetson_bench/
├── run_all.sh            build (if needed) + run both benchmarks → out/*.json
├── bench_adapter.py      adaptive-module latency (3 backbones × 2 setups, GPU+CPU)
├── bench_dr.py           DR Frank–Wolfe solve latency (replays data/*.pkl)
├── bench_common.py       timing harness
├── requirements.txt      Python deps (torch installed separately — see Setup §2)
├── models/               vendored model code (theta_muse_model[_gnss].py, ronin_resnet1d.py)
├── weights/              4 checkpoints (3 UWB backbones + GNSS Mamba)
├── data/                 real captured DR-solver inputs (dr_inputs_{uwb,gnss}.pkl)
├── dr_solver/            C++ Frank–Wolfe solver (CMake, MOSEK-free) + build.sh
└── capture/              Delta-only provenance for data/*.pkl (ignore on Jetson)
```
