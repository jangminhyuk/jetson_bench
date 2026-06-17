#!/usr/bin/env bash
# One-shot runtime benchmark: builds the DR solver (if needed), times the
# adaptive module (3 backbones x 2 setups) and the DR covariance solve, and
# writes JSON to out/. Set DEVICE={both,cuda,cpu} (default both).
set -e
cd "$(dirname "$0")"

if ! ls dr_solver/build/dr_ekf_cpp*.so >/dev/null 2>&1; then
  echo "================ building DR solver (dr_ekf_cpp) ================"
  ( cd dr_solver && bash build.sh )
  echo ""
fi

echo "================ adaptive module latency ================"
python bench_adapter.py --device "${DEVICE:-both}"
echo ""
echo "================ DR Frank-Wolfe covariance solve latency ================"
python bench_dr.py
echo ""
echo "Done. JSON in out/. Use these to fill the paper's Runtime subsection."
