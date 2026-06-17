#!/usr/bin/env bash
# Build the DR Frank-Wolfe pybind11 module (dr_ekf_cpp) locally.
# Needs: a C++17 compiler, CMake >= 3.15, Python dev headers, pybind11, and
# Eigen (auto-fetched from gitlab if not found system-wide).
#
#   Jetson (JetPack/Ubuntu):  sudo apt install -y cmake g++ python3-dev libeigen3-dev
#                             pip install pybind11 numpy
#   Delta (conda dreskf env): everything is already present.
set -e
cd "$(dirname "$0")"

# Help CMake find pip-installed pybind11.
PYBIND_DIR=$(python -c "import pybind11; print(pybind11.get_cmake_dir())" 2>/dev/null || true)

mkdir -p build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DENABLE_MOSEK=OFF \
      ${PYBIND_DIR:+-Dpybind11_DIR="$PYBIND_DIR"}
cmake --build . -j"$(nproc)"
echo ""
echo "built: $(ls dr_ekf_cpp*.so 2>/dev/null || echo '<none -- check errors above>')"
