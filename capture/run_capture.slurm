#!/bin/bash
# DELTA-ONLY. Captures real DR-solver inputs into jetson_bench/data/*.pkl,
# which are then committed and replayed on the Jetson by bench_dr.py.
# The DR solve is CPU C++ (Eigen) + numpy filters, so no GPU is needed.
#   sbatch jetson_bench/capture/run_capture.slurm
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --job-name=jb_capture
#SBATCH --output=logs/jb_capture_%A.out
#SBATCH --account=beww-delta-cpu

source /sw/external/python/anaconda3/etc/profile.d/conda.sh
conda activate /projects/beww/mjang1/conda_envs/dreskf
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
export MPLBACKEND=Agg

cd /u/mjang1/dreskf_util          # so main.py's relative dataset paths resolve
python jetson_bench/capture/capture_dr_inputs.py --dataset both --n 130
echo "exit=$?"
ls -la jetson_bench/data/
