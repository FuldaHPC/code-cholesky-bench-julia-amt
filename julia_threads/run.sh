#!/bin/bash
#SBATCH --job-name=cholesky_julia
#SBATCH --output=logs/cholesky_julia_%j.out
#SBATCH --error=logs/cholesky_julia_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=144:00:00
#SBATCH --exclusive
#
# Usage: sbatch run.sh
# Run ./compile.sh once before (instantiates the Julia environment). Set CHOLESKY_BLAS_LIB to the sequential ILP64
# OpenBLAS (see README) before submitting.

# Submit from the julia_threads directory
SCRIPT_DIR="$(pwd)"

# One Julia thread per core (the main thread is one of them); Julia pins them itself.
srun --cpu-bind=cores julia --project="$SCRIPT_DIR" -t 128 "$SCRIPT_DIR/main.jl" \
  --loop 20 \
  --size_start 65536 \
  --size_stop 65536 \
  --tiles_start 4 \
  --tiles_stop 1024
