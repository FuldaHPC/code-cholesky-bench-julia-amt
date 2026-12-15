#!/bin/bash
#SBATCH --job-name=cholesky_julia_torcalia
#SBATCH --output=logs/cholesky_julia_torcalia_%j.out
#SBATCH --error=logs/cholesky_julia_torcalia_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=144:00:00
#SBATCH --exclusive
#
# Usage: sbatch run.sh

# Resolve directory where the script is located
SCRIPT_DIR="$(pwd)"

# Fork-join variants
srun --mpi=none --cpu-bind=cores "$SCRIPT_DIR/build/cholesky_julia_torcalia" \
  --threads 128 \
  --modes loop_flat,loop_nested \
  --loop 20 \
  --size_start 65536 \
  --size_stop 65536 \
  --tiles_start 4 \
  --tiles_stop 1024

# Task variants: Torcalia keeps the descriptors of all tasks until the program ends (about 10 KB per
# task), so start a new process per tile count and stop at 128 tiles
for TILES in 4 8 16 32 64 128; do
  srun --mpi=none --cpu-bind=cores "$SCRIPT_DIR/build/cholesky_julia_torcalia" \
    --threads 128 \
    --modes async_future,async_future_prio,async_future_par,sync_future,task_dataflow \
    --loop 20 \
    --size_start 65536 \
    --size_stop 65536 \
    --tiles_start "$TILES" \
    --tiles_stop "$TILES"
done
