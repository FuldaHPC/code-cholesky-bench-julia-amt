#!/bin/bash
#SBATCH --job-name=cholesky_julia_threads
#SBATCH --output=logs/cholesky_julia_threads_%j.out
#SBATCH --error=logs/cholesky_julia_threads_%j.err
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
srun --cpu-bind=cores "$SCRIPT_DIR/build/cholesky_julia_threads" \
  --threads 128 \
  --modes forkjoin_naive,forkjoin_collapse \
  --loop 20 \
  --size_start 65536 \
  --size_stop 65536 \
  --tiles_start 4 \
  --tiles_stop 1024

# Task variants: every variant in its own process, so that the stacks of the waiting tasks of
# task_sync and task_async (see README.md) do not affect the other variants
for MODE in task_sync task_async task_dataflow; do
  srun --cpu-bind=cores "$SCRIPT_DIR/build/cholesky_julia_threads" \
    --threads 128 \
    --modes "$MODE" \
    --loop 20 \
    --size_start 65536 \
    --size_stop 65536 \
    --tiles_start 4 \
    --tiles_stop 1024
done
