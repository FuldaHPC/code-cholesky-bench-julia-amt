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

# Fork-join variants: Torcalia keeps the descriptors of all tasks until the program ends, so start a
# new process per tile count. From 512 tiles on, a process would run out of memory before the 20 runs
# are done (about 20 GB more per run at 512 tiles), so the runs are split over several processes.
for TILES in 4 8 16 32 64 128 256 512 1024; do
  RUNS_PER_PROCESS=20
  [[ "$TILES" -eq 512 ]] && RUNS_PER_PROCESS=5
  [[ "$TILES" -eq 1024 ]] && RUNS_PER_PROCESS=1
  for ((RUN = 0; RUN < 20; RUN += RUNS_PER_PROCESS)); do
    srun --mpi=none --cpu-bind=cores "$SCRIPT_DIR/build/cholesky_julia_torcalia" \
      --threads 128 \
      --modes loop_one,loop_two,loop_flat \
      --loop "$RUNS_PER_PROCESS" \
      --size_start 65536 \
      --size_stop 65536 \
      --tiles_start "$TILES" \
      --tiles_stop "$TILES"
  done
done

# Task variants: as above, and from 256 tiles on every variant in its own process (one run of
# async_void at 512 tiles creates 22.5 million tasks)
TASK_MODES="async_void,async_void_prio,async_void_par,sync_future"
for TILES in 4 8 16 32 64 128 256 512 1024; do
  MODES="$TASK_MODES"
  [[ "$TILES" -ge 256 ]] && MODES="${TASK_MODES//,/ }"
  RUNS_PER_PROCESS=20
  [[ "$TILES" -eq 512 ]] && RUNS_PER_PROCESS=5
  [[ "$TILES" -eq 1024 ]] && RUNS_PER_PROCESS=1
  for MODE in $MODES; do
    for ((RUN = 0; RUN < 20; RUN += RUNS_PER_PROCESS)); do
      srun --mpi=none --cpu-bind=cores "$SCRIPT_DIR/build/cholesky_julia_torcalia" \
        --threads 128 \
        --modes "$MODE" \
        --loop "$RUNS_PER_PROCESS" \
        --size_start 65536 \
        --size_stop 65536 \
        --tiles_start "$TILES" \
        --tiles_stop "$TILES"
    done
  done
done
