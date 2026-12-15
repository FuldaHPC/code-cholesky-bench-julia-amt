# Torcalia.jl

## Variants

| Mode | Description |
|------|-------------|
| `async_future` | Fully asynchronous tasking using `Torcalia.Future`: one task per tile operation, dependencies are passed as futures (analogue of HPX `async_void`) |
| `async_future_prio` | `async_future` with task priorities: POTRF and TRSM first, then the updates of the next panel |
| `async_future_par` | Same task graph as `async_future`, but the trailing updates are submitted by 8 tasks in parallel |
| `async_future_par_prio` | `async_future_par` with the priorities of `async_future_prio` |
| `sync_future` | Manually synchronized tasking: the same tasks, but a barrier follows each of the POTRF, TRSM and SYRK/GEMM phases of every step |
| `loop_flat` | Flat fork-join over the collapsed triangular (m, n) space using `Torcalia.map`, one chunk per worker |
| `loop_nested` | Nested fork-join using two nested `Torcalia.map`, so that the chunks are submitted in parallel. Like HPX `loop_two`, but the outer loop runs over parts of equal size instead of rows |
| `task_dataflow` | One task per tile operation, submitted by its last predecessor. The dependencies are counted in the benchmark code, not by Torcalia, so do not read it as the result of Torcalia's own dependency tracking. Needs at least 2 threads |

## Dependencies

Common dependencies are listed in the [top-level README](../README.md#dependencies). CMake is not needed, GCC only to build Julia.

| Dependency | |
|---|---|
| Julia 1.12 | ✓ (Torcalia 0.1.2 does not support newer versions) |
| OpenBLAS 0.3.34 (sequential, `+ilp64 symbol_suffix=64_`) | ✓ (comes with Julia when installed via Spack) |
| [Torcalia.jl](https://github.com/CEID-HPCLAB/Torcalia.jl) 0.1.2 | ✓ (installed and patched by `compile.sh`) |

```bash
spack install julia@1.12.6 cpu_target=native ^openblas@0.3.34 threads=none
```

This needs a recent Spack package repository (`v2026.10.1`). `cpu_target=native` is Julia's own default; without it, the Spack build fails on Zen 5. OpenBLAS 0.3.34 and `dpotrf` for the diagonal tiles are agreed upon with the Cholesky-Bench developers, so that all runtimes use the same kernels.

Without Spack, `compile.sh` uses the Julia 1.12 in `PATH`. Julia then comes with its own OpenBLAS; set `CHOLESKY_BLAS_LIB` to the path of a sequential OpenBLAS library with the options above to replace it.

## Build

```bash
./compile.sh
```

`ENABLE_MKL`, `ENABLE_VALIDATION` and `DISABLE_COMPUTATION` are described in the [top-level README](../README.md#cmake-options). `ENABLE_MKL=ON` needs `MKLROOT` in the environment, e.g. after loading the oneMKL module. Julia itself is still installed with OpenBLAS and switches to the sequential MKL at run time.

## Run

```bash
./build/cholesky_julia_torcalia \
  --threads 128 \
  --loop 1 --size_start 1024 --size_stop 65536 \
  --tiles_start 64 --tiles_stop 64
```

The thread count is set with `--threads`. Every thread is pinned to its own core.

| Argument | Default | Description |
|----------|---------|-------------|
| `--threads N` | all cores | Number of Torcalia workers, including the main thread |
| `--modes MODE,...` | all | Run only the given variants |
| `--placement interleave\|none` | `interleave` | Memory policy of the tile pages: spread round-robin over all NUMA nodes (like `ttg`), or the default (first touch). With `none` the result file name gets a `noplace_` tag. |

```bash
sbatch run.sh
```

## Notes

Julia compiles a function when it is called for the first time. Every variant therefore runs once on a small matrix before the measurements. Garbage is collected before each measurement; collections during the factorization count towards its runtime.

The matrices are generated with the same seeds and the same scheme as in the other runtimes, but with Julia's random numbers, so their entries differ.

Idle workers sleep for `TORCALIA_WORKER_YIELDTIME` seconds before they look for tasks again. The benchmark sets it to 0.0001 if it is not set in the environment, Torcalia's default is 0.01.

`patches/torcalia-0.1.2-systemsleep.patch` replaces `sleep` by `Libc.systemsleep` in these idle loops. Without it, runs with 16 or more threads occasionally stall for several seconds. The patch can be removed once this is fixed in Torcalia.

Memory placement: with `--placement interleave` (the default) the tile pages are spread round-robin over all NUMA nodes, set with `set_mempolicy` on every Julia thread before the matrix is generated. This is Linux on x86_64 only and has no effect on a machine with a single NUMA node. On the two-node Otus machine (192 cores) it made no measurable difference against `none` (N = 32768 and 65536, 64 and 128 tiles); it is the default for machines with more NUMA domains, where first touch would leave a tile on the node of the thread that generated it. Pass `--placement none` to compare.

Torcalia initializes MPI when it is loaded. The benchmark runs on one node only, so `run.sh` starts it with `srun --mpi=none`; with Slurm's PMIx plugin, the MPI library that comes with Julia aborts.

Torcalia keeps the descriptors of all tasks until the program ends, about 10 KB per task. This limits the variants with one task per tile operation to about 128 tiles per dimension (see `run.sh`).
