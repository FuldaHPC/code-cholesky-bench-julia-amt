# Torcalia.jl

## Variants

| Mode | Description |
|------|-------------|
| `async_void` | Fully asynchronous tasking using `Torcalia.Future`: one task per tile operation, dependencies are passed as futures, the tiles stay in place (like HPX `async_void`) |
| `async_void_prio` | `async_void` with task priorities: POTRF and TRSM first, then the updates of the next panel |
| `async_void_par` | Same task graph as `async_void`, but the trailing updates are submitted by 8 tasks in parallel |
| `sync_future` | Manually synchronized tasking: the same tasks, but a barrier follows each of the POTRF, TRSM and SYRK/GEMM phases of every step |
| `loop_one` | Fork-join with `Torcalia.map`: the outer loop over the rows of the trailing update (one row per chunk), the row itself runs sequentially |
| `loop_two` | Like `loop_one`, but the loop over the tiles of a row is a `Torcalia.map` as well |
| `loop_flat` | Flat fork-join over the collapsed triangular (m, n) space using `Torcalia.map`, one chunk per worker |

There is no variant that passes the tiles through the futures (HPX `async_future`): Torcalia searches the arguments of every task for futures element by element, so the tasks get tile indices instead of tiles.

## Dependencies

Common dependencies are listed in the [top-level README](../README.md#dependencies). CMake is not needed, GCC only to build Julia.

| Dependency | |
|---|---|
| Julia 1.12 | ✓ (Torcalia 0.2.0 does not support newer versions) |
| OpenBLAS develop, pinned to e4a2fad (sequential, `+ilp64 symbol_suffix=64_`) | ✓ (comes with Julia when installed via Spack) |
| [Torcalia.jl](https://github.com/CEID-HPCLAB/Torcalia.jl) 0.2.0 | ✓ (installed by `compile.sh`) |

```bash
spack install julia@1.12.6 cpu_target=native %%gcc@14 ^openblas@git.e4a2fad16213d5b69f0aa36e9b9bf220edc7f17f=develop threads=none
```

This needs a recent Spack package repository (`v2026.10.1`). `cpu_target=native` is Julia's own default; without it, the Spack build fails on Zen 5. `%%gcc@14` builds Julia and its dependencies with GCC 14, because the LLVM 18 of Julia 1.12 does not build with GCC 16. The OpenBLAS version and `dpotrf` for the diagonal tiles are agreed upon with the Cholesky-Bench developers, so that all runtimes use the same kernels.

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

```bash
sbatch run.sh
```

## Notes

Julia compiles a function when it is called for the first time. Every variant therefore runs once on a small matrix before the measurements. Garbage is collected before each measurement; collections during the factorization count towards its runtime.

The matrices are generated with the same seeds and the same scheme as in the other runtimes, but with Julia's random numbers, so their entries differ.

Torcalia initializes MPI when it is loaded. The benchmark runs on one node only, so `run.sh` starts it with `srun --mpi=none`; with Slurm's PMIx plugin, the MPI library that comes with Julia aborts.

Torcalia keeps the descriptors of all tasks until the program ends, about 2 KB per task. `run.sh` therefore starts a new process per tile count, from 256 tiles on one per task variant, and from 512 tiles on splits the 20 runs over several processes.
