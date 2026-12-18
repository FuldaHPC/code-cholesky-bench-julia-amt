# Julia (Threads)

## Variants

| Mode | Description |
|------|-------------|
| `forkjoin_naive` | Fork-join with `Threads.@threads`: the TRSMs of a step in parallel, then the rows of the trailing update (one row per iteration, the row itself sequential, `:greedy` schedule) |
| `forkjoin_collapse` | Fork-join with the trailing update collapsed into one flat triangular index space, static schedule |
| `task_sync` | One `Threads.@spawn` task per tile operation, with a barrier (`@sync`) after the TRSM and after the SYRK/GEMM phase of every step |
| `task_async` | One task per tile operation; every task waits for the tasks that last wrote its tiles |
| `task_dataflow` | One task per tile operation, started by the last of its predecessors to finish (atomic counters); no task waits |

## Dependencies

Common dependencies are listed in the [top-level README](../README.md#dependencies). CMake is not needed, GCC only to build Julia.

| Dependency | |
|---|---|
| Julia 1.12 | ✓ |
| OpenBLAS develop, pinned to e4a2fad (sequential, `+ilp64 symbol_suffix=64_`) | ✓ (comes with Julia when installed via Spack) |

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
./build/cholesky_julia_threads \
  --threads 128 \
  --loop 1 --size_start 1024 --size_stop 65536 \
  --tiles_start 64 --tiles_stop 64
```

The thread count is set with `--threads`. Every thread is pinned to its own core.

| Argument | Default | Description |
|----------|---------|-------------|
| `--threads N` | all cores | Number of Julia threads, including the main thread |
| `--modes MODE,...` | all | Run only the given variants |

```bash
sbatch run.sh
```

## Notes

Julia compiles a function when it is called for the first time. Every variant therefore runs once on a small matrix before the measurements. Garbage is collected before each measurement; collections during the factorization count towards its runtime.

The matrices are generated with the same seeds and the same scheme as in the other runtimes, but with Julia's random numbers, so their entries differ.

The task variants create one Julia task per tile operation, each with its own stack. With transparent huge pages set to `always`, every waiting task of `task_sync` and `task_async` can get a 2 MiB page for its stack, which makes these two variants slow and memory-hungry at large tile counts. `run.sh` therefore runs every task variant in its own process.
