# Julia (Threads)

Julia ports of the tiled Cholesky variants using only Julia's own threading (`Threads.@threads`, `Threads.@spawn`). The same
four layers as the C++ runtimes: `main.jl`, `src/cholesky_factor.jl`, `src/adapter_blas.jl` (BLAS/LAPACK kernels),
`src/tile_generation.jl`, `src/validate.jl`.

## Variants

| Mode | Description |
|------|-------------|
| `forkjoin_naive` | Fork-join: `@threads` over the TRSM rows and over the rows of the trailing update (inner triangular loop sequential) |
| `forkjoin_collapse` | Fork-join with the trailing update collapsed into one flat triangular index space |
| `task_sync` | `Threads.@spawn` per tile operation, `@sync` barrier after each POTRF, TRSM and SYRK/GEMM phase |
| `task_async` | One task per tile operation, each waiting on the completion tasks of its predecessors |
| `task_dataflow` | One task per tile operation, spawned only when its last predecessor has finished (atomic counters); no task ever blocks in `wait()` |

All modes call the same kernels in the same per-tile order, so the factors are bitwise identical. POTRF is `dpotrf2`, as in the C++
runtimes (not Julia's blocked `LAPACK.potrf!`).

## Limits

- **One task, one stack per tile operation.** The task modes allocate a Julia task per tile operation. Above `--task_tiles_max` (default 128 tiles
  per dimension) they are skipped and their column is `nan`. With transparent huge pages set to `always`, every blocked task of `task_sync` /
  `task_async` can fault in a 2 MiB page for its stack, which makes these two modes slow and memory-hungry long before that limit.
- **Julia is not Spack-managed beyond the interpreter.** `compile.sh` loads `julia` from Spack when available; the Julia packages (`ThreadPinning`) come from
  `Pkg`.
- **Syntax.** Flags use `--key value`; unknown flags are an error (the C++ binaries ignore them). `--noop` is the runtime analog of
  `DISABLE_COMPUTATION` and cannot be combined with `--validate`.

## Dependencies

Common dependencies are listed in the [top-level README](../README.md#dependencies).

| Dependency | |
|---|---|
| Julia >= 1.12 | required (`@threads :greedy`) |
| ThreadPinning.jl | installed by `compile.sh` (one thread per core, like `OMP_PROC_BIND=close`) |

### BLAS

The tiled runtimes use a *sequential* OpenBLAS. Julia loads BLAS through libblastrampoline, which forwards to a library with ILP64
interface and symbol suffix `64_`. Build it with Spack and set `CHOLESKY_BLAS_LIB`:

```bash
spack install openblas@0.3.28 %gcc@14.2.0 threads=none +ilp64 symbol_suffix=64_
export CHOLESKY_BLAS_LIB=$(spack location -i openblas@0.3.28 threads=none +ilp64)/lib/libopenblas64_.so
```

Without `CHOLESKY_BLAS_LIB`, Julia's bundled OpenBLAS is used, whose kernels are not those of the other runtimes. An LP64 library (the
one the C++ runtimes link) makes every BLAS call a silent no-op: the residual under `--validate` is then 1.0.

## Build

```bash
./compile.sh
```

## Run

```bash
julia --project=. -t 128 main.jl \
  --loop 1 --size_start 1024 --size_stop 65536 \
  --tiles_start 64 --tiles_stop 64
```

`-t` is the thread count; threads are pinned one per core (`CHOLESKY_NO_PIN=1` disables this). Add `--validate` for the residual check
and `--modes forkjoin_collapse,task_dataflow` to select modes.

```bash
sbatch run.sh
```
