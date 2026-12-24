# Results: Lichtenberg II, one node, 96 cores (December 2026)

Every runtime of branch `julia-dev-all` was measured on one node of the Lichtenberg II cluster (TU Darmstadt), with 20 repetitions per configuration.

## Files

| File | Content |
|---|---|
| `samples.csv` | Every timed factorization: `runtime,variant,threads,problem_size,tile_size,n_tiles,seconds`. Failed runs are `nan`. |
| `combined.csv` | Median, min and max per runtime, variant, N and tile count, over the finite samples. `loops` is the number of valid samples. |
| `plot.py` | Draws the five figures from `combined.csv` (`python3 plot.py`, needs matplotlib). |
| `best_tiles.png` | N = 65536: fastest variant of every runtime at each tile count. |
| `best_task_tiles.png` | Same, task variants only (no `loop_*`, `for_*`, `forkjoin_*`). |
| `best_size.png`, `best_task_size.png` | 64 and 128 tiles: fastest (task) variant over N = 1024 … 65536, as time and TFlop/s. |
| `tiles_variants.png` | N = 65536: every variant of every runtime over the tile count. |

The runtime names in the CSVs are `openmp`, `hpx`, `starpu`, `ttg`, `cppstd` (C++ standard), `torcalia`, `juliathreads` and `reference`. HPX and StarPU were also run without task placement, as `hpxnone` and `starpunone`. `referenceilp64` is the `lapacke` mode of the reference built as upstream does, against an ILP64 OpenBLAS. The plots use it as "reference lapacke", because the LP64 OpenBLAS of the PLASMA build crashes in row-major LAPACKE from N = 46341 on.

## Setup

- **Node:** 2× Intel Xeon Platinum 9242 (Cascade Lake), 96 cores in 4 NUMA domains, 384 GB. Exclusive allocation. Transparent huge pages `always`, automatic NUMA balancing on (cluster defaults).
- **Software, all built with Spack 1.2.3:**
  - GCC 16.2.0.
  - OpenBLAS develop `e4a2fad`: sequential (`threads=none`) for the tiled runtimes and `threads=openmp` for the reference and PLASMA.
  - HPX 2.0.0 with jemalloc.
  - StarPU 1.4.12, scheduler `lws`.
  - TTG with Open MPI 5.0.10 and Boost 1.90.0.
  - TBB 2021.12.0 (C++ standard).
  - PLASMA 24.8.7.
  - Julia 1.12.6, built with GCC 14.4.0, with an ILP64 build of the same OpenBLAS commit.
  - Torcalia.jl v0.2.0.
- **Source:**
  - C++ runtimes: built from `3d05f90`. The C++ directories are identical in `cfe8c6c`.
  - Julia runtimes: built from `cfe8c6c`, where the matrix is generated with one task or iteration per tile.
- **Runs:**
  - 96 threads.
  - Tile sweep: N = 65536 with 8 … 512 tiles per dimension.
  - Size sweep: N = 1024 … 32768 with 64 and 128 tiles. N = 65536 comes from the tile sweep.
  - Each step is its own process, started with `srun --cpu-bind=cores`.
  - Runtime settings follow each directory's `run.sh`:
    - OpenMP: `OMP_PROC_BIND=spread,close OMP_PLACES=numa_domains`.
    - HPX: `--hpx:bind=compact`.
    - StarPU: one thread fewer for workers, so its threads column says 95.
    - Reference: `numactl --interleave=all`.
  - Torcalia and Julia Threads run their task variants in separate processes. The longest steps at 512 tiles were split into several processes, and their samples are pooled.
- **Validation:** before the timing runs, each runtime had a separate build with validation enabled, run at N = 2048 with 16 and 64 tiles. All residuals were 1.9e-16 … 4.0e-16. The timing builds do not validate.

## Fastest variant at N = 65536

Median over 20 runs; the range is min–max.

| Runtime | Variant | Tiles | Median [s] | Range [s] |
|---|---|---|---|---|
| StarPU | `stf` | 64 | 22.38 | 22.09–22.93 |
| HPX | `async_void` | 64 | 22.44 | 22.30–22.59 |
| OpenMP | `task_domain` | 256 | 24.06 | 23.20–25.39 |
| TTG | `flow` | 256 | 24.73 | 24.28–27.36 |
| Julia Threads | `task_dataflow` | 256 | 26.17 | 26.04–26.29 |
| C++ standard | `loop_two` | 256 | 26.39 | 26.15–26.74 |
| Torcalia | `async_void_prio` | 256 | 27.45 | 25.62–29.07 |
| HPX, no placement | `async_future` | 256 | 27.82 | 27.77–27.97 |
| StarPU, no placement | `stf` | 256 | 35.03 | 29.31–37.49 |
| Reference | `plasma` | – | 29.31 | 28.49–30.29 |
| Reference | `lapacke` (ILP64) | – | 147.19 | 146.83–147.60 |

Only HPX and StarPU with placement reach their best time at 64 tiles. The runtimes without task placement need smaller tiles (256 per dimension) to come close. At 16–128 tiles and large N, their run times spread widely from run to run, because the kernels then work on memory of another NUMA domain (compare min and max in `combined.csv`).

## Gaps and caveats

- **C++ standard:**
  - Upstream runs its task variants only up to 128 tiles, so at 256 and 512 tiles they are `nan` in `samples.csv`.
  - `async_future` at 64 tiles failed in 31 of 39 runs, leaving 8 valid samples (median 527.8 s). This includes a rerun with one run per process. In the plots this point has a hollow marker. Every other point has 20 valid runs.
- **Julia Threads:**
  - `task_sync` at 512 tiles takes about 4000 s (2559–4468 s).
  - `task_async` at 512 tiles has outliers up to 967 s (median 125 s).
  - At N = 16384 with 128 tiles, `task_sync` and `task_async` take about 70 s, against 6–10 s at N = 32768. This was not investigated.
- **Not measured:** other thread counts, more than one node, oneMKL, the LLVM OpenMP build, the multi-process Torcalia variant.
