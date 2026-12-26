# Results: Otus, one node, 192 cores (December 2026)

Every runtime of branch `julia-dev-all` was measured on one node of the Otus cluster (Paderborn University, PC2) against OpenBLAS `develop`, with 20 repetitions per configuration. HPX and StarPU ran with task placement. A similar campaign on an Intel machine is in `results/lichtenberg`.

## Files

| File | Content |
|---|---|
| `samples.csv` | Every timed factorization: `runtime,variant,threads,problem_size,tile_size,n_tiles,seconds`. Skipped runs are `nan`. |
| `combined.csv` | Median, min and max per runtime, variant, N and tile count, over the finite samples. `loops` is the number of valid samples. |
| `plot.py` | Draws the figures from `combined.csv` (`python3 plot.py`, needs matplotlib). |
| `tiles_variants.png` | N = 65536: every variant of every runtime over the tile count. |
| `size_variants.png` | Every variant over N, one row per runtime and one column per tile count. Dashed lines are the loop variants. |
| `best_tiles.png`, `best_size.png` | Fastest variant of every runtime over the tile count (N = 65536) and over N, the latter as time and TFlop/s. |
| `best_task_*.png`, `best_loop_*.png` | Same, task variants only and loop variants only (`loop_*`, `for_*`, `forkjoin_*`). |

The runtime names in the CSVs are `openmp`, `hpx` (with `--placement=owner`), `starpu` (with `--placement owner`), `ttg`, `cppstd` (C++ standard), `torcalia` and `juliathreads`. There are three reference series:

| Series | What it is | In the figures |
|---|---|---|
| `reference` | PLASMA | "reference plasma" |
| `referenceilp64` | The `lapacke` mode as upstream builds it, against an ILP64 OpenBLAS | not drawn |
| `referencecol` | The same call without LAPACKE's serial copy of the matrix, see [References](#references) | "reference lapacke, no copy" |

## Setup

- **Node:** 2× AMD EPYC 9655 (Zen 5), 192 cores in 2 NUMA domains, about 770 GB, SMT off. Exclusive allocation. Transparent huge pages `always`, automatic NUMA balancing off (cluster defaults).
- **BLAS:** OpenBLAS `develop` at `8416737` (2026-12-24) for all runtimes: sequential (`threads=none`) for the tiled runtimes and `threads=openmp` for the references. This is newer than the commit `e4a2fad` that the `compile.sh` scripts pin, see [Why this OpenBLAS version](#why-this-openblas-version).
- **Software, built with Spack 1.1.1 unless noted:**
  - GCC 16.2.0.
  - HPX 2.0.0 with jemalloc, Boost 1.90.0, hwloc 2.13.0.
  - StarPU 1.4.12, scheduler `lws`.
  - TTG 1.0.0 with Open MPI 5.0.10 and Boost 1.90.0.
  - TBB 2021.12.0 (C++ standard).
  - PLASMA 24.8.7.
  - Julia 1.13.5, the official binary from julialang.org, with an ILP64 build of the same OpenBLAS commit (GCC 14.2.0).
  - Torcalia.jl 1.0.0.
- **Source:** `004b600`. Since then, only the READMEs, `compile.sh` and the CI files of the two Julia runtimes have changed, not the code. The C++ binaries were built with CMake in Release mode, without `compile.sh`.
- **Runs:**
  - 192 threads.
  - Tile sweep: N = 65536 with 16 … 512 tiles per dimension.
  - Size sweep: N = 256 … 32768 with 16, 32, 64 and 128 tiles, as in the paper. N = 65536 comes from the tile sweep.
  - Each step is its own process, started with `srun --cpu-bind=cores`.
  - Runtime settings follow each directory's `run.sh`:
    - OpenMP: `OMP_PROC_BIND=spread,close OMP_PLACES=numa_domains`, `OMP_MAX_TASK_PRIORITY=16`.
    - HPX: `--hpx:bind=compact`.
    - StarPU: one thread fewer for workers, so its threads column says 191.
    - References: `numactl --interleave=all`.
  - Torcalia and Julia Threads run their task variants in separate processes. Some of the longest steps were split into several processes, and their samples are pooled.
- **Validation:** each runtime had a separate build with validation enabled, run at N = 2048 with 16 and 64 tiles. All residuals were 1.9e-16 … 4.0e-16. The timing builds do not validate.

## Results at N = 65536

Fastest variant of every runtime. Median over 20 runs; the range is min–max.

| Runtime | Variant | Tiles | Median [s] | Range [s] | TFlop/s |
|---|---|---|---|---|---|
| StarPU | `stf` | 128 | 8.69 | 8.64–8.90 | 10.8 |
| TTG | `flow` | 128 | 8.71 | 8.66–8.89 | 10.8 |
| Torcalia | `async_void_prio` | 128 | 8.80 | 8.73–8.84 | 10.7 |
| HPX | `async_future` | 128 | 8.86 | 8.83–8.88 | 10.6 |
| Julia Threads | `task_dataflow` | 128 | 8.88 | 8.85–9.01 | 10.6 |
| OpenMP | `task_prio` | 128 | 8.99 | 8.92–9.16 | 10.4 |
| C++ standard | `loop_two` | 256 | 9.59 | 9.57–9.61 | 9.8 |
| *Reference: PLASMA* | `plasma` | – | 9.23 | 9.05–9.31 | 10.2 |
| *Reference: LAPACKE, no copy* | `lapacke` | – | 11.77 | 11.38–11.99 | 8.0 |
| *Reference: LAPACKE, upstream's call* | `lapacke` | – | 71.28 | 71.03–73.14 | 1.3 |

- **The best times of the first six runtimes are within 3.5 %.** The runtimes ran on different nodes of the same type, so differences of 1–2 % are not a reliable ranking.
- C++ standard is the only runtime whose best variant is a loop. Its task variants start one thread per tile operation (`std::async`).

Fastest variant at each tile count, median in seconds:

| Runtime | 16 tiles | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|
| StarPU | 34.50 | 12.63 | 9.16 | **8.69** | 22.58 | 171.5 |
| TTG | 33.79 | 12.51 | 9.15 | **8.71** | 9.12 | 13.62 |
| Torcalia | 33.64 | 12.62 | 8.99 | **8.80** | 11.69 | 19.06 |
| HPX | 47.48 | 14.66 | 9.33 | **8.86** | 9.41 | 13.61 |
| Julia Threads | 30.73 | 12.44 | 9.11 | **8.88** | 10.21 | 14.94 |
| OpenMP | 31.71 | 12.36 | 9.25 | **8.99** | 10.22 | 13.41 |
| C++ standard | 32.64 | 14.39 | 11.30 | 10.09 | **9.59** | 13.13 |

- **128 tiles** are best for every runtime except C++ standard. With 64 tiles they lose 2–5 %. TTG and HPX also lose only 5–6 % with 256 tiles.
- **16 tiles:** HPX takes 1.4–1.6 times as long as the others here. The cause was not investigated.
- **512 tiles** (tile edge 128): the cost per task dominates. Loop variants are fastest for every runtime except TTG and StarPU, which have none. TTG's `flow` still takes only 13.6 s. The task variants of the others take 16 s (Julia Threads `task_dataflow`), 22–28 s (HPX), 71–99 s (Torcalia), 110–484 s (OpenMP) and 172–174 s (StarPU).

## Size sweep

Fastest variant and tile count (16 … 128) for each N, median in seconds with the tile count in brackets:

| N | StarPU | TTG | Torcalia | HPX | Julia Threads | OpenMP | C++ standard |
|---|---|---|---|---|---|---|---|
| 256 | 0.0054 (16) | 0.0007 (16) | **0.0004** (16) | 0.0007 (16) | 0.0022 (16) | 0.0005 (16) | 0.0005 (16) |
| 1024 | 0.0057 (16) | 0.0014 (16) | 0.0018 (16) | 0.0016 (16) | 0.0026 (16) | **0.0012** (16) | 0.0016 (16) |
| 4096 | 0.023 (16) | **0.0124** (32) | 0.0175 (16) | **0.0124** (32) | 0.0132 (32) | 0.0135 (64) | 0.0159 (32) |
| 8192 | 0.067 (32) | 0.053 (64) | 0.056 (32) | **0.036** (64) | 0.051 (32) | 0.070 (128) | 0.074 (64) |
| 16384 | 0.332 (32) | 0.203 (64) | 0.263 (64) | **0.196** (64) | 0.235 (64) | 0.297 (128) | 0.340 (64) |
| 32768 | 1.28 (64) | **1.21** (128) | 1.24 (64) | 1.24 (128) | 1.27 (64) | 1.31 (64) | 1.48 (128) |

As in the paper, the best tile count grows with N: 16 tiles for the smallest matrices, 64 or 128 tiles from N = 32768 on.

**Cost of the tasks.** At N = 256 the tiles are so small that the run time is almost only runtime overhead. Fastest task variant at N = 256, median in milliseconds:

| Runtime | 16 tiles (816 tasks) | 32 (5,984) | 64 (45,760) | 128 (357,760) |
|---|---|---|---|---|
| TTG | 0.7 | 4.4 | 22 | 89 |
| HPX | 0.7 | 4.3 | 39 | 322 |
| Julia Threads | 2.2 | 14 | 78 | 393 |
| Torcalia | 1.5 | 11 | 77 | 877 |
| StarPU | 5.4 | 40 | 312 | 2,585 |
| OpenMP | 14 | 59 | 378 | 2,778 |
| C++ standard | 14 | 94 | 722 | 5,522 |

These are normal runs with tiny kernels, not runs without computation.

## References

- **PLASMA** takes 9.23 s at N = 65536. The best variants of six runtimes are 3–6 % faster.
- **LAPACKE with upstream's call** takes 71.3 s. Upstream calls `LAPACKE_dpotrf` with `LAPACK_ROW_MAJOR` and `'L'`. LAPACKE then transposes the whole matrix before and after the factorization, in a serial loop.
- **LAPACKE without the copy** takes 11.8 s. The matrix is symmetric, so `LAPACK_COL_MAJOR` with `'U'` reads the same memory and leaves the same factor in the same place, without a copy. This was a test build with this one line changed. The change is not in the source of this repository.

## Notes on the comparison

### LAPACKE copies the diagonal tile

The C++ runtimes factorize the diagonal tiles with the same row-major LAPACKE call, so every `potrf` task includes a serial copy of its tile. The Julia runtimes store the tiles column by column and do not need the copy.

A separate test with HPX `async_void` (4–10 runs, not in this folder) compared both calls. Without the copy, HPX was 6.5 % faster at N = 65536 with 16 tiles, less than 1 % faster at 32 and 64 tiles, and equally fast at 128 tiles. For N = 8192 and 16384 with 16 and 32 tiles it was 12–14 % faster. The best HPX time at N = 65536 is therefore not affected, but at few tiles the Julia runtimes have an advantage over the C++ runtimes that does not come from the runtime. The other C++ runtimes were not tested.

### Torcalia submits with several tasks

In `async_void_par` and `sync_future`, 8 tasks submit the trailing updates in parallel. The task graph is the same as in the other variants. `async_void` and `async_void_prio` submit from one thread, and `async_void_prio` is the fastest Torcalia variant at N = 65536 with up to 128 tiles.

### Julia needs version 1.13

A first run with Julia 1.12.6 was discarded for both Julia runtimes. Up to 1.12, every `Threads.@spawn` wakes all sleeping threads one after another. With 192 threads an empty task took about 320 µs, against 4 µs with 1.13.5. At N = 65536 with 128 tiles, `task_sync` of Julia Threads took 107 s instead of 9.85 s. Torcalia's best time at N = 65536 changed by only 1 %. The Julia Threads results in `results/lichtenberg` were still measured with 1.12.6.

### Spread

At N ≥ 32768, the typical difference between the fastest and the slowest of the 20 runs is 2–4 %, also for the runtimes without task placement. On Lichtenberg II, which has 4 NUMA domains instead of 2 and automatic NUMA balancing on, runtimes without placement varied much more. The largest exceptions on Otus are:

- **Julia Threads `task_async`** is not stable with 64 tiles or more. At N = 65536 it took 11–73 s with 64 tiles and 14–88 s with 128 tiles. The cause was not investigated.
- **OpenMP task variants** vary by up to a factor of 2.8 at N = 32768 with 128 tiles and at N = 65536 with 256 tiles.
- **Torcalia** varies by up to 71 % at 256 and 512 tiles.

At small N, single slow runs are common, so compare small-N points only by their medians.

## Why this OpenBLAS version

- **Global lock.** In OpenBLAS 0.3.34, every BLAS call takes a global lock to get a memory buffer, so concurrent tile kernels partly run one after the other. The lock is gone in `develop`.
- **Zen 4/5 block sizes, OpenMathLib/OpenBLAS#6367.** New block sizes for Zen 4/5 made concurrent `dgemm`, `dtrsm` and `dsyrk` calls slower at large tiles (edge 512 and up). PR OpenMathLib/OpenBLAS#6383, merged on 2026-12-22, restores the old block sizes unless `OPENBLAS_EPYC_RESIZE` is set. The pinned commit `e4a2fad` does not contain this PR. Lichtenberg II (Intel) is not affected.

HPX `async_future` with the three versions, median in seconds. The runs with the older versions are not in this folder:

| N, tiles | 0.3.34 | `e4a2fad` | `8416737` (this run) |
|---|---|---|---|
| 32768, 64 | 1.40 | 1.61 | 1.27 |
| 65536, 64 | 9.45 | – | 9.33 |
| 65536, 128 | 9.32 | – | 8.86 |
| 65536, 256 | 28.2 | – | 9.41 |

With 0.3.34, the HPX curves had a dip at tile edge 32, because small `dgemm` calls take a path without a buffer and escape the lock. The dip is gone.

## What is missing

The original paper (arXiv 2606.11937) measured one 128-core AMD Zen 2 node with OpenMP and HPX.

| Experiment in the paper | This folder | Missing |
|---|---|---|
| Tile sweep at N = 2^16, 4 … 1024 tiles, OpenMP and HPX, with LAPACKE on a threaded OpenBLAS and PLASMA as reference lines | 16 … 512 tiles, all runtimes, both references | 4, 8 and 1024 tiles |
| Size sweep, N = 2^8 … 2^16 at 16, 32, 64 and 128 tiles | complete, all runtimes | – |
| Task overhead: the same runs with every BLAS call replaced by a no-op (`DISABLE_COMPUTATION`) | – | all |
| OpenMP with GCC against LLVM | – | all |

Also missing:

- **C++ standard:** upstream runs the task variants only up to 128 tiles, so at 256 and 512 tiles they are `nan` in `samples.csv`.
- **Julia Threads:** `task_sync` and `task_async` at 512 tiles.
- **Not measured:** HPX and StarPU without task placement, other thread counts, more than one node, oneMKL.
