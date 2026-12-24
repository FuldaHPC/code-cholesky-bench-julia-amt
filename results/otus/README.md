# Results: Otus, one node, 192 cores (December 2026)

HPX with task placement, measured on one node of the Otus cluster (Paderborn University, PC2) against the current OpenBLAS `develop`, with 20 repetitions per configuration. This is the first part of a re-run of the campaign of `results/lichtenberg` on Otus. The other runtimes follow once these results are confirmed.

## Why this run

The earlier Otus runs, with OpenBLAS 0.3.34, had two problems that came from the BLAS library and not from the runtimes:

- **Global lock in OpenBLAS 0.3.34.** Every BLAS call took a global lock to get a memory buffer, so concurrent tile kernels partly ran one after the other. Small `dgemm` calls at tile edge 32 take a path without a buffer and escaped the lock. This caused an unexpected dip in the run time at tile edge 32 and made small tiles look much slower than they are. The lock is gone in `develop`.
- **Zen 4/5 block sizes, OpenMathLib/OpenBLAS#6367.** New block sizes for Zen 4/5 made concurrent `dgemm`, `dtrsm` and `dsyrk` calls slower at large tiles (edge 512 and up). PR OpenMathLib/OpenBLAS#6383, merged on 2026-12-22, restores the old block sizes unless `OPENBLAS_EPYC_RESIZE` is set. Lichtenberg II (Intel) is not affected.

This run checks three things with the fixed library, with HPX as the first runtime:

1. Is the dip at tile edge 32 gone?
2. How much faster are the large tiles?
3. Do the run times spread as much as on Lichtenberg II? There, the runtimes without task placement varied by up to 37 % from run to run. A plausible cause is that the kernels worked on memory in another NUMA domain. The Otus node has only 2 NUMA domains instead of 4, and automatic NUMA balancing is off.

## Files

| File | Content |
|---|---|
| `samples.csv` | Every timed factorization: `runtime,variant,threads,problem_size,tile_size,n_tiles,seconds`. |
| `combined.csv` | Median, min and max per runtime, variant, N and tile count. `loops` is the number of valid samples. |
| `plot.py` | Draws the figures from `combined.csv` (`python3 plot.py`, needs matplotlib). Same plots and style as `results/lichtenberg/plot.py`, plus `size_variants.png` and the `best_loop_*` figures. |
| `tiles_variants.png` | N = 65536: every variant over the tile count. |
| `size_variants.png` | Every variant over N at each tile count that has a size sweep, as time and TFlop/s. Dashed lines are the loop variants. |
| `best_tiles.png`, `best_size.png` | Fastest variant over the tile count (N = 65536) and over N. |
| `best_task_*.png`, `best_loop_*.png` | Same, task variants only and loop variants only. |

The runtime name in the CSVs is `hpx`, which means HPX with `--placement=owner`.

## Setup

- **Node:** 2× AMD EPYC 9655 (Zen 5), 192 cores in 2 NUMA domains, about 770 GB, SMT off. Exclusive allocation. Transparent huge pages `always`, automatic NUMA balancing off (cluster defaults).
- **Software, all built with Spack 1.1.1:**
  - GCC 16.2.0.
  - OpenBLAS `develop` at `8416737` (2026-12-24, contains PR #6383), sequential (`threads=none`), LP64. `OPENBLAS_EPYC_RESIZE` is not set. OpenBLAS selects its Cooperlake kernels on this CPU.
  - HPX 2.0.0 with jemalloc, Boost 1.90.0, hwloc 2.13.0.
- **Source:** `hpx/` of branch `julia-dev-all`. Its sources are identical to upstream `main` `3e9fcc3` except for `compile.sh`, which is not used here. The binary was built with CMake in Release mode and `-DHPX_IGNORE_BOOST_COMPATIBILITY=ON`.
- **Runs:**
  - 192 threads: `--hpx:threads=192 --hpx:bind=compact --placement=owner`.
  - Each step is its own process, started with `srun --cpu-bind=cores`, with 20 repetitions.
  - Tile sweep: N = 65536 with 16 … 512 tiles per dimension.
  - Size sweep: N = 256 … 32768 with 16, 32, 64 and 128 tiles, as in the paper. N = 65536 comes from the tile sweep.
  - 16 tiles at N = 65536 hit the time limit of its step after 10 runs. A second process measures the other 10, and the samples are pooled (in progress).
- **Validation:** a separate build with validation enabled, run with 32 threads at N = 2048 with 16 and 64 tiles. All six variants gave identical residuals: 2.2e-16 with 16 tiles and 4.0e-16 with 64 tiles. The timing build does not validate.

## Results

### N = 65536

Median over 20 runs (16 tiles: 10 runs so far), in seconds. The difference between the fastest and the slowest run is 0–7 % for every point except `loop_flat` at 512 tiles (11 %).

| Variant | 16 tiles | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|
| `async_future` | 47.69 | 14.86 | 9.33 | **8.86** | 9.41 | 24.97 |
| `async_void` | 47.72 | 14.66 | 9.37 | **8.86** | 9.46 | 28.36 |
| `sync_future` | 60.80 | 20.03 | 11.88 | 9.85 | 9.63 | 22.11 |
| `loop_flat` | 61.90 | 20.60 | 12.42 | 10.11 | 9.92 | 14.27 |
| `loop_two` | 64.43 | 26.87 | 19.11 | 15.56 | 10.85 | 13.61 |
| `loop_one` | 236.65 | 115.65 | 60.32 | 32.50 | 19.56 | 18.64 |

- The fastest variants are `async_future` and `async_void` at 128 tiles, 8.86 s or 10.6 TFlop/s. Between 64 and 256 tiles they stay within 7 % of that.
- At 512 tiles (edge 128), the order turns around. The future-based variants become 2.7–3× slower than at 128 tiles, while the loop variants stay at about 14 s. The cause was not investigated.
- Against the earlier Otus run with OpenBLAS 0.3.34 (not in this folder), `async_future` is about as fast at 64 tiles (9.45 → 9.33 s), 5 % faster at 128 tiles (9.32 → 8.86 s) and 3× faster at 256 tiles (28.2 → 9.4 s).

### Size sweep

- **The dip at tile edge 32 is gone.** All curves are smooth over N. This holds at N = 2048 with 64 tiles and at N = 4096 with 128 tiles, which are the edge-32 points.
- **N = 32768 with 64 tiles (edge 512)** takes 1.27 s with `async_future`. That is 1.40 s with OpenBLAS 0.3.34 and 1.61 s with `develop` `e4a2fad` before PR #6383.
- **Best tile count over N.** Fastest variant per N and tile count, median in seconds:

| N | 16 tiles | 32 | 64 | 128 |
|---|---|---|---|---|
| 256 | **0.0007** | 0.0039 | 0.0095 | 0.028 |
| 1024 | **0.0016** | 0.0043 | 0.011 | 0.029 |
| 4096 | 0.028 | **0.012** | 0.029 | 0.054 |
| 8192 | 0.156 | 0.062 | **0.036** | 0.122 |
| 16384 | 0.90 | 0.35 | **0.20** | 0.32 |
| 32768 | 5.77 | 2.16 | 1.27 | **1.24** |
| 65536 | 47.7 | 14.7 | 9.33 | **8.86** |

  As in the paper, the best tile count grows with N: 16 tiles up to N = 1024, 32 tiles at N = 4096, 64 tiles at N = 8192 and 16384, and 64 or 128 tiles from N = 32768 on.
- **Small N:** at 16 and 32 tiles the future-based variants are fastest at every N except N = 256 with 32 tiles (`loop_one`). At 64 and 128 tiles the loop variants are fastest up to N = 4096 and N = 16384. The future-based variants have a floor of about 0.04 s at 64 tiles and 0.35–0.45 s at 128 tiles, so at these sizes the 64- and 128-tile curves show the cost of the runtime per task.

### Spread and NUMA

With task placement, the difference between the fastest and the slowest of the 20 runs is small where the kernels dominate. At N = 32768 and 65536 the typical value is 2 % and the largest 12 %. At N ≤ 16384, where one factorization takes well under a millisecond to a few tenths of a second, single slow runs are common. The typical spread there is 5–34 %. Single runs can take several times the median: at N = 256 with 16 tiles, one run of `async_future` took about 11 times the median of 0.7 ms. The medians are not affected much, but compare small-N points only by their medians. At large N, the spread of 35–37 % seen on Lichtenberg II without task placement does not occur on Otus with placement. Without task placement, this run did not measure HPX on the new library. In the earlier Otus run with 0.3.34, HPX without placement was only 1.14× slower at 64 tiles and 1.34× slower at 128 tiles, and spread by at most 7 %. On Lichtenberg II it was 10.9× and 3.2× slower. The two machines differ in the number of NUMA domains (2 against 4) and in automatic NUMA balancing (off against on). Which of the two causes the difference was not measured.

## What is missing compared to the original paper

The original paper (arXiv 2606.11937) measured one 128-core AMD Zen 2 node with OpenMP and HPX.

| Experiment in the paper | This folder | Missing |
|---|---|---|
| Tile sweep at N = 2^16, 4 … 1024 tiles, OpenMP and HPX, with LAPACKE on a threaded OpenBLAS and PLASMA as reference lines | HPX, 16 … 512 tiles | 4, 8 and 1024 tiles; OpenMP; both reference lines |
| Size sweep, N = 2^8 … 2^16 at 16, 32, 64 and 128 tiles | HPX, complete | OpenMP |
| Task overhead: the same runs with every BLAS call replaced by a no-op (`DISABLE_COMPUTATION`) | – | all |
| OpenMP with GCC against LLVM | – | all |

Also not measured: HPX without task placement on the new OpenBLAS, the runtimes added in this fork (StarPU, TTG, C++ standard, Torcalia, Julia Threads), other thread counts, and more than one node.

**In progress (2026-12-24):** the second 10 runs of 16 tiles at N = 65536. Until they are added, this point has 10 runs and a hollow marker in the figures.
