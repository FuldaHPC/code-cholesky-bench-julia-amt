#!/usr/bin/env python3
"""Figures of the Otus run from combined.csv (one node, 192 cores); same plots and style as results/lichtenberg/plot.py.

Usage: python3 plot.py [directory with combined.csv, default: the directory of this script]
  tiles_variants.png  N = 65536, run time over tiles per dimension, one line per variant
  size_variants.png   every variant over N (time and TFlop/s) at each tile count with a size sweep, dashed = loop variants
  best_tiles.png, best_size.png             fastest variant per runtime over tiles (N = 65536) and over N
  best_task_*.png, best_loop_*.png          the same, task variants only / loop variants only
Hollow markers: fewer than 20 valid repetitions. Missing points stay missing.
"""
import csv, math, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

run = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent)
MACHINE = sys.argv[2] if len(sys.argv) > 2 else "Otus"
N, THREADS, FULL, DPI = 65536, int(sys.argv[3]) if len(sys.argv) > 3 else 192, 20, 130
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = "os^Dvp<>"
INK, INK2, GRID = "#1a1a1a", "#555555", "#e3e3e3"
# runtime -> (label, color slot, line style); the runs without placement share the color of their runtime, dashed
RT = {"openmp": ("OpenMP", 0, "-"), "hpx": ("HPX", 1, "-"), "hpxnone": ("HPX (no placement)", 1, "--"),
      "starpu": ("StarPU", 2, "-"), "starpunone": ("StarPU (no placement)", 2, "--"), "ttg": ("TTG", 3, "-"),
      "cppstd": ("C++ std", 4, "-"), "torcalia": ("Torcalia", 5, "-"), "juliathreads": ("Julia Threads", 6, "-")}

data = {}  # (impl, mode) -> {(tiles, N): (median, samples)}
for r in csv.DictReader(open(run / "combined.csv")):
    v = float(r["seconds_median"])
    if math.isfinite(v) and v > 0:
        data.setdefault((r["impl"], r["mode"]), {})[(int(r["n_tiles"]), int(r["problem_size"]))] = (v, int(r["loops"]))
# lapacke comes from the upstream default build (ILP64 OpenBLAS, series referenceilp64) when it exists; the campaign's PLASMA build links
# the LP64 OpenBLAS, whose row-major LAPACKE crashes from N = 46341 (its lapacke rows stay in combined.csv)
if ("referenceilp64", "lapacke") in data:
    data[("reference", "lapacke")] = data.pop(("referenceilp64", "lapacke"))
modes = {}
# tile counts with a size sweep (at least 3 problem sizes), drawn in the size figures
sizes_at = {}
for (impl, mode), pts in data.items():
    for (t, s) in pts:
        sizes_at.setdefault(t, set()).add(s)
SIZE_TILES = sorted(t for t, ss in sizes_at.items() if len(ss) >= 3 and t > 1)
for impl, mode in sorted(data):
    modes.setdefault(impl, []).append(mode)

def style(ax, xlabel, ylabel, logy=True):
    ax.set_xscale("log", base=2)
    ax.get_xaxis().set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}")); ax.xaxis.set_minor_locator(NullLocator())
    if logy:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(xlabel, color=INK2); ax.set_ylabel(ylabel, color=INK2)
    ax.grid(True, color=GRID, lw=0.6); [ax.spines[s].set_visible(False) for s in ("top", "right")]
    ax.tick_params(colors=INK2)

def line(ax, points, color, marker, ls, label, y=lambda x, v: v):
    """points: {x: (median, samples)}; hollow markers where samples < FULL"""
    if not points:
        return
    xs = sorted(points)
    ys = [y(x, points[x][0]) for x in xs]
    ax.plot(xs, ys, color=color, ls=ls, lw=2, label=label, zorder=2)
    for x, yy in zip(xs, ys):
        full = points[x][1] >= FULL
        ax.plot([x], [yy], marker=marker, ms=6, color=color, mfc=color if full else "white", mec=color if not full else "white",
                mew=1.4 if not full else 1, ls="none", zorder=3)

def is_task(mode):
    return not mode.startswith(("loop_", "for_", "forkjoin_"))

def best(impl, select, keep=lambda m: True):
    out = {}
    for m in filter(keep, modes.get(impl, [])):
        for key, (v, n) in data[(impl, m)].items():
            x = select(key)
            if x is not None and (x not in out or v < out[x][0]):
                out[x] = (v, n)
    return out

reference = {m: data[("reference", m)].get((1, N)) for m in modes.get("reference", [])}
note = f"median of up to {FULL} repetitions; hollow marker = fewer valid repetitions"

# 1) every variant over tiles, one panel per runtime
impls = [i for i in RT if i in modes]
cols = min(3, len(impls)); rows = math.ceil(len(impls) / cols)
fig, axes = plt.subplots(rows, cols, figsize=(5.2 * max(cols, 2), 4.0 * rows), sharex=True, sharey=True, squeeze=False)
for ax, impl in zip(axes.flat, impls):
    for i, m in enumerate(modes[impl]):
        line(ax, {t: p for (t, s), p in data[(impl, m)].items() if s == N}, SLOTS[i % 8], MARKERS[i % 8], "-", m)
    for m, p in reference.items():
        if p:
            ax.axhline(p[0], color=INK2, ls=":" if m == "plasma" else "-.", lw=1, label=f"reference {m}")
    style(ax, "tiles per dimension", "time [s]")
    ax.set_title(RT[impl][0], loc="left", color=INK, fontweight="bold")
    ax.legend(fontsize=7, frameon=False, ncol=2)
for ax in list(axes.flat)[len(impls):]:
    ax.set_visible(False)
fig.suptitle(f"Cholesky N = {N}, one {MACHINE} node ({THREADS} cores): all variants", x=0.01, ha="left", color=INK, fontweight="bold")
fig.text(0.01, 0.005, note, color=INK2, fontsize=8)
fig.tight_layout(rect=(0, 0.02, 1, 0.97)); fig.savefig(run / "tiles_variants.png", dpi=DPI); plt.close(fig)

# 1b) every variant over N at each size-sweep tile count (time and TFlop/s), one row of panels per runtime and tile count
nt = len(SIZE_TILES)
fig, axes = plt.subplots(nt * len(impls), 2, figsize=(13, 4.75 * nt * len(impls)), squeeze=False)
for k, impl in enumerate(impls):
    for row, T in enumerate(SIZE_TILES):
        for col in (0, 1):
            ax = axes[nt * k + row, col]
            for i, m in enumerate(modes[impl]):
                line(ax, {s: p for (t, s), p in data[(impl, m)].items() if t == T}, SLOTS[i % 8], MARKERS[i % 8], "-" if is_task(m) else "--", m,
                     (lambda n, v: v) if col == 0 else (lambda n, v: n ** 3 / 3 / v / 1e12))
            style(ax, f"problem size N (tile edge N/{T})", "time [s]" if col == 0 else "TFlop/s", logy=(col == 0))
            ax.set_title(f"{RT[impl][0]}, {T} tiles per dimension" + ("" if col == 0 else ": performance"), loc="left", color=INK, fontweight="bold")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=9)
fig.suptitle(f"Cholesky size scaling, one {MACHINE} node ({THREADS} cores): all variants (dashed = loop variants)", x=0.01, ha="left", color=INK, fontweight="bold")
fig.text(0.01, 0.09 / nt, note, color=INK2, fontsize=8)
fig.tight_layout(rect=(0, 0.12 / nt, 1, 1 - 0.06 / nt)); fig.savefig(run / "size_variants.png", dpi=DPI); plt.close(fig)

def best_figures(keep, tag, what):
    # 2) best variant per runtime over tiles
    fig, ax = plt.subplots(figsize=(8, 5.4))
    for k, impl in enumerate(impls):
        lab, slot, ls = RT[impl]
        line(ax, best(impl, lambda key: key[0] if key[1] == N else None, keep), SLOTS[slot], MARKERS[k % 8], ls, lab)
    for m, p in reference.items():
        if p:
            ax.axhline(p[0], color=INK2, ls=":" if m == "plasma" else "-.", lw=1, label=f"reference {m}")
    style(ax, "tiles per dimension", "time [s]")
    ax.set_title(f"Fastest {what} per runtime, N = {N}, {THREADS} cores", loc="left", color=INK, fontweight="bold")
    ax.legend(fontsize=8, frameon=False, ncol=2)
    fig.text(0.01, 0.005, note, color=INK2, fontsize=7)
    fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(run / f"best{tag}_tiles.png", dpi=DPI); plt.close(fig)

    # 3) best variant per runtime over N at each size-sweep tile count: time and TFlop/s
    nt = len(SIZE_TILES)
    fig, axes = plt.subplots(nt, 2, figsize=(13, 5 * nt), squeeze=False)
    for row, T in enumerate(SIZE_TILES):
        for col in (0, 1):
            ax = axes[row, col]
            for k, impl in enumerate(impls):
                lab, slot, ls = RT[impl]
                pts = best(impl, lambda key: key[1] if key[0] == T else None, keep)
                line(ax, pts, SLOTS[slot], MARKERS[k % 8], ls, lab, (lambda n, v: v) if col == 0 else (lambda n, v: n ** 3 / 3 / v / 1e12))
            for m in reference:
                pts = {s: p for (t, s), p in data[("reference", m)].items()}
                line(ax, pts, INK2, "x", ":" if m == "plasma" else "-.", f"reference {m}",
                     (lambda n, v: v) if col == 0 else (lambda n, v: n ** 3 / 3 / v / 1e12))
            style(ax, f"problem size N (tile edge N/{T})", "time [s]" if col == 0 else "TFlop/s", logy=(col == 0))
            ax.set_title(f"{T} tiles per dimension" + ("" if col == 0 else ": performance"), loc="left", color=INK, fontweight="bold")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle(f"Cholesky size scaling, fastest {what} per runtime, one {MACHINE} node ({THREADS} cores)", x=0.01, ha="left", color=INK, fontweight="bold")
    fig.text(0.01, 0.13 / nt, note, color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.16 / nt, 1, 1 - 0.06 / nt)); fig.savefig(run / f"best{tag}_size.png", dpi=DPI); plt.close(fig)

best_figures(lambda m: True, "", "variant")
best_figures(is_task, "_task", "task variant")
best_figures(lambda m: not is_task(m), "_loop", "loop variant")

for f in ("tiles_variants.png", "size_variants.png", "best_tiles.png", "best_size.png", "best_task_tiles.png", "best_task_size.png", "best_loop_tiles.png", "best_loop_size.png"):
    print(run / f)
# table: fastest variant per runtime at N = 65536
print(f"\nN = {N}: fastest variant per runtime (tiles, median s, repetitions)")
for impl in impls:
    cand = [(v, n, t, m) for m in modes[impl] for (t, s), (v, n) in data[(impl, m)].items() if s == N]
    if cand:
        v, n, t, m = min(cand)
        print(f"  {RT[impl][0]:24s} {m:18s} {t:4d} tiles {v:9.2f} s  ({n} runs)", end="")
        tc = [c for c in cand if is_task(c[3])]
        if tc and min(tc)[3] != m:
            v, n, t, m = min(tc); print(f"   fastest task: {m} {t} tiles {v:.2f} s ({n} runs)", end="")
        print()
