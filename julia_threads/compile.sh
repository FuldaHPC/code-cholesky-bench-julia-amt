#!/bin/bash
# Usage: compile.sh
#
# Prepares the Julia Threads benchmark: instantiates the Julia environment (there is nothing to compile; Julia
# compiles on first use). Julia >= 1.12 is required.
#
# BLAS: like the C++ runtimes, the tiled kernels must run on a sequential OpenBLAS. Julia reaches it through
# libblastrampoline, which needs an ILP64 build with symbol suffix 64_. With Spack:
#   spack install openblas@0.3.28 %gcc@14.2.0 threads=none +ilp64 symbol_suffix=64_
# and point CHOLESKY_BLAS_LIB at its libopenblas (see README). Without it Julia's bundled OpenBLAS is used.
################################################################################
set -e

if command -v spack &>/dev/null; then
  echo "Spack command found. Loading Julia."
  spack load julia 2>/dev/null || echo "No Spack julia found; relying on julia in PATH."
fi

command -v julia &>/dev/null || { echo "Error: julia not found in PATH." >&2; exit 1; }
julia --project=. -e 'VERSION >= v"1.12" || error("Julia >= 1.12 required, found $VERSION"); import Pkg; Pkg.instantiate()'

# Example
# CHOLESKY_BLAS_LIB=/path/to/libopenblas64_.so julia --project=. -t 8 main.jl \
#   --loop 1 --size_start 2048 --size_stop 2048 --tiles_start 16 --tiles_stop 16 --validate
