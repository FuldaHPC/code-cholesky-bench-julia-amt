# Shared core of the Julia Threads benchmark. Layers, as in the C++ runtimes:
#   adapter_blas.jl     ~ core/src/adapter_cblas_fp64.cpp
#   tile_generation.jl  ~ core/src/tile_generation.cpp
#   cholesky_factor.jl  ~ core/src/cholesky_factor.cpp
#   validate.jl         ~ core/src/validate.cpp
#   run_cholesky!       ~ core/src/functions.cpp (timing wrapper)
module CholeskyBench

using LinearAlgebra

include("adapter_blas.jl")
include("tile_generation.jl")
include("cholesky_factor.jl")
include("validate.jl")

export gen_tiled_matrix, run_cholesky!, cholesky_residual, VARIANTS, set_compute!

# One factorization, wall-clock seconds. Timed: the factorization incl. task-graph construction and the
# final waits. Not timed: matrix generation and validation.
function run_cholesky!(tiles::Matrix{Matrix{Float64}}, n_tiles::Int, mode::AbstractString)
    f = VARIANTS[mode]
    t0 = time_ns()
    f(tiles, n_tiles)
    return (time_ns() - t0) / 1e9
end

end # module
