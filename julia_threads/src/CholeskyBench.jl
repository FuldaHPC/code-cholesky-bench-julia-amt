module CholeskyBench

using LinearAlgebra

include("adapter_blas.jl")
include("tile_generation.jl")
include("cholesky_factor.jl")
include("validate.jl")

export gen_tiled_matrix, run_cholesky!, cholesky_residual, VARIANTS, set_compute!

# Timed region: factorization incl. task graph construction and final waits
function run_cholesky!(tiles::Matrix{Matrix{Float64}}, n_tiles::Int, mode::AbstractString)
    f = VARIANTS[mode]
    t0 = time_ns()
    f(tiles, n_tiles)
    return (time_ns() - t0) / 1e9
end

end # module
