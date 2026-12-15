# Tile kernels over BLAS/LAPACK (counterpart of core/src/adapter_cblas_fp64.cpp).
# Tiles are column-major Matrix{Float64}, lower-triangular convention. BLAS is sequential
# (parallelism is at the tile level only); main.jl sets BLAS.set_num_threads(1).

using LinearAlgebra

# --noop analog of DISABLE_COMPUTATION: the kernels return immediately and no tile data is
# generated, so only the loops / task graph remain.
const COMPUTE = Ref(true)
set_compute!(on::Bool) = (COMPUTE[] = on)

# POTRF with the recursive LAPACK driver dpotrf2, as the C++ runtimes (LAPACKE_dpotrf2). Not
# LAPACK.potrf!, which is the blocked dpotrf and ~2.5x faster on a 256 tile. Called through
# libblastrampoline with the ILP64 symbol.
function potrf!(A::Matrix{Float64})
    COMPUTE[] || return nothing
    n = size(A, 1)
    info = Ref{Int64}(0)
    ccall((:dpotrf2_64_, BLAS.libblastrampoline), Cvoid,
          (Ref{UInt8}, Ref{Int64}, Ptr{Float64}, Ref{Int64}, Ref{Int64}, Clong),
          'L', n, A, max(1, n), info, 1)
    info[] == 0 || error("dpotrf2 failed with info=$(info[])")
    return nothing
end

# A := A * L^-T
trsm!(L::Matrix{Float64}, A::Matrix{Float64}) =
    (COMPUTE[] && BLAS.trsm!('R', 'L', 'T', 'N', 1.0, L, A); nothing)

# A := A - B * B' (lower triangle)
syrk!(A::Matrix{Float64}, B::Matrix{Float64}) =
    (COMPUTE[] && BLAS.syrk!('L', 'N', -1.0, B, 1.0, A); nothing)

# C := C - A * B'
gemm!(A::Matrix{Float64}, B::Matrix{Float64}, C::Matrix{Float64}) =
    (COMPUTE[] && BLAS.gemm!('N', 'T', -1.0, A, B, 1.0, C); nothing)
