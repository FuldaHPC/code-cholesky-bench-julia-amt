using LinearAlgebra

# DISABLE_COMPUTATION analog (--noop): kernels do nothing
const COMPUTE = Ref(true)
set_compute!(on::Bool) = (COMPUTE[] = on)

# BLAS level 3 operations
# POTRF: in-place Cholesky decomposition of A
potrf!(A::Matrix{Float64}) = (COMPUTE[] && LAPACK.potrf!('L', A); nothing)

# TRSM: A = A * L^-T
trsm!(L::Matrix{Float64}, A::Matrix{Float64}) =
    (COMPUTE[] && BLAS.trsm!('R', 'L', 'T', 'N', 1.0, L, A); nothing)

# SYRK: A = A - B * B^T
syrk!(A::Matrix{Float64}, B::Matrix{Float64}) =
    (COMPUTE[] && BLAS.syrk!('L', 'N', -1.0, B, 1.0, A); nothing)

# GEMM: C = C - A * B^T
gemm!(A::Matrix{Float64}, B::Matrix{Float64}, C::Matrix{Float64}) =
    (COMPUTE[] && BLAS.gemm!('N', 'T', -1.0, A, B, 1.0, C); nothing)
