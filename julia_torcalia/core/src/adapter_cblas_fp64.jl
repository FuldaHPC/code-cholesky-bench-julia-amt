using LinearAlgebra: BLAS, LAPACK

# BLAS level 3 operations

function potrf(A)
    DISABLE_COMPUTATION && return nothing
    # POTRF: in-place Cholesky decomposition of A
    _, info = LAPACK.potrf!('L', A)
    info == 0 || println(stderr, "dpotrf failed: info=$info (tile not positive definite)")
    return nothing
end

function trsm(L, A)
    DISABLE_COMPUTATION && return nothing
    # TRSM: in-place solve X * L^T = A where L lower triangular
    BLAS.trsm!('R', 'L', 'T', 'N', 1.0, L, A)
    return nothing
end

function syrk(A, B)
    DISABLE_COMPUTATION && return nothing
    # SYRK: A = A - B * B^T
    BLAS.syrk!('L', 'N', -1.0, B, 1.0, A)
    return nothing
end

function gemm(A, B, C)
    DISABLE_COMPUTATION && return nothing
    # GEMM: C = C - A * B^T
    BLAS.gemm!('N', 'T', -1.0, A, B, 1.0, C)
    return nothing
end
