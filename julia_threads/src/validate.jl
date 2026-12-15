# Relative residual ||A - L L^T||_F / ||A||_F: A is regenerated tile by tile, L L^T is rebuilt blockwise

using LinearAlgebra

function cholesky_residual(problem_size::Int, n_tiles::Int, tiles::Matrix{Matrix{Float64}})
    N = problem_size ÷ n_tiles
    Ldiag = [tril(tiles[k, k]) for k in 1:n_tiles]
    Ltile(m, n) = m == n ? Ldiag[m] : tiles[m, n]

    r2 = 0.0
    a2 = 0.0
    C = Matrix{Float64}(undef, N, N)
    for m in 1:n_tiles, n in 1:m
        fill!(C, 0.0)
        for k in 1:n
            BLAS.gemm!('N', 'T', 1.0, Ltile(m, k), Ltile(n, k), 1.0, C)
        end
        A = gen_tile(m - 1, n - 1, N, n_tiles)
        tr = 0.0
        ta = 0.0
        @inbounds for idx in eachindex(A)
            d = A[idx] - C[idx]
            tr += d * d
            ta += A[idx]^2
        end
        w = m == n ? 1.0 : 2.0
        r2 += w * tr
        a2 += w * ta
    end
    return a2 == 0.0 ? 0.0 : sqrt(r2 / a2)
end
