using LinearAlgebra: BLAS, tril

function cholesky_residual(problem_size, n_tiles, L)
    N = problem_size ÷ n_tiles

    # Make lower-triangular copies of every diagonal L tile up front
    L_diag = [tril(L[k, k]) for k in 1:n_tiles]
    Ltile(m, n) = m == n ? L_diag[m] : L[m, n]

    r_norm_sq = 0.0
    a_norm_sq = 0.0
    C = zeros(N, N)

    for m in 1:n_tiles, n in 1:m
        # Reconstruct (L L^T)_{m,n} = sum_{k=1}^{n} L_{m,k} * L_{n,k}^T
        fill!(C, 0.0)
        for k in 1:n
            BLAS.gemm!('N', 'T', 1.0, Ltile(m, k), Ltile(n, k), 1.0, C)
        end

        # Regenerate the original A tile
        A_tile = gen_tile(m - 1, n - 1, N, n_tiles)

        # An off-diagonal tile also stands for its unstored transpose, so it counts twice
        weight = m == n ? 1.0 : 2.0
        r_norm_sq += weight * sum(abs2, A_tile .- C)
        a_norm_sq += weight * sum(abs2, A_tile)
    end

    return a_norm_sq == 0.0 ? 0.0 : sqrt(r_norm_sq / a_norm_sq)
end
