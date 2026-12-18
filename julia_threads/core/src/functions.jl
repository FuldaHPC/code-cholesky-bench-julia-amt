function cholesky(tiled_matrix, variant)
    start = time_ns()
    ###########################################################################
    # Launch Cholesky decomposition: K = L * L^T
    right_looking_cholesky_tiled(variant, tiled_matrix)
    ###########################################################################
    stop = time_ns()
    return (stop - start) / 1e9
end
