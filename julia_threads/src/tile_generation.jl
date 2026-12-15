using Random

# Tile (row, col), 0-based; seed = row * n_tiles + col
gen_tile(row::Int, col::Int, N::Int, n_tiles::Int) =
    gen_tile!(Matrix{Float64}(undef, N, N), row, col, N, n_tiles)

function gen_tile!(tile::Matrix{Float64}, row::Int, col::Int, N::Int, n_tiles::Int)
    rng = MersenneTwister(row * n_tiles + col)
    if row == col
        # Symmetric diagonal tile, global diagonal += problem_size (SPD)
        for i in 0:(N - 1), j in 0:i
            v = rand(rng)
            i == j && (v += N * n_tiles)
            tile[i + 1, j + 1] = v
            tile[j + 1, i + 1] = v
        end
    else
        rand!(rng, tile)
    end
    return tile
end

# Only the lower-triangular tiles (m >= n) are generated
function gen_tiled_matrix(problem_size::Int, n_tiles::Int)
    N = problem_size ÷ n_tiles
    tiles = Matrix{Matrix{Float64}}(undef, n_tiles, n_tiles)
    if !COMPUTE[]
        for m in 1:n_tiles, n in 1:m
            tiles[m, n] = Matrix{Float64}(undef, 0, 0)
        end
        return tiles
    end
    Threads.@threads :greedy for m in 1:n_tiles
        for n in 1:m
            tiles[m, n] = gen_tile(m - 1, n - 1, N, n_tiles)
        end
    end
    return tiles
end
