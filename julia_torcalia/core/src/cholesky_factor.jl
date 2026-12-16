using Torcalia: Future, TaskPriority

# Torcalia searches the arguments of every task for futures, element by element. Tasks therefore get
# tile indices instead of tiles.
const tiles = Ref{Tiled_matrix}()
# Future of the last task that writes tile (m, n)
const ft_tiles = Ref{Matrix{Union{Nothing,Future}}}()

# The trailing arguments are the futures a task depends on
potrf_task(k, deps...) = potrf(tiles[][k, k])
trsm_task(m, k, deps...) = trsm(tiles[][k, k], tiles[][m, k])
syrk_task(m, k, deps...) = syrk(tiles[][m, m], tiles[][m, k])
gemm_task(m, n, k, deps...) = gemm(tiles[][m, k], tiles[][n, k], tiles[][m, n])

# Number of tasks that submit the trailing update in parallel
const SUBMITTERS = 8

###########################################################################
# Asynchronous variants

# Priority of an operation of step k on column n: the panel first, then the next panel
function priority(n, k, use_priorities)
    use_priorities || return TaskPriority.low  # Torcalia's default
    n == k && return TaskPriority.high
    return n == k + 1 ? TaskPriority.medium : TaskPriority.low
end

function submit_panel(k, n_tiles, use_priorities = false)
    ft = ft_tiles[]
    prio = priority(k, k, use_priorities)
    # POTRF: Compute Cholesky factor L
    ft[k, k] = Torcalia.submit(potrf_task, k, ft[k, k]; priority = prio)
    for m in (k + 1):n_tiles
        # TRSM: Solve X * L^T = A
        ft[m, k] = Torcalia.submit(trsm_task, m, k, ft[k, k], ft[m, k]; priority = prio)
    end
end

function submit_updates(rows, k, use_priorities = false)
    ft = ft_tiles[]
    for m in rows
        # SYRK: A = A - B * B^T
        prio = priority(m, k, use_priorities)
        ft[m, m] = Torcalia.submit(syrk_task, m, k, ft[m, k], ft[m, m]; priority = prio)
        for n in (k + 1):(m - 1)
            # GEMM: C = C - A * B^T
            prio = priority(n, k, use_priorities)
            ft[m, n] = Torcalia.submit(gemm_task, m, n, k, ft[m, k], ft[n, k], ft[m, n]; priority = prio)
        end
    end
end

function async_void(n_tiles, use_priorities = false)
    ft_tiles[] = fill(nothing, n_tiles, n_tiles)
    for k in 1:n_tiles
        submit_panel(k, n_tiles, use_priorities)
        submit_updates((k + 1):n_tiles, k, use_priorities)
    end
    Torcalia.wait(ft_tiles[][n_tiles, n_tiles])
end

async_void_prio(n_tiles) = async_void(n_tiles, true)

# Same task graph as async_void, the trailing updates are submitted by several tasks
function async_void_par(n_tiles, use_priorities = false)
    ft_tiles[] = fill(nothing, n_tiles, n_tiles)
    for k in 1:n_tiles
        submit_panel(k, n_tiles, use_priorities)
        # Wait until the updates are submitted, not until they are finished
        Torcalia.wait(Future[
            Torcalia.submit(submit_updates, (k + s):SUBMITTERS:n_tiles, k, use_priorities) for s in 1:min(SUBMITTERS, n_tiles - k)])
    end
    Torcalia.wait(ft_tiles[][n_tiles, n_tiles])
end

###########################################################################
# Synchronous variant

function sync_updates(rows, k)
    for m in rows
        # SYRK: A = A - B * B^T
        Torcalia.submit(syrk_task, m, k)
        for n in (k + 1):(m - 1)
            # GEMM: C = C - A * B^T
            Torcalia.submit(gemm_task, m, n, k)
        end
    end
    Torcalia.wait()
end

function sync_future(n_tiles)
    for k in 1:n_tiles
        # POTRF: Compute Cholesky factor L
        potrf_task(k)
        for m in (k + 1):n_tiles
            # TRSM: Solve X * L^T = A
            Torcalia.submit(trsm_task, m, k)
        end
        Torcalia.wait()
        for s in 1:min(SUBMITTERS, n_tiles - k)
            Torcalia.submit(sync_updates, (k + s):SUBMITTERS:n_tiles, k)
        end
        Torcalia.wait()
    end
end

###########################################################################
# Fork-join variants

# Entry p of the collapsed triangular (m, n) iteration space
function update_task(p, k)
    t = floor(Int, (sqrt(8.0 * p + 1.0) - 1.0) / 2.0)
    while t * (t + 1) ÷ 2 > p
        t -= 1
    end
    while (t + 1) * (t + 2) ÷ 2 <= p
        t += 1
    end
    m = k + 1 + t
    n = k + 1 + (p - t * (t + 1) ÷ 2)
    if n == m
        syrk_task(m, k)
    else
        gemm_task(m, n, k)
    end
end

function loop_flat(n_tiles)
    for k in 1:(n_tiles - 1)
        # POTRF: Compute Cholesky factor L
        potrf_task(k)
        # TRSM: Solve X * L^T = A
        Torcalia.map(trsm_task, (k + 1):n_tiles; args = (k,))
        # Collapsed trailing update, one chunk per worker
        r = n_tiles - k
        P = r * (r + 1) ÷ 2
        Torcalia.map(update_task, 0:(P - 1); args = (k,))
    end
    potrf_task(n_tiles)
end

# Row m of the trailing update: SYRK on the diagonal tile and GEMM on the tiles left of it
update_tile(n, m, k) = n == m ? syrk_task(m, k) : gemm_task(m, n, k)

# The outer loop runs over the rows, one row per chunk. The row itself runs sequentially.
function loop_one(n_tiles)
    for k in 1:(n_tiles - 1)
        # POTRF: Compute Cholesky factor L
        potrf_task(k)
        # TRSM: Solve X * L^T = A
        Torcalia.map(trsm_task, (k + 1):n_tiles; args = (k,))
        Torcalia.map(update_row, (k + 1):n_tiles; args = (k,), chunksize = 1)
    end
    potrf_task(n_tiles)
end

update_row(m, k) = foreach(n -> update_tile(n, m, k), (k + 1):m)

# Like loop_one, but the row is a parallel loop again
function loop_two(n_tiles)
    for k in 1:(n_tiles - 1)
        # POTRF: Compute Cholesky factor L
        potrf_task(k)
        # TRSM: Solve X * L^T = A
        Torcalia.map(trsm_task, (k + 1):n_tiles; args = (k,))
        Torcalia.map(update_row_par, (k + 1):n_tiles; args = (k,), chunksize = 1)
    end
    potrf_task(n_tiles)
end

update_row_par(m, k) = Torcalia.map(update_tile, (k + 1):m; args = (m, k))

const VARIANTS = Dict(
    "async_void" => async_void,
    "async_void_prio" => async_void_prio,
    "async_void_par" => async_void_par,
    "sync_future" => sync_future,
    "loop_one" => loop_one,
    "loop_two" => loop_two,
    "loop_flat" => loop_flat,
)

function right_looking_cholesky_tiled(variant, tiled_matrix)
    tiles[] = tiled_matrix
    VARIANTS[variant](size(tiled_matrix, 1))
end
