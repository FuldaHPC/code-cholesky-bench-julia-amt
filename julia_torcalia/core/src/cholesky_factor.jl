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

function async_future(n_tiles, use_priorities = false)
    ft_tiles[] = fill(nothing, n_tiles, n_tiles)
    for k in 1:n_tiles
        submit_panel(k, n_tiles, use_priorities)
        submit_updates((k + 1):n_tiles, k, use_priorities)
    end
    Torcalia.wait(ft_tiles[][n_tiles, n_tiles])
end

async_future_prio(n_tiles) = async_future(n_tiles, true)

# Same task graph as async_future, the trailing updates are submitted by several tasks
function async_future_par(n_tiles, use_priorities = false)
    ft_tiles[] = fill(nothing, n_tiles, n_tiles)
    for k in 1:n_tiles
        submit_panel(k, n_tiles, use_priorities)
        # Wait until the updates are submitted, not until they are finished
        Torcalia.wait(Future[
            Torcalia.submit(submit_updates, (k + s):SUBMITTERS:n_tiles, k, use_priorities) for s in 1:min(SUBMITTERS, n_tiles - k)])
    end
    Torcalia.wait(ft_tiles[][n_tiles, n_tiles])
end

async_future_par_prio(n_tiles) = async_future_par(n_tiles, true)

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

inner_loop(part, f, chunk_size, k) = Torcalia.map(f, part; args = (k,), chunksize = chunk_size)

# Two nested loops: the outer one over about sqrt(chunks) parts of the range, the inner one over the
# chunks of a part (two chunks per worker in total). The chunks are thus submitted in parallel.
function nested_loop(f, range, k)
    chunk_size = cld(length(range), 2 * Int(Torcalia.num_workers()))
    n_chunks = cld(length(range), chunk_size)
    part_size = chunk_size * cld(n_chunks, isqrt(n_chunks))
    parts = collect(Iterators.partition(range, part_size))
    Torcalia.map(inner_loop, parts; args = (f, chunk_size, k), chunksize = 1)
end

function loop_nested(n_tiles)
    for k in 1:(n_tiles - 1)
        # POTRF: Compute Cholesky factor L
        potrf_task(k)
        # TRSM: Solve X * L^T = A
        nested_loop(trsm_task, (k + 1):n_tiles, k)
        # Collapsed trailing update
        r = n_tiles - k
        P = r * (r + 1) ÷ 2
        nested_loop(update_task, 0:(P - 1), k)
    end
    potrf_task(n_tiles)
end

###########################################################################
# Dataflow without futures: every operation counts its unfinished predecessors, the last predecessor
# submits it. The counters belong to the benchmark, Torcalia only sees tasks without dependencies.

mutable struct Dataflow
    const n_tiles::Int
    const pending::AtomicMemory{Int8}     # entry (m, n, k), see pending_index
    @atomic panel::Union{Nothing,Future}  # last submitted POTRF or TRSM
    @atomic finished::Bool
end

const dataflow = Ref{Dataflow}()

pending_index(m, n, k, n_tiles) = ((k - 1) * n_tiles + n - 1) * n_tiles + m

function release(m, n, k)
    df = dataflow[]
    left = @atomic df.pending[pending_index(m, n, k, df.n_tiles)] -= Int8(1)
    left == 0 || return
    task = Torcalia.submit(dataflow_task, m, n, k)
    if n == k
        @atomic df.panel = task
    end
end

function dataflow_task(m, n, k)
    n_tiles = dataflow[].n_tiles
    if m == k
        # POTRF: Compute Cholesky factor L
        potrf_task(k)
        for i in (k + 1):n_tiles
            release(i, k, k)
        end
        k == n_tiles && @atomic dataflow[].finished = true
    elseif n == k
        # TRSM: Solve X * L^T = A
        trsm_task(m, k)
        for j in (k + 1):m
            release(m, j, k)
        end
        for i in (m + 1):n_tiles
            release(i, m, k)
        end
    else
        # SYRK: A = A - B * B^T or GEMM: C = C - A * B^T
        m == n ? syrk_task(m, k) : gemm_task(m, n, k)
        release(m, n, k + 1)
    end
    return nothing
end

# Predecessors: the previous update of the tile and the tiles of panel k that are read
function predecessors(m, n, k)
    previous = k > 1 ? 1 : 0
    m == k && return previous
    return previous + ((n == k || m == n) ? 1 : 2)
end

function task_dataflow(n_tiles)
    pending = AtomicMemory{Int8}(undef, n_tiles^3)
    for k in 1:n_tiles, n in k:n_tiles, m in n:n_tiles
        @atomic :monotonic pending[pending_index(m, n, k, n_tiles)] = Int8(predecessors(m, n, k))
    end
    df = dataflow[] = Dataflow(n_tiles, pending, nothing, false)
    @atomic df.panel = Torcalia.submit(dataflow_task, 1, 1, 1)
    # Wait for the panels one after the other, Torcalia.wait executes other tasks in the meantime
    waited = nothing
    while !(@atomic df.finished)
        panel = @atomic df.panel
        panel === waited ? GC.safepoint() : Torcalia.wait(panel)
        waited = panel
    end
end

const VARIANTS = Dict(
    "async_future" => async_future,
    "async_future_prio" => async_future_prio,
    "async_future_par" => async_future_par,
    "async_future_par_prio" => async_future_par_prio,
    "sync_future" => sync_future,
    "loop_flat" => loop_flat,
    "loop_nested" => loop_nested,
    "task_dataflow" => task_dataflow,
)

function right_looking_cholesky_tiled(variant, tiled_matrix)
    tiles[] = tiled_matrix
    VARIANTS[variant](size(tiled_matrix, 1))
end
