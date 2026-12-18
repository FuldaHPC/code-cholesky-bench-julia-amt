# tiles[m, n] with m >= n, upper slots stay undefined

function cholesky_forkjoin_naive!(tiles::Matrix{Matrix{Float64}}, T::Int)
    for k in 1:T
        # POTRF: Compute Cholesky factor L
        potrf(tiles[k, k])
        Threads.@threads :static for m in (k + 1):T
            trsm(tiles[k, k], tiles[m, k])
        end
        # Dynamic scheduling due to triangular structure, outer loop only
        Threads.@threads :greedy for m in (k + 1):T
            syrk(tiles[m, m], tiles[m, k])
            for n in (k + 1):(m - 1)
                gemm(tiles[m, k], tiles[n, k], tiles[m, n])
            end
        end
    end
    return nothing
end

# Linear index p (0-based) -> (row, col) of the lower triangle, 1-based
@inline function tri_unrank(p::Int)
    r = Int(floor((1 + sqrt(1 + 8 * p)) / 2))
    while r * (r - 1) ÷ 2 > p
        r -= 1
    end
    while (r + 1) * r ÷ 2 <= p
        r += 1
    end
    return r, p - r * (r - 1) ÷ 2 + 1
end

function cholesky_forkjoin_collapse!(tiles::Matrix{Matrix{Float64}}, T::Int)
    for k in 1:T
        # POTRF: Compute Cholesky factor L
        potrf(tiles[k, k])
        Threads.@threads :static for m in (k + 1):T
            trsm(tiles[k, k], tiles[m, k])
        end
        # Collapsed trailing update, static schedule
        P = (T - k) * (T - k + 1) ÷ 2
        Threads.@threads :static for p in 0:(P - 1)
            r, c = tri_unrank(p)
            m = k + r
            n = k + c
            if m == n
                syrk(tiles[m, m], tiles[m, k])
            else
                gemm(tiles[m, k], tiles[n, k], tiles[m, n])
            end
        end
    end
    return nothing
end

function cholesky_task_sync!(tiles::Matrix{Matrix{Float64}}, T::Int)
    for k in 1:T
        # POTRF: Compute Cholesky factor L
        potrf(tiles[k, k])
        @sync for m in (k + 1):T
            Threads.@spawn trsm(tiles[k, k], tiles[m, k])
        end
        @sync for m in (k + 1):T
            Threads.@spawn syrk(tiles[m, m], tiles[m, k])
            for n in (k + 1):(m - 1)
                Threads.@spawn gemm(tiles[m, k], tiles[n, k], tiles[m, n])
            end
        end
    end
    return nothing
end

function cholesky_task_async!(tiles::Matrix{Matrix{Float64}}, T::Int)
    # done[m, n]: completion Task for the last operation that wrote tile (m, n)
    done = Matrix{Task}(undef, T, T)
    ready = Threads.@spawn nothing
    for m in 1:T, n in 1:m
        done[m, n] = ready
    end
    for k in 1:T
        let dkk = done[k, k], A = tiles[k, k]
            done[k, k] = Threads.@spawn (wait(dkk); potrf(A))
        end
        for m in (k + 1):T
            let dL = done[k, k], dA = done[m, k], L = tiles[k, k], A = tiles[m, k]
                done[m, k] = Threads.@spawn (wait(dL); wait(dA); trsm(L, A))
            end
        end
        for m in (k + 1):T
            let dB = done[m, k], dA = done[m, m], A = tiles[m, m], B = tiles[m, k]
                done[m, m] = Threads.@spawn (wait(dB); wait(dA); syrk(A, B))
            end
            for n in (k + 1):(m - 1)
                let dA = done[m, k], dB = done[n, k], dC = done[m, n],
                    A = tiles[m, k], B = tiles[n, k], C = tiles[m, n]

                    done[m, n] = Threads.@spawn (wait(dA); wait(dB); wait(dC); gemm(A, B, C))
                end
            end
        end
    end
    for m in 1:T, n in 1:m
        wait(done[m, n])
    end
    return nothing
end


# task_dataflow: every operation has a counter of unfinished predecessors and is spawned by the last one to finish,
# no task waits. The next operation on the same tile runs on the same thread.

struct FlowState
    tiles::Matrix{Matrix{Float64}}
    T::Int
    pending::Vector{Int8}          # dense (M, N, K) -> unfinished predecessors
    finished::Base.Event
    failure::Base.RefValue{Any}
end

@inline flow_index(st::FlowState, M::Int, N::Int, K::Int) = ((K - 1) * st.T + (N - 1)) * st.T + M

@inline function flow_ready!(st::FlowState, M::Int, N::Int, K::Int)
    p = pointer(st.pending, flow_index(st, M, N, K))
    _, left = Core.Intrinsics.atomic_pointermodify(p, -, Int8(1), :sequentially_consistent)
    return left == 0
end

@inline function flow_dispatch!(st::FlowState, next::NTuple{3,Int}, M::Int, N::Int, K::Int)
    flow_ready!(st, M, N, K) || return next
    next[1] == 0 && return (M, N, K)
    Threads.@spawn flow_run!(st, M, N, K)
    return next
end

function flow_run!(st::FlowState, M::Int, N::Int, K::Int)
    T = st.T
    tiles = st.tiles
    while true
        try
            if st.failure[] === nothing
                if K == N == M
                    potrf(tiles[K, K])
                elseif K == N
                    trsm(tiles[K, K], tiles[M, K])
                elseif N == M
                    syrk(tiles[M, M], tiles[M, K])
                else
                    gemm(tiles[M, K], tiles[N, K], tiles[M, N])
                end
            end
        catch err
            st.failure[] = err
        end
        if K == N == M == T              # the last POTRF: every op is its ancestor
            notify(st.finished)
            return nothing
        end
        next = (0, 0, 0)
        GC.@preserve st begin
            K < N && (next = flow_dispatch!(st, next, M, N, K + 1))
            if K == N == M                                # POTRF(K) frees the panel
                for m in (K + 1):T
                    next = flow_dispatch!(st, next, m, K, K)
                end
            elseif K == N                                 # TRSM(M, K) frees its updates
                next = flow_dispatch!(st, next, M, M, K)
                for n in (K + 1):(M - 1)
                    next = flow_dispatch!(st, next, M, n, K)
                end
                for m in (M + 1):T
                    next = flow_dispatch!(st, next, m, M, K)
                end
            end
        end
        next[1] == 0 && return nothing
        M, N, K = next
    end
end

function cholesky_task_dataflow!(tiles::Matrix{Matrix{Float64}}, T::Int)
    pending = zeros(Int8, T * T * T)
    st = FlowState(tiles, T, pending, Base.Event(), Ref{Any}(nothing))
    for K in 1:T, N in K:T, M in N:T
        c = K > 1 ? 1 : 0                 # previous op on the same tile
        if K < N
            c += M == N ? 1 : 2           # the panel tile(s) of step K
        elseif N < M
            c += 1                        # TRSM needs POTRF(K)
        end
        pending[flow_index(st, M, N, K)] = c
    end
    Threads.@spawn flow_run!(st, 1, 1, 1)
    wait(st.finished)
    st.failure[] === nothing || throw(st.failure[])
    return nothing
end

const VARIANTS = Dict{String,Function}(
    "forkjoin_naive" => cholesky_forkjoin_naive!,
    "forkjoin_collapse" => cholesky_forkjoin_collapse!,
    "task_sync" => cholesky_task_sync!,
    "task_async" => cholesky_task_async!,
    "task_dataflow" => cholesky_task_dataflow!,
)

function right_looking_cholesky_tiled(variant, tiled_matrix)
    VARIANTS[variant](tiled_matrix, size(tiled_matrix, 1))
end
