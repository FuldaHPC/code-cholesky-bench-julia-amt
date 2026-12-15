# Sweep driver of the Julia Threads runtime. CLI and output format as in the C++ runtimes (see openmp/main.cpp), with
# the Julia flag syntax `--key value`:
#
#   julia --project=. -t 8 main.jl --loop 1 --size_start 1024 --size_stop 4096 --tiles_start 16 --tiles_stop 16
#
# Results are appended to runtimes_julia_cholesky_<suffix>.txt in the working directory (;-separated).
# Unknown flags are an error (the C++ parsers ignore them silently).

include(joinpath(@__DIR__, "src", "CholeskyBench.jl"))
using .CholeskyBench
using LinearAlgebra: BLAS
using Printf
using ThreadPinning

const ALL_MODES = ["forkjoin_naive", "forkjoin_collapse", "task_sync", "task_async", "task_dataflow"]
# One Julia task (own stack) per tile op: above this tile count the task modes are not run and report nan
# (cf. the 128-tile limit of cpp_standard). Override with --task_tiles_max.
const TASK_MODES = ("task_sync", "task_async", "task_dataflow")

function parse_args(args)
    opts = Dict{String,Any}("loop" => 1, "size_start" => 32, "size_stop" => 128, "tiles_start" => 16, "tiles_stop" => 32,
                            "task_tiles_max" => 128, "validate" => false, "noop" => false, "modes" => join(ALL_MODES, ","))
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--validate"
            opts["validate"] = true
        elseif a == "--noop"
            opts["noop"] = true
        elseif a == "--modes" && i < length(args)
            opts["modes"] = args[i + 1]; i += 1
        elseif startswith(a, "--") && i < length(args) && haskey(opts, a[3:end]) && opts[a[3:end]] isa Int
            opts[a[3:end]] = parse(Int, args[i + 1]); i += 1
        else
            error("unknown argument: $a")
        end
        i += 1
    end
    return opts
end

function main(args)
    opts = parse_args(args)
    LOOP = opts["loop"]
    validate, noop = opts["validate"], opts["noop"]
    (noop && validate) && error("--noop and --validate are mutually exclusive")
    modes = split(opts["modes"], ",")
    foreach(m -> haskey(VARIANTS, m) || error("unknown mode: $m"), modes)

    # BLAS: the tiled runtimes use a sequential OpenBLAS (parallelism at the tile level only). CHOLESKY_BLAS_LIB points
    # at the same library as the C++ runtimes: an ILP64 build with symbol suffix 64_ (see README). An LP64 library turns
    # every BLAS call into a silent no-op (residual 1.0 under --validate).
    blaslib = get(ENV, "CHOLESKY_BLAS_LIB", "")
    isempty(blaslib) || BLAS.lbt_forward(blaslib; clear = true)
    BLAS.set_num_threads(1)
    # One thread per core, like OMP_PROC_BIND=close / OMP_PLACES=cores and HPX. CHOLESKY_NO_PIN=1 disables it.
    if get(ENV, "CHOLESKY_NO_PIN", "") != "1"
        try
            pinthreads(:cores)
        catch e
            println(stderr, "thread pinning unsupported here: ", sprint(showerror, e))
        end
    end
    set_compute!(!noop)
    impl = noop ? "julianoop" : "julia"

    # Warm-up: compile every mode before the timed sweep.
    for mode in modes, _ in 1:3
        wt = gen_tiled_matrix(512, 16)
        run_cholesky!(wt, 16, mode)
        validate && cholesky_residual(512, 16, wt)
    end

    sizes = (opts["size_start"], opts["size_stop"]); tl = (opts["tiles_start"], opts["tiles_stop"])
    path = "runtimes_$(impl)_cholesky_" * (tl[1] != tl[2] ? "tile_" : "") * (sizes[1] != sizes[2] ? "size_" : "") * "$LOOP.txt"
    header_pending = true
    open(path, "a") do io
        n_tiles = tl[1]
        while n_tiles <= tl[2]
            size = sizes[1]
            while size <= sizes[2]
                for _ in 1:LOOP
                    header = "threads;problem_size;tile_size;n_tiles"
                    values = "$(Threads.nthreads());$size;$(size ÷ n_tiles);$n_tiles"
                    for mode in modes
                        header *= ";" * mode
                        if mode in TASK_MODES && n_tiles > opts["task_tiles_max"]
                            values *= ";nan"; continue
                        end
                        tiles = gen_tiled_matrix(size, n_tiles)
                        GC.gc()   # garbage of the previous matrix is not charged to the factorization
                        t = run_cholesky!(tiles, n_tiles, mode)
                        values *= ";" * @sprintf("%.6f", t)
                        if validate
                            res = cholesky_residual(size, n_tiles, tiles)
                            println("[validate] mode=$mode size=$size n_tiles=$n_tiles residual=$res")
                            res <= 1e-10 || println(stderr, "Validation warning: variant '$mode' residual $res exceeds tolerance 1.0e-10 (size=$size, n_tiles=$n_tiles)")
                        end
                    end
                    if header_pending
                        header_pending = false
                        println(header); println(io, header)
                    end
                    println(values); println(io, values); flush(io)
                end
                size *= 2
            end
            n_tiles *= 2
        end
    end
end

main(ARGS)
