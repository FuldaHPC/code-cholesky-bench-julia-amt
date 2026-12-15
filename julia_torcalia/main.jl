# Written by compile.sh: MKL_LIB, ENABLE_VALIDATION, DISABLE_COMPUTATION
include("build/options.jl")

# Idle workers sleep this long (in seconds) before they look for tasks again. Torcalia's default of
# 0.01 is longer than most tiles take. Has to be set before Torcalia is loaded.
get!(ENV, "TORCALIA_WORKER_YIELDTIME", "0.0001")

using LinearAlgebra: BLAS
using Printf
using ThreadPinning
import Torcalia

include("core/src/adapter_cblas_fp64.jl")
include("core/src/tile_generation.jl")
include("core/src/cholesky_factor.jl")
include("core/src/functions.jl")
include("core/src/validate.jl")

const OPTIONS = ["--loop", "--size_start", "--size_stop", "--tiles_start", "--tiles_stop", "--threads", "--modes",
                 "--placement"]
const MODES = ["async_future", "async_future_prio", "async_future_par", "async_future_par_prio", "sync_future", "loop_flat", "loop_nested",
               "task_dataflow"]

function fail(message)
    println(stderr, message)
    exit(1)
end

# Options are written "--name value" or "--name=value"
function parse_args(args)
    options = Dict{String,String}()
    i = 1
    while i <= length(args)
        name, value = occursin("=", args[i]) ? split(args[i], "="; limit = 2) : (args[i], nothing)
        name in OPTIONS || fail("Unknown option $name")
        haskey(options, name) && fail("Repeated option $name")
        if value === nothing
            i += 1
            i <= length(args) || fail("Missing value for $name")
            value = args[i]
        end
        options[name] = value
        i += 1
    end
    return options
end

# Positive integer, anything else ends the program
function arg_value(options, name, fallback)
    haskey(options, name) || return fallback
    value = tryparse(Int, options[name])
    (value === nothing || !(0 < value <= 2^40)) && fail("Invalid value for $name: '$(options[name])'")
    return value
end

function main()
    ###########################################################################
    # cmdline arguments
    if "-h" in ARGS || "--help" in ARGS
        println("Usage: cholesky_julia_torcalia [--loop N] [--size_start N] [--size_stop N] [--tiles_start N] ",
                "[--tiles_stop N] [--threads N] [--modes MODE,...] [--placement interleave|none]")
        return
    end
    options = parse_args(ARGS)
    LOOP = arg_value(options, "--loop", 1)

    START_SIZE = arg_value(options, "--size_start", 32)
    STOP_SIZE = arg_value(options, "--size_stop", 128)
    STEP_SIZE = 2

    START_TILES = arg_value(options, "--tiles_start", 16)
    STOP_TILES = arg_value(options, "--tiles_stop", 32)
    STEP_TILES = 2

    # All combinations where the problem size is divisible by the tile count
    sizes = [START_SIZE * STEP_SIZE^i for i in 0:40 if START_SIZE * STEP_SIZE^i <= STOP_SIZE]
    tile_counts = [START_TILES * STEP_TILES^i for i in 0:40 if START_TILES * STEP_TILES^i <= STOP_TILES]
    combinations = [(size, n_tiles) for n_tiles in tile_counts for size in sizes if size % n_tiles == 0]
    isempty(combinations) && fail("No problem size in the range is divisible by a tile count in the range")

    modes = haskey(options, "--modes") ? split(options["--modes"], ",") : copy(MODES)
    for mode in modes
        mode in MODES || fail("Unknown mode '$mode' (expected $(join(MODES, ", ")))")
    end
    # Its main thread waits for tasks that another worker has to execute
    if Threads.nthreads() == 1 && "task_dataflow" in modes
        println(stderr, "task_dataflow needs at least 2 threads, skipping it")
        filter!(!=("task_dataflow"), modes)
    end

    placement = get(options, "--placement", "interleave")
    placement in ("interleave", "none") || fail("Unknown --placement '$placement' (expected interleave or none)")

    # Sequential BLAS, one pinned thread per core
    if !isempty(MKL_LIB)
        ENV["MKL_INTERFACE_LAYER"] = "ILP64"
        ENV["MKL_THREADING_LAYER"] = "SEQUENTIAL"
        BLAS.lbt_forward(MKL_LIB; clear = true)
    elseif haskey(ENV, "CHOLESKY_BLAS_LIB")
        BLAS.lbt_forward(ENV["CHOLESKY_BLAS_LIB"]; clear = true)
    end
    BLAS.set_num_threads(1)
    Sys.islinux() && pinthreads(:cores)
    placement == "interleave" && interleave_memory()

    Torcalia.set_logger_level(Base.CoreLogging.Error)

    # print and write results
    runtime_file_path = "runtimes_julia_torcalia_cholesky_"
    if START_TILES != STOP_TILES
        runtime_file_path *= "tile_"
    end
    if START_SIZE != STOP_SIZE
        runtime_file_path *= "size_"
    end
    placement == "none" && (runtime_file_path *= "noplace_")
    runtime_file_path *= "$LOOP.txt"

    Torcalia.init() do
        open(runtime_file_path, "a") do runtime_file
            run_benchmark(runtime_file, combinations, LOOP, modes)
        end
    end
end

function run_benchmark(runtime_file, combinations, LOOP, modes)
    n_threads = Int(Torcalia.num_workers())
    println("[torcalia] workers=$n_threads blas=", BLAS.get_config().loaded_libs[1].libname)

    # Julia compiles on first use, so run every mode once before measuring
    for mode in modes
        tiled_matrix = gen_tiled_matrix(512, 32)
        cholesky(tiled_matrix, mode)
        ENABLE_VALIDATION && cholesky_residual(512, 32, tiled_matrix)
    end

    HEADER_FLAG = true
    for (problem_size, n_tiles) in combinations, _ in 1:LOOP
        # header for output file
        header = "threads;problem_size;tile_size;n_tiles"
        # runtime config and values
        values = "$n_threads;$problem_size;$(problem_size ÷ n_tiles);$n_tiles"

        for mode in modes
            tiled_matrix = gen_tiled_matrix(problem_size, n_tiles)
            # Collect the garbage of previous runs outside of the timed region
            GC.gc()
            runtime = cholesky(tiled_matrix, mode)

            header *= ";$mode"
            values *= @sprintf(";%.6f", runtime)

            if ENABLE_VALIDATION
                residual = cholesky_residual(problem_size, n_tiles, tiled_matrix)
                report_residual(mode, problem_size, n_tiles, residual)
            end
        end

        # print/write header only once
        if HEADER_FLAG
            HEADER_FLAG = false
            println(header)
            println(runtime_file, header)
        end
        # print/write runtimes
        println(values)
        println(runtime_file, values)
        flush(runtime_file)
    end
end

# Relative residual ||A - L L^T||_F / ||A||_F
function report_residual(mode, problem_size, n_tiles, residual)
    residual_tol = 1e-10
    println("[validate] mode=$mode size=$problem_size n_tiles=$n_tiles residual=$residual")
    if !(residual <= residual_tol)  # catches NaN too
        println(stderr, "Validation warning: variant '$mode' residual $residual exceeds tolerance $residual_tol ",
                "(size=$problem_size, n_tiles=$n_tiles)")
    end
end

main()
