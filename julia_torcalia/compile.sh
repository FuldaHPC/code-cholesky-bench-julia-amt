#!/bin/bash
# Usage: compile.sh
#
# Installs Torcalia.jl and the other Julia packages into build/ and writes the start script
# build/cholesky_julia_torcalia. The benchmark itself is compiled by Julia at run time.
#
# Project options can be overridden via environment variables:
#   ENABLE_VALIDATION   ON|OFF  (default OFF) - residual check after each factorization
#   DISABLE_COMPUTATION ON|OFF  (default OFF) - replace BLAS/tile-gen with no-ops
#
# Examples:
#   ./compile.sh
#   ENABLE_VALIDATION=ON ./compile.sh
#   DISABLE_COMPUTATION=ON ./compile.sh
################################################################################
set -e # Exit immediately if a command exits with a non-zero status.

################################################################################
# Project options (env-var overridable)
################################################################################
: "${ENABLE_VALIDATION:=OFF}"
: "${DISABLE_COMPUTATION:=OFF}"

for var in ENABLE_VALIDATION DISABLE_COMPUTATION; do
  case "${!var}" in
  ON | OFF) ;;
  *)
    echo "Error: $var must be ON or OFF (got '${!var}')." >&2
    exit 1
    ;;
  esac
done

if [[ "$ENABLE_VALIDATION" == "ON" && "$DISABLE_COMPUTATION" == "ON" ]]; then
  echo "Error: ENABLE_VALIDATION and DISABLE_COMPUTATION are mutually exclusive:" >&2
  echo "       residual validation needs a real factorization to check against." >&2
  exit 1
fi

################################################################################
# Configurations
################################################################################
if command -v spack &>/dev/null; then
  echo "Spack command found. Loading libraries."
  # Julia built against the sequential OpenBLAS of the other runtimes (see README.md)
  spack load julia@1.12.6 ^openblas@0.3.34 threads=none ||
    echo "Could not load julia with Spack. Relying on julia in PATH."
else
  echo "Spack command not found. Relying on julia in PATH."
fi

################################################################################
# Install packages
################################################################################
rm -rf build && mkdir build

echo "Options:"
echo "  ENABLE_VALIDATION   = $ENABLE_VALIDATION"
echo "  DISABLE_COMPUTATION = $DISABLE_COMPUTATION"

cat >build/options.jl <<OPTIONS
const ENABLE_VALIDATION = $([[ "$ENABLE_VALIDATION" == "ON" ]] && echo true || echo false)
const DISABLE_COMPUTATION = $([[ "$DISABLE_COMPUTATION" == "ON" ]] && echo true || echo false)
OPTIONS

# Torcalia 0.1.2 is not in the Julia registry. The patch replaces sleep in the idle loops of the
# workers (see README.md).
git clone --quiet --depth 1 --branch v0.1.2 https://github.com/CEID-HPCLAB/Torcalia.jl build/Torcalia.jl
patch -d build/Torcalia.jl/Torcalia -p1 <patches/torcalia-0.1.2-systemsleep.patch

cp Project.toml build/
julia --project=build -e '
    using Pkg
    Pkg.develop(path = "build/Torcalia.jl/Torcalia")
    Pkg.instantiate()'

# Start script: Julia needs the number of threads on its own command line. Torcalia does not support
# interactive threads (",0").
cat >build/cholesky_julia_torcalia <<SCRIPT
#!/bin/bash
THREADS=auto
for ((i = 1; i <= \$#; i++)); do
  case "\${!i}" in
  --threads) j=\$((i + 1)) && THREADS="\${!j}" ;;
  --threads=*) THREADS="\${!i#*=}" ;;
  esac
done
exec "$(command -v julia)" --project="$PWD/build" -t "\$THREADS,0" "$PWD/main.jl" "\$@"
SCRIPT
chmod +x build/cholesky_julia_torcalia

# Example
# ./build/cholesky_julia_torcalia \
# --threads 128 \
# --loop 1 \
# --size_start 65536 \
# --size_stop 65536 \
# --tiles_start 64 \
# --tiles_stop 64
