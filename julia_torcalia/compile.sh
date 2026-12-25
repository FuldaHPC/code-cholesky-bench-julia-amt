#!/bin/bash
# Usage: compile.sh
#
# Installs Torcalia.jl and the other Julia packages into build/ and writes the start script
# build/cholesky_julia_torcalia. The benchmark itself is compiled by Julia at run time.
#
# Project options can be overridden via environment variables:
#   ENABLE_MKL          ON|OFF  (default OFF) - use Intel oneMKL instead of OpenBLAS (needs MKLROOT)
#   ENABLE_VALIDATION   ON|OFF  (default OFF) - residual check after each factorization
#   DISABLE_COMPUTATION ON|OFF  (default OFF) - replace BLAS/tile-gen with no-ops
#
# Examples:
#   ./compile.sh
#   ENABLE_MKL=ON ./compile.sh
#   ENABLE_VALIDATION=ON ./compile.sh
#   DISABLE_COMPUTATION=ON ./compile.sh
################################################################################
set -e # Exit immediately if a command exits with a non-zero status.

################################################################################
# Project options (env-var overridable)
################################################################################
: "${ENABLE_MKL:=OFF}"
: "${ENABLE_VALIDATION:=OFF}"
: "${DISABLE_COMPUTATION:=OFF}"

for var in ENABLE_MKL ENABLE_VALIDATION DISABLE_COMPUTATION; do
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

# Julia loads the MKL at run time, so its path is written into build/options.jl
MKL_LIB=""
if [[ "$ENABLE_MKL" == "ON" ]]; then
  MKL_LIB="${MKLROOT:-}/lib/libmkl_rt.so"
  if [[ ! -f "$MKL_LIB" ]]; then
    echo "Error: ENABLE_MKL=ON, but $MKL_LIB does not exist. Load oneMKL first, so that MKLROOT is set." >&2
    exit 1
  fi
fi

################################################################################
# Configurations
################################################################################
BLAS_LIB=""
if command -v spack &>/dev/null; then
  echo "Spack command found. Looking for OpenBLAS."
  # Sequential OpenBLAS of the other runtimes, with the ILP64 interface that Julia needs (see README.md)
  if OPENBLAS_PREFIX="$(spack location -i openblas@git.e4a2fad16213d5b69f0aa36e9b9bf220edc7f17f=develop threads=none +ilp64 symbol_suffix=64_ %gcc@14)"; then
    BLAS_LIB="$OPENBLAS_PREFIX/lib/libopenblas64_.so"
  else
    echo "Could not find OpenBLAS with Spack. Relying on CHOLESKY_BLAS_LIB or the OpenBLAS of Julia."
  fi
else
  echo "Spack command not found. Relying on CHOLESKY_BLAS_LIB or the OpenBLAS of Julia."
fi

# Julia itself is taken from PATH
if ! command -v julia &>/dev/null; then
  echo "Error: julia not found in PATH. Install Julia 1.13 (see README.md)." >&2
  exit 1
fi
julia --startup-file=no -e 'VERSION >= v"1.13" || (println(stderr, "Error: Julia 1.13 or newer is required, found $VERSION."); exit(1))'

################################################################################
# Install packages
################################################################################
rm -rf build && mkdir build

echo "Options:"
echo "  ENABLE_MKL          = $ENABLE_MKL"
echo "  ENABLE_VALIDATION   = $ENABLE_VALIDATION"
echo "  DISABLE_COMPUTATION = $DISABLE_COMPUTATION"

cat >build/options.jl <<OPTIONS
const MKL_LIB = "$MKL_LIB"
const ENABLE_VALIDATION = $([[ "$ENABLE_VALIDATION" == "ON" ]] && echo true || echo false)
const DISABLE_COMPUTATION = $([[ "$DISABLE_COMPUTATION" == "ON" ]] && echo true || echo false)
OPTIONS

# Torcalia 1.0.0 (commit d9d1cff) is submitted to the Julia registry but not yet registered, so it is cloned at that commit.
git clone --quiet https://github.com/CEID-HPCLAB/Torcalia.jl build/Torcalia.jl
git -C build/Torcalia.jl checkout --quiet d9d1cffcc4eea845af4237aef06081a69fd6d4e1

cp Project.toml build/
julia --project=build -e '
    using Pkg
    Pkg.develop(path = "build/Torcalia.jl/Torcalia")
    Pkg.instantiate()'

# The Spack OpenBLAS is the default of the start script, CHOLESKY_BLAS_LIB in the environment has priority
BLAS_EXPORT=""
if [[ -n "$BLAS_LIB" ]]; then
  BLAS_EXPORT="export CHOLESKY_BLAS_LIB=\"\${CHOLESKY_BLAS_LIB:-$BLAS_LIB}\""
fi

# Start script: Julia needs the number of threads on its own command line. Torcalia does not support
# interactive threads (",0").
cat >build/cholesky_julia_torcalia <<SCRIPT
#!/bin/bash
$BLAS_EXPORT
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
