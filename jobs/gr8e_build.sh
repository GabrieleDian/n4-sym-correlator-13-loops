#!/bin/bash
# gpu_rewrite GR-8e (GR8E_PREREG.md): configure and build one candidate CPU build of native/.
#   bash jobs/gr8e_build.sh <id> <build dir> [extra cmake arguments, e.g. -DPL_LTO=ON -DPL_PGO=use -DPL_PGO_DIR=<dir>]
# <id>: B0 (system GCC 11.5, -march=native: today's) | B1 (GCC 14, gcc-toolset-14) | B2 (GCC 15, gcc-toolset-15) |
#       B3 (Clang 21, system) | B4 (Intel icpx 2025); B1..B4 with -march=znver4. Run from a worktree's root. Builds every
# target (GR8E_TARGETS=plrun for plrun alone), with GR8E_JOBS parallel jobs (default 32). GR8E_KEEP=1 reconfigures and
# rebuilds an existing build directory (PGO's use build in the generating build's directory: the same object paths).
id=$1; B=$2; shift 2
E=${N4_CONDA_ENVS:?set N4_CONDA_ENVS to the conda envs directory}/gpu-feasibility
export CCACHE_DISABLE=1
case $id in
    B0) CC=/usr/bin/gcc; CXX=/usr/bin/g++; ARCH="-march=native" ;;
    B1) source /opt/rh/gcc-toolset-14/enable; CC=$(which gcc); CXX=$(which g++); ARCH="-march=znver4" ;;
    B2) source /opt/rh/gcc-toolset-15/enable; CC=$(which gcc); CXX=$(which g++); ARCH="-march=znver4" ;;
    B3) CC=/usr/bin/clang; CXX=/usr/bin/clang++; ARCH="-march=znver4" ;;
    B4) source /opt/intel/2025/oneapi/setvars.sh > /dev/null 2>&1; CC=$(which icx); CXX=$(which icpx); ARCH="-march=znver4" ;;
    *) echo "unknown build id $id"; exit 2 ;;
esac
echo "# $id: CC=$CC CXX=$CXX ($($CXX --version | head -1)) PL_MARCH=$ARCH $*"
[ "$GR8E_KEEP" = 1 ] || rm -rf $B
cmake -S native -B $B -DPL_GPU=OFF -DPL_CUDA_INCLUDE=$E/targets/x86_64-linux/include -DCMAKE_C_COMPILER=$CC \
    -DCMAKE_CXX_COMPILER=$CXX "-DPL_MARCH=$ARCH" "$@" > $B.cmake.log 2>&1 || { tail -30 $B.cmake.log; exit 1; }
cmake --build $B -j ${GR8E_JOBS:-32} ${GR8E_TARGETS:+--target $GR8E_TARGETS} > $B.build.log 2>&1 || { grep -m20 -E 'error|Error' $B.build.log; exit 1; }
echo "# $id built: $B"
