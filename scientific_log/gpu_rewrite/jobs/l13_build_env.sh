#!/bin/bash
# gpu_rewrite GR-8e (GR8E_PREREG.md, G8e-c): the build and the runtime chosen for the L = 13 run on a 768G maxcpu node
# (EPYC 9534 / 9554). The rule chose today's: no compiler (GCC 14.2 / 15.2, Clang 21, icpx 2025 at -march=znver4), no
# LTO or PGO, no thread placement (close, 128 cores), NUMA interleave or allocator (jemalloc, mimalloc) gave a significant
# gain at L = 11, every one exact (notes.md, GR-8e; evidence/gr8e/, evidence/gr8e2/).
#   source scientific_log/gpu_rewrite/jobs/l13_build_env.sh      # from a frozen worktree's root, on the target node
#   l13_build <build dir>                                       # system GCC 11.5, -O3 -march=native (B0)
# -march=native: compile ON a node of the run's type (a Zen 4 build dies with SIGILL on the Zen 1 login node).
l13_build() { bash scientific_log/gpu_rewrite/jobs/gr8e_build.sh B0 "$1"; }
export OMP_NUM_THREADS=$(nproc) OMP_PROC_BIND=spread       # all 256 hardware threads, spread; glibc's malloc; no numactl
export PATH=/data/dust/user/gdian/conda/envs/gpu-feasibility/bin:$PATH   # (the env's ctest / python; the system ctest lacks libssl.so.10)
