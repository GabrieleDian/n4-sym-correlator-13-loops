#!/bin/bash
# gpu_rewrite GR-3, the CPU leg (GR3_PREREG.md): the native/ CPU build (Thrust-OpenMP), its unit tests, and plrun (the --presat P(L) to
# its fixpoint) at L = 8..11. Inputs: $S/g3/L<L>/ (g3_prep.py: prev.rec / prev.val, cur.rec / cur.idx).
# Submit FROM A FROZEN WORKTREE, from its root (the CPU residue pass runs harness/residue.py relative to it).
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --time=08:00:00
#SBATCH --job-name=gr3_cpu
#SBATCH --constraint=9554
#SBATCH --output=/data/dust/user/gdian/gpu_scratch/logs/%x_%j.out
cd "$SLURM_SUBMIT_DIR" || exit 1
E=/data/dust/user/gdian/conda/envs/gpu-feasibility
export CCACHE_DISABLE=1 PATH=$E/bin:$PATH
NPROC=$(nproc); export OMP_NUM_THREADS=$NPROC OMP_PROC_BIND=spread
S=/data/dust/user/gdian/gpu_scratch
O=$S/gr3
B=$S/gr3_build_cpu_$SLURM_JOB_ID
echo "# host $(hostname) | $(lscpu | grep 'Model name' | sed 's/  */ /g') | nproc $(nproc) | commit $(git rev-parse HEAD) | $(date -Is)"
git status --porcelain --untracked-files=no | head -5
cmake -S native -B $B -DPL_GPU=OFF -DPL_CUDA_INCLUDE=$E/targets/x86_64-linux/include > $B.cmake.log 2>&1 || { cat $B.cmake.log; exit 1; }
cmake --build $B -j 16 > $B.build.log 2>&1 || { tail -50 $B.build.log; exit 1; }
(cd $B && ctest 2>&1 | grep -E 'tests passed|tests failed|\*\*\*Failed')
for L in 8 9 10 11; do
    echo "## L = $L"
    sha256sum $S/g3/L$L/prev.rec $S/g3/L$L/prev.val | sed "s|$S/||"
    /usr/bin/time -f "%e s wall, %M KB max RSS" $B/plrun $S/g3/L$L $L $O/L$L/cpu || echo "plrun L=$L exit $?"
done
echo "# done $(date -Is)"
