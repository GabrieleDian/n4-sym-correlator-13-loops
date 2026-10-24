#!/bin/bash
# gpu_rewrite GR-3, the CPU leg (GR3_PREREG.md): the native/ CPU build (Thrust-OpenMP), its unit tests, and plrun (the --presat P(L) to
# its fixpoint) at L = 8..11, each judged by harness/gr3_check.py. Inputs: $S/g3/L<L>/ (g3_prep.py). Exit 0 iff ctest,
# every run and every check passed.
# Submit FROM A FROZEN WORKTREE, from its root (the CPU residue pass runs harness/residue.py relative to it).
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --time=08:00:00
#SBATCH --job-name=gr3_cpu
#SBATCH --constraint=9554
#SBATCH --output=logs/%x_%j.out
cd "$SLURM_SUBMIT_DIR" || exit 1
E=${N4_CONDA_ENVS:?set N4_CONDA_ENVS to the conda envs directory}/gpu-feasibility
export CCACHE_DISABLE=1 PATH=$E/bin:$PATH
NPROC=$(nproc); export OMP_NUM_THREADS=$NPROC OMP_PROC_BIND=spread
S=${N4_WORK:-$PWD/work}
O=$S/gr3
B=$S/gr3_build_cpu_$SLURM_JOB_ID
echo "# host $(hostname) | $(lscpu | grep 'Model name' | sed 's/  */ /g') | nproc $(nproc) | commit $(git rev-parse HEAD) | $(date -Is)"
git status --porcelain --untracked-files=no | head -5
cmake -S native -B $B -DPL_GPU=OFF -DPL_CUDA_INCLUDE=$E/targets/x86_64-linux/include > $B.cmake.log 2>&1 || { cat $B.cmake.log; exit 1; }
cmake --build $B -j 16 > $B.build.log 2>&1 || { tail -50 $B.build.log; exit 1; }
mkdir -p $O
FAIL=0
(cd $B && ctest > $O/ctest.log 2>&1) || { echo "ctest FAILED"; FAIL=1; }
grep -E 'tests passed|tests failed|\*\*\*Failed' $O/ctest.log
for L in 8 9 10 11; do
    echo "## L = $L"
    sha256sum $S/g3/L$L/prev.rec $S/g3/L$L/prev.val | sed "s|$S/||"
    rm -rf $O/L$L/cpu
    /usr/bin/time -f "%e s wall, %M KB max RSS" $B/plrun $S/g3/L$L $L $O/L$L/cpu || { echo "plrun L=$L exit $?"; FAIL=1; continue; }
    env BOOTSTRAP_RULES_ENGINE=nauty PYTHONHASHSEED=0 $E/bin/python harness/gr3_check.py $L --out=$O/L$L/cpu > $O/L$L/check.json \
        && echo "  gr3_check L=$L PASS" || { echo "  gr3_check L=$L FAIL ($O/L$L/check.json)"; FAIL=1; }
done
echo "# done $(date -Is): $([ $FAIL = 0 ] && echo PASS || echo FAIL)"
exit $FAIL
