#!/bin/bash
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --constraint=9554|9534
#SBATCH --time=12:00:00
#SBATCH --job-name=l12_endgame
#SBATCH --output=logs/%x_%j.out
# The twelve-loop correlator from eleven loops (docs/REPRODUCE.md, section 2): plrun on $S/g3/L12 (step 0.5; the
# nonzero twelve-loop graphs as an index only) and the end-game of jobs/gr8b_endgame.sh -- the stop at the end of
# Phase S, the adapter, the triangle closure of the graphs without a double triangle and of the free pair, the late
# resume, the exact certification, the certified run, the final closure, FV's re-check and its controls -- then the
# comparison with the published values, which must differ in exactly one coefficient: 1a4288ab..., 25/8 against the
# published 57/8 (paper, appendix E). Exit 0 iff every stage passed.
#   sbatch --wait jobs/l12_endgame.sh                 (from a frozen worktree's root, with its data/ symlink)
# Environment: N4_WORK, N4_CONDA_ENVS; L12_G3 (default $N4_WORK/g3/L12), L12_OUT (default $N4_WORK/eg/L12),
# L12_BUILD (a plrun build directory; default: built here, on the node).
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
R=$(pwd)
source jobs/l13_build_env.sh
S=${N4_WORK:-$R/work}
G3=${L12_G3:-$S/g3/L12}
O=${L12_OUT:-$S/eg/L12}
B=${L12_BUILD:-$O/build}
echo "# l12 end-game | job ${SLURM_JOB_ID:-} | host $(hostname) | $(lscpu | grep 'Model name' | sed 's/  */ /g') | commit $(git rev-parse HEAD) | $(date -Is)"
git status --porcelain --untracked-files=no | head -5
[ -e $O/plrun ] && [ -z "$EG_STAGES" ] && { echo "REFUSED: $O/plrun exists (a new output directory, or EG_STAGES to continue one)"; exit 3; }
mkdir -p $O
if [ ! -x $B/plrun ]; then l13_build $B > $O/build.log 2>&1 || { tail -20 $O/build.log; exit 1; }; fi
EG_L=12 EG_G3=$G3 EG_OUT=$O EG_B=$B EG_INPUT=nonzero EG_STOP_CONTROLS=0 EG_PACKED=$R/data/packed_loops_nz \
    EG_VALUES=1 EG_VALUES_EXPECT=1a4288ab6ca6491056e7cfa7bee30870:25/8 EG_NF2_REAL=0 bash jobs/gr8b_endgame.sh
rc=$?
echo "## l12 end-game exit $rc $(date -Is)"
exit $rc
