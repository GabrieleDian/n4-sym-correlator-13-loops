#!/bin/bash
# gpu_rewrite GR-11, the gate (GR11_PREREG.md "The gate"): the L = 13 end-game's new stages (famS, nfmut, dtlessF,
# trifinal, famcheck) on a fresh L = 11 run (g3/L11, a dataset) through jobs/gr8b_endgame.sh, with a synthetic family of
# 64 known graphs (gr11_fam.py synth: family 1, n = 1, x0 = c + 7/4), and G11-b's mutants: famS without --known-ok,
# famS with s_S = +7/4 (refused by late's dry run), famcheck with x0 + 1/4. Steps go to $O/eg/steps.jsonl;
# harness/gr11_check.py judge decides. Submit FROM A FROZEN WORKTREE, from its root (the data/ symlink).
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --constraint=75F3&512G
#SBATCH --time=04:00:00
#SBATCH --job-name=gr11_gate
#SBATCH --output=/data/dust/user/gdian/gpu_scratch/logs/%x_%j.out
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
R=$(pwd)
source scientific_log/gpu_rewrite/jobs/l13_build_env.sh
E=/data/dust/user/gdian/conda/envs/gpu-feasibility
PY=$E/bin/python
PYN="env BOOTSTRAP_RULES_ENGINE=nauty PYTHONHASHSEED=0 $PY"
H=$R/scientific_log/gpu_rewrite/harness
export PL_PYTHON=/bin/false
S=/data/dust/user/gdian/gpu_scratch
O=${GR11_OUT:-$S/gr11_gate}
L=${GR11_L:-11}                                   # (GR11_L, GR11_BUILD, GR11_PLTRI_BUILD: development only)
G3=$S/g3/L$L
d=$O/eg
echo "# gr11 gate | job ${SLURM_JOB_ID:-} | host $(hostname) | $(lscpu | grep 'Model name' | sed 's/  */ /g') | nproc $(nproc) | commit $(git rev-parse HEAD) | $(date -Is)"
git status --porcelain --untracked-files=no | head -5
sha256sum scientific_log/gpu_rewrite/GR11_PREREG.md
rm -rf $O; mkdir -p $O/in $d
step() { printf '{"step": "%s", "exit": %s, "log": "%s"}\n' "$1" "$2" "$3" >> $d/steps.jsonl; echo "  [$1] exit $2 | $(date +%T)"; }
ckpt_listing() { (cd $d/plrun/ckpt && for f in $(ls -A); do printf '%s %s\n' "$f" "$(stat -c %s "$f")"; done && sha256sum ckpt.bin); }

B=${GR11_BUILD:-$O/build}
if [ -z "$GR11_BUILD" ]; then l13_build $B > $O/build.log 2>&1 || { tail -20 $O/build.log; exit 1; }; fi
$PY $H/gr3b_prep.py nzprev $L $O/in/nzprev_L$L.bin > $O/in/nzprev.log 2>&1 || { cat $O/in/nzprev.log; exit 1; }
FAM=$O/fam_synth.npz
COMMON="EG_L=$L EG_G3=$G3 EG_OUT=$d EG_B=$B ${GR11_PLTRI_BUILD:+EG_PLTRI_BUILD=$GR11_PLTRI_BUILD} EG_NZPREV=$O/in/nzprev_L$L.bin EG_INPUT=auto EG_STOP_CONTROLS=50 EG_VALUES=1
        EG_FAMILY=$FAM EG_S=-1/2,-7/4 EG_FAM_FLAGS=--known-ok EG_FAM_ROWS=0"
eg() { env $COMMON "$@" bash scientific_log/gpu_rewrite/jobs/gr8b_endgame.sh; }

echo "## the stopped run and its adaptation $(date -Is)"
eg EG_STAGES="stopS adaptS" || exit 1

echo "## the synthetic family and G11-b's famS mutants $(date -Is)"
$PYN $H/gr11_fam.py synth --run=$d/run --out=$FAM --k=64 > $O/synth.log 2>&1; step synth $? $O/synth.log
$PYN $H/gr11_fam.py inject --family=$FAM --run=$d/run --s=-1/2,-7/4 --out-dir=$O/mut_known > $O/mut_known.log 2>&1
step mut_known $? $O/mut_known.log
$PYN $H/gr11_fam.py inject --family=$FAM --run=$d/run --s=-1/2,7/4 --out-dir=$O/mut_s --known-ok > $O/mut_s.log 2>&1
step mut_s $? $O/mut_s.log

echo "## famS, nfmut $(date -Is)"
eg EG_STAGES="famS nfmut" EG_NFMUT_EXPECT="is valued .* by the run, the file says" || exit 1

echo "## G11-b: the wrong sign of s_S, refused by the dry run $(date -Is)"
ckpt_listing > $O/nfmut_s_ckpt_before.txt
env PL_NZPREV=$O/in/nzprev_L$L.bin $B/plrun $G3 $L $d/plrun --resume --late-inject=$O/mut_s/late.bin > $O/plrun.nfmut_s.log 2>&1
step nfmut_s $? $O/plrun.nfmut_s.log
ckpt_listing > $O/nfmut_s_ckpt_after.txt

echo "## the rest of the end-game $(date -Is)"
eg EG_STAGES="cleanS late cert cleanck adaptF dtlessF trifinal famcheck cleanrecs cloF values"
echo "  (end-game exit $?)"

echo "## G11-b: famcheck with x0 + 1/4 $(date -Is)"
$PYN $H/gr11_fam.py check --family=$FAM --run=$d/run --s=-1/2,-7/4 --plrun=$d/plrun --expect-barrier-rows=0 --mutate-x0 \
    --out=$O/famcheck_mut.json > $O/famcheck_mut.log 2>&1
step famcheck_mut $? $O/famcheck_mut.log

echo "## judge $(date -Is)"
$PY $H/gr11_check.py judge --dir=$O --out=$O/verdict.json
rm -rf $d/plrun/ckpt/*.seg $O/build/CMakeFiles $d/build_pltri/CMakeFiles
echo "## done $(date -Is)"
