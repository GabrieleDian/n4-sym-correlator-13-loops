#!/bin/bash
# gpu_rewrite GR-9 (GR9_PREREG.md + Amendments 1-2): the native triangle rule pltri and the full triangle certification.
#   G9-a  tritest vs production (gr9_ref.py sample) on 50,000-graph strided samples: tri at loops 10-12, edge at 9-11
#   G9-b  pltri pub vs gr9_ref.py table at L = 8..11 (the site tables' sha256)
#   G9-c  the published vectors: L = 8..11 (G9-b's runs), L = 12 on g3/L12 (25/8 at 1a4288ab..., the nz file) and with
#         the dataset's own value there (--override, read from data/f_graphs by gr9_ref.py published 12 6 0)
#   G9-d/e L = 13, read-only under the chain lock: the families' sites against GR-8l's table, and every site
# pltri and tritest are built on this node (Amendment 2). Steps go to $O/steps.jsonl; harness/gr9_check.py judges.
# Submit FROM A FROZEN WORKTREE's root (the data/ symlink).
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --constraint=75F3&512G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=gr9_cpu
#SBATCH --output=/data/dust/user/gdian/gpu_scratch/logs/%x_%j.out
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
R=$(pwd)
source scientific_log/gpu_rewrite/jobs/l13_build_env.sh
E=/data/dust/user/gdian/conda/envs/gpu-feasibility
PY=$E/bin/python
PYN="env BOOTSTRAP_RULES_ENGINE=nauty PYTHONHASHSEED=0 $PY"
H=$R/scientific_log/gpu_rewrite/harness
S=/data/dust/user/gdian/gpu_scratch
O=${GR9_OUT:-$S/gr9}
D=${GR9_D:-/data/dust/user/gdian/l13_gr8c}
FAM=${GR9_FAMILY:-$S/gr8k/family.npz}
G8L=$R/scientific_log/gpu_rewrite/evidence/gr8l/L13.json
BUDGET=${GR9_BUDGET_GIB:-280}
PROCS=${GR9_PROCS:-$(nproc)}
ME=${SLURM_JOB_ID:-pid$$}
echo "# gr9 | job $ME | host $(hostname) | $(lscpu | grep 'Model name' | sed 's/  */ /g') | $(nproc) CPUs | commit $(git rev-parse HEAD) | $(date -Is)"
git status --porcelain --untracked-files=no | head -5
sha256sum scientific_log/gpu_rewrite/GR9_PREREG.md $FAM $G8L
rm -rf $O; mkdir -p $O/a $O/b $O/c $O/e
: > $O/steps.jsonl
st() { printf '{"step": "%s", "exit": %s, "log": "%s"}\n' "$1" $2 "$3" >> $O/steps.jsonl; echo "  [$1] exit $2 | $(date +%T)"; }
listing() { (cd $1 && find . -type f -printf '%P %s %T@\n' | sort); }
if ! mkdir $D/chain.lock 2>/dev/null; then
    echo "## REFUSED: the chain lock $D/chain.lock is held by $(cat $D/chain.lock/job 2>/dev/null)"; exit 3
fi
echo "$ME" > $D/chain.lock/job
release() { [ "$(cat $D/chain.lock/job 2>/dev/null)" = "$ME" ] && rm -r $D/chain.lock; }
trap release EXIT
listing $D/plrun > $O/e/plrun_listing_before.txt

B=$O/build
GR8E_TARGETS="pltri tritest" bash scientific_log/gpu_rewrite/jobs/gr8e_build.sh B0 $B > $O/build.log 2>&1; st build $? $O/build.log

echo "## G9-a $(date -Is)"
# leg kind file: records k * stride, k < count, count = min(N, 50000), stride = max(1, N / 50000); production in 8 pieces
sample_leg() {
    local leg=$1 kind=$2 f=$3
    local N=$(( $(stat -L -c %s $f) / 192 ))
    local C=$(( N < 50000 ? N : 50000 )) ST=$(( N / 50000 > 1 ? N / 50000 : 1 ))
    echo "$leg $kind $f N=$N count=$C stride=$ST" >> $O/a/legs.txt
    $B/tritest $kind $f 0 $C $ST > $O/a/$leg.native 2> $O/a/$leg.native.err; st a_${leg}_native $? $O/a/$leg.native.err
    local per=$(( (C + 7) / 8 )) pids=() j rc=0
    for j in 0 1 2 3 4 5 6 7; do
        local c=$(( C - j * per < per ? C - j * per : per ))
        [ $c -gt 0 ] || { : > $O/a/$leg.prod.$j; continue; }
        $PYN $H/gr9_ref.py sample $kind $f $(( j * per * ST )) $c $ST > $O/a/$leg.prod.$j 2> $O/a/$leg.prod.$j.err &
        pids+=($!)
    done
    for p in ${pids[@]}; do wait $p || rc=1; done
    cat $O/a/$leg.prod.{0,1,2,3,4,5,6,7} > $O/a/$leg.prod; st a_${leg}_prod $rc $O/a/$leg.prod.0.err
}
sample_leg tri10 tri $S/g3/L10/cur.rec &
sample_leg tri11 tri $S/g3/L11/cur.rec &
sample_leg tri12 tri $S/g3/L12/cur.rec &
sample_leg edge9 edge $S/g3/L10/prev.rec &
sample_leg edge10 edge $S/g3/L11/prev.rec &
sample_leg edge11 edge $S/g3/L12/prev.rec &
wait

echo "## G9-b, G9-c at L = 8..11 $(date -Is)"
for L in 8 9 10 11; do
    /usr/bin/time -v $B/pltri pub $S/g3/L$L $O/b/L$L --table > $O/b/L$L.log 2>&1; st b_L${L}_pltri $? $O/b/L$L.log
    $PYN $H/gr9_ref.py table $S/g3/L$L --out=$O/b/L$L.ref.tsv --procs=$PROCS > $O/b/L$L.ref.out 2> $O/b/L$L.ref.err
    st b_L${L}_ref $? $O/b/L$L.ref.err
done

echo "## G9-c at L = 12 $(date -Is)"
$PYN $H/gr9_ref.py published 12 6 0 > $O/c/published.json 2> $O/c/published.err; st c_published $? $O/c/published.err
PD=$($PY -c "import json; print(json.load(open('$O/c/published.json'))['digest'])")
PV=$($PY -c "import json; print(json.load(open('$O/c/published.json'))['value'])")
echo "  published row 6, numerator 0: $PD = $PV"
/usr/bin/time -v $B/pltri pub $S/g3/L12 $O/c/L12_base > $O/c/L12_base.log 2>&1; st c_L12_base $? $O/c/L12_base.log
/usr/bin/time -v $B/pltri pub $S/g3/L12 $O/c/L12_pub --override=$PD:$PV > $O/c/L12_pub.log 2>&1; st c_L12_pub $? $O/c/L12_pub.log
REC=$(grep -o 'cur.rec record [0-9]*' $O/c/L12_pub.log | head -1 | awk '{print $3}')
$B/tritest tri $S/g3/L12/cur.rec ${REC:--1} 1 > $O/c/err_orbits.native 2> $O/c/err_orbits.err
rc=$?; [ -s $O/c/err_orbits.native ] || rc=1; st c_err_orbits $rc $O/c/err_orbits.err
# (GR-9 review, finding 1) the prediction's weights from production too: the record is outside G9-a's sample
$PYN $H/gr9_ref.py sample tri $S/g3/L12/cur.rec ${REC:--1} 1 > $O/c/err_orbits.prod 2> $O/c/err_orbits_prod.err
rc=$?; [ -s $O/c/err_orbits.prod ] || rc=1; st c_err_orbits_prod $rc $O/c/err_orbits_prod.err

echo "## G9-d, G9-e at L = 13 $(date -Is)"
$PY $H/gr9_prep.py family $FAM $D/plrun --out=$O/e/family.bin > $O/e/prep.log 2>&1; st e_prep $? $O/e/prep.log
/usr/bin/time -v $B/pltri l13 $D/plrun/export/S $D/plrun/ckpt/recs.seg $O/e/family.bin $D/in/g3none_L13 $O/e/L13 \
    --budget-gib=$BUDGET > $O/e/L13.log 2>&1
st e_pltri $? $O/e/L13.log
listing $D/plrun > $O/e/plrun_listing_after.txt

echo "## judge $(date -Is)"
$PY $H/gr9_check.py judge --dir=$O --gr8l=$G8L --out=$O/verdict.json
rm -f $O/b/L*.ref.tsv
echo "## done $(date -Is)"
