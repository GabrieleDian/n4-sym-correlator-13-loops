#!/bin/bash
# gpu_rewrite GR-3b, the CPU leg (GR3b_PREREG.md): the native/ CPU build and its unit tests; the inputs and the
# populations (harness/gr3b_prep.py); R-a production's digest (pdigest, + the NOMEMO control); R-b the captured corpus
# (+ the WALK_DATAORDER and EULER_PLANAR controls); R-c the wider population against production's reference
# (harness/gr3b_ref.py); R-d / R-e plrun at L = 8..11 with the native residue pass and no Python (PL_PYTHON=/bin/false).
# Submit FROM A FROZEN WORKTREE, from its root (with its data/ symlink).
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --time=04:00:00
#SBATCH --job-name=gr3b_cpu
#SBATCH --constraint=9554
#SBATCH --output=/data/dust/user/gdian/gpu_scratch/logs/%x_%j.out
cd "$SLURM_SUBMIT_DIR" || exit 1
E=/data/dust/user/gdian/conda/envs/gpu-feasibility
export CCACHE_DISABLE=1 PATH=$E/bin:$PATH
NPROC=$(nproc)
S=/data/dust/user/gdian/gpu_scratch
O=$S/gr3b
B=$S/gr3b_build_cpu_$SLURM_JOB_ID
G1=$S/g1
H=scientific_log/gpu_rewrite/harness
PY=$E/bin/python
echo "# host $(hostname) | $(lscpu | grep 'Model name' | sed 's/  */ /g') | nproc $NPROC | commit $(git rev-parse HEAD) | $(date -Is)"
git status --porcelain --untracked-files=no | head -5
du -sh $E | sed 's/^/# env size /'
rm -rf $O/in $O/ra $O/rb $O/rc $O/L*/cpu
mkdir -p $O/in $O/ra $O/rb $O/rc
cmake -S native -B $B -DPL_GPU=OFF -DPL_CUDA_INCLUDE=$E/targets/x86_64-linux/include > $B.cmake.log 2>&1 || { cat $B.cmake.log; exit 1; }
cmake --build $B -j 32 > $B.build.log 2>&1 || { tail -50 $B.build.log; exit 1; }
(cd $B && OMP_NUM_THREADS=$NPROC ctest 2>&1 | grep -E 'tests passed|tests failed|\*\*\*Failed')

echo "## inputs and populations $(date -Is)"
for L in 8 9 10 11; do $PY $H/gr3b_prep.py nzprev $L $O/in/nzprev_L$L.bin; done | tee $O/in/prep_nzprev.jsonl
for L in 8 9 10 11; do $PY $H/gr3b_prep.py nonmap $L $O/in; done | tee $O/in/prep_nonmap.jsonl
$PY $H/gr3b_prep.py pairs 9 $O/in/pairs_9.bin --classes=0,2,3,4,5,6,7 --procs=$NPROC | tee $O/in/prep_pairs_9.json
$PY $H/gr3b_prep.py pairs 10 $O/in/pairs_10.bin --classes=2,3,4,5,6,7 --procs=$NPROC | tee $O/in/prep_pairs_10.json
$PY $H/gr3b_prep.py oracle 11 50 $O/in/oracle_11.bin | tee $O/in/prep_oracle_11.json
$PY $H/gr3b_prep.py index 11 100 1000 $O/in/index_11.bin | tee $O/in/prep_index_11.json

echo "## R-a: production's digest $(date -Is)"
for L in 8 9 10 11 12; do
    n=$(( $(stat -c %s $G1/loop_$L.rec) / 192 )); per=$(( n / 200 + 1 ))
    seq 0 $per $((n - 1)) | xargs -P $NPROC -I{} sh -c "$B/pdigest map $G1/loop_$L.rec $G1/loop_$L.dig {} \$(( {} + $per ))" > $O/ra/map_L$L.json
    python3 -c "import json; r=[json.loads(x) for x in open('$O/ra/map_L$L.json')]; print('  map loop $L:', sum(x['checked'] for x in r), 'checked,', sum(x['mismatches'] for x in r), 'mismatches,', len(r), 'parts')"
done
for L in 8 9 10 11; do $B/pdigest graphs $O/in/graphs_$L.bin | tee $O/ra/graphs_L$L.json | sed "s/^/  graphs loop $L: /"; done
$B/pdigest_nomemo map $G1/loop_9.rec $G1/loop_9.dig | tee $O/ra/nomemo_L9.json | sed 's/^/  NOMEMO control loop 9: /'

echo "## R-b: the captured corpus $(date -Is)"
WT=$PWD
(cd $S/gr3b_prof && sha256sum -c --quiet $WT/scientific_log/gpu_rewrite/evidence/gr3b/profile/corpus_sha256.txt) && echo "  corpus sha256 OK (the profile job's capture, ad13172)" || echo "  CORPUS SHA256 MISMATCH"
for v in "" _walkdata _euler; do
    out=$O/rb/rb${v}.jsonl; : > $out
    for L in 10 11; do for f in $S/gr3b_prof/L$L/calls/*.in; do
        base=$(basename ${f%.in}); mode=${base#*_}; [ $mode = pairs ] && a="" || a=$mode
        PL_NZPREV=$O/in/nzprev_L$L.bin $B/rescall$v $a $L $f $O/rb/L${L}_$base$v.native 2>> $O/rb/rescall$v.log
        $PY $H/gr3b_cmp.py call $mode $f ${f%.in}.out $O/rb/L${L}_$base$v.native | python3 -c "import json,sys; d=json.load(sys.stdin); d['call']='L$L/$base'; print(json.dumps(d))" >> $out
    done; done
    python3 -c "import json; r=[json.loads(x) for x in open('$out')]; print('  rescall$v:', len(r), 'calls,', sum(x['units'] for x in r), 'units,', sum(x['mismatches']>0 for x in r), 'calls with mismatches')"
done
grep -h "rescall pairs\|rescall walk\|rescall survey\|rescall index" $O/rb/rescall.log | sed 's/^/  /'

echo "## R-c: the wider population $(date -Is)"
native_each() {   # <mode> <L> <in> <out.each>: rescall --each over NPROC parts, concatenated in order
    local mode=$1 L=$2 in=$3 out=$4 b
    case $mode in pairs|walk) b=196 ;; index) b=16 ;; *) b=192 ;; esac
    local n=$(( $(stat -c %s $in) / b )); local per=$(( n / NPROC + 1 ))
    rm -rf $out.parts; mkdir -p $out.parts
    split -b $(( per * b )) -d -a 4 $in $out.parts/p
    ls $out.parts | xargs -P $NPROC -I{} sh -c "PL_NZPREV=$O/in/nzprev_L$L.bin $B/rescall --each $mode $L $out.parts/{} $out.parts/{}.each 2>> $out.parts/{}.log"
    cat $(ls $out.parts/p???? | sort | sed 's/$/.each/') > $out
    cat $out.parts/*.log | awk '{s+=$(NF-1)} END {printf "  native %s: %.2f s summed over the parts\n", "'$mode'_'$L'", s}'
    rm -rf $out.parts
}
: > $O/rc/rc.jsonl
for spec in "pairs 9 pairs_9" "pairs 10 pairs_10" "survey 9 survey_9" "survey 10 survey_10" "oracle 11 oracle_11" "index 11 index_11"; do
    set -- $spec; mode=$1; L=$2; pop=$3
    t0=$(date +%s.%N)
    $PY $H/gr3b_ref.py $mode $L $O/in/$pop.bin $O/rc/$pop.py.each --procs=$NPROC
    t1=$(date +%s.%N)
    native_each $mode $L $O/in/$pop.bin $O/rc/$pop.native.each
    t2=$(date +%s.%N)
    $PY $H/gr3b_cmp.py each $mode $O/rc/$pop.py.each $O/rc/$pop.native.each | python3 -c "import json,sys; d=json.load(sys.stdin); d['population']='$pop'; d['python_wall_s']=round($t1-$t0,1); d['native_wall_s']=round($t2-$t1,1); print(json.dumps(d))" | tee -a $O/rc/rc.jsonl
done

echo "## R-d / R-e: plrun, native residue pass, no Python $(date -Is)"
for L in 8 9 10 11; do
    echo "## L = $L"
    mkdir -p $O/L$L
    PL_PYTHON=/bin/false PL_NZPREV=$O/in/nzprev_L$L.bin OMP_NUM_THREADS=$NPROC OMP_PROC_BIND=spread \
        /usr/bin/time -f "%e s wall, %M KB max RSS" $B/plrun $S/g3/L$L $L $O/L$L/cpu || echo "plrun L=$L exit $?"
done
echo "# done $(date -Is)"
