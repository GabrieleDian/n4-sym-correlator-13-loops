#!/bin/bash
# gpu_rewrite GR-5, the CPU leg (GR5_PREREG.md): the native/ CPU build (plrun + the six mutants) and its unit tests;
# G5-a plrun unchunked at L = 8..11; G5-b chunked (256 MiB) at L = 8..11 and with 4 test passes at L = 11; G5-c the
# stop/kill-and-resume legs (L = 10 every barrier, L = 11 six kill points); G5-d the negative controls.
# Submit FROM A FROZEN WORKTREE, from its root (with its data/ symlink).
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --time=04:00:00
#SBATCH --job-name=gr5_cpu
#SBATCH --constraint=9554
#SBATCH --output=/data/dust/user/gdian/gpu_scratch/logs/%x_%j.out
cd "$SLURM_SUBMIT_DIR" || exit 1
E=/data/dust/user/gdian/conda/envs/gpu-feasibility
export CCACHE_DISABLE=1 PATH=$E/bin:$PATH
NPROC=$(nproc)
export OMP_NUM_THREADS=$NPROC OMP_PROC_BIND=spread PL_PYTHON=/bin/false
S=/data/dust/user/gdian/gpu_scratch
O=${GR5_OUT:-$S/gr5}
B=${GR5_BUILD:-$S/gr5_build_cpu_$SLURM_JOB_ID}
LOOPS=${GR5_LOOPS:-"8 9 10 11"}; LBIG=${GR5_LBIG:-11}; LSTOP=${GR5_LSTOP:-10}   # (smaller in a local smoke test only)
H=scientific_log/gpu_rewrite/harness
PY=$E/bin/python
echo "# host $(hostname) | $(lscpu | grep 'Model name' | sed 's/  */ /g') | nproc $NPROC | commit $(git rev-parse HEAD) | $(date -Is)"
git status --porcelain --untracked-files=no | head -5
sha256sum scientific_log/gpu_rewrite/evidence/gr5/expected_gr5.json
rm -rf $O/in $O/L*/cpu_* $O/kill/cpu_* $O/ctl
mkdir -p $O/in $O/kill $O/ctl
if [ -z "$GR5_BUILD" ]; then
    cmake -S native -B $B -DPL_GPU=OFF -DPL_CUDA_INCLUDE=$E/targets/x86_64-linux/include > $B.cmake.log 2>&1 || { cat $B.cmake.log; exit 1; }
    cmake --build $B -j 32 > $B.build.log 2>&1 || { tail -50 $B.build.log; exit 1; }
    (cd $B && ctest 2>&1 | grep -E 'tests passed|tests failed|\*\*\*Failed')
fi
for L in $LOOPS; do $PY $H/gr3b_prep.py nzprev $L $O/in/nzprev_L$L.bin; done

# leg <outdir> <L> <bin> <args...>: one plrun, timed; prints its exit code and its shas (harness/gr5_check.py shas)
leg() {
    local o=$1 L=$2 bin=$3; shift 3
    rm -rf $o; mkdir -p $(dirname $o)
    PL_NZPREV=$O/in/nzprev_L$L.bin /usr/bin/time -f "%e s wall, %M KB max RSS" -o $o.time $bin $S/g3/L$L $L $o "$@" > $o.log 2>&1
    local rc=$?
    echo "  $(basename $(dirname $o))/$(basename $o) $* -> exit $rc | $(cat $o.time | tail -1) | $(grep -m1 -E 'refusal|STOPPED|KILL' $o.log)"
    return $rc
}

echo "## G5-a: unchunked, L = 8..11 $(date -Is)"
for L in $LOOPS; do leg $O/L$L/cpu_full $L $B/plrun --chunk-budget=1TiB; rm -rf $O/L$L/cpu_full/ckpt; done
echo "## G5-b: chunked (256 MiB), L = 8..11; 4 test passes at L = 11 $(date -Is)"
for L in $LOOPS; do leg $O/L$L/cpu_chunk $L $B/plrun --chunk-budget=256MiB; rm -rf $O/L$L/cpu_chunk/ckpt; done
leg $O/L$LBIG/cpu_p4 $LBIG $B/plrun --chunk-budget=256MiB --test-passes=4; rm -rf $O/L$LBIG/cpu_p4/ckpt

echo "## G5-c: stop/kill and resume $(date -Is)"
# resumed <name> <L> <first args> -- <resume args>: the first run, its --resume, the shas into kill/kill.jsonl
resumed() {
    local name=$1 L=$2; shift 2
    local first=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do first+=("$1"); shift; done; shift
    local o=$O/kill/$name
    leg $o $L $B/plrun --chunk-budget=256MiB "${first[@]}"
    local rc1=$?
    mv $o.log $o.first.log; mv $o.time $o.first.time
    PL_NZPREV=$O/in/nzprev_L$L.bin /usr/bin/time -f "%e s wall, %M KB max RSS" -o $o.time $B/plrun $S/g3/L$L $L $o --resume "$@" > $o.log 2>&1
    local rc2=$?
    $PY $H/gr5_check.py shas $o $L --name=$name --first-exit=$rc1 --resume-exit=$rc2 --first-args="${first[*]}" --resume-args="$*" >> $O/kill/kill.jsonl
    tail -1 $O/kill/kill.jsonl | cut -c1-240
    rm -rf $o
}
: > $O/kill/kill.jsonl
NB=$($PY -c "import json; print(json.load(open('$O/L$LSTOP/cpu_chunk/summary.json'))['barriers'])")
for k in $(seq 0 $((NB - 1))); do resumed cpu_L${LSTOP}_stop$k $LSTOP --stop-after=$k --; done
for k in 1:open 1:stream 1:ckpt 2:stream 6:open 6:ckpt; do
    extra=""; [ $k = 1:stream ] && extra="--chunk-budget=1TiB"
    resumed cpu_L${LBIG}_kill_${k/:/_} $LBIG --kill-at=$k -- $extra
done

echo "## G5-d: negative controls $(date -Is)"
: > $O/ctl/controls.jsonl
O=$O/ctl B=$B L=$LSTOP OMP=$NPROC bash $H/gr5_ckctl.sh >> $O/ctl/controls.jsonl
# N4: the stream not truncated on resume, after a kill at 1:stream (L = 11)
o=$O/ctl/n4
leg $o $LBIG $B/plrun_mut_trunc --chunk-budget=256MiB --kill-at=1:stream; rc1=$?
PL_NZPREV=$O/in/nzprev_L$LBIG.bin $B/plrun_mut_trunc $S/g3/L$LBIG $LBIG $o --chunk-budget=256MiB --resume > $o.resume.log 2>&1; rc2=$?
$PY $H/gr5_check.py shas $o $LBIG --name=N4 --first-exit=$rc1 --resume-exit=$rc2 >> $O/ctl/controls.jsonl; rm -rf $o
# M1, M2: the test per chunk; no cross-chunk dedup of new members (L = 11, chunked)
for m in test:M1 pool:M2; do
    o=$O/ctl/${m#*:}
    leg $o $LBIG $B/plrun_mut_${m%:*} --chunk-budget=256MiB; rc=$?
    $PY $H/gr5_check.py shas $o $LBIG --name=${m#*:} --first-exit=$rc --message="$(grep -m1 refusal $o.log)" >> $O/ctl/controls.jsonl; rm -rf $o
done
# F1-F3: the fill passes write one item fewer than their count (L = 8)
for m in cusp:F1 rung:F2 square:F3; do
    o=$O/ctl/${m#*:}
    leg $o 8 $B/plrun_fill_${m%:*} --chunk-budget=256MiB; rc=$?
    $PY $H/gr5_check.py shas $o 8 --name=${m#*:} --first-exit=$rc --message="$(grep -m1 refusal $o.log)" >> $O/ctl/controls.jsonl; rm -rf $o
done
cut -c1-240 $O/ctl/controls.jsonl
echo "# done $(date -Is)"
