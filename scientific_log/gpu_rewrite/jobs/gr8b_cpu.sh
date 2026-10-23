#!/bin/bash
# gpu_rewrite GR-8b, the CPU gate (GR8B_PREREG.md): the native/ CPU build and its unit tests; G8b-a no regression
# (GR-3's shas at L = 8..11, a kill at L = 10, GR-7's L = 12 outputs with the dataset, the integrity controls); G8b-b
# the export binding's controls NB-1..5 and NA-1..5 at L = 10; G8b-d the streamed certifier on GR-7's L = 12 outputs
# and its controls at L = 10; G8b-e the run without a loop-L dataset: the prep at L = 11, 12 and the end-game
# (jobs/gr8b_endgame.sh) at L = 11 and L = 12 (G8b-c's adapter, G8b-f's FV / NF-1 / NF-2, G8b-h's memory and disk);
# G8b-g a productive Phase P (--sweep-sample) at L = 10, 11 and after GR-7's late injection at L = 12. Every step's exit
# code goes to $O/steps.jsonl; harness/gr8b_check.py judge reads $O. Submit FROM A FROZEN WORKTREE, from its root.
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --time=14:00:00
#SBATCH --job-name=gr8b_cpu
#SBATCH --constraint=9554|9534
#SBATCH --output=/data/dust/user/gdian/gpu_scratch/logs/%x_%j.out
cd "$SLURM_SUBMIT_DIR" || exit 1
R=$(pwd)
E=/data/dust/user/gdian/conda/envs/gpu-feasibility
export CCACHE_DISABLE=1 PATH=$E/bin:$PATH
NPROC=$(nproc)
export OMP_NUM_THREADS=$NPROC OMP_PROC_BIND=spread PL_PYTHON=/bin/false
S=/data/dust/user/gdian/gpu_scratch
O=${GR8B_OUT:-$S/gr8b}
B=${GR8B_BUILD:-$S/gr8b_build_cpu_$SLURM_JOB_ID}
SECTIONS=${GR8B_SECTIONS:-"a b d e g"}                             # (a development run may pick some; the gate runs all)
want() { [[ " $SECTIONS " == *" $1 "* ]]; }
H=$R/scientific_log/gpu_rewrite/harness
EV=$R/scientific_log/gpu_rewrite/evidence
PY=$E/bin/python
PYN="env BOOTSTRAP_RULES_ENGINE=nauty PYTHONHASHSEED=0 $PY"
echo "# host $(hostname) | $(lscpu | grep 'Model name' | sed 's/  */ /g') | nproc $NPROC | mem $(free -g | awk '/Mem:/{print $2}') GB | commit $(git rev-parse HEAD) | $(date -Is)"
git status --porcelain --untracked-files=no | head -5
sha256sum scientific_log/gpu_rewrite/evidence/gr8b/expected_gr8b.json scientific_log/gpu_rewrite/GR8B_PREREG.md
my-quota 2>/dev/null | grep dust
rm -rf $O; mkdir -p $O/in $O/ctl $O/nb $O/cert $O/samp
if [ -z "$GR8B_BUILD" ]; then
    cmake -S native -B $B -DPL_GPU=OFF -DPL_CUDA_INCLUDE=$E/targets/x86_64-linux/include > $B.cmake.log 2>&1 || { cat $B.cmake.log; exit 1; }
    cmake --build $B -j 32 > $B.build.log 2>&1 || { tail -50 $B.build.log; exit 1; }
fi
(cd $B && ctest 2>&1 | tee $O/ctest.log | grep -E 'tests passed|tests failed|\*\*\*Failed')
for L in 8 9 10 11; do $PY $H/gr3b_prep.py nzprev $L $O/in/nzprev_L$L.bin > /dev/null; done

step() { printf '{"step": "%s", "exit": %s, "log": "%s"}\n' "$1" "$2" "$3" >> $O/steps.jsonl; echo "  [$1] exit $2 | $(date +%T)"; }
run() { local name=$1 log=$2; shift 2; /usr/bin/time -f "%e s wall, %M KB max RSS" -o $log.time "$@" > $log 2>&1; local rc=$?; step $name $rc $log; return $rc; }
plr() { local name=$1 L=$2 o=$3; shift 3; PL_NZPREV=$O/in/nzprev_L$L.bin run $name $o.log $B/plrun $S/g3/L$L $L $o "$@"; }
p12() { local name=$1 o=$2; shift 2; PL_PACKED_DIR=$R/data/packed_loops_nz run $name $o.log $B/plrun $S/g3/L12 12 $o "$@"; }
disk() { echo "{\"at\": \"$1\", \"du\": \"$(du -sh --apparent-size $O 2>/dev/null | cut -f1)\"}" >> $O/disk_gate.jsonl; }
: > $O/steps.jsonl; : > $O/disk_gate.jsonl
LATE12=$EV/gr7/L12/late_L12.bin
sha256sum $LATE12

if want a; then
echo "## G8b-a: no regression $(date -Is)"
for L in 8 9 10 11; do
    mkdir -p $O/L$L
    plr L$L.full $L $O/L$L/full --export; rm -rf $O/L$L/full/ckpt/graphs.seg $O/L$L/full/ckpt/opened.seg $O/L$L/full/ckpt/records.seg
done
plr L10.kill 10 $O/L10/kill --kill-at=3:stream                                  # (killed: exit 137)
PL_NZPREV=$O/in/nzprev_L10.bin run L10.kill_resume $O/L10/kill.resume.log $B/plrun $S/g3/L10 10 $O/L10/kill --resume
rm -rf $O/L10/kill/ckpt
mkdir -p $O/L12
p12 L12.data.stopS $O/L12/data --stop-after=S
PL_PACKED_DIR=$R/data/packed_loops_nz run L12.data.late $O/L12/data.resume.log $B/plrun $S/g3/L12 12 $O/L12/data --resume --late-inject=$LATE12
rm -rf $O/L12/data/ckpt $O/L12/data/export
disk "L12 with the dataset"
c=$O/ctl/base
plr ctl.base_stopD 10 $c --stop-after=D
for seg in recs.seg graphs.seg; do
    d=$O/ctl/flip_${seg%.seg}; rm -rf $d; cp -r $c $d
    $PY - $d/ckpt/$seg <<'PYF'
import sys
p = sys.argv[1]
b = bytearray(open(p, "rb").read())
b[len(b) // 2] ^= 0x40
open(p, "wb").write(b)
PYF
    (cd $d/ckpt && sha256sum * > ../before.sha)
    plr ctl.flip_${seg%.seg} 10 $d --resume                          # (refused: exit 3)
    (cd $d/ckpt && sha256sum * > ../after.sha)
    cmp -s $d/before.sha $d/after.sha; step ctl.flip_${seg%.seg}_unchanged $? $d/after.sha
done
d=$O/ctl/junk; rm -rf $d; cp -r $c $d
head -c 4096 /dev/urandom >> $d/ckpt/recs.seg
plr ctl.junk_resume 10 $d --resume
d=$O/ctl/magic08; rm -rf $d; cp -r $c $d
$PY - $d/ckpt/ckpt.bin <<'PYF'
import hashlib, sys
p = sys.argv[1]
b = bytearray(open(p, "rb").read())
b[0:8] = b"PLCKPT08"                                      # the previous format's magic, the trailer recomputed
b[-16:] = hashlib.blake2b(bytes(b[:-16]), digest_size=16).digest()
open(p, "wb").write(b)
PYF
plr ctl.magic08 10 $d --resume                                      # (refused: exit 3, "another format")
rm -rf $O/ctl/*/ckpt
fi

if want b; then
echo "## G8b-b: the export binding at L = 10 $(date -Is)"
[ -d $O/L10/full ] || { plr L10.full 10 $O/L10/full --export; }
run in.g3none10 $O/in/g3none10.log $PY $H/gr8b_prep.py g3none 10 $O/in/g3none_L10
run NA.cert10 $O/nb/cert10.log $PY $H/gr8b_cert.py $O/L10/full --procs=$NPROC --out=$O/nb/cert10.json
[ -d $O/L9/full ] || { plr L9.full 9 $O/L9/full --export; }
run NA.cert9 $O/nb/cert9.log $PY $H/gr8b_cert.py $O/L9/full --procs=$NPROC --out=$O/nb/cert9.json
$PY -c "
import json; j = json.load(open('$O/nb/cert10.json')); j['verdict'] = 'FAIL'; json.dump(j, open('$O/nb/cert_fail.json', 'w'))"
ad() { local name=$1 log=$2; shift 2; run $name $log $PYN $H/gr8b_adapt.py run "$@" --procs=$NPROC; }
ad NA.good $O/nb/na_good.log $O/L10/full/export/final $O/nb/rd_good --certified=$O/nb/cert10.json
ad NA-1 $O/nb/na1.log $O/L10/full/export/final $O/nb/rd_na1
ad NA-2 $O/nb/na2.log $O/L10/full/export/final $O/nb/rd_na2 --certified=$O/nb/cert_fail.json
ad NA-3 $O/nb/na3.log $O/L10/full/export/final $O/nb/rd_na3 --certified=$O/nb/cert9.json
ad NA-4 $O/nb/na4.log $O/L10/full/export/final $O/nb/rd_na4 --certified=$O/nb/cert10.json --mutate-drop
ad NA-5 $O/nb/na5.log $O/L10/full/export/final $O/nb/rd_na5 --certified=$O/nb/cert10.json --mutate-registry
for k in NB-1 NB-2 NB-3; do                       # the edits after the certification (refused by its sha256 or summary's)
    cp -a $O/L10/full $O/nb/$k; $PY $H/gr8b_ctl.py $k $O/nb/$k > /dev/null
    $PY $H/gr8b_cert.py $O/nb/$k --procs=$NPROC --out=$O/nb/$k.cert_after.json > /dev/null 2>&1
    ad $k $O/nb/$k.log $O/nb/$k/export/final $O/nb/rd_$k --certified=$O/nb/$k.cert_after.json
done
cp -a $O/L10/full $O/nb/NB-2a; $PY $H/gr8b_cert.py $O/nb/NB-2a --procs=$NPROC --out=$O/nb/NB-2a.cert_before.json > /dev/null
$PY $H/gr8b_ctl.py NB-2 $O/nb/NB-2a > /dev/null
ad NB-2a $O/nb/NB-2a.log $O/nb/NB-2a/export/final $O/nb/rd_NB-2a --certified=$O/nb/NB-2a.cert_before.json
plr NB-4.stopD 10 $O/nb/nb4 --stop-after=D
ad NB-4.good $O/nb/nb4_good.log $O/nb/nb4/export/D $O/nb/rd_nb4_good
$PY $H/gr8b_ctl.py NB-4 $O/nb/nb4/export/D > /dev/null
ad NB-4 $O/nb/nb4.log $O/nb/nb4/export/D $O/nb/rd_nb4
PL_NZPREV=$O/in/nzprev_L10.bin run NB-5.plrun $O/nb/nb5.plrun.log $B/plrun_mutant_export $O/in/g3none_L10 10 $O/nb/nb5 --export
run NB-5.cert $O/nb/nb5.cert.log $PY $H/gr8b_cert.py $O/nb/nb5 --procs=$NPROC --out=$O/nb/nb5.cert.json
ad NB-5 $O/nb/nb5.log $O/nb/nb5/export/final $O/nb/rd_nb5 --certified=$O/nb/nb5.cert.json
rm -rf $O/nb/rd_* $O/nb/NB-1 $O/nb/NB-2 $O/nb/NB-2a $O/nb/NB-3 $O/nb/nb4 $O/nb/nb5   # (directories only: the logs stay)
fi

if want d; then
echo "## G8b-d: the streamed certifier $(date -Is)"
run cert.gr7_L12 $O/cert/gr7_L12.log $PY $H/gr8b_cert.py $S/gr7/L12/cpu --procs=$NPROC --out=$O/cert/gr7_L12.json
[ -d $O/L10/full ] || { plr L10.full 10 $O/L10/full --export; }
for t in val rhs unval short side; do
    mkdir -p $O/cert/$t; for f in emit.bin records.bin records.idx summary.json; do cp $O/L10/full/$f $O/cert/$t/; done
done
$PY - $O/cert <<'PYC'
import sys, struct, numpy as np
C = sys.argv[1]
EMIT = np.dtype([("idx", "<i8"), ("stat", "u1"), ("dropped", "u1"), ("known", "u1"), ("pad", "u1"), ("val", "<i4"), ("born", "<i4"), ("valued", "<i4")])
em = np.fromfile(f"{C}/val/emit.bin", dtype=EMIT); i = int(np.nonzero((em["known"] == 1) & (em["val"] != 0))[0][0]); em["val"][i] += 65536; em.tofile(f"{C}/val/emit.bin")
b = bytearray(open(f"{C}/rhs/records.bin", "rb").read()); rv = struct.unpack_from("<q", b, 4)[0]; struct.pack_into("<q", b, 4, rv + 1); open(f"{C}/rhs/records.bin", "wb").write(b)
em = np.fromfile(f"{C}/unval/emit.bin", dtype=EMIT); i = int(np.nonzero(em["known"] == 1)[0][0]); em["known"][i] = 0; em.tofile(f"{C}/unval/emit.bin")
b = open(f"{C}/short/records.bin", "rb").read(); open(f"{C}/short/records.bin", "wb").write(b[:-1])
b = bytearray(open(f"{C}/side/records.idx", "rb").read()); struct.pack_into("<q", b, 40, struct.unpack_from("<q", b, 40)[0] + 12); open(f"{C}/side/records.idx", "wb").write(b)
PYC
for t in val rhs unval short side; do run cert.$t $O/cert/$t.log $PY $H/gr8b_cert.py $O/cert/$t --procs=$NPROC --out=$O/cert/$t.json; done
rm -rf $O/cert/val $O/cert/rhs $O/cert/unval $O/cert/short $O/cert/side
fi

if want e; then
echo "## G8b-e: the run without a loop-L dataset $(date -Is)"
for L in 11 12; do run in.g3none$L $O/in/g3none$L.log $PY $H/gr8b_prep.py g3none $L $O/in/g3none_L$L; done
sha256sum $O/in/g3none_L12/prev.rec $O/in/g3none_L12/prev.val $O/in/g3none_L12/nzprev.bin > $O/in/g3none_L12.sha256
EG_L=11 EG_G3=$O/in/g3none_L11 EG_OUT=$O/eg11 EG_B=$B EG_STOP_CONTROLS=50 EG_INPUT=auto EG_VALUES=1 EG_STEPS=$O/steps.jsonl \
    bash scientific_log/gpu_rewrite/jobs/gr8b_endgame.sh; step eg11.script $? $O/eg11
disk "L11 end-game"
EG_L=12 EG_G3=$O/in/g3none_L12 EG_OUT=$O/eg12 EG_B=$B EG_STOP_CONTROLS=0 EG_INPUT=nonzero EG_NF2_REAL=1 EG_STEPS=$O/steps.jsonl \
    bash scientific_log/gpu_rewrite/jobs/gr8b_endgame.sh; step eg12.script $? $O/eg12
disk "L12 end-game"
fi

if want g; then
echo "## G8b-g: a productive Phase P after a late injection $(date -Is)"
K=${GR8B_SAMPLE:-1}
for L in 10 11; do
    [ -d $O/L$L/full ] || { plr L$L.full $L $O/L$L/full --export; }
    plr samp.L$L $L $O/samp/L$L --sweep-sample=$K --export
    run samp.L$L.cert $O/samp/L$L.cert.log $PY $H/gr8b_cert.py $O/samp/L$L --procs=$NPROC --out=$O/samp/L$L.cert.json
    rm -rf $O/samp/L$L/ckpt/graphs.seg $O/samp/L$L/ckpt/opened.seg $O/samp/L$L/ckpt/records.seg
done
plr samp.L10.stopD 10 $O/samp/L10d --sweep-sample=$K --stop-after=D
PL_NZPREV=$O/in/nzprev_L10.bin run samp.L10.resume_without $O/samp/L10d.r1.log $B/plrun $S/g3/L10 10 $O/samp/L10d --resume   # (refused)
PL_NZPREV=$O/in/nzprev_L10.bin run samp.L10.resume_other $O/samp/L10d.r2.log $B/plrun $S/g3/L10 10 $O/samp/L10d --resume --sweep-sample=$((K + 1))
rm -rf $O/samp/L10d
[ -d $O/in/g3none_L12 ] || run in.g3none12 $O/in/g3none12.log $PY $H/gr8b_prep.py g3none 12 $O/in/g3none_L12
d=$O/samp/L12
PL_NZPREV=$O/in/g3none_L12/nzprev.bin run samp.L12.stopS $d.log $B/plrun $O/in/g3none_L12 12 $d --sweep-sample=$K --stop-after=S
PL_NZPREV=$O/in/g3none_L12/nzprev.bin run samp.L12.late $d.resume.log $B/plrun $O/in/g3none_L12 12 $d --sweep-sample=$K --resume \
    --late-inject=$LATE12 --export
run samp.L12.cert $d.cert.log $PY $H/gr8b_cert.py $d --procs=$NPROC --out=$d.cert.json
rm -rf $d/ckpt/graphs.seg $d/ckpt/opened.seg $d/ckpt/records.seg $d/ckpt/ckpt.bin
disk "L12 sampled"
fi
du -sh $O
my-quota 2>/dev/null | grep dust
echo "## done $(date -Is)"
