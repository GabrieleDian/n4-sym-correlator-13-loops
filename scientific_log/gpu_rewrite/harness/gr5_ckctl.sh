#!/bin/bash
# gpu_rewrite GR-5, the checkpoint controls N1-N3 (GR5_PREREG.md G5-d): a run stopped after barrier 1, then three
# corrupted resumes, each of which must REFUSE (exit 3) with its reason. One json line per control on stdout.
#   O=<scratch dir> B=<build dir> L=<loop> bash gr5_ckctl.sh       (run from the worktree's root)
S=/data/dust/user/gdian/gpu_scratch
L=${L:-10}
export PL_PYTHON=/bin/false PL_NZPREV=${PL_NZPREV:-$O/../in/nzprev_L$L.bin} OMP_NUM_THREADS=${OMP:-32}
[ -f $PL_NZPREV ] || export PL_NZPREV=$S/gr3b/in/nzprev_L$L.bin
base=$O/ckctl_L$L
rm -rf $base; mkdir -p $base
$B/plrun $S/g3/L$L $L $base/run --chunk-budget=4MiB --stop-after=1 > $base/run.log 2>&1 || { echo '{"control": "base", "verdict": "BASE-RUN-FAILED"}'; exit 1; }
check() {  # <name> <dir> <g3dir> <expected message>
    $B/plrun $3 $L $2 --chunk-budget=4MiB --resume > $2.log 2>&1; rc=$?
    msg=$(grep -m1 refusal $2.log | tr -d '"')
    ok=$([ $rc = 3 ] && echo "$msg" | grep -q "$4" && echo CAUGHT || echo NOT-CAUGHT)
    echo "{\"control\": \"$1\", \"exit\": $rc, \"verdict\": \"$ok\", \"message\": \"$msg\"}"
}
# N1: one byte of ckpt.bin flipped
cp -r $base/run $base/n1
python3 -c "
p='$base/n1/ckpt/ckpt.bin'; b=bytearray(open(p,'rb').read()); i=len(b)//2; b[i]^=0x40; open(p,'wb').write(b)"
check N1 $base/n1 $S/g3/L$L "integrity"
# N2: the inputs with one value of prev.val changed
cp -r $base/run $base/n2
mkdir -p $base/g3_n2
for f in prev.rec cur.rec cur.idx; do ln -sf $S/g3/L$L/$f $base/g3_n2/$f; done
python3 -c "
import struct
b=bytearray(open('$S/g3/L$L/prev.val','rb').read()); v=struct.unpack_from('<i',b,0)[0]; struct.pack_into('<i',b,0,v+65536)
open('$base/g3_n2/prev.val','wb').write(b)"
check N2 $base/n2 $base/g3_n2 "other inputs"
# N3: records.seg one byte shorter than recorded
cp -r $base/run $base/n3
python3 -c "
import os; p='$base/n3/ckpt/records.seg'; os.truncate(p, os.path.getsize(p)-1)"
check N3 $base/n3 $S/g3/L$L "the checkpoint recorded"
rm -rf $base
