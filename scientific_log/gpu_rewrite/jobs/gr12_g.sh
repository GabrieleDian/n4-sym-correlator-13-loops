#!/bin/bash
# gpu_rewrite GR-12, G alone (GR12_PREREG.md Amendment 1): the gate's L = 9 export twice, at 128 and at 63 processes,
# in fresh directories; harness/gr12_check.py g decides. Submit FROM A FROZEN WORKTREE, from its root.
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --constraint=75F3&512G
#SBATCH --time=00:30:00
#SBATCH --job-name=gr12_g
#SBATCH --output=/data/dust/user/gdian/gpu_scratch/logs/%x_%j.out
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
source scientific_log/gpu_rewrite/jobs/gr12_common.sh
O=${GR12_OUT:-$S/gr12/g}
header "gr12 g"
rm -rf $O; mkdir -p $O/L9 $O/L9g
: > $O/steps.jsonl
R9=$S/gr8c_folddev/run/run
run L9.export $O/L9.export.log $X export --L=9 --source=run:$R9 --work=$O/work/L9 --out=$O/L9/f_graph_9.parquet \
    --procs=128 --report=$O/L9.export.json --label="gate leg L9"
run L9g.export $O/L9g.export.log $X export --L=9 --source=run:$R9 --work=$O/work/L9g --out=$O/L9g/f_graph_9.parquet \
    --procs=63 --report=$O/L9g.export.json --label="gate leg L9"
echo "## judge $(date -Is)"
$PY $H/gr12_check.py g --dir=$O --out=$O/verdict.json
rm -rf $O/work
echo "## done $(date -Is)"
