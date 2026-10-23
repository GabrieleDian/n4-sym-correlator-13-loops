# gpu_rewrite GR-12: sourced by the gr12 job scripts. Run FROM A FROZEN WORKTREE's root (the data/ symlink).
R=$(pwd)
S=/data/dust/user/gdian/gpu_scratch
PY=/data/dust/user/gdian/conda/envs/gpu-feasibility/bin/python
PYN="env BOOTSTRAP_RULES_ENGINE=nauty PYTHONHASHSEED=0 $PY"
H=$R/scientific_log/gpu_rewrite/harness
X="$PYN $H/gr12_export.py"
PROCS=${GR12_PROCS:-$(nproc)}
ME=${SLURM_JOB_ID:-pid$$}
unset $(env | grep -oE '^(BOOTSTRAP_RULES|PIPELINE)_[A-Z_]+' | sort -u) 2>/dev/null
step() { printf '{"step": "%s", "exit": %s, "log": "%s"}\n' "$1" "$2" "$3" >> $O/steps.jsonl; echo "  [$1] exit $2 | $(date +%T)"; }
# run <step> <log> <command...>: the command under /usr/bin/time -v, its exit recorded
run() { local s=$1 l=$2; shift 2; /usr/bin/time -v "$@" > $l 2>&1; local e=$?; step $s $e $l; return $e; }
header() {
    echo "# $1 | job $ME | host $(hostname) | $(lscpu | grep 'Model name' | sed 's/  */ /g') | nproc $(nproc) | procs $PROCS | commit $(git rev-parse HEAD) | $(date -Is)"
    git status --porcelain --untracked-files=no | head -5
    sha256sum scientific_log/gpu_rewrite/GR12_PREREG.md
}
mma() {   # check F (reported): the paper's package on a sample of the file
    type module > /dev/null 2>&1 || source /etc/profile.d/modules.sh
    module load mathematica/14.3 && run F $O/F.log $PY $H/gr12_mma.py --file=$1 --out-dir=$O/F
}
