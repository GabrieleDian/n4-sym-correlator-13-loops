#!/bin/bash
# Download the released coefficients, loops 1-13 (one nonzero f-graph per row; appendix A of the paper), from the
# Hugging Face dataset, and check them against its SHA256SUMS.
#   bash scripts/fetch_release.sh [dir] [L ...]   (default: data/release, every loop; about 5 GB, of which 4.7 GB is
#                                                  loop 13; with loops, only those files)
# Needs the repository's Python environment with the `data` extra (huggingface_hub).
set -euo pipefail
cd "$(dirname "$0")/.."
DIR=${1:-data/release}
if [ $# -gt 0 ]; then shift; fi
REPO=Gabriele-dian/n4-sym-correlator-13-loops
mkdir -p "$DIR"
python - "$REPO" "$DIR" "$@" <<'PY'
import sys
from huggingface_hub import snapshot_download
files = [f"f_graphs/f_graph_{L}.parquet" for L in sys.argv[3:]] or ["f_graphs/*.parquet"]
snapshot_download(repo_id=sys.argv[1], repo_type="dataset", local_dir=sys.argv[2],
                  allow_patterns=files + ["SHA256SUMS", "README.md"])
PY
if [ $# = 0 ]; then
    (cd "$DIR" && sha256sum -c SHA256SUMS)
else
    (cd "$DIR" && for L in "$@"; do
        grep -E "  f_graphs/f_graph_$L\.parquet\$" SHA256SUMS || { echo "loop $L: not in SHA256SUMS" >&2; exit 1; }
    done | sha256sum -c -)
fi
