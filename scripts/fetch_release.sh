#!/bin/bash
# Download the released coefficients, loops 1-13 (one nonzero f-graph per row; appendix A of the paper), from the
# Hugging Face dataset, and check them against its SHA256SUMS.
#   bash scripts/fetch_release.sh [dir]        (default: data/release; about 5 GB, of which 4.7 GB is loop 13)
# Needs the repository's Python environment with the `data` extra (huggingface_hub).
set -euo pipefail
cd "$(dirname "$0")/.."
DIR=${1:-data/release}
REPO=Gabriele-dian/n4-sym-correlator-13-loops
mkdir -p "$DIR"
python - "$REPO" "$DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], repo_type="dataset", local_dir=sys.argv[2],
                  allow_patterns=["f_graphs/*.parquet", "SHA256SUMS", "README.md"])
PY
(cd "$DIR" && sha256sum -c SHA256SUMS)
