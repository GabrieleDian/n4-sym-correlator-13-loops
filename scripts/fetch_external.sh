#!/bin/bash
# Fetch the third-party files that some checks read, into external/ (not shipped with this repository):
#   - the arXiv source of arXiv:2503.15593v1 (Bourjaily, He, Shi, Tang, the 12-loop correlator), whose figure PDFs
#     carry the TikZ source of the authors' fishnet drawings (scripts/fishnet_threading.py, tests/test_fishnet_threading.py)
#     and whose ancillary Mathematica package anc/correlator_tools.m is used by harness/gr12_mma.py (optional).
#   bash scripts/fetch_external.sh
set -euo pipefail
cd "$(dirname "$0")/.."
D=external/arXiv-2503.15593
mkdir -p "$D"
if [ ! -d "$D/figures" ]; then
    curl -sSfL -A "n4-sym-correlator-13-loops" -o "$D/source.tar.gz" https://arxiv.org/e-print/2503.15593v1
    tar -xzf "$D/source.tar.gz" -C "$D"
    rm "$D/source.tar.gz"
fi
ls "$D/figures" | grep -c '\.pdf$' | xargs echo "figure PDFs:"
[ -f "$D/anc/correlator_tools.m" ] && echo "ancillary package: $D/anc/correlator_tools.m"
