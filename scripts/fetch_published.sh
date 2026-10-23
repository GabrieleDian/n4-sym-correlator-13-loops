#!/bin/bash
# Download the published planar-graph data of arXiv:2503.15593 (all f-graphs, zeros included, loops 1..12) from the
# authors' Hugging Face repository, decode it with Mathematica and write data/f_graphs/f_graph_<L>.parquet.
#   bash scripts/fetch_published.sh [loops ...]         (default: 1..12; loop 12 is 3.6 GB compressed and needs a
#                                                        machine with plenty of memory to decode)
# Needs curl, Mathematica's `math` (or set MATH=...) and the repository's Python environment.
set -euo pipefail
cd "$(dirname "$0")/.."
LOOPS=${*:-$(seq 1 12)}
SRC=external/bhst_local_data
DEC=external/bhst_decoded
URL=https://huggingface.co/datasets/shicanxin/correlator_12loops/resolve/main/local_data
mkdir -p "$SRC" "$DEC"
for L in $LOOPS; do
    f=planar_graph_data_$L.txt
    [ -s "$SRC/$f" ] || curl -sSfL -o "$SRC/$f" "$URL/$f"
done
${MATH:-math} -noprompt -script scripts/decode_published.wl "$SRC" "$DEC" $LOOPS
python scripts/published_to_parquet.py "$DEC" $LOOPS
