#!/usr/bin/env python
"""Streaming f_graph_12.txt -> f_graph_12.parquet converter (WS-D B7 item).

One pass over the 19 212 867-line raw file; each line is
``dial|coefficients|numerators`` (exactly two pipes; the numerators field of
a trivial-numerator row is a single space, stored as the empty string to
match the loop <= 11 parquet convention). Writes row groups of 500k rows so
downstream readers can stream.

Validation: line/field-count assertions per line, total row and f-graph
counts against arXiv:2503.15593 (19 212 867 rows / 619 981 403 f-graphs),
per-row numerators/coefficients parallelism, and a deterministic sample of
rows pushed through the full FGraph parser (weight-4 invariant).
"""

import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from bootstrap_rules.fgraphs import COEFF_DECODE  # noqa: E402
from bootstrap_rules.graph import fgraph_from_row  # noqa: E402

VALID_COEFF_CHARS = frozenset(COEFF_DECODE)

SRC = REPO / "data" / "f_graphs" / "f_graph_12.txt"
DST = REPO / "data" / "f_graphs" / "f_graph_12.parquet"
EXPECT_ROWS = 19_212_867
EXPECT_FGRAPHS = 619_981_403
BATCH = 500_000


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema([("Dial", pa.string()),
                        ("Coefficients", pa.string()),
                        ("Numerators", pa.string())])
    writer = pq.ParquetWriter(DST, schema, compression="zstd")
    dials, coeffs, nums = [], [], []
    n_rows = 0
    n_fgraphs = 0
    t0 = time.time()

    def flush():
        nonlocal dials, coeffs, nums
        if dials:
            writer.write_table(pa.table(
                {"Dial": dials, "Coefficients": coeffs, "Numerators": nums},
                schema=schema))
            dials, coeffs, nums = [], [], []

    with open(SRC, encoding="ascii") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("|")
            if len(parts) != 3:
                raise AssertionError(
                    f"row {n_rows}: {len(parts)} pipe-separated fields")
            dial, coeff, num = parts[0], parts[1], parts[2].strip()
            n_num = num.count(";") + 1 if num else 1
            if n_num != len(coeff):
                raise AssertionError(
                    f"row {n_rows}: {n_num} numerators vs "
                    f"{len(coeff)} coefficient chars")
            if not VALID_COEFF_CHARS.issuperset(coeff):
                raise AssertionError(
                    f"row {n_rows}: coefficient chars "
                    f"{set(coeff) - VALID_COEFF_CHARS} outside COEFF_DECODE")
            if n_rows % 1_000_003 == 0:  # deterministic sparse deep check
                for entry in (num.split(";") if num else [""]):
                    fgraph_from_row(dial, entry)  # asserts weight-4
            dials.append(dial)
            coeffs.append(coeff)
            nums.append(num)
            n_fgraphs += n_num
            n_rows += 1
            if len(dials) >= BATCH:
                flush()
                if n_rows % 2_000_000 < BATCH:
                    print(f"  {n_rows} rows ({time.time() - t0:.0f}s)",
                          flush=True)
    flush()
    writer.close()

    if n_rows != EXPECT_ROWS:
        raise AssertionError(f"row count {n_rows} != {EXPECT_ROWS}")
    if n_fgraphs != EXPECT_FGRAPHS:
        raise AssertionError(f"f-graph count {n_fgraphs} != {EXPECT_FGRAPHS}")
    print(f"OK: {n_rows} rows, {n_fgraphs} f-graphs, "
          f"{DST.stat().st_size / 1e9:.1f} GB parquet, "
          f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
