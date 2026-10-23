#!/usr/bin/env python
"""The published planar-graph data of arXiv:2503.15593, decoded to text by scripts/decode_published.wl, as the parquet
files the pipeline reads: data/f_graphs/f_graph_<L>.parquet, columns Dial / Coefficients / Numerators.

    python scripts/published_to_parquet.py <decoded dir> <loop> [<loop> ...] [--out=data/f_graphs]
                                           [--compare=<dir of reference parquet files>]

Each input line is "dial|coefficients|numerators"; a trivial numerator (a single space) is stored as the empty string.
The row and f-graph counts are checked against the published ones; with --compare every row is checked against a
reference parquet file, column by column.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

ROWS = {1: 1, 2: 1, 3: 1, 4: 3, 5: 7, 6: 31, 7: 164, 8: 1430, 9: 13936, 10: 152009, 11: 1697302, 12: 19212867}
FGRAPHS = {4: 3, 5: 7, 6: 36, 7: 220, 8: 2707, 9: 42979, 10: 898353, 11: 22024902, 12: 619981403}
BATCH = 500_000


def rows(path):
    with open(path) as f:
        for k, line in enumerate(f, 1):
            line = line.rstrip("\n")
            parts = line.split("|")
            if len(parts) != 3:
                raise SystemExit(f"{path}:{k}: {len(parts)} fields")
            dial, coeffs, nums = parts
            if nums == " ":
                nums = ""
            if len(coeffs) != len(nums.split(";")):
                raise SystemExit(f"{path}:{k}: {len(coeffs)} coefficients for {len(nums.split(';'))} numerators")
            yield dial, coeffs, nums


def convert(L, src, dst):
    import pyarrow as pa
    import pyarrow.parquet as pq
    schema = pa.schema([("Dial", pa.string()), ("Coefficients", pa.string()), ("Numerators", pa.string())])
    dst.parent.mkdir(parents=True, exist_ok=True)
    n = nf = 0
    buf = ([], [], [])
    with pq.ParquetWriter(dst, schema) as w:
        def flush():
            if buf[0]:
                w.write_table(pa.table({"Dial": buf[0], "Coefficients": buf[1], "Numerators": buf[2]}, schema=schema))
                for b in buf:
                    b.clear()
        for d, c, m in rows(src):
            buf[0].append(d); buf[1].append(c); buf[2].append(m)
            n += 1
            nf += len(c)
            if len(buf[0]) == BATCH:
                flush()
        flush()
    ok = n == ROWS[L] and (L not in FGRAPHS or nf == FGRAPHS[L])
    print(f"loop {L}: {n:,} rows, {nf:,} f-graphs -> {dst} {'(counts as published)' if ok else '(COUNTS DIFFER)'}")
    return ok


def compare(dst, ref):
    import pyarrow.parquet as pq
    a = pq.read_table(dst).to_pydict()
    b = pq.read_table(ref, columns=["Dial", "Coefficients", "Numerators"]).to_pydict()
    same = all(a[k] == b[k] for k in ("Dial", "Coefficients", "Numerators"))
    print(f"  against {ref}: {'identical rows' if same else 'DIFFERENT'}")
    return same


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
    src_dir, loops = Path(args[0]), [int(x) for x in args[1:]]
    out = Path(opts.get("out", REPO / "data" / "f_graphs"))
    ok = True
    for L in loops:
        dst = out / f"f_graph_{L}.parquet"
        ok &= convert(L, src_dir / f"f_graph_{L}.txt", dst)
        if "compare" in opts:
            ok &= compare(dst, Path(opts["compare"]) / f"f_graph_{L}.parquet")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
