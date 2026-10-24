#!/usr/bin/env python
"""dataset_release: one f-graph per row (the release format), from a file in the authors' three columns.

    python flatten.py flatten --src=<parquet> --L=<L> --out=<parquet> [--override=<dial>|<numerator>=<p/q>]
                              [--label=<text>]
    python flatten.py check   --src=<parquet> --out=<parquet> [--override=...]
    python flatten.py same    <parquet> <parquet>

flatten: the source (Dial / Numerators / Coefficients, one row per denominator, `;`-separated numerators, one
coefficient character each, decoded by COEFF_DECODE_ALL) is written as one row per NONZERO f-graph:
  Dial (string), Numerator (string, '' = 1), coeff_num (int32), coeff_den (int32, > 0),
in the source's order (rows by dial, numerators by string, for the canonical exports), zstd level 9, dictionary
on, 1,000,000 rows per row group, the footer key `n4ds` a JSON object (source and its sha256, counts, override),
written in one pass.
Zero coefficients are dropped. --override replaces one f-graph's value, named by (dial, numerator); it must match
exactly one f-graph whose source value differs, or the run refuses.

check: both files read in step: the flattened sequence must be the source's nonzero f-graphs in the same order,
value for value (the override applied), the (Dial, Numerator) keys strictly increasing when the source is sorted,
and the row count the footer's. Exit 0 iff it all holds.

same: two files of the release format hold the same rows, in the same order (Dial, Numerator, coeff_num, coeff_den);
the footers, which record where each file's source was, are not compared. Exit 0 iff they do. A file rebuilt here and
the downloaded one (scripts/fetch_release.sh) differ in sha256 by their footers alone.
"""
import hashlib
import json
import os
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [f"{ROOT}/src"]

from bootstrap_rules.fgraphs import COEFF_DECODE_ALL  # noqa: E402

ROWS_PER_GROUP = 1_000_000
ZSTD_LEVEL = 9


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def opts(argv):
    return dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in argv if a.startswith("--"))


def parse_override(s):
    if not s:
        return None
    key, val = s.rsplit("=", 1)
    dial, num = key.split("|", 1)
    return (dial, num), Fraction(val)


def source_fgraphs(path):
    """-> iterator of (dial, numerator, Fraction) over the source's nonzero f-graphs, in file order."""
    import pyarrow.parquet as pq
    f = pq.ParquetFile(path)
    for g in range(f.metadata.num_row_groups):
        t = f.read_row_group(g, columns=["Dial", "Numerators", "Coefficients"])
        for dial, ns, cs in zip(*(t.column(c).to_pylist() for c in ("Dial", "Numerators", "Coefficients"))):
            nums = ns.split(";")
            if len(nums) != len(cs):
                raise SystemExit(f"{path}: row {dial}: {len(nums)} numerators, {len(cs)} characters")
            for num, ch in zip(nums, cs):
                v = Fraction(COEFF_DECODE_ALL[ch])
                if v:
                    yield dial, num, v


def lookup_tables():
    """coefficient character (a byte) -> numerator / denominator, as 256-entry int64 tables; -1 = not a character."""
    import numpy as np
    num = np.full(256, 0, dtype=np.int64)
    den = np.full(256, -1, dtype=np.int64)
    for ch, v in COEFF_DECODE_ALL.items():
        b = ch.encode("ascii")
        assert len(b) == 1
        v = Fraction(v)
        num[b[0]], den[b[0]] = v.numerator, v.denominator
    return num, den


def flatten_group(t, num_lut, den_lut):
    """One source row group -> (Dial, Numerator, coeff_num, coeff_den) arrays of its nonzero f-graphs, vectorized:
    numerators split on ';', each row's coefficient string one byte per numerator."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    nums = pc.split_pattern(t.column("Numerators"), ";")
    cs = t.column("Coefficients").to_pylist()
    lens = pc.list_value_length(nums).to_numpy(zero_copy_only=False)
    if not np.array_equal(lens, np.fromiter((len(c) for c in cs), dtype=lens.dtype, count=len(cs))):
        raise SystemExit("a row whose numerator count is not its coefficient count")
    codes = np.frombuffer("".join(cs).encode("ascii"), dtype=np.uint8)
    cn, cd = num_lut[codes], den_lut[codes]
    if (cd < 0).any():
        raise SystemExit("an unknown coefficient character")
    keep = cn != 0
    parent = pc.list_parent_indices(nums)
    dial = pc.take(t.column("Dial"), parent).filter(pa.array(keep))
    num = pc.list_flatten(nums).filter(pa.array(keep))
    return dial, num, cn[keep], cd[keep]


def cmd_flatten(o):
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    src, out, L = o["src"], o["out"], int(o["L"])
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; refuse")
    ov = parse_override(o.get("override"))
    schema = pa.schema([("Dial", pa.string()), ("Numerator", pa.string()),
                        ("coeff_num", pa.int32()), ("coeff_den", pa.int32())])
    num_lut, den_lut = lookup_tables()
    tmp = out + ".tmp"
    w = pq.ParquetWriter(tmp, schema, compression="zstd", compression_level=ZSTD_LEVEL, use_dictionary=True)
    f = pq.ParquetFile(src)
    n = applied = 0
    old = None
    hist = {}
    pend = []
    pend_n = 0

    def flush(final=False):
        nonlocal pend, pend_n
        while pend_n >= ROWS_PER_GROUP or (final and pend_n):
            tb = pa.concat_tables(pend)
            k = min(ROWS_PER_GROUP, tb.num_rows)
            w.write_table(tb.slice(0, k), row_group_size=ROWS_PER_GROUP)
            rest = tb.slice(k)
            pend, pend_n = ([rest] if rest.num_rows else []), rest.num_rows
    for g in range(f.metadata.num_row_groups):
        dial, num, cn, cd = flatten_group(f.read_row_group(g, columns=["Dial", "Numerators", "Coefficients"]),
                                          num_lut, den_lut)
        if ov:
            hit = pc.and_(pc.equal(dial, ov[0][0]), pc.equal(num, ov[0][1])).to_numpy(zero_copy_only=False)
            for i in np.flatnonzero(hit):
                old = Fraction(int(cn[i]), int(cd[i]))
                cn[i], cd[i] = ov[1].numerator, ov[1].denominator
                applied += 1
        if np.abs(cn).max(initial=0) >= 2 ** 31 or cd.max(initial=0) >= 2 ** 31:
            raise SystemExit("a coefficient outside int32")
        for (a, b), c in zip(*np.unique(np.stack([cn, cd], axis=1), axis=0, return_counts=True)):
            k = str(Fraction(int(a), int(b)))
            hist[k] = hist.get(k, 0) + int(c)
        pend.append(pa.table({"Dial": dial, "Numerator": num, "coeff_num": pa.array(cn.astype(np.int32)),
                              "coeff_den": pa.array(cd.astype(np.int32))}, schema=schema))
        pend_n += len(cn)
        n += len(cn)
        flush()
    flush(final=True)
    if ov and (applied != 1 or old == ov[1]):
        w.close()
        os.unlink(tmp)
        raise SystemExit(f"override matched {applied} f-graphs (old value {old}); refuse")
    meta = {"loop": L, "vertices": L + 4, "fgraphs": n, "source": os.path.realpath(src),
            "source_sha256": sha256_file(src), "nonzero_only": True,
            "columns": "Dial, Numerator (authors' notation, '' = 1), coeff_num, coeff_den (> 0)",
            "override": None if not ov else {"dial": ov[0][0], "numerator": ov[0][1], "from": str(old),
                                             "to": str(ov[1])},
            "values": dict(sorted(hist.items(), key=lambda kv: Fraction(kv[0]))), "label": o.get("label", "")}
    w.add_key_value_metadata({"n4ds": json.dumps(meta)})     # the footer, written at close
    w.close()
    os.rename(tmp, out)
    rep = {**meta, "out": out, "bytes": os.path.getsize(out), "sha256": sha256_file(out)}
    json.dump(rep, open(out + ".flatten.json", "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("loop", "fgraphs", "bytes", "sha256", "override")}))


def cmd_check(o):
    import pyarrow.parquet as pq
    src, out = o["src"], o["out"]
    ov = parse_override(o.get("override"))
    f = pq.ParquetFile(out)
    meta = json.loads(f.metadata.metadata[b"n4ds"])
    it = source_fgraphs(src)
    n = mism = order = applied = 0
    prev = None
    first_bad = None
    for g in range(f.metadata.num_row_groups):
        t = f.read_row_group(g)
        for row in zip(*(t.column(c).to_pylist() for c in ("Dial", "Numerator", "coeff_num", "coeff_den"))):
            try:
                dial, num, v = next(it)
            except StopIteration:
                mism += 1
                first_bad = first_bad or ("extra row", row)
                continue
            if ov and (dial, num) == ov[0]:
                v = ov[1]
                applied += 1
            if row != (dial, num, v.numerator, v.denominator) or row[3] <= 0:
                mism += 1
                first_bad = first_bad or ("differs", row, (dial, num, str(v)))
            key = (row[0], row[1])
            if prev is not None and not prev < key:
                order += 1
            prev = key
            n += 1
    rest = sum(1 for _ in it)
    ok = (mism == 0 and rest == 0 and n == meta["fgraphs"] == f.metadata.num_rows and order == 0
          and (not ov or applied == 1))
    rep = {"out": out, "src": src, "rows": n, "footer_fgraphs": meta["fgraphs"], "mismatches": mism,
           "source_rows_left": rest, "order_violations": order, "override_applied": applied,
           "first_bad": first_bad, "ok": ok, "sha256": sha256_file(out)}
    json.dump(rep, open(out + ".check.json", "w"), indent=1, default=str)
    print(json.dumps({k: rep[k] for k in ("rows", "mismatches", "source_rows_left", "order_violations",
                                          "override_applied", "ok")}))
    return 0 if ok else 1


def cmd_same(paths):
    import pyarrow as pa
    import pyarrow.parquet as pq
    cols = ["Dial", "Numerator", "coeff_num", "coeff_den"]
    want = pa.schema([("Dial", pa.string()), ("Numerator", pa.string()), ("coeff_num", pa.int32()),
                      ("coeff_den", pa.int32())])
    for x in paths:
        got = pq.ParquetFile(x).schema_arrow
        if not all(got.field(c).type == want.field(c).type for c in cols if c in got.names) or \
                not set(cols) <= set(got.names):
            print(f"REFUSED: {x} is not a file of the release format ({', '.join(cols)})")
            return 2

    def tables(path):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1_000_000, columns=cols):
            yield pa.Table.from_batches([batch])

    ia, ib = tables(paths[0]), tables(paths[1])
    ra = rb = None
    n = 0
    while True:
        while ra is None or ra.num_rows == 0:
            ra = next(ia, False)
            if ra is False:
                break
        while rb is None or rb.num_rows == 0:
            rb = next(ib, False)
            if rb is False:
                break
        if ra is False or rb is False:
            if ra is not rb:
                print(f"DIFFER: one file ends after {n:,} rows")
                return 1
            break
        k = min(ra.num_rows, rb.num_rows)
        xa, xb = ra.slice(0, k), rb.slice(0, k)
        if not xa.equals(xb):
            la, lb = xa.to_pylist(), xb.to_pylist()
            j = next(j for j in range(k) if la[j] != lb[j])
            print(f"DIFFER at row {n + j:,}: {la[j]} vs {lb[j]}")
            return 1
        n += k
        ra, rb = ra.slice(k), rb.slice(k)
    print(f"SAME: {n:,} rows")
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "same":
        if len(a) != 3:
            raise SystemExit(__doc__)
        sys.exit(cmd_same(a[1:]))
    sys.exit({"flatten": cmd_flatten, "check": cmd_check}[a[0]](opts(a[1:])) or 0)
