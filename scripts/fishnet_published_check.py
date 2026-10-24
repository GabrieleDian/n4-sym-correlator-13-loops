#!/usr/bin/env python
"""Read given loop-12 coefficients straight from the published parquet (data/f_graphs/f_graph_12.parquet, the authors'
file in their own labelling), not through the packed index (PROBE-ONLY): the packed record of each digest gives the
authors' dial and numerator, the parquet row with that dial is read, and the coefficient of that numerator decoded.

    python scripts/fishnet_published_check.py --digests=<hex>,<hex>,... --out=<json>
"""
import json
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from bootstrap_rules.fgraphs import COEFF_DECODE  # noqa: E402

LET = "abcdefghijklmnopq"


def numerator_string(adj):
    pairs = sorted((a, b) for (a, b), m in adj.items() if m < 0 for _ in range(-m))
    if not pairs:
        return ""
    firsts = sorted({a for a, _ in pairs})
    return ",".join(["".join(LET[a - 1] for a in firsts)]
                    + ["".join(LET[b - 1] for a2, b in pairs if a2 == a) for a in firsts])


def main(argv):
    import pyarrow.dataset as ds
    from packed_input import PackedIndex, PackedLoop
    o = dict(x[2:].split("=", 1) for x in argv if x.startswith("--") and "=" in x)
    d = ROOT / "data" / "packed_loops_nz"
    pk = PackedLoop(d / "loop_12.pkl0")
    idx = PackedIndex(d / "loop_12.idx", pk)
    want = {}
    for h in o["digests"].split(","):
        r = idx.find(bytes.fromhex(h))
        if r < 0:                                   # (find returns -1, which would index the last graph)
            raise SystemExit(f"FAIL: {h} is not a nonzero loop-12 graph of {d / 'loop_12.pkl0'}")
        fg = pk.fgraphs[r]
        dial = ",".join("".join(LET[w - 1] for w in nb) for nb in fg.rot)
        want[dial] = (h, numerator_string(fg.adj), pk.coeffs[r])
    t = ds.dataset(str(ROOT / "data" / "f_graphs" / "f_graph_12.parquet")).to_table(
        filter=ds.field("Dial").isin(list(want)), columns=["Dial", "Numerators", "Coefficients"])
    out = {}
    for dial, nums, coeffs in zip(*(t.column(c).to_pylist() for c in ("Dial", "Numerators", "Coefficients"))):
        h, num, packed = want[dial]
        ns = nums.split(";")
        v = Fraction(COEFF_DECODE[coeffs[ns.index(num)]]) if num in ns else None
        out[h] = {"dial": dial, "numerator": num, "published": None if v is None else str(v),
                  "packed": str(packed), "same": v == packed}
    for h in o["digests"].split(","):
        print(h[:12], out.get(h, "NOT FOUND"))
    json.dump(out, open(o["out"], "w"), indent=1)
    bad = [h for h in o["digests"].split(",") if h not in out or out[h]["published"] is None or not out[h]["same"]]
    if bad:
        print(f"FAIL: {len(bad)} digest(s) not found in the published file or not equal to the packed value: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
