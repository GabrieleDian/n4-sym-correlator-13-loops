"""gpu_rewrite GR-12, after the verdict: the coefficient -42 of f_graph_13.parquet (the owner: "-42 e' il valore che ci
aspettiamo. controlla che sia l'anti-prism"). The 16-point anti-prism C_16(1,2) is an L = 12 f-graph (A_8 = -42); at
L = 13 (17 vertices) no anti-prism exists, so the expected carrier of -42 is its rung pre-image. This script:
  - scans the file's Coefficients column for the character of -42 and reads every f-graph carrying it;
  - applies the square (rung) rule (rules/square.py) to each and compares the image's certificate with C_16(1,2)'s;
  - builds every rung pre-image of C_16(1,2) (delete an edge u1-u3 with a 4-cycle u1 u2 u3 u4 around it, add a
    vertex z on u1..u4 and the numerator x[u2,u4]) and dedups them by certificate.
Exit 0 iff the file carries -42 on exactly one f-graph, that f-graph's rung image is C_16(1,2), and C_16(1,2) has
exactly one rung pre-image up to isomorphism, that f-graph.

    BOOTSTRAP_RULES_ENGINE=nauty PYTHONPATH=src:scripts python gr12_m42.py --file=<f_graph_13.parquet> --out=<json>
(the file in either format: gr12_export.py's three columns, or the released one)
"""
import json
import sys
from fractions import Fraction
from itertools import combinations

import pyarrow.compute as pc
import pyarrow.parquet as pq

from antiprism_probe import antiprism
from bootstrap_rules.datasets import split_numerators
from bootstrap_rules.fgraphs import COEFF_DECODE_ALL
from bootstrap_rules.graph import FGraph, fgraph_from_row
from bootstrap_rules.rules.square import square_moves
from bootstrap_rules.symmetry import graph_key, graph_key_auts

M = 8  # C_16(1,2): L = 2M - 4 = 12


def carriers(path, ch):
    """Every f-graph of the file whose coefficient is -42: the authors' three columns (one character per numerator), or
    the released format (one f-graph per row, coeff_num / coeff_den)."""
    f = pq.ParquetFile(path)
    off, out = 0, []
    if "coeff_num" in f.schema_arrow.names:
        for g in range(f.metadata.num_row_groups):
            t = f.read_row_group(g, columns=["Dial", "Numerator", "coeff_num", "coeff_den"])
            hit = pc.and_(pc.equal(t.column("coeff_num"), -42), pc.equal(t.column("coeff_den"), 1))
            for i in pc.indices_nonzero(hit).to_pylist():
                out.append({"row": off + i, "numerator_index": None, "dial": t.column("Dial")[i].as_py(),
                            "numerator": t.column("Numerator")[i].as_py()})
            off += t.num_rows
        return out
    for g in range(f.metadata.num_row_groups):
        col = f.read_row_group(g, columns=["Coefficients"]).column(0)
        idx = pc.indices_nonzero(pc.match_substring(col, ch)).to_pylist()
        if idx:
            t = f.read_row_group(g)
            for i in idx:
                r = t.slice(i, 1).to_pylist()[0]
                for k, (c, num) in enumerate(zip(r["Coefficients"], split_numerators(r["Numerators"]))):
                    if c == ch:
                        out.append({"row": off + i, "numerator_index": k, "dial": r["Dial"], "numerator": num})
        off += len(col)
    return out


def rung_preimages(img):
    """Every rung pre-image of a numerator-free image, as {cert: (u1, u2, u3, u4)}."""
    solid = {e for e, m in img.adj.items() if m > 0}
    nb = img.solid_neighbors()
    z = img.n + 1
    out = {}
    for (u1, u3) in sorted(solid):
        for u2, u4 in combinations(sorted(set(nb[u1]) & set(nb[u3])), 2):
            if (min(u2, u4), max(u2, u4)) in solid:
                continue  # the numerator x[u2,u4] would cancel a denominator: not this move's inverse
            adj = {e: m for e, m in img.adj.items() if e != (u1, u3)}
            for u in (u1, u2, u3, u4):
                adj[(u, z)] = 1
            adj[(min(u2, u4), max(u2, u4))] = -1
            fg = FGraph(z, adj)
            if not any(mv.planar and mv.connected and not mv.double_pole
                       and graph_key(mv.fg_image)[0] == graph_key(img)[0]
                       for mv in square_moves(fg).values()):
                continue
            out.setdefault(graph_key(fg)[0], (u1, u2, u3, u4))
    return out


def main(argv):
    o = dict(a[2:].split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    ch = [c for c, v in COEFF_DECODE_ALL.items() if v == Fraction(-42)]
    assert ch == ["7"], ch
    ap = antiprism(M)
    ap_cert, ap_aut = graph_key_auts(ap)[:2]
    found = carriers(o["file"], ch[0])
    for h in found:
        fg = fgraph_from_row(h["dial"], h["numerator"])
        h["cert"] = graph_key(fg)[0]
        h["aut"] = graph_key_auts(fg)[1]
        h["rung_images"] = [{"center": mv.center, "cycle": list(mv.cycle), "planar": mv.planar,
                             "connected": mv.connected, "double_pole": mv.double_pole,
                             "is_antiprism_16": graph_key(mv.fg_image)[0] == ap_cert}
                            for mv in square_moves(fg).values()]
    pre = rung_preimages(ap)
    ok = (len(found) == 1 and any(r["is_antiprism_16"] and r["planar"] for r in found[0]["rung_images"])
          and len(pre) == 1 and found[0]["cert"] in pre)
    rep = {"file": o["file"], "char": ch[0], "value": "-42", "carriers": [
        {k: v for k, v in h.items() if k != "cert"} for h in found],
        "antiprism_16_aut": ap_aut, "antiprism_16_rung_preimages": len(pre),
        "carrier_is_the_preimage": bool(found) and found[0]["cert"] in pre, "ok": ok}
    with open(o["out"], "w") as fh:
        json.dump(rep, fh, indent=1)
    print(json.dumps(rep, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
