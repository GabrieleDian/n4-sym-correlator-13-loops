#!/usr/bin/env python
"""Cross-check of fishnet_threading.py's `local` fibres (PROBE-ONLY): for every double-triangle orbit of one f-graph,
the fibre that `unpinch` gives from the built image against the one `sideways_fiber(..., full_lattice=True)` gives
from the f-graph itself by exchange moves, never building the image. Same pre-image digests, and weights in the
ratio |f^vee(image)| exactly (unpinch's |f^vee|/|f^diamond| against the lattice's 1/|f^diamond|; review round 2: one
common ratio alone would pass a uniformly mis-scaled fibre), is what the check asserts.

    BOOTSTRAP_RULES_ENGINE=nauty python scripts/fishnet_fibre_check.py --in=<json> --digest=<hex prefix> --out=<json>
"""
import json
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from bootstrap_rules.canonical import cert_digest  # noqa: E402
from bootstrap_rules.graph import FGraph  # noqa: E402
from bootstrap_rules.highlights import highlight_orbits  # noqa: E402
from bootstrap_rules.pinch import pinch_double_triangle  # noqa: E402
from bootstrap_rules.sideways_gen import sideways_fiber  # noqa: E402
from bootstrap_rules.symmetry import graph_key  # noqa: E402
from bootstrap_rules.unpinch import unpinch  # noqa: E402


def compare(fg):
    _, orbs = highlight_orbits(fg, "double_triangle")
    out = []
    for orb in orbs:
        shared, wings = orb.rep
        u, v = sorted(shared)
        img = pinch_double_triangle(fg, orb.rep)
        kind = ("double pole or disconnected" if img.double_pole or not img.connected
                else "non-planar" if not img.planar else "planar")
        a = {}
        for cand, _, _, c in unpinch(img.fg, img.apex, img.wings):
            d = cert_digest(graph_key(cand)[0])
            a[d] = a.get(d, Fraction(0)) + c
        b = {}
        for cert, aut in sideways_fiber(fg, u, v, wings, full_lattice=True).items():
            d = cert_digest(cert[0])
            b[d] = b.get(d, Fraction(0)) + Fraction(1, aut)
        same = set(a) == set(b)
        ratios = {a[d] / b[d] for d in a if d in b}
        vee = img.aut        # unpinch's weights are |f^vee(I)| / |f^diamond|, the lattice's 1 / |f^diamond|
        out.append({"image": kind, "unpinch": len(a), "lattice": len(b), "same_members": same,
                    "one_ratio": same and len(ratios) == 1, "ratio": str(next(iter(ratios))) if len(ratios) == 1 else None,
                    "image_aut": vee, "normalised": same and ratios == {Fraction(vee)}})
        print(f"{kind:>28}: unpinch {len(a)}, lattice {len(b)}, same members {same}, ratios {sorted(map(str, ratios))}",
              flush=True)
    return out


def main(argv):
    o = dict(x[2:].split("=", 1) for x in argv if x.startswith("--") and "=" in x)
    data = json.load(open(o["in"]))
    data = data.get("fgraphs", data)
    key = [k for k in data if k.startswith(o["digest"])]
    if len(key) != 1:
        raise SystemExit(f"{len(key)} f-graphs match {o['digest']}")
    adj = {tuple(k): v for k, v in data[key[0]]["adj"]}
    rows = compare(FGraph(max(max(k) for k in adj), adj))
    ok = all(r["same_members"] and r["one_ratio"] and r["normalised"] for r in rows)
    json.dump({"fgraph": key[0], "orbits": rows, "ok": ok}, open(o["out"], "w"), indent=1)
    print("ok" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
