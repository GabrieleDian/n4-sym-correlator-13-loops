#!/usr/bin/env python
"""The local system's fast fibre generators against the reference (PROBE-ONLY): G's and Z's cusp equations by
fishnet_local_system.equations_of (embedding split / class walk) against the `unpinch` equations already in
$N4_WORK/fishnets/local_G.json and local_Z.json (`fishnet_threading.py local`), member for member and weight for
weight.

    BOOTSTRAP_RULES_ENGINE=nauty python scripts/fishnet_generator_check.py   # -> $N4_WORK/fishnets/local_system_generator_check.json
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from fishnet_local_system import GEN_COUNT, FGraph, Published12, equations_of  # noqa: E402

E = Path(os.environ.get("N4_WORK", ROOT / "work")) / "fishnets"


def main():
    pub = Published12()
    res = {}
    for name in ("G", "Z"):
        loc = json.load(open(E / f"local_{name}.json"))
        ref = {frozenset((m["digest"], m["weight"]) for m in e["members"]) for e in loc["equations"]}
        me = next(m for e in loc["equations"] for m in e["members"] if m["self"])
        fg = FGraph(max(max(a) for a, _ in me["adj"]), {tuple(a): v for a, v in me["adj"]})
        t = time.time()
        GEN_COUNT.clear()
        eqs = equations_of(fg, set(), pub)
        new = {frozenset((d, str(w)) for d, (w, _) in e[4].items()) for e in eqs}
        res[name] = {"orbits": len(eqs), "identical": new == ref, "generators": dict(GEN_COUNT),
                     "seconds": round(time.time() - t, 1)}
        print(name, res[name], flush=True)
    json.dump(res, open(E / "local_system_generator_check.json", "w"), indent=1)
    ok = all(r["identical"] for r in res.values())
    print("ok" if ok else "MISMATCH: the generators' equations differ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
