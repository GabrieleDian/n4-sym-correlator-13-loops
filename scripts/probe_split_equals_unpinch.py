#!/usr/bin/env python
"""T1 completeness gate: split-candidate set == unpinch fibre, ALL k.

`scientific_log/algorithm_revision_and_ideas/` — increment D-17, round-8
finding 2 (the k0 gate only tested the bound and the k = 0 closed form;
this one tests the full Lemma-5 conclusion).

For every cusp orbit of every dataset image at loop L-1 (all sectors):
enumerate the host-split candidate set through the SHIPPED kernels —
`embedding_cusp.embedding_unpinch` on host g (net(w1,w2) <= 0),
`sideways_embed._enumerate_h0_candidates` on host H0 (net = 1,
planar_ok for planar images) — and assert the DT-cert -> |Aut| map
equals `unpinch`'s exactly, member for member, multiplicity for
multiplicity. Read-only; login node; one core.
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__import__("os").environ.get("N4_WORK", ROOT / "work"))      # (docs/REPRODUCE.md, appendix D)


# the populations of eligible cusps (every cusp orbit of every loop-(L-1) image with a planar 3-connected host):
# the paper's, at seven-loop images, and the test's, at six-loop ones
EXPECTED = {7: 1108, 8: 14460}


def main(L):
    from bootstrap_rules.datasets import load_loop
    from bootstrap_rules.embedding_cusp import (embedding_unpinch,
                                                image_faces,
                                                image_is_3_connected)
    from bootstrap_rules.highlights import highlight_orbits
    from bootstrap_rules.sideways_embed import (_enumerate_h0_candidates,
                                                chord_reduced, solid_rotation)
    from bootstrap_rules.symmetry import highlighted_key_fast
    from bootstrap_rules.unpinch import unpinch

    t0 = time.time()
    d = load_loop(L - 1, keep_rotation=True)
    res = Counter()
    bad = []
    for gi, g in enumerate(d.fgraphs):
        sector = "nz" if d.coeffs[gi] != 0 else "z"
        faces_g = image_faces(g)
        planar = True  # dataset images are planar
        _, orbits = highlight_orbits(g, "cusp")
        for o in orbits:
            apex, wings = o.rep
            w = tuple(sorted(wings))
            net = g.adj.get(w, 0)
            if net <= 0:
                if not image_is_3_connected(g):
                    res["skip_g_not_3conn"] += 1
                    continue
                cands = embedding_unpinch(g, apex, w, faces=faces_g)
                split = {}
                for cand, dt_cert, _c in cands:
                    _, dt_aut = highlighted_key_fast(
                        cand,
                        [(min(a, b), max(a, b)) for a in (apex, cand.n)
                         for b in w] + [(apex, cand.n)])
                    split[dt_cert] = int(dt_aut)
            elif net == 1:
                # the host's eligibility decided here, independently of the generator under test: H0 = g minus the
                # chord, planar and 3-connected
                h0 = chord_reduced(g, w)
                rot = solid_rotation(h0)
                if rot is not None:
                    h0.rot = rot
                eligible = rot is not None and image_is_3_connected(h0)
                found = _enumerate_h0_candidates(g, apex, w,
                                                 planar_ok=planar)
                if not eligible:
                    if found is not None:
                        res["MISMATCH"] += 1
                        bad.append([gi, apex, list(w), "candidates for an ineligible host"])
                    else:
                        res["skip_h0_not_3conn"] += 1
                    continue
                if found is None:
                    res["MISMATCH"] += 1
                    bad.append([gi, apex, list(w), "the generator refused an eligible host"])
                    continue
                split = {c: int(a) for c, (_g, a) in found.items()}
            else:
                res["skip_chord_net_ge2"] += 1
                continue
            ref = {dt_cert: int(highlighted_key_fast(
                cand, [(min(a, b), max(a, b)) for a in (apex, cand.n)
                       for b in w] + [(apex, cand.n)])[1])
                for cand, _raw, dt_cert, _c in unpinch(g, apex, w)}
            res[("covered", sector)] += 1
            if split == ref:
                res["EXACT"] += 1
            else:
                res["MISMATCH"] += 1
                bad.append([gi, apex, list(w), len(split), len(ref)])
        if (gi + 1) % 100 == 0:
            print(f"  {gi + 1}/{len(d.fgraphs)} images, "
                  f"{res['EXACT']} exact, {time.time() - t0:.0f}s",
                  flush=True)
    out = {"L": L,
           "covered": {k[1]: v for k, v in res.items()
                       if isinstance(k, tuple)},
           "EXACT": res["EXACT"], "MISMATCH": res["MISMATCH"],
           "skipped": {k: v for k, v in res.items()
                       if isinstance(k, str) and k.startswith("skip")},
           "failures": bad[:40],
           "wall_s": round(time.time() - t0, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"split_equals_unpinch_L{L}.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print(f"wrote {path}")
    covered = sum(out["covered"].values())
    want = EXPECTED.get(L)
    if want is not None and covered != want:
        print(f"FAIL: {covered} cusps covered, the population is {want}")
    return 0 if out["MISMATCH"] == 0 and covered > 0 and (want is None or covered == want) else 1


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1])))
