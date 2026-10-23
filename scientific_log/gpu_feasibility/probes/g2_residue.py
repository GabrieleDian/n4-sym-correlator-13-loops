"""gpu_feasibility G-2: the residue a GPU map-code path would hand back to a CPU canonicaliser (PLAN.md §5 G-2;
judged by the pre-registration committed alone in 87a3de8).

Replays P(11)'s round 0 and sweep 1 from the recorded tables, and the ORACLE's square scans over the graphs those two
discover. Nothing is run through the pipeline: the same production functions are called on the same inputs.
  R0  the cusp orbits of the nonzero loop-10 graphs (`highlight_orbits(G, "cusp")`, as `_r0_orbits`); the key is
      `cert_digest(o.cert)` and the key's image is G itself.
  S1  every double-triangle orbit of every sweep-1 driver (`graphs_L11.parquet`: run_disc_phase = r0,
      run_det_phase in {'', r0}, hs_nonzero), pinched (`pinch_double_triangle`) and keyed by `cert_digest(img.cert)`
      as `_survey_job` does; the new keys are those not opened in R0.
  O   every square face of every loop-11 graph discovered in r0 or s1 (`square_faces`, `apply_square`).
Fibre-key classes (F): direct (simple, connected, planar, 3-connected), h0 (non-planar, chord {w1, w2} of net 1,
H0 = image - chord planar and 3-connected), residue by reason. ORACLE classes (O): dp / np / p3 / pn3, and the face
rule's planarity decision checked against `FGraph.is_solid_planar` on every image it decides.
The loop-(L-1) and loop-L graphs are read from the packed inputs (`data/packed_loops_c1`, PKLOOP02; their rotation
is the dataset's Dial). Engine: nauty, the campaign's (the recorded keys are nauty's).

    python g2_residue.py --procs=250 [--limit=N] [--out=summary.json]
    python g2_residue.py --followup --procs=250 [--out=followup.json]     (review G-2, findings 1, 2, 5, 9)
    python g2_residue.py --selftest
--limit takes the first N graphs of each population (a smoke test; the positive controls then do not apply).
--followup (review G-2): the synthetic face-rule controls; the packed digests == digest_L11.npy; the ORACLE STATUS
replayed on every r0+s1 graph with the GPU-side semantics (face rule; planar 3-connected images looked up by the
production digest in loop 10; planar kappa < 3 images = 0 without a key) against the recorded `oracle_L11.npy`, the
inherited value against the graph's own certified coefficient; and the double-poled square images of ALL loop-11
graphs, located.
"""
import json
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool

os.environ["BOOTSTRAP_RULES_ENGINE"] = "nauty"
# the checkout (or frozen worktree) this file lives in: its src/, scripts/ and data/ (a symlink in a worktree)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, f"{ROOT}/src")
sys.path.insert(0, f"{ROOT}/scripts")

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from bootstrap_rules.canonical import cert_digest  # noqa: E402
from bootstrap_rules.embedding_cusp import image_is_3_connected, trace_faces  # noqa: E402
from bootstrap_rules.graph import FGraph  # noqa: E402
from bootstrap_rules.highlights import highlight_orbits  # noqa: E402
from bootstrap_rules.pinch import pinch_double_triangle  # noqa: E402
from bootstrap_rules.rules.square import apply_square, square_faces  # noqa: E402
from bootstrap_rules.sideways_embed import chord_reduced  # noqa: E402
from packed_input import PackedLoop  # noqa: E402

ORACLE_REC = f"{ROOT}/data/barren_fibres/oracle_L11.npy"   # 0 unknown, 1 zero, 2 inherit 0, 3 inherit != 0
DIGEST_REC = f"{ROOT}/data/barren_fibres/digest_L11.npy"
PK10 = f"{ROOT}/data/packed_loops_c1/loop_10.pkl0"
PK11 = f"{ROOT}/data/packed_loops_c1/loop_11.pkl0"
TAB = f"{ROOT}/data/barren_fibres/graphs_L11.parquet"
EXPECT = {"r0_nonzero_images": 136_433, "r0_keys": 17_652_105, "s1_drivers": 1_920_035,
          "s1_pairs_not_r0": 31_956_421, "s1_new_keys": 14_510_689, "s1_new_nonplanar": 13_557_667,
          "s1_new_planar": 953_022, "oracle_graphs": 9_670_323, "oracle_images": 20_498_282}
FCLS = ["direct", "h0", "double_pole", "disconnected", "planar_kappa_lt3", "chord_net_ne_1", "h0_nonplanar",
        "h0_kappa_lt3"]
_G = {}


def _init():
    _G["l10"] = PackedLoop(PK10)
    _G["l11"] = PackedLoop(PK11)


def fclass(fg, apex, wings):
    """(class index into FCLS, chord-is-the-wing-pair check, dashed multiplicity >= 2)."""
    dpm = any(m <= -2 for m in fg.adj.values())
    if fg.has_double_pole():
        return 2, True, dpm
    if not fg.is_solid_connected():
        return 3, True, dpm
    if fg.is_solid_planar():
        return (0 if image_is_3_connected(fg) else 4), True, dpm
    w1, w2 = sorted(wings)
    if fg.adj.get((w1, w2), 0) != 1:
        return 5, True, dpm
    # the chord fixed by the highlight: the cusp is (apex, w1), (apex, w2), so its wing pair IS the chord's ends
    chord_ok = fg.adj.get(tuple(sorted((apex, w1))), 0) > 0 and fg.adj.get(tuple(sorted((apex, w2))), 0) > 0
    h0 = chord_reduced(fg, (w1, w2))
    if not h0.is_solid_planar():
        return 6, chord_ok, dpm
    return (1 if image_is_3_connected(h0) else 7), chord_ok, dpm


def r0_job(idx):
    l10 = _G["l10"]
    keys, cls, cnt = [], [], Counter()
    for i in idx:
        G = l10.fgraphs[i]
        orbs = highlight_orbits(G, "cusp")[1]
        # a dataset graph: simple, connected and planar, so only its 3-connectivity can put it in the residue
        if G.has_double_pole() or not G.is_solid_connected() or not G.is_solid_planar():
            raise ValueError(f"loop-10 graph {i} is not a simple connected planar graph")
        c, dpm = (0 if image_is_3_connected(G) else 4), any(m <= -2 for m in G.adj.values())
        for o in orbs:
            keys.append(cert_digest(o.cert))
            cls.append(c)
        cnt["dashed_mult_ge2_keys"] += dpm * len(orbs)
    return b"".join(keys), bytes(cls), cnt


def s1_job(idx):
    l11 = _G["l11"]
    keys, cls, flags = [], [], []
    for i in idx:
        F = l11.fgraphs[i]
        for o in highlight_orbits(F, "double_triangle")[1]:
            img = pinch_double_triangle(F, o.rep)
            keys.append(cert_digest(img.cert))
            c, ok, dpm = fclass(img.fg, img.apex, img.wings)
            cls.append(c)
            flags.append((0 if ok else 1) | (2 if dpm else 0))
    return b"".join(keys), bytes(cls), bytes(flags)


def _cofacial(n, solid, rot, a, b):
    for f in trace_faces(n, solid, rot):
        if a in f and b in f:
            return True
    return False


def face_rule(F, z, cyc):
    """The pre-registered GPU-side planarity decision for the square image: True / False, or None = undecided
    (O-fallback). Returns also k (new solid diagonals) and whether they interleave around z."""
    u1, u2, u3, u4 = cyc
    diags = [(u1, u3), (u2, u4)]
    new = []
    for d in diags:
        m = F.adj.get(tuple(sorted(d)), 0)
        if m == 0:
            new.append(d)
    k = len(new)
    rz = F.rot[z - 1]
    pos = {w: t for t, w in enumerate(rz)}
    inter = (pos[u1] - pos[u3]) % 4 == 2       # u1, u3 opposite around z <=> the diagonals alternate
    if k <= 1 or not inter:
        return True, k, inter, None
    # H = G - z + (u1, u3) drawn through z's slot: replace z by u3 at u1 and by u1 at u3, drop z elsewhere
    rot = []
    for v in range(1, F.n + 1):
        if v == z:
            continue
        r = []
        for w in F.rot[v - 1]:
            if w == z:
                if v == u1:
                    r.append(u3)
                elif v == u3:
                    r.append(u1)
                continue
            r.append(w)
        rot.append(r)
    relabel = {old: new for new, old in enumerate([v for v in range(1, F.n + 1) if v != z], start=1)}
    rot = [tuple(relabel[w] for w in r) for r in rot]
    adj = {}
    for v, r in enumerate(rot, start=1):
        for w in r:
            if v < w:
                adj[(v, w)] = 1
    H = FGraph(F.n - 1, adj)
    if not image_is_3_connected(H):
        return None, k, inter, False
    return _cofacial(H.n, list(adj), rot, relabel[u2], relabel[u4]), k, inter, True


def o_job(idx):
    l11 = _G["l11"]
    cnt = Counter()
    for i in idx:
        F = l11.fgraphs[i]
        for z, cyc in square_faces(F):
            mv = apply_square(F, z, cyc)
            cnt["images"] += 1
            if mv.double_pole:
                cnt["O-dp"] += 1
                continue
            planar = mv.planar
            if planar:
                cnt["O-p3" if image_is_3_connected(mv.fg_image) else "O-pn3"] += 1
            else:
                cnt["O-np"] += 1
            pred, k, inter, h3 = face_rule(F, z, cyc)
            cnt[f"k={k}{' interleaving' if inter and k == 2 else ''}"] += 1
            if pred is None:
                cnt["O-fallback"] += 1
                cnt[f"O-fallback {'planar' if planar else 'nonplanar'}"] += 1
            elif pred != planar:
                cnt["face_rule_DISAGREES"] += 1
            else:
                cnt["face_rule_agrees"] += 1
                if h3:
                    cnt[f"decided by the cofacial test ({'planar' if planar else 'nonplanar'})"] += 1
    return cnt


def _init_status():
    _init()
    l10 = _G["l10"]
    _G["c10"] = {bytes(l10._digs[16 * i:16 * i + 16]): l10.coeffs[i] for i in range(l10.n)}
    _G["rec"] = np.load(ORACLE_REC, mmap_mode="r")


def status_job(idx):
    """The ORACLE's status of each graph from the GPU-side semantics, against the recorded one."""
    from bootstrap_rules.symmetry import graph_key
    l11, c10, rec = _G["l11"], _G["c10"], _G["rec"]
    cnt = Counter()
    for i in idx:
        F = l11.fgraphs[i]
        known, zero = None, False
        for z, cyc in square_faces(F):
            mv = apply_square(F, z, cyc)
            if mv.double_pole:
                continue
            pred, _, _, _ = face_rule(F, z, cyc)
            if pred is None:
                pred = mv.fg_image.is_solid_planar()   # the CPU fallback (never taken at L = 11, G-2)
                cnt["fallback_used"] += 1
            if not pred:
                zero = True
                continue
            img = mv.fg_image
            if image_is_3_connected(img):
                v = c10.get(cert_digest(graph_key(img)[0]))
                if v is None:
                    cnt["planar_3conn_image_not_in_loop10"] += 1
                    v = 0
            else:
                v = 0                                   # kappa < 3 => c = 0, no key
                cnt["planar_kappa_lt3_image"] += 1
            if known is not None and known != v:
                cnt["descent_conflict"] += 1
            known = v
        st = (3 if known != 0 else 2) if known is not None else (1 if zero else 0)
        r = int(rec[i])
        cnt[f"status {st} recorded {r}"] += 1
        if st != r:
            cnt["STATUS_MISMATCH"] += 1
        if st in (1, 2) and l11.coeffs[i] != 0:
            cnt["zero_status_but_nonzero_certified"] += 1
        if st == 3 and l11.coeffs[i] != known:
            cnt["inherited_value_differs_from_certified"] += 1
    return cnt


def dp_job(idx):
    l11 = _G["l11"]
    out = []
    for i in idx:
        F = l11.fgraphs[i]
        for z, cyc in square_faces(F):
            if apply_square(F, z, cyc).double_pole:
                out.append(i)
    return out


def _witness(with_xy):
    """Review G-2 finding 2: a square u1u2u3u4 around z, x on u1, u2, u4 and y on u3, u2, u4 ({z, u2, u4} a 3-cut,
    so u2 and u4 share the outer face). Both diagonals are new (k = 2) and interleave. Without x-y the image is
    planar (u2-u4 through the outer face); with x-y drawn round the right-hand side it is not."""
    import math
    z, u1, u2, u3, u4, x, y = range(1, 8)
    xyz = {z: (0, 0), u1: (0, 1), u2: (1, 0), u3: (0, -1), u4: (-1, 0), x: (0, 2), y: (0, -2)}
    edges = [(z, u1), (z, u2), (z, u3), (z, u4), (u1, u2), (u2, u3), (u3, u4), (u4, u1), (x, u1), (x, u2), (x, u4),
             (y, u3), (y, u2), (y, u4)] + ([(x, y)] if with_xy else [])
    ang = {}
    for a, b in edges:
        for p, q in ((a, b), (b, a)):
            if {p, q} == {x, y}:
                ang[(p, q)] = 0.0                 # x-y leaves both ends eastwards, round the right-hand side
            else:
                ang[(p, q)] = math.atan2(xyz[q][1] - xyz[p][1], xyz[q][0] - xyz[p][0])
    rot = []
    for v in range(1, 8):
        nb = [q for (p, q) in ang if p == v]
        rot.append(tuple(sorted(nb, key=lambda q: -ang[(v, q)])))     # clockwise = decreasing angle
    adj = {tuple(sorted(e)): 1 for e in edges}
    F = FGraph(7, adj, rot=tuple(rot))
    nf = len(trace_faces(7, list(adj), rot))
    assert 7 - len(adj) + nf == 2, "the witness rotation is not a planar embedding"
    img_adj = {e: m for e, m in adj.items() if z not in e}
    img_adj[(u1, u3)] = 1
    img_adj[(u2, u4)] = 1
    return F, (z, (u1, u2, u3, u4)), FGraph(7, img_adj).is_solid_planar()


def selftest():
    res = {}
    for with_xy in (False, True):
        F, (z, cyc), truth = _witness(with_xy)
        pred, k, inter, h3 = face_rule(F, z, cyc)
        res[f"witness {'non-planar (x-y)' if with_xy else 'planar'}"] = dict(
            truth=truth, face_rule=pred, k=k, interleaving=inter, H_3connected=h3, agree=pred == truth)
    global _cofacial
    real = _cofacial
    _cofacial = lambda *a: False                        # the mutant: "k = 2 interleaving => non-planar"
    try:
        F, (z, cyc), truth = _witness(False)
        res["mutant (_cofacial == False) on the planar witness"] = dict(
            truth=truth, face_rule=face_rule(F, z, cyc)[0], detected=face_rule(F, z, cyc)[0] != truth)
    finally:
        _cofacial = real
    ok = (res["witness planar"]["agree"] and res["witness non-planar (x-y)"]["agree"]
          and res["witness planar"]["truth"] and not res["witness non-planar (x-y)"]["truth"]
          and res["mutant (_cofacial == False) on the planar witness"]["detected"])
    res["selftest"] = "PASS" if ok else "FAIL"
    return res


def followup(procs, out_path):
    t0 = time.time()
    out = {"selftest": selftest(), "host": os.uname().nodename, "procs": procs}
    l11 = PackedLoop(PK11)
    out["packed_digests_equal_digest_L11_npy"] = bytes(l11._digs) == np.load(DIGEST_REC).tobytes()
    t = pq.read_table(TAB, columns=["run_disc_phase"])
    disc = t.column(0).to_pylist()
    oracle = [i for i in range(len(disc)) if disc[i] in ("r0", "s1")]
    with Pool(procs, initializer=_init_status) as p:
        t1 = time.time()
        cnt = Counter()
        for c in p.imap(status_job, chunks(oracle, 500), chunksize=1):
            cnt.update(c)
        out["status_replay_r0_s1"] = dict(sorted(cnt.items()))
        out["status_replay_graphs"] = len(oracle)
        out["status_seconds"] = round(time.time() - t1, 1)
        t1 = time.time()
        dp = []
        for d in p.imap(dp_job, chunks(list(range(l11.n)), 2000), chunksize=1):
            dp += d
    dps = set(oracle)
    out["double_pole_square_images_all_loop11"] = len(dp)
    out["double_pole_graphs_all_loop11"] = len(set(dp))
    out["double_pole_images_in_r0_s1"] = sum(1 for i in dp if i in dps)
    out["double_pole_graph_phases"] = dict(Counter(disc[i] or "never discovered" for i in set(dp)))
    out["dp_seconds"] = round(time.time() - t1, 1)
    out["seconds"] = round(time.time() - t0, 1)
    s = json.dumps(out, indent=1)
    print(s, flush=True)
    if out_path:
        with open(out_path, "w") as fh:
            fh.write(s + "\n")


def chunks(xs, k):
    return [xs[i:i + k] for i in range(0, len(xs), k)]


def main():
    opt = dict((x[2:] + "=").split("=", 1)[:2] if "=" not in x else x[2:].split("=", 1)
               for x in sys.argv[1:] if x.startswith("--"))
    procs, limit = int(opt.get("procs", 8)), int(opt.get("limit", 0) or 0)
    if "selftest" in opt:
        print(json.dumps(selftest(), indent=1))
        return
    if "followup" in opt:
        return followup(procs, opt.get("out"))
    t0 = time.time()
    out = {"procs": procs, "limit": limit, "host": os.uname().nodename}
    l10 = PackedLoop(PK10)
    nz10 = [i for i in range(l10.n) if l10.coeffs[i] != 0]
    t = pq.read_table(TAB, columns=["graph", "run_disc_phase", "run_det_phase", "hs_nonzero"])
    g = t.column("graph").to_numpy()
    assert (g == np.arange(len(g))).all()
    disc, det = t.column("run_disc_phase").to_pylist(), t.column("run_det_phase").to_pylist()
    nz = t.column("hs_nonzero").to_numpy(zero_copy_only=False)
    drivers = [i for i in range(len(g)) if disc[i] == "r0" and det[i] in ("", "r0") and nz[i]]
    oracle = [i for i in range(len(g)) if disc[i] in ("r0", "s1")]
    if limit:
        nz10, drivers, oracle = nz10[:limit], drivers[:limit], oracle[:limit]
    out["counts"] = {"r0_nonzero_images": len(nz10), "s1_drivers": len(drivers), "oracle_graphs": len(oracle)}
    with Pool(procs, initializer=_init) as p:
        # ---- R0
        t1 = time.time()
        rk, rc, rcnt = [], [], Counter()
        for k, c, cnt in p.imap(r0_job, chunks(nz10, 200), chunksize=1):
            rk.append(k); rc.append(c); rcnt.update(cnt)
        rk, rc = b"".join(rk), b"".join(rc)
        r0keys = {rk[16 * j:16 * j + 16] for j in range(len(rk) // 16)}
        out["counts"]["r0_keys"] = len(r0keys)
        out["counts"]["r0_orbits"] = len(rk) // 16
        out["F_r0"] = {FCLS[c]: n for c, n in Counter(rc).items()}
        out["F_r0"]["dashed_mult_ge2_keys"] = rcnt["dashed_mult_ge2_keys"]
        out["r0_seconds"] = round(time.time() - t1, 1)
        # ---- S1
        t1 = time.time()
        seen = {}
        pairs_not_r0 = 0
        pair_cls = Counter()
        chord_bad = dpm_keys = 0
        for k, c, f in p.imap(s1_job, chunks(drivers, 100), chunksize=1):
            for j in range(len(c)):
                key = k[16 * j:16 * j + 16]
                if key in r0keys:
                    continue
                pairs_not_r0 += 1
                pair_cls[c[j]] += 1
                if key not in seen:
                    seen[key] = c[j]
                    chord_bad += (f[j] & 1) and c[j] == 1
                    dpm_keys += bool(f[j] & 2)
        newc = Counter(seen.values())
        out["counts"].update(s1_pairs_not_r0=pairs_not_r0, s1_new_keys=len(seen),
                             s1_new_nonplanar=sum(n for c, n in newc.items() if c in (1, 5, 6, 7)),
                             s1_new_planar=sum(n for c, n in newc.items() if c in (0, 4)))
        out["F_s1_new_keys"] = {FCLS[c]: n for c, n in newc.items()}
        out["F_s1_pairs"] = {FCLS[c]: n for c, n in pair_cls.items()}
        out["F_s1_h0_chord_not_the_wing_pair"] = int(chord_bad)
        out["F_s1_new_keys_dashed_mult_ge2"] = int(dpm_keys)
        out["s1_seconds"] = round(time.time() - t1, 1)
        del seen
        # ---- O
        t1 = time.time()
        ocnt = Counter()
        for cnt in p.imap(o_job, chunks(oracle, 500), chunksize=1):
            ocnt.update(cnt)
        out["counts"]["oracle_images"] = ocnt["images"]
        out["O"] = dict(sorted(ocnt.items()))
        out["o_seconds"] = round(time.time() - t1, 1)
    # ---- verdict, per the pre-registration
    keys_total = out["counts"]["r0_keys"] + out["counts"]["s1_new_keys"]
    f_res = sum(n for k, n in out["F_s1_new_keys"].items() if k not in ("direct", "h0")) + \
        sum(n for k, n in out["F_r0"].items() if k not in ("direct", "h0", "dashed_mult_ge2_keys"))
    out["F_residue"] = f_res
    out["F_residue_share"] = f_res / keys_total if keys_total else None
    out["O_fallback_share"] = ocnt["O-fallback"] / ocnt["images"] if ocnt["images"] else None
    ctl = {k: (out["counts"].get(k), v, out["counts"].get(k) == v) for k, v in EXPECT.items()}
    out["positive_controls"] = ctl if not limit else "not applicable (--limit)"
    controls_ok = (not limit) and all(x[2] for x in ctl.values())
    rule_ok = ocnt["face_rule_DISAGREES"] == 0
    if limit:
        verdict = "SMOKE TEST (no verdict)"
    elif not controls_ok:
        verdict = "PROBE DEFECT: a positive control is not reproduced; no share is reported as a result"
    elif not rule_ok:
        verdict = "PROBE/RULE DEFECT: the face rule disagrees with is_solid_planar"
    elif out["F_residue_share"] <= 0.01 and out["O_fallback_share"] <= 0.01:
        verdict = "PASS: the CPU fallback is a footnote (F-residue <= 1 % and O-fallback <= 1 %)"
    else:
        verdict = "ARCHITECTURE PROBLEM (> 1 %): an owner decision"
    out["verdict"] = verdict
    out["seconds"] = round(time.time() - t0, 1)
    s = json.dumps(out, indent=1)
    print(s, flush=True)
    if "out" in opt:
        with open(opt["out"], "w") as fh:
            fh.write(s + "\n")


if __name__ == "__main__":
    main()
