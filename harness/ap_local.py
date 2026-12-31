"""The coefficient A_M of the 2M-point anti-prism from the local L -> L-1 cusp equations around it, L = 2M - 4 (paper,
section 8), with the functions of the local 14 -> 13 equations of section 5 (gr10_cusp14.py).

    python ap_local.py control <M> [--rounds=3] [--procs=N] [--mutate=auto|<digest hex>] [--members=1] --out=<prefix>
        M = 6, 7, 8: the published loop-(L-1) data (the full packed file, a miss refuses) supply every value. A_M is an
        unknown and must come out as the published one (-5, 14, -42).
        --mutate=auto: run again with one loop-(L-1) value + 1, the smallest image digest with a nonzero right-hand side
        among the records behind the clean run's A_M equations. The mutant must contradict or miss the published value.
    python ap_local.py l13 --D=<run dir> --release=<release dir> --dtless=<dtless_final.json> [--rounds=3] [--procs=N]
                       [--max-keys=200000000] [--wall=72000] [--members=1] --out=<prefix>
        M = 9: the completed loop-13 vector (the run's final ident.bin + export/final/nz.bin + the three DT-less
        values). ident.bin must be sorted, its nonzero rows and the rows of nz.bin must correspond one to one with the same hash
        pairs, and a sample is checked against the released f_graph_13.parquet. A graph that is not in the vector counts as
        zero; <prefix>.absent.txt lists every one that was looked up.

Round 0 opens the anti-prism's one double-triangle key and checks the record against the closed form's member set
(antiprism_system.py). One synthetic row, c(anti-prism) = s, makes A_M the parameter s. Two solves run side by side:
(A) every graph is first tested with the rung rule, as in the 13-loop run; (B) the opened cusp records alone. Round
r >= 1 opens every unopened key of the graphs registered in round r - 1 and not found to vanish. The run stops one
round after A_M is determined. --members=1 also solves for each other member of round 0 that the rung rule left unknown, at the
round that determines A_M and at the last one; in `control`, every member is also compared with its published coefficient.

Exit status 0 requires A_M determined, the round after it completed, and no contradiction in either solve; with
--members=1, also every member determined without a contradiction. The closed form is only compared, never used: that
the results are the paper's is checked by ap_check.py.
"""
import hashlib
import json
import mmap
import os
import struct
import sys
import time
from fractions import Fraction
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import gr10_cusp14 as g10  # noqa: E402  (puts src/, scripts/ and the harness on sys.path)
from gr10_cusp14 import STATS, W, Aff, Refusal, log  # noqa: E402

PARAM_KEY = b"\xff" * 16          # the synthetic row's key: no fibre key is all 0xff (blake2b-128)
PUBLISHED = {6: Fraction(-5), 7: Fraction(14), 8: Fraction(-42)}


# ------------------------------------------------------------------ value sources

class PackedValues:
    """the published loop-(L-1) dataset by production digest, from the FULL packed file (PKLOOP02); a miss refuses
    (every planar image must be a dataset f-graph); mutate: that digest's value + 1"""

    def __init__(self, loop, mutate=None):
        from packed_input import PACKED_DIR, PackedIndex, PackedLoop, ensure_index
        self.path = PACKED_DIR / f"loop_{loop}.pkl0"
        self.pk = PackedLoop(self.path)
        if self.pk.nonzero_only or self.pk.loop != loop:
            raise Refusal(f"{self.path}: not the full loop-{loop} file")
        self.idx = PackedIndex(ensure_index(loop), self.pk)
        self.loop, self.mutate = loop, mutate

    def value(self, d):
        d = bytes(d)
        j = self.idx.get(d)
        if j is None:
            raise Refusal(f"planar image {d.hex()} is not a loop-{self.loop} f-graph")
        v = Aff(Fraction(self.pk.coeffs[j]))
        if d == self.mutate:
            STATS["mutated"] += 1
            v = v + 1
        STATS["dataset"] += 1
        return v


class FinalValues(g10.L13Values):
    """the completed loop-13 vector by production digest: the final adaptation's ident.bin (digest order -> hash pair,
    kind, slot), kind 0 -> export/final/nz.bin's V / 65536, its row carrying the same hash pair, kind 2 -> 0; the three
    DT-less values; a miss -> 0, and its digest goes into the ledger. The final export has no undetermined row, so
    kind 1 refuses."""

    def __init__(self, D, dtless):
        import numpy as np
        fh = open(os.path.join(D, "run", "ident.bin"), "rb")
        self.ident = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        if len(self.ident) % 37:
            raise Refusal("ident.bin: a partial row")
        self.ni = len(self.ident) // 37
        self.nz = np.memmap(os.path.join(D, "plrun", "export", "final", "nz.bin"), mode="r",
                            dtype=np.dtype([("h1", "<u8"), ("h2", "<u8"), ("V", "<i4"), ("slot", "<u4")]))
        self.nzslot = np.ascontiguousarray(self.nz["slot"])
        self.nzV = self.nz["V"]
        self.dtless = {bytes.fromhex(d): Fraction(v) for d, v in dtless.items()}
        self.np = np

    def value(self, d):
        d = bytes(d)
        if d in self.dtless:
            STATS["dtless"] += 1
            return Aff(self.dtless[d])
        i = self.find(d)
        if i is None:
            STATS["miss"] += 1
            STATS[d] += 1                                 # a bytes key: the ledger of absent graphs, split off by run()
            return Aff(0)
        h1, h2, k, slot = struct.unpack_from("<QQBI", self.ident, 37 * i + 16)
        j = int(self.np.searchsorted(self.nzslot, self.np.uint32(slot)))
        there = j < len(self.nzslot) and int(self.nzslot[j]) == slot
        if k == 2:
            if there:
                raise Refusal(f"{d.hex()}: marked zero, but slot {slot} is in nz.bin")
            STATS["zero"] += 1
            return Aff(0)
        if k != 0:
            raise Refusal(f"{d.hex()}: ident kind {k}")
        if not there:
            raise Refusal(f"{d.hex()}: kind 0 at slot {slot}, not in nz.bin")
        if (int(self.nz["h1"][j]), int(self.nz["h2"][j])) != (h1, h2):
            raise Refusal(f"{d.hex()}: slot {slot} carries another graph's hash pair in nz.bin")
        STATS["nonzero"] += 1
        return Aff(Fraction(int(self.nzV[j]), 65536))

    def find(self, d):
        """the row of digest d in ident.bin, or None"""
        lo, hi, mm = 0, self.ni, self.ident
        while lo < hi:
            mid = (lo + hi) >> 1
            if mm[37 * mid:37 * mid + 16] < d:
                lo = mid + 1
            else:
                hi = mid
        return lo if lo < self.ni and mm[37 * lo:37 * lo + 16] == d else None

    def row(self, d):
        i = self.find(d)
        return None if i is None else struct.unpack_from("<BI", self.ident, 37 * i + 32)


def _w_ident(arg):
    """rows [a, b) of ident.bin: strictly increasing digests, the next row's included; the number of rows of every kind;
    and whether a row is nonzero (kind 0) exactly if its slot is in nz.bin, there with the same hash pair. The rows of
    nz.bin that are met are marked in the shared array."""
    import numpy as np
    path, a, b, n = arg
    v, seen = W["ident_check"]
    x = np.fromfile(path, dtype="u1", count=37 * (min(b + 1, n) - a), offset=37 * a).reshape(-1, 37)
    hi = np.ascontiguousarray(x[:, :8]).view(">u8")[:, 0].astype("u8")
    lo = np.ascontiguousarray(x[:, 8:16]).view(">u8")[:, 0].astype("u8")
    up = bool(((hi[1:] > hi[:-1]) | ((hi[1:] == hi[:-1]) & (lo[1:] > lo[:-1]))).all())
    x = x[:b - a]
    kind, slot = x[:, 32], np.ascontiguousarray(x[:, 33:37]).view("<u4")[:, 0]
    o = np.argsort(slot)
    j = np.minimum(np.searchsorted(v.nzslot, slot[o]), len(v.nzslot) - 1)
    there = v.nzslot[j] == slot[o]
    same = bool((there == (kind[o] == 0)).all())
    o, j = o[there], j[there]
    h = np.ascontiguousarray(x[:, 16:32]).view("<u8")[o]
    same = same and bool((v.nz["h1"][j] == h[:, 0]).all() and (v.nz["h2"][j] == h[:, 1]).all())
    seen[j] = 1
    return up, np.bincount(kind, minlength=256), same


def ident_check(path, v, procs, step=1 << 23):
    """(sorted, rows of every kind (0 nonzero, 1 undetermined, 2 zero), one to one) for the whole of ident.bin. The binary
    search, and with it every "absent", is right only if the file is in digest order; every value read is that of its
    graph only if the nonzero rows and the rows of nz.bin correspond one to one."""
    import numpy as np
    seen = np.frombuffer(mmap.mmap(-1, max(1, len(v.nzslot))), dtype="u1")          # shared with the workers
    W["ident_check"] = v, seen
    try:
        with get_context("fork").Pool(min(procs, 32)) as pool:
            got = pool.map(_w_ident, [(path, a, min(a + step, v.ni), v.ni) for a in range(0, v.ni, step)], 1)
    finally:
        del W["ident_check"]
    kinds = sum(k for _, k, _ in got)
    one = all(s for _, _, s in got) and int(kinds[0]) == len(v.nzslot) and bool(seen[:len(v.nzslot)].all())
    return all(u for u, _, _ in got), kinds, one


# ------------------------------------------------------------------ the rounds

def ls_check(M, S, d_ap):
    """round 0's record against the closed form's equation: the same member set, and coefficients proportional to the multiplicities"""
    from collections import Counter
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.symmetry import graph_key
    from antiprism_system import member_graph, members
    mult, pred = Counter(), {}
    for alpha, beta, c in members(M):
        d = cert_digest(graph_key(member_graph(M, alpha, beta))[0])
        mult[d] += 1
        pred[d] = Fraction(c)
    key, terms, rhs, imd, rnd = S.records[0]
    coef = Counter()
    for d, a in terms:
        coef[bytes(d)] += Fraction(1, a)
    same = set(coef) == set(mult)
    ratios = {coef[d] / mult[d] for d in mult if d in coef}
    out = {"members_LS": len(mult), "members_record": len(coef), "same_set": same,
           "proportional": len(ratios) == 1, "rhs_zero": rhs.zero(), "image_planar": imd is not None,
           "anti_prism_in": d_ap in coef}
    out["pass"] = same and len(ratios) == 1 and rhs.zero() and imd is None and d_ap in coef
    return out, pred


def run(M, values, rounds, procs, max_keys, wall, label, track, partial, members=False):
    import pipeline_prototype as pp
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.symmetry import graph_key
    from antiprism_probe import antiprism

    W["values"] = values
    pp._prev_coeff = g10._prev
    pp._oracle = g10._oracle_sym
    S = g10.State()
    ctx = get_context("fork")

    class Shim:
        fgraphs, coeffs = [], []
    pp._G.clear()
    pp._G.update(dlm1=Shim(), known=frozenset())
    out = {"label": label, "M": M, "L": 2 * M - 4, "rounds": [], "stop": None}

    # ---- round 0: the anti-prism's one key
    tr = time.time()
    ap = antiprism(M)
    d_ap = cert_digest(graph_key(ap)[0])
    sp = pp.pack_spec(ap.n, sorted(ap.adj.items()))
    st = g10._oracle_sym(ap)
    if st != ("unknown",):
        raise Refusal(f"the anti-prism's ORACLE status is {st}, not unknown (it has no square face)")
    S.register(d_ap, sp, st, 0, "the anti-prism")
    _, orbs = g10._w_survey((d_ap, sp))
    if len(orbs) != 1:
        raise Refusal(f"the anti-prism has {len(orbs)} double-triangle keys, not 1")
    k, rep = orbs[0]
    pp._G["known"] = frozenset(S.reg)
    rec, imd, kp, stt = g10._w_open((k, sp, rep))
    S.kpath.update(kp)
    S.lookups.update(stt)
    S.add_record(rec, g10.parse_val(rec[3]), imd, 0)
    ls, pred = ls_check(M, S, d_ap)
    out["LS_check"] = ls
    if not ls["pass"]:
        raise Refusal(f"round 0's record is not the closed form's equation: {ls}")
    S.records.append((PARAM_KEY, [(d_ap, 1)], Aff(0, 1, 0), None, 0))
    stat0 = {}
    for d, e in S.reg.items():
        if d == d_ap:
            continue
        tag = {"Z": "zero" if pred[d] == 0 else "zero!=closed form", "U": "unknown"}.get(e[0])
        if e[0] == "I":
            tag = "inherit=closed form" if e[1] == Aff(pred[d]) else "inherit!=closed form"
        stat0[tag] = stat0.get(tag, 0) + 1
    out["round0_statuses"] = stat0
    out["round0_valued_vs_closed_form"] = not {"inherit!=closed form", "zero!=closed form"} & set(stat0)
    out["_d_ap"], out["_pred"] = d_ap, pred
    out["rounds"].append(g10.round_summary(S, 0, time.time() - tr, {"statuses": stat0}))
    res = g10.solve(S, "A", track)
    resB = g10.solve(S, "B", track)
    out["rounds"][-1]["solve"] = res["summary"]
    out["rounds"][-1]["solve_B"] = resB["summary"]
    log(f"{label} round 0: {out['rounds'][-1]}")
    g10.write_partial(partial, out, res)
    det = 0 if (res["s_S"]["determined"] or resB["s_S"]["determined"]) else None
    if res["contradictions"] or resB["contradictions"]:
        out["stop"] = "contradiction"

    # ---- rounds r >= 1
    for r in range(1, rounds + 1):
        if out["stop"]:
            break
        if det is not None and r > det + 1:
            out["stop"] = "determined"
            break
        if time.time() - g10.t0 > wall:
            out["stop"] = "wall"
            break
        tr = time.time()
        frontier = sorted(d for d, e in S.reg.items() if e[3] == r - 1 and e[0] in ("I", "U"))
        reps = {}
        g10.frozen_pool()
        with ctx.Pool(procs) as pool:
            for d, orbs in pool.imap(g10._w_survey, ((d, S.reg[d][2]) for d in frontier), chunksize=64):
                for kk, rp in orbs:
                    if kk not in S.opened and kk not in reps:
                        reps[kk] = (d, rp)
        if len(reps) > max_keys:
            out["stop"] = f"cap: round {r} would open {len(reps):,} keys"
            break
        pp._G["known"] = frozenset(S.reg)
        tasks = [(kk, S.reg[d][2], rp) for kk, (d, rp) in sorted(reps.items())]
        del reps
        g10.frozen_pool()
        with ctx.Pool(procs) as pool:
            for rec, imd, kp, stt in pool.imap_unordered(g10._w_open, tasks, chunksize=64):
                S.kpath.update(kp)
                S.lookups.update(stt)
                S.add_record(rec, g10.parse_val(rec[3]), imd, r)
        del tasks
        out["rounds"].append(g10.round_summary(S, r, time.time() - tr, {"frontier": len(frontier), "cusp_equations": len(S.opened)}))
        res = g10.solve(S, "A", track)
        resB = g10.solve(S, "B", track)
        out["rounds"][-1]["solve"] = res["summary"]
        out["rounds"][-1]["solve_B"] = resB["summary"]
        log(f"{label} round {r}: {out['rounds'][-1]}")
        g10.write_partial(partial, out, res)
        if res["contradictions"] or resB["contradictions"]:
            out["stop"] = "contradiction"
            break
        if det is None and (res["s_S"]["determined"] or resB["s_S"]["determined"]):
            det = r
            if members:
                out["members_when_determined"] = member_values(S, out, track)
    if out["stop"] is None:
        out["stop"] = "determined" if det is not None else f"rounds ({rounds})"
    out["A_M"] = res["s_S"]
    out["A_M_B"] = resB["s_S"]
    out["contradictions"] = res["contradictions"]
    out["contradictions_B"] = resB["contradictions"]
    out["param_equations"] = res["param_equations"][:200]
    out["determined_round"] = det
    out["closed_form"] = str(pred[d_ap])
    out["cusp_equations"], out["graphs"] = len(S.opened), len(S.reg)
    out["kpath"] = dict(S.kpath)
    out["lookups"] = {k: v for k, v in S.lookups.items() if isinstance(k, str)}
    out["_absent"] = sorted(k for k in S.lookups if isinstance(k, bytes))
    return out, S, res


PARAM2_KEY = b"\xfe" * 16


def member_values(S, out, track):
    """each unknown member of round 0 (the square-irreducible ones), one at a time: a second synthetic row
    c(member) = s_L, the exact solve (mode A), s_L determined or not; against the closed form"""
    d_ap, pred = out["_d_ap"], out["_pred"]
    targets = sorted(d for d, e in S.reg.items() if e[3] == 0 and e[0] == "U" and d != d_ap)
    rows, agree, undet, bad = [], 0, 0, []
    for d in targets:
        S.records.append((PARAM2_KEY, [(d, 1)], Aff(0, 0, 1), None, 0))
        try:
            r = g10.solve(S, "A", track)
        finally:
            S.records.pop()
        v = r["s_L"]
        item = {"digest": d.hex(), "closed_form": str(pred[d]), "value": v.get("value"), "determined": v["determined"],
                "contradictions": len(r["contradictions"])}
        if v["determined"]:
            if item["contradictions"]:
                bad.append(item)
            elif Fraction(v["value"]) == pred[d]:
                agree += 1
            else:
                bad.append(item)
        else:
            undet += 1
        rows.append(item)
    log(f"members: {len(targets)} unknown at round 0; {agree} determined = the closed form, {len(bad)} differ or contradict, "
        f"{undet} undetermined")
    return {"unknown_at_round0": len(targets), "agree": agree, "disagree": len(bad), "undetermined": undet,
            "disagreements": bad, "items": rows}


def solved(out, want_members):
    """the computation's own success, whatever the values are"""
    ok = (out["stop"] == "determined" and out["A_M"]["determined"] and not out["contradictions"]
          and not out["contradictions_B"] and len(out["rounds"]) == out["determined_round"] + 2)
    if want_members:
        m = out["members"]
        ok = ok and m["undetermined"] == 0 and len(m["items"]) == m["unknown_at_round0"] \
            and not any(x["contradictions"] for x in m["items"])
    return ok


def published_members(M, S, out):
    """every member of round 0 against its published coefficient at loop L = 2M - 4: the full packed file, or at twelve
    loops the nonzero one, where a miss is a published zero"""
    from packed_input import NZ_DIR, PACKED_DIR, PackedIndex, PackedLoop
    L = 2 * M - 4
    base = NZ_DIR if L == 12 else PACKED_DIR
    pk = PackedLoop(base / f"loop_{L}.pkl0")
    idx = PackedIndex(base / f"loop_{L}.idx", pk)
    got = {bytes.fromhex(x["digest"]): x["value"] for x in out["members"]["items"]}
    got[out["_d_ap"]] = out["A_M"]["value"]
    agree, bad = 0, []
    for d, e in S.reg.items():
        if e[3] != 0:
            continue
        v = Fraction(got[d]) if d in got else (Fraction(0) if e[0] == "Z" else e[1].c)
        j = idx.get(d)
        if j is None and not pk.nonzero_only:
            raise Refusal(f"member {d.hex()} is not a loop-{L} f-graph")
        p = Fraction(0) if j is None else Fraction(pk.coeffs[j])
        if v == p:
            agree += 1
        else:
            bad.append({"digest": d.hex(), "value": str(v), "published": str(p)})
    log(f"members against the published loop-{L} coefficients: {agree} agree, {len(bad)} differ")
    return {"agree": agree, "differ": bad}


def mutant_target(S, res):
    """the loop-(L-1) values the clean run's A_M equations rest on, through their records: a planar image with a
    nonzero rhs, or a nonzero planar square image of a member the ORACLE valued (mode A's inherited constants);
    the smallest such digest"""
    import pipeline_prototype as pp
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.graph import FGraph
    from bootstrap_rules.rules.square import apply_square, square_faces
    from bootstrap_rules.symmetry import graph_key
    cands = set()
    for eq in res["param_equations"]:
        if eq["cS"] == "0":
            continue
        for i in eq["records"]:
            if i < 0:
                continue
            key, terms, rhs, imd, rnd = S.records[i]
            if imd is not None and not rhs.zero():
                cands.add(imd)
            for d, _a in terms:
                e = S.reg[d]
                if e[0] != "I":
                    continue
                n, adj = pp.unpack_spec(e[2])
                fg = FGraph(n, adj)
                for z, cyc in square_faces(fg):
                    mv = apply_square(fg, z, cyc)
                    if not mv.double_pole and mv.planar:
                        dd = cert_digest(graph_key(mv.fg_image)[0])
                        if not W["values"].value(dd).zero():
                            cands.add(dd)
    if not cands:
        raise Refusal("mutate=auto: no nonzero loop-(L-1) value under the A_M equations")
    return min(cands)


def verdict(out, truth):
    """'correct' / 'wrong' / 'undetermined' / 'contradiction', over both modes"""
    if out["contradictions"] or out["contradictions_B"]:
        return "contradiction"
    vals = {m["value"] for m in (out["A_M"], out["A_M_B"]) if m["determined"]}
    if not vals:
        return "undetermined"
    if len(vals) > 1:
        return "wrong"
    return "correct" if Fraction(vals.pop()) == truth else "wrong"


# ------------------------------------------------------------------ the modes

def opts(argv):
    return [a for a in argv if not a.startswith("--")], dict(a[2:].split("=", 1) for a in argv
                                                              if a.startswith("--") and "=" in a)


def cmd_control(argv):
    args, o = opts(argv)
    M = int(args[0])
    if M not in PUBLISHED:
        raise Refusal(f"control at M = {M}: the published A_M is known for M = 6, 7, 8")
    L = 2 * M - 4
    procs, rounds = int(o.get("procs", os.cpu_count() or 1)), int(o.get("rounds", 3))
    res_all = {"M": M, "L": L, "published": str(PUBLISHED[M])}
    out, S, res = run(M, PackedValues(L - 1), rounds, procs, 2 * 10 ** 8, 10 ** 9, f"control M = {M}", True,
                      o["out"] + ".partial.json", o.get("members") == "1")
    out["verdict"] = verdict(out, PUBLISHED[M])
    if o.get("members") == "1":
        out["members"] = member_values(S, out, True)
        if not solved(out, True):
            out["verdict"] = "members not solved"
        else:
            out["members"]["published"] = published_members(M, S, out)
            if out["members"]["published"]["differ"]:
                out["verdict"] = "a member differs from its published coefficient"
    res_all["clean"] = out
    log(f"CONTROL M = {M}: {out['verdict']}; A_M {out['A_M']}, (B) {out['A_M_B']}, stop {out['stop']}")
    rc = 0 if out["verdict"] == "correct" and solved(out, o.get("members") == "1") else 1
    if "mutate" in o and rc == 0:
        target = o["mutate"]
        if target == "auto":
            target = mutant_target(S, res).hex()
        STATS.clear()
        mo, _, _ = run(M, PackedValues(L - 1, bytes.fromhex(target)), rounds, procs, 2 * 10 ** 8, 10 ** 9,
                       f"mutant M = {M}", True, o["out"] + ".mutant.partial.json")
        mo["verdict"] = verdict(mo, PUBLISHED[M])
        mo["target"] = target
        mo["mutated_lookups"] = mo["lookups"].get("mutated", 0)
        res_all["mutant"] = mo
        caught = mo["verdict"] in ("contradiction", "wrong") and mo["mutated_lookups"] > 0
        log(f"MUTANT M = {M}: target {target}, {mo['verdict']} ({mo['mutated_lookups']} mutated lookups) -> "
            f"{'CAUGHT' if caught else 'NOT CAUGHT'}")
        res_all["mutant_caught"] = caught
        rc = rc or (0 if caught else 1)
    res_all["wall_s"] = round(time.time() - g10.t0, 1)
    for k in ("clean", "mutant"):
        for kk in ("_d_ap", "_pred", "_absent"):
            res_all.get(k, {}).pop(kk, None)
    json.dump(res_all, open(o["out"] + ".json", "w"), indent=1, default=str)
    return rc


def release_check(release, vals, n=2000):
    """n rows of the released f_graph_13.parquet, spread over its row groups (after its sha256 matches the release's
    SHA256SUMS): each row's production digest must look up to the row's value"""
    import pyarrow.parquet as pq
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.graph import fgraph_from_row
    from bootstrap_rules.symmetry import graph_key
    rel = "f_graphs/f_graph_13.parquet"
    want = {ln.split()[1]: ln.split()[0] for ln in open(os.path.join(release, "SHA256SUMS")) if ln.strip()}
    h = hashlib.sha256()
    with open(os.path.join(release, rel), "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    if h.hexdigest() != want.get(rel):
        raise Refusal(f"{rel}: sha256 {h.hexdigest()} is not SHA256SUMS' {want.get(rel)}")
    f = pq.ParquetFile(os.path.join(release, rel))
    ng = f.metadata.num_row_groups
    groups = range(0, ng, max(1, ng // 200))
    per = max(1, n // len(groups))
    ok = tot = 0
    bad = []
    for g in groups:
        t = f.read_row_group(g, columns=["Dial", "Numerator", "coeff_num", "coeff_den"])
        step = max(1, t.num_rows // per)
        for i in range(0, t.num_rows, step)[:per]:
            row = t.slice(i, 1).to_pylist()[0]
            fg = fgraph_from_row(row["Dial"], row["Numerator"])
            d = cert_digest(graph_key(fg)[0])
            v = vals.value(d)
            tot += 1
            if v == Aff(Fraction(row["coeff_num"], row["coeff_den"])):
                ok += 1
            elif len(bad) < 10:
                bad.append({"group": g, "row": i, "dial": row["Dial"], "num": row["Numerator"],
                            "release": f"{row['coeff_num']}/{row['coeff_den']}", "run": str(v)})
    return {"sha256": h.hexdigest(), "rows": tot, "agree": ok, "bad": bad}


def cmd_l13(argv):
    import numpy as np
    _, o = opts(argv)
    D, M = o["D"], 9
    procs = int(o.get("procs", os.cpu_count() or 1))
    rounds, max_keys, wall = int(o.get("rounds", 3)), int(o.get("max-keys", 2 * 10 ** 8)), int(o.get("wall", 72000))
    dtless = json.load(open(o["dtless"]))["system"]["determined_dtless"]
    ej = json.load(open(os.path.join(D, "plrun", "export", "final", "export.json")))
    bind = {"export_kind": ej.get("kind"), "n_unknown": ej.get("n_unknown")}
    h = hashlib.blake2b(digest_size=32)
    with open(os.path.join(D, "plrun", "export", "final", "nz.bin"), "rb") as fh:
        for b in iter(lambda: fh.read(1 << 26), b""):
            h.update(b)
    bind["nz_bin_blake2b256"] = h.hexdigest() == ej["files"]["nz.bin"]["blake2b256"]
    bind["ident_rows"] = os.path.getsize(os.path.join(D, "run", "ident.bin")) == 37 * ej["n_registered"]
    vals = FinalValues(D, dtless)
    bind["ident_sorted"], kinds, bind["ident_nz_one_to_one"] = ident_check(os.path.join(D, "run", "ident.bin"), vals, procs)
    bind["ident_kinds"] = int(kinds[0]) == ej["n_nonzero"] and int(kinds[2]) == vals.ni - ej["n_nonzero"]
    sl = np.asarray(vals.nzslot)
    bind["nz_slots_sorted"] = bool((sl[1:] > sl[:-1]).all())
    bind["nz_rows"] = len(sl) == ej["n_nonzero"]
    del sl
    bind["dtless_absent"] = all(vals.row(bytes.fromhex(d)) is None for d in dtless)
    log(f"bindings so far: {bind}")
    bind["release"] = release_check(o["release"], vals)
    passed = bind["export_kind"] == "final" and bind["n_unknown"] == 0 and bind["nz_bin_blake2b256"] \
        and bind["ident_rows"] and bind["ident_sorted"] and bind["ident_kinds"] and bind["ident_nz_one_to_one"] \
        and bind["nz_slots_sorted"] \
        and bind["nz_rows"] and bind["dtless_absent"] \
        and bind["release"]["agree"] == bind["release"]["rows"] > 0
    log(f"bindings: {bind} -> {'PASS' if passed else 'FAIL'}")
    out = {"programme": "A_9 from the local 14 -> 13 cusp equations (paper, section 8)", "bind": bind,
           "bind_pass": passed}
    if not passed:
        json.dump(out, open(o["out"] + ".json", "w"), indent=1, default=str)
        raise Refusal("the bindings failed")
    STATS.clear()
    res, S, _ = run(M, vals, rounds, procs, max_keys, wall, "L14 anti-prism", False, o["out"] + ".partial.json",
                    o.get("members") == "1")
    if o.get("members") == "1":
        res["members"] = member_values(S, res, False)
    out.update(res)
    out["wall_s"] = round(time.time() - g10.t0, 1)
    absent = out.pop("_absent")
    text = "".join(d.hex() + "\n" for d in absent)
    with open(o["out"] + ".absent.txt", "w") as fh:
        fh.write(text)
    out["absent"] = {"distinct": len(absent), "sha256": hashlib.sha256(text.encode()).hexdigest()}
    for k in ("_d_ap", "_pred"):
        out.pop(k)
    out["solved"] = solved(out, o.get("members") == "1")
    json.dump(out, open(o["out"] + ".json", "w"), indent=1, default=str)
    log(f"A_9: (A) {out['A_M']}, (B) {out['A_M_B']}, stop {out['stop']}, contradictions "
        f"{len(out['contradictions'])} / {len(out['contradictions_B'])}; closed form {out['closed_form']} -> "
        f"{'SOLVED' if out['solved'] else 'NOT SOLVED'}")
    return 0 if out["solved"] else 1


if __name__ == "__main__":
    os.environ.setdefault("BOOTSTRAP_RULES_ENGINE", "nauty")
    cmds = {"control": cmd_control, "l13": cmd_l13}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        raise SystemExit(__doc__)
    sys.exit(cmds[sys.argv[1]](sys.argv[2:]))
