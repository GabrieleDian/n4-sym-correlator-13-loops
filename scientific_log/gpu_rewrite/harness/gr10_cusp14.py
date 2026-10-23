"""gpu_rewrite GR-10 (GR10_PREREG.md): the (L+1) -> L cusp equations around chosen loop-L graphs, built locally with
production's P(L) functions (scripts/pipeline_prototype.py), the chosen graphs' values as parameters.

    python gr10_cusp14.py l13 --D=<run dir> --family=<family.bin> --gr8j=<GR-8j L13.json> --out=<prefix>
                              [--procs=N] [--rounds=3] [--max-keys=200000000] [--wall=72000] [--family-id=1]
                              [--family-sha=<sha256 of family.bin>] [--max-seeds=K (development)]
                              [--dag=1] [--seeds-npz=<family.npz> --seeds-fam=0 --seeds-n=64] [--label=<text>]
        GR-10b: --dag=1 the dependency record, the directions and the closures (<out>.r<k>.<A|B>.records.jsonl);
        --seeds-npz the first seeds-n members of family seeds-fam in digest order as the seeds
        the 14 -> 13 equations around the small family (family.bin's family 1): G10-b's bindings, then the rounds
    python gr10_cusp14.py control <L> --out=<prefix> [--seeds=20] [--rounds=2] [--procs=N] [--mutate=<digest hex>]
        G10-a: the L -> L-1 equations around each of the first `seeds` nonzero loop-(L-1) graphs in production digest
        order, that graph's value hidden as s, every other value the published dataset's (a miss refuses);
        --mutate=<digest>: that loop-(L-1) value + 1 (G10-a')
    python gr10_cusp14.py devrun <g3 dir> <out dir>
        development only: a synthetic run directory (hashed values) for the l13 mode's code path

The values are affine forms c0 + cS s_S + cL s_L (class Aff). pipeline_prototype._prev_coeff -- the one place P(L)
reads a loop-(L-1) value (the rhs of a planar image's key, the ORACLE's square images) -- is replaced in this process
by the lookup; nothing in src/ or scripts/ changes. Round 0: pp._pull_job on each seed as an image (rhs = c(seed) /
sym) and the seeds' rung parents (D0) registered INHERIT(c(seed)); round r >= 1: pp._survey_job on every graph
registered in round r - 1 (valued or unknown) and pp._open_job on every unopened key (one representative per key: the
smallest frontier digest holding it, its first orbit). Statuses: pp._oracle's, at discovery (zero / inherit 0 dropped;
inherit v valued; unknown). After every round the exact solve: substitution to a fixpoint, a sparse elimination of the
rest, the parameter equations solved.
"""
import gc
import hashlib
import json
import mmap
import resource
import os
import struct
import sys
import time
from collections import Counter
from fractions import Fraction
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [f"{ROOT}/src", f"{ROOT}/scripts", HERE, f"{ROOT}/scientific_log/gpu_feasibility/probes"]

t0 = time.time()
DIG = 16


def log(s):
    print(f"[{time.time() - t0:8.1f}s] {s}", flush=True)


class Refusal(SystemExit):
    def __init__(self, s):
        super().__init__(f"refusal: {s}")


# ------------------------------------------------------------------ affine values

class Aff:
    """c + s * s_S + l * s_L, exact"""
    __slots__ = ("c", "s", "l")

    def __init__(self, c=0, s=0, l=0):
        self.c, self.s, self.l = Fraction(c), Fraction(s), Fraction(l)

    def __add__(self, o):
        o = aff(o)
        return Aff(self.c + o.c, self.s + o.s, self.l + o.l)
    __radd__ = __add__

    def __sub__(self, o):
        o = aff(o)
        return Aff(self.c - o.c, self.s - o.s, self.l - o.l)

    def __rsub__(self, o):
        return aff(o) - self

    def __neg__(self):
        return Aff(-self.c, -self.s, -self.l)

    def __mul__(self, k):
        if isinstance(k, Aff):
            raise TypeError("Aff * Aff")
        k = Fraction(k)
        return Aff(self.c * k, self.s * k, self.l * k)
    __rmul__ = __mul__

    def __truediv__(self, k):
        if isinstance(k, Aff):
            raise TypeError("Aff / Aff")
        k = Fraction(k)
        return Aff(self.c / k, self.s / k, self.l / k)

    def __eq__(self, o):
        try:
            o = aff(o)
        except (TypeError, ValueError):
            return NotImplemented
        return self.c == o.c and self.s == o.s and self.l == o.l

    def __ne__(self, o):
        r = self.__eq__(o)
        return r if r is NotImplemented else not r

    def __hash__(self):
        return hash((self.c, self.s, self.l))

    def zero(self):
        return self.c == 0 and self.s == 0 and self.l == 0

    def const(self):
        return self.s == 0 and self.l == 0

    def __str__(self):
        return f"aff:{self.c}:{self.s}:{self.l}"
    __repr__ = __str__

    def js(self):
        return [str(self.c), str(self.s), str(self.l)]


def aff(x):
    return x if isinstance(x, Aff) else Aff(Fraction(x))


def parse_val(s):
    if s.startswith("aff:"):
        _, c, a, b = s.split(":")
        return Aff(Fraction(c), Fraction(a), Fraction(b))
    return Aff(Fraction(s))


# ------------------------------------------------------------------ value sources

class L13Values:
    """the loop-13 vector by production digest: ident.bin (digest order) -> kind / slot; kind 0 -> nz.bin's V (slot
    order), kind 1 -> family.bin's x0 + s n, kind 2 -> 0; GR-8j's DT-less values; a miss -> 0 (counted)"""

    def __init__(self, D, family_bin, dtless):
        import numpy as np
        fh = open(os.path.join(D, "run", "ident.bin"), "rb")
        self.ident = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        if len(self.ident) % 37:
            raise Refusal("ident.bin: a partial row")
        self.ni = len(self.ident) // 37
        self.nz = np.memmap(os.path.join(D, "plrun", "export", "S", "nz.bin"), mode="r",
                            dtype=np.dtype([("h1", "<u8"), ("h2", "<u8"), ("V", "<i4"), ("slot", "<u4")]))
        # contiguous, once, before any fork (Amendment 2: searchsorted on the strided memmap column copied all of it
        # on every lookup)
        self.nzslot = np.ascontiguousarray(self.nz["slot"])
        self.nzV = self.nz["V"]
        fd = np.dtype([("slot", "<u4"), ("fam", "u1"), ("x0n", "<i8"), ("x0d", "<i8"), ("nn", "<i8"), ("nd", "<i8")])
        self.fam = np.fromfile(family_bin, dtype=fd)
        self.famslot = np.ascontiguousarray(self.fam["slot"])
        self.dtless = {bytes.fromhex(d): Fraction(v) for d, v in dtless.items()}
        self.np = np

    def row(self, d):
        lo, hi, mm = 0, self.ni, self.ident
        while lo < hi:
            mid = (lo + hi) >> 1
            if mm[37 * mid:37 * mid + 16] < d:
                lo = mid + 1
            else:
                hi = mid
        if lo < self.ni and mm[37 * lo:37 * lo + 16] == d:
            k = mm[37 * lo + 32]
            (slot,) = struct.unpack_from("<I", mm, 37 * lo + 33)
            return k, slot
        return None

    def value(self, d):
        d = bytes(d)
        if d in self.dtless:
            STATS["dtless"] += 1
            return Aff(self.dtless[d])
        r = self.row(d)
        if r is None:
            STATS["miss"] += 1
            return Aff(0)
        k, slot = r
        if k == 0:
            j = int(self.np.searchsorted(self.nzslot, self.np.uint32(slot)))   # Amendment 3: a Python int promotes
            if j >= len(self.nzslot) or int(self.nzslot[j]) != slot:
                raise Refusal(f"{d.hex()}: kind 0 at slot {slot}, not in nz.bin")
            STATS["nonzero"] += 1
            return Aff(Fraction(int(self.nzV[j]), 65536))
        if k == 1:
            j = int(self.np.searchsorted(self.famslot, self.np.uint32(slot)))
            if j >= len(self.fam) or int(self.famslot[j]) != slot:
                raise Refusal(f"{d.hex()}: kind 1 at slot {slot}, not in family.bin")
            f = self.fam[j]
            x0, n = Fraction(int(f["x0n"]), int(f["x0d"])), Fraction(int(f["nn"]), int(f["nd"]))
            STATS["family_small" if f["fam"] == 1 else "family_large"] += 1
            return Aff(x0, n, 0) if f["fam"] == 1 else Aff(x0, 0, n)
        if k == 2:
            STATS["zero"] += 1
            return Aff(0)
        raise Refusal(f"{d.hex()}: ident kind {k}")


class DevValues:
    """the published loop-(L-1) dataset by production digest; the seed hidden as s (s_S); a miss refuses (the full
    input's fail-loud check); --mutate: one value + 1"""

    def __init__(self, index, coeffs, seed, mutate=None):
        self.index, self.coeffs, self.seed, self.mutate = index, coeffs, seed, mutate

    def value(self, d):
        d = bytes(d)
        if d == self.seed:
            STATS["seed"] += 1
            return Aff(0, 1, 0)
        j = self.index.get(d)
        if j is None:
            raise Refusal(f"planar image {d.hex()} is not a dataset f-graph")
        v = Aff(Fraction(self.coeffs[j]))
        if d == self.mutate:
            STATS["mutated"] += 1
            v = v + 1
        STATS["dataset"] += 1
        return v


STATS = Counter()
W = {}


def _prev(d):
    return W["values"].value(d)


def _oracle_sym(fg):
    """production's _oracle (scripts/pipeline_prototype.py) with its two refusals turned into relations (Amendment 1):
    the status as production's; ("inherit", str(v1)) carries a third element, the equations [str(v_i - v1), ...] and,
    with a zero image, str(v1)"""
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.rules.square import apply_square, square_faces
    from bootstrap_rules.symmetry import graph_key

    zero = False
    imgs = {}
    for z, cyc in square_faces(fg):
        mv = apply_square(fg, z, cyc)
        if mv.double_pole:
            continue
        if not mv.planar:
            zero = True
        else:
            d = cert_digest(graph_key(mv.fg_image)[0])
            imgs[d] = _prev(d)
    if imgs:
        # label-independent: the inherited value is the smallest image digest's (production's "first" is equal to it
        # whenever the values agree, the only case production accepts)
        known = imgs[min(imgs)]
        eqs = {str(v - known) for v in imgs.values() if v != known}
        if zero and known != 0:
            eqs.add(str(known))
        return ("inherit", str(known), sorted(eqs)) if eqs else ("inherit", str(known))
    if zero:
        return ("zero",)
    return ("unknown",)


# ------------------------------------------------------------------ workers (state set before the fork)

def _w_pull(gi):
    import pipeline_prototype as pp
    STATS.clear()
    recs, kp = pp._pull_job(gi)
    return gi, recs, {k: v[0] for k, v in kp.items()}, dict(STATS)


def _w_survey(arg):
    import pipeline_prototype as pp
    d, sp = arg
    _, blob = pp._survey_job((d, sp))
    return d, [(k, rep) for k, rep in pp.iter_orbits(blob)]


def _w_open(arg):
    import pipeline_prototype as pp
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.graph import FGraph
    from bootstrap_rules.pinch import pinch_double_triangle
    from bootstrap_rules.symmetry import graph_key
    STATS.clear()
    key, sp, (u, v, w) = arg
    n, adj = pp.unpack_spec(sp)
    img = pinch_double_triangle(FGraph(n, adj), (frozenset({u, v}), frozenset(w)))
    imd = cert_digest(graph_key(img.fg)[0]) if (not img.double_pole and img.connected and img.planar) else None
    rec, kp = pp._open_job(arg)
    return rec, imd, {k: v[0] for k, v in kp.items()}, dict(STATS)


# ------------------------------------------------------------------ the rounds

class State:
    def __init__(self):
        self.reg = {}          # digest -> [status 'I' / 'U' / 'Z', Aff or None, spec, round]
        self.opened = set()
        self.records = []      # (key, [(digest, a)], rhs Aff, image digest or None, round)
        self.kpath = Counter()
        self.lookups = Counter()
        self.oracle_eqs = {}   # digest -> [Aff, ...] (Amendment 1)

    def register(self, d, sp, stat, rnd, where):
        if stat[0] == "zero":
            st, v = "Z", None
        elif stat[0] == "inherit":
            v = parse_val(stat[1])
            st, v = ("Z", None) if v.zero() else ("I", v)
        elif stat[0] == "unknown":
            st, v = "U", None
        else:
            raise Refusal(f"{d.hex()}: ORACLE status {stat}")
        eqs = [parse_val(x) for x in stat[2]] if len(stat) > 2 else []
        e = self.reg.get(d)
        if e is None:
            self.reg[d] = [st, v, sp, rnd]
            if eqs:
                self.oracle_eqs[d] = eqs
        elif e[0] != st or e[1] != v or self.oracle_eqs.get(d, []) != eqs:
            raise Refusal(f"{d.hex()}: two statuses ({e[0]} {e[1]} vs {st} {v}) at {where}")

    def add_record(self, rec, rhs, imd, rnd):
        key, digs, auts, _rhs_s, specs, stats = rec
        if key in self.opened:
            raise Refusal(f"key {key.hex()} opened twice")
        self.opened.add(key)
        terms = [(digs[i * DIG:(i + 1) * DIG], int(auts[i])) for i in range(len(auts))]
        for d, sp in specs.items():
            self.register(d, sp, stats[d], rnd, f"key {key.hex()[:12]}")
        for d, _a in terms:
            if d not in self.reg:
                raise Refusal(f"key {key.hex()[:12]}: member {d.hex()} neither known nor new")
        self.records.append((key, terms, rhs, imd, rnd))


def run_rounds(seeds, values, rounds, procs, max_keys, wall, label, track=True, partial=None, dag=False, dump_prefix=None):
    """seeds: [(digest, FGraph with its rotation where 3-connected)]; values: .value(d) -> Aff"""
    import pipeline_prototype as pp
    from rung_parents import rung_parents
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.symmetry import graph_key

    W["values"] = values
    pp._prev_coeff = _prev
    pp._oracle = _oracle_sym
    S = State()
    ctx = get_context("fork")
    out = {"label": label, "seeds": [d.hex() for d, _ in seeds], "rounds": [], "stop": None}

    class Shim:
        pass
    shim = Shim()
    shim.fgraphs = [G for _, G in seeds]
    shim.coeffs = [1] * len(seeds)
    pp._G.clear()
    pp._G.update(dlm1=shim, known=frozenset())
    seed_val = [values.value(d) for d, _ in seeds]
    tr = time.time()
    frozen_pool()
    with ctx.Pool(procs) as pool:
        for gi, recs, kp, st in pool.imap_unordered(_w_pull, range(len(seeds))):
            S.kpath.update(kp); S.lookups.update(st)
            for rec in recs:
                S.add_record(rec, seed_val[gi] * Fraction(rec[3]), seeds[gi][0], 0)
    # D0: the seeds' rung parents, INHERIT(c(seed)); one already found in a fibre must carry that status
    d0 = d0_new = 0
    for gi, (sd, G) in enumerate(seeds):
        seen = set()
        for F in rung_parents(G):
            d = cert_digest(graph_key(F)[0])
            if d in seen:
                continue
            seen.add(d)
            d0 += 1
            stat = _oracle_sym(F)
            if stat[0] != "inherit":
                raise Refusal(f"D0 parent {d.hex()} of seed {sd.hex()}: ORACLE status {stat}, not an inherit")
            if d not in S.reg:
                d0_new += 1
            S.register(d, pp.pack_spec(F.n, sorted(F.adj.items())), stat, 0, "D0")
    out["rounds"].append(round_summary(S, 0, time.time() - tr, {"d0_parents": d0, "d0_new": d0_new}))
    dp = (lambda r, m: f"{dump_prefix}.r{r}.{m}.records.jsonl" if dump_prefix else None)  # noqa: E731
    res = solve(S, "A", track, dag, dp(0, "A"))
    resB = solve(S, "B", track, dag, dp(0, "B"))
    out["rounds"][-1]["solve"] = res["summary"]
    out["rounds"][-1]["solve_B"] = resB["summary"]
    if dag:
        out["rounds"][-1]["directions"] = {"A": res["directions"], "B": resB["directions"]}
    log(f"{label} round 0: {out['rounds'][-1]}")
    write_partial(partial, out, res)
    det_round = 0 if res["s_S"]["determined"] else None
    if res["contradictions"]:
        out["stop"] = "contradiction"
    for r in range(1, rounds + 1):
        if out["stop"]:
            break
        if det_round is not None and r > det_round + 1:
            out["stop"] = "determined"
            break
        if time.time() - t0 > wall:
            out["stop"] = "wall"
            break
        tr = time.time()
        frontier = sorted(d for d, e in S.reg.items() if e[3] == r - 1 and e[0] in ("I", "U"))
        reps = {}
        frozen_pool()
        with ctx.Pool(procs) as pool:
            for d, orbs in pool.imap(_w_survey, ((d, S.reg[d][2]) for d in frontier), chunksize=64):
                for k, rep in orbs:
                    if k not in S.opened and k not in reps:
                        reps[k] = (d, rep)
        if len(reps) > max_keys:
            out["stop"] = f"cap: round {r} would open {len(reps):,} keys"
            break
        pp._G["known"] = frozenset(S.reg)
        tasks = [(k, S.reg[d][2], rep) for k, (d, rep) in sorted(reps.items())]
        del reps
        frozen_pool()
        with ctx.Pool(procs) as pool:
            for rec, imd, kp, st in pool.imap_unordered(_w_open, tasks, chunksize=64):
                S.kpath.update(kp); S.lookups.update(st)
                S.add_record(rec, parse_val(rec[3]), imd, r)
        del tasks
        out["rounds"].append(round_summary(S, r, time.time() - tr, {"frontier": len(frontier)}))
        res = solve(S, "A", track, dag, dp(r, "A"))
        resB = solve(S, "B", track, dag, dp(r, "B"))
        out["rounds"][-1]["solve"] = res["summary"]
        out["rounds"][-1]["solve_B"] = resB["summary"]
        if dag:
            out["rounds"][-1]["directions"] = {"A": res["directions"], "B": resB["directions"]}
        log(f"{label} round {r}: { {k: v for k, v in out['rounds'][-1].items() if k != 'directions'} }")
        write_partial(partial, out, res)
        if res["contradictions"]:
            out["stop"] = "contradiction"
            break
        if det_round is None and res["s_S"]["determined"]:
            det_round = r
    if out["stop"] is None:
        out["stop"] = "determined" if det_round is not None else f"rounds ({rounds})"
    out["result"] = res
    out["result_B"] = {k: resB[k] for k in ("summary", "s_S", "s_L", "contradictions")}
    out["determined_round"] = det_round
    out["kpath"] = dict(S.kpath)
    out["lookups"] = dict(S.lookups)
    out["outcome"] = "O2" if res["contradictions"] else ("O1" if res["s_S"]["determined"] else "O3")
    return out, S


def write_partial(path, out, res):
    """Amendment 4: the rounds so far and the last solve's parameter equations, after every round"""
    if path:
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump({"rounds": out["rounds"], "last_param_equations": res["param_equations"][:2000],
                       "last_contradictions": res["contradictions"]}, fh, indent=1, default=str)
        os.replace(tmp, path)


def frozen_pool():
    """Amendment 2: the parent's objects into the permanent generation before a fork, so that the workers' collector
    does not touch (and un-share) them"""
    gc.unfreeze()
    gc.collect()
    gc.freeze()


def round_summary(S, r, wall, extra):
    st = Counter(e[0] for e in S.reg.values() if e[3] == r)
    recs = [x for x in S.records if x[4] == r]
    rss = {"parent_maxrss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2),
           "worker_maxrss_gib": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2 ** 20, 2)}
    return dict(round=r, records=len(recs), registered={"valued": st["I"], "unknown": st["U"], "dropped": st["Z"]},
                total_records=len(S.records), total_graphs=len(S.reg), wall_s=round(wall, 1), **rss, **extra)


# ------------------------------------------------------------------ the exact solve

PROV_CAP = 2000          # provenance sets are reported, not used by the solve; capped for memory


def solve(S, mode="A", track=True, dag=False, dump=None):
    """substitution to a fixpoint, a sparse elimination of the rest; the parameter equations c0 + cS s_S + cL s_L = 0
    (each with the records it came from; an ORACLE relation's provenance is -1 - its graph's index); s_S / s_L
    determined or free; contradictions. mode A: P(L)'s semantics (the ORACLE's statuses and relations); mode B: the
    cusp records alone, every member an unknown (Amendment 1). track=False (Amendment 4, L = 13): no provenance is
    propagated; a parameter equation reports its originating record only. dag=True (GR-10b): a dependency record (each
    substituted value: its record and the values it used; each pivot: its record and the values and pivots it used;
    each parameter equation: the same), the parameter equations by direction, and the closures of the first 200
    equations outside the dominant direction (their records to `dump`, a jsonl path)"""
    if dag:
        # GR-10b (Amendment 1): the records in key order, so the solve's split and directions are reproducible
        S.records.sort(key=lambda r: r[0])
    rows = []
    for i, (key, terms, rhs, imd, rnd) in enumerate(S.records):
        coef, const = {}, Aff(0)
        for d, a in terms:
            e = S.reg[d]
            if mode == "B" or e[0] == "U":
                coef[d] = coef.get(d, Fraction(0)) + Fraction(1, a)
            elif e[0] == "I":
                const = const + e[1] / a
        coef = {d: c for d, c in coef.items() if c != 0}
        rows.append([coef, rhs - const, frozenset((i,))])
    oracle_rows = []
    if mode == "A":
        for j, (d, eqs) in enumerate(sorted(S.oracle_eqs.items())):
            for a in eqs:
                oracle_rows.append((a, frozenset((-1 - j,)), ("oracle", d) if dag else None))
    # substitution
    val, vdep, pivdep = {}, {}, {}
    by_col = {}
    for j, r in enumerate(rows):
        for d in r[0]:
            by_col.setdefault(d, []).append(j)
    queue = [j for j, r in enumerate(rows) if len(r[0]) == 1]
    live = [len(r[0]) for r in rows]
    while queue:
        j = queue.pop()
        coef, rhs, prov = rows[j]
        free = [d for d in coef if d not in val]
        if len(free) != 1:
            continue
        d = free[0]
        acc = rhs
        pv = set(prov) if track else None
        for e, c in coef.items():
            if e != d:
                acc = acc - val[e][0] * c
                if track and len(pv) < PROV_CAP:
                    pv |= val[e][1]
        val[d] = (acc / coef[d], (frozenset(pv) if len(pv) < PROV_CAP else frozenset()) if track else None)
        if dag:
            vdep[d] = (j, tuple(e for e in coef if e != d))
        for k in by_col.get(d, ()):
            live[k] -= 1
            if live[k] == 1:
                queue.append(k)
    params, rest = list(oracle_rows), []
    for j, (coef, rhs, prov) in enumerate(rows):
        acc, free = rhs, {}
        pv = set(prov) if track else None
        used = []
        for d, c in coef.items():
            if d in val:
                acc = acc - val[d][0] * c
                if dag:
                    used.append(d)
                if track and len(pv) < PROV_CAP:
                    pv |= val[d][1]
            else:
                free[d] = c
        own = frozenset(pv) if track else prov
        if free:
            rest.append([free, acc, own, j, tuple(used)])
        else:
            params.append((acc, own, ("row", j, tuple(used), ()) if dag else None))
    n_rows, n_val = len(rows), len(val)
    del rows, by_col, live, queue, val
    # elimination of the rest (incremental: each row reduced by the earlier pivots; pivot = its smallest digest)
    piv = {}
    rest.sort(key=lambda r: min(r[0]))
    for coef, rhs, prov, j, used in rest:
        coef = dict(coef)
        pv = set(prov) if track else None
        upiv = []
        while True:
            hit = [d for d in coef if d in piv]
            if not hit:
                break
            d = min(hit)
            if dag:
                upiv.append(d)
            pc, prhs, pprov = piv[d]
            f = coef[d]
            for e, c in pc.items():
                x = coef.get(e, Fraction(0)) - f * c
                if x == 0:
                    coef.pop(e, None)
                else:
                    coef[e] = x
            rhs = rhs - prhs * f
            if track and len(pv) < PROV_CAP:
                pv |= pprov
        own = (frozenset(pv) if len(pv) < PROV_CAP else frozenset()) if track else prov
        if not coef:
            params.append((rhs, own, ("row", j, used, tuple(upiv)) if dag else None))
            continue
        d = min(coef)
        f = coef[d]
        piv[d] = ({e: c / f for e, c in coef.items()}, rhs / f, own)
        if dag:
            pivdep[d] = (j, used, tuple(upiv))
    # the parameter equations: 0 = acc, i.e. acc.c + acc.s s_S + acc.l s_L = 0
    contra = [(a, p) for a, p, _ in params if a.const() and a.c != 0]
    nontriv = [(a, p, dp) for a, p, dp in params if not a.const()]
    ident = sum(1 for a, _, _ in params if a.zero())
    # row-reduce the nontrivial ones over (s_S, s_L)
    det, rank, inconsistent = _param_values(nontriv)
    contradictions = [{"residual": str(a.c), "records": sorted(p)[:50]} for a, p in contra]
    if inconsistent:
        contradictions.append({"parameter_system": "inconsistent", "rows": len(inconsistent)})
    summary = {"mode": mode, "rows": n_rows, "oracle_relations": len(oracle_rows), "substituted": n_val, "provenance": track, "eliminated_pivots": len(piv), "residual_unknowns_rows": len(rest),
               "param_equations": len(nontriv), "identities": ident, "contradictions": len(contradictions),
               "param_rank": rank, "s_S": det["s_S"], "s_L": det["s_L"]}
    eqs = [{"c0": str(a.c), "cS": str(a.s), "cL": str(a.l), "records": sorted(p)[:200], "n_records": len(p),
            "oracle_relations": sum(1 for x in p if x < 0)} for a, p, _ in nontriv[:10000]]
    summary["param_equations_from_records_only"] = sum(1 for a, p, _ in nontriv if all(x >= 0 for x in p))
    summary["param_equations_using_oracle"] = sum(1 for a, p, _ in nontriv if any(x < 0 for x in p))
    out = {"summary": summary, "s_S": det["s_S"], "s_L": det["s_L"], "contradictions": contradictions,
           "param_equations": eqs}
    if dag:
        out["directions"] = directions(S, mode, nontriv, vdep, pivdep, dump)
        summary["directions"] = out["directions"]["counts"]
        summary["minor_equations"] = out["directions"]["minor_equations"]
    return out


def _param_values(nontriv):
    """s_S / s_L from the nontrivial parameter equations: determined, a relation, or free (the 2-column row reduction)"""
    M = [[a.s, a.l, -a.c] for a, _, _ in nontriv]
    rank, pivs = 0, []
    for col in (0, 1):
        p = next((i for i in range(rank, len(M)) if M[i][col] != 0), None)
        if p is None:
            continue
        M[rank], M[p] = M[p], M[rank]
        pv = M[rank][col]
        M[rank] = [x / pv for x in M[rank]]
        for i in range(len(M)):
            if i != rank and M[i][col] != 0:
                f = M[i][col]
                M[i] = [a - f * b for a, b in zip(M[i], M[rank])]
        pivs.append(col)
        rank += 1
    det = {}
    for name, col in (("s_S", 0), ("s_L", 1)):
        if col in pivs:
            i = pivs.index(col)
            other = 1 - col
            if M[i][other] == 0:
                det[name] = {"determined": True, "value": str(M[i][2])}
            else:
                det[name] = {"determined": False, "relation": f"{name} + {M[i][other]} * {('s_L', 's_S')[col]} = {M[i][2]}"}
        else:
            det[name] = {"determined": False}
    inconsistent = [i for i in range(rank, len(M)) if M[i][2] != 0]
    return det, rank, inconsistent


def _dkey(a):
    """a parameter equation's direction: (1, cL/cS, c0/cS) if cS != 0, else (0, 1, c0/cL)"""
    if a.s != 0:
        return (1, a.l / a.s, a.c / a.s)
    return (0, Fraction(1), a.c / a.l)


CLOSURE_CAP = 2000000


def _closure(dep, vdep, pivdep):
    """every record a parameter equation rests on, through the dependency record (at most CLOSURE_CAP records: a
    closure that reaches the cap is marked truncated by its size)"""
    rows = set()
    if dep is None or dep[0] != "row":
        return rows
    _, j, used, upiv = dep
    rows.add(j)
    vs, ps = list(used), list(upiv)
    seen_v, seen_p = set(), set()
    while (vs or ps) and len(rows) < CLOSURE_CAP:
        if vs:
            d = vs.pop()
            if d in seen_v:
                continue
            seen_v.add(d)
            jj, others = vdep[d]
            rows.add(jj)
            vs.extend(others)
        else:
            d = ps.pop()
            if d in seen_p:
                continue
            seen_p.add(d)
            jj, uv, up = pivdep[d]
            rows.add(jj)
            vs.extend(uv)
            ps.extend(up)
    return rows


def _row_inputs(S, mode, j):
    """record j's external inputs: a nonzero constant rhs (a loop-13 value through its image) and, in mode A, valued
    members (ORACLE-inherited loop-13 values)"""
    key, terms, rhs, imd, rnd = S.records[j]
    inh = [(d.hex(), str(S.reg[d][1])) for d, _a in terms if mode == "A" and S.reg[d][0] == "I"]
    return {"rhs_const": str(rhs.c) if rhs.c != 0 else None, "rhs_params": not rhs.const(),
            "image": imd.hex() if imd else None, "inherited": inh}


def directions(S, mode, nontriv, vdep, pivdep, dump):
    from collections import Counter as _C
    cnt = _C(_dkey(a) for a, _, _ in nontriv)
    fmt = lambda k: f"({k[0]}, {k[1]}, {k[2]})"  # noqa: E731
    res = {"counts": {fmt(k): v for k, v in cnt.most_common()}, "minor_equations": 0}
    if not cnt:
        return res
    dom = cnt.most_common(1)[0][0]
    minor = [(a, p, dp) for a, p, dp in nontriv if _dkey(a) != dom]
    res["dominant"] = fmt(dom)
    res["minor_equations"] = len(minor)
    res["minor_from_oracle"] = sum(1 for _, _, dp in minor if dp is not None and dp[0] == "oracle")
    res["minor_originating_records"] = len({dp[1] for _, _, dp in minor if dp is not None and dp[0] == "row"})
    minor.sort(key=lambda t: t[2][1] if t[2] is not None and t[2][0] == "row" else -1)
    closures, inter_rows, inter_ext, union = [], None, None, set()
    for a, p, dp in minor[:200]:
        rws = _closure(dp, vdep, pivdep)
        ext = set()
        for j in rws:
            ri = _row_inputs(S, mode, j)
            if ri["rhs_const"] is not None or ri["inherited"]:
                ext.add(j)
        inter_rows = set(rws) if inter_rows is None else inter_rows & rws
        inter_ext = set(ext) if inter_ext is None else inter_ext & ext
        if len(union) < 300000:
            union |= rws
        closures.append({"eq": [str(a.c), str(a.s), str(a.l)], "row": dp[1] if dp and dp[0] == "row" else None,
                         "oracle": dp[1].hex() if dp and dp[0] == "oracle" else None, "closure_records": len(rws),
                         "truncated": len(rws) >= CLOSURE_CAP,
                         "external_input_records": len(ext),
                         "external_sample": [dict(row=j, **_row_inputs(S, mode, j)) for j in sorted(ext)[:20]]})
    res["closures"] = closures
    res["closure_intersection"] = sorted(inter_rows or ())[:1000]
    res["external_intersection"] = [dict(row=j, **_row_inputs(S, mode, j)) for j in sorted(inter_ext or ())[:200]]
    res["closure_union_records"] = len(union)
    if dump:
        with open(dump, "w") as fh:
            for j in sorted(union):
                key, terms, rhs, imd, rnd = S.records[j]
                fh.write(json.dumps({"row": j, "key": key.hex(), "round": rnd, "image": imd.hex() if imd else None,
                                     "rhs": rhs.js(), "terms": [[d.hex(), a, S.reg[d][0], str(S.reg[d][1])]
                                                                for d, a in terms]}) + "\n")
    return res


# ------------------------------------------------------------------ the control (G10-a)

def cmd_control(argv):
    args = [a for a in argv if not a.startswith("--")]
    o = dict(a[2:].split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    L = int(args[0])
    procs = int(o.get("procs", os.cpu_count() or 1))
    nseeds, rounds = int(o.get("seeds", 20)), int(o.get("rounds", 2))
    mutate = bytes.fromhex(o["mutate"]) if "mutate" in o else None
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.datasets import load_loop
    from bootstrap_rules.symmetry import graph_key
    dlm1 = load_loop(L - 1, keep_rotation=True)
    digs = [cert_digest(graph_key(G)[0]) for G in dlm1.fgraphs]
    index = {d: j for j, d in enumerate(digs)}
    if len(index) != len(digs):
        raise Refusal(f"loop {L - 1}: a digest twice")
    nz = sorted((digs[j], j) for j in range(len(digs)) if Fraction(dlm1.coeffs[j]) != 0)
    seeds = nz[:nseeds]
    log(f"control L = {L}: loop {L - 1} has {len(digs):,} graphs, {len(nz):,} nonzero; {len(seeds)} seeds, rounds {rounds}"
        + (f", mutate {mutate.hex()}" if mutate else ""))
    res = []
    for d, j in seeds:
        values = DevValues(index, dlm1.coeffs, d, mutate)
        out, S = run_rounds([(d, dlm1.fgraphs[j])], values, rounds, procs, 2 * 10 ** 8, 10 ** 9, f"seed {d.hex()[:12]}")
        truth = str(Fraction(dlm1.coeffs[j]))
        got = out["result"]["s_S"]
        gotB = out["result_B"]["s_S"]
        item = {"seed": d.hex(), "truth": truth, "outcome": out["outcome"], "s_S": got, "s_S_B": gotB,
                "correct_B": (gotB.get("value") == truth) if gotB["determined"] else None,
                "correct": (got.get("value") == truth) if got["determined"] else None,
                "rounds": out["rounds"], "stop": out["stop"], "contradictions": out["result"]["contradictions"]}
        if got["determined"]:
            # the mutant's target (G10-a'; GR-10b, the review's finding 4: deterministic): among the parameter
            # equations that hold s, every provenance record whose image is a loop-(L-1) graph other than the seed with
            # a nonzero rhs; the smallest such image digest
            cands = set()
            for eq in out["result"]["param_equations"]:
                if eq["cS"] == "0":
                    continue
                for i in eq["records"]:
                    if i < 0:
                        continue
                    key, terms, rhs, imd, rnd = S.records[i]
                    if imd is not None and imd != d and not rhs.zero():
                        cands.add(imd)
            if cands:
                item["mutant_target"] = min(cands).hex()
        res.append(item)
        log(f"  seed {d.hex()[:12]}: truth {truth}, {out['outcome']}, s = {got}, correct {item['correct']}")
    summ = {"L": L, "seeds": len(res), "determined": sum(1 for x in res if x["s_S"]["determined"]),
            "determined_B": sum(1 for x in res if x["s_S_B"]["determined"]), "wrong_B": sum(1 for x in res if x["correct_B"] is False),
            "correct": sum(1 for x in res if x["correct"]), "wrong": sum(1 for x in res if x["correct"] is False),
            "contradictions": sum(1 for x in res if x["contradictions"]), "mutate": mutate.hex() if mutate else None,
            "wall_s": round(time.time() - t0, 1), "items": res}
    json.dump(summ, open(o["out"] + ".json", "w"), indent=1)
    log(f"CONTROL L = {L}: {summ['determined']} of {summ['seeds']} determined, {summ['correct']} correct, "
        f"{summ['wrong']} wrong, {summ['contradictions']} with a contradiction")
    return 0


# ------------------------------------------------------------------ L = 13 (G10-b, G10-c)

def l13_graph(rs, slot):
    from residue import nonmap_fg, rec_to_fg
    from embedding_cusp_shim import computed_rotation, image_is_3_connected
    rs.seek(int(slot) * 192)
    r = rs.read(192)
    G = nonmap_fg(r) if r[0] == 0 and r[1] == 0xFE else rec_to_fg(r)
    if image_is_3_connected(G):
        G.rot = computed_rotation(G)
    return G


def cmd_l13(argv):
    import numpy as np
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.symmetry import graph_key
    o = dict(a[2:].split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    D = o["D"]
    procs = int(o.get("procs", os.cpu_count() or 1))
    rounds, max_keys, wall = int(o.get("rounds", 3)), int(o.get("max-keys", 2 * 10 ** 8)), int(o.get("wall", 72000))
    fam_id = int(o.get("family-id", 1))
    g8 = json.load(open(o["gr8j"]))
    dtless = g8["system"]["determined_dtless"]
    bind = {}
    # ---- G10-b: the bindings
    ej = json.load(open(os.path.join(D, "plrun", "export", "S", "export.json")))
    nzp = os.path.join(D, "plrun", "export", "S", "nz.bin")
    h = hashlib.blake2b(digest_size=32)
    with open(nzp, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 26), b""):
            h.update(b)
    bind["nz_bin_blake2b256"] = h.hexdigest() == ej["files"]["nz.bin"]["blake2b256"]
    bind["ident_rows"] = os.path.getsize(os.path.join(D, "run", "ident.bin")) == 37 * ej["n_registered"]
    fsha = hashlib.sha256(open(o["family"], "rb").read()).hexdigest()
    bind["family_bin_sha256"] = fsha
    vals = L13Values(D, o["family"], dtless)
    sl = np.asarray(vals.nzslot)
    bind["nz_slots_sorted"] = bool((sl[1:] > sl[:-1]).all())
    del sl
    rs = open(ej["recs_seg"]["path"], "rb")
    fam = vals.fam
    if "seeds-npz" in o:
        # GR-10b (b): the first `seeds-n` members of family `seeds-fam` in production digest order (GR-8k's digests),
        # located through ident.bin; each digest recomputed from its record
        z = np.load(o["seeds-npz"], allow_pickle=False)
        sf = int(o.get("seeds-fam", 0))
        digs = sorted(bytes(r) for r, f in zip(z["digest"], z["fam"]) if int(f) == sf)[:int(o.get("seeds-n", 64))]
        members = []
        for d in digs:
            r = vals.row(d)
            if r is None or r[0] != 1:
                raise Refusal(f"seed {d.hex()}: not an undetermined row of ident.bin")
            j = int(np.searchsorted(vals.famslot, np.uint32(r[1])))
            members.append((d, fam[j]))
        fam_id = sf
    else:
        members = [(None, f) for f in fam[fam["fam"] == fam_id][:int(o.get("max-seeds", 10 ** 9))]]
    seeds, ok64 = [], True
    for dwant, f in members:
        G = l13_graph(rs, f["slot"])
        d = cert_digest(graph_key(G)[0])
        r = vals.row(d)
        v = vals.value(d)
        x0, n = Fraction(int(f["x0n"]), int(f["x0d"])), Fraction(int(f["nn"]), int(f["nd"]))
        want = Aff(x0, n, 0) if int(f["fam"]) == 1 else Aff(x0, 0, n)
        ok64 = ok64 and r is not None and r[0] == 1 and r[1] == int(f["slot"]) and v == want and int(f["fam"]) == fam_id \
            and (dwant is None or d == dwant)
        seeds.append((d, G))
    bind["members_kind1_and_values"] = ok64
    bind["members"] = len(seeds)
    step = max(1, len(vals.nz) // 1000)
    okv = 0
    for j in range(0, step * 1000, step):
        if j >= len(vals.nz):
            break
        G = l13_graph(rs, int(vals.nz["slot"][j]))
        if vals.value(cert_digest(graph_key(G)[0])) == Aff(Fraction(int(vals.nz["V"][j]), 65536)):
            okv += 1
    bind["nz_sample_1000"] = okv
    bind["dtless_absent"] = all(vals.row(bytes.fromhex(d)) is None for d in dtless)
    bind["family_bin_expected"] = o.get("family-sha")
    passed = bind["nz_bin_blake2b256"] and bind["ident_rows"] and bind["nz_slots_sorted"] and ok64 and okv == 1000 \
        and bind["dtless_absent"] and (o.get("family-sha") is None or fsha == o["family-sha"])
    log(f"G10-b: {bind} -> {'PASS' if passed else 'FAIL'}")
    out = {"programme": "gpu_rewrite GR-10: the 14 -> 13 cusp equations around the small family", "bind": bind,
           "bind_pass": passed, "family_id": fam_id}
    if not passed:
        json.dump(out, open(o["out"] + ".json", "w"), indent=1)
        raise Refusal("G10-b failed")
    STATS.clear()
    res, S = run_rounds(seeds, vals, rounds, procs, max_keys, wall, o.get("label", "L13 small family"), track=False,
                        partial=o["out"] + ".partial.json", dag=o.get("dag") == "1",
                        dump_prefix=o["out"] if o.get("dag") == "1" else None)
    out.update(res)
    out["wall_s"] = round(time.time() - t0, 1)
    json.dump(out, open(o["out"] + ".json", "w"), indent=1, default=str)
    log(f"OUTCOME {out['outcome']}: s_S {out['result']['s_S']}, s_L {out['result']['s_L']}, stop {out['stop']}")
    return 0


def cmd_devrun(argv):
    """development only: a synthetic run directory over a g3 directory's cur.rec (hashed values; every 11th record a
    family member; record 5 left out of ident.bin as a DT-less stand-in), for the l13 mode's code path"""
    import numpy as np
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.symmetry import graph_key
    from residue import nonmap_fg, rec_to_fg
    g3, out = [a for a in argv if not a.startswith("--")]
    recp = os.path.abspath(os.path.join(g3, "cur.rec"))
    raw = open(recp, "rb").read()
    n = len(raw) // 192
    os.makedirs(os.path.join(out, "run"), exist_ok=True)
    os.makedirs(os.path.join(out, "plrun", "export", "S"), exist_ok=True)
    ident, nz, fam, dtl = [], [], [], {}
    for i in range(n):
        r = raw[192 * i:192 * (i + 1)]
        if r[0] == 0 and r[1] != 0xFE:
            continue
        d = cert_digest(graph_key(nonmap_fg(r) if r[0] == 0 and r[1] == 0xFE else rec_to_fg(r))[0])
        h = (i * 2654435761 + 17) % 4001
        if i == 5:
            dtl[d.hex()] = "3/4"
            continue
        if i % 11 == 0:
            kind = 1
            fam.append(struct.pack("<IBqqqq", i, (i // 11) % 2, ((i * 7) % 9) - 4, 8, ((i * 5) % 3) + 1, 2))
        elif h % 3:
            kind = 0
            nz.append(struct.pack("<QQiI", i, 0, (h - 2000) * 1024, i))
        else:
            kind = 2
        ident.append(d + bytes(16) + bytes([kind]) + struct.pack("<I", i))
    ident.sort()
    open(os.path.join(out, "run", "ident.bin"), "wb").write(b"".join(ident))
    nzb = b"".join(nz)
    open(os.path.join(out, "plrun", "export", "S", "nz.bin"), "wb").write(nzb)
    open(os.path.join(out, "family.bin"), "wb").write(b"".join(fam))
    json.dump({"files": {"nz.bin": {"bytes": len(nzb), "blake2b256": hashlib.blake2b(nzb, digest_size=32).hexdigest()}},
               "n_registered": len(ident), "recs_seg": {"path": recp, "rows": n}},
              open(os.path.join(out, "plrun", "export", "S", "export.json"), "w"))
    json.dump({"system": {"determined_dtless": dtl}}, open(os.path.join(out, "gr8j.json"), "w"))
    print(json.dumps({"records": n, "ident": len(ident), "nz": len(nz), "family": len(fam), "dtless": dtl}))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("BOOTSTRAP_RULES_ENGINE", "nauty")
    cmds = {"control": cmd_control, "l13": cmd_l13, "devrun": cmd_devrun}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        raise SystemExit(__doc__)
    sys.exit(cmds[sys.argv[1]](sys.argv[2:]))
