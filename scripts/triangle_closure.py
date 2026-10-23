#!/usr/bin/env python
"""pipeline_completion C-4 -- the triangle closure as a STAGE.

The cusp-driven pipeline `P(L)` cannot finish L = 12 on its own
(`pipeline_completion/PLAN.md` section 0):

  * it never SEES the DT-less graphs (no double triangle => in no cusp
    fibre) -- 1, 0, 0, 1, 2 of them at L = 8..12, all nonzero;
  * at L = 12 its own equations leave a RANK deficit of 2 (the free pair,
    `l12_rehearsal/notes.md` E9), which F-5 closed with `--inject-values`
    taken from a closure on PUBLISHED values.

This stage closes both with the triangle rule (`rules/triangle.py`) applied
at the specific SITES that hold them, from one run's own artifacts plus the
loop-(L-1) input the run consumed. It reads no loop-L dataset: the published
loop-L values enter only the final comparison (the pre-registration and the
W-8 census), never the computation.

SITES. A site is a triangle-rule image M: a multigraph on L+2 vertices with
one weight-6 vertex v, reached by shrinking a triangle of a loop-L graph or
collapsing an edge of a loop-(L-1) graph. Its equation is

    sum_{(F, tri) -> M} |Aut M|/|F^tri| c_F  =  2 sum_{(G, e) -> M} |Aut M|/|G^edge| c_G.

GENERATION (the DT-less graphs). Theorem A of `triangle_expansion/notes.md`:
a DT-less graph's every triangle image has no double triangle avoiding v
("F1"). So the stage
  A. shrinks every triangle of every NONZERO graph the run holds (the final
     K slices' `nz.run`: digest + structure) and keeps each image that
     passes F1;
  B. collapses every edge of every NONZERO loop-(L-1) graph of the input and
     keeps each image that passes F1;
  C. enumerates the DT-less pre-images of every kept image
     (`unshrink.unshrink_triangle_dtless`: cancelling splits included).
Why A + B reach every nonzero DT-less graph F: every f-graph has a triangle
(its solid graph is simple, planar, of minimum degree >= 4, while a
triangle-free simple planar graph has fewer than 2n edges); the equation of
F's image M reads w_F c_F + (co-members) = (loop-(L-1) terms), so with
c_F != 0 either a co-member or a loop-(L-1) term is nonzero -- and A or B
then sees M. The co-member must be a graph the run holds: that is the run's
COVERAGE (Phase P + the W-8 census), measured, not argued here. What A + B
do NOT reach: two DT-less graphs that are each other's only nonzero partner
at a site with a zero right-hand side. That residue, if any, is what the
census would still name.

UNKNOWNS. (i) the DT-less graphs of C that the run does not hold;
(ii) `--free-from=<run>`: the undetermined digests (with structures) left in
the final K slices' `unknown.run` of a run that stopped at its elimination
-- the cusp system's free unknowns; (iii) `--as-unknown=<k>`: a POSITIVE
CONTROL -- k nonzero graphs of the run, chosen deterministically, whose
values the stage must re-derive from their own triangle equations;
(iv) `--recheck=<json>`: the free unknowns a late injection valued (FV, below).
Every unknown's value in the run (if any) is ignored.

EQUATIONS. One per image of an unknown. Known left-hand terms: the run's
NONZERO graphs at that image (values from the final K registry). Graphs the
run holds as zero contribute 0; graphs the run never discovered are taken as
zero -- the same assumption the run's own certification makes, and the one
the census measures. Right-hand terms: the input's nonzero loop-(L-1) graphs.
An unknown's own terms come from its own triangle orbits (a zero-valued free
unknown would otherwise drop out, as it did from `free_closure.py`). The
system is solved exactly over Q; a unique solution and a zero residual on
every equation are required.

    BOOTSTRAP_RULES_ENGINE=nauty PYTHONHASHSEED=0 python scripts/triangle_closure.py <L> \\
        --run=<certified run dir> [--free-from=<run dir> | --recheck=<json>] [--as-unknown=<k>] \\
        (or --run=<stopped run> --free-from=<the same run>: l13_memory LI) \\
        [--procs=<p>] [--chunks=<k per nz.run file>] [--out=<json>] \\
        [--inject-out=<tsv>] [--emit-out=<tsv>] [--crosscheck=<run dir>]

l13_memory LI (evidence/li/PREREG_LI.md): `--run` may also be a run that is NOT certified -- one
stopped after Phase S with free unknowns (`owner_pipeline.py --stop-after=S`) -- when `--free-from`
names the SAME directory. Its knowns are then the last closed K slices' values (the run holds no
emit, so `--emit-out` is refused), and its `--inject-out` is what `owner_pipeline.py --resume
--late-inject` consumes. A run that cannot certify (free unknowns) would otherwise have no route.

The loop-(L-1) input is read from the run's own `input` record (`bind_input`): a run on the
nonzero-only input (`owner_pipeline.py --input=nonzero`, l13_memory NZ) is read from NZ_DIR.

l13_memory FV (evidence/fv/PREREG_FV.md; the LI review's F7): `--recheck=<json>` re-derives the free
values a run was given by `--late-inject`, from its CERTIFIED state. The json is the `--out` of the
closure on the stopped run: it names this run as both `run` and `free_from`, and (since FV) it carries
every unknown's `spec`. Each of its free unknowns must hash to its digest under the run's engine and carry,
in the run's final registry, the value the json solved. It then becomes an unknown of kind
`recheck`, its run value set aside as the truth, and is solved with the DT-less graphs and the
controls. The run's own checks cannot see a wrong split of a sum the cusp equations fix; this
can, at the triangle equations of every graph the run holds at the end. A value that differs is a
RECHECK MISMATCH: exit 1, and `--inject-out` / `--emit-out` are not written. Recheck unknowns, like
controls, never enter those files, so with equal values they are byte-identical to a run without
the flag.

`--inject-out` writes the solved (digest, value) pairs in the
`--inject-values` format; `--emit-out` writes the run's emit completed with
the unknowns' rows (status `triangle`), for the W-8 census. `--crosscheck`
looks up every known value the equations used in ANOTHER run's final
registry (e.g. a run without injection) and reports agreement.
"""
import glob
import hashlib
import json
import os
import struct
import sys
import time
from fractions import Fraction
from multiprocessing import get_context
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS.parent / "src"))
sys.path.insert(0, str(SCRIPTS))

from bootstrap_rules.canonical import cert_digest          # noqa: E402
from bootstrap_rules.graph import FGraph                    # noqa: E402
from bootstrap_rules.highlights import highlight_orbits     # noqa: E402
from bootstrap_rules.pinch import collapse_edge, shrink_triangle  # noqa: E402
from bootstrap_rules.symmetry import graph_key              # noqa: E402
from bootstrap_rules.unshrink import (unshrink_triangle_dtless,  # noqa: E402
                                      v_free_double_triangle)
import sharded as sh                                        # noqa: E402
from pipeline_prototype import pack_spec, unpack_spec       # noqa: E402

REG = struct.Struct("<16sBBHII")   # owner_resident.REG: digest, code, disc, round, heap_off, heap_len
CODE = {1: "Z", 2: "I", 3: "U", 4: "V"}


class Refusal(Exception):
    pass


def _sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- run reading

def _slice_manifest(sdir, expect_sha):
    raw = open(os.path.join(sdir, "manifest.json"), "rb").read()
    if hashlib.sha256(raw).hexdigest() != expect_sha:
        raise Refusal(f"{sdir}/manifest.json does not hash to the {expect_sha[:16]} that binds it")
    return json.loads(raw)


def _role_bytes(sdir, mf, role):
    ent = mf["projection"]["roles"][role]
    path = os.path.join(sdir, role)
    raw = open(path, "rb").read()
    if len(raw) != ent["bytes"] or hashlib.sha256(raw).hexdigest() != ent["sha256"]:
        raise Refusal(f"{path}: {len(raw)} B / sha differ from its manifest")
    return raw, ent["count"]


def final_slices(run_dir):
    """The run's final owner slices, each bound by the sha that names it:
    from the certificate of a certified run, else from the last closed
    barrier that has K attempts (a run that stopped at its elimination)."""
    for kind in ("CERTIFIED", "CORE_CERTIFIED"):
        p = os.path.join(run_dir, f"{kind}.json")
        if os.path.exists(p):
            cert = json.load(open(p))
            if cert.get("kind") != kind or cert.get("reasons"):
                raise Refusal(f"{p}: kind {cert.get('kind')}, reasons {cert.get('reasons')}")
            sl = cert["final_slices"]
            return cert, [(s["dir"], _slice_manifest(s["dir"], s["manifest_sha"])) for s in sl]
    closed = sorted(glob.glob(os.path.join(run_dir, "round*", "CLOSED.json")))
    for p in reversed(closed):
        c = json.load(open(p))
        k = (c.get("attempts") or {}).get("K")
        if k:
            return None, [(s["dir"], _slice_manifest(s["dir"], s["manifest_sha"])) for s in k]
    raise Refusal(f"{run_dir}: no certificate and no closed barrier with K slices")


def read_drivers(slices, role):
    """-> [(digest, spec)] of `role` (nz.run / unknown.run) over all slices."""
    out = []
    for sdir, mf in slices:
        raw, cnt = _role_bytes(sdir, mf, role)
        out.extend((d, spec) for d, spec in sh.iter_run(raw, "drivers", cnt, f"{sdir}/{role}"))
    return out


class Registry:
    """The final registry of a run, one (tab, heap) pair per owner, rows in
    digest order. `value(d)` -> Fraction, or None for an unvalued unknown;
    KeyError if the run never registered d."""

    def __init__(self, slices):
        self.N = len(slices)
        self.parts = []
        for sdir, mf in slices:
            tab, cnt = _role_bytes(sdir, mf, "registry.tab")
            heap, _ = _role_bytes(sdir, mf, "registry.heap")
            if len(tab) != REG.size * cnt:
                raise Refusal(f"{sdir}/registry.tab: {len(tab)} B for {cnt} rows")
            self.parts.append((tab, heap, cnt))

    def _row(self, d):
        tab, heap, cnt = self.parts[sh.owner(d, self.N)]
        lo, hi = 0, cnt
        while lo < hi:
            mid = (lo + hi) // 2
            k = tab[mid * REG.size: mid * REG.size + 16]
            if k < d:
                lo = mid + 1
            else:
                hi = mid
        if lo < cnt and tab[lo * REG.size: lo * REG.size + 16] == d:
            return REG.unpack_from(tab, lo * REG.size), heap
        raise KeyError(d.hex())

    def value(self, d):
        (dd, code, disc, rnd, off, ln), heap = self._row(d)
        c = CODE.get(code)
        if c == "Z":
            return Fraction(0)
        if c == "U":
            return None
        if c in ("I", "V"):
            return Fraction(heap[off:off + ln].decode())
        raise Refusal(f"{d.hex()}: registry code {code}")

    def get(self, d):
        try:
            return ("registered", self.value(d))
        except KeyError:
            return ("absent", None)


# ------------------------------------------------------------------ workers

_G = {}


def _scan_L(task):
    """Pass A: every triangle of every nonzero loop-L graph of one nz.run
    file (entries i with i % K == k)."""
    path, cnt, k, K = task
    raw = open(path, "rb").read()
    targets = _G["targets"]
    hits, sites = [], {}
    n_graphs = n_orbits = 0
    for i, (d, spec) in enumerate(sh.iter_run(raw, "drivers", cnt, path)):
        if i % K != k:
            continue
        n_graphs += 1
        F = FGraph(*unpack_spec(spec))
        _, orbits = highlight_orbits(F, "triangle")
        for o in orbits:
            n_orbits += 1
            img = shrink_triangle(F, o.rep)
            di = cert_digest(img.cert)
            f1 = not v_free_double_triangle(img.fg, img.merged)
            if f1 or di in targets:
                hits.append((di, d, img.aut, int(o.sym)))
                if f1 and di not in sites:
                    sites[di] = (pack_spec(img.fg.n, sorted(img.fg.adj.items())), img.merged)
    return "A", hits, sites, n_graphs, n_orbits


def _scan_Lm1(task):
    """Pass B: every edge of every nonzero loop-(L-1) graph in rows [lo, hi)."""
    lo, hi = task
    dlm1 = _G["dlm1"]
    targets = _G["targets"]
    hits, sites = [], {}
    n_graphs = n_orbits = 0
    for i in range(lo, hi):
        c = dlm1.coeffs[i]
        if c == 0:
            continue
        n_graphs += 1
        G = dlm1.fgraphs[i]
        _, orbits = highlight_orbits(G, "edge")
        for o in orbits:
            n_orbits += 1
            img = collapse_edge(G, o.rep)
            di = cert_digest(img.cert)
            f1 = not v_free_double_triangle(img.fg, img.merged)
            if f1 or di in targets:
                hits.append((di, i, img.aut, int(o.sym), str(c)))
                if f1 and di not in sites:
                    sites[di] = (pack_spec(img.fg.n, sorted(img.fg.adj.items())), img.merged)
    return "B", hits, sites, n_graphs, n_orbits


def _dtless_site(item):
    """Pass C: the DT-less pre-images of one F1 image."""
    di, (spec, v) = item
    t = time.time()
    M = FGraph(*unpack_spec(spec))
    out = []
    for cand, _raw, _hcert, _term in unshrink_triangle_dtless(M, v):
        cert, aut = graph_key(cand)
        out.append((cert_digest(cert), pack_spec(cand.n, sorted(cand.adj.items())), aut))
    return di, out, time.time() - t


def _own_terms(spec):
    """An unknown's own LHS terms: {image digest: Fraction}, over its
    triangle orbits (summed per image, as `rules/triangle.py` does)."""
    F = FGraph(*unpack_spec(spec))
    _, orbits = highlight_orbits(F, "triangle")
    terms, f1 = {}, {}
    for o in orbits:
        img = shrink_triangle(F, o.rep)
        di = cert_digest(img.cert)
        terms[di] = terms.get(di, Fraction(0)) + Fraction(img.aut, int(o.sym))
        f1[di] = not v_free_double_triangle(img.fg, img.merged)
    return terms, f1


# ------------------------------------------------------------------- solve

def solve_exact(rows, unknowns):
    """rows: [(image hex, {unknown hex: Fraction}, rhs Fraction)].
    -> (solution {hex: Fraction} or None, rank, residuals)."""
    cols = sorted(unknowns)
    idx = {u: j for j, u in enumerate(cols)}
    A = [[r[1].get(u, Fraction(0)) for u in cols] + [r[2]] for r in rows]
    m, n = len(A), len(cols)
    piv_cols, r = [], 0
    for j in range(n):
        p = next((i for i in range(r, m) if A[i][j] != 0), None)
        if p is None:
            continue
        A[r], A[p] = A[p], A[r]
        pv = A[r][j]
        A[r] = [x / pv for x in A[r]]
        for i in range(m):
            if i != r and A[i][j] != 0:
                f = A[i][j]
                A[i] = [a - f * b for a, b in zip(A[i], A[r])]
        piv_cols.append(j)
        r += 1
    rank = r
    inconsistent = any(all(x == 0 for x in A[i][:n]) and A[i][n] != 0 for i in range(m))
    if rank < n or inconsistent:
        return None, rank, inconsistent
    sol = {cols[j]: A[i][n] for i, j in enumerate(piv_cols)}
    return sol, rank, False


# ------------------------------------------------------------ recheck (FV)

DELIVERED = ("dtless", "free")   # the kinds --inject-out / --emit-out carry; never control or recheck


def _spec_digest(spec):
    """The digest of a spec under the current engine, as the run computes it."""
    cert, _ = graph_key(FGraph(*unpack_spec(spec)))
    return cert_digest(cert)


def load_recheck(path, run_dir, L, engine, run_input, reg):
    """FV: the free unknowns of the stopped closure `path` that the certified run `run_dir`
    consumed. -> ({hex: {"spec": bytes, "injected": str}}, {hex: stopped DT-less value}, sha256).
    Refuses a json that is not a solved closure of this run stopped, a free unknown without a spec
    or whose spec hashes elsewhere, and one the run does not hold at the json's value."""
    raw = open(path, "rb").read()
    try:
        r = json.loads(raw)
    except ValueError as e:
        raise Refusal(f"--recheck={path}: not json ({e})")
    if r.get("solved") is not True or r.get("run_kind") != "STOPPED":
        raise Refusal(f"--recheck={path}: not a SOLVED closure of a STOPPED run "
                      f"(solved {r.get('solved')}, run_kind {r.get('run_kind')})")

    def same(p):
        return p is not None and os.path.realpath(str(p)) == os.path.realpath(run_dir)
    if not (same(r.get("run")) and same(r.get("free_from"))):
        raise Refusal(f"--recheck={path}: run {r.get('run')} / free_from {r.get('free_from')}, not --run={run_dir}")
    if r.get("loop") != L or r.get("engine") != engine:
        raise Refusal(f"--recheck={path}: L = {r.get('loop')}, engine {r.get('engine')!r}; the run: L = {L}, {engine!r}")
    if (r.get("input") or {}).get("sha256") != run_input.get("sha256"):
        raise Refusal(f"--recheck={path}: its loop-(L-1) input is not the run's")
    unk = r.get("unknowns") or {}
    free = {h: u for h, u in unk.items() if u.get("kind") == "free"}
    if not free:
        raise Refusal(f"--recheck={path}: no free unknown, nothing to re-check")
    out = {}
    for h, u in sorted(free.items()):
        if not u.get("spec"):
            raise Refusal(f"{h}: no spec in {path} (a closure older than FV wrote it): run the closure on the "
                          f"stopped run again, with this script, before its state is reclaimed")
        try:
            spec = bytes.fromhex(u["spec"])
            got = _spec_digest(spec).hex()
        except Exception as e:     # a malformed hex or spec is a refusal, whatever raised it
            raise Refusal(f"{h}: its spec in {path} does not decode ({type(e).__name__}: {e})")
        if got != h:
            raise Refusal(f"{h}: its spec in {path} hashes to {got}")
        st, val = reg.get(bytes.fromhex(h))
        if st == "absent" or val is None:
            raise Refusal(f"{h}: {'not in' if st == 'absent' else 'unvalued in'} the certified run, which a late "
                          f"injection of it would have valued")
        try:
            want = Fraction(u.get("value"))
        except (TypeError, ValueError, ZeroDivisionError):
            raise Refusal(f"{h}: value {u.get('value')!r} in {path}")
        if val != want:
            raise Refusal(f"{h}: the run carries {val}, {path} solved {want}: the run did not consume this closure's values")
        out[h] = {"spec": spec, "injected": str(val)}
    stopped_dtless = {h: u.get("value") for h, u in unk.items() if u.get("kind") == "dtless"}
    return out, stopped_dtless, hashlib.sha256(raw).hexdigest()


def judge_recheck(unknowns, sol):
    """-> ({hex: re-derived}, {hex: [injected, re-derived]} for every recheck unknown that differs)."""
    got = {h: str(sol[h]) for h, u in unknowns.items() if u["kind"] == "recheck"}
    return got, {h: [unknowns[h]["truth"], v] for h, v in sorted(got.items()) if v != unknowns[h]["truth"]}


# -------------------------------------------------------------------- main

def bind_input(run_json, L):
    """The loop-(L-1) input the run consumed -> (path, PackedLoop). l13_memory NC
    (evidence/nc/PREREG_NC.md): the directory is the run's own record's -- NZ_DIR when its
    `input.kind` is "nonzero" (a PKLNZ001 file of the nonzero rows), PACKED_DIR otherwise --
    then the name, the size and the sha256 against the record, and the file's kind against
    the recorded one. Any mismatch is a Refusal. Pass B reads only nonzero rows either way."""
    from packed_input import NZ_DIR, PACKED_DIR, PackedLoop
    inp = run_json["input"]
    kind = inp.get("kind", "full")
    if kind not in ("full", "nonzero"):
        raise Refusal(f"the run's input kind is {kind!r}")
    pk = (NZ_DIR if kind == "nonzero" else PACKED_DIR) / f"loop_{L - 1}.pkl0"
    if os.path.basename(str(pk)) != inp["name"]:
        raise Refusal(f"the run consumed {inp['name']}, this would read {pk}")
    if not pk.is_file() or os.path.getsize(pk) != inp["bytes"] or _sha256_file(pk) != inp["sha256"]:
        raise Refusal(f"{pk} does not hash to the input the run recorded")
    try:
        dlm1 = PackedLoop(str(pk))
    except ValueError as e:
        raise Refusal(str(e))
    if dlm1.nonzero_only != (kind == "nonzero"):
        raise Refusal(f"{pk} is {'a nonzero-only (PKLNZ001)' if dlm1.nonzero_only else 'a full'} file, "
                      f"the run recorded a {kind} input")
    return pk, dlm1


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in argv if a.startswith("--"))
    known = {"run", "free-from", "as-unknown", "procs", "chunks", "out", "inject-out",
             "emit-out", "crosscheck", "rows-per-task", "recheck"}
    if len(args) != 1 or set(opts) - known or "run" not in opts:
        raise SystemExit(__doc__)
    if "recheck" in opts and "free-from" in opts:
        raise Refusal("--recheck re-derives a CERTIFIED run's injected free values; --free-from names free unknowns "
                      "still open (one or the other)")
    L = int(args[0])
    procs = int(opts.get("procs", os.cpu_count() or 1))
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:8.1f}s] {s}", flush=True)  # noqa: E731

    engine = os.environ.get("BOOTSTRAP_RULES_ENGINE")
    run_json = json.load(open(os.path.join(opts["run"], "run.json")))
    if run_json.get("loop") != L:
        raise Refusal(f"the run is L = {run_json.get('loop')}, not {L}")
    if engine != run_json.get("engine"):
        raise Refusal(f"BOOTSTRAP_RULES_ENGINE={engine!r}, the run's digests are {run_json.get('engine')!r}")

    cert, slices = final_slices(opts["run"])
    if cert is None:
        # l13_memory LI: a STOPPED run is accepted only as its own --free-from
        same = "free-from" in opts and os.path.realpath(opts["free-from"]) == os.path.realpath(opts["run"])
        if not same:
            raise Refusal("--run must be a certified run (its values are the knowns), or a stopped run "
                          "given as its own --free-from")
        if "emit-out" in opts:
            raise Refusal("--emit-out completes a certified run's emit; a stopped run has none")
        cert = {"kind": "STOPPED"}
    N = len(slices)
    reg = Registry(slices)
    log(f"run {opts['run']}: {cert['kind']}, L = {L}, N = {N}, engine {engine}")

    # the loop-(L-1) input the run consumed, bound by its sha in run.json
    inp = run_json["input"]
    pk, dlm1 = bind_input(run_json, L)
    log(f"input {pk}: {len(dlm1):,} loop-{L - 1} graphs ({inp.get('kind', 'full')}), "
        f"sha256 {inp['sha256'][:16]} = the run's")

    # --- the unknowns known before the scans: free + positive control
    unknowns = {}   # hex -> {"kind", "spec", "truth"}
    free_run = None
    if "free-from" in opts:
        fcert, fslices = final_slices(opts["free-from"])
        if fcert is not None:
            raise Refusal("--free-from names a CERTIFIED run: it has no free unknowns")
        frun = json.load(open(os.path.join(opts["free-from"], "run.json")))
        if frun.get("loop") != L or frun.get("engine") != engine:
            raise Refusal("--free-from is another loop or engine")
        free = read_drivers(fslices, "unknown.run")
        free_run = opts["free-from"]
        for d, spec in free:
            unknowns[d.hex()] = {"kind": "free", "spec": spec, "truth": None}
        log(f"free unknowns from {free_run}: {len(free)} ({', '.join(d.hex()[:8] for d, _ in free)})")
    nz = []
    for sdir, mf in slices:
        ent = mf["projection"]["roles"]["nz.run"]
        nz.append((os.path.join(sdir, "nz.run"), ent["count"], ent["sha256"], ent["bytes"]))
    for path, cnt, sha, nb in nz:
        if os.path.getsize(path) != nb or _sha256_file(path) != sha:
            raise Refusal(f"{path} differs from its manifest")
    n_nz = sum(c for _, c, _, _ in nz)
    log(f"nz.run: {n_nz:,} nonzero graphs with structures, all files hashed to their manifests")
    if "as-unknown" in opts:
        k = int(opts["as-unknown"])
        # deterministic: the k smallest blake2b(digest) among the nonzero set
        import heapq
        pick = heapq.nsmallest(k, ((hashlib.blake2b(d, digest_size=8).digest(), d, spec)
                                   for path, cnt, _, _ in nz
                                   for d, spec in sh.iter_run(open(path, "rb").read(), "drivers", cnt, path)))
        for _, d, spec in pick:
            unknowns[d.hex()] = {"kind": "control", "spec": spec, "truth": str(reg.value(d))}
        log(f"positive control: {k} nonzero graphs treated as unknown")
    recheck = None
    if "recheck" in opts:
        rfree, stopped_dtless, rsha = load_recheck(opts["recheck"], opts["run"], L, engine, inp, reg)
        for h, e in rfree.items():
            if h in unknowns:      # a control pick: the recheck takes it (the control count says so)
                log(f"  NOTE: {h[:16]} was a control pick; it is re-checked instead")
            unknowns[h] = {"kind": "recheck", "spec": e["spec"], "truth": e["injected"]}
        recheck = {"from": opts["recheck"], "sha256": rsha, "stopped_dtless": stopped_dtless}
        log(f"recheck from {opts['recheck']} (sha256 {rsha[:16]}): {len(rfree)} injected free value(s) set aside "
            f"as truth ({', '.join(h[:8] + ' = ' + e['injected'] for h, e in rfree.items())}); every spec hashes to "
            f"its digest")

    own = {}
    for h, u in unknowns.items():
        own[h] = _own_terms(u["spec"])
    targets = {di for h in own for di in own[h][0]}
    _G["targets"] = targets
    _G["dlm1"] = dlm1

    # --- passes A and B in one pool
    K = int(opts.get("chunks", 8))
    rows_per = int(opts.get("rows-per-task", 20000))
    tasks_A = [(p, c, k, K) for p, c, _, _ in nz for k in range(K)]
    tasks_B = [(lo, min(lo + rows_per, len(dlm1))) for lo in range(0, len(dlm1), rows_per)]
    hits_A, hits_B, sites = [], [], {}
    stat = {"A": [0, 0], "B": [0, 0]}
    ctx = get_context("fork")
    with ctx.Pool(procs) as pool:
        t = time.time()
        it = pool.imap_unordered(_dispatch, [("A", x) for x in tasks_A] + [("B", x) for x in tasks_B])
        for done, (tag, hits, st, ng, no) in enumerate(it, 1):
            (hits_A if tag == "A" else hits_B).extend(hits)
            for di, s in st.items():
                sites.setdefault(di, s)
            stat[tag][0] += ng
            stat[tag][1] += no
            if done % max(1, (len(tasks_A) + len(tasks_B)) // 10) == 0:
                log(f"  scans {done}/{len(tasks_A) + len(tasks_B)} tasks")
        wall_AB = time.time() - t
        log(f"pass A: {stat['A'][0]:,} loop-{L} graphs, {stat['A'][1]:,} triangle orbits, {len(hits_A):,} kept terms; "
            f"pass B: {stat['B'][0]:,} loop-{L - 1} graphs, {stat['B'][1]:,} edge orbits, {len(hits_B):,} kept terms; "
            f"{len(sites):,} F1 images ({wall_AB:.0f} s)")

        # --- pass C: the DT-less pre-images of every F1 image
        t = time.time()
        cand = {}
        site_cost = []
        for di, out, dt in pool.imap_unordered(_dtless_site, sorted(sites.items())):
            site_cost.append(dt)
            for d, spec, aut in out:
                c = cand.setdefault(d.hex(), {"spec": spec, "aut": aut, "sites": []})
                c["sites"].append(di.hex())
        wall_C = time.time() - t
        log(f"pass C: {len(sites):,} F1 images -> {len(cand)} DT-less graphs "
            f"({wall_C:.0f} s; slowest image {max(site_cost, default=0):.1f} s)")

    # --- the DT-less graphs become unknowns unless the run holds them
    dtless_report = {}
    for h, c in sorted(cand.items()):
        st, val = reg.get(bytes.fromhex(h))
        dtless_report[h] = {"aut": c["aut"], "sites": sorted(set(c["sites"])), "in_run": st,
                            "run_value": None if val is None else str(val)}
        if st == "absent":
            if h in unknowns:
                raise Refusal(f"{h}: DT-less AND already an unknown of another kind")
            unknowns[h] = {"kind": "dtless", "spec": bytes(c["spec"]), "truth": None}
            own[h] = _own_terms(unknowns[h]["spec"])
        else:
            log(f"  NOTE: DT-less {h[:16]} is in the run ({st}, {val}) -- kept as a known")

    # --- the equations: one per image of an unknown
    for h, (terms, f1) in own.items():
        if unknowns[h]["kind"] == "dtless":
            bad = [di.hex() for di, ok in f1.items() if not ok]
            if bad:
                raise Refusal(f"Theorem A violated: DT-less {h} has an image with a v-free DT: {bad}")
    site_set = {di for h in own for di in own[h][0]}
    # every image of an unknown must have been CAPTURED by the scans: a target
    # (free / control, known before them) or an F1 image (whose members and
    # loop-(L-1) terms the scans record whatever else they are). An F1 image
    # no scan produced has no nonzero member and no nonzero right-hand term.
    for di in site_set:
        f1_all = all(own[h][1][di] for h in own if di in own[h][0])
        if di not in targets and not f1_all:
            raise Refusal(f"image {di.hex()} of an unknown was neither a target nor an F1 image")
    unk_b = {bytes.fromhex(h) for h in unknowns}
    lhs_known = {}
    for di, d, aut, sym in hits_A:
        if di in site_set and d not in unk_b:
            lhs_known.setdefault(di, {}).setdefault(d, Fraction(0))
            lhs_known[di][d] += Fraction(aut, sym)
    rhs = {}
    for di, row, aut, sym, c in hits_B:
        if di in site_set:
            rhs.setdefault(di, []).append((row, Fraction(2 * aut, sym), Fraction(c)))
    rows, eq_report = [], []
    used_known = {}
    for di in sorted(site_set):
        coef = {h: own[h][0][di] for h in own if di in own[h][0]}
        s_known = Fraction(0)
        for d, term in sorted(lhs_known.get(di, {}).items()):
            v = reg.value(d)
            if v is None:
                raise Refusal(f"{d.hex()}: an unvalued unknown of the run in the equation of {di.hex()}")
            used_known[d.hex()] = str(v)
            s_known += term * v
        s_rhs = sum((t * c for _, t, c in rhs.get(di, [])), Fraction(0))
        rows.append((di.hex(), coef, s_rhs - s_known))
        eq_report.append({"image": di.hex(), "unknown_terms": {h: str(x) for h, x in sorted(coef.items())},
                          "known_lhs_terms": len(lhs_known.get(di, {})),
                          "known_lhs_sum": str(s_known), "rhs_terms": len(rhs.get(di, [])),
                          "rhs_sum": str(s_rhs),
                          "rhs_rows": [[r, str(t), str(c)] for r, t, c in sorted(rhs.get(di, []))][:50]})
    sol, rank, inconsistent = solve_exact(rows, list(unknowns))
    log(f"system: {len(rows)} equations in {len(unknowns)} unknowns, rank {rank}"
        f"{', INCONSISTENT' if inconsistent else ''}")
    residuals = None
    if sol is not None:
        residuals = {r[0]: str(sum((c * sol[h] for h, c in r[1].items()), Fraction(0)) - r[2]) for r in rows}
        if any(x != "0" for x in residuals.values()):
            raise Refusal(f"nonzero residual after the solve: {residuals}")
    result = {"programme": "pipeline_completion C-4", "loop": L, "run": opts["run"],
              "run_kind": cert["kind"], "free_from": free_run, "engine": engine,
              "input": inp, "N": N,
              "passes": {"A": {"graphs": stat["A"][0], "orbits": stat["A"][1], "kept": len(hits_A)},
                         "B": {"graphs": stat["B"][0], "orbits": stat["B"][1], "kept": len(hits_B)},
                         "F1_images": len(sites), "wall_AB_s": round(wall_AB, 1),
                         "wall_C_s": round(wall_C, 1), "slowest_site_s": round(max(site_cost, default=0), 2)},
              "dtless_generated": dtless_report,
              "unknowns": {h: {"kind": u["kind"], "truth": u["truth"],
                               "value": None if sol is None else str(sol[h]),
                               "images": sorted(di.hex() for di in own[h][0]),
                               "spec": bytes(u["spec"]).hex()}
                           for h, u in sorted(unknowns.items())},
              "rank": rank, "n_equations": len(rows), "solved": sol is not None,
              "equations": eq_report, "used_known_values": len(used_known),
              "wall_s": None,
              "source_sha256": {p: _sha256_file(SCRIPTS.parent / p) for p in
                                ("scripts/triangle_closure.py", "src/bootstrap_rules/unshrink.py")}}
    if sol is not None:
        ctl = {h: (u["truth"], str(sol[h])) for h, u in unknowns.items() if u["kind"] == "control"}
        bad = {h: v for h, v in ctl.items() if v[0] != v[1]}
        result["control"] = {"n": len(ctl), "mismatch": bad}
        log(f"solved: " + ", ".join(f"{h[:8]} ({unknowns[h]['kind']}) = {sol[h]}"
                                    for h in sorted(unknowns) if unknowns[h]["kind"] != "control"))
        if ctl:
            log(f"positive control: {len(ctl) - len(bad)}/{len(ctl)} re-derived exactly")
    rbad = {}
    if recheck is not None:
        got, rbad = ({}, {}) if sol is None else judge_recheck(unknowns, sol)
        # the stopped closure's DT-less values against this one's (reported; they were never injected)
        vs = {}
        for h, v in sorted(recheck["stopped_dtless"].items()):
            if h in unknowns:
                vs[h] = [v, None if sol is None else str(sol[h])]
            else:
                st, val = reg.get(bytes.fromhex(h))
                vs[h] = [v, f"in the run: {val}" if st != "absent" else "not generated"]
        recheck.update(n=sum(u["kind"] == "recheck" for u in unknowns.values()), values=got,
                       mismatch=None if sol is None else rbad, dtless_vs_stopped=vs,
                       dtless_equal=all(a == b for a, b in vs.values()))
        del recheck["stopped_dtless"]
        result["recheck"] = recheck
        if sol is not None:
            for h, (inj, new) in rbad.items():
                log(f"RECHECK MISMATCH {h}: the run carries {inj} (injected), its triangle equations give {new}")
            log(f"recheck: {recheck['n'] - len(rbad)}/{recheck['n']} injected free value(s) re-derived exactly; "
                f"the stopped closure's DT-less values {'equal' if recheck['dtless_equal'] else 'DIFFER: ' + str(vs)}")
    if "crosscheck" in opts and used_known:
        _, xslices = final_slices(opts["crosscheck"])
        xreg = Registry(xslices)
        agree = differ = absent = 0
        diffs = []
        for h, v in used_known.items():
            st, xv = xreg.get(bytes.fromhex(h))
            if st == "absent" or xv is None:
                absent += 1
            elif str(xv) == v:
                agree += 1
            else:
                differ += 1
                diffs.append([h, v, str(xv)])
        result["crosscheck"] = {"run": opts["crosscheck"], "agree": agree, "differ": differ,
                                "absent_or_unvalued": absent, "diffs": diffs[:50]}
        log(f"crosscheck vs {opts['crosscheck']}: {agree} agree, {differ} differ, {absent} absent/unvalued")
    write = sol is not None and not rbad
    if sol is not None and rbad and ("inject-out" in opts or "emit-out" in opts):
        log("--inject-out / --emit-out NOT written: the recheck failed")
    if write and "inject-out" in opts:
        with open(opts["inject-out"], "w") as fh:
            for h in sorted(unknowns):
                if unknowns[h]["kind"] in DELIVERED:
                    fh.write(f"{h}\t{sol[h]}\n")
        log(f"inject file -> {opts['inject-out']}")
    if write and "emit-out" in opts:
        result["emit_completed"] = write_completed_emit(cert, opts["emit-out"], sol, unknowns, log)
    result["wall_s"] = round(time.time() - t0, 1)
    if "out" in opts:
        with open(opts["out"], "w") as fh:
            json.dump(result, fh, indent=1)
        log(f"-> {opts['out']}")
    ok = sol is not None and not (result.get("control") or {}).get("mismatch") and not rbad
    n_rc = sum(u['kind'] == 'recheck' for u in unknowns.values())
    print(f"TRIANGLE CLOSURE L={L}: {len(unknowns)} unknowns "
          f"({sum(u['kind'] == 'dtless' for u in unknowns.values())} DT-less, "
          f"{sum(u['kind'] == 'free' for u in unknowns.values())} free, "
          f"{sum(u['kind'] == 'control' for u in unknowns.values())} control"
          f"{f', {n_rc} recheck' if recheck is not None else ''}), "
          f"{len(rows)} equations, rank {rank} -> {'SOLVED' if ok else 'NOT SOLVED'}", flush=True)
    if recheck is not None and sol is None:
        print(f"RECHECK L={L}: 0/{n_rc} injected free value(s) re-derived, the system is not solved (rank {rank} "
              f"of {len(unknowns)}) -> NOT SOLVED", flush=True)
    elif recheck is not None:
        print(f"RECHECK L={L}: {n_rc - len(rbad)}/{n_rc} injected free value(s) re-derived exactly -> "
              f"{'MISMATCH' if rbad else 'PASS'}", flush=True)
    return 0 if ok else 1


def _dispatch(item):
    tag, task = item
    return _scan_L(task) if tag == "A" else _scan_Lm1(task)


def write_completed_emit(cert, out, sol, unknowns, log):
    """The run's emit with every unknown's row set to its solved value
    (status `triangle`): free / control rows replaced in place, DT-less rows
    inserted in digest order. The input emit is verified against the
    certificate first."""
    src = cert["emit"]
    sha = _sha256_file(src)
    if not sha.startswith(cert["emit_sha"]):
        raise Refusal(f"{src}: sha256 {sha[:16]} != the certificate's emit_sha {cert['emit_sha']}")
    new = sorted((h, str(sol[h])) for h, u in unknowns.items() if u["kind"] in DELIVERED)
    replaced = inserted = 0
    tmp = out + ".tmp"
    with open(src) as fi, open(tmp, "w") as fo:
        j = 0
        for ln in fi:
            h = ln[:32]
            while j < len(new) and new[j][0] < h:
                fo.write(f"{new[j][0]}\ttriangle\t{new[j][1]}\n")
                inserted += 1
                j += 1
            if j < len(new) and new[j][0] == h:
                fo.write(f"{h}\ttriangle\t{new[j][1]}\n")
                replaced += 1
                j += 1
            else:
                fo.write(ln)
        for h, v in new[j:]:
            fo.write(f"{h}\ttriangle\t{v}\n")
            inserted += 1
    os.replace(tmp, out)
    log(f"completed emit -> {out}: {replaced} rows replaced, {inserted} inserted (source sha {sha[:16]})")
    return {"path": out, "source": src, "source_sha256": sha, "replaced": replaced,
            "inserted": inserted, "sha256": _sha256_file(out)}


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Refusal as e:
        print(f"triangle_closure: REFUSED -- {e}", file=sys.stderr)
        sys.exit(2)
