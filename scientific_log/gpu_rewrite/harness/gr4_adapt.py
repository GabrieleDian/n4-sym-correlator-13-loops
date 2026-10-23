"""gpu_rewrite GR-4 (GR4_PREREG.md §4): the adapter between plrun's state export and production's triangle closure.

    python gr4_adapt.py run <export dir> <run dir> [--procs=N] [--slices=32] [--engine=nauty|pure] [--mutate-control]
                            [--certified=<gr7_cert.py json>] [--mutate-drop] [--mutate-registry] [--input=full|nonzero]
                            [--without-dataset]
    python gr4_adapt.py inject <closure json> <closure inject-out> <run dir> <out.bin> [--repeat=k] [--undiscovered]
                               [--conflict]
    python gr4_adapt.py control <D export dir> <final export dir> <out.bin> --k=64 [--perturb]

run: plrun's export (<outdir>/export/<kind>/: nz.bin, unknown.bin, export.json) -> the owner-resident layout that
  scripts/triangle_closure.py reads UNCHANGED: run.json, N slices (sharded.owner) each with nz.run / unknown.run
  ("drivers": digest + spec), registry.tab / registry.heap (owner_resident.REG; V for a nonzero graph, U for an
  unknown; zero graphs absent = read as zero by the closure) and manifest.json; then CORE_CERTIFIED.json + emit.tsv
  (a `final` export) or round0001/CLOSED.json (a stopped export). Every graph's identity there is production's digest
  cert_digest(graph_key(fg)[0]) under --engine (nauty; `pure` is the M-A2 mutant), computed from its record
  (residue.py's rec_to_fg / nonmap_fg); the digests must be pairwise distinct, and a non-map record's stored digest
  must equal its recomputation. The loop-(L-1) input is bound: the export's input fingerprint is recomputed from
  <g3dir>/prev.rec, prev.val, and the (digest, V) set of those graphs must equal the nonzero rows of the packed file
  run.json names (data/packed_loops_c1, kind full; else the NZ file). ident.bin (digest, h1, h2, kind per exported
  graph, digest order) lets `inject` map back. --mutate-control (M-A1) adds 1 to the registry value of the closure's
  first --as-unknown pick (the smallest blake2b(digest, 8)).
  GR-7 (GR7_PREREG.md §3; GR-4's review, findings 2 and 3): the converted counts must equal export.json's (into
  run.json); the written registry is read back, every V row's value parsed and compared with nz.bin's V, every U row an
  exported unknown, each digest once in its owner's slice, every role's bytes and sha256 = its manifest's; a `final`
  export needs --certified=<json of harness/gr7_cert.py>: PASS, the same output directory, emit.bin / records.bin /
  summary.json with the sha256 it read; CORE_CERTIFIED.json records the json's sha256. Mutants (refused):
  --mutate-drop drops the first converted nonzero graph, --mutate-registry adds 1 to the first written V value
  (which also makes --mutate-control, GR-4's M-A1, a refusal of the re-check before the closure can see it).
  --input=nonzero binds the loop-(L-1) input to data/packed_loops_nz (the L = 13 line's input, and LI's at L = 12) even
  where a full data/packed_loops_c1 file exists; the closure's rhs_rows index the packed file it reads (default: full
  when it exists, GR-4's choice). --without-dataset (GR7_PREREG.md Amendment 3, NF-2 only): the clean-run basis leaves
  out graphs_not_in_dataset, the L = 13 condition (no loop-L dataset).
inject: the closure's (digest, value) lines -> a PLINJ001 file for plrun --late-inject / --inject-values: a digest the
  run exported takes its record from the export, any other the closure's spec -> fg_to_rec (refused without a planar
  3-connected embedding); values exactly to V = 2^16 c. The plumbing extras of G4-b / G4-e: --repeat=k (the k nonzero
  graphs with the smallest (h1, h2) at their values), --undiscovered (the first prev.rec record, a loop-(L-1) graph,
  at 5), --conflict (the first repeat at V + 2^16).
control: G4-c's early-injection file: the k graphs undetermined in a D export with the smallest blake2b(16-byte hash,
  8), at their values in the same run's final export (0 if absent from its nz.bin); --perturb adds 1 to the first.
  --k=all: every undetermined graph (GR-7's G7-h).
"""
import hashlib
import json
import os
import struct
import sys
from fractions import Fraction
from multiprocessing import get_context

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
REC = 192
REG = struct.Struct("<16sBBHII")       # owner_resident.REG: digest, code, disc, round, heap_off, heap_len
CODE_U, CODE_V = 3, 4                  # triangle_closure.CODE: 3 "U" (unvalued), 4 "V" (valued)


class Refusal(Exception):
    pass


def opts_of(argv):
    args = [a for a in argv if not a.startswith("--")]
    opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in argv if a.startswith("--"))
    return args, opts


def setup(engine):
    """the engine is read at bootstrap_rules.symmetry's import: set it, import it, THEN residue.py (which pins nauty in
    the environment for its own imports; symmetry is already loaded by then)"""
    if engine == "nauty":
        os.environ["BOOTSTRAP_RULES_ENGINE"] = "nauty"
    elif engine == "pure":
        os.environ.pop("BOOTSTRAP_RULES_ENGINE", None)
    else:
        raise Refusal(f"--engine={engine}")
    sys.path[:0] = [f"{ROOT}/src", f"{ROOT}/scripts", f"{ROOT}/scientific_log/gpu_rewrite/harness",
                    f"{ROOT}/scientific_log/gpu_feasibility/probes"]
    import bootstrap_rules.symmetry as sy
    if sy.ENGINE != engine:
        raise Refusal(f"bootstrap_rules.symmetry.ENGINE = {sy.ENGINE!r}, wanted {engine!r}")
    import residue  # noqa: F401
    return sy.ENGINE


def b2(data, n=32):
    return hashlib.blake2b(data, digest_size=n).hexdigest()


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def read_export(d, with_zero=False):
    """-> (export.json, nz bytes, unknown bytes[, zero bytes]), each file checked against its recorded bytes and
    BLAKE2b-256 (GR-7: zero.bin, the registered graphs valued 0, absent from GR-4's exports = empty)"""
    ej = json.load(open(os.path.join(d, "export.json")))
    out = {"zero.bin": b""}
    for name in ("nz.bin", "unknown.bin") + (("zero.bin",) if "zero.bin" in ej["files"] else ()):
        raw = open(os.path.join(d, name), "rb").read()
        ent = ej["files"][name]
        if len(raw) != ent["bytes"] or b2(raw) != ent["blake2b256"] or len(raw) % ent["row"]:
            raise Refusal(f"{d}/{name}: {len(raw)} B / BLAKE2b differ from export.json")
        out[name] = raw
    if ej["files"]["nz.bin"]["row"] != 20 + REC or ej["files"]["unknown.bin"]["row"] != 16 + REC or \
            ej["files"].get("zero.bin", {"row": 16 + REC})["row"] != 16 + REC:
        raise Refusal(f"{d}: unexpected row sizes")
    if with_zero:
        return ej, out["nz.bin"], out["unknown.bin"], out["zero.bin"]
    return ej, out["nz.bin"], out["unknown.bin"]


def rows(raw, row):
    return [raw[o:o + row] for o in range(0, len(raw), row)]


# ------------------------------------------------------------------ workers (fork: setup() ran in the parent)

def _conv(task):
    """(rows bytes, row size, record offset) -> [(digest, spec, nonmap stored digest or None)]"""
    buf, row, off = task
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.symmetry import graph_key
    from residue import nonmap_fg, rec_to_fg
    import spec_codec
    out = []
    for o in range(0, len(buf), row):
        r = buf[o + off:o + off + REC]
        if r[0] == 0 and r[1] == 0xFE:
            fg, stored = nonmap_fg(r), bytes(r[2:18])
        else:
            fg, stored = rec_to_fg(r), None
        d = cert_digest(graph_key(fg)[0])
        out.append((d, spec_codec.pack(fg.n, sorted(fg.adj.items())), stored))
    return out


def convert(pool, raw, row, off, per=4000):
    tasks = [(raw[o:o + per * row], row, off) for o in range(0, len(raw), per * row)]
    res = []
    for part in pool.imap(_conv, tasks):
        res.extend(part)
    return res


# ------------------------------------------------------------------ run

def bind_input(pool, ej, L, engine, want="auto"):
    """the export's loop-(L-1) input against the packed file the closure will read -> run.json's input record"""
    from packed_input import NZ_DIR, PACKED_DIR, PackedLoop
    g3 = ej["g3dir"]
    prec = open(os.path.join(g3, "prev.rec"), "rb").read()
    pval = open(os.path.join(g3, "prev.val"), "rb").read()
    fp = hashlib.blake2b(prec + pval + struct.pack("<i", L), digest_size=16).hexdigest()
    if fp != ej["input_fingerprint"]:
        raise Refusal(f"{g3}: prev.rec / prev.val do not hash to the export's input fingerprint")
    n = len(prec) // REC
    if len(prec) != n * REC or len(pval) != 4 * n:
        raise Refusal(f"{g3}: prev.rec / prev.val sizes")
    vals = struct.unpack(f"<{n}i", pval)
    conv = convert(pool, prec, REC, 0)
    run_set = {}
    for (d, _, _), v in zip(conv, vals):
        if d in run_set:
            raise Refusal(f"two prev.rec graphs share the digest {d.hex()}")
        run_set[d] = v
    pk_path, kind = PACKED_DIR / f"loop_{L - 1}.pkl0", "full"
    if want == "nonzero" or not pk_path.is_file():
        pk_path, kind = NZ_DIR / f"loop_{L - 1}.pkl0", "nonzero"
    if want == "full" and kind != "full":
        raise Refusal(f"--input=full: no {PACKED_DIR}/loop_{L - 1}.pkl0")
    if engine != "nauty":
        return {"name": pk_path.name, "bytes": os.path.getsize(pk_path), "sha256": sha256_file(pk_path), "kind": kind,
                "binding": f"SKIPPED under --engine={engine} (the M-A2 mutant)"}
    pk = PackedLoop(str(pk_path))
    digs = bytes(pk._digs)
    pk_set = {}
    for i in range(pk.n):
        c = Fraction(pk.coeffs[i])
        if c != 0:
            pk_set[digs[16 * i:16 * i + 16]] = c
    if set(pk_set) != set(run_set):
        raise Refusal(f"the run's {len(run_set):,} loop-{L - 1} graphs are not the packed file's {len(pk_set):,} nonzero rows "
                      f"({len(set(run_set) - set(pk_set))} only in the run)")
    bad = [d.hex() for d, v in run_set.items() if Fraction(v, 65536) != pk_set[d]]
    if bad:
        raise Refusal(f"{len(bad)} loop-{L - 1} values differ from the packed file's, e.g. {bad[0]}")
    return {"name": pk_path.name, "bytes": os.path.getsize(pk_path), "sha256": sha256_file(pk_path), "kind": kind,
            "binding": f"{len(run_set):,} nonzero loop-{L - 1} graphs, (digest, value) = the packed file's nonzero rows"}


def write_role(sdir, role, entries, kind, roles):
    import sharded as sh
    with open(os.path.join(sdir, role), "wb") as fh:
        sha, nb, cnt = sh.write_run(fh, kind, entries) if kind else _write_raw(fh, entries)
    roles[role] = {"bytes": nb, "sha256": sha, "count": cnt}


def _write_raw(fh, blob_and_count):
    blob, cnt = blob_and_count
    fh.write(blob)
    return hashlib.sha256(blob).hexdigest(), len(blob), cnt


def recheck_registry(slices, N, nz, nzrows, un, zr=()):
    """GR-7 (GR-4's review, finding 3): read the written slices back -- every role's bytes and sha256 = its manifest's;
    every V row's value (parsed) = nz.bin's V for that digest; every U row an exported unknown; each digest once, in
    its owner's slice; nothing else"""
    import sharded as sh
    want_v = {d: struct.unpack_from("<i", r, 16)[0] for (d, _, _), r in zip(nz, nzrows)}
    for d, _, _ in zr:
        if d in want_v:
            raise Refusal(f"{d.hex()} is exported both nonzero and zero")
        want_v[d] = 0
    want_u = {d for d, _, _ in un}
    seen, parsed = set(), {}
    for o, sl in enumerate(slices):
        sdir = sl["dir"]
        man = json.loads(open(os.path.join(sdir, "manifest.json"), "rb").read())
        for role, ent in man["projection"]["roles"].items():
            raw = open(os.path.join(sdir, role), "rb").read()
            if len(raw) != ent["bytes"] or hashlib.sha256(raw).hexdigest() != ent["sha256"]:
                raise Refusal(f"{sdir}/{role}: its bytes or sha256 are not its manifest's")
        tab = open(os.path.join(sdir, "registry.tab"), "rb").read()
        heap = open(os.path.join(sdir, "registry.heap"), "rb").read()
        if len(tab) % REG.size:
            raise Refusal(f"{sdir}/registry.tab: {len(tab)} bytes")
        for off in range(0, len(tab), REG.size):
            d, code, _, _, ho, hl = REG.unpack_from(tab, off)
            if d in seen:
                raise Refusal(f"the registry holds {d.hex()} twice")
            seen.add(d)
            if sh.owner(d, N) != o:
                raise Refusal(f"{d.hex()} is in slice {o}, its owner is {sh.owner(d, N)}")
            if code == CODE_V:
                s = heap[ho:ho + hl]
                if s not in parsed:
                    parsed[s] = Fraction(s.decode())
                if d not in want_v or parsed[s] * 65536 != want_v[d]:
                    raise Refusal(f"the registry values {d.hex()} at {s.decode()}, nz.bin at "
                                  f"{Fraction(want_v[d], 65536) if d in want_v else 'nothing'}")
            elif code == CODE_U:
                if d not in want_u:
                    raise Refusal(f"the registry holds {d.hex()} unvalued, not an exported unknown")
            else:
                raise Refusal(f"the registry holds {d.hex()} with code {code}")
    if len(seen) != len(want_v) + len(want_u):
        raise Refusal(f"the registry holds {len(seen):,} graphs, the export {len(want_v) + len(want_u):,}")


def cmd_run(argv):
    args, opts = opts_of(argv)
    if len(args) != 2:
        raise SystemExit(__doc__)
    exp_dir, run_dir = (os.path.abspath(a) for a in args)
    engine = setup(opts.get("engine", "nauty"))
    import sharded as sh
    ej, nzraw, unraw, zraw = read_export(exp_dir, with_zero=True)
    L, kind = ej["L"], ej["kind"]
    procs = int(opts.get("procs", os.cpu_count() or 1))
    N = int(opts.get("slices", 32))
    if os.path.exists(run_dir):
        raise Refusal(f"{run_dir} exists")
    log = lambda s: print(f"gr4_adapt run: {s}", flush=True)  # noqa: E731
    final = kind == "final"
    if final:   # the run's own success conditions, and its exact certification (GR-7: bound, not assumed)
        rdir = os.path.dirname(os.path.dirname(exp_dir))
        sm = json.load(open(os.path.join(rdir, "summary.json")))
        basis = {"errors": sum(sm["errors"]), "hash_collisions": sm["hash_collisions"], "audit_failed": sm["audit_failed"],
                 "n_unknown": ej["n_unknown"], "graphs_not_in_dataset": sm["graphs_not_in_dataset"]}
        if "without-dataset" in opts:
            log(f"--without-dataset: graphs_not_in_dataset = {basis.pop('graphs_not_in_dataset')} left out of the basis "
                f"(the L = 13 condition; a control only)")
        if any(basis.values()):
            raise Refusal(f"the run is not clean: {basis}")
        if "certified" not in opts:
            raise Refusal("a final export needs --certified=<the json of harness/gr7_cert.py on its output directory>")
        cpath = os.path.abspath(opts["certified"])
        craw = open(cpath, "rb").read()
        cj = json.loads(craw)
        if cj.get("verdict") != "PASS":
            raise Refusal(f"{cpath}: the certification says {cj.get('verdict')!r}")
        if os.path.realpath(cj.get("out", "")) != os.path.realpath(rdir):
            raise Refusal(f"{cpath} certifies {cj.get('out')}, not {rdir}")
        for f in ("emit.bin", "records.bin", "summary.json"):
            if sha256_file(os.path.join(rdir, f)) != cj["sha256"][f]:
                raise Refusal(f"{rdir}/{f} is not the file {cpath} certified")
        if cj["records"] != sm["records"]:
            raise Refusal(f"{cpath} certified {cj['records']} records, the run has {sm['records']}")
        certification = {"json": cpath, "sha256": hashlib.sha256(craw).hexdigest(), "verdict": cj["verdict"],
                         "records": cj["records"], "unbalanced": cj["unbalanced"], "unvalued_terms": cj["unvalued_terms"],
                         "files_sha256": cj["sha256"]}
    with get_context("fork").Pool(procs) as pool:
        inp = bind_input(pool, ej, L, engine, opts.get("input", "auto"))
        log(f"L = {L}, export {kind}: input {inp['name']} ({inp['kind']}): {inp['binding']}")
        nz = convert(pool, nzraw, 20 + REC, 20)
        un = convert(pool, unraw, 16 + REC, 16)
        zr = convert(pool, zraw, 16 + REC, 16)
    nzrows, unrows, zrows = rows(nzraw, 20 + REC), rows(unraw, 16 + REC), rows(zraw, 16 + REC)
    if "mutate-drop" in opts:   # GR-7 mutant: a conversion that loses one graph
        nz = nz[1:]
        log("MUTANT --mutate-drop: the first converted nonzero graph dropped")
    counts = {"nonzero": len(nz), "unknown": len(un), "zero": len(zr)}
    if (len(nz), len(un), len(zr)) != (ej["n_nonzero"], ej["n_unknown"], ej.get("n_zero", 0)) or len(nzrows) != len(nz) \
            or len(unrows) != len(un) or len(zrows) != len(zr):
        raise Refusal(f"converted {len(nz):,} nonzero + {len(un):,} unknown + {len(zr):,} zero graphs; the export has "
                      f"{ej['n_nonzero']:,} + {ej['n_unknown']:,} + {ej.get('n_zero', 0):,} ({len(nzrows):,} + "
                      f"{len(unrows):,} + {len(zrows):,} rows)")
    if "n_zero" in ej and len(nz) + len(un) + len(zr) != ej["n_registered"]:
        raise Refusal(f"{len(nz):,} + {len(un):,} + {len(zr):,} graphs exported, the run registered {ej['n_registered']:,}")
    graphs = []   # (digest, spec, kind 0 nz / 1 unknown, value str or None, h1h2 16 bytes)
    nonmap = 0
    for (d, spec, stored), r in zip(nz, nzrows):
        if stored is not None:
            nonmap += 1
            if stored != d:
                raise Refusal(f"a non-map record's stored digest {stored.hex()} != its recomputation {d.hex()}")
        V = struct.unpack_from("<i", r, 16)[0]
        graphs.append((d, spec, 0, str(Fraction(V, 65536)), r[:16]))
    for (d, spec, stored), r in zip(un, unrows):
        if stored is not None:
            nonmap += 1
            if stored != d:
                raise Refusal(f"a non-map record's stored digest {stored.hex()} != its recomputation {d.hex()}")
        graphs.append((d, spec, 1, None, r[:16]))
    for (d, spec, stored), r in zip(zr, zrows):    # GR-7: registered, valued 0 (production's registry: V "0")
        if stored is not None:
            nonmap += 1
            if stored != d:
                raise Refusal(f"a non-map record's stored digest {stored.hex()} != its recomputation {d.hex()}")
        graphs.append((d, spec, 2, "0", r[:16]))
    graphs.sort(key=lambda x: x[0])
    for a, b in zip(graphs, graphs[1:]):
        if a[0] == b[0]:
            raise Refusal(f"two exported graphs ({a[4].hex()}, {b[4].hex()}) share the digest {a[0].hex()}")
    log(f"{len(nz):,} nonzero + {len(un):,} unknown + {len(zr):,} registered zero graphs, {nonmap} non-map; production "
        f"digests pairwise distinct")
    if "mutate-control" in opts:   # M-A1: the closure's first --as-unknown pick, its registry value + 1
        pick = min((hashlib.blake2b(g[0], digest_size=8).digest(), i) for i, g in enumerate(graphs) if g[2] == 0)[1]
        g = graphs[pick]
        graphs[pick] = (g[0], g[1], g[2], str(Fraction(g[3]) + 1), g[4])
        log(f"M-A1 MUTANT: the registry value of {g[0].hex()} {g[3]} -> {graphs[pick][3]}")
    os.makedirs(run_dir)
    json.dump({"loop": L, "engine": engine, "input": inp,
               "adapter": {"programme": "gpu_rewrite GR-4 (GR4_PREREG.md §4), GR-7 (GR7_PREREG.md §3)", "export": exp_dir,
                           "export_kind": kind, "export_json": ej, "counts": counts}},
              open(os.path.join(run_dir, "run.json"), "w"), indent=1)
    slices = []
    by_owner = [[] for _ in range(N)]
    for g in graphs:                       # (digest order kept within each owner)
        by_owner[sh.owner(g[0], N)].append(g)
    for o in range(N):
        mine = by_owner[o]
        sdir = os.path.join(run_dir, "final", f"owner{o:02d}")
        os.makedirs(sdir)
        roles = {}
        write_role(sdir, "nz.run", [(g[0], g[1]) for g in mine if g[2] == 0], "drivers", roles)
        write_role(sdir, "unknown.run", [(g[0], g[1]) for g in mine if g[2] == 1], "drivers", roles)
        tab, heap = bytearray(), bytearray()
        mutate = "mutate-registry" in opts and o == 0     # GR-7 mutant: the slice's first V value + 1, written
        for g in mine:
            if g[2] in (0, 2):
                v = g[3].encode()
                if mutate:
                    v = str(Fraction(g[3]) + 1).encode()
                    log(f"MUTANT --mutate-registry: {g[0].hex()} {g[3]} -> {v.decode()}")
                    mutate = False
                tab += REG.pack(g[0], CODE_V, 0, 0, len(heap), len(v))
                heap += v
            else:
                tab += REG.pack(g[0], CODE_U, 0, 0, 0, 0)
        write_role(sdir, "registry.tab", (bytes(tab), len(mine)), None, roles)
        write_role(sdir, "registry.heap", (bytes(heap), len(mine)), None, roles)
        raw = json.dumps({"projection": {"roles": roles}, "adapter": "gpu_rewrite GR-4", "owner": o, "N": N},
                         indent=1).encode()
        open(os.path.join(sdir, "manifest.json"), "wb").write(raw)
        slices.append({"dir": sdir, "manifest_sha": hashlib.sha256(raw).hexdigest()})
    recheck_registry(slices, N, nz, nzrows, un, zr)
    log(f"registry re-read: {len(nz):,} V rows = nz.bin's values, {len(zr):,} V rows at 0 = zero.bin's, {len(un):,} U rows, "
        f"each digest once in its owner's slice")
    with open(os.path.join(run_dir, "ident.bin"), "wb") as fh:
        for g in graphs:
            fh.write(g[0] + g[4] + bytes([g[2]]))
    if final:
        emit = os.path.join(run_dir, "emit.tsv")
        with open(emit, "w") as fh:
            for g in graphs:
                if g[2] == 0:
                    fh.write(f"{g[0].hex()}\tnonzero\t{g[3]}\n")
        json.dump({"kind": "CORE_CERTIFIED", "reasons": [], "final_slices": slices, "emit": emit,
                   "emit_sha": sha256_file(emit),
                   "adapter": {"programme": "gpu_rewrite GR-4, GR-7", "basis": basis, "certification": certification,
                               "meaning": "plrun exited clean with no unknown (its summary), and gr7_cert.py certified "
                                          "every record of the same output directory exactly (the json's sha256 above; "
                                          "GR7_PREREG.md §3)"}},
                  open(os.path.join(run_dir, "CORE_CERTIFIED.json"), "w"), indent=1)
    else:
        os.makedirs(os.path.join(run_dir, "round0001"))
        json.dump({"attempts": {"K": slices}, "adapter": f"gpu_rewrite GR-4: plrun stopped after {kind}"},
                  open(os.path.join(run_dir, "round0001", "CLOSED.json"), "w"), indent=1)
    log(f"-> {run_dir}: N = {N} slices, {'CORE_CERTIFIED + emit.tsv' if final else 'stopped (round0001/CLOSED.json)'}")
    print(json.dumps({"adapter": "run", "L": L, "kind": kind, "nonzero": len(nz), "unknown": len(un), "zero": len(zr), "nonmap": nonmap,
                      "certification": certification["sha256"] if final else None,
                      "input": inp, "slices": N, "engine": engine}))
    return 0


# ------------------------------------------------------------------ inject / control

def write_inj(path, entries):
    with open(path, "wb") as fh:
        fh.write(b"PLINJ001" + struct.pack("<q", len(entries)))
        for rec, V in entries:
            if len(rec) != REC:
                raise Refusal("a record is not 192 bytes")
            fh.write(bytes(rec) + struct.pack("<i", V))


def to_V(c):
    x = Fraction(c) * 65536
    if x.denominator != 1 or not -2147483647 <= x.numerator <= 2147483647:
        raise Refusal(f"value {c} is not V = 2^16 c in int32")
    return x.numerator


def export_lookup(raw, row, key):
    """binary search of a 16-byte (h1, h2) in an export file sorted by (h1, h2) -> row bytes or None"""
    k = struct.unpack("<QQ", key)
    lo, hi = 0, len(raw) // row
    while lo < hi:
        mid = (lo + hi) // 2
        x = struct.unpack_from("<QQ", raw, mid * row)
        if x < k:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(raw) // row and raw[lo * row:lo * row + 16] == key:
        return raw[lo * row:(lo + 1) * row]
    return None


def cmd_inject(argv):
    args, opts = opts_of(argv)
    if len(args) != 4:
        raise SystemExit(__doc__)
    cj_path, inj_path, run_dir, out = args
    setup("nauty")
    from bootstrap_rules.graph import FGraph
    from residue import fg_to_rec
    import spec_codec
    cj = json.load(open(cj_path))
    rj = json.load(open(os.path.join(run_dir, "run.json")))
    exp_dir = rj["adapter"]["export"]
    ej, nzraw, unraw, zraw = read_export(exp_dir, with_zero=True)
    ident = open(os.path.join(run_dir, "ident.bin"), "rb").read()
    idmap = {ident[o:o + 16]: (ident[o + 16:o + 32], ident[o + 32]) for o in range(0, len(ident), 33)}
    entries, report = [], []
    for ln in open(inj_path):
        h, v = ln.rstrip("\n").split("\t")
        d = bytes.fromhex(h)
        if d in idmap:
            key, kd = idmap[d]
            r = export_lookup(nzraw if kd == 0 else unraw if kd == 1 else zraw, 20 + REC if kd == 0 else 16 + REC, key)
            rec = r[-REC:]
            src = "export"
        else:
            u = cj["unknowns"].get(h)
            if not u or not u.get("spec"):
                raise Refusal(f"{h}: not exported by the run and without a spec in {cj_path}")
            rec = fg_to_rec(FGraph(*spec_codec.unpack(bytes.fromhex(u["spec"]))))
            if not any(rec):
                raise Refusal(f"{h}: no planar 3-connected embedding (kappa < 3 => c = 0 is assumed)")
            src = f"spec ({u['kind']})"
        entries.append((rec, to_V(v)))
        report.append({"digest": h, "value": v, "record_from": src})
    k = int(opts.get("repeat", 0))
    for i in range(k):
        r = nzraw[i * (20 + REC):(i + 1) * (20 + REC)]
        V = struct.unpack_from("<i", r, 16)[0]
        if "conflict" in opts and i == 0:
            V += 65536
        entries.append((r[20:], V))
        report.append({"repeat": r[:16].hex(), "V": V, "conflict": "conflict" in opts and i == 0})
    if "conflict" in opts and not k:
        raise Refusal("--conflict needs --repeat")
    if "undiscovered" in opts:
        prec = open(os.path.join(ej["g3dir"], "prev.rec"), "rb").read(REC)
        entries.append((prec, 5 * 65536))
        report.append({"undiscovered": "the first prev.rec record (a loop-(L-1) graph)", "value": "5"})
    write_inj(out, entries)
    print(json.dumps({"adapter": "inject", "entries": len(entries), "out": out,
                      "blake2b256": b2(open(out, "rb").read()), "report": report}))
    return 0


def cmd_control(argv):
    args, opts = opts_of(argv)
    if len(args) != 3 or "k" not in opts:
        raise SystemExit(__doc__)
    dexp, fexp, out = args
    ed, _, unraw = read_export(dexp)
    ef, nzraw, funraw = read_export(fexp)
    if ed["kind"] != "D" or ef["kind"] != "final" or ef["n_unknown"] or funraw:
        raise Refusal("control needs a D export and a final export with no unknown")
    if ed["input_fingerprint"] != ef["input_fingerprint"] or ed["L"] != ef["L"]:
        raise Refusal("the two exports are not of the same run's input")
    row = 16 + REC
    un = rows(unraw, row)
    k = len(un) if opts["k"] == "all" else int(opts["k"])
    picks = sorted(un, key=lambda r: hashlib.blake2b(r[:16], digest_size=8).digest())[:k]
    entries, report = [], []
    for i, r in enumerate(picks):
        f = export_lookup(nzraw, 20 + REC, r[:16])
        V = struct.unpack_from("<i", f, 16)[0] if f is not None else 0
        if "perturb" in opts and i == 0:
            V += 65536
        entries.append((r[16:], V))
        report.append([r[:16].hex(), V])
    write_inj(out, entries)
    print(json.dumps({"adapter": "control", "undetermined_at_D": len(un), "k": len(entries), "out": out,
                      "nonzero_picks": sum(1 for _, V in report if V), "perturb": "perturb" in opts,
                      "blake2b256": b2(open(out, "rb").read()), "picks": report}))
    return 0


if __name__ == "__main__":
    try:
        cmd = sys.argv[1] if len(sys.argv) > 1 else ""
        fn = {"run": cmd_run, "inject": cmd_inject, "control": cmd_control}.get(cmd)
        if fn is None:
            raise SystemExit(__doc__)
        sys.exit(fn(sys.argv[2:]))
    except Refusal as e:
        print(f"gr4_adapt: REFUSED -- {e}", file=sys.stderr)
        sys.exit(2)
