"""gpu_rewrite GR-8b (GR8B_PREREG.md §3, §5): the adapter between plrun's state export (PLEXP02) and production's
triangle closure, streamed for L = 13. Production's scripts/triangle_closure.py stays unchanged and reads the same
owner-resident layout as GR-4 / GR-7 (harness/gr4_adapt.py, whose slice bytes this adapter reproduces).

    python gr8b_adapt.py run <export dir> <run dir> [--procs=N] [--slices=32] [--engine=nauty|pure]
                             [--certified=<gr8b_cert.py json>] [--input=auto|full|nonzero] [--mutate-drop]
                             [--mutate-registry]
    python gr8b_adapt.py inject <closure json> <closure inject-out> <run dir> <out.bin>
    python gr8b_adapt.py swap <certified run dir> <stopped closure json> <out run dir> <out json> [--plrun=<outdir>]

run: binding first. The export's files against export.json (bytes, BLAKE2b-256, row sizes); recs.seg's exported prefix
  against its BLAKE2b-128 (export.json = the checkpoint header's digest). A `final` export needs --certified (PASS, the
  same plrun directory, the sha256 of emit.bin / records.bin / summary.json / records.idx) and then: summary.json's
  BLAKE2b-256 of export/final/export.json; export.json's counts = summary.json's (nonzero, registered, discovered,
  barriers); export.json's counts = the certified emit.bin's own (discovered, registered, nonzero, unknown, zero); its
  and summary.json's digests of emit.bin / records.bin / records.idx = the files'; the run's
  success conditions (errors, collisions, audit, unknowns, graphs_not_in_dataset); and, for a run without a dataset
  (cur.none), the emit cross-check: emit.bin's nonzero rows in index order are nz.bin's rows in reverse hash order,
  value by value. The loop-(L-1) input is bound as in GR-4 (gr4_adapt.bind_input).
  Phase 1, in parallel by row range (the export is in record-slot order, so recs.seg is read sequentially): each row's
  record -> production's digest cert_digest(graph_key(fg)) and compact spec (as gr4_adapt), a non-map record's stored
  digest = its recomputation; fixed-size rows to one temporary file per task, grouped by owner (sharded.owner, a range
  partition by the digest's leading bytes: the owners in order are the digests in order). Each task sums
  blake2b(h1 h2 | V) mod 2^128 over its export rows (V rows: nz.bin's V, zero.bin's 0; U rows apart).
  Phase 2, per owner in parallel: sort by digest, refuse a repeated digest, write nz.run, unknown.run, registry.tab /
  registry.heap and manifest.json byte for byte as gr4_adapt writes them, read them back (every role's bytes and sha256 =
  its manifest's; every V value parsed = the row's; every U row an unknown; each digest once, in its owner), and sum
  blake2b(h1 h2 | V) over the parsed V rows (U rows apart). The sums must equal phase 1's.
  Then ident.bin (digest, h1 h2, kind, slot u32; digest order), emit.tsv + CORE_CERTIFIED.json (final) or
  round0001/CLOSED.json (stopped), run.json. Mutants (refused): --mutate-drop (the first nonzero row not converted),
  --mutate-registry (the first written V value + 1).
inject: the closure's (digest, value) lines -> a PLINJ001 file: a digest the run exported takes its record from
  recs.seg through ident.bin (binary search; recs.seg's prefix re-hashed), any other the closure's spec (GR-4).
swap: NF-2's emulation (GR8B_PREREG.md §5): the certified run's directory with the pair's values swapped in the owners
  that hold them (nz.run and the registry rewritten; the other slices referenced in place), and the stopped closure's
  json with the two values swapped and run / free_from set to the new directory. The pair: the two free unknowns with
  the smallest digests among those whose values differ; if none differ, the first free unknown at value + 1.
  --plrun: report whether Phase P after the late injection closed at zero work (the emulation is then exact).
"""
import glob
import hashlib
import json
import mmap
import os
import shutil
import struct
import sys
import time
from fractions import Fraction
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gr4_adapt as g4  # noqa: E402
from gr4_adapt import REC, REG, CODE_U, CODE_V, Refusal  # noqa: E402

ROWS = {"nz.bin": 24, "unknown.bin": 20, "zero.bin": 20}
KIND = {"nz.bin": 0, "unknown.bin": 1, "zero.bin": 2}
SPECMAX = 63
TROW = struct.Struct(f"<16sBi16sIB{SPECMAX}s")      # digest, kind, V, h1 h2, slot, spec length, spec
TDT = np.dtype([("d", "S16"), ("kind", "u1"), ("V", "<i4"), ("hh", "S16"), ("slot", "<u4"), ("sl", "u1"),
                ("spec", f"S{SPECMAX}")])
assert TDT.itemsize == TROW.size
MOD = 1 << 128
G = {}       # fork-shared


def log(s):
    print(f"gr8b_adapt [{time.strftime('%H:%M:%S')}]: {s}", flush=True)


def opts_of(argv):
    return g4.opts_of(argv)


def b2_file(path, n=32, upto=None, chunk=1 << 24):
    h = hashlib.blake2b(digest_size=n)
    left = os.path.getsize(path) if upto is None else upto
    with open(path, "rb") as fh:
        while left > 0:
            b = fh.read(min(chunk, left))
            if not b:
                raise Refusal(f"{path} is shorter than {upto} bytes")
            h.update(b)
            left -= len(b)
    return h.hexdigest()


def vsum(hh, V):
    return int.from_bytes(hashlib.blake2b(hh + struct.pack("<i", V), digest_size=16).digest(), "little")


def usum(hh):
    return int.from_bytes(hashlib.blake2b(hh + b"U", digest_size=16).digest(), "little")


# ------------------------------------------------------------------ binding

def read_export(d):
    """export.json (PLEXP02), each file against its bytes / BLAKE2b-256 / row, recs.seg's prefix against its digest"""
    raw = open(os.path.join(d, "export.json"), "rb").read()
    ej = json.loads(raw)
    if ej.get("format") != "PLEXP02" or ej.get("order") != "slot":
        raise Refusal(f"{d}: export format {ej.get('format')!r} / order {ej.get('order')!r}, not PLEXP02 / slot")
    for name, row in ROWS.items():
        ent = ej["files"][name]
        p = os.path.join(d, name)
        if ent["row"] != row or os.path.getsize(p) != ent["bytes"] or ent["bytes"] % row:
            raise Refusal(f"{p}: {os.path.getsize(p)} B, row {ent['row']}; export.json: {ent['bytes']} B, row {row}")
        if b2_file(p) != ent["blake2b256"]:
            raise Refusal(f"{p}: its BLAKE2b-256 is not export.json's")
    if (ej["files"]["nz.bin"]["bytes"] // 24, ej["files"]["unknown.bin"]["bytes"] // 20,
            ej["files"]["zero.bin"]["bytes"] // 20) != (ej["n_nonzero"], ej["n_unknown"], ej["n_zero"]):
        raise Refusal(f"{d}: the files' rows are not export.json's counts")
    if ej["n_nonzero"] + ej["n_unknown"] + ej["n_zero"] != ej["n_registered"]:
        raise Refusal(f"{d}: {ej['n_nonzero']} + {ej['n_unknown']} + {ej['n_zero']} exported, {ej['n_registered']} registered")
    rs = ej["recs_seg"]
    if rs["bytes"] != rs["rows"] * REC or os.path.getsize(rs["path"]) < rs["bytes"]:
        raise Refusal(f"{rs['path']}: {os.path.getsize(rs['path'])} B, the export needs {rs['bytes']}")
    if b2_file(rs["path"], 16, rs["bytes"]) != rs["blake2b128"]:
        raise Refusal(f"{rs['path']}: its first {rs['bytes']} bytes are not the exported prefix (BLAKE2b-128)")
    gsg = ej.get("graphs_seg")                  # GR-8d: graphs.seg binds each (h1, h2) to its slot
    if not gsg:
        raise Refusal(f"{d}: export.json does not bind graphs.seg (an export older than GR-8d)")
    if gsg["row"] != 24 or gsg["bytes"] != gsg["rows"] * 24 or os.path.getsize(gsg["path"]) < gsg["bytes"]:
        raise Refusal(f"{gsg['path']}: {os.path.getsize(gsg['path'])} B, the export needs {gsg['bytes']} in 24-byte rows")
    if b2_file(gsg["path"], 16, gsg["bytes"]) != gsg["blake2b128"]:
        raise Refusal(f"{gsg['path']}: its first {gsg['bytes']} bytes are not the exported prefix (BLAKE2b-128)")
    check_slots(d, ej)
    return ej, raw


def check_slots(d, ej):
    """GR-8d (the GR-8b review's finding 1): every export row's (h1, h2, slot) is a row of graphs.seg (h1, h2, status,
    dropped, born, ridx; ridx = the record's slot), so a row cannot name another graph's record"""
    gsg = ej["graphs_seg"]
    gdt = np.dtype([("h1", "<u8"), ("h2", "<u8"), ("stat", "u1"), ("dropped", "u1"), ("born", "<i2"), ("ridx", "<u4")])
    g = np.memmap(gsg["path"], dtype=gdt, mode="r", shape=(gsg["rows"],))
    nrec = ej["recs_seg"]["rows"]
    k1 = np.zeros(nrec, dtype="<u8"); k2 = np.zeros(nrec, dtype="<u8"); seen = np.zeros(nrec, dtype=np.uint8)
    B = 1 << 24
    for i in range(0, len(g), B):
        blk = g[i:i + B]
        m = blk["ridx"] != 0xFFFFFFFF
        r = blk["ridx"][m].astype(np.int64)
        if len(r) and (r.max() >= nrec or seen[r].any()):
            raise Refusal(f"{gsg['path']}: a slot past {nrec} or named twice")
        seen[r] = 1; k1[r] = blk["h1"][m]; k2[r] = blk["h2"][m]
    for name, row in ROWS.items():
        dt = [("h1", "<u8"), ("h2", "<u8")] + ([("V", "<i4")] if row == 24 else []) + [("slot", "<u4")]
        n = ej["files"][name]["bytes"] // row
        if not n:
            continue
        a = np.memmap(os.path.join(d, name), dtype=dt, mode="r", shape=(n,))
        for i in range(0, n, B):
            blk = a[i:i + B]
            s = blk["slot"].astype(np.int64)
            if s.max() >= nrec or not seen[s].all() or not (k1[s] == blk["h1"]).all() or not (k2[s] == blk["h2"]).all():
                bad = np.nonzero((k1[s] != blk["h1"]) | (k2[s] != blk["h2"]))[0]
                raise Refusal(f"{d}/{name}: row {i + (int(bad[0]) if len(bad) else 0)}'s (h1, h2, slot) is not a row of graphs.seg")


def bind_final(exp_dir, ej, ej_raw, opts):
    """a final export: the certification, summary.json's digest of export.json, the counts, the outputs' digests, the
    run's success conditions, the emit cross-check without a dataset -> the certification record"""
    rdir = os.path.dirname(os.path.dirname(exp_dir))
    sm_raw = open(os.path.join(rdir, "summary.json"), "rb").read()
    sm = json.loads(sm_raw)
    if "certified" not in opts:
        raise Refusal("a final export needs --certified=<the json of harness/gr8b_cert.py on its output directory>")
    cpath = os.path.abspath(opts["certified"])
    craw = open(cpath, "rb").read()
    cj = json.loads(craw)
    if cj.get("verdict") != "PASS":
        raise Refusal(f"{cpath}: the certification says {cj.get('verdict')!r}")
    if os.path.realpath(cj.get("out", "")) != os.path.realpath(rdir):
        raise Refusal(f"{cpath} certifies {cj.get('out')}, not {rdir}")
    for f, sha in cj["sha256"].items():
        if g4.sha256_file(os.path.join(rdir, f)) != sha:
            raise Refusal(f"{rdir}/{f} is not the file {cpath} certified")
    if "records.idx" not in cj["sha256"] and os.path.exists(os.path.join(rdir, "records.idx")):
        raise Refusal(f"{cpath} did not certify through {rdir}/records.idx")
    if cj["records"] != sm["records"]:
        raise Refusal(f"{cpath} certified {cj['records']} records, the run has {sm['records']}")
    for k in ("graphs_seg", "recs_seg"):            # GR-8d: the segments as the certification hashed them
        cs = (cj.get("segments") or {}).get(k)
        if not cs or cs["bytes"] != ej[k]["bytes"] or cs["blake2b128"] != ej[k]["blake2b128"]:
            raise Refusal(f"{cpath} did not certify {k}'s exported prefix")
    if ej.get("sweep_sample", 0) and "allow-test-hook" not in opts:
        raise Refusal(f"the run used the test hook --sweep-sample={ej['sweep_sample']} (--allow-test-hook to adapt it)")
    ef = sm.get("export_final") or {}
    if hashlib.blake2b(ej_raw, digest_size=32).hexdigest() != ef.get("export.json_blake2b256"):
        raise Refusal(f"{exp_dir}/export.json is not the export summary.json names")
    for k_e, k_s in (("n_nonzero", "nonzero"), ("n_registered", "registered"), ("n_discovered", "discovered"),
                     ("barriers", "barriers")):
        if ej[k_e] != sm[k_s]:
            raise Refusal(f"export.json {k_e} = {ej[k_e]}, summary.json {k_s} = {sm[k_s]}")
    for f in ("emit.bin", "records.bin", "records.idx"):
        want = ej["outputs"][f]
        if sm["outputs"][f] != want:
            raise Refusal(f"export.json and summary.json differ on {f}")
        p = os.path.join(rdir, f)
        if os.path.getsize(p) != want["bytes"] or b2_file(p) != want["blake2b256"]:
            raise Refusal(f"{p}: its bytes / BLAKE2b-256 are not the export's")
    ec = emit_counts(rdir)
    want = {"discovered": ej["n_discovered"], "registered": ej["n_registered"], "nonzero": ej["n_nonzero"],
            "unknown": ej["n_unknown"], "zero": ej["n_zero"]}
    if ec != want:
        raise Refusal(f"the certified emit.bin counts {ec}, export.json {want}")
    basis = {"errors": sum(sm["errors"]), "hash_collisions": sm["hash_collisions"], "audit_failed": sm["audit_failed"],
             "n_unknown": ej["n_unknown"], "graphs_not_in_dataset": sm["graphs_not_in_dataset"]}
    if any(basis.values()):
        raise Refusal(f"the run is not clean: {basis}")
    basis["sweep_sample"] = ej.get("sweep_sample", 0)   # (a test hook: 0 in production)
    cross = None
    if ej["dataset"] == "none":
        cross = emit_cross_check(rdir, exp_dir, ej)
        log(f"emit cross-check (no dataset): {cross}")
    return {"json": cpath, "sha256": hashlib.sha256(craw).hexdigest(), "verdict": cj["verdict"],
            "records": cj["records"], "unbalanced": cj["unbalanced"], "unvalued_terms": cj["unvalued_terms"],
            "files_sha256": cj["sha256"], "summary_sha256": hashlib.sha256(sm_raw).hexdigest(),
            "dataset": ej["dataset"], "emit_cross_check": cross}, basis


def emit_counts(rdir):
    """the certified emit.bin's own counts, classified as plrun's export classifies a graph: registered = not dropped;
    nonzero = known and V != 0; unknown = status 0 and not known; zero = known and V = 0"""
    from gr8b_cert import EMIT
    em = np.memmap(os.path.join(rdir, "emit.bin"), dtype=EMIT, mode="r")
    c = {"discovered": int(len(em)), "registered": 0, "nonzero": 0, "unknown": 0, "zero": 0}
    for i in range(0, len(em), 1 << 24):
        b = em[i:i + (1 << 24)]
        reg = b["dropped"] == 0
        kn = b["known"] == 1
        c["registered"] += int(reg.sum())
        c["nonzero"] += int((reg & kn & (b["val"] != 0)).sum())
        c["unknown"] += int((reg & ~kn & (b["stat"] == 0)).sum())
        c["zero"] += int((reg & kn & (b["val"] == 0)).sum())
    return c


def emit_cross_check(rdir, exp_dir, ej):
    """without a dataset every graph sits at -1 - (its hash rank): emit.bin's nonzero rows in index order are nz.bin's
    rows in reverse hash order. Two writers of plrun (outputs, export_state) compared value by value."""
    from gr8b_cert import EMIT
    em = np.memmap(os.path.join(rdir, "emit.bin"), dtype=EMIT, mode="r")
    parts, B = [], 1 << 24
    for i in range(0, len(em), B):
        blk = em[i:i + B]
        if i == 0 and len(blk) and blk["idx"][0] != -len(em):
            raise Refusal(f"emit.bin's first index is {blk['idx'][0]}, not -{len(em)} (a run without a dataset)")
        parts.append(blk["val"][(blk["known"] == 1) & (blk["val"] != 0)].copy())
    ev = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int32)
    nz = np.memmap(os.path.join(exp_dir, "nz.bin"), dtype=[("h1", "<u8"), ("h2", "<u8"), ("V", "<i4"), ("slot", "<u4")],
                   mode="r")
    order = np.lexsort((nz["h2"], nz["h1"]))
    nv = nz["V"][order][::-1]
    if len(ev) != len(nv) or len(nv) != ej["n_nonzero"]:
        raise Refusal(f"emit.bin holds {len(ev)} nonzero graphs, nz.bin {len(nv)}, export.json {ej['n_nonzero']}")
    if not np.array_equal(ev, nv):
        k = int(np.nonzero(ev != nv)[0][0])
        raise Refusal(f"emit.bin and nz.bin differ at the {k}-th nonzero graph in hash order: {ev[k]} vs {nv[k]}")
    return {"nonzero": int(len(ev)), "equal": True}


# ------------------------------------------------------------------ phase 1: conversion

def _conv(task):
    tid, name, a, b = task
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.symmetry import graph_key
    from residue import nonmap_fg, rec_to_fg
    import sharded as sh
    import spec_codec
    row, kind, N = ROWS[name], KIND[name], G["N"]
    fh = open(os.path.join(G["exp"], name), "rb")
    ex = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    rh = open(G["recs"], "rb")
    rs = mmap.mmap(rh.fileno(), 0, access=mmap.ACCESS_READ)
    nrec = G["nrec"]
    by_owner = [[] for _ in range(N)]
    cv = cu = 0
    nonmap = 0
    for i in range(a, b):
        r = ex[i * row:(i + 1) * row]
        hh = r[:16]
        if kind == 0:
            V, slot = struct.unpack_from("<iI", r, 16)
        else:
            V, slot = 0, struct.unpack_from("<I", r, 16)[0]
        if slot >= nrec:
            raise Refusal(f"{name} row {i}: slot {slot} past recs.seg's {nrec} records")
        if kind == 0 and i == 0 and G.get("mutate_drop"):
            continue                                       # the mutant: the first nonzero row not converted
        if kind == 1:
            cu = (cu + usum(hh)) % MOD
        else:
            cv = (cv + vsum(hh, V)) % MOD
        rec = rs[slot * REC:(slot + 1) * REC]
        if rec[0] == 0 and rec[1] == 0xFE:
            fg, stored = nonmap_fg(rec), bytes(rec[2:18])
            nonmap += 1
        else:
            fg, stored = rec_to_fg(rec), None
        d = cert_digest(graph_key(fg)[0])
        if stored is not None and stored != d:
            raise Refusal(f"a non-map record's stored digest {stored.hex()} != its recomputation {d.hex()}")
        spec = spec_codec.pack(fg.n, sorted(fg.adj.items()))
        if len(spec) > SPECMAX:
            raise Refusal(f"a spec of {len(spec)} bytes (> {SPECMAX})")
        by_owner[sh.owner(d, N)].append(TROW.pack(d, kind, V, hh, slot, len(spec), spec))
    ex.close(); fh.close(); rs.close(); rh.close()
    path = os.path.join(G["tmp"], f"t{tid:06d}.bin")
    counts = []
    with open(path, "wb") as out:
        for o in range(N):
            out.write(b"".join(by_owner[o]))
            counts.append(len(by_owner[o]))
    return tid, counts, cv, cu, nonmap


# ------------------------------------------------------------------ phase 2: per owner

def _owner(o):
    import sharded as sh
    N, tasks, counts = G["N"], G["tasks"], G["counts"]
    parts = []
    for tid in range(len(tasks)):
        c = counts[tid]
        if not c[o]:
            continue
        off = sum(c[:o]) * TROW.size
        with open(os.path.join(G["tmp"], f"t{tid:06d}.bin"), "rb") as fh:
            fh.seek(off)
            buf = fh.read(c[o] * TROW.size)
        parts.append(np.frombuffer(buf, dtype=TDT))
    a = np.concatenate(parts) if parts else np.zeros(0, dtype=TDT)
    a = a[np.argsort(a["d"], kind="stable")]
    if len(a) > 1 and np.any(a["d"][1:] == a["d"][:-1]):
        k = int(np.nonzero(a["d"][1:] == a["d"][:-1])[0][0])
        raise Refusal(f"two exported graphs ({a['hh'][k].hex()}, {a['hh'][k + 1].hex()}) share the digest {a['d'][k].hex()}")
    for d in a["d"][:1].tolist() + a["d"][-1:].tolist():
        if sh.owner(d, N) != o:
            raise Refusal(f"{d.hex()} routed to owner {o}, its owner is {sh.owner(d, N)}")
    sdir = os.path.join(G["run"], "final", f"owner{o:02d}")
    os.makedirs(sdir)
    roles = {}

    def spec_of(x):
        return bytes(x["spec"])[:int(x["sl"])].ljust(int(x["sl"]), b"\0")

    def drivers(k):
        for x in a[a["kind"] == k]:
            yield bytes(x["d"]).ljust(16, b"\0"), spec_of(x)
    for role, k in (("nz.run", 0), ("unknown.run", 1)):
        with open(os.path.join(sdir, role), "wb") as fh:
            sha, nb, cnt = sh.write_run(fh, "drivers", drivers(k))
        roles[role] = {"bytes": nb, "sha256": sha, "count": cnt}
    tab, heap = bytearray(), bytearray()
    vstr = {0: b"0"}
    mutate = G.get("mutate_registry") and o == min(G["owners_with_v"] or [0])
    for x in a:
        d = bytes(x["d"]).ljust(16, b"\0")
        k = int(x["kind"])
        if k in (0, 2):
            V = int(x["V"])
            s = vstr.get(V)
            if s is None:
                s = vstr[V] = str(Fraction(V, 65536)).encode()
            if mutate:
                s = str(Fraction(V, 65536) + 1).encode()
                log(f"MUTANT --mutate-registry: {d.hex()} {Fraction(V, 65536)} -> {s.decode()}")
                mutate = False
            tab += REG.pack(d, CODE_V, 0, 0, len(heap), len(s))
            heap += s
        else:
            tab += REG.pack(d, CODE_U, 0, 0, 0, 0)
    for role, blob in (("registry.tab", bytes(tab)), ("registry.heap", bytes(heap))):
        with open(os.path.join(sdir, role), "wb") as fh:
            fh.write(blob)
        roles[role] = {"bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest(), "count": len(a)}
    del tab, heap
    raw = json.dumps({"projection": {"roles": roles}, "adapter": "gpu_rewrite GR-4", "owner": o, "N": N},
                     indent=1).encode()
    with open(os.path.join(sdir, "manifest.json"), "wb") as fh:
        fh.write(raw)
    # the read-back
    man = json.loads(open(os.path.join(sdir, "manifest.json"), "rb").read())
    for role, ent in man["projection"]["roles"].items():
        b = open(os.path.join(sdir, role), "rb").read()
        if len(b) != ent["bytes"] or hashlib.sha256(b).hexdigest() != ent["sha256"]:
            raise Refusal(f"{sdir}/{role}: its bytes or sha256 are not its manifest's")
    tab = open(os.path.join(sdir, "registry.tab"), "rb").read()
    heap = open(os.path.join(sdir, "registry.heap"), "rb").read()
    if len(tab) != REG.size * len(a):
        raise Refusal(f"{sdir}/registry.tab: {len(tab)} B for {len(a)} rows")
    cv = cu = 0
    parsed = {}
    prev = None
    for i in range(len(a)):
        d, code, _, _, ho, hl = REG.unpack_from(tab, i * REG.size)
        x = a[i]
        if d != bytes(x["d"]).ljust(16, b"\0") or (prev is not None and d <= prev) or sh.owner(d, N) != o:
            raise Refusal(f"{sdir}/registry.tab row {i}: {d.hex()} out of place")
        prev = d
        hh = bytes(x["hh"]).ljust(16, b"\0")
        if code == CODE_V:
            s = heap[ho:ho + hl]
            v = parsed.get(s)
            if v is None:
                v = parsed[s] = Fraction(s.decode()) * 65536
            if v.denominator != 1 or int(x["kind"]) not in (0, 2):
                raise Refusal(f"{d.hex()}: the registry values it {s.decode()}, the export row is kind {int(x['kind'])}")
            cv = (cv + vsum(hh, int(v))) % MOD
        elif code == CODE_U:
            if int(x["kind"]) != 1:
                raise Refusal(f"the registry holds {d.hex()} unvalued, not an exported unknown")
            cu = (cu + usum(hh)) % MOD
        else:
            raise Refusal(f"the registry holds {d.hex()} with code {code}")
    nrun = sum(1 for _ in sh.iter_run(open(os.path.join(sdir, "nz.run"), "rb").read(), "drivers",
                                      roles["nz.run"]["count"], f"{sdir}/nz.run"))
    if nrun != int((a["kind"] == 0).sum()):
        raise Refusal(f"{sdir}/nz.run holds {nrun} drivers, the owner {(a['kind'] == 0).sum()} nonzero graphs")
    # the owner's parts of ident.bin and emit.tsv
    with open(os.path.join(G["tmp"], f"ident{o:02d}.bin"), "wb") as fh:
        for x in a:
            fh.write(bytes(x["d"]).ljust(16, b"\0") + bytes(x["hh"]).ljust(16, b"\0") + bytes([int(x["kind"])])
                     + struct.pack("<I", int(x["slot"])))
    if G["final"]:
        with open(os.path.join(G["tmp"], f"emit{o:02d}.tsv"), "w") as fh:
            for x in a[a["kind"] == 0]:
                dh = bytes(x["d"]).ljust(16, b"\0").hex()
                fh.write(f"{dh}\tnonzero\t{vstr[int(x['V'])].decode()}\n")
    counts = {k: int((a["kind"] == k).sum()) for k in (0, 1, 2)}
    return o, sdir, hashlib.sha256(raw).hexdigest(), counts, cv, cu


def cat(paths, out):
    with open(out, "wb") as fo:
        for p in paths:
            with open(p, "rb") as fi:
                shutil.copyfileobj(fi, fo, 1 << 24)


def cmd_run(argv):
    args, opts = opts_of(argv)
    if len(args) != 2:
        raise SystemExit(__doc__)
    t0 = time.time()
    exp_dir, run_dir = (os.path.abspath(a) for a in args)
    engine = g4.setup(opts.get("engine", "nauty"))
    procs = int(opts.get("procs", os.cpu_count() or 1))
    N = int(opts.get("slices", 32))
    if os.path.exists(run_dir):
        raise Refusal(f"{run_dir} exists")
    ej, ej_raw = read_export(exp_dir)
    L, kind = ej["L"], ej["kind"]
    final = kind == "final"
    certification, basis = bind_final(exp_dir, ej, ej_raw, opts) if final else (None, None)
    log(f"L = {L}, export {kind}: files and recs.seg's prefix ({ej['recs_seg']['rows']:,} records) bound"
        + (", the certification and summary.json bound" if final else ""))
    os.makedirs(run_dir)
    tmp = os.path.join(run_dir, ".tmp")
    os.makedirs(tmp)
    G.update(N=N, exp=exp_dir, recs=ej["recs_seg"]["path"], nrec=ej["recs_seg"]["rows"], tmp=tmp, run=run_dir,
             final=final, mutate_drop="mutate-drop" in opts, mutate_registry="mutate-registry" in opts)
    if G["mutate_drop"]:
        log("MUTANT --mutate-drop: the first nonzero row is not converted")
    tasks = []
    for name in ROWS:
        n = ej["files"][name]["bytes"] // ROWS[name]
        per = max(1000, -(-n // (4 * procs)))
        tasks += [(len(tasks) + k, name, a, min(a + per, n)) for k, a in enumerate(range(0, n, per))]
    tasks = [(i, nm, a, b) for i, (_, nm, a, b) in enumerate(tasks)]
    with get_context("fork").Pool(procs) as pool:
        inp = g4.bind_input(pool, ej, L, engine, opts.get("input", "auto"))
        log(f"input {inp['name']} ({inp['kind']}): {inp['binding']}")
        res = sorted(pool.imap_unordered(_conv, tasks), key=lambda r: r[0])
    counts = [r[1] for r in res]
    cv1 = sum(r[2] for r in res) % MOD
    cu1 = sum(r[3] for r in res) % MOD
    nonmap = sum(r[4] for r in res)
    log(f"phase 1: {sum(sum(c) for c in counts):,} rows converted in {len(tasks)} tasks ({nonmap} non-map) | "
        f"{time.time() - t0:.0f} s")
    G.update(tasks=tasks, counts=counts,
             owners_with_v=[o for o in range(N) if any(c[o] for c, t in zip(counts, tasks) if t[1] != "unknown.bin")])
    with get_context("fork").Pool(min(procs, N)) as pool:
        own = sorted(pool.imap_unordered(_owner, range(N)), key=lambda r: r[0])
    cv2 = sum(r[4] for r in own) % MOD
    cu2 = sum(r[5] for r in own) % MOD
    tot = {k: sum(r[3][k] for r in own) for k in (0, 1, 2)}
    if (tot[0], tot[1], tot[2]) != (ej["n_nonzero"], ej["n_unknown"], ej["n_zero"]):
        raise Refusal(f"converted {tot[0]:,} nonzero + {tot[1]:,} unknown + {tot[2]:,} zero graphs; the export has "
                      f"{ej['n_nonzero']:,} + {ej['n_unknown']:,} + {ej['n_zero']:,}")
    if cv1 != cv2 or cu1 != cu2:
        raise Refusal(f"the written registry's (h1 h2, V) checksum differs from the export's (V {cv1 == cv2}, U {cu1 == cu2})")
    log(f"phase 2: {N} slices written and read back; (h1 h2, V) checksums equal | {time.time() - t0:.0f} s")
    slices = [{"dir": r[1], "manifest_sha": r[2]} for r in own]
    cat([os.path.join(tmp, f"ident{o:02d}.bin") for o in range(N)], os.path.join(run_dir, "ident.bin"))
    run_json = {"loop": L, "engine": engine, "input": inp,
                "adapter": {"programme": "gpu_rewrite GR-8b (GR8B_PREREG.md §3)", "export": exp_dir, "export_kind": kind,
                            "export_json": ej, "counts": {"nonzero": tot[0], "unknown": tot[1], "zero": tot[2]},
                            "checksums": {"V": f"{cv1:032x}", "U": f"{cu1:032x}"}}}
    json.dump(run_json, open(os.path.join(run_dir, "run.json"), "w"), indent=1)
    if final:
        emit = os.path.join(run_dir, "emit.tsv")
        cat([os.path.join(tmp, f"emit{o:02d}.tsv") for o in range(N)], emit)
        json.dump({"kind": "CORE_CERTIFIED", "reasons": [], "final_slices": slices, "emit": emit,
                   "emit_sha": g4.sha256_file(emit),
                   "adapter": {"programme": "gpu_rewrite GR-8b", "basis": basis, "certification": certification,
                               "meaning": "plrun exited clean with no unknown (its summary), gr8b_cert.py certified every "
                                          "record of the same output directory exactly (the json's sha256 above), and "
                                          "the export is bound to that certification through summary.json"}},
                  open(os.path.join(run_dir, "CORE_CERTIFIED.json"), "w"), indent=1)
    else:
        os.makedirs(os.path.join(run_dir, "round0001"))
        json.dump({"attempts": {"K": slices}, "adapter": f"gpu_rewrite GR-8b: plrun stopped after {kind}"},
                  open(os.path.join(run_dir, "round0001", "CLOSED.json"), "w"), indent=1)
    shutil.rmtree(tmp)
    log(f"-> {run_dir}: N = {N} slices, {'CORE_CERTIFIED + emit.tsv' if final else 'stopped (round0001/CLOSED.json)'} | "
        f"{time.time() - t0:.0f} s")
    print(json.dumps({"adapter": "run", "L": L, "kind": kind, "nonzero": tot[0], "unknown": tot[1], "zero": tot[2],
                      "nonmap": nonmap, "certification": certification["sha256"] if final else None, "input": inp,
                      "slices": N, "engine": engine, "manifest_sha": [s["manifest_sha"] for s in slices],
                      "emit_sha": g4.sha256_file(os.path.join(run_dir, "emit.tsv")) if final else None,
                      "wall_s": round(time.time() - t0, 1)}))
    return 0


# ------------------------------------------------------------------ inject

IDROW = 37


def ident_lookup(mm, d):
    lo, hi = 0, len(mm) // IDROW
    while lo < hi:
        mid = (lo + hi) // 2
        if mm[mid * IDROW:mid * IDROW + 16] < d:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(mm) // IDROW and mm[lo * IDROW:lo * IDROW + 16] == d:
        r = mm[lo * IDROW:(lo + 1) * IDROW]
        return r[16:32], r[32], struct.unpack_from("<I", r, 33)[0]
    return None


def cmd_inject(argv):
    args, opts = opts_of(argv)
    if len(args) != 4:
        raise SystemExit(__doc__)
    cj_path, inj_path, run_dir, out = args
    g4.setup("nauty")
    from bootstrap_rules.graph import FGraph
    from residue import fg_to_rec
    import spec_codec
    cj = json.load(open(cj_path))
    rj = json.load(open(os.path.join(run_dir, "run.json")))
    rs = rj["adapter"]["export_json"]["recs_seg"]
    if b2_file(rs["path"], 16, rs["bytes"]) != rs["blake2b128"]:
        raise Refusal(f"{rs['path']}: its first {rs['bytes']} bytes are not the exported prefix")
    fh = open(os.path.join(run_dir, "ident.bin"), "rb")
    idm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    rh = open(rs["path"], "rb")
    rec_mm = mmap.mmap(rh.fileno(), 0, access=mmap.ACCESS_READ)
    entries, report = [], []
    for ln in open(inj_path):
        h, v = ln.rstrip("\n").split("\t")
        d = bytes.fromhex(h)
        hit = ident_lookup(idm, d)
        if hit is not None:
            _, kd, slot = hit
            if slot >= rs["rows"]:
                raise Refusal(f"{h}: slot {slot} past recs.seg's exported {rs['rows']} records")
            rec = rec_mm[slot * REC:(slot + 1) * REC]
            src = f"recs.seg slot {slot} (kind {kd})"
        else:
            u = cj["unknowns"].get(h)
            if not u or not u.get("spec"):
                raise Refusal(f"{h}: not exported by the run and without a spec in {cj_path}")
            rec = fg_to_rec(FGraph(*spec_codec.unpack(bytes.fromhex(u["spec"]))))
            if not any(rec):
                raise Refusal(f"{h}: no planar 3-connected embedding (kappa < 3 => c = 0 is assumed)")
            src = f"spec ({u['kind']})"
        entries.append((rec, g4.to_V(v)))
        report.append({"digest": h, "value": v, "record_from": src})
    g4.write_inj(out, entries)
    print(json.dumps({"adapter": "inject", "entries": len(entries), "out": out,
                      "blake2b256": g4.b2(open(out, "rb").read()), "report": report}))
    return 0


# ------------------------------------------------------------------ swap (NF-2's emulation)

def nf_change(cj):
    """NF-1 / NF-2's wrong split (GR8B_PREREG.md §5): the two free unknowns with the smallest digests among those whose
    stopped-closure values differ, swapped; if none differ, the first free unknown at value + 1. -> ({hex: new value},
    a description)"""
    free = sorted((h, u) for h, u in cj["unknowns"].items() if u.get("kind") == "free")
    if not free:
        raise Refusal("the stopped closure has no free unknown")
    for i in range(len(free)):
        for j in range(i + 1, len(free)):
            if Fraction(free[i][1]["value"]) != Fraction(free[j][1]["value"]):
                a, b = free[i][0], free[j][0]
                return ({a: free[j][1]["value"], b: free[i][1]["value"]},
                        f"swap {a[:8]} ({free[i][1]['value']}) <-> {b[:8]} ({free[j][1]['value']})")
    a = free[0][0]
    v = str(Fraction(free[0][1]["value"]) + 1)
    return {a: v}, f"{a[:8]} {free[0][1]['value']} -> {v} (no two free values differ)"


def cmd_swap(argv):
    args, opts = opts_of(argv)
    if len(args) != 4:
        raise SystemExit(__doc__)
    src, cj_path, dst, out_json = args
    src, dst = os.path.abspath(src), os.path.abspath(dst)
    g4.setup("nauty")
    import sharded as sh
    sys.path.insert(0, os.path.join(g4.ROOT, "scripts"))
    import triangle_closure as tc
    cert, slices = tc.final_slices(src)
    if cert is None or cert.get("kind") != "CORE_CERTIFIED":
        raise Refusal(f"{src}: not a certified run")
    cj = json.load(open(cj_path))
    new, how = nf_change(cj)
    if os.path.exists(dst):
        raise Refusal(f"{dst} exists")
    os.makedirs(os.path.join(dst, "final"))
    N = len(slices)
    out_slices = [{"dir": s["dir"], "manifest_sha": s["manifest_sha"]} for s in cert["final_slices"]]
    touched = sorted({sh.owner(bytes.fromhex(h), N) for h in new})
    for o in touched:
        sdir, mf = slices[o]
        mine = {bytes.fromhex(h): v for h, v in new.items() if sh.owner(bytes.fromhex(h), N) == o}
        raw_tab, cnt = tc._role_bytes(sdir, mf, "registry.tab")
        raw_heap, _ = tc._role_bytes(sdir, mf, "registry.heap")
        nzraw, ncnt = tc._role_bytes(sdir, mf, "nz.run")
        drivers = dict(sh.iter_run(nzraw, "drivers", ncnt, f"{sdir}/nz.run"))
        tab, heap, seen = bytearray(), bytearray(), set()
        for i in range(cnt):
            d, code, disc, rnd, ho, hl = REG.unpack_from(raw_tab, i * REG.size)
            if d in mine:
                if code != CODE_V:
                    raise Refusal(f"{d.hex()}: registry code {code}, not a valued graph")
                s = str(Fraction(mine[d])).encode()
                seen.add(d)
                if Fraction(mine[d]) != 0:
                    drivers[d] = bytes.fromhex(cj["unknowns"][d.hex()]["spec"])
                else:
                    drivers.pop(d, None)
            else:
                s = raw_heap[ho:ho + hl] if code == CODE_V else b""
            tab += REG.pack(d, code, disc, rnd, len(heap) if code == CODE_V else 0, len(s) if code == CODE_V else 0)
            heap += s if code == CODE_V else b""
        if seen != set(mine):
            raise Refusal(f"owner {o}: the registry does not hold {[d.hex() for d in set(mine) - seen]}")
        ndir = os.path.join(dst, "final", f"owner{o:02d}")
        os.makedirs(ndir)
        roles = {}
        with open(os.path.join(ndir, "nz.run"), "wb") as fh:
            sha, nb, c = sh.write_run(fh, "drivers", sorted(drivers.items()))
        roles["nz.run"] = {"bytes": nb, "sha256": sha, "count": c}
        shutil.copyfile(os.path.join(sdir, "unknown.run"), os.path.join(ndir, "unknown.run"))
        roles["unknown.run"] = mf["projection"]["roles"]["unknown.run"]
        for role, blob in (("registry.tab", bytes(tab)), ("registry.heap", bytes(heap))):
            open(os.path.join(ndir, role), "wb").write(blob)
            roles[role] = {"bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest(), "count": cnt}
        raw = json.dumps({"projection": {"roles": roles}, "adapter": "gpu_rewrite GR-8b swap (NF-2's emulation)",
                          "owner": o, "N": N}, indent=1).encode()
        open(os.path.join(ndir, "manifest.json"), "wb").write(raw)
        out_slices[o] = {"dir": ndir, "manifest_sha": hashlib.sha256(raw).hexdigest()}
    shutil.copyfile(os.path.join(src, "run.json"), os.path.join(dst, "run.json"))
    c2 = dict(cert)
    c2["final_slices"] = out_slices
    c2["adapter"] = dict(cert.get("adapter", {}), nf2_emulation={"from": src, "change": how, "owners": touched})
    json.dump(c2, open(os.path.join(dst, "CORE_CERTIFIED.json"), "w"), indent=1)
    cj2 = json.loads(json.dumps(cj))
    for h, v in new.items():
        cj2["unknowns"][h]["value"] = v
    cj2["run"] = cj2["free_from"] = os.path.realpath(dst)
    json.dump(cj2, open(out_json, "w"), indent=1)
    exact = None
    if "plrun" in opts:      # the emulation is exact when Phase P after the late injection closed at zero work
        lines = [json.loads(x) for x in open(os.path.join(opts["plrun"], "barriers.jsonl"))]
        i = max((k for k, x in enumerate(lines) if x.get("tag") == "inj"), default=None)
        after = [x.get("tag") for x in lines[i + 1:]] if i is not None else []
        p_lines = [t for t in after if t and t.startswith("p")]
        exact = bool(p_lines) and p_lines[0].endswith("-close")
    print(json.dumps({"adapter": "swap", "change": how, "owners": touched, "out": dst, "json": out_json,
                      "positive_control": True,
                      "phase_p_zero_work_after_inject_certified_run": exact,
                      "meaning": "NF-2's emulation is a positive control of FV's machinery on the certified run's own "
                                 "artifacts; the zero-work condition is read from the certified run, a proxy for the "
                                 "wrong run, which does not exist"}))
    return 0


if __name__ == "__main__":
    try:
        cmd = sys.argv[1] if len(sys.argv) > 1 else ""
        fn = {"run": cmd_run, "inject": cmd_inject, "swap": cmd_swap}.get(cmd)
        if fn is None:
            raise SystemExit(__doc__)
        sys.exit(fn(sys.argv[2:]))
    except Refusal as e:
        print(f"gr8b_adapt: REFUSED -- {e}", file=sys.stderr)
        sys.exit(2)
