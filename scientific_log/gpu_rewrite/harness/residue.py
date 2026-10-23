"""gpu_rewrite GR-3: the CPU residue pass (PLAN.md §3.6). Production's own functions on the (driver, DT orbit) pairs
the GPU path cannot key (native/src/survey.h classes: double pole, disconnected, planar kappa < 3, and "undecided" =
the chord not cofacial in the derived embedding over a kappa(H0) < 3), called by native/src/plrun.cu per barrier.

    python residue.py <L> <in.bin> <out.bin>             (residue pairs, below)
    python residue.py oracle <L> <in.bin> <out.bin>      (the ORACLE's CPU fallback, see oracle_mode)
    python residue.py survey <L> <in.bin> <out.bin>      (the survey of NON-MAP graphs, see survey_mode)
    python residue.py index <L> <in.bin> <out.bin>       (non-map graphs' dataset indices, see index_mode)
    python residue.py walk <L> <in.bin> <out.bin>        (the class walk of fibres the GPU split cannot open)
A NON-MAP graph is a fibre member with no planar 3-connected embedding (kappa < 3), which a map code cannot identify
canonically: its 192-byte record is [0] = 0, [1] = 0xFE, [2:18] = production's plain digest, [18] = its ORACLE status
(production's _oracle), [19:23] = V = 2^16 c of the ORACLE value (int32), [23] = n, [24] = m, then m entries
(a, b, net multiplicity as int8) of its adjacency (1-based labels).
in : per pair 196 bytes: the driver's 192-byte record (0-based rotation system) + u, v, w1, w2 (0-based).
out: per pair: resolved u8 (0 = the image is planar and 3-connected: its embedding follows, keyed by the GPU's map code;
     5 = external: keyed by production's digest, its fibre follows), fclass u8 (G-2's class of production's image),
     the image's cert_digest (16 B), img.aut u16, then
       resolved 0: the image's record (192 B, computed_rotation) + apex, w1, w2 (u8, 0-based image labels);
       resolved 5: nslots u32, then per slot the member's record (192 B, computed_rotation; n = 0 if it has no planar
       3-connected embedding) and a = |Aut(F, DT)| (u16): production's class walk (`sideways_fiber_classes` with the
       members materialised by `emitted_splits` + `split_graph`, as `pipeline_prototype._fibre_record`).
"""
import os
import struct
import sys

os.environ["BOOTSTRAP_RULES_ENGINE"] = "nauty"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, f"{ROOT}/src")
sys.path.insert(0, f"{ROOT}/scripts")
sys.path.insert(0, f"{ROOT}/scientific_log/gpu_feasibility/probes")

from bootstrap_rules.canonical import cert_digest  # noqa: E402
from bootstrap_rules.graph import FGraph  # noqa: E402
from bootstrap_rules.pinch import pinch_double_triangle  # noqa: E402
from bootstrap_rules.sideways_gen import sideways_fiber_classes  # noqa: E402
from bootstrap_rules.symmetry import graph_key  # noqa: E402
from embedding_cusp_shim import computed_rotation, image_is_3_connected  # noqa: E402
from dissect_pinned_graphs import split_graph  # noqa: E402
from probe_lightport_quotient import emitted_splits  # noqa: E402
from g2_residue import fclass  # noqa: E402


def rec_to_fg(r):
    n, nd, adj, o = r[0], r[1], {}, 24
    for x in range(n):
        for _ in range(r[4 + x]):
            y = r[o]
            o += 1
            if x < y:
                adj[(x + 1, y + 1)] = adj.get((x + 1, y + 1), 0) + 1
    for k in range(nd):
        a, b = sorted((r[132 + 2 * k], r[133 + 2 * k]))
        adj[(a + 1, b + 1)] = adj.get((a + 1, b + 1), 0) - 1
    return FGraph(n, {e: m for e, m in sorted(adj.items()) if m != 0})


def fg_to_rec(fg):
    """the 192-byte record of a planar 3-connected f-graph (its computed rotation), or 192 zero bytes"""
    out = bytearray(192)
    if not fg.is_solid_planar() or not image_is_3_connected(fg):
        return bytes(out)
    rot = computed_rotation(fg)
    if rot is None:
        return bytes(out)
    dashed = [e for e, m in sorted(fg.adj.items()) for _ in range(-m) if m < 0]
    out[0], out[1] = fg.n, len(dashed)
    o = 24
    for v in range(fg.n):
        out[4 + v] = len(rot[v])
        for w in rot[v]:
            out[o] = w - 1
            o += 1
    for k, (a, b) in enumerate(dashed):
        out[132 + 2 * k], out[133 + 2 * k] = a - 1, b - 1
    return bytes(out)


def oracle_mode(L, inp, outp):
    """the ORACLE's CPU fallback: production's _oracle (oracle_of) on member records: per member status u8 (0 unknown,
    1 zero, 2 inherit 0, 3 inherit != 0; 255 = a conflict, which production refuses) and V = 2^16 c (int32)"""
    data = open(inp, "rb").read()
    out = bytearray()
    for off in range(0, len(data), 192):
        st, val = oracle_of(rec_to_fg(data[off:off + 192]), L)
        V = val * 65536
        if V.denominator != 1:
            st, V = 255, 0
        out += struct.pack("<Bi", st, int(V) if st != 255 else 0)
    open(outp, "wb").write(bytes(out))


_PREV = {}


def prev_coeffs(L):
    if L not in _PREV:
        from packed_input import PackedLoop
        pk = PackedLoop(f"{ROOT}/data/packed_loops_c1/loop_{L - 1}.pkl0")
        digs = bytes(pk._digs)
        _PREV[L] = {digs[16 * i:16 * i + 16]: pk.coeffs[i] for i in range(pk.n) if pk.coeffs[i] != 0}
    return _PREV[L]


def oracle_of(fg, L):
    """production's _oracle: (status, Fraction value); status 255 = a conflict (production refuses)"""
    from fractions import Fraction
    from bootstrap_rules.rules.square import apply_square, square_faces
    prev = prev_coeffs(L)
    known, zero, bad = None, False, False
    for z, cyc in square_faces(fg):
        mv = apply_square(fg, z, cyc)
        if mv.double_pole:
            continue
        if not mv.planar:
            zero = True
            continue
        v = prev.get(cert_digest(graph_key(mv.fg_image)[0]), Fraction(0))
        if known is not None and known != v:
            bad = True
        known = v
    if known is not None and zero and known != 0:
        bad = True
    if bad:
        return 255, Fraction(0)
    if known is not None:
        return (3 if known != 0 else 2), known
    return (1 if zero else 0), Fraction(0)


def nonmap_rec(fg, L):
    st, val = oracle_of(fg, L)
    V = val * 65536
    if V.denominator != 1:
        st, V = 255, 0
    adj = sorted(fg.adj.items())
    if len(adj) > 55:
        raise SystemExit(f"a non-map graph with {len(adj)} adjacency entries does not fit its record")
    out = bytearray(192)
    out[0], out[1] = 0, 0xFE
    out[2:18] = cert_digest(graph_key(fg)[0])
    out[18] = st
    out[19:23] = struct.pack("<i", int(V))
    out[23], out[24] = fg.n, len(adj)
    for k, ((a, b), m) in enumerate(adj):
        out[25 + 3 * k:28 + 3 * k] = struct.pack("<BBb", a, b, m)
    return bytes(out)


def nonmap_fg(r):
    n, m = r[23], r[24]
    adj = {}
    for k in range(m):
        a, b, mult = struct.unpack_from("<BBb", r, 25 + 3 * k)
        adj[(a, b)] = mult
    return FGraph(n, adj)


def is_map(fg):
    return fg.is_solid_planar() and image_is_3_connected(fg)


def resolve(F, u, v, w1, w2, L):
    """one (graph, DT) pair: (kind, fclass, digest, img.aut, payload) -- kind 0: the image is planar and 3-connected
    (its record + apex, wings); 1: sideways with a planar 3-connected H0 (H0's record + apex, wings); 5: external
    (the class walk's slots: member records, map or non-map, with |Aut(F, DT)|)"""
    from bootstrap_rules.sideways_embed import chord_reduced
    img = pinch_double_triangle(F, (frozenset((u, v)), frozenset((w1, w2))))
    cls = fclass(img.fg, img.apex, img.wings)[0]
    dig = cert_digest(img.cert)
    a, b = sorted(img.wings)
    if cls == 0:
        return 0, cls, dig, img.aut, fg_to_rec(img.fg) + bytes((img.apex - 1, a - 1, b - 1))
    if cls == 1:
        h0 = chord_reduced(img.fg, (a, b))
        return 1, cls, dig, img.aut, fg_to_rec(h0) + bytes((img.apex - 1, a - 1, b - 1))
    return 5, cls, dig, img.aut, walk_payload(F, u, v, w1, w2, L)


def walk_payload(F, u, v, w1, w2, L):
    """the class walk's slots of the fibre of (F; u, v | w1, w2), as pipeline_prototype._fibre_record: u32 count, then
    per slot the member's record (map or non-map) and a = |Aut(F', DT)| (u16)"""
    fib = sideways_fiber_classes(F, u, v, (w1, w2))
    others, N, splits = emitted_splits(F, u, v, (w1, w2))
    graphs = {}
    for s in splits:
        pg = split_graph(F, u, v, (w1, w2), others, N, list(s))
        c, _a = graph_key(pg)
        graphs.setdefault(c, pg)
    slots = []
    for cert, aut in fib.items():
        pg = graphs[cert[0]]
        slots.append((fg_to_rec(pg) if is_map(pg) else nonmap_rec(pg, L), aut))
    return struct.pack("<I", len(slots)) + b"".join(rec + struct.pack("<H", aut) for rec, aut in slots)


def walk_mode(L, inp, outp):
    """fibres the GPU split cannot open (a face-contained cusp over a kappa(H0) < 3): per (driver record, DT) the class
    walk's slots (production's _open_job_normal falls back to _fibre_record there)"""
    data = open(inp, "rb").read()
    out = bytearray()
    for off in range(0, len(data), 196):
        r = data[off:off + 196]
        F = nonmap_fg(r) if (r[0] == 0 and r[1] == 0xFE) else rec_to_fg(r)
        u, v, w1, w2 = (x + 1 for x in r[192:196])
        out += walk_payload(F, u, v, w1, w2, L)
    open(outp, "wb").write(bytes(out))


def pack(res):
    kind, cls, dig, aut, payload = res
    return struct.pack("<BB16sH", kind, cls, dig, aut) + payload


def survey_mode(L, inp, outp):
    """the survey of NON-MAP graphs (production's highlight_orbits + pinch on the sorted adjacency): per graph u32 the
    orbit count, then per orbit u, v, w1, w2 (0-based), o.sym u16, and the resolution of `resolve`"""
    from bootstrap_rules.highlights import highlight_orbits
    data = open(inp, "rb").read()
    out = bytearray()
    for off in range(0, len(data), 192):
        F = nonmap_fg(data[off:off + 192])
        orbs = highlight_orbits(F, "double_triangle")[1]
        out += struct.pack("<I", len(orbs))
        for o in orbs:
            shared, wings = o.rep
            u, v = sorted(shared)
            w1, w2 = sorted(wings)
            out += bytes((u - 1, v - 1, w1 - 1, w2 - 1)) + struct.pack("<H", o.sym) + pack(resolve(F, u, v, w1, w2, L))
    open(outp, "wb").write(bytes(out))


def index_mode(L, inp, outp):
    """non-map graphs' dataset indices: their 16-byte digests -> packed index (int64, -1 if absent)"""
    from packed_input import PackedLoop
    pk = PackedLoop(f"{ROOT}/data/packed_loops_c1/loop_{L}.pkl0")
    digs = bytes(pk._digs)
    pos = {digs[16 * i:16 * i + 16]: i for i in range(pk.n)}
    data = open(inp, "rb").read()
    out = b"".join(struct.pack("<q", pos.get(data[o:o + 16], -1)) for o in range(0, len(data), 16))
    open(outp, "wb").write(out)


def main():
    if sys.argv[1] == "oracle":
        return oracle_mode(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    if sys.argv[1] == "survey":
        return survey_mode(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    if sys.argv[1] == "index":
        return index_mode(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    if sys.argv[1] == "walk":
        return walk_mode(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    L = int(sys.argv[1])
    data = open(sys.argv[2], "rb").read()
    out = bytearray()
    for off in range(0, len(data), 196):
        r = data[off:off + 196]
        if r[0] == 0 and r[1] == 0xFE:
            raise SystemExit("residue pairs come from map graphs only; a non-map driver goes through survey_mode")
        F = rec_to_fg(r)
        u, v, w1, w2 = (x + 1 for x in r[192:196])
        res = resolve(F, u, v, w1, w2, L)
        if res[0] == 1:
            raise SystemExit("a residue pair whose image is sideways with a 3-connected H0: the GPU keys it")
        out += pack(res)
    open(sys.argv[3], "wb").write(bytes(out))


if __name__ == "__main__":
    main()
