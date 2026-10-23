"""gpu_rewrite GR-3b: the comparator of the native residue pass against production's (GR3b_PREREG.md).

    python gr3b_cmp.py call <pairs|walk|survey|oracle|index> <in> <python_out> <native_out>
    python gr3b_cmp.py each <pairs|walk|survey|oracle|index> <python.each> <native.each>

Both outputs are parsed by the mode's protocol (harness/residue.py) and compared field by field, exactly, with one
exception: a MAP record (a 192-byte rotation system) must have equal n, dashed count, degrees, sorted dashed pairs and
zero padding, equal neighbour sets per vertex, and cyclic orders equal up to a per-vertex rotation under ONE global
orientation (all vertices as production's, or all reversed) -- the latitude a 3-connected graph's embedding has.
Prints one json line: units compared, mismatches, the first few mismatches; exit 1 on any mismatch.
"""
import json
import struct
import sys

REC = 192


def cyc_eq(a, b):
    if len(a) != len(b):
        return False
    if not a:
        return True
    try:
        k = b.index(a[0])
    except ValueError:
        return False
    return all(a[i] == b[(k + i) % len(b)] for i in range(len(a)))


def map_rec_eq(p, q):
    """None if the map records agree, else the reason"""
    if p[0:24] != q[0:24]:
        return "header/degrees differ"
    if p[132:192] != q[132:192]:
        return "dashed pairs differ"
    n = p[0]
    E2 = sum(p[4:4 + n])
    if 24 + E2 > 132:
        return "rotation overflows"
    if p[24 + E2:132] != bytes(132 - 24 - E2) or q[24 + E2:132] != bytes(132 - 24 - E2):
        return "rotation padding not zero"
    o, orient = 24, None
    for v in range(n):
        d = p[4 + v]
        a, b = list(p[o:o + d]), list(q[o:o + d])
        o += d
        if sorted(a) != sorted(b):
            return f"vertex {v}: neighbour sets differ"
        if d < 3:
            continue
        s = 1 if cyc_eq(a, b) else (-1 if cyc_eq(a, b[::-1]) else 0)
        if s == 0:
            return f"vertex {v}: cyclic orders differ"
        if orient is None:
            orient = s
        elif s != orient and not (cyc_eq(a, b) and cyc_eq(a, b[::-1])):
            return f"vertex {v}: orientation differs from the first vertex's"
    return None


def rec_eq(p, q):
    if p == q:
        return None
    if p[0] == 0 or q[0] == 0:                   # a non-map record (0, 0xFE) or an empty one: bytes
        return "non-map/empty record bytes differ"
    return map_rec_eq(p, q)


def parse_resolution(b, q):
    kind, cls = b[q], b[q + 1]
    head = b[q:q + 20]
    q += 20
    if kind in (0, 1):
        return (head, [b[q:q + REC]], [], b[q + REC:q + REC + 3]), q + REC + 3
    ns, = struct.unpack_from("<I", b, q)
    q += 4
    recs, auts = [], []
    for _ in range(ns):
        recs.append(b[q:q + REC])
        auts.append(b[q + REC:q + REC + 2])
        q += REC + 2
    return (head, recs, auts, struct.pack("<I", ns)), q


def parse_walk(b, q):
    ns, = struct.unpack_from("<I", b, q)
    q += 4
    recs, auts = [], []
    for _ in range(ns):
        recs.append(b[q:q + REC])
        auts.append(b[q + REC:q + REC + 2])
        q += REC + 2
    return (struct.pack("<I", ns), recs, auts, b""), q


def units(mode, b, nblocks):
    """the output of `nblocks` input blocks as a list of comparable units (exact part, records)"""
    out, q = [], 0
    for i in range(nblocks):
        if mode == "pairs":
            u, q = parse_resolution(b, q)
            out.append((i, u))
        elif mode == "walk":
            u, q = parse_walk(b, q)
            out.append((i, u))
        elif mode == "survey":
            no, = struct.unpack_from("<I", b, q)
            q += 4
            out.append((i, (struct.pack("<I", no), [], [], b"")))
            for t in range(no):
                head = b[q:q + 6]
                q += 6
                u, q = parse_resolution(b, q)
                out.append(((i, t), (head + u[0], u[1], u[2], u[3])))
        elif mode == "oracle":
            out.append((i, (b[q:q + 5], [], [], b"")))
            q += 5
        elif mode == "index":
            out.append((i, (b[q:q + 8], [], [], b"")))
            q += 8
    if q != len(b):
        raise ValueError(f"{len(b) - q} trailing bytes")
    return out


def compare_units(up, un):
    bad = []
    if len(up) != len(un):
        return [f"unit counts differ: {len(up)} vs {len(un)}"]
    for (ip, (hp, rp, ap, tp)), (inn, (hn, rn, an, tn)) in zip(up, un):
        if ip != inn or hp != hn or ap != an or tp != tn or len(rp) != len(rn):
            bad.append(f"unit {ip}: exact fields differ")
            continue
        for k, (x, y) in enumerate(zip(rp, rn)):
            why = rec_eq(x, y)
            if why:
                bad.append(f"unit {ip} record {k}: {why}")
                break
    return bad


BLOCK = {"pairs": 196, "walk": 196, "survey": 192, "oracle": 192, "index": 16}


def main():
    how, mode = sys.argv[1], sys.argv[2]
    if how == "call":
        nb = len(open(sys.argv[3], "rb").read()) // BLOCK[mode]
        p, n = open(sys.argv[4], "rb").read(), open(sys.argv[5], "rb").read()
        try:
            up, un = units(mode, p, nb), units(mode, n, nb)
            bad = compare_units(up, un)
            nu = len(up)
        except Exception as e:                   # a malformed output is a mismatch
            bad, nu = [f"parse: {e}"], 0
        res = {"how": how, "mode": mode, "blocks": nb, "units": nu, "mismatches": len(bad), "first": bad[:5]}
    else:
        def blocks(path):
            b, q, r = open(path, "rb").read(), 0, []
            while q < len(b):
                st, ln = struct.unpack_from("<BI", b, q)
                r.append((st, b[q + 5:q + 5 + ln]))
                q += 5 + ln
            return r
        P, N = blocks(sys.argv[3]), blocks(sys.argv[4])
        bad, nu, refused = [], 0, 0
        if len(P) != len(N):
            bad.append(f"block counts differ: {len(P)} vs {len(N)}")
        for i, ((sp, bp), (sn, bn)) in enumerate(zip(P, N)):
            if sp != sn:
                bad.append(f"block {i}: production status {sp}, native {sn}")
                continue
            if sp:
                refused += 1
                continue
            try:
                up, un = units(mode, bp, 1), units(mode, bn, 1)
                nu += len(up)
                bad += [f"block {i}: {x}" for x in compare_units(up, un)]
            except Exception as e:
                bad.append(f"block {i}: parse: {e}")
        res = {"how": how, "mode": mode, "blocks": len(P), "units": nu, "refused_both": refused,
               "mismatches": len(bad), "first": bad[:5]}
    print(json.dumps(res))
    sys.exit(1 if res["mismatches"] else 0)


if __name__ == "__main__":
    main()
