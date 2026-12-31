"""TikZ for the figures of the paper's anti-prism section (paper/figures/catalan.tex).

Every picture is drawn from the member graph itself (antiprism_system.member_graph): its fans, numerators, cut
points and belt segments are read off the f-graph, and each figure is checked before it is written -- the segments of
an alternating member contract to anti-prisms whose coefficients multiply to the member's coefficient, and a
non-alternating member has an odd segment and coefficient 0.

    python scripts/antiprism_figures.py <out.tex>
"""
import sys
from math import cos, radians, sin
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from bootstrap_rules.symmetry import graph_key  # noqa: E402
from antiprism_system import (A_of, antiprism_cert, apexes_and_fans, coeff, contract_to_segment,  # noqa: E402
                              member_graph, members, real_arcs)

SEG = ["sgA", "sgB", "sgC", "sgD", "sgE"]
R_OUT, R_IN = 1.0, 0.56


def ang(M, i):
    """vertex i of the 2M-cycle; the hub a = 0, b = 1 sits at the top"""
    n = 2 * M
    return 90 + 180 / n - 360 / n * i


def pt(M, i, rad=None):
    r = rad if rad is not None else (R_OUT if i % 2 == 0 else R_IN)
    t = radians(ang(M, i))
    return r * cos(t), r * sin(t)


def fmt(p):
    return f"({p[0]:.3f},{p[1]:.3f})"


def member(M, alpha, beta):
    """the member's drawing data, checked: (fg, a, b, i's, j's, segments [(s, t, size)], alternating, coefficient)"""
    fg = member_graph(M, alpha, beta)
    a, b, inner, outer = apexes_and_fans(M, alpha, beta)
    n = 2 * M
    pos = lambda v: (v - b) % n  # noqa: E731
    labs = [l for _, l in sorted([(pos(b), "b"), (pos(a), "a")] + [(pos(v), "a") for v in inner]
                                 + [(pos(v), "b") for v in outer])]
    alt = all(labs[k] != labs[k + 1] for k in range(len(labs) - 1))
    segs, prod = [], 1
    for s, t in real_arcs(M, fg, a, b):
        S, cert = contract_to_segment(M, fg, a, b, s, t)
        is_ap = len(S) % 2 == 0 and cert == antiprism_cert(len(S) // 2)
        segs.append((s, t, len(S), is_ap))
        prod *= A_of(len(S) // 2) if is_ap else 0
    c = coeff(alpha, beta)
    if alt != all(x[3] for x in segs) or alt != all(x[2] % 2 == 0 for x in segs) or c != (prod if alt else 0):
        raise SystemExit(f"REFUSED: member {alpha};{beta} does not decompose as the section states")
    return fg, a, b, inner, outer, segs, alt, c


def tikz_member(M, alpha, beta, scale=1.0, label=None):
    fg, a, b, inner, outer, segs, alt, c = member(M, alpha, beta)
    n = 2 * M
    L = [f"\\begin{{tikzpicture}}[baseline={{(0,0)}},scale={scale}]"]
    # the segments: each arc of the belt between consecutive cut points, drawn thick in its segment's colour
    # (grey for an odd segment of a non-alternating member)
    for k, (s, t, size, is_ap) in enumerate(segs):
        col = SEG[k % len(SEG)] if alt else ("sgOdd" if size % 2 else "sgEven")
        v = s
        while v != t:
            L.append(f"\\draw[{col},line width=2.6pt,line cap=round] {fmt(pt(M, v))}--{fmt(pt(M, (v + 1) % n))};")
            v = (v + 1) % n
    # the anti-prism's edges
    for i in range(n):
        for d in (1, 2):
            L.append(f"\\draw[den] {fmt(pt(M, i))}--{fmt(pt(M, (i + d) % n))};")
    # a's fan: outside its own (outer) M-gon, nested; b's fan: chords inside the inner M-gon
    for k, v in enumerate(sorted(inner, key=lambda v: (v - b) % n)):
        rr = R_OUT + 0.17 * (k + 1)
        a0, a1 = ang(M, a), ang(M, v)
        if a1 > a0:
            a1 -= 360
        L.append(f"\\draw[den,rounded corners=2pt] {fmt(pt(M, a))}--{fmt(pt(M, a, rr))} "
                 f"arc[start angle={a0:.2f},end angle={a1:.2f},radius={rr:.3f}]--{fmt(pt(M, v))};")
    for v in outer:
        L.append(f"\\draw[den] {fmt(pt(M, b))}--{fmt(pt(M, v))};")
    for v in outer:
        L.append(f"\\draw[num] {fmt(pt(M, a))}--{fmt(pt(M, v))};")
    for v in inner:
        L.append(f"\\draw[num] {fmt(pt(M, b))}--{fmt(pt(M, v))};")
    # vertices: the cut points of a's fan filled, of b's fan open
    acut, bcut = {a} | set(inner), {b} | set(outer)
    for i in range(n):
        p = fmt(pt(M, i))
        if i in acut:
            L.append(f"\\node[cuta] at {p} {{}};")
        elif i in bcut:
            L.append(f"\\node[cutb] at {p} {{}};")
        else:
            L.append(f"\\node[vtx] at {p} {{}};")
    if label:
        L.append(f"\\node[lab,left] at {fmt(pt(M, a, R_OUT + 0.02))} {{$a$}};")
        L.append(f"\\node[lab] at {fmt(pt(M, b, R_IN - 0.17))} {{$b$}};")
    L.append("\\end{tikzpicture}")
    return "\n".join(L), segs, alt, c


def tikz_antiprism(ell, col, scale=1.0):
    """the 2ell-point anti-prism, shaded in the colour of the segment it comes from"""
    n = 2 * ell
    # the inner m-gon well inside the outer one: its vertices at the same fraction of the outer sides' distance
    # from the centre as in the ten-point drawings (R_IN / (R_OUT cos(pi/5))), so the octahedron's inner
    # triangle does not reach the outer triangle's sides
    r_in = R_IN / cos(radians(36)) * cos(radians(180 / ell))
    p = lambda i: (lambda t, r: (r * cos(t), r * sin(t)))(radians(90 + 180 / n - 360 / n * i),  # noqa: E731
                                                          R_OUT if i % 2 == 0 else r_in)
    L = [f"\\begin{{tikzpicture}}[baseline={{(0,0)}},scale={scale}]"]
    for i in range(n):
        L.append(f"\\draw[{col},line width=2.6pt,line cap=round] {fmt(p(i))}--{fmt(p(i + 1))};")
    for i in range(n):
        for d in (1, 2):
            L.append(f"\\draw[den] {fmt(p(i))}--{fmt(p((i + d) % n))};")
    for i in range(n):
        L.append(f"\\node[vtx] at {fmt(p(i))} {{}};")
    L.append("\\end{tikzpicture}")
    return "\n".join(L)


def factors(segs, alt):
    if not alt:
        return "0"
    return "".join(f"\\textcolor{{{SEG[k % len(SEG)]}}}{{A_{{{size // 2}}}}}" for k, (_, _, size, _) in enumerate(segs))


def main(argv):
    if len(argv) != 1:
        raise SystemExit(__doc__)
    out = Path(argv[0])
    M = 5
    # the five members of the ten-point anti-prism's equation, with their weights
    system = [((3,), (3,), 1), ((1, 2), (1, 2), 1), ((1, 2), (2, 1), 2), ((2, 1), (2, 1), 1),
              ((1, 1, 1), (1, 1, 1), 1)]
    seen, total = set(), 0
    for al, be, w in system:
        d = graph_key(member_graph(M, al, be))[0]
        if d in seen:
            raise SystemExit("REFUSED: two panels draw one graph")
        seen.add(d)
        total += w * coeff(al, be)
    allm = {}
    for al, be, c in members(M):
        allm.setdefault(graph_key(member_graph(M, al, be))[0], []).append(c)
    if seen != set(allm) or [len(allm[graph_key(member_graph(M, al, be))[0]]) for al, be, _ in system] \
            != [w for _, _, w in system] or total != 0:
        raise SystemExit("REFUSED: the panels are not the whole ten-point equation with its weights")

    L = ["% Generated by scripts/antiprism_figures.py; do not edit by hand.",
         "% The anti-prism's cusp equation at ten points, and the belt decomposition of one member.",
         "\\definecolor{sgA}{rgb}{0.95,0.55,0.20}", "\\definecolor{sgB}{rgb}{0.90,0.45,0.70}",
         "\\definecolor{sgC}{rgb}{0.55,0.78,0.35}", "\\definecolor{sgD}{rgb}{0.75,0.55,0.85}",
         "\\definecolor{sgE}{rgb}{0.95,0.80,0.30}", "\\definecolor{sgOdd}{rgb}{0.55,0.55,0.55}",
         "\\definecolor{sgEven}{rgb}{0.85,0.85,0.85}",
         "\\tikzset{vtx/.style={circle,fill=black,inner sep=0.75pt},",
         "  cuta/.style={circle,fill=red,draw=red,inner sep=1.3pt},",
         "  cutb/.style={circle,fill=white,draw=red,line width=0.7pt,inner sep=1.1pt}}"]
    panels, labels = [], []
    for k, (al, be, w) in enumerate(system):
        tz, segs, alt, c = tikz_member(M, al, be, scale=0.98, label=(k == 0))
        panels.append((w, tz))
        labels.append(f"{factors(segs, alt)}={c}" if alt else "0")
    L.append("\\newcommand{\\figapsystem}{%")
    L.append("\\begin{tabular}{@{}c@{\\;}c@{\\;}c@{\\;}c@{\\;}c@{\\;}c@{\\;}c@{\\;}c@{\\;}c@{\\;}c@{}}")
    row = []
    for k, (w, tz) in enumerate(panels):
        if k:
            row.append("$+$" if w == 1 else f"$+\\,{w}$")
        row.append(tz)
    row.append("$=\\;0$")
    L.append(" &\n".join(row) + "\\\\[2pt]")
    lab = []
    for k, s in enumerate(labels):
        if k:
            lab.append("")
        lab.append(f"{{\\footnotesize ${s}$}}")
    lab.append("")
    L.append(" & ".join(lab))
    L.append("\\end{tabular}}")

    # the belt decomposition of (1,2);(1,2): three segments, each contracting to an anti-prism
    tz, segs, alt, c = tikz_member(M, (1, 2), (1, 2), scale=1.05, label=True)
    L.append("\\newcommand{\\figapcontract}{%")
    parts = [tz, "$\\longrightarrow$"]
    for k, (_, _, size, _) in enumerate(segs):
        if k:
            parts.append("$\\times$")
        parts.append(tikz_antiprism(size // 2, SEG[k % len(SEG)], scale=0.95))
    L.append("\\begin{tabular}{@{}" + "c@{\\;}" * (len(parts) - 1) + "c@{}}")
    L.append(" &\n".join(parts) + "\\\\[2pt]")
    lab = ["{\\footnotesize $c=-1$}", ""]
    for k, (_, _, size, _) in enumerate(segs):
        if k:
            lab.append("")
        lab.append(f"{{\\footnotesize $\\textcolor{{{SEG[k]}}}{{A_{{{size // 2}}}}}={A_of(size // 2)}$}}")
    L.append(" & ".join(lab))
    L.append("\\end{tabular}}")
    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out}: the ten-point equation (weights {[w for _, _, w in system]}, sum 0) and the "
          f"decomposition of (1,2);(1,2) into {[s[2] // 2 for s in segs]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
