#!/usr/bin/env python
"""The figures of scientific_log/fishnet_threading/ (PROBE-ONLY), in the 12-loop paper's style (arXiv:2503.15593:
its LaTeXiT figure sources -- dline / hrline / nline / bdot, tiles filled h-colour!50 at opacity 0.7 -- and the colours
of header_data.tex).

  fig_exception: (a) the l = 12 hexagon fishnet with the long diagonal (0,3) doubled (published -4 = A5 A5 A4);
                 (b) the l = 13 one with a long (1,4) and a doubled short (0,2) (computed 4 = A5 A5 A4 A4);
                 (c) the exception G: the long diagonals (0,3) and (1,4), crossing (prediction 4, computed 3);
                 (d) G's denominator with the other numerator pairing (0,4)(1,3) (not a fishnet; computed -2).
  fig_equation:  the smallest cusp equation of G, c(G) + c(A) + c(B) + c(Z) = 0, each member with the double
                 triangle that the pinch consumes (teal; the paper's hgline), its value in the computed vector below.

Every picture's f-graph is checked against its digest before it is drawn. Writes <out>/<name>.tex (standalone
sources) and, when pdflatex and pdftoppm are on PATH, <name>.pdf and <name>.png.

    BOOTSTRAP_RULES_ENGINE=nauty python scripts/fishnet_figures.py --evidence=<dir> --out=<dir>
"""
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from bootstrap_rules.canonical import cert_digest  # noqa: E402
from bootstrap_rules.graph import FGraph  # noqa: E402
from bootstrap_rules.highlights import highlight_orbits  # noqa: E402
from bootstrap_rules.pinch import pinch_double_triangle  # noqa: E402
from bootstrap_rules.sideways_embed import solid_rotation  # noqa: E402
from bootstrap_rules.symmetry import graph_key  # noqa: E402
from bootstrap_rules.unpinch import unpinch  # noqa: E402
from fishnet_threading import TIKZ_PREAMBLE, base_counts, tikz_picture  # noqa: E402

G = "60e77fd945086325e50a9176e5070669"

DOC = r"""\documentclass{article}
\usepackage{amsmath,amssymb,tikz,array}
%(preamble)s\tikzset{hgline/.style={hteal,line width=0.9pt,line cap=round,rounded corners=1pt}}
\tikzset{hdot/.style={fill=hblue,circle,minimum size=0.3*10,inner sep=0}}
\newcommand{\hr}[1]{{\color{hred}#1}}
\newcommand{\cb}[1]{{\color{hblue}#1}}
\newcommand{\cg}[1]{{\color{hgreen}#1}}
\newcommand{\ct}[1]{{\color{hteal}#1}}
\newcommand{\lab}[1]{\text{\footnotesize #1}}
\newsavebox{\figbox}
\begin{document}
\pagestyle{empty}
\begin{lrbox}{\figbox}
%(body)s
\end{lrbox}
\setlength{\pdfpagewidth}{\dimexpr\wd\figbox+8pt\relax}
\setlength{\pdfpageheight}{\dimexpr\ht\figbox+\dp\figbox+8pt\relax}
\setlength{\hoffset}{-1in}\setlength{\voffset}{-1in}
\setlength{\oddsidemargin}{4pt}\setlength{\topmargin}{4pt}
\setlength{\headheight}{0pt}\setlength{\headsep}{0pt}
\noindent\usebox{\figbox}
\end{document}
"""


def digest(fg):
    return cert_digest(graph_key(fg)[0]).hex()


def fishnet(adds, expect, **kw):
    mult = base_counts(6)
    for d in adds:
        mult[d] = mult.get(d, 0) + 1
    src, _ = tikz_picture(6, mult, rotate=60, expect=expect, **kw)
    return src


def fig_exception():
    a = fishnet([(0, 3), (0, 3)], "f87966b3950c")
    b = fishnet([(0, 2), (1, 4)], "c45a604ca7dc")
    c = fishnet([(0, 3), (1, 4)], G[:12])
    d = fishnet([(0, 3), (1, 4)], "2cc72845", numerators={(0, 4): 1, (1, 3): 1}, fill=False)   # G's other pairing
    return r"""\scalebox{1.5}{$\begin{array}{@{}c@{\qquad}c@{\qquad}c@{\qquad}c@{}}
\lab{(a) $\ell=12$} & \lab{(b) $\ell=13$} & \lab{(c) $\ell=13$} & \lab{(d) $\ell=13$}\\[2pt]
%s & %s & %s & %s\\[6pt]
\cb{A_5}\ct{A_5}\hr{A_4}={-}4 & \cb{A_5}\ct{A_5}\hr{A_4}\cg{A_4}=4 & \cb{A_5}\ct{A_5}\hr{A_4}\cg{A_4}=4 & \lab{not a fishnet}\\[1pt]
\lab{published: ${-}4$} & \lab{computed: $4$} & \lab{computed: $\mathbf{3}$} & \lab{computed: ${-}2$}
\end{array}$}""" % (a, b, c, d)


# ------------------------------------------------------------------ a general f-graph, Tutte-drawn

def faces_of(rot):
    """Faces of a rotation system (rot[v] = neighbours of v in cyclic order, 0-based)."""
    pos = [{w: k for k, w in enumerate(r)} for r in rot]
    seen, faces = set(), []
    for v in range(len(rot)):
        for w in rot[v]:
            if (v, w) in seen:
                continue
            f, cur = [], (v, w)
            while cur not in seen:
                seen.add(cur)
                x, y = cur
                f.append(x)
                cur = (y, rot[y][(pos[y][x] + 1) % len(rot[y])])
            faces.append(f)
    return faces


def tutte(n, rot, outer):
    xy = [(0.0, 0.0)] * n
    k = len(outer)
    for i, v in enumerate(outer):
        t = math.pi / 2 + 2 * math.pi * i / k
        xy[v] = (math.cos(t), math.sin(t))
    inner = [v for v in range(n) if v not in set(outer)]
    for _ in range(20000):
        delta = 0.0
        for v in inner:
            nx = sum(xy[w][0] for w in rot[v]) / len(rot[v])
            ny = sum(xy[w][1] for w in rot[v]) / len(rot[v])
            delta = max(delta, abs(nx - xy[v][0]) + abs(ny - xy[v][1]))
            xy[v] = (nx, ny)
        if delta < 1e-12:
            break
    return xy


def draw_fgraph(fg, dt=None, outer=None, mirror=False):
    """A planar f-graph as a tikzpicture: its solid embedding Tutte-drawn on the face `outer` (default the longest),
    the double triangle `dt` = ({u, v}, {w1, w2}) in teal with blue vertices, the numerators dotted hred chords."""
    rot = [[w - 1 for w in nb] for nb in solid_rotation(fg)]
    faces = faces_of(rot)
    if outer is None:
        outer = max(faces, key=len)
    xy = tutte(fg.n, rot, outer)
    if mirror:
        xy = [(-x, y) for x, y in xy]
    dte, dtv = set(), set()
    if dt is not None:
        (u, v), (w1, w2) = sorted(dt[0]), sorted(dt[1])
        dte = {tuple(sorted(e)) for e in [(u, v), (u, w1), (u, w2), (v, w1), (v, w2)]}
        dtv = {u, v, w1, w2}
    out = [r"\begin{tikzpicture}[baseline=-2.0pt,scale=1]"]
    out += [rf"\coordinate(v{v + 1})at({x:.3f},{y:.3f});" for v, (x, y) in enumerate(xy)]
    for (a, b), m in sorted(fg.adj.items()):
        if m > 0 and (a, b) not in dte:
            out.append(rf"\draw[dline](v{a})--(v{b});")
    for (a, b) in sorted(dte):
        out.append(rf"\draw[hgline](v{a})--(v{b});")
    for (a, b), m in sorted(fg.adj.items()):
        if m < 0:
            k = -m
            for j in range(k):
                bd = 12 if k == 1 else 8 * (2 * j - k + 1)
                out.append(rf"\draw[nline](v{a})to [bend {'left' if bd >= 0 else 'right'}={abs(bd)}](v{b});")
    for v in range(1, fg.n + 1):
        out.append(rf"\node[{'hdot' if v in dtv else 'bdot'}]at(v{v}){{}};")
    out.append(r"\end{tikzpicture}")
    return "\n".join(out)


def fig_equation(evidence):
    """G's smallest cusp equation, rebuilt: its double-triangle orbit whose fibre has four members."""
    data = json.load(open(Path(evidence) / "fishnets13.json"))["fgraphs"][G]
    adj = {tuple(k): v for k, v in data["adj"]}
    fg = FGraph(max(max(k) for k in adj), adj)
    local = json.load(open(Path(evidence) / "local_G.json"))
    eq = min(local["equations"], key=lambda e: len(e["members"]))
    values = {m["digest"]: m["value"] for m in eq["members"]}
    _, orbs = highlight_orbits(fg, "double_triangle")
    for orb in orbs:
        img = pinch_double_triangle(fg, orb.rep)
        fibre = unpinch(img.fg, img.apex, img.wings)
        members = {digest(c): (c, dt, w) for c, dt, _, w in fibre}
        if set(members) == set(values):
            break
    else:
        raise SystemExit("the four-member equation is not reproduced")
    order = [G] + sorted((d for d in members if d != G), key=lambda d: (values[d] == "0", d))
    names = {G: "G", order[1]: "A", order[2]: "B", order[3]: "Z"}
    pics, labels = [], []
    for d in order:
        c, dt, w = members[d]
        assert w == 1 and digest(c) == d
        outer = None
        if d == G:          # G on its frame, its only hexagonal face (its tiles are 3-, 4- and 5-gons)
            rot = [[x - 1 for x in nb] for nb in solid_rotation(c)]
            outer = next(f for f in faces_of(rot) if len(f) == 6)
        pics.append(draw_fgraph(c, dt, outer=outer))
        val = values[d]
        labels.append(r"\lab{$c(%s)=%s$%s}" % (names[d], val.replace("-", "{-}"),
                                                 "" if val != "0" else r" \,(absent)"))
    body = r"""\scalebox{1.5}{$\begin{array}{@{}c@{\;}c@{\;}c@{\;}c@{\;}c@{\;}c@{\;}c@{\;}c@{}}
%s & + & %s & + & %s & + & %s & = 0\\[4pt]
%s && %s && %s && %s &
\end{array}$}""" % (pics[0], pics[1], pics[2], pics[3], labels[0], labels[1], labels[2], labels[3])
    return body, {names[d]: {"digest": d, "value": values[d]} for d in order}


def write(out, name, body):
    tex = Path(out) / f"{name}.tex"
    tex.write_text(DOC % {"preamble": TIKZ_PREAMBLE, "body": body})
    if shutil.which("pdflatex") and shutil.which("pdftoppm"):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", tex.name], cwd=out, check=True,
                       stdout=subprocess.DEVNULL)
        subprocess.run(["pdftoppm", "-png", "-r", "220", "-singlefile", f"{name}.pdf", name], cwd=out, check=True)
        for ext in ("aux", "log"):
            (Path(out) / f"{name}.{ext}").unlink(missing_ok=True)


def main(argv):
    o = dict(x[2:].split("=", 1) for x in argv if x.startswith("--") and "=" in x)
    out = Path(o["out"])
    out.mkdir(parents=True, exist_ok=True)
    write(out, "fig_exception", fig_exception())
    body, members = fig_equation(o["evidence"])
    write(out, "fig_equation", body)
    print(json.dumps(members, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
