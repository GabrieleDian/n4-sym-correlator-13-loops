"""The pre-image template of the inverse cusp rule (used by scripts/pipeline_prototype.py): at an image G and a cusp
(a, {w1, w2}), the apex a is split into u = a and a new vertex v = n + 1, with one unit of v's share on the first
A-port. The fibre is then enumerated from this template.

(From the constructive pipeline test of the method's development; only the template is used here.)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bootstrap_rules.sideways_gen import _e  # noqa: E402


def pull_template(G, a, w1, w2):
    """A (possibly non-planar) pre-image template of image G at cusp
    (a, {w1, w2}): apex split u = a, v = n+1, one unit of v-share on
    the first A-port."""
    from bootstrap_rules.graph import FGraph

    n = G.n + 1
    v = n
    adj = dict(G.adj)
    key = _e(w1, w2)
    m = adj.get(key, 0) - 1
    if m == 0:
        adj.pop(key, None)
    else:
        adj[key] = m
    ports = [x for x in range(1, G.n + 1) if x not in (a, w1, w2)]
    apex = next(x for x in ports if G.adj.get(_e(a, x), 0) == 1)
    # move one unit a->x* onto v
    adj.pop(_e(a, apex))
    adj[_e(v, apex)] = 1
    for e in ((a, v), (v, w1), (v, w2)):
        adj[_e(*e)] = 1
    return FGraph(n, adj), a, v
