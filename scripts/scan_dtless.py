"""Census of DT-less (cusp-invisible) f-graphs at loop L: no double-triangle
highlight orbit at all. These are isolated in the exchange meta-graph by
definition (the loop-8 anti-prism is the known first example).

Usage: python scripts/scan_dtless.py <L> [...]
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bootstrap_rules.datasets import load_loop
from bootstrap_rules.highlights import raw_double_triangles


def main(L):
    t0 = time.time()
    dL = load_loop(L)
    out = []
    for i, fg in enumerate(dL.fgraphs):
        if not raw_double_triangles(fg):
            out.append(i)
        if (i + 1) % 5000 == 0:
            print(f"  {i+1}/{len(dL)}, {len(out)} DT-less, "
                  f"{time.time()-t0:.0f}s", flush=True)
    print(f"L={L}: {len(out)} DT-less graphs of {len(dL)} "
          f"({time.time()-t0:.0f}s)")
    for i in out:
        fg = dL.fgraphs[i]
        nu = sum(-m for m in fg.adj.values() if m < 0)
        print(f"  idx {i}: c={dL.coeffs[i]}, nu={nu}")


if __name__ == "__main__":
    for a in sys.argv[1:]:
        main(int(a))
