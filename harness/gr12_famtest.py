"""gpu_rewrite GR-12 Amendment 3: famcheck's self-test (its positive control). compare_prefix on a synthetic prefix
whose digests end in one or two 0x00 (and ones that do not, one with an embedded NUL and a high byte): every member
present found at its character, a wrong character counted differs, an absent nonzero member missing (one ending in
NUL, one above every record), a zero member absent or present (one ending in NUL), and an empty prefix. The counts of
the members ending in NUL are checked apart. Only compare_prefix is exercised: load_family, the prefix split and the
verdict are pinned by the L = 13 re-run's numbers.

    python gr12_famtest.py --work=<empty dir>
Exit 0 iff the counts are the expected ones.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gr12_export import REC, compare_prefix  # noqa: E402


def main(argv):
    o = dict(a[2:].split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    w = o["work"]
    os.makedirs(os.path.join(w, "ours"), exist_ok=False)
    os.makedirs(os.path.join(w, "truth"), exist_ok=False)
    d0 = bytes([7] * 15 + [0])          # ends in one NUL
    d1 = bytes([7] * 14 + [0, 0])       # ends in two (after stripping, a prefix of d0, itself a prefix of d2)
    d2 = bytes([7] * 15 + [9])          # ends in none
    d3 = bytes([7] * 15 + [5])          # a zero member, absent
    d4 = bytes([7] * 14 + [3, 0])       # a nonzero member, absent, ending in NUL
    d5 = bytes([7] * 13 + [1, 0, 0])    # a zero member, PRESENT, ending in NUL: must be zero_present
    d6 = bytes([7, 0, 255] + [0] * 13)  # an embedded NUL and a high byte, present
    d7 = bytes([7] + [255] * 15)        # above every record, absent: the i == len(ours) branch
    recs = np.array([(d0, b"a"), (d1, b"b"), (d2, b"c"), (d5, b"d"), (d6, b"e")], dtype=REC)
    for k in ("ours", "truth"):
        recs.tofile(os.path.join(w, k, "p007.bin"))
        np.array([], dtype=REC).tofile(os.path.join(w, k, "p008.bin"))
    fam = [(d0, b"a"), (d1, b"z"), (d2, b"c"), (d3, None), (d4, b"a"), (d5, None), (d6, b"e"), (d7, b"a")]
    _, res, ex, fres, nres = compare_prefix((w, 7, fam))
    want = {"equal": 3, "differs": 1, "zero_absent": 1, "zero_present": 1, "missing": 2}
    want_nul = {"equal": 2, "differs": 1, "zero_present": 1, "missing": 1}
    # an empty prefix: every member absent
    _, res8, _, fres8, nres8 = compare_prefix((w, 8, [(d0, b"a"), (d3, None)]))
    want8 = {"missing": 1, "zero_absent": 1}
    got, gotn, got8 = dict(fres), dict(nres), dict(fres8)
    print({"A": dict(res), "famcheck": got, "famcheck_nul": gotn, "empty_prefix": got8,
           "want": want, "want_nul": want_nul, "want_empty": want8})
    ok = (got == want and gotn == want_nul and got8 == want8 and res["ours"] == 5 and res8["ours"] == 0
          and not res.get("multiset_differs") and not res8.get("multiset_differs"))
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
