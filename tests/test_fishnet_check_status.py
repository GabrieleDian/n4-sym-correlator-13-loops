"""scripts/fishnet_threading.py check's exit status: 0 iff the disagreements with the generalized Catalan prediction
are exactly the expected ones (the paper's G at 13 loops) and every f-graph has a coefficient. The coefficients are
given directly (Truth.coeff). No data needed."""
import json
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import fishnet_threading as FT                                            # noqa: E402

ADJ = [[[1, 2], 1], [[1, 3], 1], [[2, 3], 1]]


def run(tmp_path, monkeypatch, truth, **opts):
    data = {"fgraphs": {d: {"loop": 13, "adj": ADJ, "constructions": [{"prediction": p}]} for d, p in
                        (("aa" * 16, "4"), ("bb" * 16, "1"))}}
    (tmp_path / "in.json").write_text(json.dumps(data))
    vals = iter(truth)
    monkeypatch.setattr(FT.Truth, "coeff", lambda self, fg: (next(vals), "test"))
    return FT.cmd_check({"in": str(tmp_path / "in.json"), "out": str(tmp_path / "out.json"), **opts})


@pytest.mark.parametrize("truth, opts, rc", [
    ([Fraction(3), Fraction(1)], {"expect-disagree": "aaaa"}, 0),    # G disagrees, as expected
    ([Fraction(3), Fraction(1)], {}, 1),                             # an unexpected disagreement
    ([Fraction(4), Fraction(1)], {"expect-disagree": "aaaa"}, 1),    # the expected one did not happen
    ([Fraction(3), Fraction(2)], {"expect-disagree": "aaaa"}, 1),    # a second one
    ([Fraction(3), None], {"expect-disagree": "aaaa"}, 1),           # a missing coefficient
    ([Fraction(3), None], {"expect-disagree": "aaaa", "allow-no-data": ""}, 0),
    ([Fraction(3), Fraction(2)], {"expect-disagree": "aa,aaaa"}, 1),  # two prefixes of one disagreement
    ([Fraction(3), Fraction(2)], {"expect-disagree": "aa,bb"}, 0),
], ids=["expected", "unexpected", "absent", "second", "no-data", "no-data-allowed", "overlapping", "both"])
def test_the_check_exits_nonzero_unless_the_disagreements_are_the_expected_ones(tmp_path, monkeypatch, truth, opts, rc):
    assert run(tmp_path, monkeypatch, truth, **opts) == rc
