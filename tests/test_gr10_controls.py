"""harness/gr10_check.py control_consistent, which both GR-10 judges apply to the 9- and 10-loop controls: the shipped
reports pass, and a report whose summary is not its items' is refused. No data needed."""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))
from gr10_check import control_consistent                                 # noqa: E402


@pytest.mark.parametrize("L", [9, 10])
def test_the_shipped_controls_are_consistent(L):
    assert control_consistent(json.loads((ROOT / "reference" / "gr10" / f"c{L}.json").read_text()))


def _truncated(j):
    j["items"] = j["items"][:-1]


def _empty(j):
    j["items"] = []


def _duplicated(j):
    j["items"][1] = j["items"][0]


def _an_item_wrong(j):
    j["items"][0]["correct"] = False


def _a_value_wrong(j):
    j["items"][1]["s_S"]["value"] = "999"                 # the flags and the summary unchanged


def _a_value_wrong_B(j):
    j["items"][1]["s_S_B"]["value"] = "999"


@pytest.mark.parametrize("mutate", [_truncated, _empty, _duplicated, _an_item_wrong, _a_value_wrong, _a_value_wrong_B],
                         ids=lambda f: f.__name__.strip("_"))
def test_a_summary_that_is_not_its_items_is_refused(mutate):
    j = copy.deepcopy(json.loads((ROOT / "reference" / "gr10" / "c9.json").read_text()))
    mutate(j)
    assert not control_consistent(j)


def _mut_judge(tmp_path, change):
    """GR-10's mutation gate on the shipped nine-loop control and its mutant, with the mutant's target item changed."""
    import gr10_check as G
    c = json.loads((ROOT / "reference" / "gr10" / "c9.json").read_text())
    mm = json.loads((ROOT / "reference" / "gr10" / "c9m.json").read_text())
    first = next(x for x in c["items"] if x["s_S"]["determined"])
    change(next(x for x in mm["items"] if x["seed"] == first["seed"]), first)
    (tmp_path / "c9.json").write_text(json.dumps(c))
    (tmp_path / "c9m.json").write_text(json.dumps(mm))
    return G.mutation_caught(str(tmp_path))


def test_the_shipped_mutant_is_caught(tmp_path):
    assert _mut_judge(tmp_path, lambda t, f: None)


def test_a_mutant_that_changes_nothing_is_not_caught(tmp_path):
    def unchanged(t, f):                          # the truth again, labelled O2 with no contradiction
        t.update(outcome="O2", contradictions=[], s_S={"determined": True, "value": f["truth"]})
    assert not _mut_judge(tmp_path, unchanged)

    def respelled(t, f):                          # the same value, written 1/1
        t.update(outcome="O1", contradictions=[], s_S={"determined": True, "value": f"{f['truth']}/1"})
    assert not _mut_judge(tmp_path, respelled)
