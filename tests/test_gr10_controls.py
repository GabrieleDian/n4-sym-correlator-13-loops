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
