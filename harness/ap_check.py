"""The results of ap_local.py and ap_inputs.py at eighteen points against the numbers of the paper (section 8 and appendix D).

    python ap_check.py <l14.json> <inputs.json>

Both programs must give A_9 = 132, all 494 members of the anti-prism's equation must have the coefficient of the closed
formula, and every count must be the paper's. Exit status 0 iff all of it holds.
"""
import json
import sys

FIVE = ["-42", "5", "0", "0", "0"]
RELATION = [["1", "2", "-48/5", "-1", "-1", "-3"]]


def solved_members(m):
    """the 42 members without a rung configuration: distinct, determined without contradiction, each equal to the formula"""
    it = m["items"]
    return ((m["unknown_at_round0"], m["agree"], m["disagree"], m["undetermined"]) == (42, 42, 0, 0)
            and len({x["digest"] for x in it}) == len(it) == 42
            and all(x["determined"] and x["contradictions"] == 0 and x["value"] == x["closed_form"] for x in it))


def checks(a, b):
    """{what: bool} for the two outputs"""
    st, r1 = a["round0_statuses"], a["rounds"][1]
    first, last = a["members_when_determined"], a["members"]
    return {
        "both programs solved": a["solved"] and a["bind_pass"] and b["pass"],
        "A_9 = 132 in both": a["A_M"] == {"determined": True, "value": "132"} and b["A_9"] == "132",
        "determined in the first step": a["determined_round"] == 1,
        "106 members inherit, 345 vanish, 42 unknown": st == {"inherit=closed form": 106, "zero": 345, "unknown": 42},
        "the 42 at the first step": solved_members(first),
        "the 42 at the second step": solved_members(last),
        "the same 42 values": [(x["digest"], x["value"]) for x in first["items"]]
        == [(x["digest"], x["value"]) for x in last["items"]],
        "no contradiction": not a["contradictions"] and not a["contradictions_B"],
        "first step: 2,706 equations, 21,243 graphs": (r1["cusp_equations"], r1["total_graphs"]) == (2706, 21243),
        "second step: 105,179 equations, 280,392 graphs": (a["cusp_equations"], a["graphs"]) == (105179, 280392),
        "the first step in both programs": b["first_step"] == {"members": 494, "opened": 149, "cusp_equations": 2706,
                                                               "graphs": 21243},
        "45,200 uses of the rung rule, 11,179 non-planar": [b["rung_rule"][k] for k in (
            "distinct", "single_member_cusp_equations", "non_planar")] == [45200, 45200, 11179],
        "16,570 thirteen-loop unknowns": b["thirteen_loop_unknowns"] == 16570,
        "the relation": b["elimination"]["relations_left"] == RELATION and b["elimination"]["is_the_paper_relation"],
        "the five values": [x["value"] for x in b["five"]] == FIVE and all(x["connectivity"] == 4 for x in b["five"]),
    }


def main(argv):
    if len(argv) != 2:
        raise SystemExit(__doc__)
    c = checks(*(json.load(open(f)) for f in argv))
    for k, v in c.items():
        print("ok  " if v else "FAIL", k)
    print("## THE PAPER'S NUMBERS:", "PASS" if all(c.values()) else "FAIL")
    return 0 if all(c.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
