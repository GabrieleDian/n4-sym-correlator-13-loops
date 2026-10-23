"""T0.2 checkpoint cadence (`loop12_campaign/COORDINATOR_PLAN.md` section 6).

The knobs skip a `_save_ckpt` call when the state has not moved and not
enough wall has passed. They default to 0 = OFF, so the untouched path is
today's behaviour exactly.

These tests exist because the first cut shipped with two defects that a
four-sha gate could not see, both found by the 2026-09-15 audit:

  * EITHER KNOB ALONE WAS A SILENT NO-OP. The skip required both tests to
    say "not yet"; with the delta unset, `dd < 0` is never true, so the
    interval-only policy the plan describes skipped nothing while the
    artifact reported `min_interval_s: 2700, skipped: 0` -- which reads as
    "nothing was skippable" rather than "the knob did nothing".
  * THE COARSE PHASE. A batched sweep toggles `sweep` -> `sweep_mid` ->
    `sweep` every iteration, so forcing a save on every change of the raw
    phase string forced ~2 saves per sweep -- at L = 12 about 4 h and
    0.8 TB of exactly the writes cadence exists to avoid.

The shas are asserted too, but note what they do and do not prove: they are
the scientific contract and they catch a resume that lost or duplicated
records, and they CANNOT see how many saves were taken. The counts are what
test the policy.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LOOP = 8                      # seconds on a login node


def _have_data():
    return (ROOT / "data" / "f_graphs" / f"f_graph_{LOOP}.parquet").exists()


def _run(tmp_path, tag, env_extra):
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    env = dict(os.environ)
    env.pop("PYTHONOPTIMIZE", None)
    for k in list(env):
        if k.startswith(("BOOTSTRAP_RULES_CKPT_", "PIPELINE_")):
            env.pop(k)
    env.update({
        "BOOTSTRAP_RULES_OUT_DIR": str(out),
        "BOOTSTRAP_RULES_RECORDS_ROOT": str(tmp_path / "rec"),
        "BOOTSTRAP_RULES_ENGINE": env.get("BOOTSTRAP_RULES_ENGINE", "nauty"),
        "PYTHONHASHSEED": "0",
    })
    env.update(env_extra)
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "pipeline_prototype.py"),
         str(LOOP), "--procs=2", "--no-truth",
         f"--checkpoint={tmp_path / (tag + '.pkl')}", f"--out-tag={tag}"],
        cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return json.loads((out / f"prototype_L{LOOP}_{tag}.json").read_text())


SHAS = ("system_sha", "content_sha", "status_sha", "final_values_sha")


@pytest.mark.skipif(not _have_data(), reason="needs f_graph parquet")
def test_each_cadence_knob_works_alone_and_never_moves_a_sha(tmp_path):
    """Interval-only and delta-only must each skip something on their own.

    The regression this pins: with the other knob at its 0 default the skip
    test used to be unreachable, so an operator setting exactly one knob got
    silence instead of an effect.
    """
    off = _run(tmp_path, "cadoff", {})
    ival = _run(tmp_path, "cadival",
                {"BOOTSTRAP_RULES_CKPT_MIN_INTERVAL_S": "3600"})
    delt = _run(tmp_path, "caddelt",
                {"BOOTSTRAP_RULES_CKPT_MIN_DELTA": "0.95"})

    assert off["ckpt_cadence"]["skipped_this_invocation"] == 0, \
        "both knobs at 0 must be today's behaviour: never skip"
    assert ival["ckpt_cadence"]["skipped_this_invocation"] > 0, \
        "interval-only skipped nothing -- the knob is a no-op again"
    assert delt["ckpt_cadence"]["skipped_this_invocation"] > 0, \
        "delta-only skipped nothing -- the knob is a no-op again"

    for run in (ival, delt):
        for k in SHAS:
            assert run[k] == off[k], f"cadence moved {k}"
        assert run["fibres"] == off["fibres"]
        assert run["graphs"] == off["graphs"]
        # and it really did write fewer times than the ungated run
        assert (run["ckpt_cadence"]["written_this_invocation"]
                < off["ckpt_cadence"]["written_this_invocation"])


def test_sweep_mid_is_the_same_coarse_phase_as_sweep():
    """`sweep_mid` must not count as a phase transition against `sweep`.

    Treating them as different forced a save on both edges of every batched
    sweep iteration, which is the write cadence exists to avoid.
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "_pp", ROOT / "scripts" / "pipeline_prototype.py")
    mod = importlib.util.module_from_spec(spec)
    # the module runs a CLI in __main__ only; importing is safe
    spec.loader.exec_module(mod)
    coarse = mod._CKPT_COARSE_PHASE
    assert coarse.get("sweep_mid") == "sweep"
    assert coarse.get("r0", "r0") == "r0"
    assert coarse.get("det", "det") == "det"
    # Phase P's per-round saves are its documented recovery unit
    # ("a crash costs one round rather than the stage", the project notes), so
    # cadence must never skip them.
    assert "post_s" in mod._CKPT_NEVER_SKIP


@pytest.mark.parametrize("bad", ["-1", "nan", "inf"])
def test_a_nonsense_cadence_threshold_is_refused(bad, tmp_path):
    env = dict(os.environ)
    env["BOOTSTRAP_RULES_CKPT_MIN_INTERVAL_S"] = bad
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "pipeline_prototype.py"), "6"],
        cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode != 0
    assert "MIN_INTERVAL_S" in (r.stdout + r.stderr)
