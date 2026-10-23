"""WS-D out-of-core generation must reproduce the in-RAM systems exactly
(keys-erased comparison, PLAN.md §6.2) and be sharding-invariant."""

from collections import Counter

import pytest

from bootstrap_rules.datasets import load_loop
from bootstrap_rules.outofcore import generate_pair, read_store
from bootstrap_rules.rules.cusp import cusp_equations
from bootstrap_rules.rules.triangle import triangle_equations


def cusp_sig(eqs):
    return Counter(
        (tuple(sorted((i, c.numerator, c.denominator)
                      for i, c in eq.lhs.items())), eq.rhs)
        for eq in eqs
    )


def tri_sig(eqs):
    return Counter(
        (tuple(sorted((i, c.numerator, c.denominator)
                      for i, c in eq.lhs.items())),
         tuple(sorted((j, c.numerator, c.denominator)
                      for j, c in eq.rhs.items())))
        for eq in eqs
    )


def test_store_shards_numeric_order(tmp_path):
    """Lexicographic sorting breaks at shard 10000; store_shards must not."""
    from bootstrap_rules.outofcore import store_shards

    for i in (10000, 1, 9999):
        (tmp_path / f"shard_{i:06d}.parquet").touch()
    assert [p.name for p in store_shards(tmp_path)] == [
        "shard_000001.parquet", "shard_009999.parquet", "shard_010000.parquet"]


try:
    import pynauty  # noqa: F401

    HAVE_NAUTY = True
except ImportError:
    HAVE_NAUTY = False


@pytest.mark.parametrize("L", [5, 6])
def test_outofcore_matches_inram(L, tmp_path):
    dL, dLm1 = load_loop(L), load_loop(L - 1)
    for rule, gen, sig in (("cusp", cusp_equations, cusp_sig),
                           ("triangle", triangle_equations, tri_sig)):
        ref = sig(gen(dL, dLm1))
        # target 1 forces heavy-row splitting (every multi-numerator row is
        # numerator-sliced); 3 gives many small shards; 500 one big shard
        for target in (1, 3, 500):
            out = tmp_path / f"{rule}_{L}_{target}"
            generate_pair(rule, L, tmp_path / "spills", out, processes=2,
                          target_fgraphs=target, progress=False)
            assert sig(read_store(out, rule)) == ref, \
                f"{rule} {L}->{L - 1} target={target}"


@pytest.mark.skipif(not HAVE_NAUTY, reason="pynauty not installed")
@pytest.mark.parametrize("rule", ["cusp", "triangle"])
def test_outofcore_nauty_engine_matches(rule, tmp_path):
    """The campaign engine must reproduce the pure-engine system exactly
    (keys-erased): engine choice is invisible at the system level."""
    L = 6
    dL, dLm1 = load_loop(L), load_loop(L - 1)
    gen, sig = ((cusp_equations, cusp_sig) if rule == "cusp"
                else (triangle_equations, tri_sig))
    ref = sig(gen(dL, dLm1))
    out = tmp_path / f"{rule}_nauty"
    generate_pair(rule, L, tmp_path / "spills", out, processes=2,
                  target_fgraphs=10, engine="nauty", progress=False)
    assert sig(read_store(out, rule)) == ref
