"""Parser tests anchored to the worked examples in docs/DATA_FORMAT.md
(walkthrough lines 173-186)."""

from fractions import Fraction

import pytest

from bootstrap_rules.fgraphs import (
    COEFF_DECODE,
    COEFF_DECODE_ALL,
    COEFF_DECODE_EXT,
    LETTER_TO_NODE,
    decode_coefficients,
    parse_dial,
    parse_numerator,
    parse_rotation,
)


def test_parse_numerator_worked_examples():
    # x[a,b]^2 x[c,e] x[d,f]
    assert parse_numerator("acd,bb,e,f") == {(1, 2): 2, (3, 5): 1, (4, 6): 1}
    # x[a,b] x[a,d] x[b,c] x[e,f]
    assert parse_numerator("abe,bd,c,f") == {(1, 2): 1, (1, 4): 1, (2, 3): 1, (5, 6): 1}
    # x[a,c] x[b,d]
    assert parse_numerator("ab,c,d") == {(1, 3): 1, (2, 4): 1}


def test_parse_numerator_trivial():
    assert parse_numerator("") == {}
    assert parse_numerator(" ") == {}


def test_parse_numerator_cube():
    # x[a,b]^3 x[c,d] (loop-5-style high multiplicity)
    assert parse_numerator("ac,bbb,d") == {(1, 2): 3, (3, 4): 1}


def test_parse_numerator_malformed():
    with pytest.raises(ValueError):
        parse_numerator("ab,c")  # 2 first-args but 1 partner field


def test_parse_dial_triangle():
    assert parse_dial("bc,ac,ab") == [(1, 2), (1, 3), (2, 3)]


def test_parse_rotation_walkthrough():
    # walkthrough: dial list starting "bced,..." = vertex a joined to b,c,e,d clockwise
    rot = parse_rotation("bced,adfc,abge,ahfb,acgi,bdhj,cjie,dijf,egjh,fhig")
    assert rot[0] == (2, 3, 5, 4)
    assert len(rot) == 10


def test_coeff_decode_spot_values():
    assert COEFF_DECODE["a"] == 1 and COEFF_DECODE["A"] == -1
    assert COEFF_DECODE["7"] == -42 and COEFF_DECODE["0"] == 0
    assert decode_coefficients("aA") == [Fraction(1), Fraction(-1)]


# gpu_rewrite GR-12 (GR12_PREREG.md section 1): the alphabet extension and the frozen packed table.

def test_packed_coeff_table_frozen():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import packed_input
    chars = packed_input.PACKED_COEFF_CHARS
    # the ranks every existing loop_*.pkl0 was written with: sorted(COEFF_DECODE) before GR-12
    assert chars == "!$'()*+-01234567ABCDEFGHIJKLMNOPQRSTUVWXYZ[]abcdefghijklmnopqrstuvwxyz"
    assert len(chars) == 70 and set(chars) == set(COEFF_DECODE)
    assert chars.index("0") == 8 and chars.index("a") == 44 and chars.index("A") == 16
    assert not set(chars) & set(COEFF_DECODE_EXT)


def test_coeff_decode_ext():
    assert len(COEFF_DECODE) == 70 and len(COEFF_DECODE_EXT) == 14
    assert COEFF_DECODE_ALL == {**COEFF_DECODE, **COEFF_DECODE_EXT}
    vals = sorted(COEFF_DECODE_EXT.values())
    assert vals == [Fraction(v) for v in ("-6", "-19/4", "-35/8", "-33/8", "-29/8", "-25/8", "-23/8",
                                         "29/8", "31/8", "35/8", "9/2", "19/4", "11/2", "6")]
    # sorted values on the characters in ASCII order
    assert [COEFF_DECODE_EXT[c] for c in sorted(COEFF_DECODE_EXT)] == vals
    assert not set("|;,%\"\\`0123456789") & set(COEFF_DECODE_EXT)
    # no value has two characters, and none of the 14 is already published
    assert len(set(COEFF_DECODE_ALL.values())) == len(COEFF_DECODE_ALL) == 84
    assert decode_coefficients("#}a") == [Fraction(-6), Fraction(6), Fraction(1)]


def test_letter_q():
    assert LETTER_TO_NODE["q"] == 17 and len(LETTER_TO_NODE) == 17
    assert parse_numerator("aq,q,b") == {(1, 17): 1, (2, 17): 1}
