"""
OCR-side regressions. The strings below are what EasyOCR *actually returned* for electricity
problems (its English model has no glyphs for Ω or µ, so it invents Q / 0 / O / HC / NC ...).
"""
import random

import numpy as np
import pytest

import solver as sol


def solve(text):
    return sol.solve_problem(text, 0.0, random.Random(1))


# (text as read by EasyOCR, expected unknown, expected value)
REAL_OCR = [
    ("A 12 V battery is connected across a 4 Q resistor; \nFind the current;", "I", 3),
    ("A 12 V battery is connected across a 4 0 resistor: \nFind the current:", "I", 3),
    ("A resistor of 20 Q2 carries a current of 0.5 A. \nFind the voltage across it:", "V", 10),
    ("A current of 2 mA flows through \na 3 kQ2 resistor; \nFind the voltage across it;", "V", 6),
    ("A current of 2 mA flows through a 3 k resistor \nFind the voltage across it:", "V", 6),
    ("current of 2 MA flows through 0 3 kQ resistor: \nFind the voltoge across it,", "V", 6),
    ("A 9 V battery is connected to a 3 kO resistor \nFind the current", "I", 0.003),
    ("A 240 V supply is across a 60 0 heater: \nWhat curent flows?", "I", 4),
    ("Two charges of 2 HC and 3 HC are 0.5 m apart; \nFind the force between them.", "F", 0.21576),
    ("Two Point charges 0f 4 HC and 6 UC are placed 0 2 m apart / Calculate the electrostatic force", "F", 5.394),
    ("What is the electric potential at 0 5 m from & 3 UC charge?", "V", 53940),
    ("A force 0f 0 04 N acts on a 2 HC charge: / Find the electric held", "E", 20000),
    ("A 100 V supply is across plates 0,02 m apart / Find the electric held:", "E", 5000),
    ("A force 0f 6 Nacts on & charge of 2 € \nFind the electric feld:", "E", 3),
    ("Two charges of 1 HC each are 3 cm apart. / Calculate the force between them_", "F", 9.989),
]


@pytest.mark.parametrize("text,unknown,value", REAL_OCR)
def test_real_easyocr_output_is_solved(text, unknown, value):
    r = solve(text)
    assert r["target"]["variable"] == unknown
    assert r["correct_answer"] == pytest.approx(value, rel=0.01)


@pytest.mark.parametrize("raw,expected", [
    ("a 4 Q resistor", "a 4 Ω resistor"),
    ("a 3 kQ2 resistor", "a 3 kΩ resistor"),
    ("a 4O resistor", "a 4 Ω resistor"),
    ("a 3 k resistor", "a 3 kΩ resistor"),
    ("resistor of 4 Q.", "resistor of 4 Ω."),
    ("2 HC and 3 NC", "2 µC and 3 µC"),
    ("2 MA flows", "2 mA flows"),
    ("charge of 2 €", "charge of 2 C"),
    ("0 04 N", "0.04 N"),
    ("acts 0n a body 0f 5 kg", "acts on a body of 5 kg"),
    ("across 0 4 Q resistor", "across 0 4 Ω resistor"),      # that 0 is an "a", not a decimal point
    ("through 0 3 kQ resistor", "through 0 3 kΩ resistor"),
    # things that must NOT be touched
    ("a 40 resistor", "a 40 resistor"),
    ("3 resistors in a circuit", "3 resistors in a circuit"),
    ("u = 0m/s and v = 0 m/s", "u = 0m/s and v = 0 m/s"),
    ("Q2 = 5 C", "Q2 = 5 C"),
    ("from 0 to 2 m", "from 0 to 2 m"),
])
def test_electrical_normalisation(raw, expected):
    assert sol.normalize_ocr_text(raw) == expected


def test_each_means_both():
    qs = sol.parse_problem("Two resistors of 4 ohm each are used").quantities
    assert [(q.kind, q.value) for q in qs] == [("resistance", 4), ("resistance", 4)]


def test_lowercase_v_and_a_only_inside_circuit_problems():
    assert [q.kind for q in sol.parse_problem("A battery of 12 v drives 3 a through a resistor").quantities] \
        == ["potential", "current"]
    assert sol.parse_problem("There are 5 a of them in 3 v").quantities == []


def test_garbled_target_words_are_repaired():
    t = sol.detect_target("Find the electric held")
    assert (t.kind, t.hint) == ("efield", None)
    assert sol.detect_target("Calculate the curtent in the wire").kind == "current"


def test_number_display_is_compact():
    assert sol._fmt(4e-6) == "4e-6" and sol._fmt(1.5e8) == "1.5e8" and sol._fmt(0.04) == "0.04"


# ---------------------------------------------------------------- reading order & pass choice
def box(x, y, w=40, h=20):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


class FakeReader:
    """Returns EasyOCR-style (bbox, text, confidence) results; a different list per call."""
    def __init__(self, *results):
        self.results, self.calls = list(results), 0

    def readtext(self, image, detail=1):
        out = self.results[min(self.calls, len(self.results) - 1)]
        self.calls += 1
        return out


GRAY = np.full((50, 50), 255, np.uint8)


def test_stray_unit_box_is_put_back_next_to_its_number():
    # EasyOCR emitted the "HC" boxes last; their positions say they belong on line 1
    reader = FakeReader([
        (box(0, 0), "Two charges of 2", 0.9), (box(150, 2), "and 3", 0.9), (box(300, 1), "are 0.5 m apart", 0.9),
        (box(0, 40), "Find the force", 0.9),
        (box(100, 1), "HC", 0.8), (box(215, 3), "HC", 0.8),
    ])
    assert sol._read_lines(reader, GRAY) == "Two charges of 2 HC and 3 HC are 0.5 m apart\nFind the force"


def test_better_pass_wins(monkeypatch):
    good = [(box(0, 0), "A 12 V battery across a 4 Q resistor.", 0.9), (box(0, 40), "Find the current.", 0.9)]
    bad = [(box(0, 0), "A 12 V battery across a resistor.", 0.9), (box(0, 40), "Find the current.", 0.9)]
    reader = FakeReader(bad, good)                  # first pass (gray) fails, second (binary) works
    monkeypatch.setattr(sol, "_get_reader", lambda: reader)
    assert "4 Q" in sol.ocr_text_from_image((GRAY, GRAY))
    assert reader.calls == 2
    reader = FakeReader(good, bad)                  # first pass already solvable -> no second OCR run
    monkeypatch.setattr(sol, "_get_reader", lambda: reader)
    assert "4 Q" in sol.ocr_text_from_image((GRAY, GRAY))
    assert reader.calls == 1


def test_unsolvable_passes_return_the_richest_text(monkeypatch):
    few = [(box(0, 0), "A 12 V battery", 0.9)]
    more = [(box(0, 0), "A 12 V battery and 3 A", 0.9)]
    reader = FakeReader(few, more)
    monkeypatch.setattr(sol, "_get_reader", lambda: reader)
    assert sol.ocr_text_from_image((GRAY, GRAY)) == "A 12 V battery and 3 A"


def test_guessed_decimal_point_is_flagged():
    parsed = sol.parse_problem("acts on a body 0 5 m from the wall")
    assert parsed.warnings and "0.5" in parsed.warnings[0]
    assert sol.describe_understood(parsed)[0].startswith("⚠")
    assert sol.parse_problem("a plain 4 m rod").warnings == []
    assert sol.parse_problem("across 0 4 Q resistor").warnings == []
