import math
import random

import pytest

import Bind_Values as bv
import Unit_Formulas as uf
import solver as sol

CAR = "A car starts from rest and accelerates at 2 m/s^2 for 5 s. "


def solve(text, answer=0.0, seed=1):
    return sol.solve_problem(text, answer, random.Random(seed))


# ------------------------------------------------------------------ units
@pytest.mark.parametrize("text,kind,scale", [
    ("m/s", "velocity", 1), ("m/s2", "acceleration", 1), ("m/s^2", "acceleration", 1),
    ("m/s²", "acceleration", 1), ("ms-2", "acceleration", 1), ("km/h", "velocity", 1 / 3.6),
    ("kmph", "velocity", 1 / 3.6), ("cm", "length", 0.01), ("kg", "mass", 1), ("g", "mass", 1e-3),
    ("µC", "charge", 1e-6), ("uC", "charge", 1e-6), ("mA", "current", 1e-3), ("kΩ", "resistance", 1e3),
    ("ohm", "resistance", 1), ("N", "force", 1), ("kgm/s^2", "force", 1), ("min", "time", 60),
    ("hours", "time", 3600), ("meters", "length", 1), ("V", "potential", 1), ("N/C", "efield", 1),
    ("kJ", "energy", 1e3), ("W", "power", 1),
])
def test_unit_parsing(text, kind, scale):
    got = uf.unit_kind(text)
    assert got is not None and got[0] == kind and got[1] == pytest.approx(scale)


@pytest.mark.parametrize("text", ["in", "at", "cars", "and", "a", "v", "the", "", "m/", "xyz"])
def test_words_are_not_units(text):
    assert uf.unit_kind(text) is None


# ------------------------------------------------------------------ OCR cleanup
@pytest.mark.parametrize("raw,expected", [
    ("t = 5s", "t = 5s"),                # the old code turned this into 55
    ("I = 3 A", "I = 3 A"),              # a label, not a digit
    ("l0 m/s", "10 m/s"),
    ("1O0 m", "100 m"),
    ("10 mls", "10 m/s"),
    ("3 x 10^8 m/s", "3e8 m/s"),
    ("a = 2 m/s?", "a = 2 m/s^2"),
    ("2 m/s²", "2 m/s^2"),
])
def test_ocr_normalisation(raw, expected):
    assert sol.normalize_ocr_text(raw) == expected


def test_parse_terse_input():
    qs = sol.parse_problem("u=0 m/s, t=5 s, s=100 m").quantities
    assert [(q.label, q.kind, q.value) for q in qs] == [
        ("u", "velocity", 0), ("t", "time", 5), ("s", "length", 100)]


def test_parse_conversions_and_ignored_words():
    qs = sol.parse_problem("2 cars travel 36 km/h for 5 minutes and 1,000 m").quantities
    assert [(q.kind, round(q.value, 6)) for q in qs] == [("velocity", 10), ("time", 300), ("length", 1000)]
    assert sol.parse_problem("a rod of 1,5 m").quantities[0].value == 1.5
    assert sol.parse_problem("a speed of 3 x 10^8 m/s").quantities[0].value == 3e8


@pytest.mark.parametrize("text,kind,hint", [
    ("Find the final velocity of the car", "velocity", "final"),
    ("How long does it take?", "time", None),
    ("What is the current in the wire?", "current", None),
    ("Calculate the kinetic energy", "energy", "kinetic"),
    ("Find the electric field strength", "efield", None),
    ("Find the image distance.", "length", "image"),
])
def test_target_detection(text, kind, hint):
    t = sol.detect_target(text)
    assert (t.kind, t.hint) == (kind, hint)


# ------------------------------------------------------------------ solving
@pytest.mark.parametrize("text,unknown,value,equation", [
    (CAR + "Find the final velocity.", "v", 10, "v = u + at"),
    (CAR + "Find the distance.", "s", 25, "s = ut + ½at²"),
    ("u=0 m/s, t=5 s, s=100 m", "a", 8, "s = ut + ½at²"),
    ("Find v: u=0 m/s, a=2 m/s^2, s=100 m", "v", 20, "v² − u² = 2as"),
    ("Find t. u=0 m/s a=2 m/s^2 s=100 m", "t", 10, "s = ut + ½at²"),
    ("A car moving at 36 km/h accelerates at 2 m/s^2 for 5 s. What is the final speed?", "v", 20, "v = u + at"),
    ("A car starting from rest reaches 20 m/s in 100 m. What is the acceleration?", "a", 2, "v² − u² = 2as"),
    ("A force of 10 N acts on a 2 kg mass. Find the acceleration.", "a", 5, "F = ma"),
    ("Find the weight of a 5 kg mass.", "W", 49, "W = mg"),
    ("A 2 kg ball moves at 3 m/s. Find its kinetic energy.", "KE", 9, "KE = ½mv²"),
    ("A 5 kg object is lifted 2 m. Find its potential energy.", "PE", 98, "PE = mgh"),
    ("A 60 W bulb runs for 10 s. How much energy does it use?", "W", 600, "P = W/t"),
    ("A 12 V battery is connected across a 4 ohm resistor. Find the current.", "I", 3, "V = IR"),
    ("Two charges of 2 µC and 3 µC are 0.5 m apart. Find the force between them.", "F", 0.21576, "F = kq₁q₂/r²"),
    ("Find the electric field if a force of 6 N acts on a 2 C charge.", "E", 3, "E = F/q"),
    ("An object is 30 cm from a lens of focal length 10 cm. Find the image distance.", "v", 15, "1/f = 1/v + 1/u"),
    ("An object is 20 cm from a lens and its image forms 60 cm from the lens. Find the magnification.", "M", 3, "M = v/u"),
    ("Two masses of 5.0e3 kg and 4e3 kg are 2 m apart. Find the gravitational force.", "F", 6.67e-11 * 5e3 * 4e3 / 4, "F = Gm₁m₂/r²"),
])
def test_engine_solves(text, unknown, value, equation):
    r = solve(text, value)
    assert r["target"]["variable"] == unknown
    assert r["equation_used"] == equation
    assert r["correct_answer"] == pytest.approx(value, rel=1e-3)
    assert r["is_correct"]


def test_two_valid_roots_both_accepted():
    text = "u=10 m/s, a=-2 m/s^2, s=24 m. Find t."
    first = solve(text, 4)
    assert first["is_correct"] and first["other_solutions"] == [6.0]
    assert solve(text, 6)["is_correct"]


def test_assumption_is_reported_when_question_is_ambiguous():
    r = solve("u=0 m/s, a=2 m/s^2, t=5 s")
    assert r["note"] and r["alternatives"]


@pytest.mark.parametrize("text", [
    "Find v: u=0 m/s, a=-2 m/s^2, s=100 m",     # v^2 < 0
    "Find t. u=0 m/s, a=0 m/s^2, s=100 m",      # impossible
    "A 5 kg ball. How fast?",                   # not enough information
    "Hello world, no numbers",
])
def test_unsolvable_problems_fail_cleanly(text):
    with pytest.raises(sol.ProblemError):
        solve(text)


def test_initial_and_final_words_pick_the_right_role():
    r = solve("A car speeds up from 5 m/s to a final speed of 25 m/s in 4 s. Find the acceleration.", 5)
    assert r["target"]["variable"] == "a" and r["correct_answer"] == pytest.approx(5)


# ------------------------------------------------------------------ diagnosis
@pytest.mark.parametrize("answer,etype,tag", [
    (25, "Correct", ""),
    (24, "Correct", ""),                        # inside 5 %
    (50, "Calculation Error", "formula_slip"),  # forgot the 1/2
    (-25, "Calculation Error", "sign_error"),
    (250, "Unit Error", "power_of_ten_+1"),
    (0.25, "Unit Error", "power_of_ten_-2"),
    (12.5, "Calculation Error", "dropped_factor_2"),
    (5, "Conceptual Error", "formula_slip"),    # did not square t
    (625, "Conceptual Error", "forgot_square_root"),
    (0.04, "Conceptual Error", "reciprocal"),
    (26.5, "Calculation Error", "arithmetic"),  # close, but outside tolerance
    (1000, "Conceptual Error", "far_off"),
])
def test_diagnosis_distance(answer, etype, tag):
    r = solve(CAR + "Find the distance.", answer)
    assert r["error_type"] == etype
    assert r["mistake_tag"] == tag


def test_formula_specific_messages():
    assert "½" in solve(CAR + "Find the distance.", 50)["diagnosis"]
    assert "square the distance" in solve("Two charges of 2 µC and 3 µC are 0.5 m apart. Find the force.", 0.108)["diagnosis"]
    assert "½" in solve("A 2 kg ball moves at 3 m/s. Find its kinetic energy.", 18)["diagnosis"]
    assert "square root" in solve("Find v: u=0 m/s, a=2 m/s^2, s=100 m", 400)["diagnosis"]
    assert "the 2" in solve("Find v: u=0 m/s, a=2 m/s^2, s=100 m", math.sqrt(200))["diagnosis"]


def test_unit_conversion_slips():
    base = "A car moving at 36 km/h accelerates at 2 m/s^2 for 5 s. What is the final speed?"
    assert solve(base, 72)["is_correct"]                       # answered in km/h: valid
    r = solve(base, 20 / 3.6)                                   # divided by 3.6 once too often
    assert r["error_type"] == "Unit Error" and r["mistake_tag"] == "time_speed_conversion"


def test_answer_in_cm_or_metres_both_accepted():
    q = "An object is 30 cm from a lens of focal length 10 cm. Find the image distance."
    assert solve(q, 15)["answer_unit"] == "cm"
    assert solve(q, 15)["is_correct"] and solve(q, 0.15)["is_correct"]
    assert solve(q, 1.5)["error_type"] == "Unit Error"


def test_zero_answer_is_handled():                       # old classifier could never mark 0 as correct
    q = "A 5 kg mass has an acceleration of 0 m/s^2. Find the force."
    assert solve(q, 0)["is_correct"]
    assert not solve(q, 5)["is_correct"]
    assert solve(q, 5)["error_percentage"] == 100.0


def test_classify_error_backwards_compatible():
    assert sol.classify_error(10, 10.2) == "Correct"
    assert sol.classify_error(10, 100) == "Unit Error"
    assert sol.classify_error(10, 13) == "Calculation Error"
    assert sol.classify_error(10, 1000.5) == "Unit Error"
    assert sol.classify_error(10, 370) == "Conceptual Error"


# ------------------------------------------------------------------ catalogue sanity
SAMPLE = {"velocity": 3.0, "acceleration": 2.0, "time": 4.0, "length": 5.0, "mass": 2.0, "force": 6.0,
          "charge": 2e-6, "potential": 12.0, "current": 3.0, "resistance": 4.0, "energy": 10.0,
          "power": 5.0, "efield": 7.0, "dimensionless": 2.0}


def test_every_equation_every_unknown_is_solvable_and_diagnosable():
    checked = 0
    for eq in uf.EQUATIONS:
        for unknown, var in eq.vars.items():
            if var.const is not None:
                continue
            qs = [uf.Quantity(SAMPLE[v.kind], v.kind, "", 1.0, s, v.hint)
                  for s, v in eq.vars.items() if s != unknown and v.const is None]
            matches = [m for m in uf.find_matches(qs, uf.Target(symbol=unknown)) if m.equation is eq]
            assert matches, (eq.name, unknown)
            try:
                value, _ = bv.solve_match(matches[0])
            except bv.EngineError:
                continue                          # e.g. a sample that gives a negative time: fine
            assert math.isfinite(value)
            bv.mistake_values(matches[0])         # must never raise
            assert bv.working(matches[0], value)
            checked += 1
    assert checked > 40


def test_cheat_sheet_matches_engine():
    names = {e["name"] for e in uf.equation_catalogue()}
    assert {"v = u + at", "F = ma", "W = mg", "KE = ½mv²", "V = IR", "E = V/d"} <= names
    assert {e["topic"] for e in uf.equation_catalogue()} == set(uf.TOPICS)    # Energy radar axis is alive now


def test_constants_are_consistent():
    assert uf.K == 8.99e9 and uf.G == 6.67e-11          # old code had k = 8.99 in one file, 8.99e9 in another


# ------------------------------------------------------------------ practice problems
PRACTICE_SEEDS = [
    CAR + "Find the distance.",
    "Find v: u=0 m/s, a=2 m/s^2, s=100 m",
    "A force of 10 N acts on a 2 kg mass. Find the acceleration.",
    "Two charges of 2 µC and 3 µC are 0.5 m apart. Find the force between them.",
    "An object is 30 cm from a lens of focal length 10 cm. Find the image distance.",
    "A 12 V battery is connected across a 4 ohm resistor. Find the current.",
    "A 2 kg ball moves at 3 m/s. Find its kinetic energy.",
    "A 5 kg object is lifted 2 m. Find its potential energy.",
]


@pytest.mark.parametrize("text", PRACTICE_SEEDS)
def test_practice_problem_round_trips(text):
    """The generated practice problem, fed back through the whole pipeline, gives the stated answer."""
    first = solve(text, 1.0, seed=3)
    practice = first["practice"]
    assert practice
    again = solve(practice["problem"], practice["answer"], seed=3)
    assert again["is_correct"], (practice, again["correct_answer"], again["answer_unit"])
    assert again["equation_used"] == first["equation_used"]
    assert again["target"] == first["target"]


# ------------------------------------------------------------------ optional AI can't change facts
def test_ai_cannot_change_numbers(monkeypatch):
    fb, pr = "Not quite - off by 10. Use F = ma.", "Given: m = 4 kg, a = 3 m/s^2. Find F."
    monkeypatch.setattr(sol, "_ask_gemini", lambda p: "Close one, off by 99! ||| Given: m = 4 kg, a = 3 m/s^2. Find F.")
    assert sol.polish_with_ai(fb, pr) == (fb, pr)                       # invented number -> rejected
    monkeypatch.setattr(sol, "_ask_gemini", lambda p: "Nearly there, you are off by 10. Use F = ma. ||| Try this: m = 4 kg, a = 3 m/s^2. Find F.")
    assert sol.polish_with_ai(fb, pr)[0].startswith("Nearly there")     # faithful rewording -> accepted
    monkeypatch.setattr(sol, "_ask_gemini", lambda p: None)
    assert sol.polish_with_ai(fb, pr) == (fb, pr)                       # AI down -> deterministic text


def test_simple_explanation_works_offline():
    assert "push or a pull" in sol.get_simple_explanation("Net force", "force") or sol.GEMINI_API_KEY
