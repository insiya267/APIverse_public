"""
Unit_Formulas.py
================
The "knowledge base" of APIverse:

  * a small, strict unit parser (text such as "36 km/h" -> SI value + physical kind)
  * the catalogue of supported equations (EQUATIONS)
  * the matcher that decides which equation can be solved from what the student wrote

Nothing in here talks to an AI. Whether an answer is right or wrong is decided by
plain physics, never by a language model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

# --------------------------------------------------------------------------
# Constants (one single place, used everywhere)
# --------------------------------------------------------------------------
G = 6.67e-11          # gravitational constant      (N m^2 / kg^2)
K = 8.99e9            # Coulomb constant            (N m^2 / C^2)
GRAVITY = 9.8         # g near Earth's surface      (m / s^2)

# --------------------------------------------------------------------------
# Units
# --------------------------------------------------------------------------
# dimension vector = (length, mass, time, current)
KIND_OF_DIM = {
    (1, 0, 0, 0): "length",
    (0, 1, 0, 0): "mass",
    (0, 0, 1, 0): "time",
    (0, 0, 0, 1): "current",
    (1, 0, -1, 0): "velocity",
    (1, 0, -2, 0): "acceleration",
    (1, 1, -2, 0): "force",
    (2, 1, -2, 0): "energy",
    (2, 1, -3, 0): "power",
    (0, 0, 1, 1): "charge",
    (2, 1, -3, -1): "potential",
    (2, 1, -3, -2): "resistance",
    (1, 1, -3, -1): "efield",
    (0, 0, 0, 0): "dimensionless",
}

# How a kind is written in SI (used to print answers and practice problems)
SI_SYMBOL = {
    "length": "m", "mass": "kg", "time": "s", "current": "A", "velocity": "m/s",
    "acceleration": "m/s²", "force": "N", "energy": "J", "power": "W",
    "charge": "C", "potential": "V", "resistance": "Ω", "efield": "N/C",
    "dimensionless": "",
}

_PREFIXES = {"p": 1e-12, "n": 1e-9, "µ": 1e-6, "μ": 1e-6, "u": 1e-6, "m": 1e-3,
             "c": 1e-2, "k": 1e3, "M": 1e6, "G": 1e9}

# symbol -> (dimension, scale to SI, accepts SI prefixes?)
_ATOMS = {
    "m": ((1, 0, 0, 0), 1.0, True),
    "g": ((0, 1, 0, 0), 1e-3, True),      # gram, so "kg" = k + g = 1.0
    "s": ((0, 0, 1, 0), 1.0, True),
    "A": ((0, 0, 0, 1), 1.0, True),
    "N": ((1, 1, -2, 0), 1.0, True),
    "J": ((2, 1, -2, 0), 1.0, True),
    "W": ((2, 1, -3, 0), 1.0, True),
    "C": ((0, 0, 1, 1), 1.0, True),
    "V": ((2, 1, -3, -1), 1.0, True),
    "ohm": ((2, 1, -3, -2), 1.0, True),
    "Ω": ((2, 1, -3, -2), 1.0, True),
    "min": ((0, 0, 1, 0), 60.0, False),
    "hr": ((0, 0, 1, 0), 3600.0, False),
    "h": ((0, 0, 1, 0), 3600.0, False),
}

_NAMES: dict[str, tuple] = {}
for _sym, (_dim, _scale, _prefixable) in _ATOMS.items():
    _NAMES[_sym] = (_dim, _scale)
    if _prefixable:
        for _p, _f in _PREFIXES.items():
            _NAMES[_p + _sym] = (_dim, _scale * _f)

# lowercase fallback for sloppy OCR ("KG", "n", "ohm"...) only when unambiguous.
# 'a' (year / article) and 'v' (velocity symbol) are deliberately NOT allowed lowercase.
_LOWER: dict[str, Optional[tuple]] = {}
for _n, _v in _NAMES.items():
    _LOWER[_n.lower()] = None if _n.lower() in _LOWER else _v
for _bad in ("a", "v", "m", "s", "g"):
    _LOWER.pop(_bad, None)

_WORDS = {
    "second": "s", "seconds": "s", "sec": "s", "secs": "s", "hrs": "h",
    "hour": "h", "hours": "h", "minute": "min", "minutes": "min", "mins": "min",
    "metre": "m", "metres": "m", "meter": "m", "meters": "m",
    "kilometre": "km", "kilometres": "km", "kilometer": "km", "kilometers": "km",
    "centimetre": "cm", "centimetres": "cm", "centimeter": "cm", "centimeters": "cm",
    "millimetre": "mm", "millimetres": "mm", "millimeter": "mm", "millimeters": "mm",
    "kilogram": "kg", "kilograms": "kg", "kgs": "kg", "gram": "g", "grams": "g",
    "newton": "N", "newtons": "N", "coulomb": "C", "coulombs": "C",
    "microcoulomb": "µC", "microcoulombs": "µC", "millicoulomb": "mC",
    "nanocoulomb": "nC", "nanocoulombs": "nC",
    "volt": "V", "volts": "V", "kilovolt": "kV", "kilovolts": "kV",
    "ampere": "A", "amperes": "A", "amp": "A", "amps": "A",
    "milliampere": "mA", "milliamperes": "mA", "milliamp": "mA", "milliamps": "mA",
    "watt": "W", "watts": "W", "kilowatt": "kW", "kilowatts": "kW",
    "joule": "J", "joules": "J", "kilojoule": "kJ", "kilojoules": "kJ",
    "ohms": "ohm", "kilohm": "kohm", "kilohms": "kohm",
    "mps": "m/s", "kmph": "km/h", "kph": "km/h", "kmh": "km/h",
}

_SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_ATOM_RE = re.compile(r"([A-Za-zµμΩ]+)(\^?[+-]?\d+)?")


@lru_cache(maxsize=None)
def _split_letters(letters: str) -> Optional[tuple]:
    """Split 'kgm' -> ('kg', 'm'); greedy longest-name-first, with backtracking."""
    if not letters:
        return ()
    for end in range(len(letters), 0, -1):
        head = letters[:end]
        if head in _NAMES:
            rest = _split_letters(letters[end:])
            if rest is not None:
                return (head,) + rest
    return None


def _parse_side(side: str):
    """'kgm' / 'm*s^2' / 's2' -> (dim list, scale) or None."""
    dim, scale = [0, 0, 0, 0], 1.0
    for piece in side.split("*"):
        if not piece:
            return None
        pos = 0
        while pos < len(piece):
            m = _ATOM_RE.match(piece, pos)
            if not m:
                return None
            names = _split_letters(m.group(1))
            if names is None:
                return None
            exp = int(m.group(2).lstrip("^")) if m.group(2) else 1
            for i, nm in enumerate(names):
                e = exp if i == len(names) - 1 else 1   # exponent binds to the last atom
                d, f = _NAMES[nm]
                for k in range(4):
                    dim[k] += d[k] * e
                scale *= f ** e
            pos = m.end()
    return dim, scale


def parse_unit(raw: Optional[str]):
    """
    Parse a unit string. Returns (dimension tuple, scale-to-SI) or None if the text
    is not a unit we trust (so words like "in", "cars" or "at" are never mistaken
    for units).
    """
    if not raw:
        return None
    s = raw.strip().translate(_SUPERSCRIPT)
    s = (s.replace("|", "/").replace("\\", "/").replace("·", "*").replace("⋅", "*")
          .replace("×", "*").replace("−", "-").replace(" ", "").strip(".,;:+-"))
    # superscripts translated above lose their caret: m/s² -> m/s2 (fine, digits = exponent)
    if not s:
        return None
    s = "/".join(_WORDS.get(part.lower(), part) for part in s.split("/"))
    # old-school notation: ms-2 / ms^-1 mean m·s^-n (nobody means milli-seconds^-2)
    s = re.sub(r"ms\^?-(\d)", r"m/s^\1", s)
    sides = s.split("/")
    if "" in sides:
        return None
    num = _parse_side(sides[0])
    if num is None:
        # case-insensitive rescue for OCR (only if the whole token maps unambiguously)
        hit = _LOWER.get(s.lower())
        if hit and len(sides) == 1:
            return hit
        return None
    dim, scale = num
    for den in sides[1:]:
        d = _parse_side(den)
        if d is None:
            return None
        dim = [a - b for a, b in zip(dim, d[0])]
        scale /= d[1]
    return tuple(dim), scale


def unit_kind(raw: Optional[str]):
    """'km/h' -> ('velocity', 0.2777...)  |  unknown text -> None"""
    parsed = parse_unit(raw)
    if not parsed:
        return None
    dim, scale = parsed
    kind = KIND_OF_DIM.get(dim)
    if kind is None or kind == "dimensionless":
        return None
    return kind, scale


# --------------------------------------------------------------------------
# What the student wrote, after parsing
# --------------------------------------------------------------------------
@dataclass
class Quantity:
    value: float                 # in SI base units
    kind: str                    # 'velocity', 'length', ...
    unit: str = ""               # unit exactly as written ("km/h")
    scale: float = 1.0           # multiply written value by this to get SI
    label: Optional[str] = None  # "u" in "u = 5 m/s"
    hint: Optional[str] = None   # 'initial' | 'final' | 'focal' | 'object' | 'image'
    raw: str = ""                # "36 km/h" for display
    pos: int = 0
    implied: bool = False        # e.g. "starts from rest" -> u = 0


@dataclass
class Target:
    """What the question asks for."""
    kind: Optional[str] = None
    hint: Optional[str] = None
    symbol: Optional[str] = None
    text: str = ""


# --------------------------------------------------------------------------
# Equation catalogue
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Var:
    kind: str
    desc: str
    hint: Optional[str] = None
    aliases: tuple = ()
    const: Optional[float] = None


@dataclass
class Equation:
    name: str                 # pretty name shown to the student
    topic: str                # one of TOPICS
    expr: str                 # sympy-parsable "lhs = rhs"
    vars: dict
    # (what the student probably did wrong, error type, the wrong equation they used)
    mistakes: list = field(default_factory=list)

    @property
    def has_square(self) -> bool:
        return "**2" in self.expr


TOPICS = ["Kinematics", "Forces", "Energy", "Optics", "Electricity"]

_CALC, _CONC = "Calculation Error", "Conceptual Error"


def _v(kind, desc, hint=None, aliases=()):
    return Var(kind, desc, hint, tuple(aliases))


def _c(value, desc):
    return Var("constant", desc, const=value)


EQUATIONS: list[Equation] = [
    # ---------------- KINEMATICS ----------------
    Equation("v = u + at", "Kinematics", "v = u + a*t", {
        "v": _v("velocity", "Final velocity", "final", ("vf",)),
        "u": _v("velocity", "Initial velocity", "initial", ("vi", "u0", "v0")),
        "a": _v("acceleration", "Acceleration"),
        "t": _v("time", "Time"),
    }, [
        ("you subtracted at instead of adding it", _CALC, "v = u - a*t"),
        ("you forgot to add the initial velocity u", _CONC, "v = a*t"),
        ("you added a and t instead of multiplying them", _CONC, "v = u + a + t"),
    ]),
    Equation("s = ut + ½at²", "Kinematics", "s = u*t + a*t**2/2", {
        "s": _v("length", "Displacement", aliases=("d", "x", "h", "y")),
        "u": _v("velocity", "Initial velocity", "initial", ("vi", "u0", "v0")),
        "a": _v("acceleration", "Acceleration"),
        "t": _v("time", "Time"),
    }, [
        ("you forgot the ½ in ½at²", _CALC, "s = u*t + a*t**2"),
        ("you did not square t in ½at²", _CONC, "s = u*t + a*t/2"),
        ("you left out the acceleration term (used s = ut)", _CONC, "s = u*t"),
        ("you left out the ut term (used s = ½at²)", _CONC, "s = a*t**2/2"),
    ]),
    Equation("v² − u² = 2as", "Kinematics", "v**2 - u**2 = 2*a*s", {
        "v": _v("velocity", "Final velocity", "final", ("vf",)),
        "u": _v("velocity", "Initial velocity", "initial", ("vi", "u0", "v0")),
        "a": _v("acceleration", "Acceleration"),
        "s": _v("length", "Displacement", aliases=("d", "x", "h", "y")),
    }, [
        ("you forgot the 2 in 2as", _CALC, "v**2 - u**2 = a*s"),
        ("you forgot the final square root (you gave v² instead of v)", _CONC, "v - u**2 = 2*a*s"),
    ]),

    # ---------------- FORCES / GRAVITATION ----------------
    Equation("F = ma", "Forces", "F = m*a", {
        "F": _v("force", "Net force"),
        "m": _v("mass", "Mass"),
        "a": _v("acceleration", "Acceleration"),
    }, [
        ("you divided where you should multiply (used F = m/a)", _CONC, "F = m/a"),
        ("you inverted the formula (used F = a/m)", _CONC, "F = a/m"),
    ]),
    Equation("W = mg", "Forces", "W = m*g", {
        "W": _v("force", "Weight", "weight"),
        "m": _v("mass", "Mass"),
        "g": _c(GRAVITY, "Gravitational acceleration"),
    }, [
        ("you used the mass as the weight (forgot to multiply by g)", _CONC, "W = m"),
    ]),
    Equation("F = Gm₁m₂/r²", "Forces", "F = G*m1*m2/r**2", {
        "F": _v("force", "Gravitational force"),
        "m1": _v("mass", "Mass 1"),
        "m2": _v("mass", "Mass 2"),
        "r": _v("length", "Distance between centres", aliases=("d",)),
        "G": _c(G, "Gravitational constant"),
    }, [
        ("you forgot to square the distance r", _CONC, "F = G*m1*m2/r"),
        ("you added the masses instead of multiplying", _CONC, "F = G*(m1+m2)/r**2"),
        ("you left out the constant G", _CONC, "F = m1*m2/r**2"),
    ]),
    Equation("g = GM/r²", "Forces", "g = G*M/r**2", {
        "g": _v("acceleration", "Gravitational field strength", aliases=()),
        "M": _v("mass", "Mass of the body", aliases=("m",)),
        "r": _v("length", "Distance from the centre", aliases=("d",)),
        "G": _c(G, "Gravitational constant"),
    }, [
        ("you forgot to square the distance r", _CONC, "g = G*M/r"),
        ("you left out the constant G", _CONC, "g = M/r**2"),
    ]),

    # ---------------- ENERGY ----------------
    Equation("W = Fs", "Energy", "W = F*s", {
        "W": _v("energy", "Work done", "work"),
        "F": _v("force", "Force"),
        "s": _v("length", "Displacement", aliases=("d", "x")),
    }, [
        ("you added the force and the distance instead of multiplying", _CONC, "W = F + s"),
    ]),
    Equation("KE = ½mv²", "Energy", "KE = m*v**2/2", {
        "KE": _v("energy", "Kinetic energy", "kinetic"),
        "m": _v("mass", "Mass"),
        "v": _v("velocity", "Speed", aliases=("u",)),
    }, [
        ("you forgot the ½", _CALC, "KE = m*v**2"),
        ("you forgot to square the velocity", _CONC, "KE = m*v/2"),
    ]),
    Equation("PE = mgh", "Energy", "PE = m*g*h", {
        "PE": _v("energy", "Potential energy", "potential"),
        "m": _v("mass", "Mass"),
        "g": _c(GRAVITY, "Gravitational acceleration"),
        "h": _v("length", "Height", aliases=("s", "d", "x")),
    }, [
        ("you forgot to multiply by g", _CONC, "PE = m*h"),
    ]),
    Equation("P = W/t", "Energy", "P = W/t", {
        "P": _v("power", "Power"),
        "W": _v("energy", "Work / energy"),
        "t": _v("time", "Time"),
    }, [
        ("you multiplied by time instead of dividing", _CONC, "P = W*t"),
    ]),

    # ---------------- OPTICS ----------------
    # Convention: "real is positive":  1/f = 1/v + 1/u
    Equation("1/f = 1/v + 1/u", "Optics", "1/f = 1/v_o + 1/u_o", {
        "f": _v("length", "Focal length", "focal"),
        "v_o": _v("length", "Image distance", "image", ("v",)),
        "u_o": _v("length", "Object distance", "object", ("u",)),
    }, [
        ("you subtracted the reciprocals (a sign-convention mix-up)", _CONC, "1/f = 1/v_o - 1/u_o"),
        ("you added the distances instead of their reciprocals", _CONC, "f = v_o + u_o"),
    ]),
    Equation("M = v/u", "Optics", "M = v_o/u_o", {
        "M": _v("dimensionless", "Magnification"),
        "v_o": _v("length", "Image distance", "image", ("v",)),
        "u_o": _v("length", "Object distance", "object", ("u",)),
    }, [
        ("you inverted the ratio (used u/v)", _CONC, "M = u_o/v_o"),
    ]),

    # ---------------- ELECTRICITY ----------------
    Equation("V = IR", "Electricity", "V = I*R", {
        "V": _v("potential", "Voltage"),
        "I": _v("current", "Current"),
        "R": _v("resistance", "Resistance"),
    }, [
        ("you divided where you should multiply (used V = I/R)", _CONC, "V = I/R"),
        ("you inverted the formula (used V = R/I)", _CONC, "V = R/I"),
    ]),
    Equation("F = kq₁q₂/r²", "Electricity", "F = k*q1*q2/r**2", {
        "F": _v("force", "Electrostatic force"),
        "q1": _v("charge", "Charge 1"),
        "q2": _v("charge", "Charge 2"),
        "r": _v("length", "Distance between charges", aliases=("d",)),
        "k": _c(K, "Coulomb constant"),
    }, [
        ("you forgot to square the distance r", _CONC, "F = k*q1*q2/r"),
        ("you added the charges instead of multiplying", _CONC, "F = k*(q1+q2)/r**2"),
    ]),
    Equation("E = F/q", "Electricity", "E = F/q", {
        "E": _v("efield", "Electric field"),
        "F": _v("force", "Force"),
        "q": _v("charge", "Charge"),
    }, [
        ("you multiplied where you should divide (used E = Fq)", _CONC, "E = F*q"),
    ]),
    Equation("V = kq/r", "Electricity", "V = k*q/r", {
        "V": _v("potential", "Electric potential"),
        "q": _v("charge", "Charge"),
        "r": _v("length", "Distance", aliases=("d",)),
        "k": _c(K, "Coulomb constant"),
    }, [
        ("you squared the distance (that is the force formula, not potential)", _CONC, "V = k*q/r**2"),
    ]),
    Equation("E = V/d", "Electricity", "E = V/r", {
        "E": _v("efield", "Electric field"),
        "V": _v("potential", "Potential difference"),
        "r": _v("length", "Separation", aliases=("d",)),
    }, [
        ("you multiplied where you should divide (used E = Vd)", _CONC, "E = V*r"),
    ]),
]


def equation_catalogue() -> list[dict]:
    """JSON-friendly list of what the engine understands (feeds the cheat sheet)."""
    out = []
    for eq in EQUATIONS:
        out.append({
            "name": eq.name, "topic": eq.topic,
            "variables": [
                {"symbol": s, "description": v.desc, "unit": SI_SYMBOL.get(v.kind, "")}
                for s, v in eq.vars.items() if v.const is None
            ],
        })
    return out


# --------------------------------------------------------------------------
# Matching: which equation can we solve with what the student gave us?
# --------------------------------------------------------------------------
@dataclass
class Match:
    equation: Equation
    unknown: str
    inputs: dict            # symbol -> Quantity actually used
    unused: list            # quantities that were read but not needed
    score: tuple = ()

    @property
    def unknown_var(self) -> Var:
        return self.equation.vars[self.unknown]


def _owner(label: Optional[str], eq: Equation, kind: str) -> Optional[str]:
    """Which symbol of this equation does a written label ('u', 'vf') refer to?"""
    if not label:
        return None
    for sym, var in eq.vars.items():
        if var.kind == kind and var.const is None and (label == sym or label in var.aliases):
            return sym
    return None


def _assign(eq: Equation, unknown: str, quantities: list):
    needed = [(s, v) for s, v in eq.vars.items() if s != unknown and v.const is None]
    chosen: dict[str, tuple[int, Quantity]] = {}
    taken: set[int] = set()

    for kind in dict.fromkeys(v.kind for _, v in needed):
        vars_k = [(s, v) for s, v in needed if v.kind == kind]
        qs = [(i, q) for i, q in enumerate(quantities) if q.kind == kind]
        if len(qs) < len(vars_k):
            return None
        free_vars = list(vars_k)

        def take(sym, i, q):
            chosen[sym] = (i, q)
            taken.add(i)

        # 1) explicit labels ("u = 5 m/s")
        for sym, var in list(free_vars):
            for i, q in qs:
                if i not in taken and _owner(q.label, eq, kind) == sym:
                    take(sym, i, q)
                    free_vars.remove((sym, var))
                    break
        # 2) words around the number ("initial velocity of ...")
        for sym, var in list(free_vars):
            if not var.hint:
                continue
            for i, q in qs:
                if i not in taken and q.hint == var.hint:
                    take(sym, i, q)
                    free_vars.remove((sym, var))
                    break
        # 3) order of appearance, but never against an explicit label/hint
        for sym, var in list(free_vars):
            for i, q in qs:
                if i in taken:
                    continue
                owner = _owner(q.label, eq, kind)
                if owner and owner != sym:
                    continue
                if q.hint and var.hint and q.hint != var.hint:
                    continue
                take(sym, i, q)
                free_vars.remove((sym, var))
                break
        if free_vars:
            return None

    inputs = {s: q for s, (_, q) in chosen.items()}
    unused = [q for i, q in enumerate(quantities) if i not in taken]
    return inputs, unused


def _target_ok(target: Optional[Target], eq: Equation, unknown: str) -> bool:
    if target is None:
        return True
    var = eq.vars[unknown]
    if target.symbol:
        return target.symbol == unknown or target.symbol in var.aliases
    if target.kind and target.kind != var.kind:
        return False
    if target.hint and var.hint and target.hint != var.hint:
        return False
    return True


def find_matches(quantities: list, target: Optional[Target] = None) -> list[Match]:
    """
    Every (equation, unknown) we can solve with the given quantities, best first.
    Best = matches what the question asks for, wastes the fewest given values,
    and agrees with the student's own words ("initial", "final", "focal"...).
    """
    matches: list[Match] = []
    for idx, eq in enumerate(EQUATIONS):
        for unknown, var in eq.vars.items():
            if var.const is not None or not _target_ok(target, eq, unknown):
                continue
            # a quantity explicitly labelled as the unknown means it was *given*
            if any(_owner(q.label, eq, var.kind) == unknown for q in quantities if q.kind == var.kind):
                continue
            got = _assign(eq, unknown, quantities)
            if got is None:
                continue
            inputs, unused = got
            hint_hits = sum(1 for s, q in inputs.items() if q.hint and q.hint == eq.vars[s].hint)
            label_hits = sum(1 for s, q in inputs.items() if _owner(q.label, eq, q.kind) == s)
            matches.append(Match(eq, unknown, inputs, unused,
                                 (len(unused), -(hint_hits + label_hits), idx)))
    matches.sort(key=lambda m: m.score)
    return matches
