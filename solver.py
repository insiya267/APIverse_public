"""
solver.py
=========
Everything between "the student typed / photographed a problem" and "here is what
you did wrong":

  1. (optional) OCR a photo into text
  2. read numbers + units + the question out of the text
  3. let Unit_Formulas / Bind_Values pick and solve the equation
  4. DIAGNOSE the student's answer (unit slip? sign? forgot the half? ...)
  5. explain it - deterministic text first, optional AI re-wording on top
  6. log the attempt

Design rule: the physics engine decides right/wrong and *why*. The AI (Gemini) is an
optional paraphraser; if it is missing, slow, or changes a number, we ignore it.

Secrets/config come from environment variables (see .env.example) - never from code.
"""
from __future__ import annotations

import difflib
import json
import logging
import math
import os
import random
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

try:                                    # .env support is optional
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:                     # pragma: no cover
    pass

import Bind_Values as bv
import Unit_Formulas as uf

log = logging.getLogger("apiverse")

# --------------------------------------------------------------------------
# Config (all from environment)
# --------------------------------------------------------------------------
TOLERANCE = float(os.getenv("APIVERSE_TOLERANCE", "0.05"))     # 5 % counts as correct
MAX_UPLOAD_MB = float(os.getenv("APIVERSE_MAX_UPLOAD_MB", "8"))
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
BQ_TABLE = os.getenv("APIVERSE_BQ_TABLE", "")                  # "project.dataset.table"
LOG_FILE = os.getenv("APIVERSE_LOG_FILE", "logs/attempts.jsonl")


class ProblemError(Exception):
    """A problem we could not solve; carries what we *did* understand."""

    def __init__(self, message: str, understood: Optional[list] = None):
        super().__init__(message)
        self.message = message
        self.understood = understood or []


# ==========================================================================
# 1. OCR  (optional dependency, loaded on first use)
# ==========================================================================
_reader = None
_reader_lock = threading.Lock()


def _get_reader():
    global _reader
    with _reader_lock:
        if _reader is None:
            try:
                import easyocr
            except ImportError as exc:
                raise ProblemError("Image reading needs the optional OCR package "
                                   "(pip install easyocr). "
                                   "You can still type the problem as text.") from exc
            _reader = easyocr.Reader(["en"], gpu=False)
        return _reader


def preprocess_image(image_bytes: bytes):
    """bytes -> clean grayscale/binary numpy image ready for OCR."""
    import cv2
    import numpy as np
    if len(image_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ProblemError(f"Image is larger than {MAX_UPLOAD_MB:g} MB.")
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ProblemError("That file is not a readable image.")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if max(gray.shape) < 1000:                         # small screenshots OCR badly
        gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return gray, binary


def _read_lines(reader, image) -> str:
    """
    Run OCR and rebuild proper reading order from the box positions.

    EasyOCR returns boxes in detection order, so a small symbol box (a unit such as
    "µC") can land at the very end of the text, away from its number.
    """
    import cv2
    boxes = reader.readtext(cv2.cvtColor(image, cv2.COLOR_GRAY2RGB), detail=1) or []
    items = []
    for bbox, text, _conf in boxes:
        if not str(text).strip():
            continue
        ys = [pt[1] for pt in bbox]
        xs = [pt[0] for pt in bbox]
        items.append({"text": str(text).strip(), "x": min(xs), "cy": (min(ys) + max(ys)) / 2,
                      "h": max(ys) - min(ys)})
    if not items:
        return ""
    items.sort(key=lambda b: b["cy"])
    tol = 0.6 * sorted(b["h"] for b in items)[len(items) // 2]       # 0.6 x median text height
    lines, current = [], [items[0]]
    for b in items[1:]:
        if b["cy"] - sum(c["cy"] for c in current) / len(current) <= tol:
            current.append(b)
        else:
            lines.append(current)
            current = [b]
    lines.append(current)
    return "\n".join(" ".join(c["text"] for c in sorted(line, key=lambda c: c["x"])) for line in lines)


def _text_quality(text: str) -> tuple:
    """(can we solve it?, how many quantities did we read) - used to pick the better OCR pass."""
    parsed = parse_problem(text)
    solvable = bool(parsed.quantities) and bool(uf.find_matches(parsed.quantities, parsed.target))
    return solvable, len(parsed.quantities)


def ocr_text_from_image(images) -> str:
    """
    OCR the image with two preprocessings (plain grayscale, and thresholded) and keep
    the first text that parses into a solvable problem, else the one that read the most.
    Photos and clean screenshots favour different passes, so trying both is much
    more reliable than committing to one.
    """
    reader = _get_reader()
    gray, binary = images if isinstance(images, tuple) else (images, images)
    best_text, best_score = "", (False, -1)
    for candidate in (gray, binary):
        text = _read_lines(reader, candidate)
        score = _text_quality(text)
        if score[0]:
            return text
        if score > best_score:
            best_text, best_score = text, score
    return best_text


# ==========================================================================
# 2. Reading the problem
# ==========================================================================
_DIGIT_FIX = {"O": "0", "o": "0", "I": "1", "l": "1", "S": "5", "s": "5",
              "B": "8", "G": "6", "Z": "2", "z": "2"}
_SUPER = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")


# A lone "0" before a number is either a lost decimal point ("0 5 m") or OCR's "a" ("through 0 4 Ω
# resistor"). Resistances are skipped: a 0.4 Ω resistor is rare, "a 4 Ω resistor" is common.
_LOST_POINT = re.compile(r"(?<![\d.,])\b0\s(?P<d>0\d*|[1-9]\d{0,2})(?!\d)(?!\s*[kKMm]?[ΩQ])(?=\s*[A-Za-zµμΩ])")
_NUMP = r"\d+(?:[.,]\d+)?"
_OHM_CTX = r"(?:resistors?|resistances?|ohms?|bulbs?|lamps?|heaters?|loads?|filaments?)"


def _fix_electrical_symbols(t: str) -> str:
    """
    OCR models have no glyph for Ω or µ, so they invent letters:
        Ω -> Q, 0, O, D, "Q2", or nothing at all      µ -> H, N, M, u
    These repairs only fire in patterns where the misread is (nearly) unambiguous.
    """
    def ohm(m):
        pre = m.group("p") or ""
        return f"{m.group('n')} {'k' if pre in ('k', 'K') else pre}Ω"

    # "4 Q", "3 kQ2": Q is never a unit, so number + Q means ohms
    t = re.sub(rf"(?P<n>{_NUMP})\s*(?P<p>[kKMm]?)Q2?\b(?!\s*[=:])", ohm, t)
    # "4 0 resistor", "3 kO resistor", "3 k resistor" (symbol lost): needs a resistor-type word after it
    t = re.sub(rf"(?P<n>{_NUMP})(?:\s*(?P<p>[kKMm]?)\s*(?:O|D)|\s+(?P<p2>[kKMm]?)\s*0)(?=\s+{_OHM_CTX}\b)", ohm, t)
    t = re.sub(rf"(?P<n>{_NUMP})\s*(?P<p>[kKM])(?=\s+{_OHM_CTX}\b)", ohm, t)
    # "resistor of 4 Q" / "resistance is 12 O"
    t = re.sub(rf"(?P<w>\b{_OHM_CTX}\b[^.\n]{{0,25}}?)(?P<n>{_NUMP})\s*(?P<p>[kKMm]?)\s*(?:O|D)(?![A-Za-z0-9])",
               lambda m: m.group("w") + ohm(m), t)
    # micro prefix: "2 HC", "3 NC", "5 MC" (mega-coulombs never appear in school problems)
    t = re.sub(r"(?<=\d)\s*[HNMU]C\b", " µC", t)
    t = re.sub(r"(?<=\d)\s*MA\b", " mA", t)            # mega-amperes do not either
    t = re.sub(r"(?<=\d)\s*€", " C", t)                 # coulomb read as the euro sign
    return t


def normalize_ocr_text(text: str) -> str:
    """
    Repair typical OCR/typing noise WITHOUT damaging real units
    (the old version turned every '5s' into '55').
    """
    t = text.replace("−", "-").replace("–", "-").replace("×", "x").replace("·", "*")
    t = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+", lambda m: "^" + m.group(0).translate(_SUPER), t)
    # words -> symbols
    t = re.sub(r"\b(metres?|meters?)\s+per\s+second\s+squared\b", "m/s^2", t, flags=re.I)
    t = re.sub(r"\b(metres?|meters?)\s+per\s+second\b", "m/s", t, flags=re.I)
    t = re.sub(r"\b(kilometres?|kilometers?)\s+per\s+hour\b", "km/h", t, flags=re.I)
    t = _fix_electrical_symbols(t)
    # photo OCR often loses the decimal point: "0 04 N" -> "0.04 N", "0 5 m" -> "0.5 m"
    t = _LOST_POINT.sub(r"0.\g<d>", t)
    # "0n" / "0f" / "0r" are the words on / of / or with the O read as a zero
    t = re.sub(r"(?<![\w.])0(?=[fnr]\b)", "o", t)
    # classic OCR slips in units: "10 mls" / "10 m1s" / "m/s?" (the ² read as ?)
    t = re.sub(r"(?<=\d)\s*m[lI1|]s\b", " m/s", t)
    t = re.sub(r"m/s\?", "m/s^2", t)
    # 3 x 10^8  ->  3e8
    t = re.sub(r"(\d(?:[.,]\d+)?)\s*x\s*10\s*\^?\s*([-+]?\d+)", r"\1e\2", t)
    # letters that are clearly digits: only when sandwiched between digits ("1O0")...
    t = re.sub(r"(?<=\d)([OoIlSsBGZz])(?=\d)", lambda m: _DIGIT_FIX[m.group(1)], t)
    # ...or an O/l/I right before a number that is not a variable label ("l0 m/s" -> "10 m/s")
    t = re.sub(r"(?<![A-Za-z0-9_.])([OolI])(?=\d)(?![\d.,]*\s*[=:])", lambda m: _DIGIT_FIX[m.group(1)], t)
    # trailing O: "1O m" -> "10 m"
    t = re.sub(r"(?<=\d)([Oo])(?![A-Za-z])", "0", t)
    return t


_NUM = r"[-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?"
_QTY = re.compile(
    r"(?:(?<![A-Za-z0-9_])(?P<label>[A-Za-z][A-Za-z0-9_]{0,5})\s*[=:]\s*)?"
    rf"(?<![A-Za-z0-9_.])(?P<num>{_NUM})"
    r"(?:\s*(?P<unit>[A-Za-zµμΩ°][A-Za-z0-9µμΩ°/^*·\-+]*))?"
)
_UNKNOWN_LABEL = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z][A-Za-z0-9_]{0,3})\s*=\s*\?")
_CUE_SYMBOL = re.compile(r"\b(?:find|calculate|determine|compute|evaluate)\s+(?:the\s+)?(?:value\s+of\s+)?"
                         r"([A-Za-z][A-Za-z0-9_]{0,3})\b(?=\s*(?:[:,.=?;]|$))", re.I | re.M)
# every symbol/alias the equations use, so "find time." is not mistaken for a symbol called "time"
_KNOWN_SYMBOLS = {sym for eq in uf.EQUATIONS for sym, var in eq.vars.items() if var.const is None} | \
                 {a for eq in uf.EQUATIONS for var in eq.vars.values() for a in var.aliases}

_HINTS = [
    ("initial", r"\binitial(?:ly)?\b|\bstarts?\b|\bstarting\b|\bbegins?\b"),
    ("final", r"\bfinal(?:ly)?\b|\bends?\b|\breach(?:es|ing|ed)?\b|\battain(?:s|ing|ed)?\b|\bbecomes?\b"),
    ("focal", r"\bfocal\b"),
    ("object", r"\bobject\b"),
    ("image", r"\bimage\b"),
]
_REST_FINAL = re.compile(r"(?:comes?|came|brought|brings?)\s+to\s+(?:a\s+)?(?:rest|halt|stop|standstill)|\bstops?\b|\bstopped\b")
_REST_INITIAL = re.compile(r"\bfrom\s+rest\b|\bat\s+rest\b|\bstationary\b|\bstarts?\s+rest\b|\breleased\b|\bdropped\b")

_CUE = re.compile(r"\b(find|calculate|determine|compute|evaluate|obtain|what(?:'s|\s+is|\s+are|\s+will\s+be|\s+was)|how\s+(?:far|long|fast|much|many))\b", re.I)
_TARGETS = [
    (r"final\s+(?:velocity|speed)", ("velocity", "final")),
    (r"initial\s+(?:velocity|speed)", ("velocity", "initial")),
    (r"focal\s+length", ("length", "focal")),
    (r"image\s+(?:distance|position)", ("length", "image")),
    (r"object\s+(?:distance|position)", ("length", "object")),
    (r"kinetic\s+energy", ("energy", "kinetic")),
    (r"potential\s+energy", ("energy", "potential")),
    (r"electric\s+field|field\s+strength", ("efield", None)),
    (r"potential\s+difference|voltage|\bemf\b|electric\s+potential", ("potential", None)),
    (r"magnification", ("dimensionless", None)),
    (r"\bweight\b", ("force", "weight")),
    (r"\bwork\b", ("energy", "work")),
    (r"\benergy\b", ("energy", None)),
    (r"\bvelocity\b|\bspeed\b|how\s+fast", ("velocity", None)),
    (r"distance|displacement|how\s+far|\bheight\b|separation|\bradius\b|\bapart\b", ("length", None)),
    (r"\btime\b|how\s+long|\bduration\b", ("time", None)),
    (r"acceleration", ("acceleration", None)),
    (r"\bforce\b", ("force", None)),
    (r"\bmass\b", ("mass", None)),
    (r"\bcharge\b", ("charge", None)),
    (r"\bcurrent\b", ("current", None)),
    (r"\bresistance\b", ("resistance", None)),
    (r"\bpower\b", ("power", None)),
]


@dataclass
class ParsedProblem:
    text: str
    quantities: list = field(default_factory=list)
    target: Optional[uf.Target] = None
    warnings: list = field(default_factory=list)      # repairs we made on a guess


def _to_float(num: str) -> float:
    if re.fullmatch(r"[-+]?\d{1,3}(,\d{3})+", num):      # 1,000 -> thousands separator
        num = num.replace(",", "")
    return float(num.replace(",", "."))


def _hint_from(context: str) -> Optional[str]:
    best, best_pos = None, -1
    for name, pattern in _HINTS:
        for m in re.finditer(pattern, context):
            if m.start() > best_pos:
                best, best_pos = name, m.start()
    return best


_TARGET_WORDS = ["field", "velocity", "speed", "distance", "displacement", "acceleration", "resistance",
                 "current", "voltage", "potential", "force", "mass", "charge", "energy", "power", "time",
                 "magnification", "weight", "electric", "strength", "difference", "image", "object", "focal", "length"]


_OCR_WORD_FIXES = {"held": "field", "feld": "field", "flald": "field", "fleld": "field"}   # "fi" -> "h" is the classic


def _fix_target_words(text: str) -> str:
    """Repair OCR-garbled keywords ("held" -> "field", "curtent" -> "current") before matching them."""
    def fix(m):
        word = m.group(0)
        if word.lower() in _OCR_WORD_FIXES:
            return _OCR_WORD_FIXES[word.lower()]
        if word.lower() in _TARGET_WORDS or len(word) < 4:
            return word
        close = difflib.get_close_matches(word.lower(), _TARGET_WORDS, n=1, cutoff=0.7)
        return close[0] if close else word
    return re.sub(r"[A-Za-z]+", fix, text)


def detect_target(text: str) -> Optional[uf.Target]:
    text = _fix_target_words(text)
    low = text.lower()
    m = _UNKNOWN_LABEL.search(text)
    if m:                                                  # "s = ?"
        return uf.Target(symbol=m.group(1), text=m.group(0))
    m = _CUE_SYMBOL.search(text)
    if m and m.group(1) in _KNOWN_SYMBOLS:                 # "Find v: u = 0 m/s, ..."
        return uf.Target(symbol=m.group(1), text=m.group(0))
    cues = list(_CUE.finditer(low))
    if cues:
        segment = low[cues[-1].start():]
    elif "?" in low:
        segment = low[low.rfind(".", 0, low.rfind("?")) + 1:]
    else:
        return None
    best = None
    for pattern, (kind, hint) in _TARGETS:
        hit = re.search(pattern, segment)
        if hit and (best is None or hit.start() < best[0]):
            best = (hit.start(), kind, hint, hit.group(0))
    if best is None:
        return None
    return uf.Target(kind=best[1], hint=best[2], text=best[3])


def parse_problem(raw_text: str) -> ParsedProblem:
    """Text -> quantities (in SI, with kinds) + what is being asked."""
    text = normalize_ocr_text(raw_text)
    low = text.lower()
    out = ParsedProblem(text=text, target=detect_target(text))
    out.warnings = [f"I read \"{m.group(0).strip()}\" as 0.{m.group('d')} (a decimal point looked lost) - please check"
                    for m in _LOST_POINT.finditer(raw_text)]
    electrical = bool(re.search(r"current|voltage|battery|resistor|resistance|circuit|charge|potential|"
                                r"\bvolts?\b|\bamps?\b|ampere|\bohms?\b|wire|capacitor|field", low))
    prev_end = 0
    for m in _QTY.finditer(text):
        label, unit = m.group("label"), m.group("unit")
        try:
            value = _to_float(m.group("num"))
        except ValueError:
            continue
        context = re.split(r"[,;\n]|\.\s|\band\b|\bwhile\b|\bthen\b", low[prev_end:m.start()])[-1]
        prev_end = m.end()
        info = uf.unit_kind(unit)
        if info is None and unit:
            glued = re.fullmatch(r"([NVJWC])([a-z]{3,})", unit)         # "6 Nacts on" (missing space)
            if glued:
                info, unit = uf.unit_kind(glued.group(1)), glued.group(1)
            elif unit in ("v", "a") and electrical:                       # lowercase V / A in a circuit problem
                unit = unit.upper()
                info = uf.unit_kind(unit)
        if info is None:
            if (label == "M" or "magnification" in context) and not unit:
                out.quantities.append(uf.Quantity(value, "dimensionless", "", 1.0, label,
                                                  None, m.group(0).strip(), m.start()))
            continue
        kind, scale = info
        q = uf.Quantity(value * scale, kind, unit, scale, label, _hint_from(context), m.group(0).strip(), m.start())
        out.quantities.append(q)
        if re.match(r"\s*each\b", text[m.end():]):              # "two charges of 1 µC each" -> two of them
            out.quantities.append(uf.Quantity(q.value, kind, unit, scale, None, q.hint, q.raw + " (each)", m.start()))

    # "starts from rest" / "comes to rest": add the implied 0 m/s, but only once
    def has_velocity(hint, aliases):
        return any(q.kind == "velocity" and (q.hint == hint or q.label in aliases) for q in out.quantities)

    if _REST_INITIAL.search(low) and not has_velocity("initial", ("u", "vi", "u0", "v0")):
        out.quantities.append(uf.Quantity(0.0, "velocity", "m/s", 1.0, None, "initial",
                                          "0 m/s (starts from rest)", -1, True))
    if _REST_FINAL.search(low) and not has_velocity("final", ("v", "vf")):
        out.quantities.append(uf.Quantity(0.0, "velocity", "m/s", 1.0, None, "final",
                                          "0 m/s (comes to rest)", -1, True))
    return out


def describe_understood(parsed: ParsedProblem) -> list[str]:
    """Human-readable list of what we read, so OCR mistakes are visible to the student."""
    lines = [f"⚠ {w}" for w in parsed.warnings]
    for q in parsed.quantities:
        tag = q.hint + " " if q.hint else ""
        si = f"{_fmt(q.value)} {uf.SI_SYMBOL[q.kind]}".strip()
        who = f"{q.label} = " if q.label else ""
        lines.append(f"{who}{q.raw}  →  {tag}{q.kind} = {si}")
    if parsed.target:
        what = parsed.target.symbol or " ".join(x for x in (parsed.target.hint, parsed.target.kind) if x)
        lines.append(f"asked for: {what}")
    return lines


# ==========================================================================
# 3. Diagnosis  (the heart of the project: WHY is the answer wrong?)
# ==========================================================================
@dataclass
class Diagnosis:
    error_type: str            # "Correct" | "Calculation Error" | "Unit Error" | "Conceptual Error"
    message: str = ""
    tag: str = ""              # machine-readable cause, e.g. "forgot_square_root"

    @property
    def is_correct(self) -> bool:
        return self.error_type == "Correct"


def is_close(a: float, b: float, tol: float = TOLERANCE) -> bool:
    if b == 0:
        return abs(a) <= 1e-9
    return abs(a - b) <= tol * abs(b)


_POW10_NOTE = {
    1: "a misplaced decimal point", 2: "a cm ↔ m style slip", 3: "a kilo/milli prefix slip (km↔m, kg↔g, mA↔A)",
    6: "a micro/mega prefix slip (µC↔C, MΩ↔Ω)", 9: "a nano/giga prefix slip",
}


def _generic(ref: float, student: float, has_square: bool = False) -> Diagnosis:
    """Slips we can recognise from the numbers alone."""
    if ref == 0:
        return Diagnosis("Calculation Error", "the correct answer is 0 here, so some quantity should have cancelled out",
                         "expected_zero")
    r = student / ref
    if r < 0 and is_close(-student, ref):
        return Diagnosis("Calculation Error",
                         "your magnitude is right but the sign is flipped - check which direction counts as positive",
                         "sign_error")
    if r > 0:
        for factor, note in ((3.6, "km/h ↔ m/s"), (1 / 3.6, "km/h ↔ m/s"), (60.0, "minutes ↔ seconds"),
                             (1 / 60.0, "minutes ↔ seconds"), (3600.0, "hours ↔ seconds"), (1 / 3600.0, "hours ↔ seconds")):
            if is_close(r, factor, 0.03):
                return Diagnosis("Unit Error", f"your answer is off by a factor of {factor:.4g} - that is the {note} conversion",
                                 "time_speed_conversion")
        n = round(math.log10(r))
        if n != 0 and is_close(r, 10.0 ** n, 0.03):
            direction = "too big" if n > 0 else "too small"
            return Diagnosis("Unit Error",
                             f"your answer is 10^{abs(n)} times {direction} - typical of "
                             f"{_POW10_NOTE.get(abs(n), 'a unit-conversion slip')}",
                             f"power_of_ten_{n:+d}")
    return Diagnosis("", "", "")      # nothing recognised; caller continues


def _structural(ref: float, student: float, has_square: bool) -> Optional[Diagnosis]:
    if ref == 0:
        return None
    r = student / ref
    if is_close(r, 2.0):
        return Diagnosis("Calculation Error", "your answer is twice the correct value - look for a factor of 2 you added by mistake",
                         "extra_factor_2")
    if is_close(r, 0.5):
        return Diagnosis("Calculation Error", "your answer is half the correct value - look for a factor of 2 you dropped (like the 2 in 2as)",
                         "dropped_factor_2")
    if ref > 0 and student > 0:
        if is_close(student, ref ** 2):
            msg = ("your answer looks like the square of the correct one - did you forget the final square root?"
                   if has_square else "your answer looks like the square of the correct one - did you square something that should not be squared?")
            return Diagnosis("Conceptual Error", msg, "forgot_square_root" if has_square else "extra_square")
        if is_close(student, math.sqrt(ref)):
            return Diagnosis("Conceptual Error", "your answer looks like the square root of the correct one - a quantity that should be squared may have been left alone",
                             "forgot_square")
        if is_close(student, 1 / ref):
            return Diagnosis("Conceptual Error", "your answer is the reciprocal of the correct one - did you flip a fraction or skip the last 1/x step?",
                             "reciprocal")
    return None


def classify_error(correct: float, user: float) -> str:
    """Backwards-compatible: just the bucket name."""
    if is_close(user, correct):
        return "Correct"
    d = _generic(correct, user)
    if d.error_type:
        return d.error_type
    d = _structural(correct, user, False)
    if d:
        return d.error_type
    if correct != 0 and 0.5 < user / correct < 1.5:
        return "Calculation Error"
    return "Conceptual Error"


def diagnose(match: uf.Match, answers_si: list[float], student: float, scale: float,
             accepted: Optional[list[float]] = None) -> Diagnosis:
    """
    answers_si : every valid root of the equation (SI), main one first
    scale      : factor from the unit the answer is expected in to SI (1.0 = SI)
    accepted   : every unit scale the student may legitimately answer in
    """
    # 1) correct - in the expected unit, in another unit used by the question (or SI),
    #    or any other valid root
    for a in answers_si:
        if is_close(student, a / scale):
            return Diagnosis("Correct")
        for sc in accepted or []:
            if sc != scale and is_close(student, a / sc):
                return Diagnosis("Correct", "answered in a different (valid) unit", "other_unit")
    ref_si = answers_si[0]
    ref = ref_si / scale

    # 2) numeric patterns (sign, unit/prefix conversions)
    d = _generic(ref, student)
    if d.error_type:
        return d

    # 3) known slips of THIS formula, evaluated with the student's own numbers
    for label, etype, wrong_si in bv.mistake_values(match):
        for candidate in (wrong_si / scale, wrong_si):
            if not is_close(candidate, ref_si / scale) and is_close(student, candidate, 0.03):
                return Diagnosis(etype, f"it looks like {label}", "formula_slip")

    # 4) other structural patterns
    d = _structural(ref, student, match.equation.has_square)
    if d:
        return d

    # 5) fall back to "how far off"
    if ref != 0 and 0.5 < student / ref < 1.5:
        return Diagnosis("Calculation Error",
                         f"you are close, but not within {TOLERANCE * 100:g}% - re-check your arithmetic and rounding",
                         "arithmetic")
    return Diagnosis("Conceptual Error",
                     "your answer is far from the expected value - re-check which formula applies and which numbers go where",
                     "far_off")


# ==========================================================================
# 4. Answer units, practice problems, explanations
# ==========================================================================
def _fmt(x: float, sig: int = 4) -> str:
    if x == 0:
        return "0"
    text = f"{x:.{sig}g}"
    if "e" in text:                                  # 4e-06 -> 4e-6
        mantissa, exp = text.split("e")
        return f"{mantissa}e{int(exp)}"
    return text


def _round_sig(x: float, sig: int = 2) -> float:
    if x == 0:
        return 0.0
    return round(x, sig - 1 - int(math.floor(math.log10(abs(x)))))


_COMPOUND = {"velocity", "acceleration", "efield"}      # always shown in SI (m/s, m/s², N/C)


def answer_unit(match: uf.Match) -> tuple[str, float, list[float]]:
    """
    (unit to display, its scale to SI, every scale we accept the student's answer in).

    If the question used e.g. cm for the same kind of quantity, we show/expect cm;
    plain SI is always accepted too, and so is any unit used in the question itself.
    """
    kind = match.unknown_var.kind
    same = [q for q in match.inputs.values() if q.kind == kind and not q.implied and q.unit]
    accepted = {1.0} | {q.scale for q in same}
    units = {q.unit for q in same}
    if kind not in _COMPOUND and len(units) == 1 and same[0].scale != 1.0:
        return same[0].unit, same[0].scale, sorted(accepted)
    return uf.SI_SYMBOL.get(kind, ""), 1.0, sorted(accepted)


def make_practice(match: uf.Match, answer_si: float, rng: random.Random) -> Optional[dict]:
    """A fresh problem on the SAME equation with new numbers - answer computed by the engine."""
    eq = match.equation
    for _ in range(40):
        new_inputs = {}
        for sym, q in match.inputs.items():
            nv = 0.0 if q.value == 0 else _round_sig(q.value * rng.choice([0.5, 0.75, 1.25, 1.5, 2, 2.5, 3, 4]))
            new_inputs[sym] = uf.Quantity(nv, q.kind, q.unit, q.scale, q.label, q.hint, implied=q.implied)
        trial = uf.Match(eq, match.unknown, new_inputs, [])
        try:
            ans, _ = bv.solve_match(trial)
        except bv.EngineError:
            continue
        if ans == 0 or not math.isfinite(ans) or (ans > 0) != (answer_si > 0):
            continue
        given = []
        for sym, q in new_inputs.items():
            unit = q.unit if q.unit else uf.SI_SYMBOL[q.kind]
            sc = q.scale if q.unit else 1.0
            shown = sym.replace("_o", "")
            given.append(f"{eq.vars[sym].desc.lower()} {shown} = {_fmt(q.value / sc, 3)} {unit}".strip())
        extra = "".join(f" (take {s} = {v.const:g} {uf.SI_SYMBOL.get('acceleration')})"
                        for s, v in eq.vars.items() if s == "g" and v.const)
        uv = match.unknown_var
        unit, scale, _ = answer_unit(uf.Match(eq, match.unknown, new_inputs, []))
        problem = (f"Given: {', '.join(given)}{extra}. "
                   f"Find the {uv.desc.lower()} ({match.unknown.replace('_o', '')}) using {eq.name}.")
        return {"problem": problem, "answer": float(f"{ans / scale:.4g}"), "unit": unit}
    return None


KID_EXPLANATIONS = {
    "velocity": "Velocity is how fast something moves and in which direction - like how quickly your bike rolls down the street.",
    "acceleration": "Acceleration is how quickly your speed changes. Press the pedal harder and the acceleration is bigger!",
    "time": "Time is how long something takes - the seconds ticking by on a clock.",
    "length": "Distance is how far apart two places are, like the number of steps from your door to your friend's door.",
    "mass": "Mass is how much 'stuff' is inside an object - a bowling ball has far more than a balloon.",
    "force": "A force is a push or a pull. Kicking a ball is a force!",
    "energy": "Energy is the ability to make things happen - move, heat up or light up. Work is energy being passed on when a force moves something.",
    "power": "Power tells you how fast energy is being used - a bright bulb uses energy faster than a dim one.",
    "charge": "Electric charge is a tiny property of things that makes them push or pull each other - it is the static that makes your hair stand up.",
    "potential": "Voltage is the 'push' that moves electricity through a wire, a bit like water pressure in a pipe.",
    "current": "Current is how much electricity flows past a point each second, like how much water flows down a river.",
    "resistance": "Resistance is how hard it is for electricity to get through, like a narrow pipe slowing water down.",
    "efield": "An electric field is the invisible 'zone of influence' around a charge that pushes or pulls other charges.",
    "dimensionless": "Magnification just says how many times bigger (or smaller) the image looks than the real thing.",
}


def _numbers_in(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text))


_ai_client = None


def _gemini():
    """Gemini client, or None if there is no key / package. Never raises."""
    global _ai_client
    if _ai_client is None:
        if not GEMINI_API_KEY:
            _ai_client = False
        else:
            try:
                from google import genai
                from google.genai import types
                _ai_client = genai.Client(api_key=GEMINI_API_KEY,
                                          http_options=types.HttpOptions(timeout=8000))
            except Exception as exc:          # pragma: no cover
                log.warning("Gemini unavailable: %s", exc)
                _ai_client = False
    return _ai_client or None


def _ask_gemini(prompt: str) -> Optional[str]:
    client = _gemini()
    if client is None:
        return None
    try:
        return (client.models.generate_content(model=GEMINI_MODEL, contents=prompt).text or "").strip() or None
    except Exception as exc:                  # network, quota, timeout...
        log.warning("Gemini call failed: %s", exc)
        return None


def build_feedback(diag: Diagnosis, match: uf.Match) -> str:
    """Deterministic, always available."""
    eq = match.equation.name
    if diag.is_correct:
        extra = " (in a different but valid unit)" if diag.tag == "other_unit" else ""
        return (f"Spot on{extra} - your answer matches the worked solution. "
                "Try the practice problem below to lock the idea in.")
    return (f"Not quite - {diag.message}. "
            f"Re-do that step with {eq}; the worked solution shows every line so you can compare.")


def polish_with_ai(feedback: str, practice: str) -> tuple[str, str]:
    """
    Optional: let Gemini make the wording friendlier. It may NOT change any number -
    if it does (or fails) we keep our own deterministic text.
    """
    prompt = (
        "You are a warm physics tutor. Rewrite the two texts below to sound friendly and encouraging.\n"
        "RULES: keep every number and unit EXACTLY as written; add no new facts or numbers; "
        "do not reveal any final answer; the feedback must be at most 2 sentences; "
        "the practice problem must stay one short paragraph; no markdown.\n"
        "Reply in exactly this format:  FEEDBACK ||| PRACTICE\n\n"
        f"FEEDBACK: {feedback}\nPRACTICE: {practice}"
    )
    reply = _ask_gemini(prompt)
    if reply and reply.count("|||") == 1:
        new_fb, new_pr = (p.strip() for p in reply.split("|||"))
        new_fb = re.sub(r"^FEEDBACK:\s*", "", new_fb)
        new_pr = re.sub(r"^PRACTICE:\s*", "", new_pr)
        if new_fb and (not practice or new_pr) and \
                _numbers_in(feedback) <= _numbers_in(new_fb) and _numbers_in(practice) <= _numbers_in(new_pr):
            return new_fb, new_pr
    return feedback, practice


def get_simple_explanation(concept: str = "", kind: str = "") -> str:
    """'Explain like I'm 10' - works offline; Gemini only adds variety."""
    base = KID_EXPLANATIONS.get(kind) or next(
        (v for k, v in KID_EXPLANATIONS.items() if k in concept.lower()), None)
    ai = _ask_gemini(f"Explain the physics idea '{concept or kind}' to a 10-year-old in at most 2 sentences. No markdown.") \
        if (concept or kind) else None
    return ai or base or "Physics is just the rulebook of how everything moves, pushes and glows around us."


# ==========================================================================
# 5. Orchestration
# ==========================================================================
def solve_problem(text: str, student_answer: float, rng: Optional[random.Random] = None) -> dict:
    """Parse -> match -> solve -> diagnose -> explain. Raises ProblemError."""
    rng = rng or random.Random()
    parsed = parse_problem(text)
    understood = describe_understood(parsed)
    if not parsed.quantities:
        raise ProblemError("I could not find any numbers with units. Try e.g. "
                           "'u = 0 m/s, a = 2 m/s^2, t = 5 s. Find s.'", understood)

    matches = uf.find_matches(parsed.quantities, parsed.target)
    if not matches:
        want = f" for '{parsed.target.text}'" if parsed.target else ""
        raise ProblemError(f"I could not find a formula I can solve{want} with those values. "
                           "Check the numbers/units I read below, or add the missing quantity.", understood)
    match = matches[0]
    try:
        answer_si, others = bv.solve_match(match)
    except bv.EngineError as exc:
        raise ProblemError(str(exc), understood)

    unit, scale, accepted = answer_unit(match)
    diag = diagnose(match, [answer_si] + others, student_answer, scale, accepted)
    correct = answer_si / scale
    unit_txt = f" {unit}" if unit else ""
    practice = make_practice(match, answer_si, rng)
    feedback = build_feedback(diag, match)
    practice_text = practice["problem"] if practice else ""
    feedback, practice_text = polish_with_ai(feedback, practice_text)
    if practice:
        practice["problem"] = practice_text

    if correct == 0:
        error_pct = 0.0 if student_answer == 0 else 100.0
    else:
        # distance to the closest acceptable form of the answer
        error_pct = min(abs(student_answer - answer_si / sc) / abs(answer_si / sc) * 100 for sc in accepted)
        error_pct = min(error_pct, 1e6)

    var = match.unknown_var
    note = None
    if parsed.target is None and len(matches) > 1:
        note = (f"The question did not say what to find, so I solved for {var.desc.lower()}. "
                "Add 'Find the ...' to choose something else.")
    return {
        "target": {"variable": match.unknown.replace("_o", ""), "description": var.desc},
        "equation_used": match.equation.name,
        "correct_answer": float(f"{correct:.6g}"),
        "answer_unit": unit,
        "student_answer": student_answer,
        "error_percentage": round(error_pct, 2),
        "is_correct": diag.is_correct,
        "error_type": diag.error_type,
        "diagnosis": diag.message,
        "mistake_tag": diag.tag,
        "explanation": f"{feedback}|||{practice_text}",     # old "feedback|||problem" format
        "feedback": feedback,
        "practice": practice,
        "working": bv.working(match, answer_si, f"{_fmt(correct)}{unit_txt}"),
        "other_solutions": [float(f"{o / scale:.6g}") for o in others],
        "understood": understood,
        "note": note,
        "alternatives": [{"equation": m.equation.name, "unknown": m.unknown.replace("_o", "")} for m in matches[1:4]],
        "topic": match.equation.topic,
        "raw_concept": var.desc,
        "concept_kind": var.kind,
    }


# ==========================================================================
# 6. Logging (local file always; BigQuery if configured)
# ==========================================================================
_bq_client = None
_log_lock = threading.Lock()


def _bigquery():
    global _bq_client
    if _bq_client is None:
        try:
            from google.cloud import bigquery
            _bq_client = bigquery.Client()
        except Exception as exc:
            log.warning("BigQuery disabled: %s", exc)
            _bq_client = False
    return _bq_client or None


def log_attempt(result: dict, student_id: str = "default") -> None:
    """Never raises - logging must not break a student's request. Call from a background task."""
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "concept": str(result["raw_concept"]),
        "correct_value": float(result["correct_answer"]),
        "student_value": float(result["student_answer"]),
        "error_percent": float(result["error_percentage"]),
        "accuracy": bool(result["is_correct"]),
        "error_type": str(result["error_type"]),
    }
    try:
        with _log_lock:
            os.makedirs(os.path.dirname(LOG_FILE) or ".", exist_ok=True)
            with open(LOG_FILE, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({**row, "student_id": student_id, "equation": result["equation_used"],
                                     "topic": result["topic"], "tag": result["mistake_tag"]}) + "\n")
    except OSError as exc:
        log.warning("local log failed: %s", exc)
    if BQ_TABLE:
        client = _bigquery()
        if client:
            try:
                from google.cloud import bigquery
                job = client.load_table_from_json(
                    [row], BQ_TABLE, job_config=bigquery.LoadJobConfig(write_disposition="WRITE_APPEND"))
                job.result()
            except Exception as exc:
                log.warning("BigQuery log failed: %s", exc)
