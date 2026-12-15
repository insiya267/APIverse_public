"""
Bind_Values.py
==============
Takes a Match (equation + the numbers the student gave) and solves it.

Instead of one hand-written binder per equation, every equation is a single
sympy expression in Unit_Formulas.EQUATIONS and is solved for whichever
variable is unknown. Adding a new formula = adding one line there.
"""
from __future__ import annotations

import math
import re

import sympy as sp

from Unit_Formulas import Equation, Match

# kinds that can only be positive in a school-physics problem
_POSITIVE_KINDS = {"time", "mass", "resistance", "power"}


class EngineError(ValueError):
    """Raised when a problem is understood but has no physical solution."""


def _symbols(eq: Equation) -> dict:
    return {name: sp.Symbol(name) for name in eq.vars}


def _parse(expr: str, syms: dict) -> sp.Eq:
    lhs, rhs = expr.split("=")
    return sp.Eq(sp.sympify(lhs, locals=syms), sp.sympify(rhs, locals=syms))


def _numbers(eq: Equation, inputs: dict) -> dict:
    """symbol -> float, with physical constants filled in."""
    vals = {sym: q.value for sym, q in inputs.items()}
    for sym, var in eq.vars.items():
        if var.const is not None:
            vals[sym] = var.const
    return vals


def _solve_numeric(expr: str, eq: Equation, unknown: str, vals: dict) -> list[float]:
    syms = _symbols(eq)
    equation = _parse(expr, syms)
    if syms[unknown] not in equation.free_symbols:
        return []          # this (wrong) variant does not even contain the unknown
    sub = {syms[k]: sp.Float(v) for k, v in vals.items() if k != unknown and k in syms and syms[k] in equation.free_symbols}
    try:
        roots = sp.solve(equation.subs(sub), syms[unknown])
    except (NotImplementedError, ZeroDivisionError, ValueError):
        return []
    out: list[float] = []
    for r in roots:
        try:
            c = complex(sp.N(r))
        except (TypeError, ValueError):
            continue
        if abs(c.imag) > 1e-9 * max(1.0, abs(c.real)) or not math.isfinite(c.real):
            continue
        if not any(math.isclose(c.real, o, rel_tol=1e-9, abs_tol=1e-12) for o in out):
            out.append(c.real)
    return out


def _pick(kind: str, roots: list[float]) -> tuple[float, list[float]]:
    """Choose the physically sensible root; return (chosen, the others)."""
    if not roots:
        raise EngineError("These numbers have no real solution - check the values and units.")
    positive = [r for r in roots if r > 0]
    if kind in _POSITIVE_KINDS or (positive and len(roots) > 1):
        pool = positive or roots
        if kind in _POSITIVE_KINDS and not positive:
            raise EngineError("These numbers give a negative "
                              f"{kind}, which is not physical - re-check the problem.")
        chosen = min(pool)
    else:
        chosen = roots[0]
    return chosen, [r for r in roots if r != chosen]


def solve_match(match: Match) -> tuple[float, list[float]]:
    """Solve a Match. Returns (answer in SI, other valid roots in SI)."""
    eq, unknown = match.equation, match.unknown
    vals = _numbers(eq, match.inputs)
    try:
        roots = _solve_numeric(eq.expr, eq, unknown, vals)
    except ZeroDivisionError:
        raise EngineError("Division by zero - one of the values is 0 where it cannot be.")
    return _pick(match.unknown_var.kind, roots)


# Kept for backwards compatibility with the old API name.
def solve_equation(match: Match) -> float:
    return solve_match(match)[0]


def mistake_values(match: Match) -> list[tuple[str, str, float]]:
    """
    What would the student get if they used a *wrong* version of the formula?
    Returns [(explanation, error_type, value_in_SI)] for every known slip of the
    equation that can be evaluated with these numbers.
    """
    eq, unknown = match.equation, match.unknown
    vals = _numbers(eq, match.inputs)
    out = []
    for label, etype, wrong in eq.mistakes:
        try:
            roots = _solve_numeric(wrong, eq, unknown, vals)
        except ZeroDivisionError:
            continue
        for r in roots:
            out.append((label, etype, r))
    return out


# ---------------------------------------------------------------- worked solution
_PRETTY = [(r"\*\*2", "²"), (r"\*\*3", "³"), (r"\*\*\(1/2\)", "^½"), (r"\*", "·")]


def _pretty(text: str) -> str:
    text = re.sub(r"sqrt\(", "√(", text)
    for pat, rep in _PRETTY:
        text = re.sub(pat, rep, text)
    return text.replace("_o", "")


def _num(x: float) -> str:
    if x == 0:
        return "0"
    if abs(x) >= 1e5 or abs(x) < 1e-3:
        return f"{x:.3g}"
    return f"{x:.4g}"


def working(match: Match, answer_si: float, answer_text: str = "") -> list[str]:
    """Short worked solution: rearranged formula, substitution, result."""
    eq, unknown = match.equation, match.unknown
    syms = _symbols(eq)
    vals = _numbers(eq, match.inputs)
    try:
        sols = sp.solve(_parse(eq.expr, syms), syms[unknown])
    except (NotImplementedError, ValueError):
        return []
    best, best_gap = None, None
    for s in sols:
        try:
            v = complex(sp.N(s.subs({syms[k]: sp.Float(x) for k, x in vals.items() if k != unknown})))
        except (TypeError, ValueError):
            continue
        gap = abs(v - answer_si)
        if best is None or gap < best_gap:
            best, best_gap = s, gap
    if best is None:
        return []
    shown = unknown.replace("_o", "")
    sym_text = _pretty(sp.sstr(best))
    # Swap each symbol for a symbol *named* like its number, so sympy prints the
    # formula's shape without evaluating it: 2*(100 - 5*0)/5**2
    swap = {}
    for k, x in vals.items():
        if k != unknown and syms[k] in best.free_symbols:
            text = _num(x)
            swap[syms[k]] = sp.Symbol(f"({text})" if x < 0 else text)
    num_text = _pretty(sp.sstr(best.xreplace(swap)))
    lines = [f"Use {eq.name}",
             f"Rearrange for {shown}:  {shown} = {sym_text}",
             f"Substitute (SI units):  {shown} = {num_text}"]
    if answer_text:
        lines.append(f"So {shown} = {answer_text}")
    return lines
