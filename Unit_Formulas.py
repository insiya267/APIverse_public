EQUATIONS = [

    # ---------- KINEMATICS ----------
    {
        "name": "v = u + at",
        "requires": {
            "vel": 2,
            "a": 1,
            "t": 1
        }
    },
    {
        "name": "s = ut + 1/2 at^2",
        "requires": {
            "len": 1,
            "vel": 1,
            "a": 1,
            "t": 1
        }
    },
    {
        "name": "v^2 - u^2 = 2as",
        "requires": {
            "vel": 2,
            "a": 1,
            "len": 1
        }
    },
    {
        "name": "F = ma",
        "requires": {
            "F": 1,
            "m": 1,
            "a": 1
        }
    },
    # ---------- GRAVITATION ----------
    {
        "name": "F = G M m / r^2",
        "requires": {
            "F": 1,
            "m": 2,
            "len": 1
        }
    },
    {
        "name": "g = G M / r^2",
        "requires": {
            "g": 1,
            "m": 1,
            "len": 1
        }
    },

    # ---------- ELECTROSTATICS ----------
    {
        "name": "F = k q1 q2 / r^2",
        "requires": {
            "F": 1,
            "q": 2,
            "len": 1
        }
    },
    {
        "name": "E = F / q",
        "requires": {
            "E": 1,
            "F": 1,
            "q": 1
        }
    },
    {
        "name": "V = k q / r",
        "requires": {
            "V": 1,
            "q": 1,
            "len": 1
        }
    },
    {
        "name": "E = V / r",
        "requires": {
            "E": 1,
            "V": 1,
            "len": 1
        }
    },

    # ---------- OPTICS ----------
    {
        "name": "1/f = 1/v + 1/u",
        "requires": {
            "len": 3   # f, u, v are all lengths
        }
    },
    {
        "name": "M = v / u",
        "requires": {
            "M":1,
            "len": 2
        }
    },
    {
    "name": "V = I R",
    "requires": {
        "v": 1,
        "i": 1,
        "r": 1
    }
}

]

def classify(normalized_pairs):
    # -----------------------------
    # Build availability (counts)
    # -----------------------------
    values = {}

    for value, symbol in normalized_pairs:
        if symbol is None:
            continue
        if symbol not in values:
            values[symbol] = []
        values[symbol].append(value)

    # -----------------------------
    # Equation identification
    # -----------------------------
    solvable_equations = []

    for eq in EQUATIONS:
        total_missing = 0
        missing_symbol = None

        for symbol, required_count in eq["requires"].items():
            available_count = len(values.get(symbol, []))
            missing = required_count - available_count

            if missing < 0:
                missing = 0

            total_missing += missing

            if missing == 1:
                missing_symbol = symbol

            if total_missing > 1:
                break

        if total_missing == 1:
            solvable_equations.append({
                "equation": eq["name"],
                "unknown": missing_symbol
            })

    return values, solvable_equations

def normalize_unit(unit):
    if not unit:
        return None

    # ---- basic cleanup / OCR-proofing ----
    raw = unit.strip()
    u = (
        raw.replace(" ", "")
           .replace("|", "/")
           .replace("\\", "/")
    )

    ul = u.lower()   # lowercase copy for comparisons

    # -----------------
    # Time
    # -----------------
    if ul in {"s", "sec", "second", "seconds"}:
        return "t"

    # -----------------
    # Velocity (counted)
    # -----------------
    if ul in {"m/s", "ms-1", "ms^-1", "mps"}:
        return "vel"

    # -----------------
    # Acceleration
    # -----------------
    if ul in {"m/s2", "m/s^2", "ms-2", "ms^-2"}:
        return "a"

    # -----------------
    # Length / distance (counted)
    # -----------------
    if ul in {"m", "meter", "metre", "meters", "metres"}:
        return "len"

    # -----------------
    # Mass (counted)
    # -----------------
    if ul in {"kg", "kilogram", "kilograms", "kgs"}:
        return "m"

    # -----------------
    # Force
    # -----------------
    if ul in {"n", "newton", "newtons"}:
        return "F"

    # Composite SI force units
    if ul in {
        "kgms-2", "kgm/s2", "kgm/s^2",
        "kgms^-2", "kgm/s^-2"
    }:
        return "F"

    # -----------------
    # Charge (counted)
    # -----------------
    if ul in {"c", "coulomb", "coulombs"}:
        return "q"

    # -----------------
    # Voltage (uppercase V only)
    # -----------------
    if raw in {"V", "Volt", "Volts", "volt", "volts"}:
        return "V"
    # -----------------
    # Current
    # -----------------
    if ul in {"a", "amp", "ampere", "amperes"}:
        return "I"

    # -----------------
    # Resistance
    # -----------------
    if ul in {"ohm", "ω"}:
        return "R"

    # -----------------
    # Power
    # -----------------
    if ul in {"w", "watt", "watts"}:
        return "P"

    # -----------------
    # Optics power (diopter)
    # -----------------
    if ul in {"d", "diopter", "diopters"}:
        return "D"

    # -----------------
    # Unknown / garbage
    # -----------------
    return None