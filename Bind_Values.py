# =========================
# CONSTANTS
# =========================

G = 6.67 * 10**-11
k = 8.99 * 10**9

# =========================
# SOLVE FUNCTIONS (PURE PHYSICS)
# =========================

solve_for_v_u_at = {
    "v": lambda v: v["u"] + v["a"] * v["t"],
    "u": lambda v: v["v"] - v["a"] * v["t"],
    "a": lambda v: (v["v"] - v["u"]) / v["t"],
    "t": lambda v: (v["v"] - v["u"]) / v["a"]
}

solve_for_F_ma = {
    "F": lambda v: v["m"] * v["a"],
    "m": lambda v: v["F"] / v["a"],
    "a": lambda v: v["F"] / v["m"]
}

solve_for_s_ut_at2 = {
    "s": lambda v: v["u"] * v["t"] + 0.5 * v["a"] * v["t"]**2,
    "u": lambda v: (v["s"] - 0.5 * v["a"] * v["t"]**2) / v["t"],
    "a": lambda v: 2 * (v["s"] - v["u"] * v["t"]) / v["t"]**2,
    "t": lambda v: (-v["u"] + (v["u"]**2 + 2*v["a"]*v["s"])**0.5) / v["a"]
}

solve_for_v2_u2_as = {
    "v": lambda v: (v["u"]**2 + 2*v["a"]*v["s"])**0.5,
    "u": lambda v: (v["v"]**2 - 2*v["a"]*v["s"])**0.5,
    "a": lambda v: (v["v"]**2 - v["u"]**2) / (2*v["s"]),
    "s": lambda v: (v["v"]**2 - v["u"]**2) / (2*v["a"])
}

solve_for_F_GMm_r2 = {
    "F": lambda v: G * v["m1"] * v["m2"] / v["r"]**2,
    "m1": lambda v: v["F"] * v["r"]**2 / (G * v["m2"]),
    "m2": lambda v: v["F"] * v["r"]**2 / (G * v["m1"]),
    "r": lambda v: (G * v["m1"] * v["m2"] / v["F"])**0.5
}

solve_for_F_kq1q2_r2 = {
    "F": lambda v: k * v["q1"] * v["q2"] / v["r"]**2,
    "q1": lambda v: v["F"] * v["r"]**2 / (k * v["q2"]),
    "q2": lambda v: v["F"] * v["r"]**2 / (k * v["q1"]),
    "r": lambda v: (k * v["q1"] * v["q2"] / v["F"])**0.5
}

solve_for_e_v_r = {
    "E": lambda v: v["V"] / v["r"],
    "V": lambda v: v["E"] * v["r"],
    "r": lambda v: v["V"] / v["E"]
}

solve_for_f_v_u = {
    "f": lambda v: 1 / (1/v["v"] + 1/v["u"]),
    "v": lambda v: 1 / (1/v["f"] - 1/v["u"]),
    "u": lambda v: 1 / (1/v["f"] - 1/v["v"])
}

solve_for_v_i_r = {
    "V": lambda v: v["I"] * v["R"],
    "I": lambda v: v["V"] / v["R"],
    "R": lambda v: v["V"] / v["I"]
}

# =========================
# BINDING FUNCTIONS
# =========================

def bind_v_u_at(values, unknown):
    vel = values["vel"]

    if unknown == "vel":
        unknown = "v" if len(vel) == 1 else "u"

    vars_ = {}

    if unknown == "v":
        vars_["u"] = vel[0]
        vars_["a"] = values["a"][0]
        vars_["t"] = values["t"][0]
        return solve_for_v_u_at["v"](vars_)

    if unknown == "u":
        vars_["v"] = vel[0]
        vars_["a"] = values["a"][0]
        vars_["t"] = values["t"][0]
        return solve_for_v_u_at["u"](vars_)

    if unknown == "a":
        vars_["u"], vars_["v"] = vel
        vars_["t"] = values["t"][0]
        return solve_for_v_u_at["a"](vars_)

    if unknown == "t":
        vars_["u"], vars_["v"] = vel
        vars_["a"] = values["a"][0]
        return solve_for_v_u_at["t"](vars_)

    raise ValueError("Invalid unknown for v = u + at")


def bind_s_ut_at2(values, unknown):
    vel = values["vel"]
    u = vel[0]
    vars_ = {}

    if unknown == "len":
        vars_["u"] = u
        vars_["a"] = values["a"][0]
        vars_["t"] = values["t"][0]
        return solve_for_s_ut_at2["s"](vars_)

    if unknown == "u":
        vars_["s"] = values["len"][0]
        vars_["a"] = values["a"][0]
        vars_["t"] = values["t"][0]
        return solve_for_s_ut_at2["u"](vars_)

    if unknown == "a":
        vars_["s"] = values["len"][0]
        vars_["u"] = u
        vars_["t"] = values["t"][0]
        return solve_for_s_ut_at2["a"](vars_)

    if unknown == "t":
        vars_["s"] = values["len"][0]
        vars_["u"] = u
        vars_["a"] = values["a"][0]
        return solve_for_s_ut_at2["t"](vars_)

    raise ValueError("Invalid unknown for s = ut + 1/2 at^2")

def bind_F_ma(values, unknown):
    vars_ = {}

    if unknown == "F":
        vars_["m"] = values["m"][0]
        vars_["a"] = values["a"][0]
        return solve_for_F_ma["F"](vars_)

    if unknown == "m":
        vars_["F"] = values["F"][0]
        vars_["a"] = values["a"][0]
        return solve_for_F_ma["m"](vars_)

    if unknown == "a":
        vars_["F"] = values["F"][0]
        vars_["m"] = values["m"][0]
        return solve_for_F_ma["a"](vars_)

    raise ValueError("Invalid unknown for F = ma")

def bind_v2_u2_as(values, unknown):
    vel = values["vel"]
    vars_ = {}

    if unknown == "vel":
        if len(vel) == 1:
            vars_["u"] = vel[0]
            vars_["a"] = values["a"][0]
            vars_["s"] = values["len"][0]
            return solve_for_v2_u2_as["v"](vars_)
        else:
            vars_["v"] = vel[0]
            vars_["a"] = values["a"][0]
            vars_["s"] = values["len"][0]
            return solve_for_v2_u2_as["u"](vars_)

    if unknown == "a":
        vars_["u"], vars_["v"] = vel
        vars_["s"] = values["len"][0]
        return solve_for_v2_u2_as["a"](vars_)

    if unknown == "len":
        vars_["u"], vars_["v"] = vel
        vars_["a"] = values["a"][0]
        return solve_for_v2_u2_as["s"](vars_)

    raise ValueError("Invalid unknown for v^2 = u^2 + 2as")

def bind_F_GMm_r2(values, unknown):
    vars_ = {
        "m1": values["m"][0],
        "m2": values["m"][1],
        "r": values["len"][0]
    }
    return solve_for_F_GMm_r2[unknown](vars_)

def bind_F_kq1q2_r2(values, unknown):
    vars_ = {
        "q1": values["q"][0],
        "q2": values["q"][1],
        "r": values["len"][0]
    }
    return solve_for_F_kq1q2_r2[unknown](vars_)

def bind_e_v_r(values, unknown):
    vars_ = {}

    if unknown == "E":
        vars_["V"] = values["V"][0]
        vars_["r"] = values["r"][0]
        return solve_for_e_v_r["E"](vars_)

    if unknown == "V":
        vars_["E"] = values["E"][0]
        vars_["r"] = values["r"][0]
        return solve_for_e_v_r["V"](vars_)

    if unknown == "r":
        vars_["V"] = values["V"][0]
        vars_["E"] = values["E"][0]
        return solve_for_e_v_r["r"](vars_)

    raise ValueError("Invalid unknown for E = V / r")

def bind_f_v_u(values, unknown):
    lens = values["len"]
    vars_ = {}

    if unknown == "f":
        vars_["u"], vars_["v"] = lens
    elif unknown == "u":
        vars_["f"], vars_["v"] = lens
    elif unknown == "v":
        vars_["f"], vars_["u"] = lens
    else:
        raise ValueError("Invalid unknown for optics equation")

    return solve_for_f_v_u[unknown](vars_)

def bind_v_i_r(values, unknown):
    vars_ = {}

    if unknown == "V":
        vars_["I"] = values["I"][0]
        vars_["R"] = values["R"][0]
        return solve_for_v_i_r["V"](vars_)

    if unknown == "i":
        vars_["V"] = values["V"][0]
        vars_["R"] = values["R"][0]
        return solve_for_v_i_r["I"](vars_)

    if unknown == "r":
        vars_["V"] = values["V"][0]
        vars_["I"] = values["I"][0]
        return solve_for_v_i_r["R"](vars_)

    raise ValueError("Invalid unknown for V = I R")

# =========================
# SOLVER REGISTRY
# =========================

SOLVER_REGISTRY = {
    "v = u + at": bind_v_u_at,
    "s = ut + 1/2 at^2": bind_s_ut_at2,
    "v^2 - u^2 = 2as": bind_v2_u2_as,
    "F = ma": bind_F_ma,
    "F = G M m / r^2": bind_F_GMm_r2,
    "F = k q1 q2 / r^2": bind_F_kq1q2_r2,
    "1/f = 1/v + 1/u": bind_f_v_u,
    "V = I R": bind_v_i_r
}

# =========================
# PUBLIC ENTRY POINT
# =========================

def solve_equation(equation_name, values, unknown):
    if equation_name not in SOLVER_REGISTRY:
        raise ValueError(f"No solver registered for {equation_name}")
    return SOLVER_REGISTRY[equation_name](values, unknown)