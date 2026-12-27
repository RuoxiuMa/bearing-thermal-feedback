from dataclasses import replace
from math import sqrt

from .cases import conditions
from .options import C as C
from .options import CFG, prop
from .options import Option as Option
from .parameters import INPUT

NAME = INPUT["id"]
tin = INPUT["inlet_C"]
flow = INPUT["mass_kg_s"] * 60000 / prop(tin)[0]
grid = replace(
    CFG.grid,
    dn_mm_rpm=(INPUT["dn_mm_rpm"],),
    inlet_c=(tin,),
    axial_N=INPUT["axial_N"],
    per_bearing_L_min=flow,
)
CFG = replace(CFG, grid=grid)
CASE = dict(next(conditions(CFG)), case=NAME)
TI = CASE["inlet_C"]
M = CASE["mass_kg_s"]


def enthalpy(t):
    return (t - TI) * (CFG.oil.cp_intercept + 0.5 * CFG.oil.cp_slope * (t + TI))


def invert(h):
    return TI + 2 * h / (CASE["cp_J_kgK"] + sqrt(CASE["cp_J_kgK"] ** 2 + 2 * CFG.oil.cp_slope * h))
