from types import SimpleNamespace

from .conditions import CFG, M


def route(o):
    o.check()
    a = M * o.capture * (1 - o.bypass)
    s = CFG.supply
    m = (a * s.race, a * s.land_1 * (1 + o.branch_skew), a * s.land_2 * (1 - o.branch_skew))
    bypass = M * o.capture * o.bypass
    missed = M * (1 - o.capture)
    out = (m[0] + o.back * sum(m[1:]), (1 - o.back) * m[1], (1 - o.back) * m[2], bypass, missed)
    if abs(sum(out) - M) > 1.0e-13:
        raise ArithmeticError("回油质量不平衡")
    return SimpleNamespace(active=a, branch=m, out=out)
