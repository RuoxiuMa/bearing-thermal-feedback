"""可选的 20 ℃ 轴对称配合估算。没有支承尺寸或弹性常数时不生成压力。"""

from math import isfinite


def _compliance(a, b, r, E, nu, internal):
    # Lamé 厚筒的单位压力位移，平面应变，向外为正。a=0 允许实心轴。
    if not (0 <= a < b and a <= r <= b and r > 0 and E > 0 and -1 < nu < 0.5):
        raise ValueError("等效圆筒尺寸或弹性常数无效")
    A = (a * a if internal else -b * b) / (b * b - a * a)
    B = (1 if internal else -1) * a * a * b * b / (b * b - a * a)
    return (1 + nu) / E * ((1 - 2 * nu) * A * r + B / r)


def interface(a, b, c, E1, nu1, E2, nu2, overlap):
    """两个同心筒 [a,b]、[b,c]，名义公共半径 b，单边过盈 overlap，SI。"""
    if not all(map(isfinite, (a, b, c, E1, nu1, E2, nu2, overlap))):
        raise ValueError("配合输入非有限数")
    u1 = _compliance(a, b, b, E1, nu1, False)
    u2 = _compliance(b, c, b, E2, nu2, True)
    p = max(0.0, overlap) / (u2 - u1)
    return dict(
        pressure_Pa=p,
        inner_surface_m=p * u1,
        outer_surface_m=p * u2,
        remaining_gap_m=max(-overlap, 0.0),
        closure_error_m=p * (u2 - u1) - max(overlap, 0.0),
    )
