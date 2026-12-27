"""单腔稳态轴向角动量控制体。所有变量以 SI 表示，功率正值为流体所得或对内发热。"""

from math import asin, cos, expm1, pi, sin, sqrt

from scipy.optimize import brentq

from .conditions import CFG, C, Option, prop
from .parameters import require


def geometry(p, b, tc, renew=1.0, law="turbulent"):
    # 仅用输入、热态几何和赫兹预估。按整条椭圆扫掠带剔除，避免把接触剪切重复算为外壁摩擦。
    case = b["case"]
    R, z, rm, wi = p["R"], p["balls"], p["rm"], p["wi"]
    cage = C.cage
    sc = b["expansion"]["cage"]
    width = cage.width_m * sc
    o = Option()
    rho, mu, _ = prop(tc)
    V = 2 * pi * rm * 2 * R * width - z * 4 * pi * R**3 / 3 - p["mc"] / b["assumptions"]["cage_density"]
    vol = V * case["xcav_fraction"]
    out = {}
    for j, (key, race, sign, tag) in enumerate(
        [("i", C.inner, -1, "inner"), ("o", C.outer, 1, "outer")]
    ):
        seed = b["seed"]
        k = min(1023, int(1024 * cos(seed["a" + key])))
        pk, ratio = p["hertz"][j][k * 3 + 1 : k * 3 + 3]
        aa = sqrt(1.5 * seed["q" + key] ** (2 / 3) * ratio / (pi * pk))
        half = asin((race.edge_z_high_m - race.edge_z_low_m) / (2 * race.curvature_m))
        f = b["expansion"][tag]
        rr = race.contact.r_m * f
        groove = (
            4
            * pi
            * race.curvature_m
            * (race.center.r_m * half + sign * race.curvature_m * sin(half))
            * f
            * f
        )
        land = (
            2
            * pi
            * race.shoulder_radius_m
            * f
            * (
                (cage.width_m - race.edge_z_high_m + race.edge_z_low_m) * f
                - (2 * p["band"] if not j else 0)
            )
        )
        area = groove + land - 4 * pi * rr * aa
        out["A" + key] = o.wet_ring * area
        out["r" + key] = rr
    r1, r2 = cage.inner_radius_m * sc, cage.outer_radius_m * sc
    # 仅计架体两侧端面和内外圆柱剩余面，扣除兜孔开口和双引导带。
    out["Ac"] = o.wet_cage * (
        2 * pi * ((r1 + r2) * width + r2 * r2 - r1 * r1)
        - 2 * z * pi * (0.5 * sc * cage.pocket_diameter_m) ** 2
        - 4 * pi * p["rg"] * p["band"]
    )
    out["rc"] = (r1 + r2) / 2
    s = CFG.supply
    m = case["mass_kg_s"]
    frac = s.race + (s.land_1 + s.land_2) * o.back
    Iin = m * (s.race * C.inner.bottom_radius_m**2 + (1 - s.race) * p["rg"] ** 2)
    Iout = m * (frac * rm**2 + (1 - frac) * p["rg"] ** 2)
    require(
        min(out.values()) > 0
        and 0 < vol < V
        and Iout >= Iin
        and 0 < renew
        and law in ("laminar", "turbulent"),
        "流体几何",
    )
    return dict(
        **out,
        V=V,
        oil=vol,
        m=m,
        mcav=m * frac,
        rho=rho,
        mu=mu,
        wi=wi,
        Iin=Iin,
        Iout=Iout,
        drive=Iin * wi * wi,
        Ljet=Iin * wi,
        renew=renew,
        law=law,
        z=z,
        R=R,
        rm=rm,
    )


def wall(g, w, wc):
    # 动量厚度基于光滑板平均摩阻，边界层在球间距尺度重新发展。
    # 等效油量分配为待验证闭合假设，先给内面新油，余量在固定壁和架体间按需求分配。
    rho, mu = g["rho"], g["mu"]
    a = {}
    for key, dw in zip("ioc", (g["wi"] - w, -w, wc - w)):
        r = g["r" + key]
        L = 2 * pi * r / g["z"]
        U = r * abs(dw)
        Re = max(1.0, rho * U * L / mu)
        cf = 0.074 * Re ** (-0.2) if g["law"] == "turbulent" else 1.328 / sqrt(Re)
        theta = cf * L / 2
        a.update(
            {
                k + key: v
                for k, v in [
                    ("Re", Re),
                    ("cf", cf),
                    ("theta", theta),
                    ("capacity", theta * g["A" + key]),
                ]
            }
        )
    fresh = min(g["oil"], g["renew"] * g["mcav"] * 2 * pi / (rho * g["wi"]))
    fi = -expm1(-fresh / a["capacityi"])
    left = g["oil"] - a["capacityi"] * fi
    fo = -expm1(-left / (a["capacityo"] + a["capacityc"]))
    for k, f, delta in zip("ioc", (fi, fo, fo), (g["wi"] - w, w, wc - w)):
        coef = 0.5 * rho * a["cf" + k] * g["A" + k] * f * g["r" + k] ** 3
        a["K" + k] = coef
        a["T" + k] = coef * delta * abs(delta)
        a["V" + k] = f * a["capacity" + k]
        a["sat" + k] = f
    v = sum(a["V" + k] for k in "ioc")
    x = (g["oil"] - v) / (g["V"] - v)
    require(0 < x <= 1, "主体相含油率")
    rhom = rho * x + 1.2 * (1 - x)
    mix = mu * x + 1.9e-5 * (1 - x)
    R = g["R"]
    a.update(
        x=x,
        fresh=fresh,
        dragArea=0.5 * rhom * pi * R**2,
        rePerSpeed=2 * R * rhom / mix,
        spinDrag=0.5 * 3.87 * sqrt(rhom * mix) * R**4,
    )
    return a


def ball(g, a, w, u):
    _, r, s, wx, wy, wz = u[:6]
    r = r * 1e-6
    slip = s - w * r
    re = a["rePerSpeed"] * abs(slip)
    x, y = re / 5, re / 263000
    drag = (
        a["dragArea"]
        * (
            24 / a["rePerSpeed"]
            + abs(slip)
            * (2.6 * x / (1 + x**1.52) + 0.411 * y**0.06 / (1 + y**8) + 0.25 * re / (1e6 + re))
        )
        * slip
    )
    return g["z"] * (r * drag + a["spinDrag"] * ((wx - w) ** 2 + wy**2 + wz**2) ** 0.25 * (wx - w))


def close(d):
    # 由实际积分所得球与架的反矩独立求旋流根。将预测与回代差额显式列入背景功，下一轮返回动力学。
    c = d.meta["cavity"]
    g, w0 = c["g"], c["w"]
    tc, pc = d.tc, d.pc
    tb = d.torque - tc

    def eq(w):
        a = wall(g, w, d.omega)
        return g["Ljet"] + a["Ti"] + tb + tc - a["To"] - g["Iout"] * w

    w = brentq(eq, 0, g["wi"], xtol=1.0e-10)
    a = wall(g, w, d.omega)
    Tb = ball(g, a, w, d.v8)
    d.meta["lag8"] = d.torque - Tb - a["Tc"]
    ke = 0.5 * g["Iout"] * w * w
    mix = 0.5 * g["drive"] - g["Ljet"] * w + ke
    qi = a["Ti"] * (g["wi"] - w)
    qo = a["To"] * w
    qc = pc - tc * w
    qb = tb * (w0 - w)
    pi = a["Ti"] * g["wi"]
    total = 0.5 * g["drive"] + mix + qi + qo + qc + qb
    bg = -d.r["油气背景功W"]
    expected = g["drive"] + pi + bg - ke
    require(
        abs(total - expected) < 1.0e-5
        and abs(bg - tb * w0 - pc) < 1.0e-6
        and min(qi, qo, qc, mix, qb + d.r["拖曳W"] + d.r["搅油W"]) >= 0,
        "流体功率不守恒",
    )
    ref = g["Ljet"] + a["Ti"] + abs(tb) + abs(tc)
    return dict(
        当前旋流rad_s=w,
        预测旋流rad_s=w0,
        旋流比=w / d.omega,
        轴输入W=d.r["滚道输入W"] + d.r["引导输入W"] + pi,
        十二项W=d.r["总损失W"],
        法向净功W=d.r["法向净功项W"],
        动能变化率W=d.r["动能变化率W"],
        供油加速总功W=g["drive"],
        出口动能W=ke,
        流体所得背景功W=bg,
        内圈流体轴功W=pi,
        射流输入矩Nm=g["Ljet"],
        出口角动量流Nm=w * g["Iout"],
        钢球反矩Nm=tb,
        架反矩Nm=tc,
        架传功W=pc,
        内壁输入矩Nm=a["Ti"],
        外壁输出矩Nm=a["To"],
        角动量余差Nm=eq(w),
        回代前余差Nm=eq(w0),
        回代前余差百分数=100 * abs(eq(w0)) / ref,
        球相对功修正W=qb,
        供油沉积W=0.5 * g["drive"],
        混合耗散W=mix,
        内壁耗散W=qi,
        外壁耗散W=qo,
        架表面耗散W=qc,
        附加净热W=total,
        功率恒等差W=total - expected,
        架反矩复核Nm=a["Tc"],
        含油率差=abs(a["x"] - c["a"]["x"]),
        wall=a,
    )
