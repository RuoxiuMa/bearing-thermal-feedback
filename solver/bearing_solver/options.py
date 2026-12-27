from dataclasses import dataclass

from .cases import properties
from .config import load_config
from .geometry import cold_geometry

CFG = load_config()

C = cold_geometry(CFG)


def prop(t):
    x = properties(CFG.oil, t)
    return x["rho_kg_m3"], x["mu_Pa_s"], x["cp_J_kgK"]


@dataclass(frozen=True)
class Option:
    # 边界值均为研究假设。结构和供油由算例输入。
    boundary: str = "friction"  # friction 为原十二项，ports 为包括轴内供油加速及旋流的扩大控制体
    thermal: str = "oil"  # fixed 冻结，oil 仅更新换热物性，fit 另更新配合
    loaded: bool = False
    shaft_fit_um: float = 0.0
    swirl: str = "given"
    ambient: float = 25.0
    frame: float = 45.0
    solid_k: float = 46.0
    oil_k: float = 0.1426
    shaft_path: float = 0.16
    housing_path: float = 0.09
    span: float = 0.14
    seat_h: float = 15.0
    air_k: float = 0.031
    rough_um: float = 0.8
    slope: float = 0.085
    hardness_GPa: float = 3.0
    microgap_um: float = 4.0
    outer_fit_um: float = 0.0  # 相对装配基准的直径过盈增量
    capture: float = 1.0
    bypass: float = 0.0
    back: float = 0.5
    branch_skew: float = 0.0
    wet_ball: float = 0.75
    wet_ring: float = 0.75
    wet_cage: float = 0.50
    exchange: float = 1.0
    guide_oil: float = 1.0
    outlet_fraction: float = 1.0
    azimuth: float = 0.0
    partition: str = "P3"
    power: float = 1.0

    def check(self):
        if self.swirl not in ("given", "momentum") or (
            self.swirl == "momentum" and self.boundary != "ports"
        ):
            raise ValueError("旋流控制体不匹配")
        if self.thermal not in ("fixed", "oil", "fit") or self.boundary not in ("friction", "ports"):
            raise ValueError("未知控制体或换热开关")
        if self.partition not in ("P3", "solid"):
            raise ValueError("未知分热")
        if not (
            0 < self.capture <= 1
            and 0 <= self.bypass < 1
            and 0 <= self.back <= 1
            and abs(self.branch_skew) < 1
            and abs(self.azimuth) < 1
            and self.power >= 0
            and 0 <= self.guide_oil <= 1
            and 0 <= self.outlet_fraction <= 1
            and all(0 < x <= 1 for x in (self.wet_ball, self.wet_ring, self.wet_cage))
            and min(
                self.solid_k,
                self.oil_k,
                self.shaft_path,
                self.housing_path,
                self.span,
                self.seat_h,
                self.air_k,
                self.rough_um,
                self.slope,
                self.hardness_GPa,
                self.microgap_um,
                self.exchange,
            )
            > 0
        ):
            raise ValueError("热边界、分流或材料参数越界")
        if self.boundary == "ports" and self.power != 1:
            raise ValueError("扩大控制体只对应完整力学输入")
