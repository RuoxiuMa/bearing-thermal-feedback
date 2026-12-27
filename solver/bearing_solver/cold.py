from functools import lru_cache

from .conditions import CASE, CFG
from .model import make


@lru_cache(None)
def cold():
    p, info = make("F1", cfg=CFG)
    info["case"]["case"] = CASE["case"]
    if info["case"] != CASE:
        raise ValueError("工况边界不一致")
    return p, info
