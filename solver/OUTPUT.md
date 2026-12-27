# Output fields and checks · 输出字段与复核

Every `run` writes to a new local folder. File names are stable. Several keys use the Chinese names from the physical model. Read JSON with UTF-8 and load NPZ arrays using `allow_pickle=False`. Keep the files from one run together.

| File | Interpretation |
| --- | --- |
| `input.json` | Selected case, model, mesh, time integration and initialization. |
| `history.json` | Outer iteration log. A partial log records progress only. |
| `main.json` | Terminal model, single-bearing heat balance, double-support balance, losses, and iteration log. |
| `main_field.npz` | Inner and outer film vectors, contact states, response tables and step sizes. |
| `main_trajectory.npz` | Mechanical trajectory and RK4 substep statistics for the final iteration. |
| `main_sample.json` | Direct holdout solutions and response estimates on the two raceways. |
| `portable.json` | Overall terminal decision after convergence, replay, substep and holdout checks. |
| `failed.json` | Exception marker when an attempted run cannot finish. |

For an accepted run, the following code reads the two temperatures, power totals and cage speed. Pass the directory you actually created.

```python
import json
from pathlib import Path

folder = Path("runs/base")
result = json.loads((folder / "portable.json").read_bytes())
if result["passed"] is not True or (folder / "failed.json").exists():
    raise ValueError("Unaccepted result")

a = json.loads((folder / "main.json").read_bytes())
r, t, m = a["r"], a["thermal"], a["mechanical"]
race_W = sum(r[side + term + "W"] for side in "内外"
             for term in ("滞后", "差动", "自旋", "压差流"))
print({
    "case": a["info"]["case"]["case"],
    "model": a["info"]["model"],
    "window_revolutions": a["iterations"][-1]["统计转数"],
    "od_C": t["外径均温C"],
    "return_C": t["回油混温C"],
    "oil_heat_W": t["回油焓增W"],
    "source_W": t["热源合计W"],
    "shaft_W": m["轴输入W"] + m["供油加速总功W"],
    "race_W": race_W,
    "guide_W": r["引导W"],
    "cage_rpm": r["架速rpm"],
})
```

单套热源合计包含附加边界贡献。十二项损失合计 `r["总损失W"]` 与单套热源合计 `thermal["热源合计W"]` 采用不同控制体。油携热由出口焓与入口焓之差及质量流量求得。轴功率还须计入供油加速总功。外径均温为两个外径测点的算术平均，回油混温由多支路汇合后的总焓反求。温升采用各温度减本工况的入口温度，单位 K。同一工况的四态比较须同时列出实际末窗转数。

## Tested scope

The public synthetic example was exercised with Python 3.13.14, NumPy 2.4.6, SciPy 1.18.0 and PowerShell 7.6.9 on Windows. The command `python -m unittest discover -s tests -v` ran twelve tests with zero failures and zero skips. Additional regressions cover process startup and failure handling, UTF-8 redirection, separation of diagnostics from JSON, invalid warm states and solver error classification. The checks cover feedback wiring, flow and enthalpy balances, invalid inputs and overwrite protection, trial guards, stationary films and an integrated short pass with replay and ten holdouts. The short integration produced 13,500 records, a single-bearing heat residual of approximately 1.2×10⁻⁹ W and a double-support heat residual of approximately 2.4×10⁻⁹ W. These figures are **synthetic software checks**.

Both initial films were also solved on the 28 × 14 grid with four layers per half-film. A separate reduced-grid one-iteration test confirmed that an incomplete outer solution remains marked unaccepted. No complete 24-iteration study or comparison with experimental observations is included in these checks.

## Source map

| Model component | Source |
| --- | --- |
| Input and temperature routing | [parameters.py](bearing_solver/parameters.py), [conditions.py](bearing_solver/conditions.py), [paths.py](bearing_solver/paths.py) |
| Assembly, thermal expansion, Hertz load | [geometry.py](bearing_solver/geometry.py), [path_geometry.py](bearing_solver/path_geometry.py), [hertz.py](bearing_solver/hertz.py) |
| Oil properties, layered flow, heat and traction | [oil.py](bearing_solver/oil.py), [field.py](bearing_solver/field.py), [flux.py](bearing_solver/flux.py), [rheology.py](bearing_solver/rheology.py) |
| Newton and continuation | [newton.py](bearing_solver/newton.py), [search.py](bearing_solver/search.py), [rescue.py](bearing_solver/rescue.py), [contact.py](bearing_solver/contact.py) |
| Transient dynamics and interpolation | [Dynamics.cs](bearing_solver/Dynamics.cs), [engine.py](bearing_solver/engine.py), [dense.py](bearing_solver/dense.py) |
| Heat sources, control volume, nodal temperatures | [momentum.py](bearing_solver/momentum.py), [thermal.py](bearing_solver/thermal.py), [network.py](bearing_solver/network.py) |
| Outer equilibrium, records and checks | [kernel.py](bearing_solver/kernel.py), [iteration.py](bearing_solver/iteration.py), [replay.py](bearing_solver/replay.py) |
