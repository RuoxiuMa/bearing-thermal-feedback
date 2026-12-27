"""Join accepted solver results to measurements and a paired design."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .feedback import compute, read, same, write

CHECKS = ("macro_converged", "replayed", "holdouts", "substeps", "passed")


def get(folder, key):
    return json.loads((folder / f"{key}.json").read_bytes())


def extract(folder, observation):
    """Require both solver acceptance and explicit selection by the investigator."""
    folder = Path(folder)
    if (folder / "failed.json").exists():
        raise ValueError(f"Failed run: {folder}")
    status = get(folder, "portable")
    if not all(status.get(k) is True for k in CHECKS):
        raise ValueError(f"Unaccepted run: {folder}")
    a, config = get(folder, "main"), get(folder, "input")
    if a.get("passed") is not True:
        raise ValueError(f"No converged endpoint: {folder}")
    raw, info, r, t = config["case"], a["info"], a["r"], a["thermal"]
    source = info["case"]
    if (info["model"] != config["settings"]["model"] or raw["id"] != source["case"]
            or source["case"] != observation["case"] or info["model"] != observation["state"]):
        raise ValueError(f"Model or case mismatch: {folder}")
    for name in ("inlet_C", "mass_kg_s", "axial_N", "dn_mm_rpm"):
        same(raw[name], source[name], name)
    race = sum(r[side + term + "W"] for side in "内外"
               for term in ("滞后", "差动", "自旋", "压差流"))
    return dict(case=source["case"], state=info["model"], accepted=1,
                inlet=source["inlet_C"], mass=source["mass_kg_s"],
                load=source["axial_N"] / 1000, rpm=source["rpm"],
                observed=float(observation["observed"]), outer=t["外径均温C"],
                outlet=t["回油混温C"], oil=t["回油焓增W"] / 1000,
                heat=t["热源合计W"] / 1000, contact=race / 1000,
                guide=r["引导W"] / 1000, cage=r["架速rpm"],
                turns=a["iterations"][-1]["统计转数"])


def convert(design, output):
    rows = []
    for row in read(design / "runs.csv"):
        if row.get("accepted") != "1":
            raise ValueError("Unreviewed row in runs.csv")
        rows.append(extract(design / row["folder"], row))
    pairs = read(design / "pairs.csv")
    compute(rows, pairs)
    output.mkdir(parents=True, exist_ok=False)
    write(output / "states.csv", rows)
    write(output / "pairs.csv", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.design, args.output)
