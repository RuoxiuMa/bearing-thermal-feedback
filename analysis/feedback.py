"""Endpoint and paired contrasts. Power is in kW, temperature in deg C."""
from __future__ import annotations
import argparse
import csv
import math
from pathlib import Path

STATES = ("M101", "Vc_only", "Vf_only", "M111")
NUMERIC = ("inlet", "mass", "load", "rpm", "outer", "outlet", "oil", "heat",
           "contact", "cage", "guide", "turns", "observed")
COMMON = ("inlet", "mass", "load", "rpm", "observed")


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    if not rows:
        raise ValueError("Empty result set")
    with Path(path).open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cp(t1, t2):
    """Exact interval mean for cp(t) = 1.7632 + 0.0024171 t kJ/(kg K)."""
    return 1.7632 + 0.00120855 * (t1 + t2)


def same(x, y, what):
    if not math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-8):
        raise ValueError(f"{what} mismatch: {x}, {y}")


def group(rows):
    cases = {}
    for row in rows:
        n, tag = row["case"], row["state"]
        block = cases.setdefault(n, {})
        if not n or tag not in STATES or tag in block or str(row["accepted"]) != "1":
            raise ValueError(f"Missing, duplicate or rejected record: {n}/{tag}")
        x = {k: float(row[k]) for k in NUMERIC}
        if not all(map(math.isfinite, x.values())) or min(x["mass"], x["turns"]) <= 0:
            raise ValueError(f"Invalid values: {n}/{tag}")
        if not x["turns"].is_integer() or min(x["inlet"], x["outlet"]) <= -273.15:
            raise ValueError(f"Invalid temperatures or window: {n}/{tag}")
        a, b = x["inlet"], x["outlet"]
        same(x["oil"], x["mass"] * cp(a, b) * (b - a), n + "/enthalpy")
        if block:
            other = next(iter(block.values()))
            for k in COMMON:
                same(x[k], other[k], n + "/" + k)
        block[tag] = x
    return cases


def endpoint(n, states):
    if set(states) not in ({"M101", "M111"}, set(STATES)):
        raise ValueError(f"{n} needs a pair or all four states")
    a, b = states["M101"], states["M111"]
    q = b["oil"] - a["oil"]
    resistance = 1 / (b["mass"] * cp(a["outlet"], b["outlet"]))
    dtheta = (b["outer"] - b["outlet"]) - (a["outer"] - a["outlet"])
    delta = b["outer"] - a["outer"]
    same(delta, resistance * q + dtheta, n + "/transport")
    ec = ef = inter = None
    if len(states) == 4:
        ec = states["Vc_only"]["outer"] - a["outer"]
        ef = states["Vf_only"]["outer"] - a["outer"]
        inter = delta - ec - ef
    return dict(case=n, q=q, R=resistance, dtheta=dtheta, delta=delta,
                Ec=ec, Ef=ef, I=inter, states=len(states),
                windows="/".join(str(int(states[s]["turns"])) for s in STATES if s in states))


def contrast(pair, cases, terms):
    """Compare the two cases, varying only one operating input."""
    a, b = pair["start"], pair["end"]
    u, v = cases[a], cases[b]
    kind = pair["kind"]
    if kind not in ("mass", "load") or a == b:
        raise ValueError("Expected a mass or load contrast")
    for k in ("inlet", "rpm", "mass", "load"):
        if k != kind:
            same(u["M111"][k], v["M111"][k], "paired " + k)
    if v["M111"][kind] <= u["M111"][kind]:
        raise ValueError("Endpoint order must be increasing")
    x, y = terms[a], terms[b]
    frozen = v["M101"]["outer"] - u["M101"]["outer"]
    active = v["M111"]["outer"] - u["M111"]["outer"]
    measured = v["M111"]["observed"] - u["M111"]["observed"]
    dv = active - frozen
    same(dv, y["delta"] - x["delta"], "difference in differences")
    dq, dr = y["q"] - x["q"], y["R"] - x["R"]
    aq = dq * (y["R"] + x["R"]) / 2
    ar = dr * (y["q"] + x["q"]) / 2
    at = y["dtheta"] - x["dtheta"]
    same(dv, aq + ar + at, "symmetric transport")
    same(dv, dq*x["R"] + dr*y["q"] + at, "left allocation")
    same(dv, dq*y["R"] + dr*x["q"] + at, "right allocation")
    dc = df = di = closure = None
    if x["states"] == y["states"] == 4:
        dc, df, di = (y[k] - x[k] for k in ("Ec", "Ef", "I"))
        same(dv, dc + df + di, "region closure")
        closure = dv - dc - df - di
    windows = {z["turns"] for f in (u, v) for z in f.values()}
    return dict(pair=pair["pair"], start=a, end=b, kind=kind, measured=measured,
                frozen=frozen, active=active, error=active-measured, DV=dv,
                AQ=aq, AR=ar, Atheta=at, transport_error=dv-aq-ar-at,
                AQ_left=dq*x["R"], AQ_right=dq*y["R"], AR_left=dr*y["q"],
                AR_right=dr*x["q"], dEc=dc, dEf=df, dI=di, region_error=closure,
                same_window=int(len(windows) == 1))


def compute(states, pairs):
    cases = group(states)
    terms = {n: endpoint(n, block) for n, block in cases.items()}
    if not pairs or len({p["pair"] for p in pairs}) != len(pairs):
        raise ValueError("Empty or duplicated contrast IDs")
    out = [contrast(p, cases, terms) for p in pairs]
    if {p[key] for p in pairs for key in ("start", "end")} != set(cases):
        raise ValueError("Unpaired cases")
    return list(terms.values()), out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    data = read(args.input / "states.csv")
    pairs = read(args.input / "pairs.csv")
    terms, contrasts = compute(data, pairs)
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "endpoints.csv", terms)
    write(args.output / "contrasts.csv", contrasts)
    print(f"{len(data)} states, {len(terms)} cases, {len(contrasts)} contrasts")


if __name__ == "__main__":
    main()
