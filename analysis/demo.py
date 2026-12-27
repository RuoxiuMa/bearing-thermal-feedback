"""Generate illustrative data with no experimental or research records."""
import argparse
from pathlib import Path
from .feedback import cp, write, STATES


def example():
    inputs = [("A", .10, 10, 80, 130), ("B", .14, 10, 80, 123),
              ("C", .18, 10, 80, 117), ("D", .10, 30, 80, 147),
              ("E", .12, 12, 65, 126), ("F", .17, 12, 65, 116),
              ("G", .12, 36, 65, 152)]
    rows = []
    for idx, (n, flow, load, tin, observed) in enumerate(inputs):
        for tag in STATES:
            if n not in "ACD" and tag not in ("M101", "M111"):
                continue
            c = int(tag in ("Vc_only", "M111"))
            f = int(tag in ("Vf_only", "M111"))
            outer = observed + 1 + (1-c) * (.3*load + .5/flow) + (1-f) * (.6/flow) + c*f*load*.04
            outlet = outer - 4 - .3*idx + .5*f
            oil = flow * cp(tin, outlet) * (outlet - tin)
            rows.append(dict(case=n, state=tag, inlet=tin, mass=flow, load=load,
                             rpm=14000 if idx<4 else 16000, observed=observed, outer=outer,
                             outlet=outlet, oil=oil, heat=oil+1.4, contact=load*.12+1-c+.1*f,
                             guide=1.5-.2*f, cage=6400+12*idx+2*idx*f+4*c, turns=100, accepted=1))
    pairs = [dict(pair=f"D{i+1}", start=a, end=b, kind=k)
             for i, (a,b,k) in enumerate([("A","B","mass"),("B","C","mass"),
               ("A","C","mass"),("A","D","load"),("E","F","mass"),("E","G","load")])]
    return rows, pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    out = parser.parse_args().directory
    out.mkdir(parents=True, exist_ok=False)
    states, comparisons = example()
    write(out / "states.csv", states)
    write(out / "pairs.csv", comparisons)
