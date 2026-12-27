"""Run from the solver directory with python -m bearing_solver."""

import argparse
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="One bearing condition per process")
    parser.add_argument("action", choices=["switches", "films", "demo", "run"])
    parser.add_argument("--case", type=Path, help="JSON input, defaults to synthetic example")
    parser.add_argument("--model", default="M111", choices=["M111", "M101", "Vc_only", "Vf_only"])
    parser.add_argument("--fine", action="store_true", help="use the 28 x 14 grid for films")
    parser.add_argument("--out", type=Path, help="fresh output folder for run")
    parser.add_argument("--warm", type=Path, help="an existing M111 checkpoint for run")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    if args.action == "run" and not args.out:
        parser.error("run requires --out")
    if args.action != "run" and (args.out or args.warm):
        parser.error("--out and --warm are reserved for run")
    if args.fine and args.action != "films":
        parser.error("--fine is reserved for films")
    if args.case:
        os.environ["BEARING_INPUT"] = str(args.case)
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"
    if not __debug__:
        parser.error("Disable Python optimization to keep solver assertions active")
    from . import api
    from .iteration import dump

    if args.action == "switches":
        result = api.inspect_switches()
    elif args.action == "films":
        result = api.films(args.model, (28, 14) if args.fine else (8, 4))
    elif args.action == "demo":
        result = api.demo(args.model)
    else:
        result = api.run(args.out, args.model, args.warm)
    print(dump(result))
    return 0 if result.get("passed", True) else 2


if __name__ == "__main__":
    raise SystemExit(main())
