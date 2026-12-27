import json
import tempfile
import unittest
from pathlib import Path

from . import from_solver as imp
from .feedback import write, read
from .demo import example


class SolverBridge(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        rows, pairs = example()
        runs = []
        for i, row in enumerate(rows):
            sample = {k: row[k] for k in ("case", "state", "observed", "accepted")}
            sample["folder"] = str(i)
            runs.append(sample)
            folder = self.root / str(i)
            folder.mkdir()
            raw = dict(inlet_C=row["inlet"], mass_kg_s=row["mass"], axial_N=1000 * row["load"],
                       dn_mm_rpm=133 * row["rpm"])
            info = dict(case=dict(**raw, case=row["case"], rpm=row["rpm"]), model=row["state"])
            inp = dict(case=dict(**raw, id=row["case"]), settings=dict(model=row["state"]))
            r = {s + k + "W": 125 * row["contact"] for s in "内外" for k in ("滞后", "差动", "自旋", "压差流")}
            r.update(引导W=row["guide"] * 1000, 架速rpm=row["cage"])
            thermal = dict(外径均温C=row["outer"], 回油混温C=row["outlet"],
                           回油焓增W=1000 * row["oil"], 热源合计W=1000 * row["heat"])
            a = dict(info=info, r=r, thermal=thermal, passed=True, iterations=[dict(统计转数=row["turns"])])
            for key, value in [("main", a), ("input", inp), ("portable", dict.fromkeys(imp.CHECKS, True))]:
                (folder / f"{key}.json").write_text(json.dumps(value), encoding="utf-8")
        write(self.root / "runs.csv", runs)
        write(self.root / "pairs.csv", pairs)
        self.rows = rows
        self.out = self.root / "out"

    def test_convert(self):
        imp.convert(self.root, self.out)
        records = read(self.out / "states.csv")
        self.assertEqual(len(records), 20)
        for a, b in zip(records, self.rows):
            for k in ("mass", "load", "outer", "oil", "heat", "contact", "guide"):
                self.assertAlmostEqual(float(a[k]), b[k])
        with self.assertRaises(FileExistsError):
            imp.convert(self.root, self.out)

    def test_no_failed_or_unverified_endpoints(self):
        (self.root / "0/portable.json").write_text('{"passed":true}', encoding="utf8")
        with self.assertRaises(ValueError):
            imp.convert(self.root, self.out)
        self.assertFalse(self.out.exists())
        (self.root / "0/failed.json").touch()
        with self.assertRaisesRegex(ValueError, "Failed run"):
            imp.convert(self.root, self.out)
