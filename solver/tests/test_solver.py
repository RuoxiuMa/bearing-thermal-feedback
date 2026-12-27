"""Deterministic tests against the public synthetic operating point."""

import json
import os
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.pop("BEARING_INPUT", None)

import numpy as np

from bearing_solver import api, replay
from bearing_solver.conditions import TI, M, Option, enthalpy, invert
from bearing_solver.initial import cold_start
from bearing_solver.iteration import store
from bearing_solver.parameters import INPUT, load_case, policy, switches
from bearing_solver.rescue import reject, solve
from bearing_solver.routing import route


class PhysicsTests(unittest.TestCase):
    def test_four_paths(self):
        output = api.inspect_switches()
        self.assertEqual(set(output), {"M101", "M111", "Vc_only", "Vf_only"})
        for name, r in output.items():
            vc = name in ("M111", "Vc_only")
            vf = name in ("M111", "Vf_only")
            self.assertEqual(switches(name), dict(G=True, Vc=vc, Vf=vf, H=True))
            field, actual = r["effective_C"], r["actual_C"]
            self.assertEqual(field["inlet"], [actual["分缝孔油"], actual["腔油"]] if vc else [TI, TI])
            self.assertEqual(field["walls"][0], (actual["钢球"], actual["内沟表层"]) if vc else (TI, TI))
            self.assertEqual(field["cavity"], actual["腔油"] if vf else TI)
            self.assertEqual(r["fixed_guide_mu"], not vf)

    def test_mass_and_enthalpy(self):
        o = Option()
        f = route(o)
        self.assertAlmostEqual(sum(f.out), M, places=12)
        self.assertAlmostEqual(sum(f.branch), f.active, places=12)
        for t in [-20.0, 40.0, TI, 150.0, 220.0]:
            self.assertAlmostEqual(invert(enthalpy(t)), t, places=11)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            policy("invalid")
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.json"
            for value in [-1.0, 0.0, True, float("nan")]:
                p.write_text(json.dumps(dict(INPUT, mass_kg_s=value)), encoding="utf8")
                with self.assertRaises(ValueError):
                    load_case(p)
            with self.assertRaises(FileExistsError):
                api.run(tmp)

    def test_trial_guard(self):
        b = NS(t0=66.0)
        g = np.array([0.0, 0.0, -79.0])
        for value, expected in [(-80.0, False), (-81.0, False), (-140.0, True), (np.nan, True)]:
            y = np.array([0.0, 0.0, value])
            self.assertEqual(bool(reject(b, g, y, 1)), expected)
        self.assertTrue(reject(b, np.zeros(3), np.array([0.0, 0.0, -81.0]), 1))

    def test_steady_films(self):
        init = cold_start("M111", (8, 4))
        a = api.film_report(init.snap.fields)
        self.assertEqual(len(a), 2)
        for row, field in zip(a, init.snap.fields):
            self.assertGreater(row["minimum_gap_um"], 0.005)
            self.assertLess(row["mass_residual"], 7.0e-9)
            self.assertLess(row["max_layer_energy_residual_W"], 1.0e-9)
            self.assertGreater(field.z[8].min(), -1.0e-9)
            self.assertLess(abs(field.result["energy_err_W"]), 1.0e-5)
            x = field.solution.copy()
            x[field.n + 1 :] += 0.02
            y, it = solve(field, x)
            self.assertGreater(it, 0)
            np.testing.assert_allclose(y, field.solution, rtol=1.0e-6, atol=1.0e-6)


@unittest.skipUnless(shutil.which("pwsh"), "PowerShell 7.4+ required for integration")
class IntegrationTests(unittest.TestCase):
    def test_short_pass_and_holdouts(self):
        trial = api.short_pass("M111")
        self.assertEqual(trial.tr.sums.shape, (13500, 118))
        self.assertEqual(trial.tr.substeps.shape, (13500, 2, 31))
        self.assertLess(abs(trial.heat.main.summary["热平衡余差W"]), 1.0e-5)
        self.assertLess(abs(trial.heat.balance["热平衡余差W"]), 2.0e-5)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            store(folder, trial, [], False)
            meta = json.loads((folder / "main.json").read_bytes())
            self.assertFalse(meta["passed"])
            with self.assertRaises(ValueError):
                replay.restore(folder, "M111", (8, 4), 4)
            restored = replay._rebuild(folder, meta, "M111", (8, 4), 4)
            self.assertFalse(restored.summary["passed"])
            np.testing.assert_allclose(restored.y, trial.y, atol=1.e-8, rtol=0.)
            replay.same(
                replay.summarize(restored.tr, replay.picks(restored.tr)[0]),
                restored.info["子步监测"],
                "RK4 statistics",
            )
            holdouts = replay.sample("M111", restored)
            self.assertEqual(len(holdouts), 2)
            for item in holdouts:
                self.assertEqual(item["summary"]["点数"], 5)
                self.assertTrue(item["summary"]["通过"])


if __name__ == "__main__":
    unittest.main()
