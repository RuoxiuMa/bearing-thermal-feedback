"""Protocol, encoding and error classification tests. No study data needed."""
from contextlib import redirect_stdout, redirect_stderr
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.pop("BEARING_INPUT", None)

import numpy as np

from bearing_solver import api
from bearing_solver.engine import Engine
from bearing_solver.initial import warm_start
from bearing_solver.parameters import log_event, policy
from bearing_solver.search import step


class PortabilityTests(unittest.TestCase):
    def test_cli_json_under_ascii_redirect(self):
        env = dict(os.environ, PYTHONIOENCODING="ascii", OPENBLAS_NUM_THREADS="1")
        p = subprocess.run(
            [sys.executable, "-B", "-m", "bearing_solver", "switches"],
            capture_output=True, timeout=30, env=env,
            cwd=Path(__file__).resolve().parents[1],
        )
        self.assertEqual(p.returncode, 0, p.stderr[-300:])
        self.assertIn("Vc_only", json.loads(p.stdout))

    def test_low_temperature_events_are_separate(self):
        raw, progress = io.StringIO(), io.StringIO()
        with redirect_stdout(raw), redirect_stderr(progress):
            log_event({"j": 0})
        self.assertEqual(raw.getvalue(), "")
        self.assertIn("low-temperature", progress.getvalue())

    def test_missing_pwsh_fails_before_initial_fields(self):
        with patch("bearing_solver.engine.shutil.which", return_value=None):
            with patch("bearing_solver.api.cold_start", side_effect=AssertionError("Unnecessary field solve")):
                with self.assertRaisesRegex(RuntimeError, "pwsh"):
                    api.demo()

    def test_backend_protocol_error_does_not_drain_live_stream(self):
        class StillOpen:
            def readline(self):
                return "unexpected diagnostic"

            def read(self):
                raise AssertionError("Would wait for EOF while the child waits for input")

        eng = Engine()
        eng.proc = SimpleNamespace(stdout=StillOpen())
        with self.assertRaisesRegex(RuntimeError, "unexpected diagnostic"):
            eng.check_reply("ok")

    def test_non_temperature_failure_retains_original_exception(self):
        class Field:
            n, wall = 1, 0.

            def newton(self, *_args, **_kwargs):
                def linear_solve():
                    raise ArithmeticError("GMRES")
                linear_solve()

        with self.assertRaisesRegex(ArithmeticError, "GMRES"):
            step(Field(), np.zeros(3), 0, 0., 1/128, 1/128)

    def test_contradictory_checkpoint_rejected_before_loading_arrays(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"portable.json").write_text('{"passed": true}', encoding="utf8")
            (root/"failed.json").write_text('{"passed": false}', encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Warm input"):
                warm_start(root, policy("M111"))
