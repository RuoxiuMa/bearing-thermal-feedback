"""用本机 PowerShell 7 编译并运行托管积分器。每个进程独立，不读历史数据。"""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from .model import initial

BASE = Path(__file__).resolve().parent


def backend():
    """Fail before a costly cold start on missing or incompatible runtimes."""
    exe = shutil.which("pwsh")
    if not exe:
        raise RuntimeError("PowerShell 7.4+ (pwsh) is required on PATH")
    if sys.byteorder != "little":
        raise RuntimeError("The .NET trajectory format requires a little-endian host")
    probe = subprocess.run(
        [
            exe, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command",
            "if ($PSVersionTable.PSVersion -lt [version]'7.4') { exit 1 }",
        ],
        capture_output=True,
        timeout=30,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if probe.returncode:
        raise RuntimeError("PowerShell 7.4+ (pwsh) is required")
    return exe


class Engine:
    def __enter__(self):
        exe = backend()
        self.temp = TemporaryDirectory(prefix="bearing-")
        self.job = Path(self.temp.name) / "trial"
        try:
            self._launch(exe)
        except BaseException:
            self.temp.cleanup()
            raise
        try:
            self.check_reply("ready")
        except BaseException:
            self.__exit__()
            raise
        return self

    def _launch(self, exe):
        self.proc = subprocess.Popen(
            [
                exe,
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-File",
                str(BASE / "run.ps1"),
                str(self.job),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    def check_reply(self, expected):
        # A live child may be waiting on stdin. Never wait for EOF on that path.
        line = self.proc.stdout.readline()
        if line.strip() != expected:
            error = line.strip() or "unexpected end of output"
            raise RuntimeError(f"pwsh expected {expected!r}, got {error!r}")

    def __exit__(self, *args):
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()
        self.temp.cleanup()

    def run(self, p, info, dt_us=2, length_ms=120, correction_um=0, interval_us=20):
        steps = round(length_ms * 1000 / dt_us)
        skip = round(interval_us / dt_us)
        if skip < 1 or abs(skip * dt_us - interval_us) > 1e-9 or steps % skip or steps <= 0:
            raise ValueError("时间步不整除输出间隔或总时长")
        par = dict(p, **initial(p, info, correction_um), steps=steps, dt=dt_us * 1e-6, skip=skip)
        if info.get("rolling_start"):
            # 同一目标位姿下，初始球速/位置取单球平衡预估结果，架位置和扰动沿用初始设定。
            values = info["rolling_start"]
            a = np.array(par["state"])
            balls = a[:-12].reshape(-1, 9)
            u = balls[:, 1:3] / np.linalg.norm(balls[:, 1:3], axis=1)[:, None]
            ep = np.stack((-u[:, 1], u[:, 0]), axis=1)
            z, r, v, w, wr, wp = values
            balls[:, 0] = z
            balls[:, 1:3] = r * u
            balls[:, 4:6] = v * ep
            balls[:, 6] = w
            balls[:, 7:9] = wr * u + wp * ep
            a[-11] = v / r
            par["state"] = a.tolist()
        self.job.with_suffix(".json").write_text(json.dumps(par, allow_nan=False), encoding="utf8")
        if self.proc.poll() is not None:
            raise RuntimeError(self.proc.stdout.read())
        self.proc.stdin.write("run\n")
        self.proc.stdin.flush()
        self.check_reply("ok")
        Z = p["balls"]
        N = 9 * Z + 12
        raw = np.fromfile(self.job.with_suffix(".bin"), dtype="<f8")
        tail = np.fromfile(str(self.job) + ".bin.balls", dtype="<f8")
        snap = tail[: Z * 14].reshape(Z, 14)
        details = tail[Z * 14 :].reshape(Z, 2, 15)
        end = raw[N + 2 :].reshape(steps // skip, -1)
        if not np.isfinite(raw).all() or not np.isfinite(tail).all():
            raise ArithmeticError("输出存在非有限值")
        state, energy, sums, wrench, peak, checks = np.split(
            end, np.cumsum([N, 2, 118, 6 * (Z + 1), Z]), axis=1
        )
        audit = np.fromfile(str(self.job) + ".bin.rk", dtype="<f8").reshape(steps // skip, 2, 31)
        if checks.shape[1] != 6 or not np.isfinite(audit).all():
            raise ArithmeticError("Invalid dynamics checks or RK4 diagnostics")
        return SimpleNamespace(
            substeps=audit,
            state=np.vstack((raw[:N], state)),
            energy=np.vstack((raw[N : N + 2], energy)),
            sums=sums,
            wrench=wrench.reshape(len(end), Z + 1, 6),
            peak=peak,
            checks=checks,
            snapshot=snap,
            details=details,
            period=interval_us * 1e-6,
            dt_us=dt_us,
            correction_um=correction_um,
        )
