# Bearing thermal solver

**Author**  麻若琇

[中文使用指南](README.zh-CN.md)

This directory contains the numerical solver for an axially loaded angular contact bearing with under-race lubrication. It connects a C# time integrator for the balls and cage to a layered thermal elastohydrodynamic lubrication (TEHL) solver and two coupled 17-node thermal networks. The supplied operating point is synthetic. All examples run without experimental tables, archives or network access after dependency installation.

## Quick start

From the repository root, use Python 3.11 or later in a clean virtual environment.

```sh
cd solver
python -m pip install -r requirements.txt
python -m bearing_solver switches
python -m bearing_solver films
python -m bearing_solver demo
python -m unittest discover -s tests -v
```

The first two commands after installation use NumPy and SciPy. For `demo`, `run` and the integration test, install PowerShell 7.4+ as `pwsh` on PATH. The process compiles the bundled [Dynamics.cs](bearing_solver/Dynamics.cs) with [run.ps1](bearing_solver/run.ps1), using a new temporary directory for each simulation. Without `pwsh` the integration test reports a skip. The CLI uses a single thread per BLAS library and writes UTF-8 JSON to standard output. Progress messages and low-temperature events go to standard error. The binary interface requires a little-endian host. This version was exercised on Windows with PowerShell 7.6.9. Linux and macOS hosts need compatible PowerShell, C# compilation through Add-Type, and a writable temporary directory. These two platforms were not tested.

| Action | Scope |
| --- | --- |
| `switches` | Evaluates the four sets of effective temperatures against one imposed nonuniform vector. No integration. |
| `films` | Solves the two initial stationary films from Hertz pressure and four layers per half-film. Add `--fine` for the 28 × 14 resolution parameters. |
| `demo` | Builds the tangent tables, advances free dynamics, computes statistics for 12 cage revolutions and solves the thermal network once. |
| `run` | Solves the coupled steady problem, stores the terminal fields and trajectory, replays the endpoint and samples direct contacts when the outer loop converges. |

The short demo uses 8 × 4 in-plane resolution parameters. The default example advances 270 ms with 2 µs steps and writes 13,500 intervals to memory. A small energy residual in this pass confirms numerical closure only. The demo reports `outer_convergence_tested=false`.

## A separate condition per process

Copy [example.json](bearing_solver/example.json) and edit all five values for your case. Supply a unique, non-identifying case ID. The input consists of the speed index `dn_mm_rpm` (bore in mm times shaft speed in rpm), supply temperature `inlet_C`, axial load `axial_N`, and **per-bearing** oil mass flow `mass_kg_s`. The solver assumes zero radial load and 20 balls. The supplied [specimen](bearing_solver/specimen.json) defines geometry and oil coefficients. Case inputs replace its template grid. [Assumptions](bearing_solver/assumptions.json) define support properties and empirical closure parameters. Altering geometry, the number of balls or oil coefficients requires an independent review of hard-coded constants in the thermal and mechanical modules.

```sh
python -m bearing_solver films --case bearing_solver/example.json --fine
python -m bearing_solver run --case bearing_solver/example.json --model M111 --out runs/base
```

A full run can take hours and store hundreds of megabytes or more. Keep ample free memory and disk space. Each `--out` path must be new. A failed run preserves the files written so far. Run the next example only after a compatible M111 case has passed.

```sh
python -m bearing_solver run --case bearing_solver/example.json --model M101 --warm runs/base --out runs/frozen
```

The default cold start initializes every network node at supply temperature, solves both films from Hertz fields, sets the previous guide torque to zero and uses identity mesh corrections. A warm start requires a passing local M111 folder with `portable.json`, `main.json`, `main_field.npz` and `main_trajectory.npz`. Keep these files together. The loader checks the input, model, oil, resolution and trace and reconstructs the stationary films and tangent tables. Use only trusted local archives. This standalone distribution excludes research checkpoints and their mesh correction factors. A cold start and a different accepted warm start can yield different iterates and statistical windows.

## Feedback and acceptance

| Model | Thermal expansion G | Raceway input Vc | Cavity and guide properties Vf | Thermal network H |
| --- | --- | --- | --- | --- |
| M101 | On | Off | Off | On |
| Vc_only | On | On | Off | On |
| Vf_only | On | Off | On | On |
| M111 | On | On | On | On |

When Vc is off, the raceway inlet and both boundary temperatures take the oil supply value. The film energy equations, pressure dependence and local shear heating remain active. When Vf is off, friction properties use supply temperature and the actual wall and oil enthalpy terms remain in the network. Changes between models include the re-equilibrated geometry and temperature fields.

The full plan uses four layers per half-film and a 20 µs recording interval. The integration step is 1 µs for a speed index at or above 2.2 million mm·rpm and 2 µs otherwise. The initial statistical window is 96 cage revolutions. The solver may double it once. Convergence requires four consecutive accepted outer iterations including the direct substitution check, within 24 iterations. Details are in [kernel.py](bearing_solver/kernel.py), [iteration.py](bearing_solver/iteration.py) and [stability.py](bearing_solver/stability.py).

The search in [search.py](bearing_solver/search.py) detects the case in which all 13 trial vectors would be rejected solely by the original low-temperature guard at the smallest continuation step. It also handles a starting field below that guard. [rescue.py](bearing_solver/rescue.py) subjects trials colder than inlet minus 80 K to an absolute floor of 200 K and a maximum drop of 80 K per update. This **trial safeguard** has no material-validity interpretation. The original Newton solver must accept the final vector immediately. The mass, load and energy residual limits are respectively 7 × 10⁻⁹, 10⁻¹⁰ and 10⁻⁹ W, with positive film thickness above 0.005 µm and a liquid filling lower bound of −10⁻⁹.

Use `portable.json` → `passed` for the complete local decision. `main.json` → `passed` concerns the outer loop alone. The terminal checks include trajectory replay, zero single-coordinate overruns in recorded RK4 statistical substeps and five distinct held-out direct solutions on each raceway. A run that fails the final decision returns exit code 2. Exceptions produce a nonzero exit and a failure record after the run directory has been created. The solver never treats a missing result as zero.

## Data and limitations

[Output guide](OUTPUT.md) maps SI quantities to the source JSON fields. The public tests cover one synthetic operating point. No convergence guarantee applies to other inputs. Oil laws outside their calibration domains, grid dependence, statistical-window sensitivity and experimental validation require separate assessment. The demonstration has no experimental target. Keep output archives outside version control.
