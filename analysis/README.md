# Paired feedback analysis

Work in the repository root. The example creates seven fictional cases, 20 state records and six contrasts. The column named `observed` is a synthetic comparator in the example. It becomes an experimental measurement only when supplied by the researcher.

```sh
python -m analysis.demo example-data
python -m analysis.feedback example-data example-output
python -m analysis.figures example-data example-figures
python -m unittest analysis.test_feedback
```

Use a fresh output path per invocation. To generate Chinese labels, add `--zh` to the figures command. A Chinese font is required. PNG export defaults to 600 dpi. PDF and SVG retain vector geometry. The manifest records input hashes and Matplotlib version.

## Data contract

One UTF-8 CSV row per state in `states.csv`. Preserve full precision. Additional columns are ignored. These scripts require both reference and fully coupled states for each case.

| Column | Unit or values |
|---|---|
| case, state | Identifier and one of M101, Vc_only, Vf_only, M111 |
| accepted | 1 after independent acceptance. Rejected or missing rows stop the comparison |
| inlet, outer, outlet | Supply, mean outer-diameter surface and enthalpy-mixed return temperature in °C |
| mass, load, rpm | Oil mass flow in kg/s per bearing, axial load in kN, shaft speed in r/min |
| observed | Measured mean outer-diameter temperature in °C, repeated across states |
| oil, heat, contact, guide | Oil enthalpy gain, total heat generation, contact losses and guide dissipation in kW |
| cage, turns | Mean cage speed in r/min and integer averaging window in cage revolutions |

The four states use a fixed mechanical expansion and conductance feedback policy. Vc controls the race contact inlet and wall temperature inputs. Vf controls the fluid property inputs for the cavity, pockets and guides. Both remain off in M101 and on in M111. A single-zone calculation enables only the specified zone. The local film energy balance stays active. Every state requires its own equilibrium.

Use `pairs.csv` with columns `pair,start,end,kind`. Start and end are case IDs in increasing order of the changed parameter. Use `mass` or `load` for kind. All other operating inputs must match. For the figure layout, give the first four contrasts in this order: first flow step A–B, second flow step B–C, full flow change A–C and load change A–D. A, C and D need all four states. Additional contrasts are included in the numerical output. Connected points show steady operating conditions.

## Interpretation

Let δ be the M111 minus M101 temperature and Δ denote end minus start. The response correction DV = Δδ is a difference of differences. At a single case, q is the change in oil enthalpy gain and R is the reciprocal heat capacity flow evaluated between the two return temperatures. The model assumes a linear specific heat in °C. Before using another oil, adapt both the solver and the enthalpy check.

- Transport separates DV into AQ = mean(R) Δq, AR = mean(q) ΔR, and Atheta = Δδ(outer − outlet). The two alternate allocations move the entire mixed term to either factor.
- With all four states, Ec and Ef compare each single-zone state to M101. The interaction I = δ − Ec − Ef. Changes in Ec, Ef and I reconstruct the same DV. Blank region fields mean unavailable comparisons.
- Do not sum the two decompositions. A small closure error checks arithmetic. It does not demonstrate convergence with mesh refinement or physical identifiability. Review the window lengths and probe differences across resolutions before interpreting small terms.

## From the solver

Collect complete, reviewed `run` directories. In a new design directory create `pairs.csv` as above and `runs.csv` with columns `case,state,folder,observed,accepted`. Give one line for each selected state. Paths resolve relative to the design directory. Supply the measured mean outer-diameter temperature for each case and mark a row 1 only after reviewing it. A record in the synthetic example would look like `A,M111,../runs/a_full,130,1`.

```sh
python -m analysis.from_solver design imported
python -m analysis.feedback imported results
python -m analysis.figures imported figures
```

The importer checks the status in `portable.json`, rejects any `failed.json`, checks the inputs and reads the converged `main.json`. It converts N to kN and W to kW and checks oil heat against the temperature interval. See [the field map](../solver/OUTPUT.md) for the eight raceway contributions. The script stops before writing on a missing state, mixed design, failed enthalpy check or unaccepted result. You remain responsible for measurement provenance, numerical fidelity, window choice and physical interpretation.
