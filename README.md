# Bearing thermal feedback

**Author**  麻若琇 · [Cite this software](CITATION.cff)

[中文说明](README.zh-CN.md) · [Solver and operating conditions](solver/README.md) · [Model outputs](solver/OUTPUT.md) · [Analysis and plots](analysis/README.md)

Study how oil supply and axial load affect the outer-ring temperature of an under-race lubricated angular contact ball bearing. This repository includes a Python and C# solver, paired comparisons and figure generation. It uses synthetic examples only. No measured temperatures, research results or historical warm starts are distributed.

## Start with the analysis

Use Python 3.11 or later in a clean virtual environment. Run these commands from the repository root. Use new output directories each time.

```sh
python -m pip install -r requirements.txt
python -m analysis.demo example-data
python -m analysis.feedback example-data example-output
python -m analysis.figures example-data example-figures
python -m unittest discover -s analysis -t . -v
```

The independent analysis example creates 20 artificial records for seven cases, computes six paired differences and exports three multi-panel figures in PDF, SVG and PNG. Its comparator values are fictional. See the [CSV contract and import procedure](analysis/README.md) to process your own accepted runs.

## Run the model

```sh
cd solver
python -X utf8 -m bearing_solver switches
python -X utf8 -m bearing_solver films
python -X utf8 -m bearing_solver demo
python -X utf8 -m unittest discover -s tests -v
```

The integrated demo and long runs also require PowerShell 7.4+ with `pwsh` on PATH. The demo runs one short dynamics and thermal cycle. Its heat residual checks conservation inside that cycle. Only the separate `run` command attempts full outer convergence, replay and direct checks at five states per raceway. Read the [solver guide](solver/README.md) before allocating time and disk space.

### What changes between states?

| Model | Contact inlet and wall temperatures | Cavity, pocket and guide properties |
|---|---|---|
| M101 | Supply reference | Supply reference |
| Vc_only | Updated | Supply reference |
| Vf_only | Supply reference | Updated |
| M111 | Updated | Updated |

Thermal expansion, conductance feedback and the local film energy equation stay active. Solve each state separately. Compare the same change in operating conditions across states. The analysis reconstructs the resulting difference in two ways, through oil enthalpy transport and through regional effects plus their interaction. [Interpretation and units](analysis/README.md#interpretation) explain why the two totals should agree.

### Scope

The geometry, heat transfer assumptions and rheology describe a particular research model. Check the operating envelope and property validity before changing the example. Short software checks do not establish mesh independence, experimental accuracy or suitability for engineering decisions. The portable version supports cold starts and user-generated warm starts. Exact reconstruction of any historical research run would also require its initial conditions, calibration, windows and original inputs.

### Background

- [Forster et al., 2011](https://doi.org/10.1080/10402004.2010.542276) for the bearing configuration and ambient-pressure lubricant correlations.
- [Gupta et al., 2020](https://doi.org/10.1177/1350650119886234) on thermal interactions in rolling bearings.
- [Nicholson et al., 2017](https://doi.org/10.1115/GT2017-63010) for reference property inputs. [NIST IR 8263](https://doi.org/10.6028/NIST.IR.8263) provides comparison data for related oils.

See the [MIT License](LICENSE). When reporting numerical results, identify the code revision, input parameters, numerical settings, final window and acceptance checks.
