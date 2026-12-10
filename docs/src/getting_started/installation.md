# [Installation](@id installation)

This guide covers Julia runtime requirements, package installation from the General registry, core solver guarantees, optional weak-dependency extensions, threading configuration, and software licensing for **MacroEconometricModels.jl**.

## Runtime Requirements

**MacroEconometricModels.jl** requires **Julia `1.13` or newer** (`[compat] julia = "1.13"`). The package relies on native Julia `1.13` primitives including `Base.ScopedValues` (nested-parallelism and scoped logging guards), `:greedy` task work-stealing with thread-count-invariant `Xoshiro` sub-seeding, `Base.OncePerProcess`, `Base.Lockable`, and explicit Julia `public` contract declarations.

Verify your active Julia version before installing:

```julia
VERSION >= v"1.13"
```

## Registry Installation

Install the latest release from the Julia General registry:

```julia
using Pkg
Pkg.add("MacroEconometricModels")
```

Or from the Julia REPL package mode (`]`):

```text
pkg> add MacroEconometricModels
```

A single import brings every estimator, filter, hypothesis test, structural solver, input-output routine, reporting helper, and plotting dispatch into scope:

```julia
using MacroEconometricModels
```

Initial precompilation runs once per package version; subsequent sessions load within seconds.

## Core Solver Guarantee

Every core econometric, time-series, multivariate, regression, panel, input-output, and structural solver executes out of the box with **zero optional weak dependencies installed**:

- **Nonlinear root-finding**: Built-in pure-Julia Powell Dogleg trust-region solver with Moré column scaling and OpenBLAS column-pivoted QR Levenberg–Marquardt fallback.
- **Unconstrained and box-constrained optimization**: Pure-Julia `Optim` and `NLopt` backends under one unified optimization facade.
- **Constrained sparse interior-point programs**: Modular `MadNLPCore` paired with the `SuiteSparse` UMFPACK direct solver (`solver=:madnlp`) for constrained structural steady states and perfect-foresight transitions.
- **Graphics and CSV export**: Pure-Julia `PX` static SVG, PNG, and PDF renderers (`render_svg`, `render_png`, `render_pdf`), offline interactive HTML, and pure-`Base` RFC-4180 CSV export (`write_csv`).

## Optional Extensions

Five optional `[weakdeps]` package extensions activate automatically only when you install and import their trigger package(s) in your own Julia environment:

| Trigger Package(s) | Extension Role | Activation Pattern |
|---|---|---|
| `NonlinearSolve` | Optional trust-region and Newton steady-state or perfect-foresight backend | `using NonlinearSolve; steady_state(econ; solver=:nonlinearsolve)` |
| `JuMP` + `Ipopt` | Optional interior-point NLP backend for constrained DSGE equilibria | `using JuMP, Ipopt; steady_state(econ; solver=:ipopt)` |
| `JuMP` + `PATHSolver` | Optional mixed-complementarity (MCP) backend for constrained DSGE equilibria | `using JuMP, PATHSolver; steady_state(econ; solver=:path)` |
| `XLSX` | Direct Excel `.xlsx` ingestion for input-output tables | `using XLSX; parse_io("table.xlsx")` |
| `ZipFile` | Direct `.zip` archive parsing for official multi-regional IO databases | `using ZipFile; parse_io("mrio.zip")` |

Install an extension only when your workflow explicitly requests that optional solver backend or archive format.

## Threading Configuration

Parallel bootstrap, Monte Carlo, SMC, and grid routines automatically serialize OpenBLAS to a single thread inside threaded loops to prevent thread oversubscription, and use per-item `Xoshiro` sub-seeding so seeded outputs remain bit-for-bit identical across thread counts (`1T == NT`). Launch Julia with multiple threads when running heavy Bayesian or bootstrap workloads:

```text
julia --threads=auto
```

## Licensing

**MacroEconometricModels.jl** is licensed strictly under the **GNU General Public License v3.0 (`GPL-3.0-only`)**. All default dependencies preserve GPL-3.0-only compatibility (OpenBLAS, FFTW, and `SuiteSparse` UMFPACK). Inspect the warranty disclaimer and redistribution terms directly from the REPL:

```julia
warranty()
conditions()
```

Provenance and license terms for all 13 bundled example datasets are documented in `DATA_LICENSES.md` and summarized in [Macroeconomic Benchmark Datasets](@ref macroeconomic_datasets) and [Panel Benchmark Datasets](@ref panel_datasets).

## Next Steps

- Run an end-to-end empirical monetary VAR in [First Empirical Workflow](@ref first_workflow).
- Route directly from your research question to the appropriate estimator or solver in [Method Selection Guide](@ref choosing_a_model).
- Upgrade existing `v1.x` scripts using [Release v2.0.0 Migration Guide](@ref migration_v2) and [Structural v2.0.0 Migration Cookbook](@ref dsge_migration_v2).
