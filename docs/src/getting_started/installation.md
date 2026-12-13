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

Optional `[weakdeps]` package extensions activate automatically only when you install and import their trigger package(s) in your own Julia environment:

| Trigger Package(s) | Extension Role | Activation Pattern |
|---|---|---|
| `Distributed` | Optional multi-process worker backend for DSGE `RWMH`, `HMC`, `NUTS`, `SMC`, `SMC2`, and `determinacy_region` | `using Distributed; addprocs(4); @everywhere using MacroEconometricModels` |
| `NonlinearSolve` | Optional trust-region and Newton steady-state or perfect-foresight backend | `using NonlinearSolve; steady_state(econ; solver=:nonlinearsolve)` |
| `JuMP` + `Ipopt` | Optional interior-point NLP backend for constrained DSGE equilibria | `using JuMP, Ipopt; steady_state(econ; solver=:ipopt)` |
| `JuMP` + `PATHSolver` | Optional mixed-complementarity (MCP) backend for constrained DSGE equilibria | `using JuMP, PATHSolver; steady_state(econ; solver=:path)` |
| `XLSX` | Direct Excel `.xlsx` ingestion for input-output tables | `using XLSX; parse_io("table.xlsx")` |
| `ZipFile` | Direct `.zip` archive parsing for official multi-regional IO databases | `using ZipFile; parse_io("mrio.zip")` |

Install an extension only when your workflow explicitly requests that optional solver backend, multi-process worker pool, or archive format.

## Threading Configuration

Parallel bootstrap, Monte Carlo, SMC, and grid routines automatically serialize OpenBLAS to a single thread inside internal threaded loops to prevent thread oversubscription, and use per-item `Xoshiro` sub-seeding so seeded outputs remain bit-for-bit identical across thread and worker counts (`1T == NT == NW`). Launch Julia with multiple threads when running heavy Bayesian, structural, or bootstrap workloads:

```text
julia --threads=auto
```

Optimal concurrency depends on whether the workload is pure-Julia or LAPACK-QZ bound and on whether the host processor has hybrid performance and efficiency cores (such as Apple Silicon or hybrid x86-64 CPUs):

| Workload Profile | Recommended Launch | Notes |
|---|---|---|
| Single-thread interactive large DSGE solve or Lyapunov covariance | `julia` with default `OPENBLAS_NUM_THREADS` equal to performance-core count | Never exceed performance-core count in `OPENBLAS_NUM_THREADS` on hybrid CPUs |
| Pure-Julia, Cholesky, or low-allocation loops (`BVAR` IRFs and historical decompositions, `PFI`, sovereign default, perfect foresight) | `OPENBLAS_NUM_THREADS=1 julia --threads=auto` | Scales cleanly across both performance and efficiency cores |
| LAPACK-QZ and high-allocation DSGE loops (`RWMH`, `HMC`, `NUTS`, `SMC`, `SMC2`, `determinacy_region`) | `OPENBLAS_NUM_THREADS=1 julia --threads=auto` | Automatically capped at performance-core count on hybrid Apple Silicon; override via `ENV["MEM_QZ_MAX_THREADS"]` |
| Long DSGE MCMC, SMC, SMC², or large determinacy batches (over 15 seconds) | `OPENBLAS_NUM_THREADS=1 julia --threads=1` with `addprocs(P)` and `parallel=:distributed` | Eliminates intra-process `dgges` contention and shared-heap GC pauses (`1.3×–1.8×` faster than best single-process threading) |

### OpenBLAS Thread Ceiling on Hybrid CPUs

On hybrid performance-plus-efficiency CPUs (for example, 4 performance cores plus 4 efficiency cores), setting `OPENBLAS_NUM_THREADS` above the performance-core count degrades every large linear solve (`klein`, `gensys`, `solve_lyapunov`, and `schur`) by `1.4×–2.2×` because OpenBLAS barriers stall waiting for slower efficiency cores. Leaving `OPENBLAS_NUM_THREADS` at the performance-core count is near-optimal for single-threaded interactive solves of large models, while multi-threaded and multi-process batch jobs should launch with `OPENBLAS_NUM_THREADS=1`.

### Workload-Dependent Thread Scaling

Pure-Julia, Cholesky, and low-allocation loops (`BVAR` impulse responses and historical decompositions, policy-function iteration, sovereign default, and perfect foresight) scale cleanly across all performance and efficiency cores under `julia --threads=auto`. By contrast, LAPACK-QZ (`schur`/`dgges`) loops in DSGE posterior sampling and determinacy sweeps peak at the performance-core count and regress when oversubscribed onto efficiency cores. Internal QZ-heavy loops (`RWMH`, `HMC`, `NUTS`, `SMC`, `SMC2`, and `determinacy_region`) therefore default their concurrency cap to the detected performance-core count on hybrid Apple Silicon while letting pure-Julia and heterogeneous-agent routines use all `Threads.nthreads()`. Override the QZ thread cap at any time with `ENV["MEM_QZ_MAX_THREADS"]` (for example, `MEM_QZ_MAX_THREADS=4`).

### BLAS Guard for Custom User Loops

Internal package routines automatically pin OpenBLAS to one thread inside parallel regions. However, custom user-written `Threads.@threads` loops that call `solve(econ)` or `steady_state(econ)` while `BLAS.get_num_threads() > 1` suffer roughly `1.6×` BLAS oversubscription slowdown (and can run slower than a single thread at high thread counts). Always guard custom multi-threaded loops explicitly:

```julia
using LinearAlgebra, MacroEconometricModels

prev_blas = BLAS.get_num_threads()
BLAS.set_num_threads(1)
try
    Threads.@threads :greedy for i in eachindex(param_grid)
        results[i] = solve(update_params(econ, :phi_pi => param_grid[i]))
    end
finally
    BLAS.set_num_threads(prev_blas)
end
```

### Distributed Worker Budgeting

For long-running DSGE posterior samplers (`RWMH`, `HMC`, `NUTS`, `SMC`, `SMC2`) or large `determinacy_region` sweeps, separate OS worker processes via `Distributed` remove both intra-process OpenBLAS QZ contention and stop-the-world shared-heap GC pauses while preserving bit-identical `Xoshiro` sub-seeded results (`1T == NT == NW`):

```julia
using Distributed

addprocs(4; exeflags=["--threads=1"])
@everywhere using MacroEconometricModels

fit = estimate(prob, SMC(; n_smc=500); seed=42, parallel=:distributed)
```

Plan host memory when sizing worker pools: keeping the coordinator lightweight (about `120 MB`) and loading `MacroEconometricModels` on workers uses roughly `1.5 GB` per worker process (`~6.6 GB` total for 4 workers with `T = 1` and `OPENBLAS_NUM_THREADS=1`). On 16 GB laptops running memory-intensive models, a hybrid `W = 2` workers with `T = 2` threads per worker (`~4.9 GB` total) provides a lower-RAM alternative. On macOS, users benchmarking vendor BLAS/LAPACK backends may optionally load `AppleAccelerate.jl` in their own session without modifying **MacroEconometricModels.jl**'s `GPL-3.0-only` dependencies.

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
