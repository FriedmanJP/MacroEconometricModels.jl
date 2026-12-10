# Diagnostic, Error & Warning Style Guide

This guide establishes the canonical rules for exceptions, warnings, logging, and diagnostic wording across `MacroEconometricModels.jl`. Every module in `src/` and `ext/` must conform to these rules, which are enforced automatically in CI by `test/core/test_diagnostic_lint.jl`.

---

## 1. Three-Part Diagnostic Message Format

Every user-facing error and warning message follows a three-part structure:

```text
"<public_function>: <what failed, including actual user values/dimensions> — <econometric cause & actionable fix>."
```

Rules:
- Start with the public entry-point name (or clear domain noun) followed by a colon (`estimate_iv:`, `adf_test:`, `estimate_var:`). Never leak private helper identifiers (`_x13_olsreg!`, `_ha_steady_state`, `W_arr`).
- Include the actual observed inputs, dimensions, rank, condition number, or iteration count (`T_obs = 8`, `rank = 1 < 2`, `max_iter = 200`, `residual = 1.4e-2`).
- State the econometric/numerical diagnosis and give a concrete actionable remediation after an em-dash (`—`) or sentence break (`— remove collinear regressors`, `— increase max_iter or adjust tol`, `— add measurement error or drop an observable`).
- Never suggest methods that do not exist for the given argument type (e.g., never tell raw `AbstractMatrix` / `AbstractVector` callers to call `fix()`, which is defined only on `AbstractMacroData` containers).

---

## 2. Typed Exception Selection Matrix

Every runtime failure throws a concrete typed exception. Bare `error(...)`, `throw(ErrorException(...))`, and `@assert` for public/API validation are forbidden in `src/` and `ext/`.

All domain exceptions subtype `MacroModelError <: Exception` (`src/core/exceptions.jl`):

| Exception Type | Parent | When to Use | Structured Fields | Recoverable in MC/Bootstrap Draws? |
|---|---|---|---|---|
| `ArgumentError` | `Exception` | Invalid scalar domain, unrecognized keyword `Symbol`, missing optional weakdep (`using XLSX` / `using ZipFile`) | `msg` | No |
| `DimensionMismatch` | `Exception` | Vector/matrix shape or length mismatch (`length(y) != size(X, 1)`, mismatched lag/horizon grids) | `msg` | No |
| `DataValidationError` | `MacroModelError` | `NaN`/`Inf` entries, empty sample after trimming/filtering, zero-variance constant series, duplicate panel keys | `msg`, `n_missing`, `columns` | **No** |
| `SpecificationError` | `MacroModelError` | Invalid `@dsge`/HA DSL equation syntax, incompatible model options, insufficient effective DoF (`T_eff <= k`) | `msg`, `context` | **No** |
| `IdentificationError` | `MacroModelError` | Order/rank condition failure in IV/2SLS/3SLS/GMM/SMM, empty identified set, over-constrained SVAR restrictions | `msg`, `rank`, `required_rank` | Yes |
| `SingularSystemError` | `MacroModelError` | Numerically singular design/covariance/Jacobian factorization, exact linear identity (`johansen_test`, `mz_test`), `collinearity=:error` | `msg`, `cond`, `collinear_vars` | Yes |
| `ConvergenceError` | `MacroModelError` | Iterative solver/optimizer/SMC/PF failure when returning a failed fit or throwing on non-convergence | `msg`, `iters`, `max_iter`, `residual`, `tol` | Yes |
| `DSGESolveError` | `MacroModelError` | DSGE Blanchard–Kahn indeterminacy, no-solution, or steady-state failure at candidate `θ` | `msg` | Yes |
| `StochasticSingularityError` | `MacroModelError` | `n_obs > n_shocks` with zero measurement error in DSGE likelihood evaluation | `msg` | **No** |
| `SerializationError` | `MacroModelError` | Corrupted JLD2 container, unsupported `format_version`, missing serialized fields without migration default | `msg` | **No** |

### Draw-Recovery Safety (`_is_recoverable_draw_error` & `_benign_solve_error`)

- Monte Carlo, bootstrap, and Bayesian posterior resampling loops catch **only** per-draw numerical failures (`ConvergenceError`, `SingularSystemError`, `IdentificationError`, `DSGESolveError`, `LinearAlgebra.SingularException`, `LinearAlgebra.PosDefException`, `LinearAlgebra.LAPACKException`, `DomainError`).
- Structural misspecifications (`StochasticSingularityError`, `SpecificationError`), data validation errors (`DataValidationError`), serialization errors (`SerializationError`), and programming errors (`MethodError`, `BoundsError`, `UndefVarError`) **must** return `false` and propagate immediately.

---

## 3. Logging, Warnings & Display Separation

Use Julia's `Logging` stdlib (`src/core/logging.jl`):

| Level | Usage |
|---|---|
| `@debug` | Per-iteration solver traces, residual progress, internal timing. Quiet by default; enabled via `set_log_level(:debug)` or scoped `with_min_level`. Never use bare `println` in estimation/solver files. |
| `@info` | Non-fatal informational notes (e.g., listwise `NaN` exclusions, collinear regressor omission, dropped HDFE singletons). |
| `@warn` | Recoverable econometric or numerical alerts: non-convergence (`_warn_nonconvergence`), weak instruments (`F < 10`), instrument proliferation (`n_instruments > n_groups`), near-unit/explosive roots (`|λ| >= 0.999`), poor MCMC mixing (`R̂ > 1.05` or `ESS < 100`), Cholesky jitter escalation. |

Rules:
- **Zero session-muting `maxlog` traps**: Never pass `maxlog=...` to `@warn` on user-facing estimators or matrix utilities. Top-level repeated calls must warn consistently every time. Internal bootstrap, Monte Carlo, multi-start, and grid-search loops suppress per-trial noise via `_suppress_warnings(...)` (`with_min_level(..., Logging.Error)`).
- **Never emit `@warn` inside `Base.show` or `report`**: Estimation checks belong in the estimation step; display methods render pure warning banners (e.g., `"Warning: Convergence not achieved..."` via `_show_note` or `_estimation_header`).

---

## 4. License Header & Trademark Hygiene

- Every `.jl` file in `src/`, `ext/`, and `test/` must carry `# Licensed under GPL-3.0-only. See LICENSE for details.` (never the `-or-later` variant). Files adapted from public-domain sources (e.g., `src/x13/`) preserve their upstream attribution alongside the package `GPL-3.0-only` header.
- Identifiers, symbol literals, error/warning messages, comments, and non-bibliographic docstrings must remain free of third-party proprietary software trademarks. Peer-reviewed academic journal titles (e.g., *The Stata Journal*) in bibliographic references (`src/summary_refs.jl` and `# References` sections) are preserved verbatim.
