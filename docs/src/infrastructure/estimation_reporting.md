# [Formatted Estimation Tables](@id estimation_reporting)

Publication-quality terminal, LaTeX, and HTML summary tables across every model, test, filter, and decomposition in **MacroEconometricModels.jl** route through one unified reporting facade `report` [greene2018](@cite), [wooldridge2010](@cite). This page documents symmetric `report([io::IO], x)` dispatch, concurrency-safe backend switching (`set_display_backend`, `get_display_backend`, `with_display_backend`), domain-adaptive confidence-interval defaults (`DEFAULT_CI_MACRO`, `DEFAULT_CI_MICRO`, `default_ci_level`), and opt-in reproducibility footers (`repro = true`).

## Syntax

```text
# Comprehensive publication summaries (1-arg stdout and 2-arg IO are 100% symmetric)
report(x; conf_level=default_ci_level(x), repro=false)
report(io::IO, x; conf_level=default_ci_level(x), repro=false)

# Concurrency-safe PrettyTables backend control (:text, :latex, :html)
set_display_backend(backend::Symbol) -> Symbol
get_display_backend() -> Symbol
with_display_backend(f, backend::Symbol)

# Domain-adaptive confidence and credible interval conventions
default_ci_level(m) -> Float64
DEFAULT_CI_MACRO            # 0.68  (DEFAULT_QUANTILES_MACRO = [0.16, 0.5, 0.84])
DEFAULT_CI_MICRO            # 0.90  (DEFAULT_QUANTILES_MICRO = [0.05, 0.5, 0.95])
```

## Quick Start

Print a formatted OLS regression report on the Grunfeld investment dataset with HC3 heteroskedasticity-robust standard errors [white1980](@cite) and the default 90% microeconometric confidence interval:

```@example inf_report
using MacroEconometricModels, DataFrames

grun = load_example(:grunfeld)
grun_cs = CrossSectionData(to_matrix(grun); varnames=grun.varnames)
reg_m = estimate_reg(grun_cs, :invest, [:value, :capital]; cov_type=:hc3)
report(reg_m)
```

Override the displayed interval coverage to 95% without re-estimating the regression:

```@example inf_report
report(reg_m; conf_level=0.95)
```

Render the quarterly US monetary VAR(2) summary using the default 68% macroeconomic convention:

```@example inf_report
mp = dropna(load_example(:mp_shocks)[:, ["ygap", "infl", "ffr"]])
var_m = estimate_var(mp, 2)
report(var_m)
```

## Model Specification

For any estimated parameter vector ``\hat{\theta}`` with standard errors ``\operatorname{SE}(\hat{\theta}_j)`` and two-sided confidence coverage ``1 - \alpha \in (0, 1)``, `report` evaluates test statistics, two-sided p-values, significance indicators, and symmetric confidence bounds uniformly across estimators [greene2018](@cite), [white1980](@cite):

```math
t_j = \frac{\hat{\theta}_j}{\operatorname{SE}(\hat{\theta}_j)}, \qquad p_j = 2\bigl(1 - F_{\nu}(|t_j|)\bigr), \qquad \operatorname{CI}_{1 - \alpha}(\theta_j) = \hat{\theta}_j \pm c_{\nu, 1 - \alpha / 2}\,\operatorname{SE}(\hat{\theta}_j)
```

where:
- ``\hat{\theta}_j`` is the ``j``-th point estimate (regression coefficient, marginal effect, or dynamic multiplier),
- ``\operatorname{SE}(\hat{\theta}_j)`` is the associated standard error (classical, HC0–HC3 [white1980](@cite), Newey–West HAC [newey_west1987](@cite), clustered, or bootstrap),
- ``F_{\nu}`` is the Student-``t`` CDF with residual degrees of freedom ``\nu = T_{\text{eff}} - k`` for finite-sample linear estimators, or the standard normal CDF ``\Phi`` for asymptotic MLE, GMM, and discrete-choice estimators,
- ``c_{\nu, 1 - \alpha / 2} = F_{\nu}^{-1}(1 - \alpha / 2)`` is the two-sided critical value corresponding to `conf_level`.

## Empirical Usage

### Task-Scoped LaTeX and HTML Backend Switching

`with_display_backend(f, backend)` binds a `Base.ScopedValues.ScopedValue` for the calling task and any tasks it spawns, isolating LaTeX or HTML table generation from concurrent terminal tasks and restoring the previous backend automatically on exit:

```@example inf_report
latex_str = with_display_backend(:latex) do
    sprint(io -> report(io, reg_m; conf_level=0.95))
end
html_str = with_display_backend(:html) do
    sprint(io -> report(io, reg_m))
end
with_display_backend(:latex) do
    report(reg_m; conf_level=0.95)
end
report(DataFrame(Check = ["Restored active backend",
                          "LaTeX booktabs \\toprule present",
                          "LaTeX 95% CI column header",
                          "LaTeX OT1 math header \$P>|t|\$",
                          "HTML <table> element present"],
                 Value = [string(get_display_backend()),
                          string(occursin("\\toprule", latex_str)),
                          string(occursin("95\\% CI Low", latex_str)),
                          string(occursin("\$P>|t|\$", latex_str)),
                          string(occursin("<table>", html_str))]))
```

In `:text` mode, horizontal and vertical cropping in `PrettyTables` is disabled so significance stars and footer notes are never truncated in non-TTY pipes or documentation logs. In `:latex` mode, `booktabs` horizontal rules replace vertical bars and cells containing `<`, `>`, or `|` (such as `<0.0001` p-values) are wrapped in LaTeX math mode automatically so OT1-encoded manuscripts compile cleanly.

### Domain-Adaptive Confidence Conventions

`default_ci_level` assigns 68% coverage (`DEFAULT_CI_MACRO`) to macroeconometric, time-series, VAR, dynamic, structural, and Bayesian results, and 90% coverage (`DEFAULT_CI_MICRO`) to cross-sectional, discrete-choice, count, panel, GMM, and difference-in-differences estimators:

```@example inf_report
var_irf = irf(var_m, 8; ci_method=:bootstrap, n_boot=40, seed=2026)
report(DataFrame(Object = ["VARModel (macro)", "ImpulseResponse (macro)", "RegModel (micro)"],
                 Default_CI = [default_ci_level(var_m),
                               default_ci_level(var_irf),
                               default_ci_level(reg_m)],
                 Convention = ["DEFAULT_CI_MACRO (68%)",
                               "DEFAULT_CI_MACRO (68%)",
                               "DEFAULT_CI_MICRO (90%)"]))
```

For results that persist an estimation-time confidence level (`RDDResult`, `DIDResult`, `DIDAggResult`, `EventStudyLP`, `LPDiDResult`, `HonestDiDResult`, `MarginalEffects`, `OddsRatio`, `QuantileRegModel`, `ThresholdModel`, `BaiPerronResult`, `CorTestResult`), `default_ci_level(m)` returns the stored level automatically. Every `report` method supporting confidence or credible intervals accepts `conf_level` symmetrically across 1-arg and 2-arg signatures (forwarding `:conf_level` through `IOContext` into `Base.show` across univariate time-series, volatility, ARDL/PMG/MIDAS, cointegrating-regression, factor, non-Gaussian GMM, PVAR, SVAR, QVAR, FAVAR, and `DSGEEstimation` summaries).

### Reproducibility Footer Opt-In

Randomized results carrying an attached `ReproManifest` omit volatile git hashes from default reports so committed artifacts remain stable across revisions; passing `repro = true` appends a single provenance line recording the seed, thread count, package version, Julia version, and git commit:

```@example inf_report
report(var_irf; repro=false)
```

```@example inf_report
@assert !occursin("Reproducibility:", sprint(io -> report(io, var_irf)))
repro_str = sprint(io -> report(io, var_irf; repro=true))
@assert occursin("Reproducibility:", repro_str) && occursin("seed=2026", repro_str)
report(var_irf; repro=true)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `conf_level` | `Real` | `default_ci_level(x)` | Two-sided confidence or credible coverage in `(0, 1)` (`0.68` macro, `0.90` micro, or stored level). |
| `repro` | `Bool` | `false` | Append a one-line reproducibility provenance footer on manifest-bearing results. |

Positional backend selector for `set_display_backend(backend)` and `with_display_backend(f, backend)`: `backend::Symbol` must be `:text` (initial default), `:latex`, or `:html`.

## Stored Results

| Symbol | Value / Return | Role |
|---|---|---|
| `report([io], x; ...)` | `Nothing` | Formats and writes publication-grade tables to `io` (`stdout` by default) |
| `get_display_backend()` | `Symbol` (`:text`, `:latex`, or `:html`) | Active task-scoped or process-wide rendering backend |
| `DEFAULT_CI_MACRO` | `0.68` (`DEFAULT_QUANTILES_MACRO = [0.16, 0.5, 0.84]`) | Macroeconomic, time-series, and Bayesian interval default |
| `DEFAULT_CI_MICRO` | `0.90` (`DEFAULT_QUANTILES_MICRO = [0.05, 0.5, 0.95]`) | Microeconometric, panel, and causal inference interval default |

## Methodology

### Layered State Resolution and Display Separation

`get_display_backend()` evaluates `something(_DISPLAY_BACKEND[], _DISPLAY_BACKEND_DEFAULT[])`, giving task-scoped `with_display_backend` overrides strict precedence over the process-wide default mutated by `set_display_backend`. Numeric cells pass through a shared fixed-decimal formatter that normalizes signed `-0.0` to `0.0`, switches to scientific notation below ``5 \times 10^{-5}`` or at ``10^6`` and above, and bounds extreme p-values to `"<0.0001"` and `">0.9999"`. Intercept names normalize to `"(Intercept)"` exclusively at render time so internal parameter keys stay untouched.

By design, `report` and `Base.show` never emit `@warn` log records directly; non-convergence or identification diagnostics render as backend-aware banners inside the table stream so terminal, LaTeX, and HTML output remain deterministic.

### Error Diagnostics

- Passing an unrecognized backend outside `(:text, :latex, :html)` to `set_display_backend` or `with_display_backend` throws `ArgumentError`.
- Passing a non-finite, boolean, or out-of-range `conf_level` outside `(0, 1)` throws `ArgumentError`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Result Table Extraction](@ref tidy_result_tables), [Runtime Method Citations](@ref runtime_citations), [Reproducibility Provenance](@ref reproducibility_provenance), [Error Taxonomy](@ref error_diagnostics), [Publication Reporting API](@ref api_reporting).
