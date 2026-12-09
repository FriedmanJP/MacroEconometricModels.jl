# [Panel Models API](@id api_panel)

Panel VAR, panel regression (FE/RE/FD/Between/CRE/AB/BB + IV + discrete choice), difference-in-differences, panel unit root and cointegration tests, and panel data utilities. See [Panel VAR](@ref vecm_pvar), [Panel Regression](@ref panel_models), [Difference-in-Differences](@ref causal_inference), [Event Study LP](@ref causal_inference), and [Panel Tests](@ref panel_tests) for theory and examples.

## Exported Public API

```@autodocs
Modules = [MacroEconometricModels]
Pages   = [
    "src/multivariate/pvar/analysis.jl",
    "src/multivariate/pvar/bootstrap.jl",
    "src/multivariate/pvar/estimation.jl",
    "src/multivariate/pvar/instruments.jl",
    "src/multivariate/pvar/selection.jl",
    "src/multivariate/pvar/transforms.jl",
    "src/multivariate/pvar/types.jl",
    "src/regression/causal/did/bjs.jl",
    "src/regression/causal/did/callaway_santanna.jl",
    "src/regression/causal/did/cluster.jl",
    "src/regression/causal/did/diagnostics.jl",
    "src/regression/causal/did/did_multiplegt.jl",
    "src/regression/causal/did/estimation.jl",
    "src/regression/causal/did/event_study.jl",
    "src/regression/causal/did/honest_did.jl",
    "src/regression/causal/did/lpdid.jl",
    "src/regression/causal/did/sun_abraham.jl",
    "src/regression/causal/did/twfe.jl",
    "src/regression/causal/did/types.jl",
    "src/regression/panel/covariance.jl",
    "src/regression/panel/display.jl",
    "src/regression/panel/estimation.jl",
    "src/regression/panel/hdfe.jl",
    "src/regression/panel/iv.jl",
    "src/regression/panel/logit.jl",
    "src/regression/panel/margins.jl",
    "src/regression/panel/prais.jl",
    "src/regression/panel/predict.jl",
    "src/regression/panel/probit.jl",
    "src/regression/panel/tests.jl",
    "src/regression/panel/types.jl",
    "src/teststat/panel/breitung_panel.jl",
    "src/teststat/panel/dumitrescu_hurlin.jl",
    "src/teststat/panel/fisher_johansen.jl",
    "src/teststat/panel/fisher_panel.jl",
    "src/teststat/panel/hadri.jl",
    "src/teststat/panel/ips.jl",
    "src/teststat/panel/kao.jl",
    "src/teststat/panel/llc.jl",
    "src/teststat/panel/moon_perron.jl",
    "src/teststat/panel/panic.jl",
    "src/teststat/panel/pedroni.jl",
    "src/teststat/panel/pesaran_cips.jl",
    "src/teststat/panel/pvar_ar_test.jl",
    "src/teststat/panel/pvar_hansen_j.jl",
    "src/teststat/panel/westerlund.jl",
]
Order   = [:module, :constant, :type, :function, :macro]
Private = false
```
