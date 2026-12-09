# [Hypothesis Tests API](@id api_tests)

Every hypothesis test in the package: unit root and cointegration, structural breaks, panel unit roots, model comparison, Granger causality, portmanteau serial correlation, and the higher-moment, bubble, and distribution tests. The [Hypothesis Tests](@ref tests_page) hub routes each family to the child page that interprets it.

!!! note "Where the worked examples live"
    The portmanteau tests (`ljung_box_test`, `box_pierce_test`, `durbin_watson_test`) are demonstrated on [Spectral Analysis](@ref spectral_page), next to their frequency-domain counterparts. The regression specification tests (`chow_test`, `cusum_test`, `breusch_godfrey_test`, `reset_test`, `white_test`, `breusch_pagan_test`) are on [Linear Regression](@ref regression_page), since each takes a fitted `RegModel`.

## Exported Public API

```@autodocs
Modules = [MacroEconometricModels]
Pages   = [
    "src/teststat/breaks/andrews.jl",
    "src/teststat/breaks/bai_perron.jl",
    "src/teststat/breaks/factor_break.jl",
    "src/teststat/cointegration/engle_granger.jl",
    "src/teststat/cointegration/gregory_hansen.jl",
    "src/teststat/cointegration/hansen_instability.jl",
    "src/teststat/cointegration/johansen.jl",
    "src/teststat/cointegration/park_added.jl",
    "src/teststat/cointegration/phillips_ouliaris.jl",
    "src/teststat/convenience.jl",
    "src/teststat/critical_values.jl",
    "src/teststat/helpers.jl",
    "src/teststat/includes_coint.jl",
    "src/teststat/includes_core.jl",
    "src/teststat/includes_diagnostics.jl",
    "src/teststat/includes_panel.jl",
    "src/teststat/includes_spec.jl",
    "src/teststat/show.jl",
    "src/teststat/specification/arch_diagnostics.jl",
    "src/teststat/specification/bds.jl",
    "src/teststat/specification/edf.jl",
    "src/teststat/specification/equality.jl",
    "src/teststat/specification/granger.jl",
    "src/teststat/specification/model_comparison.jl",
    "src/teststat/specification/normality.jl",
    "src/teststat/specification/portmanteau.jl",
    "src/teststat/specification/rank_correlation.jl",
    "src/teststat/types.jl",
    "src/teststat/unitroot/adf.jl",
    "src/teststat/unitroot/adf_2break.jl",
    "src/teststat/unitroot/bubble.jl",
    "src/teststat/unitroot/dfgls.jl",
    "src/teststat/unitroot/fourier.jl",
    "src/teststat/unitroot/hegy.jl",
    "src/teststat/unitroot/kpss.jl",
    "src/teststat/unitroot/lm_unitroot.jl",
    "src/teststat/unitroot/ngperron.jl",
    "src/teststat/unitroot/pp.jl",
    "src/teststat/unitroot/stationarity.jl",
    "src/teststat/unitroot/variance_ratio.jl",
    "src/teststat/unitroot/za.jl",
]
Order   = [:module, :constant, :type, :function, :macro]
Private = false
```
