# [Hypothesis Testing API](@id api_teststat)

Verb-first `test_<name>` hypothesis and specification testing suite: unit roots, long-memory and explosive bubbles, system and residual cointegration, single/multiple/factor structural breaks, first- and second-generation panel tests, and causality, normality, EDF, variance-ratio, LR/LM, ARCH-LM, and regression diagnostics. See [Unit Root, Long Memory & Bubbles](@ref unit_root), [Cointegration Tests](@ref cointegration_tests), [Structural Break Tests](@ref structural_breaks), [Panel Tests](@ref panel_tests), and [Specification Diagnostics](@ref specification_diagnostics) for theory and examples.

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

## Module-Public API

All public bindings in `src/teststat/` are exported into `MacroEconometricModels` and documented under **Exported Public API** above.
