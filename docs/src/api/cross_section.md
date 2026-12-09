# [Cross-Sectional Models API](@id api_cross_section)

Cross-sectional estimation — OLS/WLS, IV/2SLS, quantile regression, regression discontinuity, binary, ordered and multinomial choice, penalized and robust regression, limited-dependent and count models — together with the regression diagnostics and parameter-stability tests that accompany them. See [Linear Regression](@ref regression_page), [Binary Choice Models](@ref binary_choice_page), and [Ordered & Multinomial Models](@ref ordered_multinomial_page) for theory and examples.

## Exported Public API

```@autodocs
Modules = [MacroEconometricModels]
Pages   = [
    "src/regression/causal/rdd.jl",
    "src/regression/includes_core.jl",
    "src/regression/includes_did.jl",
    "src/regression/includes_gmm.jl",
    "src/regression/includes_nonparametric.jl",
    "src/regression/includes_panel.jl",
    "src/regression/ldv/count.jl",
    "src/regression/ldv/heckman.jl",
    "src/regression/ldv/logit.jl",
    "src/regression/ldv/multinomial.jl",
    "src/regression/ldv/ordered.jl",
    "src/regression/ldv/probit.jl",
    "src/regression/ldv/ri_discrete.jl",
    "src/regression/ldv/tobit.jl",
    "src/regression/linear/anderson_rubin.jl",
    "src/regression/linear/covariance.jl",
    "src/regression/linear/diagnostics.jl",
    "src/regression/linear/estimation.jl",
    "src/regression/linear/iv.jl",
    "src/regression/linear/margins.jl",
    "src/regression/linear/penalized.jl",
    "src/regression/linear/predict.jl",
    "src/regression/linear/quantile.jl",
    "src/regression/linear/robust.jl",
    "src/regression/linear/selection.jl",
    "src/regression/linear/stability.jl",
    "src/regression/linear/types.jl",
    "src/regression/linear/wildboot.jl",
    "src/regression/systems/sur.jl",
    "src/regression/systems/threesls.jl",
    "src/regression/systems/types.jl",
]
Order   = [:module, :constant, :type, :function, :macro]
Private = false
```
