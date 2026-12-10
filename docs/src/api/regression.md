# [Regression Econometrics API](@id api_regression)

Cross-sectional OLS/WLS/IV/2SLS/SUR/3SLS, quantile, penalized, and robust regression; discrete-choice, limited-dependent-variable, count, and rational-inattention logit estimators; panel FE/RE/FD/CRE/AB/BB/IV/PMG/logit/probit models; DiD, event-study LP, LP-DiD, HonestDiD, and RDD causal estimators; GMM/SMM; and binscatter, kernel, LOWESS, and spline nonparametrics. See [Least Squares Regression](@ref ols_wls), [Instrumental Variables Regression](@ref instrumental_variables), [Binary Choice Models](@ref binary_choice), [Censored Regression Models](@ref censored_regression), [Static Linear Panel Models](@ref static_panel), [Dynamic Panel GMM](@ref dynamic_panel_gmm), [Staggered Difference-in-Differences](@ref difference_in_differences), [Generalized Method of Moments](@ref gmm), and [Covariate-Adjusted Binscatter](@ref binscatter) for theory and examples.

## Exported Public API

```@autodocs
Modules = [MacroEconometricModels]
Pages   = [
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
    "src/regression/causal/rdd.jl",
    "src/regression/gmm/gmm.jl",
    "src/regression/gmm/smm.jl",
    "src/regression/gmm/transforms.jl",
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
    "src/regression/nonparametric/density.jl",
    "src/regression/nonparametric/kernel_reg.jl",
    "src/regression/nonparametric/lowess.jl",
    "src/regression/nonparametric/show.jl",
    "src/regression/nonparametric/types.jl",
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
    "src/regression/systems/sur.jl",
    "src/regression/systems/threesls.jl",
    "src/regression/systems/types.jl",
]
Order   = [:module, :constant, :type, :function, :macro]
Private = false
```

## Module-Public API

All public bindings in `src/regression/` are exported into `MacroEconometricModels` and documented under **Exported Public API** above.
