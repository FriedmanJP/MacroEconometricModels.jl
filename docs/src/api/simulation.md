# [Simulation API](@id api_simulation)

Public data-generating processes for Monte Carlo experiments and estimator recovery checks. See [Simulation (DGPs)](@ref simulation_page) for the contract and examples.

## Exported Public API

```@autodocs
Modules = [MacroEconometricModels]
Pages   = [
    "src/data/dgp/dgp_cointegration.jl",
    "src/data/dgp/dgp_factors.jl",
    "src/data/dgp/dgp_gdfm.jl",
    "src/data/dgp/dgp_gmm.jl",
    "src/data/dgp/dgp_lp.jl",
    "src/data/dgp/dgp_regime.jl",
    "src/data/dgp/dgp_regression.jl",
    "src/data/dgp/dgp_svar_nongauss.jl",
    "src/data/dgp/dgp_truth.jl",
    "src/data/dgp/dgp_univariate.jl",
    "src/data/dgp/dgp_var.jl",
    "src/data/dgp/dgp_volatility.jl",
]
Order   = [:module, :constant, :type, :function, :macro]
Private = false
```
