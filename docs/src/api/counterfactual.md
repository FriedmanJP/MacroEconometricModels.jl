# [Policy Counterfactuals API](@id api_counterfactual)

Complete API reference for the policy-counterfactual module (`src/counterfactual/`): sufficient-statistic containers, rule and loss templates, the McKay–Wolf engine, the Barnichon–Mesters OPP, the Caravello–McKay–Wolf model bank, and the spanning/forecast-sufficiency diagnostics. See [Policy Counterfactuals](@ref policy_counterfactuals) for the methodology.

## Exported Public API

```@autodocs
Modules = [MacroEconometricModels]
Pages   = [
    "src/structural/counterfactual/behavioral.jl",
    "src/structural/counterfactual/constrained.jl",
    "src/structural/counterfactual/counterfactual.jl",
    "src/structural/counterfactual/diagnostics.jl",
    "src/structural/counterfactual/empirical.jl",
    "src/structural/counterfactual/forecast.jl",
    "src/structural/counterfactual/historical.jl",
    "src/structural/counterfactual/irf_target.jl",
    "src/structural/counterfactual/kernel.jl",
    "src/structural/counterfactual/loss.jl",
    "src/structural/counterfactual/model_bank.jl",
    "src/structural/counterfactual/model_dsge.jl",
    "src/structural/counterfactual/model_ha.jl",
    "src/structural/counterfactual/moments.jl",
    "src/structural/counterfactual/opp.jl",
    "src/structural/counterfactual/opp_sequence.jl",
    "src/structural/counterfactual/optimal_policy.jl",
    "src/structural/counterfactual/rules.jl",
    "src/structural/counterfactual/show.jl",
    "src/structural/counterfactual/types.jl",
]
Order   = [:module, :constant, :type, :function, :macro]
Private = false
```
