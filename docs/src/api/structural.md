# [Structural Macroeconomics API](@id api_structural)

Domain-agnostic equilibrium DSL (`@block`, `@model`, `@agent`, `Economy`) and zero-`eval` `TapeKernel` compiler; perturbation, recursive Epstein–Zin, global collocation/PFI/VFI, perfect foresight, and OccBin solvers; heterogeneous-agent (SSJ, Reiter, Krusell–Smith, DCEGM, Winberry, HANK-SAM), sovereign default bond pricing, continuous-time HJB–KFE, and OLG solvers; orthogonal `@observe`/`@priors`/`EstimationProblem` estimation and ABCD invertibility; Rational Inattention, sticky information, and dispersed information; policy counterfactuals; and the `MacroEconometricModels.Presets` model library. See [Macro Modeling Language](@ref dsl_overview), [First-Order Linear Perturbation](@ref first_order_perturbation), [Recursive Preference Perturbation](@ref epstein_zin_perturbation), [Spectral Projection Solvers](@ref spectral_projection), [Sequence-Space General Equilibrium](@ref sequence_space_jacobian), [Labor Search Economies](@ref search_matching_labor), [Sovereign Default Pricing](@ref sovereign_default), [Continuous-Time HJB-KFE Economies](@ref continuous_time_ha), [Perpetual-Youth OLG Models](@ref perpetual_youth_olg), [Linear-Quadratic-Gaussian Attention](@ref lqg_rational_inattention), [Sticky-Information Dynamics](@ref sticky_information), [Dispersed-Information Equilibrium](@ref dispersed_information), [State-Space Likelihood Estimation](@ref state_space_likelihood), [Sequence-Space Policy Counterfactuals](@ref sequence_space_counterfactuals), and [Custom Model Extensions](@ref extending_blocks) for guides and examples.

## Exported Public API

```@autodocs
Modules = [MacroEconometricModels]
Pages   = [
    "src/structural/abcd/abcd.jl",
    "src/structural/abcd/abcd_riccati.jl",
    "src/structural/abcd/abcd_search.jl",
    "src/structural/abcd/abcd_var.jl",
    "src/structural/abcd/dsge_var.jl",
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
    "src/structural/ct/continuous_aiyagari.jl",
    "src/structural/ct/two_asset.jl",
    "src/structural/dsge/adjoint_kalman.jl",
    "src/structural/dsge/analytical.jl",
    "src/structural/dsge/anderson.jl",
    "src/structural/dsge/bayes_estimation.jl",
    "src/structural/dsge/bayes_types.jl",
    "src/structural/dsge/blanchard_kahn.jl",
    "src/structural/dsge/constraints.jl",
    "src/structural/dsge/derivatives.jl",
    "src/structural/dsge/determinacy.jl",
    "src/structural/dsge/display.jl",
    "src/structural/dsge/epstein_zin.jl",
    "src/structural/dsge/estimation.jl",
    "src/structural/dsge/family_facades.jl",
    "src/structural/dsge/gensys.jl",
    "src/structural/dsge/hd.jl",
    "src/structural/dsge/hmc_nuts.jl",
    "src/structural/dsge/heterogeneous/adaptive_grid.jl",
    "src/structural/dsge/heterogeneous/analysis.jl",
    "src/structural/dsge/heterogeneous/blocks.jl",
    "src/structural/dsge/heterogeneous/dcegm.jl",
    "src/structural/dsge/heterogeneous/display.jl",
    "src/structural/dsge/heterogeneous/distribution.jl",
    "src/structural/dsge/heterogeneous/egm.jl",
    "src/structural/dsge/heterogeneous/estimation.jl",
    "src/structural/dsge/heterogeneous/examples.jl",
    "src/structural/dsge/heterogeneous/firms.jl",
    "src/structural/dsge/heterogeneous/grid_check.jl",
    "src/structural/dsge/heterogeneous/individual_vfi.jl",
    "src/structural/dsge/heterogeneous/intermediary.jl",
    "src/structural/dsge/heterogeneous/krusell_smith.jl",
    "src/structural/dsge/heterogeneous/reiter.jl",
    "src/structural/dsge/heterogeneous/search_matching.jl",
    "src/structural/dsge/heterogeneous/sovereign_default.jl",
    "src/structural/dsge/heterogeneous/ssj.jl",
    "src/structural/dsge/heterogeneous/steady_state.jl",
    "src/structural/dsge/heterogeneous/two_asset_ge.jl",
    "src/structural/dsge/heterogeneous/types.jl",
    "src/structural/dsge/heterogeneous/winberry.jl",
    "src/structural/dsge/identification.jl",
    "src/structural/dsge/ir.jl",
    "src/structural/dsge/kalman_dsge.jl",
    "src/structural/dsge/klein.jl",
    "src/structural/dsge/linearize.jl",
    "src/structural/dsge/madnlp_solvers.jl",
    "src/structural/dsge/mcmc_diagnostics.jl",
    "src/structural/dsge/nonlinear_filters.jl",
    "src/structural/dsge/occbin.jl",
    "src/structural/dsge/particle_filter.jl",
    "src/structural/dsge/perfect_foresight.jl",
    "src/structural/dsge/perturbation.jl",
    "src/structural/dsge/pfi.jl",
    "src/structural/dsge/prefilter.jl",
    "src/structural/dsge/priors.jl",
    "src/structural/dsge/projection.jl",
    "src/structural/dsge/pruned_state_space.jl",
    "src/structural/dsge/pruning.jl",
    "src/structural/dsge/qz_solve.jl",
    "src/structural/dsge/simulation.jl",
    "src/structural/dsge/smc.jl",
    "src/structural/dsge/smoother.jl",
    "src/structural/dsge/sparse_klein.jl",
    "src/structural/dsge/steady_state.jl",
    "src/structural/dsge/sticky_info.jl",
    "src/structural/dsge/sylvester.jl",
    "src/structural/dsge/types.jl",
    "src/structural/dsge/vfi.jl",
    "src/structural/dsge/vfi_smolyak.jl",
    "src/structural/dsl/agent_blocks.jl",
    "src/structural/dsl/agent_macro.jl",
    "src/structural/dsl/agent_solvers.jl",
    "src/structural/dsl/block_macro.jl",
    "src/structural/dsl/ir.jl",
    "src/structural/dsl/passes.jl",
    "src/structural/dsl/protocols.jl",
    "src/structural/dsl/solvers.jl",
    "src/structural/dsl/symbolic_foc.jl",
    "src/structural/dsl/tape_kernel.jl",
    "src/structural/estimation/observation.jl",
    "src/structural/estimation/priors.jl",
    "src/structural/estimation/problem.jl",
    "src/structural/includes_core.jl",
    "src/structural/includes_full.jl",
    "src/structural/olg/blanchard.jl",
    "src/structural/olg/lifecycle.jl",
    "src/structural/ri/diagnostics.jl",
    "src/structural/ri/dynamic.jl",
    "src/structural/ri/ge_solver.jl",
    "src/structural/ri/lqg_solver.jl",
    "src/structural/ri/multiblock.jl",
    "src/structural/ri/state_space.jl",
    "src/structural/ri/types.jl",
]
Order   = [:module, :constant, :type, :function, :macro]
Private = false
```

## Presets Library (`MacroEconometricModels.Presets`)

```@docs
MacroEconometricModels.Presets
```

```@autodocs
Modules = [MacroEconometricModels.Presets]
Order   = [:type, :function]
Private = false
```

## Module-Public API

All public bindings in `src/structural/` are exported into `MacroEconometricModels` and documented under **Exported Public API** above.
