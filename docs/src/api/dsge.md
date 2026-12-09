# [DSGE Models API](@id api_dsge)

Specify, solve, simulate, and estimate Dynamic Stochastic General Equilibrium models. See [Macro DSL & Economy Architecture](@ref dsl_overview) for the representative-agent guide and [Heterogeneous Agents](@ref heterogeneous_agents) for the heterogeneous-agent, life-cycle, and continuous-time families documented in the second half of this page.

## Exported Public API

```@autodocs
Modules = [MacroEconometricModels]
Pages   = [
    "src/structural/abcd/abcd.jl",
    "src/structural/abcd/abcd_riccati.jl",
    "src/structural/abcd/abcd_search.jl",
    "src/structural/abcd/abcd_var.jl",
    "src/structural/abcd/dsge_var.jl",
    "src/structural/ct/continuous_aiyagari.jl",
    "src/structural/ct/two_asset.jl",
    "src/structural/dsge/analytical.jl",
    "src/structural/dsge/anderson.jl",
    "src/structural/dsge/bayes_estimation.jl",
    "src/structural/dsge/bayes_types.jl",
    "src/structural/dsge/blanchard_kahn.jl",
    "src/structural/dsge/constraints.jl",
    "src/structural/dsge/derivatives.jl",
    "src/structural/dsge/determinacy.jl",
    "src/structural/dsge/display.jl",
    "src/structural/dsge/estimation.jl",
    "src/structural/dsge/family_facades.jl",
    "src/structural/dsge/gensys.jl",
    "src/structural/dsge/hd.jl",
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
    "src/structural/presets/Presets.jl",
    "src/structural/ri/diagnostics.jl",
    "src/structural/ri/dynamic.jl",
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
