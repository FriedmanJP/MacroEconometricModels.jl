# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Unified `estimate_did` dispatcher for Difference-in-Differences estimation.

Routes to internal implementations based on `method` keyword.
"""

"""
    estimate_did(pd::PanelData{T}, outcome::Union{String,Symbol},
                 treatment::Union{String,Symbol};
                 method::Symbol=:twfe,
                 leads::Int=0, horizon::Int=5,
                 covariates::AbstractVector=String[],
                 control_group::Symbol=:never_treated,
                 cluster::Symbol=:unit,
                 conf_level::Real=DEFAULT_CI_MICRO,
                 n_boot::Int=200,
                 base_period::Symbol=:varying,
                 cband::Bool=(method === :callaway_santanna),
                 collinearity::Symbol=:omit,
                 seed::Union{Integer,Nothing}=nothing,
                 rng::AbstractRNG=Random.default_rng()) where {T}

Estimate a Difference-in-Differences model.

# Arguments
- `pd`: Panel data with outcome and treatment timing columns
- `outcome`: Name of outcome variable
- `treatment`: Name of treatment timing variable (contains period of first treatment;
  0 or NaN for never-treated units)
- `method`: Estimation method
  - `:twfe` -- Two-Way Fixed Effects event-study regression (default)
  - `:callaway_santanna` -- Callaway & Sant'Anna (2021) group-time ATT
  - `:sun_abraham` -- Sun & Abraham (2021) interaction-weighted estimator
  - `:bjs` -- Borusyak, Jaravel & Spiess (2024) imputation estimator
  - `:did_multiplegt` -- de Chaisemartin & D'Haultfoeuille (2020)

# Keyword Arguments
- `leads`: Number of pre-treatment periods to estimate (default: 0)
- `horizon`: Post-treatment horizon (default: 5)
- `covariates`: Additional control variable names
- `control_group`: `:never_treated` (default) or `:not_yet_treated`
- `cluster`: SE clustering: `:unit` (default), `:time`, `:twoway`
- `conf_level`: Confidence level (default: `0.90`, `DEFAULT_CI_MICRO`)
- `n_boot`: Number of bootstrap replications for `:did_multiplegt` (default: 200)
- `base_period::Symbol=:varying`: `:varying` (default) or `:universal`. For `:callaway_santanna` only.
  `:varying` uses adjacent-period comparisons for pre-treatment cells;
  `:universal` always uses `g-1` as base period.
- `cband::Bool=(method === :callaway_santanna)`: compute simultaneous uniform sup-`t`
  confidence bands via the Mammen (1993) multiplier bootstrap (`:callaway_santanna`
  only; defaults to `true` for `:callaway_santanna` and `false` otherwise). Passing
  `cband=false` returns pointwise normal confidence intervals.
- `collinearity::Symbol=:omit`: collinearity handling (`:omit` to drop rank-deficient columns, or `:error` to throw).
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng` for bootstrap estimators.
- `rng::AbstractRNG=Random.default_rng()`: random number generator for bootstrap inference (`:did_multiplegt`).

# Returns
`DIDResult{T}` -- unified result type for all methods.

# Examples
```julia
# TWFE event study
did = estimate_did(pd, :gdp, :reform_year; method=:twfe, leads=3, horizon=5)
report(did)

# Callaway-Sant'Anna
did_cs = estimate_did(pd, :gdp, :reform_year; method=:callaway_santanna, leads=3, horizon=5)
plot_result(did_cs)
```

# References
- Callaway, B. & Sant'Anna, P. H. C. (2021). *JoE* 225(2), 200-230.
"""
function estimate_did(pd::PanelData{T}, outcome::Union{String,Symbol},
                      treatment::Union{String,Symbol};
                      method::Symbol=:twfe,
                      leads::Int=0, horizon::Int=5,
                      covariates::AbstractVector=String[],
                      control_group::Symbol=:never_treated,
                      cluster::Symbol=:unit,
                      conf_level::Real=DEFAULT_CI_MICRO,
                      n_boot::Int=200,
                      base_period::Symbol=:varying,
                      cband::Bool=(method === :callaway_santanna),
                      collinearity::Symbol=:omit,
                      seed::Union{Integer,Nothing}=nothing,
                      rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    _validate_conf_level(conf_level)
    collinearity in (:omit, :error) || throw(ArgumentError(
        "estimate_did: collinearity must be :omit or :error, got :$collinearity."))
    if cband && method !== :callaway_santanna
        throw(ArgumentError(
            "cband=true is only supported for method=:callaway_santanna (got method=:$method). " *
            "Use method=:callaway_santanna or pass cband=false."))
    end
    # Validate inputs
    outcome_col = _resolve_varindex(pd, outcome)
    treat_col = _resolve_varindex(pd, treatment)
    cov_cols = [_resolve_varindex(pd, c) for c in covariates]

    cluster in (:unit, :time, :twoway) ||
        throw(ArgumentError("cluster must be :unit, :time, or :twoway, got :$cluster"))
    control_group in (:never_treated, :not_yet_treated) ||
        throw(ArgumentError("control_group must be :never_treated or :not_yet_treated"))
    horizon >= 0 || throw(ArgumentError("horizon must be non-negative"))
    leads >= 0 || throw(ArgumentError("leads must be non-negative"))
    n_boot >= 1 || throw(ArgumentError("n_boot must be >= 1, got $n_boot"))

    # Automatic listwise NaN exclusion (#980; F3: exclude treat_col so NaN/Inf-coded
    # never-treated units are preserved identically to 0-coded controls)
    pd_clean, _ = _panel_listwise_filter(pd, unique(vcat([outcome_col], cov_cols));
                                         caller="estimate_did")

    result = if method == :twfe
        _estimate_twfe(pd_clean, outcome_col, treat_col;
                       leads=leads, horizon=horizon,
                       covariate_cols=cov_cols,
                       control_group=control_group,
                       cluster=cluster, conf_level=conf_level,
                       collinearity=collinearity)
    elseif method == :callaway_santanna
        _estimate_callaway_santanna(pd_clean, outcome_col, treat_col;
                                    leads=leads, horizon=horizon,
                                    covariate_cols=cov_cols,
                                    control_group=control_group,
                                    cluster=cluster, conf_level=conf_level,
                                    base_period=base_period,
                                    cband=cband,
                                    n_boot=n_boot, rng=rng)
    elseif method == :sun_abraham
        _estimate_sun_abraham(pd_clean, outcome_col, treat_col;
                              leads=leads, horizon=horizon,
                              covariate_cols=cov_cols,
                              control_group=control_group,
                              cluster=cluster, conf_level=conf_level)
    elseif method == :bjs
        _estimate_bjs(pd_clean, outcome_col, treat_col;
                      leads=leads, horizon=horizon,
                      covariate_cols=cov_cols,
                      control_group=control_group,
                      cluster=cluster, conf_level=conf_level)
    elseif method == :did_multiplegt
        _estimate_did_multiplegt(pd_clean, outcome_col, treat_col;
                                 leads=leads, horizon=horizon,
                                 covariate_cols=cov_cols,
                                 control_group=control_group,
                                 cluster=cluster,
                                 conf_level=conf_level, n_boot=n_boot, rng=rng)
    else
        throw(ArgumentError("Unknown DiD method :$method. " *
            "Available: :twfe, :callaway_santanna, :sun_abraham, :bjs, :did_multiplegt"))
    end
    return _with_manifest(result, capture_manifest(; seed=seed, rng=rng, data=pd,
        settings=Dict{String,Any}(
            "method" => String(method), "leads" => leads, "horizon" => horizon,
            "covariates" => copy(covariates), "control_group" => String(control_group),
            "cluster" => String(cluster), "conf_level" => Float64(conf_level),
            "n_boot" => n_boot, "base_period" => String(base_period),
            "cband" => cband,
            "outcome" => string(outcome), "treatment" => string(treatment))))
end


