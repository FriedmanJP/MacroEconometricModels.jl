# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Data conversion utilities and estimation dispatch wrappers for MacroEconometricModels.jl.

Provides `to_matrix`, `to_vector`, and thin dispatch methods so all estimation
functions accept `TimeSeriesData` in addition to raw `Matrix`/`Vector`.
"""

# =============================================================================
# Conversion functions
# =============================================================================

"""
    to_matrix(d::TimeSeriesData) -> Matrix

Return the raw data matrix from a TimeSeriesData container.
"""
to_matrix(d::TimeSeriesData) = d.data

"""
    to_matrix(d::PanelData) -> Matrix

Return the raw stacked data matrix from a PanelData container.
"""
to_matrix(d::PanelData) = d.data

"""
    to_matrix(d::CrossSectionData) -> Matrix

Return the raw data matrix from a CrossSectionData container.
"""
to_matrix(d::CrossSectionData) = d.data

"""
    to_vector(d::TimeSeriesData) -> Vector

Return the data as a vector (requires exactly 1 variable).
"""
function to_vector(d::TimeSeriesData)
    d.n_vars == 1 || throw(ArgumentError(
        "to_vector requires exactly 1 variable, got $(d.n_vars). Use to_vector(d, var) to select a column."))
    d.data[:, 1]
end

"""
    to_vector(d::TimeSeriesData, var::Union{Int,Symbol,AbstractString}) -> Vector

Return a single column by integer index, `Symbol`, or variable name.
"""
function to_vector(d::TimeSeriesData, var::Union{Int,Symbol,AbstractString})
    idx = _resolve_col_index(d, var)
    d.data[:, idx]
end

# =============================================================================
# Multivariate dispatch wrappers (TimeSeriesData → Matrix)
# =============================================================================

# VAR
estimate_var(d::TimeSeriesData, p::Int; kwargs...) =
    estimate_var(to_matrix(d), p; varnames=d.varnames, dates=_ts_dates(d), kwargs...)

# VECM
estimate_vecm(d::TimeSeriesData, p::Int; kwargs...) =
    estimate_vecm(to_matrix(d), p; varnames=d.varnames, dates=_ts_dates(d), kwargs...)

# ARDL
estimate_ardl(y::TimeSeriesData, X::TimeSeriesData; kwargs...) =
    estimate_ardl(to_vector(y), to_matrix(X); xnames=X.varnames, yname=y.varnames[1],
                  dates=_ts_dates(y), kwargs...)
estimate_ardl(y::TimeSeriesData, X::AbstractMatrix; kwargs...) =
    estimate_ardl(to_vector(y), X; yname=y.varnames[1], dates=_ts_dates(y), kwargs...)
estimate_ardl(y::TimeSeriesData, x::AbstractVector; kwargs...) =
    estimate_ardl(to_vector(y), x; yname=y.varnames[1], dates=_ts_dates(y), kwargs...)

# MIDAS
estimate_midas(y_lf::TimeSeriesData, X_hf::TimeSeriesData; kwargs...) =
    estimate_midas(to_vector(y_lf), to_vector(X_hf); dates=_ts_dates(y_lf), kwargs...)
estimate_midas(y_lf::TimeSeriesData, X_hf::AbstractVector; kwargs...) =
    estimate_midas(to_vector(y_lf), X_hf; dates=_ts_dates(y_lf), kwargs...)

# BVAR
estimate_bvar(d::TimeSeriesData, p::Int; kwargs...) =
    estimate_bvar(to_matrix(d), p; varnames=d.varnames, dates=_ts_dates(d), kwargs...)

# MF-VAR & TVP-VAR
estimate_mfvar(d::TimeSeriesData, p::Int; kwargs...) =
    estimate_mfvar(to_matrix(d), p; varnames=d.varnames, dates=_ts_dates(d), kwargs...)

estimate_tvpvar(d::TimeSeriesData, p::Int; kwargs...) =
    estimate_tvpvar(to_matrix(d), p; varnames=d.varnames, dates=_ts_dates(d), kwargs...)

# Multivariate GARCH (BEKK, CCC, DCC)
estimate_bekk(d::TimeSeriesData; kwargs...) =
    estimate_bekk(to_matrix(d); dates=_ts_dates(d), kwargs...)

estimate_ccc(d::TimeSeriesData, p::Int=1, q::Int=1; kwargs...) =
    estimate_ccc(to_matrix(d), p, q; dates=_ts_dates(d), kwargs...)

estimate_dcc(d::TimeSeriesData, p::Int=1, q::Int=1; kwargs...) =
    estimate_dcc(to_matrix(d), p, q; dates=_ts_dates(d), kwargs...)

# Cointegrating regression & Nonlinear ARDL
estimate_cointreg(y::TimeSeriesData, X::TimeSeriesData; kwargs...) =
    estimate_cointreg(to_vector(y), to_matrix(X); kwargs...)
estimate_cointreg(y::TimeSeriesData, X::AbstractVecOrMat; kwargs...) =
    estimate_cointreg(to_vector(y), X; kwargs...)

estimate_nardl(y::TimeSeriesData, X::TimeSeriesData; kwargs...) =
    estimate_nardl(to_vector(y), to_matrix(X); xnames=X.varnames, yname=y.varnames[1], kwargs...)
estimate_nardl(y::TimeSeriesData, X::AbstractMatrix; kwargs...) =
    estimate_nardl(to_vector(y), X; yname=y.varnames[1], kwargs...)

# Factor models (forward container names like the VAR/LP dispatches do; #538)
estimate_factors(d::TimeSeriesData, r::Int; kwargs...) =
    estimate_factors(to_matrix(d), r; varnames=d.varnames, dates=_ts_dates(d), kwargs...)

estimate_dynamic_factors(d::TimeSeriesData, r::Int, p::Int; kwargs...) =
    estimate_dynamic_factors(to_matrix(d), r, p; dates=_ts_dates(d), kwargs...)

estimate_gdfm(d::TimeSeriesData, q::Int; kwargs...) =
    estimate_gdfm(to_matrix(d), q; varnames=d.varnames, dates=_ts_dates(d), kwargs...)

estimate_qfm(d::TimeSeriesData, r::Int, tau::Real=0.5; kwargs...) =
    estimate_qfm(to_matrix(d), r, tau; varnames=d.varnames, kwargs...)

estimate_qfm(d::TimeSeriesData, r::Symbol, tau::Real=0.5; kwargs...) =
    estimate_qfm(to_matrix(d), r, tau; varnames=d.varnames, kwargs...)

select_factors(d::TimeSeriesData, max_factors::Int; kwargs...) =
    select_factors(to_matrix(d), max_factors; kwargs...)

select_dynamic_factors(d::TimeSeriesData, max_r::Int, max_p::Int; kwargs...) =
    select_dynamic_factors(to_matrix(d), max_r, max_p; kwargs...)

select_qfm_factors(d::TimeSeriesData, r_max::Int, tau::Real=0.5; kwargs...) =
    select_qfm_factors(to_matrix(d), r_max, tau; kwargs...)

test_onatski_q(d::TimeSeriesData, k0::Int, k1::Int; kwargs...) =
    test_onatski_q(to_matrix(d), k0, k1; kwargs...)

select_gdfm_factors(d::TimeSeriesData, max_q::Int=min(8, d.n_vars - 2); kwargs...) =
    select_gdfm_factors(to_matrix(d), max_q; kwargs...)

ahn_horenstein(d::TimeSeriesData,
               k_max::Int=min(10, min(d.T_obs, d.n_vars) - 2); kwargs...) =
    ahn_horenstein(to_matrix(d), k_max; kwargs...)

onatski_ed(d::TimeSeriesData,
           k_max::Int=min(10, min(d.T_obs, d.n_vars) - 2); kwargs...) =
    onatski_ed(to_matrix(d), k_max; kwargs...)

estimate_gdfm_fhlz(d::TimeSeriesData, q::Int; kwargs...) =
    estimate_gdfm_fhlz(to_matrix(d), q; varnames=d.varnames, kwargs...)

estimate_lms_svar(d::TimeSeriesData, p::Int; kwargs...) =
    estimate_lms_svar(to_matrix(d), p; varnames=d.varnames, kwargs...)

# --- Wave-4 v1.1.0 (#887, #896, #897, #904, #906, #907, #920) ---
estimate_qfm(d::TimeSeriesData, r_or_auto::Union{Int,Symbol,AbstractVector{<:Integer}},
             taus::AbstractVector{<:Real}; kwargs...) =
    estimate_qfm(to_matrix(d), r_or_auto, taus; varnames=d.varnames, kwargs...)

estimate_gdfm_i1(d::TimeSeriesData, q::Int; kwargs...) =
    estimate_gdfm_i1(to_matrix(d), q; varnames=d.varnames, kwargs...)

eurocoin_indicator(d::TimeSeriesData, target_obs::AbstractVector{<:Real}, q::Int; kwargs...) =
    eurocoin_indicator(to_matrix(d), target_obs, q; kwargs...)

select_gmm_moments(d::TimeSeriesData, p::Union{Int,Nothing}=nothing; kwargs...) =
    select_gmm_moments(to_matrix(d), p; varnames=Vector{String}(d.varnames), kwargs...)

estimate_lanne_luoto_gmm(d::TimeSeriesData, p::Union{Int,Nothing}=nothing; kwargs...) =
    estimate_lanne_luoto_gmm(to_matrix(d), p; varnames=Vector{String}(d.varnames), kwargs...)

estimate_svarma(d::TimeSeriesData, p::Int, q::Int=1; kwargs...) =
    estimate_svarma(to_matrix(d), p, q; varnames=d.varnames, kwargs...)

estimate_sv_svar(d::TimeSeriesData, p::Int; kwargs...) =
    estimate_sv_svar(to_matrix(d), p; varnames=d.varnames, kwargs...)

test_sufficient_information(
    first_arg::Union{VARModel,AbstractMatrix,AbstractNonGaussianSVAR,SVARMAModel,AbstractVector},
    d::TimeSeriesData; kwargs...,
) = test_sufficient_information(first_arg, to_matrix(d); kwargs...)

test_sufficient_information(s::TimeSeriesData, x::Union{AbstractMatrix,FactorModel}; kwargs...) =
    test_sufficient_information(to_matrix(s), x; kwargs...)

test_sufficient_information(s::TimeSeriesData, d::TimeSeriesData; kwargs...) =
    test_sufficient_information(to_matrix(s), to_matrix(d); kwargs...)

"""
    estimate_ri(build_or_prob, d::TimeSeriesData; observables=nothing, kwargs...) -> RIEstimationResult

Estimate a steady-state LQG Rational Inattention model from a [`TimeSeriesData`](@ref)
container, forwarding its numeric matrix and calendar dates to the matrix estimator.

# Arguments
- `build_or_prob`: a [`RationalInattentionProblem`](@ref) or parameter-to-problem builder function.
- `d::TimeSeriesData`: observed time-series container.

# Keyword Arguments
- `observables=nothing`: observable variable names; inferred automatically from `d.varnames` when all match state, perceived-state, or action names of a `RationalInattentionProblem`.
- `method::Symbol=:mle`: estimation method (`:mle` or `:bayes`).
- `estimate_param::Symbol=:capacity`: attention parameter (`:capacity` or `:omega`).
- `extra_params_init::AbstractVector{<:Real}=Float64[]`: initial values for additional structural parameters.
- `extra_param_names::AbstractVector{<:AbstractString}=String[]`: display names for additional structural parameters.
- `priors=nothing`: prior specification for `:bayes` estimation.
- `cov_type::Symbol=:hessian`: MLE covariance estimator (`:hessian` or `:sandwich`).
- `init_param::Union{Nothing,Real}=nothing`: optional starting value for the attention parameter.
- `measurement_error::Union{Nothing,Real,AbstractVector{<:Real}}=nothing`: optional observation noise variance(s).
- `n_draws::Int=1000`: posterior draws for `:bayes`.
- `burnin::Int=250`: burn-in iterations for `:bayes`.
- `step_scale::Real=0.1`: proposal step scale for `:bayes` RWMH.
- `dates=nothing`: date vector (auto-populated from `d`).
- `rng::AbstractRNG=Random.default_rng()`: random number generator for `:bayes`.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.
"""
function estimate_ri(build_or_prob, d::TimeSeriesData; observables=nothing, kwargs...)
    obs_eff = observables
    if obs_eff === nothing && build_or_prob isa RationalInattentionProblem
        all_names = vcat(
            build_or_prob.state_names,
            [nm * "_hat" for nm in build_or_prob.state_names],
            build_or_prob.action_names,
        )
        if !isempty(d.varnames) && all(v -> v in all_names, d.varnames)
            obs_eff = d.varnames
        end
    end
    return estimate_ri(build_or_prob, to_matrix(d);
                       observables=obs_eff, dates=_ts_dates(d), kwargs...)
end

# --- Wave-5 v1.1.0 (#889, #890, #898, #899, #914) ---
growth_at_risk(d::TimeSeriesData,
               target_col::Union{Int,AbstractString,Symbol,AbstractVector{<:Real}},
               h::Int=1; kwargs...) =
    growth_at_risk(to_matrix(d), target_col, h; varnames=d.varnames, dates=_ts_dates(d), kwargs...)

estimate_qvar(d::TimeSeriesData, p::Int,
              taus::AbstractVector{<:Real}=Float64[0.10, 0.50, 0.90]; kwargs...) =
    estimate_qvar(to_matrix(d), p, taus; varnames=d.varnames, kwargs...)

estimate_qfavar(d::TimeSeriesData,
                Y_key::Union{AbstractMatrix,AbstractVector{<:Integer}},
                r::Int, p::Int,
                taus::AbstractVector{<:Real}=Float64[0.10, 0.50, 0.90]; kwargs...) =
    estimate_qfavar(to_matrix(d), Y_key, r, p, taus; panel_varnames=d.varnames, kwargs...)

estimate_qfavar(d::TimeSeriesData, y_key::TimeSeriesData,
                r::Int, p::Int,
                taus::AbstractVector{<:Real}=Float64[0.10, 0.50, 0.90]; kwargs...) =
    estimate_qfavar(to_matrix(d), to_matrix(y_key), r, p, taus;
                    panel_varnames=d.varnames, key_names=y_key.varnames, kwargs...)

estimate_tv_gdfm(d::TimeSeriesData, q::Int; kwargs...) =
    estimate_tv_gdfm(to_matrix(d), q; varnames=d.varnames, kwargs...)

nowcast(gdfm::GeneralizedDynamicFactorModel, d::TimeSeriesData, h::Int=0; kwargs...) =
    nowcast(gdfm, to_matrix(d), h; dates=_ts_dates(d), kwargs...)

function _dsgevar_model_obs_syms(sys_or_sol)::Union{Nothing,Set{Symbol}}
    if sys_or_sol isa DSGESolution || sys_or_sol isa PerturbationSolution
        return Set{Symbol}(sys_or_sol.spec.endog)
    elseif sys_or_sol isa _CompiledSpec
        return Set{Symbol}(sys_or_sol.endog)
    elseif sys_or_sol isa ABCDSystem
        return Set{Symbol}(Symbol.(sys_or_sol.obs_names))
    elseif sys_or_sol isa SSJEconomySolution
        return Set{Symbol}(Symbol.(sys_or_sol.obs_names))
    elseif sys_or_sol isa HADSGESolution
        return Set{Symbol}(Symbol.(_ha_obs_names(sys_or_sol)))
    elseif sys_or_sol isa Economy
        ce = _ensure_compiled(sys_or_sol)
        return Set{Symbol}(ce.endog)
    end
    return nothing
end

function _dsgevar_ts_observables(sys_or_sol, d::TimeSeriesData, observables)
    observables !== nothing && return observables
    syms = Symbol.(d.varnames)
    isempty(syms) && return nothing
    avail = _dsgevar_model_obs_syms(sys_or_sol)
    avail === nothing && return nothing
    return all(s -> s in avail, syms) ? syms : nothing
end

marginal_likelihood(prior::DSGEVARPrior, d::TimeSeriesData) =
    marginal_likelihood(prior, to_matrix(d))

function marginal_likelihood(
    sys_or_sol::Union{ABCDSystem,DSGESolution,PerturbationSolution,HADSGESolution,
                      StateSpaceModel,_CompiledSpec,Economy,SSJEconomySolution},
    d::TimeSeriesData, p::Int, lambda::Real;
    observables=nothing, kwargs...,
)
    obs_use = _dsgevar_ts_observables(sys_or_sol, d, observables)
    return marginal_likelihood(sys_or_sol, to_matrix(d), p, lambda;
                               observables=obs_use, kwargs...)
end

smoother(ss::DSGEStateSpace, d::TimeSeriesData; kwargs...) =
    smoother(ss, to_matrix(d); dates=_ts_dates(d), kwargs...)

smoother(sol::DSGESolution, d::TimeSeriesData, observables::Vector{Symbol}; kwargs...) =
    smoother(sol, to_matrix(d), observables; dates=_ts_dates(d), kwargs...)

particle_smoother(nss::NonlinearStateSpace, d::TimeSeriesData; kwargs...) =
    particle_smoother(nss, to_matrix(d); dates=_ts_dates(d), kwargs...)

function select_dsge_var_lambda(
    sol_or_sys::Union{ABCDSystem,DSGESolution,PerturbationSolution,HADSGESolution,
                      StateSpaceModel,_CompiledSpec,Economy,SSJEconomySolution},
    d::TimeSeriesData, p::Int;
    observables=nothing, kwargs...,
)
    obs_use = _dsgevar_ts_observables(sol_or_sys, d, observables)
    return select_dsge_var_lambda(sol_or_sys, to_matrix(d), p;
                                  observables=obs_use, kwargs...)
end

function estimate_dsge_var(
    sol_or_sys::Union{ABCDSystem,DSGESolution,PerturbationSolution,HADSGESolution,
                      StateSpaceModel,_CompiledSpec,Economy,SSJEconomySolution},
    d::TimeSeriesData, p::Int;
    observables=nothing, kwargs...,
)
    obs_use = _dsgevar_ts_observables(sol_or_sys, d, observables)
    return estimate_dsge_var(sol_or_sys, to_matrix(d), p;
                             observables=obs_use, dates=_ts_dates(d), kwargs...)
end

bai_ng_q(d::TimeSeriesData, r::Int; kwargs...) =
    bai_ng_q(to_matrix(d), r; kwargs...)

"""
    amengual_watson_q(d::TimeSeriesData, r::Int; p::Int=1, standardize::Bool=true) -> AmengualWatsonResult

Estimate the number of dynamic factors ``q`` in a [`TimeSeriesData`](@ref) panel via
the Amengual–Watson (2007) residual-factor criterion.

# Arguments
- `d::TimeSeriesData`: multivariate time-series panel.
- `r::Int`: number of static PCA factors.

# Keyword Arguments
- `p::Int=1`: number of factor lags included in the projection regression.
- `standardize::Bool=true`: standardize series before extracting static PCA factors.
"""
amengual_watson_q(d::TimeSeriesData, r::Int; p::Int=1, kwargs...) =
    amengual_watson_q(to_matrix(d), r; p=p, kwargs...)

estimate_structural_dfm(d::TimeSeriesData, q::Int; kwargs...) =
    estimate_structural_dfm(to_matrix(d), q; varnames=d.varnames, dates=_ts_dates(d), kwargs...)

estimate_structural_dfm(d::TimeSeriesData, q::Symbol; kwargs...) =
    estimate_structural_dfm(to_matrix(d), q; varnames=d.varnames, dates=_ts_dates(d), kwargs...)

estimate_favar(d::TimeSeriesData, key_indices::Vector{Int}, r::Int, p::Int; kwargs...) =
    estimate_favar(to_matrix(d), key_indices, r, p; panel_varnames=d.varnames, dates=_ts_dates(d), kwargs...)

estimate_favar(d::TimeSeriesData, Y_key::AbstractMatrix, r::Int, p::Int; kwargs...) =
    estimate_favar(to_matrix(d), Y_key, r, p; panel_varnames=d.varnames, dates=_ts_dates(d), kwargs...)

# LP
estimate_lp(d::TimeSeriesData, shock_var::Int, horizon::Int; kwargs...) =
    estimate_lp(to_matrix(d), shock_var, horizon; varnames=d.varnames, dates=_ts_dates(d), kwargs...)

estimate_lp_iv(d::TimeSeriesData, shock_var::Int, instruments::AbstractMatrix, horizon::Int; kwargs...) =
    estimate_lp_iv(to_matrix(d), shock_var, instruments, horizon; varnames=d.varnames, dates=_ts_dates(d), kwargs...)

estimate_smooth_lp(d::TimeSeriesData, shock_var::Int, horizon::Int; kwargs...) =
    estimate_smooth_lp(to_matrix(d), shock_var, horizon; varnames=d.varnames, dates=_ts_dates(d), kwargs...)

estimate_state_lp(d::TimeSeriesData, shock_var::Int, state_var::AbstractVector, horizon::Int; kwargs...) =
    estimate_state_lp(to_matrix(d), shock_var, state_var, horizon; varnames=d.varnames, dates=_ts_dates(d), kwargs...)

estimate_structural_lp(d::TimeSeriesData, horizon::Int; kwargs...) =
    estimate_structural_lp(to_matrix(d), horizon; varnames=d.varnames, dates=_ts_dates(d), kwargs...)

estimate_lp_cholesky(d::TimeSeriesData, horizon::Int; kwargs...) =
    estimate_lp_cholesky(to_matrix(d), horizon; varnames=d.varnames, dates=_ts_dates(d), kwargs...)

estimate_lp_gmm(d::TimeSeriesData, shock_var::Int, horizon::Int; kwargs...) =
    estimate_lp_gmm(to_matrix(d), shock_var, horizon; kwargs...)

estimate_lp_multi(d::TimeSeriesData, shock_vars::Vector{Int}, horizon::Int; kwargs...) =
    estimate_lp_multi(to_matrix(d), shock_vars, horizon; varnames=d.varnames, kwargs...)

estimate_propensity_lp(d::TimeSeriesData, treatment::AbstractVector,
                       covariates::AbstractMatrix, horizon::Int; kwargs...) =
    estimate_propensity_lp(to_matrix(d), treatment, covariates, horizon;
                           varnames=d.varnames, dates=_ts_dates(d), kwargs...)

estimate_propensity_lp(d::TimeSeriesData, treatment::AbstractVector,
                       covariates::TimeSeriesData, horizon::Int; kwargs...) =
    estimate_propensity_lp(to_matrix(d), treatment, to_matrix(covariates), horizon;
                           varnames=d.varnames, dates=_ts_dates(d), kwargs...)

estimate_doubly_robust_lp(d::TimeSeriesData, treatment::AbstractVector,
                          covariates::AbstractMatrix, horizon::Int; kwargs...) =
    estimate_doubly_robust_lp(to_matrix(d), treatment, covariates, horizon;
                              varnames=d.varnames, dates=_ts_dates(d), kwargs...)

estimate_doubly_robust_lp(d::TimeSeriesData, treatment::AbstractVector,
                          covariates::TimeSeriesData, horizon::Int; kwargs...) =
    estimate_doubly_robust_lp(to_matrix(d), treatment, to_matrix(covariates), horizon;
                              varnames=d.varnames, dates=_ts_dates(d), kwargs...)

# Johansen test
test_johansen(d::TimeSeriesData, p::Int; kwargs...) =
    test_johansen(to_matrix(d), p; kwargs...)

# =============================================================================
# Univariate dispatch wrappers (TimeSeriesData → Vector)
# =============================================================================

# ARIMA family
estimate_ar(d::TimeSeriesData, p::Int; kwargs...) =
    estimate_ar(to_vector(d), p; dates=_ts_dates(d), kwargs...)

estimate_ma(d::TimeSeriesData, q::Int; kwargs...) =
    estimate_ma(to_vector(d), q; dates=_ts_dates(d), kwargs...)

estimate_arma(d::TimeSeriesData, p::Int, q::Int; kwargs...) =
    estimate_arma(to_vector(d), p, q; dates=_ts_dates(d), kwargs...)

estimate_arima(d::TimeSeriesData, p::Int, dd::Int, q::Int; kwargs...) =
    estimate_arima(to_vector(d), p, dd, q; dates=_ts_dates(d), kwargs...)

estimate_sarima(d::TimeSeriesData, p::Int, dd::Int, q::Int, P::Int, D::Int, Q::Int, s::Int; kwargs...) =
    estimate_sarima(to_vector(d), p, dd, q, P, D, Q, s; dates=_ts_dates(d), kwargs...)

auto_sarima(d::TimeSeriesData, s::Int; kwargs...) =
    auto_sarima(to_vector(d), s; dates=_ts_dates(d), kwargs...)

estimate_arfima(d::TimeSeriesData, p::Int, q::Int; kwargs...) =
    estimate_arfima(to_vector(d), p, q; dates=_ts_dates(d), kwargs...)

# Nonlinear time-series models
function estimate_threshold(y::TimeSeriesData, X::AbstractMatrix, q::AbstractVector; kwargs...)
    m = estimate_threshold(to_vector(y), X, q; dates=_ts_dates(y), kwargs...)
    dts = _ts_dates(y)
    (m.dates === nothing && dts !== nothing) ? _with_dates(m, dts) : m
end

function estimate_threshold(y::TimeSeriesData, X::TimeSeriesData, q::TimeSeriesData; kwargs...)
    m = estimate_threshold(to_vector(y), to_matrix(X), to_vector(q);
                           xnames=X.varnames, qname=q.varnames[1], dates=_ts_dates(y), kwargs...)
    dts = _ts_dates(y)
    (m.dates === nothing && dts !== nothing) ? _with_dates(m, dts) : m
end

function estimate_setar(d::TimeSeriesData, p::Int; kwargs...)
    m = estimate_setar(to_vector(d), p; dates=_ts_dates(d), kwargs...)
    dts = _ts_dates(d)
    (m.dates === nothing && dts !== nothing) ? _with_dates(m, dts) : m
end

function estimate_star(d::TimeSeriesData, p::Int; kwargs...)
    m = estimate_star(to_vector(d), p; dates=_ts_dates(d), kwargs...)
    dts = _ts_dates(d)
    (m.dates === nothing && dts !== nothing) ? _with_dates(m, dts) : m
end

function estimate_ms(y::TimeSeriesData, X::AbstractMatrix; kwargs...)
    m = estimate_ms(to_vector(y), X; dates=_ts_dates(y), kwargs...)
    dts = _ts_dates(y)
    (m.dates === nothing && dts !== nothing) ? _with_dates(m, dts) : m
end

function estimate_ms(y::TimeSeriesData, X::TimeSeriesData; kwargs...)
    m = estimate_ms(to_vector(y), to_matrix(X); xnames=X.varnames, dates=_ts_dates(y), kwargs...)
    dts = _ts_dates(y)
    (m.dates === nothing && dts !== nothing) ? _with_dates(m, dts) : m
end

function estimate_ms(d::TimeSeriesData; kwargs...)
    m = estimate_ms(to_vector(d); dates=_ts_dates(d), kwargs...)
    dts = _ts_dates(d)
    (m.dates === nothing && dts !== nothing) ? _with_dates(m, dts) : m
end

function estimate_ms_ar(d::TimeSeriesData, p::Int; kwargs...)
    m = estimate_ms_ar(to_vector(d), p; yname=d.varnames[1], dates=_ts_dates(d), kwargs...)
    dts = _ts_dates(d)
    (m.dates === nothing && dts !== nothing) ? _with_dates(m, dts) : m
end

# Volatility models
estimate_arch(d::TimeSeriesData, q::Int; kwargs...) =
    estimate_arch(to_vector(d), q; dates=_ts_dates(d), kwargs...)

estimate_garch(d::TimeSeriesData, p::Int=1, q::Int=1; kwargs...) =
    estimate_garch(to_vector(d), p, q; dates=_ts_dates(d), kwargs...)

estimate_egarch(d::TimeSeriesData, p::Int=1, q::Int=1; kwargs...) =
    estimate_egarch(to_vector(d), p, q; dates=_ts_dates(d), kwargs...)

estimate_gjr_garch(d::TimeSeriesData, p::Int=1, q::Int=1; kwargs...) =
    estimate_gjr_garch(to_vector(d), p, q; dates=_ts_dates(d), kwargs...)

estimate_igarch(d::TimeSeriesData, p::Int=1, q::Int=1; kwargs...) =
    estimate_igarch(to_vector(d), p, q; dates=_ts_dates(d), kwargs...)

estimate_aparch(d::TimeSeriesData, p::Int=1, q::Int=1; kwargs...) =
    estimate_aparch(to_vector(d), p, q; dates=_ts_dates(d), kwargs...)

estimate_figarch(d::TimeSeriesData, p::Int=1, q::Int=1; kwargs...) =
    estimate_figarch(to_vector(d), p, q; dates=_ts_dates(d), kwargs...)

estimate_fiegarch(d::TimeSeriesData, p::Int=1, q::Int=1; kwargs...) =
    estimate_fiegarch(to_vector(d), p, q; dates=_ts_dates(d), kwargs...)

estimate_cgarch(d::TimeSeriesData; kwargs...) =
    estimate_cgarch(to_vector(d); dates=_ts_dates(d), kwargs...)

estimate_garch_midas(r::TimeSeriesData, x_lf::TimeSeriesData; kwargs...) =
    estimate_garch_midas(to_vector(r), to_vector(x_lf); dates=_ts_dates(r), kwargs...)
estimate_garch_midas(r::TimeSeriesData, x_lf::AbstractVector; kwargs...) =
    estimate_garch_midas(to_vector(r), x_lf; dates=_ts_dates(r), kwargs...)
estimate_garch_midas(r::TimeSeriesData; kwargs...) =
    estimate_garch_midas(to_vector(r); dates=_ts_dates(r), kwargs...)

estimate_sv(d::TimeSeriesData; kwargs...) =
    estimate_sv(to_vector(d); dates=_ts_dates(d), kwargs...)

# Filters
filter_hp(d::TimeSeriesData; kwargs...) =
    filter_hp(to_vector(d); dates=_ts_dates(d), kwargs...)

filter_hamilton(d::TimeSeriesData; kwargs...) =
    filter_hamilton(to_vector(d); dates=_ts_dates(d), kwargs...)

filter_beveridge_nelson(d::TimeSeriesData; kwargs...) =
    filter_beveridge_nelson(to_vector(d); dates=_ts_dates(d), kwargs...)

filter_baxter_king(d::TimeSeriesData; kwargs...) =
    filter_baxter_king(to_vector(d); dates=_ts_dates(d), kwargs...)

filter_boosted_hp(d::TimeSeriesData; kwargs...) =
    filter_boosted_hp(to_vector(d); dates=_ts_dates(d), kwargs...)

filter_x13(d::TimeSeriesData; kwargs...) =
    filter_x13(to_vector(d); dates=_ts_dates(d), kwargs...)

filter_bandpass(d::TimeSeriesData, f_low::Real, f_high::Real; kwargs...) =
    filter_bandpass(to_vector(d), f_low, f_high; dates=_ts_dates(d), kwargs...)

# Unit root & structural break tests
test_adf(d::TimeSeriesData; kwargs...) =
    test_adf(to_vector(d); kwargs...)

test_kpss(d::TimeSeriesData; kwargs...) =
    test_kpss(to_vector(d); kwargs...)

test_pp(d::TimeSeriesData; kwargs...) =
    test_pp(to_vector(d); kwargs...)

test_za(d::TimeSeriesData; kwargs...) =
    test_za(to_vector(d); dates=_ts_dates(d), kwargs...)

test_ng_perron(d::TimeSeriesData; kwargs...) =
    test_ng_perron(to_vector(d); kwargs...)

test_sadf(d::TimeSeriesData; kwargs...) =
    test_sadf(to_vector(d); dates=_ts_dates(d), kwargs...)

test_gsadf(d::TimeSeriesData; kwargs...) =
    test_gsadf(to_vector(d); dates=_ts_dates(d), kwargs...)

test_adf_2break(d::TimeSeriesData; kwargs...) =
    test_adf_2break(to_vector(d); dates=_ts_dates(d), kwargs...)

test_gregory_hansen(d::TimeSeriesData; kwargs...) =
    test_gregory_hansen(to_matrix(d); dates=_ts_dates(d), kwargs...)

test_andrews(d::TimeSeriesData, X::AbstractMatrix; kwargs...) =
    test_andrews(to_vector(d), X; dates=_ts_dates(d), kwargs...)

test_andrews(y::TimeSeriesData, X::TimeSeriesData; kwargs...) =
    test_andrews(to_vector(y), to_matrix(X); dates=_ts_dates(y), kwargs...)

test_bai_perron(d::TimeSeriesData, X::AbstractMatrix; kwargs...) =
    test_bai_perron(to_vector(d), X; dates=_ts_dates(d), kwargs...)

test_bai_perron(y::TimeSeriesData, X::TimeSeriesData; kwargs...) =
    test_bai_perron(to_vector(y), to_matrix(X); dates=_ts_dates(y), kwargs...)

# Additional univariate & multivariate raw-data tests (INFRA-03 / #1010, API-02 / #1024, API-04 / #1026)
for fn in (
    :test_bartlett_white_noise, :test_bds, :test_box_pierce, :test_dfgls,
    :test_durbin_watson, :test_edf, :test_ers, :test_fisher,
    :test_fourier_adf, :test_fourier_kpss, :test_gph, :test_local_whittle,
    :test_hegy, :test_ljung_box, :test_ljung_box_squared,
    :test_sign_bias, :test_variance_ratio,
)
    @eval $fn(d::TimeSeriesData; kwargs...) = $fn(to_vector(d); kwargs...)
end

test_lm_unitroot(d::TimeSeriesData; kwargs...) =
    test_lm_unitroot(to_vector(d); dates=_ts_dates(d), kwargs...)

test_arch_lm(d::TimeSeriesData, q::Int=5) = test_arch_lm(to_vector(d), q)
test_star_linearity(d::TimeSeriesData, p::Int; kwargs...) =
    test_star_linearity(to_vector(d), p; kwargs...)
test_hansen_linearity(y::TimeSeriesData, X::AbstractMatrix, q::AbstractVector; kwargs...) =
    test_hansen_linearity(to_vector(y), X, q; kwargs...)
test_hansen_linearity(y::TimeSeriesData, X::TimeSeriesData, q::TimeSeriesData; kwargs...) =
    test_hansen_linearity(to_vector(y), to_matrix(X), to_vector(q); kwargs...)

for fn in (:test_doornik_hansen, :test_henze_zirkler, :test_jarque_bera, :test_mardia)
    @eval $fn(d::TimeSeriesData; kwargs...) = $fn(to_matrix(d); kwargs...)
end

test_factor_break(d::TimeSeriesData, r::Int; kwargs...) =
    test_factor_break(to_matrix(d), r; dates=_ts_dates(d), kwargs...)
test_factor_break(d::TimeSeriesData; kwargs...) =
    test_factor_break(to_matrix(d); dates=_ts_dates(d), kwargs...)

test_engle_granger(d::TimeSeriesData; kwargs...) =
    test_engle_granger(to_matrix(d); kwargs...)
test_engle_granger(y::TimeSeriesData, X::TimeSeriesData; kwargs...) =
    test_engle_granger(to_vector(y), to_matrix(X); kwargs...)
test_engle_granger(y::TimeSeriesData, X::AbstractVecOrMat; kwargs...) =
    test_engle_granger(to_vector(y), X; kwargs...)

test_phillips_ouliaris(d::TimeSeriesData; kwargs...) =
    test_phillips_ouliaris(to_matrix(d); kwargs...)
test_phillips_ouliaris(y::TimeSeriesData, X::TimeSeriesData; kwargs...) =
    test_phillips_ouliaris(to_vector(y), to_matrix(X); kwargs...)
test_phillips_ouliaris(y::TimeSeriesData, X::AbstractVecOrMat; kwargs...) =
    test_phillips_ouliaris(to_vector(y), X; kwargs...)

# =============================================================================
# Nowcast dispatch wrappers (TimeSeriesData → Matrix)
# =============================================================================

estimate_nowcast_dfm(d::TimeSeriesData, nM::Int, nQ::Int; kwargs...) =
    estimate_nowcast_dfm(to_matrix(d), nM, nQ; dates=_ts_dates(d), varnames=d.varnames, kwargs...)

estimate_nowcast_bvar(d::TimeSeriesData, nM::Int, nQ::Int; kwargs...) =
    estimate_nowcast_bvar(to_matrix(d), nM, nQ; dates=_ts_dates(d), varnames=d.varnames, kwargs...)

estimate_nowcast_bridge(d::TimeSeriesData, nM::Int, nQ::Int; kwargs...) =
    estimate_nowcast_bridge(to_matrix(d), nM, nQ; dates=_ts_dates(d), varnames=d.varnames, kwargs...)

nowcast_news(model::Union{NowcastDFM,NowcastBVAR},
             X_old::TimeSeriesData, X_new::TimeSeriesData,
             target_period::Union{Int,AbstractString,Dates.Date,Dates.DateTime}; kwargs...) =
    nowcast_news(model, to_matrix(X_old), to_matrix(X_new), target_period;
                 dates=something(_ts_dates(X_new), _ts_dates(X_old), Some(nothing)),
                 varnames=X_new.varnames, kwargs...)

nowcast_news(model::Union{NowcastDFM,NowcastBVAR},
             X_old::TimeSeriesData, X_new::AbstractMatrix,
             target_period::Union{Int,AbstractString,Dates.Date,Dates.DateTime}; kwargs...) =
    nowcast_news(model, to_matrix(X_old), X_new, target_period;
                 dates=_ts_dates(X_old), varnames=X_old.varnames, kwargs...)

nowcast_news(model::Union{NowcastDFM,NowcastBVAR},
             X_old::AbstractMatrix, X_new::TimeSeriesData,
             target_period::Union{Int,AbstractString,Dates.Date,Dates.DateTime}; kwargs...) =
    nowcast_news(model, X_old, to_matrix(X_new), target_period;
                 dates=_ts_dates(X_new), varnames=X_new.varnames, kwargs...)

# =============================================================================
# DSGE / Bayesian DSGE dispatch wrappers (TimeSeriesData → Matrix)
# =============================================================================

estimate_dsge(spec::_CompiledSpec, d::TimeSeriesData, param_names::Vector{Symbol}; kwargs...) =
    estimate_dsge(spec, to_matrix(d), param_names; kwargs...)
estimate_dsge(econ::Economy, d::TimeSeriesData, param_names::Vector{Symbol}; kwargs...) =
    estimate_dsge(_economy_to_compiled_spec(econ), to_matrix(d), param_names; kwargs...)

function _auto_dsge_observables(spec::_CompiledSpec, d::TimeSeriesData, observables::Vector{Symbol})
    if isempty(observables) && !isempty(d.varnames)
        cand = Symbol.(d.varnames)
        if all(s -> s in spec.endog, cand)
            return cand
        end
    end
    return observables
end

function estimate_dsge_bayes(spec::_CompiledSpec, d::TimeSeriesData,
                             theta0::Union{AbstractVector{<:Real},
                                           AbstractDict{Symbol,<:Real},NamedTuple};
                             observables::Vector{Symbol}=Symbol[], kwargs...)
    obs = _auto_dsge_observables(spec, d, observables)
    return estimate_dsge_bayes(spec, to_matrix(d), theta0; observables=obs, kwargs...)
end

function estimate_dsge_bayes(econ::Economy, d::TimeSeriesData,
                             theta0::Union{AbstractVector{<:Real},
                                           AbstractDict{Symbol,<:Real},NamedTuple};
                             observables::Vector{Symbol}=Symbol[], kwargs...)
    spec = _economy_to_compiled_spec(econ)
    obs = _auto_dsge_observables(spec, d, observables)
    return estimate_dsge_bayes(spec, to_matrix(d), theta0; observables=obs, kwargs...)
end

estimate_dsge_var(spec_or_econ::Union{_CompiledSpec,Economy}, d::TimeSeriesData, p::Int,
                  param_names::Vector{Symbol}; kwargs...) =
    estimate_dsge_var(spec_or_econ, to_matrix(d), p, param_names; dates=_ts_dates(d), kwargs...)

# =============================================================================
# CrossSectionData dispatch wrappers (unified column selector + intercept)
# =============================================================================

const _CSColSel = Union{Symbol, AbstractString, Integer}

function _cs_col_index(d::CrossSectionData, col::_CSColSel)
    return _resolve_col_index(d, col)
end

function _cs_col_indices(d::CrossSectionData, cols::AbstractVector)
    isempty(cols) && throw(ArgumentError("No regressor columns selected"))
    return Int[_resolve_col_index(d, c) for c in cols]
end

_cs_col_indices(d::CrossSectionData, col::_CSColSel) = Int[_resolve_col_index(d, col)]

function _cs_extract_yX(d::CrossSectionData{T}, depvar::_CSColSel, indepvars;
                        intercept::Bool=true) where {T}
    yi = _cs_col_index(d, depvar)
    xis = _cs_col_indices(d, indepvars)
    y = Vector{T}(d.data[:, yi])
    Xcore = Matrix{T}(d.data[:, xis])
    xnames = String[d.varnames[j] for j in xis]
    if intercept
        X = hcat(ones(T, d.N_obs), Xcore)
        vnames = vcat("(Intercept)", xnames)
    else
        X = Xcore
        vnames = xnames
    end
    return y, X, vnames, d.varnames[yi]
end

for fn in (
    :estimate_reg, :estimate_logit, :estimate_probit, :estimate_mlogit,
    :estimate_poisson, :estimate_negbin, :estimate_tobit, :estimate_truncreg,
)
    @eval function $fn(d::CrossSectionData{T}, depvar::_CSColSel,
                       indepvars::Union{_CSColSel,AbstractVector};
                       intercept::Bool=true, kwargs...) where {T}
        y, X, vnames, depname = _cs_extract_yX(d, depvar, indepvars; intercept=intercept)
        return $fn(y, X; varnames=vnames, depvar=depname, kwargs...)
    end
end

# Ordered models use cutpoints instead of an intercept by default.
for fn in (:estimate_ologit, :estimate_oprobit)
    @eval function $fn(d::CrossSectionData{T}, depvar::_CSColSel,
                       indepvars::Union{_CSColSel,AbstractVector};
                       intercept::Bool=false, kwargs...) where {T}
        y, X, vnames, depname = _cs_extract_yX(d, depvar, indepvars; intercept=intercept)
        return $fn(y, X; varnames=vnames, depvar=depname, kwargs...)
    end
end

# Penalized regressions center/standardize and fit `beta0` internally by default.
for fn in (:estimate_ridge, :estimate_lasso, :estimate_elastic_net)
    @eval function $fn(d::CrossSectionData{T}, depvar::_CSColSel,
                       indepvars::Union{_CSColSel,AbstractVector};
                       intercept::Bool=false, kwargs...) where {T}
        y, X, vnames, depname = _cs_extract_yX(d, depvar, indepvars; intercept=intercept)
        return $fn(y, X; varnames=vnames, depvar=depname, kwargs...)
    end
end

function estimate_qreg(d::CrossSectionData{T}, depvar::_CSColSel,
                       indepvars::Union{_CSColSel,AbstractVector},
                       tau::Union{Real,AbstractVector}=T(0.5);
                       intercept::Bool=true, kwargs...) where {T}
    y, X, vnames, _ = _cs_extract_yX(d, depvar, indepvars; intercept=intercept)
    return estimate_qreg(y, X, tau; varnames=vnames, kwargs...)
end

"""
    estimate_robust(d::CrossSectionData, depvar, indepvars;
                    intercept=true, kwargs...) -> RobustRegModel

Fit robust regression from a [`CrossSectionData`](@ref) container, selecting response
column `depvar` and regressor columns `indepvars` by `Symbol`, `String`, or integer index.
An intercept column is prepended when `intercept=true`.
"""
function estimate_robust(d::CrossSectionData{T}, depvar::_CSColSel,
                         indepvars::Union{_CSColSel,AbstractVector};
                         intercept::Bool=true,
                         kwargs...) where {T}
    y, X, vnames, depname = _cs_extract_yX(d, depvar, indepvars; intercept=intercept)
    return estimate_robust(y, X; varnames=vnames, depvar=depname, kwargs...)
end

function estimate_propensity_score(d::CrossSectionData{T}, treatment::_CSColSel,
                                   covariates::Union{_CSColSel,AbstractVector};
                                   kwargs...) where {T}
    ti = _cs_col_index(d, treatment)
    xis = _cs_col_indices(d, covariates)
    tr = Vector{Bool}(undef, d.N_obs)
    @inbounds for i in 1:d.N_obs
        v = d.data[i, ti]
        isfinite(v) || throw(DataValidationError(
            "Treatment column '$(d.varnames[ti])' contains missing/non-finite value at row $i"))
        if v == zero(T)
            tr[i] = false
        elseif v == one(T)
            tr[i] = true
        else
            throw(DataValidationError(
                "Treatment column '$(d.varnames[ti])' must be binary {0, 1}; got $v at row $i"))
        end
    end
    X = Matrix{T}(d.data[:, xis])
    return estimate_propensity_score(tr, X; kwargs...)
end

function estimate_iv(d::CrossSectionData{T}, depvar::_CSColSel,
                     exog::AbstractVector,
                     endog::AbstractVector,
                     instruments::AbstractVector;
                     intercept::Bool=true, kwargs...) where {T}
    yi = _cs_col_index(d, depvar)
    y = Vector{T}(d.data[:, yi])
    exog_cols = isempty(exog) ? Int[] : _cs_col_indices(d, exog)
    endog_cols = _cs_col_indices(d, endog)
    iv_cols = _cs_col_indices(d, instruments)

    X_cols = vcat(exog_cols, endog_cols)
    all_iv_cols = vcat(exog_cols, iv_cols)

    Xcore = Matrix{T}(d.data[:, X_cols])
    Zcore = Matrix{T}(d.data[:, all_iv_cols])
    xnames = String[d.varnames[j] for j in X_cols]
    if intercept
        X = hcat(ones(T, d.N_obs), Xcore)
        Z = hcat(ones(T, d.N_obs), Zcore)
        names = vcat("(Intercept)", xnames)
        offset = 1
    else
        X = Xcore
        Z = Zcore
        names = xnames
        offset = 0
    end

    endog_idx = collect((offset + length(exog_cols) + 1):(offset + length(X_cols)))
    return estimate_iv(y, X, Z; endogenous=endog_idx, varnames=names,
                       depvar=d.varnames[yi], kwargs...)
end

function estimate_heckman(d::CrossSectionData{T},
                          outcome_var::_CSColSel,
                          outcome_vars::Union{_CSColSel,AbstractVector},
                          sel_var::_CSColSel,
                          sel_vars::Union{_CSColSel,AbstractVector};
                          intercept::Bool=true, kwargs...) where {T}
    y, X, onames, depname = _cs_extract_yX(d, outcome_var, outcome_vars; intercept=intercept)
    si = _cs_col_index(d, sel_var)
    sel_vec = Vector{T}(d.data[:, si])
    _, Z, snames, _ = _cs_extract_yX(d, sel_var, sel_vars; intercept=intercept)
    return estimate_heckman(y, X, sel_vec, Z;
                            outcome_names=onames, select_names=snames,
                            depvar=depname, kwargs...)
end

function estimate_rdd(d::CrossSectionData{T}, depvar::_CSColSel,
                      running_var::_CSColSel;
                      fuzzy=nothing, kwargs...) where {T}
    yi = _cs_col_index(d, depvar)
    ri = _cs_col_index(d, running_var)
    fuzzy_vec = if fuzzy === nothing
        nothing
    elseif fuzzy isa _CSColSel
        fi = _cs_col_index(d, fuzzy)
        Vector{T}(d.data[:, fi])
    elseif fuzzy isa AbstractVector
        fuzzy
    else
        throw(ArgumentError(
            "fuzzy must be nothing, a column selector, or an AbstractVector; got $(typeof(fuzzy))"))
    end
    return estimate_rdd(Vector{T}(d.data[:, yi]), Vector{T}(d.data[:, ri]);
                        fuzzy=fuzzy_vec, kwargs...)
end

# =============================================================================
# Spectral / ACF dispatch wrappers (TimeSeriesData → Vector)
# =============================================================================

"""Extract a vector from TimeSeriesData, optionally selecting a variable."""
function _ts_extract(d::TimeSeriesData, var)
    var === nothing && return to_vector(d)
    to_vector(d, var isa Symbol ? string(var) : var)
end

"""
    acf(d::TimeSeriesData; var=nothing, lags::Int=0, kwargs...) -> ACFResult

Compute the sample autocorrelation function for a series extracted from a
[`TimeSeriesData`](@ref) container.

# Arguments
- `d::TimeSeriesData`: input time-series container.

# Keyword Arguments
- `var=nothing`: variable name (`String` or `Symbol`) or column index to extract (defaults to the sole series when univariate).
- `lags::Int=0`: maximum lag (`0` uses ``\\min(n - 1, \\operatorname{round}(10\\log_{10} n))``).
- `conf_level::Real=DEFAULT_CI_MACRO`: forwarded confidence level for the white-noise band.
"""
acf(d::TimeSeriesData; var=nothing, lags::Int=0, kwargs...) =
    acf(_ts_extract(d, var); lags=lags, kwargs...)

"""
    pacf(d::TimeSeriesData; var=nothing, lags::Int=0, kwargs...) -> ACFResult

Compute the sample partial autocorrelation function for a series extracted from a
[`TimeSeriesData`](@ref) container.

# Arguments
- `d::TimeSeriesData`: input time-series container.

# Keyword Arguments
- `var=nothing`: variable name (`String` or `Symbol`) or column index to extract.
- `lags::Int=0`: maximum lag (`0` selects default lag length).
- `method::Symbol=:levinson`: forwarded PACF estimator (`:levinson` or `:ols`).
- `conf_level::Real=DEFAULT_CI_MACRO`: forwarded confidence level for the white-noise band.
"""
pacf(d::TimeSeriesData; var=nothing, lags::Int=0, kwargs...) =
    pacf(_ts_extract(d, var); lags=lags, kwargs...)

"""
    acf_pacf(d::TimeSeriesData; var=nothing, lags::Int=0, kwargs...) -> ACFResult

Compute both the sample ACF and PACF for a series extracted from a
[`TimeSeriesData`](@ref) container.

# Arguments
- `d::TimeSeriesData`: input time-series container.

# Keyword Arguments
- `var=nothing`: variable name (`String` or `Symbol`) or column index to extract.
- `lags::Int=0`: maximum lag (`0` selects default lag length).
- `method::Symbol=:levinson`: forwarded PACF estimator (`:levinson` or `:ols`).
- `conf_level::Real=DEFAULT_CI_MACRO`: forwarded confidence level for the white-noise band.
"""
acf_pacf(d::TimeSeriesData; var=nothing, lags::Int=0, kwargs...) =
    acf_pacf(_ts_extract(d, var); lags=lags, kwargs...)

"""
    ccf(d1::TimeSeriesData, d2::TimeSeriesData; var1=nothing, var2=nothing, lags::Int=0, kwargs...) -> ACFResult

Compute the cross-correlation function between two series extracted from
[`TimeSeriesData`](@ref) containers.

# Arguments
- `d1::TimeSeriesData`: first time-series container.
- `d2::TimeSeriesData`: second time-series container.

# Keyword Arguments
- `var1=nothing`: variable name or column index to extract from `d1`.
- `var2=nothing`: variable name or column index to extract from `d2`.
- `lags::Int=0`: maximum lead/lag (`0` selects default lag length).
- `conf_level::Real=DEFAULT_CI_MACRO`: forwarded confidence level for the white-noise band.
"""
ccf(d1::TimeSeriesData, d2::TimeSeriesData; var1=nothing, var2=nothing, lags::Int=0, kwargs...) =
    ccf(_ts_extract(d1, var1), _ts_extract(d2, var2); lags=lags, kwargs...)

"""
    spectral_density(d::TimeSeriesData; var=nothing, kwargs...) -> SpectralDensityResult

Estimate the spectral density of a series extracted from a [`TimeSeriesData`](@ref)
container.

# Arguments
- `d::TimeSeriesData`: input time-series container.

# Keyword Arguments
- `var=nothing`: variable name (`String` or `Symbol`) or column index to extract.
- `method::Symbol=:welch`: forwarded spectral estimator (`:welch`, `:smoothed`, or `:ar`).
"""
spectral_density(d::TimeSeriesData; var=nothing, kwargs...) =
    spectral_density(_ts_extract(d, var); kwargs...)

"""
    periodogram(d::TimeSeriesData; var=nothing, kwargs...) -> SpectralDensityResult

Compute the raw periodogram of a series extracted from a [`TimeSeriesData`](@ref)
container.

# Arguments
- `d::TimeSeriesData`: input time-series container.

# Keyword Arguments
- `var=nothing`: variable name (`String` or `Symbol`) or column index to extract.
- `window::Symbol=:rectangular`: forwarded data taper window.
- `conf_level::Real=DEFAULT_CI_MACRO`: forwarded confidence level for chi-squared bands.
"""
periodogram(d::TimeSeriesData; var=nothing, kwargs...) =
    periodogram(_ts_extract(d, var); kwargs...)

"""
    cross_spectrum(d1::TimeSeriesData, d2::TimeSeriesData; var1=nothing, var2=nothing, kwargs...) -> CrossSpectrumResult

Estimate the cross-spectral density between two series extracted from
[`TimeSeriesData`](@ref) containers.

# Arguments
- `d1::TimeSeriesData`: first time-series container.
- `d2::TimeSeriesData`: second time-series container.

# Keyword Arguments
- `var1=nothing`: variable name or column index to extract from `d1`.
- `var2=nothing`: variable name or column index to extract from `d2`.
- `window::Symbol=:hann`: forwarded Welch taper window.
- `segment_length::Int=0`: forwarded Welch segment length.
- `overlap::Real=0.5`: forwarded segment overlap fraction.
"""
cross_spectrum(d1::TimeSeriesData, d2::TimeSeriesData; var1=nothing, var2=nothing, kwargs...) =
    cross_spectrum(_ts_extract(d1, var1), _ts_extract(d2, var2); kwargs...)

"""
    coherence(d1::TimeSeriesData, d2::TimeSeriesData; var1=nothing, var2=nothing, kwargs...) -> Tuple{Vector,Vector}

Compute squared coherence between two series extracted from [`TimeSeriesData`](@ref)
containers.

# Arguments
- `d1::TimeSeriesData`: first time-series container.
- `d2::TimeSeriesData`: second time-series container.

# Keyword Arguments
- `var1=nothing`: variable name or column index to extract from `d1`.
- `var2=nothing`: variable name or column index to extract from `d2`.
- `window::Symbol=:hann`: forwarded Welch taper window.
- `segment_length::Int=0`: forwarded Welch segment length.
- `overlap::Real=0.5`: forwarded segment overlap fraction.
"""
coherence(d1::TimeSeriesData, d2::TimeSeriesData; var1=nothing, var2=nothing, kwargs...) =
    coherence(_ts_extract(d1, var1), _ts_extract(d2, var2); kwargs...)

# =============================================================================
# Spectral / ACF dispatch wrappers (PanelData → Dict per group)
# =============================================================================

function acf(d::PanelData; var=nothing, lags::Int=0, kwargs...)
    result = Dict{Any,ACFResult}()
    for (i, gname) in enumerate(d.group_names)
        gd = group_data(d, i)
        result[gname] = acf(_ts_extract(gd, var); lags=lags, kwargs...)
    end
    result
end

function spectral_density(d::PanelData; var=nothing, kwargs...)
    result = Dict{Any,SpectralDensityResult}()
    for (i, gname) in enumerate(d.group_names)
        gd = group_data(d, i)
        result[gname] = spectral_density(_ts_extract(gd, var); kwargs...)
    end
    result
end
