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
    to_vector(d::TimeSeriesData, var::Int) -> Vector

Return a single column by index.
"""
function to_vector(d::TimeSeriesData, var::Int)
    1 <= var <= d.n_vars || throw(BoundsError(d, var))
    d.data[:, var]
end

"""
    to_vector(d::TimeSeriesData, var::String) -> Vector

Return a single column by name.
"""
function to_vector(d::TimeSeriesData, var::String)
    idx = findfirst(==(var), d.varnames)
    idx === nothing && throw(ArgumentError("Variable '$var' not found. Available: $(d.varnames)"))
    d.data[:, idx]
end

# =============================================================================
# Multivariate dispatch wrappers (TimeSeriesData → Matrix)
# =============================================================================

_ts_dates(d::TimeSeriesData) = isempty(d.dates) ? nothing : copy(d.dates)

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
    estimate_bvar(to_matrix(d), p; kwargs...)

# Factor models (forward container names like the VAR/LP dispatches do; #538)
estimate_factors(d::TimeSeriesData, r::Int; kwargs...) =
    estimate_factors(to_matrix(d), r; varnames=d.varnames, kwargs...)

estimate_dynamic_factors(d::TimeSeriesData, r::Int, p::Int; kwargs...) =
    estimate_dynamic_factors(to_matrix(d), r, p; kwargs...)

estimate_gdfm(d::TimeSeriesData, q::Int; kwargs...) =
    estimate_gdfm(to_matrix(d), q; varnames=d.varnames, kwargs...)

estimate_qfm(d::TimeSeriesData, r::Int, tau::Real=0.5; kwargs...) =
    estimate_qfm(to_matrix(d), r, tau; varnames=d.varnames, kwargs...)

estimate_qfm(d::TimeSeriesData, r::Symbol, tau::Real=0.5; kwargs...) =
    estimate_qfm(to_matrix(d), r, tau; varnames=d.varnames, kwargs...)

ic_criteria_qfm(d::TimeSeriesData, r_max::Int, tau::Real=0.5; kwargs...) =
    ic_criteria_qfm(to_matrix(d), r_max, tau; kwargs...)

onatski_q_test(d::TimeSeriesData, k0::Int, k1::Int; kwargs...) =
    onatski_q_test(to_matrix(d), k0, k1; kwargs...)

onatski_q_select(d::TimeSeriesData; kwargs...) =
    onatski_q_select(to_matrix(d); kwargs...)

onatski_q_select(d::TimeSeriesData, k_max::Int; kwargs...) =
    onatski_q_select(to_matrix(d), k_max; kwargs...)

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

estimate_ssvarma(d::TimeSeriesData, p::Int, q::Int=1; kwargs...) =
    estimate_ssvarma(to_matrix(d), p, q; varnames=d.varnames, kwargs...)

test_sufficient_information(
    first_arg::Union{VARModel,AbstractMatrix,AbstractNonGaussianSVAR,SVARMAModel,AbstractVector},
    d::TimeSeriesData; kwargs...,
) = test_sufficient_information(first_arg, to_matrix(d); kwargs...)

test_sufficient_information(s::TimeSeriesData, x::Union{AbstractMatrix,FactorModel}; kwargs...) =
    test_sufficient_information(to_matrix(s), x; kwargs...)

test_sufficient_information(s::TimeSeriesData, d::TimeSeriesData; kwargs...) =
    test_sufficient_information(to_matrix(s), to_matrix(d); kwargs...)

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
    growth_at_risk(to_matrix(d), target_col, h; varnames=d.varnames, kwargs...)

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

nowcast_gdfm(gdfm::GeneralizedDynamicFactorModel, d::TimeSeriesData, h::Int=0; kwargs...) =
    nowcast_gdfm(gdfm, to_matrix(d), h; dates=_ts_dates(d), kwargs...)

dsge_var_logml(prior::DSGEVARPrior, d::TimeSeriesData) =
    dsge_var_logml(prior, to_matrix(d))

dsge_var_logml(sys_or_sol::Union{ABCDSystem,DSGESolution,PerturbationSolution,HADSGESolution,StateSpaceModel,_CompiledSpec},
               d::TimeSeriesData, p::Int, lambda::Real; kwargs...) =
    dsge_var_logml(sys_or_sol, to_matrix(d), p, lambda; kwargs...)

select_dsge_var_lambda(sol_or_sys::Union{ABCDSystem,DSGESolution,PerturbationSolution,HADSGESolution,StateSpaceModel,_CompiledSpec},
                       d::TimeSeriesData, p::Int; kwargs...) =
    select_dsge_var_lambda(sol_or_sys, to_matrix(d), p; kwargs...)

estimate_dsge_var(sol_or_sys::Union{ABCDSystem,DSGESolution,PerturbationSolution,HADSGESolution,StateSpaceModel,_CompiledSpec},
                  d::TimeSeriesData, p::Int; kwargs...) =
    estimate_dsge_var(sol_or_sys, to_matrix(d), p; kwargs...)

hallin_liska(d::TimeSeriesData, q_max::Int; kwargs...) =
    hallin_liska(to_matrix(d), q_max; kwargs...)

bai_ng_q(d::TimeSeriesData, r::Int; kwargs...) =
    bai_ng_q(to_matrix(d), r; kwargs...)

amengual_watson_q(d::TimeSeriesData, r::Int, p::Int=1; kwargs...) =
    amengual_watson_q(to_matrix(d), r, p; kwargs...)

ic_criteria_gdfm(d::TimeSeriesData, max_q::Int; kwargs...) =
    ic_criteria_gdfm(to_matrix(d), max_q; kwargs...)

estimate_structural_dfm(d::TimeSeriesData, q::Int; kwargs...) =
    estimate_structural_dfm(to_matrix(d), q; varnames=d.varnames, kwargs...)

estimate_structural_dfm(d::TimeSeriesData, q::Symbol; kwargs...) =
    estimate_structural_dfm(to_matrix(d), q; varnames=d.varnames, kwargs...)

estimate_favar(d::TimeSeriesData, key_indices::Vector{Int}, r::Int, p::Int; kwargs...) =
    estimate_favar(to_matrix(d), key_indices, r, p; panel_varnames=d.varnames, kwargs...)

estimate_favar(d::TimeSeriesData, Y_key::AbstractMatrix, r::Int, p::Int; kwargs...) =
    estimate_favar(to_matrix(d), Y_key, r, p; panel_varnames=d.varnames, kwargs...)

# LP
estimate_lp(d::TimeSeriesData, shock_var::Int, horizon::Int; kwargs...) =
    estimate_lp(to_matrix(d), shock_var, horizon; varnames=d.varnames, kwargs...)

estimate_lp_iv(d::TimeSeriesData, shock_var::Int, instruments::AbstractMatrix, horizon::Int; kwargs...) =
    estimate_lp_iv(to_matrix(d), shock_var, instruments, horizon; varnames=d.varnames, kwargs...)

estimate_smooth_lp(d::TimeSeriesData, shock_var::Int, horizon::Int; kwargs...) =
    estimate_smooth_lp(to_matrix(d), shock_var, horizon; varnames=d.varnames, kwargs...)

estimate_state_lp(d::TimeSeriesData, shock_var::Int, state_var::AbstractVector, horizon::Int; kwargs...) =
    estimate_state_lp(to_matrix(d), shock_var, state_var, horizon; varnames=d.varnames, kwargs...)

structural_lp(d::TimeSeriesData, horizon::Int; kwargs...) =
    structural_lp(to_matrix(d), horizon; varnames=d.varnames, kwargs...)

# Johansen test
johansen_test(d::TimeSeriesData, p::Int; kwargs...) =
    johansen_test(to_matrix(d), p; kwargs...)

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
    m = estimate_threshold(to_vector(y), X, q; kwargs...)
    dts = _ts_dates(y)
    dts === nothing ? m : _with_dates(m, dts)
end

function estimate_threshold(y::TimeSeriesData, X::TimeSeriesData, q::TimeSeriesData; kwargs...)
    m = estimate_threshold(to_vector(y), to_matrix(X), to_vector(q);
                           xnames=X.varnames, qname=q.varnames[1], kwargs...)
    dts = _ts_dates(y)
    dts === nothing ? m : _with_dates(m, dts)
end

function estimate_setar(d::TimeSeriesData, p::Int, delay=1; kwargs...)
    m = estimate_setar(to_vector(d), p, delay; kwargs...)
    dts = _ts_dates(d)
    dts === nothing ? m : _with_dates(m, dts)
end

function estimate_star(d::TimeSeriesData, p::Int; kwargs...)
    m = estimate_star(to_vector(d), p; kwargs...)
    dts = _ts_dates(d)
    dts === nothing ? m : _with_dates(m, dts)
end

function estimate_ms(y::TimeSeriesData, X::AbstractMatrix; kwargs...)
    m = estimate_ms(to_vector(y), X; kwargs...)
    dts = _ts_dates(y)
    dts === nothing ? m : _with_dates(m, dts)
end

function estimate_ms(y::TimeSeriesData, X::TimeSeriesData; kwargs...)
    m = estimate_ms(to_vector(y), to_matrix(X); xnames=X.varnames, kwargs...)
    dts = _ts_dates(y)
    dts === nothing ? m : _with_dates(m, dts)
end

function estimate_ms(d::TimeSeriesData; kwargs...)
    m = estimate_ms(to_vector(d); kwargs...)
    dts = _ts_dates(d)
    dts === nothing ? m : _with_dates(m, dts)
end

function estimate_ms_ar(d::TimeSeriesData, p::Int; kwargs...)
    m = estimate_ms_ar(to_vector(d), p; yname=d.varnames[1], kwargs...)
    dts = _ts_dates(d)
    dts === nothing ? m : _with_dates(m, dts)
end

# Volatility models
estimate_arch(d::TimeSeriesData, q::Int; kwargs...) =
    estimate_arch(to_vector(d), q; kwargs...)

estimate_garch(d::TimeSeriesData, p::Int=1, q::Int=1; kwargs...) =
    estimate_garch(to_vector(d), p, q; kwargs...)

estimate_egarch(d::TimeSeriesData, p::Int=1, q::Int=1; kwargs...) =
    estimate_egarch(to_vector(d), p, q; kwargs...)

estimate_gjr_garch(d::TimeSeriesData, p::Int=1, q::Int=1; kwargs...) =
    estimate_gjr_garch(to_vector(d), p, q; kwargs...)

estimate_sv(d::TimeSeriesData; kwargs...) =
    estimate_sv(to_vector(d); kwargs...)

# Filters
hp_filter(d::TimeSeriesData; kwargs...) =
    hp_filter(to_vector(d); kwargs...)

hamilton_filter(d::TimeSeriesData; kwargs...) =
    hamilton_filter(to_vector(d); kwargs...)

beveridge_nelson(d::TimeSeriesData; kwargs...) =
    beveridge_nelson(to_vector(d); kwargs...)

baxter_king(d::TimeSeriesData; kwargs...) =
    baxter_king(to_vector(d); kwargs...)

boosted_hp(d::TimeSeriesData; kwargs...) =
    boosted_hp(to_vector(d); kwargs...)

x13_filter(d::TimeSeriesData; kwargs...) =
    x13_filter(to_vector(d); dates=_ts_dates(d), kwargs...)

# Unit root & structural break tests
adf_test(d::TimeSeriesData; kwargs...) =
    adf_test(to_vector(d); kwargs...)

kpss_test(d::TimeSeriesData; kwargs...) =
    kpss_test(to_vector(d); kwargs...)

pp_test(d::TimeSeriesData; kwargs...) =
    pp_test(to_vector(d); kwargs...)

za_test(d::TimeSeriesData; kwargs...) =
    za_test(to_vector(d); dates=_ts_dates(d), kwargs...)

ngperron_test(d::TimeSeriesData; kwargs...) =
    ngperron_test(to_vector(d); kwargs...)

sadf_test(d::TimeSeriesData; kwargs...) =
    sadf_test(to_vector(d); dates=_ts_dates(d), kwargs...)

gsadf_test(d::TimeSeriesData; kwargs...) =
    gsadf_test(to_vector(d); dates=_ts_dates(d), kwargs...)

adf_2break_test(d::TimeSeriesData; kwargs...) =
    adf_2break_test(to_vector(d); dates=_ts_dates(d), kwargs...)

gregory_hansen_test(d::TimeSeriesData; kwargs...) =
    gregory_hansen_test(to_matrix(d); dates=_ts_dates(d), kwargs...)

andrews_test(d::TimeSeriesData, X::AbstractMatrix; kwargs...) =
    andrews_test(to_vector(d), X; dates=_ts_dates(d), kwargs...)

andrews_test(y::TimeSeriesData, X::TimeSeriesData; kwargs...) =
    andrews_test(to_vector(y), to_matrix(X); dates=_ts_dates(y), kwargs...)

bai_perron_test(d::TimeSeriesData, X::AbstractMatrix; kwargs...) =
    bai_perron_test(to_vector(d), X; dates=_ts_dates(d), kwargs...)

bai_perron_test(y::TimeSeriesData, X::TimeSeriesData; kwargs...) =
    bai_perron_test(to_vector(y), to_matrix(X); dates=_ts_dates(y), kwargs...)

# =============================================================================
# Nowcast dispatch wrappers (TimeSeriesData → Matrix)
# =============================================================================

nowcast_dfm(d::TimeSeriesData, nM::Int, nQ::Int; kwargs...) =
    nowcast_dfm(to_matrix(d), nM, nQ; dates=_ts_dates(d), kwargs...)

nowcast_bvar(d::TimeSeriesData, nM::Int, nQ::Int; kwargs...) =
    nowcast_bvar(to_matrix(d), nM, nQ; dates=_ts_dates(d), kwargs...)

nowcast_bridge(d::TimeSeriesData, nM::Int, nQ::Int; kwargs...) =
    nowcast_bridge(to_matrix(d), nM, nQ; dates=_ts_dates(d), kwargs...)

# =============================================================================
# Bayesian DSGE dispatch wrapper (TimeSeriesData → Matrix)
# =============================================================================

estimate_dsge_bayes(spec::_CompiledSpec, d::TimeSeriesData, θ0::Vector; kwargs...) =
    estimate_dsge_bayes(spec, to_matrix(d), θ0; kwargs...)
estimate_dsge_bayes(econ::Economy, d::TimeSeriesData, θ0::Vector; kwargs...) =
    estimate_dsge_bayes(_economy_to_compiled_spec(econ), to_matrix(d), θ0; kwargs...)

# =============================================================================
# CrossSectionData dispatch wrappers for cross-sectional models
# =============================================================================

function estimate_reg(d::CrossSectionData{T}, depvar::Symbol,
                      indepvars::Vector{Symbol}; kwargs...) where {T}
    y_idx = findfirst(==(String(depvar)), d.varnames)
    y_idx === nothing && throw(ArgumentError("Variable '$(depvar)' not found. Available: $(d.varnames)"))
    y = d.data[:, y_idx]
    X_cols = [findfirst(==(String(v)), d.varnames) for v in indepvars]
    any(isnothing, X_cols) && throw(ArgumentError("Variable not found in $(d.varnames)"))
    X = hcat(ones(T, d.N_obs), d.data[:, X_cols])
    names = ["(Intercept)"; String.(indepvars)]
    estimate_reg(y, X; varnames=names, depvar=string(depvar), kwargs...)
end

function estimate_logit(d::CrossSectionData{T}, depvar::Symbol,
                        indepvars::Vector{Symbol}; kwargs...) where {T}
    y_idx = findfirst(==(String(depvar)), d.varnames)
    y_idx === nothing && throw(ArgumentError("Variable '$(depvar)' not found. Available: $(d.varnames)"))
    y = d.data[:, y_idx]
    X_cols = [findfirst(==(String(v)), d.varnames) for v in indepvars]
    any(isnothing, X_cols) && throw(ArgumentError("Variable not found in $(d.varnames)"))
    X = hcat(ones(T, d.N_obs), d.data[:, X_cols])
    names = ["(Intercept)"; String.(indepvars)]
    estimate_logit(y, X; varnames=names, depvar=string(depvar), kwargs...)
end

function estimate_probit(d::CrossSectionData{T}, depvar::Symbol,
                         indepvars::Vector{Symbol}; kwargs...) where {T}
    y_idx = findfirst(==(String(depvar)), d.varnames)
    y_idx === nothing && throw(ArgumentError("Variable '$(depvar)' not found. Available: $(d.varnames)"))
    y = d.data[:, y_idx]
    X_cols = [findfirst(==(String(v)), d.varnames) for v in indepvars]
    any(isnothing, X_cols) && throw(ArgumentError("Variable not found in $(d.varnames)"))
    X = hcat(ones(T, d.N_obs), d.data[:, X_cols])
    names = ["(Intercept)"; String.(indepvars)]
    estimate_probit(y, X; varnames=names, depvar=string(depvar), kwargs...)
end

function estimate_iv(d::CrossSectionData{T}, depvar::Symbol,
                     indepvars::Vector{Symbol}, instruments::Vector{Symbol};
                     endogenous::Vector{Symbol}, kwargs...) where {T}
    y_idx = findfirst(==(String(depvar)), d.varnames)
    y_idx === nothing && throw(ArgumentError("Variable '$(depvar)' not found. Available: $(d.varnames)"))
    y = d.data[:, y_idx]

    X_cols = [findfirst(==(String(v)), d.varnames) for v in indepvars]
    any(isnothing, X_cols) && throw(ArgumentError("Variable not found in $(d.varnames)"))
    X = hcat(ones(T, d.N_obs), d.data[:, X_cols])

    # Instruments = exogenous regressors + excluded instruments
    exog = setdiff(indepvars, endogenous)
    all_iv = vcat(exog, instruments)
    Z_cols = [findfirst(==(String(v)), d.varnames) for v in all_iv]
    any(isnothing, Z_cols) && throw(ArgumentError("Instrument variable not found in $(d.varnames)"))
    Z = hcat(ones(T, d.N_obs), d.data[:, Z_cols])

    # Map endogenous symbols to column indices in X (offset by 1 for intercept)
    endog_idx = [findfirst(==(e), indepvars) + 1 for e in endogenous]  # +1 for intercept
    names = ["(Intercept)"; String.(indepvars)]
    estimate_iv(y, X, Z; endogenous=endog_idx, varnames=names, depvar=string(depvar), kwargs...)
end

# =============================================================================
# Spectral / ACF dispatch wrappers (TimeSeriesData → Vector)
# =============================================================================

"""Extract a vector from TimeSeriesData, optionally selecting a variable."""
function _ts_extract(d::TimeSeriesData, var)
    var === nothing && return to_vector(d)
    to_vector(d, var isa Symbol ? string(var) : var)
end

acf(d::TimeSeriesData, maxlag::Int=20; var=nothing, kwargs...) =
    acf(_ts_extract(d, var); lags=maxlag, kwargs...)

pacf(d::TimeSeriesData, maxlag::Int=20; var=nothing, kwargs...) =
    pacf(_ts_extract(d, var); lags=maxlag, kwargs...)

acf_pacf(d::TimeSeriesData, maxlag::Int=20; var=nothing, kwargs...) =
    acf_pacf(_ts_extract(d, var); lags=maxlag, kwargs...)

spectral_density(d::TimeSeriesData; var=nothing, kwargs...) =
    spectral_density(_ts_extract(d, var); kwargs...)

periodogram(d::TimeSeriesData; var=nothing, kwargs...) =
    periodogram(_ts_extract(d, var); kwargs...)

# =============================================================================
# Spectral / ACF dispatch wrappers (PanelData → Dict per group)
# =============================================================================

function acf(d::PanelData, maxlag::Int=20; var=nothing, kwargs...)
    result = Dict{Any,ACFResult}()
    for (i, gname) in enumerate(d.group_names)
        gd = group_data(d, i)
        result[gname] = acf(_ts_extract(gd, var); lags=maxlag, kwargs...)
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
