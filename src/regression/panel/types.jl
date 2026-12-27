# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Panel regression types: PanelRegModel, PanelIVModel, PanelLogitModel,
PanelProbitModel, PanelTestResult, and their StatsAPI interfaces.
"""

# =============================================================================
# PanelRegModel — Linear panel (FE/RE/FD/Between/CRE)
# =============================================================================

"""
    PanelRegModel{T} <: StatsAPI.RegressionModel

Linear panel regression model estimated via Fixed Effects (FE), Random Effects (RE),
First-Difference (FD), Between, or Correlated Random Effects (CRE).

# Fields
- `beta::Vector{T}` — estimated coefficients
- `vcov_mat::Matrix{T}` — variance-covariance matrix of coefficients
- `residuals::Vector{T}` — residuals
- `fitted::Vector{T}` — fitted values
- `y::Vector{T}` — dependent variable
- `X::Matrix{T}` — regressor matrix
- `r2_within::T` — within R-squared
- `r2_between::T` — between R-squared
- `r2_overall::T` — overall R-squared
- `sigma_u::T` — between-group standard deviation
- `sigma_e::T` — within-group standard deviation
- `rho::T` — fraction of variance due to u_i: sigma_u^2 / (sigma_u^2 + sigma_e^2)
- `theta::Union{Nothing,T}` — quasi-demeaning parameter (RE only)
- `f_stat::T` — F-statistic for joint significance
- `f_pval::T` — p-value of the F-test
- `loglik::T` — log-likelihood
- `aic::T` — Akaike information criterion
- `bic::T` — Bayesian information criterion
- `varnames::Vector{String}` — coefficient names
- `method::Symbol` — :fe, :re, :fd, :between, :cre
- `twoway::Bool` — whether time fixed effects are included
- `cov_type::Symbol` — covariance estimator (:ols, :cluster, :twoway, :driscoll_kraay, :pcse)
- `n_obs::Int` — number of observations
- `n_groups::Int` — number of groups
- `n_periods_avg::T` — average number of periods per group
- `group_effects::Union{Nothing,Vector{T}}` — estimated group effects (FE only)
- `data::PanelData{T}` — original panel data
- `dynamic_diagnostics::Union{Nothing,NamedTuple}` — Arellano–Bond / Blundell–Bond dynamic-panel diagnostics (AR(1)/AR(2) serial correlation and Hansen J overidentification tests; `nothing` for static estimators)
- `ar1_rho::Union{Nothing,T,Vector{T}}` — Prais-Winsten AR(1) ρ̂ (`nothing` when
  `ar1=:none`; scalar for `ar1=:common`; per-unit `Vector{T}` for `ar1=:panel_specific`)
- `hdfe::Union{Nothing,NamedTuple}` — high-dimensional FE absorption diagnostics
  (`nothing` unless `absorb` was used): `absorb` (dimension names), `n_absorbed`,
  `n_levels`, `n_components`, `marginal`, `n_absorbed_cluster`, `converged`,
  `iterations`, `sweeps`, `change`, `tol`, `accel`
- `omitted::Vector{Bool}` — collinearity-omitted regressor flags
- `depvar::String` — dependent variable name

# References
- Baltagi, B. H. (2021). *Econometric Analysis of Panel Data*. 6th ed. Springer.
- Wooldridge, J. M. (2010). *Econometric Analysis of Cross Section and Panel Data*. 2nd ed. MIT Press.
"""
struct PanelRegModel{T<:AbstractFloat} <: StatsAPI.RegressionModel
    beta::Vector{T}
    vcov_mat::Matrix{T}
    residuals::Vector{T}
    fitted::Vector{T}
    y::Vector{T}
    X::Matrix{T}
    r2_within::T
    r2_between::T
    r2_overall::T
    sigma_u::T
    sigma_e::T
    rho::T
    theta::Union{Nothing,T}
    f_stat::T
    f_pval::T
    loglik::T
    aic::T
    bic::T
    varnames::Vector{String}
    method::Symbol
    twoway::Bool
    cov_type::Symbol
    n_obs::Int
    n_groups::Int
    n_periods_avg::T
    group_effects::Union{Nothing,Vector{T}}
    data::PanelData{T}
    # Arellano-Bond/Blundell-Bond dynamic-panel diagnostics (AR(1)/AR(2), Hansen J);
    # `nothing` for static estimators (FE/RE/FD/Between/CRE).
    dynamic_diagnostics::Union{Nothing,NamedTuple}
    # Prais-Winsten AR(1) ρ̂ (EV-25, #433): `nothing` when ar1=:none, scalar for
    # ar1=:common, per-unit Vector{T} for ar1=:panel_specific.
    ar1_rho::Union{Nothing,T,Vector{T}}
    # HDFE absorption diagnostics (T272, #371); `nothing` unless `absorb` was used.
    hdfe::Union{Nothing,NamedTuple}
    # Collinearity-omitted regressor flags (#980).
    omitted::Vector{Bool}
    # Dependent variable name (#972).
    depvar::String
end

# =============================================================================
# PanelIVModel — Panel IV
# =============================================================================

"""
    PanelIVModel{T} <: StatsAPI.RegressionModel

Panel instrumental-variables regression model (FE-IV, RE-IV, FD-IV, Hausman-Taylor).

# Fields
- `beta::Vector{T}` — estimated coefficients
- `vcov_mat::Matrix{T}` — variance-covariance matrix
- `residuals::Vector{T}` — residuals
- `fitted::Vector{T}` — fitted values
- `y::Vector{T}` — dependent variable
- `X::Matrix{T}` — regressor matrix
- `Z::Matrix{T}` — instrument matrix
- `r2_within::T` — within R-squared
- `r2_between::T` — between R-squared
- `r2_overall::T` — overall R-squared
- `sigma_u::T` — between-group standard deviation
- `sigma_e::T` — within-group standard deviation
- `rho::T` — fraction of variance due to u_i
- `first_stage_f::T` — minimum excluded-instrument partial first-stage F
- `sargan_stat::Union{Nothing,T}` — Sargan overidentification statistic
- `sargan_pval::Union{Nothing,T}` — Sargan test p-value
- `cragg_donald_f::Union{Nothing,T}` — Cragg-Donald weak-instrument F (on transformed design)
- `kleibergen_paap_f::Union{Nothing,T}` — Kleibergen-Paap rk Wald F (on transformed design)
- `stock_yogo_10pct::Union{Nothing,T}` — Stock-Yogo 10% critical value
- `varnames::Vector{String}` — coefficient names
- `endog_names::Vector{String}` — endogenous variable names
- `instrument_names::Vector{String}` — instrument names
- `method::Symbol` — :fe_iv, :re_iv, :fd_iv, :hausman_taylor
- `cov_type::Symbol` — covariance estimator
- `n_obs::Int` — number of observations
- `n_groups::Int` — number of groups
- `data::PanelData{T}` — original panel data
- `depvar::String` — dependent variable name

# References
- Baltagi, B. H. (2021). *Econometric Analysis of Panel Data*. 6th ed. Springer.
- Hausman, J. A. & Taylor, W. E. (1981). *Econometrica* 49(6), 1377-1398.
"""
struct PanelIVModel{T<:AbstractFloat} <: StatsAPI.RegressionModel
    beta::Vector{T}
    vcov_mat::Matrix{T}
    residuals::Vector{T}
    fitted::Vector{T}
    y::Vector{T}
    X::Matrix{T}
    Z::Matrix{T}
    r2_within::T
    r2_between::T
    r2_overall::T
    sigma_u::T
    sigma_e::T
    rho::T
    first_stage_f::T
    sargan_stat::Union{Nothing,T}
    sargan_pval::Union{Nothing,T}
    cragg_donald_f::Union{Nothing,T}
    kleibergen_paap_f::Union{Nothing,T}
    stock_yogo_10pct::Union{Nothing,T}
    varnames::Vector{String}
    endog_names::Vector{String}
    instrument_names::Vector{String}
    method::Symbol
    cov_type::Symbol
    n_obs::Int
    n_groups::Int
    data::PanelData{T}
    depvar::String
end

PanelIVModel{T}(beta, vcov_mat, residuals, fitted, y, X, Z,
                r2_within, r2_between, r2_overall, sigma_u, sigma_e, rho,
                first_stage_f, sargan_stat, sargan_pval,
                cragg_donald_f, kleibergen_paap_f, stock_yogo_10pct,
                varnames, endog_names, instrument_names,
                method, cov_type, n_obs, n_groups, data) where {T<:AbstractFloat} =
    PanelIVModel{T}(beta, vcov_mat, residuals, fitted, y, X, Z,
                    r2_within, r2_between, r2_overall, sigma_u, sigma_e, rho,
                    first_stage_f, sargan_stat, sargan_pval,
                    cragg_donald_f, kleibergen_paap_f, stock_yogo_10pct,
                    varnames, endog_names, instrument_names,
                    method, cov_type, n_obs, n_groups, data, "y")

# =============================================================================
# PanelLogitModel — Panel Logit
# =============================================================================

"""
    PanelLogitModel{T} <: StatsAPI.RegressionModel

Panel logistic regression model (pooled, FE conditional, RE, CRE).

# Fields
- `beta::Vector{T}` — estimated coefficients
- `vcov_mat::Matrix{T}` — variance-covariance matrix
- `y::Vector{T}` — binary dependent variable (0/1)
- `X::Matrix{T}` — regressor matrix
- `fitted::Vector{T}` — predicted probabilities
- `loglik::T` — maximized log-likelihood
- `loglik_null::T` — null model log-likelihood
- `pseudo_r2::T` — McFadden's pseudo R-squared
- `aic::T` — Akaike information criterion
- `bic::T` — Bayesian information criterion
- `sigma_u::Union{Nothing,T}` — RE standard deviation (nothing for FE/pooled)
- `rho::Union{Nothing,T}` — fraction of variance due to u_i (RE only)
- `varnames::Vector{String}` — coefficient names
- `method::Symbol` — :pooled, :fe, :re, :cre
- `cov_type::Symbol` — covariance estimator
- `converged::Bool` — whether optimization converged
- `iterations::Int` — number of iterations
- `n_obs::Int` — number of observations
- `n_groups::Int` — number of groups
- `data::PanelData{T}` — original panel data
- `depvar::String` — dependent variable name

# References
- Chamberlain, G. (1980). *Review of Economic Studies* 47(1), 225-238.
- Wooldridge, J. M. (2010). *Econometric Analysis of Cross Section and Panel Data*. 2nd ed. MIT Press.
"""
struct PanelLogitModel{T<:AbstractFloat} <: StatsAPI.RegressionModel
    beta::Vector{T}
    vcov_mat::Matrix{T}
    y::Vector{T}
    X::Matrix{T}
    fitted::Vector{T}
    loglik::T
    loglik_null::T
    pseudo_r2::T
    aic::T
    bic::T
    sigma_u::Union{Nothing,T}
    rho::Union{Nothing,T}
    varnames::Vector{String}
    method::Symbol
    cov_type::Symbol
    converged::Bool
    iterations::Int
    n_obs::Int
    n_groups::Int
    data::PanelData{T}
    depvar::String
end

PanelLogitModel{T}(beta, vcov_mat, y, X, fitted, loglik, loglik_null,
                   pseudo_r2, aic, bic, sigma_u, rho, varnames, method,
                   cov_type, converged, iterations, n_obs, n_groups, data) where {T<:AbstractFloat} =
    PanelLogitModel{T}(beta, vcov_mat, y, X, fitted, loglik, loglik_null,
                       pseudo_r2, aic, bic, sigma_u, rho, varnames, method,
                       cov_type, converged, iterations, n_obs, n_groups, data, "y")

# =============================================================================
# PanelProbitModel — Panel Probit (identical structure to PanelLogitModel)
# =============================================================================

"""
    PanelProbitModel{T<:AbstractFloat} <: StatsAPI.RegressionModel

Panel probit regression model (pooled, RE, or CRE) using the standard normal CDF link.

# Fields
- `beta::Vector{T}`: estimated probit coefficients.
- `vcov_mat::Matrix{T}`: variance-covariance matrix of `beta`.
- `y::Vector{T}`: binary dependent variable (`0`/`1`).
- `X::Matrix{T}`: regressor design matrix.
- `fitted::Vector{T}`: predicted event probabilities.
- `loglik::T`: maximized log-likelihood.
- `loglik_null::T`: intercept-only null log-likelihood.
- `pseudo_r2::T`: McFadden pseudo-``R^2``.
- `aic::T`: Akaike information criterion.
- `bic::T`: Bayesian information criterion.
- `sigma_u::Union{Nothing,T}`: random-effect standard deviation (`:re` only).
- `rho::Union{Nothing,T}`: intra-panel correlation ``\\sigma_u^2 / (\\sigma_u^2 + 1)`` (`:re` only).
- `varnames::Vector{String}`: regressor display names.
- `method::Symbol`: estimator (`:pooled`, `:re`, or `:cre`).
- `cov_type::Symbol`: covariance estimator identifier.
- `converged::Bool`: optimizer convergence flag.
- `iterations::Int`: optimizer iterations completed.
- `n_obs::Int`: total number of observations.
- `n_groups::Int`: number of panel entities.
- `data::PanelData{T}`: original panel data container.
- `depvar::String`: dependent variable display name.

# References
- Wooldridge, J. M. (2010). *Econometric Analysis of Cross Section and Panel Data*. 2nd ed. MIT Press.
"""
struct PanelProbitModel{T<:AbstractFloat} <: StatsAPI.RegressionModel
    beta::Vector{T}
    vcov_mat::Matrix{T}
    y::Vector{T}
    X::Matrix{T}
    fitted::Vector{T}
    loglik::T
    loglik_null::T
    pseudo_r2::T
    aic::T
    bic::T
    sigma_u::Union{Nothing,T}
    rho::Union{Nothing,T}
    varnames::Vector{String}
    method::Symbol
    cov_type::Symbol
    converged::Bool
    iterations::Int
    n_obs::Int
    n_groups::Int
    data::PanelData{T}
    depvar::String
end

PanelProbitModel{T}(beta, vcov_mat, y, X, fitted, loglik, loglik_null,
                    pseudo_r2, aic, bic, sigma_u, rho, varnames, method,
                    cov_type, converged, iterations, n_obs, n_groups, data) where {T<:AbstractFloat} =
    PanelProbitModel{T}(beta, vcov_mat, y, X, fitted, loglik, loglik_null,
                        pseudo_r2, aic, bic, sigma_u, rho, varnames, method,
                        cov_type, converged, iterations, n_obs, n_groups, data, "y")

# =============================================================================
# PanelTestResult — Specification tests
# =============================================================================

"""
    PanelTestResult{T} <: StatsAPI.HypothesisTest

Result from a panel specification test (Hausman, Breusch-Pagan, Pesaran CD, etc.).

# Fields
- `test_name::String` — e.g. "Hausman test"
- `statistic::T` — test statistic value
- `pvalue::T` — p-value
- `df::Union{Int,Tuple{Int,Int}}` — chi-squared df or (df1, df2) for F-tests
- `description::String` — human-readable description of the test result
"""
struct PanelTestResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest
    test_name::String
    statistic::T
    pvalue::T
    df::Union{Int,Tuple{Int,Int}}
    description::String
end

# =============================================================================
# StatsAPI Interface — PanelRegModel
# =============================================================================

StatsAPI.coef(m::PanelRegModel) = m.beta
StatsAPI.vcov(m::PanelRegModel) = m.vcov_mat
StatsAPI.residuals(m::PanelRegModel) = m.residuals
StatsAPI.predict(m::PanelRegModel) = m.fitted
StatsAPI.nobs(m::PanelRegModel) = m.n_obs
function StatsAPI.dof(m::PanelRegModel)
    k_eff = isempty(m.omitted) ? length(m.beta) : count(.!m.omitted)
    if m.method == :fe
        n_abs = if m.hdfe !== nothing
            m.hdfe.n_absorbed
        elseif m.twoway
            n_t = isempty(m.data.time_id) ? 0 : length(unique(m.data.time_id))
            m.n_groups + max(n_t - 1, 0)
        else
            m.n_groups
        end
        return k_eff + n_abs
    elseif m.method in (:re, :cre, :fd, :between)
        return k_eff + 1
    else
        return k_eff
    end
end
StatsAPI.loglikelihood(m::PanelRegModel) = m.loglik
StatsAPI.aic(m::PanelRegModel) = m.aic
StatsAPI.bic(m::PanelRegModel) = m.bic
StatsAPI.islinear(::PanelRegModel) = true
function StatsAPI.r2(m::PanelRegModel)
    m.method == :between && return m.r2_between
    m.method in (:re, :cre) && return m.r2_overall
    return m.r2_within
end

function StatsAPI.dof_residual(m::PanelRegModel)
    m.n_obs - StatsAPI.dof(m)
end

function StatsAPI.stderror(m::PanelRegModel{T}) where {T}
    sqrt.(max.(diag(m.vcov_mat), zero(T)))
end

"""Confidence intervals for PanelRegModel coefficients (t-distribution, default 90%)."""
function StatsAPI.confint(m::PanelRegModel{T}; level::Real=DEFAULT_CI_MICRO) where {T}
    lv = _validate_conf_level(level)
    se = stderror(m)
    df_r = dof_residual(m)
    crit = T(quantile(TDist(df_r), 1 - (1 - lv) / 2))
    hcat(m.beta .- crit .* se, m.beta .+ crit .* se)
end

# =============================================================================
# StatsAPI Interface — PanelIVModel
# =============================================================================

StatsAPI.coef(m::PanelIVModel) = m.beta
StatsAPI.vcov(m::PanelIVModel) = m.vcov_mat
StatsAPI.residuals(m::PanelIVModel) = m.residuals
StatsAPI.predict(m::PanelIVModel) = m.fitted
StatsAPI.nobs(m::PanelIVModel) = m.n_obs
StatsAPI.dof(m::PanelIVModel) = length(m.beta) + (m.method == :fe_iv ? m.n_groups : 1)
StatsAPI.islinear(::PanelIVModel) = true
function StatsAPI.r2(m::PanelIVModel)
    m.method in (:re, :re_iv, :hausman_taylor, :between) && return m.r2_overall
    return m.r2_within
end

function StatsAPI.dof_residual(m::PanelIVModel)
    m.n_obs - StatsAPI.dof(m)
end

function StatsAPI.stderror(m::PanelIVModel{T}) where {T}
    sqrt.(max.(diag(m.vcov_mat), zero(T)))
end

"""Confidence intervals for PanelIVModel coefficients (t-distribution, default 90%)."""
function StatsAPI.confint(m::PanelIVModel{T}; level::Real=DEFAULT_CI_MICRO) where {T}
    lv = _validate_conf_level(level)
    se = stderror(m)
    df_r = dof_residual(m)
    crit = T(quantile(TDist(df_r), 1 - (1 - lv) / 2))
    hcat(m.beta .- crit .* se, m.beta .+ crit .* se)
end

# =============================================================================
# StatsAPI Interface — PanelLogitModel
# =============================================================================

StatsAPI.coef(m::PanelLogitModel) = m.beta
StatsAPI.vcov(m::PanelLogitModel) = m.vcov_mat
StatsAPI.predict(m::PanelLogitModel) = m.fitted
StatsAPI.nobs(m::PanelLogitModel) = m.n_obs
function StatsAPI.dof(m::PanelLogitModel)
    if m.method in (:re, :cre)
        return length(m.beta) + 1
    elseif m.method == :fe
        k_act = count(j -> m.beta[j] != 0 || m.vcov_mat[j, j] > 0, eachindex(m.beta))
        return k_act > 0 ? k_act : length(m.beta)
    else
        return length(m.beta)
    end
end
StatsAPI.dof_residual(m::PanelLogitModel) = m.n_obs - StatsAPI.dof(m)
StatsAPI.loglikelihood(m::PanelLogitModel) = m.loglik
StatsAPI.aic(m::PanelLogitModel) = m.aic
StatsAPI.bic(m::PanelLogitModel) = m.bic
StatsAPI.islinear(::PanelLogitModel) = false

function StatsAPI.stderror(m::PanelLogitModel{T}) where {T}
    sqrt.(max.(diag(m.vcov_mat), zero(T)))
end

"""Confidence intervals for PanelLogitModel coefficients (normal distribution, default 90%)."""
function StatsAPI.confint(m::PanelLogitModel{T}; level::Real=DEFAULT_CI_MICRO) where {T}
    lv = _validate_conf_level(level)
    se = stderror(m)
    crit = T(_conf_z(lv))
    hcat(m.beta .- crit .* se, m.beta .+ crit .* se)
end

# =============================================================================
# StatsAPI Interface — PanelProbitModel
# =============================================================================

StatsAPI.coef(m::PanelProbitModel) = m.beta
StatsAPI.vcov(m::PanelProbitModel) = m.vcov_mat
StatsAPI.predict(m::PanelProbitModel) = m.fitted
StatsAPI.nobs(m::PanelProbitModel) = m.n_obs
StatsAPI.dof(m::PanelProbitModel) = m.method in (:re, :cre) ? length(m.beta) + 1 : length(m.beta)
StatsAPI.dof_residual(m::PanelProbitModel) = m.n_obs - StatsAPI.dof(m)
StatsAPI.loglikelihood(m::PanelProbitModel) = m.loglik
StatsAPI.aic(m::PanelProbitModel) = m.aic
StatsAPI.bic(m::PanelProbitModel) = m.bic
StatsAPI.islinear(::PanelProbitModel) = false

function StatsAPI.stderror(m::PanelProbitModel{T}) where {T}
    sqrt.(max.(diag(m.vcov_mat), zero(T)))
end

"""Confidence intervals for PanelProbitModel coefficients (normal distribution, default 90%)."""
function StatsAPI.confint(m::PanelProbitModel{T}; level::Real=DEFAULT_CI_MICRO) where {T}
    lv = _validate_conf_level(level)
    se = stderror(m)
    crit = T(_conf_z(lv))
    hcat(m.beta .- crit .* se, m.beta .+ crit .* se)
end

# =============================================================================
# Shared Panel Display Helpers (RPT-02 / #972)
# =============================================================================

"""Format time span of a `PanelData` container (`t_min – t_max`), guarded for empty data."""
function _panel_sample_span(pd::PanelData)
    isempty(pd.time_id) && return "—"
    t_min, t_max = extrema(pd.time_id)
    return "$(t_min) – $(t_max)"
end

"""Compute min / avg / max observations per group from `pd.group_id` (guarded if empty)."""
function _panel_obs_per_group(pd::PanelData, n_obs::Int, n_groups::Int)
    if isempty(pd.group_id)
        n_groups > 0 || return "—"
        avg_str = _fmt(float(n_obs) / float(n_groups); digits=1)
        return "— / $(avg_str) / —"
    end
    counts = Dict{Int,Int}()
    for g in pd.group_id
        counts[g] = get(counts, g, 0) + 1
    end
    vals = values(counts)
    g_min, g_max = extrema(vals)
    g_avg = mean(vals)
    return "$(g_min) / $(_fmt(g_avg; digits=1)) / $(g_max)"
end

"""Compute joint Wald F-statistic `(df1, df2, f_stat, f_pval)` for `PanelIVModel`."""
function _panel_iv_f_stat(m::PanelIVModel{T}) where {T}
    k = length(m.beta)
    df2 = m.cov_type == :ols ? max(dof_residual(m), 1) : max(m.n_groups - 1, 1)
    k == 0 && return (0, df2, zero(T), one(T))
    f_stat = try
        T(dot(m.beta, robust_inv(m.vcov_mat) * m.beta) / k)
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        T(NaN)
    end
    if isfinite(f_stat)
        f_stat = max(f_stat, zero(T))
        f_pval = T(ccdf(FDist(k, df2), f_stat))
        return (k, df2, f_stat, f_pval)
    end
    return (k, df2, T(NaN), T(NaN))
end

"""Compute joint LR or Wald χ² test `(label, stat, pval)` for panel Logit/Probit."""
function _panel_binary_joint_test(m::Union{PanelLogitModel{T},PanelProbitModel{T}}) where {T}
    slope_idx = findall(v -> _display_intercept(v) != _INTERCEPT_LABEL, m.varnames)
    df_chi = length(slope_idx)
    if df_chi == 0
        return ("Wald χ²(0)", zero(T), one(T))
    elseif m.cov_type in (:ols, :mle) && isfinite(m.loglik) && isfinite(m.loglik_null)
        chi2 = max(T(2) * (m.loglik - m.loglik_null), zero(T))
        pval = T(ccdf(Chisq(df_chi), chi2))
        return ("LR χ²($df_chi)", chi2, pval)
    else
        b_s = m.beta[slope_idx]
        V_s = m.vcov_mat[slope_idx, slope_idx]
        chi2 = try
            T(dot(b_s, robust_inv(V_s) * b_s))
        catch _err
            _is_numerical_fallback_error(_err) || rethrow(_err)
            T(NaN)
        end
        if isfinite(chi2)
            chi2 = max(chi2, zero(T))
            pval = T(ccdf(Chisq(df_chi), chi2))
            return ("Wald χ²($df_chi)", chi2, pval)
        end
        return ("Wald χ²($df_chi)", T(NaN), T(NaN))
    end
end

"""Shared `Base.show` renderer for `PanelLogitModel` and `PanelProbitModel`."""
function _show_panel_binary(io::IO, m::Union{PanelLogitModel{T},PanelProbitModel{T}},
                            family::String; conf_level::Real=DEFAULT_CI_MICRO) where {T}
    lv = _validate_conf_level(conf_level)
    method_str = m.method == :pooled ? "Pooled" :
                 m.method == :fe ? "Fixed Effects" :
                 m.method == :re ? "Random Effects" : "Correlated RE"

    left = Pair{String,Any}[
        "Dependent variable" => m.depvar,
        "Estimator"          => "$family ($method_str)",
        "Sample"             => _panel_sample_span(m.data),
        "Balanced"           => _yesno(m.data.balanced),
        "Cov. type"          => _label(m.cov_type),
        "Converged"          => _yesno(m.converged),
        "Iterations"         => m.iterations,
    ]
    isfinite(m.loglik) && push!(left, "Log-likelihood" => _fmt(m.loglik; digits=2))
    isfinite(m.loglik_null) && push!(left, "Null log-likelihood" => _fmt(m.loglik_null; digits=2))
    if m.sigma_u !== nothing
        push!(left, "sigma_u / rho" => "$(_fmt(m.sigma_u)) / $(_fmt(m.rho))")
    end

    chi_label, chi_val, chi_p = _panel_binary_joint_test(m)
    right = Pair{String,Any}[
        "Number of obs"             => m.n_obs,
        "Number of groups"          => m.n_groups,
        "Obs per group (min/avg/max)" => _panel_obs_per_group(m.data, m.n_obs, m.n_groups),
        chi_label                   => _fmt(chi_val; digits=2),
        "Prob > χ²"                 => _format_pvalue(chi_p),
        "Pseudo R²"                 => _fmt(m.pseudo_r2),
        "AIC / BIC"                 => "$(_fmt(m.aic; digits=2)) / $(_fmt(m.bic; digits=2))",
    ]

    banner = m.converged ? nothing :
        "Warning: Convergence not achieved after $(m.iterations) iterations."
    _estimation_header(io, "Panel $family — $method_str", left, right; banner_warning=banner)

    _coef_table(io, "Coefficients", _display_intercept.(m.varnames), m.beta, stderror(m);
        dist = :z, level = lv)
    _degenerate_fit_banner(io, m.beta)
    _sig_legend(io)
end

# =============================================================================
# Base.show — PanelRegModel
# =============================================================================

function Base.show(io::IO, m::PanelRegModel{T}; conf_level::Real=DEFAULT_CI_MICRO) where {T}
    lv = _validate_conf_level(conf_level)
    method_str = m.method == :fe ? "Fixed Effects" :
                 m.method == :re ? "Random Effects" :
                 m.method == :fd ? "First-Difference" :
                 m.method == :between ? "Between" :
                 m.method == :ab ? "Arellano-Bond" :
                 m.method == :bb ? "Blundell-Bond" : "Correlated RE"
    twoway_str = m.twoway ? " (Two-way)" :
                 m.hdfe !== nothing ? " (HDFE)" : ""

    left = Pair{String,Any}[
        "Dependent variable" => m.depvar,
        "Estimator"          => method_str * twoway_str,
        "Sample"             => _panel_sample_span(m.data),
        "Balanced"           => _yesno(m.data.balanced),
        "Cov. type"          => _label(m.cov_type),
    ]
    if m.theta !== nothing
        push!(left, "RE theta" => _fmt(m.theta))
    end
    if m.ar1_rho !== nothing
        rho_str = m.ar1_rho isa AbstractVector ?
            "panel-specific (mean " * _fmt(mean(m.ar1_rho)) * ")" : _fmt(m.ar1_rho)
        push!(left, "AR(1) rho (PW)" => rho_str)
    end
    if m.hdfe !== nothing
        h = m.hdfe
        lvl_str = join(("$(d)=$(g)" for (d, g) in zip(h.absorb, h.n_levels)), ", ")
        # "Mobility groups" is the count that makes the FE parameter total correct on
        # an unbalanced panel; showing it for twoway=true too is the point.
        push!(left, "Absorbed FEs" => lvl_str)
        push!(left, "FE parameters" => h.n_absorbed)
        push!(left, "Mobility groups" => (length(h.absorb) >= 2 ? string(h.n_components) : "n/a"))
        push!(left, "MAP converged" => "$(_yesno(h.converged)) ($(h.iterations) iters)")
    end
    if m.dynamic_diagnostics === nothing && isfinite(m.loglik)
        push!(left, "Log-likelihood" => _fmt(m.loglik; digits=2))
    end
    if m.dynamic_diagnostics !== nothing
        d = m.dynamic_diagnostics
        push!(left, "Instruments" => d.n_instruments)
        push!(left, "AR(1) z (p)" => "$(_fmt(d.ar1; digits=3)) ($(_format_pvalue(d.ar1_p)))")
        push!(left, "AR(2) z (p)" => "$(_fmt(d.ar2; digits=3)) ($(_format_pvalue(d.ar2_p)))")
    end

    k_active = isempty(m.omitted) ? length(m.beta) : count(.!m.omitted)
    df1 = (m.method == :bb && !isempty(m.varnames) && m.varnames[end] == _INTERCEPT_LABEL) ? max(k_active - 1, 1) : k_active
    df2 = if m.method == :between
        max(dof_residual(m), 1)
    elseif m.cov_type == :ols
        max(dof_residual(m), 1)
    else
        max(m.n_groups - 1, 1)
    end
    right = Pair{String,Any}[
        "Number of obs"             => m.n_obs,
        "Number of groups"          => m.n_groups,
        "Obs per group (min/avg/max)" => _panel_obs_per_group(m.data, m.n_obs, m.n_groups),
        "F($df1, $df2)"             => _fmt(m.f_stat; digits=2),
        "Prob > F"                  => _format_pvalue(m.f_pval),
    ]
    if m.dynamic_diagnostics === nothing
        push!(right, "Within / Between / Overall R²" =>
            "$(_fmt(m.r2_within)) / $(_fmt(m.r2_between)) / $(_fmt(m.r2_overall))")
        push!(right, "Root MSE" => _fmt(m.sigma_e))
        push!(right, "sigma_u / rho" => "$(_fmt(m.sigma_u)) / $(_fmt(m.rho))")
    else
        d = m.dynamic_diagnostics
        push!(right, "Hansen J (df=$(d.hansen_df))" => _fmt(d.hansen; digits=2))
        push!(right, "Prob > J" => _format_pvalue(d.hansen_p))
    end

    banner = (m.hdfe !== nothing && !m.hdfe.converged) ?
        "Warning: HDFE alternating projections did not converge after $(m.hdfe.iterations) iterations." :
        nothing
    _estimation_header(io, "Panel Regression — $method_str$twoway_str", left, right;
                       banner_warning=banner)

    _coef_table(io, "Coefficients", _display_intercept.(m.varnames), m.beta, stderror(m);
        dist = :t, dof_r = dof_residual(m), level = lv,
        omitted_rows = isempty(m.omitted) ? nothing : findall(m.omitted))
    _sig_legend(io)
end

# =============================================================================
# Base.show — PanelIVModel
# =============================================================================

function Base.show(io::IO, m::PanelIVModel{T}; conf_level::Real=DEFAULT_CI_MICRO) where {T}
    lv = _validate_conf_level(conf_level)
    method_str = m.method == :fe_iv ? "FE-IV" :
                 m.method == :re_iv ? "RE-IV" :
                 m.method == :fd_iv ? "FD-IV" : "Hausman-Taylor"

    left = Pair{String,Any}[
        "Dependent variable" => m.depvar,
        "Estimator"          => method_str,
        "Sample"             => _panel_sample_span(m.data),
        "Balanced"           => _yesno(m.data.balanced),
        "Cov. type"          => _label(m.cov_type),
        "Endogenous"         => join(m.endog_names, ", "),
        "Instruments"        => join(m.instrument_names, ", "),
        "1st-stage F"        => _fmt(m.first_stage_f; digits=2),
    ]
    if m.sargan_stat !== nothing
        # Robust cov_type ⇒ the overid statistic is the clustered Hansen J, not Sargan.
        overid_label = m.cov_type == :ols ? "Sargan" : "Hansen J"
        push!(left, "$overid_label stat." => _fmt(m.sargan_stat; digits=2))
        push!(left, "$overid_label p-val" => _format_pvalue(m.sargan_pval))
    end
    m.cragg_donald_f !== nothing && push!(left, "Cragg-Donald F" => _fmt(m.cragg_donald_f; digits=2))
    m.kleibergen_paap_f !== nothing && push!(left, "Kleibergen-Paap F" => _fmt(m.kleibergen_paap_f; digits=2))
    m.stock_yogo_10pct !== nothing && push!(left, "Stock-Yogo 10%" => _fmt(m.stock_yogo_10pct; digits=2))

    df1, df2, f_stat, f_pval = _panel_iv_f_stat(m)
    right = Pair{String,Any}[
        "Number of obs"             => m.n_obs,
        "Number of groups"          => m.n_groups,
        "Obs per group (min/avg/max)" => _panel_obs_per_group(m.data, m.n_obs, m.n_groups),
        "F($df1, $df2)"             => _fmt(f_stat; digits=2),
        "Prob > F"                  => _format_pvalue(f_pval),
        "Within / Between / Overall R²" =>
            "$(_fmt(m.r2_within)) / $(_fmt(m.r2_between)) / $(_fmt(m.r2_overall))",
        "Root MSE"                  => _fmt(m.sigma_e),
        "sigma_u / rho"             => "$(_fmt(m.sigma_u)) / $(_fmt(m.rho))",
    ]

    _estimation_header(io, "Panel IV Regression — $method_str", left, right)

    _coef_table(io, "Coefficients", _display_intercept.(m.varnames), m.beta, stderror(m);
        dist = :t, dof_r = dof_residual(m), level = lv)
    _sig_legend(io)
end

# =============================================================================
# Base.show — PanelLogitModel & PanelProbitModel
# =============================================================================

Base.show(io::IO, m::PanelLogitModel{T}; conf_level::Real=DEFAULT_CI_MICRO) where {T} =
    _show_panel_binary(io, m, "Logit"; conf_level=conf_level)

Base.show(io::IO, m::PanelProbitModel{T}; conf_level::Real=DEFAULT_CI_MICRO) where {T} =
    _show_panel_binary(io, m, "Probit"; conf_level=conf_level)

# =============================================================================
# Base.show — PanelTestResult
# =============================================================================

function _panel_test_hypotheses(t::PanelTestResult)
    nm = lowercase(t.test_name)
    df_str = t.df isa Tuple ? "($(t.df[1]), $(t.df[2]))" : string(t.df)
    if occursin("hausman", nm)
        return (
            "Random effects is consistent (both FE and RE consistent)",
            "Random effects is inconsistent (use fixed effects)",
            "χ² statistic",
            "χ²($(df_str))",
        )
    elseif occursin("breusch-pagan", nm)
        return (
            "Zero random-effects variance (σ²_u = 0; pooled OLS adequate)",
            "Random effects variance nonzero (σ²_u > 0)",
            "χ² statistic",
            "χ²($(df_str))",
        )
    elseif occursin("fixed effects", nm)
        return (
            "All entity fixed effects are zero (α_i = 0)",
            "At least one entity fixed effect is nonzero",
            "F statistic",
            "F$(df_str)",
        )
    elseif occursin("pesaran", nm)
        return (
            "No cross-sectional dependence in residuals",
            "Cross-sectional dependence present",
            "CD statistic",
            "N(0,1)",
        )
    elseif occursin("wooldridge", nm)
        return (
            "No first-order serial correlation in idiosyncratic errors",
            "AR(1) serial correlation present",
            "F statistic",
            "F$(df_str)",
        )
    elseif occursin("wald", nm)
        return (
            "Homoskedasticity across groups (σ²_i = σ²)",
            "Groupwise heteroskedasticity present",
            "χ² statistic",
            "χ²($(df_str))",
        )
    else
        return (
            "Null hypothesis holds",
            "Null hypothesis violated",
            (t.df isa Tuple ? "F statistic" : "Test statistic"),
            (t.df isa Tuple ? "F$(df_str)" : "χ²($(df_str))"),
        )
    end
end

function Base.show(io::IO, t::PanelTestResult{T}) where {T}
    df_str = t.df isa Tuple ? "($(t.df[1]), $(t.df[2]))" : string(t.df)
    h0, h1, stat_lbl, dist_lbl = _panel_test_hypotheses(t)
    nonpsd = occursin("non-PSD", t.description)
    extra = Pair{String,Any}["Degrees of freedom" => df_str]
    nonpsd && push!(extra, "Covariance check" => "non-PSD (V_FE − V_RE); generalized inverse used")
    note = nonpsd ?
        "Note: V_FE − V_RE is non-PSD (generalized-inverse statistic); *** p<0.01, ** p<0.05, * p<0.10" :
        "*** p<0.01, ** p<0.05, * p<0.10"
    _hypothesis_test_table(io, t.test_name;
        h0 = h0,
        h1 = h1,
        statistic = t.statistic,
        stat_label = stat_lbl,
        dist_label = dist_lbl,
        pvalue = t.pvalue,
        extra_rows = extra,
        reject_direction = (occursin("pesaran", lowercase(t.test_name)) ? :abs : :greater),
        note = note,
    )
end
