# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
LP-IV: Instrumental Variables (Stock & Watson 2018).
"""


"""
    first_stage_regression(endog::AbstractVector{T}, instruments::AbstractMatrix{T},
                           controls::AbstractMatrix{T}; h::Int=0) -> NamedTuple

First-stage regression for 2SLS with HAC-robust F-statistic for instrument relevance.

The first-stage residuals carry no h-horizon overlap (that lives in the second-stage
LP residuals), so the F-statistic uses the data-driven Newey-West bandwidth without
an h+1 floor.
"""
function first_stage_regression(endog::AbstractVector{T}, instruments::AbstractMatrix{T},
                                 controls::AbstractMatrix{T}; h::Int=0) where {T<:AbstractFloat}
    n = length(endog)
    n_inst = size(instruments, 2)

    X = hcat(ones(T, n), instruments, controls)
    k = size(X, 2)

    XtX_inv = robust_inv(X' * X)
    beta = XtX_inv * (X' * endog)
    fitted = X * beta
    resid = endog - fitted

    # HAC-robust F-statistic: use Newey-West sandwich variance. The FIRST-STAGE
    # regression (endogenous regressor on instruments + controls) has no h-horizon
    # MA structure — that overlap lives in the second-stage LP residuals, not here —
    # so use the data-driven bandwidth without the h+1 floor.
    auto_bw = optimal_bandwidth_andrews(resid)
    V_nw = newey_west(X, resid; bandwidth=auto_bw, XtX_inv=XtX_inv)

    # Extract instrument block of the HAC variance
    inst_idx = 2:(n_inst + 1)
    V_nw_inst = V_nw[inst_idx, inst_idx]
    inst_coef = beta[inst_idx]
    F_stat = inst_coef' * robust_inv(V_nw_inst) * inst_coef / n_inst

    (fitted=fitted, residuals=resid, F_stat=T(F_stat), coefficients=beta,
     vcov=V_nw, sigma2=sum(resid.^2) / (n - k), n_instruments=n_inst)
end

"""
    tsls_regression(Y::AbstractMatrix{T}, endog::AbstractVector{T},
                    endog_fitted::AbstractVector{T}, controls::AbstractMatrix{T};
                    cov_estimator::AbstractCovarianceEstimator=NeweyWestEstimator()) -> NamedTuple

Second-stage regression using fitted values from first stage.
"""
function tsls_regression(Y::AbstractMatrix{T}, endog::AbstractVector{T},
                         endog_fitted::AbstractVector{T}, controls::AbstractMatrix{T};
                         cov_estimator::AbstractCovarianceEstimator=NeweyWestEstimator(),
                         h::Int=0) where {T<:AbstractFloat}
    n, n_resp = size(Y)

    X_2s = hcat(ones(T, n), endog_fitted, controls)
    k = size(X_2s, 2)

    XtX_inv = robust_inv(X_2s' * X_2s)
    beta = XtX_inv * (X_2s' * Y)

    # Residuals using actual endog for correct SE
    X_actual = hcat(ones(T, n), endog, controls)
    residuals = Y - X_actual * beta

    V = _lp_robust_vcov(X_2s, residuals, cov_estimator, h)

    (coefficients=beta, residuals=residuals, vcov=V, n_obs=n, n_regressors=k)
end

"""
    estimate_lp_iv(Y::AbstractMatrix{T}, shock_var::Int, instruments::AbstractMatrix{T},
                   horizon::Int; lags::Int=4, response_vars::Vector{Int}=collect(1:size(Y,2)),
                   cov_type::Symbol=:newey_west, bandwidth::Int=0,
                   varnames::Vector{String}=["y1", ..., "yn"]) -> LPIVModel{T}

Estimate Local Projections with Instrumental Variables (Stock & Watson 2018) via horizon-by-horizon 2SLS.

# Arguments
- `Y::AbstractMatrix{T}`: `T_obs × n` multivariate time-series matrix.
- `shock_var::Int`: Column index of the endogenous shock variable in `Y`.
- `instruments::AbstractMatrix{T}`: `T_obs × n_inst` external instrument matrix aligned with `Y`.
- `horizon::Int`: Maximum impulse response horizon (`h = 0, ..., horizon`).

# Keyword Arguments
- `lags::Int=4`: Number of control lags included in both first and second stages.
- `response_vars::Vector{Int}=collect(1:size(Y, 2))`: Column indices of response variables.
- `cov_type::Symbol=:newey_west`: Robust covariance estimator (`:newey_west`, `:white`, or `:driscoll_kraay`).
- `bandwidth::Int=0`: HAC lag truncation bandwidth (`0` selects horizon-aware automatic bandwidth).
- `varnames::Vector{String}=["y1", ..., "yn"]`: Variable names for columns of `Y`.

# Returns
- `LPIVModel{T}`: Estimated LP-IV model containing 2SLS coefficients, robust covariances, and first-stage F-statistics.
"""
function estimate_lp_iv(Y::AbstractMatrix{T}, shock_var::Int, instruments::AbstractMatrix{T},
                        horizon::Int; lags::Int=4,
                        response_vars::Vector{Int}=collect(1:size(Y, 2)),
                        cov_type::Symbol=:newey_west, bandwidth::Int=0,
                        varnames::Vector{String}=["y$i" for i in 1:size(Y, 2)]) where {T<:AbstractFloat}
    T_obs, n = size(Y)
    n_inst = size(instruments, 2)

    size(instruments, 1) == T_obs || throw(DimensionMismatch(
        "estimate_lp_iv: instruments row count ($(size(instruments, 1))) must equal Y row count (T_obs=$T_obs) — align instruments with Y."))
    n_inst >= 1 || throw(IdentificationError(
        "estimate_lp_iv: order condition fails with n_instruments=$n_inst < 1 — supply at least 1 instrument column.";
        rank=n_inst, required_rank=1))
    1 <= shock_var <= n || throw(ArgumentError(
        "estimate_lp_iv: shock_var=$shock_var is out of bounds for $n variables — choose an index in 1:$n."))

    cov_estimator = create_cov_estimator(cov_type, T; bandwidth=bandwidth)
    n_response = length(response_vars)

    B = Vector{Matrix{T}}(undef, horizon + 1)
    residuals_store = Vector{Matrix{T}}(undef, horizon + 1)
    vcov = Vector{Matrix{T}}(undef, horizon + 1)
    first_stage_F = Vector{T}(undef, horizon + 1)
    first_stage_coef = Vector{Vector{T}}(undef, horizon + 1)
    T_eff = Vector{Int}(undef, horizon + 1)

    for h in 0:horizon
        t_start, t_end = compute_horizon_bounds(T_obs, h, lags)
        T_h = t_end - t_start + 1
        T_eff[h + 1] = T_h

        Y_h = build_response_matrix(Y, h, t_start, t_end, response_vars)

        # Endogenous and instruments at t
        endog = [Y[t, shock_var] for t in t_start:t_end]
        Z = instruments[t_start:t_end, :]

        # Controls: lagged Y
        n_ctrl = n * lags
        controls = Matrix{T}(undef, T_h, n_ctrl)
        col = 1
        @inbounds for (i, t) in enumerate(t_start:t_end)
            col_local = 1
            for lag in 1:lags, var in 1:n
                controls[i, col_local] = Y[t - lag, var]
                col_local += 1
            end
        end

        # First and second stage
        fs = first_stage_regression(endog, Z, controls; h=h)
        first_stage_F[h + 1] = fs.F_stat
        first_stage_coef[h + 1] = fs.coefficients[2:(n_inst + 1)]

        ss = tsls_regression(Y_h, endog, fs.fitted, controls; cov_estimator=cov_estimator, h=h)
        B[h + 1] = ss.coefficients
        residuals_store[h + 1] = ss.residuals
        vcov[h + 1] = ss.vcov
    end

    weak_idx = findall(f -> isfinite(f) && f < T(10), first_stage_F)
    if !isempty(weak_idx)
        weak_hs = weak_idx .- 1
        h_range = length(weak_hs) == 1 ? "h = $(weak_hs[1])" :
                  (weak_hs == collect(first(weak_hs):last(weak_hs)) ?
                   "h = $(first(weak_hs)):$(last(weak_hs))" :
                   "h in $(weak_hs)")
        min_f = minimum(first_stage_F[weak_idx])
        @warn "estimate_lp_iv: weak instruments detected ($h_range; min first-stage F = $(round(min_f, digits=2)) < 10; Stock & Yogo 2005 / Montiel Olea & Pflueger 2013). Consider `montiel_olea_pflueger_f` and `lp_iv_ar_band`."
    end

    LPIVModel{T}(Matrix{T}(Y), shock_var, response_vars, Matrix{T}(instruments),
                 horizon, lags, B, residuals_store, vcov, first_stage_F,
                 first_stage_coef, T_eff, cov_estimator, varnames)
end

estimate_lp_iv(Y::AbstractMatrix, shock_var::Int, instruments::AbstractMatrix,
               horizon::Int; kwargs...) =
    estimate_lp_iv(Float64.(Y), shock_var, Float64.(instruments), horizon; kwargs...)

"""
    test_weak_instruments(model::LPIVModel{T}; threshold::Real=10.0) -> NamedTuple
    test_weak_instruments(F_stats::Vector{T}; threshold::Real=10.0) -> NamedTuple

Diagnose instrument relevance across LP-IV horizons using the Stock–Yogo first-stage F-statistic threshold.

# Arguments
- `model::LPIVModel{T}`: Estimated LP-IV model (or a vector of horizon first-stage `F_stats`).

# Keyword Arguments
- `threshold::Real=10.0`: Minimum acceptable first-stage F-statistic.

# Returns
- `NamedTuple`: `(F_stats, weak_horizons, min_F, passes_threshold, threshold)` summarizing weak-instrument horizons.
"""
function test_weak_instruments(model::LPIVModel{T}; threshold::Real=10.0) where {T<:AbstractFloat}
    th = T(threshold)
    F_stats = model.first_stage_F
    weak_horizons = findall(F_stats .< th)
    (F_stats=F_stats, weak_horizons=weak_horizons, min_F=minimum(F_stats),
     passes_threshold=isempty(weak_horizons), threshold=th)
end

function test_weak_instruments(F_stats::Vector{T}; threshold::Real=10.0) where {T<:AbstractFloat}
    th = T(threshold)
    (F_stats=F_stats, weak_horizons=findall(F_stats .< th),
     min_F=minimum(F_stats), passes_threshold=all(F_stats .>= th), threshold=th)
end

"""
    irf(model::LPIVModel{T}; conf_level::Real=DEFAULT_CI_MACRO) -> LPImpulseResponse{T}
    irf(model::LPIVModel{T}, horizon::Int; conf_level::Real=DEFAULT_CI_MACRO) -> LPImpulseResponse{T}

Extract IRF from LP-IV model (default 68% CIs).
"""
function irf(model::LPIVModel{T}; conf_level::Real=DEFAULT_CI_MACRO) where {T<:AbstractFloat}
    lv = _validate_conf_level(conf_level)
    irf_data = extract_shock_irf(model.B, model.vcov, model.response_vars, 2;
                                  conf_level=lv)

    response_names = model.varnames[model.response_vars]
    shock_name = "$(model.varnames[model.shock_var]) (IV)"
    cov_type_sym = model.cov_estimator isa NeweyWestEstimator ? :newey_west : :white

    LPImpulseResponse{T}(irf_data.values, irf_data.ci_lower, irf_data.ci_upper,
                         irf_data.se, model.horizon, response_names, shock_name,
                         cov_type_sym, T(lv))
end

function irf(model::LPIVModel{T}, horizon::Int; conf_level::Real=DEFAULT_CI_MACRO) where {T<:AbstractFloat}
    _slice_lp_irf(irf(model; conf_level=conf_level), horizon)
end

"""
    test_sargan(model::LPIVModel{T}, h::Int) -> NamedTuple

Compute the Sargan–Hansen J-test for overidentifying instrument restrictions at horizon `h`
after partialling out the included LP control regressors.

# Arguments
- `model::LPIVModel{T}`: Estimated LP-IV model with more than one excluded instrument.
- `h::Int`: Target forecast horizon (`0 <= h <= model.horizon`).

# Returns
- `NamedTuple`: `(J_stat, p_value, df, valid)` containing the overidentification test statistic, p-value, degrees of freedom, and validity flag.
"""
function test_sargan(model::LPIVModel{T}, h::Int) where {T<:AbstractFloat}
    n_inst = n_instruments(model)
    n_inst <= 1 && return (J_stat=T(NaN), p_value=T(NaN), df=0, valid=false)

    U_h = model.residuals[h + 1]
    n_resp = size(U_h, 2)
    T_h = model.T_eff[h + 1]

    t_start, t_end = compute_horizon_bounds(size(model.Y, 1), h, model.lags)
    Z = model.instruments[t_start:t_end, :]

    # Frisch-Waugh: partial the included exogenous regressors W = [intercept, lagged Y]
    # out of the instruments before forming the Sargan J. The 2SLS residuals are already
    # orthogonal to W, so leaving Z un-residualized lets the part of Z spanned by W inflate
    # the statistic. Z̃ = M_W Z uses the SAME controls the second stage conditions on.
    nvar = size(model.Y, 2)
    W = ones(T, size(Z, 1), 1 + nvar * model.lags)
    build_control_columns!(W, model.Y, t_start, t_end, model.lags, 2)
    Ztil = Z .- W * (robust_inv(W' * W) * (W' * Z))

    sigma2 = [sum(abs2, @view U_h[:, eq]) / T_h for eq in 1:n_resp]

    # Drop equations whose residual carries no variance. At h = 0 the shock
    # variable's own response is a regression of a series on ITSELF, so it fits
    # exactly and σ̂² is numerically zero (3.5e-31 in a T=300 sample). Since
    # J = (Z̃'u)'(Z̃'Z̃)⁻¹(Z̃'u)/σ̂², that equation contributes an astronomical term
    # to the average and the over-identification test rejects valid instruments —
    # measured at 55 of 60 seeds before this guard, against a nominal 0.6, while
    # horizons ≥ 1 were correctly sized. The threshold is relative to the largest
    # residual variance at this horizon, so it is scale-free.
    scale = maximum(sigma2)
    keep = findall(s -> s > sqrt(eps(T)) * scale, sigma2)
    isempty(keep) && return (J_stat=T(NaN), p_value=T(NaN), df=0, valid=false)

    ZtZ_inv = robust_inv(Ztil' * Ztil)
    J_stats = [begin
        Zu = Ztil' * @view U_h[:, eq]
        # Sargan J = (Z̃'u)'(Z̃'Z̃)⁻¹(Z̃'u)/σ̂², σ̂² = u'u/T_h. σ̂² already carries the sample
        # size in its denominator; do NOT multiply by T_h again (audit R-02 / #112).
        (Zu' * ZtZ_inv * Zu) / sigma2[eq]
    end for eq in keep]

    J_avg = mean(J_stats)
    df = n_inst - 1
    (J_stat=J_avg, p_value=1 - cdf(Chisq(df), J_avg), df=df, valid=true)
end
