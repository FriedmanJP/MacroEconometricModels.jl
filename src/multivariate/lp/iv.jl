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
    n > k || throw(SpecificationError(
        "first_stage_regression: insufficient observations (n=$n) for k=$k first-stage regressors — need n > k.";
        context="first_stage_regression"))

    XtX_inv = _equilibrated_gram_inv(X' * X)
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

    XtX_inv = _equilibrated_gram_inv(X_2s' * X_2s)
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
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Returns
- `LPIVModel{T}`: Estimated LP-IV model containing 2SLS coefficients, robust covariances, and first-stage F-statistics.
"""
function estimate_lp_iv(Y::AbstractMatrix{T}, shock_var::Int, instruments::AbstractMatrix{T},
                        horizon::Int; lags::Int=4,
                        response_vars::AbstractVector{<:Integer}=collect(1:size(Y, 2)),
                        cov_type::Symbol=:newey_west, bandwidth::Int=0,
                        varnames::AbstractVector{<:AbstractString}=["y$i" for i in 1:size(Y, 2)],
                        dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    _validate_data(Y, "Y")
    _validate_data(instruments, "instruments")
    resp_vec = collect(Int, response_vars)
    vnames_vec = String.(collect(varnames))
    T_obs, n = size(Y)
    n_inst = size(instruments, 2)

    size(instruments, 1) == T_obs || throw(DimensionMismatch(
        "estimate_lp_iv: instruments row count ($(size(instruments, 1))) must equal Y row count (T_obs=$T_obs) — align instruments with Y."))
    n_inst >= 1 || throw(IdentificationError(
        "estimate_lp_iv: order condition fails with n_instruments=$n_inst < 1 — supply at least 1 instrument column.";
        rank=n_inst, required_rank=1))
    1 <= shock_var <= n || throw(ArgumentError(
        "estimate_lp_iv: shock_var=$shock_var is out of bounds for $n variables — choose an index in 1:$n."))
    all(1 .<= resp_vec .<= n) || throw(ArgumentError(
        "estimate_lp_iv: response_vars=$resp_vec contains indices outside 1:$n — pass indices within 1:$n."))
    horizon >= 0 || throw(ArgumentError(
        "estimate_lp_iv: horizon must be non-negative, got horizon=$horizon — set horizon ≥ 0."))
    lags >= 0 || throw(ArgumentError(
        "estimate_lp_iv: lags must be non-negative, got lags=$lags — set lags ≥ 0."))
    T_eff_H = T_obs - lags - horizon
    k_req = max(1 + n_inst + n * lags, 2 + n * lags)
    T_eff_H > k_req || throw(SpecificationError(
        "estimate_lp_iv: insufficient effective observations (T_obs=$T_obs, T_eff=$T_eff_H at horizon=$horizon with lags=$lags, k=$k_req) — need T_obs - lags - horizon > $k_req; reduce horizon/lags or supply more observations.";
        context="estimate_lp_iv"))

    cov_estimator = create_cov_estimator(cov_type, T; bandwidth=bandwidth)
    n_response = length(resp_vec)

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

        Y_h = build_response_matrix(Y, h, t_start, t_end, resp_vec)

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

    dts = _coerce_model_dates(dates; len=T_obs)
    LPIVModel{T}(Matrix{T}(Y), shock_var, resp_vec, Matrix{T}(instruments),
                 horizon, lags, B, residuals_store, vcov, first_stage_F,
                 first_stage_coef, T_eff, cov_estimator, vnames_vec, dts)
end

estimate_lp_iv(Y::AbstractMatrix, shock_var::Int, instruments::AbstractMatrix,
               horizon::Int; kwargs...) =
    estimate_lp_iv(Float64.(Y), shock_var, Float64.(instruments), horizon; kwargs...)

const _SY_BIAS_LEVELS = (0.05 => 5, 0.10 => 10, 0.20 => 20, 0.30 => 30)
const _SY_SIZE_LEVELS = (0.10 => 10, 0.15 => 15, 0.20 => 20, 0.25 => 25)

function _sy_level_key(val::Real, levels::Tuple, name::String)
    fv = Float64(val)
    for (p, k) in levels
        isapprox(fv, p; atol=1e-12) && return k
    end
    allowed = Tuple(first(pair) for pair in levels)
    throw(ArgumentError("$name must be one of $allowed, got $val"))
end

function _lp_iv_effective_f_and_cv(model::LPIVModel{T}) where {T<:AbstractFloat}
    H = model.horizon
    q = n_instruments(model)
    eff_F = Vector{T}(undef, H + 1)
    mop_cv = Vector{T}(undef, H + 1)
    for h in 0:H
        _, endog, Z, W = _lp_iv_horizon_pieces(model, h)
        Zt = _partial_out(Z, W)
        xt = _partial_out(endog, W)
        ZtZ = Matrix{T}(Zt' * Zt)
        pi_hat = robust_inv(Symmetric(ZtZ)) * (Zt' * xt)
        resid = xt .- Zt * pi_hat
        bw = optimal_bandwidth_andrews(resid)
        V_pi = Matrix{T}(newey_west(Matrix{T}(Zt), resid; bandwidth=bw))
        signal = dot(xt, Zt * pi_hat)
        noise = tr(V_pi * ZtZ)
        eff_F[h + 1] = noise > zero(T) ? T(signal / noise) : T(NaN)

        eig_Q = eigen(Symmetric(ZtZ))
        sqrt_Q = eig_Q.vectors * Diagonal(sqrt.(max.(eig_Q.values, zero(T)))) * eig_Q.vectors'
        W_tilde = sqrt_Q * V_pi * sqrt_Q
        W_sym = (W_tilde + W_tilde') / T(2)
        k_eff = _mop_effective_df(W_sym, q; tau=0.10)
        mop_cv[h + 1] = T(_mop_simplified_cv(k_eff; tau=0.10, alpha=0.05))
    end
    return eff_F, mop_cv
end

"""
    test_weak_instruments(model::LPIVModel{T}; threshold=nothing, cv_type=nothing, max_bias::Real=0.10, max_size::Real=0.10) -> NamedTuple
    test_weak_instruments(F_stats::Vector{T}; threshold::Real=10.0, n_endog::Int=1, n_instruments::Int=1, cv_type::Symbol=:staiger_stock, max_bias::Real=0.10, max_size::Real=0.10) -> NamedTuple

Diagnose instrument relevance across LP-IV horizons using Stock and Yogo (2005)
weak-instrument critical values, Montiel Olea and Pflueger (2013) HAC-robust effective
first-stage `F` diagnostics, or the Staiger and Stock (1997) `F = 10` rule of thumb.

- `:staiger_stock` compares `F_stats` against the fixed `threshold` heuristic (`10.0` by
  default; Staiger and Stock 1997).
- `:stock_yogo_size` (default for `LPIVModel`) compares `F_stats` against Stock and Yogo
  (2005, Table 5.2) critical values for maximal size distortion of a nominal 5% 2SLS Wald
  test under conditionally homoskedastic, serially uncorrelated errors. Falls back to
  `threshold` (`cv_source = :staiger_stock`) outside the tabulated range.
- `:stock_yogo_bias` compares `F_stats` against Stock and Yogo (2005, Table 5.1) critical
  values for maximal 2SLS relative bias (defined for `n_instruments >= n_endog + 2`, up to
  `n_instruments = 30`). Falls back to `threshold` (`cv_source = :staiger_stock`) when
  undefined.
- `:mop_effective` compares each horizon's heteroskedasticity- and autocorrelation-robust
  effective first-stage `F` (Montiel Olea and Pflueger 2013) against its simplified 10%
  worst-case Nagar-bias critical value computed from the effective degrees of freedom
  ``K_{\\text{eff}}``. When `n_instruments == 1`, `effective_F` equals the robust
  Kleibergen–Paap / Wald first-stage `F`.

# Arguments
- `model::LPIVModel{T}`: Estimated LP-IV model (or a vector of horizon first-stage `F_stats`).

# Keyword Arguments
- `threshold::Union{Nothing,Real}=nothing`: Fallback or Staiger–Stock rule-of-thumb F-statistic threshold (defaults to `10.0` when `cv_type` is specified or on the vector method). On `LPIVModel`, supplying `threshold` without `cv_type` selects `:staiger_stock` so the explicit threshold is always honored.
- `cv_type::Union{Nothing,Symbol}=nothing`: Critical-value rule — `:staiger_stock`, `:stock_yogo_size`,
  `:stock_yogo_bias`, or `:mop_effective` (defaults to `:stock_yogo_size` on `LPIVModel` when
  `threshold === nothing`, `:staiger_stock` when `threshold` is given alone, and `:staiger_stock`
  on raw `F_stats` vectors).
- `max_bias::Real=0.10`: Maximal 2SLS relative bias for `:stock_yogo_bias`
  (`0.05`, `0.10`, `0.20`, or `0.30`).
- `max_size::Real=0.10`: Maximal 5% Wald size distortion for `:stock_yogo_size`
  (`0.10`, `0.15`, `0.20`, or `0.25`).
- `n_endog::Int=1`: Number of endogenous regressors (vector method only).
- `n_instruments::Int=1`: Number of excluded instruments (vector method only).

# Returns
`NamedTuple` with fields `(F_stats, weak_horizons, min_F, passes_threshold, threshold,
stock_yogo_bias_cv, stock_yogo_size_cv, effective_F, mop_cv_10pct, cv_source)`.

# References
- Montiel Olea, J. L., and Pflueger, C. (2013). "A Robust Test for Weak Instruments."
  *Journal of Business & Economic Statistics* 31 (3): 358–369.
- Staiger, D., and Stock, J. H. (1997). "Instrumental Variables Regression with Weak
  Instruments." *Econometrica* 65 (3): 557–586.
- Stock, J. H., and Yogo, M. (2005). "Testing for Weak Instruments in Linear IV
  Regression." In *Identification and Inference for Econometric Models: Essays in Honor
  of Thomas Rothenberg*, 80–108. Cambridge University Press.
"""
function test_weak_instruments(model::LPIVModel{T};
                               threshold::Union{Nothing,Real}=nothing,
                               cv_type::Union{Nothing,Symbol}=nothing,
                               max_bias::Real=0.10,
                               max_size::Real=0.10) where {T<:AbstractFloat}
    eff_cv_type = cv_type === nothing ? (threshold === nothing ? :stock_yogo_size : :staiger_stock) : cv_type
    fallback_th = threshold === nothing ? T(10.0) : T(threshold)
    validate_option(eff_cv_type, "cv_type", (:staiger_stock, :stock_yogo_size, :stock_yogo_bias, :mop_effective))
    bias_key = _sy_level_key(max_bias, _SY_BIAS_LEVELS, "max_bias")
    size_key = _sy_level_key(max_size, _SY_SIZE_LEVELS, "max_size")

    F_stats = model.first_stage_F
    n_inst = n_instruments(model)
    sy_bias = _stock_yogo_bias_cv(1, n_inst, T)
    sy_size = _stock_yogo_size_cv(1, n_inst, T)
    eff_F, mop_cv = _lp_iv_effective_f_and_cv(model)

    if eff_cv_type === :mop_effective
        weak_horizons = findall(i -> !isfinite(eff_F[i]) || eff_F[i] < mop_cv[i], eachindex(eff_F))
        th = maximum(mop_cv)
        cv_src = :mop_effective
    elseif eff_cv_type === :stock_yogo_size && sy_size !== nothing
        th = sy_size[size_key]
        weak_horizons = findall(f -> !isfinite(f) || f < th, F_stats)
        cv_src = :stock_yogo_size
    elseif eff_cv_type === :stock_yogo_bias && sy_bias !== nothing
        th = sy_bias[bias_key]
        weak_horizons = findall(f -> !isfinite(f) || f < th, F_stats)
        cv_src = :stock_yogo_bias
    else
        th = fallback_th
        weak_horizons = findall(f -> !isfinite(f) || f < th, F_stats)
        cv_src = :staiger_stock
    end

    (F_stats=F_stats, weak_horizons=weak_horizons, min_F=minimum(F_stats),
     passes_threshold=isempty(weak_horizons), threshold=th,
     stock_yogo_bias_cv=sy_bias, stock_yogo_size_cv=sy_size,
     effective_F=eff_F, mop_cv_10pct=mop_cv, cv_source=cv_src)
end

function test_weak_instruments(F_stats::Vector{T};
                               threshold::Real=10.0,
                               n_endog::Int=1,
                               n_instruments::Int=1,
                               cv_type::Symbol=:staiger_stock,
                               max_bias::Real=0.10,
                               max_size::Real=0.10) where {T<:AbstractFloat}
    isempty(F_stats) && throw(ArgumentError("F_stats must be non-empty"))
    validate_option(cv_type, "cv_type", (:staiger_stock, :stock_yogo_size, :stock_yogo_bias, :mop_effective))
    n_endog >= 1 || throw(ArgumentError("n_endog must be >= 1, got $n_endog"))
    n_instruments >= 1 || throw(ArgumentError("n_instruments must be >= 1, got $n_instruments"))
    bias_key = _sy_level_key(max_bias, _SY_BIAS_LEVELS, "max_bias")
    size_key = _sy_level_key(max_size, _SY_SIZE_LEVELS, "max_size")

    sy_bias = _stock_yogo_bias_cv(n_endog, n_instruments, T)
    sy_size = _stock_yogo_size_cv(n_endog, n_instruments, T)
    mop_cv_val = n_endog == 1 ? T(_mop_simplified_cv(Float64(n_instruments); tau=0.10, alpha=0.05)) : nothing

    if cv_type === :mop_effective
        mop_cv_val === nothing && throw(ArgumentError(
            "cv_type=:mop_effective is only defined for n_endog == 1, got n_endog=$n_endog"))
        th = mop_cv_val
        cv_src = :mop_effective
    elseif cv_type === :stock_yogo_size && sy_size !== nothing
        th = sy_size[size_key]
        cv_src = :stock_yogo_size
    elseif cv_type === :stock_yogo_bias && sy_bias !== nothing
        th = sy_bias[bias_key]
        cv_src = :stock_yogo_bias
    else
        th = T(threshold)
        cv_src = :staiger_stock
    end

    weak_horizons = findall(f -> !isfinite(f) || f < th, F_stats)
    (F_stats=F_stats, weak_horizons=weak_horizons,
     min_F=minimum(F_stats), passes_threshold=isempty(weak_horizons), threshold=th,
     stock_yogo_bias_cv=sy_bias, stock_yogo_size_cv=sy_size,
     effective_F=nothing, mop_cv_10pct=mop_cv_val, cv_source=cv_src)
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
    cov_type_sym = _cov_estimator_symbol(model.cov_estimator)

    LPImpulseResponse{T}(irf_data.values, irf_data.ci_lower, irf_data.ci_upper,
                         irf_data.se, model.horizon, response_names, shock_name,
                         cov_type_sym, T(lv))
end

function irf(model::LPIVModel{T}, horizon::Int; conf_level::Real=DEFAULT_CI_MACRO) where {T<:AbstractFloat}
    _slice_lp_irf(irf(model; conf_level=conf_level), horizon)
end

"""Compute symmetric PSD moment long-run covariance meat `S` for Hansen J-test."""
function _sargan_moment_meat(G::AbstractMatrix{T}, bw::Int,
                              est::AbstractCovarianceEstimator) where {T<:AbstractFloat}
    if est isa WhiteEstimator
        S = Matrix{T}(G' * G)
        return (S + S') / 2
    end
    k_sym = (est isa NeweyWestEstimator || est isa DriscollKraayEstimator) ? est.kernel : :bartlett
    S = _hac_meat(Matrix{T}(G), bw, k_sym)
    S = (S + S') / 2
    if size(S, 1) > 0 && minimum(eigvals(Hermitian(S))) < zero(T)
        S = _psd_project(S)
    end
    return S
end

"""Select horizon-aware bandwidth for LP-IV Hansen J-test."""
function _sargan_bandwidth(u::AbstractVector{T}, est::AbstractCovarianceEstimator, h::Int) where {T<:AbstractFloat}
    est isa WhiteEstimator && return 0
    fixed_bw = (est isa NeweyWestEstimator || est isa DriscollKraayEstimator) ? est.bandwidth : 0
    if fixed_bw > 0
        return fixed_bw
    end
    auto_bw = optimal_bandwidth_andrews(u)
    return h > 0 ? max(auto_bw, h + 1) : auto_bw
end

"""
    test_sargan(model::LPIVModel{T}, h::Int; response::Union{Nothing,Int}=nothing) -> NamedTuple

Compute the heteroskedasticity- and autocorrelation-robust Hansen (1982) / Sargan–Hansen
overidentification J-test (`H_0: E[Z_t u_{t+h}] = 0`) at horizon `h` after partialling out
the included LP control regressors.

When `response === nothing`, computes the joint system 2-step efficient Hansen J-statistic
across all non-degenerate response equations (`df = m * (q_eff - 1)`), properly accounting
for cross-equation covariance, heteroskedasticity, and `MA(h - 1)` serial correlation
(never averaging per-equation `J` statistics against single-equation `χ²(q - 1)`). Individual
per-equation Hansen J-statistics (`df = q_eff - 1`) are returned in `per_equation`.

# Arguments
- `model::LPIVModel{T}`: Estimated LP-IV model with more than one excluded instrument.
- `h::Int`: Target forecast horizon (`0 <= h <= model.horizon`).

# Keyword Arguments
- `response::Union{Nothing,Int}=nothing`: Optional index into `1:length(model.response_vars)`
  to test a single response equation (`df = q_eff - 1`).

# Returns
- `NamedTuple`: `(J_stat, p_value, df, valid, per_equation)`.
"""
function test_sargan(model::LPIVModel{T}, h::Int;
                     response::Union{Nothing,Int}=nothing) where {T<:AbstractFloat}
    (0 <= h <= model.horizon) || throw(ArgumentError(
        "test_sargan: horizon h=$h is out of bounds for model horizon H=$(model.horizon) — choose h in 0:$(model.horizon)."))
    n_inst = n_instruments(model)
    n_inst <= 1 && return (J_stat=T(NaN), p_value=T(NaN), df=0, valid=false,
                           per_equation=NamedTuple[])

    U_h = model.residuals[h + 1]
    n_resp = size(U_h, 2)
    T_h = model.T_eff[h + 1]

    if response !== nothing
        (1 <= response <= n_resp) || throw(ArgumentError(
            "test_sargan: response=$response is out of bounds for $n_resp response variables — choose an index in 1:$n_resp."))
    end

    t_start, t_end = compute_horizon_bounds(size(model.Y, 1), h, model.lags)
    Z = model.instruments[t_start:t_end, :]
    Y_h = build_response_matrix(model.Y, h, t_start, t_end, model.response_vars)
    endog = T[model.Y[t, model.shock_var] for t in t_start:t_end]

    # Frisch-Waugh: partial included exogenous controls W = [intercept, lagged Y] out of Z, x, Y
    nvar = size(model.Y, 2)
    W = ones(T, T_h, 1 + nvar * model.lags)
    if model.lags > 0
        build_control_columns!(W, model.Y, t_start, t_end, model.lags, 2)
    end
    WtW_inv = robust_inv(W' * W)
    Ztil = Z .- W * (WtW_inv * (W' * Z))
    xtil = endog .- W * (WtW_inv * (W' * endog))
    Ytil = Y_h .- W * (WtW_inv * (W' * Y_h))

    # Orthonormal basis for excluded instruments M_W Z (handles collinear / dropped instruments)
    sv = svd(Ztil)
    sv_tol = maximum(sv.S; init=zero(T)) * T_h * eps(T)
    q_eff = count(>(sv_tol), sv.S)
    q_eff <= 1 && return (J_stat=T(NaN), p_value=T(NaN), df=0, valid=false,
                          per_equation=NamedTuple[])
    Zb = Matrix{T}(sv.U[:, 1:q_eff])

    sigma2 = [sum(abs2, @view U_h[:, eq]) / T_h for eq in 1:n_resp]
    scale = maximum(sigma2)

    # Drop equations whose residual carries no variance (e.g. h = 0 own-shock identity).
    cand = response === nothing ? collect(1:n_resp) : [response]
    keep = filter(eq -> sigma2[eq] > sqrt(eps(T)) * max(scale, eps(T)), cand)
    isempty(keep) && return (J_stat=T(NaN), p_value=T(NaN), df=0, valid=false,
                             per_equation=NamedTuple[])

    dx = Zb' * xtil  # q_eff-vector: moment Jacobian wrt scalar shock slope β
    df_eq = q_eff - 1
    per_eq = NamedTuple[]
    bws = Int[]

    for eq in keep
        u1 = @view U_h[:, eq]
        bw_eq = _sargan_bandwidth(u1, model.cov_estimator, h)
        push!(bws, bw_eq)
        G_eq = Zb .* u1
        S_eq = _sargan_moment_meat(G_eq, bw_eq, model.cov_estimator)
        W_eq = robust_inv(Symmetric(S_eq))
        cy = Zb' * @view(Ytil[:, eq])
        denom = dot(dx, W_eq * dx)
        beta_gmm = abs(denom) > eps(T) ? dot(dx, W_eq * cy) / denom : model.B[h + 1][2, eq]
        m_eq = cy .- beta_gmm .* dx
        J_eq = max(T(dot(m_eq, W_eq * m_eq)), zero(T))
        p_eq = T(ccdf(Chisq(df_eq), Float64(J_eq)))
        push!(per_eq, (response=model.response_vars[eq], J_stat=J_eq, p_value=p_eq, df=df_eq))
    end

    m_eqs = length(keep)
    if m_eqs == 1
        r1 = per_eq[1]
        return (J_stat=r1.J_stat, p_value=r1.p_value, df=r1.df, valid=true, per_equation=per_eq)
    end

    # Joint system 2-step efficient Hansen J across all m_eqs non-degenerate equations:
    # stacks moments g_t = [Zb_t u_{t,eq1}; ...; Zb_t u_{t,eqm}] ∈ R^{m*q_eff} so cross-equation
    # residual correlation, heteroskedasticity, and MA(h-1) autocorrelation are all handled.
    G_sys = Matrix{T}(undef, T_h, m_eqs * q_eff)
    D = zeros(T, m_eqs * q_eff, m_eqs)
    c_sys = Vector{T}(undef, m_eqs * q_eff)
    @inbounds for (r, eq) in enumerate(keep)
        cols = ((r - 1) * q_eff + 1):(r * q_eff)
        u1 = @view U_h[:, eq]
        for qj in 1:q_eff, i in 1:T_h
            G_sys[i, (r - 1) * q_eff + qj] = Zb[i, qj] * u1[i]
        end
        D[cols, r] .= dx
        c_sys[cols] .= Zb' * @view(Ytil[:, eq])
    end

    bw_sys = maximum(bws)
    S_sys = _sargan_moment_meat(G_sys, bw_sys, model.cov_estimator)
    W_sys = robust_inv(Symmetric(S_sys))
    DtWD = D' * W_sys * D
    beta_sys = robust_inv(Symmetric((DtWD + DtWD') / 2)) * (D' * W_sys * c_sys)
    m_sys = c_sys .- D * beta_sys
    J_sys = max(T(dot(m_sys, W_sys * m_sys)), zero(T))
    df_sys = m_eqs * df_eq
    p_sys = T(ccdf(Chisq(df_sys), Float64(J_sys)))

    (J_stat=J_sys, p_value=p_sys, df=df_sys, valid=true, per_equation=per_eq)
end
