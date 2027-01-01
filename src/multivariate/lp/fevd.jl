# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
LP-based Forecast Error Variance Decomposition (Gorodnichenko & Lee 2019).

Implements the R²-based FEVD estimator: regress estimated LP forecast errors
on structural shocks to measure variance shares. Includes LP-A and LP-B
alternative estimators, VAR-based bootstrap bias correction, and CIs.

Reference:
Gorodnichenko, Y. & Lee, B. (2019). "Forecast Error Variance Decompositions
with Local Projections." *JBES*, 38(4), 921–933.
"""


# =============================================================================
# Main Entry Point
# =============================================================================

"""
    fevd(slp::StructuralLP{T}, horizon::Int;
         method::Symbol=:r2, bias_correct::Bool=true, n_boot::Int=500,
         conf_level::Real=DEFAULT_CI_MACRO, var_lags::Union{Nothing,Int}=nothing,
         seed::Union{Integer,Nothing}=nothing, rng::AbstractRNG=Random.default_rng()) -> LPFEVD{T}

Compute LP-based FEVD using the R²-based estimator of Gorodnichenko & Lee (2019).

At each horizon h, the share of variable i's forecast error variance due to
shock j is estimated by regressing LP forecast error residuals on structural
shock leads z_{t+h}, z_{t+h-1}, ..., z_t and computing R².

# Arguments
- `slp`: Structural LP result from `estimate_structural_lp()`
- `horizon`: Maximum FEVD horizon (capped at IRF horizon)

# Keyword Arguments
- `method::Symbol=:r2`: Estimator (`:r2`, `:lp_a`, or `:lp_b`).
- `bias_correct::Bool=true`: Apply VAR-based bootstrap bias correction.
- `n_boot::Int=500`: Number of bootstrap replications.
- `conf_level::Real=DEFAULT_CI_MACRO`: Confidence level for CIs (default `0.68`).
- `var_lags::Union{Nothing,Int}=nothing`: VAR lag order for bias correction (`nothing` uses HQIC selection).
- `seed::Union{Integer,Nothing}=nothing`: Optional integer seed overriding `rng`.
- `rng::AbstractRNG=Random.default_rng()`: Random number generator for bootstrap bias correction and inference.

# Returns
`LPFEVD{T}` with raw proportions, bias-corrected values, SEs, and CIs.

# References
- Gorodnichenko, Y. & Lee, B. (2019). Forecast Error Variance Decompositions
  with Local Projections. *Journal of Business & Economic Statistics*, 38(4), 921–933.
"""
function fevd(slp::StructuralLP{T}, horizon::Int;
              method::Symbol=:r2,
              bias_correct::Bool=true,
              n_boot::Int=500,
              conf_level::Real=DEFAULT_CI_MACRO,
              var_lags::Union{Nothing,Int}=nothing,
              seed::Union{Integer,Nothing}=nothing,
              rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}

    # Reproducibility parity with irf(::VARModel; seed=) (#537): a seed owns the
    # RNG so the bootstrap bands are reproducible bit-for-bit.
    rng = _resolve_repro_rng(rng, seed)
    _validate_conf_level(conf_level)
    validate_positive(horizon, "horizon")
    n_boot >= 0 || throw(ArgumentError(
        "fevd(::StructuralLP): n_boot must be non-negative, got n_boot=$n_boot."))
    method ∈ (:r2, :lp_a, :lp_b) || throw(ArgumentError(
        "fevd(::StructuralLP): unknown FEVD method :$method — choose :r2, :lp_a, or :lp_b."))

    n = nvars(slp)
    H = min(horizon, slp.lp_models[1].horizon)
    eps_mat = slp.structural_shocks  # T_eff × n

    # Response data from underlying VAR
    p = slp.var_model.p
    Y_eff = slp.var_model.Y[(p+1):end, :]  # T_eff × n
    lp_lags = slp.lp_models[1].lags

    # Gorodnichenko & Lee (2019, eq. 2-6): compute reduced-form forecast errors f̂_{t+h|t-1}
    # by projecting y_{t+h} on predetermined controls I_{t-1} ONLY (excluding contemporaneous z_t).
    # Using lp_model.residuals[h+1] would already partial out z_t and bias :r2 downward / :lp_a upward.
    F_hat = [_reduced_form_lp_forecast_errors(Y_eff, h, lp_lags) for h in 1:H]

    proportions = zeros(T, n, n, H)
    bias_corrected = zeros(T, n, n, H)
    se_arr = zeros(T, n, n, H)
    ci_lower = zeros(T, n, n, H)
    ci_upper = zeros(T, n, n, H)

    # MC honesty counts (#244): every (shock, response) cell runs its own n_boot bootstrap;
    # aggregate the total draws attempted and dropped across all cells.
    n_req_total = 0
    n_fail_total = 0

    for shock in 1:n
        lp_model = slp.lp_models[shock]
        shock_eps = eps_mat[:, shock]

        for resp in 1:n
            # Step 1: Compute raw FEVD at each horizon using true reduced-form f̂_{t+h|t-1}
            raw_vals = zeros(T, H)
            for h in 1:H
                f_hat_h = F_hat[h][:, resp]
                raw_vals[h] = _compute_lp_fevd_h(lp_model, f_hat_h, shock_eps, resp, h, method)
            end
            proportions[resp, shock, :] = raw_vals

            # Step 2: Bootstrap bias correction and CIs using the requested estimator `method`
            if n_boot > 0
                bc, se_h, ci_lo, ci_hi, n_fail = _lp_fevd_bootstrap(
                    shock_eps, Y_eff[:, resp], H, lp_lags,
                    raw_vals, method, n_boot, T(conf_level), var_lags, rng;
                    bias_correct=bias_correct)

                n_req_total += n_boot
                n_fail_total += n_fail
                bias_corrected[resp, shock, :] = bias_correct ? bc : raw_vals
                se_arr[resp, shock, :] = se_h
                ci_lower[resp, shock, :] = ci_lo
                ci_upper[resp, shock, :] = ci_hi
            else
                bias_corrected[resp, shock, :] = raw_vals
            end
        end
    end

    n_eff_total = n_req_total - n_fail_total
    if n_req_total > 0 && n_eff_total < n_req_total ÷ 2
        @warn "LP-FEVD bootstrap: only $n_eff_total of $n_req_total draws usable " *
              "($n_fail_total dropped); confidence intervals are unreliable."
    end

    LPFEVD{T}(proportions, bias_corrected, se_arr, ci_lower, ci_upper,
              method, H, n_boot, T(conf_level), bias_correct,
              slp.var_model.varnames, slp.irf.shocks,
              n_req_total, n_eff_total, n_fail_total)
end

# =============================================================================
# Per-Horizon FEVD Computation
# =============================================================================

"""
    _reduced_form_lp_forecast_errors(Y_eff, h, lags) -> Matrix{T}

Compute Gorodnichenko & Lee (2019) reduced-form forecast errors `f̂_{t+h|t-1}` by projecting
`Y_eff[t+h, :]` onto predetermined controls `[1, Y_eff[t-1, :], ..., Y_eff[t-lags, :]]`
WITHOUT including any contemporaneous date-`t` shock.
"""
function _reduced_form_lp_forecast_errors(Y_eff::AbstractMatrix{T}, h::Int, lags::Int) where {T<:AbstractFloat}
    T_eff, n = size(Y_eff)
    t_start, t_end = compute_horizon_bounds(T_eff, h, lags)
    T_h = t_end - t_start + 1
    Y_h = build_response_matrix(Y_eff, h, t_start, t_end, collect(1:n))

    W = Matrix{T}(undef, T_h, 1 + n * lags)
    W[:, 1] .= one(T)
    if lags > 0
        build_control_columns!(W, Y_eff, t_start, t_end, lags, 2)
    end
    B_rf = _equilibrated_gram_inv(W' * W) * (W' * Y_h)
    Y_h - W * B_rf
end

"""Dispatch to R², LP-A, or LP-B estimator at horizon h using reduced-form f̂_{t+h|t-1}."""
function _compute_lp_fevd_h(lp_model::LPModel{T}, f_hat::Vector{T},
                             shock_eps::Vector{T},
                             resp_idx::Int, h::Int, method::Symbol) where {T}
    t_start = lp_model.lags + 1

    if method == :r2
        return _lp_fevd_r2_h(f_hat, shock_eps, t_start, h)
    elseif method == :lp_a
        return _lp_fevd_lpa_h(lp_model, f_hat, shock_eps, resp_idx, h)
    else  # :lp_b
        return _lp_fevd_lpb_h(f_hat, shock_eps, lp_model, resp_idx, t_start, h)
    end
end

# =============================================================================
# R² Estimator (Eq. 6 in GL2019)
# =============================================================================

"""
    _lp_fevd_r2_h(f_hat, shock, t_start, h) -> T

R² FEVD at horizon h: regress forecast errors f̂ on shock leads [z_{t+h},...,z_t].
"""
function _lp_fevd_r2_h(f_hat::Vector{T}, shock::Vector{T},
                        t_start::Int, h::Int) where {T}
    return _r2_on_shock_leads(f_hat, shock, t_start, h)
end

# =============================================================================
# LP-A Estimator (Eq. 9 in GL2019)
# =============================================================================

"""
    _lp_fevd_lpa_h(lp_model, f_hat, shock, resp_idx, h) -> T

LP-A FEVD: ŝ_h = (Σ_{i=0}^{h} β̂₀^{i,LP}² σ̂_z²) / Var(f̂_{t+h|t-1}).
Uses IRF coefficients directly with the reduced-form forecast error variance `Var(f̂_{t+h|t-1})`.
"""
function _lp_fevd_lpa_h(lp_model::LPModel{T}, f_hat::Vector{T}, shock::Vector{T},
                         resp_idx::Int, h::Int) where {T}
    # β̂₀^{i,LP} = shock coefficient at horizon i (position 2 in X)
    irf_sum_sq = zero(T)
    for i in 0:h
        irf_sum_sq += lp_model.B[i+1][2, resp_idx]^2
    end

    sigma_z_sq = var(shock)
    numerator = irf_sum_sq * sigma_z_sq

    fe_var = var(f_hat)
    fe_var < eps(T) && return zero(T)

    return clamp(numerator / fe_var, zero(T), one(T))
end

# =============================================================================
# LP-B Estimator (Eq. 10 in GL2019)
# =============================================================================

"""
    _lp_fevd_lpb_h(f_hat, shock, lp_model, resp_idx, t_start, h) -> T

LP-B FEVD: ŝ_h = numerator / (numerator + Var(ṽ_{t+h|t-1})),
where ṽ is the residual from the R²-regression (Eq. 6).
"""
function _lp_fevd_lpb_h(f_hat::Vector{T}, shock::Vector{T},
                          lp_model::LPModel{T}, resp_idx::Int,
                          t_start::Int, h::Int) where {T}
    # Numerator: same as LP-A
    irf_sum_sq = zero(T)
    for i in 0:h
        irf_sum_sq += lp_model.B[i+1][2, resp_idx]^2
    end
    sigma_z_sq = var(shock)
    numerator = irf_sum_sq * sigma_z_sq

    # Denominator: numerator + Var(ṽ) from R² regression residuals
    vtilde_var = _r2_residual_variance(f_hat, shock, t_start, h)

    denom = numerator + vtilde_var
    denom < eps(T) && return zero(T)

    return clamp(numerator / denom, zero(T), one(T))
end

# =============================================================================
# Shared R² Regression Helpers
# =============================================================================

"""
Regress f_hat on [1, z_{t+h}, z_{t+h-1}, ..., z_t] and return R².
"""
function _r2_on_shock_leads(f_hat::Vector{T}, shock::Vector{T},
                             t_start::Int, h::Int) where {T}
    T_lp = length(f_hat)

    # Guard: need more observations than regressors
    n_regressors = h + 2  # intercept + (h+1) shock values
    if T_lp <= n_regressors
        return zero(T)
    end

    # Build Z = [1, z_{t+h}, z_{t+h-1}, ..., z_t]
    Z = Matrix{T}(undef, T_lp, n_regressors)
    @inbounds for i in 1:T_lp
        t = t_start + i - 1
        Z[i, 1] = one(T)
        for j in 0:h
            Z[i, j + 2] = shock[t + h - j]
        end
    end

    # OLS
    ZtZ = Z' * Z
    ZtZ_inv = try; robust_inv(ZtZ); catch _err; _is_numerical_fallback_error(_err) || rethrow(_err); return zero(T); end
    β = ZtZ_inv * (Z' * f_hat)
    f_fitted = Z * β

    SS_res = sum(abs2, f_hat - f_fitted)
    f_mean = mean(f_hat)
    SS_tot = sum(abs2, f_hat .- f_mean)

    SS_tot < eps(T) * T_lp && return zero(T)

    R2 = one(T) - SS_res / SS_tot
    return clamp(R2, zero(T), one(T))
end

"""
Regress f_hat on shock leads and return Var(residuals).
"""
function _r2_residual_variance(f_hat::Vector{T}, shock::Vector{T},
                                t_start::Int, h::Int) where {T}
    T_lp = length(f_hat)
    n_regressors = h + 2
    if T_lp <= n_regressors
        return var(f_hat)
    end

    Z = Matrix{T}(undef, T_lp, n_regressors)
    @inbounds for i in 1:T_lp
        t = t_start + i - 1
        Z[i, 1] = one(T)
        for j in 0:h
            Z[i, j + 2] = shock[t + h - j]
        end
    end

    ZtZ_inv = try; robust_inv(Z' * Z); catch _err; _is_numerical_fallback_error(_err) || rethrow(_err); return var(f_hat); end
    β = ZtZ_inv * (Z' * f_hat)
    vtilde = f_hat - Z * β

    denom_dof = max(T_lp - n_regressors, 1)
    return sum(abs2, vtilde) / T(denom_dof)
end

# =============================================================================
# VAR-Based Bootstrap Bias Correction (Section 3.4 in GL2019)
# =============================================================================

"""
Bootstrap bias correction and CIs for LP-FEVD.

1. Fit bivariate VAR(L) on (z, y) with HQIC lag selection
2. Compute 'true' FEVD from VAR (theoretical benchmark)
3. Simulate B samples from VAR, compute LP-FEVD for each
4. Bias = mean(bootstrap FEVD) - true FEVD
5. Bias-corrected = raw - bias
6. CIs from centered bootstrap distribution (Kilian 1998)
"""
function _lp_fevd_bootstrap(shock::Vector{T}, response::Vector{T},
                             H::Int, lp_lags::Int,
                             raw_vals::Vector{T},
                             method::Symbol,
                             n_boot::Int, conf_level::T,
                             var_lags_opt::Union{Nothing,Int},
                             rng::AbstractRNG=Random.default_rng();
                             bias_correct::Bool=true) where {T}
    T_obs = length(shock)

    # 1. Fit bivariate VAR on w = (z, y)
    W = hcat(shock, response)

    # Select VAR lag order with HQIC
    max_p = isnothing(var_lags_opt) ? min(12, max(1, floor(Int, T_obs / 10))) : var_lags_opt
    p_var = isnothing(var_lags_opt) ? select_lag_order(W, max_p; criterion=:hqic) : max(1, var_lags_opt)
    p_var = max(1, p_var)

    var_model = estimate_var(W, p_var)

    # 2. Compute "true" FEVD from VAR (Cholesky, variable 2 w.r.t. shock 1)
    true_fevd = _var_theoretical_fevd(var_model, H)

    # 3. Bootstrap: simulate from VAR, compute LP-FEVD using the requested `method`
    boot_vals = fill(T(NaN), n_boot, H)
    failed_flags = fill(false, n_boot)     # dropped draws (#244 MC honesty count)
    boot_seeds = rand(rng, UInt64, n_boot)

    _parallel_for(n_boot) do b
        local_rng = Random.Xoshiro(boot_seeds[b])
        try
            _suppress_warnings() do
                W_sim = _simulate_from_var(var_model, T_obs; rng=local_rng)
                z_sim = W_sim[:, 1]
                y_sim = W_sim[:, 2]

                vals_b = _scalar_lp_fevd_path(z_sim, y_sim, H, lp_lags, method)
                @inbounds for h in 1:H
                    boot_vals[b, h] = vals_b[h]
                end
            end
        catch e
            # A recoverable failed draw (singular system, non-convergence) is left as NaN and
            # filtered; a programming error (MethodError/BoundsError/…) propagates (T145/#244).
            _is_recoverable_draw_error(e) || rethrow(e)
            failed_flags[b] = true
            return nothing
        end
    end
    n_failed = count(failed_flags)

    # 4. Compute bias, SEs, CIs
    bc = zeros(T, H)
    se_arr = zeros(T, H)
    ci_lo = zeros(T, H)
    ci_hi = zeros(T, H)
    alpha = (1 - conf_level) / 2

    for h in 1:H
        valid = filter(!isnan, @view(boot_vals[:, h]))
        if length(valid) < 10
            bc[h] = raw_vals[h]
            continue
        end

        mean_boot = mean(valid)
        bias = mean_boot - true_fevd[h]
        bc[h] = clamp(raw_vals[h] - bias, zero(T), one(T))

        se_arr[h] = std(valid)

        # Centered bootstrap CIs (Kilian 1998) centered on the reported point estimate
        center = bias_correct ? bc[h] : raw_vals[h]
        delta = valid .- mean_boot
        q_lo = T(quantile(delta, alpha))
        q_hi = T(quantile(delta, 1 - alpha))
        ci_lo[h] = clamp(center + q_lo, zero(T), one(T))
        ci_hi[h] = clamp(center + q_hi, zero(T), one(T))
    end

    bc, se_arr, ci_lo, ci_hi, n_failed
end

# =============================================================================
# VAR Simulation Helper
# =============================================================================

"""Simulate T_sim observations from a VAR model with burn-in."""
function _simulate_from_var(model::VARModel{T}, T_sim::Int;
                             burn::Int=100,
                             rng::AbstractRNG=Random.default_rng()) where {T}
    n = nvars(model)
    p = model.p
    B = model.B       # (1+n*p) × n
    Σ = model.Sigma
    k_var = size(B, 1)
    T_eff_v = size(model.U, 1)
    dof_factor = T_eff_v > k_var ? T(T_eff_v) / T(T_eff_v - k_var) : one(T)

    L = cholesky(Symmetric(dof_factor .* Σ) + T(1e-10) * I(n)).L

    T_total = T_sim + burn + p
    Y = zeros(T, T_total, n)

    @inbounds for t in (p+1):T_total
        x = zeros(T, 1 + n * p)
        x[1] = one(T)
        for l in 1:p
            for v in 1:n
                x[(l-1)*n + v + 1] = Y[t-l, v]
            end
        end
        noise = L * randn(rng, T, n)
        for v in 1:n
            Y[t, v] = dot(@view(B[:, v]), x) + noise[v]
        end
    end

    Y[(burn+p+1):end, :]
end

# =============================================================================
# Theoretical FEVD from Bivariate VAR
# =============================================================================

"""Compute theoretical FEVD of variable 2 w.r.t. shock 1 from bivariate VAR.

LP-FEVD at horizon `h ∈ 1:H` decomposes the `(h + 1)`-step forecast error `f_{t+h|t-1}`
spanning shock leads `z_{t+h}, ..., z_t` (`i = 0:h`), which matches index `h + 1` in
`_compute_fevd`.
"""
function _var_theoretical_fevd(var_model::VARModel{T}, H::Int) where {T}
    irf_result = irf(var_model, H + 1; method=:cholesky)
    _, props = _compute_fevd(irf_result.values, nvars(var_model), H + 1)

    true_fevd = zeros(T, H)
    for h in 1:H
        true_fevd[h] = props[2, 1, h + 1]
    end
    true_fevd
end

# =============================================================================
# Scalar LP-FEVD Estimators (for bootstrap on bivariate data)
# =============================================================================

"""
Compute reduced-form forecast error `f̂_{t+h|t-1}` on scalar `(z, y)` by projecting
`y[t + h]` onto predetermined controls `[1, z_{t-1..t-L}, y_{t-1..t-L}]` (excluding `z_t`).
"""
function _scalar_reduced_form_fe(z::Vector{T}, y::Vector{T},
                                  h::Int, lags::Int) where {T}
    T_obs = length(z)
    t_start = lags + 1
    t_end = T_obs - h
    T_eff = t_end - t_start + 1
    k = 1 + 2 * lags
    T_eff < max(k + 2, 10) && return T[]

    X = Matrix{T}(undef, T_eff, k)
    Y_h = Vector{T}(undef, T_eff)
    @inbounds for i in 1:T_eff
        t = t_start + i - 1
        Y_h[i] = y[t + h]
        X[i, 1] = one(T)
        for l in 1:lags
            X[i, 1 + l] = z[t - l]
            X[i, 1 + lags + l] = y[t - l]
        end
    end

    XtX_inv = try; robust_inv(X' * X); catch _err; _is_numerical_fallback_error(_err) || rethrow(_err); return T[]; end
    B_rf = XtX_inv * (X' * Y_h)
    return Y_h - X * B_rf
end

"""
Compute LP-FEVD path across horizons `1:H` on bivariate bootstrap data `(z, y)` using
the requested Gorodnichenko & Lee (2019) estimator (`:r2`, `:lp_a`, or `:lp_b`).
"""
function _scalar_lp_fevd_path(z::Vector{T}, y::Vector{T},
                               H::Int, lags::Int, method::Symbol) where {T}
    T_obs = length(z)
    t_start = lags + 1
    vals = zeros(T, H)

    # For :lp_a and :lp_b, precompute scalar LP shock responses β̂_i (i = 0:H)
    beta_sq_cum = zeros(T, H)
    sigma_z_sq = var(z)
    if method !== :r2
        k_lp = 2 + 2 * lags
        acc = zero(T)
        for i in 0:H
            t_end_i = T_obs - i
            T_eff_i = t_end_i - t_start + 1
            beta_i = zero(T)
            if T_eff_i >= max(k_lp + 2, 10)
                X_lp = Matrix{T}(undef, T_eff_i, k_lp)
                Y_i = Vector{T}(undef, T_eff_i)
                @inbounds for row in 1:T_eff_i
                    t = t_start + row - 1
                    Y_i[row] = y[t + i]
                    X_lp[row, 1] = one(T)
                    X_lp[row, 2] = z[t]
                    for l in 1:lags
                        X_lp[row, 2 + l] = z[t - l]
                        X_lp[row, 2 + lags + l] = y[t - l]
                    end
                end
                XtX_inv = try; robust_inv(X_lp' * X_lp); catch _err; _is_numerical_fallback_error(_err) || rethrow(_err); nothing; end
                if XtX_inv !== nothing
                    B_lp = XtX_inv * (X_lp' * Y_i)
                    beta_i = B_lp[2]
                end
            end
            acc += beta_i^2
            if i >= 1
                beta_sq_cum[i] = acc
            end
        end
    end

    for h in 1:H
        f_hat = _scalar_reduced_form_fe(z, y, h, lags)
        isempty(f_hat) && continue
        if method == :r2
            vals[h] = _r2_on_shock_leads(f_hat, z, t_start, h)
        elseif method == :lp_a
            num = beta_sq_cum[h] * sigma_z_sq
            fe_var = var(f_hat)
            vals[h] = fe_var < eps(T) ? zero(T) : clamp(num / fe_var, zero(T), one(T))
        else  # :lp_b
            num = beta_sq_cum[h] * sigma_z_sq
            vtilde_var = _r2_residual_variance(f_hat, z, t_start, h)
            denom = num + vtilde_var
            vals[h] = denom < eps(T) ? zero(T) : clamp(num / denom, zero(T), one(T))
        end
    end
    return vals
end

"""
Compute R²-based FEVD for scalar (z, y) pair at horizon h using reduced-form forecast errors
`f̂_{t+h|t-1}` (excluding contemporaneous `z_t`).
"""
function _scalar_lp_fevd_r2(z::Vector{T}, y::Vector{T},
                              h::Int, lags::Int) where {T}
    f_hat = _scalar_reduced_form_fe(z, y, h, lags)
    isempty(f_hat) && return zero(T)
    return _r2_on_shock_leads(f_hat, z, lags + 1, h)
end
