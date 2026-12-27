# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Direct multi-step LP forecasting.

LP forecasts project the baseline path from the forecast-origin shock value `s_T` and
predetermined controls `controls_T`, and add the causal discrete convolution of the future
shock path `shock_path` with the impulse responses:
    ŷ_{T+h} = α̂_h + β̂_h·s_T + Γ̂_h·controls_T + Σ_{m=0}^{h-1} β̂_m · shock_path[h - m]

CI methods (both `:analytical` and `:bootstrap` represent predictive intervals combining
parameter estimation uncertainty and `h`-step forecast error innovation variance `σ̂_h²`):
- `:analytical` — parameter variance (`x'Vx` + shock-convolution covariance) + residual variance `σ̂_h²`
- `:bootstrap` — parameter-perturbation + empirical residual resampling with percentile CIs
- `:none` — point forecasts only

References:
- Jordà, Ò. (2005). "Estimation and Inference of Impulse Responses by Local Projections."
- Plagborg-Møller, M. & Wolf, C. K. (2021). "Local Projections and VARs Estimate the Same
  Impulse Responses." *Econometrica*, 89(2), 955–980.
"""


# =============================================================================
# LP Forecast from LPModel
# =============================================================================

"""
    forecast(lp::LPModel{T}, shock_path::AbstractVector{<:Real};
             ci_method=:analytical, conf_level=DEFAULT_CI_MACRO, n_boot=500) -> LPForecast{T}

Compute direct multi-step LP forecasts given a shock trajectory `shock_path` of length `H`.

For each horizon `h = 1, ..., H`, the conditional forecast evaluates the estimated LP
projection at forecast origin `t = T_obs` (using `s_T = lp.Y[T_obs, lp.shock_var]` and
predetermined lags `controls_T = [y_{T_obs-1}, ..., y_{T_obs-lags}]`) and adds the causal
convolution of future shocks `shock_path` against the estimated LP impulse responses
`β̂_0, ..., β̂_{h-1}`:
    ŷ_{T+h} = α̂_h + β̂_h·s_T + Γ̂_h·controls_T + Σ_{m=0}^{h-1} β̂_m · shock_path[h - m]
Both `:analytical` and `:bootstrap` standard errors combine parameter estimation uncertainty
and the horizon-`h` forecast error innovation variance `σ̂_h²`.

# Arguments
- `lp`: Estimated LP model
- `shock_path`: Vector of length H with assumed future shock values

# Keyword Arguments
- `ci_method`: `:analytical` (default), `:bootstrap`, or `:none`
- `conf_level`: Confidence level (default: `0.68`, `DEFAULT_CI_MACRO`)
- `n_boot`: Number of bootstrap replications (default: 500)

# Returns
`LPForecast{T}` with point forecasts, CIs, and standard errors.
"""
function forecast(lp::LPModel{T}, shock_path::AbstractVector{<:Real};
                  ci_method::Symbol=:analytical, conf_level::Real=DEFAULT_CI_MACRO,
                  n_boot::Int=500,
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Integer,Nothing}=nothing) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    _validate_conf_level(conf_level)
    H = lp.horizon
    length(shock_path) == H || throw(DimensionMismatch(
        "forecast: shock_path length ($(length(shock_path))) must equal LP horizon H=$H — supply a shock vector of length $H."))
    ci_method ∈ (:analytical, :bootstrap, :none) || throw(ArgumentError(
        "forecast: unknown ci_method :$ci_method — choose :analytical, :bootstrap, or :none."))

    n_response = length(lp.response_vars)
    shock_path_T = T.(shock_path)

    # Build the control vector and origin shock value from the forecast origin t = T_obs
    T_obs = size(lp.Y, 1)
    s_origin = lp.Y[T_obs, lp.shock_var]
    x_controls = _build_forecast_controls(lp)
    ctrl_vars = _lp_control_vars(lp)

    # Point forecasts: baseline (α_h + β_h * s_T + Γ_h * x_controls) + causal convolution Σ_{m=0}^{h-1} β_m s_{h-m}
    forecasts = Matrix{T}(undef, H, n_response)
    var_base = zeros(T, H, n_response)
    var_shock = zeros(T, H, n_response)
    sigma2_resid = zeros(T, H, n_response)
    se_mat = zeros(T, H, n_response)

    need_uncertainty = ci_method !== :none
    Sigma_beta = need_uncertainty ?
        [_lp_shock_irf_covariance(lp.Y, lp.shock_var, H - 1, lp.lags, lp.response_vars,
                                  lp.cov_estimator, j; control_vars=ctrl_vars)
         for j in 1:n_response] :
        Matrix{T}[]

    for h in 1:H
        B_h = lp.B[h + 1]  # h=0 is index 1, h=1 is index 2, etc.
        k = size(B_h, 1)

        # Baseline regressor at origin t = T_obs: [1, s_T, y_{T-1}, ..., y_{T-lags}]
        # Future shocks enter via the causal convolution below.
        x_base = zeros(T, k)
        x_base[1] = one(T)
        x_base[2] = s_origin
        n_ctrl = min(length(x_controls), k - 2)
        if n_ctrl > 0
            x_base[3:(2 + n_ctrl)] = x_controls[1:n_ctrl]
        end

        for j in 1:n_response
            base_val = dot(x_base, @view(B_h[:, j]))
            shock_val = zero(T)
            @inbounds for m in 0:(h - 1)
                shock_val += lp.B[m + 1][2, j] * shock_path_T[h - m]
            end
            forecasts[h, j] = base_val + shock_val
        end

        if need_uncertainty
            V_h = lp.vcov[h + 1]
            U_h = lp.residuals[h + 1]
            T_h = size(U_h, 1)
            dof_h = T_h > k ? (T_h - k) : max(T_h - 1, 1)
            s_rev = T[shock_path_T[h - m] for m in 0:(h - 1)]

            for j in 1:n_response
                idx_start = (j - 1) * k
                vb = zero(T)
                @inbounds for a in 1:k, b in 1:k
                    vb += x_base[a] * V_h[idx_start + a, idx_start + b] * x_base[b]
                end
                var_base[h, j] = max(vb, zero(T))

                S_sub = @view Sigma_beta[j][1:h, 1:h]
                vs = dot(s_rev, S_sub * s_rev)
                var_shock[h, j] = max(vs, zero(T))

                u_j = @view U_h[:, j]
                u_mean = mean(u_j)
                sigma2_resid[h, j] = sum(abs2, u_j .- u_mean) / T(dof_h)

                se_mat[h, j] = sqrt(max(var_base[h, j] + var_shock[h, j] + sigma2_resid[h, j], zero(T)))
            end
        end
    end

    # Compute CIs
    ci_lower, ci_upper = _forecast_ci(forecasts, se_mat, T(conf_level), ci_method)

    if ci_method == :bootstrap
        ci_lower, ci_upper, se_mat = _lp_forecast_bootstrap(
            lp, shock_path_T, forecasts, var_base, Sigma_beta, n_boot, T(conf_level), rng)
    end

    LPForecast(forecasts, ci_lower, ci_upper, se_mat, H,
               lp.response_vars, lp.shock_var, shock_path_T, T(conf_level), ci_method,
               lp.varnames, lp.dates === nothing ? nothing : copy(lp.dates))
end

"""Build the control vector from LP model's last observations.

The LP equation `y_{t+h} = α + β·shock_t + Γ·[y_{t-1}, …, y_{t-lags}] + ε` conditions on
the lags *predetermined at the forecast origin* `t = T_obs`. The lag-1 block is therefore
`y_{T_obs-1}` (not `y_{T_obs}`); with this alignment the h=0 forecast reproduces the last
in-sample fitted value.
"""
function _build_forecast_controls(lp::LPModel{T}) where {T<:AbstractFloat}
    Y = lp.Y
    T_obs, _ = size(Y)
    ctrl_cols = _lp_control_vars(lp)
    controls = T[]
    for lag in 1:lp.lags
        t = T_obs - lag                        # origin is T_obs; lag-1 ⇒ y_{T_obs-1}
        if t >= 1
            append!(controls, @view(Y[t, ctrl_cols]))
        else
            append!(controls, zeros(T, length(ctrl_cols)))
        end
    end
    controls
end

"""Compute forecast CIs from SEs using normal quantiles."""
function _forecast_ci(forecasts::Matrix{T}, se::Matrix{T}, conf_level::T,
                      ci_method::Symbol) where {T<:AbstractFloat}
    if ci_method == :none
        return copy(forecasts), copy(forecasts)
    end
    z = T(quantile(Normal(), 1 - (1 - conf_level) / 2))
    ci_lower = forecasts .- z .* se
    ci_upper = forecasts .+ z .* se
    ci_lower, ci_upper
end

"""Symmetric PSD square-root factor `L` such that `L * L' ≈ S` (safe for semidefinite `S`)."""
function _psd_sqrt_factor(S::AbstractMatrix{T}) where {T<:AbstractFloat}
    F = eigen(Symmetric((S + S') / 2))
    Matrix{T}(F.vectors * Diagonal(sqrt.(max.(F.values, zero(T)))))
end

"""Predictive bootstrap CIs for LP forecasts combining parameter uncertainty and residual resampling."""
function _lp_forecast_bootstrap(lp::LPModel{T}, shock_path::Vector{T},
                                 forecasts::Matrix{T},
                                 var_base::Matrix{T},
                                 Sigma_beta::Vector{Matrix{T}},
                                 n_boot::Int, conf_level::T,
                                 rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    H = lp.horizon
    n_response = length(lp.response_vars)
    boot_forecasts = zeros(T, n_boot, H, n_response)
    boot_seeds = rand(rng, UInt64, n_boot)

    # Precompute PSD factors for cross-horizon β̂ parameter uncertainty and DOF-scaled centered residuals
    L_beta = [_psd_sqrt_factor(Sigma_beta[j]) for j in 1:n_response]
    sd_base = sqrt.(max.(var_base, zero(T)))
    U_cent = Vector{Matrix{T}}(undef, H)
    for h in 1:H
        U_h = lp.residuals[h + 1]
        T_h = size(U_h, 1)
        k = size(lp.B[h + 1], 1)
        dof_scale = T_h > k ? sqrt(T(T_h) / T(T_h - k)) : one(T)
        U_cent[h] = (U_h .- mean(U_h; dims=1)) .* dof_scale
    end

    _parallel_for(n_boot) do b
        local_rng = Random.Xoshiro(boot_seeds[b])
        # Draw coherent cross-horizon impulse-response parameter perturbations per response
        delta_beta = [L_beta[j] * randn(local_rng, T, H) for j in 1:n_response]
        for h in 1:H
            Uh = U_cent[h]
            resid_idx = rand(local_rng, 1:size(Uh, 1))
            @inbounds for j in 1:n_response
                shock_err = zero(T)
                db_j = delta_beta[j]
                for m in 0:(h - 1)
                    shock_err += db_j[m + 1] * shock_path[h - m]
                end
                base_err = sd_base[h, j] * randn(local_rng, T)
                boot_forecasts[b, h, j] = forecasts[h, j] + base_err + shock_err + Uh[resid_idx, j]
            end
        end
    end

    alpha = (1 - conf_level) / 2
    ci_lower = Matrix{T}(undef, H, n_response)
    ci_upper = Matrix{T}(undef, H, n_response)
    se_mat = Matrix{T}(undef, H, n_response)

    @inbounds for h in 1:H, j in 1:n_response
        d = @view boot_forecasts[:, h, j]
        ci_lower[h, j] = quantile(d, alpha)
        ci_upper[h, j] = quantile(d, 1 - alpha)
        se_mat[h, j] = std(d)
    end

    ci_lower, ci_upper, se_mat
end

# =============================================================================
# LP Forecast from StructuralLP
# =============================================================================

"""
    forecast(slp::StructuralLP{T}, shock_idx::Int, shock_path::AbstractVector{<:Real};
             ci_method=:analytical, conf_level=DEFAULT_CI_MACRO, n_boot=500) -> LPForecast{T}

Compute direct multi-step forecast from a structural LP model using a specific
orthogonalized shock.

# Arguments
- `slp`: Structural LP model
- `shock_idx`: Index of the structural shock to use (1:n)
- `shock_path`: Vector of length H with assumed shock values

# Keyword Arguments
- `ci_method`: `:analytical` (default), `:bootstrap`, or `:none`
- `conf_level`: Confidence level (default: `0.68`, `DEFAULT_CI_MACRO`)
- `n_boot`: Number of bootstrap replications (default: 500)
"""
function forecast(slp::StructuralLP{T}, shock_idx::Int,
                  shock_path::AbstractVector{<:Real};
                  ci_method::Symbol=:analytical, conf_level::Real=DEFAULT_CI_MACRO,
                  n_boot::Int=500,
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Integer,Nothing}=nothing) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    _validate_conf_level(conf_level)
    n = nvars(slp)
    1 <= shock_idx <= n || throw(ArgumentError(
        "forecast: shock_idx=$shock_idx is out of bounds for $n structural shocks — choose an index in 1:$n."))

    lp_model = slp.lp_models[shock_idx]
    fc = forecast(lp_model, shock_path; ci_method=ci_method, conf_level=conf_level,
                  n_boot=n_boot, rng=rng)
    # Remap internal augmented-matrix indices (shock=1, responses=2:n+1) back to the
    # original data space so report/show label user variables, not internal cols (#531).
    orig_varnames = slp.var_model.varnames
    mapped_names = copy(orig_varnames)
    n_needed = max(n, shock_idx)
    if length(mapped_names) < n_needed
        append!(mapped_names, ["y$i" for i in (length(mapped_names)+1):n_needed])
    end
    # Keep a user-supplied shock name (structural_lp(...; shock_names=...)) as the
    # shock label rather than overwriting it with the variable name in that slot;
    # the default labels ("ε<k>" or the variable name itself) map to the variable.
    shock_label = lp_model.varnames[1]
    shock_pos = if shock_label == "ε$shock_idx" || shock_label == mapped_names[shock_idx]
        shock_idx
    else
        push!(mapped_names, shock_label)
        length(mapped_names)
    end
    fc_dates = slp.dates !== nothing ? copy(slp.dates) :
               (fc.dates === nothing ? nothing : copy(fc.dates))
    LPForecast(fc.forecast, fc.ci_lower, fc.ci_upper, fc.se, fc.horizon,
               collect(1:n), shock_pos, fc.shock_path, fc.conf_level, fc.ci_method,
               mapped_names, fc_dates)
end
