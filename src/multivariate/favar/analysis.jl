# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
IRF, FEVD, and Historical Decomposition dispatch for FAVAR via VAR conversion,
plus panel-wide IRF and forecast mapping through factor loadings.

All structural analysis methods work automatically through `to_var()`,
following the same pattern as VECM delegation (see `vecm/analysis.jl`).
"""

# =============================================================================
# Structural Analysis Delegation (via to_var)
# =============================================================================

"""
    irf(favar::FAVARModel, horizon; space=:factor, kwargs...) -> ImpulseResponse
    irf(favar::FAVARModel, irf_result::ImpulseResponse) -> ImpulseResponse

Compute IRFs for a FAVAR by converting to VAR representation.
Pass `space=:panel` to project responses to all `N` panel variables via the factor loadings.
"""
function irf(favar::FAVARModel{T}, horizon::Int; space::Symbol=:factor, kwargs...) where {T}
    validate_option(space, "space", (:factor, :panel))
    res = irf(to_var(favar), horizon; kwargs...)
    space === :panel ? _favar_panel_irf(favar, res) : res
end

irf(favar::FAVARModel{T}, irf_result::ImpulseResponse{T}) where {T} =
    _favar_panel_irf(favar, irf_result)

"""
    fevd(favar::FAVARModel, horizon; kwargs...) -> FEVD

Compute FEVD for a FAVAR by converting to VAR representation.
"""
function fevd(favar::FAVARModel{T}, horizon::Int; kwargs...) where {T}
    fevd(to_var(favar), horizon; kwargs...)
end

"""
    historical_decomposition(favar::FAVARModel, horizon; kwargs...) -> HistoricalDecomposition

Compute historical decomposition for a FAVAR by converting to VAR representation.
"""
function historical_decomposition(favar::FAVARModel{T}, horizon::Int=effective_nobs(favar); kwargs...) where {T}
    historical_decomposition(to_var(favar), horizon; kwargs...)
end

# =============================================================================
# Bayesian FAVAR Structural Analysis (via BVARPosterior delegation)
# =============================================================================

"""
    _to_bvar_posterior(bfavar::BayesianFAVAR) -> BVARPosterior

Convert a BayesianFAVAR to a BVARPosterior for delegation to existing
Bayesian structural analysis methods (IRF, FEVD, HD).
"""
function _to_bvar_posterior(bfavar::BayesianFAVARPosterior{T}) where {T}
    BVARPosterior{T}(
        bfavar.B_draws,
        bfavar.Sigma_draws,
        size(bfavar.B_draws, 1),   # n_draws
        bfavar.p,
        bfavar.n,
        bfavar.data,
        :diffuse,                   # prior (placeholder)
        :gibbs,                     # sampler
        bfavar.varnames;
        dates=bfavar.dates === nothing ? nothing : copy(bfavar.dates)
    )
end

"""
    irf(bfavar::BayesianFAVARPosterior, horizon; space=:factor, kwargs...) -> BayesianImpulseResponse
    irf(bfavar::BayesianFAVARPosterior, irf_result::BayesianImpulseResponse) -> BayesianImpulseResponse

Compute Bayesian IRFs for a Bayesian FAVAR by converting to BVARPosterior
and delegating to the existing Bayesian IRF infrastructure.
Pass `space=:panel` to map responses to all `N` panel variables via posterior loadings.
"""
function irf(bfavar::BayesianFAVARPosterior{T}, horizon::Int;
             space::Symbol=:factor,
             central::Union{Nothing,Symbol}=nothing,
             point_estimate::Union{Nothing,Symbol}=nothing,
             kwargs...) where {T}
    validate_option(space, "space", (:factor, :panel))
    est_central = if point_estimate === nothing && central === nothing
        space === :panel ? :median : :mean
    elseif point_estimate === nothing
        _resolve_bvar_central(:mean, central)
    elseif central === nothing
        _resolve_bvar_central(point_estimate, nothing)
    else
        point_estimate === central || throw(ArgumentError(
            "Conflicting central=:$central and point_estimate=:$point_estimate; pass only one."))
        _resolve_bvar_central(point_estimate, central)
    end
    res = irf(_to_bvar_posterior(bfavar), horizon; central=est_central, kwargs...)
    space === :panel ? _favar_panel_irf(bfavar, res; central=est_central) : res
end

irf(bfavar::BayesianFAVARPosterior{T}, irf_result::BayesianImpulseResponse{T};
    central::Symbol=:median) where {T} =
    _favar_panel_irf(bfavar, irf_result; central=central)

"""
    fevd(bfavar::BayesianFAVARPosterior, horizon; kwargs...) -> BayesianFEVD

Compute Bayesian FEVD for a Bayesian FAVAR.
"""
function fevd(bfavar::BayesianFAVARPosterior{T}, horizon::Int; kwargs...) where {T}
    fevd(_to_bvar_posterior(bfavar), horizon; kwargs...)
end

"""
    historical_decomposition(bfavar::BayesianFAVARPosterior; kwargs...) -> BayesianHistoricalDecomposition

Compute Bayesian historical decomposition for a Bayesian FAVAR.
"""
function historical_decomposition(bfavar::BayesianFAVARPosterior{T}, horizon::Int=0; kwargs...) where {T}
    historical_decomposition(_to_bvar_posterior(bfavar), horizon; kwargs...)
end

# =============================================================================
# Panel-Wide IRF Mapping
# =============================================================================

"""
    favar_panel_irf(favar::FAVARModel, irf_result::ImpulseResponse) -> ImpulseResponse

Map factor-space IRFs to all N panel variables using the factor loadings.

For each panel variable i and shock j:
    panel_irf[h, i, j] = sum_k Lambda[i, k] * irf_result.values[h, k, j]

where Lambda is the N x r loading matrix from PCA.

Key variables (those in `Y_key_indices`) use their direct VAR IRF responses
instead of the factor mapping, providing exact impulse responses for the
variables that enter the FAVAR directly.

# Arguments
- `favar`: Estimated FAVAR model
- `irf_result`: IRF computed on the FAVAR's augmented VAR system

# Returns
`ImpulseResponse{T}` with N panel variables as the response dimension.

# Examples
```julia
favar = estimate_favar(X, [1, 5], 3, 2)
irf_aug = irf(favar, 20)             # IRF in factor space (r + n_key vars)
irf_panel = favar_panel_irf(favar, irf_aug)  # IRF for all N panel vars
```
"""
function _favar_panel_irf(favar::FAVARModel{T}, irf_result::ImpulseResponse{T}) where {T}
    r = favar.n_factors
    n_key = favar.n_key
    N = size(favar.X_panel, 2)
    n_aug = r + n_key  # number of VAR variables
    H = irf_result.horizon
    Lambda = favar.loadings  # N x r
    Lambda_y = favar.Lambda_y

    # Validate dimensions
    n_shocks = size(irf_result.values, 3)
    n_shocks == n_aug || throw(ArgumentError(
        "IRF has $n_shocks shocks but FAVAR has $n_aug VAR variables"))

    # Raw panel standard deviations to map standardized loadings back to original X_panel units
    σ_X = max.(vec(std(favar.X_panel; dims=1)), T(1e-10))
    Lambda_raw = Lambda .* σ_X       # N x r in original panel units
    Lambda_y_raw = Lambda_y .* σ_X   # N x n_key in original panel units

    # Map factor IRFs to panel variables (point estimate, original panel units)
    panel_values = zeros(T, H, N, n_shocks)
    for h in 1:H, j in 1:n_shocks
        factor_irfs_h = @view irf_result.values[h, 1:r, j]
        y_irfs_h = @view irf_result.values[h, (r + 1):(r + n_key), j]
        panel_values[h, :, j] = Lambda_raw * factor_irfs_h + Lambda_y_raw * y_irfs_h
    end
    _favar_override_key_irf!(panel_values, irf_result.values, favar.Y_key_indices, r, N)

    # Confidence intervals: push DRAWS through Λ_raw and take quantiles in panel space (#524).
    # Never map interval endpoints — a linear map with negative loadings inverts bounds.
    has_ci = irf_result.ci_type != :none
    panel_draws = nothing
    if has_ci && irf_result._draws !== nothing
        draws = irf_result._draws  # (reps, H, n_aug, n_shocks)
        n_reps = size(draws, 1)
        panel_draws = zeros(T, n_reps, H, N, n_shocks)
        _parallel_for(n_reps; threaded=(n_reps >= 32)) do rep
            for h in 1:H, j in 1:n_shocks
                factor_d = @view draws[rep, h, 1:r, j]
                y_d = @view draws[rep, h, (r + 1):(r + n_key), j]
                panel_draws[rep, h, :, j] = Lambda_raw * factor_d + Lambda_y_raw * y_d
            end
        end
        _favar_override_key_draws!(panel_draws, draws, favar.Y_key_indices, r, N)
        alpha = (one(T) - irf_result._conf_level) / 2
        panel_ci_lower = zeros(T, H, N, n_shocks)
        panel_ci_upper = zeros(T, H, N, n_shocks)
        w = _get_irf_weights(irf_result)
        use_w = w !== nothing && length(w) == n_reps
        is_set_id = irf_result.ci_type === :identified_set
        @inbounds for h in 1:H, v in 1:N, s in 1:n_shocks
            d = @view panel_draws[:, h, v, s]
            if use_w
                panel_ci_lower[h, v, s] = _weighted_quantile(d, w, alpha)
                panel_ci_upper[h, v, s] = _weighted_quantile(d, w, one(T) - alpha)
                is_set_id && (panel_values[h, v, s] = _weighted_quantile(d, w, T(0.5)))
            else
                panel_ci_lower[h, v, s] = quantile(d, alpha)
                panel_ci_upper[h, v, s] = quantile(d, one(T) - alpha)
                is_set_id && (panel_values[h, v, s] = quantile(d, T(0.5)))
            end
        end
        is_set_id && _favar_override_key_irf!(panel_values, irf_result.values, favar.Y_key_indices, r, N)
    elseif has_ci
        # Sign-aware quadrature propagation when raw draws are unavailable (prevents
        # zero-width cancellation when loadings on different components have opposite signs).
        Lambda_aug_raw = hcat(Lambda_raw, Lambda_y_raw)  # N x n_aug
        panel_ci_lower = zeros(T, H, N, n_shocks)
        panel_ci_upper = zeros(T, H, N, n_shocks)
        for h in 1:H, j in 1:n_shocks
            vals_h = @view irf_result.values[h, :, j]
            lo_h = @view irf_result.ci_lower[h, :, j]
            hi_h = @view irf_result.ci_upper[h, :, j]
            @inbounds for i in 1:N
                s_lo2 = zero(T)
                s_hi2 = zero(T)
                for k in 1:n_aug
                    lik = Lambda_aug_raw[i, k]
                    dl = max(vals_h[k] - lo_h[k], zero(T))
                    du = max(hi_h[k] - vals_h[k], zero(T))
                    if lik >= zero(T)
                        s_lo2 += (lik * dl)^2
                        s_hi2 += (lik * du)^2
                    else
                        s_lo2 += (lik * du)^2
                        s_hi2 += (lik * dl)^2
                    end
                end
                panel_ci_lower[h, i, j] = panel_values[h, i, j] - sqrt(s_lo2)
                panel_ci_upper[h, i, j] = panel_values[h, i, j] + sqrt(s_hi2)
            end
        end
        _favar_override_key_irf!(panel_ci_lower, irf_result.ci_lower, favar.Y_key_indices, r, N)
        _favar_override_key_irf!(panel_ci_upper, irf_result.ci_upper, favar.Y_key_indices, r, N)
    else
        panel_ci_lower = zeros(T, H, N, n_shocks)
        panel_ci_upper = zeros(T, H, N, n_shocks)
    end

    irf_w = _get_irf_weights(irf_result)
    ImpulseResponse{T}(
        panel_values,
        panel_ci_lower,
        panel_ci_upper,
        H,
        copy(favar.panel_varnames),
        irf_result.shocks,
        irf_result.ci_type,
        panel_draws,
        irf_result._conf_level;
        _weights=irf_w === nothing ? nothing : copy(irf_w),
        manifest=irf_result.manifest
    )
end

"""Override key-variable slices of a panel (H × N × n_shocks) array with direct VAR values."""
function _favar_override_key_irf!(panel::AbstractArray{T,3}, src::AbstractArray{T,3},
                                  key_indices::Vector{Int}, r::Int, N::Int) where {T}
    isempty(key_indices) && return panel
    H = size(panel, 1)
    n_shocks = size(panel, 3)
    for (k_idx, panel_idx) in enumerate(key_indices)
        (1 <= panel_idx <= N) || continue
        var_idx = r + k_idx
        for h in 1:H, j in 1:n_shocks
            panel[h, panel_idx, j] = src[h, var_idx, j]
        end
    end
    panel
end

"""Override key-variable slices of a draws array (reps × H × N × n_shocks)."""
function _favar_override_key_draws!(panel::AbstractArray{T,4}, src::AbstractArray{T,4},
                                    key_indices::Vector{Int}, r::Int, N::Int) where {T}
    isempty(key_indices) && return panel
    n_reps, H = size(panel, 1), size(panel, 2)
    n_shocks = size(panel, 4)
    for (k_idx, panel_idx) in enumerate(key_indices)
        (1 <= panel_idx <= N) || continue
        var_idx = r + k_idx
        for rep in 1:n_reps, h in 1:H, j in 1:n_shocks
            panel[rep, h, panel_idx, j] = src[rep, h, var_idx, j]
        end
    end
    panel
end

"""
    favar_panel_irf(bfavar::BayesianFAVAR, irf_result::BayesianImpulseResponse) -> BayesianImpulseResponse

Map Bayesian factor-space IRFs to all N panel variables using posterior mean loadings.

For each panel variable i and shock j:
    panel_irf[h, i, j] = Λ[i,:]·factor_irf[h,:,j] + Λ_y[i,:]·y_irf[h,:,j]

Since the #528 fix the Gibbs measurement equation is BBE (2005) eq. 3,
`X = F Λ' + Y_key Λ_y' + e`, so the factors are purged of the key variables' own
variation and the direct channel `Λ_y · y_irf` must be added back — omitting it
would understate the response of `Y_key`-loading panel series. (Before #528 the
factors absorbed the entire `Y_key` co-movement and adding `Λ_y` would have
double-counted, which was the original #525 resolution; the model changed.)

Key variables use their direct VAR IRF responses. When raw posterior draws are available
on `irf_result`, they are pushed through the loadings and quantiles are recomputed in
panel space (#524) — never map quantile endpoints through Λ.

# Arguments
- `bfavar`: Estimated Bayesian FAVAR model
- `irf_result`: Bayesian IRF computed on the FAVAR's augmented VAR system

# Returns
`BayesianImpulseResponse{T}` with N panel variables as the response dimension.
"""
function _favar_panel_irf(bfavar::BayesianFAVARPosterior{T},
                          irf_result::BayesianImpulseResponse{T};
                          central::Symbol=:median) where {T}
    central in (:mean, :median) || throw(ArgumentError(
        "central must be :mean or :median, got :$central"))
    r = bfavar.n_factors
    n_key = bfavar.n_key
    N = size(bfavar.X_panel, 2)
    n_aug = r + n_key
    H = irf_result.horizon
    n_q = length(irf_result.quantile_levels)

    # Raw panel standard deviations to unstandardize back to original X_panel units
    σ_X = max.(vec(std(bfavar.X_panel; dims=1)), T(1e-10))

    # Posterior mean loadings in original panel units (used for point estimate / fallback)
    Lambda_raw = dropdims(mean(bfavar.loadings_draws, dims=1), dims=1) .* σ_X       # N x r
    Lambda_y_raw = dropdims(mean(bfavar.lambda_y_draws, dims=1), dims=1) .* σ_X     # N x n_key

    # Validate dimensions
    n_shocks = size(irf_result.point_estimate, 3)
    n_shocks == n_aug || throw(ArgumentError(
        "IRF has $n_shocks shocks but Bayesian FAVAR has $n_aug VAR variables"))

    # Map point estimate through posterior mean loadings in original panel units
    panel_pe = zeros(T, H, N, n_shocks)
    for h in 1:H, j in 1:n_shocks
        factor_irfs_h = @view irf_result.point_estimate[h, 1:r, j]
        y_irfs_h = @view irf_result.point_estimate[h, (r+1):n_aug, j]
        panel_pe[h, :, j] = Lambda_raw * factor_irfs_h + Lambda_y_raw * y_irfs_h
    end
    _favar_override_key_irf!(panel_pe, irf_result.point_estimate, bfavar.Y_key_indices, r, N)

    panel_draws = nothing
    panel_q = zeros(T, H, N, n_shocks, n_q)
    out_weights = nothing
    out_draw_indices = nothing
    if irf_result._draws !== nothing
        # Push each IRF draw through its EXACT originating posterior loading draw (B8):
        # uses `irf_result._draw_indices[rep]` whenever available so dropped non-stationary /
        # unidentified draws or multi-rotation ARRW draws stay aligned with their MCMC state.
        draws = irf_result._draws  # (samples, H, n_aug, n_shocks)
        n_reps = size(draws, 1)
        n_load = size(bfavar.loadings_draws, 1)
        didx = irf_result._draw_indices
        use_didx = didx !== nothing && length(didx) == n_reps
        out_draw_indices = use_didx ? copy(didx) : nothing
        panel_draws = zeros(T, n_reps, H, N, n_shocks)
        _parallel_for(n_reps; threaded=(n_reps >= 32)) do rep
            d_idx = use_didx ? clamp(didx[rep], 1, n_load) : mod1(rep, n_load)
            L_d = @view bfavar.loadings_draws[d_idx, :, :]
            Ly_d = @view bfavar.lambda_y_draws[d_idx, :, :]
            for h in 1:H, j in 1:n_shocks
                factor_d = @view draws[rep, h, 1:r, j]
                y_d = @view draws[rep, h, (r+1):n_aug, j]
                panel_draws[rep, h, :, j] = σ_X .* (L_d * factor_d + Ly_d * y_d)
            end
        end
        _favar_override_key_draws!(panel_draws, draws, bfavar.Y_key_indices, r, N)

        w = _get_irf_weights(irf_result)
        use_w = w !== nothing && length(w) == n_reps
        w_norm = if use_w
            ws = sum(w)
            (ws > zero(T) && isfinite(ws)) ? Vector{T}(w ./ ws) : fill(one(T) / T(n_reps), n_reps)
        else
            nothing
        end
        out_weights = w_norm === nothing ? nothing : copy(w_norm)

        @inbounds for h in 1:H, v in 1:N, s in 1:n_shocks
            d = @view panel_draws[:, h, v, s]
            if use_w
                panel_pe[h, v, s] = central === :median ?
                    _weighted_quantile(d, w_norm, T(0.5)) : sum(w_norm .* d)
                for qi in 1:n_q
                    panel_q[h, v, s, qi] = _weighted_quantile(d, w_norm, irf_result.quantile_levels[qi])
                end
            else
                panel_pe[h, v, s] = central === :median ? median(d) : mean(d)
                for qi in 1:n_q
                    panel_q[h, v, s, qi] = quantile(d, irf_result.quantile_levels[qi])
                end
            end
        end
        _favar_override_key_irf!(panel_pe, irf_result.point_estimate, bfavar.Y_key_indices, r, N)
    else
        # Fallback: map quantiles in original panel units then sort across all n_q levels
        for qi in 1:n_q, h in 1:H, j in 1:n_shocks
            factor_q_h = @view irf_result.quantiles[h, 1:r, j, qi]
            y_q_h = @view irf_result.quantiles[h, (r+1):n_aug, j, qi]
            panel_q[h, :, j, qi] = Lambda_raw * factor_q_h + Lambda_y_raw * y_q_h
        end
        if !isempty(bfavar.Y_key_indices)
            for (k_idx, panel_idx) in enumerate(bfavar.Y_key_indices)
                (1 <= panel_idx <= N) || continue
                var_idx = r + k_idx
                for h in 1:H, j in 1:n_shocks, qi in 1:n_q
                    panel_q[h, panel_idx, j, qi] = irf_result.quantiles[h, var_idx, j, qi]
                end
            end
        end
        if n_q >= 2
            @inbounds for h in 1:H, v in 1:N, s in 1:n_shocks
                sort!(@view panel_q[h, v, s, :])
            end
        end
    end

    BayesianImpulseResponse{T}(
        panel_q,
        panel_pe,
        H,
        copy(bfavar.panel_varnames),
        irf_result.shocks,
        irf_result.quantile_levels,
        panel_draws,
        irf_result.n_requested,
        irf_result.n_effective,
        irf_result.n_failed;
        _weights=out_weights,
        _draw_indices=out_draw_indices
    )
end

# =============================================================================
# Panel-Wide Forecast Mapping
# =============================================================================

"""
    favar_panel_forecast(favar::FAVARModel, fc::VARForecast) -> VARForecast

Map factor-space forecasts to all N panel variables using the factor loadings.

Key variables use their direct VAR forecast; other variables are mapped
through Lambda * F_forecast.

# Arguments
- `favar`: Estimated FAVAR model
- `fc`: Forecast from the augmented VAR (via `forecast(favar, h)`)

# Returns
`VARForecast{T}` with N panel variable forecasts.
"""
function _favar_panel_forecast(favar::FAVARModel{T}, fc::VARForecast{T}) where {T}
    r = favar.n_factors
    n_key = favar.n_key
    N = size(favar.X_panel, 2)
    h = fc.horizon
    Lambda = favar.loadings  # N x r (standardized panel units)
    Lambda_y = favar.Lambda_y

    # Unstandardization parameters and sample means of [F_tilde, Y_key] so that
    # X_fc = μ_X + σ_X .* (Λ (F_fc - F̄) + Λ_y (Y_fc - Ȳ)) recovers original panel units
    # without permanent +Λ_y Ȳ drift.
    μ_X = vec(mean(favar.X_panel; dims=1))
    σ_X = max.(vec(std(favar.X_panel; dims=1)), T(1e-10))
    F_mean = vec(mean(@view(favar.Y[:, 1:r]); dims=1))
    Y_mean = vec(mean(@view(favar.Y[:, (r + 1):(r + n_key)]); dims=1))
    Lambda_raw = Lambda .* σ_X
    Lambda_y_raw = Lambda_y .* σ_X

    # Map factor forecasts to panel in original raw panel units (point)
    panel_fc = zeros(T, h, N)
    for step in 1:h
        factor_fc = @view(fc.forecast[step, 1:r]) .- F_mean
        y_fc = @view(fc.forecast[step, (r + 1):(r + n_key)]) .- Y_mean
        panel_fc[step, :] = μ_X .+ Lambda_raw * factor_fc .+ Lambda_y_raw * y_fc
    end

    # CI: push bootstrap draws through raw panel map when available (#524); else analytic MSE.
    panel_lo = zeros(T, h, N)
    panel_hi = zeros(T, h, N)
    panel_draws = nothing
    if fc.ci_method != :none && fc._draws !== nothing
        draws = fc._draws  # (reps, h, n_aug)
        n_reps = size(draws, 1)
        panel_draws = zeros(T, n_reps, h, N)
        _parallel_for(n_reps; threaded=(n_reps >= 32)) do rep
            for step in 1:h
                factor_d = @view(draws[rep, step, 1:r]) .- F_mean
                y_d = @view(draws[rep, step, (r + 1):(r + n_key)]) .- Y_mean
                panel_draws[rep, step, :] = μ_X .+ Lambda_raw * factor_d .+ Lambda_y_raw * y_d
            end
        end
        # Override key variables with direct forecast draws
        if !isempty(favar.Y_key_indices)
            for (k_idx, panel_idx) in enumerate(favar.Y_key_indices)
                (1 <= panel_idx <= N) || continue
                var_idx = r + k_idx
                for rep in 1:n_reps, step in 1:h
                    panel_draws[rep, step, panel_idx] = draws[rep, step, var_idx]
                end
            end
        end
        alpha = (one(T) - fc.conf_level) / 2
        @inbounds for step in 1:h, j in 1:N
            d = @view panel_draws[:, step, j]
            panel_lo[step, j] = quantile(d, alpha)
            panel_hi[step, j] = quantile(d, one(T) - alpha)
        end
    elseif fc.ci_method != :none
        # Analytic panel bands in original raw panel units (#524):
        #   Var(x̂_i(h)) = [Λ_aug_raw · MSE(h) · Λ_aug_raw']_{ii}
        n_aug = r + n_key
        A = extract_ar_coefficients(favar.B, n_aug, favar.p)
        Phi = Vector{Matrix{T}}(undef, h)
        Phi[1] = Matrix{T}(I, n_aug, n_aug)
        for i in 1:(h - 1)
            acc = zeros(T, n_aug, n_aug)
            for j in 1:min(i, favar.p)
                acc .+= Phi[i - j + 1] * A[j]
            end
            Phi[i + 1] = acc
        end
        Lambda_aug_raw = hcat(Lambda_raw, Lambda_y_raw)  # N × n_aug in raw panel units
        z = T(quantile(Normal(), 1 - (1 - fc.conf_level) / 2))
        mse = zeros(T, n_aug, n_aug)
        for step in 1:h
            mse .+= Phi[step] * favar.Sigma * Phi[step]'
            pv = Lambda_aug_raw * mse * Lambda_aug_raw'
            for j in 1:N
                se = sqrt(max(pv[j, j], zero(T)))
                panel_lo[step, j] = panel_fc[step, j] - z * se
                panel_hi[step, j] = panel_fc[step, j] + z * se
            end
        end
    end

    # Override key variables with direct forecasts (point + CI when no draws path)
    if !isempty(favar.Y_key_indices)
        for (k_idx, panel_idx) in enumerate(favar.Y_key_indices)
            (1 <= panel_idx <= N) || continue
            var_idx = r + k_idx
            for step in 1:h
                panel_fc[step, panel_idx] = fc.forecast[step, var_idx]
                if fc.ci_method != :none && fc._draws === nothing
                    panel_lo[step, panel_idx] = fc.ci_lower[step, var_idx]
                    panel_hi[step, panel_idx] = fc.ci_upper[step, var_idx]
                end
            end
        end
    end

    VARForecast{T}(
        panel_fc,
        panel_lo,
        panel_hi,
        h,
        fc.ci_method,
        fc.conf_level,
        copy(favar.panel_varnames),
        panel_draws,
        fc.dates === nothing ? nothing : copy(fc.dates)
    )
end

# =============================================================================
# Structural DFM — IRF and FEVD Dispatch
# =============================================================================

"""Effective standardization flag for a StructuralDFM (honoring estimation override)."""
@inline function _sdfm_is_standardized(sdfm::StructuralDFM)
    m = sdfm.manifest
    (m !== nothing && haskey(m.settings, "standardized")) ? Bool(m.settings["standardized"]) : sdfm.gdfm.standardized
end

"""Reject identification-method keywords: the rotation is fixed at estimation (#697 / SDFM-01)."""
function _reject_sdfm_ident_kwargs(kwargs, fn::AbstractString)
    isempty(kwargs) && return nothing
    k = first(keys(kwargs))
    if k === :method || k === :check_func || k === :narrative_check
        throw(ArgumentError("$fn does not accept `$k`; identification is fixed at estimation"))
    end
    throw(ArgumentError("$fn does not accept `$k`"))
end

"""
    irf(sdfm::StructuralDFM, horizon; space=:panel, point=:auto, ci_method=:none,
        n_boot=200, conf_level=DEFAULT_CI_MACRO, bootstrap=:iid, block_length=0,
        wild_dist=:rademacher, stationary_only=false, rng=Random.default_rng(),
        seed=nothing) -> ImpulseResponse
    irf(sdfm::StructuralDFM, irf_result::ImpulseResponse) -> ImpulseResponse

Panel-wide (`space=:panel`, default) or factor-space (`space=:factor`) structural IRFs
from a Structural DFM, computed on demand for the requested horizon from the stored
rotation `Q` and time-domain loadings.

Identification is fixed at estimation — `method` / `check_func` / `narrative_check`
are rejected.

# Arguments
- `sdfm::StructuralDFM{T}`: Estimated structural dynamic factor model.
- `horizon::Int`: Maximum impulse response horizon.

# Keyword Arguments
- `space::Symbol=:panel`: Target response space (`:panel` for all observables or `:factor` for latent factors).
- `point::Symbol=:auto`: Point summary rule when `sdfm.identified_set` is populated (`:auto` uses the identified-set summary; `:first` uses the first accepted rotation).
- `ci_method::Symbol=:none`: Confidence interval method (`:none` or `:bootstrap`, panel space only).
- `n_boot::Int=200`: Number of bootstrap replications when `ci_method=:bootstrap`.
- `conf_level::Real=DEFAULT_CI_MACRO`: Nominal confidence level (default `0.68`).
- `bootstrap::Symbol=:iid`: Residual bootstrap scheme (`:iid`, `:wild`, or `:block`).
- `block_length::Int=0`: Moving-block length for `bootstrap=:block` (`0` = automatic).
- `wild_dist::Symbol=:rademacher`: Wild bootstrap weight distribution (`:rademacher` or `:mammen`).
- `stationary_only::Bool=false`: Discard non-stationary bootstrap draws.
- `rng::AbstractRNG=Random.default_rng()`: Random number generator for bootstrap resampling.
- `seed::Union{Integer,Nothing}=nothing`: Optional integer seed overriding `rng`.

# Returns
- `ImpulseResponse{T}`: Structural impulse responses (and optional bootstrap confidence bands).
"""
function irf(sdfm::StructuralDFM{T}, horizon::Int;
    space::Symbol=:panel,
    point::Symbol=:auto,
    ci_method::Symbol=:none,
    n_boot::Int=200,
    conf_level::Real=DEFAULT_CI_MACRO,
    bootstrap::Symbol=:iid,
    block_length::Int=0,
    wild_dist::Symbol=:rademacher,
    stationary_only::Bool=false,
    rng::AbstractRNG=Random.default_rng(),
    seed::Union{Integer,Nothing}=nothing,
    kwargs...) where {T}
    _reject_sdfm_ident_kwargs(kwargs, "irf(::StructuralDFM)")
    validate_option(space, "space", (:panel, :factor))
    _validate_conf_level(conf_level)
    horizon >= 1 || throw(ArgumentError("horizon must be >= 1"))
    ci_method in (:none, :bootstrap) || throw(ArgumentError(
        "ci_method must be :none or :bootstrap, got :$ci_method"))
    if space === :factor
        ci_method === :none || throw(ArgumentError(
            "ci_method=:bootstrap on StructuralDFM is only supported for space=:panel"))
        fvals = _sdfm_factor_structural_irf(sdfm, horizon)
        nf, ns = size(fvals, 2), size(fvals, 3)
        return ImpulseResponse{T}(fvals, zeros(T, horizon, nf, ns), zeros(T, horizon, nf, ns),
            horizon, copy(sdfm.factor_var.varnames), copy(sdfm.shock_names), :none, nothing, zero(T))
    end
    if ci_method === :bootstrap
        rng = _resolve_repro_rng(rng, seed)
        return _sdfm_bootstrap_irf(sdfm, horizon; reps=n_boot, conf_level=T(conf_level),
            bootstrap=bootstrap, block_length=block_length, wild_dist=wild_dist,
            stationary_only=stationary_only, rng=rng, seed=seed)
    end
    if sdfm.identified_set !== nothing && point !== :first
        return _sdfm_set_irf(sdfm, horizon)
    end
    _sdfm_panel_irf(sdfm, horizon)
end

irf(sdfm::StructuralDFM{T}, irf_result::ImpulseResponse{T}) where {T} =
    _sdfm_panel_irf(sdfm, irf_result)

"""Residual bootstrap of panel IRFs: resample factor-VAR residuals, re-estimate
the VAR and `K`, re-apply the stored identification rule, project through `Λ`,
then take pointwise quantiles. Sign-normalise each draw on the first ordered
observable's impact so bands do not straddle zero from label switching."""
function _sdfm_bootstrap_irf(sdfm::StructuralDFM{T}, horizon::Int;
    reps::Int, conf_level::T, bootstrap::Symbol, block_length::Int,
    wild_dist::Symbol, stationary_only::Bool, rng::AbstractRNG,
    seed::Union{Integer,Nothing}) where {T<:AbstractFloat}
    reps < 1 && throw(ArgumentError("reps must be ≥ 1"))
    bootstrap in (:iid, :wild, :block) || throw(ArgumentError(
        "bootstrap must be :iid, :wild, or :block, got :$bootstrap"))
    point = _sdfm_panel_irf(sdfm, horizon)
    fv = sdfm.factor_var
    U = fv.U
    T_eff = size(U, 1)
    p = fv.p
    F_init = fv.Y[1:p, :]
    Lambda = sdfm.method === :fglr ? sdfm.loadings_static : sdfm.loadings_td
    q = sdfm.gdfm.q
    N = size(Lambda, 1)
    order = sdfm.id_order
    length(order) == q || (order = collect(1:q))
    i_star = clamp(order[1], 1, N)
    X = sdfm.gdfm.X
    draws = zeros(T, reps, horizon, N, q)
    seeds = rand(rng, UInt64, reps)
    n_kept = 0
    max_try = stationary_only ? 10 * reps : reps
    attempt = 0
    while n_kept < reps && attempt < max_try
        batch_sz = min(reps - n_kept, max_try - attempt)
        batch_seeds = Vector{UInt64}(undef, batch_sz)
        for k in 1:batch_sz
            a_idx = attempt + k
            batch_seeds[k] = a_idx <= reps ? seeds[a_idx] : rand(rng, UInt64)
        end
        attempt += batch_sz
        batch_panels = Vector{Union{Nothing, Array{T,3}}}(nothing, batch_sz)
        _parallel_for(batch_sz) do k
            local_rng = Random.Xoshiro(batch_seeds[k])
            panel = _suppress_warnings(() -> _sdfm_one_boot_irf(
                sdfm, fv, U, F_init, p, T_eff, Lambda, q, N, order,
                horizon, bootstrap, block_length, wild_dist, local_rng;
                stationary_only=stationary_only))
            (panel === nothing || any(!isfinite, panel)) && return nothing
            for j in 1:q
                # Proxy shock 1 is already sign- and unit-normalized; align other shocks by inner product
                (j == 1 && sdfm.identification === :proxy) && continue
                if dot(vec(@view(panel[:, :, j])), vec(@view(point.values[:, :, j]))) < zero(T)
                    panel[:, :, j] .*= -one(T)
                end
            end
            batch_panels[k] = panel
        end
        for k in 1:batch_sz
            panel = batch_panels[k]
            panel === nothing && continue
            n_kept += 1
            draws[n_kept, :, :, :] = panel
            n_kept >= reps && break
        end
    end
    (n_kept == 0 || (reps >= 2 && n_kept < 2)) && throw(ConvergenceError(
        "Only $n_kept/$reps SDFM bootstrap IRF draws obtained after $attempt attempts; " *
        "cannot form valid bootstrap confidence bands"; iters=attempt, max_iter=max_try))
    n_kept < reps && @warn "Only $n_kept/$reps SDFM bootstrap IRF draws obtained"
    sim = draws[1:n_kept, :, :, :]
    alpha = (one(T) - conf_level) / 2
    lo = similar(point.values)
    hi = similar(point.values)
    @inbounds for h in 1:horizon, v in 1:N, s in 1:q
        d = @view sim[:, h, v, s]
        lo[h, v, s] = quantile(d, alpha)
        hi[h, v, s] = quantile(d, one(T) - alpha)
    end
    manifest = capture_manifest(; seed=seed, settings=Dict{String,Any}(
        "ci_type" => "bootstrap", "reps" => n_kept,
        "bootstrap" => String(bootstrap), "block_length" => block_length))
    ImpulseResponse{T}(point.values, lo, hi, horizon, copy(sdfm.varnames),
        copy(sdfm.shock_names), :bootstrap, sim, conf_level; manifest=manifest)
end

function _fhlz_unrotated_irf(sdfm::StructuralDFM{T}, H::Int) where {T<:AbstractFloat}
    H_st, N, q = size(sdfm.structural_irf)
    h_copy = min(H, H_st)
    Q_inv = _q_is_orthogonal(sdfm.Q) ? Matrix{T}(transpose(sdfm.Q)) : Matrix{T}(robust_inv(sdfm.Q; silent=true))
    B_panel = zeros(T, H, N, q)
    @inbounds for h in 1:h_copy
        B_panel[h, :, :] = @view(sdfm.structural_irf[h, :, :]) * Q_inv
    end
    B_panel
end

function _fhlz_panel_irf_values(sdfm::StructuralDFM{T}, H::Int) where {T<:AbstractFloat}
    H_st, N, q = size(sdfm.structural_irf)
    H <= H_st && return copy(sdfm.structural_irf[1:H, :, :])
    vals = zeros(T, H, N, q)
    vals[1:H_st, :, :] .= sdfm.structural_irf
    vals
end

function _sdfm_one_boot_irf(sdfm::StructuralDFM{T}, fv::VARModel{T}, U, F_init, p, T_eff,
    Lambda, q, N, order, horizon, bootstrap, block_length, wild_dist, rng;
    stationary_only::Bool=false) where {T<:AbstractFloat}
    settings = sdfm.manifest === nothing ? Dict{String,Any}() : sdfm.manifest.settings
    std_flag = _sdfm_is_standardized(sdfm)
    z = sdfm.instrument
    k_use = sdfm.method === :fhlz ? 0 : ncoefs(fv)
    dof_use = sdfm.method !== :fhlz
    # For whitened :fhlz innovations, Rademacher w_t^2 ≡ 1 freezes Σ_u* ≡ I_q across draws;
    # use Mammen weights (E[w]=0, E[w^2]=1, Var(w^2)>0) so wild bands stay non-degenerate.
    wild_eff = (sdfm.method === :fhlz && bootstrap === :wild && wild_dist === :rademacher) ? :mammen : wild_dist
    if z !== nothing && sdfm.identification === :proxy
        U_boot, z_boot = _resample_residuals_with_z(U, z, bootstrap, rng;
            block_length=block_length, wild_dist=wild_eff,
            k=k_use, center=true, dof_adjust=dof_use)
    else
        U_boot = _resample_residuals(U, bootstrap, rng;
            block_length=block_length, wild_dist=wild_eff,
            k=k_use, center=true, dof_adjust=dof_use)
        z_boot = nothing
    end
    if sdfm.method === :fhlz
        T_eff <= 2 + q && return _fhlz_panel_irf_values(sdfm, horizon)
        Sigma_u_b = Matrix{T}((U_boot' * U_boot) / T(T_eff))
        Sigma_u_b = Matrix{T}((Sigma_u_b + Sigma_u_b') / T(2))
        L_u = safe_cholesky(Sigma_u_b; silent=true)
        B_panel = _fhlz_unrotated_irf(sdfm, horizon)
        B_boot = zeros(T, horizon, N, q)
        @inbounds for h in 1:horizon
            B_boot[h, :, :] = @view(B_panel[h, :, :]) * L_u
        end
        Hstar = if z_boot !== nothing
            norm_var = Int(get(settings, "normalize_var", order[1]))
            norm_val = Float64(get(settings, "normalize_val", 1.0))
            u_var_b = VARModel(fv.Y, p, zeros(T, 1 + q * p, q), U_boot, Sigma_u_b,
                               fv.aic, fv.bic, fv.hqic, fv.varnames, fv.dates)
            _sdfm_proxy_H(B_boot[1, :, :], Matrix{T}(I, q, q), u_var_b, z_boot, (norm_var, norm_val), sdfm.varnames)[1]
        elseif sdfm.identification === :cholesky
            P = B_boot[1, order, :]
            L_b = safe_cholesky(P * P'; silent=true)
            Matrix{T}(_sdfm_solve_guarded(
                P, L_b, "_sdfm_one_boot_irf",
                "bootstrap impact submatrix P is singular",
            ))
        elseif sdfm.identification === :long_run
            tv_raw = get(settings, "target_vars", order)
            tv = tv_raw isa AbstractVector ? Int.(tv_raw) : order
            C_lr = dropdims(sum(B_boot; dims=1); dims=1)
            P = C_lr[tv, :]
            L_b = safe_cholesky(P * P'; silent=true)
            Hlr = Matrix{T}(_sdfm_solve_guarded(
                P, L_b, "_sdfm_one_boot_irf",
                "bootstrap long-run submatrix P is singular",
            ))
            (C_lr * Hlr)[tv[1], 1] < zero(T) && (Hlr[:, 1] .*= -one(T))
            Hlr
        else
            sdfm.Q
        end
        panel = zeros(T, horizon, N, q)
        @inbounds for h in 1:horizon
            panel[h, :, :] = @view(B_boot[h, :, :]) * Hstar
        end
        return panel
    end
    F_boot = _simulate_var(F_init, fv.B, U_boot, T_eff + p)
    mstar = estimate_var(F_boot, p; check_stability=false)
    stationary_only && _factor_var_modulus(mstar) >= one(T) - T(1e-12) && return nothing
    if sdfm.method === :fglr
        Kstar, _ = _rank_q_reduction(mstar.Sigma, q)
        scale_proxy = (std_flag && sdfm.units === :raw) ?
            max.(vec(std(sdfm.gdfm.X; dims=1)), T(1e-10)) : nothing
        B0star = if sdfm.identification === :proxy && z_boot !== nothing
            norm_var = Int(get(settings, "normalize_var", order[1]))
            norm_val = Float64(get(settings, "normalize_val", 1.0))
            Hstar, _, _ = _sdfm_proxy_H(Lambda, Kstar, mstar, z_boot, (norm_var, norm_val), sdfm.varnames;
                                        scale=scale_proxy)
            Kstar * Hstar
        elseif sdfm.identification === :cholesky
            C0 = Lambda * Kstar
            P = C0[order, :]
            L_b = safe_cholesky(P * P')
            Hstar = Matrix{T}(_sdfm_solve_guarded(
                P, L_b, "_sdfm_one_boot_irf",
                "bootstrap impact submatrix P is singular",
            ))
            Kstar * Hstar
        elseif sdfm.identification === :long_run
            tv_raw = get(settings, "target_vars", order)
            tv = tv_raw isa AbstractVector ? Int.(tv_raw) : order
            Hstar = _sdfm_long_run_H(Lambda, Kstar, mstar, tv, sdfm.varnames, q)
            Kstar * Hstar
        elseif sdfm.identification === :max_share
            ms_tgt = Int(get(settings, "max_share_target", order[1]))
            ms_h_raw = get(settings, "max_share_horizons", nothing)
            ms_b_raw = get(settings, "max_share_band", nothing)
            id_kw = (
                horizons = ms_h_raw === nothing ? nothing : Int.(ms_h_raw),
                band = ms_b_raw === nothing ? nothing : (Float64(ms_b_raw[1]), Float64(ms_b_raw[2])),
                cumulative = Bool(get(settings, "max_share_cumulative", false)),
                n_shocks = Int(get(settings, "max_share_n_shocks", 1)),
            )
            H_ms = id_kw.horizons !== nothing && !isempty(id_kw.horizons) ?
                max(horizon, maximum(id_kw.horizons) + 1) : max(horizon, 21)
            B_panel_b = _fglr_panel_irf(mstar, Lambda, Kstar, H_ms;
                X=sdfm.gdfm.X, standardized=std_flag, units=sdfm.units)
            Hstar = _sdfm_panel_max_share_H(B_panel_b, sdfm.varnames, ms_tgt, id_kw, T)
            Kstar * Hstar
        elseif sdfm.identification in _SDFM_COMPUTE_Q_METHODS && size(Kstar, 1) == q
            Qstar = try
                Matrix{T}(compute_Q(mstar, sdfm.identification; horizon=horizon, rng=rng))
            catch _err
                (_is_recoverable_draw_error(_err) || _err isa ArgumentError) || rethrow(_err)
                Matrix{T}(sdfm.Q)
            end
            Matrix{T}(safe_cholesky(mstar.Sigma) * Qstar)
        else
            # Set-identified methods (:sign, :arias, :uhlig, :narrative): hold stored Q fixed
            Kstar * sdfm.Q
        end
        return _fglr_panel_irf(mstar, Lambda, B0star, horizon;
            X=sdfm.gdfm.X, standardized=std_flag, units=sdfm.units)
    end
    Qstar = sdfm.identification === :cholesky ? Matrix{T}(I, q, q) : sdfm.Q
    firf = compute_irf(mstar, Qstar, horizon)
    panel = zeros(T, horizon, N, q)
    @inbounds for h in 1:horizon, j in 1:q
        panel[h, :, j] = Lambda * @view(firf[h, :, j])
    end
    panel
end

"""Pointwise median and 16/84 bands over the stored `SignIdentifiedSet`."""
function _sdfm_set_irf(sdfm::StructuralDFM{T}, horizon::Int) where {T}
    horizon >= 1 || throw(ArgumentError("horizon must be >= 1"))
    s = sdfm.identified_set
    H_stored = size(s.irf_draws, 2)
    N = size(s.irf_draws, 3)
    q = size(s.irf_draws, 4)
    if horizon == H_stored
        draws = s.irf_draws
    else
        draws = zeros(T, s.n_accepted, horizon, N, q)
        for (i, Q) in enumerate(s.Q_draws)
            draws[i, :, :, :] = _sdfm_panel_from_Q(sdfm, Q, horizon)
        end
    end
    tmp = SignIdentifiedSet{T}(s.Q_draws, draws, s.n_accepted, s.n_total,
                               s.acceptance_rate, s.variables, s.shocks,
                               s.weights, s.ess, s.ess_fraction, s.restrictions)
    med = irf_median(tmp)
    lo, hi = irf_bounds(tmp)
    ImpulseResponse{T}(med, lo, hi, horizon, copy(sdfm.varnames), copy(sdfm.shock_names),
                       :sign_set, draws, T(0.68))
end

"""Panel IRFs for one rotation `Q` at an arbitrary horizon."""
function _sdfm_panel_from_Q(sdfm::StructuralDFM{T}, Q::AbstractMatrix{T}, horizon::Int) where {T}
    if sdfm.method === :fhlz
        B_panel = _fhlz_unrotated_irf(sdfm, horizon)
        N = size(B_panel, 2)
        q = size(B_panel, 3)
        panel = zeros(T, horizon, N, q)
        @inbounds for h in 1:horizon
            panel[h, :, :] = @view(B_panel[h, :, :]) * Q
        end
        return panel
    end
    if sdfm.method === :fglr
        B0 = sdfm.K * Q
        return _fglr_panel_irf(sdfm.factor_var, sdfm.loadings_static, B0, horizon;
                               X=sdfm.gdfm.X, standardized=_sdfm_is_standardized(sdfm),
                               units=sdfm.units)
    end
    factor_irf = compute_irf(sdfm.factor_var, Q, horizon)
    N = size(sdfm.loadings_td, 1)
    q = size(factor_irf, 3)
    panel = zeros(T, horizon, N, q)
    @inbounds for h in 1:horizon, j in 1:q
        panel[h, :, j] = sdfm.loadings_td * @view(factor_irf[h, :, j])
    end
    panel
end

"""
    fevd(sdfm::StructuralDFM, horizon; space=:factor, view=:time,
         band=(2π/32, 2π/6), include_idiosyncratic=false, idio_model=:white) -> Union{FEVD,SpectralFEVDResult}

Factor-space (`space=:factor`) or panel (`space=:panel`) FEVD using the
identification stored at estimation. Panel FEVD optionally appends an
`"Idiosyncratic"` column (`include_idiosyncratic=true`).

Identification is fixed at estimation — `method` / `check_func` / `narrative_check`
are rejected.

# Arguments
- `sdfm::StructuralDFM{T}`: Estimated structural dynamic factor model.
- `horizon::Int`: Forecast horizon for time-domain FEVD (`view=:time`).

# Keyword Arguments
- `space::Symbol=:factor`: Variable space (`:factor` or `:panel`).
- `view::Symbol=:time`: Decomposition domain (`:time` or `:spectral`).
- `band::Tuple{Real,Real}=(T(2π / 32), T(2π / 6))`: Angular frequency band used when `view=:spectral`.
- `include_idiosyncratic::Bool=false`: Append an `"Idiosyncratic"` variance share column when `space=:panel`.
- `idio_model::Symbol=:white`: Idiosyncratic error dynamics used for multi-step variance accumulation (`:white` or `:ar1`).

# Returns
- `FEVD{T}` (when `view=:time`) or `SpectralFEVDResult{T}` (when `view=:spectral`).
"""
function fevd(sdfm::StructuralDFM{T}, horizon::Int;
    space::Symbol=:factor, view::Symbol=:time,
    band::Tuple{Real,Real}=(T(2π / 32), T(2π / 6)),
    include_idiosyncratic::Bool=false,
    idio_model::Symbol=:white, kwargs...) where {T}
    _reject_sdfm_ident_kwargs(kwargs, "fevd(::StructuralDFM)")
    validate_option(view, "view", (:time, :spectral))
    if view === :spectral
        return _spectral_fevd(sdfm, band; include_idiosyncratic=include_idiosyncratic)
    end
    horizon >= 1 || throw(ArgumentError("horizon must be >= 1"))
    space in (:factor, :panel) || throw(ArgumentError("space must be :factor or :panel"))
    idio_model in (:white, :ar1) || throw(ArgumentError("idio_model must be :white or :ar1"))
    if space === :factor
        include_idiosyncratic && throw(ArgumentError(
            "include_idiosyncratic is only defined for space=:panel"))
        irf_vals = _sdfm_factor_structural_irf(sdfm, horizon)
        n_var = size(irf_vals, 2)
        n_shock = size(irf_vals, 3)
        decomp, props = _compute_fevd_rect(irf_vals, n_var, n_shock, horizon)
        return FEVD{T}(decomp, props, sdfm.factor_var.varnames, sdfm.shock_names)
    end
    panel = _sdfm_panel_irf(sdfm, horizon).values
    N, q = size(panel, 2), size(panel, 3)
    decomp_c, props_c = _compute_fevd_rect(panel, N, q, horizon)
    if !include_idiosyncratic
        return FEVD{T}(decomp_c, props_c, copy(sdfm.varnames), copy(sdfm.shock_names))
    end
    ξ = residuals(sdfm)
    # Align idiosyncratic residuals with panel IRF units (residuals(sdfm) is always in raw X units,
    # whereas panel is standardized when standardized && units === :standardized).
    if _sdfm_is_standardized(sdfm) && sdfm.units === :standardized
        σ = max.(vec(std(sdfm.gdfm.X; dims=1)), T(1e-10))
        ξ = ξ ./ σ'
    end
    idio_var = vec(var(ξ; dims=1))
    n_s = q + 1
    decomp = zeros(T, N, n_s, horizon)
    props = zeros(T, N, n_s, horizon)
    ρ = idio_model === :ar1 ? [clamp(_ar1_coef(@view ξ[:, i]), -T(0.9999), T(0.9999)) for i in 1:N] : fill(zero(T), N)
    @inbounds for h in 1:horizon
        for i in 1:N
            decomp[i, 1:q, h] = decomp_c[i, :, h]
            if idio_model === :white
                decomp[i, n_s, h] = idio_var[i]
            else
                # Stationary AR(1) h-step forecast error variance:
                #   σ²_η * Σ_{k=0}^{h-1} ρ^{2k} = (1 - ρ²) * var(ξ) * (1 - ρ^{2h}) / (1 - ρ²) = var(ξ) * (1 - ρ^{2h})
                ρ2 = ρ[i]^2
                innov_var = (one(T) - ρ2) * idio_var[i]
                acc = zero(T)
                term = one(T)
                for _ in 1:h
                    acc += term
                    term *= ρ2
                end
                decomp[i, n_s, h] = innov_var * acc
            end
            tot = sum(@view decomp[i, :, h])
            tot > 0 && (props[i, :, h] = decomp[i, :, h] ./ tot)
        end
    end
    shocks = vcat(sdfm.shock_names, ["Idiosyncratic"])
    FEVD{T}(decomp, props, copy(sdfm.varnames), shocks)
end

function _ar1_coef(x::AbstractVector{T}) where {T<:AbstractFloat}
    n = length(x)
    n < 3 && return zero(T)
    x1 = @view x[1:n-1]
    x2 = @view x[2:n]
    d = dot(x1, x1)
    d < T(1e-12) && return zero(T)
    T(dot(x1, x2) / d)
end

# =============================================================================
# Structural DFM — historical decomposition
# =============================================================================

"""
    historical_decomposition(sdfm::StructuralDFM, horizon=effective_nobs(sdfm.factor_var);
                             space=:panel, include_idiosyncratic=true) -> HistoricalDecomposition

Panel (`space=:panel`) or factor (`space=:factor`) HD using the **stored**
rotation `Q` / `B0`. Identification kwargs are rejected.

Panel contributions are `T_eff × N × (q+1)` with an `"Idiosyncratic"` column
when `include_idiosyncratic=true`.
"""
function historical_decomposition(sdfm::StructuralDFM{T},
    horizon::Int=effective_nobs(sdfm.factor_var);
    space::Symbol=:panel, include_idiosyncratic::Bool=true, kwargs...) where {T<:AbstractFloat}
    _reject_sdfm_ident_kwargs(kwargs, "historical_decomposition(::StructuralDFM)")
    space in (:panel, :factor) || throw(ArgumentError("space must be :panel or :factor"))
    fv = sdfm.factor_var
    T_eff = effective_nobs(fv)
    horizon >= 1 || throw(ArgumentError("horizon must be >= 1"))
    T_out = min(horizon, T_eff)
    slice_idx = (T_eff - T_out + 1):T_eff
    shocks = _sdfm_structural_shocks(sdfm)          # T_eff × q
    shocks_out = T_out == T_eff ? shocks : shocks[slice_idx, :]
    src_dates = sdfm.dates !== nothing ? sdfm.dates : sdfm.gdfm.dates
    obs_range = (sdfm.p_var + first(slice_idx)):(sdfm.p_var + last(slice_idx))
    hd_dts = (src_dates !== nothing && length(src_dates) >= last(obs_range)) ?
             String[src_dates[t] for t in obs_range] : nothing
    if sdfm.method === :fhlz
        if space === :factor
            Theta_f = [s == 1 ? Matrix{T}(sdfm.B0) : zeros(T, size(sdfm.B0)...) for s in 1:T_eff]
            contrib_f_full = _compute_hd_contributions(shocks, Theta_f)
            actual_f_full = fv.U
            init_f_full = _compute_initial_conditions(actual_f_full, contrib_f_full)
            contrib_f = T_out == T_eff ? contrib_f_full : contrib_f_full[slice_idx, :, :]
            actual_f = T_out == T_eff ? actual_f_full : actual_f_full[slice_idx, :]
            init_f = T_out == T_eff ? init_f_full : init_f_full[slice_idx, :]
            return HistoricalDecomposition{T}(contrib_f, init_f, actual_f, shocks_out,
                T_out, copy(fv.varnames), copy(sdfm.shock_names), sdfm.identification; dates=hd_dts)
        end
        X = sdfm.gdfm.X
        N = size(X, 2)
        q = sdfm.gdfm.q
        p = sdfm.p_var
        actual_full = X[(p + 1):(p + T_eff), :]
        C_irf = _sdfm_panel_irf(sdfm, T_eff).values
        if sdfm.gdfm.standardized && sdfm.units === :standardized
            σ = max.(vec(std(X; dims=1)), T(1e-10))
            C_irf = C_irf .* reshape(σ, 1, N, 1)
        end
        Theta_p = [Matrix{T}(C_irf[s, :, :]) for s in 1:T_eff]
        contrib_c_full = _compute_hd_contributions(shocks, Theta_p)
        init_full = sdfm.gdfm.standardized ? repeat(mean(X; dims=1), T_eff, 1) : zeros(T, T_eff, N)
        sn = copy(sdfm.shock_names)
        if include_idiosyncratic
            n_s = q + 1
            contrib_full = zeros(T, T_eff, N, n_s)
            contrib_full[:, :, 1:q] .= contrib_c_full
            contrib_full[:, :, n_s] = actual_full .- dropdims(sum(contrib_c_full; dims=3); dims=3) .- init_full
            push!(sn, "Idiosyncratic")
        else
            contrib_full = contrib_c_full
        end
        contrib = T_out == T_eff ? contrib_full : contrib_full[slice_idx, :, :]
        init = T_out == T_eff ? init_full : init_full[slice_idx, :]
        actual = T_out == T_eff ? actual_full : actual_full[slice_idx, :]
        return HistoricalDecomposition{T}(contrib, init, actual, shocks_out, T_out,
            copy(sdfm.varnames), sn, sdfm.identification; dates=hd_dts)
    end
    Theta = _sdfm_structural_ma(sdfm, T_eff)        # Vector of r×q over full effective sample
    contrib_f_full = _compute_hd_contributions(shocks, Theta)
    actual_f_full = fv.Y[(fv.p + 1):end, :]
    init_f_full = _compute_initial_conditions(actual_f_full, contrib_f_full)
    contrib_f = T_out == T_eff ? contrib_f_full : contrib_f_full[slice_idx, :, :]
    actual_f = T_out == T_eff ? actual_f_full : actual_f_full[slice_idx, :]
    init_f = T_out == T_eff ? init_f_full : init_f_full[slice_idx, :]
    if space === :factor
        return HistoricalDecomposition{T}(contrib_f, init_f, actual_f, shocks_out,
            T_out, copy(fv.varnames), copy(sdfm.shock_names), sdfm.identification; dates=hd_dts)
    end
    _project_hd_to_panel(sdfm, contrib_f, init_f, shocks_out, T_out,
                         include_idiosyncratic; slice_idx=slice_idx, dates=hd_dts)
end

"""Structural shocks ε_t from factor-VAR residuals and stored B0 (`T_eff × q`)."""
function _sdfm_structural_shocks(sdfm::StructuralDFM{T}) where {T<:AbstractFloat}
    U = sdfm.factor_var.U                 # T_eff × r
    B0 = sdfm.B0                          # r × q
    r, q = size(B0)
    if r == q
        return Matrix{T}(_sdfm_solve_guarded(
            B0, U', "_sdfm_structural_shocks",
            "structural impact matrix B0 is singular",
        )')
    end
    Matrix{T}((robust_inv(B0' * B0) * (B0' * U'))')
end

"""Structural MA Θ_s = Ψ_s B0 (r × q) for s = 1..horizon (Ψ_1 = I)."""
function _sdfm_structural_ma(sdfm::StructuralDFM{T}, horizon::Int) where {T<:AbstractFloat}
    Psi = _ma_array(sdfm.factor_var, horizon)
    B0 = sdfm.B0
    [Matrix{T}(@view(Psi[s, :, :]) * B0) for s in 1:horizon]
end

function _project_hd_to_panel(sdfm::StructuralDFM{T}, contrib_f::Array{T,3},
    init_f::Matrix{T}, shocks::Matrix{T}, T_hd::Int, include_idiosyncratic::Bool;
    slice_idx::AbstractUnitRange{Int}=1:T_hd,
    dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
    Lambda = sdfm.method === :fglr ? sdfm.loadings_static : sdfm.loadings_td
    N = size(Lambda, 1)
    q = size(contrib_f, 3)
    n_s = include_idiosyncratic ? q + 1 : q
    contrib = zeros(T, T_hd, N, n_s)
    @inbounds for t in 1:T_hd, j in 1:q
        contrib[t, :, j] = Lambda * @view(contrib_f[t, :, j])
    end
    init = init_f * Lambda'
    X = sdfm.gdfm.X
    p = sdfm.p_var
    std_flag = _sdfm_is_standardized(sdfm)
    obs_slice = (p + first(slice_idx)):(p + last(slice_idx))
    actual = X[obs_slice, :]
    F_eff = sdfm.factor_var.Y[obs_slice, :]
    fitted = F_eff * Lambda'                 # T × N in the PCA/GDFM factor scale
    if sdfm.method === :fglr && std_flag
        σ = max.(vec(std(X; dims=1)), T(1e-10))
        μ = vec(mean(X; dims=1))
        if sdfm.units === :raw
            contrib .*= reshape(σ, 1, N, 1)
            init .*= σ'
            init .+= μ'
            fitted = fitted .* σ' .+ μ'
        else
            actual = (actual .- μ') ./ σ'
        end
    end
    sn = copy(sdfm.shock_names)
    if include_idiosyncratic
        contrib[:, :, n_s] = actual - fitted
        push!(sn, "Idiosyncratic")
    end
    HistoricalDecomposition{T}(contrib, init, actual, shocks, T_hd,
        copy(sdfm.varnames), sn, sdfm.identification; dates=dates)
end

# =============================================================================
# Structural DFM — forecast
# =============================================================================

"""
    forecast(sdfm::StructuralDFM, h; ci_method=:none, reps=200, conf_level=DEFAULT_CI_MACRO, rng) -> FactorForecast

Forecast the factor VAR and map to the panel through `Λ`. Bootstrap bands (when
requested) are pointwise quantiles of draws pushed through `Λ`, never mapped
interval endpoints. Identification is not re-run.
"""
function forecast(sdfm::StructuralDFM{T}, h::Int;
    ci_method::Symbol=:none, n_boot::Int=200, conf_level::Real=DEFAULT_CI_MACRO,
    rng::AbstractRNG=Random.default_rng(),
    seed::Union{Integer,Nothing}=nothing) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    _validate_conf_level(conf_level)
    h < 1 && throw(ArgumentError("h must be ≥ 1"))
    ci_method in (:none, :bootstrap) || throw(ArgumentError(
        "ci_method must be :none or :bootstrap, got :$ci_method"))
    if sdfm.method === :fhlz
        return _forecast_sdfm_fhlz(sdfm, h; ci_method=ci_method, reps=n_boot,
                                   conf_level=conf_level, rng=rng)
    end
    Lambda = sdfm.method === :fglr ? sdfm.loadings_static : sdfm.loadings_td
    N = size(Lambda, 1)
    r = size(Lambda, 2)
    fc_f = forecast(sdfm.factor_var, h; ci_method=ci_method, n_boot=n_boot,
                    conf_level=conf_level, rng=rng)
    F_fc = fc_f.forecast
    X_fc = F_fc * Lambda'
    F_lo = zeros(T, h, r)
    F_hi = zeros(T, h, r)
    X_lo = zeros(T, h, N)
    X_hi = zeros(T, h, N)
    F_se = zeros(T, h, r)
    X_se = zeros(T, h, N)
    if ci_method === :bootstrap && fc_f._draws !== nothing
        draws = fc_f._draws                    # reps × h × r
        n_reps = size(draws, 1)
        Xd = zeros(T, n_reps, h, N)
        _parallel_for(n_reps; threaded=(n_reps >= 32)) do b
            @inbounds Xd[b, :, :] = draws[b, :, :] * Lambda'
        end
        alpha = (one(T) - T(conf_level)) / 2
        @inbounds for hi in 1:h, j in 1:r
            d = @view draws[:, hi, j]
            F_lo[hi, j] = quantile(d, alpha)
            F_hi[hi, j] = quantile(d, one(T) - alpha)
            F_se[hi, j] = std(d)
        end
        @inbounds for hi in 1:h, j in 1:N
            d = @view Xd[:, hi, j]
            X_lo[hi, j] = quantile(d, alpha)
            X_hi[hi, j] = quantile(d, one(T) - alpha)
            X_se[hi, j] = std(d)
        end
    end
    if _sdfm_is_standardized(sdfm) && sdfm.units === :raw
        X = sdfm.gdfm.X
        μ = vec(mean(X; dims=1))
        σ = max.(vec(std(X; dims=1)), T(1e-10))
        X_fc .= X_fc .* σ' .+ μ'
        if ci_method === :bootstrap
            X_lo .= X_lo .* σ' .+ μ'
            X_hi .= X_hi .* σ' .+ μ'
            X_se .= X_se .* σ'
        end
    end
    _build_factor_forecast(F_fc, X_fc, F_lo, F_hi, X_lo, X_hi, F_se, X_se,
        h, T(conf_level), ci_method; dates=sdfm.dates !== nothing ? sdfm.dates : sdfm.gdfm.dates)
end

function _forecast_sdfm_fhlz(sdfm::StructuralDFM{T}, h::Int;
    ci_method::Symbol, reps::Int, conf_level::Real, rng::AbstractRNG) where {T<:AbstractFloat}
    C_irf = sdfm.structural_irf
    H_st, N, q = size(C_irf)
    shocks = _sdfm_structural_shocks(sdfm)
    T_eff = size(shocks, 1)
    X = sdfm.gdfm.X
    μ_add = (sdfm.gdfm.standardized && sdfm.units === :raw) ? vec(mean(X; dims=1)) : zeros(T, N)

    F_fc = zeros(T, h, q)
    X_fc = zeros(T, h, N)
    @inbounds for step in 1:h
        acc = copy(μ_add)
        for s in step:(H_st - 1)
            t_src = T_eff + step - s
            t_src < 1 && break
            mul!(acc, @view(C_irf[s + 1, :, :]), @view(shocks[t_src, :]), one(T), one(T))
        end
        X_fc[step, :] .= acc
    end

    F_lo = zeros(T, h, q)
    F_hi = zeros(T, h, q)
    X_lo = zeros(T, h, N)
    X_hi = zeros(T, h, N)
    F_se = zeros(T, h, q)
    X_se = zeros(T, h, N)

    if ci_method === :bootstrap
        reps < 1 && throw(ArgumentError("reps must be ≥ 1"))
        p_eff = sdfm.p_var
        X_eff = X[(p_eff + 1):end, :]
        if sdfm.gdfm.standardized && sdfm.units === :standardized
            μ_x = vec(mean(X; dims=1))
            σ_x = max.(vec(std(X; dims=1)), T(1e-10))
            X_eff = (X_eff .- μ_x') ./ σ_x'
        end
        fitted_eff = repeat(μ_add', T_eff, 1)
        @inbounds for t in 1:T_eff
            for s in 0:min(t - 1, H_st - 1)
                fitted_eff[t, :] .+= @view(C_irf[s + 1, :, :]) * @view(shocks[t - s, :])
            end
        end
        idio_eff = X_eff - fitted_eff
        idio_c = _bootstrap_residual_pool(idio_eff, q; center=true, dof_adjust=true)
        shocks_c = _bootstrap_residual_pool(shocks, 0; center=true, dof_adjust=false)

        F_boot = zeros(T, reps, h, q)
        X_boot = zeros(T, reps, h, N)
        ε_path = Matrix{T}(undef, h, q)
        @inbounds for b in 1:reps
            for step in 1:h
                idx_s = rand(rng, 1:T_eff)
                ε_path[step, :] .= @view(shocks_c[idx_s, :])
                F_boot[b, step, :] .= @view(ε_path[step, :])
                δX = copy(@view(idio_c[rand(rng, 1:T_eff), :]))
                for s in 0:min(step - 1, H_st - 1)
                    mul!(δX, @view(C_irf[s + 1, :, :]), @view(ε_path[step - s, :]), one(T), one(T))
                end
                X_boot[b, step, :] .= @view(X_fc[step, :]) .+ δX
            end
        end
        alpha = (one(T) - T(conf_level)) / 2
        @inbounds for hi in 1:h, j in 1:q
            d = @view F_boot[:, hi, j]
            F_lo[hi, j] = quantile(d, alpha)
            F_hi[hi, j] = quantile(d, one(T) - alpha)
            F_se[hi, j] = std(d)
        end
        @inbounds for hi in 1:h, j in 1:N
            d = @view X_boot[:, hi, j]
            X_lo[hi, j] = quantile(d, alpha)
            X_hi[hi, j] = quantile(d, one(T) - alpha)
            X_se[hi, j] = std(d)
        end
    end
    _build_factor_forecast(F_fc, X_fc, F_lo, F_hi, X_lo, X_hi, F_se, X_se,
        h, T(conf_level), ci_method; dates=sdfm.dates !== nothing ? sdfm.dates : sdfm.gdfm.dates)
end

# =============================================================================
# sdfm_panel_irf — Project structural factor IRFs to panel observables
# =============================================================================

"""
    sdfm_panel_irf(sdfm::StructuralDFM, H::Int) -> ImpulseResponse{T}

Compute panel-wide structural IRFs by projecting factor-space IRFs to all N
observable variables via the time-domain loading matrix.

`irf(::StructuralDFM, H)` is this same path: factor IRFs from the stored
rotation `Q`, then `Λ * factor_irf` at each horizon.

# Arguments
- `sdfm`: Estimated Structural DFM
- `H`: IRF horizon

# Returns
`ImpulseResponse{T}` with dimensions (H, N, q) — N observable responses to q structural shocks.
"""
function _sdfm_panel_irf(sdfm::StructuralDFM{T}, H::Int) where {T}
    H >= 1 || throw(ArgumentError("horizon H must be >= 1"))
    if sdfm.method === :fhlz
        vals = _fhlz_panel_irf_values(sdfm, H)
        N = size(vals, 2)
        q = size(vals, 3)
        return ImpulseResponse{T}(vals, zeros(T, H, N, q), zeros(T, H, N, q), H,
            copy(sdfm.varnames), copy(sdfm.shock_names), :none, nothing, zero(T))
    end
    factor_irf = _sdfm_factor_structural_irf(sdfm, H)
    _sdfm_project_irf(sdfm, factor_irf, H)
end

"""
    sdfm_panel_irf(sdfm::StructuralDFM, irf_result::ImpulseResponse) -> ImpulseResponse{T}

Project an existing factor-space `ImpulseResponse` to all N observable panel
variables via the time-domain loading matrix.

Analogous to `favar_panel_irf`: takes factor-space IRFs (from the factor VAR
with any identification) and maps them to observable space.

# Arguments
- `sdfm`: Estimated Structural DFM (provides loadings)
- `irf_result`: Factor-space IRF (`H × r × q` under `:fglr`, `H × q × q` under `:fhlz`)

# Returns
`ImpulseResponse{T}` with dimensions (H, N, q).
"""
function _sdfm_panel_irf(sdfm::StructuralDFM{T}, irf_result::ImpulseResponse{T}) where {T}
    n_fac = sdfm.method === :fglr ? sdfm.r : sdfm.gdfm.q
    q = sdfm.gdfm.q
    n_vars = size(irf_result.values, 2)
    n_shocks = size(irf_result.values, 3)
    H = irf_result.horizon

    n_vars == n_fac || throw(ArgumentError(
        "IRF has $n_vars variables but StructuralDFM has $n_fac factors"))
    n_shocks == q || throw(ArgumentError(
        "IRF has $n_shocks shocks but StructuralDFM has $q shocks"))

    _sdfm_project_irf(sdfm, irf_result.values, H;
        draws=irf_result._draws, ci_type=irf_result.ci_type,
        conf_level=irf_result._conf_level)
end

"""Factor-space structural IRFs: `H × r × q` (FGLR) or `H × q × q` (legacy)."""
function _sdfm_factor_structural_irf(sdfm::StructuralDFM{T}, horizon::Int) where {T}
    if sdfm.method === :fglr
        Psi = _ma_array(sdfm.factor_var, horizon)
        r, q = size(sdfm.B0)
        irf = zeros(T, horizon, r, q)
        @inbounds for h in 1:horizon
            irf[h, :, :] = @view(Psi[h, :, :]) * sdfm.B0
        end
        return irf
    end
    compute_irf(sdfm.factor_var, sdfm.Q, horizon)
end

"""Project factor-space IRF array to panel space (H x N x q)."""
function _sdfm_project_irf(sdfm::StructuralDFM{T}, factor_irf::AbstractArray{T,3}, H::Int;
    draws=nothing, ci_type::Symbol=:none, conf_level::T=zero(T)) where {T}
    q = size(factor_irf, 3)
    Lambda = sdfm.method === :fglr ? sdfm.loadings_static : sdfm.loadings_td
    N = size(Lambda, 1)
    n_fac = size(Lambda, 2)
    size(factor_irf, 2) == n_fac || throw(ArgumentError(
        "factor IRF has $(size(factor_irf, 2)) variables but loadings have $n_fac columns"))

    panel_values = zeros(T, H, N, q)
    for h in 1:H
        for j in 1:q
            panel_values[h, :, j] = Lambda * @view(factor_irf[h, :, j])
        end
    end
    scale = nothing
    if sdfm.method === :fglr && sdfm.units === :raw
        X = sdfm.gdfm.X
        # PCA loadings are on standardized data when standardized; scale to raw
        if _sdfm_is_standardized(sdfm)
            scale = max.(vec(std(X; dims=1)), T(1e-10))
            panel_values .*= reshape(scale, 1, N, 1)
        end
    end

    panel_names = copy(sdfm.varnames)
    ci_lo = zeros(T, H, N, q)
    ci_hi = zeros(T, H, N, q)
    panel_draws = nothing
    ctype = :none
    cl = zero(T)
    if draws !== nothing && ci_type != :none
        n_reps = size(draws, 1)
        panel_draws = zeros(T, n_reps, H, N, q)
        @inbounds for rep in 1:n_reps, h in 1:H, j in 1:q
            panel_draws[rep, h, :, j] = Lambda * @view(draws[rep, h, :, j])
        end
        if scale !== nothing
            panel_draws .*= reshape(scale, 1, 1, N, 1)
        end
        alpha = (one(T) - T(conf_level)) / 2
        @inbounds for h in 1:H, v in 1:N, s in 1:q
            d = @view panel_draws[:, h, v, s]
            ci_lo[h, v, s] = quantile(d, alpha)
            ci_hi[h, v, s] = quantile(d, one(T) - alpha)
        end
        ctype = ci_type
        cl = T(conf_level)
    end

    ImpulseResponse{T}(panel_values, ci_lo, ci_hi, H, panel_names,
        sdfm.shock_names, ctype, panel_draws, cl)
end
