# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Core Local Projection estimation and shared utility functions.

This module provides:
- Shared utility functions for all LP variants
- Core LP estimation (Jordà 2005)
- IRF extraction and cumulative IRF

Note: HAC covariance estimators are defined in covariance_estimators.jl

References:
- Jordà, Ò. (2005). "Estimation and Inference of Impulse Responses by Local Projections."
"""


# =============================================================================
# Shared Utility Functions
# =============================================================================

"""
    create_cov_estimator(cov_type::Symbol, ::Type{T}; bandwidth::Int=0) where T

Create covariance estimator from symbol specification using the global registry.
"""
function create_cov_estimator(cov_type::Symbol, ::Type{T}; bandwidth::Int=0) where {T<:AbstractFloat}
    EstType = get(_COV_REGISTRY, cov_type, nothing)
    if EstType === nothing
        valid = join(sort(collect(keys(_COV_REGISTRY))), ", ")
        throw(ArgumentError("create_cov_estimator: unknown cov_type :$cov_type — choose one of: $valid."))
    end
    if EstType <: NeweyWestEstimator
        NeweyWestEstimator(bandwidth, :bartlett, false)
    elseif EstType <: DriscollKraayEstimator
        DriscollKraayEstimator(bandwidth, :bartlett)
    else
        EstType()
    end
end

"""
    compute_horizon_bounds(T_obs::Int, h::Int, lags::Int) -> (t_start, t_end)

Compute valid observation bounds for horizon h.
"""
function compute_horizon_bounds(T_obs::Int, h::Int, lags::Int)
    t_start = lags + 1
    t_end = T_obs - h
    if t_end < t_start
        throw(ArgumentError(
            "compute_horizon_bounds: insufficient observations (T_obs=$T_obs) for horizon=$h with lags=$lags — supply at least $(lags + h + 1) observations."))
    end
    (t_start, t_end)
end

"""
    build_response_matrix(Y::AbstractMatrix{T}, h::Int, t_start::Int, t_end::Int,
                          response_vars::Vector{Int}) where T

Build response matrix Y_h at horizon h.
"""
function build_response_matrix(Y::AbstractMatrix{T}, h::Int, t_start::Int, t_end::Int,
                                response_vars::Vector{Int}) where {T<:AbstractFloat}
    T_eff = t_end - t_start + 1
    n_response = length(response_vars)
    Y_h = Matrix{T}(undef, T_eff, n_response)
    @inbounds for (j, var) in enumerate(response_vars)
        for (i, t) in enumerate(t_start:t_end)
            Y_h[i, j] = Y[t + h, var]
        end
    end
    Y_h
end

_cov_estimator_symbol(::NeweyWestEstimator) = :newey_west
_cov_estimator_symbol(::DriscollKraayEstimator) = :driscoll_kraay
_cov_estimator_symbol(::WhiteEstimator) = :white
_cov_estimator_symbol(::AbstractCovarianceEstimator) = :robust

"""
    _lp_control_vars(model::LPModel) -> Vector{Int}

Infer which columns of `model.Y` entered the lagged control block of `model`.
Standard LP lags all columns `1:n`; exogenous-shock LP (e.g. `StructuralLP`,
`estimate_lp_cholesky`) lags only `model.response_vars` to avoid collinearity with
lagged structural shocks.
"""
function _lp_control_vars(model::LPModel)
    n = size(model.Y, 2)
    k = size(model.B[1], 1)
    if model.lags > 0 && k == 2 + length(model.response_vars) * model.lags && length(model.response_vars) < n
        return model.response_vars
    end
    return collect(1:n)
end

"""
    _lp_block_wild_resample(U_h::AbstractMatrix{T}, h::Int, block_length::Int,
                            wild_dist::Symbol, rng::AbstractRNG) -> Matrix{T}

Dependent (block) wild bootstrap resampler for horizon-`h` Local Projection residuals
(Shao 2010; Brüggemann, Jentsch & Trenkler 2016). Shares one wild multiplier across each
contiguous block of length `max(block_length, h + 1)` so `MA(h)` serial correlation of
overlapping LP residuals is preserved under conditional heteroskedasticity.
"""
function _lp_block_wild_resample(U_h::AbstractMatrix{T}, h::Int, block_length::Int,
                                 wild_dist::Symbol, rng::AbstractRNG) where {T<:AbstractFloat}
    T_eff, nr = size(U_h)
    T_eff == 0 && return copy(U_h)
    ell = block_length > 0 ? min(block_length, T_eff) :
          clamp(max(_default_block_length(T_eff), h + 1), 1, T_eff)
    n_blocks = cld(T_eff, ell)
    w_blocks = _wild_weights(rng, n_blocks, wild_dist, T)
    U_star = Matrix{T}(undef, T_eff, nr)
    @inbounds for t in 1:T_eff
        w_t = w_blocks[fld(t - 1, ell) + 1]
        for j in 1:nr
            U_star[t, j] = w_t * U_h[t, j]
        end
    end
    return U_star
end

"""
    _cumulative_lp_se(irf::LPImpulseResponse{T}) -> Matrix{T}

Compute cumulative LP IRF standard errors `SE(Σ_{s=0}^h β̂_s)` using the stored full
cross-horizon covariance `_cross_cov` when available, falling back to diagonal accumulation
only when cross-horizon covariance was not populated.
"""
function _cumulative_lp_se(irf::LPImpulseResponse{T}) where {T<:AbstractFloat}
    Hp1, nr = size(irf.se)
    if irf._cross_cov === nothing
        return sqrt.(cumsum(irf.se .^ 2, dims=1))
    end
    cum_se = Matrix{T}(undef, Hp1, nr)
    @inbounds for j in 1:nr
        S = irf._cross_cov[j]
        acc = zero(T)
        for h in 1:Hp1
            # Incremental block sum: sum_{a=1:h, b=1:h} S[a,b] = prev + S[h,h] + 2*sum_{a=1:h-1} S[a,h]
            acc += S[h, h]
            for a in 1:(h - 1)
                acc += S[a, h] + S[h, a]
            end
            cum_se[h, j] = sqrt(max(acc, zero(T)))
        end
    end
    return cum_se
end

"""
    build_control_columns!(X_h::AbstractMatrix{T}, Y::AbstractMatrix{T},
                           t_start::Int, t_end::Int, lags::Int, start_col::Int;
                           control_vars::Vector{Int}=collect(1:size(Y, 2))) where T

Fill control (lagged Y) columns into regressor matrix X_h for the specified `control_vars`.
Returns the next available column index.
"""
function build_control_columns!(X_h::AbstractMatrix{T}, Y::AbstractMatrix{T},
                                 t_start::Int, t_end::Int, lags::Int, start_col::Int;
                                 control_vars::Vector{Int}=collect(1:size(Y, 2))) where {T<:AbstractFloat}
    n_ctrl = length(control_vars)
    @inbounds for (i, t) in enumerate(t_start:t_end)
        col_local = start_col
        for lag in 1:lags
            for var in control_vars
                X_h[i, col_local] = Y[t - lag, var]
                col_local += 1
            end
        end
    end
    start_col + n_ctrl * lags
end

"""
    _equilibrated_gram_inv(XtX::AbstractMatrix{T}; silent::Bool=false) -> Matrix{T}

Invert a symmetric positive-(semi)definite Gram matrix `X'X` using diagonal column-norm
equilibration `S = diag(1 / √diag(X'X))`: `inv(X'X) = S * robust_inv(S * X'X * S) * S`.

Eliminates artificial ill-conditioning when regressor columns live on widely different scales
(e.g. a unit intercept alongside series rescaled by `100×` or `10⁶×`), preserving exact scale
equivariance while still catching true multicollinearity via `robust_inv`.
"""
function _equilibrated_gram_inv(XtX::AbstractMatrix{T}; silent::Bool=false) where {T<:AbstractFloat}
    k = size(XtX, 1)
    k == 0 && return Matrix{T}(undef, 0, 0)
    s = Vector{T}(undef, k)
    @inbounds for j in 1:k
        d = sqrt(max(XtX[j, j], zero(T)))
        s[j] = d > zero(T) ? inv(d) : one(T)
    end
    S = Diagonal(s)
    G_eq = S * XtX * S
    G_eq = (G_eq + G_eq') / 2
    V = S * robust_inv(G_eq; silent=silent) * S
    (V + V') / 2
end

"""Column-equilibrate design matrix `X` to unit L2 column norms, returning `(X_eq, s)` with `X_eq = X * Diagonal(s)`."""
function _equilibrated_design(X::AbstractMatrix{T}) where {T<:AbstractFloat}
    k = size(X, 2)
    s = Vector{T}(undef, k)
    @inbounds for j in 1:k
        d = norm(@view X[:, j])
        s[j] = d > zero(T) ? inv(d) : one(T)
    end
    return X .* s', s
end

"""
    compute_block_robust_vcov(X::AbstractMatrix{T}, U::AbstractMatrix{T},
                              cov_estimator::AbstractCovarianceEstimator) where T

Compute block-diagonal robust covariance for multi-equation system with column-norm
equilibration for exact scale equivariance.
"""
function compute_block_robust_vcov(X::AbstractMatrix{T}, U::AbstractMatrix{T},
                                    cov_estimator::AbstractCovarianceEstimator) where {T<:AbstractFloat}
    n_eq = size(U, 2)
    k = size(X, 2)
    X_eq, s = _equilibrated_design(X)
    V = zeros(T, k * n_eq, k * n_eq)
    @inbounds for eq in 1:n_eq
        V_eq = robust_vcov(X_eq, @view(U[:, eq]), cov_estimator)
        V_sc = (s .* V_eq) .* s'
        idx = ((eq-1)*k + 1):(eq*k)
        V[idx, idx] .= (V_sc + V_sc') / 2
    end
    V
end

"""
    _lp_robust_vcov(X_h, U_h, cov_estimator, h)

Horizon-aware robust variance-covariance for LP regressions.

LP residuals at horizon h have MA(h-1) serial correlation (Jordà 2005),
so the Newey-West bandwidth must be at least h+1. When automatic bandwidth
selection (`bandwidth == 0`) yields a smaller value, this function enforces
the floor `max(m̂_NW, h+1)`.

For non-NW estimators (White, Driscoll-Kraay), falls through to the
standard `compute_block_robust_vcov`.
"""
function _lp_robust_vcov(X_h::AbstractMatrix{T}, U_h::AbstractMatrix{T},
                          cov_estimator::NeweyWestEstimator, h::Int) where {T}
    if cov_estimator.bandwidth == 0 && h > 0
        n_eq, k = size(U_h, 2), size(X_h, 2)
        X_eq, s = _equilibrated_design(X_h)
        V = zeros(T, k * n_eq, k * n_eq)
        for eq in 1:n_eq
            resid_eq = @view(U_h[:, eq])
            auto_bw = optimal_bandwidth_andrews(resid_eq)
            effective_bw = max(auto_bw, h + 1)
            V_eq = newey_west(X_eq, resid_eq; bandwidth=effective_bw,
                             kernel=cov_estimator.kernel, prewhiten=cov_estimator.prewhiten)
            V_sc = (s .* V_eq) .* s'
            idx = ((eq-1)*k + 1):(eq*k)
            V[idx, idx] .= (V_sc + V_sc') / 2
        end
        return V
    end
    compute_block_robust_vcov(X_h, U_h, cov_estimator)
end

# Passthrough for White/DriscollKraay
_lp_robust_vcov(X_h::AbstractMatrix{T}, U_h::AbstractMatrix{T},
                cov::AbstractCovarianceEstimator, h::Int) where {T} =
    compute_block_robust_vcov(X_h, U_h, cov)

"""
    extract_shock_irf(B::Vector{Matrix{T}}, vcov::Vector{Matrix{T}},
                      response_vars::Vector{Int}, shock_coef_idx::Int;
                      conf_level::Real=DEFAULT_CI_MACRO) where T

Generic IRF extraction from coefficient and covariance vectors.
Works for LPModel, LPIVModel, PropensityLPModel.
"""
function extract_shock_irf(B::Vector{Matrix{T}}, vcov::Vector{Matrix{T}},
                           response_vars::Vector{Int}, shock_coef_idx::Int;
                           conf_level::Real=DEFAULT_CI_MACRO) where {T<:AbstractFloat}
    lv = _validate_conf_level(conf_level)
    H = length(B) - 1
    n_response = length(response_vars)
    k = size(B[1], 1)

    values = Matrix{T}(undef, H + 1, n_response)
    se = Matrix{T}(undef, H + 1, n_response)

    @inbounds for h in 0:H
        B_h = B[h + 1]
        V_h = vcov[h + 1]
        for (j, _) in enumerate(response_vars)
            values[h + 1, j] = B_h[shock_coef_idx, j]
            var_idx = (j - 1) * k + shock_coef_idx
            se[h + 1, j] = sqrt(max(V_h[var_idx, var_idx], zero(T)))
        end
    end

    z = T(_conf_z(lv))
    ci_lower = values .- z .* se
    ci_upper = values .+ z .* se

    (values=values, se=se, ci_lower=ci_lower, ci_upper=ci_upper)
end

# Note: Kernel functions, bandwidth selection, Newey-West, White, Driscoll-Kraay,
# long_run_variance, and long_run_covariance are now in covariance_estimators.jl

# =============================================================================
# LP Matrix Construction
# =============================================================================

"""
    construct_lp_matrices(Y::AbstractMatrix{T}, shock_var::Int, h::Int, lags::Int;
                          response_vars::Vector{Int}=collect(1:size(Y,2)),
                          control_vars::Vector{Int}=collect(1:size(Y,2))) where T

Construct regressor and response matrices for LP regression at horizon h.

Returns: (Y_h, X_h, valid_idx)
"""
function construct_lp_matrices(Y::AbstractMatrix{T}, shock_var::Int, h::Int, lags::Int;
                                response_vars::Vector{Int}=collect(1:size(Y, 2)),
                                control_vars::Vector{Int}=collect(1:size(Y, 2))) where {T<:AbstractFloat}
    T_obs, _ = size(Y)
    t_start, t_end = compute_horizon_bounds(T_obs, h, lags)
    T_eff = t_end - t_start + 1

    # Response matrix
    Y_h = build_response_matrix(Y, h, t_start, t_end, response_vars)

    # Regressor matrix: [1, shock_t, y_{t-1, ctrl}, ..., y_{t-lags, ctrl}]
    k = 2 + length(control_vars) * lags
    X_h = Matrix{T}(undef, T_eff, k)

    @inbounds for (i, t) in enumerate(t_start:t_end)
        X_h[i, 1] = one(T)
        X_h[i, 2] = Y[t, shock_var]
    end
    build_control_columns!(X_h, Y, t_start, t_end, lags, 3; control_vars=control_vars)

    valid_idx = collect(t_start:t_end)
    (Y_h, X_h, valid_idx)
end

# =============================================================================
# Core LP Estimation
# =============================================================================

"""
    estimate_lp(Y::AbstractMatrix{T}, shock_var::Int, horizon::Int;
                lags::Int=4, response_vars::Vector{Int}=collect(1:size(Y,2)),
                cov_type::Symbol=:newey_west, bandwidth::Int=0,
                conf_level::Real=DEFAULT_CI_MACRO,
                varnames::Vector{String}=["y\$i" for i in 1:size(Y, 2)]) -> LPModel{T}

Estimate Local Projection impulse response functions (Jordà 2005).

The LP regression for horizon ``h`` is
``y_{t+h} = \\alpha_h + \\beta_h \\cdot \\text{shock}_t + \\Gamma_h \\cdot \\text{controls}_t + \\varepsilon_{t+h}``.

# Arguments
- `Y::AbstractMatrix{T}`: `T_obs × n` multivariate time-series matrix.
- `shock_var::Int`: Column index of the shock variable in `Y`.
- `horizon::Int`: Maximum impulse response horizon `H` (`h = 0, ..., H`).

# Keyword Arguments
- `lags::Int=4`: Number of control lags included in each horizon regression.
- `response_vars::Vector{Int}=collect(1:size(Y, 2))`: Column indices of response variables.
- `control_vars::Vector{Int}=collect(1:size(Y, 2))`: Column indices of variables lagged as controls in each horizon regression.
- `cov_type::Symbol=:newey_west`: Robust covariance estimator (`:newey_west`, `:white`, or `:driscoll_kraay`).
- `bandwidth::Int=0`: HAC lag truncation bandwidth (`0` selects horizon-aware automatic bandwidth).
- `conf_level::Real=DEFAULT_CI_MACRO`: Nominal confidence level (default `0.68`).
- `varnames::Vector{String}=["y1", ..., "yn"]`: Names for the columns of `Y`.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Returns
- `LPModel{T}`: Estimated local projection model across horizons `0:horizon`.
"""
function estimate_lp(Y::AbstractMatrix{T}, shock_var::Int, horizon::Int;
                     lags::Int=4, response_vars::AbstractVector{<:Integer}=collect(1:size(Y, 2)),
                     control_vars::AbstractVector{<:Integer}=collect(1:size(Y, 2)),
                     cov_type::Symbol=:newey_west, bandwidth::Int=0,
                     conf_level::Real=DEFAULT_CI_MACRO,
                     varnames::AbstractVector{<:AbstractString}=["y$i" for i in 1:size(Y, 2)],
                     dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    _validate_conf_level(conf_level)
    _validate_data(Y, "Y")
    resp_vec = collect(Int, response_vars)
    ctrl_vec = collect(Int, control_vars)
    vnames_vec = String.(collect(varnames))
    T_obs, n = size(Y)

    validate_positive(horizon, "horizon")
    1 <= shock_var <= n || throw(ArgumentError(
        "estimate_lp: shock_var=$shock_var is out of bounds for $n variables — choose an index in 1:$n."))
    all(1 .<= resp_vec .<= n) || throw(ArgumentError(
        "estimate_lp: response_vars=$resp_vec contains indices outside 1:$n — pass variable indices within 1:$n."))
    all(1 .<= ctrl_vec .<= n) || throw(ArgumentError(
        "estimate_lp: control_vars=$ctrl_vec contains indices outside 1:$n — pass variable indices within 1:$n."))
    lags >= 0 || throw(ArgumentError(
        "estimate_lp: lags must be non-negative, got lags=$lags — set lags ≥ 0."))
    T_eff_H = T_obs - lags - horizon
    n_params_H = 2 + length(ctrl_vec) * lags
    if T_eff_H <= n_params_H
        throw(SpecificationError(
            "estimate_lp: insufficient effective observations (T_obs=$T_obs, T_eff=$T_eff_H at horizon=$horizon with lags=$lags, n_params=$n_params_H) — need T_obs - lags - horizon > n_params ($n_params_H); reduce horizon/lags or supply more observations.";
            context="estimate_lp"))
    end

    cov_estimator = create_cov_estimator(cov_type, T; bandwidth=bandwidth)

    B = Vector{Matrix{T}}(undef, horizon + 1)
    residuals = Vector{Matrix{T}}(undef, horizon + 1)
    vcov = Vector{Matrix{T}}(undef, horizon + 1)
    T_eff = Vector{Int}(undef, horizon + 1)

    # The regressor sample shrinks by exactly one row per horizon: `construct_lp_matrices`
    # uses a fixed start `t_start = lags+1` and `t_end = T_obs - h`, and each regressor row
    # depends only on `t` (not `h`). So `X_h` at horizon `h` is `X_{h-1}` with its last row
    # dropped, and the Gram matrix downdates by rank one:
    #   X_h'X_h = X_{h-1}'X_{h-1} - x_last x_last'.
    # We carry `XtX` across horizons and apply the downdate in place instead of recomputing the
    # O(T·k²) product each horizon; the response `X_h'Y_h` still changes with `h` (y_{t+h}) and
    # is recomputed. `robust_inv` is reused unchanged, so the per-horizon inverse reproduces the
    # direct `robust_inv(X_h'X_h)` to rtol≈1e-10 (rank-1 downdate reorders the reduction). (#210 box E)
    XtX = Matrix{T}(undef, 0, 0)   # persists across horizons; initialized at h == 0
    X_prev = Matrix{T}(undef, 0, 0)

    for h in 0:horizon
        Y_h, X_h, valid_idx = construct_lp_matrices(Y, shock_var, h, lags;
                                                     response_vars=resp_vec,
                                                     control_vars=ctrl_vec)
        T_eff[h + 1] = length(valid_idx)

        if h == 0
            XtX = X_h' * X_h
        else
            # Rank-1 downdate by the row dropped from the previous horizon (t = T_obs - h + 1).
            x_last = X_prev[end, :]
            mul!(XtX, x_last, x_last', -one(T), one(T))   # XtX -= x_last x_last'
        end

        # OLS: B_h = (X'X)^{-1} X'Y (equilibrated for exact scale equivariance)
        XtX_inv = _equilibrated_gram_inv(XtX)
        B_h = XtX_inv * (X_h' * Y_h)
        U_h = Y_h - X_h * B_h

        B[h + 1] = B_h
        residuals[h + 1] = U_h
        vcov[h + 1] = _lp_robust_vcov(X_h, U_h, cov_estimator, h)
        X_prev = X_h
    end

    dts = _coerce_model_dates(dates; len=T_obs)
    LPModel(Matrix{T}(Y), shock_var, resp_vec, horizon, lags,
            B, residuals, vcov, T_eff, cov_estimator, vnames_vec, dts)
end

# Float fallback
estimate_lp(Y::AbstractMatrix, shock_var::Int, horizon::Int; kwargs...) =
    estimate_lp(Float64.(Y), shock_var, horizon; kwargs...)

# =============================================================================
# Multiple Shocks
# =============================================================================

"""
    estimate_lp_multi(Y::AbstractMatrix{T}, shock_vars::Vector{Int}, horizon::Int;
                      kwargs...) -> Vector{LPModel{T}}

Estimate separate Local Projection models for each shock variable index in `shock_vars`.

# Arguments
- `Y::AbstractMatrix{T}`: `T_obs × n` multivariate time-series matrix.
- `shock_vars::Vector{Int}`: Column indices of shock variables to estimate.
- `horizon::Int`: Maximum impulse response horizon.

# Keyword Arguments
- `kwargs...`: Keyword arguments forwarded to [`estimate_lp`](@ref).

# Returns
- `Vector{LPModel{T}}`: Vector of estimated [`LPModel`](@ref) objects aligned with `shock_vars`.
"""
function estimate_lp_multi(Y::AbstractMatrix{T}, shock_vars::AbstractVector{<:Integer}, horizon::Int;
                           kwargs...) where {T<:AbstractFloat}
    [estimate_lp(Y, Int(shock), horizon; kwargs...) for shock in shock_vars]
end

# =============================================================================
# LP with Orthogonalized Shocks
# =============================================================================

"""
    estimate_lp_cholesky(Y::AbstractMatrix{T}, horizon::Int;
                         lags::Int=4, cov_type::Symbol=:newey_west, kwargs...) -> Vector{LPModel{T}}

Estimate Local Projections using Cholesky-orthogonalized structural shocks extracted from an
auxiliary `VAR(lags)` model.

# Arguments
- `Y::AbstractMatrix{T}`: `T_obs × n` multivariate time-series matrix.
- `horizon::Int`: Maximum impulse response horizon.

# Keyword Arguments
- `lags::Int=4`: Lag order for both the auxiliary VAR and LP control lags.
- `cov_type::Symbol=:newey_west`: Robust covariance estimator forwarded to [`estimate_lp`](@ref).
- `kwargs...`: Additional keyword arguments forwarded to [`estimate_lp`](@ref).
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Returns
- `Vector{LPModel{T}}`: Vector of length `n` containing one [`LPModel`](@ref) per orthogonalized shock.
"""
function estimate_lp_cholesky(Y::AbstractMatrix{T}, horizon::Int;
                              lags::Int=4, cov_type::Symbol=:newey_west,
                              dates::Union{Nothing,AbstractVector}=nothing,
                              kwargs...) where {T<:AbstractFloat}
    T_obs, n = size(Y)
    dts_full = _coerce_model_dates(dates; len=T_obs)
    dts_eff = dts_full === nothing ? nothing : dts_full[(lags+1):end]

    var_model = estimate_var(Y, lags; dates=dts_full)
    U = var_model.U
    L = cholesky_factor(var_model)
    eps = (inv(L) * U')'

    Y_eff = Y[(lags+1):end, :]
    size(eps, 1) == size(Y_eff, 1) || throw(DimensionMismatch(
        "estimate_lp_cholesky: VAR shock row count ($(size(eps, 1))) must equal effective Y row count ($(size(Y_eff, 1))) for lags=$lags."))

    models = Vector{LPModel{T}}(undef, n)
    resp_cols = collect(2:(n+1))
    for shock in 1:n
        Y_aug = hcat(eps[:, shock], Y_eff)
        models[shock] = estimate_lp(Y_aug, 1, horizon; lags=lags,
                                     response_vars=resp_cols,
                                     control_vars=resp_cols,
                                     cov_type=cov_type, dates=dts_eff, kwargs...)
    end
    models
end

# =============================================================================
# Structural LP (Plagborg-Møller & Wolf 2021)
# =============================================================================

"""
    estimate_structural_lp(Y::AbstractMatrix{T}, horizon::Int;
                           method=:cholesky, lags=4, var_lags=nothing,
                           cov_type=:newey_west, conf_level=DEFAULT_CI_MACRO,
                           ci_method=:analytical, n_boot=200,
                           check_func=nothing, narrative_check=nothing,
                           max_draws=1000,
                           transition_var=nothing, regime_indicator=nothing) -> StructuralLP{T}

Estimate structural LP impulse responses using VAR-based identification with LP estimation.

Algorithm:
1. Estimate VAR(p) → obtain Σ and residuals
2. Compute rotation matrix Q via chosen identification method
3. Compute structural shocks ε_t = Q'L⁻¹u_t
4. For each shock j, run LP with ε_j as regressor and Y_eff as responses
5. Stack into 3D IRF array: irfs[h, i, j]

# Arguments
- `Y`: T × n data matrix
- `horizon`: Maximum IRF horizon H

# Keyword Arguments
- `method`: Identification method
- `lags`: Number of LP control lags (default: 4)
- `var_lags`: VAR lag order for identification (default: same as `lags`)
- `cov_type`: HAC estimator (:newey_west, :white)
- `conf_level`: Confidence level for CIs (default: `0.68`, `DEFAULT_CI_MACRO`)
- `ci_method::Symbol=:analytical`: Confidence interval method (`:analytical`, `:bootstrap`, or `:none`).
- `n_boot`: Number of bootstrap replications
- `check_func`: Sign restriction check function (for :sign/:narrative)
- `narrative_check`: Narrative check function (for :narrative)
- `max_draws`: Maximum draws for sign/narrative identification
- `transition_var::Union{Nothing,AbstractVector}=nothing`: Transition variable (for `:smooth_transition`).
- `regime_indicator::Union{Nothing,AbstractVector{Int}}=nothing`: Regime indicator (for `:external_volatility`).
- `varnames::Vector{String}=["y1", ..., "yn"]`: Names for the columns of `Y`.
- `shock_names::Union{Nothing,Vector{String}}=nothing`: Optional names for the identified structural shocks.
- `seed::Union{Integer,Nothing}=nothing`: Optional integer seed for reproducible identification and bootstrap inference.
- `rng::AbstractRNG=Random.default_rng()`: Random number generator used when `seed=nothing`.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Methods
`:cholesky`, `:sign`, `:narrative`, `:long_run`,
`:fastica`, `:jade`, `:sobi`, `:dcov`, `:hsic`,
`:student_t`, `:mixture_normal`, `:pml`, `:skew_normal`, `:nongaussian_ml`,
`:markov_switching`, `:garch`, `:smooth_transition`, `:external_volatility`

Note: `:smooth_transition` requires `transition_var` kwarg.
      `:external_volatility` requires `regime_indicator` kwarg.

# Returns
`StructuralLP{T}` with 3D IRFs, structural shocks, VAR model, and individual LP models.

# References
Plagborg-Møller, M. & Wolf, C. K. (2021). "Local Projections and VARs Estimate the Same
Impulse Responses." *Econometrica*, 89(2), 955–980.
"""
function estimate_structural_lp(Y::AbstractMatrix{T}, horizon::Int;
                                method::Symbol=:cholesky, lags::Int=4,
                                var_lags::Union{Nothing,Int}=nothing,
                                cov_type::Symbol=:newey_west,
                                conf_level::Real=DEFAULT_CI_MACRO,
                                ci_method::Symbol=:analytical, n_boot::Int=200,
                                check_func=nothing, narrative_check=nothing,
                                max_draws::Int=1000,
                                transition_var::Union{Nothing,AbstractVector}=nothing,
                                regime_indicator::Union{Nothing,AbstractVector{<:Integer}}=nothing,
                                varnames::AbstractVector{<:AbstractString}=["y$i" for i in 1:size(Y, 2)],
                                shock_names::Union{Nothing,AbstractVector{<:AbstractString}}=nothing,
                                dates::Union{Nothing,AbstractVector}=nothing,
                                seed::Union{Integer,Nothing}=nothing,
                                rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    _validate_conf_level(conf_level)
    _validate_data(Y, "Y")
    vnames_vec = String.(collect(varnames))
    snames_in = isnothing(shock_names) ? nothing : String.(collect(shock_names))
    reg_ind_vec = isnothing(regime_indicator) ? nothing : collect(Int, regime_indicator)
    ci_method in (:analytical, :bootstrap, :none) || throw(ArgumentError(
        "ci_method must be :analytical, :bootstrap, or :none, got :$ci_method"))
    T_obs, n = size(Y)
    p = isnothing(var_lags) ? lags : var_lags

    validate_positive(horizon, "horizon")
    lags >= 0 || throw(ArgumentError(
        "estimate_structural_lp: lags must be non-negative, got lags=$lags — set lags ≥ 0."))
    validate_positive(p, "var_lags")
    T_eff_H = T_obs - p - lags - horizon
    n_params_H = 2 + n * lags
    n_var_params = 1 + n * p
    if T_obs - p <= n_var_params || T_eff_H <= n_params_H
        min_obs = max(p + n_var_params + 1, p + lags + horizon + n_params_H + 1)
        throw(SpecificationError(
            "estimate_structural_lp: insufficient effective observations (T_obs=$T_obs, T_eff=$T_eff_H at horizon=$horizon with var_lags=$p, lags=$lags, n_params=$n_params_H) — need T_obs >= $min_obs; reduce horizon/lags or supply more observations.";
            context="estimate_structural_lp"))
    end

    # Step 1: Estimate VAR for identification
    dts_full = _coerce_model_dates(dates; len=T_obs)
    dts_eff = dts_full === nothing ? nothing : dts_full[(p+1):end]
    var_model = estimate_var(Y, p; varnames=vnames_vec, dates=dts_full)

    # Step 2: Compute identification matrix Q
    Q = compute_Q(var_model, method; horizon=horizon, check_func=check_func,
                  narrative_check=narrative_check, max_draws=max_draws,
                  transition_var=transition_var, regime_indicator=reg_ind_vec, rng=rng)

    # Step 3: Compute structural shocks
    eps = structural_shocks(var_model, Q)

    # Step 4: Run LP for each shock using only lagged Y_eff as controls (Plagborg-Møller &
    # Wolf 2021). Lagging eps alongside Y_eff creates exact rank-deficiency (cond ≈ 1e17)
    # whenever lags > var_lags because eps_{t-1} is a linear combination of 1, Y_{t-1..t-p-1}.
    Y_eff = Y[(p+1):end, :]
    size(eps, 1) == size(Y_eff, 1) || throw(DimensionMismatch(
        "estimate_structural_lp: structural shock row count ($(size(eps, 1))) must equal effective Y row count ($(size(Y_eff, 1))) for var_lags=$p."))

    response_vars_aug = collect(2:(n+1))
    # Name the augmented [ε_j Y] columns so forecast/report can map back to the
    # original data space (#531): col 1 = structural shock, cols 2:(n+1) = originals.
    orig_varnames = var_model.varnames
    lp_models_raw = Vector{Any}(undef, n)
    for shock in 1:n
        Y_aug = hcat(eps[:, shock], Y_eff)
        shock_label = isnothing(snames_in) ? "ε$shock" : snames_in[shock]
        aug_varnames = vcat([shock_label], orig_varnames)
        lp_models_raw[shock] = estimate_lp(Y_aug, 1, horizon; lags=lags,
                                            response_vars=response_vars_aug,
                                            control_vars=response_vars_aug,
                                            cov_type=cov_type, conf_level=conf_level,
                                            varnames=aug_varnames, dates=dts_eff)
    end
    # Determine element type from first model (may differ from T due to promotions)
    ET = eltype(lp_models_raw[1].Y)
    lp_models = Vector{LPModel{ET}}(lp_models_raw)

    # Step 5: Build 3D IRF array, SE array, and analytical CIs covering h = 0, ..., H
    # (size (H + 1) × n × n; row 1 is impact h = 0 matching B0 and VAR ImpulseResponse).
    irfs, se_arr, ci_lower, ci_upper = _build_structural_lp_arrays(
        lp_models, n, horizon, ET; conf_level=conf_level)
    ci_sym = :analytical

    # Step 6: CI dispatch (:analytical, :bootstrap, or :none). MC honesty counts (#244):
    # only the bootstrap path draws; :none/:analytical leave the counts at zero.
    n_req = 0
    n_fail = 0
    if ci_method === :none
        ci_lower = zeros(ET, horizon + 1, n, n)
        ci_upper = zeros(ET, horizon + 1, n, n)
        ci_sym = :none
    elseif ci_method === :bootstrap
        ci_lower, ci_upper, se_arr, n_fail = _structural_lp_bootstrap(
            Matrix{ET}(Y), var_model, Matrix{ET}(Q), horizon, n, p, method,
            lags, cov_type, n_boot, ET(conf_level),
            check_func, narrative_check, max_draws;
            transition_var=transition_var,
            regime_indicator=reg_ind_vec, rng=rng)
        n_req = n_boot
        ci_sym = :bootstrap
    end

    snames = isnothing(snames_in) ? var_model.varnames : snames_in
    irf_result = ImpulseResponse{ET}(irfs, ci_lower, ci_upper, horizon + 1,
                                      var_model.varnames, snames, ci_sym)

    result = StructuralLP{ET}(irf_result, Matrix{ET}(eps), var_model, Matrix{ET}(Q), method,
                              lags, cov_type, se_arr, lp_models, n_req, n_req - n_fail, n_fail;
                              dates=dts_full)
    return _with_manifest(result, capture_manifest(; seed=seed,
        settings=Dict{String,Any}("method" => String(method), "lags" => lags,
                                  "ci_method" => String(ci_method), "n_boot" => n_boot)))
end

# Float fallback
estimate_structural_lp(Y::AbstractMatrix, horizon::Int; kwargs...) =
    estimate_structural_lp(Float64.(Y), horizon; kwargs...)

"""Extract 3D IRF, SE, and analytical CI arrays from per-shock LP models (h = 0, ..., H)."""
function _build_structural_lp_arrays(lp_models::Vector{LPModel{T}}, n::Int,
                                      horizon::Int, ::Type{T};
                                      conf_level::Real=DEFAULT_CI_MACRO) where {T<:AbstractFloat}
    n_h = horizon + 1
    irfs = zeros(T, n_h, n, n)
    se_arr = zeros(T, n_h, n, n)
    ci_lower = zeros(T, n_h, n, n)
    ci_upper = zeros(T, n_h, n, n)

    for shock in 1:n
        irf_data = extract_shock_irf(lp_models[shock].B, lp_models[shock].vcov,
                                      lp_models[shock].response_vars, 2;
                                      conf_level=conf_level)
        # Preserve h = 0 (impact B0) at row 1 through h = horizon at row horizon + 1
        for h in 0:horizon
            for resp in 1:n
                irfs[h + 1, resp, shock] = irf_data.values[h + 1, resp]
                se_arr[h + 1, resp, shock] = irf_data.se[h + 1, resp]
                ci_lower[h + 1, resp, shock] = irf_data.ci_lower[h + 1, resp]
                ci_upper[h + 1, resp, shock] = irf_data.ci_upper[h + 1, resp]
            end
        end
    end
    irfs, se_arr, ci_lower, ci_upper
end

"""VAR residual sieve/wild bootstrap for structural LP confidence intervals and SEs."""
function _structural_lp_bootstrap(Y::AbstractMatrix{T}, var_model::VARModel,
                                   Q_ref::AbstractMatrix{T},
                                   horizon::Int, n::Int, p::Int,
                                   method::Symbol, lags::Int, cov_type::Symbol,
                                   reps::Int, conf_level::T,
                                   check_func, narrative_check,
                                   max_draws::Int;
                                   transition_var::Union{Nothing,AbstractVector}=nothing,
                                   regime_indicator::Union{Nothing,AbstractVector{Int}}=nothing,
                                   rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    T_obs = size(Y, 1)
    n_h = horizon + 1
    sim_irfs = zeros(T, reps, n_h, n, n)
    ok = fill(false, reps)

    Y_init = Matrix{T}(@view Y[1:p, :])
    B_base = Matrix{T}(var_model.B)
    U_cent = _bootstrap_residual_pool(Matrix{T}(var_model.residuals), 1 + n * p;
                                      center=true, dof_adjust=true)
    T_eff = size(U_cent, 1)
    use_wild = method in (:markov_switching, :garch, :smooth_transition, :external_volatility)
    P_ref = _should_match_columns(method) ? Matrix{T}(safe_cholesky(var_model.Sigma) * Q_ref) : nothing
    resp_cols = collect(2:(n + 1))

    # Pre-seed one Xoshiro per replication so bootstrap CIs are reproducible and
    # thread-count invariant: each fixed r-slot draws only on its own local_rng, threaded
    # into BOTH the residual bootstrap simulation and the sign/narrative sampler (#243).
    seeds = rand(rng, UInt64, reps)
    _parallel_for(reps) do r
        local_rng = Random.Xoshiro(seeds[r])
        U_boot = Matrix{T}(undef, T_eff, n)
        if use_wild
            @inbounds for t in 1:T_eff
                w = ifelse(rand(local_rng, Bool), one(T), -one(T))
                for j in 1:n
                    U_boot[t, j] = w * U_cent[t, j]
                end
            end
        else
            @inbounds for t in 1:T_eff
                idx_t = rand(local_rng, 1:T_eff)
                for j in 1:n
                    U_boot[t, j] = U_cent[idx_t, j]
                end
            end
        end
        Y_boot = _simulate_var(Y_init, B_base, U_boot, T_obs)
        try
            _suppress_warnings() do
                var_m = estimate_var(Y_boot, p; check_stability=false)
                Q_r = compute_Q(var_m, method; horizon=horizon, check_func=check_func,
                                narrative_check=narrative_check, max_draws=max_draws,
                                transition_var=transition_var, regime_indicator=regime_indicator, rng=local_rng)
                Q_r, _ = _maybe_match_Q(Q_r, var_m, P_ref)
                eps_r = structural_shocks(var_m, Q_r)

                Y_eff_r = @view Y_boot[(p+1):end, :]
                for shock in 1:n
                    Y_aug = hcat(@view(eps_r[:, shock]), Y_eff_r)
                    lp_r = estimate_lp(Y_aug, 1, horizon; lags=lags,
                                        response_vars=resp_cols,
                                        control_vars=resp_cols,
                                        cov_type=cov_type)
                    irf_data = extract_shock_irf(lp_r.B, lp_r.vcov, lp_r.response_vars, 2)
                    @inbounds for h in 0:horizon, resp in 1:n
                        sim_irfs[r, h + 1, resp, shock] = irf_data.values[h + 1, resp]
                    end
                end
                ok[r] = true
            end
        catch e
            # A recoverable failed bootstrap draw (e.g. singular matrix) is skipped; a
            # programming error (MethodError/BoundsError/…) propagates (T145/#244).
            _is_recoverable_draw_error(e) || rethrow(e)
            return nothing
        end
    end

    valid_idx = findall(ok)
    n_fail = reps - length(valid_idx)
    isempty(valid_idx) && throw(ConvergenceError(
        "estimate_structural_lp: all $reps bootstrap replications failed";
        iters=reps))

    alpha = (1 - conf_level) / 2
    ci_lower = zeros(T, n_h, n, n)
    ci_upper = zeros(T, n_h, n, n)
    se_boot = zeros(T, n_h, n, n)
    @inbounds for h in 1:n_h, v in 1:n, s in 1:n
        d = @view sim_irfs[valid_idx, h, v, s]
        ci_lower[h, v, s] = quantile(d, alpha)
        ci_upper[h, v, s] = quantile(d, 1 - alpha)
        se_boot[h, v, s] = length(valid_idx) > 1 ? std(d) : zero(T)
    end
    ci_lower, ci_upper, se_boot, n_fail
end

# =============================================================================
# Model Comparison
# =============================================================================

"""
    compare_var_lp(Y::AbstractMatrix{T}, horizon::Int; lags::Int=4) -> NamedTuple

Estimate both a recursive Cholesky SVAR and Cholesky-orthogonalized Local Projections on `Y`
and compare their impulse responses across identical horizons.

# Arguments
- `Y::AbstractMatrix{T}`: `T_obs × n` multivariate time-series matrix.
- `horizon::Int`: Number of impulse response horizons to compare.

# Keyword Arguments
- `lags::Int=4`: Lag order used for both the VAR and the Local Projections.

# Returns
- `NamedTuple`: Comparison summary containing aligned VAR and LP impulse response arrays and discrepancy metrics.
"""
function compare_var_lp(Y::AbstractMatrix{T}, horizon::Int; lags::Int=4) where {T<:AbstractFloat}
    n = size(Y, 2)

    var_model = estimate_var(Y, lags)
    var_result = irf(var_model, horizon; method=:cholesky)

    lp_models = estimate_lp_cholesky(Y, horizon; lags=lags)
    lp_results = [irf(m) for m in lp_models]

    var_values = var_result.values
    lp_values = zeros(T, horizon, n, n)

    for shock in 1:n
        for (h_idx, h) in enumerate(1:horizon)
            for resp in 1:n
                # DGP-05 (#794): LP values are h = 0…H (horizon + 1 rows) while
                # the VAR side is h = 0…H−1 — index h_idx, not h + 1, or row k
                # compares VAR Θ_{k−1} against LP Θ_k (off-by-one horizons).
                lp_values[h_idx, resp, shock] = lp_results[shock].values[h_idx, resp]
            end
        end
    end

    (var_irf=var_values, lp_irf=lp_values, difference=var_values - lp_values)
end

# =============================================================================
# StatsAPI predict / residuals
# =============================================================================

"""
    _lp_predict_at_horizon(Y, response_vars, residuals_h, T_eff_h, h)

Reconstruct fitted values at horizon h via Y_h − residuals_h identity.
"""
function _lp_predict_at_horizon(Y::Matrix{T}, response_vars::Vector{Int},
                                 residuals_h::Matrix{T}, T_eff_h::Int, h::Int) where {T}
    T_obs = size(Y, 1)
    t_end = T_obs - h
    t_start = t_end - T_eff_h + 1
    Y_h = build_response_matrix(Y, h, t_start, t_end, response_vars)
    Y_h - residuals_h
end

# --- Per-horizon LP models (LPModel, LPIVModel, StateLPModel, PropensityLPModel) ---

for LP in (:LPModel, :LPIVModel, :StateLPModel, :PropensityLPModel)
    @eval begin
        function StatsAPI.predict(model::$LP{T}, h::Int) where {T}
            _lp_predict_at_horizon(model.Y, model.response_vars,
                                   residuals(model, h), model.T_eff[h + 1], h)
        end

        function StatsAPI.predict(model::$LP{T}) where {T}
            [predict(model, h) for h in 0:model.horizon]
        end
    end
end

# --- LPIVModel: add missing per-horizon residuals ---
StatsAPI.residuals(model::LPIVModel, h::Int) = model.residuals[h + 1]

# --- PropensityLPModel: add missing per-horizon residuals ---
StatsAPI.residuals(model::PropensityLPModel, h::Int) = model.residuals[h + 1]

# --- SmoothLPModel: pooled predict ---

function StatsAPI.predict(model::SmoothLPModel{T}) where {T}
    # Reconstruct pooled Y_h to match the stacked residuals
    Y_pooled = vcat([begin
        T_obs = size(model.Y, 1)
        t_start, t_end = compute_horizon_bounds(T_obs, h, model.lags)
        build_response_matrix(model.Y, h, t_start, t_end, model.response_vars)
    end for h in 0:model.horizon]...)
    Y_pooled - model.residuals
end
