# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Smooth LP: B-spline parameterization (Barnichon & Brownlees 2019).
"""


"""
    bspline_basis_value(x::T, i::Int, degree::Int, knots::Vector{T}) where T

Evaluate B-spline basis function using Cox-de Boor recursion.
"""
function bspline_basis_value(x::T, i::Int, degree::Int, knots::AbstractVector{T}) where {T<:AbstractFloat}
    if degree == 0
        in_half_open = knots[i] <= x < knots[i + 1]
        at_right_edge = x == knots[end] && (knots[1] == knots[end] ? i == 1 :
                        (knots[i] < knots[i + 1] && knots[i + 1] == knots[end]))
        return (in_half_open || at_right_edge) ? one(T) : zero(T)
    end

    n = length(knots)
    denom1 = knots[i + degree] - knots[i]
    w1 = abs(denom1) < eps(T) ? zero(T) : (x - knots[i]) / denom1

    denom2 = knots[i + degree + 1] - knots[i + 1]
    w2 = abs(denom2) < eps(T) ? zero(T) : (knots[i + degree + 1] - x) / denom2

    left = i + degree <= n ? w1 * bspline_basis_value(x, i, degree - 1, knots) : zero(T)
    right = i + 1 + degree <= n ? w2 * bspline_basis_value(x, i + 1, degree - 1, knots) : zero(T)

    left + right
end

"""
    bspline_basis(horizons::AbstractVector{<:Real}, degree::Int, n_interior_knots::Int;
                  T::Type{<:AbstractFloat}=Float64) -> BSplineBasis{T}

Construct a clamped B-spline basis matrix evaluated at the specified real-valued grid or
horizon points for smooth local projections and B-spline series regression.

# Arguments
- `horizons::AbstractVector{<:Real}`: Evaluation points (e.g., `0:H` or `collect(0.0:0.5:5.0)`).
- `degree::Int`: Polynomial spline degree (typically `3` for cubic B-splines).
- `n_interior_knots::Int`: Number of evenly spaced interior knots between `minimum(horizons)` and `maximum(horizons)`.

# Keyword Arguments
- `T::Type{<:AbstractFloat}=Float64`: Floating-point element type for the knot vector and basis matrix.

# Returns
- `BSplineBasis{T}`: Basis object storing knots, evaluation points, and the `length(horizons) × n_basis` evaluation matrix.
"""
function bspline_basis(horizons::AbstractVector{<:Real}, degree::Int, n_interior_knots::Int;
                       T::Type{<:AbstractFloat}=Float64)
    isempty(horizons) && throw(ArgumentError(
        "bspline_basis: horizons must be non-empty."))
    all(isfinite, horizons) || throw(ArgumentError(
        "bspline_basis: horizons must contain only finite values."))
    degree >= 0 || throw(ArgumentError(
        "bspline_basis: spline degree must be non-negative, got degree=$degree — pass degree ≥ 0."))
    n_interior_knots >= 0 || throw(ArgumentError(
        "bspline_basis: n_interior_knots must be non-negative, got n_interior_knots=$n_interior_knots — pass n_interior_knots ≥ 0."))

    h_vec = T.(horizons)
    h_min, h_max = minimum(h_vec), maximum(h_vec)
    n_b = n_interior_knots + degree + 1

    # Construct clamped knot vector
    knots = if n_interior_knots > 0
        interior = range(h_min, h_max, length=n_interior_knots + 2)[2:end-1]
        vcat(fill(h_min, degree + 1), collect(T, interior), fill(h_max, degree + 1))
    else
        vcat(fill(h_min, degree + 1), fill(h_max, degree + 1))
    end

    basis_matrix = [bspline_basis_value(h, j, degree, knots)
                    for h in h_vec, j in 1:n_b]

    BSplineBasis{T}(degree, n_interior_knots, knots, basis_matrix, h_vec)
end

"""
    roughness_penalty_matrix(basis::BSplineBasis{T}) -> Matrix{T}

Compute roughness penalty matrix R for B-splines (second derivative penalty).
"""
function roughness_penalty_matrix(basis::BSplineBasis{T}) where {T<:AbstractFloat}
    n_b = n_basis(basis)
    h_min, h_max = T(minimum(basis.horizons)), T(maximum(basis.horizons))
    h_max <= h_min && return zeros(T, n_b, n_b)
    n_grid = max(100, 10n_b)
    grid = range(h_min, h_max, length=n_grid)
    dx = (h_max - h_min) / (n_grid - 1)

    B = [bspline_basis_value(T(x), j, basis.degree, basis.knots)
         for x in grid, j in 1:n_b]

    # Second derivative via finite differences
    B_dd = [(B[i+1, j] - 2B[i, j] + B[i-1, j]) / dx^2
            for i in 2:(n_grid-1), j in 1:n_b]

    R = dx * (B_dd' * B_dd)
    (R + R') / 2
end

"""Compute well-conditioned, scale-relative inverse-variance weights for smooth LP.

Guards against degenerate zero-variance horizons (such as `h = 0` for `shock_var`, where
`beta_se ≈ 0` would otherwise produce weight `1/eps ≈ 4.5e15` and ill-condition `B'WB`).
"""
function _smooth_lp_gls_weights(se_vec::AbstractVector{T}) where {T<:AbstractFloat}
    v = se_vec .^ 2
    vmax = maximum(v; init=zero(T))
    v_pos = filter(x -> x > sqrt(eps(T)) * vmax, v)
    isempty(v_pos) && return ones(T, length(v))
    v_floor = T(1e-4) * median(v_pos)
    return one(T) ./ max.(v, v_floor)
end

"""
    estimate_smooth_lp(Y::AbstractMatrix{T}, shock_var::Int, horizon::Int;
                       degree::Int=3, n_knots::Int=4, lambda::T=T(0.0),
                       lags::Int=4, response_vars::Vector{Int}=collect(1:size(Y, 2)),
                       cov_type::Symbol=:newey_west, bandwidth::Int=0,
                       varnames::Vector{String}=["y1", ..., "yn"]) -> SmoothLPModel{T}

Estimate Smooth LP by a two-step "smooth-the-point-IRF" procedure (NOT the one-step
Barnichon & Brownlees 2019 penalized regression): fit per-horizon LP point IRFs, then fit a
penalized B-spline to them. Inference propagates the FULL cross-horizon covariance of the LP
point IRFs (an overlapping-horizon HAC via `_lp_shock_irf_covariance`), not a
per-horizon diagonal, so the reported bands account for the strong correlation between
overlapping LP horizons.

# Arguments
- `Y::AbstractMatrix{T}`: `T_obs × n` multivariate time-series matrix.
- `shock_var::Int`: Column index of the shock variable in `Y`.
- `horizon::Int`: Maximum impulse response horizon (`h = 0, ..., horizon`).

# Keyword Arguments
- `degree::Int=3`: B-spline polynomial degree.
- `n_knots::Int=4`: Number of interior B-spline knots.
- `lambda::T=T(0.0)`: Second-derivative roughness penalty weight (`>= 0`).
- `lags::Int=4`: Number of control lags included in the underlying LP regressions.
- `response_vars::Vector{Int}=collect(1:size(Y, 2))`: Column indices of response variables.
- `cov_type::Symbol=:newey_west`: Robust covariance estimator (`:newey_west`, `:white`, or `:driscoll_kraay`).
- `bandwidth::Int=0`: HAC lag truncation bandwidth (`0` selects automatic bandwidth).
- `varnames::Vector{String}=["y1", ..., "yn"]`: Names for the columns of `Y`.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Returns
- `SmoothLPModel{T}`: Smoothed local projection model with spline basis, coefficients, smoothed IRFs, and standard errors.
"""
function estimate_smooth_lp(Y::AbstractMatrix{T}, shock_var::Int, horizon::Int;
                            degree::Int=3, n_knots::Int=4, lambda::Real=zero(T),
                            lags::Int=4, response_vars::AbstractVector{<:Integer}=collect(1:size(Y, 2)),
                            cov_type::Symbol=:newey_west, bandwidth::Int=0,
                            varnames::AbstractVector{<:AbstractString}=["y$i" for i in 1:size(Y, 2)],
                            dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    (isfinite(lambda) && lambda >= 0) || throw(ArgumentError(
        "estimate_smooth_lp: smoothing penalty lambda must be finite and non-negative, got lambda=$lambda — set lambda ≥ 0."))
    lam = T(lambda)
    resp_vec = collect(Int, response_vars)
    vnames_vec = String.(collect(varnames))
    T_obs, n = size(Y)
    n_response = length(resp_vec)
    horizons = collect(0:horizon)

    basis = bspline_basis(horizons, degree, n_knots; T=T)
    n_b = n_basis(basis)
    B_mat = basis.basis_matrix
    R = roughness_penalty_matrix(basis)

    cov_estimator = create_cov_estimator(cov_type, T; bandwidth=bandwidth)

    # Step 1: Standard LP estimates
    lp_model = estimate_lp(Y, shock_var, horizon; lags=lags, response_vars=resp_vec,
                           cov_type=cov_type, bandwidth=bandwidth)
    lp_result = irf(lp_model)

    beta_hat = lp_result.values
    beta_se = lp_result.se

    # Step 2: Fit spline with well-conditioned weighted least squares + penalty
    theta = Matrix{T}(undef, n_b, n_response)
    vcov_theta_blocks = Vector{Matrix{T}}(undef, n_response)

    for j in 1:n_response
        w = _smooth_lp_gls_weights(@view beta_se[:, j])
        W = Diagonal(w)
        reg_mat = B_mat' * W * B_mat + lam * R
        reg_mat = (reg_mat + reg_mat') / 2
        reg_inv = robust_inv(Symmetric(reg_mat))
        theta[:, j] = reg_inv * (B_mat' * W * beta_hat[:, j])

        # Full cross-horizon covariance of the LP point IRF honoring `cov_estimator` (PSD)
        Sigma_beta = _lp_shock_irf_covariance(Y, shock_var, horizon, lags, resp_vec,
                                              cov_estimator, j)
        V_j = reg_inv * (B_mat' * W * Sigma_beta * W * B_mat) * reg_inv
        vcov_theta_blocks[j] = (V_j + V_j') / 2
    end

    vcov_theta = zeros(T, n_b * n_response, n_b * n_response)
    for j in 1:n_response
        idx = ((j-1)*n_b + 1):(j*n_b)
        vcov_theta[idx, idx] .= vcov_theta_blocks[j]
    end

    irf_values = B_mat * theta
    irf_se = [sqrt(max(dot(@view(B_mat[h_idx, :]), vcov_theta_blocks[j] * @view(B_mat[h_idx, :])), zero(T)))
              for h_idx in 1:length(horizons), j in 1:n_response]

    residuals = vcat([lp_model.residuals[h+1] for h in horizons]...)
    T_total = sum(T_obs - h - lags for h in horizons)
    dts = _coerce_model_dates(dates; len=T_obs)

    SmoothLPModel{T}(Matrix{T}(Y), shock_var, resp_vec, horizon, lags, basis,
                     theta, vcov_theta, lam, irf_values, Matrix{T}(irf_se),
                     residuals, T_total, cov_estimator, vnames_vec, dts)
end

estimate_smooth_lp(Y::AbstractMatrix, shock_var::Int, horizon::Int; kwargs...) =
    estimate_smooth_lp(Float64.(Y), shock_var, horizon; kwargs...)

"""
    _lp_shock_irf_covariance(Y, shock_var, horizon, lags, response_vars, cov_estimator, jcol;
                             control_vars=collect(1:size(Y, 2))) -> Matrix

Full `(horizon+1)×(horizon+1)` symmetric PSD covariance matrix of the LP shock-coefficient
IRF for response column `jcol` across horizons `0:horizon`, honoring `cov_estimator`:

- `WhiteEstimator`: zero-lag heteroskedasticity-consistent cross-horizon covariance `Ψ' Ψ`
  with HC0/HC1/HC2/HC3 leverage scaling matching `white_vcov`.
- `NeweyWestEstimator`: common-bandwidth kernel HAC on the zero-padded influence matrix `Ψ`
  (guaranteed PSD; reproduces per-horizon `newey_west` on the diagonal when `bandwidth > 0`).
- `DriscollKraayEstimator`: demeaned common-bandwidth kernel HAC on `Ψ` matching `driscoll_kraay`.
"""
function _lp_shock_irf_covariance(Y::AbstractMatrix{T}, shock_var::Int, horizon::Int, lags::Int,
                                  response_vars::Vector{Int}, cov_estimator::AbstractCovarianceEstimator,
                                  jcol::Int;
                                  control_vars::Vector{Int}=collect(1:size(Y, 2))) where {T<:AbstractFloat}
    T_obs = size(Y, 1)
    Hp1 = horizon + 1
    T_span = T_obs - lags
    shock_idx = 2
    Psi = zeros(T, T_span, Hp1)
    bw = zeros(Int, Hp1)
    is_white = cov_estimator isa WhiteEstimator
    is_dk = cov_estimator isa DriscollKraayEstimator
    fixed_bw = (cov_estimator isa NeweyWestEstimator || is_dk) ? cov_estimator.bandwidth : 0

    for h in 0:horizon
        Y_h, X_h, valid_idx = construct_lp_matrices(Y, shock_var, h, lags;
                                                     response_vars=response_vars,
                                                     control_vars=control_vars)
        T_h, k_h = size(X_h)
        XtXinv = _equilibrated_gram_inv(X_h' * X_h)
        B_h = XtXinv * (X_h' * Y_h)
        u = Y_h[:, jcol] - X_h * B_h[:, jcol]
        c = XtXinv[shock_idx, :]

        if is_white
            variant = cov_estimator.variant
            hc1_scale = variant === :hc1 ? sqrt(T(T_h) / T(max(T_h - k_h, 1))) : one(T)
            @inbounds for (i, t) in enumerate(valid_idx)
                xi = @view X_h[i, :]
                fac = if variant === :hc0
                    one(T)
                elseif variant === :hc1
                    hc1_scale
                else
                    h_tt = dot(xi, XtXinv * xi)
                    denom = max(one(T) - h_tt, T(1e-10))
                    variant === :hc2 ? inv(sqrt(denom)) : inv(denom)
                end
                Psi[t - lags, h + 1] = fac * dot(c, xi) * u[i]
            end
        else
            @inbounds for (i, t) in enumerate(valid_idx)
                Psi[t - lags, h + 1] = dot(c, @view X_h[i, :]) * u[i]
            end
            if is_dk && T_h > 0
                active = 1:T_h
                m_h = mean(@view Psi[active, h + 1])
                @inbounds for i in active
                    Psi[i, h + 1] -= m_h
                end
            end
            bw[h + 1] = fixed_bw > 0 ? fixed_bw :
                        (h > 0 ? max(optimal_bandwidth_andrews(u), h + 1) : optimal_bandwidth_andrews(u))
        end
    end

    if is_white
        Sigma = Matrix{T}(Psi' * Psi)
        return (Sigma + Sigma') / 2
    end

    L_common = maximum(bw; init=0)
    k_sym = (cov_estimator isa NeweyWestEstimator || is_dk) ? cov_estimator.kernel : :bartlett
    Sigma = _hac_meat(Psi, L_common, k_sym)
    Sigma = (Sigma + Sigma') / 2
    if size(Sigma, 1) > 0 && minimum(eigvals(Hermitian(Sigma))) < zero(T)
        Sigma = _psd_project(Sigma)
    end
    return Sigma
end

"""
    cumulative_irf(model::LPModel{T}; conf_level::Real=DEFAULT_CI_MACRO) -> LPImpulseResponse{T}

Compute cumulative impulse responses ``\\sum_{s=0}^{h} \\hat{\\beta}_s`` directly from an
estimated [`LPModel`](@ref) with full cross-horizon HAC standard errors accounting for
overlapping-horizon covariance ``\\operatorname{Cov}(\\hat{\\beta}_a, \\hat{\\beta}_b)``.

# Keyword Arguments
- `conf_level::Real=DEFAULT_CI_MACRO`: Nominal confidence level for cumulative IRF bands.
"""
function cumulative_irf(model::LPModel{T}; conf_level::Real=DEFAULT_CI_MACRO) where {T<:AbstractFloat}
    lv = _validate_conf_level(conf_level)
    irf_data = extract_shock_irf(model.B, model.vcov, model.response_vars, 2; conf_level=lv)
    nr = length(model.response_vars)
    ctrl_vars = _lp_control_vars(model)
    cross_cov = [_lp_shock_irf_covariance(model.Y, model.shock_var, model.horizon, model.lags,
                                          model.response_vars, model.cov_estimator, j;
                                          control_vars=ctrl_vars) for j in 1:nr]

    cum_values = cumsum(irf_data.values, dims=1)
    Hp1 = model.horizon + 1
    cum_se = Matrix{T}(undef, Hp1, nr)
    @inbounds for j in 1:nr
        S = cross_cov[j]
        acc = zero(T)
        for h in 1:Hp1
            acc += S[h, h]
            for a in 1:(h - 1)
                acc += S[a, h] + S[h, a]
            end
            cum_se[h, j] = sqrt(max(acc, zero(T)))
        end
    end

    z = T(_conf_z(lv))
    cum_ci_lower = cum_values .- z .* cum_se
    cum_ci_upper = cum_values .+ z .* cum_se
    response_names = model.varnames[model.response_vars]
    shock_name = model.varnames[model.shock_var]
    cov_type_sym = _cov_estimator_symbol(model.cov_estimator)

    LPImpulseResponse{T}(cum_values, cum_ci_lower, cum_ci_upper, cum_se, model.horizon,
                         response_names, shock_name, cov_type_sym, T(lv))
end

"""Fit horizon-by-horizon LP shock IRFs and SEs on a masked set of chronological origins
in `Y` WITHOUT splicing non-adjacent blocks together."""
function _estimate_lp_masked_irf(Y::AbstractMatrix{T}, shock_var::Int, horizon::Int,
                                  origins::Vector{Int}, lags::Int,
                                  response_vars::Vector{Int},
                                  cov_estimator::AbstractCovarianceEstimator) where {T<:AbstractFloat}
    _, n = size(Y)
    n_resp = length(response_vars)
    k = 2 + n * lags
    T_m = length(origins)
    beta_hat = Matrix{T}(undef, horizon + 1, n_resp)
    beta_se = Matrix{T}(undef, horizon + 1, n_resp)

    X_m = Matrix{T}(undef, T_m, k)
    @inbounds for (i, t) in enumerate(origins)
        X_m[i, 1] = one(T)
        X_m[i, 2] = Y[t, shock_var]
        col = 3
        for lag in 1:lags, var in 1:n
            X_m[i, col] = Y[t - lag, var]
            col += 1
        end
    end
    XtX_inv = _equilibrated_gram_inv(X_m' * X_m)

    Y_h = Matrix{T}(undef, T_m, n_resp)
    for h in 0:horizon
        @inbounds for (j, v) in enumerate(response_vars), (i, t) in enumerate(origins)
            Y_h[i, j] = Y[t + h, v]
        end
        B_h = XtX_inv * (X_m' * Y_h)
        U_h = Y_h - X_m * B_h
        V_h = _lp_robust_vcov(X_m, U_h, cov_estimator, h)
        @inbounds for j in 1:n_resp
            beta_hat[h + 1, j] = B_h[2, j]
            idx = (j - 1) * k + 2
            beta_se[h + 1, j] = sqrt(max(V_h[idx, idx], zero(T)))
        end
    end
    return beta_hat, beta_se
end

"""
    _smooth_lp_cv_errors(Y, shock_var, horizon; lambda_grid, k_folds, kwargs...) -> Vector

Blocked k-fold cross-validation errors, one per λ in `lambda_grid`, using non-overlapping
chronological origin masks with an explicit `(lags + horizon)` embargo buffer around each
held-out fold (no gap-splicing across removed interior folds).
"""
function _smooth_lp_cv_errors(Y::AbstractMatrix{T}, shock_var::Int, horizon::Int;
                              lambda_grid::AbstractVector{T}=T.(10.0 .^ (-4:0.5:2)),
                              k_folds::Int=5, kwargs...) where {T<:AbstractFloat}
    _validate_data(Y, "Y")
    T_obs, n = size(Y)
    k_folds >= 2 || throw(ArgumentError(
        "cross_validate_lambda: k_folds must be at least 2, got k_folds=$k_folds."))
    for key in keys(kwargs)
        key in (:lags, :response_vars, :cov_type, :bandwidth, :degree, :n_knots) ||
            throw(ArgumentError(
                "cross_validate_lambda: unknown keyword argument :$key — supported keywords are :lags, :response_vars, :cov_type, :bandwidth, :degree, :n_knots."))
    end
    lags = get(kwargs, :lags, 4)
    resp = collect(Int, get(kwargs, :response_vars, collect(1:n)))
    cvt = get(kwargs, :cov_type, :newey_west)
    bw = get(kwargs, :bandwidth, 0)
    degree = get(kwargs, :degree, 3)
    n_knots = get(kwargs, :n_knots, 4)

    cov_estimator = create_cov_estimator(cvt, T; bandwidth=bw)
    horizons = collect(0:horizon)
    basis = bspline_basis(horizons, degree, n_knots; T=T)
    B_mat = basis.basis_matrix
    R = roughness_penalty_matrix(basis)
    n_b = n_basis(basis)
    n_resp = length(resp)

    t_start, t_end = compute_horizon_bounds(T_obs, horizon, lags)
    n_usable = t_end - t_start + 1
    fold_size = n_usable ÷ k_folds
    min_obs = 2 + n * lags + 5

    fold_mse = fill(T(Inf), length(lambda_grid), k_folds)
    n_valid_folds = 0

    for k in 1:k_folds
        start_k = t_start + (k - 1) * fold_size
        end_k = k == k_folds ? t_end : start_k + fold_size - 1
        test_origins = collect(start_k:end_k)

        # Embargo buffer: exclude any training origin whose outcome [t, t+horizon] or
        # lags [t-lags, t] overlap the held-out block's [start_k - lags, end_k + horizon].
        train_origins = [t for t in t_start:t_end if (t + horizon < start_k) || (t - lags > end_k + horizon)]

        (length(train_origins) < min_obs || length(test_origins) < min_obs) && continue

        try
            beta_train, se_train = _estimate_lp_masked_irf(
                Y, shock_var, horizon, train_origins, lags, resp, cov_estimator)
            beta_test, _ = _estimate_lp_masked_irf(
                Y, shock_var, horizon, test_origins, lags, resp, cov_estimator)

            BtWB = Vector{Matrix{T}}(undef, n_resp)
            BtWbeta = Vector{Vector{T}}(undef, n_resp)
            for j in 1:n_resp
                w_j = _smooth_lp_gls_weights(@view se_train[:, j])
                W_j = Diagonal(w_j)
                BtWB[j] = B_mat' * W_j * B_mat
                BtWbeta[j] = B_mat' * (w_j .* beta_train[:, j])
            end

            n_valid_folds += 1
            for (i, lam) in enumerate(lambda_grid)
                pred = Matrix{T}(undef, horizon + 1, n_resp)
                for j in 1:n_resp
                    reg_mat = BtWB[j] + lam * R
                    reg_mat = (reg_mat + reg_mat') / 2
                    theta_j = robust_inv(Symmetric(reg_mat)) * BtWbeta[j]
                    pred[:, j] = B_mat * theta_j
                end
                fold_mse[i, k] = mean((beta_test .- pred) .^ 2)
            end
        catch _err
            (_is_numerical_fallback_error(_err) || _err isa ArgumentError || _err isa DataValidationError) || rethrow(_err)
            continue
        end
    end

    cv_errors = fill(T(Inf), length(lambda_grid))
    for i in eachindex(lambda_grid)
        finite = filter(isfinite, @view fold_mse[i, :])
        cv_errors[i] = isempty(finite) ? T(Inf) : mean(finite)
    end

    if n_valid_folds == 0 || all(isinf, cv_errors)
        @warn "cross_validate_lambda: all $k_folds folds had insufficient observations (T_obs=$T_obs, horizon=$horizon, lags=$lags); returning first grid value."
    end

    cv_errors
end

"""
    cross_validate_lambda(Y::AbstractMatrix{T}, shock_var::Int, horizon::Int;
                          lambda_grid::Vector{T}=T.(10.0 .^ (-4:0.5:2)),
                          k_folds::Int=5, kwargs...) -> T

Select the optimal smoothing parameter ``\\lambda`` by blocked `k_folds` cross-validation,
minimizing out-of-sample prediction error across candidate penalties in `lambda_grid`.

# Arguments
- `Y::AbstractMatrix{T}`: `T_obs × n` multivariate time-series matrix.
- `shock_var::Int`: Column index of the shock variable in `Y`.
- `horizon::Int`: Maximum impulse response horizon.

# Keyword Arguments
- `lambda_grid::Vector{T}=T.(10.0 .^ (-4:0.5:2))`: Candidate roughness penalty values to evaluate.
- `k_folds::Int=5`: Number of cross-validation folds.
- `kwargs...`: Additional keyword arguments forwarded to [`estimate_smooth_lp`](@ref).

# Returns
- `T`: Penalty value from `lambda_grid` achieving minimum cross-validation error.
"""
function cross_validate_lambda(Y::AbstractMatrix{T}, shock_var::Int, horizon::Int;
                               lambda_grid::AbstractVector{<:Real}=T.(10.0 .^ (-4:0.5:2)),
                               k_folds::Int=5, kwargs...) where {T<:AbstractFloat}
    grid_T = T.(lambda_grid)
    cv_errors = _smooth_lp_cv_errors(Y, shock_var, horizon;
                                     lambda_grid=grid_T, k_folds=k_folds, kwargs...)
    grid_T[argmin(cv_errors)]
end

"""
    irf(model::SmoothLPModel{T}; conf_level::Real=DEFAULT_CI_MACRO) -> LPImpulseResponse{T}
    irf(model::SmoothLPModel{T}, horizon::Int; conf_level::Real=DEFAULT_CI_MACRO) -> LPImpulseResponse{T}

Extract smoothed IRF from SmoothLPModel (default 68% CIs).
"""
function irf(model::SmoothLPModel{T}; conf_level::Real=DEFAULT_CI_MACRO) where {T<:AbstractFloat}
    lv = _validate_conf_level(conf_level)
    z = T(_conf_z(lv))
    ci_lower = model.irf_values .- z .* model.irf_se
    ci_upper = model.irf_values .+ z .* model.irf_se

    response_names = model.varnames[model.response_vars]
    cov_type_sym = _cov_estimator_symbol(model.cov_estimator)
    B_mat = model.spline_basis.basis_matrix
    n_b = n_basis(model.spline_basis)
    n_resp = length(model.response_vars)
    cross_cov = [begin
        idx = ((j - 1) * n_b + 1):(j * n_b)
        S = B_mat * model.vcov_theta[idx, idx] * B_mat'
        (S + S') / 2
    end for j in 1:n_resp]

    LPImpulseResponse{T}(model.irf_values, ci_lower, ci_upper, model.irf_se, model.horizon,
                         response_names, model.varnames[model.shock_var], cov_type_sym, T(lv),
                         cross_cov)
end

function irf(model::SmoothLPModel{T}, horizon::Int; conf_level::Real=DEFAULT_CI_MACRO) where {T<:AbstractFloat}
    _slice_lp_irf(irf(model; conf_level=conf_level), horizon)
end

"""
    compare_smooth_lp(Y::AbstractMatrix{T}, shock_var::Int, horizon::Int;
                      lambda::T=T(1.0), kwargs...) -> NamedTuple

Estimate both standard unpenalized Local Projections and penalized B-spline Smooth Local
Projections on `Y` and report their impulse responses and variance reduction ratio.

# Arguments
- `Y::AbstractMatrix{T}`: `T_obs × n` multivariate time-series matrix.
- `shock_var::Int`: Column index of the shock variable in `Y`.
- `horizon::Int`: Maximum impulse response horizon.

# Keyword Arguments
- `lambda::T=T(1.0)`: Roughness penalty weight applied to the smooth LP estimator.
- `kwargs...`: Additional keyword arguments forwarded to [`estimate_lp`](@ref) and [`estimate_smooth_lp`](@ref).

# Returns
- `NamedTuple`: `(standard_irf, smooth_irf, variance_reduction)` comparing point estimates and mean squared standard errors.
"""
function compare_smooth_lp(Y::AbstractMatrix{T}, shock_var::Int, horizon::Int;
                           lambda::Real=one(T), kwargs...) where {T<:AbstractFloat}
    smooth_only = (:degree, :n_knots)
    lp_kw = (; (k => v for (k, v) in kwargs if !(k in smooth_only))...)
    sm_kw = (; (k => v for (k, v) in kwargs if k !== :conf_level && k !== :control_vars)...)
    std_irf = irf(estimate_lp(Y, shock_var, horizon; lp_kw...))
    sm_irf = irf(estimate_smooth_lp(Y, shock_var, horizon; lambda=lambda, sm_kw...))
    (standard_irf=std_irf, smooth_irf=sm_irf,
     variance_reduction=mean(sm_irf.se.^2) / mean(std_irf.se.^2))
end
