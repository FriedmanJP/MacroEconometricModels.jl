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
function bspline_basis_value(x::T, i::Int, degree::Int, knots::Vector{T}) where {T<:AbstractFloat}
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
    bspline_basis(horizons::AbstractVector{Int}, degree::Int, n_interior_knots::Int;
                  T::Type{<:AbstractFloat}=Float64) -> BSplineBasis{T}

Construct a clamped B-spline basis matrix evaluated at the specified integer horizons for
smooth local projection estimation.

# Arguments
- `horizons::AbstractVector{Int}`: Horizon points (e.g., `0:H`) at which to evaluate the basis.
- `degree::Int`: Polynomial spline degree (typically `3` for cubic B-splines).
- `n_interior_knots::Int`: Number of evenly spaced interior knots between `minimum(horizons)` and `maximum(horizons)`.

# Keyword Arguments
- `T::Type{<:AbstractFloat}=Float64`: Floating-point element type for the knot vector and basis matrix.

# Returns
- `BSplineBasis{T}`: Basis object storing knots, horizons, and the `length(horizons) × n_basis` evaluation matrix.
"""
function bspline_basis(horizons::AbstractVector{Int}, degree::Int, n_interior_knots::Int;
                       T::Type{<:AbstractFloat}=Float64)
    degree >= 0 || throw(ArgumentError(
        "bspline_basis: spline degree must be non-negative, got degree=$degree — pass degree ≥ 0."))
    n_interior_knots >= 0 || throw(ArgumentError(
        "bspline_basis: n_interior_knots must be non-negative, got n_interior_knots=$n_interior_knots — pass n_interior_knots ≥ 0."))

    h_min, h_max = T(minimum(horizons)), T(maximum(horizons))
    n_b = n_interior_knots + degree + 1

    # Construct clamped knot vector
    knots = if n_interior_knots > 0
        interior = range(h_min, h_max, length=n_interior_knots + 2)[2:end-1]
        vcat(fill(h_min, degree + 1), collect(T, interior), fill(h_max, degree + 1))
    else
        vcat(fill(h_min, degree + 1), fill(h_max, degree + 1))
    end

    basis_matrix = [bspline_basis_value(T(h), j, degree, knots)
                    for h in horizons, j in 1:n_b]

    BSplineBasis{T}(degree, n_interior_knots, knots, basis_matrix, collect(horizons))
end

"""
    roughness_penalty_matrix(basis::BSplineBasis{T}) -> Matrix{T}

Compute roughness penalty matrix R for B-splines (second derivative penalty).
"""
function roughness_penalty_matrix(basis::BSplineBasis{T}) where {T<:AbstractFloat}
    n_b = n_basis(basis)
    h_min, h_max = T(minimum(basis.horizons)), T(maximum(basis.horizons))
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

# Returns
- `SmoothLPModel{T}`: Smoothed local projection model with spline basis, coefficients, smoothed IRFs, and standard errors.
"""
function estimate_smooth_lp(Y::AbstractMatrix{T}, shock_var::Int, horizon::Int;
                            degree::Int=3, n_knots::Int=4, lambda::T=T(0.0),
                            lags::Int=4, response_vars::Vector{Int}=collect(1:size(Y, 2)),
                            cov_type::Symbol=:newey_west, bandwidth::Int=0,
                            varnames::Vector{String}=["y$i" for i in 1:size(Y, 2)]) where {T<:AbstractFloat}
    T_obs, n = size(Y)
    n_response = length(response_vars)
    horizons = collect(0:horizon)

    basis = bspline_basis(horizons, degree, n_knots; T=T)
    n_b = n_basis(basis)
    B_mat = basis.basis_matrix
    R = roughness_penalty_matrix(basis)

    cov_estimator = create_cov_estimator(cov_type, T; bandwidth=bandwidth)

    # Step 1: Standard LP estimates
    lp_model = estimate_lp(Y, shock_var, horizon; lags=lags, response_vars=response_vars,
                           cov_type=cov_type, bandwidth=bandwidth)
    lp_result = irf(lp_model)

    beta_hat = lp_result.values
    beta_se = lp_result.se

    # Step 2: Fit spline with weighted least squares + penalty
    theta = Matrix{T}(undef, n_b, n_response)
    vcov_theta_blocks = Vector{Matrix{T}}(undef, n_response)

    for j in 1:n_response
        w = 1 ./ (beta_se[:, j].^2 .+ eps(T))
        W = Diagonal(w)
        reg_mat = B_mat' * W * B_mat + lambda * R
        theta[:, j] = reg_mat \ (B_mat' * W * beta_hat[:, j])

        reg_inv = inv(reg_mat)
        # Full cross-horizon covariance of the LP point IRF (overlapping-horizon HAC), not the
        # diagonal beta_se.^2 — overlapping LP horizons are strongly correlated, so a diagonal
        # covariance systematically understates the smooth-LP bands.
        Sigma_beta = _lp_shock_irf_covariance(Y, shock_var, horizon, lags, response_vars,
                                              cov_estimator, j)
        vcov_theta_blocks[j] = reg_inv * (B_mat' * W * Sigma_beta * W * B_mat) * reg_inv
    end

    vcov_theta = zeros(T, n_b * n_response, n_b * n_response)
    for j in 1:n_response
        idx = ((j-1)*n_b + 1):(j*n_b)
        vcov_theta[idx, idx] .= vcov_theta_blocks[j]
    end

    irf_values = B_mat * theta
    irf_se = [sqrt(B_mat[h_idx, :]' * vcov_theta_blocks[j] * B_mat[h_idx, :])
              for h_idx in 1:length(horizons), j in 1:n_response]

    residuals = vcat([lp_model.residuals[h+1] for h in horizons]...)
    T_total = sum(T_obs - h - lags for h in horizons)

    SmoothLPModel{T}(Matrix{T}(Y), shock_var, response_vars, horizon, lags, basis,
                     theta, vcov_theta, lambda, irf_values, Matrix{T}(irf_se),
                     residuals, T_total, cov_estimator, varnames)
end

estimate_smooth_lp(Y::AbstractMatrix, shock_var::Int, horizon::Int; kwargs...) =
    estimate_smooth_lp(Float64.(Y), shock_var, horizon; kwargs...)

"""
    _lp_shock_irf_covariance(Y, shock_var, horizon, lags, response_vars, cov_estimator, jcol) -> Matrix

Full `(horizon+1)×(horizon+1)` covariance of the LP shock-coefficient IRF for response column
`jcol`, across horizons. Overlapping LP horizons share future windows and so induce strong
cross-horizon correlation (an MA structure in the overlapping residuals). The diagonal
reproduces the per-horizon Newey–West `beta_se²`; the off-diagonals are the Bartlett-HAC
cross-covariances of the shock-coefficient influence functions
`ψ_{h,t} = (XtXinv[shock, :] · x_{h,t}) · u_{h,t}`, aligned by absolute time `t`. Replacing the
former diagonal-only covariance fixes the systematically too-narrow smooth-LP bands.
"""
function _lp_shock_irf_covariance(Y::AbstractMatrix{T}, shock_var::Int, horizon::Int, lags::Int,
                                  response_vars::Vector{Int}, cov_estimator::AbstractCovarianceEstimator,
                                  jcol::Int) where {T<:AbstractFloat}
    T_obs = size(Y, 1)
    Hp1 = horizon + 1
    shock_idx = 2
    psi = [zeros(T, T_obs) for _ in 1:Hp1]     # absolute-t influence series, one per horizon
    bw = Vector{Int}(undef, Hp1)
    fixed_bw = cov_estimator isa NeweyWestEstimator ? cov_estimator.bandwidth : 0
    for h in 0:horizon
        Y_h, X_h, valid_idx = construct_lp_matrices(Y, shock_var, h, lags; response_vars=response_vars)
        XtXinv = robust_inv(X_h' * X_h)
        B_h = XtXinv * (X_h' * Y_h)
        u = Y_h[:, jcol] - X_h * B_h[:, jcol]
        c = XtXinv[shock_idx, :]
        @inbounds for (i, t) in enumerate(valid_idx)
            psi[h + 1][t] = dot(c, @view X_h[i, :]) * u[i]
        end
        bw[h + 1] = fixed_bw > 0 ? fixed_bw : max(optimal_bandwidth_andrews(u), h + 1)
    end
    Sigma = zeros(T, Hp1, Hp1)
    for a in 0:horizon, b in a:horizon
        rng = (lags + 1):(T_obs - b)          # b >= a ⇒ max(a, b) = b; common sample
        L = max(bw[a + 1], bw[b + 1])
        sa = psi[a + 1]; sb = psi[b + 1]
        omega = zero(T)
        @inbounds for t in rng
            omega += sa[t] * sb[t]
        end
        for j in 1:L
            wj = kernel_weight(j, L, :bartlett, T)
            wj == 0 && continue
            acc = zero(T)
            @inbounds for t in rng
                if t - j >= lags + 1
                    acc += sa[t] * sb[t - j] + sa[t - j] * sb[t]
                end
            end
            omega += wj * acc
        end
        Sigma[a + 1, b + 1] = omega
        Sigma[b + 1, a + 1] = omega
    end
    Sigma
end

"""
    _smooth_lp_cv_errors(Y, shock_var, horizon; lambda_grid, k_folds, kwargs...) -> Vector

k-fold cross-validation errors, one per λ in `lambda_grid`. For each fold the smooth LP is
fit on the training rows and scored against the HELD-OUT unrestricted-LP point IRF (not
against its own fit): `mean((irf(estimate_lp(test)).values .- model.irf_values).^2)`.
Folds too small to form the horizon regression score `Inf` and are excluded; a λ whose
folds are all `Inf` gets `Inf`.
"""
function _smooth_lp_cv_errors(Y::AbstractMatrix{T}, shock_var::Int, horizon::Int;
                              lambda_grid::AbstractVector{T}=T.(10.0 .^ (-4:0.5:2)),
                              k_folds::Int=5, kwargs...) where {T<:AbstractFloat}
    T_obs = size(Y, 1)
    # DGP-05 (#794, #697): reject unknown kwargs — `get` silently swallowed
    # typos such as n_folds (the smoke test passed k_folds = 5 while asking 3).
    for key in keys(kwargs)
        key in (:lags, :response_vars, :cov_type, :bandwidth) ||
            throw(ArgumentError(
                "cross_validate_lambda: unknown keyword argument :$key — supported keywords are :lags, :response_vars, :cov_type, :bandwidth."))
    end
    lags = get(kwargs, :lags, 4)
    resp = get(kwargs, :response_vars, collect(1:size(Y, 2)))
    cvt = get(kwargs, :cov_type, :newey_west)
    bw = get(kwargs, :bandwidth, 0)
    t_start, t_end = compute_horizon_bounds(T_obs, horizon, lags)
    n_usable = t_end - t_start + 1
    fold_size = n_usable ÷ k_folds

    cv_errors = fill(T(Inf), length(lambda_grid))

    for (i, lam) in enumerate(lambda_grid)
        fold_mse = fill(T(Inf), k_folds)
        for k in 1:k_folds
            start_k = t_start + (k - 1) * fold_size
            end_k = k == k_folds ? t_end : start_k + fold_size - 1
            test_idx = collect(start_k:end_k)

            train_mask = trues(T_obs)
            for t in test_idx, h in 0:horizon
                t + h <= T_obs && (train_mask[t + h] = false)
            end
            train_idx = findall(train_mask)

            (length(train_idx) < lags + horizon + 10 ||
             length(test_idx) < lags + horizon + 10) && continue

            try
                model = estimate_smooth_lp(Y[train_idx, :], shock_var, horizon; lambda=lam, kwargs...)
                heldout = irf(estimate_lp(Y[test_idx, :], shock_var, horizon;
                                          lags=lags, response_vars=resp, cov_type=cvt, bandwidth=bw))
                fold_mse[k] = mean((heldout.values .- model.irf_values) .^ 2)
            catch
                fold_mse[k] = T(Inf)
            end
        end
        finite = fold_mse[fold_mse .< Inf]
        cv_errors[i] = isempty(finite) ? T(Inf) : mean(finite)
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
                               lambda_grid::Vector{T}=T.(10.0 .^ (-4:0.5:2)),
                               k_folds::Int=5, kwargs...) where {T<:AbstractFloat}
    cv_errors = _smooth_lp_cv_errors(Y, shock_var, horizon;
                                     lambda_grid=lambda_grid, k_folds=k_folds, kwargs...)
    lambda_grid[argmin(cv_errors)]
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
    cov_type_sym = model.cov_estimator isa NeweyWestEstimator ? :newey_west : :white

    LPImpulseResponse{T}(model.irf_values, ci_lower, ci_upper, model.irf_se, model.horizon,
                         response_names, model.varnames[model.shock_var], cov_type_sym, T(lv))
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
                           lambda::T=T(1.0), kwargs...) where {T<:AbstractFloat}
    std_irf = irf(estimate_lp(Y, shock_var, horizon; kwargs...))
    sm_irf = irf(estimate_smooth_lp(Y, shock_var, horizon; lambda=lambda, kwargs...))
    (standard_irf=std_irf, smooth_irf=sm_irf,
     variance_reduction=mean(sm_irf.se.^2) / mean(std_irf.se.^2))
end
