# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Minnesota prior dummy observations and marginal likelihood for Bayesian VAR.
"""


# =============================================================================
# Dummy Observation Generation
# =============================================================================

"""
    gen_dummy_obs(Y, p, hyper) -> (Y_dummy, X_dummy)

Generate Minnesota prior dummy observations (stacked-dummy / BGR parameterization).
Hyperparameters (see [`MinnesotaHyperparameters`](@ref) for exact conventions): `tau`
(inverse-tightness — larger ⇒ looser), `decay`, `lambda` (sum-of-coefficients), `mu`
(co-persistence), `omega` (residual-covariance prior weight — the number of
replications of the `diag(σ̂)` dummy block; larger ⇒ more prior degrees of freedom
⇒ tighter around the same location `E[Σ] ∝ diag(σ̂²)`). Note `lambda`/`mu` roles are
swapped relative to the reference `BVAR_`/`rfvar3` toolbox.
"""
function gen_dummy_obs(Y::AbstractMatrix{T}, p::Int, hyper::MinnesotaHyperparameters) where {T<:AbstractFloat}
    T_obs, n = size(Y)
    k = 1 + n * p

    sigmas = [univariate_ar_variance(@view Y[:, i]) for i in 1:n]
    y_bar = vec(mean(@view(Y[1:min(p, T_obs), :]), dims=1))

    tau, d, lambda, mu, omega = T(hyper.tau), T(hyper.decay), T(hyper.lambda), T(hyper.mu), T(hyper.omega)

    # Collect dummy blocks
    blocks_Y, blocks_X = Matrix{T}[], Matrix{T}[]

    # AR coefficient prior (diagonal shrinkage)
    push!(blocks_Y, _ar_prior_Y(n, p, sigmas, tau, d))
    push!(blocks_X, _ar_prior_X(n, p, k, sigmas, tau, d))

    # Sum-of-coefficients prior
    lambda > 0 && (push!(blocks_Y, _soc_Y(n, y_bar, lambda)); push!(blocks_X, _soc_X(n, p, k, y_bar, lambda)))

    # Fixed proper diffuse intercept dummy row (independent of mu) so log_marginal_likelihood
    # neither diverges as -n*log(mu) when mu -> Inf nor jumps at mu = 0.
    X_int = zeros(T, 1, k)
    X_int[1, 1] = T(1e-1)
    push!(blocks_Y, zeros(T, 1, n))
    push!(blocks_X, X_int)

    # Dummy initial observation (co-persistence); when mu <= 0 push a zero row so
    # prior degrees of freedom nu_prior remain continuous at mu = 0 (lim_{mu->Inf} == mu=0).
    if mu > 0
        push!(blocks_Y, _dio_Y(n, y_bar, mu))
        push!(blocks_X, _dio_X(n, p, k, y_bar, mu))
    else
        push!(blocks_Y, zeros(T, 1, n))
        push!(blocks_X, zeros(T, 1, k))
    end

    # Covariance prior: omega is the REPLICATION WEIGHT of the diag(σ̂) dummy
    # block (Sims varprior / rfvar3 convention). Each copy adds n rows with
    # X = 0, scaled by √n so that when lambda > 0 (nu_prior - n - 1 = omega_rep * n),
    # the Inverse-Wishart prior mean E[Σ] = S_prior / (nu_prior - n - 1) = diag(σ̂²)
    # exactly for all n and all integer omega >= 1 (rather than shrinking by 1/(n-1)).
    if omega > 0
        cov_scale = sqrt(T(n))
        for _ in 1:max(1, round(Int, omega))
            push!(blocks_Y, cov_scale .* diagm(sigmas))
            push!(blocks_X, zeros(T, n, k))
        end
    end

    vcat(blocks_Y...), vcat(blocks_X...)
end

@float_fallback gen_dummy_obs Y

# Helper functions for dummy observation blocks
function _ar_prior_Y(n, p, sigmas::Vector{T}, tau, d) where {T}
    Y = zeros(T, n * p, n)
    row = 0
    @inbounds for lag in 1:p, i in 1:n
        row += 1
        lag == 1 && (Y[row, i] = sigmas[i] * T(lag)^d / tau)
    end
    Y
end

function _ar_prior_X(n, p, k, sigmas::Vector{T}, tau, d) where {T}
    X = zeros(T, n * p, k)
    row = 0
    @inbounds for lag in 1:p, i in 1:n
        row += 1
        X[row, 1 + (lag-1)*n + i] = sigmas[i] * T(lag)^d / tau
    end
    X
end

function _soc_Y(n, y_bar::Vector{T}, lambda) where {T}
    diagm(y_bar ./ lambda)
end

function _soc_X(n, p, k, y_bar::Vector{T}, lambda) where {T}
    X = zeros(T, n, k)
    @inbounds for i in 1:n, lag in 1:p
        X[i, 1 + (lag-1)*n + i] = y_bar[i] / lambda
    end
    X
end

_dio_Y(n, y_bar::Vector{T}, mu) where {T} = reshape(y_bar ./ mu, 1, n)

function _dio_X(n, p, k, y_bar::Vector{T}, mu) where {T}
    X = zeros(T, 1, k)
    X[1, 1] = one(T) / mu
    @inbounds for lag in 1:p
        X[1, (2 + (lag-1)*n):(1 + lag*n)] .= y_bar ./ mu
    end
    X
end

# =============================================================================
# Marginal Likelihood
# =============================================================================

"""
    log_marginal_likelihood(Y, p, hyper) -> T

Compute the closed-form Normal-Inverse-Wishart log marginal likelihood for a BVAR with
Minnesota dummy-observation prior.

# Arguments
- `Y::AbstractMatrix{T}`: `T_obs × n` time-series data matrix.
- `p::Int`: VAR lag order.
- `hyper::MinnesotaHyperparameters`: Minnesota prior hyperparameters.

# Returns
- `T`: Exact log marginal likelihood including multivariate gamma and normalizing constants.
"""
function log_marginal_likelihood(Y::AbstractMatrix{T}, p::Int, hyper::MinnesotaHyperparameters) where {T<:AbstractFloat}
    n = size(Y, 2)

    Y_d, X_d = gen_dummy_obs(Y, p, hyper)
    T_d = size(Y_d, 1)

    Y_eff, X = construct_var_matrices(Y, p)
    T_eff, k = size(Y_eff, 1), size(X, 2)

    # Augmented data
    Y_aug, X_aug = vcat(Y_d, Y_eff), vcat(X_d, X)
    K_post, K_prior = X_aug'X_aug, X_d'X_d

    # OLS on augmented and prior data
    B_aug = robust_inv(K_post) * (X_aug' * Y_aug)
    B_prior = robust_inv(K_prior) * (X_d' * Y_d)
    S_post = (Y_aug - X_aug * B_aug)' * (Y_aug - X_aug * B_aug)
    S_prior = (Y_d - X_d * B_prior)' * (Y_d - X_d * B_prior)

    nu_prior = T_d - k
    nu_prior <= n - 1 && (@warn "Prior dof too low"; return T(-Inf))
    nu_post = T_eff + nu_prior

    # Full Normal-Inverse-Wishart log marginal likelihood. The data-dimension constant
    # −½·T_eff·n·log π and the multivariate-gamma terms logΓₙ(ν/2) are REQUIRED for the
    # value to be the actual marginal likelihood (and thus valid for cross-lag / cross-model
    # comparison). They are constant in `tau` for a fixed dummy-block structure, so the
    # hyperparameter optimizer is unaffected. See audit F-02.
    # logΓₙ(a) = n(n-1)/4·log π + Σ_{j=1}^n logΓ(a + (1-j)/2)
    logmvgamma(a) = T(n * (n - 1)) / 4 * log(T(π)) + sum(loggamma(a + T(1 - j) / 2) for j in 1:n)

    T(0.5) * n * (logdet_safe(K_prior) - logdet_safe(K_post)) -
    T(0.5) * nu_post * logdet_safe(S_post) +
    T(0.5) * nu_prior * logdet_safe(S_prior) -
    T(0.5) * T_eff * n * log(T(π)) +
    logmvgamma(T(nu_post) / 2) - logmvgamma(T(nu_prior) / 2)
end

@float_fallback log_marginal_likelihood Y

# =============================================================================
# Hyperparameter Optimization
# =============================================================================

"""
    optimize_hyperparameters(Y, p; grid_size=20, tau_range=(0.01, 10.0)) -> MinnesotaHyperparameters

Select the overall Minnesota prior tightness `tau` via one-dimensional grid search maximizing
[`log_marginal_likelihood`](@ref).

# Arguments
- `Y::AbstractMatrix{T}`: `T_obs × n` time-series data matrix.
- `p::Int`: VAR lag order.

# Keyword Arguments
- `grid_size::Int=20`: Number of evenly spaced candidate points in `tau_range`.
- `tau_range::Tuple{Real,Real}=(0.01, 10.0)`: Lower and upper bounds for the `tau` search grid.

# Returns
- `MinnesotaHyperparameters`: Hyperparameter object with the grid-optimal `tau` and default remaining parameters.
"""
function optimize_hyperparameters(Y::AbstractMatrix{T}, p::Int;
    grid_size::Int=20, tau_range::Tuple{Real,Real}=(0.01, 10.0)
) where {T<:AbstractFloat}
    taus = range(T(tau_range[1]), T(tau_range[2]), length=grid_size)
    best_tau, best_ml = T(tau_range[1]), T(-Inf)

    for tau in taus
        ml = log_marginal_likelihood(Y, p, MinnesotaHyperparameters(; tau))
        ml > best_ml && (best_ml = ml; best_tau = tau)
    end
    MinnesotaHyperparameters(; tau=best_tau)
end

@float_fallback optimize_hyperparameters Y

"""
    optimize_hyperparameters_full(Y, p; tau_grid=range(T(0.1), T(5.0), length=10),
                                  lambda_grid=T.([1.0, 5.0, 10.0]),
                                  mu_grid=T.([1.0, 2.0, 5.0])) -> (MinnesotaHyperparameters, T)

Perform a three-dimensional grid search over the Minnesota overall tightness `tau`,
sum-of-coefficients tightness `lambda`, and dummy-initial-observation tightness `mu`
maximizing [`log_marginal_likelihood`](@ref).

# Arguments
- `Y::AbstractMatrix{T}`: `T_obs × n` time-series data matrix.
- `p::Int`: VAR lag order.

# Keyword Arguments
- `tau_grid=range(T(0.1), T(5.0), length=10)`: Candidate grid for overall tightness `tau`.
- `lambda_grid=T.([1.0, 5.0, 10.0])`: Candidate grid for sum-of-coefficients tightness `lambda`.
- `mu_grid=T.([1.0, 2.0, 5.0])`: Candidate grid for initial-observation tightness `mu`.

# Returns
- `(best_hyper::MinnesotaHyperparameters, best_ml::T)`: Grid-optimal hyperparameters and corresponding log marginal likelihood.
"""
function optimize_hyperparameters_full(Y::AbstractMatrix{T}, p::Int;
    tau_grid=range(T(0.1), T(5.0), length=10),
    lambda_grid=T.([1.0, 5.0, 10.0]),
    mu_grid=T.([1.0, 2.0, 5.0])
) where {T<:AbstractFloat}

    best_hyper = MinnesotaHyperparameters(; tau=first(tau_grid), lambda=first(lambda_grid), mu=first(mu_grid))
    best_ml = T(-Inf)

    for tau in tau_grid, lambda in lambda_grid, mu in mu_grid
        hyper = MinnesotaHyperparameters(; tau=T(tau), lambda=T(lambda), mu=T(mu))
        ml = log_marginal_likelihood(Y, p, hyper)
        ml > best_ml && (best_ml = ml; best_hyper = hyper)
    end
    best_hyper, best_ml
end
