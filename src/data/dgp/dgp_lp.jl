# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# DGP-01 (#790) / DGP-05 (#794): LP simulators — the exemplary `_lpiv_sim`
# promoted to rng-first, plus state-dependent VAR and confounded propensity.


"""
    dgp_lp_iv(rng=Random.default_rng(); T=400, pi1=1.5, theta=1.0, seed=nothing) -> NamedTuple

Simulate an LP-IV dataset with external instrument ``z_t``, endogenous shock
``s_t = \\pi_1 z_t + v_t``, and persistent outcomes loading on ``s_t`` with impact response `theta`.

# Keyword Arguments
- `T::Int=400`: sample length.
- `pi1::Float64=1.5`: first-stage instrument relevance slope.
- `theta::Float64=1.0`: true impact response of outcome ``y_t`` to shock ``s_t``.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `NamedTuple`: `(Y, Z, pi1, theta)` where `Y = [s y x2]`.
"""
function dgp_lp_iv(rng::AbstractRNG=Random.default_rng(); T::Int=400, pi1::Float64=1.5,
                   theta::Float64=1.0, seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    z = randn(rng, T)
    v = randn(rng, T)
    s = pi1 .* z .+ v
    y = zeros(T)
    x2 = zeros(T)
    for t in 2:T
        y[t] = 0.5 * y[t - 1] + theta * s[t] + 0.6 * v[t] + randn(rng)
        x2[t] = 0.3 * x2[t - 1] + 0.4 * s[t] + randn(rng)
    end
    return (Y=hcat(s, y, x2), Z=reshape(z, :, 1), pi1=pi1, theta=theta)
end

"""
    dgp_state_dependent_var(rng=Random.default_rng(); A_exp=[0.8 0.1; 0.0 0.6],
                            A_rec=[0.3 0.0; 0.1 0.2], B0=[1.0 0.0; 0.5 1.0],
                            gamma=3.0, T=2000, burn=200, H=12, seed=nothing) -> NamedTuple

Simulate a smooth-transition two-regime VAR with logistic state weight ``G(z_t)``:
``Y_t = ((1 - G(z_t)) A_{\\text{rec}} + G(z_t) A_{\\text{exp}}) Y_{t-1} + B_0 \\varepsilon_t``.

# Keyword Arguments
- `A_exp=[0.8 0.1; 0.0 0.6]`: expansion-regime autoregressive matrix.
- `A_rec=[0.3 0.0; 0.1 0.2]`: recession-regime autoregressive matrix.
- `B0=[1.0 0.0; 0.5 1.0]`: structural impact matrix.
- `gamma::Float64=3.0`: logistic transition steepness parameter.
- `T::Int=2000`: retained sample length after burn-in.
- `burn::Int=200`: number of burn-in periods discarded.
- `H::Int=12`: horizon for exact regime-specific population IRFs `irf_exp` and `irf_rec`.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `NamedTuple`: `(Y, G, z, A_exp, A_rec, B0, irf_exp, irf_rec)`.
"""
function dgp_state_dependent_var(rng::AbstractRNG=Random.default_rng();
                                 A_exp=[0.8 0.1; 0.0 0.6],
                                 A_rec=[0.3 0.0; 0.1 0.2],
                                 B0=[1.0 0.0; 0.5 1.0], gamma::Float64=3.0,
                                 T::Int=2000, burn::Int=200, H::Int=12,
                                 seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    Ae = Matrix{Float64}(A_exp)
    Ar = Matrix{Float64}(A_rec)
    B = Matrix{Float64}(B0)
    n = size(Ae, 1)
    N = T + burn
    z = zeros(N)
    for t in 2:N
        z[t] = 0.9 * z[t - 1] + randn(rng)
    end
    G = @. 1 / (1 + exp(-gamma * z))
    Eps = randn(rng, N, n)
    Y = zeros(N, n)
    y = zeros(n)
    for t in 1:N
        y = ((1 - G[t]) * Ar + G[t] * Ae) * y + B * Eps[t, :]
        Y[t, :] .= y
    end
    keep = (burn + 1):N
    return (Y=Y[keep, :], G=G[keep], z=z[keep], A_exp=Ae, A_rec=Ar, B0=B,
            irf_exp=true_var_irf(Ae, B, H + 1), irf_rec=true_var_irf(Ar, B, H + 1))
end

"""
    dgp_propensity(rng=Random.default_rng(); beta_ps=[0.5, 0.3], tau=1.0,
                   gamma_y=[0.7, -0.4], confounding=true, N=2000, seed=nothing) -> NamedTuple

Simulate a binary-treatment observational dataset with logistic propensity scores
``p(X) = \\operatorname{logistic}(X\\beta_{\\text{ps}})`` and optional covariate confounding.

# Keyword Arguments
- `beta_ps=[0.5, 0.3]`: propensity-score logit slope vector.
- `tau::Float64=1.0`: constant treatment effect (ATT/ATE).
- `gamma_y=[0.7, -0.4]`: untreated potential outcome slope vector on `X`.
- `confounding::Bool=true`: include `X * gamma_y` in untreated outcomes when `true`.
- `N::Int=2000`: number of observations.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `NamedTuple`: `(Y, D, X, tau, beta_ps, att, ps)`.
"""
function dgp_propensity(rng::AbstractRNG=Random.default_rng(); beta_ps=[0.5, 0.3], tau::Float64=1.0,
                        gamma_y=[0.7, -0.4], confounding::Bool=true,
                        N::Int=2000, seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    n = N
    bp = Vector{Float64}(beta_ps)
    gy = Vector{Float64}(gamma_y)
    k = length(bp)
    X = randn(rng, n, k)
    ps = 1 ./ (1 .+ exp.(-(X * bp)))
    D = rand(rng, n) .< ps
    Y0 = (confounding ? X * gy : zeros(n)) + randn(rng, n)
    Y = Y0 + tau * D
    return (Y=Y, D=D, X=X, tau=tau, beta_ps=bp, att=tau, ps=ps)
end

"""
    dgp_hac(rng=Random.default_rng(); rho=0.5, T=2000, k=1,
            x_first=false, seed=nothing) -> NamedTuple

Simulate a regression design with AR(1) errors ``u_t = \\rho u_{t-1} + \\varepsilon_t``
(``u_1 = 0``) and iid Gaussian regressors ``X = [1,\\, \\tilde{X}]`` for HAC variance testing,
returning the exact population long-run variance ``1 / (1 - \\rho)^2``.

# Keyword Arguments
- `rho::Float64=0.5`: AR(1) error persistence parameter.
- `T::Int=2000`: sample length.
- `k::Int=1`: number of non-constant standard normal regressors (`0` yields an intercept-only matrix).
- `x_first::Bool=false`: draw `X` before `u` when `true` (default draws `u` first).
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `NamedTuple`: `(X, u, rho, lrv)`.
"""
function dgp_hac(rng::AbstractRNG=Random.default_rng(); rho::Float64=0.5, T::Int=2000, k::Int=1,
                 x_first::Bool=false, seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    if x_first
        X = k > 0 ? hcat(ones(T), randn(rng, T, k)) : ones(T, 1)
        u = rho == 0.0 ? randn(rng, T) : _ar1_errors(rng, rho, T)
    else
        u = _ar1_errors(rng, rho, T)
        X = k > 0 ? hcat(ones(T), randn(rng, T, k)) : ones(T, 1)
    end
    return (X=X, u=u, rho=rho, lrv=1 / (1 - rho)^2)
end

# AR(1) errors with u_1 = 0 (legacy inline-loop convention, DGP-05 #794).
function _ar1_errors(rng::AbstractRNG, rho::Float64, T::Int)
    u = zeros(T)
    for t in 2:T
        u[t] = rho * u[t-1] + randn(rng)
    end
    return u
end
