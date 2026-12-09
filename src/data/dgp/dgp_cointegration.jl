# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# DGP-01 (#790) / DGP-04 (#793): cointegration, ARDL and panel-VAR simulators.
# The old corner fixture (instant full adjustment, no Γ, one shared trend) is
# replaced by a parametrised VECM with distinct trends and moderate adjustment.


"""
    dgp_vecm(rng=Random.default_rng(); alpha=[-0.3, 0.1, 0.0],
             beta=[1.0, -1.0, 0.0], Gamma=[0.2 0.0 0.0; 0.0 0.2 0.0; 0.0 0.0 0.2],
             mu=nothing, Sigma=nothing, T=400, burn=200, seed=nothing) -> NamedTuple

Simulate a VECM ``\\Delta Y_t = \\alpha\\beta' Y_{t-1} + \\sum_i \\Gamma_i \\Delta Y_{t-i} + \\mu + \\varepsilon_t``
with ``\\varepsilon_t \\sim \\mathcal{N}(0, \\Sigma)``. Default is a 3-variable rank-1 system with distinct dynamics.

# Keyword Arguments
- `alpha=[-0.3, 0.1, 0.0]`: adjustment loadings (vector or ``n \\times r`` matrix).
- `beta=[1.0, -1.0, 0.0]`: cointegrating vector(s) (vector or ``n \\times r`` matrix).
- `Gamma=[0.2 0.0 0.0; 0.0 0.2 0.0; 0.0 0.0 0.2]`: short-run differenced-lag coefficient matrix or vector of matrices.
- `mu=nothing`: drift vector (defaults to zeros).
- `Sigma=nothing`: innovation covariance matrix (defaults to identity).
- `T::Int=400`: retained sample length after burn-in.
- `burn::Int=200`: number of burn-in observations discarded.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `NamedTuple`: `(Y, alpha, beta, Gamma, mu, Sigma, eps)`.
"""
function dgp_vecm(rng::AbstractRNG=Random.default_rng(); alpha=[-0.3, 0.1, 0.0],
                  beta=[1.0, -1.0, 0.0],
                  Gamma=[0.2 0.0 0.0; 0.0 0.2 0.0; 0.0 0.0 0.2],
                  mu=nothing, Sigma=nothing, T::Int=400, burn::Int=200,
                  seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    al = alpha isa AbstractVector ? reshape(Vector{Float64}(alpha), :, 1) :
                                      Matrix{Float64}(alpha)
    be = beta isa AbstractVector ? reshape(Vector{Float64}(beta), :, 1) :
                                   Matrix{Float64}(beta)
    Gs = Gamma isa AbstractMatrix ? [Matrix{Float64}(Gamma)] :
                                     [Matrix{Float64}(g) for g in Gamma]
    n, r = size(be, 1), size(be, 2)
    k = length(Gs)
    Sg = Sigma === nothing ? Matrix{Float64}(I, n, n) : Matrix{Float64}(Sigma)
    L = cholesky(Symmetric(Sg)).L
    mm = mu === nothing ? zeros(n) : Vector{Float64}(mu)
    N = T + burn
    Eps = randn(rng, N, n)
    Y = zeros(N + 1, n)
    for t in 2:(N + 1)
        dy = al * (be' * Y[t - 1, :]) + mm + L * Eps[min(t - 1, N), :]
        for i in 1:min(k, t - 2)
            dy += Gs[i] * (Y[t - i, :] - Y[t - i - 1, :])
        end
        Y[t, :] = Y[t - 1, :] + dy
    end
    keep = (burn + 2):(N + 1)
    return (Y=Y[keep, :], alpha=al, beta=be, Gamma=Gs, mu=mm, Sigma=Sg,
            eps=Eps[(burn + 1):N, :])
end

"""
    dgp_cointreg(rng=Random.default_rng(); beta=[2.0, -1.0], T=500,
                 endog_rho=0.7, sigma_u=1.0, spurious=false, seed=nothing) -> NamedTuple

Simulate a cointegrating regression ``y_t = \\beta' x_t + u_t`` with random-walk regressors
and endogenous errors (``\\operatorname{corr}(u_t, \\Delta x_{t,1}) = \\text{endog\\_rho}``).

# Keyword Arguments
- `beta=[2.0, -1.0]`: cointegrating slope vector.
- `T::Int=500`: sample length.
- `endog_rho::Float64=0.7`: contemporaneous correlation between `u` and ``\\Delta x_1``.
- `sigma_u::Float64=1.0`: standard deviation of regression error `u`.
- `spurious::Bool=false`: if `true`, draw `y` as an independent random walk (no cointegration).
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `NamedTuple`: `(y, X, beta, u)`.
"""
function dgp_cointreg(rng::AbstractRNG=Random.default_rng(); beta=[2.0, -1.0], T::Int=500,
                      endog_rho::Float64=0.7, sigma_u::Float64=1.0,
                      spurious::Bool=false, seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    be = Vector{Float64}(beta)
    m = length(be)
    dx = randn(rng, T, m)
    v = randn(rng, T)
    u = @. sigma_u * (endog_rho * dx[:, 1] + sqrt(1 - endog_rho^2) * v)
    X = cumsum(dx, dims=1)
    y = spurious ? cumsum(randn(rng, T)) : X * be + u
    return (y=y, X=X, beta=be, u=u)
end

"""
    dgp_panel_var(rng=Random.default_rng(); A1=[0.8 0.15; 0.05 0.7], N=30,
                  T=25, mu_sd=1.0, Sigma=nothing, burn=50, seed=nothing) -> NamedTuple

Simulate a Panel VAR(1) ``y_{it} = \\mu_i + A_1 (y_{i,t-1} - \\mu_i) + \\varepsilon_{it}``
with random unit effects ``\\mu_i \\sim \\mathcal{N}(0, \\sigma_\\mu^2 I)`` and per-unit burn-in.

# Keyword Arguments
- `A1=[0.8 0.15; 0.05 0.7]`: ``m \\times m`` autoregressive companion matrix.
- `N::Int=30`: number of cross-sectional units.
- `T::Int=25`: number of retained periods per unit.
- `mu_sd::Float64=1.0`: standard deviation of unit fixed effects ``\\mu_i``.
- `Sigma=nothing`: innovation covariance matrix (defaults to identity).
- `burn::Int=50`: burn-in periods per unit.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `NamedTuple`: `(Y, id, time, A1, mu, Sigma)` with `Y` stacked as ``NT \\times m``.
"""
function dgp_panel_var(rng::AbstractRNG=Random.default_rng(); A1=[0.8 0.15; 0.05 0.7], N::Int=30,
                       T::Int=25, mu_sd::Float64=1.0, Sigma=nothing,
                       burn::Int=50, seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    A = Matrix{Float64}(A1)
    m = size(A, 1)
    Sg = Sigma === nothing ? Matrix{Float64}(I, m, m) : Matrix{Float64}(Sigma)
    L = cholesky(Symmetric(Sg)).L
    Y = zeros(N * T, m)
    id = repeat(1:N, inner=T)
    time = repeat(1:T, outer=N)
    mu = mu_sd .* randn(rng, N, m)
    for i in 1:N
        y = zeros(m)
        for _ in 1:burn
            y = A * y + L * randn(rng, m)
        end
        for t in 1:T
            y = mu[i, :] + A * (y - mu[i, :]) + L * randn(rng, m)
            Y[(i - 1) * T + t, :] .= y
        end
    end
    return (Y=Y, id=id, time=time, A1=A, mu=mu, Sigma=Sg)
end

"""
    dgp_ardl(rng=Random.default_rng(); phi=0.6, beta0=0.8, beta1=0.4,
             rho_x=0.7, c=0.5, T=300, burn=100, seed=nothing) -> NamedTuple

Simulate an ARDL(1,1) process ``y_t = c + \\phi y_{t-1} + \\beta_0 x_t + \\beta_1 x_{t-1} + e_t``
with AR(1) regressor ``x_t`` and long-run multiplier ``\\theta = (\\beta_0 + \\beta_1) / (1 - \\phi)``.

# Keyword Arguments
- `phi::Float64=0.6`: autoregressive coefficient on ``y_{t-1}``.
- `beta0::Float64=0.8`: contemporaneous impact coefficient on ``x_t``.
- `beta1::Float64=0.4`: lagged impact coefficient on ``x_{t-1}``.
- `rho_x::Float64=0.7`: AR(1) persistence of regressor ``x_t``.
- `c::Float64=0.5`: intercept term.
- `T::Int=300`: retained sample length after burn-in.
- `burn::Int=100`: number of burn-in periods discarded.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `NamedTuple`: `(y, x, phi, beta, theta)`.
"""
function dgp_ardl(rng::AbstractRNG=Random.default_rng(); phi::Float64=0.6, beta0::Float64=0.8,
                  beta1::Float64=0.4, rho_x::Float64=0.7, c::Float64=0.5,
                  T::Int=300, burn::Int=100, seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    N = T + burn
    x = zeros(N)
    for t in 2:N
        x[t] = rho_x * x[t - 1] + randn(rng)
    end
    y = zeros(N)
    for t in 2:N
        y[t] = c + phi * y[t - 1] + beta0 * x[t] + beta1 * x[t - 1] + randn(rng)
    end
    keep = (burn + 1):N
    theta = (beta0 + beta1) / (1 - phi)
    return (y=y[keep], x=x[keep], phi=phi, beta=[beta0, beta1], theta=theta)
end

"""
    dgp_nardl(rng=Random.default_rng(); phi=0.6, beta_pos=0.9, beta_neg=0.3,
              rho_x=0.7, T=300, burn=100, seed=nothing) -> NamedTuple

Simulate a nonlinear ARDL(1,1) process with partial-sum decompositions ``x_t^+`` and ``x_t^-``
and asymmetric long-run multipliers ``\\theta^+ = \\beta_{\\text{pos}} / (1 - \\phi)`` and
``\\theta^- = \\beta_{\\text{neg}} / (1 - \\phi)``.

# Keyword Arguments
- `phi::Float64=0.6`: autoregressive coefficient on ``y_{t-1}``.
- `beta_pos::Float64=0.9`: coefficient on positive partial-sum changes ``x_t^+``.
- `beta_neg::Float64=0.3`: coefficient on negative partial-sum changes ``x_t^-``.
- `rho_x::Float64=0.7`: AR(1) persistence of underlying regressor ``x_t``.
- `T::Int=300`: retained sample length after burn-in.
- `burn::Int=100`: number of burn-in periods discarded.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `NamedTuple`: `(y, x, xp, xn, phi, theta_pos, theta_neg)`.
"""
function dgp_nardl(rng::AbstractRNG=Random.default_rng(); phi::Float64=0.6, beta_pos::Float64=0.9,
                   beta_neg::Float64=0.3, rho_x::Float64=0.7, T::Int=300,
                   burn::Int=100, seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    N = T + burn
    x = zeros(N)
    for t in 2:N
        x[t] = rho_x * x[t - 1] + randn(rng)
    end
    dx = [0.0; diff(x)]
    xp = cumsum(max.(dx, 0.0))
    xn = cumsum(min.(dx, 0.0))
    y = zeros(N)
    for t in 2:N
        y[t] = phi * y[t - 1] + beta_pos * xp[t] + beta_neg * xn[t] + randn(rng)
    end
    keep = (burn + 1):N
    return (y=y[keep], x=x[keep], xp=xp[keep], xn=xn[keep], phi=phi,
            theta_pos=beta_pos / (1 - phi), theta_neg=beta_neg / (1 - phi))
end

"""
    dgp_pmg(rng=Random.default_rng(); theta=1.5, N=20, T=50,
            homogeneous=true, burn=50, seed=nothing) -> NamedTuple

Simulate a panel ARDL(1,1) with heterogeneous short-run dynamics and either common
(`homogeneous=true`) or heterogeneous (`homogeneous=false`) long-run slopes ``\\theta_i``.

# Keyword Arguments
- `theta::Float64=1.5`: common (or mean) long-run slope parameter.
- `N::Int=20`: number of cross-sectional units.
- `T::Int=50`: number of retained periods per unit.
- `homogeneous::Bool=true`: if `true`, all units share `theta`; if `false`, unit slopes vary around `theta`.
- `burn::Int=50`: burn-in periods per unit.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `NamedTuple`: `(Y, X, id, theta, theta_i, phi_i)`.
"""
function dgp_pmg(rng::AbstractRNG=Random.default_rng(); theta::Float64=1.5, N::Int=20, T::Int=50,
                 homogeneous::Bool=true, burn::Int=50,
                 seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    Y = zeros(N * T)
    X = zeros(N * T)
    phi_i = 0.4 .+ 0.3 .* rand(rng, N)
    th_i = homogeneous ? fill(theta, N) : theta .+ 0.8 .* randn(rng, N)
    for i in 1:N
        x = 0.0
        y = 0.0
        for _ in 1:burn
            x = 0.7 * x + randn(rng)
            y = phi_i[i] * y + (1 - phi_i[i]) * th_i[i] * x + randn(rng)
        end
        for t in 1:T
            x = 0.7 * x + randn(rng)
            y = phi_i[i] * y + (1 - phi_i[i]) * th_i[i] * x + randn(rng)
            Y[(i - 1) * T + t] = y
            X[(i - 1) * T + t] = x
        end
    end
    return (Y=Y, X=X, id=repeat(1:N, inner=T), theta=theta, theta_i=th_i,
            phi_i=phi_i)
end
