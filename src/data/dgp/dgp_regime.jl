# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# DGP-01 (#790) / DGP-11 (#800): regime-switching simulators (MS, SETAR,
# LSTAR, ESTR) returning the true state/transition path for classification
# and correlation asserts.


"""
    dgp_regime_switching(rng=Random.default_rng(); kind=:ms, T=600, burn=100,
                         mu=(-1.0, 3.0), phi=0.4, sigma=0.6,
                         P=[0.9 0.1; 0.15 0.85], phi_lo=0.8, phi_hi=0.3,
                         c=0.0, d=1, gamma=3.0, c_lo=0.0, c_hi=0.0,
                         seed=nothing) -> NamedTuple

Simulate a univariate nonlinear regime-switching process returning the series and true
latent state or smooth transition weights:

- `:ms`: two-state mean-switching MS-AR(1) returning `(y, s, mu, phi, P)`.
- `:setar`: self-exciting threshold AR(1) returning `(y, regime, phi_lo, phi_hi, c)`.
- `:lstar`: logistic STAR(1) returning `(y, G, phi_lo, phi_hi, gamma, c)`.
- `:estr`: exponential STAR(1) returning `(y, G, phi_lo, phi_hi, gamma, c)`.

# Keyword Arguments
- `kind::Symbol=:ms`: model family (`:ms`, `:setar`, `:lstar`, or `:estr`).
- `T::Int=600`: retained sample length after burn-in.
- `burn::Int=100`: number of burn-in observations discarded.
- `mu=(-1.0, 3.0)`: tuple of state means for `:ms`.
- `phi::Float64=0.4`: AR(1) persistence for `:ms`.
- `sigma::Float64=0.6`: innovation standard deviation across all model kinds.
- `P=[0.9 0.1; 0.15 0.85]`: ``2 \\times 2`` Markov transition probability matrix for `:ms`.
- `phi_lo::Float64=0.8`: lower-regime AR(1) slope for `:setar`, `:lstar`, and `:estr`.
- `phi_hi::Float64=0.3`: upper-regime AR(1) slope for `:setar`, `:lstar`, and `:estr`.
- `c::Float64=0.0`: threshold location parameter.
- `d::Int=1`: delay lag for the threshold variable ``y_{t-d}``.
- `gamma::Float64=3.0`: transition smoothness parameter for `:lstar` and `:estr`.
- `c_lo::Float64=0.0`: lower-regime intercept for `:lstar` and `:estr`.
- `c_hi::Float64=0.0`: upper-regime intercept for `:lstar` and `:estr`.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.
"""
function dgp_regime_switching(rng::AbstractRNG=Random.default_rng(); kind::Symbol=:ms, T::Int=600,
                              burn::Int=100, mu=(-1.0, 3.0), phi::Float64=0.4,
                              sigma::Float64=0.6, P=[0.9 0.1; 0.15 0.85],
                              phi_lo::Float64=0.8, phi_hi::Float64=0.3,
                              c::Float64=0.0, d::Int=1, gamma::Float64=3.0,
                              c_lo::Float64=0.0, c_hi::Float64=0.0,
                              seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    N = T + burn
    if kind === :ms
        Pm = Matrix{Float64}(P)
        s = Vector{Int}(undef, N)
        s[1] = 1
        for t in 2:N
            s[t] = rand(rng) < Pm[s[t - 1], 1] ? 1 : 2
        end
        y = zeros(N)
        z = 0.0
        for t in 2:N
            z = phi * z + sigma * randn(rng)
            y[t] = mu[s[t]] + z
        end
        keep = (burn + 1):N
        return (y=y[keep], s=s[keep], mu=mu, phi=phi, P=Pm)
    elseif kind === :setar
        y = zeros(N)
        reg = zeros(Int, N)
        for t in 2:N
            lo = y[max(t - d, 1)] <= c
            reg[t] = lo ? 1 : 2
            y[t] = (lo ? phi_lo : phi_hi) * y[t - 1] + sigma * randn(rng)
        end
        keep = (burn + 1):N
        return (y=y[keep], regime=reg[keep], phi_lo=phi_lo, phi_hi=phi_hi, c=c)
    elseif kind === :lstar || kind === :estr
        y = zeros(N)
        G = zeros(N)
        for t in 2:N
            yd = y[max(t - d, 1)]
            G[t] = kind === :lstar ? 1 / (1 + exp(-gamma * (yd - c))) :
                                     1 - exp(-gamma * (yd - c)^2)
            y[t] = c_lo + phi_lo * y[t - 1] +
                   G[t] * ((c_hi - c_lo) + (phi_hi - phi_lo) * y[t - 1]) +
                   sigma * randn(rng)
        end
        keep = (burn + 1):N
        return (y=y[keep], G=G[keep], phi_lo=phi_lo, phi_hi=phi_hi,
                gamma=gamma, c=c)
    else
        throw(ArgumentError("unknown kind :$kind (ms|setar|lstar|estr)"))
    end
end
