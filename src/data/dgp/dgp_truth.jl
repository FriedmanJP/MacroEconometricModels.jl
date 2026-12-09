# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# DGP-01 (#790): analytic truth helpers living next to the simulators —
# closed-form moments a recovery assertion compares against.


"""
    true_arma_spectrum(phi, theta, sigma, freqs) -> Vector{Float64}

Compute the exact population spectral density of a stationary ARMA(p, q) process:
``S(\\omega) = \\frac{\\sigma^2}{2\\pi} \\frac{|1 + \\sum_j \\theta_j e^{-ij\\omega}|^2}{|1 - \\sum_j \\phi_j e^{-ij\\omega}|^2}``.

# Arguments
- `phi::AbstractVector`: autoregressive lag coefficients ``(\\phi_1, \\dots, \\phi_p)``.
- `theta::AbstractVector`: moving-average lag coefficients ``(\\theta_1, \\dots, \\theta_q)``.
- `sigma::Real`: innovation standard deviation.
- `freqs::AbstractVector`: angular frequencies ``\\omega \\in [0, \\pi]``.

# Returns
- `Vector{Float64}`: population spectral density evaluated at `freqs`.
"""
function true_arma_spectrum(phi::AbstractVector, theta::AbstractVector,
                            sigma::Real, freqs::AbstractVector)
    ph, th = Vector{Float64}(phi), Vector{Float64}(theta)
    # No @. here: sum() over a generator must not be dotted.
    out = Vector{Float64}(undef, length(freqs))
    for (i, w) in enumerate(freqs)
        ar = 1 - sum(ph[j] * exp(-im * j * w) for j in eachindex(ph); init=0.0im)
        ma = 1 + sum(th[j] * exp(-im * j * w) for j in eachindex(th); init=0.0im)
        out[i] = sigma^2 / (2pi) * abs2(ma) / abs2(ar)
    end
    return out
end

"""
    true_mm_aggregate(F, Lambda_Q; weights=[1.0, 2.0, 3.0, 2.0, 1.0]) -> Matrix{Float64}

Apply Mariano–Murasawa temporal aggregation to a monthly factor path `F` to obtain the
exact quarterly common signal ``\\Lambda_Q \\sum_{\\ell=1}^{5} w_\\ell F_{t-\\ell+1}``.

# Arguments
- `F::AbstractMatrix`: ``T \\times r`` monthly factor path.
- `Lambda_Q::AbstractMatrix`: ``n_Q \\times r`` quarterly loading matrix.

# Keyword Arguments
- `weights=[1.0, 2.0, 3.0, 2.0, 1.0]`: length-5 Mariano–Murasawa aggregation weights.

# Returns
- `Matrix{Float64}`: ``T \\times n_Q`` aggregated quarterly common component (zero for `t < 5`).
"""
function true_mm_aggregate(F::AbstractMatrix, Lambda_Q::AbstractMatrix;
                           weights=[1.0, 2.0, 3.0, 2.0, 1.0])
    T = size(F, 1)
    out = zeros(T, size(Lambda_Q, 1))
    for t in 5:T
        Fp = sum(weights[l] * F[t - l + 1, :] for l in 1:5)
        out[t, :] = Lambda_Q * Fp
    end
    return out
end

"""
    true_logit_ame(X, beta) -> Vector{Float64}

Compute closed-form average marginal effects ``\\overline{p(1 - p)}\\,\\beta`` for a
binary logit model evaluated at design matrix `X` and coefficient vector `beta`.

# Arguments
- `X::AbstractMatrix`: ``N \\times k`` regressor matrix.
- `beta::AbstractVector`: length-``k`` logit coefficient vector.

# Returns
- `Vector{Float64}`: length-``k`` vector of average marginal effects.
"""
function true_logit_ame(X::AbstractMatrix, beta::AbstractVector)
    be = Vector{Float64}(beta)
    p = 1 ./ (1 .+ exp.(-(X * be)))
    return mean(p .* (1 .- p)) .* be
end

"""
    true_probit_ame(X, beta) -> Vector{Float64}

Compute closed-form average marginal effects ``\\overline{\\phi(X\\beta)}\\,\\beta`` for a
binary probit model evaluated at design matrix `X` and coefficient vector `beta`.

# Arguments
- `X::AbstractMatrix`: ``N \\times k`` regressor matrix.
- `beta::AbstractVector`: length-``k`` probit coefficient vector.

# Returns
- `Vector{Float64}`: length-``k`` vector of average marginal effects.
"""
function true_probit_ame(X::AbstractMatrix, beta::AbstractVector)
    be = Vector{Float64}(beta)
    return mean(pdf.(Normal(), X * be)) .* be
end
