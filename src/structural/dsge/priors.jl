# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Type-1 inverse-gamma prior distribution (`InverseGamma1`) on standard deviations
``\\sigma`` and moment-matching helper `_ig1_from_moments` used by
[`InvGamma1MS`](@ref) and [`@priors`](@ref).
"""


# =============================================================================
# InverseGamma1 — type-1 inverse gamma on σ (not σ²)
# =============================================================================

"""
    InverseGamma1{T<:Real} <: ContinuousUnivariateDistribution

Type-1 inverse-gamma distribution: the distribution of a standard deviation
``\\sigma`` when ``\\sigma^2 \\sim \\mathrm{InverseGamma}(\\nu/2, s/2)``
(type-2 on the variance). Unlike `Distributions.InverseGamma`, which lives on
the variance ``\\sigma^2``, `InverseGamma1` lives directly on ``\\sigma > 0``.
Use [`InvGamma1MS`](@ref)`(mean, std)` to construct from target `(mean, std)`
moments.

Density: ``p(\\sigma) \\propto \\sigma^{-(\\nu+1)} \\exp(-s / (2\\sigma^2))`` on ``\\sigma > 0``.

Moments (for ``\\nu > 2``):
``E[\\sigma] = \\sqrt{s/2}\\,\\Gamma((\\nu-1)/2)/\\Gamma(\\nu/2)``,
``E[\\sigma^2] = s / (\\nu - 2)``.

# Fields
- `s::T`: positive scale parameter ``s > 0``.
- `nu::T`: positive degrees-of-freedom parameter ``\\nu > 0``.
- `v::InverseGamma{T}`: underlying type-2 `InverseGamma(nu / 2, s / 2)` distribution on ``\\sigma^2``.

# See Also
[`InvGamma1MS`](@ref), [`@priors`](@ref)
"""
struct InverseGamma1{T<:Real} <: ContinuousUnivariateDistribution
    s::T
    nu::T
    v::InverseGamma{T}   # distribution of σ²

    function InverseGamma1{T}(s::T, nu::T) where {T<:Real}
        s > 0 || throw(ArgumentError("InverseGamma1 scale s must be positive"))
        nu > 0 || throw(ArgumentError("InverseGamma1 dof ν must be positive"))
        new{T}(s, nu, InverseGamma(nu / 2, s / 2))
    end
end
InverseGamma1(s::T, nu::T) where {T<:Real} = InverseGamma1{T}(s, nu)
InverseGamma1(s::Real, nu::Real) = InverseGamma1(promote(float(s), float(nu))...)

Distributions.minimum(::InverseGamma1{T}) where {T} = zero(T)
Distributions.maximum(::InverseGamma1{T}) where {T} = T(Inf)
Distributions.insupport(::InverseGamma1, x::Real) = x > 0

function Distributions.logpdf(d::InverseGamma1{T}, x::Real) where {T}
    R = promote_type(T, typeof(x))
    x > 0 || return R(-Inf)
    return logpdf(d.v, x^2) + log(2 * x)
end
Distributions.pdf(d::InverseGamma1, x::Real) = exp(logpdf(d, x))
Distributions.cdf(d::InverseGamma1{T}, x::Real) where {T} =
    x <= 0 ? zero(T) : cdf(d.v, T(x)^2)
Distributions.quantile(d::InverseGamma1, p::Real) = sqrt(quantile(d.v, p))
Base.rand(rng::AbstractRNG, d::InverseGamma1) = sqrt(rand(rng, d.v))

function Statistics.mean(d::InverseGamma1{T}) where {T}
    d.nu > 1 || return T(NaN)
    return exp(log(d.s / 2) / 2 + loggamma((d.nu - 1) / 2) - loggamma(d.nu / 2))
end
function Statistics.var(d::InverseGamma1{T}) where {T}
    d.nu > 2 || return T(NaN)
    return d.s / (d.nu - 2) - mean(d)^2
end
Statistics.std(d::InverseGamma1) = sqrt(var(d))

# =============================================================================
# _ig1_from_moments — solve (s, ν) from target mean & std of σ
# =============================================================================

"""
    _ig1_from_moments(m, sd) → InverseGamma1

Solve `(s, ν)` from target mean `m` and std `sd` of ``\\sigma``. Uses
``E[\\sigma^2] = s/(\\nu-2) = m^2 + \\mathrm{sd}^2`` to eliminate `s`, then
bisects on `ν` so that ``E[\\sigma] = m``.
"""
function _ig1_from_moments(m::Float64, sd::Float64)
    c = m^2 + sd^2
    mean_at = nu -> exp(log(c * (nu - 2) / 2) / 2 +
                        loggamma((nu - 1) / 2) - loggamma(nu / 2))
    lo, hi = 2.0 + 1e-10, 1e10
    for _ in 1:500
        mid = (lo + hi) / 2
        if mean_at(mid) < m
            lo = mid
        else
            hi = mid
        end
        hi - lo < 1e-12 * hi && break
    end
    nu = (lo + hi) / 2
    s = c * (nu - 2)
    return InverseGamma1(s, nu)
end
