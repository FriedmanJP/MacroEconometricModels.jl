# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# MacroEconometricModels.jl — Fat-tailed conditional distributions for the GARCH family
#
# Financial returns are leptokurtic, so a Gaussian conditional likelihood is misspecified.
# Bollerslev's standardized Student-t and Nelson's GED are the standard alternatives.
#
# Every density here is STANDARDIZED to unit variance. That is the whole point: the GARCH
# recursion already owns the scale through `h_t`, so an innovation distribution carrying its
# own free scale would be conflated with it and the model would not be identified. The
# standardizing constants are what make `Var(z_t) = 1` regardless of the shape parameter.
#
# References:
#   Bollerslev, T. (1987). A Conditionally Heteroskedastic Time Series Model for
#     Speculative Prices and Rates of Return. Review of Economics and Statistics 69(3).
#   Nelson, D. B. (1991). Conditional Heteroskedasticity in Asset Returns: A New Approach.
#     Econometrica 59(2), 347–370.


"""
    _vol_dist_nparams(dist) → Int

Number of extra estimated parameters the conditional distribution contributes: `0` for
`:normal`, `1` for `:student_t` and `:ged` (the shape).
"""
_vol_dist_nparams(dist::Symbol) = dist === :normal ? 0 : 1

"""
    _vol_dist_check(dist)

Validate a conditional-distribution symbol.
"""
function _vol_dist_check(dist::Symbol)
    dist in (:normal, :student_t, :ged) || throw(ArgumentError(
        "dist must be :normal, :student_t, or :ged; got :$dist"))
    return nothing
end

"""
    _std_t_logpdf(z, nu) → T

Log density of the **variance-standardized** Student-t with `nu > 2` degrees of freedom.

The raw `t_ν` has variance `ν/(ν−2)`, so `z` is scaled by `s = sqrt((ν−2)/ν)` to give unit
variance:

```math
\\log f(z) = \\log\\Gamma\\!\\left(\\tfrac{\\nu+1}{2}\\right) - \\log\\Gamma\\!\\left(\\tfrac{\\nu}{2}\\right)
- \\tfrac{1}{2}\\log\\!\\left(\\pi(\\nu-2)\\right) - \\tfrac{\\nu+1}{2}\\log\\!\\left(1 + \\tfrac{z^2}{\\nu-2}\\right)
```

Note `π(ν−2)` rather than `πν`: the Jacobian of the standardization is already folded in.
As `ν → ∞` this converges to the standard normal log density.
"""
@inline function _std_t_logpdf_z2(z2::T, nu::T) where {T<:Real}
    return SpecialFunctions.loggamma((nu + one(T)) / 2) -
           SpecialFunctions.loggamma(nu / 2) -
           log(T(π) * (nu - 2)) / 2 -
           (nu + one(T)) / 2 * log1p(z2 / (nu - 2))
end

@inline _std_t_logpdf(z::T, nu::T) where {T<:Real} = _std_t_logpdf_z2(z^2, nu)

"""
    _std_ged_logpdf(z, nu) → T

Log density of the **unit-variance** generalized error distribution with shape `nu > 0`
(Nelson 1991). `nu = 2` is the standard normal, `nu = 1` the Laplace, and `nu < 2` is
fatter-tailed than Gaussian.

```math
f(z) = \\frac{\\nu}{2\\lambda\\,\\Gamma(1/\\nu)}\\exp\\!\\left(-\\left|\\tfrac{z}{\\lambda}\\right|^{\\nu}\\right),
\\qquad \\lambda = \\sqrt{\\Gamma(1/\\nu)\\,/\\,\\Gamma(3/\\nu)}
```

The `λ` above is exactly the constant that makes the variance 1 for every `nu`.
"""
@inline function _std_ged_logpdf_z2(z2::T, nu::T) where {T<:Real}
    lam2 = exp(SpecialFunctions.loggamma(one(T) / nu) -
               SpecialFunctions.loggamma(3 * one(T) / nu))
    log_c = log(nu) - log(T(2)) - T(0.5) * log(lam2) - SpecialFunctions.loggamma(one(T) / nu)
    u = z2 / lam2
    # Guard z2 == 0: avoids 0 * Inf = NaN in ForwardDiff when resid[t] == 0 (u = Dual(0, 0)).
    pow_term = u > zero(u) ? u^(nu / 2) : zero(promote_type(typeof(u), typeof(nu)))
    return log_c - pow_term
end

@inline function _std_ged_logpdf(z::T, nu::T) where {T<:Real}
    return _std_ged_logpdf_z2(z^2, nu)
end

@inline function _vol_innov_logpdf_z2(z2::T, dist::Symbol, shape::T) where {T<:Real}
    if dist === :student_t
        return _std_t_logpdf_z2(z2, shape)
    elseif dist === :ged
        return _std_ged_logpdf_z2(z2, shape)
    else
        return -(log(T(2π)) + z2) / 2
    end
end

"""
    _vol_innov_logpdf(z, dist, shape) → T

Standardized innovation log density for `dist ∈ (:normal, :student_t, :ged)`. `shape` is
ignored for `:normal`.
"""
@inline function _vol_innov_logpdf(z::T, dist::Symbol, shape::T) where {T<:Real}
    return _vol_innov_logpdf_z2(z^2, dist, shape)
end

"""
    _vol_expected_abs_z(dist, shape) → T

Exact `E[|z|]` for a unit-variance standardized innovation `z` under `:normal`,
`:student_t` (ν > 2), or `:ged` (ν > 0). Dual-safe for automatic differentiation.
"""
@inline function _vol_expected_abs_z(dist::Symbol, shape::T) where {T<:Real}
    if dist === :student_t
        return (T(2) * sqrt(shape - T(2)) / ((shape - one(T)) * sqrt(T(π)))) *
               exp(SpecialFunctions.loggamma((shape + one(T)) / 2) -
                   SpecialFunctions.loggamma(shape / 2))
    elseif dist === :ged
        return exp(SpecialFunctions.loggamma(T(2) / shape) -
                   T(0.5) * SpecialFunctions.loggamma(one(T) / shape) -
                   T(0.5) * SpecialFunctions.loggamma(T(3) / shape))
    else
        return sqrt(T(2) / T(π))
    end
end

"""
    _vol_rand_innov(rng, dist, shape) → T

Draw a unit-variance standardized innovation `z` from `:normal`, `:student_t` (ν > 2),
or `:ged` (ν > 0).
"""
function _vol_rand_innov(rng::AbstractRNG, dist::Symbol, shape::T) where {T<:AbstractFloat}
    if dist === :student_t
        nu = Float64(shape)
        scale = sqrt((nu - 2.0) / nu)
        return T(rand(rng, Distributions.TDist(nu)) * scale)
    elseif dist === :ged
        nu = Float64(shape)
        lam = sqrt(exp(SpecialFunctions.loggamma(1.0 / nu) -
                       SpecialFunctions.loggamma(3.0 / nu)))
        g = rand(rng, Distributions.Gamma(1.0 / nu, 1.0))
        sgn = rand(rng) < 0.5 ? -1.0 : 1.0
        return T(sgn * lam * g^(1.0 / nu))
    else
        return randn(rng, T)
    end
end

"""
    _vol_negloglik_dist(h, resid_sq, n, dist, shape) → T

Negative log likelihood of a volatility model under a standardized innovation distribution.

Evaluates directly in `z² = resid_sq[t] / h[t]` (avoiding `sqrt(0.0)` AD singularities when
a return equals the conditional mean exactly).
"""
function _vol_negloglik_dist(h, resid_sq, n::Int, dist::Symbol, shape)
    S = promote_type(eltype(h), eltype(resid_sq), typeof(shape))
    ll = zero(S)
    sh = S(shape)
    @inbounds for t in 1:n
        ht = S(h[t])
        (isfinite(ht) && ht > zero(S)) || return S(1e10)
        z2 = S(resid_sq[t]) / ht
        term = -log(ht) / 2 + _vol_innov_logpdf_z2(z2, dist, sh)
        isfinite(term) || return S(1e10)
        ll += term
    end
    return isfinite(ll) ? -ll : S(1e10)
end

"""
    _vol_loglik_contribs_dist(h, resid_sq, dist, shape) → Vector

Per-observation log-likelihood contributions under a standardized innovation distribution.
Evaluates directly in `z² = resid_sq[t] / h[t]` so `ForwardDiff.Dual`s propagate cleanly
even when `resid_sq[t] == 0`.
"""
function _vol_loglik_contribs_dist(h, resid_sq, dist::Symbol, shape)
    S = promote_type(eltype(h), eltype(resid_sq), typeof(shape))
    ll = Vector{S}(undef, length(h))
    sh = S(shape)
    @inbounds for t in eachindex(h)
        ht = S(h[t])
        z2 = S(resid_sq[t]) / ht
        ll[t] = -log(ht) / 2 + _vol_innov_logpdf_z2(z2, dist, sh)
    end
    return ll
end

"""
    _vol_shape_transform(x, dist) → shape
    _vol_shape_inverse(shape, dist) → x

Map the unconstrained optimizer coordinate to the shape parameter and back.

Student-t needs `ν > 2` for a finite variance (the standardization divides by `ν − 2`), so
the transform is `ν = 2 + exp(x)`; GED needs `ν > 0`, hence `ν = exp(x)`. Both are the
package's usual log-transform pattern for a positivity constraint, and both are then
**clamped** strictly inside their admissible range — `ν ∈ [2.01, 500]` for the t and
`ν ∈ [0.1, 50]` for the GED — see the comment in the body for why the boundary is not merely
theoretical in floating point.
"""
@inline function _vol_shape_transform(x::T, dist::Symbol) where {T<:Real}
    if dist === :student_t
        # Clamped away from 2: the variance standardization divides by (nu - 2), and
        # `2 + exp(x)` rounds to EXACTLY 2.0 in Float64 once x < -37, which would make the
        # density infinite and hand a NaN to the line search. The upper clamp keeps the
        # near-Gaussian region from wandering off to numerically indistinguishable values.
        return clamp(2 + exp(x), T(2.01), T(500))
    elseif dist === :ged
        return clamp(exp(x), T(0.1), T(50))
    else
        return zero(T)
    end
end

@inline function _vol_shape_inverse(shape::T, dist::Symbol) where {T<:Real}
    if dist === :student_t
        return log(max(shape - 2, T(1e-8)))
    elseif dist === :ged
        return log(max(shape, T(1e-8)))
    else
        return zero(T)
    end
end

"""
    _vol_shape_init(dist, ::Type{T}) → T

Starting value in the UNCONSTRAINED coordinate. Student-t starts at `ν ≈ 8` and GED at
`ν = 2` (the Gaussian case), both conventional and safely interior.
"""
function _vol_shape_init(dist::Symbol, ::Type{T}) where {T<:AbstractFloat}
    dist === :student_t && return log(T(6))       # nu = 2 + 6 = 8
    dist === :ged && return log(T(2))           # nu = 2 (Gaussian)
    return zero(T)
end
