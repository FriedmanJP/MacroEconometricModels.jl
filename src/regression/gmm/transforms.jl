# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Parameter transforms for constrained optimization via bijective maps
between constrained (model) and unconstrained (optimizer) spaces.
"""

"""
    ParameterTransform{T<:AbstractFloat}

Bijective parameter transform specification for constrained optimization.

Transform rules per element:
- `(-Inf, Inf)` → identity
- `(0, Inf)` → exp/log
- `(-Inf, 0)` → -exp/-log
- `(a, b)` → logistic: `a + (b-a) / (1 + exp(-x))`

# Fields
- `lower::Vector{T}` — lower bounds (-Inf = unbounded below)
- `upper::Vector{T}` — upper bounds (Inf = unbounded above)
"""
struct ParameterTransform{T<:AbstractFloat}
    lower::Vector{T}
    upper::Vector{T}

    function ParameterTransform{T}(lower::Vector{T}, upper::Vector{T}) where {T<:AbstractFloat}
        length(lower) == length(upper) || throw(DimensionMismatch(
            "ParameterTransform: lower bound length ($(length(lower))) must equal upper bound length ($(length(upper))) — supply matching bound vectors."))
        for i in eachindex(lower)
            lower[i] < upper[i] || throw(ArgumentError(
                "ParameterTransform: lower[$i]=$(lower[i]) must be strictly less than upper[$i]=$(upper[i]) — supply a non-empty parameter interval."))
        end
        new{T}(lower, upper)
    end
end

ParameterTransform(lower::AbstractVector{<:Real}, upper::AbstractVector{<:Real}) =
    let T = float(promote_type(eltype(lower), eltype(upper)))
        ParameterTransform{T}(Vector{T}(lower), Vector{T}(upper))
    end

"""
    to_unconstrained(pt::ParameterTransform{T}, theta::AbstractVector) -> Vector{T}

Map bounded model parameters `theta` from constrained space to unconstrained optimizer
space using identity, shifted-log, or logit bijections determined by `pt.lower` and `pt.upper`.

# Arguments
- `pt::ParameterTransform{T}`: parameter bound specification.
- `theta::AbstractVector`: parameter vector in constrained model space.

# Returns
- `Vector{T}`: transformed unconstrained parameter vector `phi`.
"""
function to_unconstrained(pt::ParameterTransform{T}, theta::AbstractVector) where {T}
    length(theta) == length(pt.lower) || throw(DimensionMismatch(
        "to_unconstrained: length(theta)=$(length(theta)) must equal length(pt.lower)=$(length(pt.lower))."))
    phi = similar(theta, T)
    for i in eachindex(theta)
        th = T(theta[i])
        lo, hi = pt.lower[i], pt.upper[i]
        (isfinite(th) && lo < th < hi) || throw(ArgumentError(
            "to_unconstrained: theta[$i]=$th must lie strictly inside ($lo, $hi)."))
        if isinf(lo) && isinf(hi)
            # Identity
            phi[i] = th
        elseif isinf(hi) && lo == zero(T)
            # (0, Inf) → log
            phi[i] = log(th)
        elseif isinf(hi) && isfinite(lo)
            # (a, Inf) → log(theta - a)
            phi[i] = log(th - lo)
        elseif isinf(lo) && hi == zero(T)
            # (-Inf, 0) → log(-theta)
            phi[i] = log(-th)
        elseif isinf(lo) && isfinite(hi)
            # (-Inf, b) → log(b - theta)
            phi[i] = log(hi - th)
        else
            # (a, b) → logit: log((theta - a) / (b - theta))
            phi[i] = log((th - lo) / (hi - th))
        end
    end
    phi
end

"""
    _nudge_to_interior(pt::ParameterTransform{T}, theta::AbstractVector, caller::AbstractString) -> Vector{T}

Validate that every coordinate of `theta` is finite and lies in `[pt.lower[i], pt.upper[i]]`,
throwing `ArgumentError` if strictly out of bounds, and nudging exact boundary values
(`theta[i] == lower[i]` or `theta[i] == upper[i]`) strictly into the interior so
`to_unconstrained(pt, ...)` produces finite starting values.
"""
function _nudge_to_interior(pt::ParameterTransform{T}, theta::AbstractVector,
                            caller::AbstractString) where {T<:AbstractFloat}
    length(theta) == length(pt.lower) || throw(DimensionMismatch(
        "$caller: length(theta0)=$(length(theta)) must equal length(bounds.lower)=$(length(pt.lower))."))
    out = Vector{T}(undef, length(theta))
    eps_nudge = T(1e-6)
    @inbounds for i in eachindex(theta)
        th = T(theta[i])
        lo, hi = pt.lower[i], pt.upper[i]
        isfinite(th) || throw(ArgumentError("$caller: theta0[$i]=$th must be finite."))
        (lo <= th <= hi) || throw(ArgumentError(
            "$caller: theta0[$i]=$th lies outside bounds [$lo, $hi]."))
        if th == lo
            out[i] = isfinite(hi) ? lo + eps_nudge * (hi - lo) :
                                    lo + eps_nudge * max(abs(lo), one(T))
        elseif th == hi
            out[i] = isfinite(lo) ? hi - eps_nudge * (hi - lo) :
                                    hi - eps_nudge * max(abs(hi), one(T))
        else
            out[i] = th
        end
    end
    return out
end

"""
    to_constrained(pt::ParameterTransform{T}, phi::AbstractVector) -> Vector{T}

Map unconstrained optimizer parameters `phi` back to constrained model space via the
inverse of [`to_unconstrained`](@ref) (identity, exponential, or logistic maps).

# Arguments
- `pt::ParameterTransform{T}`: parameter bound specification.
- `phi::AbstractVector`: unconstrained parameter vector.

# Returns
- `Vector{T}`: parameter vector `theta` respecting `(pt.lower, pt.upper)`.
"""
function to_constrained(pt::ParameterTransform{T}, phi::AbstractVector) where {T}
    theta = similar(phi, T)
    for i in eachindex(phi)
        lo, hi = pt.lower[i], pt.upper[i]
        if isinf(lo) && isinf(hi)
            theta[i] = phi[i]
        elseif isinf(hi) && lo == zero(T)
            theta[i] = exp(phi[i])
        elseif isinf(hi) && isfinite(lo)
            theta[i] = lo + exp(phi[i])
        elseif isinf(lo) && hi == zero(T)
            theta[i] = -exp(phi[i])
        elseif isinf(lo) && isfinite(hi)
            theta[i] = hi - exp(phi[i])
        else
            p = T(phi[i])
            s = p >= zero(T) ? inv(one(T) + exp(-p)) : (e = exp(p); e / (one(T) + e))
            theta[i] = lo + (hi - lo) * s
        end
    end
    theta
end

"""
    _log1pexp(x) -> log(1 + exp(x)), numerically stable

Stable softplus: returns `x` for large `x` (where `log1p(exp(x))` would overflow)
and `log1p(exp(x))` otherwise.
"""
_log1pexp(x::T) where {T<:AbstractFloat} = x > T(35) ? x : log1p(exp(x))

"""
    log_jacobian(pt::ParameterTransform, phi::AbstractVector) -> T

Summed log absolute Jacobian `Σᵢ log|dθᵢ/dφᵢ|` of the inverse transform
(unconstrained → constrained) at `φ`, evaluated stably:

- identity: `0`
- `(a, ∞)` / `(-∞, b)` (exp-based): `φᵢ`
- `(a, b)` (logistic): `log(b−a) − log(1+e^{−φᵢ}) − log(1+e^{φᵢ})`

This is the Jacobian correction added to a log density when sampling in the
unconstrained space (Stan reference manual, constrained-parameter transforms).
"""
function log_jacobian(pt::ParameterTransform{T}, phi::AbstractVector) where {T<:AbstractFloat}
    lj = zero(T)
    for i in eachindex(phi)
        lo, hi = pt.lower[i], pt.upper[i]
        p = T(phi[i])
        if isinf(lo) && isinf(hi)
            # identity: log|1| = 0
        elseif isinf(hi) || isinf(lo)
            # exp-based one-sided transforms: |dθ/dφ| = e^φ
            lj += p
        else
            lj += log(hi - lo) - _log1pexp(-p) - _log1pexp(p)
        end
    end
    return lj
end

"""
    transform_jacobian(pt::ParameterTransform{T}, phi::AbstractVector) -> Matrix{T}

Compute the diagonal Jacobian matrix ``\\partial\\theta / \\partial\\phi`` of the inverse
transformation [`to_constrained`](@ref) at `phi` for delta-method covariance mapping.

# Arguments
- `pt::ParameterTransform{T}`: parameter bound specification.
- `phi::AbstractVector`: unconstrained parameter vector.

# Returns
- `Matrix{T}`: ``k \\times k`` diagonal Jacobian matrix.
"""
function transform_jacobian(pt::ParameterTransform{T}, phi::AbstractVector) where {T}
    n = length(phi)
    J = zeros(T, n, n)
    for i in 1:n
        lo, hi = pt.lower[i], pt.upper[i]
        if isinf(lo) && isinf(hi)
            J[i, i] = one(T)
        elseif isinf(hi) && lo == zero(T)
            J[i, i] = exp(phi[i])
        elseif isinf(hi) && isfinite(lo)
            J[i, i] = exp(phi[i])
        elseif isinf(lo) && hi == zero(T)
            J[i, i] = -exp(phi[i])
        elseif isinf(lo) && isfinite(hi)
            J[i, i] = -exp(phi[i])
        else
            s = inv(one(T) + exp(-abs(T(phi[i]))))
            J[i, i] = (hi - lo) * s * (one(T) - s)
        end
    end
    J
end
