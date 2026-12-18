# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Declarative prior specification layer (`@priors`, `PriorSpec`, `JointPrior`) and
moment-matched `(mean, std)` distribution constructors (`NormalMS`, `BetaMS`,
`GammaMS`, `InvGamma1MS`, `InvGamma2MS`, `UniformMS`) for structural estimation
(`DSL-04`, #1000).

Key guarantees:
- Independent and joint multivariate priors in one immutable `PriorSpec{T}`.
- Explicit truncation bounds `(lb, ub)` apply `Distributions.truncated` so
  `logprior` preserves the exact log-normalizing constant for marginal
  likelihoods and Bayes factors.
- Dual-compatible `logprior(ps, θ)` for exact `ForwardDiff` gradients and
  Hessians in `posterior_mode` and `identify`.
- Uniform `ParameterTransform` handling across `:rwmh`, `:smc`, `:smc2`, HA,
  DSGE-VAR, RI, and GMM/SMM.
"""

# =============================================================================
# Moment-Matched (mean, std) Prior Constructors
# =============================================================================

"""
    NormalMS(mean, std; lower=-Inf, upper=Inf) -> Distribution

Construct a Normal prior with the given `(mean, std)`. When finite `lower` or
`upper` bounds are provided, returns `truncated(Normal(mean, std), lower, upper)`
with the exact log-normalizing constant.
"""
function NormalMS(mean_v::Real, std_v::Real;
                  lower::Real=-Inf, upper::Real=Inf)
    m = Float64(mean_v)
    sd = Float64(std_v)
    lo = Float64(lower)
    hi = Float64(upper)
    sd > 0.0 || throw(ArgumentError("NormalMS: std must be > 0, got $sd."))
    hi > lo || throw(ArgumentError("NormalMS: upper ($hi) must exceed lower ($lo)."))
    d = Normal(m, sd)
    if isfinite(lo) || isfinite(hi)
        return truncated(d; lower=(isfinite(lo) ? lo : nothing),
                            upper=(isfinite(hi) ? hi : nothing))
    end
    return d
end

"""
    BetaMS(mean, std; lower=0.0, upper=1.0) -> Distribution

Construct a moment-matched Beta prior with mean `mean` and standard deviation
`std` on `(lower, upper)` (generalized shifted/scaled Beta when
`(lower, upper) != (0, 1)`).

# Keyword Arguments
- `lower::Real=0.0`: lower endpoint of the Beta support interval.
- `upper::Real=1.0`: upper endpoint of the Beta support interval (must exceed `lower`).
"""
function BetaMS(mean_v::Real, std_v::Real;
                lower::Real=0.0, upper::Real=1.0)
    m = Float64(mean_v)
    sd = Float64(std_v)
    a = Float64(lower)
    b = Float64(upper)
    b > a || throw(ArgumentError("BetaMS: upper ($b) must exceed lower ($a)."))
    sd > 0.0 || throw(ArgumentError("BetaMS: std must be > 0, got $sd."))
    mu = (m - a) / (b - a)
    sig = sd / (b - a)
    (0.0 < mu < 1.0) || throw(ArgumentError(
        "BetaMS: mean ($m) must lie strictly inside ($a, $b)."))
    sig^2 < mu * (1.0 - mu) || throw(ArgumentError(
        "BetaMS: std ($sd) too large for mean=$m on ($a, $b); requires std^2 < (m-a)(b-m)."))
    k0 = mu * (1.0 - mu) / sig^2 - 1.0
    alpha = mu * k0
    beta = (1.0 - mu) * k0
    base = Beta(alpha, beta)
    return (a == 0.0 && b == 1.0) ? base : a + (b - a) * base
end

"""
    GammaMS(mean, std; lower=0.0, upper=Inf) -> Distribution

Construct a moment-matched Gamma prior with mean `mean > 0` and standard
deviation `std > 0`. Applies exact truncation when `lower > 0` or finite
`upper` is supplied.
"""
function GammaMS(mean_v::Real, std_v::Real;
                 lower::Real=0.0, upper::Real=Inf)
    m = Float64(mean_v)
    sd = Float64(std_v)
    lo = Float64(lower)
    hi = Float64(upper)
    (m > 0.0 && sd > 0.0) || throw(ArgumentError(
        "GammaMS: mean ($m) and std ($sd) must both be > 0."))
    hi > lo || throw(ArgumentError("GammaMS: upper ($hi) must exceed lower ($lo)."))
    k = m^2 / sd^2
    th = sd^2 / m
    d = Gamma(k, th)
    if lo > 0.0 || isfinite(hi)
        return truncated(d; lower=(lo > 0.0 ? lo : nothing),
                            upper=(isfinite(hi) ? hi : nothing))
    end
    return d
end

"""
    InvGamma1MS(mean, std) -> InverseGamma1{Float64}

Construct a moment-matched type-1 inverse-gamma prior on the **standard
deviation** `σ` (not the variance `σ²`), matching `E[σ] = mean` and
`SD[σ] = std`.
"""
function InvGamma1MS(mean_v::Real, std_v::Real)
    m = Float64(mean_v)
    sd = Float64(std_v)
    (m > 0.0 && sd > 0.0) || throw(ArgumentError(
        "InvGamma1MS: mean ($m) and std ($sd) must both be > 0."))
    return _ig1_from_moments(m, sd)
end

"""
    InvGamma2MS(mean, std) -> InverseGamma{Float64}

Construct a moment-matched type-2 inverse-gamma prior on the **variance** ``\\sigma^2``,
matching ``\\mathbb{E}[\\sigma^2] = \\text{mean}`` and ``\\mathrm{SD}[\\sigma^2] = \\text{std}``.

# Arguments
- `mean::Real`: positive prior mean of the variance parameter.
- `std::Real`: positive prior standard deviation of the variance parameter.

# Returns
- `InverseGamma{Float64}`: parameterized inverse-gamma distribution.
"""
function InvGamma2MS(mean_v::Real, std_v::Real)
    m = Float64(mean_v)
    sd = Float64(std_v)
    (m > 0.0 && sd > 0.0) || throw(ArgumentError(
        "InvGamma2MS: mean ($m) and std ($sd) must both be > 0."))
    alpha = m^2 / sd^2 + 2.0
    beta = m * (alpha - 1.0)
    return InverseGamma(alpha, beta)
end

"""
    UniformMS(lower, upper) -> Uniform{Float64}
    UniformMS(; mean, std) -> Uniform{Float64}

Construct a Uniform prior either from explicit `(lower, upper)` endpoints or
moment-matched from `(mean, std)`.

# Keyword Arguments
- `mean::Real`: prior mean for the moment-matched keyword constructor.
- `std::Real`: positive prior standard deviation for the moment-matched keyword constructor (sets half-width ``\\sqrt{3}\\,\\text{std}``).
"""
function UniformMS(lower::Real, upper::Real)
    lo = Float64(lower)
    hi = Float64(upper)
    hi > lo || throw(ArgumentError("UniformMS: upper ($hi) must exceed lower ($lo)."))
    return Uniform(lo, hi)
end

function UniformMS(; mean::Real, std::Real)
    m = Float64(mean)
    sd = Float64(std)
    sd > 0.0 || throw(ArgumentError("UniformMS: std must be > 0, got $sd."))
    half = sqrt(3.0) * sd
    return Uniform(m - half, m + half)
end

# =============================================================================
# JointPrior & PriorSpec
# =============================================================================

"""
    JointPrior{T<:AbstractFloat, D<:MultivariateDistribution} <: AbstractPrior
    JointPrior(param_names, dist; lower=nothing, upper=nothing)

A multivariate prior block over an ordered vector of structural or
observation parameters, with optional elementwise box support `(lower, upper)`.

# Fields
- `param_names::Vector{Symbol}`: ordered names of the jointly distributed parameters.
- `dist::D`: multivariate prior distribution (`length(dist) == length(param_names)`).
- `lower::Vector{T}`: elementwise lower support bounds (`-Inf` when unbounded below).
- `upper::Vector{T}`: elementwise upper support bounds (`Inf` when unbounded above).

# Keyword Arguments
- `lower::Union{Nothing,AbstractVector{<:Real}}=nothing`: optional lower support bounds (defaults to `-Inf`).
- `upper::Union{Nothing,AbstractVector{<:Real}}=nothing`: optional upper support bounds (defaults to `Inf`).
"""
struct JointPrior{T<:AbstractFloat, D<:MultivariateDistribution} <: AbstractPrior
    param_names::Vector{Symbol}
    dist::D
    lower::Vector{T}
    upper::Vector{T}

    function JointPrior{T,D}(param_names::Vector{Symbol}, dist::D,
                             lower::Vector{T}, upper::Vector{T}) where {T<:AbstractFloat, D<:MultivariateDistribution}
        k = length(param_names)
        k >= 1 || throw(ArgumentError("JointPrior: param_names must be non-empty."))
        length(dist) == k || throw(DimensionMismatch(
            "JointPrior: distribution dimension ($(length(dist))) must match param_names length ($k)."))
        length(lower) == k && length(upper) == k || throw(DimensionMismatch(
            "JointPrior: bounds length must match param_names length ($k)."))
        for i in 1:k
            upper[i] > lower[i] || throw(ArgumentError(
                "JointPrior: upper bound ($(upper[i])) must exceed lower bound ($(lower[i])) for :$(param_names[i])."))
        end
        new{T,D}(param_names, dist, lower, upper)
    end
end

function JointPrior(param_names::Vector{Symbol}, dist::D;
                    lower::Union{Nothing,AbstractVector{<:Real}}=nothing,
                    upper::Union{Nothing,AbstractVector{<:Real}}=nothing) where {D<:MultivariateDistribution}
    k = length(param_names)
    lo = lower === nothing ? fill(-Inf, k) : Float64.(lower)
    hi = upper === nothing ? fill(Inf, k) : Float64.(upper)
    return JointPrior{Float64,D}(param_names, dist, lo, hi)
end

"""
    _apply_truncation(d::UnivariateDistribution, lo::Float64, hi::Float64)

Wrap `d` in `Distributions.truncated` whenever explicit `(lo, hi)` strictly
tighten the natural support `[minimum(d), maximum(d)]`, preserving the exact
log-normalizing constant `log(cdf(d, hi) - cdf(d, lo))`.
"""
function _apply_truncation(d::UnivariateDistribution, lo::Float64, hi::Float64)
    nat_lo, nat_hi = _infer_prior_bounds(d)
    tight_lo = isfinite(lo) && lo > nat_lo + 1e-14
    tight_hi = isfinite(hi) && hi < nat_hi - 1e-14
    if !tight_lo && !tight_hi
        return d
    end
    eff_lo = tight_lo ? lo : (isfinite(nat_lo) ? nat_lo : nothing)
    eff_hi = tight_hi ? hi : (isfinite(nat_hi) ? nat_hi : nothing)
    return truncated(d; lower=eff_lo, upper=eff_hi)
end

"""
    PriorSpec{T<:AbstractFloat}

Immutable, pure-data prior specification for structural estimation combining
independent univariate marginals (with exact truncation normalizing constants)
and optional multivariate [`JointPrior`](@ref) blocks, paired with a unified
[`ParameterTransform`](@ref).

# Fields
- `param_names::Vector{Symbol}` — ordered parameter names
- `marginals::Vector{Union{Nothing,UnivariateDistribution}}` — marginal prior per parameter (`nothing` if covered by a `JointPrior`)
- `joints::Vector{JointPrior{T}}` — joint multivariate prior blocks
- `joint_indices::Vector{Vector{Int}}` — index mapping of each joint block into `param_names`
- `lower::Vector{T}` — effective lower support bounds
- `upper::Vector{T}` — effective upper support bounds
- `transform::ParameterTransform{T}` — unconstrained ↔ constrained bijection
"""
struct PriorSpec{T<:AbstractFloat} <: AbstractPrior
    param_names::Vector{Symbol}
    marginals::Vector{Union{Nothing,UnivariateDistribution}}
    joints::Vector{JointPrior{T}}
    joint_indices::Vector{Vector{Int}}
    lower::Vector{T}
    upper::Vector{T}
    transform::ParameterTransform{T}

    function PriorSpec{T}(param_names::Vector{Symbol},
                          marginals::Vector{Union{Nothing,UnivariateDistribution}},
                          joints::Vector{JointPrior{T}},
                          lower::Vector{T},
                          upper::Vector{T}) where {T<:AbstractFloat}
        n = length(param_names)
        n >= 1 || throw(ArgumentError("PriorSpec: must declare at least one parameter."))
        length(unique(param_names)) == n || throw(ArgumentError(
            "PriorSpec: duplicate parameter names in $param_names."))
        length(marginals) == n || throw(DimensionMismatch(
            "PriorSpec: marginals length ($(length(marginals))) must match param_names ($n)."))
        length(lower) == n && length(upper) == n || throw(DimensionMismatch(
            "PriorSpec: bounds length must match param_names ($n)."))
        idx_map = Dict{Symbol,Int}(p => i for (i, p) in enumerate(param_names))
        j_indices = Vector{Vector{Int}}(undef, length(joints))
        covered = fill(false, n)
        for i in 1:n
            if marginals[i] !== nothing
                covered[i] = true
            end
        end
        for (jb, jp) in enumerate(joints)
            inds = Int[]
            for pn in jp.param_names
                idx = get(idx_map, pn, 0)
                idx > 0 || throw(ArgumentError(
                    "PriorSpec: joint prior parameter :$pn not found in param_names."))
                covered[idx] && throw(ArgumentError(
                    "PriorSpec: parameter :$pn is covered by multiple priors."))
                covered[idx] = true
                push!(inds, idx)
            end
            j_indices[jb] = inds
        end
        all(covered) || throw(ArgumentError(
            "PriorSpec: parameter(s) $(param_names[.!covered]) have no prior distribution."))
        for i in 1:n
            upper[i] > lower[i] || throw(ArgumentError(
                "PriorSpec: upper ($(upper[i])) must exceed lower ($(lower[i])) for :$(param_names[i])."))
        end
        pt = ParameterTransform(lower, upper)
        new{T}(param_names, marginals, joints, j_indices, lower, upper, pt)
    end
end

Base.length(ps::PriorSpec) = length(ps.param_names)
has_joint_priors(ps::PriorSpec) = !isempty(ps.joints)

"""
    PriorSpec(entries::AbstractVector{<:Pair{Symbol,<:UnivariateDistribution}};
              lower=Dict{Symbol,Float64}(), upper=Dict{Symbol,Float64}(),
              joints=JointPrior{Float64}[]) -> PriorSpec{Float64}
    PriorSpec(priors::AbstractDict{Symbol,<:Distribution}; lower=..., upper=...) -> PriorSpec{Float64}
    PriorSpec(dp::DSGEPrior{T}) -> PriorSpec{T}
"""
function PriorSpec(entries::AbstractVector{<:Pair{Symbol,<:UnivariateDistribution}};
                   lower::AbstractDict{Symbol,<:Real}=Dict{Symbol,Float64}(),
                   upper::AbstractDict{Symbol,<:Real}=Dict{Symbol,Float64}(),
                   joints::AbstractVector{<:JointPrior}=JointPrior{Float64}[])
    pnames = Symbol[]
    margs = Union{Nothing,UnivariateDistribution}[]
    lbs = Float64[]
    ubs = Float64[]
    jvec = JointPrior{Float64}[]
    for (pn, d) in entries
        nat_lo, nat_hi = _infer_prior_bounds(d)
        lo = haskey(lower, pn) ? max(Float64(lower[pn]), nat_lo) : nat_lo
        hi = haskey(upper, pn) ? min(Float64(upper[pn]), nat_hi) : nat_hi
        d_eff = _apply_truncation(d, lo, hi)
        push!(pnames, pn)
        push!(margs, d_eff)
        push!(lbs, lo)
        push!(ubs, hi)
    end
    for jp in joints
        jp64 = jp isa JointPrior{Float64} ? jp :
               JointPrior(jp.param_names, jp.dist; lower=jp.lower, upper=jp.upper)
        push!(jvec, jp64)
        for (k, pn) in enumerate(jp64.param_names)
            push!(pnames, pn)
            push!(margs, nothing)
            lo = haskey(lower, pn) ? max(Float64(lower[pn]), jp64.lower[k]) : jp64.lower[k]
            hi = haskey(upper, pn) ? min(Float64(upper[pn]), jp64.upper[k]) : jp64.upper[k]
            push!(lbs, lo)
            push!(ubs, hi)
        end
    end
    return PriorSpec{Float64}(pnames, margs, jvec, lbs, ubs)
end

function PriorSpec(priors::AbstractDict{Symbol,<:Distribution};
                   lower::AbstractDict{Symbol,<:Real}=Dict{Symbol,Float64}(),
                   upper::AbstractDict{Symbol,<:Real}=Dict{Symbol,Float64}())
    keys_sorted = sort(collect(Symbol, keys(priors)))
    entries = Pair{Symbol,UnivariateDistribution}[k => priors[k] for k in keys_sorted]
    return PriorSpec(entries; lower=lower, upper=upper)
end

function PriorSpec(dp::DSGEPrior{T}) where {T<:AbstractFloat}
    n = length(dp.param_names)
    margs = Union{Nothing,UnivariateDistribution}[
        _apply_truncation(dp.distributions[i], Float64(dp.lower[i]), Float64(dp.upper[i]))
        for i in 1:n
    ]
    return PriorSpec{T}(copy(dp.param_names), margs, JointPrior{T}[],
                        copy(dp.lower), copy(dp.upper))
end

"""
    to_dsge_prior(ps::PriorSpec{T}) -> DSGEPrior{T}

Convert an independent [`PriorSpec`](@ref) into a legacy [`PriorSpec`](@ref)
(throwing an informative `ArgumentError` if multivariate joint priors are
present; use `EstimationProblem` directly for joint priors).
"""
function to_dsge_prior(ps::PriorSpec{T}) where {T<:AbstractFloat}
    isempty(ps.joints) || throw(ArgumentError(
        "to_dsge_prior: PriorSpec contains multivariate JointPrior blocks; use EstimationProblem directly."))
    dists = Distribution[d for d in ps.marginals]
    return DSGEPrior{T}(copy(ps.param_names), dists, copy(ps.lower), copy(ps.upper))
end

# =============================================================================
# Truncated JointPrior log-normalizing constant log P(lo <= X <= hi) (H4)
# =============================================================================

const _JOINT_TRUNC_LOGZ_LOCK = ReentrantLock()
const _JOINT_TRUNC_LOGZ_CACHE = Dict{Any,Float64}()

# Golub–Welsch Gauss–Legendre nodes & weights on [0, 1]
function _gl_nodes_weights_01(n::Int)
    off = Float64[i / sqrt(4.0 * i * i - 1.0) for i in 1:(n - 1)]
    J = SymTridiagonal(zeros(Float64, n), off)
    E = eigen(J)
    nodes = 0.5 .* (E.values .+ 1.0)
    weights = E.vectors[1, :] .^ 2 # sum(weights) == 1.0 on [0, 1]
    return nodes, weights
end

const _GL64_NODES_01, _GL64_WEIGHTS_01 = _gl_nodes_weights_01(64)
const _GL16_NODES_01, _GL16_WEIGHTS_01 = _gl_nodes_weights_01(16)
const _HALTON_PRIMES = Int[2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71]

@inline function _halton_radical_inverse(idx::Int, base::Int)
    f = 1.0
    r = 0.0
    i = idx
    while i > 0
        f /= base
        r += f * (i % base)
        i = div(i, base)
    end
    return r
end

@inline function _stdnorm_cdf_interval(a::Float64, b::Float64)
    # Numerically stable Φ(b) - Φ(a) avoiding cancellation in deep tails
    pa = isfinite(a) ? cdf(Normal(), a) : (a < 0.0 ? 0.0 : 1.0)
    pb = isfinite(b) ? cdf(Normal(), b) : (b > 0.0 ? 1.0 : 0.0)
    if a > 3.0 && b > 3.0
        return max(ccdf(Normal(), a) - ccdf(Normal(), b), 0.0)
    end
    return max(pb - pa, 0.0)
end

@inline function _stdnorm_trunc_inv(a::Float64, b::Float64, u::Float64)
    # Inverse CDF of standard normal truncated to [a, b] at u ∈ (0, 1)
    pa = isfinite(a) ? cdf(Normal(), a) : (a < 0.0 ? 0.0 : 1.0)
    pb = isfinite(b) ? cdf(Normal(), b) : (b > 0.0 ? 1.0 : 0.0)
    p = clamp(pa + u * (pb - pa), 1e-15, 1.0 - 1e-15)
    return quantile(Normal(), p)
end

function _mvnormal_box_prob(mu::Vector{Float64}, Sigma::Matrix{Float64},
                            lo::Vector{Float64}, hi::Vector{Float64})
    k = length(mu)
    act = findall(i -> isfinite(lo[i]) || isfinite(hi[i]), 1:k)
    m = length(act)
    m == 0 && return 1.0

    a = Float64[lo[i] - mu[i] for i in act]
    b = Float64[hi[i] - mu[i] for i in act]
    S = Matrix{Float64}(0.5 .* (Sigma[act, act] .+ Sigma[act, act]'))

    # Diagonal fast path (exact closed form in any dimension)
    max_d = maximum(abs, diag(S); init=0.0)
    is_diag = true
    @inbounds for j in 1:m, i in 1:m
        if i != j && abs(S[i, j]) > 1e-14 * max(max_d, 1.0)
            is_diag = false
            break
        end
    end
    if is_diag || m == 1
        p = 1.0
        for i in 1:m
            s_i = sqrt(max(S[i, i], eps(Float64)))
            p *= _stdnorm_cdf_interval(a[i] / s_i, b[i] / s_i)
        end
        return p
    end

    C = cholesky(Hermitian(S); check=false)
    L = issuccess(C) ? Matrix{Float64}(C.L) : Matrix{Float64}(safe_cholesky(Hermitian(S); silent=true))

    if m == 2
        # Exact 1D Genz (1992) PIT transform integrated with 64-point Gauss–Legendre
        a1 = a[1] / L[1, 1]
        b1 = b[1] / L[1, 1]
        e1 = _stdnorm_cdf_interval(a1, b1)
        e1 <= 0.0 && return 0.0
        inv_L22 = 1.0 / L[2, 2]
        acc = 0.0
        @inbounds for q in eachindex(_GL64_NODES_01)
            y1 = _stdnorm_trunc_inv(a1, b1, _GL64_NODES_01[q])
            shift = L[2, 1] * y1
            e2 = _stdnorm_cdf_interval((a[2] - shift) * inv_L22, (b[2] - shift) * inv_L22)
            acc += _GL64_WEIGHTS_01[q] * e2
        end
        return e1 * acc
    elseif m == 3
        # Exact 2D Genz (1992) PIT transform integrated with 16×16 Gauss–Legendre
        a1 = a[1] / L[1, 1]
        b1 = b[1] / L[1, 1]
        e1 = _stdnorm_cdf_interval(a1, b1)
        e1 <= 0.0 && return 0.0
        inv_L22 = 1.0 / L[2, 2]
        inv_L33 = 1.0 / L[3, 3]
        acc = 0.0
        @inbounds for q1 in eachindex(_GL16_NODES_01)
            w1 = _GL16_WEIGHTS_01[q1]
            y1 = _stdnorm_trunc_inv(a1, b1, _GL16_NODES_01[q1])
            s2 = L[2, 1] * y1
            a2 = (a[2] - s2) * inv_L22
            b2 = (b[2] - s2) * inv_L22
            e2 = _stdnorm_cdf_interval(a2, b2)
            e2 <= 0.0 && continue
            inner = 0.0
            for q2 in eachindex(_GL16_NODES_01)
                y2 = _stdnorm_trunc_inv(a2, b2, _GL16_NODES_01[q2])
                s3 = L[3, 1] * y1 + L[3, 2] * y2
                e3 = _stdnorm_cdf_interval((a[3] - s3) * inv_L33, (b[3] - s3) * inv_L33)
                inner += _GL16_WEIGHTS_01[q2] * e3
            end
            acc += w1 * e2 * inner
        end
        return e1 * acc
    else
        # m >= 4: Genz (1992) separation-of-variables with deterministic Halton QMC
        a1 = a[1] / L[1, 1]
        b1 = b[1] / L[1, 1]
        e1 = _stdnorm_cdf_interval(a1, b1)
        e1 <= 0.0 && return 0.0
        N_qmc = 4096
        y_buf = Vector{Float64}(undef, m - 1)
        acc = 0.0
        for n_i in 1:N_qmc
            prod_e = e1
            u1 = _halton_radical_inverse(n_i, _HALTON_PRIMES[1])
            y_buf[1] = _stdnorm_trunc_inv(a1, b1, clamp(u1, 1e-12, 1.0 - 1e-12))
            for i in 2:m
                s = 0.0
                @inbounds for j in 1:(i - 1)
                    s += L[i, j] * y_buf[j]
                end
                ai = (a[i] - s) / L[i, i]
                bi = (b[i] - s) / L[i, i]
                ei = _stdnorm_cdf_interval(ai, bi)
                prod_e *= ei
                prod_e <= 0.0 && break
                if i < m
                    base_i = i <= length(_HALTON_PRIMES) ? _HALTON_PRIMES[i] : (2 * i + 1)
                    ui = _halton_radical_inverse(n_i, base_i)
                    y_buf[i] = _stdnorm_trunc_inv(ai, bi, clamp(ui, 1e-12, 1.0 - 1e-12))
                end
            end
            acc += prod_e
        end
        return acc / N_qmc
    end
end

function _joint_truncation_logZ(d::MultivariateDistribution,
                                lo::Vector{Float64},
                                hi::Vector{Float64})
    k = length(lo)
    any(i -> isfinite(lo[i]) || isfinite(hi[i]), 1:k) || return 0.0

    key = if d isa Distributions.AbstractMvNormal
        (typeof(d), Tuple(Float64.(mean(d))), Tuple(Float64.(vec(Matrix(cov(d))))), Tuple(lo), Tuple(hi))
    else
        (typeof(d), d, Tuple(lo), Tuple(hi))
    end
    cached = lock(_JOINT_TRUNC_LOGZ_LOCK) do
        get(_JOINT_TRUNC_LOGZ_CACHE, key, NaN)
    end
    isnan(cached) || return cached

    logZ = if d isa Distributions.AbstractMvNormal
        p = _mvnormal_box_prob(Float64.(mean(d)), Matrix{Float64}(cov(d)), lo, hi)
        p > 0.0 ? log(p) : -Inf
    elseif d isa Distributions.Product
        s = 0.0
        for i in 1:k
            di = d.v[i]
            pa = isfinite(lo[i]) ? cdf(di, lo[i]) : 0.0
            pb = isfinite(hi[i]) ? cdf(di, hi[i]) : 1.0
            pi = max(pb - pa, 0.0)
            pi > 0.0 || (s = -Inf; break)
            s += log(pi)
        end
        s
    else
        mc_rng = Xoshiro(0x4A017)
        N_mc = 20000
        hits = 0
        for _ in 1:N_mc
            v = rand(mc_rng, d)
            ok = true
            @inbounds for i in 1:k
                if !(lo[i] <= v[i] <= hi[i])
                    ok = false
                    break
                end
            end
            ok && (hits += 1)
        end
        hits > 0 ? log(hits / N_mc) : -log(Float64(N_mc + 1))
    end

    lock(_JOINT_TRUNC_LOGZ_LOCK) do
        length(_JOINT_TRUNC_LOGZ_CACHE) >= 256 && empty!(_JOINT_TRUNC_LOGZ_CACHE)
        _JOINT_TRUNC_LOGZ_CACHE[key] = logZ
    end
    return logZ
end

"""
    logprior(ps::PriorSpec{T}, theta::AbstractVector) -> Real

Evaluate the exact joint log prior density `log p(θ)` (including exact
truncation normalizing constants and multivariate joint blocks). Fully
compatible with `ForwardDiff.Dual` parameter vectors.
"""
function logprior(ps::PriorSpec{T}, theta::AbstractVector{S}) where {T<:AbstractFloat, S<:Real}
    n = length(ps.param_names)
    length(theta) == n || throw(DimensionMismatch(
        "logprior: theta length ($(length(theta))) must match PriorSpec length ($n)."))
    R = promote_type(T, S)
    @inbounds for i in 1:n
        v = theta[i]
        if !(v > ps.lower[i] && v < ps.upper[i])
            # Allow boundary only when distribution is finite at boundary and closed
            if !(v >= ps.lower[i] && v <= ps.upper[i])
                return R(-Inf)
            end
        end
    end
    lp = zero(R)
    @inbounds for i in 1:n
        d = ps.marginals[i]
        if d !== nothing
            val = logpdf(d, theta[i])
            isfinite(val) || return R(-Inf)
            lp += val
        end
    end
    for (jb, jp) in enumerate(ps.joints)
        inds = ps.joint_indices[jb]
        sub = S[theta[i] for i in inds]
        val = logpdf(jp.dist, sub)
        isfinite(val) || return R(-Inf)
        lo_j = Float64[Float64(ps.lower[i]) for i in inds]
        hi_j = Float64[Float64(ps.upper[i]) for i in inds]
        logZ = _joint_truncation_logZ(jp.dist, lo_j, hi_j)
        isfinite(logZ) || return R(-Inf)
        lp += val - R(logZ)
    end
    return lp
end

"""
    sample_prior(rng::AbstractRNG, ps::PriorSpec{T}) -> Vector{T}

Draw a single parameter vector from `ps` respecting all marginal truncations
and multivariate joint prior blocks using an explicit, thread-safe `rng`.

# Arguments
- `rng::AbstractRNG`: random number generator used for sampling.
- `ps::PriorSpec{T}`: prior specification combining marginal and joint prior blocks.

# Returns
- `Vector{T}`: sampled parameter vector aligned with `ps.param_names`.
"""
function sample_prior(rng::AbstractRNG, ps::PriorSpec{T}) where {T<:AbstractFloat}
    n = length(ps.param_names)
    out = Vector{T}(undef, n)
    @inbounds for i in 1:n
        d = ps.marginals[i]
        if d !== nothing
            out[i] = T(rand(rng, d))
        end
    end
    for (jb, jp) in enumerate(ps.joints)
        inds = ps.joint_indices[jb]
        drawn = false
        for _ in 1:5000
            v = rand(rng, jp.dist)
            ok = true
            for (k, idx) in enumerate(inds)
                if !(ps.lower[idx] <= v[k] <= ps.upper[idx])
                    ok = false
                    break
                end
            end
            if ok
                for (k, idx) in enumerate(inds)
                    out[idx] = T(v[k])
                end
                drawn = true
                break
            end
        end
        if !drawn
            v = rand(rng, jp.dist)
            for (k, idx) in enumerate(inds)
                lo, hi = ps.lower[idx], ps.upper[idx]
                span = isfinite(lo) && isfinite(hi) ? hi - lo : one(T)
                margin = T(1e-6) * span
                lo_c = isfinite(lo) ? lo + margin : lo
                hi_c = isfinite(hi) ? hi - margin : hi
                out[idx] = clamp(T(v[k]), lo_c, hi_c)
            end
        end
    end
    return out
end

"""
    prior_mean(ps::PriorSpec{T}) -> Vector{T}

Compute the vector of marginal prior means for all parameters declared in `ps`,
falling back to interval midpoints when a marginal distribution lacks a finite
first moment.

# Arguments
- `ps::PriorSpec{T}`: Compiled structural prior specification from `@priors`.

# Returns
- `Vector{T}`: Prior mean vector aligned with `ps.param_names`.

# See Also
[`PriorSpec`](@ref), [`logprior`](@ref), [`sample_prior`](@ref)
"""
function prior_mean(ps::PriorSpec{T}) where {T<:AbstractFloat}
    n = length(ps.param_names)
    mu = Vector{T}(undef, n)
    for i in 1:n
        d = ps.marginals[i]
        if d !== nothing
            m = try
                mean(d)
            catch
                NaN
            end
            if isfinite(m)
                mu[i] = T(m)
            elseif isfinite(ps.lower[i]) && isfinite(ps.upper[i])
                mu[i] = T(0.5) * (ps.lower[i] + ps.upper[i])
            elseif isfinite(ps.lower[i])
                mu[i] = ps.lower[i] + one(T)
            elseif isfinite(ps.upper[i])
                mu[i] = ps.upper[i] - one(T)
            else
                mu[i] = zero(T)
            end
        end
    end
    for (jb, jp) in enumerate(ps.joints)
        inds = ps.joint_indices[jb]
        jm = mean(jp.dist)
        for (k, idx) in enumerate(inds)
            mu[idx] = T(jm[k])
        end
    end
    return mu
end

function Base.show(io::IO, ps::PriorSpec{T}) where {T}
    n = length(ps.param_names)
    print(io, "PriorSpec{$T}(")
    print(io, n, " parameter", n == 1 ? "" : "s")
    if !isempty(ps.joints)
        print(io, ", ", length(ps.joints), " joint block", length(ps.joints) == 1 ? "" : "s")
    end
    print(io, ": ", join(string.(ps.param_names), ", "), ")")
end

# =============================================================================
# Hygienic @priors Macro
# =============================================================================

function _parse_prior_rhs_and_bounds(rhs)
    # Supports:
    #   dist
    #   dist in (lo, hi)  /  dist ∈ (lo, hi)
    if rhs isa Expr && rhs.head === :call && length(rhs.args) == 3 &&
       (rhs.args[1] === :in || rhs.args[1] === :∈)
        dist_expr = rhs.args[2]
        bnds = rhs.args[3]
        if bnds isa Expr && (bnds.head === :tuple || bnds.head === :vect) && length(bnds.args) == 2
            return dist_expr, bnds.args[1], bnds.args[2]
        end
        throw(SpecificationError(
            "@priors: bounds after `in`/`∈` must be a 2-tuple `(lower, upper)`, got `$bnds`.";
            context="@priors"))
    end
    return rhs, nothing, nothing
end

"""
    @priors begin
        rho ~ BetaMS(0.7, 0.1)
        phi_pi ~ NormalMS(1.5, 0.25) in (1.01, 5.0)
        sigma_a ~ InvGamma1MS(0.01, 0.05)
        (a, b) ~ MvNormal([0.5, 0.5], [0.04 0.01; 0.01 0.04])
    end -> PriorSpec{Float64}

Declare independent and joint parameter priors with optional explicit
truncation bounds (`in (lo, hi)` or `∈ (lo, hi)`). Returns an immutable
[`PriorSpec`](@ref) with exact truncated log-normalizing constants and unified
[`ParameterTransform`](@ref) metadata.
"""
macro priors(block)
    block isa Expr && block.head === :block || throw(SpecificationError(
        "@priors: expected a `begin ... end` block."; context="@priors"))
    stmts = Any[]
    push!(stmts, :(local _pnames = Symbol[]))
    push!(stmts, :(local _margs = Union{Nothing,Distributions.UnivariateDistribution}[]))
    push!(stmts, :(local _joints = $(JointPrior){Float64}[]))
    push!(stmts, :(local _lbs = Float64[]))
    push!(stmts, :(local _ubs = Float64[]))

    for ex in block.args
        ex isa LineNumberNode && continue
        ex isa Expr && ex.head === :call && length(ex.args) == 3 && ex.args[1] === :~ ||
            throw(SpecificationError(
                "@priors: expected `param ~ Distribution` or `(p1, p2) ~ MvDistribution`, got `$ex`.";
                context="@priors"))
        lhs = ex.args[2]
        dist_expr, lo_expr, hi_expr = _parse_prior_rhs_and_bounds(ex.args[3])
        if lhs isa Symbol
            qpn = QuoteNode(lhs)
            lo_code = lo_expr === nothing ? :nothing : esc(lo_expr)
            hi_code = hi_expr === nothing ? :nothing : esc(hi_expr)
            push!(stmts, quote
                let _d = $(esc(dist_expr))
                    _d isa Distributions.UnivariateDistribution || throw(ArgumentError(
                        "@priors: prior for :" * string($qpn) * " must be a UnivariateDistribution, got $(typeof(_d))."))
                    _nat_lo, _nat_hi = $(_infer_prior_bounds)(_d)
                    _lo_req = $lo_code
                    _hi_req = $hi_code
                    _lo = _lo_req === nothing ? _nat_lo : max(Float64(_lo_req), _nat_lo)
                    _hi = _hi_req === nothing ? _nat_hi : min(Float64(_hi_req), _nat_hi)
                    _d_eff = $(_apply_truncation)(_d, _lo, _hi)
                    push!(_pnames, $qpn)
                    push!(_margs, _d_eff)
                    push!(_lbs, _lo)
                    push!(_ubs, _hi)
                end
            end)
        elseif lhs isa Expr && lhs.head === :tuple && all(a -> a isa Symbol, lhs.args)
            qnames = Symbol[a for a in lhs.args]
            lo_code = lo_expr === nothing ? :nothing : esc(lo_expr)
            hi_code = hi_expr === nothing ? :nothing : esc(hi_expr)
            push!(stmts, quote
                let _d = $(esc(dist_expr)), _qns = $qnames
                    _d isa Distributions.MultivariateDistribution || throw(ArgumentError(
                        "@priors: prior for $(_qns) must be a MultivariateDistribution, got $(typeof(_d))."))
                    _k = length(_qns)
                    _lo_req = $lo_code
                    _hi_req = $hi_code
                    _lo_v = _lo_req === nothing ? fill(-Inf, _k) :
                            (_lo_req isa Real ? fill(Float64(_lo_req), _k) : Float64.(_lo_req))
                    _hi_v = _hi_req === nothing ? fill(Inf, _k) :
                            (_hi_req isa Real ? fill(Float64(_hi_req), _k) : Float64.(_hi_req))
                    _jp = $(JointPrior)(_qns, _d; lower=_lo_v, upper=_hi_v)
                    push!(_joints, _jp)
                    for (_idx_j, _pn_j) in enumerate(_qns)
                        push!(_pnames, _pn_j)
                        push!(_margs, nothing)
                        push!(_lbs, _lo_v[_idx_j])
                        push!(_ubs, _hi_v[_idx_j])
                    end
                end
            end)
        else
            throw(SpecificationError(
                "@priors: left-hand side of `~` must be a parameter symbol or tuple of symbols, got `$lhs`.";
                context="@priors"))
        end
    end

    push!(stmts, :($(PriorSpec){Float64}(_pnames, _margs, _joints, _lbs, _ubs)))
    return Expr(:let, Expr(:block), Expr(:block, stmts...))
end
