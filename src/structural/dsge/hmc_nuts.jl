# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Pure-Julia Hamiltonian Monte Carlo (`HMC`) and No-U-Turn Sampler (`NUTS`) for
Bayesian DSGE estimation with zero external dependencies.

Implements:
- `HMC <: AbstractEstimator` — fixed-trajectory Hamiltonian Monte Carlo with
  dual-averaging step-size tuning and diagonal/dense mass-matrix adaptation.
- `NUTS <: AbstractEstimator` — Hoffman & Gelman (2014) Algorithm 6 /
  Betancourt (2017) multinomial No-U-Turn Sampler with generalized U-turn
  termination, windowed Welford mass-matrix adaptation, and Nesterov dual
  averaging.
- `_hmc_sample`, `_nuts_sample` — core unconstrained-space samplers shared by
  `estimate(::EstimationProblem, ::HMC/NUTS)` and `estimate_dsge_bayes`.
- Thread-count-invariant (`1T == NT`) multi-chain parallel execution.

References:
- Neal, R. M. (2011). MCMC using Hamiltonian dynamics. *Handbook of Markov
  Chain Monte Carlo*, 2(11), 2.
- Hoffman, M. D. & Gelman, A. (2014). The No-U-Turn Sampler: Adaptively Setting
  Path Lengths in Hamiltonian Monte Carlo. *JMLR*, 15(1), 1593–1623.
- Betancourt, M. (2017). A Conceptual Introduction to Hamiltonian Monte Carlo.
  arXiv:1701.02434.
"""

# =============================================================================
# Typed Estimator Structs (<: AbstractEstimator)
# =============================================================================

"""
    HMC(; n_draws=1000, burnin=500, n_warmup=nothing, n_chains=1, step_size=0.0,
          n_leapfrog=10, adapt_step_size=true, adapt_delta=0.65,
          mass_matrix=:diagonal, keep_burnin=false) <: AbstractEstimator

Pure-Julia Hamiltonian Monte Carlo estimator sampling in unconstrained
prior-transformed space using exact reverse-mode Kalman/RE adjoint gradients
(with `ForwardDiff` / finite-difference fallback).

# Fields
- `n_draws::Int`: total draws per chain including warmup/burn-in (default `1000`).
- `burnin::Int`: warmup draws used for step-size and mass-matrix adaptation and
  discarded unless `keep_burnin=true` (default `500`).
- `n_chains::Int`: number of independent parallel chains (default `1`).
- `step_size::Float64`: initial leapfrog step size (`0.0` triggers automatic
  selection via Hoffman–Gelman Algorithm 4).
- `n_leapfrog::Int`: number of leapfrog integration steps per proposal (default `10`).
- `adapt_step_size::Bool`: enable dual-averaging step-size tuning during warmup (default `true`).
- `adapt_delta::Float64`: target Metropolis acceptance rate in `(0, 1)` (default `0.65`).
- `mass_matrix::Symbol`: inverse mass matrix adaptation (`:diagonal`, `:dense`, or `:identity`).
- `keep_burnin::Bool`: retain warmup draws in the returned posterior (default `false`).
"""
struct HMC <: AbstractEstimator
    n_draws::Int
    burnin::Int
    n_chains::Int
    step_size::Float64
    n_leapfrog::Int
    adapt_step_size::Bool
    adapt_delta::Float64
    mass_matrix::Symbol
    keep_burnin::Bool

    function HMC(; n_draws::Int=1000, burnin::Int=500,
                 n_warmup::Union{Nothing,Int}=nothing,
                 n_chains::Int=1, step_size::Real=0.0,
                 n_leapfrog::Int=10, adapt_step_size::Bool=true,
                 adapt_delta::Real=0.65, mass_matrix::Symbol=:diagonal,
                 keep_burnin::Bool=false)
        b_eff = n_warmup === nothing ? burnin : n_warmup
        n_draws >= 2 || throw(ArgumentError("HMC: n_draws must be >= 2, got $n_draws."))
        0 <= b_eff < n_draws || throw(ArgumentError(
            "HMC: 0 <= burnin < n_draws required, got burnin=$b_eff, n_draws=$n_draws."))
        n_chains >= 1 || throw(ArgumentError("HMC: n_chains must be >= 1, got $n_chains."))
        step_size >= 0 || throw(ArgumentError("HMC: step_size must be >= 0, got $step_size."))
        n_leapfrog >= 1 || throw(ArgumentError("HMC: n_leapfrog must be >= 1, got $n_leapfrog."))
        0 < adapt_delta < 1 || throw(ArgumentError("HMC: adapt_delta must lie in (0, 1), got $adapt_delta."))
        mass_matrix in (:diagonal, :dense, :identity) || throw(ArgumentError(
            "HMC: mass_matrix must be :diagonal, :dense, or :identity, got :$mass_matrix."))
        new(n_draws, b_eff, n_chains, Float64(step_size), n_leapfrog,
            adapt_step_size, Float64(adapt_delta), mass_matrix, keep_burnin)
    end
end

"""
    NUTS(; n_draws=1000, burnin=500, n_warmup=nothing, n_chains=1, step_size=0.0,
           adapt_delta=0.8, max_tree_depth=10, mass_matrix=:diagonal,
           keep_burnin=false) <: AbstractEstimator

Pure-Julia No-U-Turn Sampler (Hoffman & Gelman 2014; Betancourt 2017) with
multinomial trajectory sampling, Nesterov dual-averaging step-size adaptation,
and windowed Welford diagonal/dense mass-matrix adaptation.

# Fields
- `n_draws::Int`: total draws per chain including warmup/burn-in (default `1000`).
- `burnin::Int`: warmup draws used for adaptation and discarded unless
  `keep_burnin=true` (default `500`).
- `n_chains::Int`: number of independent parallel chains (default `1`).
- `step_size::Float64`: initial leapfrog step size (`0.0` triggers automatic selection).
- `adapt_delta::Float64`: target mean tree acceptance probability in `(0, 1)` (default `0.8`).
- `max_tree_depth::Int`: maximum binary trajectory doubling depth (default `10`).
- `mass_matrix::Symbol`: inverse mass matrix adaptation (`:diagonal`, `:dense`, or `:identity`).
- `keep_burnin::Bool`: retain warmup draws in the returned posterior (default `false`).
"""
struct NUTS <: AbstractEstimator
    n_draws::Int
    burnin::Int
    n_chains::Int
    step_size::Float64
    adapt_delta::Float64
    max_tree_depth::Int
    mass_matrix::Symbol
    keep_burnin::Bool

    function NUTS(; n_draws::Int=1000, burnin::Int=500,
                  n_warmup::Union{Nothing,Int}=nothing,
                  n_chains::Int=1, step_size::Real=0.0,
                  adapt_delta::Real=0.8, max_tree_depth::Int=10,
                  mass_matrix::Symbol=:diagonal, keep_burnin::Bool=false)
        b_eff = n_warmup === nothing ? burnin : n_warmup
        n_draws >= 2 || throw(ArgumentError("NUTS: n_draws must be >= 2, got $n_draws."))
        0 <= b_eff < n_draws || throw(ArgumentError(
            "NUTS: 0 <= burnin < n_draws required, got burnin=$b_eff, n_draws=$n_draws."))
        n_chains >= 1 || throw(ArgumentError("NUTS: n_chains must be >= 1, got $n_chains."))
        step_size >= 0 || throw(ArgumentError("NUTS: step_size must be >= 0, got $step_size."))
        0 < adapt_delta < 1 || throw(ArgumentError("NUTS: adapt_delta must lie in (0, 1), got $adapt_delta."))
        max_tree_depth >= 1 || throw(ArgumentError("NUTS: max_tree_depth must be >= 1, got $max_tree_depth."))
        mass_matrix in (:diagonal, :dense, :identity) || throw(ArgumentError(
            "NUTS: mass_matrix must be :diagonal, :dense, or :identity, got :$mass_matrix."))
        new(n_draws, b_eff, n_chains, Float64(step_size), Float64(adapt_delta),
            max_tree_depth, mass_matrix, keep_burnin)
    end
end

# =============================================================================
# Stable numeric utilities, transform chain-rule, and prior gradients
# =============================================================================

@inline function _hmc_logistic(x::Float64)
    if x >= 0.0
        return 1.0 / (1.0 + exp(-x))
    else
        ex = exp(x)
        return ex / (1.0 + ex)
    end
end

@inline function _hmc_logaddexp(a::Float64, b::Float64)
    if a == -Inf
        return b
    elseif b == -Inf
        return a
    elseif a >= b
        return a + log1p(exp(b - a))
    else
        return b + log1p(exp(a - b))
    end
end

"""
    _prior_logpdf_and_grad(prior, theta) -> (lp::Float64, grad::Vector{Float64})

Compute exact log prior density and gradient in constrained space `theta` for
either [`PriorSpec`](@ref) or [`DSGEPrior`](@ref).
"""
function _prior_logpdf_and_grad(ps::PriorSpec, theta::AbstractVector{Float64})
    d = length(theta)
    @inbounds for i in 1:d
        if theta[i] <= ps.lower[i] || theta[i] >= ps.upper[i]
            # Check strict support only when bounds are finite; allow equality if infinite
            if (isfinite(ps.lower[i]) && theta[i] < ps.lower[i]) ||
               (isfinite(ps.upper[i]) && theta[i] > ps.upper[i])
                return -Inf, zeros(Float64, d)
            end
        end
    end
    try
        res = ForwardDiff.DiffResults.GradientResult(theta)
        ForwardDiff.gradient!(res, th -> logprior(ps, th), theta)
        lp = Float64(ForwardDiff.DiffResults.value(res))
        g = Float64.(ForwardDiff.DiffResults.gradient(res))
        if isfinite(lp) && all(isfinite, g)
            return lp, g
        end
    catch
    end
    lp0 = Float64(logprior(ps, theta))
    isfinite(lp0) || return -Inf, zeros(Float64, d)
    g = zeros(Float64, d)
    th_tmp = copy(theta)
    @inbounds for i in 1:d
        h = max(1e-6 * abs(theta[i]), 1e-7)
        th_tmp[i] = theta[i] + h
        lp_p = Float64(logprior(ps, th_tmp))
        th_tmp[i] = theta[i] - h
        lp_m = Float64(logprior(ps, th_tmp))
        th_tmp[i] = theta[i]
        if isfinite(lp_p) && isfinite(lp_m)
            g[i] = (lp_p - lp_m) / (2.0 * h)
        elseif isfinite(lp_p)
            g[i] = (lp_p - lp0) / h
        elseif isfinite(lp_m)
            g[i] = (lp0 - lp_m) / h
        else
            return -Inf, zeros(Float64, d)
        end
    end
    return lp0, g
end

function _prior_logpdf_and_grad(dp::DSGEPrior, theta::AbstractVector{Float64})
    d = length(theta)
    lp = 0.0
    g = zeros(Float64, d)
    @inbounds for i in 1:d
        x = theta[i]
        if x < dp.lower[i] || x > dp.upper[i]
            return -Inf, zeros(Float64, d)
        end
        dist_i = dp.distributions[i]
        lpi = Float64(logpdf(dist_i, x))
        isfinite(lpi) || return -Inf, zeros(Float64, d)
        lp += lpi
        gi = try
            Float64(ForwardDiff.derivative(v -> logpdf(dist_i, v), x))
        catch
            h = max(1e-6 * abs(x), 1e-7)
            lp_p = Float64(logpdf(dist_i, x + h))
            lp_m = Float64(logpdf(dist_i, x - h))
            if isfinite(lp_p) && isfinite(lp_m)
                (lp_p - lp_m) / (2.0 * h)
            elseif isfinite(lp_p)
                (lp_p - lpi) / h
            elseif isfinite(lp_m)
                (lpi - lp_m) / h
            else
                NaN
            end
        end
        isfinite(gi) || return -Inf, zeros(Float64, d)
        g[i] = gi
    end
    return lp, g
end

"""
    _unconstrained_target_and_grad(ll_grad_fn, prior_grad_fn, pt, phi)
        -> (u_logp::Float64, nat_logpost::Float64, g_phi::Vector{Float64})

Evaluate the unconstrained target log density
`u_logp(φ) = log L(θ(φ)) + log π(θ(φ)) + log |det ∂θ/∂φ|`
and its exact gradient `∇_φ u_logp(φ)`, plus the natural-space kernel
`nat_logpost = log L(θ) + log π(θ)` (without Jacobian, matching downstream MHM /
bridge-sampling conventions).
"""
function _unconstrained_target_and_grad(ll_grad_fn, prior_grad_fn,
                                        pt::ParameterTransform,
                                        phi::Vector{Float64})
    d = length(phi)
    # Guard extreme unconstrained coordinates against exp overflow
    @inbounds for i in 1:d
        if !isfinite(phi[i]) || abs(phi[i]) > 500.0
            return -Inf, -Inf, zeros(Float64, d)
        end
    end

    theta = Vector{Float64}(undef, d)
    dtheta_dphi = Vector{Float64}(undef, d)
    dlj_dphi = Vector{Float64}(undef, d)
    lj = 0.0

    @inbounds for i in 1:d
        lo = Float64(pt.lower[i])
        hi = Float64(pt.upper[i])
        p = phi[i]
        if isinf(lo) && isinf(hi)
            theta[i] = p
            dtheta_dphi[i] = 1.0
            dlj_dphi[i] = 0.0
        elseif isinf(hi) && isfinite(lo)
            ep = exp(p)
            theta[i] = lo + ep
            dtheta_dphi[i] = ep
            dlj_dphi[i] = 1.0
            lj += p
        elseif isinf(lo) && isfinite(hi)
            ep = exp(p)
            theta[i] = hi - ep
            dtheta_dphi[i] = -ep
            dlj_dphi[i] = 1.0
            lj += p
        else
            span = hi - lo
            s = _hmc_logistic(p)
            # Avoid exact boundary collapse from floating-point underflow
            if s <= 0.0 || s >= 1.0
                return -Inf, -Inf, zeros(Float64, d)
            end
            theta[i] = lo + span * s
            dtheta_dphi[i] = span * s * (1.0 - s)
            dlj_dphi[i] = 1.0 - 2.0 * s
            lj += log(span) - _log1pexp(-p) - _log1pexp(p)
        end
        if !isfinite(theta[i]) || !isfinite(dtheta_dphi[i])
            return -Inf, -Inf, zeros(Float64, d)
        end
    end

    lp_prior, g_prior = prior_grad_fn(theta)
    if !isfinite(lp_prior) || !all(isfinite, g_prior)
        return -Inf, -Inf, zeros(Float64, d)
    end

    ll, g_ll = ll_grad_fn(theta)
    if !isfinite(ll) || !all(isfinite, g_ll)
        return -Inf, -Inf, zeros(Float64, d)
    end

    nat_lp = ll + lp_prior
    u_lp = nat_lp + lj
    g_phi = Vector{Float64}(undef, d)
    @inbounds for i in 1:d
        g_phi[i] = (g_ll[i] + g_prior[i]) * dtheta_dphi[i] + dlj_dphi[i]
    end
    if !isfinite(u_lp) || !all(isfinite, g_phi)
        return -Inf, -Inf, zeros(Float64, d)
    end
    return u_lp, nat_lp, g_phi
end

# =============================================================================
# Euclidean Metric (Mass Matrix) & Welford Online Adaptation
# =============================================================================

mutable struct _HMCMetric
    mode::Symbol                                   # :identity, :diagonal, :dense
    d::Int
    inv_diag::Vector{Float64}                      # M^{-1} diagonal entries (posterior variances)
    inv_sqrt_diag::Vector{Float64}                 # 1 / sqrt(inv_diag) for momentum draw
    inv_dense::Matrix{Float64}                     # dense M^{-1} (posterior covariance)
    L_dense::LowerTriangular{Float64,Matrix{Float64}}  # chol(inv_dense).L
end

function _init_hmc_metric(mode::Symbol, d::Int)
    inv_diag = ones(Float64, d)
    inv_sqrt = ones(Float64, d)
    inv_dense = Matrix{Float64}(I, d, d)
    L_dense = LowerTriangular(Matrix{Float64}(I, d, d))
    return _HMCMetric(mode, d, inv_diag, inv_sqrt, inv_dense, L_dense)
end

function _sample_momentum(rng::AbstractRNG, m::_HMCMetric)
    z = randn(rng, m.d)
    if m.mode === :identity
        return z
    elseif m.mode === :diagonal
        return z .* m.inv_sqrt_diag
    else
        # p = L_dense' \ z => Cov(p) = L_dense^{-T} L_dense^{-1} = inv_dense^{-1} = M
        return Vector{Float64}(UpperTriangular(m.L_dense') \ z)
    end
end

@inline function _metric_velocity(p::Vector{Float64}, m::_HMCMetric)
    if m.mode === :identity
        return copy(p)
    elseif m.mode === :diagonal
        return m.inv_diag .* p
    else
        return m.inv_dense * p
    end
end

@inline function _kinetic_energy(p::Vector{Float64}, m::_HMCMetric)
    if m.mode === :identity
        return 0.5 * dot(p, p)
    elseif m.mode === :diagonal
        s = 0.0
        @inbounds @simd for i in 1:m.d
            s += m.inv_diag[i] * p[i] * p[i]
        end
        return 0.5 * s
    else
        v = m.inv_dense * p
        return 0.5 * dot(p, v)
    end
end

mutable struct _WelfordAccumulator
    n::Int
    d::Int
    dense::Bool
    mean::Vector{Float64}
    m2_diag::Vector{Float64}
    m2_dense::Matrix{Float64}
end

function _WelfordAccumulator(d::Int, dense::Bool)
    return _WelfordAccumulator(
        0, d, dense, zeros(Float64, d), zeros(Float64, d),
        dense ? zeros(Float64, d, d) : zeros(Float64, 0, 0))
end

function _welford_reset!(w::_WelfordAccumulator)
    w.n = 0
    fill!(w.mean, 0.0)
    fill!(w.m2_diag, 0.0)
    w.dense && fill!(w.m2_dense, 0.0)
    return w
end

function _welford_add!(w::_WelfordAccumulator, x::Vector{Float64})
    w.n += 1
    inv_n = 1.0 / w.n
    delta = x .- w.mean
    w.mean .+= inv_n .* delta
    delta2 = x .- w.mean
    @inbounds for i in 1:w.d
        w.m2_diag[i] += delta[i] * delta2[i]
    end
    if w.dense
        @inbounds for j in 1:w.d
            dj2 = delta2[j]
            @simd for i in 1:w.d
                w.m2_dense[i, j] += delta[i] * dj2
            end
        end
    end
    return w
end

function _update_metric_from_welford!(m::_HMCMetric, w::_WelfordAccumulator)
    (m.mode === :identity || w.n < 5) && return m
    n = w.n
    shrink = n / (n + 5.0)
    prior_var = 1e-3
    if m.mode === :diagonal
        @inbounds for i in 1:m.d
            s2 = w.m2_diag[i] / max(n - 1, 1)
            v = clamp(shrink * s2 + (1.0 - shrink) * prior_var, 1e-8, 1e6)
            m.inv_diag[i] = v
            m.inv_sqrt_diag[i] = 1.0 / sqrt(v)
        end
    else
        # Require at least d + 5 samples before dense covariance update
        if n < m.d + 5
            @inbounds for i in 1:m.d
                s2 = w.m2_diag[i] / max(n - 1, 1)
                v = clamp(shrink * s2 + (1.0 - shrink) * prior_var, 1e-8, 1e6)
                m.inv_dense[i, i] = v
            end
            for j in 1:m.d, i in 1:m.d
                i != j && (m.inv_dense[i, j] = 0.0)
            end
            m.L_dense = cholesky(Hermitian(m.inv_dense)).L
        else
            S = w.m2_dense ./ (n - 1)
            S = 0.5 .* (S .+ S')
            Sigma = shrink .* S .+ (1.0 - shrink) * prior_var .* Matrix{Float64}(I, m.d, m.d)
            @inbounds for i in 1:m.d
                Sigma[i, i] = clamp(Sigma[i, i], 1e-8, 1e6)
            end
            C = cholesky(Hermitian(Sigma); check=false)
            if !issuccess(C)
                L_safe = safe_cholesky(Hermitian(Sigma); silent=true)
                m.L_dense = LowerTriangular(Matrix{Float64}(L_safe))
                m.inv_dense = Matrix{Float64}(m.L_dense * m.L_dense')
            else
                m.L_dense = C.L
                m.inv_dense = Sigma
            end
        end
    end
    return m
end

# =============================================================================
# Dual Averaging (Hoffman & Gelman 2014, Algorithm 6) & Leapfrog Integrator
# =============================================================================

mutable struct _DualAveragingState
    mu::Float64
    log_eps::Float64
    log_eps_bar::Float64
    H_bar::Float64
    m::Int
    delta::Float64
    gamma::Float64
    t0::Float64
    kappa::Float64
end

function _DualAveragingState(eps0::Float64, delta::Float64)
    e0 = clamp(eps0, 1e-6, 10.0)
    return _DualAveragingState(log(10.0 * e0), log(e0), 0.0, 0.0, 0,
                               delta, 0.05, 10.0, 0.75)
end

function _dual_averaging_update!(da::_DualAveragingState, accept_stat::Float64)
    da.m += 1
    alpha = clamp(isfinite(accept_stat) ? accept_stat : 0.0, 0.0, 1.0)
    w = 1.0 / (da.m + da.t0)
    da.H_bar = (1.0 - w) * da.H_bar + w * (da.delta - alpha)
    da.log_eps = clamp(da.mu - (sqrt(da.m) / da.gamma) * da.H_bar, log(1e-7), log(10.0))
    m_pow = da.m ^ (-da.kappa)
    da.log_eps_bar = m_pow * da.log_eps + (1.0 - m_pow) * da.log_eps_bar
    return exp(da.log_eps)
end

@inline function _leapfrog_step(phi::Vector{Float64}, p::Vector{Float64},
                                g::Vector{Float64}, eps::Float64,
                                metric::_HMCMetric, eval_fn)
    p_half = p .+ (0.5 * eps) .* g
    vel = _metric_velocity(p_half, metric)
    phi_new = phi .+ eps .* vel
    u_lp_new, nat_lp_new, g_new = eval_fn(phi_new)
    if !isfinite(u_lp_new) || !all(isfinite, g_new)
        return phi_new, p_half, -Inf, -Inf, g_new, false
    end
    p_new = p_half .+ (0.5 * eps) .* g_new
    if !all(isfinite, p_new)
        return phi_new, p_new, -Inf, -Inf, g_new, false
    end
    return phi_new, p_new, u_lp_new, nat_lp_new, g_new, true
end

function _find_reasonable_epsilon(phi::Vector{Float64}, u_lp::Float64,
                                  g::Vector{Float64}, metric::_HMCMetric,
                                  eval_fn, rng::AbstractRNG)
    eps = 0.1
    p = _sample_momentum(rng, metric)
    H0 = -u_lp + _kinetic_energy(p, metric)

    _, p1, u_lp1, _, _, ok = _leapfrog_step(phi, p, g, eps, metric, eval_fn)
    log_ratio = ok ? (-(-u_lp1 + _kinetic_energy(p1, metric) - H0)) : -Inf
    # Hoffman & Gelman Algorithm 4: target log(0.5) ≈ -0.693147 (or 0.8 for NUTS stability)
    a = (isfinite(log_ratio) && log_ratio > log(0.5)) ? 1.0 : -1.0

    for _ in 1:30
        if a > 0.0
            if !isfinite(log_ratio) || log_ratio <= log(0.5) || eps >= 2.0
                break
            end
            eps *= 2.0
        else
            if isfinite(log_ratio) && log_ratio >= log(0.5)
                break
            end
            eps *= 0.5
            eps <= 1e-6 && break
        end
        _, p1, u_lp1, _, _, ok = _leapfrog_step(phi, p, g, eps, metric, eval_fn)
        log_ratio = ok ? (-(-u_lp1 + _kinetic_energy(p1, metric) - H0)) : -Inf
    end
    return clamp(eps, 1e-6, 2.0)
end

# Build 3-phase windowed warmup adaptation endpoints (initial fast, expanding slow, terminal fast)
function _warmup_window_ends(burnin::Int)
    burnin < 20 && return Int[]
    init_buf = max(10, round(Int, 0.15 * burnin))
    term_buf = max(10, round(Int, 0.10 * burnin))
    if init_buf + term_buf >= burnin
        return Int[]
    end
    slow_end = burnin - term_buf
    ends = Int[]
    cur = init_buf
    win = 25
    while cur < slow_end
        nxt = cur + win
        if nxt + 2 * win > slow_end
            push!(ends, slow_end)
            break
        else
            push!(ends, nxt)
            cur = nxt
            win *= 2
        end
    end
    return ends
end

# =============================================================================
# Core HMC & NUTS Samplers (Unconstrained Space)
# =============================================================================

"""
    _hmc_sample(ll_grad_fn, prior_grad_fn, pt, theta0;
                n_draws=1000, burnin=500, step_size=0.0, n_leapfrog=10,
                adapt_step_size=true, adapt_delta=0.65,
                mass_matrix=:diagonal, rng=Random.default_rng())
        -> (draws, log_posterior, acceptance_rate, diagnostics)

Run a single chain of Hamiltonian Monte Carlo in unconstrained space
`φ = to_unconstrained(pt, θ)` with dual-averaging step-size tuning and
windowed Welford mass-matrix adaptation during warmup (`1:burnin`).
"""
function _hmc_sample(ll_grad_fn, prior_grad_fn,
                     pt::ParameterTransform,
                     theta0::AbstractVector{<:Real};
                     n_draws::Int=1000,
                     burnin::Int=500,
                     step_size::Real=0.0,
                     n_leapfrog::Int=10,
                     adapt_step_size::Bool=true,
                     adapt_delta::Real=0.65,
                     mass_matrix::Symbol=:diagonal,
                     rng::AbstractRNG=Random.default_rng())
    d = length(theta0)
    eval_fn(phi_v::Vector{Float64}) =
        _unconstrained_target_and_grad(ll_grad_fn, prior_grad_fn, pt, phi_v)

    # Nudge initial point strictly inside bounds
    th_init = Float64.(theta0)
    @inbounds for i in 1:d
        lo, hi = Float64(pt.lower[i]), Float64(pt.upper[i])
        span = isfinite(lo) && isfinite(hi) ? (hi - lo) : max(abs(th_init[i]), 1.0)
        margin = 1e-6 * span
        isfinite(lo) && th_init[i] <= lo && (th_init[i] = lo + margin)
        isfinite(hi) && th_init[i] >= hi && (th_init[i] = hi - margin)
    end
    phi_cur = Float64.(to_unconstrained(pt, th_init))
    u_lp_cur, nat_lp_cur, g_cur = eval_fn(phi_cur)

    if !isfinite(u_lp_cur)
        for _ in 1:50
            cand = phi_cur .+ 0.05 .* randn(rng, d)
            u_c, nat_c, g_c = eval_fn(cand)
            if isfinite(u_c)
                phi_cur, u_lp_cur, nat_lp_cur, g_cur = cand, u_c, nat_c, g_c
                break
            end
        end
    end
    isfinite(u_lp_cur) || throw(ConvergenceError(
        "_hmc_sample: initial parameter point has non-finite log posterior or gradient.";
        iters=0))

    metric = _init_hmc_metric(mass_matrix, d)
    eps = step_size > 0 ? Float64(step_size) :
          _find_reasonable_epsilon(phi_cur, u_lp_cur, g_cur, metric, eval_fn, rng)
    da = _DualAveragingState(eps, Float64(adapt_delta))
    welford = _WelfordAccumulator(d, mass_matrix === :dense)
    win_ends = burnin > 0 && mass_matrix !== :identity ? _warmup_window_ends(burnin) : Int[]
    init_buf = burnin >= 20 ? max(10, round(Int, 0.15 * burnin)) : burnin
    term_buf = burnin >= 20 ? max(10, round(Int, 0.10 * burnin)) : 0
    slow_end = burnin - term_buf
    next_win_idx = 1

    draws = Matrix{Float64}(undef, n_draws, d)
    log_post = Vector{Float64}(undef, n_draws)
    post_acc_sum = 0.0
    post_count = 0
    n_divergent = 0

    for it in 1:n_draws
        p0 = _sample_momentum(rng, metric)
        H0 = -u_lp_cur + _kinetic_energy(p0, metric)

        phi_prop = copy(phi_cur)
        p_prop = copy(p0)
        g_prop = copy(g_cur)
        u_lp_prop = u_lp_cur
        nat_lp_prop = nat_lp_cur
        ok = true

        for _ in 1:n_leapfrog
            phi_prop, p_prop, u_lp_prop, nat_lp_prop, g_prop, ok =
                _leapfrog_step(phi_prop, p_prop, g_prop, eps, metric, eval_fn)
            ok || break
        end

        acc_prob = 0.0
        if ok
            H_prop = -u_lp_prop + _kinetic_energy(p_prop, metric)
            dH = H_prop - H0
            if !isfinite(dH) || dH > 1000.0
                it > burnin && (n_divergent += 1)
                acc_prob = 0.0
            else
                acc_prob = min(1.0, exp(-dH))
                if rand(rng) < acc_prob
                    phi_cur = phi_prop
                    u_lp_cur = u_lp_prop
                    nat_lp_cur = nat_lp_prop
                    g_cur = g_prop
                end
            end
        else
            it > burnin && (n_divergent += 1)
        end

        draws[it, :] .= to_constrained(pt, phi_cur)
        log_post[it] = nat_lp_cur

        if it <= burnin
            if adapt_step_size
                eps = _dual_averaging_update!(da, acc_prob)
            end
            if mass_matrix !== :identity && it > init_buf && it <= slow_end
                _welford_add!(welford, phi_cur)
                if next_win_idx <= length(win_ends) && it == win_ends[next_win_idx]
                    _update_metric_from_welford!(metric, welford)
                    _welford_reset!(welford)
                    if adapt_step_size
                        eps = _find_reasonable_epsilon(phi_cur, u_lp_cur, g_cur, metric, eval_fn, rng)
                        da = _DualAveragingState(eps, Float64(adapt_delta))
                    end
                    next_win_idx += 1
                end
            end
            if it == burnin && adapt_step_size && da.m > 0
                eps = clamp(exp(da.log_eps_bar), 1e-7, 10.0)
            end
        else
            post_acc_sum += acc_prob
            post_count += 1
        end
    end

    acc_rate = post_count > 0 ? post_acc_sum / post_count : 0.0
    diag = (step_size=eps, n_divergent=n_divergent, mean_tree_depth=Float64(n_leapfrog),
            mass_matrix=mass_matrix)
    return draws, log_post, acc_rate, diag
end

# Generalized U-turn check in metric space: (φ⁺ - φ⁻) ⋅ M⁻¹ p⁻ >= 0 && (φ⁺ - φ⁻) ⋅ M⁻¹ p⁺ >= 0
@inline function _nuts_no_uturn(phi_minus::Vector{Float64}, p_minus::Vector{Float64},
                                phi_plus::Vector{Float64}, p_plus::Vector{Float64},
                                metric::_HMCMetric)
    dphi = phi_plus .- phi_minus
    v_minus = _metric_velocity(p_minus, metric)
    v_plus = _metric_velocity(p_plus, metric)
    return (dot(dphi, v_minus) >= 0.0) && (dot(dphi, v_plus) >= 0.0)
end

struct _NUTSTreeResult
    phi_minus::Vector{Float64}
    p_minus::Vector{Float64}
    g_minus::Vector{Float64}
    phi_plus::Vector{Float64}
    p_plus::Vector{Float64}
    g_plus::Vector{Float64}
    phi_prop::Vector{Float64}
    u_lp_prop::Float64
    nat_lp_prop::Float64
    g_prop::Vector{Float64}
    log_w::Float64
    valid::Bool
    alpha_sum::Float64
    n_alpha::Int
    divergent::Bool
end

function _nuts_build_tree(phi::Vector{Float64}, p::Vector{Float64},
                          g::Vector{Float64}, dir::Int, depth::Int,
                          eps::Float64, H0::Float64,
                          metric::_HMCMetric, eval_fn, rng::AbstractRNG)
    if depth == 0
        phi1, p1, u_lp1, nat_lp1, g1, ok =
            _leapfrog_step(phi, p, g, dir * eps, metric, eval_fn)
        if !ok
            return _NUTSTreeResult(phi1, p1, g1, phi1, p1, g1,
                                   phi1, -Inf, -Inf, g1,
                                   -Inf, false, 0.0, 1, true)
        end
        H1 = -u_lp1 + _kinetic_energy(p1, metric)
        dH = H1 - H0
        div = !isfinite(dH) || dH > 1000.0
        lw = div ? -Inf : -dH
        alpha = div ? 0.0 : min(1.0, exp(-dH))
        return _NUTSTreeResult(phi1, p1, g1, phi1, p1, g1,
                               phi1, u_lp1, nat_lp1, g1,
                               lw, !div, alpha, 1, div)
    end

    # Build first half subtree
    t1 = _nuts_build_tree(phi, p, g, dir, depth - 1, eps, H0, metric, eval_fn, rng)
    t1.valid || return t1

    # Build second half subtree from outer endpoint
    t2 = if dir == -1
        _nuts_build_tree(t1.phi_minus, t1.p_minus, t1.g_minus,
                         dir, depth - 1, eps, H0, metric, eval_fn, rng)
    else
        _nuts_build_tree(t1.phi_plus, t1.p_plus, t1.g_plus,
                         dir, depth - 1, eps, H0, metric, eval_fn, rng)
    end

    phi_minus = dir == -1 ? t2.phi_minus : t1.phi_minus
    p_minus = dir == -1 ? t2.p_minus : t1.p_minus
    g_minus = dir == -1 ? t2.g_minus : t1.g_minus
    phi_plus = dir == 1 ? t2.phi_plus : t1.phi_plus
    p_plus = dir == 1 ? t2.p_plus : t1.p_plus
    g_plus = dir == 1 ? t2.g_plus : t1.g_plus

    log_w_tot = _hmc_logaddexp(t1.log_w, t2.log_w)
    # Multinomial selection between t1 and t2 proportional to exp(log_w)
    use_t2 = isfinite(t2.log_w) && isfinite(log_w_tot) &&
             (log(rand(rng)) < (t2.log_w - log_w_tot))
    phi_prop = use_t2 ? t2.phi_prop : t1.phi_prop
    u_lp_prop = use_t2 ? t2.u_lp_prop : t1.u_lp_prop
    nat_lp_prop = use_t2 ? t2.nat_lp_prop : t1.nat_lp_prop
    g_prop = use_t2 ? t2.g_prop : t1.g_prop

    valid = t2.valid && _nuts_no_uturn(phi_minus, p_minus, phi_plus, p_plus, metric)
    return _NUTSTreeResult(
        phi_minus, p_minus, g_minus, phi_plus, p_plus, g_plus,
        phi_prop, u_lp_prop, nat_lp_prop, g_prop,
        log_w_tot, valid,
        t1.alpha_sum + t2.alpha_sum, t1.n_alpha + t2.n_alpha,
        t1.divergent || t2.divergent)
end

"""
    _nuts_sample(ll_grad_fn, prior_grad_fn, pt, theta0;
                 n_draws=1000, burnin=500, step_size=0.0, adapt_delta=0.8,
                 max_tree_depth=10, mass_matrix=:diagonal,
                 rng=Random.default_rng())
        -> (draws, log_posterior, acceptance_rate, diagnostics)

Run a single chain of the No-U-Turn Sampler (Hoffman & Gelman 2014; Betancourt
2017) with multinomial trajectory sampling, dual-averaging step-size tuning,
and windowed Welford mass-matrix adaptation during warmup (`1:burnin`).
"""
function _nuts_sample(ll_grad_fn, prior_grad_fn,
                      pt::ParameterTransform,
                      theta0::AbstractVector{<:Real};
                      n_draws::Int=1000,
                      burnin::Int=500,
                      step_size::Real=0.0,
                      adapt_delta::Real=0.8,
                      max_tree_depth::Int=10,
                      mass_matrix::Symbol=:diagonal,
                      rng::AbstractRNG=Random.default_rng())
    d = length(theta0)
    eval_fn(phi_v::Vector{Float64}) =
        _unconstrained_target_and_grad(ll_grad_fn, prior_grad_fn, pt, phi_v)

    th_init = Float64.(theta0)
    @inbounds for i in 1:d
        lo, hi = Float64(pt.lower[i]), Float64(pt.upper[i])
        span = isfinite(lo) && isfinite(hi) ? (hi - lo) : max(abs(th_init[i]), 1.0)
        margin = 1e-6 * span
        isfinite(lo) && th_init[i] <= lo && (th_init[i] = lo + margin)
        isfinite(hi) && th_init[i] >= hi && (th_init[i] = hi - margin)
    end
    phi_cur = Float64.(to_unconstrained(pt, th_init))
    u_lp_cur, nat_lp_cur, g_cur = eval_fn(phi_cur)

    if !isfinite(u_lp_cur)
        for _ in 1:50
            cand = phi_cur .+ 0.05 .* randn(rng, d)
            u_c, nat_c, g_c = eval_fn(cand)
            if isfinite(u_c)
                phi_cur, u_lp_cur, nat_lp_cur, g_cur = cand, u_c, nat_c, g_c
                break
            end
        end
    end
    isfinite(u_lp_cur) || throw(ConvergenceError(
        "_nuts_sample: initial parameter point has non-finite log posterior or gradient.";
        iters=0))

    metric = _init_hmc_metric(mass_matrix, d)
    eps = step_size > 0 ? Float64(step_size) :
          _find_reasonable_epsilon(phi_cur, u_lp_cur, g_cur, metric, eval_fn, rng)
    da = _DualAveragingState(eps, Float64(adapt_delta))
    welford = _WelfordAccumulator(d, mass_matrix === :dense)
    win_ends = burnin > 0 && mass_matrix !== :identity ? _warmup_window_ends(burnin) : Int[]
    init_buf = burnin >= 20 ? max(10, round(Int, 0.15 * burnin)) : burnin
    term_buf = burnin >= 20 ? max(10, round(Int, 0.10 * burnin)) : 0
    slow_end = burnin - term_buf
    next_win_idx = 1

    draws = Matrix{Float64}(undef, n_draws, d)
    log_post = Vector{Float64}(undef, n_draws)
    post_acc_sum = 0.0
    post_depth_sum = 0
    post_count = 0
    n_divergent = 0

    for it in 1:n_draws
        p0 = _sample_momentum(rng, metric)
        H0 = -u_lp_cur + _kinetic_energy(p0, metric)

        phi_minus = copy(phi_cur)
        p_minus = copy(p0)
        g_minus = copy(g_cur)
        phi_plus = copy(phi_cur)
        p_plus = copy(p0)
        g_plus = copy(g_cur)

        log_w_sum = 0.0  # initial state has ΔH = 0 => log_w = 0
        alpha_sum = 0.0
        n_alpha = 0
        depth_used = 0
        div_iter = false

        for depth in 0:(max_tree_depth - 1)
            dir = rand(rng) < 0.5 ? -1 : 1
            sub = if dir == -1
                _nuts_build_tree(phi_minus, p_minus, g_minus,
                                 dir, depth, eps, H0, metric, eval_fn, rng)
            else
                _nuts_build_tree(phi_plus, p_plus, g_plus,
                                 dir, depth, eps, H0, metric, eval_fn, rng)
            end

            if dir == -1
                phi_minus, p_minus, g_minus = sub.phi_minus, sub.p_minus, sub.g_minus
            else
                phi_plus, p_plus, g_plus = sub.phi_plus, sub.p_plus, sub.g_plus
            end

            alpha_sum += sub.alpha_sum
            n_alpha += sub.n_alpha
            div_iter = div_iter || sub.divergent
            depth_used = depth + 1

            # Biased progressive acceptance from valid subtree (Betancourt 2017)
            if sub.valid && isfinite(sub.log_w)
                log_accept = min(0.0, sub.log_w - log_w_sum)
                if log(rand(rng)) < log_accept
                    phi_cur = sub.phi_prop
                    u_lp_cur = sub.u_lp_prop
                    nat_lp_cur = sub.nat_lp_prop
                    g_cur = sub.g_prop
                end
            end

            log_w_sum = _hmc_logaddexp(log_w_sum, sub.log_w)
            valid_all = sub.valid && _nuts_no_uturn(phi_minus, p_minus, phi_plus, p_plus, metric)
            valid_all || break
        end

        accept_stat = n_alpha > 0 ? alpha_sum / n_alpha : 0.0
        draws[it, :] .= to_constrained(pt, phi_cur)
        log_post[it] = nat_lp_cur

        if it <= burnin
            eps = _dual_averaging_update!(da, accept_stat)
            if mass_matrix !== :identity && it > init_buf && it <= slow_end
                _welford_add!(welford, phi_cur)
                if next_win_idx <= length(win_ends) && it == win_ends[next_win_idx]
                    _update_metric_from_welford!(metric, welford)
                    _welford_reset!(welford)
                    eps = _find_reasonable_epsilon(phi_cur, u_lp_cur, g_cur, metric, eval_fn, rng)
                    da = _DualAveragingState(eps, Float64(adapt_delta))
                    next_win_idx += 1
                end
            end
            if it == burnin && da.m > 0
                eps = clamp(exp(da.log_eps_bar), 1e-7, 10.0)
            end
        else
            post_acc_sum += accept_stat
            post_depth_sum += depth_used
            post_count += 1
            div_iter && (n_divergent += 1)
        end
    end

    acc_rate = post_count > 0 ? post_acc_sum / post_count : 0.0
    mean_depth = post_count > 0 ? post_depth_sum / post_count : 0.0
    diag = (step_size=eps, n_divergent=n_divergent, mean_tree_depth=mean_depth,
            mass_matrix=mass_matrix)
    return draws, log_post, acc_rate, diag
end

# =============================================================================
# Unified EstimationProblem Dispatch: estimate(prob, HMC/NUTS)
# =============================================================================

function _grad_mcmc_run_single_chain(prob::EstimationProblem, ps::PriorSpec,
                                     pt::ParameterTransform, algo::Union{HMC,NUTS},
                                     theta_init::Vector{Float64},
                                     c_rng::AbstractRNG, perturb::Bool)
    d = length(theta_init)
    is_nuts = algo isa NUTS
    pl_c = PartitionedLikelihood(prob; n_slots=1)
    th_c = copy(theta_init)
    @inbounds for i in 1:d
        lo, hi = ps.lower[i], ps.upper[i]
        span = isfinite(lo) && isfinite(hi) ? (hi - lo) : max(abs(th_c[i]), 1.0)
        margin = 1e-6 * span
        isfinite(lo) && th_c[i] <= lo && (th_c[i] = lo + margin)
        isfinite(hi) && th_c[i] >= hi && (th_c[i] = hi - margin)
    end
    if perturb
        phi_base = Float64.(to_unconstrained(pt, th_c))
        for _ in 1:30
            cand_th = Float64.(to_constrained(pt, phi_base .+ 0.05 .* randn(c_rng, d)))
            if all(isfinite, cand_th) && isfinite(logprior(ps, cand_th)) && isfinite(pl_c(cand_th; slot=1))
                th_c = cand_th
                break
            end
        end
    end
    # Ensure a finite starting posterior strictly inside prior support before HMC/NUTS warmup (A17)
    if !isfinite(logprior(ps, th_c)) || !isfinite(pl_c(th_c; slot=1))
        found_init = false
        for attempt in 1:100
            cand_th = attempt <= 40 ?
                _clamp_interior_prior!(th_c .+ 0.02 .* randn(c_rng, d), ps) :
                _clamp_interior_prior!(sample_prior(c_rng, ps), ps)
            if all(isfinite, cand_th) && isfinite(logprior(ps, cand_th)) && isfinite(pl_c(cand_th; slot=1))
                th_c = cand_th
                found_init = true
                break
            end
        end
        found_init || throw(ConvergenceError(
            "estimate(prob, $(is_nuts ? "NUTS" : "HMC")()): initial parameter point and 100 perturbed/prior candidates all produced non-finite log-posterior — check theta0, model determinacy, and prior support.";
            iters=0))
    end

    ll_grad_fn(th::Vector{Float64}) = kalman_loglik_gradient(pl_c, th)
    prior_grad_fn(th::Vector{Float64}) = _prior_logpdf_and_grad(ps, th)

    draws_c, lps_c, acc_c, _ = if is_nuts
        _nuts_sample(ll_grad_fn, prior_grad_fn, pt, th_c;
                     n_draws=algo.n_draws, burnin=algo.burnin,
                     step_size=algo.step_size, adapt_delta=algo.adapt_delta,
                     max_tree_depth=algo.max_tree_depth,
                     mass_matrix=algo.mass_matrix, rng=c_rng)
    else
        _hmc_sample(ll_grad_fn, prior_grad_fn, pt, th_c;
                    n_draws=algo.n_draws, burnin=algo.burnin,
                    step_size=algo.step_size, n_leapfrog=algo.n_leapfrog,
                    adapt_step_size=algo.adapt_step_size,
                    adapt_delta=algo.adapt_delta,
                    mass_matrix=algo.mass_matrix, rng=c_rng)
    end
    keep_start = algo.keep_burnin ? 1 : (algo.burnin + 1)
    return draws_c[keep_start:end, :], lps_c[keep_start:end], acc_c, pl_c
end

function _dist_grad_mcmc_init(prob::EstimationProblem, algo::Union{HMC,NUTS},
                              theta_init::Vector{Float64})
    ps = _prior_for_prob(prob)
    return (prob=prob, ps=ps, pt=ps.transform, algo=algo, theta_init=theta_init)
end

function _dist_grad_mcmc_worker(st, item::Tuple{UInt64,Bool})
    c_seed, perturb = item
    d_c, l_c, a_c, pl_c = _grad_mcmc_run_single_chain(
        st.prob, st.ps, st.pt, st.algo, st.theta_init, Random.Xoshiro(c_seed), perturb)
    return (d_c, l_c, a_c, pl_c.total_evals[], pl_c.failures[])
end

function _estimate_grad_mcmc(prob::EstimationProblem, algo::Union{HMC,NUTS};
                             rng::AbstractRNG=Random.default_rng(),
                             seed::Union{Nothing,Integer}=nothing,
                             parallel::Symbol=:threads,
                             workers::Union{Nothing,AbstractVector{Int}}=nothing)
    backend = _resolve_parallel_backend(parallel, workers)
    rng_eff = _resolve_repro_rng(rng, seed)
    ps = _prior_for_prob(prob)
    pt = ps.transform
    theta_init = copy(prob.theta0)
    is_nuts = algo isa NUTS
    method_sym = is_nuts ? :nuts : :hmc

    local all_draws::Matrix{Float64}, all_lp::Vector{Float64}, acc_rate::Float64
    pl_summary = PartitionedLikelihood(prob; n_slots=1)

    if algo.n_chains == 1
        all_draws, all_lp, acc_rate, pl_c = _grad_mcmc_run_single_chain(
            prob, ps, pt, algo, theta_init, rng_eff, false)
        pl_summary = pl_c
    elseif backend === :distributed
        seeds = rand(rng_eff, UInt64, algo.n_chains)
        items = Tuple{UInt64,Bool}[(seeds[c], c > 1) for c in 1:algo.n_chains]
        sid, wpids = _distributed_session_open(
            _dist_grad_mcmc_init, (prob, algo, theta_init), workers)
        outs = try
            _distributed_session_map(_dist_grad_mcmc_worker, sid, items, wpids)
        finally
            _distributed_session_close(sid, wpids)
        end
        cd = Vector{Matrix{Float64}}(undef, algo.n_chains)
        cl = Vector{Vector{Float64}}(undef, algo.n_chains)
        ca = Vector{Float64}(undef, algo.n_chains)
        for c in 1:algo.n_chains
            d_c, l_c, a_c, de, df = outs[c]
            cd[c] = d_c
            cl[c] = l_c
            ca[c] = a_c
            Threads.atomic_add!(pl_summary.total_evals, de)
            Threads.atomic_add!(pl_summary.failures, df)
        end
        all_draws = reduce(vcat, cd)
        all_lp = reduce(vcat, cl)
        acc_rate = mean(ca)
    else
        # Pre-draw per-chain seeds sequentially for strict 1T == NT invariance
        seeds = rand(rng_eff, UInt64, algo.n_chains)
        cd = Vector{Matrix{Float64}}(undef, algo.n_chains)
        cl = Vector{Vector{Float64}}(undef, algo.n_chains)
        ca = Vector{Float64}(undef, algo.n_chains)
        cpls = Vector{PartitionedLikelihood}(undef, algo.n_chains)
        _with_single_blas_thread() do
            _parallel_for(algo.n_chains; max_threads=_default_qz_threads()) do c
                d_c, l_c, a_c, pl_c = _grad_mcmc_run_single_chain(
                    prob, ps, pt, algo, theta_init, Random.Xoshiro(seeds[c]), c > 1)
                cd[c] = d_c
                cl[c] = l_c
                ca[c] = a_c
                cpls[c] = pl_c
            end
        end
        all_draws = reduce(vcat, cd)
        all_lp = reduce(vcat, cl)
        acc_rate = mean(ca)
        for pl_c in cpls
            Threads.atomic_add!(pl_summary.total_evals, pl_c.total_evals[])
            Threads.atomic_add!(pl_summary.failures, pl_c.failures[])
        end
    end

    post_draws, post_lp = _post_burnin_slice(all_draws, all_lp, algo.n_chains,
                                             algo.burnin, algo.keep_burnin)
    log_ml = _geweke_mhm(post_draws, post_lp)
    grad_settings = Dict{String,Any}(
        "method" => String(method_sym),
        "n_draws" => algo.n_draws,
        "burnin" => algo.burnin,
        "n_chains" => algo.n_chains,
        "step_size" => algo.step_size,
        "adapt_delta" => algo.adapt_delta,
        "mass_matrix" => String(algo.mass_matrix),
        "keep_burnin" => algo.keep_burnin,
    )
    if is_nuts
        grad_settings["max_tree_depth"] = algo.max_tree_depth
    else
        grad_settings["n_leapfrog"] = algo.n_leapfrog
        grad_settings["adapt_step_size"] = algo.adapt_step_size
    end
    grad_manifest = capture_manifest(; seed=seed, rng=rng_eff, data=prob.data, spec=prob.model,
                                     settings=grad_settings)
    return _build_prob_bayes_result(prob, all_draws, all_lp, log_ml, method_sym,
                                    acc_rate, Float64[], Float64[], pl_summary;
                                    n_chains=algo.n_chains, manifest=grad_manifest,
                                    post_draws=post_draws, post_log_post=post_lp)
end

function Distributions.estimate(prob::EstimationProblem, algo::HMC;
                                rng::AbstractRNG=Random.default_rng(),
                                seed::Union{Nothing,Integer}=nothing,
                                parallel::Symbol=:threads,
                                workers::Union{Nothing,AbstractVector{Int}}=nothing)
    return _estimate_grad_mcmc(prob, algo; rng=rng, seed=seed,
                               parallel=parallel, workers=workers)
end

function Distributions.estimate(prob::EstimationProblem, algo::NUTS;
                                rng::AbstractRNG=Random.default_rng(),
                                seed::Union{Nothing,Integer}=nothing,
                                parallel::Symbol=:threads,
                                workers::Union{Nothing,AbstractVector{Int}}=nothing)
    return _estimate_grad_mcmc(prob, algo; rng=rng, seed=seed,
                               parallel=parallel, workers=workers)
end
