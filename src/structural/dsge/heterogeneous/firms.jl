# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Heterogeneous plant / firm population (`FirmSystem`) and the Khan–Thomas
(2008) lumpy-investment example.

This is **not** a [`HouseholdSystem`](@ref) with another budget. Plants choose
labor statically and capital subject to a stochastic fixed adjustment cost,
which generates an (S,s) inaction region. Aggregation returns `K`, `N`, `Y`
(and investment). General equilibrium is closed by a representative
Hansen–Rogerson household (`w = φ C`), not a second heterogeneous population.

# References
- Khan, A., & Thomas, J. K. (2008). Idiosyncratic shocks and the role of
  nonconvexities in plant and aggregate investment dynamics. *Econometrica*,
  76(2), 395–436.
"""

# =============================================================================
# FirmSystem
# =============================================================================

"""
    FirmSystem{T}

Plant population on a capital grid with idiosyncratic productivity and a
fixed capital-adjustment cost. The `_CompiledSpec.agents` key is a free population
name; this type is the problem kind.

# Fields
- `k_grid` — plant capital nodes
- `productivity` — idiosyncratic TFP Markov chain (`ε`, levels)
- `alpha`, `nu` — decreasing-returns production `z ε k^α n^ν` (`α + ν < 1`)
- `delta`, `beta`, `gamma` — depreciation, discount, BGP growth
- `xi_bar` — upper support of `ξ ~ Uniform[0, ξ̄]` (labor units)
- `b` — costless investment band `|i/k| ≤ b` (Khan–Thomas `a = −b`)
- `phi` — Hansen–Rogerson leisure weight (`u = log C + φ (1 − N)`)
- `rho_z`, `sigma_z`, `Z` — aggregate TFP AR(1) in logs and SS level
"""
struct FirmSystem{T<:AbstractFloat}
    k_grid::Vector{T}
    productivity::IncomeProcess{T}
    alpha::T
    nu::T
    delta::T
    beta::T
    gamma::T
    xi_bar::T
    b::T
    phi::T
    rho_z::T
    sigma_z::T
    Z::T

    function FirmSystem{T}(k_grid::AbstractVector, productivity::IncomeProcess{T},
                           alpha, nu, delta, beta, gamma, xi_bar, b, phi,
                           rho_z, sigma_z, Z) where {T<:AbstractFloat}
        kg = collect(T, k_grid)
        n = length(kg)
        n >= 3 || throw(ArgumentError("FirmSystem: k_grid needs at least 3 nodes, got $n"))
        issorted(kg) || throw(ArgumentError("FirmSystem: k_grid must be sorted ascending"))
        kg[1] > zero(T) || throw(ArgumentError("FirmSystem: k_grid must be strictly positive"))
        all(>(zero(T)), productivity.states) || throw(ArgumentError(
            "FirmSystem: idiosyncratic productivity states must be positive (levels, not logs)"))
        zero(T) < T(alpha) || throw(ArgumentError("FirmSystem: alpha must be positive"))
        zero(T) < T(nu) || throw(ArgumentError("FirmSystem: nu must be positive"))
        T(alpha) + T(nu) < one(T) || throw(ArgumentError(
            "FirmSystem: decreasing returns require alpha + nu < 1, got $(T(alpha) + T(nu))"))
        zero(T) < T(delta) < one(T) || throw(ArgumentError("FirmSystem: delta must lie in (0, 1)"))
        zero(T) < T(beta) < one(T) || throw(ArgumentError("FirmSystem: beta must lie in (0, 1)"))
        T(gamma) >= one(T) || throw(ArgumentError("FirmSystem: gamma must be ≥ 1"))
        T(xi_bar) >= zero(T) || throw(ArgumentError("FirmSystem: xi_bar must be non-negative"))
        T(b) >= zero(T) || throw(ArgumentError("FirmSystem: exemption band b must be non-negative"))
        T(phi) > zero(T) || throw(ArgumentError("FirmSystem: phi must be positive"))
        T(Z) > zero(T) || throw(ArgumentError("FirmSystem: Z must be positive"))
        abs(T(rho_z)) < one(T) || throw(ArgumentError("FirmSystem: |rho_z| must be < 1"))
        T(sigma_z) >= zero(T) || throw(ArgumentError("FirmSystem: sigma_z must be non-negative"))
        new{T}(kg, productivity, T(alpha), T(nu), T(delta), T(beta),
               T(gamma), T(xi_bar), T(b), T(phi), T(rho_z), T(sigma_z), T(Z))
    end
end

grid(s::FirmSystem) = s.k_grid
idiosyncratic(s::FirmSystem) = s.productivity
aggregation(::FirmSystem) = Pair{Symbol,Function}[
    :K => (μ, x) -> sum(μ .* x),
    :N => (μ, x) -> sum(μ .* x),
    :Y => (μ, x) -> sum(μ .* x),
]

# =============================================================================
# Khan–Thomas 2008 calibration (Econometrica 76(2), Table 1)
# =============================================================================

# Table 1 (NBER WP 12845 / Econometrica 2008):
#   γ = 1.016, β = 0.977, δ = 0.069, α = 0.256, ν = 0.640, φ = 2.400,
#   ρ_z = 0.859, σ_ηz = 0.014, ρ_ε = 0.859, σ_ηε = 0.022, b = 0.011, ξ̄ = 0.0083.
# Text (p. 12) targets I/K = 0.10 (US FAT 1954–2002). On the BGP,
#   I/K = γ − 1 + δ = 0.085.
# Table 2 row (2) lumpy + plant-specific TFP: inaction 0.073 (LRD 0.081).

const _KT_GAMMA = 1.016
const _KT_BETA = 0.977
const _KT_DELTA = 0.069
const _KT_ALPHA = 0.256
const _KT_NU = 0.640
const _KT_PHI = 2.400
const _KT_RHO_Z = 0.859
const _KT_SIGMA_Z = 0.014
const _KT_RHO_E = 0.859
const _KT_SIGMA_E = 0.022
const _KT_B = 0.011
const _KT_XI_BAR = 0.0083

"""
    _kt_unit_mean_productivity(rho, sigma, n) → IncomeProcess{Float64}

Rouwenhorst discretization of `log ε' = ρ log ε + σ η`, converted to **levels**
and normalized to unit mean. `sigma` is the innovation standard deviation
(Khan–Thomas Table 1, `σ_ηε`).
"""
function _kt_unit_mean_productivity(rho::Real, sigma::Real, n::Int)
    raw = rouwenhorst(rho, sigma, n; sigma_is=:innovation)
    e = exp.(raw.states)
    e ./= dot(raw.stationary_dist, e)
    return IncomeProcess{Float64}(raw.transition, e, raw.stationary_dist, :productivity)
end

"""
    _kt_static(z, e, k, α, ν, w) → (n, y, profit)

Static labor demand, output, and operating profit at a plant `(k, ε)`.
"""
function _kt_static(z::T, e::T, k::T, α::T, ν::T, w::T) where {T<:AbstractFloat}
    (k <= zero(T) || w <= zero(T) || z <= zero(T) || e <= zero(T)) &&
        return (zero(T), zero(T), zero(T))
    n = (ν * z * e * k^α / w)^(one(T) / (one(T) - ν))
    isfinite(n) || return (zero(T), zero(T), zero(T))
    y = z * e * k^α * n^ν
    return (n, y, y - w * n)
end

"""
    _kt_frictionless_k(z, e, α, ν, w, γ, β, δ) → k*

Unconstrained target capital of a plant with current idiosyncratic `e`
(independent of current `k`). User cost is `γ/β − (1 − δ)`.
"""
function _kt_frictionless_k(z::T, e::T, α::T, ν::T, w::T,
                            γ::T, β::T, δ::T) where {T<:AbstractFloat}
    θ = α / (one(T) - ν)
    uc = γ / β - (one(T) - δ)
    uc <= zero(T) && return T(Inf)
    A = (z * e)^(one(T) / (one(T) - ν)) * ν^(ν / (one(T) - ν)) * w^(-ν / (one(T) - ν))
    pref = θ * (one(T) - ν) * A / uc
    pref <= zero(T) && return zero(T)
    return pref^(one(T) / (one(T) - θ))
end

function _kt_frictionless_aggregates(fs::FirmSystem{T}, w::T, z::T) where {T<:AbstractFloat}
    e_vals = fs.productivity.states
    πe = fs.productivity.stationary_dist
    K = zero(T)
    N = zero(T)
    Y = zero(T)
    @inbounds for j in eachindex(e_vals)
        k = _kt_frictionless_k(z, e_vals[j], fs.alpha, fs.nu, w, fs.gamma, fs.beta, fs.delta)
        n, y, _ = _kt_static(z, e_vals[j], k, fs.alpha, fs.nu, w)
        K += πe[j] * k
        N += πe[j] * n
        Y += πe[j] * y
    end
    I = (fs.gamma - (one(T) - fs.delta)) * K
    C = Y - I
    return (K=K, N=N, Y=Y, I=I, C=C)
end

"""
    _kt_frictionless_wage(fs; z=fs.Z, w_lo=1e-3, w_hi=20, max_iter=80) → (w, agg)

Representative-household wage that clears the frictionless nested economy
(`ξ̄ = 0`): `w = φ C` with `C = Y − I`.
"""
function _kt_frictionless_wage(fs::FirmSystem{T}; z::T=fs.Z,
                               w_lo::T=T(1e-3), w_hi::T=T(20),
                               max_iter::Int=80) where {T<:AbstractFloat}
    φ = fs.phi
    function resid(w)
        agg = _kt_frictionless_aggregates(fs, w, z)
        return w - φ * agg.C
    end
    lo, hi = w_lo, w_hi
    rlo, rhi = resid(lo), resid(hi)
    if rlo * rhi > zero(T)
        # Expand the bracket once; fall back to the closer endpoint.
        for _ in 1:8
            lo = max(lo / T(2), T(1e-6))
            hi = hi * T(2)
            rlo, rhi = resid(lo), resid(hi)
            rlo * rhi <= zero(T) && break
        end
    end
    if rlo * rhi > zero(T)
        w = abs(rlo) < abs(rhi) ? lo : hi
        return (w, _kt_frictionless_aggregates(fs, w, z))
    end
    w = lo
    for _ in 1:max_iter
        w = (lo + hi) / T(2)
        r = resid(w)
        abs(r) < T(1e-8) && break
        if rlo * r < zero(T)
            hi = w
            rhi = r
        else
            lo = w
            rlo = r
        end
    end
    return (w, _kt_frictionless_aggregates(fs, w, z))
end

function _kt_default_grid(prod::IncomeProcess{T}, alpha, nu, delta, beta, gamma, Z;
                          n_k::Int=16, w::T=one(T)) where {T<:AbstractFloat}
    ks = [_kt_frictionless_k(Z, e, alpha, nu, w, gamma, beta, delta) for e in prod.states]
    k_lo = T(0.15) * minimum(ks)
    k_hi = T(6) * maximum(ks)
    k_lo = max(k_lo, T(1e-4))
    k_hi = max(k_hi, k_lo * T(4))
    return _make_asset_grid(k_lo, k_hi, n_k, :geometric)
end

"""
    khan_thomas_example(; n_k=16, n_eps=3, kwargs...) -> FirmSystem{Float64}

Construct a coarse-grid Khan–Thomas (2008) plant population with Table 1 default
parameters. The capital grid is built around the frictionless targets at the
representative-household wage unless `k_grid` is provided.

# Keyword Arguments
- `n_k::Int=16`: number of capital grid nodes (ignored when `k_grid` is supplied).
- `n_eps::Int=3`: number of Rouwenhorst idiosyncratic productivity states.
- `alpha::Real=0.256`: capital share in plant production ``z \\varepsilon k^\\alpha n^\\nu``.
- `nu::Real=0.640`: labor share in plant production (`alpha + nu < 1`).
- `delta::Real=0.069`: capital depreciation rate.
- `beta::Real=0.977`: discount factor.
- `gamma::Real=1.016`: balanced-growth-path gross growth factor.
- `xi_bar::Real=0.0083`: upper support of stochastic fixed adjustment cost ``\\xi \\sim U[0, \\bar{\\xi}]``.
- `b::Real=0.011`: costless investment-rate exemption band ``|i/k| \\le b``.
- `phi::Real=2.400`: Hansen–Rogerson representative-household leisure weight.
- `rho_z::Real=0.859`: persistence of aggregate log-TFP AR(1).
- `sigma_z::Real=0.014`: innovation standard deviation of aggregate log-TFP.
- `rho_e::Real=0.859`: persistence of idiosyncratic plant log-productivity AR(1).
- `sigma_e::Real=0.022`: innovation standard deviation of idiosyncratic plant log-productivity.
- `Z::Real=1.0`: steady-state aggregate TFP level.
- `k_grid::Union{Nothing,AbstractVector}=nothing`: optional custom ascending capital grid (auto-built when `nothing`).

# Returns
- `FirmSystem{Float64}`: calibrated heterogeneous plant population.
"""
function khan_thomas_example(; n_k::Int=16, n_eps::Int=3,
                             alpha::Real=_KT_ALPHA, nu::Real=_KT_NU,
                             delta::Real=_KT_DELTA, beta::Real=_KT_BETA,
                             gamma::Real=_KT_GAMMA, xi_bar::Real=_KT_XI_BAR,
                             b::Real=_KT_B, phi::Real=_KT_PHI,
                             rho_z::Real=_KT_RHO_Z, sigma_z::Real=_KT_SIGMA_Z,
                             rho_e::Real=_KT_RHO_E, sigma_e::Real=_KT_SIGMA_E,
                             Z::Real=1.0,
                             k_grid::Union{Nothing,AbstractVector}=nothing)
    T = Float64
    prod = _kt_unit_mean_productivity(rho_e, sigma_e, n_eps)
    α, ν, δ, β, γ = T(alpha), T(nu), T(delta), T(beta), T(gamma)
    z = T(Z)
    # Temporary system so the frictionless wage / grid share one calibration.
    kg_probe = k_grid === nothing ?
        _kt_default_grid(prod, α, ν, δ, β, γ, z; n_k=n_k, w=one(T)) :
        collect(T, k_grid)
    probe = FirmSystem{T}(kg_probe, prod, α, ν, δ, β, γ, T(xi_bar), T(b),
                          T(phi), T(rho_z), T(sigma_z), z)
    w_ss, _ = _kt_frictionless_wage(probe)
    kg = k_grid === nothing ?
        _kt_default_grid(prod, α, ν, δ, β, γ, z; n_k=n_k, w=w_ss) :
        collect(T, k_grid)
    return FirmSystem{T}(kg, prod, α, ν, δ, β, γ, T(xi_bar), T(b),
                         T(phi), T(rho_z), T(sigma_z), z)
end

# =============================================================================
# Plant VFI — (S,s) with stochastic fixed cost
# =============================================================================

"""
    _kt_lambda_bounds(k, fs) → (k_lo, k_hi)

Costless capital set `Λ(k)` of Khan–Thomas eq. (1) with `a = −b`.
"""
function _kt_lambda_bounds(k::T, fs::FirmSystem{T}) where {T<:AbstractFloat}
    ginv = one(T) / fs.gamma
    lo = (one(T) - fs.delta - fs.b) * k * ginv
    hi = (one(T) - fs.delta + fs.b) * k * ginv
    return (max(lo, fs.k_grid[1]), min(hi, fs.k_grid[end]))
end

function _kt_invest_rate(k::T, kp::T, fs::FirmSystem{T}) where {T<:AbstractFloat}
    return (fs.gamma * kp - (one(T) - fs.delta) * k) / k
end

"""
    _kt_plant_vfi(fs, w, z; p=1, max_iter=200, tol=1e-6, howard_steps=15,
                  init_value=nothing) → NamedTuple

Solve the plant Bellman at constant prices `(w, p)` and aggregate TFP `z`.
Returns value, unconstrained target `k* (ε)`, constrained `k^C(k, ε)`,
adjustment probability `G(ξ^T)`, and static labor.
"""
function _kt_plant_vfi(fs::FirmSystem{T}, w::T, z::T;
                       p::T=one(T),
                       max_iter::Int=200, tol::T=T(1e-6),
                       howard_steps::Int=15,
                       init_value::Union{Nothing,AbstractMatrix{T}}=nothing) where {T<:AbstractFloat}
    k_grid = fs.k_grid
    n_k = length(k_grid)
    e_vals = fs.productivity.states
    n_e = length(e_vals)
    Pi = fs.productivity.transition
    β = fs.beta
    γ = fs.gamma
    δ = fs.delta
    ξ̄ = fs.xi_bar
    α, ν = fs.alpha, fs.nu

    profit = zeros(T, n_k, n_e)
    n_pol = zeros(T, n_k, n_e)
    @inbounds for j in 1:n_e, i in 1:n_k
        n, y, π = _kt_static(z, e_vals[j], k_grid[i], α, ν, w)
        n_pol[i, j] = n
        profit[i, j] = π
    end

    V = zeros(T, n_k, n_e)
    if init_value !== nothing && size(init_value) == (n_k, n_e)
        copyto!(V, init_value)
    else
        @inbounds for j in 1:n_e, i in 1:n_k
            V[i, j] = p * (profit[i, j] + (one(T) - δ) * k_grid[i]) / (one(T) - β)
        end
    end

    EV = zeros(T, n_k, n_e)
    V_new = similar(V)
    k_star = fill(k_grid[1], n_e)
    k_con = zeros(T, n_k, n_e)
    adj_prob = zeros(T, n_k, n_e)

    converged = false
    for iter in 1:max_iter
        # Expected continuation on the capital grid, current ε → future ε.
        @inbounds for j in 1:n_e, i in 1:n_k
            ev = zero(T)
            for jp in 1:n_e
                ev += Pi[j, jp] * V[i, jp]
            end
            EV[i, j] = ev
        end

        @inbounds for j in 1:n_e
            ev_j = view(EV, :, j)
            R = let ev_j=ev_j, k_grid=k_grid, β=β, γ=γ, p=p
                kp -> -γ * p * kp + β * _linear_interp(k_grid, ev_j, kp)
            end
            # Unconstrained target depends only on ε.
            best_idx = 1
            best_val = R(k_grid[1])
            for i in 2:n_k
                val = R(k_grid[i])
                if val > best_val
                    best_val = val
                    best_idx = i
                end
            end
            lo_r = best_idx > 1 ? k_grid[best_idx - 1] : k_grid[1]
            hi_r = best_idx < n_k ? k_grid[best_idx + 1] : k_grid[n_k]
            kp_u = k_grid[best_idx]
            Eu = best_val
            if hi_r > lo_r + T(1e-14)
                kp_r, val_r = _golden_argmax(R, lo_r, hi_r)
                if isfinite(val_r) && val_r >= Eu
                    kp_u = kp_r
                    Eu = val_r
                end
            end
            k_star[j] = kp_u

            for i in 1:n_k
                lo_c, hi_c = _kt_lambda_bounds(k_grid[i], fs)
                if hi_c <= lo_c + T(1e-14)
                    kp_c = clamp(kp_u, k_grid[1], k_grid[end])
                    Ec = R(kp_c)
                else
                    # If the unconstrained target is already inside Λ(k), the
                    # plant adjusts for free (ξ^T = 0).
                    if lo_c <= kp_u <= hi_c
                        kp_c = kp_u
                        Ec = Eu
                    else
                        kp_c, Ec = _golden_argmax(R, lo_c, hi_c)
                    end
                end
                k_con[i, j] = kp_c
                if ξ̄ <= zero(T)
                    ξT = zero(T)
                else
                    ξhat = (Eu - Ec) / max(p * w, T(1e-14))
                    ξT = clamp(ξhat, zero(T), ξ̄)
                end
                G = ξ̄ <= zero(T) ? one(T) : ξT / ξ̄
                adj_prob[i, j] = G
                flow = p * (profit[i, j] + (one(T) - δ) * k_grid[i])
                # E[ξ | adjust] G = ξT^2 / (2 ξ̄); ξ̄ = 0 ⇒ everyone adjusts at cost 0.
                adj_cost = (ξ̄ <= zero(T) || ξT <= zero(T)) ? zero(T) :
                    p * w * (ξT * ξT) / (T(2) * ξ̄)
                V_new[i, j] = flow + G * Eu + (one(T) - G) * Ec - adj_cost
            end
        end

        # Howard policy evaluation at the just-computed (k*, k^C, G).
        for _h in 1:howard_steps
            @inbounds for j in 1:n_e, i in 1:n_k
                ev = zero(T)
                for jp in 1:n_e
                    ev += Pi[j, jp] * V_new[i, jp]
                end
                EV[i, j] = ev
            end
            @inbounds for j in 1:n_e
                ev_j = view(EV, :, j)
                Eu = -γ * p * k_star[j] + β * _linear_interp(k_grid, ev_j, k_star[j])
                for i in 1:n_k
                    Ec = -γ * p * k_con[i, j] + β * _linear_interp(k_grid, ev_j, k_con[i, j])
                    G = adj_prob[i, j]
                    ξT = G * ξ̄
                    adj_cost = (ξ̄ <= zero(T) || ξT <= zero(T)) ? zero(T) :
                        p * w * (ξT * ξT) / (T(2) * ξ̄)
                    flow = p * (profit[i, j] + (one(T) - δ) * k_grid[i])
                    V_new[i, j] = flow + G * Eu + (one(T) - G) * Ec - adj_cost
                end
            end
        end

        max_diff = zero(T)
        @inbounds for idx in eachindex(V)
            d = abs(V_new[idx] - V[idx])
            if !isfinite(d)
                max_diff = T(Inf)
                break
            elseif d > max_diff
                max_diff = d
            end
        end
        copyto!(V, V_new)
        if isfinite(max_diff) && max_diff < tol
            converged = true
            break
        end
    end
    if !converged && max_iter > 1
        @warn "_kt_plant_vfi did not converge after $max_iter iterations (tol = $tol)"
    end

    return (value=V, k_star=k_star, k_constrained=k_con, adj_prob=adj_prob,
            labor=n_pol, profit=profit, converged=converged)
end

# =============================================================================
# Stationary distribution and aggregation
# =============================================================================

"""
    _kt_transition(fs, k_star, k_con, adj_prob) → Matrix

Young (2010) lottery on the mixture of unconstrained and constrained capital
choices, times the idiosyncratic productivity chain.
"""
function _kt_transition(fs::FirmSystem{T}, k_star::AbstractVector{T},
                        k_con::AbstractMatrix{T},
                        adj_prob::AbstractMatrix{T}) where {T<:AbstractFloat}
    k_grid = fs.k_grid
    n_k = length(k_grid)
    n_e = length(fs.productivity.states)
    N = n_k * n_e
    Pi = fs.productivity.transition
    Λ = zeros(T, N, N)
    @inbounds for j in 1:n_e, i in 1:n_k
        col = (j - 1) * n_k + i
        G = adj_prob[i, j]
        for (kp, wt) in ((k_star[j], G), (k_con[i, j], one(T) - G))
            wt <= T(1e-16) && continue
            kb, w_lo, w_hi = _young_bracket(k_grid, clamp(kp, k_grid[1], k_grid[end]))
            for jp in 1:n_e
                p_e = Pi[j, jp]
                p_e <= T(1e-16) && continue
                if w_lo > T(1e-16)
                    Λ[(jp - 1) * n_k + kb, col] += wt * w_lo * p_e
                end
                if w_hi > T(1e-16)
                    Λ[(jp - 1) * n_k + kb + 1, col] += wt * w_hi * p_e
                end
            end
        end
    end
    return Λ
end

function _kt_stationary(Λ::AbstractMatrix{T}; max_iter::Int=20_000,
                        tol::T=T(1e-12)) where {T<:AbstractFloat}
    N = size(Λ, 1)
    μ = fill(one(T) / T(N), N)
    for _ in 1:max_iter
        μ_new = Λ * μ
        s = sum(μ_new)
        s > zero(T) && (μ_new ./= s)
        if maximum(abs.(μ_new .- μ)) < tol
            return μ_new, true
        end
        μ = μ_new
    end
    μ ./= sum(μ)
    @warn "_kt_stationary did not converge after $max_iter iterations (tol = $tol)"
    return μ, false
end

"""
Khan–Thomas Table 2 definition: a plant is *inactive* when `|i/k| < 0.01`.
"""
const _KT_INACTION_CUTOFF = 0.01

function _kt_aggregates(fs::FirmSystem{T}, μ::AbstractVector{T},
                        pol, w::T, z::T) where {T<:AbstractFloat}
    k_grid = fs.k_grid
    n_k = length(k_grid)
    n_e = length(fs.productivity.states)
    e_vals = fs.productivity.states
    D = reshape(μ, n_k, n_e)
    K = zero(T)
    N_prod = zero(T)
    N_adj = zero(T)
    Y = zero(T)
    I = zero(T)
    inact = zero(T)
    # Table 2: |i/k| < 0.01. On a coarse grid the constrained policy sits on
    # the exemption corners ±b (Table 1: b = 0.011), just outside that cutoff.
    # Count the (S,s) band |i/k| ≤ max(0.01, b) so inaction is the share of
    # plants inside the costless region.
    cut = max(T(_KT_INACTION_CUTOFF), fs.b)
    ξ̄ = fs.xi_bar
    @inbounds for j in 1:n_e, i in 1:n_k
        m = D[i, j]
        m <= zero(T) && continue
        k = k_grid[i]
        n, y, _ = _kt_static(z, e_vals[j], k, fs.alpha, fs.nu, w)
        G = pol.adj_prob[i, j]
        kp_u = pol.k_star[j]
        kp_c = pol.k_constrained[i, j]
        ir_u = _kt_invest_rate(k, kp_u, fs)
        ir_c = _kt_invest_rate(k, kp_c, fs)
        K += m * k
        N_prod += m * n
        # Expected adjustment labor = G · (ξ^T / 2) = ξT^2 / (2 ξ̄).
        ξT = G * ξ̄
        N_adj += m * (ξ̄ <= zero(T) ? zero(T) : (ξT * ξT) / (T(2) * ξ̄))
        Y += m * y
        I += m * (G * (fs.gamma * kp_u - (one(T) - fs.delta) * k) +
                  (one(T) - G) * (fs.gamma * kp_c - (one(T) - fs.delta) * k))
        inact += m * (G * T(abs(ir_u) <= cut) + (one(T) - G) * T(abs(ir_c) <= cut))
    end
    N = N_prod + N_adj
    C = Y - I
    return (K=K, N=N, N_prod=N_prod, N_adj=N_adj, Y=Y, I=I, C=C, inaction=inact)
end

# =============================================================================
# Steady state and MIT
# =============================================================================

"""
    KhanThomasSteadyState{T<:AbstractFloat} <: AbstractSteadyState

Stationary general equilibrium of a [`FirmSystem`](@ref) closed by a representative
Hansen–Rogerson household (`w = φ C` at numeraire price `p = 1`).

# Fields
- `firm::FirmSystem{T}`: plant population specification.
- `w::T`: market-clearing steady-state wage.
- `p::T`: output price numeraire.
- `K::T`: aggregate capital stock.
- `N::T`: aggregate labor demand.
- `Y::T`: aggregate output.
- `I::T`: aggregate investment.
- `C::T`: aggregate consumption (`Y - I`).
- `inaction::T`: stationary share of plants in the costless-investment inaction region.
- `distribution::Matrix{T}`: `n_k × n_e` stationary cross-sectional distribution over `(k, ε)`.
- `value::Matrix{T}`: `n_k × n_e` converged plant value function.
- `k_star::Vector{T}`: length-`n_e` unconstrained target capital policy per productivity state.
- `k_constrained::Matrix{T}`: `n_k × n_e` inaction-band constrained capital policy.
- `adj_prob::Matrix{T}`: `n_k × n_e` probability of paying the fixed adjustment cost.
- `labor::Matrix{T}`: `n_k × n_e` static plant labor demand.
- `converged::Bool`: `true` if both outer wage clearing and inner VFI converged.
- `iterations::Int`: number of outer wage iterations performed.
- `method::Symbol`: solution tag (`:steady_state`).

# See Also
[`FirmSystem`](@ref), [`khan_thomas_steady_state`](@ref), [`KhanThomasTransition`](@ref)
"""
struct KhanThomasSteadyState{T<:AbstractFloat} <: AbstractSteadyState
    firm::FirmSystem{T}
    w::T
    p::T
    K::T
    N::T
    Y::T
    I::T
    C::T
    inaction::T
    distribution::Matrix{T}
    value::Matrix{T}
    k_star::Vector{T}
    k_constrained::Matrix{T}
    adj_prob::Matrix{T}
    labor::Matrix{T}
    converged::Bool
    iterations::Int
    method::Symbol
end

"""
    KhanThomasTransition{T<:AbstractFloat}

Perfect-foresight MIT transition path of a Khan–Thomas heterogeneous-firm economy.

# Fields
- `Z::Vector{T}`: exogenous aggregate TFP path.
- `Y::Vector{T}`: aggregate output path.
- `I::Vector{T}`: aggregate investment path.
- `K::Vector{T}`: predetermined aggregate capital path.
- `N::Vector{T}`: aggregate labor path.
- `C::Vector{T}`: aggregate consumption path.
- `w::Vector{T}`: wage path along the transition.
- `ss::KhanThomasSteadyState{T}`: terminal/initial stationary equilibrium.
- `method::Symbol`: solution tag (`:mit`).
- `converged::Bool`: `true` if all aggregate paths remained finite.

# See Also
[`khan_thomas_mit`](@ref), [`KhanThomasSteadyState`](@ref)
"""
struct KhanThomasTransition{T<:AbstractFloat}
    Z::Vector{T}
    Y::Vector{T}
    I::Vector{T}
    K::Vector{T}
    N::Vector{T}
    C::Vector{T}
    w::Vector{T}
    ss::KhanThomasSteadyState{T}
    method::Symbol
    converged::Bool
end

function _kt_eval_wage(fs::FirmSystem{T}, w::T, z::T, p::T;
                       vfi_tol::T=T(1e-6), vfi_max_iter::Int=200,
                       howard_steps::Int=15,
                       init_value=nothing) where {T<:AbstractFloat}
    pol = _kt_plant_vfi(fs, w, z; p=p, max_iter=vfi_max_iter, tol=vfi_tol,
                        howard_steps=howard_steps, init_value=init_value)
    Λ = _kt_transition(fs, pol.k_star, pol.k_constrained, pol.adj_prob)
    μ, dist_ok = _kt_stationary(Λ)
    agg = _kt_aggregates(fs, μ, pol, w, z)
    C = agg.C
    resid = isfinite(C) && C > zero(T) ? w - fs.phi * C : w
    pol = merge(pol, (; converged=pol.converged && dist_ok))
    return pol, μ, agg, resid
end

"""
    khan_thomas_steady_state(fs::FirmSystem; kwargs...) → KhanThomasSteadyState
    khan_thomas_steady_state(spec::_CompiledSpec; kwargs...) → KhanThomasSteadyState

Compute the stationary GE of a Khan–Thomas plant population plus a
representative household. Does **not** call `_hh` or any
[`HouseholdSystem`](@ref) solver.

# Keyword Arguments
- `w0::Union{Nothing,Real}=nothing`: initial wage guess (defaults to the frictionless GE wage).
- `p::Real=1`: output price numeraire.
- `z::Union{Nothing,Real}=nothing`: aggregate TFP level (defaults to `fs.Z`).
- `tol::Real=1e-5`: outer `|w - φ C|` market-clearing tolerance.
- `max_iter::Int=16`: maximum outer wage iterations.
- `damping::Real=0.5`: relaxation weight on the wage update.
- `vfi_tol::Real=1e-6`: inner plant VFI convergence tolerance.
- `vfi_max_iter::Int=200`: maximum inner plant VFI iterations.
- `howard_steps::Int=15`: Howard policy-improvement steps per VFI sweep.
- `hh_solver=nothing`: must remain `nothing` (accepted only to reject household solver kwargs explicitly).
"""
function khan_thomas_steady_state(fs::FirmSystem{T};
                                  w0::Union{Nothing,Real}=nothing,
                                  p::Real=1,
                                  z::Union{Nothing,Real}=nothing,
                                  tol::Real=1e-5,
                                  max_iter::Int=16,
                                  damping::Real=0.5,
                                  vfi_tol::Real=1e-6,
                                  vfi_max_iter::Int=200,
                                  howard_steps::Int=15,
                                  hh_solver=nothing,
                                  kwargs...) where {T<:AbstractFloat}
    hh_solver === nothing || throw(ArgumentError(
        "khan_thomas_steady_state: household solvers do not apply to FirmSystem " *
        "(got hh_solver=:$hh_solver)"))
    z_ss = z === nothing ? fs.Z : T(z)
    p_ss = T(p)
    # Start at the nested frictionless wage (Khan–Thomas 2008 Appendix B /
    # Table 1), then iterate the lumpy w = φ C fixed point.
    w = w0 === nothing ? first(_kt_frictionless_wage(fs; z=z_ss)) : T(w0)
    w = max(w, T(1e-6))
    pol, μ, agg, resid = _kt_eval_wage(fs, w, z_ss, p_ss;
        vfi_tol=T(vfi_tol), vfi_max_iter=vfi_max_iter, howard_steps=howard_steps)
    best_w, best_pol, best_μ, best_agg, best_resid = w, pol, μ, agg, resid
    it = 1
    ok_outer = abs(resid) < T(tol)
    if !ok_outer
        for k in 2:max_iter
            it = k
            C = agg.C
            isfinite(C) && C > zero(T) || break
            w_tgt = fs.phi * C
            Δ = T(damping) * (w_tgt - w)
            cap = T(0.25) * max(abs(w), one(T))
            w = max(w + clamp(Δ, -cap, cap), T(1e-6))
            pol, μ, agg, resid = _kt_eval_wage(fs, w, z_ss, p_ss;
                vfi_tol=T(vfi_tol), vfi_max_iter=vfi_max_iter,
                howard_steps=howard_steps, init_value=pol.value)
            if abs(resid) < abs(best_resid)
                best_w, best_pol, best_μ, best_agg, best_resid = w, pol, μ, agg, resid
            end
            if abs(resid) < T(tol)
                ok_outer = true
                break
            end
        end
        w, pol, μ, agg, resid = best_w, best_pol, best_μ, best_agg, best_resid
    end
    ok_outer || @warn "khan_thomas_steady_state: wage fixed point did not reach " *
                      "|w − φ C| < $tol (resid = $resid) after $it iterations; " *
                      "returning the closest evaluated point."
    n_k = length(fs.k_grid)
    n_e = length(fs.productivity.states)
    D = reshape(copy(μ), n_k, n_e)
    return KhanThomasSteadyState{T}(
        fs, w, p_ss, agg.K, agg.N, agg.Y, agg.I, agg.C, agg.inaction,
        D, pol.value, pol.k_star, pol.k_constrained, pol.adj_prob, pol.labor,
        ok_outer && pol.converged, it, :steady_state)
end

"""
    khan_thomas_mit(ss::KhanThomasSteadyState{T}, Z_path::AbstractVector;
                    prices=:ss, vfi_tol=1e-6, vfi_max_iter=1, howard_steps=0,
                    max_iter=16, tol=1e-4, damping=0.5) -> KhanThomasTransition{T}

Compute a perfect-foresight MIT transition path (`method = :mit`) for a Khan–Thomas economy.

Each date applies the Bellman operator once with ``V_{t+1}`` as continuation value,
and aggregate capital `K` is predetermined.

# Arguments
- `ss::KhanThomasSteadyState{T}`: stationary equilibrium serving as initial and terminal condition.
- `Z_path::AbstractVector`: positive aggregate TFP path of length `>= 2`.

# Keyword Arguments
- `prices::Symbol=:ss`: `:ss` holds `(w, p)` at steady state; `:ge` iterates the wage path until `w_t ≈ φ C_t`.
- `vfi_tol::Real=1e-6`: tolerance passed to the one-step backward Bellman evaluation.
- `vfi_max_iter::Int=1`: backward Bellman iteration count per period (kept at `1` for transition stepping).
- `howard_steps::Int=0`: Howard steps per backward period (kept at `0` for transition stepping).
- `max_iter::Int=16`: maximum outer wage-path iterations when `prices === :ge`.
- `tol::Real=1e-4`: sup-norm wage-path convergence tolerance when `prices === :ge`.
- `damping::Real=0.5`: relaxation weight on wage-path updates when `prices === :ge`.

# Returns
- `KhanThomasTransition{T}`: aggregate transition paths and convergence flag.
"""
function khan_thomas_mit(ss::KhanThomasSteadyState{T}, Z_path::AbstractVector;
                         prices::Symbol=:ss,
                         vfi_tol::Real=1e-6,
                         vfi_max_iter::Int=1,
                         howard_steps::Int=0,
                         max_iter::Int=16,
                         tol::Real=1e-4,
                         damping::Real=0.5) where {T<:AbstractFloat}
    prices in (:ss, :ge) || throw(ArgumentError(
        "khan_thomas_mit: prices must be :ss or :ge, got :$prices"))
    Z = collect(T, Z_path)
    length(Z) >= 2 || throw(ArgumentError("khan_thomas_mit: Z_path needs at least 2 points"))
    all(>(zero(T)), Z) || throw(ArgumentError("khan_thomas_mit: every TFP value must be positive"))
    fs = ss.firm
    H = length(Z)
    n_k = length(fs.k_grid)
    n_e = length(fs.productivity.states)
    p = ss.p

    function _pf_pass!(w_path)
        V_next = copy(ss.value)
        pols = Vector{NamedTuple}(undef, H)
        for t in H:-1:1
            # One Bellman application; Howard would re-solve a stationary VFI.
            pol = _kt_plant_vfi(fs, w_path[t], Z[t]; p=p, max_iter=1,
                                tol=T(vfi_tol), howard_steps=0,
                                init_value=V_next)
            pols[t] = pol
            V_next = pol.value
        end
        μ = vec(ss.distribution)
        Y = zeros(T, H); I = zeros(T, H); K = zeros(T, H)
        N = zeros(T, H); C = zeros(T, H)
        ok = true
        for t in 1:H
            agg = _kt_aggregates(fs, μ, pols[t], w_path[t], Z[t])
            Y[t] = agg.Y; I[t] = agg.I; K[t] = agg.K
            N[t] = agg.N; C[t] = agg.C
            ok = ok && all(isfinite, (agg.Y, agg.I, agg.K, agg.N, agg.C))
            if t < H
                Λ = _kt_transition(fs, pols[t].k_star, pols[t].k_constrained,
                                   pols[t].adj_prob)
                μ = Λ * μ
                s = sum(μ)
                s > zero(T) && (μ ./= s)
            end
        end
        return Y, I, K, N, C, ok
    end
    _ = (vfi_max_iter, howard_steps)
    w_path = fill(ss.w, H)
    Y, I, K, N, C, ok = _pf_pass!(w_path)
    if prices === :ge
        for _ in 1:max_iter
            w_imp = [isfinite(C[t]) && C[t] > zero(T) ? fs.phi * C[t] : w_path[t] for t in 1:H]
            if maximum(abs.(w_imp .- w_path)) < T(tol)
                w_path = w_imp
                Y, I, K, N, C, ok = _pf_pass!(w_path)
                break
            end
            @inbounds for t in 1:H
                w_path[t] = (one(T) - T(damping)) * w_path[t] + T(damping) * w_imp[t]
            end
            Y, I, K, N, C, ok = _pf_pass!(w_path)
        end
    end
    return KhanThomasTransition{T}(Z, Y, I, K, N, C, w_path, ss, :mit, ok)
end

"""
    irf(ss::KhanThomasSteadyState{T}, horizon::Int; shock_size=0.01,
        persist=nothing, prices=:ss, kwargs...) -> ImpulseResponse{T}

Compute MIT impulse responses of `Y, I, K, N, C, Z` to an aggregate TFP shock in
deviations from the Khan–Thomas stationary equilibrium.

# Arguments
- `ss::KhanThomasSteadyState{T}`: stationary Khan–Thomas equilibrium.
- `horizon::Int`: impulse-response horizon (`horizon >= 2`).

# Keyword Arguments
- `shock_size::Real=0.01`: initial relative TFP shock size.
- `persist::Union{Nothing,Real}=nothing`: AR(1) persistence of the TFP shock path (defaults to `ss.firm.rho_z`).
- `prices::Symbol=:ss`: pricing mode forwarded to [`khan_thomas_mit`](@ref) (`:ss` or `:ge`).

# Returns
- `ImpulseResponse{T}`: deviations of `(Y, I, K, N, C, Z)` from steady state.
"""
function irf(ss::KhanThomasSteadyState{T}, horizon::Int;
             shock_size::Real=T(0.01), persist::Union{Nothing,Real}=nothing,
             prices::Symbol=:ss, kwargs...) where {T<:AbstractFloat}
    horizon >= 2 || throw(ArgumentError("irf(::KhanThomasSteadyState): horizon must be ≥ 2"))
    ρ = persist === nothing ? ss.firm.rho_z : T(persist)
    Zbar = ss.firm.Z
    Z = [Zbar * (one(T) + T(shock_size) * ρ^(n - 1)) for n in 1:horizon]
    tr = khan_thomas_mit(ss, Z; prices=prices, kwargs...)
    vals = hcat(tr.Y .- ss.Y, tr.I .- ss.I, tr.K .- ss.K,
                tr.N .- ss.N, tr.C .- ss.C, tr.Z .- Zbar)
    H, n = size(vals)
    point = reshape(Matrix{T}(vals), H, n, 1)
    return ImpulseResponse{T}(point, zeros(T, H, n, 1), zeros(T, H, n, 1),
                              H, ["Y", "I", "K", "N", "C", "Z"], ["Z"], :none)
end

# =============================================================================
# Display
# =============================================================================

function Base.show(io::IO, fs::FirmSystem{T}) where {T}
    print(io, "FirmSystem{$T}(n_k=", length(fs.k_grid),
          ", n_ε=", length(fs.productivity.states),
          ", ξ̄=", fs.xi_bar, ", b=", fs.b, ")")
end

function Base.show(io::IO, ss::KhanThomasSteadyState{T}) where {T}
    print(io, "KhanThomasSteadyState{$T}(K=", round(ss.K; digits=4),
          ", Y=", round(ss.Y; digits=4),
          ", I/K=", round(ss.I / max(ss.K, eps(T)); digits=4),
          ", inaction=", round(ss.inaction; digits=4),
          ", method=:", ss.method, ")")
end

function Base.show(io::IO, tr::KhanThomasTransition{T}) where {T}
    print(io, "KhanThomasTransition{$T}: ", length(tr.Z), " periods, method=:",
          tr.method, ", Y: ", round(tr.Y[1]; digits=4), " → ",
          round(tr.Y[end]; digits=4), ", converged=", tr.converged)
end

function report(io::IO, ss::KhanThomasSteadyState{T}) where {T}
    spec = Any[
        "Method"        string(ss.method);
        "Converged"     _yesno(ss.converged);
        "Iterations"    ss.iterations;
        "Capital K"     _fmt(ss.K);
        "Output Y"      _fmt(ss.Y);
        "Investment I"  _fmt(ss.I);
        "I/K"           _fmt(ss.I / max(ss.K, eps(T)));
        "Inaction"      _fmt(ss.inaction);
        "Labor N"       _fmt(ss.N);
        "Consumption C" _fmt(ss.C);
        "Wage w"        _fmt(ss.w);
    ]
    _pretty_table(io, spec;
        title="Khan–Thomas (2008) Plant Economy — Steady State",
        column_labels=["", ""],
        alignment=[:l, :r])
    return nothing
end
report(ss::KhanThomasSteadyState) = report(stdout, ss)
