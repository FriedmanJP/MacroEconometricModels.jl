# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
DCEGM — the endogenous grid method for discrete-continuous dynamic choice.

The plain endogenous grid method (`_egm_solve`) solves a purely continuous
consumption-savings problem. Adding a *discrete* choice — retire or work, own or
rent, adjust or not — makes the value function non-concave, so the Euler equation
is no longer sufficient: it admits spurious local optima, and the endogenous grid
it produces is non-monotone. Iskhakov, Jørgensen, Rust & Schjerning (2017) solve
this with an **upper-envelope** step that deletes the suboptimal branches of the
endogenous-grid consumption correspondence and locates the exact switching
threshold in the state.

This file provides

1. `_upper_envelope` — the core segment-deletion routine, usable and testable
   in isolation,
2. `DCEGMProblem` — a discrete-continuous household problem,
3. `dcegm_solve` — backward induction (finite horizon) or fixed-point iteration
   (infinite horizon) with per-option EGM plus the upper envelope, optionally
   smoothed by extreme-value taste shocks,
4. `dcegm_simulate` — a Young (2010) histogram whose transition respects the
   discrete choice,
5. `dcegm_steady_state` — bisection on `r` so household asset supply `A`
   equals Cobb-Douglas firm demand `K^d(r)` (G-10).

# References
- Iskhakov, F., Jørgensen, T. H., Rust, J., & Schjerning, B. (2017). The
  endogenous grid method for discrete-continuous dynamic choice models with
  (or without) taste shocks. *Quantitative Economics*, 8(2), 317–365.
- Carroll, C. D. (2006). The method of endogenous gridpoints for solving dynamic
  stochastic optimization problems. *Economics Letters*, 91(3), 312–320.
- Young, E. R. (2010). Solving the incomplete markets model with aggregate
  uncertainty using the Krusell-Smith algorithm and non-stochastic simulations.
  *Journal of Economic Dynamics and Control*, 34(1), 36–41.
"""


# =============================================================================
# Upper envelope — the core DCEGM step
# =============================================================================

"Linear interpolation on a strictly increasing segment; the caller checks support."
function _seg_interp(x::AbstractVector{T}, y::AbstractVector{T}, xi::T) where {T<:AbstractFloat}
    n = length(x)
    xi <= x[1] && return y[1]
    xi >= x[n] && return y[n]
    k = clamp(searchsortedfirst(x, xi) - 1, 1, n - 1)
    dx = x[k+1] - x[k]
    dx <= zero(T) && return y[k]
    return y[k] + (xi - x[k]) / dx * (y[k+1] - y[k])
end

"""
    _monotone_segments(M) -> Vector{UnitRange{Int}}

Split the endogenous grid `M` into maximal runs that are strictly increasing.
A run of a single point carries no interpolable information and is dropped.

Each descent `M[i] ≤ M[i-1]` marks a *loop* in the endogenous-grid
correspondence: the Euler equation has produced two candidate consumption levels
for the same cash-on-hand, only one of which is globally optimal.
"""
function _monotone_segments(M::AbstractVector{T}) where {T<:AbstractFloat}
    n = length(M)
    segs = UnitRange{Int}[]
    n == 0 && return segs
    i0 = 1
    @inbounds for i in 2:n
        if M[i] <= M[i-1]
            i - 1 > i0 && push!(segs, i0:(i-1))
            i0 = i
        end
    end
    n > i0 && push!(segs, i0:n)
    return segs
end

"""
    _upper_envelope(M, c, v) -> (M_env, c_env, v_env, n_kinks)

Upper envelope of a non-monotone endogenous-grid correspondence.

`M`, `c`, `v` are the cash-on-hand, consumption, and value produced by one EGM
sweep over the exogenous post-decision asset grid. When the discrete choice makes
the value function non-concave, `M` is non-monotone: the same cash-on-hand appears
on two or more branches, and the Euler equation cannot tell which is optimal.

The routine splits the correspondence into monotone segments, evaluates every
segment's value function on the union of all grid points, and keeps the maximizer.
Where the identity of the maximizing segment changes between two adjacent grid
points, both segments are linear on that interval (the grid contains every knot),
so the crossing

    M* = M_lo + (M_hi − M_lo) · f(M_lo) / (f(M_lo) − f(M_hi)),   f = v_p − v_q

is exact. `M*` is inserted **twice** — at `M*` with the left branch's consumption
and at `nextfloat(M*)` with the right branch's — because consumption jumps
discontinuously at a discrete-choice threshold while the value function does not.

# Returns
- `M_env`, `c_env`, `v_env` — the envelope, strictly increasing in `M_env`
- `n_kinks::Int` — number of switching thresholds found

# References
- Iskhakov, F., Jørgensen, T. H., Rust, J., & Schjerning, B. (2017).
  *Quantitative Economics*, 8(2), 317–365.
"""
function _upper_envelope(M::AbstractVector{T}, c::AbstractVector{T},
                         v::AbstractVector{T}) where {T<:AbstractFloat}
    n = length(M)
    (length(c) == n && length(v) == n) ||
        throw(ArgumentError("_upper_envelope: M, c, v must have equal length"))
    n >= 2 || return (collect(T, M), collect(T, c), collect(T, v), 0)

    segs = _monotone_segments(M)
    isempty(segs) && return (collect(T, M), collect(T, c), collect(T, v), 0)
    if length(segs) == 1
        r = segs[1]
        return (collect(T, M[r]), collect(T, c[r]), collect(T, v[r]), 0)
    end

    lo = T[M[r[1]] for r in segs]
    hi = T[M[r[end]] for r in segs]
    covers(s, x) = lo[s] <= x <= hi[s]

    grid = sort!(unique(collect(T, M)))
    M_env = T[]; c_env = T[]; v_env = T[]
    prev = 0
    prev_m = zero(T)
    kinks = 0

    for m in grid
        best_v = T(-Inf); best_c = zero(T); best = 0
        for (s, r) in enumerate(segs)
            covers(s, m) || continue
            vs = _seg_interp(view(M, r), view(v, r), m)
            if vs > best_v
                best_v = vs
                best_c = _seg_interp(view(M, r), view(c, r), m)
                best = s
            end
        end
        best == 0 && continue

        if prev != 0 && best != prev && covers(prev, m) && covers(best, prev_m)
            rp = segs[prev]; rq = segs[best]
            f_lo = _seg_interp(view(M, rp), view(v, rp), prev_m) -
                   _seg_interp(view(M, rq), view(v, rq), prev_m)
            f_hi = _seg_interp(view(M, rp), view(v, rp), m) -
                   _seg_interp(view(M, rq), view(v, rq), m)
            den = f_lo - f_hi
            if den != zero(T)
                m_star = prev_m + (m - prev_m) * f_lo / den
                if m_star <= prev_m
                    # The branches tie exactly at the previous knot, which is already
                    # in the envelope carrying the left branch. Consumption jumps
                    # immediately above it, so one point completes the kink.
                    push!(M_env, nextfloat(prev_m))
                    push!(c_env, _seg_interp(view(M, rq), view(c, rq), prev_m))
                    push!(v_env, _seg_interp(view(M, rq), view(v, rq), prev_m))
                    kinks += 1
                elseif m_star < m
                    push!(M_env, m_star)
                    push!(c_env, _seg_interp(view(M, rp), view(c, rp), m_star))
                    push!(v_env, _seg_interp(view(M, rp), view(v, rp), m_star))
                    push!(M_env, nextfloat(m_star))
                    push!(c_env, _seg_interp(view(M, rq), view(c, rq), m_star))
                    push!(v_env, _seg_interp(view(M, rq), view(v, rq), m_star))
                    kinks += 1
                end
            end
        end

        push!(M_env, m); push!(c_env, best_c); push!(v_env, best_v)
        prev = best; prev_m = m
    end

    return (M_env, c_env, v_env, kinks)
end

# =============================================================================
# DCEGMProblem
# =============================================================================

"""
    DCEGMProblem{T}

A discrete-continuous consumption-savings problem in the sense of Iskhakov,
Jørgensen, Rust & Schjerning (2017). Each period the household picks a discrete
option `d` from those its previous choice leaves feasible and a consumption level
`c`, subject to a credit limit:

```math
V_t(M, j, d_-) = \\max_{d \\in D(d_-)} v_t(M, j, d), \\qquad
v_t(M, j, d) = \\max_{c} u(c, d) + \\beta\\, E_j V_{t+1}(R(M - c) + y(d, j'), j', d)
```

where `M` is cash-on-hand, `j` the income state, and `d_-` last period's option.

# Constructor

    DCEGMProblem(; beta, R, utility, utility_prime, utility_prime_inv, income,
                   options, absorbing, asset_grid, income_process,
                   n_periods=0, taste_shock_scale=0.0, credit_limit=0.0,
                   information=FullInformation())

# Fields

| Field | Type | Description |
|---|---|---|
| `beta` | `T` | Discount factor |
| `R` | `T` | Gross return on savings |
| `utility` | Function | `u(c, d)` — `d` is the **integer index** into `options` |
| `utility_prime` | Function | `∂u/∂c (c, d)` |
| `utility_prime_inv` | Function | Inverse of `∂u/∂c` in its first argument: `(m, d) -> c` |
| `income` | Function | `y(d, j)` — income received next period after choosing `d`, in next period's income state `j` |
| `options` | `Vector{Symbol}` | Discrete alternatives |
| `absorbing` | `Vector{Bool}` | Option `k` absorbing ⇒ once chosen only `k` stays feasible |
| `asset_grid` | `Vector{T}` | Exogenous post-decision asset grid (must start at `credit_limit`) |
| `income_process` | `IncomeProcess{T}` | Idiosyncratic income states and transition |
| `n_periods` | `Int` | Life-cycle length; `0` ⇒ infinite horizon (stationary policy) |
| `taste_shock_scale` | `T` | Extreme-value taste-shock scale `λ`; `0` ⇒ deterministic upper envelope |
| `credit_limit` | `T` | Lower bound on end-of-period assets |
| `information` | `AbstractInformationStructure` | Information structure (`FullInformation()` default or [`Shannon`](@ref) for rationally inattentive discrete choice) |

# Keyword Arguments
- `information::AbstractInformationStructure=FullInformation()`: optional [`Shannon`](@ref) information structure activating Blahut–Arimoto discrete-choice rational inattention (`DCEGM-RI`).

The utility functions take the option **index**, not its symbol, so they stay
allocation-free inside the backward loop.
"""
struct DCEGMProblem{T<:AbstractFloat,FU,FUP,FUPI,FY,I<:AbstractInformationStructure}
    beta::T
    R::T
    utility::FU
    utility_prime::FUP
    utility_prime_inv::FUPI
    income::FY
    options::Vector{Symbol}
    absorbing::Vector{Bool}
    asset_grid::Vector{T}
    income_process::IncomeProcess{T}
    n_periods::Int
    taste_shock_scale::T
    credit_limit::T
    information::I
end

function DCEGMProblem{T,FU,FUP,FUPI,FY}(
    beta::T, R::T, utility::FU, utility_prime::FUP, utility_prime_inv::FUPI, income::FY,
    options::Vector{Symbol}, absorbing::Vector{Bool}, asset_grid::Vector{T},
    income_process::IncomeProcess{T}, n_periods::Int, taste_shock_scale::T, credit_limit::T,
) where {T<:AbstractFloat,FU,FUP,FUPI,FY}
    return DCEGMProblem{T,FU,FUP,FUPI,FY,FullInformation}(
        beta, R, utility, utility_prime, utility_prime_inv, income,
        options, absorbing, asset_grid, income_process, n_periods,
        taste_shock_scale, credit_limit, FullInformation(),
    )
end

solve(prob::DCEGMProblem; kwargs...) = dcegm_solve(prob; kwargs...)
compute_steady_state(prob::DCEGMProblem; kwargs...) = dcegm_solve(prob; kwargs...)

"""
    irf(prob::DCEGMProblem, horizon::Int; ss=nothing, firm=DCEGMFirm(), kwargs...) -> ImpulseResponse

Compute MIT impulse responses for a [`DCEGMProblem`](@ref), solving for its stationary
general equilibrium first when `ss` is not provided.

# Arguments
- `prob::DCEGMProblem`: discrete-continuous household problem specification.
- `horizon::Int`: impulse-response horizon (`horizon >= 2`).

# Keyword Arguments
- `ss::Union{Nothing,DCEGMEquilibrium}=nothing`: precomputed stationary equilibrium (computed via [`dcegm_steady_state`](@ref) when `nothing`).
- `firm::DCEGMFirm=DCEGMFirm()`: Cobb-Douglas firm specification used to close general equilibrium when `ss === nothing`.

# Returns
- `ImpulseResponse`: deviations of `(K, r, w, Y, Z)` from steady state.
"""
function irf(prob::DCEGMProblem, horizon::Int; ss=nothing, firm=DCEGMFirm(), kwargs...)
    eq = ss === nothing ? dcegm_steady_state(prob, firm) : ss
    return irf(eq, horizon; kwargs...)
end

fevd(prob::DCEGMProblem, horizon::Int; kwargs...) = _fevd_from_irf(irf(prob, horizon; kwargs...))

"""
    simulate(prob::DCEGMProblem, T_periods::Int; ss=nothing, firm=DCEGMFirm(), kwargs...) -> Matrix

Simulate aggregate levels `(K, r, w, Y, Z)` of a [`DCEGMProblem`](@ref) along a
deterministic MIT shock path.

# Arguments
- `prob::DCEGMProblem`: discrete-continuous household problem specification.
- `T_periods::Int`: number of periods to simulate (`T_periods >= 2`).

# Keyword Arguments
- `ss::Union{Nothing,DCEGMEquilibrium}=nothing`: precomputed stationary equilibrium (computed via [`dcegm_steady_state`](@ref) when `nothing`).
- `firm::DCEGMFirm=DCEGMFirm()`: Cobb-Douglas firm specification used to close general equilibrium when `ss === nothing`.

# Returns
- `Matrix`: `T_periods × 5` matrix with columns `[K, r, w, Y, Z]`.
"""
function simulate(prob::DCEGMProblem, T_periods::Int; ss=nothing, firm=DCEGMFirm(), kwargs...)
    eq = ss === nothing ? dcegm_steady_state(prob, firm) : ss
    return simulate(eq, T_periods; kwargs...)
end

function DCEGMProblem(; beta::Real, R::Real, utility, utility_prime,
                        utility_prime_inv, income,
                        options::AbstractVector{Symbol},
                        absorbing::AbstractVector{Bool},
                        asset_grid::AbstractVector{<:Real},
                        income_process::IncomeProcess{T},
                        n_periods::Int=0,
                        taste_shock_scale::Real=0.0,
                        credit_limit::Real=0.0,
                        information::AbstractInformationStructure=FullInformation()) where {T<:AbstractFloat}
    opts = collect(Symbol, options)
    abs_ = collect(Bool, absorbing)
    ag = collect(T, asset_grid)
    isempty(opts) && throw(ArgumentError("DCEGMProblem needs at least one discrete option"))
    length(abs_) == length(opts) || throw(ArgumentError(
        "`absorbing` has $(length(abs_)) entries but there are $(length(opts)) options"))
    length(unique(opts)) == length(opts) || throw(ArgumentError(
        "DCEGMProblem has duplicate options: $opts"))
    length(ag) >= 2 || throw(ArgumentError("`asset_grid` needs at least 2 points"))
    issorted(ag) || throw(ArgumentError("`asset_grid` must be sorted ascending"))
    n_periods >= 0 || throw(ArgumentError("`n_periods` must be non-negative (0 ⇒ infinite horizon)"))
    taste_shock_scale >= 0 || throw(ArgumentError("`taste_shock_scale` must be non-negative"))
    0 < beta < 1 || throw(ArgumentError("`beta` must lie in (0, 1), got $beta"))
    isapprox(ag[1], T(credit_limit); atol=sqrt(eps(T))) || throw(ArgumentError(
        "`asset_grid` must start at the credit limit $(credit_limit), got $(ag[1])"))
    return DCEGMProblem{T,typeof(utility),typeof(utility_prime),
                        typeof(utility_prime_inv),typeof(income),typeof(information)}(
        T(beta), T(R), utility, utility_prime, utility_prime_inv, income,
        opts, abs_, ag, income_process, n_periods, T(taste_shock_scale), T(credit_limit),
        information)
end

"""
    DCEGMUtility{T<:AbstractFloat,U}

Callable discrete-continuous flow utility ``u(c, d) = \\text{flow}(c) - \\text{option\\_disutility}[d]``,
returning `-Inf` when ``c \\le 0``.

# Fields
- `flow::U`: consumption flow utility functor (typically [`CRRAUtility`](@ref)).
- `option_disutility::Vector{T}`: additive utility penalty per discrete option index `d`.

# See Also
[`DCEGMProblem`](@ref), [`CRRAUtility`](@ref)
"""
struct DCEGMUtility{T<:AbstractFloat,U}
    flow::U
    option_disutility::Vector{T}
end
DCEGMUtility(flow, option_disutility::AbstractVector{T}) where {T<:AbstractFloat} =
    DCEGMUtility{T,typeof(flow)}(flow, collect(T, option_disutility))

function (u::DCEGMUtility{T})(c, d::Integer) where {T<:AbstractFloat}
    cc = convert(T, c)
    cc > zero(T) || return T(-Inf)
    return u.flow(cc) - u.option_disutility[Int(d)]
end

"""
    DCEGMIncome{T<:AbstractFloat}

Callable discrete-continuous income schedule ``y(d, j)`` paying `wage * states[j]`
on the working option and `pension` otherwise.

# Fields
- `wage::T`: wage rate per efficiency unit of labor.
- `pension::T`: flat income received on non-working options.
- `states::Vector{T}`: idiosyncratic labor-productivity levels across income states `j`.
- `work_option::Int`: 1-based index of the working discrete option.

# See Also
[`DCEGMProblem`](@ref), [`DCEGMUtility`](@ref)
"""
struct DCEGMIncome{T<:AbstractFloat}
    wage::T
    pension::T
    states::Vector{T}
    work_option::Int
end

function (y::DCEGMIncome{T})(d::Integer, j::Integer) where {T<:AbstractFloat}
    return d == y.work_option ? y.wage * y.states[j] : y.pension
end

"Options still feasible after choosing option `d` last period."
_dcegm_feasible(prob::DCEGMProblem, d::Int) =
    prob.absorbing[d] ? (d:d) : (1:length(prob.options))

# =============================================================================
# DCEGMSolution
# =============================================================================

"""
    DCEGMSolution{T}

Solution of a [`DCEGMProblem`](@ref).

Policies are stored per period, per discrete option, and per income state on the
option's own **endogenous** cash-on-hand grid, which the upper envelope leaves
non-uniform and generally different across options.

# Fields

| Field | Type | Description |
|---|---|---|
| `M` | `Array{Vector{T},3}` | `M[t, d, j]` — endogenous cash-on-hand grid |
| `c` | `Array{Vector{T},3}` | `c[t, d, j]` — consumption on that grid |
| `v` | `Array{Vector{T},3}` | `v[t, d, j]` — conditional value `v_t(M, j, d)` |
| `ev_constrained` | `Array{T,3}` | Continuation value at the credit limit, for the constrained branch |
| `n_kinks` | `Array{Int,3}` | Switching thresholds the envelope found per `(t, d, j)` |
| `prob` | `DCEGMProblem{T}` | Problem solved |
| `n_periods` | `Int` | Stored periods (`1` for the stationary infinite-horizon policy) |
| `converged` | `Bool` | Finite horizon: always `true` (backward induction is exact). Infinite horizon: whether the policy fixed point met `tol` |
| `iterations` | `Int` | Infinite-horizon iterations used (`0` for finite horizon) |
| `sup_diff` | `T` | Final sup-norm policy change (infinite horizon) |
| `uncond_probs` | `Union{Nothing,Array{T,3}}` | Unconditional discrete-choice probabilities under [`Shannon`](@ref) rational inattention (`nothing` under `FullInformation`) |
| `consideration_set` | `Union{Nothing,Array{Bool,3}}` | Active discrete-choice consideration-set indicators under [`Shannon`](@ref) (`nothing` under `FullInformation`) |
| `ri_omega_nat` | `T` | Marginal information cost in nats per decision (`0` under `FullInformation`) |
"""
struct DCEGMSolution{T<:AbstractFloat}
    M::Array{Vector{T},3}
    c::Array{Vector{T},3}
    v::Array{Vector{T},3}
    ev_constrained::Array{T,3}
    n_kinks::Array{Int,3}
    prob::DCEGMProblem{T}
    n_periods::Int
    converged::Bool
    iterations::Int
    sup_diff::T
    uncond_probs::Matrix{T}
    consideration_set::Vector{Int}
    ri_omega_nat::T
end

function DCEGMSolution{T}(
    M::Array{Vector{T},3}, c::Array{Vector{T},3}, v::Array{Vector{T},3},
    ev_constrained::Array{T,3}, n_kinks::Array{Int,3}, prob::DCEGMProblem{T},
    n_periods::Int, converged::Bool, iterations::Int, sup_diff::T,
) where {T<:AbstractFloat}
    n_d = length(prob.options)
    up = fill(one(T) / T(n_d), n_periods, n_d)
    return DCEGMSolution{T}(
        M, c, v, ev_constrained, n_kinks, prob, n_periods,
        converged, iterations, sup_diff, up, collect(1:n_d), zero(T),
    )
end

"""
    dcegm_policy(sol, t, d, j, M) -> (c, v)

Consumption and conditional value of option `d` in income state `j` at cash-on-hand
`M`, period `t`.

Below the smallest endogenous grid point the household is **credit constrained**:
it saves exactly the credit limit and consumes the rest, so consumption and value
are evaluated analytically rather than extrapolated. Above it, the envelope is
interpolated linearly.
"""
function dcegm_policy(sol::DCEGMSolution{T}, t::Int, d::Int, j::Int, M::Real) where {T<:AbstractFloat}
    prob = sol.prob
    Mv = sol.M[t, d, j]
    m = T(M)
    if isempty(Mv) || m <= Mv[1]
        c = m - prob.credit_limit
        c <= zero(T) && return (zero(T), T(-Inf))
        return (c, prob.utility(c, d) + prob.beta * sol.ev_constrained[t, d, j])
    end
    return (_seg_interp(Mv, sol.c[t, d, j], m), _seg_interp(Mv, sol.v[t, d, j], m))
end

"""
    dcegm_choice_probabilities(sol, t, d_prev, j, M) -> Vector{T}

Probability of each discrete option at `(t, M, j)` given last period's option
`d_prev`. Infeasible options get probability zero.

With taste shocks (`taste_shock_scale = λ > 0`) these are the multinomial-logit
probabilities `exp(v_d/λ) / Σ exp(v_d'/λ)`, computed with the log-sum-exp shift.
With `λ = 0` the vector is degenerate at the argmax — the deterministic switching
rule the upper envelope pins down.
"""
function dcegm_choice_probabilities(sol::DCEGMSolution{T}, t::Int, d_prev::Int,
                                    j::Int, M::Real) where {T<:AbstractFloat}
    prob = sol.prob
    n_d = length(prob.options)
    feas = _dcegm_feasible(prob, d_prev)
    vals = fill(T(-Inf), n_d)
    for d in feas
        vals[d] = dcegm_policy(sol, t, d, j, M)[2]
    end
    if prob.information isa Shannon
        return _dcegm_ri_softmax(vals, @view(sol.uncond_probs[t, :]), sol.ri_omega_nat, feas)
    end
    return _dcegm_softmax(vals, prob.taste_shock_scale)
end

"Prior-weighted rational-inattention choice probabilities P(d|s) ∝ P(d) exp(v_d / ω)."
function _dcegm_ri_softmax(vals::Vector{T}, prior_p::AbstractVector{T},
                           omega::T, feas) where {T<:AbstractFloat}
    n = length(vals)
    p = zeros(T, n)
    if length(feas) == 1
        p[first(feas)] = one(T)
        return p
    end
    if omega <= zero(T)
        return _dcegm_softmax(vals, zero(T))
    end
    if isinf(omega)
        s = zero(T)
        for d in feas
            s += prior_p[d]
        end
        if s > zero(T)
            for d in feas; p[d] = prior_p[d] / s; end
        else
            p[first(feas)] = one(T)
        end
        return p
    end
    # Log-sum-exp with endogenous prior P(d) (options with P(d) == 0 are pruned)
    lmax = T(-Inf)
    for d in feas
        if prior_p[d] > zero(T) && isfinite(vals[d])
            lv = vals[d] / omega + log(prior_p[d])
            lv > lmax && (lmax = lv)
        end
    end
    if !isfinite(lmax)
        return _dcegm_softmax(vals, zero(T))
    end
    s = zero(T)
    @inbounds for d in feas
        if prior_p[d] > zero(T) && isfinite(vals[d])
            w = exp(vals[d] / omega + log(prior_p[d]) - lmax)
            p[d] = w
            s += w
        end
    end
    s > zero(T) ? (p ./= s) : (p[argmax(vals)] = one(T))
    return p
end

"Prior-weighted inclusive value V(s) = ω log Σ P(d) exp(v_d / ω) under Shannon RI."
function _dcegm_ri_inclusive_value(vals::Vector{T}, prior_p::AbstractVector{T},
                                   omega::T, feas) where {T<:AbstractFloat}
    if length(feas) == 1
        return vals[first(feas)]
    end
    if omega <= zero(T)
        return maximum(vals[d] for d in feas)
    end
    if isinf(omega)
        s = zero(T); acc = zero(T)
        for d in feas
            if prior_p[d] > zero(T) && isfinite(vals[d])
                s += prior_p[d]
                acc += prior_p[d] * vals[d]
            end
        end
        return s > zero(T) ? (acc / s) : maximum(vals[d] for d in feas)
    end
    lmax = T(-Inf)
    for d in feas
        if prior_p[d] > zero(T) && isfinite(vals[d])
            lv = vals[d] / omega + log(prior_p[d])
            lv > lmax && (lmax = lv)
        end
    end
    !isfinite(lmax) && return maximum(vals[d] for d in feas)
    s = zero(T)
    for d in feas
        if prior_p[d] > zero(T) && isfinite(vals[d])
            s += exp(vals[d] / omega + log(prior_p[d]) - lmax)
        end
    end
    return s > zero(T) ? omega * (lmax + log(s)) : maximum(vals[d] for d in feas)
end

"Multinomial-logit weights over `vals` at scale `lambda` (`lambda = 0` ⇒ argmax)."
function _dcegm_softmax(vals::Vector{T}, lambda::T) where {T<:AbstractFloat}
    n = length(vals)
    p = zeros(T, n)
    vmax = maximum(vals)
    if !isfinite(vmax)
        p[argmax(vals)] = one(T)
        return p
    end
    if lambda <= zero(T)
        best = 1; bv = T(-Inf)
        for k in 1:n
            vals[k] > bv && (bv = vals[k]; best = k)
        end
        p[best] = one(T)
        return p
    end
    s = zero(T)
    @inbounds for k in 1:n
        if isfinite(vals[k])
            p[k] = exp((vals[k] - vmax) / lambda)
            s += p[k]
        end
    end
    s > zero(T) ? (p ./= s) : (p[argmax(vals)] = one(T))
    return p
end

"""
    _dcegm_value_and_slope(sol, t, d_prev, j, M) -> (V, dV_dM)

Smoothed value `V_t(M, j, d_prev)` and its derivative.

With taste shocks `V = λ log Σ_d exp(v_d/λ)`; with `λ = 0` it is the maximum. The
envelope theorem gives `dV/dM = Σ_d P(d) · u_c(c_d(M), d)` in both cases — the
identity that makes the smoothed value function differentiable and lets the
next EGM step use an ordinary Euler equation (Iskhakov et al. 2017, §4).
"""
function _dcegm_value_and_slope(sol::DCEGMSolution{T}, t::Int, d_prev::Int,
                                j::Int, M::T) where {T<:AbstractFloat}
    prob = sol.prob
    n_d = length(prob.options)
    feas = _dcegm_feasible(prob, d_prev)
    vals = fill(T(-Inf), n_d)
    cs = zeros(T, n_d)
    for d in feas
        cd, vd = dcegm_policy(sol, t, d, j, M)
        cs[d] = cd
        vals[d] = vd
    end
    is_ri = prob.information isa Shannon
    lambda = prob.taste_shock_scale
    p = is_ri ? _dcegm_ri_softmax(vals, @view(sol.uncond_probs[t, :]), sol.ri_omega_nat, feas) :
                _dcegm_softmax(vals, lambda)

    vmax = maximum(vals)
    V = if is_ri
        _dcegm_ri_inclusive_value(vals, @view(sol.uncond_probs[t, :]), sol.ri_omega_nat, feas)
    elseif !isfinite(vmax) || lambda <= zero(T)
        vmax
    else
        s = zero(T)
        for d in feas
            isfinite(vals[d]) && (s += exp((vals[d] - vmax) / lambda))
        end
        vmax + lambda * log(s)
    end

    dV = zero(T)
    for d in feas
        p[d] > zero(T) || continue
        if cs[d] <= zero(T)
            # Cash-on-hand has hit the credit limit: consumption goes to zero and the
            # marginal value of a further unit of wealth diverges. Returning 0 here
            # (the opposite limit) inverts the Euler equation into c = ∞ and poisons
            # the whole backward recursion with Inf/NaN.
            return (V, T(Inf))
        end
        dV += p[d] * prob.utility_prime(cs[d], d)
    end
    return (V, dV)
end

# =============================================================================
# dcegm_solve
# =============================================================================

"""
    dcegm_solve(prob; max_iter=500, tol=1e-8, verbose=false) -> DCEGMSolution

Solve a [`DCEGMProblem`](@ref) by the endogenous grid method with an upper
envelope (Iskhakov, Jørgensen, Rust & Schjerning 2017).

For each period, discrete option `d`, and income state `j`, one EGM sweep over the
exogenous post-decision asset grid gives candidate `(M, c, v)` triples from the
Euler equation

```math
u_c(c, d) = \\beta R\\, E_j\\!\\left[\\sum_{d'} P(d' \\mid M') \\, u_c(c'(M', d'), d')\\right]
```

Because the discrete choice makes the continuation value non-concave, the
resulting `M` sequence is non-monotone; `_upper_envelope` deletes the
suboptimal branches and inserts the exact switching thresholds.

With `n_periods > 0` the solver runs backward induction from a terminal period in
which the household consumes all cash-on-hand. With `n_periods == 0` it iterates
the same backward step to a stationary fixed point and reports convergence.

# Arguments
| Keyword | Type | Default | Description |
|---|---|---|---|
| `max_iter` | `Int` | `500` | Infinite-horizon iteration cap |
| `tol` | `Real` | ``10^{-8}`` | Sup-norm policy tolerance (infinite horizon) |
| `verbose` | `Bool` | `false` | Emit per-iteration `@info` diagnostics (`@debug` when `false`) |

# Returns
[`DCEGMSolution{T}`](@ref).

# References
- Iskhakov, F., Jørgensen, T. H., Rust, J., & Schjerning, B. (2017). The
  endogenous grid method for discrete-continuous dynamic choice models with
  (or without) taste shocks. *Quantitative Economics*, 8(2), 317–365.
"""
function dcegm_solve(prob::DCEGMProblem{T}; max_iter::Int=500, tol::Real=1e-8,
                     verbose::Bool=false) where {T<:AbstractFloat}
    n_d = length(prob.options)
    n_e = length(prob.income_process.states)
    finite = prob.n_periods > 0
    n_store = finite ? prob.n_periods : 1

    is_ri = prob.information isa Shannon
    om_init = if is_ri
        sh = prob.information::Shannon
        if sh.cost !== nothing
            T(information_cost_per_nat(sh))
        elseif sh.capacity !== nothing && isinf(sh.capacity)
            zero(T)
        elseif sh.capacity !== nothing && sh.capacity == zero(T)
            T(Inf)
        else
            one(T)
        end
    else
        zero(T)
    end

    M = Array{Vector{T},3}(undef, n_store, n_d, n_e)
    c = Array{Vector{T},3}(undef, n_store, n_d, n_e)
    v = Array{Vector{T},3}(undef, n_store, n_d, n_e)
    ev_c = zeros(T, n_store, n_d, n_e)
    kinks = zeros(Int, n_store, n_d, n_e)
    uncond_p = fill(one(T) / T(n_d), n_store, n_d)
    cset = collect(1:n_d)
    sol = DCEGMSolution{T}(M, c, v, ev_c, kinks, prob, n_store, true, 0, zero(T),
                           uncond_p, cset, om_init)

    # ── Terminal period (or the infinite-horizon seed): consume everything ───
    # Assets are run down to the credit limit, so c = M − ā on every grid point and
    # the value is the flow utility alone. `ev_constrained = 0` makes the analytic
    # constrained branch of `dcegm_policy` agree with this exactly below the grid.
    a_grid = prob.asset_grid
    term = n_store
    Mgrid = collect(T, a_grid)
    ct = Mgrid .- prob.credit_limit
    ct[1] = max(ct[1], eps(T))          # the grid starts at ā, where c = 0 is not loggable
    for d in 1:n_d, j in 1:n_e
        M[term, d, j] = copy(Mgrid)
        c[term, d, j] = copy(ct)
        v[term, d, j] = T[prob.utility(x, d) for x in ct]
        ev_c[term, d, j] = zero(T)
        kinks[term, d, j] = 0
    end

    Pi = prob.income_process.transition
    converged = true
    iters = 0
    diff = zero(T)

    function _run_inner_egm!(s::DCEGMSolution{T}, inner_max::Int, inner_tol::T)
        conv_i = true
        it_i = 0
        df_i = zero(T)
        if finite
            for t in (prob.n_periods - 1):-1:1
                _dcegm_backward!(s, t, t + 1, Pi)
            end
        else
            conv_i = false
            prev_c = [copy(s.c[1, d, j]) for d in 1:n_d, j in 1:n_e]
            prev_M = [copy(s.M[1, d, j]) for d in 1:n_d, j in 1:n_e]
            for it in 1:inner_max
                it_i = it
                _dcegm_backward!(s, 1, 1, Pi)
                df_i = zero(T)
                for d in 1:n_d, j in 1:n_e
                    for (k, m) in enumerate(prev_M[d, j])
                        df_i = max(df_i, abs(dcegm_policy(s, 1, d, j, m)[1] - prev_c[d, j][k]))
                    end
                    prev_M[d, j] = copy(s.M[1, d, j])
                    prev_c[d, j] = copy(s.c[1, d, j])
                end
                if verbose
                    @info "DCEGM iter $it: sup|Δc| = $df_i"
                elseif get_log_level() <= Logging.Debug
                    with_log_level(() -> @debug("DCEGM iter $it: sup|Δc| = $df_i"), Logging.Debug)
                else
                    @debug "DCEGM iter $it: sup|Δc| = $df_i"
                end
                if df_i < inner_tol
                    conv_i = true
                    break
                end
            end
        end
        return conv_i, it_i, df_i
    end

    if !is_ri
        converged, iters, diff = _run_inner_egm!(sol, max_iter, T(tol))
        return DCEGMSolution{T}(M, c, v, ev_c, kinks, prob, n_store, converged, iters, diff,
                                uncond_p, cset, zero(T))
    end

    # ── Rational Inattention DCEGM-RI (Steiner, Stewart & Matějka 2017) ─────
    # Alternate inner EGM Bellman solves with Blahut–Arimoto endogenous prior
    # P(d) = E[P(d | s)] updates over the stationary / simulated distribution Λ.
    sh = prob.information::Shannon
    cap_nats = sh.capacity === nothing ? nothing : T(information_capacity_nats(sh))
    fixed_om = sh.cost === nothing ? nothing : T(information_cost_per_nat(sh))
    cur_om = om_init

    # Build reference cash-on-hand evaluation grid for Blahut–Arimoto prior updates
    max_inc = maximum(T(prob.income(d, j)) for d in 1:n_d, j in 1:n_e)
    min_inc = minimum(T(prob.income(d, j)) for d in 1:n_d, j in 1:n_e)
    m_lo = max(prob.credit_limit + T(1e-3), prob.R * a_grid[1] + min_inc)
    m_hi = max(m_lo + one(T), prob.R * a_grid[end] + max_inc)
    n_m_ri = min(max(length(a_grid), 25), 60)
    m_grid = collect(T, range(m_lo, m_hi; length=n_m_ri))
    nonabs = findall(!, prob.absorbing)

    function _ba_update_slice(s::DCEGMSolution{T}, t_sl::Int, weights_mj::Matrix{T},
                              om_in::T)
        S_cnt = n_m_ri * n_e
        U_mat = Matrix{T}(undef, n_d, S_cnt)
        mu_vec = Vector{T}(undef, S_cnt)
        col = 0
        for j in 1:n_e, i in 1:n_m_ri
            col += 1
            mu_vec[col] = max(weights_mj[i, j], zero(T))
            for d in 1:n_d
                vd = dcegm_policy(s, t_sl, d, j, m_grid[i])[2]
                U_mat[d, col] = isfinite(vd) ? vd : T(-1e12)
            end
        end
        wt_sum = sum(mu_vec)
        if wt_sum <= T(1e-15)
            fill!(mu_vec, one(T) / T(S_cnt))
        else
            mu_vec ./= wt_sum
        end
        # Keep only positive-weight states for _solve_ri_discrete_kernel
        pos = findall(>(T(1e-15)), mu_vec)
        U_pos = U_mat[:, pos]
        mu_pos = mu_vec[pos]
        mu_pos ./= sum(mu_pos)

        om_use = om_in
        if cap_nats !== nothing && isfinite(cap_nats) && cap_nats > zero(T)
            # Bisect ω_nat so mutual information matches cap_nats
            lo_o = T(1e-5); hi_o = T(1e3)
            for _ in 1:35
                mid_o = sqrt(lo_o * hi_o)
                res_m = _solve_ri_discrete_kernel(U_pos, mu_pos, mid_o; tol=T(1e-10), max_iter=2000)
                if abs(res_m.mutual_info_nats - cap_nats) < T(1e-6) * max(one(T), cap_nats)
                    om_use = mid_o
                    break
                elseif res_m.mutual_info_nats > cap_nats
                    lo_o = mid_o
                else
                    hi_o = mid_o
                end
                om_use = mid_o
            end
        end
        ba = _solve_ri_discrete_kernel(U_pos, mu_pos, om_use; tol=T(1e-11), max_iter=3000)
        return ba.uncond_probs, om_use
    end

    ri_outer_max = 25
    for outer in 1:ri_outer_max
        sol = DCEGMSolution{T}(M, c, v, ev_c, kinks, prob, n_store, true, 0, zero(T),
                               uncond_p, cset, cur_om)
        converged, iters, diff = _run_inner_egm!(sol, max_iter, T(tol))

        # No discrete choice possible if all states absorbing or single option
        if n_d <= 1 || isempty(nonabs) || (fixed_om !== nothing && fixed_om == zero(T)) ||
           (cap_nats !== nothing && isinf(cap_nats))
            break
        end

        max_dp = zero(T)
        if !finite
            # Compute stationary Young distribution over (m_grid, j, d_prev)
            Λ = _dcegm_transition(sol, m_grid)
            distv, _ = _stationary_dist_young(Λ; max_iter=5000, tol=T(1e-9))
            w_mj = zeros(T, n_m_ri, n_e)
            for d0 in nonabs, j in 1:n_e, i in 1:n_m_ri
                w_mj[i, j] += distv[i + (j - 1) * n_m_ri + (d0 - 1) * n_m_ri * n_e]
            end
            if sum(w_mj) <= T(1e-12)
                # Fall back to income stationary weights across cash-on-hand grid
                for j in 1:n_e, i in 1:n_m_ri
                    w_mj[i, j] = prob.income_process.stationary_dist[j] / T(n_m_ri)
                end
            end
            p_new, om_new = _ba_update_slice(sol, 1, w_mj, cur_om)
            for d in 1:n_d
                max_dp = max(max_dp, abs(p_new[d] - uncond_p[1, d]))
                uncond_p[1, d] = T(0.8) * p_new[d] + T(0.2) * uncond_p[1, d]
            end
            uncond_p[1, :] ./= sum(@view uncond_p[1, :])
            cur_om = om_new
        else
            # Finite horizon: simulate forward distribution and update per-period priors
            start_opt = prob.options[nonabs[end]]
            sim_d = dcegm_simulate(sol; grid=m_grid, start_option=start_opt)
            for t in 1:(n_store - 1)
                w_mj = zeros(T, n_m_ri, n_e)
                for d0 in nonabs, j in 1:n_e, i in 1:n_m_ri
                    w_mj[i, j] += sim_d.density[t, i, j, d0]
                end
                p_new, om_new = _ba_update_slice(sol, t, w_mj, cur_om)
                for d in 1:n_d
                    max_dp = max(max_dp, abs(p_new[d] - uncond_p[t, d]))
                    uncond_p[t, d] = T(0.8) * p_new[d] + T(0.2) * uncond_p[t, d]
                end
                uncond_p[t, :] ./= sum(@view uncond_p[t, :])
                t == 1 && (cur_om = om_new)
            end
        end
        if max_dp < T(1e-7)
            # One final clean inner EGM solve with converged uncond_p
            sol = DCEGMSolution{T}(M, c, v, ev_c, kinks, prob, n_store, true, 0, zero(T),
                                   uncond_p, cset, cur_om)
            converged, iters, diff = _run_inner_egm!(sol, max_iter, T(tol))
            break
        end
    end

    # Threshold pruned options cleanly to exact zero
    for t in 1:n_store
        for d in 1:n_d
            uncond_p[t, d] < T(1e-7) && (uncond_p[t, d] = zero(T))
        end
        s_t = sum(@view uncond_p[t, :])
        s_t > zero(T) && (uncond_p[t, :] ./= s_t)
    end
    mean_p = vec(mean(uncond_p; dims=1))
    cset = Int[d for d in 1:n_d if mean_p[d] > zero(T)]
    return DCEGMSolution{T}(M, c, v, ev_c, kinks, prob, n_store, converged, iters, diff,
                            uncond_p, cset, cur_om)
end

"""
    _dcegm_backward!(sol, t, t_next, Pi)

One DCEGM backward step: fill period `t`'s policies from period `t_next`'s, for
every discrete option and income state. Writes in place into `sol`.

Reading and writing the same slice (`t == t_next`) is the infinite-horizon fixed
point; the candidate arrays are built in full before any slice is overwritten, so
the update is well defined.
"""
function _dcegm_backward!(sol::DCEGMSolution{T}, t::Int, t_next::Int,
                          Pi::AbstractMatrix{T}) where {T<:AbstractFloat}
    prob = sol.prob
    n_d = length(prob.options)
    n_e = length(prob.income_process.states)
    a_grid = prob.asset_grid
    n_a = length(a_grid)
    beta, R = prob.beta, prob.R

    new_M = Array{Vector{T},2}(undef, n_d, n_e)
    new_c = Array{Vector{T},2}(undef, n_d, n_e)
    new_v = Array{Vector{T},2}(undef, n_d, n_e)
    new_ev = zeros(T, n_d, n_e)
    new_k = zeros(Int, n_d, n_e)

    n_pairs = n_d * n_e
    nw = min(n_pairs, max(1, Threads.nthreads()))
    Mc_pool = [zeros(T, n_a) for _ in 1:nw]
    cc_pool = [zeros(T, n_a) for _ in 1:nw]
    vc_pool = [zeros(T, n_a) for _ in 1:nw]
    err_slot = Vector{Any}(nothing, n_pairs)

    _parallel_for_worksteal(n_pairs; n_workers=nw, threaded=(n_pairs > 1)) do idx, w_slot
        j = (idx - 1) ÷ n_d + 1
        d = (idx - 1) % n_d + 1
        Mc = Mc_pool[w_slot]
        cc = cc_pool[w_slot]
        vc = vc_pool[w_slot]
        for (i, a) in enumerate(a_grid)
            EV = zero(T); EdV = zero(T)
            for jp in 1:n_e
                w = Pi[j, jp]
                w == zero(T) && continue
                Mp = R * a + T(prob.income(d, jp))
                Vp, dVp = _dcegm_value_and_slope(sol, t_next, d, jp, Mp)
                EV += w * Vp
                EdV += w * dVp
            end
            rhs = beta * R * EdV
            ci = rhs > zero(T) ? T(prob.utility_prime_inv(rhs, d)) : T(Inf)
            cc[i] = ci
            Mc[i] = a + ci
            vc[i] = prob.utility(ci, d) + beta * EV
            i == 1 && (new_ev[d, j] = EV)     # continuation at the credit limit
        end
        keep = [i for i in 1:n_a if isfinite(Mc[i]) && isfinite(cc[i]) && isfinite(vc[i])]
        if length(keep) < 2
            err_slot[idx] = ConvergenceError(
                "dcegm_solve: option :$(prob.options[d]) in income state $j at period $t left $(length(keep)) usable grid point(s) (need ≥ 2) — widen asset_grid, relax credit_limit, or give the option a positive income floor.";
                iters=t, max_iter=prob.n_periods)
            return nothing
        end
        Me, ce, ve, nk = _upper_envelope(Mc[keep], cc[keep], vc[keep])
        new_M[d, j] = Me; new_c[d, j] = ce; new_v[d, j] = ve; new_k[d, j] = nk
        return nothing
    end

    for idx in 1:n_pairs
        err_slot[idx] !== nothing && throw(err_slot[idx])
    end

    for d in 1:n_d, j in 1:n_e
        sol.M[t, d, j] = new_M[d, j]
        sol.c[t, d, j] = new_c[d, j]
        sol.v[t, d, j] = new_v[d, j]
        sol.ev_constrained[t, d, j] = new_ev[d, j]
        sol.n_kinks[t, d, j] = new_k[d, j]
    end
    return sol
end

"""
    dcegm_threshold(sol, t, d_prev, j; M_lo, M_hi, tol=1e-10) -> T

Cash-on-hand at which the optimal discrete choice switches, found by bisection on
the conditional-value difference over `[M_lo, M_hi]`.

Returns `NaN` when the two options do not cross on the bracket — either one
dominates everywhere, or the bracket is too narrow. Only meaningful with exactly
two feasible options; with taste shocks it locates the cash-on-hand at which the
choice probabilities are equal.

Bracketing is on the **sign** of the value gap, not on its finiteness: just above
a credit limit that implies zero consumption forever the gap is `-Inf`, which is a
perfectly well-signed endpoint and a common one (a retiree with no pension).
Requiring a finite endpoint there would report "no threshold" for models that
plainly have one.

# Arguments
- `sol::DCEGMSolution{T}`: solved discrete-continuous problem.
- `t::Int`: time period index.
- `d_prev::Int`: previous-period discrete option index (must admit exactly two feasible options).
- `j::Int`: idiosyncratic income state index.

# Keyword Arguments
- `M_lo::Real`: lower endpoint of the cash-on-hand bisection bracket (`M_lo < M_hi`).
- `M_hi::Real`: upper endpoint of the cash-on-hand bisection bracket.
- `tol::Real=1e-10`: bracket-width stopping tolerance for bisection.

# Returns
- `T`: switching cash-on-hand threshold, or `NaN` if the conditional values do not cross on `[M_lo, M_hi]`.
"""
function dcegm_threshold(sol::DCEGMSolution{T}, t::Int, d_prev::Int, j::Int;
                         M_lo::Real, M_hi::Real, tol::Real=1e-10) where {T<:AbstractFloat}
    feas = collect(_dcegm_feasible(sol.prob, d_prev))
    length(feas) == 2 || throw(ArgumentError(
        "dcegm_threshold needs exactly two feasible options after :$(sol.prob.options[d_prev]) " *
        "(got $(length(feas)))"))
    d1, d2 = feas[1], feas[2]
    function gap(m)
        v1 = dcegm_policy(sol, t, d1, j, m)[2]
        v2 = dcegm_policy(sol, t, d2, j, m)[2]
        (v1 == v2) && return zero(T)          # both −Inf ⇒ indifferent, not NaN
        return v1 - v2
    end
    a = T(M_lo); b = T(M_hi)
    a < b || throw(ArgumentError("dcegm_threshold needs M_lo < M_hi (got $M_lo, $M_hi)"))
    fa = gap(a); fb = gap(b)
    (isnan(fa) || isnan(fb)) && return T(NaN)
    sa = sign(fa); sb = sign(fb)
    (sa != zero(T) && sb != zero(T) && sa != sb) || return T(NaN)
    for _ in 1:200
        (b - a) < T(tol) && break
        mid = (a + b) / 2
        sm = sign(gap(mid))
        if sm == zero(T)
            return mid
        elseif sm == sa
            a = mid
        else
            b = mid
        end
    end
    return (a + b) / 2
end

# =============================================================================
# Distribution — Young (2010) histogram respecting the discrete choice
# =============================================================================

"""
    DCEGMDistribution{T}

Distribution of households over cash-on-hand, income state, and discrete option,
returned by [`dcegm_simulate`](@ref).

# Fields

| Field | Type | Description |
|---|---|---|
| `grid` | `Vector{T}` | Cash-on-hand histogram grid |
| `dist` | `Array{T,4}` | `dist[t, m, j, d]` — mass at period `t` |
| `shares` | `Matrix{T}` | `shares[t, d]` — share choosing option `d` at `t` |
| `consumption` | `Vector{T}` | Mean consumption by period |
| `assets` | `Vector{T}` | Mean end-of-period assets by period |
| `n_periods` | `Int` | Periods simulated |
"""
struct DCEGMDistribution{T<:AbstractFloat}
    grid::Vector{T}
    dist::Array{T,4}
    shares::Matrix{T}
    consumption::Vector{T}
    assets::Vector{T}
    n_periods::Int
end

"""
    dcegm_simulate(sol, grid; init=nothing, init_option=nothing, n_periods=…) -> DCEGMDistribution

Propagate a Young (2010) histogram through a [`DCEGMSolution`](@ref), with the
transition respecting the **discrete** choice: mass at `(M, j, d_-)` is split
across options by [`dcegm_choice_probabilities`](@ref) — degenerately at the
argmax without taste shocks — and each part is then pushed forward by that
option's savings policy and income.

# Arguments
- `sol::DCEGMSolution` — solved problem
- `grid::AbstractVector` — cash-on-hand histogram grid (sorted ascending)
- `init` — initial mass over `(grid, income state)`; defaults to all mass on the
  income process's stationary distribution at the grid point nearest `grid`'s median
- `init_option::Symbol` — option households are treated as having chosen before the
  first period; defaults to the first non-absorbing option
- `n_periods::Int` — periods to simulate; defaults to `sol.n_periods`, and must be
  supplied for an infinite-horizon (stationary) solution

Off-grid landing points are split between the two bracketing nodes in proportion to
distance (the Young lottery), so mass is conserved exactly.

# Returns
[`DCEGMDistribution{T}`](@ref).
"""
function dcegm_simulate(sol::DCEGMSolution{T}, grid::AbstractVector{<:Real};
                        init::Union{Nothing,AbstractMatrix{<:Real}}=nothing,
                        init_option::Union{Nothing,Symbol}=nothing,
                        n_periods::Int=sol.n_periods) where {T<:AbstractFloat}
    prob = sol.prob
    g = collect(T, grid)
    issorted(g) || throw(ArgumentError("`grid` must be sorted ascending"))
    length(g) >= 2 || throw(ArgumentError("`grid` needs at least 2 points"))
    n_periods >= 1 || throw(ArgumentError("`n_periods` must be at least 1"))
    n_m = length(g)
    n_d = length(prob.options)
    n_e = length(prob.income_process.states)
    stationary = sol.n_periods == 1 && prob.n_periods == 0
    stationary || n_periods <= sol.n_periods || throw(ArgumentError(
        "`n_periods` = $n_periods exceeds the solved horizon $(sol.n_periods)"))

    d0 = if init_option === nothing
        k = findfirst(!, prob.absorbing)
        k === nothing ? 1 : k
    else
        k = findfirst(==(init_option), prob.options)
        k === nothing && throw(ArgumentError(
            "init_option :$init_option is not one of $(prob.options)"))
        k
    end

    dist = zeros(T, n_periods, n_m, n_e, n_d)
    if init === nothing
        i0 = cld(n_m, 2)
        for j in 1:n_e
            dist[1, i0, j, d0] = T(prob.income_process.stationary_dist[j])
        end
    else
        size(init) == (n_m, n_e) || throw(ArgumentError(
            "`init` must be $(n_m)×$(n_e), got $(size(init))"))
        for i in 1:n_m, j in 1:n_e
            dist[1, i, j, d0] = T(init[i, j])
        end
    end
    s1 = sum(@view dist[1, :, :, :])
    s1 > zero(T) && (dist[1, :, :, :] ./= s1)

    Pi = prob.income_process.transition
    shares = zeros(T, n_periods, n_d)
    cons = zeros(T, n_periods)
    assets = zeros(T, n_periods)

    for t in 1:n_periods
        t_pol = stationary ? 1 : t
        for i in 1:n_m, j in 1:n_e, dp in 1:n_d
            mass = dist[t, i, j, dp]
            mass <= zero(T) && continue
            m = g[i]
            p = dcegm_choice_probabilities(sol, t_pol, dp, j, m)
            for d in 1:n_d
                w = mass * p[d]
                w <= zero(T) && continue
                shares[t, d] += w
                cval, _ = dcegm_policy(sol, t_pol, d, j, m)
                a = max(m - cval, prob.credit_limit)
                cons[t] += w * cval
                assets[t] += w * a
                t == n_periods && continue
                for jp in 1:n_e
                    wj = w * Pi[j, jp]
                    wj <= zero(T) && continue
                    mp = prob.R * a + T(prob.income(d, jp))
                    _young_push!(view(dist, t + 1, :, jp, d), g, mp, wj)
                end
            end
        end
    end

    return DCEGMDistribution{T}(g, dist, shares, cons, assets, n_periods)
end

"Split `mass` landing at `x` between the two bracketing nodes of `g` (Young lottery)."
function _young_push!(col::AbstractVector{T}, g::Vector{T}, x::T, mass::T) where {T<:AbstractFloat}
    n = length(g)
    if x <= g[1]
        col[1] += mass
        return col
    elseif x >= g[n]
        col[n] += mass
        return col
    end
    k = clamp(searchsortedfirst(g, x) - 1, 1, n - 1)
    dx = g[k+1] - g[k]
    w = dx > zero(T) ? (x - g[k]) / dx : zero(T)
    col[k] += mass * (one(T) - w)
    col[k+1] += mass * w
    return col
end

"""Young transition on flattened `(m, j, d)` for an infinite-horizon DCEGM policy."""
function _dcegm_transition(sol::DCEGMSolution{T}, grid::AbstractVector{<:Real}) where {T<:AbstractFloat}
    prob = sol.prob
    g = collect(T, grid)
    n_m = length(g)
    n_d = length(prob.options)
    n_e = length(prob.income_process.states)
    N = n_m * n_e * n_d
    Pi = prob.income_process.transition
    idx(i, j, d) = i + (j - 1) * n_m + (d - 1) * n_m * n_e
    rows = Int[]; cols = Int[]; vals = T[]
    buf = zeros(T, n_m)
    for d0 in 1:n_d, j0 in 1:n_e, i0 in 1:n_m
        col = idx(i0, j0, d0)
        m = g[i0]
        p = dcegm_choice_probabilities(sol, 1, d0, j0, m)
        for d in 1:n_d
            w = p[d]
            w <= T(1e-16) && continue
            cval, _ = dcegm_policy(sol, 1, d, j0, m)
            a = max(m - cval, prob.credit_limit)
            for jp in 1:n_e
                wj = w * Pi[j0, jp]
                wj <= T(1e-16) && continue
                mp = prob.R * a + T(prob.income(d, jp))
                fill!(buf, zero(T))
                _young_push!(buf, g, mp, wj)
                @inbounds for i in 1:n_m
                    buf[i] <= T(1e-16) && continue
                    push!(rows, idx(i, jp, d))
                    push!(cols, col)
                    push!(vals, buf[i])
                end
            end
        end
    end
    return sparse(rows, cols, vals, N, N)
end

function _dcegm_stationary_assets(sol::DCEGMSolution{T}, grid::AbstractVector{<:Real};
                                  tol_dist::Real=1e-9, max_iter::Int=10_000) where {T<:AbstractFloat}
    g = collect(T, grid)
    Λ = _dcegm_transition(sol, g)
    distv, ok = _stationary_dist_young(Λ; max_iter=max_iter, tol=T(tol_dist))
    ok || @warn "dcegm_steady_state: distribution iteration did not reach " *
                "‖Δ‖∞ < $tol_dist; increase the iteration cap."
    n_m = length(g)
    n_d = length(sol.prob.options)
    n_e = length(sol.prob.income_process.states)
    A = zero(T)
    @inbounds for od in 1:n_d, j in 1:n_e, i in 1:n_m
        mass = distv[i + (j - 1) * n_m + (od - 1) * n_m * n_e]
        mass <= zero(T) && continue
        cval, _ = dcegm_policy(sol, 1, od, j, g[i])
        a = max(g[i] - cval, sol.prob.credit_limit)
        A += mass * a
    end
    return A, ok
end

# =============================================================================
# Canonical example — Iskhakov et al. (2017) retirement model
# =============================================================================

"""
    dcegm_retirement_model(; n_periods=20, beta=0.98, R=1.0, wage=20.0,
                             disutility=1.0, sigma=0.0, n_shocks=1,
                             taste_shock_scale=0.0, a_max=50.0, n_a=200,
                             pension=0.0, credit_limit=0.0) -> DCEGMProblem

The canonical retirement model of Iskhakov, Jørgensen, Rust & Schjerning (2017).

A household chooses each period whether to **work** or **retire** — retirement is
absorbing — and how much to consume. Flow utility is `log(c)` less a disutility of
work `δ`, savings earn a gross return `R`, and working delivers `wage · η` next
period, where `η` is a discretized log-normal shock with log standard deviation
`sigma` (`sigma = 0` or `n_shocks = 1` gives the deterministic model). Retirement
pays `pension`.

The discrete choice makes the value function non-concave: near the retirement
threshold the consumption function has the characteristic **secondary kink** that
plain EGM cannot resolve and that the upper envelope removes.

Options are ordered `[:retire, :work]`, so `d = 1` is retirement (absorbing) and
`d = 2` is work.

| Keyword | Type | Default | Description |
|---|---|---|---|
| `n_periods` | `Int` | `20` | Life-cycle length |
| `beta` | `Real` | `0.98` | Discount factor |
| `R` | `Real` | `1.0` | Gross return on savings |
| `wage` | `Real` | `20.0` | Labor income when working |
| `disutility` | `Real` | `1.0` | Flow disutility of work `δ` |
| `sigma` | `Real` | `0.0` | Log standard deviation of the wage shock |
| `n_shocks` | `Int` | `1` | Quadrature nodes for the wage shock |
| `taste_shock_scale` | `Real` | `0.0` | Extreme-value taste-shock scale `λ` |
| `a_max` | `Real` | `50.0` | Top of the post-decision asset grid |
| `n_a` | `Int` | `200` | Asset grid points |
| `pension` | `Real` | `0.0` | Income while retired |
| `credit_limit` | `Real` | `0.0` | Lower bound on end-of-period assets |
| `curvature` | `Real` | `2.0` | Asset-grid curvature; `1` is uniform, higher packs points near the credit limit |

!!! note "Why the grid is curved by default"
    With `pension = 0` a retiree who saves exactly the credit limit consumes zero
    forever, so the value there is `-Inf` and the endogenous grid cannot reach
    below `ā + c(ā)`. On a uniform grid that unresolved wedge is a full asset step
    wide; `curvature = 2` shrinks it by a factor of `n_a`.

# References
- Iskhakov, F., Jørgensen, T. H., Rust, J., & Schjerning, B. (2017).
  *Quantitative Economics*, 8(2), 317–365.
"""
function dcegm_retirement_model(; n_periods::Int=20, beta::Real=0.98, R::Real=1.0,
                                  wage::Real=20.0, disutility::Real=1.0,
                                  sigma::Real=0.0, n_shocks::Int=1,
                                  taste_shock_scale::Real=0.0,
                                  a_max::Real=50.0, n_a::Int=200,
                                  pension::Real=0.0, credit_limit::Real=0.0,
                                  curvature::Real=2.0)
    n_shocks >= 1 || throw(ArgumentError("`n_shocks` must be at least 1"))
    curvature >= 1 || throw(ArgumentError("`curvature` must be at least 1"))
    states, probs = _log_normal_quadrature(Float64(sigma), n_shocks)
    Pi = repeat(reshape(probs, 1, :), n_shocks, 1)      # iid ⇒ identical rows
    income_process = IncomeProcess{Float64}(Pi, states, copy(probs), :income)

    delta = Float64(disutility)
    w = Float64(wage)
    pen = Float64(pension)

    # d = 1 → retire (absorbing), d = 2 → work
    flow = CRRAUtility{Float64}(1.0)
    u = DCEGMUtility(flow, [0.0, delta])
    up = CRRAMarginalUtility{Float64}(1.0)
    upinv = CRRAInverseMarginalUtility{Float64}(1.0)
    y = DCEGMIncome{Float64}(w, pen, copy(states), 2)

    # Curved grid, dense near the credit limit. A uniform grid leaves the first
    # asset step unresolved, and just above the credit limit a retiree with no
    # pension consumes zero forever, so that whole step evaluates to −∞.
    lo = Float64(credit_limit); span = Float64(a_max) - lo
    a_grid = [lo + span * (k / (n_a - 1))^Float64(curvature) for k in 0:(n_a-1)]

    return DCEGMProblem(; beta=beta, R=R, utility=u, utility_prime=up,
                          utility_prime_inv=upinv, income=y,
                          options=[:retire, :work], absorbing=[true, false],
                          asset_grid=a_grid, income_process=income_process,
                          n_periods=n_periods, taste_shock_scale=taste_shock_scale,
                          credit_limit=credit_limit)
end

"""
    _log_normal_quadrature(sigma, n) -> (nodes, weights)

Gauss-Hermite quadrature for a unit-mean log-normal shock, `E[η] = 1`. Returns a
single unit node when `n == 1` or `sigma == 0`, so the deterministic model is the
`n = 1` special case rather than a separate code path.
"""
function _log_normal_quadrature(sigma::Float64, n::Int)
    (n == 1 || sigma <= 0) && return ([1.0], [1.0])
    x, w = _gauss_hermite_nodes_weights(n)
    nodes = exp.(sqrt(2.0) * sigma .* x .- 0.5 * sigma^2)
    weights = w ./ sum(w)
    return (nodes, weights)
end

# =============================================================================
# General equilibrium — Cobb-Douglas firm and market-clearing r
# =============================================================================

"""
    DCEGMFirm{T}

Optional Cobb-Douglas firm used to close a DCEGM capital market:

```math
Y = Z K^{\\alpha} L^{1-\\alpha}, \\qquad
r = \\alpha Z (K/L)^{\\alpha-1} - \\delta, \\qquad
w = (1-\\alpha) Z (K/L)^{\\alpha}.
```

Inverting the rental FOC gives capital demand at a trial rate,

```math
K^d(r) = \\left(\\frac{\\alpha Z}{r+\\delta}\\right)^{1/(1-\\alpha)} L.
```

`L` is an exogenous firm input (Aiyagari inelastic labor). Pass
`labor=:measured` to [`dcegm_steady_state`](@ref) to replace it with
participation-weighted unconditional efficiency units (work-option
share times the unweighted mean of income-state levels — not
income-state-conditional selection).

# Fields
- `alpha::T`: Cobb-Douglas capital share in `(0, 1)`.
- `delta::T`: capital depreciation rate (`delta >= 0`).
- `Z::T`: positive total factor productivity level.
- `L::T`: positive exogenous labor input.

# Constructors / Accessors

    DCEGMFirm(; alpha=0.36, delta=0.08, Z=1.0, L=1.0)

# Keyword Arguments
- `alpha::Real=0.36`: capital share in `(0, 1)`.
- `delta::Real=0.08`: non-negative depreciation rate.
- `Z::Real=1.0`: positive TFP level.
- `L::Real=1.0`: positive aggregate labor input.
"""
struct DCEGMFirm{T<:AbstractFloat}
    alpha::T
    delta::T
    Z::T
    L::T
end

function DCEGMFirm(; alpha::Real=0.36, delta::Real=0.08, Z::Real=1.0, L::Real=1.0)
    T = Float64
    a = T(alpha); d = T(delta); z = T(Z); ell = T(L)
    0 < a < 1 || throw(ArgumentError("DCEGMFirm: `alpha` must lie in (0, 1), got $alpha"))
    d >= 0 || throw(ArgumentError("DCEGMFirm: `delta` must be non-negative, got $delta"))
    z > 0 || throw(ArgumentError("DCEGMFirm: `Z` must be positive, got $Z"))
    ell > 0 || throw(ArgumentError("DCEGMFirm: `L` must be positive, got $L"))
    return DCEGMFirm{T}(a, d, z, ell)
end

DCEGMFirm{T}(f::DCEGMFirm) where {T<:AbstractFloat} =
    DCEGMFirm{T}(T(f.alpha), T(f.delta), T(f.Z), T(f.L))

"""
    dcegm_capital_demand(firm::DCEGMFirm{T}, r::Real, L::Real=firm.L) -> T

Evaluate Cobb-Douglas aggregate capital demand ``K^d(r) = (\\alpha Z / (r + \\delta))^{1/(1-\\alpha)} L``
at net return `r`.

# Arguments
- `firm::DCEGMFirm{T}`: Cobb-Douglas firm specification.
- `r::Real`: trial net return on capital.
- `L::Real=firm.L`: aggregate labor input.

# Returns
- `T`: capital demand ``K^d(r)``, returning `Inf` when ``r + \\delta \\le 0`` so bisection raises the trial rate.

# See Also
[`DCEGMFirm`](@ref), [`dcegm_firm_wage`](@ref), [`dcegm_steady_state`](@ref)
"""
function dcegm_capital_demand(firm::DCEGMFirm{T}, r::Real, L::Real=firm.L) where {T<:AbstractFloat}
    r_eff = T(r) + firm.delta
    r_eff <= zero(T) && return T(Inf)
    ell = T(L)
    ell <= zero(T) && return zero(T)
    kl = (firm.alpha * firm.Z / r_eff)^(one(T) / (one(T) - firm.alpha))
    return kl * ell
end

"""
    dcegm_firm_wage(firm::DCEGMFirm{T}, r::Real) -> T

Compute the competitive wage ``w = (1 - \\alpha) Z (K^d / L)^\\alpha`` implied by the
Cobb-Douglas first-order condition at net return `r`.

# Arguments
- `firm::DCEGMFirm{T}`: Cobb-Douglas firm specification.
- `r::Real`: trial net return on capital.

# Returns
- `T`: competitive wage, or `zero(T)` when ``r + \\delta \\le 0``.

# See Also
[`DCEGMFirm`](@ref), [`dcegm_capital_demand`](@ref), [`dcegm_steady_state`](@ref)
"""
function dcegm_firm_wage(firm::DCEGMFirm{T}, r::Real) where {T<:AbstractFloat}
    r_eff = T(r) + firm.delta
    r_eff <= zero(T) && return zero(T)
    kl = (firm.alpha * firm.Z / r_eff)^(one(T) / (one(T) - firm.alpha))
    return (one(T) - firm.alpha) * firm.Z * kl^firm.alpha
end

"""
    DCEGMEquilibrium{T}

Stationary general equilibrium of a DCEGM economy: household asset supply
equals firm capital demand.

# Fields

| Field | Type | Description |
|---|---|---|
| `r`, `w` | `T` | Clearing net return and the firm's competitive wage |
| `K` | `T` | Household asset supply `A` (the capital the report prints) |
| `L` | `T` | Labor used in `K^d` (firm `L`, or participation-weighted unconditional efficiency units under `labor=:measured`) |
| `Y` | `T` | Output `Z K^α L^{1-α}` at household `K` |
| `K_demand` | `T` | Firm demand `K^d(r)` |
| `excess_demand` | `T` | Final `A − K^d` |
| `solution` | `DCEGMSolution{T}` | Household policy at the clearing `R = 1+r` |
| `distribution` | `DCEGMDistribution{T}` | Histogram used to form `A` |
| `firm` | `DCEGMFirm{T}` | Firm that priced capital |
| `converged` | `Bool` | Whether `|A − K^d|` met `tol` |
| `iterations` | `Int` | Bisection iterations used |
"""
struct DCEGMEquilibrium{T<:AbstractFloat}
    r::T
    w::T
    K::T
    L::T
    Y::T
    K_demand::T
    excess_demand::T
    solution::DCEGMSolution{T}
    distribution::DCEGMDistribution{T}
    firm::DCEGMFirm{T}
    converged::Bool
    iterations::Int
end

"""
    dcegm_steady_state(source, firm=DCEGMFirm(); kwargs...) -> DCEGMEquilibrium

Clear the capital market of a DCEGM economy by bisection on the net return
`r`. At each trial rate the household is solved at `R = 1+r`, a Young
histogram supplies aggregate assets `A`, and the optional Cobb-Douglas
[`DCEGMFirm`](@ref) supplies `K^d(r)`. Excess supply `A − K^d` is increasing
in `r` (households save more, firms demand less), so the root is unique on
a sign-changing bracket.

`source` is a [`DCEGMProblem`](@ref), an [`Economy`](@ref) carrying a
[`DCEGMAgentBlock`](@ref), or a factory `(R, w) -> DCEGMProblem`. A finite-horizon
problem is read as a stationary overlapping-generations cross-section
(equal cohort weights); an infinite-horizon problem is simulated for
`n_sim` periods and the last period is treated as the ergodic snapshot.

# Arguments
| Keyword | Type | Default | Description |
|---|---|---|---|
| `r_bounds` | `Tuple` | `(0.001, 0.20)` | Net-return bracket; the lower end must exceed `−δ` |
| `labor` | `Symbol` | `:exogenous` | `:exogenous` uses `firm.L`; `:measured` uses participation-weighted unconditional efficiency units (work share × unweighted mean of income states). This is **not** ``\\int e\\,\\mathbf{1}[\\mathrm{work}]\\,d\\mu`` |
| `reprice_wage` | `Bool` | `false` | If `true` and `source` is a problem, work-option income becomes `w · η_j` at the firm wage. A factory always receives `(R, w)` and decides for itself |
| `work_option` | `Symbol` | `:work` | Discrete option treated as work (labor and, if requested, wage feedback) |
| `grid` | `AbstractVector` | asset grid | Cash-on-hand histogram grid |
| `init` | `Symbol` or matrix | `:newborn` | `:newborn` puts age-1 mass at cash-on-hand = work income (zero assets); `:default` is [`dcegm_simulate`](@ref)'s median start; a matrix is passed through |
| `n_sim` | `Int` | `40` | Periods simulated for an infinite-horizon problem |
| `tol` | `Real` | ``10^{-4}`` | Absolute tolerance on `|A − K^d|` |
| `max_iter` | `Int` | `40` | Bisection cap |
| `hh_max_iter`, `hh_tol` | | `200`, ``10^{-8}`` | Forwarded to [`dcegm_solve`](@ref) (infinite horizon) |
| `verbose` | `Bool` | `false` | Emit per-iteration `@info` diagnostics (`@debug` when `false`) |

Non-convergence is reported in `converged` / `excess_demand`, never silently
accepted. `R` remains a primitive on [`DCEGMProblem`](@ref); this helper is
what makes it an equilibrium object.

# Returns
[`DCEGMEquilibrium{T}`](@ref). [`report`](@ref) prints `r` and `K`.

# References
- Aiyagari, S. R. (1994). Uninsured idiosyncratic risk and aggregate saving.
  *Quarterly Journal of Economics*, 109(3), 659–684.
"""
function dcegm_steady_state(source::Union{DCEGMProblem,Function,_CompiledSpec},
                            firm::DCEGMFirm=DCEGMFirm();
                            r_bounds::Tuple{<:Real,<:Real}=(0.001, 0.20),
                            labor::Symbol=:exogenous,
                            reprice_wage::Bool=false,
                            work_option::Symbol=:work,
                            grid::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            init::Union{Symbol,AbstractMatrix{<:Real}}=:newborn,
                            n_sim::Int=40,
                            tol::Real=1e-4,
                            max_iter::Int=40,
                            hh_max_iter::Int=200,
                            hh_tol::Real=1e-8,
                            verbose::Bool=false)
    labor in (:exogenous, :measured) || throw(ArgumentError(
        "dcegm_steady_state: `labor` must be :exogenous or :measured, got :$labor"))
    (init isa AbstractMatrix || init in (:newborn, :default)) || throw(ArgumentError(
        "dcegm_steady_state: `init` must be :newborn, :default, or an (n_m × n_e) matrix"))
    r_lo, r_hi = float(r_bounds[1]), float(r_bounds[2])
    r_lo < r_hi || throw(ArgumentError(
        "dcegm_steady_state: `r_bounds` must be increasing, got $r_bounds"))
    n_sim >= 1 || throw(ArgumentError("dcegm_steady_state: `n_sim` must be at least 1"))

    probe = _dcegm_source_problem(source, one(r_lo) + r_lo, one(r_lo); reprice_wage, work_option)
    FT = typeof(probe.beta)
    firmT = DCEGMFirm{FT}(firm)
    (FT(r_lo) + firmT.delta) > zero(FT) || throw(ArgumentError(
        "dcegm_steady_state: `r_bounds[1]` must exceed −delta = $(-firmT.delta) " *
        "for a finite capital-labor ratio"))

    work_d = findfirst(==(work_option), probe.options)
    if work_d === nothing && (reprice_wage || labor === :measured)
        throw(ArgumentError(
            "dcegm_steady_state: work_option :$work_option is not one of $(probe.options)"))
    end

    function evaluate(rv)
        w = dcegm_firm_wage(firmT, rv)
        R = one(FT) + rv
        prob = _dcegm_source_problem(source, R, w; reprice_wage, work_option)
        sol = dcegm_solve(prob; max_iter=hh_max_iter, tol=hh_tol, verbose=false)
        g = grid === nothing ? copy(prob.asset_grid) : collect(FT, grid)
        init_mat, init_opt = _dcegm_ge_init(prob, g, init, work_d)
        if prob.n_periods == 0
            A, _ = _dcegm_stationary_assets(sol, g)
            dist = dcegm_simulate(sol, g; init=init_mat, init_option=init_opt, n_periods=2)
        else
            nper = sol.n_periods
            dist = dcegm_simulate(sol, g; init=init_mat, init_option=init_opt, n_periods=nper)
            A = _dcegm_mean_assets(dist, false)
        end
        ell = labor === :measured ?
            _dcegm_measured_labor(dist, work_d, prob.income_process.states, prob.n_periods == 0) :
            firmT.L
        Kd = dcegm_capital_demand(firmT, rv, ell)
        return (r=rv, w=w, A=A, L=ell, Kd=Kd, excess=A - Kd, sol=sol, dist=dist)
    end

    res_lo = evaluate(FT(r_lo))
    res_hi = evaluate(FT(r_hi))
    f_lo, f_hi = res_lo.excess, res_hi.excess
    best = abs(f_lo) <= abs(f_hi) ? res_lo : res_hi
    iters = 0
    converged = false

    if f_lo * f_hi <= zero(FT)
        a, b = FT(r_lo), FT(r_hi)
        fa = f_lo
        for it in 1:max_iter
            iters = it
            mid = (a + b) / 2
            res = evaluate(mid)
            fm = res.excess
            if abs(fm) < abs(best.excess)
                best = res
            end
            if verbose
                @info "DCEGM GE $it: r = $mid, A = $(res.A), K^d = $(res.Kd), excess = $fm"
            elseif get_log_level() <= Logging.Debug
                with_log_level(() -> @debug("DCEGM GE $it: r = $mid, A = $(res.A), K^d = $(res.Kd), excess = $fm"), Logging.Debug)
            else
                @debug "DCEGM GE $it: r = $mid, A = $(res.A), K^d = $(res.Kd), excess = $fm"
            end
            if abs(fm) < FT(tol)
                converged = true
                best = res
                break
            end
            if fa * fm <= zero(FT)
                b = mid
            else
                a = mid; fa = fm
            end
        end
    else
        @warn "dcegm_steady_state: excess capital supply does not change sign on the " *
              "requested bracket; returning the closest endpoint" r_bounds=r_bounds excess_lo=f_lo excess_hi=f_hi
    end

    K = best.A
    Y = firmT.Z * K^firmT.alpha * best.L^(one(FT) - firmT.alpha)
    return DCEGMEquilibrium{FT}(best.r, best.w, K, best.L, Y, best.Kd, best.excess,
                               best.sol, best.dist, firmT, converged, iters)
end

"Problem at trial prices: factory `(R, w)` or a repriced `DCEGMProblem`."
function _dcegm_source_problem(source::Function, R, w; reprice_wage, work_option)
    prob = source(R, w)
    prob isa DCEGMProblem || throw(ArgumentError(
        "dcegm_steady_state: factory must return a DCEGMProblem, got $(typeof(prob))"))
    return prob
end

function _dcegm_source_problem(prob::DCEGMProblem{T}, R, w;
                               reprice_wage, work_option) where {T<:AbstractFloat}
    y = prob.income
    if reprice_wage
        work_d = findfirst(==(work_option), prob.options)
        work_d === nothing && throw(ArgumentError(
            "dcegm_steady_state: work_option :$work_option is not one of $(prob.options)"))
        states = prob.income_process.states
        y = (d, j) -> d == work_d ? T(w) * states[j] : prob.income(d, j)
    end
    return _dcegm_with_R(prob, T(R), y)
end

"Copy a [`DCEGMProblem`](@ref) at a new gross return, optionally replacing `income`."
function _dcegm_with_R(prob::DCEGMProblem{T,FU,FUP,FUPI,FY,I}, R::T, income;
                       information::AbstractInformationStructure=prob.information) where {T,FU,FUP,FUPI,FY,I}
    return DCEGMProblem{T,FU,FUP,FUPI,typeof(income),typeof(information)}(
        prob.beta, R, prob.utility, prob.utility_prime, prob.utility_prime_inv, income,
        prob.options, prob.absorbing, prob.asset_grid, prob.income_process,
        prob.n_periods, prob.taste_shock_scale, prob.credit_limit, information)
end

function _dcegm_ge_init(prob::DCEGMProblem{T}, grid::Vector{T}, init, work_d) where {T<:AbstractFloat}
    if init isa AbstractMatrix
        return (init, work_d === nothing ? nothing : prob.options[work_d])
    elseif init === :default
        return (nothing, work_d === nothing ? nothing : prob.options[work_d])
    end
    # :newborn — zero assets, cash-on-hand = this period's work income.
    d0 = work_d === nothing ? (findfirst(!, prob.absorbing) === nothing ? 1 :
                               findfirst(!, prob.absorbing)) : work_d
    n_m = length(grid)
    n_e = length(prob.income_process.states)
    mat = zeros(T, n_m, n_e)
    for j in 1:n_e
        M0 = clamp(T(prob.income(d0, j)), grid[1], grid[end])
        pe = T(prob.income_process.stationary_dist[j])
        if M0 <= grid[1]
            mat[1, j] = pe
        elseif M0 >= grid[end]
            mat[n_m, j] = pe
        else
            k = clamp(searchsortedfirst(grid, M0) - 1, 1, n_m - 1)
            dx = grid[k + 1] - grid[k]
            wt = dx > zero(T) ? (M0 - grid[k]) / dx : zero(T)
            mat[k, j] += pe * (one(T) - wt)
            mat[k + 1, j] += pe * wt
        end
    end
    return (mat, prob.options[d0])
end

_dcegm_mean_assets(dist::DCEGMDistribution{T}, last_only::Bool) where {T<:AbstractFloat} =
    last_only ? dist.assets[end] : sum(dist.assets) / T(length(dist.assets))

"""
    _dcegm_measured_labor(dist, work_d, states, last_only) → T

Participation-weighted unconditional efficiency units.

Returns the work-option share (last period if `last_only`, otherwise the
equal-weighted mean across periods) times the **unconditional unweighted**
mean of `states`. `shares` is the period-`t` choice, not the lagged option
stored in `dist`.

This is **not** a selection-adjusted labor aggregate: participation is not
computed conditional on the income state, so the result is not
``\\int e\\,\\mathbf{1}[\\mathrm{work}]\\,d\\mu``. `DCEGMEquilibrium.L`
under `labor=:measured` stores this quantity.
"""
function _dcegm_measured_labor(dist::DCEGMDistribution{T}, work_d,
                               states::AbstractVector, last_only::Bool) where {T<:AbstractFloat}
    work_d === nothing && return zero(T)
    n_d = size(dist.shares, 2)
    (1 <= work_d <= n_d) || return zero(T)
    # `shares` is the period-t choice, not the lagged option stored in `dist`.
    share = last_only ? dist.shares[end, work_d] :
            sum(@view dist.shares[:, work_d]) / T(size(dist.shares, 1))
    n_e = length(states)
    n_e == 0 && return share
    mean_e = sum(T, states) / T(n_e)
    return share * mean_e
end

# =============================================================================
# MIT / temporary-equilibrium path (G-11 / #645)
# =============================================================================

"""
    DCEGMTransition{T}

Myopic MIT path of a DCEGM economy after a deterministic TFP sequence.
Discrete-choice kinks make a sequence-space Jacobian ill-defined (the upper
envelope jumps), so aggregate dynamics are `method = :mit`, not fake-news SSJ.

`K` is predetermined: `r_t` is the firm FOC at `(K_t, Z_t)`, households re-solve
at `R_t = 1 + r_t`, and `K_{t+1} = A_t`.

# Fields
- `Z::Vector{T}`: exogenous aggregate TFP sequence.
- `K::Vector{T}`: predetermined aggregate capital path (`K[1] = eq.K`, `K[t+1] = A[t]`).
- `r::Vector{T}`: net return path along the transition.
- `w::Vector{T}`: competitive wage path along the transition.
- `A::Vector{T}`: aggregate household asset supply path.
- `Y::Vector{T}`: aggregate output path.
- `equilibrium::DCEGMEquilibrium{T}`: initial stationary general equilibrium.
- `method::Symbol`: solution tag (`:mit`).
- `converged::Bool`: `true` if all period household solves converged.

# See Also
[`dcegm_mit`](@ref), [`DCEGMEquilibrium`](@ref)
"""
struct DCEGMTransition{T<:AbstractFloat}
    Z::Vector{T}
    K::Vector{T}
    r::Vector{T}
    w::Vector{T}
    A::Vector{T}
    Y::Vector{T}
    equilibrium::DCEGMEquilibrium{T}
    method::Symbol
    converged::Bool
end

"""
    dcegm_mit(eq::DCEGMEquilibrium{T}, Z_path::AbstractVector;
              source=eq.solution.prob, labor=:exogenous, reprice_wage=false,
              work_option=:work, grid=nothing, init=:newborn, n_sim=40,
              hh_max_iter=200, hh_tol=1e-8) -> DCEGMTransition{T}

Compute a deterministic TFP transition path around a [`DCEGMEquilibrium`](@ref).

This is `method=:mit`: each date households take current `r_t` as given (myopic /
temporary equilibrium). SSJ / fake-news is not offered because the discrete-choice
upper envelope is non-differentiable at switching thresholds.

# Arguments
- `eq::DCEGMEquilibrium{T}`: initial stationary general equilibrium (`K_1` is pinned at `eq.K`).
- `Z_path::AbstractVector`: positive aggregate TFP path of length `>= 2`.

# Keyword Arguments
- `source::Union{DCEGMProblem,Function,_CompiledSpec}=eq.solution.prob`: household problem source or `(R, w) -> DCEGMProblem` factory.
- `labor::Symbol=:exogenous`: `:exogenous` holds firm labor at `eq.firm.L`; `:measured` updates labor from participation-weighted efficiency units.
- `reprice_wage::Bool=false`: when `true`, updates the household wage income using the period competitive wage `w_t`.
- `work_option::Symbol=:work`: discrete option symbol counted as working when `labor === :measured` or `reprice_wage=true`.
- `grid::Union{Nothing,AbstractVector{<:Real}}=nothing`: optional cash-on-hand histogram grid.
- `init::Union{Symbol,AbstractMatrix{<:Real}}=:newborn`: initial distribution specification for per-period household simulation.
- `n_sim::Int=40`: simulation periods for infinite-horizon household snapshots.
- `hh_max_iter::Int=200`: maximum household DC-EGM iterations per period.
- `hh_tol::Real=1e-8`: household DC-EGM convergence tolerance.

# Returns
- `DCEGMTransition{T}`: aggregate transition paths and convergence status.
"""
function dcegm_mit(eq::DCEGMEquilibrium{T}, Z_path::AbstractVector;
                   source::Union{DCEGMProblem,Function,_CompiledSpec}=eq.solution.prob,
                   labor::Symbol=:exogenous,
                   reprice_wage::Bool=false,
                   work_option::Symbol=:work,
                   grid::Union{Nothing,AbstractVector{<:Real}}=nothing,
                   init::Union{Symbol,AbstractMatrix{<:Real}}=:newborn,
                   n_sim::Int=40,
                   hh_max_iter::Int=200,
                   hh_tol::Real=1e-8) where {T<:AbstractFloat}
    labor in (:exogenous, :measured) || throw(ArgumentError(
        "dcegm_mit: `labor` must be :exogenous or :measured, got :$labor"))
    Z = collect(T, Z_path)
    length(Z) >= 2 || throw(ArgumentError("dcegm_mit: Z_path needs at least 2 points"))
    all(>(zero(T)), Z) || throw(ArgumentError("dcegm_mit: every TFP value must be positive"))
    eq.K > zero(T) || throw(ArgumentError("dcegm_mit: equilibrium capital must be positive"))

    firm = eq.firm
    L0 = labor === :measured ? eq.L : firm.L
    L0 = max(L0, T(1e-12))
    probe = _dcegm_source_problem(source, one(T) + eq.r, eq.w; reprice_wage, work_option)
    work_d = findfirst(==(work_option), probe.options)

    Np1 = length(Z)
    K = zeros(T, Np1)
    r = zeros(T, Np1)
    w = zeros(T, Np1)
    A = zeros(T, Np1)
    Y = zeros(T, Np1)
    K[1] = eq.K

    for t in 1:Np1
        Kt = max(K[t], T(1e-10))
        Zt = Z[t]
        r[t] = firm.alpha * Zt * (Kt / L0)^(firm.alpha - one(T)) - firm.delta
        w[t] = (one(T) - firm.alpha) * Zt * (Kt / L0)^firm.alpha
        snap = _dcegm_household_snapshot(source, one(T) + r[t], w[t];
                                         reprice_wage, work_option, grid, init,
                                         n_sim, hh_max_iter, hh_tol, work_d)
        A[t] = snap.A
        if labor === :measured
            L0 = max(_dcegm_measured_labor(snap.dist, work_d,
                                           snap.prob.income_process.states,
                                           snap.prob.n_periods == 0), T(1e-12))
        end
        Y[t] = Zt * Kt^firm.alpha * L0^(one(T) - firm.alpha)
        if t < Np1
            K[t + 1] = max(A[t], T(1e-10))
        end
    end
    ok = all(isfinite, K) && all(isfinite, r) && all(isfinite, A)
    return DCEGMTransition{T}(Z, K, r, w, A, Y, eq, :mit, ok)
end

function _dcegm_household_snapshot(source, R, w; reprice_wage, work_option, grid, init,
                                   n_sim, hh_max_iter, hh_tol, work_d)
    prob = _dcegm_source_problem(source, R, w; reprice_wage, work_option)
    sol = dcegm_solve(prob; max_iter=hh_max_iter, tol=hh_tol, verbose=false)
    FT = typeof(prob.beta)
    g = grid === nothing ? copy(prob.asset_grid) : collect(FT, grid)
    init_mat, init_opt = _dcegm_ge_init(prob, g, init, work_d)
    nper = prob.n_periods > 0 ? sol.n_periods : n_sim
    dist = dcegm_simulate(sol, g; init=init_mat, init_option=init_opt, n_periods=nper)
    A = _dcegm_mean_assets(dist, prob.n_periods == 0)
    return (sol=sol, dist=dist, A=A, prob=prob)
end

function Base.show(io::IO, tr::DCEGMTransition{T}) where {T}
    print(io, "DCEGMTransition{$T}: ", length(tr.Z), " periods, method=:", tr.method,
          ", K: ", round(tr.K[1]; digits=4), " → ", round(tr.K[end]; digits=4),
          ", converged=", tr.converged)
end

# =============================================================================
# Display
# =============================================================================


function Base.show(io::IO, p::DCEGMProblem{T}) where {T}
    horizon = p.n_periods > 0 ? "T=$(p.n_periods)" : "infinite horizon"
    print(io, "DCEGMProblem{$T}: options=", p.options, ", ", horizon,
          ", λ=", p.taste_shock_scale)
end

function Base.show(io::IO, s::DCEGMSolution{T}) where {T}
    print(io, "DCEGMSolution{$T}: ", length(s.prob.options), " options, ",
          s.n_periods, " periods, kinks=", sum(s.n_kinks),
          ", converged=", s.converged)
end

function Base.show(io::IO, d::DCEGMDistribution{T}) where {T}
    print(io, "DCEGMDistribution{$T}: ", d.n_periods, " periods, ",
          length(d.grid), " grid points")
end

function Base.show(io::IO, f::DCEGMFirm{T}) where {T}
    print(io, "DCEGMFirm{$T}: α=", f.alpha, ", δ=", f.delta, ", Z=", f.Z, ", L=", f.L)
end

function Base.show(io::IO, eq::DCEGMEquilibrium{T}) where {T}
    print(io, "DCEGMEquilibrium{$T}: r=", round(eq.r; digits=5),
          ", K=", round(eq.K; digits=4),
          ", converged=", eq.converged)
end

"""
    report(sol::DCEGMSolution)

Print the problem setup, convergence diagnostics, and the number of
discrete-choice switching thresholds the upper envelope found per period.
"""
report(sol::DCEGMSolution) = report(stdout, sol)
function report(io::IO, sol::DCEGMSolution{T}) where {T}
    prob = sol.prob
    head = Any[
        "Options"              join(string.(prob.options), ", ");
        "Absorbing"            join(string.(prob.options[prob.absorbing]), ", ");
        "Horizon"              prob.n_periods > 0 ? string(prob.n_periods) : "infinite";
        "Income states"        length(prob.income_process.states);
        "Asset grid points"    length(prob.asset_grid);
        "Taste-shock scale λ"  _fmt(prob.taste_shock_scale; digits=6);
        "Discount factor β"    _fmt(prob.beta; digits=6);
        "Gross return R"       _fmt(prob.R; digits=6);
        "Converged"            sol.converged ? "Yes" : "No";
        "Iterations"           sol.iterations;
        "Total kinks"          sum(sol.n_kinks)
    ]
    _pretty_table(io, head;
        title="DCEGM Solution",
        column_labels=["", "Value"],
        alignment=[:l, :r])

    # Periods where the envelope actually deleted a branch — the non-concave region.
    per = [sum(@view sol.n_kinks[t, :, :]) for t in 1:sol.n_periods]
    active = findall(>(0), per)
    if !isempty(active)
        rows = min(length(active), 15)
        data = Matrix{Any}(undef, rows, 3)
        for i in 1:rows
            t = active[i]
            data[i, 1] = t
            data[i, 2] = per[t]
            data[i, 3] = join(string.(prob.options[[d for d in 1:length(prob.options)
                                                    if sum(@view sol.n_kinks[t, d, :]) > 0]]), ", ")
        end
        _pretty_table(io, data;
            title="Non-Concave Periods (upper-envelope kinks)" *
                  (length(active) > rows ? " — first $rows of $(length(active))" : ""),
            column_labels=["Period", "Kinks", "Options"],
            alignment=[:r, :r, :l])
    end
    return nothing
end

"""
    report(d::DCEGMDistribution)

Print the discrete-choice shares, mean consumption, and mean assets by period.
"""
report(d::DCEGMDistribution) = report(stdout, d)
function report(io::IO, d::DCEGMDistribution{T}) where {T}
    n_d = size(d.shares, 2)
    rows = min(d.n_periods, 25)
    data = Matrix{Any}(undef, rows, 3 + n_d)
    for t in 1:rows
        data[t, 1] = t
        for k in 1:n_d
            data[t, 1 + k] = _fmt(d.shares[t, k]; digits=4)
        end
        data[t, end-1] = _fmt(d.consumption[t]; digits=4)
        data[t, end] = _fmt(d.assets[t]; digits=4)
    end
    _pretty_table(io, data;
        title="DCEGM Distribution" *
              (d.n_periods > rows ? " — first $rows of $(d.n_periods) periods" : ""),
        column_labels=vcat(["Period"], ["share_$k" for k in 1:n_d], ["E[c]", "E[a]"]),
        alignment=vcat([:r], fill(:r, n_d + 2)))
    return nothing
end

"""
    report(eq::DCEGMEquilibrium)

Print the market-clearing rate, capital, and firm aggregates. `r` and `K`
are the two numbers the capital-market residual is defined on.
"""
report(eq::DCEGMEquilibrium) = report(stdout, eq)

function report(io::IO, eq::DCEGMEquilibrium{T}) where {T}
    head = Any[
        "Converged"              eq.converged ? "Yes" : "No";
        "Bisection iterations"   eq.iterations;
        "Excess capital supply"  _fmt(eq.excess_demand; digits=8);
        "Interest rate r"        _fmt(eq.r; digits=6);
        "Gross return R"         _fmt(one(T) + eq.r; digits=6);
        "Wage w"                 _fmt(eq.w; digits=6);
        "Capital K"              _fmt(eq.K; digits=6);
        "Capital demand K^d"     _fmt(eq.K_demand; digits=6);
        "Labor L"                _fmt(eq.L; digits=6);
        "Output Y"               _fmt(eq.Y; digits=6);
        "K/Y"                    eq.Y > zero(T) ? _fmt(eq.K / eq.Y; digits=6) : "—";
        "Firm α, δ, Z"           string(_fmt(eq.firm.alpha; digits=4), ", ",
                                        _fmt(eq.firm.delta; digits=4), ", ",
                                        _fmt(eq.firm.Z; digits=4))
    ]
    _pretty_table(io, head;
        title="DCEGM General Equilibrium",
        column_labels=["", "Value"],
        alignment=[:l, :r])
    return nothing
end

# G-16 / #650 — discrete-choice kinks make fake-news SSJ ill-defined (G-11).
function _dcegm_hetblock_g11()
    throw(ArgumentError(
        "HetBlock/MitBlock: DCEGM is MIT-only (G-11); discrete-choice kinks make " *
        "the fake-news sequence-space Jacobian ill-defined. Use dcegm_mit."))
end

function HetBlock(::_CompiledSpec, ::Union{DCEGMEquilibrium,DCEGMSolution,DCEGMProblem}; kwargs...)
    _dcegm_hetblock_g11()
end

function MitBlock(::_CompiledSpec, ::Union{DCEGMEquilibrium,DCEGMSolution,DCEGMProblem}; kwargs...)
    _dcegm_hetblock_g11()
end

function HetBlock(::Union{DCEGMProblem,Economy}, ::Union{DCEGMEquilibrium,DCEGMSolution,DCEGMProblem}; kwargs...)
    _dcegm_hetblock_g11()
end

function MitBlock(::Union{DCEGMProblem,Economy}, ::Union{DCEGMEquilibrium,DCEGMSolution,DCEGMProblem}; kwargs...)
    _dcegm_hetblock_g11()
end
