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

    # Identify isolated 1-point peaks that _monotone_segments drops so a single
    # dominating point is never discarded silently (#1077).
    covered_idx = falses(n)
    for r in segs
        @inbounds for idx in r
            covered_idx[idx] = true
        end
    end
    singletons = Int[i for i in 1:n if !covered_idx[i]]

    isempty(segs) && isempty(singletons) && return (collect(T, M), collect(T, c), collect(T, v), 0)
    if length(segs) == 1 && isempty(singletons)
        r = segs[1]
        return (collect(T, M[r]), collect(T, c[r]), collect(T, v[r]), 0)
    end

    lo = T[M[r[1]] for r in segs]
    hi = T[M[r[end]] for r in segs]
    covers(s, x) = s > 0 && lo[s] <= x <= hi[s]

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
        # Check isolated 1-point peaks sitting at m (encoded as negative index -p).
        for p in singletons
            M[p] == m || continue
            if v[p] > best_v
                best_v = v[p]
                best_c = c[p]
                best = -p
            end
        end
        best == 0 && continue

        if prev != 0 && best != prev
            if covers(prev, m) && covers(best, prev_m)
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
            elseif !covers(prev, m) && covers(best, prev_m)
                # Segment `prev` ended at `prev_m` while `best` covers `[prev_m, m]`:
                # insert an immediate right-hand limit point so the consumption jump at
                # `prev_m` is not smeared into a linear ramp across `[prev_m, m]` (#1077).
                rq = segs[best]
                c_q = _seg_interp(view(M, rq), view(c, rq), prev_m)
                v_q = _seg_interp(view(M, rq), view(v, rq), prev_m)
                v_p = v_env[end]
                c_p = c_env[end]
                if isapprox(v_p, v_q; rtol=T(1e-8), atol=T(1e-10)) && abs(c_p - c_q) > T(1e-6)
                    m_jump = nextfloat(prev_m)
                    if m_jump < m
                        push!(M_env, m_jump); push!(c_env, c_q); push!(v_env, v_q)
                        kinks += 1
                    end
                else
                    # Value-discontinuous endpoint drop: step 2 ULPs past prev_m so the
                    # jump is sharp without falsely flagging a continuous-value kink.
                    m_after = nextfloat(nextfloat(prev_m))
                    if m_after < m
                        push!(M_env, m_after)
                        push!(c_env, _seg_interp(view(M, rq), view(c, rq), m_after))
                        push!(v_env, _seg_interp(view(M, rq), view(v, rq), m_after))
                    end
                end
            elseif covers(prev, m) && !covers(best, prev_m)
                # Segment `best` starts at `m` already dominating `prev` (support boundary):
                # keep `prev` active right up to `m` so `[prev_m, m)` does not ramp toward `best`.
                rp = segs[prev]
                m_before = prev_m + (one(T) - T(1e-6)) * (m - prev_m)
                if prev_m < m_before < m && !isapprox(m_before, m)
                    push!(M_env, m_before)
                    push!(c_env, _seg_interp(view(M, rp), view(c, rp), m_before))
                    push!(v_env, _seg_interp(view(M, rp), view(v, rp), m_before))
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
    cv = sol.c[t, d, j]
    vv = sol.v[t, d, j]
    nv = length(Mv)
    if m > Mv[nv]
        # Linear consumption extrapolation (MPC ∈ [0, 1]) + concave envelope-theorem
        # value integral v(m) = v(M_end) + ∫ u'(c(x), d) dx above Mv[end] (#1077).
        m_end = Mv[nv]
        c_end = cv[nv]
        v_end = vv[nv]
        dm = m - m_end
        dc_dm = zero(T)
        dv_dm = zero(T)
        span_tol = sqrt(eps(T)) * max(one(T), abs(m_end))
        k = nv - 1
        @inbounds while k >= 1 && (m_end - Mv[k]) <= span_tol
            k -= 1
        end
        if k >= 1
            dx = m_end - Mv[k]
            dc_dm = clamp((c_end - cv[k]) / dx, zero(T), one(T))
            dv_dm = max((v_end - vv[k]) / dx, zero(T))
        end
        c_ext = max(c_end + dc_dm * dm, T(1e-12))
        # 3-point Gauss-Legendre integral of marginal utility u'(c(x), d) on [m_end, m].
        s3 = T(0.7745966692414834)
        w1 = T(5) / T(18); w2 = T(4) / T(9)
        half = dm / T(2)
        mid_c = c_end + dc_dm * half
        c_l = max(mid_c - dc_dm * half * s3, T(1e-12))
        c_r = max(mid_c + dc_dm * half * s3, T(1e-12))
        up_l = T(prob.utility_prime(c_l, d))
        up_m = T(prob.utility_prime(max(mid_c, T(1e-12)), d))
        up_r = T(prob.utility_prime(c_r, d))
        dv_env = dm * (w1 * up_l + w2 * up_m + w1 * up_r)
        v_ext = (isfinite(v_end) && isfinite(dv_env)) ? (v_end + dv_env) : (v_end + dv_dm * dm)
        return (c_ext, v_ext)
    end
    return (_seg_interp(Mv, cv, m), _seg_interp(Mv, vv, m))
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

"In-place multinomial-logit choice probabilities `p` and inclusive value `V` (zero allocations)."
function _dcegm_softmax!(p::Vector{T}, vals::Vector{T}, lambda::T, feas) where {T<:AbstractFloat}
    fill!(p, zero(T))
    vmax = T(-Inf)
    best = first(feas)
    @inbounds for d in feas
        vd = vals[d]
        if vd > vmax
            vmax = vd
            best = d
        end
    end
    if !isfinite(vmax) || lambda <= zero(T)
        p[best] = one(T)
        return vmax
    end
    s = zero(T)
    inv_lam = one(T) / lambda
    @inbounds for d in feas
        vd = vals[d]
        if isfinite(vd)
            w = exp((vd - vmax) * inv_lam)
            p[d] = w
            s += w
        end
    end
    if s > zero(T)
        inv_s = one(T) / s
        @inbounds for d in feas
            p[d] *= inv_s
        end
        return vmax + lambda * log(s)
    else
        p[best] = one(T)
        return vmax
    end
end

"In-place prior-weighted Shannon RI choice probabilities `p` and inclusive value `V` (zero allocations)."
function _dcegm_ri_softmax!(p::Vector{T}, vals::Vector{T}, prior_p::AbstractVector{T},
                            omega::T, feas) where {T<:AbstractFloat}
    fill!(p, zero(T))
    if length(feas) == 1
        d1 = first(feas)
        p[d1] = one(T)
        return vals[d1]
    end
    if omega <= zero(T)
        return _dcegm_softmax!(p, vals, zero(T), feas)
    end
    if isinf(omega)
        s = zero(T); acc = zero(T)
        @inbounds for d in feas
            pd = prior_p[d]
            vd = vals[d]
            if pd > zero(T) && isfinite(vd)
                s += pd
                acc += pd * vd
            end
        end
        if s > zero(T)
            inv_s = one(T) / s
            @inbounds for d in feas
                if prior_p[d] > zero(T) && isfinite(vals[d])
                    p[d] = prior_p[d] * inv_s
                end
            end
            return acc * inv_s
        else
            return _dcegm_softmax!(p, vals, zero(T), feas)
        end
    end
    lmax = T(-Inf)
    inv_om = one(T) / omega
    @inbounds for d in feas
        pd = prior_p[d]
        vd = vals[d]
        if pd > zero(T) && isfinite(vd)
            lv = vd * inv_om + log(pd)
            lv > lmax && (lmax = lv)
        end
    end
    if !isfinite(lmax)
        return _dcegm_softmax!(p, vals, zero(T), feas)
    end
    s = zero(T)
    @inbounds for d in feas
        pd = prior_p[d]
        vd = vals[d]
        if pd > zero(T) && isfinite(vd)
            w = exp(vd * inv_om + log(pd) - lmax)
            p[d] = w
            s += w
        end
    end
    if s > zero(T)
        inv_s = one(T) / s
        @inbounds for d in feas
            p[d] *= inv_s
        end
        return omega * (lmax + log(s))
    else
        return _dcegm_softmax!(p, vals, zero(T), feas)
    end
end

"In-place choice probabilities `p` at `(t, d_prev, j, M)` using caller scratch buffers `vals`, `p`."
function _dcegm_choice_probabilities!(p::Vector{T}, vals::Vector{T},
                                      sol::DCEGMSolution{T}, t::Int, d_prev::Int,
                                      j::Int, M::T) where {T<:AbstractFloat}
    prob = sol.prob
    feas = _dcegm_feasible(prob, d_prev)
    fill!(vals, T(-Inf))
    @inbounds for d in feas
        vals[d] = dcegm_policy(sol, t, d, j, M)[2]
    end
    if prob.information isa Shannon
        _dcegm_ri_softmax!(p, vals, @view(sol.uncond_probs[t, :]), sol.ri_omega_nat, feas)
    else
        _dcegm_softmax!(p, vals, prob.taste_shock_scale, feas)
    end
    return p
end

"Prior-weighted rational-inattention choice probabilities P(d|s) ∝ P(d) exp(v_d / ω)."
function _dcegm_ri_softmax(vals::Vector{T}, prior_p::AbstractVector{T},
                           omega::T, feas) where {T<:AbstractFloat}
    p = zeros(T, length(vals))
    _dcegm_ri_softmax!(p, vals, prior_p, omega, feas)
    return p
end

"Prior-weighted inclusive value V(s) = ω log Σ P(d) exp(v_d / ω) under Shannon RI."
function _dcegm_ri_inclusive_value(vals::Vector{T}, prior_p::AbstractVector{T},
                                   omega::T, feas) where {T<:AbstractFloat}
    p = zeros(T, length(vals))
    return _dcegm_ri_softmax!(p, vals, prior_p, omega, feas)
end

"Multinomial-logit weights over `vals` at scale `lambda` (`lambda = 0` ⇒ argmax)."
function _dcegm_softmax(vals::Vector{T}, lambda::T) where {T<:AbstractFloat}
    n = length(vals)
    p = zeros(T, n)
    _dcegm_softmax!(p, vals, lambda, 1:n)
    return p
end

"""
    _dcegm_value_and_slope!(vals, cs, p, sol, t, d_prev, j, M) -> (V, dV_dM)

Allocation-free kernel computing smoothed value `V_t(M, j, d_prev)` and its derivative
`dV/dM = Σ_d P(d) · u_c(c_d(M), d)` into caller-supplied length-`n_d` scratch vectors
`vals`, `cs`, `p` (#1077).
"""
function _dcegm_value_and_slope!(vals::Vector{T}, cs::Vector{T}, p::Vector{T},
                                 sol::DCEGMSolution{T}, t::Int, d_prev::Int,
                                 j::Int, M::T) where {T<:AbstractFloat}
    prob = sol.prob
    feas = _dcegm_feasible(prob, d_prev)
    fill!(vals, T(-Inf))
    fill!(cs, zero(T))
    @inbounds for d in feas
        cd, vd = dcegm_policy(sol, t, d, j, M)
        cs[d] = cd
        vals[d] = vd
    end
    V = if prob.information isa Shannon
        _dcegm_ri_softmax!(p, vals, @view(sol.uncond_probs[t, :]), sol.ri_omega_nat, feas)
    else
        _dcegm_softmax!(p, vals, prob.taste_shock_scale, feas)
    end
    dV = zero(T)
    @inbounds for d in feas
        pd = p[d]
        pd > zero(T) || continue
        cd = cs[d]
        if cd <= zero(T)
            return (V, T(Inf))
        end
        dV += pd * T(prob.utility_prime(cd, d))
    end
    return (V, dV)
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
    n_d = length(sol.prob.options)
    vals = Vector{T}(undef, n_d)
    cs = Vector{T}(undef, n_d)
    p = Vector{T}(undef, n_d)
    return _dcegm_value_and_slope!(vals, cs, p, sol, t, d_prev, j, M)
end

# =============================================================================
# dcegm_solve
# =============================================================================

"""
    dcegm_solve(prob; max_iter=500, tol=1e-8, verbose=false, init_sol=nothing) -> DCEGMSolution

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
which the household consumes all cash-on-hand. With `n_periods == 0` it accelerates
the stationary fixed point via safeguarded Anderson acceleration on the exogenous
post-decision `(EV, log(EdV))` expectations (while keeping exact upper-envelope
kinks on every iterate) and certifies the returned solution on the unaccelerated
Bellman operator.

# Arguments
| Keyword | Type | Default | Description |
|---|---|---|---|
| `max_iter` | `Int` | `500` | Infinite-horizon iteration cap |
| `tol` | `Real` | ``10^{-8}`` | Sup-norm policy tolerance (infinite horizon) |
| `verbose` | `Bool` | `false` | Emit per-iteration `@info` diagnostics (`@debug` when `false`) |
| `init_sol` | `Union{Nothing,DCEGMSolution}` | `nothing` | Optional infinite-horizon warm-start solution |
| `anderson_m` | `Int` | `5` | Anderson acceleration history depth for infinite-horizon fixed-point iteration (`0` disables Anderson mixing) |

# Returns
[`DCEGMSolution{T}`](@ref).

# References
- Iskhakov, F., Jørgensen, T. H., Rust, J., & Schjerning, B. (2017). The
  endogenous grid method for discrete-continuous dynamic choice models with
  (or without) taste shocks. *Quantitative Economics*, 8(2), 317–365.
"""
function dcegm_solve(prob::DCEGMProblem{T}; max_iter::Int=500, tol::Real=1e-8,
                     verbose::Bool=false,
                     init_sol::Union{Nothing,DCEGMSolution{T}}=nothing,
                     anderson_m::Int=5) where {T<:AbstractFloat}
    anderson_m >= 0 || throw(ArgumentError("dcegm_solve: `anderson_m` must be non-negative, got $anderson_m"))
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

    # ── Terminal period (or infinite-horizon seed / warm start) ───
    a_grid = prob.asset_grid
    n_a = length(a_grid)
    term = n_store
    use_warm = !finite && init_sol !== nothing &&
               init_sol.n_periods == 1 &&
               size(init_sol.M) == (1, n_d, n_e)
    if use_warm
        ws = init_sol::DCEGMSolution{T}
        for d in 1:n_d, j in 1:n_e
            M[1, d, j] = copy(ws.M[1, d, j])
            c[1, d, j] = copy(ws.c[1, d, j])
            v[1, d, j] = copy(ws.v[1, d, j])
            ev_c[1, d, j] = ws.ev_constrained[1, d, j]
            kinks[1, d, j] = ws.n_kinks[1, d, j]
        end
        if is_ri && size(ws.uncond_probs) == (1, n_d)
            uncond_p .= ws.uncond_probs
            ws.ri_omega_nat > zero(T) && isfinite(ws.ri_omega_nat) && (om_init = ws.ri_omega_nat)
        end
    else
        Mgrid = collect(T, a_grid)
        ct = Mgrid .- prob.credit_limit
        ct[1] = max(ct[1], eps(T))      # the grid starts at ā, where c = 0 is not loggable
        for d in 1:n_d, j in 1:n_e
            M[term, d, j] = copy(Mgrid)
            c[term, d, j] = copy(ct)
            v[term, d, j] = T[prob.utility(x, d) for x in ct]
            ev_c[term, d, j] = zero(T)
            kinks[term, d, j] = 0
        end
    end
    sol = DCEGMSolution{T}(M, c, v, ev_c, kinks, prob, n_store, true, 0, zero(T),
                           uncond_p, cset, om_init)

    Pi = prob.income_process.transition
    converged = true
    iters = 0
    diff = zero(T)

    function _policy_sup_diff(s::DCEGMSolution{T}, prev_M::Matrix{Vector{T}},
                              prev_c::Matrix{Vector{T}}, prev_v::Matrix{Vector{T}})
        df = zero(T)
        for d in 1:n_d, j in 1:n_e
            pm = prev_M[d, j]; pc = prev_c[d, j]; pv = prev_v[d, j]
            @inbounds for k in eachindex(pm)
                c_k, v_k = dcegm_policy(s, 1, d, j, pm[k])
                dc = abs(c_k - pc[k])
                dv = (isfinite(v_k) && isfinite(pv[k])) ?
                     abs(v_k - pv[k]) / max(one(T), abs(v_k)) : zero(T)
                d_k = max(dc, dv)
                d_k > df && (df = d_k)
            end
        end
        return df
    end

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
            prev_v = [copy(s.v[1, d, j]) for d in 1:n_d, j in 1:n_e]

            # Safeguarded Anderson acceleration on exogenous-grid (EV, log(EdV)) (#1077).
            # Fixed dimension 2 * n_a * n_d * n_e regardless of kink counts; every iterate
            # runs exact _upper_envelope and final convergence is certified unaccelerated.
            EV_last = Array{T,3}(undef, n_a, n_d, n_e)
            EdV_last = Array{T,3}(undef, n_a, n_d, n_e)
            EV_img = Array{T,3}(undef, n_a, n_d, n_e)
            EdV_img = Array{T,3}(undef, n_a, n_d, n_e)
            EV_use = Array{T,3}(undef, n_a, n_d, n_e)
            EdV_use = Array{T,3}(undef, n_a, n_d, n_e)
            aa_m = anderson_m
            aa_hist = Vector{Vector{T}}()
            aa_res = Vector{Vector{T}}()
            prev_mask = Int[]
            prev_df = T(Inf)
            has_last = false
            last_was_aa = false

            for it in 1:inner_max
                it_i = it
                _dcegm_eval_expectations!(EV_img, EdV_img, s, 1, Pi)

                used_aa = false
                if aa_m > 0 && has_last && it < inner_max
                    # Collect indices where both last and image expectations are finite & positive EdV
                    n_tot = n_a * n_d * n_e
                    mask = Int[]
                    sizehint!(mask, n_tot)
                    @inbounds for idx in 1:n_tot
                        if isfinite(EV_last[idx]) && isfinite(EV_img[idx]) &&
                           isfinite(EdV_last[idx]) && isfinite(EdV_img[idx]) &&
                           EdV_last[idx] > zero(T) && EdV_img[idx] > zero(T)
                            push!(mask, idx)
                        end
                    end
                    if mask != prev_mask
                        empty!(aa_hist); empty!(aa_res)
                        prev_mask = mask
                    end
                    nm = length(mask)
                    if nm > 0
                        x_k = Vector{T}(undef, 2 * nm)
                        g_k = Vector{T}(undef, 2 * nm)
                        @inbounds for l in 1:nm
                            idx = mask[l]
                            x_k[l] = EV_last[idx]
                            x_k[nm + l] = log(EdV_last[idx])
                            g_k[l] = EV_img[idx]
                            g_k[nm + l] = log(EdV_img[idx])
                        end
                        r_k = g_k .- x_k
                        push!(aa_hist, x_k)
                        push!(aa_res, r_k)
                        if length(aa_hist) > aa_m + 1
                            popfirst!(aa_hist); popfirst!(aa_res)
                        end
                        if length(aa_hist) >= 2
                            x_aa = _anderson_accelerate(aa_hist, aa_res, aa_m)
                            rk_inf = maximum(abs, r_k)
                            if all(isfinite, x_aa) &&
                               maximum(abs.(x_aa .- g_k); init=zero(T)) <= T(10) * max(rk_inf, T(1e-8))
                                copyto!(EV_use, EV_img)
                                copyto!(EdV_use, EdV_img)
                                @inbounds for l in 1:nm
                                    idx = mask[l]
                                    EV_use[idx] = x_aa[l]
                                    EdV_use[idx] = exp(clamp(x_aa[nm + l], T(-500), T(500)))
                                end
                                ok_aa = _dcegm_egm_from_expectations!(s, 1, EV_use, EdV_use;
                                                                       throw_on_error=false)
                                if ok_aa
                                    used_aa = true
                                else
                                    empty!(aa_hist); empty!(aa_res)
                                end
                            else
                                empty!(aa_hist); empty!(aa_res)
                            end
                        end
                    end
                end

                if !used_aa
                    copyto!(EV_use, EV_img)
                    copyto!(EdV_use, EdV_img)
                    _dcegm_egm_from_expectations!(s, 1, EV_use, EdV_use; throw_on_error=true)
                end

                df_i = _policy_sup_diff(s, prev_M, prev_c, prev_v)
                if used_aa && df_i > T(3) * prev_df
                    # Anderson overshot across a kink: reset and take a clean plain EGM step
                    empty!(aa_hist); empty!(aa_res)
                    copyto!(EV_use, EV_img)
                    copyto!(EdV_use, EdV_img)
                    _dcegm_egm_from_expectations!(s, 1, EV_use, EdV_use; throw_on_error=true)
                    df_i = _policy_sup_diff(s, prev_M, prev_c, prev_v)
                    used_aa = false
                end

                for d in 1:n_d, j in 1:n_e
                    prev_M[d, j] = copy(s.M[1, d, j])
                    prev_c[d, j] = copy(s.c[1, d, j])
                    prev_v[d, j] = copy(s.v[1, d, j])
                end
                copyto!(EV_last, EV_use)
                copyto!(EdV_last, EdV_use)
                has_last = true
                last_was_aa = used_aa
                prev_df = df_i

                if verbose
                    @info "DCEGM iter $it: sup|Δc| = $df_i"
                elseif get_log_level() <= Logging.Debug
                    with_log_level(() -> @debug("DCEGM iter $it: sup|Δc| = $df_i"), Logging.Debug)
                else
                    @debug "DCEGM iter $it: sup|Δc| = $df_i"
                end

                if df_i < inner_tol
                    if !last_was_aa
                        conv_i = true
                        break
                    else
                        # Certify exact unaccelerated fixed point so returned policy is never
                        # an Anderson extrapolate.
                        _dcegm_backward!(s, 1, 1, Pi)
                        df_cert = _policy_sup_diff(s, prev_M, prev_c, prev_v)
                        df_i = df_cert
                        for d in 1:n_d, j in 1:n_e
                            prev_M[d, j] = copy(s.M[1, d, j])
                            prev_c[d, j] = copy(s.c[1, d, j])
                            prev_v[d, j] = copy(s.v[1, d, j])
                        end
                        if df_cert < inner_tol
                            conv_i = true
                            break
                        end
                        empty!(aa_hist); empty!(aa_res)
                        has_last = false
                    end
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
            # Finite horizon: simulate forward distribution and update per-period priors (#1077).
            start_opt = prob.options[nonabs[end]]
            sim_d = dcegm_simulate(sol, m_grid; init_option=start_opt)
            for t in 1:n_store
                w_mj = zeros(T, n_m_ri, n_e)
                for d0 in nonabs, j in 1:n_e, i in 1:n_m_ri
                    w_mj[i, j] += sim_d.dist[t, i, j, d0]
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

# Evaluate continuation expectations (EV, EdV) on `prob.asset_grid` from `sol_src` slice `t_src`
# with zero per-call heap allocations in the inner (i, jp) loop (#1077).
function _dcegm_eval_expectations!(EV_out::Array{T,3}, EdV_out::Array{T,3},
                                   sol_src::DCEGMSolution{T}, t_src::Int,
                                   Pi::AbstractMatrix{T};
                                   prob::DCEGMProblem{T}=sol_src.prob) where {T<:AbstractFloat}
    n_d = length(prob.options)
    n_e = length(prob.income_process.states)
    a_grid = prob.asset_grid
    n_a = length(a_grid)
    R = prob.R
    n_pairs = n_d * n_e
    nw = _should_thread(n_pairs > 1) ? min(n_pairs, max(1, Threads.nthreads())) : 1
    vals_pool = [Vector{T}(undef, n_d) for _ in 1:nw]
    cs_pool = [Vector{T}(undef, n_d) for _ in 1:nw]
    p_pool = [Vector{T}(undef, n_d) for _ in 1:nw]

    _parallel_for_worksteal(n_pairs; n_workers=nw, threaded=(n_pairs > 1)) do idx, w_slot
        j = (idx - 1) ÷ n_d + 1
        d = (idx - 1) % n_d + 1
        vals = vals_pool[w_slot]
        cs = cs_pool[w_slot]
        p = p_pool[w_slot]
        @inbounds for i in 1:n_a
            a = a_grid[i]
            EV = zero(T); EdV = zero(T)
            for jp in 1:n_e
                w = Pi[j, jp]
                w == zero(T) && continue
                Mp = R * a + T(prob.income(d, jp))
                Vp, dVp = _dcegm_value_and_slope!(vals, cs, p, sol_src, t_src, d, jp, Mp)
                EV += w * Vp
                EdV += w * dVp
            end
            EV_out[i, d, j] = EV
            EdV_out[i, d, j] = EdV
        end
        return nothing
    end
    return EV_out, EdV_out
end

# Invert Euler equation + apply exact _upper_envelope from precomputed (EV, EdV) on `a_grid`.
function _dcegm_egm_from_expectations!(sol_dst::DCEGMSolution{T}, t_dst::Int,
                                       EV_in::Array{T,3}, EdV_in::Array{T,3};
                                       throw_on_error::Bool=true) where {T<:AbstractFloat}
    prob = sol_dst.prob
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
    nw = _should_thread(n_pairs > 1) ? min(n_pairs, max(1, Threads.nthreads())) : 1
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
        @inbounds for i in 1:n_a
            a = a_grid[i]
            EV = EV_in[i, d, j]
            EdV = EdV_in[i, d, j]
            rhs = beta * R * EdV
            ci = rhs > zero(T) ? T(prob.utility_prime_inv(rhs, d)) : T(Inf)
            cc[i] = ci
            Mc[i] = a + ci
            vc[i] = prob.utility(ci, d) + beta * EV
            i == 1 && (new_ev[d, j] = EV)
        end
        keep = [i for i in 1:n_a if isfinite(Mc[i]) && isfinite(cc[i]) && isfinite(vc[i])]
        if length(keep) < 2
            err_slot[idx] = ConvergenceError(
                "dcegm_solve: option :$(prob.options[d]) in income state $j at period $t_dst left $(length(keep)) usable grid point(s) (need ≥ 2) — widen asset_grid, relax credit_limit, or give the option a positive income floor.";
                iters=t_dst, max_iter=prob.n_periods)
            return nothing
        end
        Me, ce, ve, nk = _upper_envelope(Mc[keep], cc[keep], vc[keep])
        new_M[d, j] = Me; new_c[d, j] = ce; new_v[d, j] = ve; new_k[d, j] = nk
        return nothing
    end

    for idx in 1:n_pairs
        if err_slot[idx] !== nothing
            throw_on_error && throw(err_slot[idx])
            return false
        end
    end

    for d in 1:n_d, j in 1:n_e
        sol_dst.M[t_dst, d, j] = new_M[d, j]
        sol_dst.c[t_dst, d, j] = new_c[d, j]
        sol_dst.v[t_dst, d, j] = new_v[d, j]
        sol_dst.ev_constrained[t_dst, d, j] = new_ev[d, j]
        sol_dst.n_kinks[t_dst, d, j] = new_k[d, j]
    end
    return true
end

"""
    _dcegm_backward_from!(sol_dst, t_dst, sol_src, t_src, Pi)

One DCEGM backward step writing period `t_dst` of `sol_dst` (using `sol_dst.prob`) from
continuation slice `t_src` of `sol_src`. Supports cross-period perfect-foresight MIT
transitions as well as in-place stationary/finite-horizon solves (`sol_dst === sol_src`).
"""
function _dcegm_backward_from!(sol_dst::DCEGMSolution{T}, t_dst::Int,
                               sol_src::DCEGMSolution{T}, t_src::Int,
                               Pi::AbstractMatrix{T}) where {T<:AbstractFloat}
    prob = sol_dst.prob
    n_a = length(prob.asset_grid)
    n_d = length(prob.options)
    n_e = length(prob.income_process.states)
    EV = Array{T,3}(undef, n_a, n_d, n_e)
    EdV = Array{T,3}(undef, n_a, n_d, n_e)
    _dcegm_eval_expectations!(EV, EdV, sol_src, t_src, Pi; prob=prob)
    _dcegm_egm_from_expectations!(sol_dst, t_dst, EV, EdV; throw_on_error=true)
    return sol_dst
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
    return _dcegm_backward_from!(sol, t, sol, t_next, Pi)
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
    vals_buf = Vector{T}(undef, n_d)
    p_buf = Vector{T}(undef, n_d)

    for t in 1:n_periods
        t_pol = stationary ? 1 : t
        for i in 1:n_m, j in 1:n_e, dp in 1:n_d
            mass = dist[t, i, j, dp]
            mass <= zero(T) && continue
            m = g[i]
            _dcegm_choice_probabilities!(p_buf, vals_buf, sol, t_pol, dp, j, m)
            for d in 1:n_d
                w = mass * p_buf[d]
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
    sizehint!(rows, 2 * N * n_e)
    sizehint!(cols, 2 * N * n_e)
    sizehint!(vals, 2 * N * n_e)
    vals_buf = Vector{T}(undef, n_d)
    p_buf = Vector{T}(undef, n_d)
    tol_nz = T(1e-16)
    @inbounds for d0 in 1:n_d, j0 in 1:n_e, i0 in 1:n_m
        col = idx(i0, j0, d0)
        m = g[i0]
        _dcegm_choice_probabilities!(p_buf, vals_buf, sol, 1, d0, j0, m)
        for d in 1:n_d
            w = p_buf[d]
            w <= tol_nz && continue
            cval, _ = dcegm_policy(sol, 1, d, j0, m)
            a = max(m - cval, prob.credit_limit)
            for jp in 1:n_e
                wj = w * Pi[j0, jp]
                wj <= tol_nz && continue
                mp = prob.R * a + T(prob.income(d, jp))
                k, w_lo, w_hi = _young_bracket(g, mp)
                v_lo = wj * w_lo
                v_hi = wj * w_hi
                if v_lo > tol_nz
                    push!(rows, idx(k, jp, d))
                    push!(cols, col)
                    push!(vals, v_lo)
                end
                if v_hi > tol_nz
                    push!(rows, idx(k + 1, jp, d))
                    push!(cols, col)
                    push!(vals, v_hi)
                end
            end
        end
    end
    return sparse(rows, cols, vals, N, N)
end

# Compute stationary distribution, choice-probability-integrated assets, consumption,
# choice shares, and selection-adjusted labor directly from `distv` (#1077).
function _dcegm_stationary_aggregates(sol::DCEGMSolution{T}, grid::AbstractVector{<:Real};
                                      work_d::Union{Nothing,Int}=nothing,
                                      tol_dist::Real=1e-9, max_iter::Int=10_000) where {T<:AbstractFloat}
    g = collect(T, grid)
    Λ = _dcegm_transition(sol, g)
    distv, ok = _stationary_dist_young(Λ; max_iter=max_iter, tol=T(tol_dist))
    ok || @warn "dcegm_steady_state: distribution iteration did not reach " *
                "‖Δ‖∞ < $tol_dist; increase the iteration cap."
    prob = sol.prob
    n_m = length(g)
    n_d = length(prob.options)
    n_e = length(prob.income_process.states)
    states = prob.income_process.states
    A = zero(T)
    C = zero(T)
    L_meas = zero(T)
    shares = zeros(T, 1, n_d)
    dist_arr = zeros(T, 1, n_m, n_e, n_d)
    vals_buf = Vector{T}(undef, n_d)
    p_buf = Vector{T}(undef, n_d)
    @inbounds for od in 1:n_d, j in 1:n_e
        ej = T(states[j])
        for i in 1:n_m
            mass = distv[i + (j - 1) * n_m + (od - 1) * n_m * n_e]
            dist_arr[1, i, j, od] = mass
            mass <= zero(T) && continue
            m = g[i]
            # State (i, j, od) carries lagged option od = d_{t-1}; integrate over today's
            # discrete choice probabilities P(d | m, j, od) (#1077).
            _dcegm_choice_probabilities!(p_buf, vals_buf, sol, 1, od, j, m)
            if work_d !== nothing && 1 <= work_d <= n_d
                L_meas += mass * ej * p_buf[work_d]
            end
            for d in 1:n_d
                w = mass * p_buf[d]
                w <= zero(T) && continue
                shares[1, d] += w
                cval, _ = dcegm_policy(sol, 1, d, j, m)
                a = max(m - cval, prob.credit_limit)
                C += w * cval
                A += w * a
            end
        end
    end
    dist = DCEGMDistribution{T}(g, dist_arr, shares, T[C], T[A], 1)
    return (A=A, C=C, L=L_meas, dist=dist, distv=distv, converged=ok)
end

function _dcegm_stationary_assets(sol::DCEGMSolution{T}, grid::AbstractVector{<:Real};
                                  tol_dist::Real=1e-9, max_iter::Int=10_000) where {T<:AbstractFloat}
    res = _dcegm_stationary_aggregates(sol, grid; tol_dist=tol_dist, max_iter=max_iter)
    return res.A, res.converged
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

    tol_T = FT(tol)
    warm_sol = Ref{Union{Nothing,DCEGMSolution{FT}}}(nothing)
    best_ref = Ref{Any}(nothing)
    best_abs = Ref{FT}(FT(Inf))
    iters_ref = Ref{Int}(0)

    function evaluate(rv_in; log_it::Bool=false)
        rv = FT(rv_in)
        w = dcegm_firm_wage(firmT, rv)
        R = one(FT) + rv
        prob = _dcegm_source_problem(source, R, w; reprice_wage, work_option)
        sol = dcegm_solve(prob; max_iter=hh_max_iter, tol=hh_tol, verbose=false,
                          init_sol=warm_sol[])
        prob.n_periods == 0 && sol.converged && (warm_sol[] = sol)
        g = grid === nothing ? copy(prob.asset_grid) : collect(FT, grid)
        if prob.n_periods == 0
            st = _dcegm_stationary_aggregates(sol, g; work_d=work_d)
            A = st.A
            dist = st.dist
            ell = labor === :measured ? st.L : firmT.L
        else
            init_mat, init_opt = _dcegm_ge_init(prob, g, init, work_d)
            nper = sol.n_periods
            dist = dcegm_simulate(sol, g; init=init_mat, init_option=init_opt, n_periods=nper)
            A = _dcegm_mean_assets(dist, false)
            ell = labor === :measured ? _dcegm_measured_labor(sol, dist, work_d, false) : firmT.L
        end
        Kd = dcegm_capital_demand(firmT, rv, ell)
        excess = A - Kd
        res = (r=rv, w=w, A=A, L=ell, Kd=Kd, excess=excess, sol=sol, dist=dist)
        if abs(excess) < best_abs[]
            best_abs[] = abs(excess)
            best_ref[] = res
        end
        if log_it
            iters_ref[] += 1
            it = iters_ref[]
            if verbose
                @info "DCEGM GE $it: r = $rv, A = $A, K^d = $Kd, excess = $excess"
            elseif get_log_level() <= Logging.Debug
                with_log_level(() -> @debug("DCEGM GE $it: r = $rv, A = $A, K^d = $Kd, excess = $excess"), Logging.Debug)
            else
                @debug "DCEGM GE $it: r = $rv, A = $A, K^d = $Kd, excess = $excess"
            end
        end
        return res
    end

    res_lo = evaluate(FT(r_lo))
    res_hi = evaluate(FT(r_hi))
    f_lo, f_hi = res_lo.excess, res_hi.excess
    converged = best_abs[] < tol_T

    if !converged && f_lo * f_hi <= zero(FT)
        # Warm-started Brent root-finding on the sign-changing bracket (#1077).
        _brent_root(rv -> evaluate(rv; log_it=true).excess,
                    FT(r_lo), FT(r_hi), f_lo, f_hi;
                    tol=FT(1e-12), ftol=tol_T, max_eval=max_iter)
        converged = best_abs[] < tol_T
    elseif !converged
        @warn "dcegm_steady_state: excess capital supply does not change sign on the " *
              "requested bracket; returning the closest endpoint" r_bounds=r_bounds excess_lo=f_lo excess_hi=f_hi
    end

    best = best_ref[]
    iters = iters_ref[]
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
    _dcegm_measured_labor(sol, dist, work_d, last_only) → T

Selection-adjusted aggregate efficiency labor
``\\sum_{i, j, d_{\\text{prev}}} \\mu[t, i, j, d_{\\text{prev}}] \\, e_j \\, P_t(\\text{work} \\mid m_i, j, d_{\\text{prev}})``
evaluated on the last period (`last_only=true`) or equal-weighted across cohorts
(`last_only=false`) (#1077).
"""
function _dcegm_measured_labor(sol::DCEGMSolution{T}, dist::DCEGMDistribution{T},
                               work_d, last_only::Bool) where {T<:AbstractFloat}
    work_d === nothing && return zero(T)
    prob = sol.prob
    n_d = length(prob.options)
    (1 <= work_d <= n_d) || return zero(T)
    states = prob.income_process.states
    g = dist.grid
    n_m = length(g)
    n_e = length(states)
    nper = dist.n_periods
    stationary = sol.n_periods == 1 && prob.n_periods == 0
    t_range = last_only ? (nper:nper) : (1:nper)
    vals_buf = Vector{T}(undef, n_d)
    p_buf = Vector{T}(undef, n_d)
    total_L = zero(T)
    @inbounds for t in t_range
        t_pol = stationary ? 1 : t
        for d_prev in 1:n_d, j in 1:n_e
            ej = T(states[j])
            for i in 1:n_m
                mass = dist.dist[t, i, j, d_prev]
                mass <= zero(T) && continue
                _dcegm_choice_probabilities!(p_buf, vals_buf, sol, t_pol, d_prev, j, g[i])
                total_L += mass * ej * p_buf[work_d]
            end
        end
    end
    return total_L / T(length(t_range))
end

function _dcegm_measured_labor(dist::DCEGMDistribution{T}, work_d,
                               states::AbstractVector, last_only::Bool) where {T<:AbstractFloat}
    work_d === nothing && return zero(T)
    n_d = size(dist.shares, 2)
    (1 <= work_d <= n_d) || return zero(T)
    share = last_only ? dist.shares[end, work_d] :
            sum(@view dist.shares[:, work_d]) / T(size(dist.shares, 1))
    n_e = length(states)
    n_e == 0 && return share
    mean_e = sum(T, states) / T(n_e)
    return share * mean_e
end

# =============================================================================
# MIT perfect-foresight transition path (G-11 / #645, #1077)
# =============================================================================

"""
    DCEGMTransition{T}

Perfect-foresight MIT transition path of a DCEGM economy after a deterministic TFP sequence.
Discrete-choice kinks make a sequence-space Jacobian ill-defined (the upper
envelope jumps), so aggregate dynamics are computed by backward-policy / forward-distribution
MIT shooting (`method = :mit`), not fake-news SSJ.

`K` is predetermined (`K[1] = eq.K`, `K[t+1] = A[t]`), policies are solved backward from the
terminal steady state `eq.solution`, and the cross-sectional distribution is evolved forward
period-by-period from `eq.distribution`.

# Fields
- `Z::Vector{T}`: exogenous aggregate TFP sequence.
- `K::Vector{T}`: predetermined aggregate capital path (`K[1] = eq.K`, `K[t+1] = A[t]`).
- `r::Vector{T}`: net return path along the transition.
- `w::Vector{T}`: competitive wage path along the transition.
- `A::Vector{T}`: aggregate household asset supply path.
- `Y::Vector{T}`: aggregate output path.
- `equilibrium::DCEGMEquilibrium{T}`: initial stationary general equilibrium.
- `method::Symbol`: solution tag (`:mit`).
- `converged::Bool`: `true` if MIT shooting converged with finite paths.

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

# Allocate a DCEGMSolution shell for date `t` with terminal slice `n_store` filled.
function _dcegm_mit_sol_shell(prob_t::DCEGMProblem{T}, n_store::Int,
                              ref_sol::DCEGMSolution{T}) where {T<:AbstractFloat}
    n_d = length(prob_t.options)
    n_e = length(prob_t.income_process.states)
    M = Array{Vector{T},3}(undef, n_store, n_d, n_e)
    c = Array{Vector{T},3}(undef, n_store, n_d, n_e)
    v = Array{Vector{T},3}(undef, n_store, n_d, n_e)
    ev_c = zeros(T, n_store, n_d, n_e)
    kinks = zeros(Int, n_store, n_d, n_e)
    if prob_t.n_periods > 0
        Mgrid = collect(T, prob_t.asset_grid)
        ct = Mgrid .- prob_t.credit_limit
        ct[1] = max(ct[1], eps(T))
        for d in 1:n_d, j in 1:n_e
            M[n_store, d, j] = copy(Mgrid)
            c[n_store, d, j] = copy(ct)
            v[n_store, d, j] = T[prob_t.utility(x, d) for x in ct]
            ev_c[n_store, d, j] = zero(T)
            kinks[n_store, d, j] = 0
        end
    end
    return DCEGMSolution{T}(M, c, v, ev_c, kinks, prob_t, n_store, true, 0, zero(T),
                            copy(ref_sol.uncond_probs), copy(ref_sol.consideration_set),
                            ref_sol.ri_omega_nat)
end

# Integrate period aggregates (A, L) on distribution slice `D_cur` (`n_m × n_e × n_d`)
# under policy `(sol, t_pol)` and optionally push one period forward into `D_next`.
function _dcegm_step_dist!(D_next::Union{Nothing,Array{T,3}},
                           sol::DCEGMSolution{T}, t_pol::Int,
                           D_cur::Array{T,3}, g::Vector{T},
                           Pi::AbstractMatrix{T},
                           vals_buf::Vector{T}, p_buf::Vector{T};
                           work_d::Union{Nothing,Int}=nothing) where {T<:AbstractFloat}
    prob = sol.prob
    n_m, n_e, n_d = size(D_cur)
    states = prob.income_process.states
    D_next !== nothing && fill!(D_next, zero(T))
    A_t = zero(T)
    L_t = zero(T)
    @inbounds for dp in 1:n_d, j in 1:n_e
        ej = T(states[j])
        for i in 1:n_m
            mass = D_cur[i, j, dp]
            mass <= zero(T) && continue
            m = g[i]
            _dcegm_choice_probabilities!(p_buf, vals_buf, sol, t_pol, dp, j, m)
            if work_d !== nothing && 1 <= work_d <= n_d
                L_t += mass * ej * p_buf[work_d]
            end
            for d in 1:n_d
                w = mass * p_buf[d]
                w <= zero(T) && continue
                cval, _ = dcegm_policy(sol, t_pol, d, j, m)
                a = max(m - cval, prob.credit_limit)
                A_t += w * a
                D_next === nothing && continue
                for jp in 1:n_e
                    wj = w * Pi[j, jp]
                    wj <= zero(T) && continue
                    mp = prob.R * a + T(prob.income(d, jp))
                    k, w_lo, w_hi = _young_bracket(g, mp)
                    D_next[k, jp, d] += wj * w_lo
                    D_next[k + 1, jp, d] += wj * w_hi
                end
            end
        end
    end
    return A_t, L_t
end

# Build initial newborn slice `(n_m × n_e × n_d)` for age-1 OLG entry.
function _dcegm_newborn_slice(prob::DCEGMProblem{T}, g::Vector{T}, init, work_d) where {T<:AbstractFloat}
    n_m = length(g)
    n_e = length(prob.income_process.states)
    n_d = length(prob.options)
    D1 = zeros(T, n_m, n_e, n_d)
    init_mat, init_opt = _dcegm_ge_init(prob, g, init, work_d)
    d0 = if init_opt === nothing
        k = findfirst(!, prob.absorbing)
        k === nothing ? 1 : k
    else
        k = findfirst(==(init_opt), prob.options)
        k === nothing ? 1 : k
    end
    if init_mat === nothing
        i0 = cld(n_m, 2)
        for j in 1:n_e
            D1[i0, j, d0] = T(prob.income_process.stationary_dist[j])
        end
    else
        for i in 1:n_m, j in 1:n_e
            D1[i, j, d0] = T(init_mat[i, j])
        end
    end
    s = sum(D1)
    s > zero(T) && (D1 ./= s)
    return D1
end

"""
    dcegm_mit(eq::DCEGMEquilibrium{T}, Z_path::AbstractVector;
              source=eq.solution.prob, labor=:exogenous, reprice_wage=false,
              work_option=:work, grid=nothing, init=:newborn, n_sim=40,
              hh_max_iter=200, hh_tol=1e-8, max_iter=60, tol=1e-5,
              damping=0.4) -> DCEGMTransition{T}

Compute a deterministic perfect-foresight MIT transition path around a
[`DCEGMEquilibrium`](@ref) via backward-policy / forward-distribution shooting.

Given a candidate capital path `K_t` (with `K_1 = eq.K` predetermined by the initial
distribution), household policies are solved **backward** from the terminal steady state
`eq.solution`, and the **actual** cross-sectional distribution (single ergodic distribution
for infinite-horizon models, or the `J`-cohort OLG age distribution for finite-horizon
models) is evolved **forward** period-by-period from `eq.distribution`. Shooting iterates
until `K_{t+1} = A_t` (and `L_t` when `labor === :measured`) converges.

# Arguments
- `eq::DCEGMEquilibrium{T}`: initial stationary general equilibrium (`K_1` is pinned at `eq.K`).
- `Z_path::AbstractVector`: positive aggregate TFP path of length `>= 2`.

# Keyword Arguments
- `source::Union{DCEGMProblem,Function,_CompiledSpec}=eq.solution.prob`: household problem source or `(R, w) -> DCEGMProblem` factory.
- `labor::Symbol=:exogenous`: `:exogenous` holds firm labor at `eq.firm.L`; `:measured` updates selection-adjusted labor endogenously along the path.
- `reprice_wage::Bool=false`: when `true`, updates the household wage income using the period competitive wage `w_t`.
- `work_option::Symbol=:work`: discrete option symbol counted as working when `labor === :measured` or `reprice_wage=true`.
- `grid::Union{Nothing,AbstractVector{<:Real}}=nothing`: optional cash-on-hand histogram grid.
- `init::Union{Symbol,AbstractMatrix{<:Real}}=:newborn`: newborn distribution specification for finite-horizon OLG cohort entry.
- `n_sim::Int=40`: retained for backwards API compatibility.
- `hh_max_iter::Int=200`: retained for backwards API compatibility.
- `hh_tol::Real=1e-8`: retained for backwards API compatibility.
- `max_iter::Int=60`: maximum outer MIT shooting iterations.
- `tol::Real=1e-5`: sup-norm convergence tolerance on the capital (and measured labor) path.
- `damping::Real=0.4`: relaxation weight in `(0, 1]` for safeguarded shooting updates.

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
                   hh_tol::Real=1e-8,
                   max_iter::Int=60,
                   tol::Real=1e-5,
                   damping::Real=0.4) where {T<:AbstractFloat}
    labor in (:exogenous, :measured) || throw(ArgumentError(
        "dcegm_mit: `labor` must be :exogenous or :measured, got :$labor"))
    Z = collect(T, Z_path)
    length(Z) >= 2 || throw(ArgumentError("dcegm_mit: Z_path needs at least 2 points"))
    all(>(zero(T)), Z) || throw(ArgumentError("dcegm_mit: every TFP value must be positive"))
    eq.K > zero(T) || throw(ArgumentError("dcegm_mit: equilibrium capital must be positive"))

    firm = eq.firm
    L_ss = max(labor === :measured ? eq.L : firm.L, T(1e-12))
    probe = _dcegm_source_problem(source, one(T) + eq.r, eq.w; reprice_wage, work_option)
    work_d = findfirst(==(work_option), probe.options)
    n_d = length(probe.options)
    n_e = length(probe.income_process.states)
    Pi = probe.income_process.transition
    finite = probe.n_periods > 0
    J = finite ? probe.n_periods : 1

    g = grid === nothing ? copy(eq.distribution.grid) : collect(T, grid)
    n_m = length(g)

    # Initial cross-sectional distribution entering t = 1 (predetermined at eq).
    D0_inf = Array{T,3}(undef, 0, 0, 0)
    D0_olg = Vector{Array{T,3}}()
    if !finite
        if eq.distribution.n_periods == 1 && eq.distribution.grid == g &&
           size(eq.distribution.dist) == (1, n_m, n_e, n_d)
            D0_inf = copy(eq.distribution.dist[1, :, :, :])
        else
            st0 = _dcegm_stationary_aggregates(eq.solution, g; work_d=work_d)
            D0_inf = copy(st0.dist.dist[1, :, :, :])
        end
    else
        dist_eq = if eq.distribution.n_periods == J && eq.distribution.grid == g &&
                     size(eq.distribution.dist) == (J, n_m, n_e, n_d)
            eq.distribution
        else
            im0, io0 = _dcegm_ge_init(eq.solution.prob, g, init, work_d)
            dcegm_simulate(eq.solution, g; init=im0, init_option=io0, n_periods=J)
        end
        D0_olg = [copy(dist_eq.dist[a, :, :, :]) for a in 1:J]
    end

    Np1 = length(Z)
    K = fill(eq.K, Np1)
    L = fill(L_ss, Np1)
    r = zeros(T, Np1)
    w = zeros(T, Np1)
    A = zeros(T, Np1)
    Y = zeros(T, Np1)
    L_new = fill(L_ss, Np1)

    tol_T = T(tol)
    rel_T = clamp(T(damping), T(0.05), one(T))
    vals_buf = Vector{T}(undef, n_d)
    p_buf = Vector{T}(undef, n_d)
    sols = Vector{DCEGMSolution{T}}(undef, Np1)
    probs = Vector{DCEGMProblem{T}}(undef, Np1)

    function _mit_sweep!(K_cur::Vector{T}, L_cur::Vector{T})
        # 1. Prices and period household problems along the candidate path
        @inbounds for t in 1:Np1
            Kt = max(K_cur[t], T(1e-10))
            Lt = max(L_cur[t], T(1e-12))
            Zt = Z[t]
            r[t] = firm.alpha * Zt * (Kt / Lt)^(firm.alpha - one(T)) - firm.delta
            w[t] = (one(T) - firm.alpha) * Zt * (Kt / Lt)^firm.alpha
            probs[t] = _dcegm_source_problem(source, one(T) + r[t], w[t]; reprice_wage, work_option)
        end

        # 2. Backward perfect-foresight policy sweep from terminal steady state `eq.solution`
        for t in Np1:-1:1
            sol_t = _dcegm_mit_sol_shell(probs[t], J, eq.solution)
            next_sol = t == Np1 ? eq.solution : sols[t + 1]
            if !finite
                _dcegm_backward_from!(sol_t, 1, next_sol, 1, Pi)
            else
                for a in (J - 1):-1:1
                    _dcegm_backward_from!(sol_t, a, next_sol, a + 1, Pi)
                end
            end
            sols[t] = sol_t
        end

        # 3. Forward cross-sectional distribution evolution from actual t = 1 distribution
        if !finite
            D_cur = copy(D0_inf)
            D_next = zeros(T, n_m, n_e, n_d)
            for t in 1:Np1
                At, Lt = _dcegm_step_dist!(t < Np1 ? D_next : nothing,
                                           sols[t], 1, D_cur, g, Pi, vals_buf, p_buf;
                                           work_d=work_d)
                A[t] = At
                L_new[t] = labor === :measured ? max(Lt, T(1e-12)) : firm.L
                if t < Np1
                    D_cur, D_next = D_next, D_cur
                end
            end
        else
            D_age = [copy(D0_olg[a]) for a in 1:J]
            D_next_age = [zeros(T, n_m, n_e, n_d) for _ in 1:J]
            inv_J = one(T) / T(J)
            for t in 1:Np1
                At_sum = zero(T)
                Lt_sum = zero(T)
                for a in 1:J
                    dst = (t < Np1 && a < J) ? D_next_age[a + 1] : nothing
                    Aa, La = _dcegm_step_dist!(dst, sols[t], a, D_age[a], g, Pi,
                                               vals_buf, p_buf; work_d=work_d)
                    At_sum += Aa
                    Lt_sum += La
                end
                A[t] = At_sum * inv_J
                L_new[t] = labor === :measured ? max(Lt_sum * inv_J, T(1e-12)) : firm.L
                if t < Np1
                    D_next_age[1] = reprice_wage ?
                        _dcegm_newborn_slice(probs[t + 1], g, init, work_d) :
                        copy(D0_olg[1])
                    D_age, D_next_age = D_next_age, D_age
                end
            end
        end

        @inbounds for t in 1:Np1
            Kt = max(K_cur[t], T(1e-10))
            Lt = max(L_cur[t], T(1e-12))
            Y[t] = Z[t] * Kt^firm.alpha * Lt^(one(T) - firm.alpha)
        end
    end

    # Outer shooting loop with safeguarded Anderson acceleration + adaptive damping
    aa_m = 4
    aa_hist = Vector{Vector{T}}()
    aa_res = Vector{Vector{T}}()
    prev_diff = T(Inf)
    best_diff = T(Inf)
    best_K = copy(K)
    best_L = copy(L)
    rel_cur = rel_T
    shoot_converged = false
    updated_after_sweep = true
    n_k_free = Np1 - 1
    meas_L = labor === :measured
    n_vec = meas_L ? (n_k_free + Np1) : n_k_free

    for _ in 1:max_iter
        _mit_sweep!(K, L)
        diff = zero(T)
        @inbounds for t in 2:Np1
            dk = abs(max(A[t - 1], T(1e-10)) - K[t])
            dk > diff && (diff = dk)
        end
        if meas_L
            @inbounds for t in 1:Np1
                dl = abs(L_new[t] - L[t])
                dl > diff && (diff = dl)
            end
        end

        if diff < best_diff
            best_diff = diff
            copyto!(best_K, K)
            copyto!(best_L, L)
        end

        if diff < tol_T
            shoot_converged = true
            updated_after_sweep = false
            break
        end

        if diff > prev_diff
            if !isempty(aa_hist)
                empty!(aa_hist); empty!(aa_res)
            end
            rel_cur = max(rel_cur * T(0.75), T(0.05))
        end
        prev_diff = diff

        x_cur = Vector{T}(undef, n_vec)
        r_cur = Vector{T}(undef, n_vec)
        @inbounds for t in 1:n_k_free
            x_cur[t] = K[t + 1]
            r_cur[t] = rel_cur * (max(A[t], T(1e-10)) - K[t + 1])
        end
        if meas_L
            @inbounds for t in 1:Np1
                x_cur[n_k_free + t] = L[t]
                r_cur[n_k_free + t] = rel_cur * (L_new[t] - L[t])
            end
        end

        push!(aa_hist, x_cur)
        push!(aa_res, r_cur)
        if length(aa_hist) > aa_m + 1
            popfirst!(aa_hist); popfirst!(aa_res)
        end

        x_cand = _anderson_accelerate(aa_hist, aa_res, aa_m)
        k_floor = max(T(1e-8), T(0.05) * eq.K)
        k_ceil = T(10) * eq.K
        use_aa = all(isfinite, x_cand) &&
                 all(i -> k_floor < x_cand[i] < k_ceil, 1:n_k_free) &&
                 (!meas_L || all(i -> T(1e-8) < x_cand[n_k_free + i] < T(10) * max(L_ss, one(T)), 1:Np1)) &&
                 maximum(abs.(x_cand .- x_cur); init=zero(T)) <= T(10) * max(diff, T(1e-6))

        if use_aa
            @inbounds for t in 2:Np1
                K[t] = x_cand[t - 1]
            end
            if meas_L
                @inbounds for t in 1:Np1
                    L[t] = x_cand[n_k_free + t]
                end
            end
        else
            empty!(aa_hist); empty!(aa_res)
            @inbounds for t in 2:Np1
                K[t] = max(k_floor, x_cur[t - 1] + r_cur[t - 1])
            end
            if meas_L
                @inbounds for t in 1:Np1
                    L[t] = max(T(1e-12), x_cur[n_k_free + t] + r_cur[n_k_free + t])
                end
            end
        end
        updated_after_sweep = true
    end

    if updated_after_sweep
        copyto!(K, best_K)
        copyto!(L, best_L)
        _mit_sweep!(K, L)
    end

    ok = shoot_converged && all(isfinite, K) && all(isfinite, r) && all(isfinite, A)
    return DCEGMTransition{T}(Z, K, r, w, A, Y, eq, :mit, ok)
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
