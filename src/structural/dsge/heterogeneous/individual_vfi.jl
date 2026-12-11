# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Value Function Iteration (VFI) solver with Howard improvement steps for
heterogeneous agent models.

A fallback solver for cases where the Endogenous Grid Method (EGM) does not
apply (e.g., non-convex problems, discrete choices, adjustment costs with
non-invertible first-order conditions).

# References
- Howard, R. A. (1960). *Dynamic Programming and Markov Processes*. MIT Press.
- Ljungqvist, L., & Sargent, T. J. (2018). *Recursive Macroeconomic Theory*
  (4th ed.). MIT Press, Ch. 4.
"""

# =============================================================================
# Period reward for one-asset VFI (exogenous labor, GHH, or separable)
# =============================================================================

"""
    _vfi_flow(ip, prices, a, e, a_prime) → (u_flow, c)

Period payoff and actual consumption of choosing `a'` at state `(a, e)`.
Returns `u_flow = -Inf` when the choice is infeasible.

- No labor: `u(c)` with `c = budget(a,e) − a'`.
- GHH: the Bellman is in the composite `x = c − v(n)`; `n` depends only on `w e`.
- Separable: hours come from the intratemporal FOC given `c`; `u_flow = u(c) − v(n)`.
"""
function _vfi_flow(ip::IndividualProblem{T}, prices::Dict{Symbol,T},
                   a::T, e::T, a_prime::T) where {T<:AbstractFloat}
    ls = ip.labor
    if ls === nothing
        c = ip.budget_fn(a, e, prices) - a_prime
        c <= zero(T) && return (T(-Inf), c)
        return (ip.utility(c), c)
    end
    w = prices[:w]
    b0 = ip.budget_fn(zero(T), e, prices)
    R = ip.budget_fn(one(T), e, prices) - b0
    we = w * e
    if ls.kind === :ghh
        ytil, _, d = _ghh_net_income(ls, we)
        x = R * a + (b0 - we) + ytil - a_prime
        x <= zero(T) && return (T(-Inf), x)
        return (ip.utility(x), x + d)
    end
    net = b0 - we
    c = _solve_constrained_c(ls, ip.utility_prime, a, 1, T[R], T[net], w, e, a_prime)
    n = labor_supply(ls, we, ip.utility_prime(max(c, T(1e-12))))
    if c <= zero(T) || !isfinite(c)
        return (T(-Inf), c)
    end
    return (ip.utility(c) - _labor_disutility(ls, n), c)
end

"""
    _golden_argmax(f, lo, hi; max_iter=50, tol) → (x, f(x))

Maximize a scalar `f` on `[lo, hi]` by golden-section search. `f` may return
`-Inf` for infeasible points; the search retreats from them.
"""
function _golden_argmax(f, lo::T, hi::T; max_iter::Int=50,
                        tol::T=sqrt(eps(T))) where {T<:AbstractFloat}
    lo >= hi && return (lo, f(lo))
    φ = (sqrt(T(5)) - one(T)) / T(2)
    a, b = lo, hi
    c = b - φ * (b - a)
    d = a + φ * (b - a)
    fc, fd = f(c), f(d)
    for _ in 1:max_iter
        (b - a) <= tol * max(one(T), abs(a), abs(b)) && break
        if fc < fd
            a = c
            c = d
            fc = fd
            d = a + φ * (b - a)
            fd = f(d)
        else
            b = d
            d = c
            fd = fc
            c = b - φ * (b - a)
            fc = f(c)
        end
    end
    return fc >= fd ? (c, fc) : (d, fd)
end

"""
    _vfi_a_hi(ip, prices, a, e, a_min, a_max) → T

Largest feasible end-of-period asset (just inside the resource constraint).
"""
function _vfi_a_hi(ip::IndividualProblem{T}, prices::Dict{Symbol,T},
                   a::T, e::T, a_min::T, a_max::T) where {T<:AbstractFloat}
    ls = ip.labor
    if ls === nothing
        return min(a_max, ip.budget_fn(a, e, prices) - T(1e-12))
    end
    w = prices[:w]
    b0 = ip.budget_fn(zero(T), e, prices)
    R = ip.budget_fn(one(T), e, prices) - b0
    we = w * e
    if ls.kind === :ghh
        ytil, _, _ = _ghh_net_income(ls, we)
        return min(a_max, R * a + (b0 - we) + ytil - T(1e-12))
    end
    ncap = isfinite(ls.n_max) ? ls.n_max : T(1e3)
    return min(a_max, R * a + (b0 - we) + we * ncap - T(1e-12))
end

"""
    _hh_a_policy(ip, grid, income, prices; hh_solver=:egm, kwargs...) → Matrix

One-asset savings policy from EGM or VFI. Shared by the HA steady state and the
Reiter/Winberry price finite differences so `hh_solver=:vfi` is consistent.
"""
function _hh_a_policy(ip::IndividualProblem{T}, grid::HAGrid{T},
                      income::IncomeProcess{T}, prices::Dict{Symbol,T};
                      hh_solver::Symbol=:egm, kwargs...) where {T<:AbstractFloat}
    if hh_solver === :vfi
        _, _, a_pol, _ = _vfi_solve(ip, grid, income, prices; kwargs...)
        return a_pol
    elseif hh_solver === :egm
        _, a_pol, _ = _egm_solve(ip, grid, income, prices; kwargs...)
        return a_pol
    end
    throw(ArgumentError("_hh_a_policy: hh_solver must be :egm or :vfi, got :$hh_solver"))
end

# =============================================================================
# One-asset VFI with Howard improvement
# =============================================================================

"""
    _vfi_solve(ip, grid, income, prices; max_iter=1000, tol=1e-8, howard_steps=20,
               monotone=false, init_value=nothing, init_policy=nothing)
        -> (V, c_policy, a_policy, converged)

Solve a one-asset household savings problem via Value Function Iteration with
Howard (1960) policy-evaluation acceleration.

Returns `N_a x N_e` value function, consumption policy, and savings policy
matrices on the exogenous asset grid.

# Algorithm
1. Initialize value function: `V[i,j] = u(coh * 0.5) / (1 - beta)`.
2. Each iteration:
   a. **Maximize**: discrete search over the savings grid (global by default so
      non-convex payoffs, discrete choices, and adjustment costs never miss a
      downward jump; opt-in monotonicity pruning via `monotone=true`), then
      golden-section refine between neighboring nodes so `a'` is continuous.
      Continuation is linearly interpolated. Labor (GHH composite or separable
      hours) enters through [`_vfi_flow`](@ref).
   b. **Howard steps**: Precompute flow utility and interpolation brackets once
      for the fixed continuous policy, then iterate `V` forward `howard_steps`
      times via BLAS `EV = V * Pi'`.
3. Convergence: `max|V_new - V_old| < tol`.
4. Return value function, consumption policy, and savings policy.

# Arguments
- `ip::IndividualProblem{T}` — household problem specification
- `grid::HAGrid{T}` — asset grid (one-dimensional)
- `income::IncomeProcess{T}` — idiosyncratic income Markov chain
- `prices::Dict{Symbol,T}` — price vector (must contain `:r` and `:w`)
- `max_iter::Int` — maximum number of VFI iterations (default 1000)
- `tol::T` — convergence tolerance on the sup-norm of value function changes (default 1e-8)
- `howard_steps::Int` — number of Howard policy-evaluation steps per iteration (default 20)
- `monotone::Bool` — restrict discrete scan to `a'(a_i) >= a'(a_{i-1})` (default `false`; set `true` only on known convex/monotone problems)
"""
function _vfi_solve(ip::IndividualProblem{T}, grid::HAGrid{T},
                     income::IncomeProcess{T}, prices::Dict{Symbol,T};
                     max_iter::Int=1000, tol::T=T(1e-8),
                     howard_steps::Int=20,
                     monotone::Bool=false,
                     init_value::Union{Nothing,AbstractMatrix{T}}=nothing,
                     init_policy::Union{Nothing,AbstractMatrix{T}}=nothing) where {T<:AbstractFloat}
    ip.n_asset_dims == 1 || throw(ArgumentError(
        "VFI solver: one-asset VFI requires n_asset_dims == 1, got $(ip.n_asset_dims) — use the two-asset VFI solver for 2-asset models."))
    grid.n_dims == 1 || throw(ArgumentError(
        "VFI solver: one-asset VFI requires a 1-D grid, got grid.n_dims = $(grid.n_dims) — pass a 1-D HAGrid."))

    a_grid = grid.grids[1]
    n_a = length(a_grid)
    n_e = length(income.states)
    a_min = ip.borrowing_constraint[1]

    beta = ip.beta
    u = ip.utility
    Pi = income.transition   # n_e x n_e, row-stochastic
    e_vals = income.states

    # Pre-compute cash-on-hand for every (asset, income) pair
    coh = zeros(T, n_a, n_e)
    for j in 1:n_e
        for i in 1:n_a
            coh[i, j] = ip.budget_fn(a_grid[i], e_vals[j], prices)
        end
    end

    # Initialize value function: V[i,j] = u(max(coh, tiny) * 0.5) / (1 - beta)
    # Clamp cash-on-hand to a small positive value for initialization so that
    # log-utility never produces -Inf (which would poison expected values).
    V = zeros(T, n_a, n_e)
    if init_value !== nothing && size(init_value) == (n_a, n_e)
        copyto!(V, init_value)
    else
        for j in 1:n_e
            for i in 1:n_a
                c_init = max(coh[i, j] * T(0.5), T(1e-10))
                V[i, j] = u(c_init) / (one(T) - beta)
            end
        end
    end

    # Pre-compute expected continuation value: EV[i, j] = sum_jp Pi[j, jp] * V[i, jp]
    EV = zeros(T, n_a, n_e)

    # Discrete index (monotone grid scan) plus continuous a' (local refine)
    pol_idx = ones(Int, n_a, n_e)
    a_choice = fill(a_grid[1], n_a, n_e)
    if init_policy !== nothing && size(init_policy) == (n_a, n_e)
        for j in 1:n_e
            for i in 1:n_a
                ap = init_policy[i, j]
                k = searchsortedfirst(a_grid, ap)
                pol_idx[i, j] = clamp(k, 1, n_a)
                a_choice[i, j] = clamp(ap, a_min, a_grid[end])
            end
        end
    end

    # Buffers
    V_new = zeros(T, n_a, n_e)
    u_howard = zeros(T, n_a, n_e)
    idx_howard = ones(Int, n_a, n_e)
    wgt_howard = zeros(T, n_a, n_e)
    Pi_t = Matrix{T}(Pi')
    converged = false
    final_iter = 0

    for iter in 1:max_iter
        final_iter = iter
        # Compute expected continuation value: EV = V * Pi' (BLAS GEMM; #1059)
        mul!(EV, V, Pi_t)

        # ── Maximization step ─────────────────────────────────────────────
        _parallel_for(n_e; greedy=true) do j
            ev_j = view(EV, :, j)
            for i in 1:n_a
                best_val = T(-Inf)
                best_idx = 1
                a_i = a_grid[i]
                e_j = e_vals[j]
                hi_feas = _vfi_a_hi(ip, prices, a_i, e_j, a_min, a_grid[end])

                # Monotonicity pruning is opt-in (`monotone=true`) so non-convex
                # problems, discrete choices, and adjustment costs always run a full
                # global scan (#1060).
                lo = (monotone && i > 1) ? pol_idx[i-1, j] : 1
                for k in lo:n_a
                    u_flow, _ = _vfi_flow(ip, prices, a_i, e_j, a_grid[k])
                    if !isfinite(u_flow)
                        # Remaining larger a' are even less feasible when resources
                        # do not rise with a' (the usual case).
                        ls = ip.labor
                        (ls === nothing || ls.kind === :ghh) && break
                        continue
                    end
                    val = u_flow + beta * EV[k, j]
                    if val > best_val
                        best_val = val
                        best_idx = k
                    end
                end

                if best_val == T(-Inf)
                    best_idx = 1
                    u_fb, _ = _vfi_flow(ip, prices, a_i, e_j, a_grid[1])
                    best_val = (isfinite(u_fb) ? u_fb : u(T(1e-10))) + beta * EV[1, j]
                    a_star = a_grid[1]
                else
                    lo_r = best_idx > 1 ? a_grid[best_idx - 1] : a_grid[1]
                    hi_r = best_idx < n_a ? a_grid[best_idx + 1] : a_grid[n_a]
                    hi_r = min(hi_r, max(hi_feas, lo_r))
                    lo_r = min(lo_r, hi_r)
                    a_star = a_grid[best_idx]
                    if hi_r > lo_r + T(1e-14)
                        f = let ip=ip, prices=prices, a_i=a_i, e_j=e_j,
                                ev_j=ev_j, beta=beta, a_grid=a_grid
                            ap -> begin
                                uf, _ = _vfi_flow(ip, prices, a_i, e_j, ap)
                                isfinite(uf) ? uf + beta * _linear_interp(a_grid, ev_j, ap) :
                                    T(-Inf)
                            end
                        end
                        ap_r, val_r = _golden_argmax(f, lo_r, hi_r)
                        if isfinite(val_r) && val_r >= best_val
                            a_star = ap_r
                            best_val = val_r
                        end
                    end
                end

                V_new[i, j] = best_val
                pol_idx[i, j] = best_idx
                a_choice[i, j] = a_star
            end
        end

        # ── Howard improvement steps (#1059) ──────────────────────────────
        # Precompute flow utility and linear-interpolation brackets ONCE for the
        # fixed continuous policy before iterating V forward `howard_steps` times.
        if howard_steps > 0
            _parallel_for(n_e) do j
                e_j = e_vals[j]
                @inbounds for i in 1:n_a
                    ap = a_choice[i, j]
                    uf, _ = _vfi_flow(ip, prices, a_grid[i], e_j, ap)
                    u_howard[i, j] = isfinite(uf) ? uf : u(T(1e-10))
                    if ap <= a_grid[1]
                        idx_howard[i, j] = 1
                        wgt_howard[i, j] = zero(T)
                    elseif ap >= a_grid[n_a]
                        idx_howard[i, j] = max(n_a - 1, 1)
                        wgt_howard[i, j] = n_a > 1 ? one(T) : zero(T)
                    else
                        k = clamp(searchsortedlast(a_grid, ap), 1, max(n_a - 1, 1))
                        idx_howard[i, j] = k
                        den = a_grid[k + 1] - a_grid[k]
                        wgt_howard[i, j] = den > zero(T) ? (ap - a_grid[k]) / den : zero(T)
                    end
                end
            end

            for _h in 1:howard_steps
                mul!(EV, V_new, Pi_t)
                _parallel_for(n_e) do j
                    @inbounds for i in 1:n_a
                        k = idx_howard[i, j]
                        w = wgt_howard[i, j]
                        ev_ap = n_a > 1 ? ((one(T) - w) * EV[k, j] + w * EV[k + 1, j]) : EV[1, j]
                        V_new[i, j] = u_howard[i, j] + beta * ev_ap
                    end
                end
            end
        end

        # ── Convergence check ─────────────────────────────────────────────
        max_diff = zero(T)
        for j in 1:n_e
            for i in 1:n_a
                diff = abs(V_new[i, j] - V[i, j])
                if !isfinite(diff)
                    max_diff = T(Inf)
                    break
                elseif diff > max_diff
                    max_diff = diff
                end
            end
            max_diff == T(Inf) && break
        end

        copyto!(V, V_new)

        if isfinite(max_diff) && max_diff < tol
            converged = true
            break
        end
    end
    if !converged
        @warn "individual VFI did not converge after $max_iter iterations (tol = $tol)"
    end

    # ── Extract policies ──────────────────────────────────────────────────
    c_policy = zeros(T, n_a, n_e)
    a_policy = copy(a_choice)
    for j in 1:n_e
        for i in 1:n_a
            _, c = _vfi_flow(ip, prices, a_grid[i], e_vals[j], a_choice[i, j])
            c_policy[i, j] = isfinite(c) ? max(c, T(1e-10)) : T(1e-10)
        end
    end

    return V, c_policy, a_policy, converged
end

"""
    _policy_value_fn(c_pol, a_pol, ip, grid, income; max_iter=200, tol=1e-8) -> Matrix

Howard policy evaluation of a given one-asset household policy. Used to fill
`HASteadyState.value_fn` after EGM, which does not iterate a value function.
"""
function _policy_value_fn(c_pol::AbstractMatrix{T}, a_pol::AbstractMatrix{T},
                          ip::IndividualProblem{T}, grid::HAGrid{T},
                          income::IncomeProcess{T};
                          max_iter::Int=200, tol::T=T(1e-8)) where {T<:AbstractFloat}
    a_grid = grid.grids[1]
    n_a = length(a_grid)
    n_e = length(income.states)
    beta = ip.beta
    u = ip.utility
    Pi_t = Matrix{T}(income.transition')

    u_pol = zeros(T, n_a, n_e)
    idx_pol = ones(Int, n_a, n_e)
    wgt_pol = zeros(T, n_a, n_e)
    V = zeros(T, n_a, n_e)
    inv_1mb = inv(one(T) - beta)
    @inbounds for j in 1:n_e
        for i in 1:n_a
            uf = u(max(c_pol[i, j], T(1e-10)))
            u_pol[i, j] = uf
            V[i, j] = uf * inv_1mb
            ap = a_pol[i, j]
            if ap <= a_grid[1]
                idx_pol[i, j] = 1
                wgt_pol[i, j] = zero(T)
            elseif ap >= a_grid[n_a]
                idx_pol[i, j] = max(n_a - 1, 1)
                wgt_pol[i, j] = n_a > 1 ? one(T) : zero(T)
            else
                k = clamp(searchsortedlast(a_grid, ap), 1, max(n_a - 1, 1))
                idx_pol[i, j] = k
                den = a_grid[k + 1] - a_grid[k]
                wgt_pol[i, j] = den > zero(T) ? (ap - a_grid[k]) / den : zero(T)
            end
        end
    end
    EV = zeros(T, n_a, n_e)
    V_new = similar(V)
    for _ in 1:max_iter
        mul!(EV, V, Pi_t)
        max_diff = zero(T)
        @inbounds for j in 1:n_e
            for i in 1:n_a
                k = idx_pol[i, j]
                w = wgt_pol[i, j]
                ev = n_a > 1 ? ((one(T) - w) * EV[k, j] + w * EV[k + 1, j]) : EV[1, j]
                V_new[i, j] = u_pol[i, j] + beta * ev
                d = abs(V_new[i, j] - V[i, j])
                if !isfinite(d)
                    max_diff = T(Inf)
                elseif d > max_diff
                    max_diff = d
                end
            end
        end
        copyto!(V, V_new)
        max_diff < tol && break
    end
    return V
end

# =============================================================================
# Two-asset VFI (grid search over a' and b')
# =============================================================================

"""
    _two_asset_vfi_solve(ip, grid, income, prices; max_iter=200, tol=1e-6,
                         howard_steps=10) → Dict{Symbol,Array}

Bellman VFI on the joint liquid/illiquid state `(b, a, e)`, nested the same
way as [`_two_asset_egm_solve`](@ref): the illiquid deposit `a'` is searched
on the grid; for each candidate the liquid choice `b'` is a continuous
golden-section max of `u(c) + β E[V(b', a', e')]` with linearly interpolated
continuation. Intended as a convex-problem cross-check of nested EGM, not as
a production GE solver.

Returns the same `Dict` keys as `_two_asset_egm_solve`: `:consumption`,
`:liquid_savings`, `:deposit`, `:value`, `:converged`, `:iterations`,
`:bellman_residual`.
"""
function _two_asset_vfi_solve(ip::IndividualProblem{T}, grid::HAGrid{T},
                              income::IncomeProcess{T}, prices::Dict{Symbol,T};
                              max_iter::Int=200, tol::T=T(1e-6),
                              howard_steps::Int=10,
                              init_value::Union{Nothing,AbstractArray{T,3}}=nothing) where {T<:AbstractFloat}
    ip.n_asset_dims == 2 || throw(ArgumentError(
        "two-asset VFI solver: requires n_asset_dims == 2, got $(ip.n_asset_dims) — use the one-asset VFI solver for 1-asset models."))
    grid.n_dims == 2 || throw(ArgumentError(
        "two-asset VFI solver: requires a 2-D grid, got grid.n_dims = $(grid.n_dims) — pass a 2-D HAGrid."))

    b_grid = grid.grids[1]
    a_grid = grid.grids[2]
    n_b = length(b_grid)
    n_a = length(a_grid)
    n_e = length(income.states)
    beta = ip.beta
    u = ip.utility
    Pi = income.transition
    e_vals = income.states
    b_min = ip.borrowing_constraint[1]
    r_a = get(prices, :r_a, prices[:r])
    adj_cost = isnothing(ip.adjustment_cost) ? (d, a) -> zero(T) : ip.adjustment_cost
    budget_fn = ip.budget_fn
    NEG = T(-1e20)

    d_tab = zeros(T, n_a, n_a)
    chi_tab = zeros(T, n_a, n_a)
    for ia in 1:n_a, iap in 1:n_a
        dv = a_grid[iap] - (one(T) + r_a) * a_grid[ia]
        d_tab[iap, ia] = dv
        chi_tab[iap, ia] = adj_cost(dv, a_grid[ia])
    end

    V = zeros(T, n_b, n_a, n_e)
    c_opt = zeros(T, n_b, n_a, n_e)
    b_opt = zeros(T, n_b, n_a, n_e)
    iap_opt = ones(Int, n_b, n_a, n_e)
    for je in 1:n_e, ia in 1:n_a, ib in 1:n_b
        coh = budget_fn(b_grid[ib], a_grid[ia], e_vals[je], prices)
        c0 = max(coh * T(0.5), T(1e-8))
        c_opt[ib, ia, je] = c0
        b_opt[ib, ia, je] = b_grid[ib]
        V[ib, ia, je] = u(c0) / (one(T) - beta)
    end
    if init_value !== nothing && size(init_value) == (n_b, n_a, n_e)
        copyto!(V, init_value)
    end

    EV = zeros(T, n_b, n_a, n_e)
    V_new = zeros(T, n_b, n_a, n_e)
    u_howard2 = zeros(T, n_b, n_a, n_e)
    kb_howard2 = ones(Int, n_b, n_a, n_e)
    wb_howard2 = zeros(T, n_b, n_a, n_e)
    Pi_t = Matrix{T}(Pi')
    n_ba = n_b * n_a
    converged = false
    final_iter = 0
    final_resid = T(Inf)

    for iter in 1:max_iter
        final_iter = iter
        mul!(reshape(EV, n_ba, n_e), reshape(V, n_ba, n_e), Pi_t)

        n_ae = n_a * n_e
        _parallel_for(n_ae; greedy=true) do idx
            je = (idx - 1) ÷ n_a + 1
            ia = (idx - 1) % n_a + 1
            e_val = e_vals[je]
            a_val = a_grid[ia]
            for ib in 1:n_b
                coh = budget_fn(b_grid[ib], a_val, e_val, prices)
                best = NEG
                best_iap = 1
                best_c = T(1e-8)
                best_bp = b_min
                for iap in 1:n_a
                    cost = d_tab[iap, ia] + chi_tab[iap, ia]
                    hi = min(b_grid[end], coh - cost - T(1e-12))
                    hi < b_min && continue
                    evcol = view(EV, :, iap, je)
                    f = let u=u, coh=coh, cost=cost, beta=beta, b_grid=b_grid, evcol=evcol
                        bp -> begin
                            c = coh - bp - cost
                            c <= zero(T) && return T(-Inf)
                            u(c) + beta * _linear_interp(b_grid, evcol, bp)
                        end
                    end
                    bp_star, val = _golden_argmax(f, b_min, hi)
                    if isfinite(val) && val > best
                        best = val
                        best_iap = iap
                        best_bp = bp_star
                        best_c = coh - bp_star - cost
                    end
                end
                if best == NEG
                    # Infeasible fallback: pick lowest total deposit+adjustment cost
                    # node (respecting chi_tab and b_min instead of assuming ia is free; #1060)
                    best_iap = ia
                    min_cost = d_tab[ia, ia] + chi_tab[ia, ia]
                    for iap in 1:n_a
                        ctry = d_tab[iap, ia] + chi_tab[iap, ia]
                        if ctry < min_cost
                            min_cost = ctry
                            best_iap = iap
                        end
                    end
                    best_bp = clamp(b_min, b_grid[1], b_grid[end])
                    best_c = max(coh - best_bp - min_cost, T(1e-10))
                    best = u(best_c) + beta * _linear_interp(b_grid, view(EV, :, best_iap, je), best_bp)
                end
                V_new[ib, ia, je] = best
                iap_opt[ib, ia, je] = best_iap
                b_opt[ib, ia, je] = best_bp
                c_opt[ib, ia, je] = best_c
            end
        end

        if howard_steps > 0
            # Precompute flow utility and liquid-grid interpolation brackets once (#1059)
            _parallel_for(n_ae) do idx
                je = (idx - 1) ÷ n_a + 1
                ia = (idx - 1) % n_a + 1
                @inbounds for ib in 1:n_b
                    u_howard2[ib, ia, je] = u(max(c_opt[ib, ia, je], T(1e-10)))
                    bp = b_opt[ib, ia, je]
                    if bp <= b_grid[1]
                        kb_howard2[ib, ia, je] = 1
                        wb_howard2[ib, ia, je] = zero(T)
                    elseif bp >= b_grid[n_b]
                        kb_howard2[ib, ia, je] = max(n_b - 1, 1)
                        wb_howard2[ib, ia, je] = n_b > 1 ? one(T) : zero(T)
                    else
                        k = clamp(searchsortedlast(b_grid, bp), 1, max(n_b - 1, 1))
                        kb_howard2[ib, ia, je] = k
                        den = b_grid[k + 1] - b_grid[k]
                        wb_howard2[ib, ia, je] = den > zero(T) ? (bp - b_grid[k]) / den : zero(T)
                    end
                end
            end
            for _h in 1:howard_steps
                mul!(reshape(EV, n_ba, n_e), reshape(V_new, n_ba, n_e), Pi_t)
                _parallel_for(n_ae) do idx
                    je = (idx - 1) ÷ n_a + 1
                    ia = (idx - 1) % n_a + 1
                    @inbounds for ib in 1:n_b
                        iap = iap_opt[ib, ia, je]
                        k = kb_howard2[ib, ia, je]
                        w = wb_howard2[ib, ia, je]
                        ev_bp = n_b > 1 ? ((one(T) - w) * EV[k, iap, je] + w * EV[k + 1, iap, je]) : EV[1, iap, je]
                        V_new[ib, ia, je] = u_howard2[ib, ia, je] + beta * ev_bp
                    end
                end
            end
        end

        max_diff = zero(T)
        @inbounds for i in eachindex(V)
            d = abs(V_new[i] - V[i])
            if !isfinite(d)
                max_diff = T(Inf)
                break
            elseif d > max_diff
                max_diff = d
            end
        end
        final_resid = max_diff
        copyto!(V, V_new)
        if isfinite(max_diff) && max_diff < tol
            converged = true
            break
        end
    end
    if !converged
        @warn "two-asset VFI did not converge after $max_iter iterations (tol = $tol)"
    end

    d_opt = zeros(T, n_b, n_a, n_e)
    for je in 1:n_e, ia in 1:n_a, ib in 1:n_b
        d_opt[ib, ia, je] = d_tab[iap_opt[ib, ia, je], ia]
    end
    return Dict{Symbol,Array{T}}(
        :consumption => c_opt,
        :liquid_savings => b_opt,
        :deposit => d_opt,
        :value => V,
        :converged => T[converged ? one(T) : zero(T)],
        :iterations => T[final_iter],
        :bellman_residual => T[final_resid],
    )
end
