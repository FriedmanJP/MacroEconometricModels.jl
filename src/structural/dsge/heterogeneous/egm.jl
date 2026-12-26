# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Endogenous Grid Method (EGM) solvers for heterogeneous agent models.

Implements Carroll (2006) one-asset EGM and a simplified nested EGM for
two-asset models.

# References
- Carroll, C. D. (2006). The method of endogenous gridpoints for solving
  dynamic stochastic optimization problems. *Economics Letters*, 91(3), 312–320.
"""

# =============================================================================
# Interpolation utilities
# =============================================================================

"""
    _linear_interp(x, y, xi) → yi

One-dimensional linear interpolation with flat extrapolation.

Given sorted knots `x` and values `y`, evaluate at query point `xi`.
For `xi` outside the range of `x`, returns `y[1]` or `y[end]` (flat).
"""
function _linear_interp(x::AbstractVector{T}, y::AbstractVector{T}, xi::T) where {T<:AbstractFloat}
    n = length(x)
    n == length(y) || throw(DimensionMismatch(
        "interpolation: knot vector x (length $n) and value vector y (length $(length(y))) must have equal length — pass matching vectors."))
    n >= 2 || throw(ArgumentError(
        "interpolation: need at least 2 grid knots, got $n — increase grid size to ≥ 2."))

    # Flat extrapolation below
    if xi <= x[1]
        return y[1]
    end
    # Flat extrapolation above
    if xi >= x[end]
        return y[end]
    end

    # Find interval: x[k] <= xi < x[k+1]
    k = searchsortedfirst(x, xi) - 1
    k = clamp(k, 1, n - 1)

    # Linear interpolation
    t = (xi - x[k]) / (x[k+1] - x[k])
    return y[k] + t * (y[k+1] - y[k])
end

"""
    _bilinear_interp(x1, x2, z, xi1, xi2) → zi

Two-dimensional bilinear interpolation with flat extrapolation.

Given sorted knots `x1` (length n1) and `x2` (length n2), and values
`z` (n1 × n2 matrix), evaluate at query point `(xi1, xi2)`.
"""
function _bilinear_interp(x1::AbstractVector{T}, x2::AbstractVector{T},
                           z::AbstractMatrix{T}, xi1::T, xi2::T) where {T<:AbstractFloat}
    n1 = length(x1)
    n2 = length(x2)
    size(z) == (n1, n2) || throw(DimensionMismatch(
        "bilinear interpolation: value matrix z has size $(size(z)), expected ($n1, $n2) matching grid lengths — align grid dimensions."))

    # Clamp query points to grid range
    xi1_c = clamp(xi1, x1[1], x1[end])
    xi2_c = clamp(xi2, x2[1], x2[end])

    # Find intervals
    k1 = searchsortedfirst(x1, xi1_c) - 1
    k1 = clamp(k1, 1, n1 - 1)
    k2 = searchsortedfirst(x2, xi2_c) - 1
    k2 = clamp(k2, 1, n2 - 1)

    # Weights
    t1 = (xi1_c - x1[k1]) / (x1[k1+1] - x1[k1])
    t2 = (xi2_c - x2[k2]) / (x2[k2+1] - x2[k2])

    # Bilinear combination
    return (one(T) - t1) * (one(T) - t2) * z[k1, k2] +
           t1 * (one(T) - t2) * z[k1+1, k2] +
           (one(T) - t1) * t2 * z[k1, k2+1] +
           t1 * t2 * z[k1+1, k2+1]
end

# =============================================================================
# One-asset EGM (Carroll 2006)
# =============================================================================

"""
    _solve_constrained_c(ls, u_prime, a, j, gross_R, net_inc, w, e, a_min) → c

Consumption of a borrowing-constrained household under **separable** preferences
with endogenous labor. The household saves `a_min`, so consumption solves the
budget identity

    c + a_min = R·a + offset + w·e·n(c),    n(c) = (w·e·u'(c)/ψ)^φ

Hours fall as consumption rises (`u'` is decreasing), so
`g(c) = c + a_min − R·a − offset − w·e·n(c)` is strictly increasing: the root is
unique and bisection cannot miss it. This is the one place the intratemporal and
intertemporal conditions genuinely couple — on the unconstrained branch the Euler
inversion delivers `c` first, and hours follow in closed form.
"""
function _solve_constrained_c(ls::LaborSupply{T}, u_prime::F, a::T, j::Int,
                              gross_R::Vector{T}, net_inc::Vector{T}, w::T,
                              e::T, a_min::T) where {T<:AbstractFloat, F}
    we = w * e
    base = gross_R[j] * a + net_inc[j] - a_min
    g(c) = c - base - we * labor_supply(ls, we, u_prime(c))

    lo = T(1e-12)
    g(lo) >= zero(T) && return lo          # already non-negative at the floor
    hi = max(base, one(T))
    for _ in 1:60
        g(hi) >= zero(T) && break
        hi *= T(2)
    end
    g(hi) < zero(T) && return max(hi, T(1e-10))   # unbracketed: return the cap

    for _ in 1:100
        mid = (lo + hi) / T(2)
        (hi - lo) <= eps(T) * max(one(T), hi) && break
        g(mid) < zero(T) ? (lo = mid) : (hi = mid)
    end
    return max((lo + hi) / T(2), T(1e-10))
end

"""
    labor_policy(ip, grid, income, prices, c_pol) → Matrix{T}

Hours worked `n(a, e)` implied by a converged consumption policy, `n_a × n_e`.
Returns a matrix of ones when the individual problem has exogenous labor
(`ip.labor === nothing`), so aggregate labor in efficiency units is `∫ e dμ`
either way.

Hours follow the intratemporal first-order condition in closed form given
consumption: `n = (w e / ψ)^φ` under GHH (independent of `c`) and
`n = (w e u'(c) / ψ)^φ` under separable preferences.
"""
function labor_policy(ip::IndividualProblem{T}, grid::HAGrid{T},
                      income::IncomeProcess{T}, prices::Dict{Symbol,T},
                      c_pol::AbstractMatrix{T}) where {T<:AbstractFloat}
    n_a = grid.n_points[1]
    n_e = length(income.states)
    ls = ip.labor
    ls === nothing && return ones(T, n_a, n_e)

    w = prices[:w]
    u_prime = ip.utility_prime
    n_pol = zeros(T, n_a, n_e)
    for j in 1:n_e
        we = w * income.states[j]
        if ls.kind === :ghh
            nj = labor_supply(ls, we)
            for i in 1:n_a
                n_pol[i, j] = nj
            end
        else
            for i in 1:n_a
                n_pol[i, j] = labor_supply(ls, we, u_prime(c_pol[i, j]))
            end
        end
    end
    return n_pol
end

"""
    _egm_solve(ip, grid, income, prices; max_iter=1000, tol=1e-10, init_policy=nothing)
        → (c_policy::Matrix{T}, a_policy::Matrix{T}, converged::Bool)

Solve a one-asset household savings problem using the Endogenous Grid Method
(Carroll 2006).

Returns `N_a × N_e` consumption and savings policy matrices on the exogenous
asset grid, plus a `converged` flag (`true` iff the fixed-point iteration met
`tol` before exhausting `max_iter`). The flag is the LAST element so existing
`c_pol, a_pol = _egm_solve(...)` / `_, a_pol = _egm_solve(...)` call sites are
unaffected. Pass `init_policy` (an `N_a × N_e` consumption matrix) to warm-start
from a previous solution at nearby prices.

# Algorithm
For each iteration, for each income state `j`:
1. Fix end-of-period asset grid `a'` (the exogenous grid).
2. Compute expected marginal utility: `EMU[i] = β(1+r) Σ_j' π(j,j') u'(c_old(a'_i, e_j'))`.
3. Euler inversion: `c_endo[i] = (u')⁻¹(EMU[i])`.
4. Endogenous beginning-of-period assets: `a_endo[i] = (c_endo[i] + a'_i - w·e_j) / (1+r)`.
5. Interpolate `(a_endo, c_endo)` back onto the exogenous grid.
6. Enforce borrowing constraint: if `a < a_endo[1]`, consume all cash-on-hand
   minus the borrowing limit.
"""
function _egm_solve(ip::IndividualProblem{T}, grid::HAGrid{T},
                     income::IncomeProcess{T}, prices::Dict{Symbol,T};
                     max_iter::Int=1000, tol::T=T(1e-10),
                     init_policy::Union{Nothing,AbstractMatrix{T}}=nothing) where {T<:AbstractFloat}
    ip.n_asset_dims == 1 || throw(ArgumentError(
        "EGM solver: one-asset EGM requires n_asset_dims == 1, got $(ip.n_asset_dims) — use the two-asset solver for 2-asset problems."))
    grid.n_dims == 1 || throw(ArgumentError(
        "EGM solver: one-asset EGM requires a 1-D grid, got grid.n_dims = $(grid.n_dims) — pass a 1-D HAGrid."))

    a_grid = grid.grids[1]
    n_a = length(a_grid)
    n_e = length(income.states)
    a_min = ip.borrowing_constraint[1]

    beta = ip.beta
    u_prime = ip.utility_prime
    u_prime_inv = ip.utility_prime_inv

    Pi = income.transition  # n_e × n_e, row-stochastic
    e_vals = income.states

    r = prices[:r]
    w = prices[:w]

    # --- Endogenous labor supply (optional) -------------------------------
    # `budget_fn` is affine in own assets, so its own-asset slope is the gross
    # return and `budget_fn(0, e)` is non-asset income. With endogenous labor
    # `budget_fn` is read at n = 1, so subtracting `w*e` isolates any non-labor
    # offset (e.g. `div` in _hank1_budget); labor income then replaces the `w*e`
    # term. With `labor === nothing` `net_inc[j]` is exactly `budget_fn(0, e_j)`
    # and every formula below reduces to the exogenous-labor one.
    ls = ip.labor
    has_labor = ls !== nothing
    ghh = has_labor && ls.kind === :ghh
    gross_R = zeros(T, n_e)
    net_inc = zeros(T, n_e)       # non-asset income entering the EGM's own good
    ghh_hours = zeros(T, n_e)
    ghh_disutil = zeros(T, n_e)
    for j in 1:n_e
        b0 = ip.budget_fn(zero(T), e_vals[j], prices)
        gross_R[j] = ip.budget_fn(one(T), e_vals[j], prices) - b0
        if !has_labor
            net_inc[j] = b0
        elseif ghh
            # GHH hours depend on the effective wage alone, so the whole net
            # labor income term is precomputable and the EGM runs on the
            # composite good x = c - v(n) with a standard one-dimensional
            # Euler equation. `c_pol` holds x until the final conversion below.
            ytil, nj, dj = _ghh_net_income(ls, w * e_vals[j])
            net_inc[j] = (b0 - w * e_vals[j]) + ytil
            ghh_hours[j] = nj
            ghh_disutil[j] = dj
        else
            # Separable: hours depend on consumption, so only the offset is
            # precomputable; the labor income term is added per grid point.
            net_inc[j] = b0 - w * e_vals[j]
        end
    end

    # Cash-on-hand of the EGM's own good at assets `a` in income state `j`.
    # For separable preferences it also depends on consumption through hours.
    coh_at(a, j) = has_labor ? gross_R[j] * a + net_inc[j] :
                               ip.budget_fn(a, e_vals[j], prices)
    coh_sep(a, j, c) = gross_R[j] * a + net_inc[j] +
                       w * e_vals[j] * labor_supply(ls, w * e_vals[j], u_prime(c))

    # Initialize consumption policy. When a previous solution is supplied
    # (`init_policy`, #238), warm-start from it — successive EGM solves at nearby
    # prices then reach the fixed point in far fewer iterations. Otherwise seed
    # from the asymptotic CRRA permanent-income MPC `1 - β^(1/γ) R^(1/γ - 1)`
    # rather than a fixed 5% of cash-on-hand, which is 40x too high at high
    # frequency (Δ -> 0, β -> 1; #1133).
    c_pol = zeros(T, n_a, n_e)
    if init_policy !== nothing && size(init_policy) == (n_a, n_e)
        copyto!(c_pol, init_policy)
        @inbounds for j in 1:n_e, i in 1:n_a
            c_pol[i, j] = max(c_pol[i, j], T(1e-10))
        end
    else
        R_est = clamp(sum(gross_R) / T(n_e), T(0.5), T(10.0))
        up1 = u_prime(one(T))
        gamma_est = if isfinite(up1) && up1 > zero(T)
            du = (u_prime(T(1.001)) - u_prime(T(0.999))) / (T(0.002) * up1)
            isfinite(du) ? clamp(-du, T(0.2), T(20.0)) : T(2.0)
        else
            T(2.0)
        end
        one_m_b = max(one(T) - beta, T(1e-5))
        mpc_asym = if beta * R_est < one(T) - T(1e-12)
            clamp(one(T) - (beta^(one(T) / gamma_est)) * (R_est^(one(T) / gamma_est - one(T))),
                  one_m_b, T(0.5))
        else
            one_m_b
        end
        @inbounds for j in 1:n_e
            inc_j = max(net_inc[j], zero(T))
            for i in 1:n_a
                coh = coh_at(a_grid[i], j)
                c_hi = max(coh - a_min, T(1e-10))
                c_pi = mpc_asym * max(a_grid[i] - a_min, zero(T)) + inc_j
                c_pol[i, j] = clamp(c_pi, T(1e-10), c_hi)
            end
        end
    end

    # Buffers (per-worker scratch pools for parallel income-state sweeps, #991)
    c_new = zeros(T, n_a, n_e)
    a_new = zeros(T, n_a, n_e)
    use_thr = n_e > 1 && n_a * n_e >= 64
    nw = _should_thread(use_thr) ? min(n_e, max(1, Threads.nthreads())) : 1
    emu_pool = [zeros(T, n_a) for _ in 1:nw]
    c_endo_pool = [zeros(T, n_a) for _ in 1:nw]
    a_endo_pool = [zeros(T, n_a) for _ in 1:nw]

    converged = false
    for iter in 1:max_iter
        # For each income state, run the EGM step
        _parallel_for_worksteal(n_e; n_workers=nw, threaded=use_thr) do j, w_slot
            emu = emu_pool[w_slot]
            c_endo = c_endo_pool[w_slot]
            a_endo = a_endo_pool[w_slot]

            # Step 1: Compute expected marginal utility at each end-of-period asset a'_i
            # Weighted by after-tax gross return gross_R[jp] from budget_fn (#1069)
            fill!(emu, zero(T))
            for jp in 1:n_e
                wgt = Pi[j, jp] * gross_R[jp]
                @inbounds for i in 1:n_a
                    # a'_i is a grid node, so interpolating the current policy there
                    # returns the exact indexed value c_pol[i, jp] (#242 no-op interp).
                    emu[i] += wgt * u_prime(c_pol[i, jp])
                end
            end

            # Step 2: Euler inversion
            @inbounds for i in 1:n_a
                c_endo[i] = u_prime_inv(beta * emu[i])
            end

            # Step 3: Endogenous beginning-of-period assets.
            if has_labor && !ghh
                we = w * e_vals[j]
                @inbounds for i in 1:n_a
                    lab_inc = we * labor_supply(ls, we, u_prime(c_endo[i]))
                    a_endo[i] = (c_endo[i] + a_grid[i] - net_inc[j] - lab_inc) / gross_R[j]
                end
            else
                @inbounds for i in 1:n_a
                    a_endo[i] = (c_endo[i] + a_grid[i] - net_inc[j]) / gross_R[j]
                end
            end

            # Step 4: Interpolate back to exogenous grid + borrowing constraint
            # O(n_a) two-pointer merge over sorted a_endo -> a_grid (#1068)
            p_merge = 1
            a_endo_1 = a_endo[1]
            a_endo_end = a_endo[n_a]
            @inbounds for i in 1:n_a
                a_val = a_grid[i]
                if a_val < a_endo_1
                    if has_labor && !ghh
                        c_new[i, j] = _solve_constrained_c(ls, u_prime, a_val, j,
                                                           gross_R, net_inc, w,
                                                           e_vals[j], a_min)
                    else
                        c_new[i, j] = max(coh_at(a_val, j) - a_min, T(1e-10))
                    end
                    a_new[i, j] = a_min
                else
                    if a_val >= a_endo_end
                        c_val = c_endo[n_a]
                    elseif a_val < a_endo[p_merge]
                        c_val = _linear_interp(a_endo, c_endo, a_val)
                    else
                        while p_merge < n_a - 1 && a_endo[p_merge + 1] < a_val
                            p_merge += 1
                        end
                        denom = a_endo[p_merge + 1] - a_endo[p_merge]
                        c_val = denom <= zero(T) ? c_endo[p_merge] :
                                c_endo[p_merge] + ((a_val - a_endo[p_merge]) / denom) *
                                (c_endo[p_merge + 1] - c_endo[p_merge])
                    end
                    c_new[i, j] = c_val
                    coh = has_labor && !ghh ? coh_sep(a_val, j, c_val) :
                                              coh_at(a_val, j)
                    a_new[i, j] = max(coh - c_val, a_min)
                end
            end
        end

        # Check convergence
        max_diff = zero(T)
        for j in 1:n_e
            for i in 1:n_a
                diff = abs(c_new[i, j] - c_pol[i, j])
                if diff > max_diff
                    max_diff = diff
                end
            end
        end

        # Update policy
        copyto!(c_pol, c_new)

        if max_diff < tol
            converged = true
            break
        end
    end

    # Compute final savings policy from budget constraint
    a_pol = zeros(T, n_a, n_e)
    for j in 1:n_e
        for i in 1:n_a
            coh = has_labor && !ghh ? coh_sep(a_grid[i], j, c_pol[i, j]) :
                                      coh_at(a_grid[i], j)
            a_pol[i, j] = max(coh - c_pol[i, j], a_min)
        end
    end

    # Under GHH the loop above solved for the composite good x = c - v(n); the
    # savings policy is already correct (the budget is written in x), so convert
    # to actual consumption only now: c = x + v(n).
    if ghh
        for j in 1:n_e
            d = ghh_disutil[j]
            for i in 1:n_a
                c_pol[i, j] += d
            end
        end
    end

    # `converged` is appended as the LAST return value (#238/H-17). Julia drops
    # trailing tuple elements, so existing `c_pol, a_pol = _egm_solve(...)` and
    # `_, a_pol = _egm_solve(...)` call sites keep working unchanged; callers that
    # want the flag destructure the third element.
    return c_pol, a_pol, converged
end

# =============================================================================
# Non-uniform 3-point Lagrange derivative weights & EGM upper-envelope helpers
# =============================================================================

"""
    _lagrange3_deriv_weights(x) → (w_l, w_m, w_r)

Precompute exact 3-point non-uniform Lagrange derivative weights for a sorted
1-D grid `x` (2nd-order accurate on arbitrary stretched/geometric grids; #1071).

For `i = 1`, weights apply to `(y[1], y[2], y[3])`.
For `2 <= i <= n - 1`, weights apply to `(y[i - 1], y[i], y[i + 1])`.
For `i = n`, weights apply to `(y[n - 2], y[n - 1], y[n])`.
"""
function _lagrange3_deriv_weights(x::AbstractVector{T}) where {T<:AbstractFloat}
    n = length(x)
    w_l = zeros(T, n)
    w_m = zeros(T, n)
    w_r = zeros(T, n)
    if n < 3
        if n == 2
            inv_h = inv(x[2] - x[1])
            w_l[1] = -inv_h; w_m[1] = inv_h
            w_m[2] = -inv_h; w_r[2] = inv_h
        end
        return w_l, w_m, w_r
    end
    @inbounds begin
        h1 = x[2] - x[1]
        h2 = x[3] - x[2]
        w_l[1] = -(T(2) * h1 + h2) / (h1 * (h1 + h2))
        w_m[1] = (h1 + h2) / (h1 * h2)
        w_r[1] = -h1 / (h2 * (h1 + h2))

        for i in 2:(n - 1)
            hm = x[i] - x[i - 1]
            hp = x[i + 1] - x[i]
            w_l[i] = -hp / (hm * (hm + hp))
            w_m[i] = (hp - hm) / (hm * hp)
            w_r[i] = hm / (hp * (hm + hp))
        end

        hn1 = x[n] - x[n - 1]
        hn2 = x[n - 1] - x[n - 2]
        w_l[n] = hn1 / (hn2 * (hn1 + hn2))
        w_m[n] = -(hn1 + hn2) / (hn1 * hn2)
        w_r[n] = (T(2) * hn1 + hn2) / (hn1 * (hn1 + hn2))
    end
    return w_l, w_m, w_r
end

"""
    _egm_upper_envelope_segments(x_raw, c_raw, v_raw, valid)
        → (xv, cv, vv, segs)

Extract maximal strictly-increasing monotone segments `(s, e)` from a possibly
non-monotone / folded endogenous grid `(x_raw, c_raw, v_raw)` and prune
completely dominated branches (Fella 2014; Iskhakov et al. 2017; #1071).

Every returned segment `xv[s:e]` is strictly increasing, eliminating binary
search on unsorted endogenous grids and allowing exact branch-wise upper
envelope maximization without interpolating across consumption jumps.
"""
function _egm_upper_envelope_segments(x_raw::AbstractVector{T},
                                      c_raw::AbstractVector{T},
                                      v_raw::AbstractVector{T},
                                      valid::AbstractVector{Bool}) where {T<:AbstractFloat}
    n = length(x_raw)
    m = 0
    @inbounds for i in 1:n
        valid[i] && (m += 1)
    end
    if m == 0
        return T[], T[], T[], Tuple{Int,Int}[]
    end
    xv = Vector{T}(undef, m)
    cv = Vector{T}(undef, m)
    vv = Vector{T}(undef, m)
    pos = 0
    @inbounds for i in 1:n
        if valid[i]
            pos += 1
            xv[pos] = x_raw[i]
            cv[pos] = c_raw[i]
            vv[pos] = v_raw[i]
        end
    end

    segs = Tuple{Int,Int}[]
    k = 1
    @inbounds while k <= m
        s = k
        while k < m && xv[k + 1] > xv[k]
            k += 1
        end
        e = k
        if e > s || s == 1
            push!(segs, (s, e))
        end
        if k < m
            while k < m && xv[k + 1] <= xv[k]
                k += 1
            end
            k == m && break
        else
            break
        end
    end

    # Prune any segment whose knots are all strictly dominated by another segment
    n_seg = length(segs)
    if n_seg >= 2
        keep = trues(n_seg)
        @inbounds for iseg in 1:n_seg
            s1, e1 = segs[iseg]
            all_dom = true
            for j in s1:e1
                xj = xv[j]
                vj = vv[j]
                dom_j = false
                for jseg in 1:n_seg
                    (jseg == iseg || !keep[jseg]) && continue
                    s2, e2 = segs[jseg]
                    (e2 > s2 && xv[s2] <= xj <= xv[e2]) || continue
                    # Binary search within strictly sorted xv[s2:e2]
                    lo = s2; hi = e2
                    while hi - lo > 1
                        mid = (lo + hi) >>> 1
                        if xv[mid] <= xj
                            lo = mid
                        else
                            hi = mid
                        end
                    end
                    t = (xj - xv[lo]) / (xv[hi] - xv[lo])
                    v_other = vv[lo] + t * (vv[hi] - vv[lo])
                    if v_other > vj + T(1e-12)
                        dom_j = true
                        break
                    end
                end
                if !dom_j
                    all_dom = false
                    break
                end
            end
            all_dom && (keep[iseg] = false)
        end
        if any(keep)
            segs = Tuple{Int,Int}[segs[i] for i in 1:n_seg if keep[i]]
        end
    end

    return xv, cv, vv, segs
end

"""
    _upper_envelope_egm(x_raw, c_raw, v_raw) → (x_env, c_env, v_env)

Fella (2014) / Iskhakov et al. (2017) upper-envelope filter mapping a possibly
folded endogenous grid `(x_raw, c_raw, v_raw)` to strictly sorted, undominated
upper-envelope knots `(x_env, c_env, v_env)`.
"""
function _upper_envelope_egm(x_raw::AbstractVector{T},
                             c_raw::AbstractVector{T},
                             v_raw::AbstractVector{T}) where {T<:AbstractFloat}
    valid = trues(length(x_raw))
    xv, cv, vv, segs = _egm_upper_envelope_segments(x_raw, c_raw, v_raw, valid)
    isempty(segs) && return T[], T[], T[]
    if length(segs) == 1
        s, e = segs[1]
        return xv[s:e], cv[s:e], vv[s:e]
    end
    # Evaluate every surviving knot against all surviving segments, keeping upper envelope
    cand_idx = Int[]
    for (s, e) in segs
        for j in s:e
            xj = xv[j]
            vj = vv[j]
            best_v = vj
            @inbounds for (s2, e2) in segs
                (s2 == s && e2 == e) && continue
                (e2 > s2 && xv[s2] <= xj <= xv[e2]) || continue
                lo = s2; hi = e2
                while hi - lo > 1
                    mid = (lo + hi) >>> 1
                    xv[mid] <= xj ? (lo = mid) : (hi = mid)
                end
                t = (xj - xv[lo]) / (xv[hi] - xv[lo])
                v_other = vv[lo] + t * (vv[hi] - vv[lo])
                v_other > best_v && (best_v = v_other)
            end
            if vj >= best_v - T(1e-12)
                push!(cand_idx, j)
            end
        end
    end
    sort!(cand_idx; by = i -> xv[i])
    x_env = T[]; c_env = T[]; v_env = T[]
    for idx in cand_idx
        if isempty(x_env) || xv[idx] > x_env[end] + T(1e-14)
            push!(x_env, xv[idx])
            push!(c_env, cv[idx])
            push!(v_env, vv[idx])
        elseif vv[idx] > v_env[end]
            x_env[end] = xv[idx]
            c_env[end] = cv[idx]
            v_env[end] = vv[idx]
        end
    end
    return x_env, c_env, v_env
end

# =============================================================================
# Two-asset nested EGM (Auclert et al. 2021 style, upper-envelope + Howard)
# =============================================================================

"""
    _two_asset_egm_solve(ip, grid, income, prices; max_iter=1000, tol=1e-8,
                         n_deposit=30, howard_steps=30, stable_iters=1)
        → Dict{Symbol,Array{T}}

Solve a two-asset household problem to a *converged* stationary policy over the
joint liquid/illiquid state `(b, a, e)`.

The household chooses consumption `c`, next-period liquid savings `b'` and a
deposit `d` into the illiquid asset (illiquid law of motion
`a' = (1+r_a) a + d`), paying a portfolio adjustment cost `χ(d, a)`:

    max_{c, b', d}  u(c) + β E[V(b', a', e') | e]
    s.t.  c + b' + d + χ(d, a) = budget_fn(b, a, e, prices),  b' ≥ b_min.

# Algorithm (Howard-accelerated nested value-function iteration)
The illiquid deposit is chosen by searching the illiquid grid; for each candidate
`a'` (deposit `d = a' − (1+r_a) a`) the *liquid* choice is solved by the
endogenous grid method on the continuation-value marginal `∂EV/∂b'`
(`= β(1+r_b) E[u'(c')]` by the envelope), giving a continuous `b'` and a tight
liquid Euler residual. The deposit is then selected by maximising the total value
`u(c) + β E[V(b', a', e')]` with `c = budget_fn(b, a, e) − b' − d − χ(d, a)`.
Because utility penalises low consumption (`u(c) → −∞` as `c → 0`), the value
comparison never selects the degenerate "deposit everything, consume nothing"
corner; and because the EGM driver is the smooth continuation-value marginal
(not the consumption policy), it cannot self-reinforce into that corner the way an
iterated policy-marginal nested EGM does. `howard_steps` rounds of policy
evaluation under the fixed policy accelerate convergence (β is close to 1). The
maximiser yields a genuine *state-dependent* deposit `d(b, a, e)` (the optimal
`a'` varies with liquid wealth `b`).

`stable_iters` (default 1) stops when the deposit policy is unchanged for
that many consecutive iterations. The legacy one-iteration backstop fires in
early transit (2-5 iterations, Bellman residual ~0.1), so callers that need
settled evaluations — e.g. the GE closer (#709) — pass a larger value
(20) and converge on genuine policy stability instead. Must be ≥ 1. Note the
Bellman residual need not clear `tol` on fine grids: near-tied deposits put
the EGM operator on a limit cycle (residual plateau ~1.6e-2 on 50×50×7)
along which the policy is stable, so the stability arm — not the residual
arm — is the operative stop there; on coarse grids the residual arm fires
with true value convergence.

Returns a `Dict` with keys `:consumption`, `:liquid_savings`, `:deposit`,
`:value`, `:converged`, `:iterations`, `:bellman_residual` — the first three
each an `n_b × n_a × n_e` array (liquid × illiquid × income); `:value` the
converged value function; `:converged` a 0/1 flag stored as `T[flag]`;
`:iterations` the iteration count as `T[iters]`; `:bellman_residual` the final
sup-norm Bellman update `T[resid]` (`converged && resid >= tol` means the
policy-stability arm fired, not value convergence).

The `n_deposit` keyword is retained for API compatibility; deposits are now
searched over the full illiquid grid.
"""
function _two_asset_egm_solve(ip::IndividualProblem{T}, grid::HAGrid{T},
                               income::IncomeProcess{T}, prices::Dict{Symbol,T};
                               max_iter::Int=1000, tol::T=T(1e-8),
                               n_deposit::Int=30,
                               howard_steps::Int=30,
                               stable_iters::Int=1,
                               init_value::Union{Nothing,AbstractArray{T,3}}=nothing) where {T<:AbstractFloat}
    ip.n_asset_dims == 2 || throw(ArgumentError(
        "two-asset EGM solver: requires n_asset_dims == 2, got $(ip.n_asset_dims) — use the one-asset solver for 1-asset problems."))
    grid.n_dims == 2 || throw(ArgumentError(
        "two-asset EGM solver: requires a 2-D grid, got grid.n_dims = $(grid.n_dims) — pass a 2-D HAGrid."))
    stable_iters >= 1 || throw(ArgumentError(
        "two-asset EGM solver: stable_iters must be ≥ 1, got $stable_iters — set stable_iters >= 1."))

    b_grid = grid.grids[1]   # liquid
    a_grid = grid.grids[2]   # illiquid
    n_b = length(b_grid)
    n_a = length(a_grid)
    n_e = length(income.states)
    b_min = ip.borrowing_constraint[1]

    beta = ip.beta
    u = ip.utility
    Pi = income.transition
    e_vals = income.states

    r_a = get(prices, :r_a, prices[:r])  # illiquid return

    # Adjustment cost function (default: zero); route resources through budget_fn
    # (net-income hook, #235) so `div` and any price offsets are honoured.
    adj_cost = isnothing(ip.adjustment_cost) ? (d, a) -> zero(T) : ip.adjustment_cost
    budget_fn = ip.budget_fn

    NEG = T(-1e20)  # sentinel value for infeasible choices

    # Policy + value arrays over the joint state (b, a, e)
    c_opt   = zeros(T, n_b, n_a, n_e)
    b_opt   = zeros(T, n_b, n_a, n_e)   # next-period liquid b'
    d_opt   = zeros(T, n_b, n_a, n_e)   # deposit d
    iap_opt = ones(Int, n_b, n_a, n_e)  # chosen illiquid index a' (for Howard eval)
    V       = zeros(T, n_b, n_a, n_e)

    # Precompute deposit d(a', a) and adjustment cost χ(d, a) for every (ia', ia)
    d_tab   = zeros(T, n_a, n_a)   # [iap, ia]
    chi_tab = zeros(T, n_a, n_a)
    for ia in 1:n_a, iap in 1:n_a
        dv = a_grid[iap] - (one(T) + r_a) * a_grid[ia]
        d_tab[iap, ia] = dv
        chi_tab[iap, ia] = adj_cost(dv, a_grid[ia])
    end

    # Initialisation: consume half of a rough resource level; V = u(c)/(1-β).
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

    u_prime_inv = ip.utility_prime_inv
    b_max = b_grid[end]

    # Precompute 3-point non-uniform Lagrange derivative weights on b_grid (#1071)
    w_l, w_m, w_r = _lagrange3_deriv_weights(b_grid)
    beta_PiT = Matrix{T}(beta .* Pi')
    n_ba = n_b * n_a

    # Scratch buffers
    EV      = zeros(T, n_b, n_a, n_e)   # β E[V(b',a',e')|e] over (b', a', e)
    c_new   = zeros(T, n_b, n_a, n_e)
    b_new   = zeros(T, n_b, n_a, n_e)
    d_new   = zeros(T, n_b, n_a, n_e)
    iap_new = ones(Int, n_b, n_a, n_e)
    V_new   = zeros(T, n_b, n_a, n_e)
    V_hnew  = zeros(T, n_b, n_a, n_e)
    u_howard   = zeros(T, n_b, n_a, n_e)
    kb_howard  = ones(Int, n_b, n_a, n_e)
    wlo_howard = zeros(T, n_b, n_a, n_e)
    n_ae = n_a * n_e
    xv_slices   = Vector{Vector{T}}(undef, n_ae)
    cv_slices   = Vector{Vector{T}}(undef, n_ae)
    segs_slices = Vector{Vector{Tuple{Int,Int}}}(undef, n_ae)

    # Precompute cash-on-hand budget_fn(b, a, e, prices) once (prices are fixed!)
    coh_tab = Array{T,3}(undef, n_b, n_a, n_e)
    @inbounds for je in 1:n_e, ia in 1:n_a, ib in 1:n_b
        coh_tab[ib, ia, je] = budget_fn(b_grid[ib], a_grid[ia], e_vals[je], prices)
    end

    converged = false
    final_iter = 0
    final_resid = T(Inf)
    stable_count = 0

    for iter in 1:max_iter
        final_iter = iter
        # Continuation EV[ib', ia', je] = β Σ_{jep} Pi[je, jep] V[ib', ia', jep]
        mul!(reshape(EV, n_ba, n_e), reshape(V, n_ba, n_e), beta_PiT)

        # ---- Policy improvement ----
        # Pass 1: Precompute liquid endogenous grids with 3-point non-uniform
        # Lagrange derivative dEV and Fella/Iskhakov upper-envelope segments (#1071).
        _parallel_for(n_ae) do idx
            je = (idx - 1) ÷ n_a + 1
            iap = (idx - 1) % n_a + 1
            EVcol = view(EV, :, iap, je)
            x_raw = Vector{T}(undef, n_b)
            c_raw = Vector{T}(undef, n_b)
            v_raw = Vector{T}(undef, n_b)
            valid = Vector{Bool}(undef, n_b)
            @inbounds for ibp in 1:n_b
                dEV = if n_b >= 3
                    if ibp == 1
                        d3 = w_l[1] * EVcol[1] + w_m[1] * EVcol[2] + w_r[1] * EVcol[3]
                        d2 = (EVcol[2] - EVcol[1]) / (b_grid[2] - b_grid[1])
                        (d3 > zero(T) || d2 <= zero(T)) ? d3 : d2
                    elseif ibp == n_b
                        d3 = w_l[n_b] * EVcol[n_b - 2] + w_m[n_b] * EVcol[n_b - 1] + w_r[n_b] * EVcol[n_b]
                        d2 = (EVcol[n_b] - EVcol[n_b - 1]) / (b_grid[n_b] - b_grid[n_b - 1])
                        (d3 > zero(T) || d2 <= zero(T)) ? d3 : d2
                    else
                        w_l[ibp] * EVcol[ibp - 1] + w_m[ibp] * EVcol[ibp] + w_r[ibp] * EVcol[ibp + 1]
                    end
                else
                    (EVcol[n_b] - EVcol[1]) / (b_grid[n_b] - b_grid[1])
                end
                if dEV > T(1e-12)
                    ce = u_prime_inv(dEV)
                    x_raw[ibp] = ce + b_grid[ibp]
                    c_raw[ibp] = ce
                    v_raw[ibp] = u(ce) + EVcol[ibp]
                    valid[ibp] = true
                else
                    x_raw[ibp] = zero(T)
                    c_raw[ibp] = zero(T)
                    v_raw[ibp] = NEG
                    valid[ibp] = false
                end
            end
            xv, cv, _, segs = _egm_upper_envelope_segments(x_raw, c_raw, v_raw, valid)
            xv_slices[idx] = xv
            cv_slices[idx] = cv
            segs_slices[idx] = segs
        end

        # Pass 2: Parallelize policy maximization over (ia, je) slices.
        # Every surviving segment xv[s_k:e_k] is strictly increasing, so each
        # branch uses an O(n_b) two-pointer merge with exact upper-envelope
        # comparison against the borrowing-constrained and upper-bound corners.
        fill!(V_new, NEG)
        _parallel_for(n_ae; greedy=true) do idx
            je = (idx - 1) ÷ n_a + 1
            ia = (idx - 1) % n_a + 1
            coh_col = view(coh_tab, :, ia, je)
            @inbounds for iap in 1:n_a
                EVcol = view(EV, :, iap, je)
                slice_id = (je - 1) * n_a + iap
                xv = xv_slices[slice_id]
                cv = cv_slices[slice_id]
                segs = segs_slices[slice_id]
                d_val = d_tab[iap, ia]
                avail_const = -d_val - chi_tab[iap, ia]
                ev_lo = EVcol[1]
                ev_hi = EVcol[n_b]

                # Boundary corners: b' = b_min (borrowing constraint) and b' = b_max
                for ib in 1:n_b
                    avail = coh_col[ib] + avail_const
                    avail <= b_min && continue
                    c_con = avail - b_min
                    val_con = u(c_con) + ev_lo
                    if val_con > V_new[ib, ia, je]
                        V_new[ib, ia, je] = val_con
                        c_new[ib, ia, je] = c_con
                        b_new[ib, ia, je] = b_min
                        d_new[ib, ia, je] = d_val
                        iap_new[ib, ia, je] = iap
                    end
                    if avail > b_max
                        c_top = avail - b_max
                        val_top = u(c_top) + ev_hi
                        if val_top > V_new[ib, ia, je]
                            V_new[ib, ia, je] = val_top
                            c_new[ib, ia, je] = c_top
                            b_new[ib, ia, je] = b_max
                            d_new[ib, ia, je] = d_val
                            iap_new[ib, ia, je] = iap
                        end
                    end
                end

                # Strictly-increasing upper-envelope interior segments (two-pointer merge)
                n_seg = length(segs)
                for iseg in 1:n_seg
                    s_k, e_k = segs[iseg]
                    if s_k == e_k
                        c_pt = cv[s_k]
                        for ib in 1:n_b
                            avail = coh_col[ib] + avail_const
                            avail <= b_min && continue
                            bp = clamp(avail - c_pt, b_min, b_max)
                            c_eff = avail - bp
                            c_eff <= zero(T) && continue
                            val = u(c_eff) + _linear_interp(b_grid, EVcol, bp)
                            if val > V_new[ib, ia, je]
                                V_new[ib, ia, je] = val
                                c_new[ib, ia, je] = c_eff
                                b_new[ib, ia, je] = bp
                                d_new[ib, ia, je] = d_val
                                iap_new[ib, ia, je] = iap
                            end
                        end
                    else
                        p_seg = s_k
                        x_lo = xv[s_k]
                        x_hi = xv[e_k]
                        is_last = (iseg == n_seg)
                        for ib in 1:n_b
                            avail = coh_col[ib] + avail_const
                            avail < x_lo && continue
                            if avail > x_hi
                                is_last || continue
                                c_cand = cv[e_k]
                            else
                                if avail < xv[p_seg]
                                    lo = s_k; hi = e_k
                                    while hi - lo > 1
                                        mid = (lo + hi) >>> 1
                                        xv[mid] <= avail ? (lo = mid) : (hi = mid)
                                    end
                                    p_seg = lo
                                else
                                    while p_seg < e_k - 1 && xv[p_seg + 1] < avail
                                        p_seg += 1
                                    end
                                end
                                denom = xv[p_seg + 1] - xv[p_seg]
                                c_cand = denom <= zero(T) ? cv[p_seg] :
                                         cv[p_seg] + ((avail - xv[p_seg]) / denom) *
                                         (cv[p_seg + 1] - cv[p_seg])
                            end
                            bp = clamp(avail - c_cand, b_min, b_max)
                            c_eff = avail - bp
                            c_eff <= zero(T) && continue
                            val = u(c_eff) + _linear_interp(b_grid, EVcol, bp)
                            if val > V_new[ib, ia, je]
                                V_new[ib, ia, je] = val
                                c_new[ib, ia, je] = c_eff
                                b_new[ib, ia, je] = bp
                                d_new[ib, ia, je] = d_val
                                iap_new[ib, ia, je] = iap
                            end
                        end
                    end
                end
            end
        end

        # Fallback for any state with no feasible deposit (keeps arrays finite)
        @inbounds for je in 1:n_e, ia in 1:n_a, ib in 1:n_b
            if V_new[ib, ia, je] <= NEG / 2
                resources = coh_tab[ib, ia, je]
                c = max(resources - b_min, T(1e-10))
                c_new[ib, ia, je] = c
                b_new[ib, ia, je] = b_min
                d_new[ib, ia, je] = zero(T)
                iap_new[ib, ia, je] = ia
                V_new[ib, ia, je] = u(c) + EV[1, ia, je]
            end
        end

        # Count discrete deposit-choice changes and continuous consumption change
        # (for a policy-stability stop: require both discrete a' AND continuous c to settle).
        policy_changes = 0
        c_diff = zero(T)
        @inbounds for idx in eachindex(iap_new)
            iap_new[idx] != iap_opt[idx] && (policy_changes += 1)
            dc = abs(c_new[idx] - c_opt[idx])
            dc > c_diff && (c_diff = dc)
        end
        stable_count = (policy_changes == 0 && c_diff <= max(tol, T(1e-4))) ? stable_count + 1 : 0

        copyto!(c_opt, c_new)
        copyto!(b_opt, b_new)
        copyto!(d_opt, d_new)
        copyto!(iap_opt, iap_new)

        # Convergence on the value function (sup-norm of the Bellman update).
        max_diff = zero(T)
        @inbounds for idx in eachindex(V_new)
            diff = abs(V_new[idx] - V[idx])
            if diff > max_diff
                max_diff = diff
            end
        end
        final_resid = max_diff
        copyto!(V, V_new)

        if max_diff < tol || (stable_count >= stable_iters && iter > 1)
            converged = true
            break
        end

        # ---- Howard policy evaluation under the fixed policy (#1068) ----
        # Precompute u(c_opt) and liquid bracket (kb, w_lo) ONCE before the loop,
        # and form EV = β V Π' via a single BLAS GEMM per Howard step.
        if howard_steps > 0
            _parallel_for(n_ae) do idx
                je = (idx - 1) ÷ n_a + 1
                ia = (idx - 1) % n_a + 1
                @inbounds for ib in 1:n_b
                    u_howard[ib, ia, je] = u(c_opt[ib, ia, je])
                    kb, wlo, _ = _young_bracket(b_grid, b_opt[ib, ia, je])
                    kb_howard[ib, ia, je] = kb
                    wlo_howard[ib, ia, je] = wlo
                end
            end
            for _ in 1:howard_steps
                mul!(reshape(EV, n_ba, n_e), reshape(V, n_ba, n_e), beta_PiT)
                _parallel_for(n_ae) do idx
                    je = (idx - 1) ÷ n_a + 1
                    ia = (idx - 1) % n_a + 1
                    @inbounds for ib in 1:n_b
                        iap = iap_opt[ib, ia, je]
                        kb = kb_howard[ib, ia, je]
                        wlo = wlo_howard[ib, ia, je]
                        V_hnew[ib, ia, je] = u_howard[ib, ia, je] +
                            wlo * EV[kb, iap, je] + (one(T) - wlo) * EV[kb + 1, iap, je]
                    end
                end
                copyto!(V, V_hnew)
            end
        end
    end

    flag = converged ? one(T) : zero(T)
    return Dict{Symbol,Array{T}}(
        :consumption   => c_opt,
        :liquid_savings => b_opt,
        :deposit       => d_opt,
        :value         => V,
        :converged     => T[flag],
        :iterations    => T[final_iter],
        :bellman_residual => T[final_resid]
    )
end
