# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Krusell-Smith (1998) simulation-based solver for heterogeneous agent models.

Approximates the distribution via a perceived law of motion (PLM) for aggregate
state variables.  The PLM is a log-linear regression of future aggregate capital
on current aggregate capital and aggregate TFP (or, for Huggett pure-exchange
models, a linear regression of the clearing risk-free rate on the aggregate
endowment shock).  The algorithm iterates between (1) solving the PLM-conditioned
household problem over the extended aggregate state and simulating the economy
forward via Young (2010) non-stochastic histograms, and (2) updating the PLM via
OLS on the simulated path.

# References
- Krusell, P., & Smith, A. A. (1998). Income and wealth heterogeneity in the
  macroeconomy. *Journal of Political Economy*, 106(5), 867–896.
- Young, E. R. (2010). Solving the incomplete markets model with aggregate
  uncertainty using the Krusell–Smith algorithm and non-stochastic simulations.
  *Journal of Economic Dynamics and Control*, 34(1), 36–41.
"""


# =============================================================================
# Aggregate state grids, pricing conventions, and bracket helpers
# =============================================================================

"""
    _ks_build_z_grid(rho_z, sigma_z, n_z) → (z_grid::Vector, z_trans::Matrix)

Discretize the aggregate log-TFP AR(1) `z' = ρ_z z + σ_z ε` onto an `n_z`-state
Rouwenhorst grid for the Krusell-Smith aggregate state.
"""
function _ks_build_z_grid(rho_z::T, sigma_z::T, n_z::Int) where {T<:AbstractFloat}
    proc = rouwenhorst(rho_z, sigma_z, n_z)
    return T.(proc.states), T.(proc.transition)
end

"""
    _ks_build_K_grid(K_ss, rho_z, sigma_z, n_K=7) → Vector

Build an adaptive log-spaced aggregate capital grid centered at `K_ss` whose
half-width scales with the unconditional standard deviation of aggregate shocks
`σ_z / √(1 − ρ_z²)`, clamped to `[6%, 35%]` so standard calibrations
(`σ_z = 0.007, ρ_z = 0.95`) have fine resolution across the ergodic set while
larger-shock calibrations remain well covered.
"""
function _ks_build_K_grid(K_ss::T, rho_z::T, sigma_z::T,
                          n_K::Int=7) where {T<:AbstractFloat}
    nK = max(n_K, 2)
    sigma_z_u = abs(sigma_z) / sqrt(max(one(T) - rho_z^2, T(1e-6)))
    half_w = clamp(T(5) * sigma_z_u, T(0.06), T(0.35))
    return K_ss .* exp.(T.(collect(range(-half_w, half_w; length=nK))))
end

@inline function _ks_k_bracket(grid_vec::AbstractVector{T}, x::T) where {T<:AbstractFloat}
    n = length(grid_vec)
    if x <= grid_vec[1]
        return 1, zero(T)
    elseif x >= grid_vec[end]
        return n - 1, one(T)
    end
    k = clamp(searchsortedfirst(grid_vec, x) - 1, 1, n - 1)
    denom = grid_vec[k + 1] - grid_vec[k]
    t = denom > zero(T) ? (x - grid_vec[k]) / denom : zero(T)
    return k, t
end

"""
    _ks_prices(price_fn, K, z, params, z_channel=:tfp) → Dict{Symbol,T}

Prices at an aggregate node `(K, z)`, under one of two conventions for how the
aggregate shock enters the firm's first-order conditions:

- `:tfp` (the default, matching Reiter and SSJ linearizations) — `z` scales
  total factor productivity, `Z ← Z·exp(z)`, giving `∂log(r + δ)/∂z = 1` and
  `∂log w/∂z = 1`, so positive TFP shocks raise both the interest rate and wage.
- `:effective_capital` (explicit opt-in) — `price_fn(K·exp(z), params)`, so `z`
  shifts effective capital, giving `∂log(r + δ)/∂z = α − 1 < 0` and
  `∂log w/∂z = α`.
"""
@inline function _ks_prices(price_fn::Function, K::T, z::T, params::Dict{Symbol,T},
                            z_channel::Symbol=:tfp) where {T<:AbstractFloat}
    if z_channel === :tfp
        p2 = copy(params)
        p2[:Z] = get(params, :Z, one(T)) * exp(z)
        return price_fn(K, p2)
    elseif z_channel === :effective_capital
        return price_fn(K * exp(z), params)
    else
        throw(ArgumentError(
            "Krusell-Smith: unknown z_channel :$z_channel — use :tfp or :effective_capital."))
    end
end

# Wrap a custom user `price_fn(K, params)` that ignores `params[:Z]` so `:tfp`
# still applies exact unit TFP elasticity to `(r + δ)` and `w`. Standard price
# functions (such as `_default_cobb_douglas_price_fn`) already read `params[:Z]`
# and are returned untouched.
function _ks_price_fn_wrapper(price_fn::Function, K_ref::T,
                              params::Dict{Symbol,T},
                              z_channel::Symbol) where {T<:AbstractFloat}
    z_channel === :tfp || return price_fn
    Z0 = get(params, :Z, one(T))
    p0 = price_fn(K_ref, params)
    p_probe = copy(params)
    p_probe[:Z] = Z0 * T(1.01)
    p1 = price_fn(K_ref, p_probe)
    r_diff = haskey(p0, :r) && haskey(p1, :r) ? abs(p1[:r] - p0[:r]) : zero(T)
    w_diff = haskey(p0, :w) && haskey(p1, :w) ? abs(p1[:w] - p0[:w]) : zero(T)
    if r_diff > T(1e-12) || w_diff > T(1e-12)
        return price_fn
    end
    delta_val = get(params, :delta, zero(T))
    return function (K_arg, prm)
        base = price_fn(K_arg, prm)
        z_ratio = get(prm, :Z, Z0) / Z0
        out = copy(base)
        if haskey(out, :r)
            out[:r] = (out[:r] + delta_val) * z_ratio - delta_val
        end
        if haskey(out, :w)
            out[:w] = out[:w] * z_ratio
        end
        return out
    end
end

# Scalar borrowing-constrained consumption solver for separable endogenous labor
# (zero-allocation counterpart of `_solve_constrained_c` in `egm.jl`).
function _ks_solve_constrained_c(ls::LaborSupply{T}, u_prime::F, a::T,
                                 gR::T, net_inc::T, w::T, e::T,
                                 a_min::T) where {T<:AbstractFloat, F}
    we = w * e
    base = gR * a + net_inc - a_min
    lo = T(1e-12)
    if lo - base - we * labor_supply(ls, we, u_prime(lo)) >= zero(T)
        return lo
    end
    hi = max(base, one(T))
    for _ in 1:60
        if hi - base - we * labor_supply(ls, we, u_prime(hi)) >= zero(T)
            break
        end
        hi *= T(2)
    end
    if hi - base - we * labor_supply(ls, we, u_prime(hi)) < zero(T)
        return max(hi, T(1e-10))
    end
    for _ in 1:100
        mid = (lo + hi) * T(0.5)
        (hi - lo) <= eps(T) * max(one(T), hi) && break
        if mid - base - we * labor_supply(ls, we, u_prime(mid)) < zero(T)
            lo = mid
        else
            hi = mid
        end
    end
    return max((lo + hi) * T(0.5), T(1e-10))
end

# =============================================================================
# Krusell-Smith household policy over the extended state (a, e, K, z)
# =============================================================================

function _ks_egm_step!(c_new::Array{T,4}, c_pol::Array{T,4},
                       a_grid::Vector{T}, e_vals::Vector{T},
                       Pi::Matrix{T}, z_trans::Matrix{T},
                       kK_lo::Matrix{Int}, tK::Matrix{T},
                       gross_R_node::Array{T,3}, net_inc_node::Array{T,3},
                       gross_Rp_node::Array{T,4}, w_node::Matrix{T},
                       emu_pool::Vector{Vector{T}},
                       c_endo_pool::Vector{Vector{T}},
                       a_endo_pool::Vector{Vector{T}},
                       beta::T, a_min::T, up::Fu, upi::Fi,
                       ls::Union{Nothing,LaborSupply{T}}, sep::Bool,
                       n_a::Int, n_e::Int, n_K::Int, n_z::Int,
                       nw::Int) where {T<:AbstractFloat, Fu, Fi}
    n_slices = n_e * n_K * n_z
    _parallel_for_worksteal(n_slices; n_workers=nw, threaded=(n_slices > 1)) do idx, w_slot
        rem1 = idx - 1
        je = rem1 % n_e + 1
        rem2 = rem1 ÷ n_e
        kK = rem2 % n_K + 1
        lz = rem2 ÷ n_K + 1

        gR = gross_R_node[je, kK, lz]
        inv_gR = inv(gR)
        net_i = net_inc_node[je, kK, lz]
        w_kl = w_node[kK, lz]
        we = w_kl * e_vals[je]
        k_lo = kK_lo[kK, lz]
        k_hi = k_lo + 1
        t_k = tK[kK, lz]

        emu = emu_pool[w_slot]
        c_endo = c_endo_pool[w_slot]
        a_endo = a_endo_pool[w_slot]

        @inbounds for i in 1:n_a
            acc = zero(T)
            for jp in 1:n_e
                Pje = Pi[je, jp]
                Pje < T(1e-20) && continue
                for lp in 1:n_z
                    ztr = z_trans[lz, lp]
                    ztr < T(1e-20) && continue
                    c_lo = c_pol[i, jp, k_lo, lp]
                    cp = muladd(t_k, c_pol[i, jp, k_hi, lp] - c_lo, c_lo)
                    acc += Pje * ztr * gross_Rp_node[jp, kK, lz, lp] * up(cp)
                end
            end
            emu[i] = acc
        end

        @inbounds for i in 1:n_a
            ce = upi(beta * emu[i])
            c_endo[i] = ce
            if sep
                ni = labor_supply(ls::LaborSupply{T}, we, up(ce))
                a_endo[i] = (ce + a_grid[i] - net_i - we * ni) * inv_gR
            else
                a_endo[i] = (ce + a_grid[i] - net_i) * inv_gR
            end
        end

        # Verify monotonicity of a_endo for O(n_a) two-pointer merge
        mono = true
        @inbounds for i in 2:n_a
            if a_endo[i] < a_endo[i - 1]
                mono = false
                break
            end
        end

        if mono
            ptr = 1
            a_lo_end = a_endo[1]
            a_hi_end = a_endo[n_a]
            @inbounds for i in 1:n_a
                a_val = a_grid[i]
                if a_val < a_lo_end
                    if sep
                        c_new[i, je, kK, lz] = _ks_solve_constrained_c(
                            ls::LaborSupply{T}, up, a_val, gR, net_i, w_kl, e_vals[je], a_min)
                    else
                        c_new[i, je, kK, lz] = max(gR * a_val + net_i - a_min, T(1e-10))
                    end
                elseif a_val >= a_hi_end
                    c_new[i, je, kK, lz] = c_endo[n_a]
                else
                    while ptr < n_a - 1 && a_endo[ptr + 1] <= a_val
                        ptr += 1
                    end
                    denom = a_endo[ptr + 1] - a_endo[ptr]
                    t = denom > zero(T) ? (a_val - a_endo[ptr]) / denom : zero(T)
                    c_new[i, je, kK, lz] = muladd(t, c_endo[ptr + 1] - c_endo[ptr], c_endo[ptr])
                end
            end
        else
            @inbounds for i in 1:n_a
                a_val = a_grid[i]
                if a_val < a_endo[1]
                    if sep
                        c_new[i, je, kK, lz] = _ks_solve_constrained_c(
                            ls::LaborSupply{T}, up, a_val, gR, net_i, w_kl, e_vals[je], a_min)
                    else
                        c_new[i, je, kK, lz] = max(gR * a_val + net_i - a_min, T(1e-10))
                    end
                else
                    c_new[i, je, kK, lz] = _linear_interp(a_endo, c_endo, a_val)
                end
            end
        end
    end
    return nothing
end

"""
    _ks_egm_solve(ip, grid, income, b, z_grid, z_trans, K_grid, price_fn, params;
                  max_iter=100, tol=1e-6, init_policy=nothing,
                  z_channel=:tfp) → (c_pol, converged)

Solve the Krusell-Smith household policy `c(a, e, K, z)` by EGM, given the PLM
coefficients `b` (`log K' = b[1] + b[2] log K + b[3] z`). Routes all cash-on-hand,
after-tax gross returns, non-asset income offsets (dividends/transfers), and
optional endogenous labor (`ip.labor`, GHH or separable) through `ip.budget_fn`.
Precomputes the PLM capital-interpolation brackets `(kK_lo, tK)` once per
`(kK, lz)` outside the EGM loop and merges sorted endogenous grids in `O(n_a)`.

Returns the `n_a × n_e × n_K × n_z` consumption policy and a convergence flag.
"""
function _ks_egm_solve(ip::IndividualProblem{T}, grid::HAGrid{T},
                       income::IncomeProcess{T}, b::AbstractVector{T},
                       z_grid::AbstractVector{T}, z_trans::AbstractMatrix{T},
                       K_grid::AbstractVector{T}, price_fn::Function,
                       params::Dict{Symbol,T};
                       max_iter::Int=100, tol::T=T(1e-6),
                       init_policy=nothing,
                       z_channel::Symbol=:tfp) where {T<:AbstractFloat}
    a_grid = Vector{T}(grid.grids[1])
    n_a = length(a_grid)
    e_vals = Vector{T}(income.states)
    n_e = length(e_vals)
    n_z = length(z_grid)
    n_K = length(K_grid)
    a_min = ip.borrowing_constraint[1]
    beta = ip.beta
    up = ip.utility_prime
    upi = ip.utility_prime_inv
    Pi = Matrix{T}(income.transition)
    z_tr = Matrix{T}(z_trans)

    ls = ip.labor
    has_labor = ls !== nothing
    ghh = has_labor && ls.kind === :ghh
    sep = has_labor && ls.kind === :separable

    K_ref = K_grid[div(n_K + 1, 2)]
    price_fn_eff = _ks_price_fn_wrapper(price_fn, K_ref, params, z_channel)

    # Precompute node-level after-tax gross returns, non-asset income, and GHH disutility
    w_node = zeros(T, n_K, n_z)
    gross_R_node = zeros(T, n_e, n_K, n_z)
    net_inc_node = zeros(T, n_e, n_K, n_z)
    ghh_disutil_node = zeros(T, n_e, n_K, n_z)
    for lz in 1:n_z, kK in 1:n_K
        p = _ks_prices(price_fn_eff, K_grid[kK], z_grid[lz], params, z_channel)
        w_kl = get(p, :w, one(T))
        w_node[kK, lz] = w_kl
        for je in 1:n_e
            ej = e_vals[je]
            b0 = ip.budget_fn(zero(T), ej, p)
            gross_R_node[je, kK, lz] = ip.budget_fn(one(T), ej, p) - b0
            if !has_labor
                net_inc_node[je, kK, lz] = b0
            elseif ghh
                ytil, _, dj = _ghh_net_income(ls::LaborSupply{T}, w_kl * ej)
                net_inc_node[je, kK, lz] = (b0 - w_kl * ej) + ytil
                ghh_disutil_node[je, kK, lz] = dj
            else
                net_inc_node[je, kK, lz] = b0 - w_kl * ej
            end
        end
    end

    # Precompute PLM capital forecast K'(K, z), interpolation brackets (kK_lo, tK),
    # and next-period after-tax gross return gross_Rp(e', K'(K, z), z') ONCE (#1068).
    kK_lo = Matrix{Int}(undef, n_K, n_z)
    tK = Matrix{T}(undef, n_K, n_z)
    gross_Rp_node = zeros(T, n_e, n_K, n_z, n_z)
    for lz in 1:n_z, kK in 1:n_K
        Kp = exp(b[1] + b[2] * log(K_grid[kK]) + b[3] * z_grid[lz])
        kl, tk = _ks_k_bracket(K_grid, Kp)
        kK_lo[kK, lz] = kl
        tK[kK, lz] = tk
        for lp in 1:n_z
            p_next = _ks_prices(price_fn_eff, Kp, z_grid[lp], params, z_channel)
            for jp in 1:n_e
                ejp = e_vals[jp]
                gross_Rp_node[jp, kK, lz, lp] =
                    ip.budget_fn(one(T), ejp, p_next) - ip.budget_fn(zero(T), ejp, p_next)
            end
        end
    end

    # Internal policy array (for GHH, holds composite good x = c - v(n) during iteration)
    c_pol = zeros(T, n_a, n_e, n_K, n_z)
    if init_policy !== nothing && size(init_policy) == (n_a, n_e, n_K, n_z)
        if ghh
            @inbounds for lz in 1:n_z, kK in 1:n_K, je in 1:n_e, ia in 1:n_a
                c_pol[ia, je, kK, lz] = max(init_policy[ia, je, kK, lz] - ghh_disutil_node[je, kK, lz], T(1e-10))
            end
        else
            @inbounds for idx in eachindex(c_pol)
                c_pol[idx] = max(init_policy[idx], T(1e-10))
            end
        end
    else
        @inbounds for lz in 1:n_z, kK in 1:n_K, je in 1:n_e, ia in 1:n_a
            coh = gross_R_node[je, kK, lz] * a_grid[ia] + net_inc_node[je, kK, lz]
            if sep
                coh += w_node[kK, lz] * e_vals[je]
            end
            c_pol[ia, je, kK, lz] = max(T(0.05) * coh, T(1e-10))
        end
    end

    c_new = similar(c_pol)
    n_slices = n_e * n_K * n_z
    nw = _should_thread(n_slices > 1) ? min(n_slices, max(1, Threads.nthreads())) : 1
    emu_pool = [zeros(T, n_a) for _ in 1:nw]
    c_endo_pool = [zeros(T, n_a) for _ in 1:nw]
    a_endo_pool = [zeros(T, n_a) for _ in 1:nw]

    converged = false
    for _ in 1:max_iter
        _ks_egm_step!(c_new, c_pol, a_grid, e_vals, Pi, z_tr,
                      kK_lo, tK, gross_R_node, net_inc_node, gross_Rp_node, w_node,
                      emu_pool, c_endo_pool, a_endo_pool,
                      beta, a_min, up, upi, ls, sep,
                      n_a, n_e, n_K, n_z, nw)
        max_diff = zero(T)
        @inbounds for idx in eachindex(c_pol)
            d = abs(c_new[idx] - c_pol[idx])
            d > max_diff && (max_diff = d)
        end
        copyto!(c_pol, c_new)
        if max_diff < tol
            converged = true
            break
        end
    end

    # Convert GHH composite good x back to actual consumption c = x + v(n)
    if ghh
        @inbounds for lz in 1:n_z, kK in 1:n_K, je in 1:n_e, ia in 1:n_a
            c_pol[ia, je, kK, lz] += ghh_disutil_node[je, kK, lz]
        end
    end

    return c_pol, converged
end

"""
    _ks_savings_at(c_pol, K_t, lz, a_grid, e_vals, K_grid, r_kz, w_kz, a_min) → Matrix

Extract the 2-D savings policy `a'(a, e)` at the realized aggregate state
`(K_t, z_index lz)` from the 4-D consumption policy by interpolating in the `K`
dimension at `K_t`.
"""
function _ks_savings_at(c_pol::Array{T,4}, K_t::T, lz::Int,
                        a_grid::AbstractVector{T}, e_vals::AbstractVector{T},
                        K_grid::AbstractVector{T}, r_kz::T, w_kz::T,
                        a_min::T) where {T<:AbstractFloat}
    n_a = length(a_grid)
    n_e = length(e_vals)
    a_pol = Matrix{T}(undef, n_a, n_e)
    k_lo, t_k = _ks_k_bracket(K_grid, K_t)
    k_hi = k_lo + 1
    gR = one(T) + r_kz
    @inbounds for je in 1:n_e
        we = w_kz * e_vals[je]
        for ia in 1:n_a
            c_lo = c_pol[ia, je, k_lo, lz]
            c = muladd(t_k, c_pol[ia, je, k_hi, lz] - c_lo, c_lo)
            coh = gR * a_grid[ia] + we
            a_pol[ia, je] = max(coh - c, a_min)
        end
    end
    return a_pol
end

# In-place `ip`-aware savings extraction honoring `ip.budget_fn` and `ip.labor`.
function _ks_savings_at!(a_pol::Matrix{T}, c_pol::Array{T,4}, K_t::T, lz::Int,
                         ip::IndividualProblem{T},
                         a_grid::AbstractVector{T}, e_vals::AbstractVector{T},
                         K_grid::AbstractVector{T},
                         prices::Dict{Symbol,T}) where {T<:AbstractFloat}
    n_a = length(a_grid)
    n_e = length(e_vals)
    a_min = ip.borrowing_constraint[1]
    k_lo, t_k = _ks_k_bracket(K_grid, K_t)
    k_hi = k_lo + 1
    ls = ip.labor
    if ls === nothing
        @inbounds for je in 1:n_e
            ej = e_vals[je]
            b0 = ip.budget_fn(zero(T), ej, prices)
            gR = ip.budget_fn(one(T), ej, prices) - b0
            for ia in 1:n_a
                c_lo = c_pol[ia, je, k_lo, lz]
                c = muladd(t_k, c_pol[ia, je, k_hi, lz] - c_lo, c_lo)
                a_pol[ia, je] = max(gR * a_grid[ia] + b0 - c, a_min)
            end
        end
    elseif ls.kind === :ghh
        w_val = get(prices, :w, one(T))
        @inbounds for je in 1:n_e
            ej = e_vals[je]
            b0 = ip.budget_fn(zero(T), ej, prices)
            gR = ip.budget_fn(one(T), ej, prices) - b0
            we = w_val * ej
            nj = labor_supply(ls, we)
            offset_j = (b0 - we) + we * nj
            for ia in 1:n_a
                c_lo = c_pol[ia, je, k_lo, lz]
                c = muladd(t_k, c_pol[ia, je, k_hi, lz] - c_lo, c_lo)
                a_pol[ia, je] = max(gR * a_grid[ia] + offset_j - c, a_min)
            end
        end
    else # separable
        w_val = get(prices, :w, one(T))
        up = ip.utility_prime
        @inbounds for je in 1:n_e
            ej = e_vals[je]
            b0 = ip.budget_fn(zero(T), ej, prices)
            gR = ip.budget_fn(one(T), ej, prices) - b0
            we = w_val * ej
            offset_j = b0 - we
            for ia in 1:n_a
                c_lo = c_pol[ia, je, k_lo, lz]
                c = muladd(t_k, c_pol[ia, je, k_hi, lz] - c_lo, c_lo)
                nj = labor_supply(ls, we, up(c))
                a_pol[ia, je] = max(gR * a_grid[ia] + offset_j + we * nj - c, a_min)
            end
        end
    end
    return a_pol
end

"""
    _ks_simulate(c_pol, ss, grid, income, z_idx_path, z_grid, K_grid, price_fn, params;
                 z_channel=:tfp, ip=nothing) → K_series

Simulate the realized aggregate capital path under the converged Krusell-Smith
household policy `c_pol(a,e,K,z)` and a discrete aggregate-shock index path
`z_idx_path` (indices into `z_grid`). Each period the savings policy at the
realized `(K_t, z_t)` is obtained by `K`-interpolation (routing through
`ip.budget_fn` and `ip.labor` when `ip` is supplied), the Young cross-section is
pushed directly in place via `_young_push!` (zero sparse-matrix allocation), and
`K_{t+1}` is the resulting aggregate.
"""
function _ks_simulate(c_pol::Array{T,4}, ss::HASteadyState{T}, grid::HAGrid{T},
                      income::IncomeProcess{T}, z_idx_path::AbstractVector{Int},
                      z_grid::AbstractVector{T}, K_grid::AbstractVector{T},
                      price_fn::Function, params::Dict{Symbol,T};
                      z_channel::Symbol=:tfp,
                      ip::Union{Nothing,IndividualProblem{T}}=nothing) where {T<:AbstractFloat}
    T_sim = length(z_idx_path)
    a_grid = grid.grids[1]
    n_a = length(a_grid)
    e_vals = income.states
    n_e = length(e_vals)
    Pi = income.transition
    a_min = ip !== nothing ? ip.borrowing_constraint[1] : ss.grid.grids[1][1]
    K_ss = ss.aggregates[:K]
    price_fn_eff = _ks_price_fn_wrapper(price_fn, K_ss, params, z_channel)

    K_series = zeros(T, T_sim)
    K_series[1] = K_ss
    dist = copy(vec(ss.distribution))
    s0 = sum(dist)
    s0 > zero(T) && (dist ./= s0)
    dist_next = similar(dist)
    a_pol = Matrix{T}(undef, n_a, n_e)

    for t in 1:(T_sim - 1)
        K_t = K_series[t]
        lz = z_idx_path[t]
        p = _ks_prices(price_fn_eff, K_t, z_grid[lz], params, z_channel)
        if ip !== nothing
            _ks_savings_at!(a_pol, c_pol, K_t, lz, ip, a_grid, e_vals, K_grid, p)
        else
            k_lo, t_k = _ks_k_bracket(K_grid, K_t)
            k_hi = k_lo + 1
            gR = one(T) + p[:r]
            w_t = p[:w]
            @inbounds for je in 1:n_e
                we = w_t * e_vals[je]
                for ia in 1:n_a
                    c_lo = c_pol[ia, je, k_lo, lz]
                    c = muladd(t_k, c_pol[ia, je, k_hi, lz] - c_lo, c_lo)
                    a_pol[ia, je] = max(gR * a_grid[ia] + we - c, a_min)
                end
            end
        end
        _young_push!(dist_next, dist, a_pol, grid, Pi)
        sn = sum(dist_next)
        if sn > zero(T) && abs(sn - one(T)) > T(1e-12)
            dist_next ./= sn
        end
        dist, dist_next = dist_next, dist

        K_next = zero(T)
        @inbounds for je in 1:n_e
            base = (je - 1) * n_a
            for ia in 1:n_a
                K_next += dist[base + ia] * a_grid[ia]
            end
        end
        K_next = max(K_next, T(1e-6))
        isfinite(K_next) || (K_next = K_ss)
        K_series[t + 1] = K_next
    end
    return K_series
end

# =============================================================================
# _krusell_smith_solve — simulation-based PLM iteration
# =============================================================================

"""
    _krusell_smith_solve(ss, ip, grid, income, price_fn, params;
        T_sim=11000, T_burn=1000, max_outer=20, rho_z=0.95, sigma_z=0.007,
        tol=1e-5, damping=0.5, model=:aiyagari, rho_e=0.9, sigma_e=0.01,
        n_z=3, n_K=7, z_channel=:tfp, seed=1234) → NamedTuple

Solve a heterogeneous agent model with aggregate uncertainty using the
Krusell-Smith (1998) algorithm. Defaults to `z_channel=:tfp` (total factor
productivity shock `Z ← Z·exp(z)`, matching Reiter and SSJ linearizations) and
an adaptive capital grid sized to `σ_z / √(1 − ρ_z²)` with `n_K = 7` nodes.
"""
function _krusell_smith_solve(ss::HASteadyState{T},
                               ip::IndividualProblem{T},
                               grid::HAGrid{T},
                               income::IncomeProcess{T},
                               price_fn::Function,
                               params::Dict{Symbol,T};
                               T_sim::Int=11000,
                               T_burn::Int=1000,
                               max_outer::Int=20,
                               rho_z::Real=0.95,
                               sigma_z::Real=0.007,
                               tol::Real=1e-5,
                               damping::Real=0.5,
                               model::Symbol=:aiyagari,
                               rho_e::Real=0.9,
                               sigma_e::Real=0.01,
                               n_z::Int=3,
                               n_K::Int=7,
                               z_channel::Symbol=:tfp,
                               seed::Int=1234) where {T<:AbstractFloat}
    if grid.n_dims == 2
        return _krusell_smith_two_asset(ss, ip, grid, income, price_fn, params;
            T_sim=T_sim, T_burn=T_burn, max_outer=max_outer,
            rho_z=rho_z, sigma_z=sigma_z, tol=tol, damping=damping,
            n_z=n_z, z_channel=z_channel, seed=seed)
    end
    grid.n_dims == 1 || throw(ArgumentError(
        "solve (Krusell-Smith): requires a 1- or 2-asset grid, got grid.n_dims = $(grid.n_dims) — pass a 1-D or 2-D HAGrid."))
    ip.n_asset_dims == 1 || throw(ArgumentError(
        "solve (Krusell-Smith): one-asset Krusell-Smith requires n_asset_dims == 1, got $(ip.n_asset_dims) — pass a matching IndividualProblem."))
    T_sim > T_burn || throw(ArgumentError(
        "solve (Krusell-Smith): T_sim ($T_sim) must exceed T_burn ($T_burn) — increase T_sim or decrease T_burn."))

    if model === :huggett
        return _krusell_smith_huggett(ss, ip, grid, income;
            T_sim=T_sim, T_burn=T_burn, max_outer=max_outer,
            rho_e=rho_e, sigma_e=sigma_e, tol=tol, damping=damping,
            n_z=max(n_z, 5), seed=seed)
    end

    rho_z_T = T(rho_z)
    sigma_z_T = T(sigma_z)
    tol_T = T(tol)
    damping_T = T(damping)

    rng = Random.Xoshiro(seed)
    K_ss = ss.aggregates[:K]
    price_fn_eff = _ks_price_fn_wrapper(price_fn, K_ss, params, z_channel)

    # Aggregate-state grids: Rouwenhorst log-TFP z and adaptive log-spaced K grid
    z_grid, z_trans = _ks_build_z_grid(rho_z_T, sigma_z_T, n_z)
    K_grid = _ks_build_K_grid(K_ss, rho_z_T, sigma_z_T, n_K)

    # Discrete aggregate-shock index path (Markov chain on z_grid), fixed across outer iterations
    z_idx = zeros(Int, T_sim)
    z_idx[1] = div(n_z + 1, 2)
    z_cdf = cumsum(z_trans; dims=2)
    for t in 2:T_sim
        u = rand(rng, T)
        j = z_idx[t - 1]
        z_idx[t] = clamp(searchsortedfirst(view(z_cdf, j, :), u), 1, n_z)
    end
    z_real = T[z_grid[z_idx[t]] for t in 1:T_sim]

    # Initialize PLM: log K' = b[1] + b[2] log K + b[3] z
    b = T[zero(T), one(T), zero(T)]

    converged = false
    final_iter = 0
    best_r2 = zero(T)

    # Warm-start 4-D policy from steady-state consumption
    c_ss = ss.policies[:consumption]
    n_a0 = size(c_ss, 1); n_e0 = size(c_ss, 2)
    c_pol = Array{T,4}(undef, n_a0, n_e0, length(K_grid), n_z)
    for lz in 1:n_z, kK in 1:length(K_grid)
        @views c_pol[:, :, kK, lz] .= c_ss
    end

    for outer in 1:max_outer
        final_iter = outer

        c_pol, _ = _ks_egm_solve(ip, grid, income, b, z_grid, z_trans, K_grid,
                                 price_fn_eff, params; max_iter=1000, tol=T(1e-6),
                                 init_policy=c_pol, z_channel=z_channel)
        K_series = _ks_simulate(c_pol, ss, grid, income, z_idx, z_grid, K_grid,
                                price_fn_eff, params; z_channel=z_channel, ip=ip)
        log_K_series = log.(K_series)

        n_obs = T_sim - T_burn - 1
        n_obs < 10 && break

        idx_start = T_burn + 1
        idx_end = T_sim - 1
        y_ols = log_K_series[(idx_start + 1):(idx_end + 1)]
        X_ols = hcat(ones(T, n_obs), log_K_series[idx_start:idx_end],
                     z_real[idx_start:idx_end])
        b_new = X_ols \ y_ols

        y_hat = X_ols * b_new
        ss_res = sum((y_ols .- y_hat) .^ 2)
        ss_tot = sum((y_ols .- mean(y_ols)) .^ 2)
        best_r2 = ss_tot > zero(T) ? one(T) - ss_res / ss_tot : one(T)

        coef_diff = maximum(abs.(b_new .- b))
        if coef_diff < tol_T
            converged = true
            b = b_new
            break
        end
        b = damping_T .* b_new .+ (one(T) - damping_T) .* b
    end

    plm_coefficients = Dict{Symbol,Vector{T}}(:K => copy(b))
    r_squared = Dict{Symbol,T}(:K => best_r2)
    return (; plm_coefficients, r_squared, converged, iterations=final_iter)
end

# =============================================================================
# Huggett (1993) PLM-conditioned Krusell-Smith
# =============================================================================

"""
    _ks_huggett_egm_solve(ip, grid, income, b, z_grid, z_trans;
                          base_prices, max_iter=500, tol=1e-7,
                          init_policy=nothing) → (c_plm, converged)

Solve the PLM-conditioned Huggett household consumption policy `c_plm(a, e, z)`
over `(a, e, z)` under the perceived rate law `r(z) = b[1] + b[2] z` and
aggregate endowment `w(z) = exp(z)`, integrating Euler expectations over BOTH
idiosyncratic transitions `Π` and aggregate transitions `z_trans`.
"""
function _ks_huggett_egm_solve(ip::IndividualProblem{T}, grid::HAGrid{T},
                               income::IncomeProcess{T}, b::AbstractVector{T},
                               z_grid::AbstractVector{T}, z_trans::AbstractMatrix{T};
                               base_prices::Dict{Symbol,T}=Dict{Symbol,T}(:r => zero(T), :w => one(T)),
                               max_iter::Int=500, tol::T=T(1e-7),
                               init_policy=nothing) where {T<:AbstractFloat}
    a_grid = Vector{T}(grid.grids[1])
    n_a = length(a_grid)
    e_vals = Vector{T}(income.states)
    n_e = length(e_vals)
    n_z = length(z_grid)
    a_min = ip.borrowing_constraint[1]
    beta = ip.beta
    up = ip.utility_prime
    upi = ip.utility_prime_inv
    Pi = Matrix{T}(income.transition)
    z_tr = Matrix{T}(z_trans)

    ls = ip.labor
    has_labor = ls !== nothing
    ghh = has_labor && ls.kind === :ghh
    sep = has_labor && ls.kind === :separable

    r_ceil = one(T) / beta - one(T) - T(1e-5)
    r_floor = T(-0.2)
    b1 = length(b) >= 1 ? b[1] : get(base_prices, :r, zero(T))
    b2 = length(b) >= 2 ? b[2] : zero(T)

    w_z = zeros(T, n_z)
    gross_R_z = zeros(T, n_e, n_z)
    net_inc_z = zeros(T, n_e, n_z)
    ghh_disutil_z = zeros(T, n_e, n_z)
    for lz in 1:n_z
        rz = clamp(b1 + b2 * z_grid[lz], r_floor, r_ceil)
        wz = exp(z_grid[lz])
        w_z[lz] = wz
        p = copy(base_prices)
        p[:r] = rz
        p[:w] = wz
        for je in 1:n_e
            ej = e_vals[je]
            b0 = ip.budget_fn(zero(T), ej, p)
            gross_R_z[je, lz] = ip.budget_fn(one(T), ej, p) - b0
            if !has_labor
                net_inc_z[je, lz] = b0
            elseif ghh
                ytil, _, dj = _ghh_net_income(ls::LaborSupply{T}, wz * ej)
                net_inc_z[je, lz] = (b0 - wz * ej) + ytil
                ghh_disutil_z[je, lz] = dj
            else
                net_inc_z[je, lz] = b0 - wz * ej
            end
        end
    end

    c_plm = zeros(T, n_a, n_e, n_z)
    if init_policy !== nothing && size(init_policy) == (n_a, n_e, n_z)
        if ghh
            @inbounds for lz in 1:n_z, je in 1:n_e, ia in 1:n_a
                c_plm[ia, je, lz] = max(init_policy[ia, je, lz] - ghh_disutil_z[je, lz], T(1e-10))
            end
        else
            @inbounds for idx in eachindex(c_plm)
                c_plm[idx] = max(init_policy[idx], T(1e-10))
            end
        end
    else
        @inbounds for lz in 1:n_z, je in 1:n_e, ia in 1:n_a
            coh = gross_R_z[je, lz] * a_grid[ia] + net_inc_z[je, lz]
            sep && (coh += w_z[lz] * e_vals[je])
            c_plm[ia, je, lz] = max(T(0.05) * coh, T(1e-10))
        end
    end

    c_new = similar(c_plm)
    emu = zeros(T, n_a)
    c_endo = zeros(T, n_a)
    a_endo = zeros(T, n_a)
    converged = false

    for _ in 1:max_iter
        for lz in 1:n_z, je in 1:n_e
            gR = gross_R_z[je, lz]
            inv_gR = inv(gR)
            net_i = net_inc_z[je, lz]
            wz = w_z[lz]
            we = wz * e_vals[je]

            # Ex-ante bond timing: r(z_t) governs return on savings a'_t chosen at z_t,
            # while continuation marginal utility is averaged over (e', z') via Π ⊗ z_trans.
            @inbounds for i in 1:n_a
                acc = zero(T)
                for jp in 1:n_e
                    Pje = Pi[je, jp]
                    Pje < T(1e-20) && continue
                    gR_eul = gross_R_z[jp, lz]
                    for lp in 1:n_z
                        ztr = z_tr[lz, lp]
                        ztr < T(1e-20) && continue
                        acc += Pje * ztr * gR_eul * up(c_plm[i, jp, lp])
                    end
                end
                emu[i] = acc
            end

            @inbounds for i in 1:n_a
                ce = upi(beta * emu[i])
                c_endo[i] = ce
                if sep
                    ni = labor_supply(ls::LaborSupply{T}, we, up(ce))
                    a_endo[i] = (ce + a_grid[i] - net_i - we * ni) * inv_gR
                else
                    a_endo[i] = (ce + a_grid[i] - net_i) * inv_gR
                end
            end

            ptr = 1
            a_lo_end = a_endo[1]
            a_hi_end = a_endo[n_a]
            @inbounds for i in 1:n_a
                a_val = a_grid[i]
                if a_val < a_lo_end
                    if sep
                        c_new[i, je, lz] = _ks_solve_constrained_c(
                            ls::LaborSupply{T}, up, a_val, gR, net_i, wz, e_vals[je], a_min)
                    else
                        c_new[i, je, lz] = max(gR * a_val + net_i - a_min, T(1e-10))
                    end
                elseif a_val >= a_hi_end
                    c_new[i, je, lz] = c_endo[n_a]
                else
                    while ptr < n_a - 1 && a_endo[ptr + 1] <= a_val
                        ptr += 1
                    end
                    denom = a_endo[ptr + 1] - a_endo[ptr]
                    t = denom > zero(T) ? (a_val - a_endo[ptr]) / denom : zero(T)
                    c_new[i, je, lz] = muladd(t, c_endo[ptr + 1] - c_endo[ptr], c_endo[ptr])
                end
            end
        end

        max_diff = zero(T)
        @inbounds for idx in eachindex(c_plm)
            d = abs(c_new[idx] - c_plm[idx])
            d > max_diff && (max_diff = d)
        end
        copyto!(c_plm, c_new)
        if max_diff < tol
            converged = true
            break
        end
    end

    if ghh
        @inbounds for lz in 1:n_z, je in 1:n_e, ia in 1:n_a
            c_plm[ia, je, lz] += ghh_disutil_z[je, lz]
        end
    end
    return c_plm, converged
end

# One forward-looking EGM step for Huggett clearing given precomputed `emu_base[i, je]`
# (= E[u'(c_plm(a'_i, e', z')) | e_j, z_t]). With ex-ante rate `r_eul` entering the Euler
# equation and predetermined rate `r_bud` paying on entering bonds, aggregate bond demand
# A(r_eul) is strictly increasing in `r_eul`.
function _ks_huggett_one_step!(a_pol::Matrix{T}, c_endo::Vector{T}, a_endo::Vector{T},
                               emu_base::Matrix{T}, ip::IndividualProblem{T},
                               a_grid::Vector{T}, e_vals::Vector{T},
                               r_eul::T, r_bud::T, w_t::T,
                               base_prices::Dict{Symbol,T},
                               dist::Vector{T}) where {T<:AbstractFloat}
    n_a = length(a_grid)
    n_e = length(e_vals)
    a_min = ip.borrowing_constraint[1]
    beta = ip.beta
    up = ip.utility_prime
    upi = ip.utility_prime_inv
    ls = ip.labor
    has_labor = ls !== nothing
    ghh = has_labor && ls.kind === :ghh
    sep = has_labor && ls.kind === :separable

    p_bud = copy(base_prices); p_bud[:r] = r_bud; p_bud[:w] = w_t
    p_eul = copy(base_prices); p_eul[:r] = r_eul; p_eul[:w] = w_t

    agg_A = zero(T)
    for je in 1:n_e
        ej = e_vals[je]
        b0 = ip.budget_fn(zero(T), ej, p_bud)
        gR_bud = ip.budget_fn(one(T), ej, p_bud) - b0
        inv_gR_bud = inv(gR_bud)
        gR_eul = ip.budget_fn(one(T), ej, p_eul) - ip.budget_fn(zero(T), ej, p_eul)
        we = w_t * ej
        net_i = b0
        if ghh
            ytil, _, _ = _ghh_net_income(ls::LaborSupply{T}, we)
            net_i = (b0 - we) + ytil
        elseif sep
            net_i = b0 - we
        end

        @inbounds for i in 1:n_a
            ce = upi(beta * gR_eul * emu_base[i, je])
            c_endo[i] = ce
            if sep
                ni = labor_supply(ls::LaborSupply{T}, we, up(ce))
                a_endo[i] = (ce + a_grid[i] - net_i - we * ni) * inv_gR_bud
            else
                a_endo[i] = (ce + a_grid[i] - net_i) * inv_gR_bud
            end
        end

        ptr = 1
        a_lo_end = a_endo[1]
        a_hi_end = a_endo[n_a]
        base_d = (je - 1) * n_a
        @inbounds for i in 1:n_a
            a_val = a_grid[i]
            ap = a_min
            if a_val >= a_lo_end
                if a_val >= a_hi_end
                    c_val = c_endo[n_a]
                else
                    while ptr < n_a - 1 && a_endo[ptr + 1] <= a_val
                        ptr += 1
                    end
                    denom = a_endo[ptr + 1] - a_endo[ptr]
                    t = denom > zero(T) ? (a_val - a_endo[ptr]) / denom : zero(T)
                    c_val = muladd(t, c_endo[ptr + 1] - c_endo[ptr], c_endo[ptr])
                end
                if sep
                    ni = labor_supply(ls::LaborSupply{T}, we, up(c_val))
                    ap = max(gR_bud * a_val + net_i + we * ni - c_val, a_min)
                else
                    ap = max(gR_bud * a_val + net_i - c_val, a_min)
                end
            end
            a_pol[i, je] = ap
            agg_A += dist[base_d + i] * ap
        end
    end
    return agg_A
end

"""
    _simulate_explicit_r(ss, ip, grid, income, z, b;
                         c_plm=nothing, z_grid=nothing, z_trans=nothing,
                         rho_e=0.9, sigma_e=0.01) → Vector

Simulate the explicit per-period market-clearing rate path of a Huggett economy
under the aggregate endowment shock path `z` and PLM `r(z) = b[1] + b[2] z`.
Household expectations are conditioned on the PLM policy `c_plm(a, e, z')`
integrated over `(e', z')` via `Π ⊗ z_trans` (replacing myopic per-period
stationary EGM solves), each period's zero-net-supply bond market `∫ a'_t dμ_t = 0`
is cleared by safeguarded secant/bisection on one forward-looking EGM step, and
the cross-section is pushed directly via `_young_push!`.
"""
function _simulate_explicit_r(ss::HASteadyState{T}, ip::IndividualProblem{T},
                               grid::HAGrid{T}, income::IncomeProcess{T},
                               z::AbstractVector{T}, b::AbstractVector{T};
                               c_plm::Union{Nothing,Array{T,3}}=nothing,
                               z_grid::Union{Nothing,AbstractVector{T}}=nothing,
                               z_trans::Union{Nothing,AbstractMatrix{T}}=nothing,
                               rho_e::Real=0.9, sigma_e::Real=0.01) where {T<:AbstractFloat}
    T_sim = length(z)
    a_grid = Vector{T}(grid.grids[1])
    n_a = length(a_grid)
    e_vals = Vector{T}(income.states)
    n_e = length(e_vals)
    Pi = Matrix{T}(income.transition)
    r_ss = ss.prices[:r]
    base_prices = copy(ss.prices)

    zg, zt = if z_grid === nothing || z_trans === nothing
        _ks_build_z_grid(T(rho_e), T(sigma_e), 5)
    else
        Vector{T}(z_grid), Matrix{T}(z_trans)
    end
    n_z = length(zg)

    if c_plm === nothing
        c_ss = ss.policies[:consumption]
        c0 = Array{T,3}(undef, n_a, n_e, n_z)
        for lz in 1:n_z
            @views c0[:, :, lz] .= c_ss
        end
        c_plm, _ = _ks_huggett_egm_solve(ip, grid, income, b, zg, zt;
                                         base_prices=base_prices, init_policy=c0)
    end

    # Precompute u'(x_plm) on (a', e', z') once for fast date-t EMU expectations
    up = ip.utility_prime
    ls = ip.labor
    ghh = ls !== nothing && ls.kind === :ghh
    up_plm = Array{T,3}(undef, n_a, n_e, n_z)
    @inbounds for lz in 1:n_z
        wz = exp(zg[lz])
        for jp in 1:n_e
            dj = ghh ? _ghh_net_income(ls::LaborSupply{T}, wz * e_vals[jp])[3] : zero(T)
            for i in 1:n_a
                up_plm[i, jp, lz] = up(max(c_plm[i, jp, lz] - dj, T(1e-10)))
            end
        end
    end

    dist = copy(vec(ss.distribution))
    s0 = sum(dist)
    s0 > zero(T) && (dist ./= s0)
    dist_next = similar(dist)
    a_pol = Matrix{T}(undef, n_a, n_e)
    c_endo = Vector{T}(undef, n_a)
    a_endo = Vector{T}(undef, n_a)
    emu_base = Matrix{T}(undef, n_a, n_e)
    w_z = Vector{T}(undef, n_z)

    r_ceil = one(T) / ip.beta - one(T) - T(1e-5)
    r_floor = T(-0.2)
    b1 = length(b) >= 1 ? b[1] : r_ss
    b2 = length(b) >= 2 ? b[2] : zero(T)

    r_series = zeros(T, T_sim)
    r_prev = r_ss
    for t in 1:T_sim
        zt_val = z[t]
        w_t = exp(zt_val)

        # Conditional transition probabilities P(z' = zg[lp] | z_t) via row interpolation
        kz, tz = _ks_k_bracket(zg, zt_val)
        @inbounds for lp in 1:n_z
            w_z[lp] = muladd(tz, zt[kz + 1, lp] - zt[kz, lp], zt[kz, lp])
        end

        # Precompute E[u'(c_plm(a', e', z')) | e_j, z_t] once for date t
        @inbounds for je in 1:n_e, i in 1:n_a
            acc = zero(T)
            for jp in 1:n_e
                Pje = Pi[je, jp]
                Pje < T(1e-20) && continue
                u_z = zero(T)
                for lp in 1:n_z
                    u_z += w_z[lp] * up_plm[i, jp, lp]
                end
                acc += Pje * u_z
            end
            emu_base[i, je] = acc
        end

        # Clear ∫ a'(·; r_t) dμ_t = 0 via safeguarded secant/bisection
        r0 = clamp(b1 + b2 * zt_val, r_floor, r_ceil)
        f0 = _ks_huggett_one_step!(a_pol, c_endo, a_endo, emu_base, ip,
                                   a_grid, e_vals, r0, r_prev, w_t, base_prices, dist)
        r_t = r0
        if abs(f0) > T(1e-10)
            step = f0 > zero(T) ? -T(2e-3) : T(2e-3)
            r1 = clamp(r0 + step, r_floor, r_ceil)
            if abs(r1 - r0) < T(1e-12)
                r1 = clamp(r0 - step, r_floor, r_ceil)
            end
            f1 = _ks_huggett_one_step!(a_pol, c_endo, a_endo, emu_base, ip,
                                       a_grid, e_vals, r1, r_prev, w_t, base_prices, dist)

            # Expand bracket if needed until opposite signs or bounds reached
            lo_r, hi_r = r0 < r1 ? (r0, r1) : (r1, r0)
            f_lo, f_hi = r0 < r1 ? (f0, f1) : (f1, f0)
            if f_lo * f_hi > zero(T)
                for _ in 1:8
                    if f_lo > zero(T) && lo_r > r_floor
                        hi_r, f_hi = lo_r, f_lo
                        lo_r = max(r_floor, lo_r - T(0.02))
                        f_lo = _ks_huggett_one_step!(a_pol, c_endo, a_endo, emu_base, ip,
                                                     a_grid, e_vals, lo_r, r_prev, w_t, base_prices, dist)
                    elseif f_hi < zero(T) && hi_r < r_ceil
                        lo_r, f_lo = hi_r, f_hi
                        hi_r = min(r_ceil, hi_r + T(0.02))
                        f_hi = _ks_huggett_one_step!(a_pol, c_endo, a_endo, emu_base, ip,
                                                     a_grid, e_vals, hi_r, r_prev, w_t, base_prices, dist)
                    else
                        break
                    end
                    f_lo * f_hi <= zero(T) && break
                end
            end

            if f_lo * f_hi <= zero(T)
                # Safeguarded secant / bisection inside [lo_r, hi_r]
                ra, fa = lo_r, f_lo
                rb, fb = hi_r, f_hi
                r_t = abs(fa) < abs(fb) ? ra : rb
                for iter in 1:25
                    (rb - ra) <= T(1e-11) * max(one(T), abs(rb)) && break
                    # Secant candidate safeguarded to interior 10%-90% of bracket
                    cand = if abs(fb - fa) > T(1e-15) && isodd(iter)
                        s = rb - fb * (rb - ra) / (fb - fa)
                        margin = T(0.05) * (rb - ra)
                        (s > ra + margin && s < rb - margin) ? s : T(0.5) * (ra + rb)
                    else
                        T(0.5) * (ra + rb)
                    end
                    fc = _ks_huggett_one_step!(a_pol, c_endo, a_endo, emu_base, ip,
                                               a_grid, e_vals, cand, r_prev, w_t, base_prices, dist)
                    r_t = cand
                    abs(fc) < T(1e-10) && break
                    if fa * fc <= zero(T)
                        rb, fb = cand, fc
                    else
                        ra, fa = cand, fc
                    end
                end
            else
                r_t = abs(f_lo) < abs(f_hi) ? lo_r : hi_r
            end
            # Populate a_pol at the cleared rate r_t
            _ks_huggett_one_step!(a_pol, c_endo, a_endo, emu_base, ip,
                                  a_grid, e_vals, r_t, r_prev, w_t, base_prices, dist)
        end

        r_series[t] = r_t
        r_prev = r_t
        _young_push!(dist_next, dist, a_pol, grid, Pi)
        sn = sum(dist_next)
        if sn > zero(T) && abs(sn - one(T)) > T(1e-12)
            dist_next ./= sn
        end
        dist, dist_next = dist_next, dist
    end
    return r_series
end

# =============================================================================
# _krusell_smith_huggett — Huggett (1993) variant: PLM forecasts the clearing rate
# =============================================================================

"""
    _krusell_smith_huggett(ss, ip, grid, income; T_sim, T_burn, max_outer,
        rho_e, sigma_e, tol, damping, n_z, seed) → NamedTuple

Krusell-Smith algorithm for the Huggett (1993) economy with an aggregate
endowment shock. The perceived law of motion forecasts the clearing risk-free
rate from the endowment shock:

    r_t = b[1] + b[2] · z_t,      z_t = ρ_e z_{t-1} + σ_e ε_t,   w_t = exp(z_t).

Each outer iteration solves the forward-looking household consumption policy
`c_plm(a, e, z)` conditioned on the PLM over `(z, z')`, simulates the Young
cross-section forward while clearing `∫ a'_t dμ_t = 0` at every date with one
forward-looking EGM step, and updates `b` via damped OLS until convergence.
"""
function _krusell_smith_huggett(ss::HASteadyState{T}, ip::IndividualProblem{T},
                                 grid::HAGrid{T}, income::IncomeProcess{T};
                                 T_sim::Int=4000, T_burn::Int=500, max_outer::Int=8,
                                 rho_e::Real=0.9, sigma_e::Real=0.01,
                                 tol::Real=1e-5, damping::Real=0.5,
                                 n_z::Int=5, seed::Int=1234) where {T<:AbstractFloat}
    rho = T(rho_e); sig = T(sigma_e); tol_T = T(tol); damping_T = T(damping)
    rng = Random.Xoshiro(seed)
    r_ss = ss.prices[:r]

    # Rouwenhorst expectation grid for aggregate endowment z
    z_grid, z_trans = _ks_build_z_grid(rho, sig, max(n_z, 3))

    # Aggregate endowment shock path (log endowment)
    z = zeros(T, T_sim); innov = randn(rng, T, T_sim)
    for t in 2:T_sim
        z[t] = rho * z[t - 1] + sig * innov[t]
    end

    b = T[r_ss, zero(T)]
    best_r2 = zero(T); converged = false; final_iter = 0
    # Expectations feedback in Huggett has ∂b_new[2]/∂b[2] ≈ -3.5, so damping > 0.2
    # exhibits cobweb sign-flipping oscillations; cap initial relaxation and use a
    # safeguarded secant step on b[2] from iteration 2 onward (#1071).
    damping_eff = min(damping_T, T(0.18))
    b2_prev = zero(T); f2_prev = zero(T); has_prev_sec = false

    c_ss = ss.policies[:consumption]
    n_a = size(c_ss, 1); n_e = size(c_ss, 2); nz = length(z_grid)
    c_plm = Array{T,3}(undef, n_a, n_e, nz)
    for lz in 1:nz
        @views c_plm[:, :, lz] .= c_ss
    end

    for outer in 1:max_outer
        final_iter = outer
        c_plm, _ = _ks_huggett_egm_solve(ip, grid, income, b, z_grid, z_trans;
                                         base_prices=ss.prices, max_iter=500,
                                         tol=T(1e-7), init_policy=c_plm)
        r_series = _simulate_explicit_r(ss, ip, grid, income, z, b;
                                        c_plm=c_plm, z_grid=z_grid, z_trans=z_trans,
                                        rho_e=rho, sigma_e=sig)

        idx = (T_burn + 1):T_sim
        X = hcat(ones(T, length(idx)), z[idx])
        y = r_series[idx]
        b_new = X \ y
        yhat = X * b_new
        ss_res = sum((y .- yhat) .^ 2)
        ss_tot = sum((y .- mean(y)) .^ 2)
        best_r2 = ss_tot > zero(T) ? one(T) - ss_res / ss_tot : one(T)

        if maximum(abs.(b_new .- b)) < tol_T
            b = b_new; converged = true; break
        end
        b1_next = damping_eff * b_new[1] + (one(T) - damping_eff) * b[1]
        f2_cur = b_new[2] - b[2]
        b2_damped = damping_eff * b_new[2] + (one(T) - damping_eff) * b[2]
        b2_next = b2_damped
        if has_prev_sec && abs(f2_cur - f2_prev) > T(1e-10)
            b2_sec = b[2] - f2_cur * (b[2] - b2_prev) / (f2_cur - f2_prev)
            if isfinite(b2_sec) && abs(b2_sec - b[2]) <= T(2) * max(abs(b2_damped - b[2]), T(0.1))
                b2_next = b2_sec
            end
        end
        b2_prev = b[2]
        f2_prev = f2_cur
        has_prev_sec = true
        b = T[b1_next, b2_next]
    end

    return (; plm_coefficients=Dict{Symbol,Vector{T}}(:r => copy(b)),
              r_squared=Dict{Symbol,T}(:r => best_r2), converged, iterations=final_iter)
end

# =============================================================================
# _krusell_smith_two_asset — PLM-conditioned two-asset KS with liquid clearing
# =============================================================================

"""
    _krusell_smith_two_asset(...) → NamedTuple

Krusell–Smith solver for a two-asset heterogeneous-agent economy.
Conditions the household value function `V_plm(b, a, e, K, z)` on BOTH the
illiquid capital PLM `log K' = b_K[1] + b_K[2] log K + b_K[3] z` and the liquid
bond rate PLM `r_b = b_rb[1] + b_rb[2](log K − log K_ss) + b_rb[3] z`,
integrating continuation values over BOTH idiosyncratic transitions `Π` and
aggregate transitions `z_trans`. During simulation, clears the liquid bond
market `∫ b' dμ_t = B_target` (with fiscal balance `τ = r_b B_supply`) and
pushes the 2-D Young distribution directly via `_young_push!`.
"""
function _krusell_smith_two_asset(ss::HASteadyState{T}, ip::IndividualProblem{T},
                                  grid::HAGrid{T}, income::IncomeProcess{T},
                                  price_fn::Function, params::Dict{Symbol,T};
                                  T_sim::Int=200, T_burn::Int=40, max_outer::Int=5,
                                  rho_z::Real=0.95, sigma_z::Real=0.007,
                                  tol::Real=1e-3, damping::Real=0.5,
                                  n_z::Int=3, z_channel::Symbol=:tfp,
                                  seed::Int=1234) where {T<:AbstractFloat}
    rng = Random.Xoshiro(seed)
    K_ss = max(ss.aggregates[:K], T(1e-6))
    logKss = log(K_ss)
    rho_z_T = T(rho_z)
    sigma_z_T = T(sigma_z)
    price_fn_eff = _ks_price_fn_wrapper(price_fn, K_ss, params, z_channel)

    nz = max(n_z, 2)
    z_grid, z_trans = _ks_build_z_grid(rho_z_T, sigma_z_T, nz)
    n_K_2a = 3
    K_grid = _ks_build_K_grid(K_ss, rho_z_T, sigma_z_T, n_K_2a)

    z_idx = ones(Int, T_sim)
    z_idx[1] = div(nz + 1, 2)
    z_cdf = cumsum(z_trans; dims=2)
    for t in 2:T_sim
        u = rand(rng, T)
        j = z_idx[t - 1]
        z_idx[t] = clamp(searchsortedfirst(view(z_cdf, j, :), u), 1, nz)
    end
    z_real = T[z_grid[z_idx[t]] for t in 1:T_sim]

    has_rb = haskey(ss.prices, :r_b)
    rb_ss = has_rb ? ss.prices[:r_b] : zero(T)
    B_supply = T(get(ss.aggregates, :B_supply, get(params, :B_supply, zero(T))))
    B_target = T(get(ss.aggregates, :B, B_supply))
    r_ceil = one(T) / ip.beta - one(T) - T(1e-4)

    # PLMs: log K' = b_K[1] + b_K[2] log K + b_K[3] z
    #       r_b    = b_rb[1] + b_rb[2] (log K - log K_ss) + b_rb[3] z
    b1_init = T(0.95)
    b_K = T[(one(T) - b1_init) * logKss, b1_init, zero(T)]
    b_rb = T[rb_ss, zero(T), zero(T)]

    n_b = grid.n_points[1]
    n_a = grid.n_points[2]
    n_e = length(income.states)
    b_grid = grid.grids[1]
    a_grid = grid.grids[2]
    Pi = income.transition

    # Initialize 5-D PLM value function V_plm[ib, ia, je, kK, lz] from SS value function
    V_ss = ss.value_fn
    V_plm = Array{T,5}(undef, n_b, n_a, n_e, n_K_2a, nz)
    for lz in 1:nz, kK in 1:n_K_2a
        @views V_plm[:, :, :, kK, lz] .= V_ss
    end
    V_plm_new = similar(V_plm)
    V_ez = Array{T,3}(undef, n_b, n_a, n_e)

    # Helper to construct two-asset price dict at (K_val, z_val, rb_val)
    function _make_2a_prices(K_val::T, z_val::T, rb_val::T)
        p = copy(_ks_prices(price_fn_eff, max(K_val, T(1e-6)), z_val, params, z_channel))
        r_a_val = haskey(p, :r) ? p[:r] : get(ss.prices, :r_a, zero(T))
        p[:r_a] = r_a_val
        p[:r] = r_a_val
        if has_rb
            p[:r_b] = rb_val
            p[:tau] = !iszero(B_supply) ? rb_val * B_supply : get(ss.prices, :tau, zero(T))
        else
            p[:tau] = get(ss.prices, :tau, zero(T))
        end
        p[:w] = get(p, :w, get(ss.prices, :w, one(T)))
        return p
    end

    # Helper to build z'-expected continuation V_ez at (Kp, lz) using z_trans[lz, :]
    function _fill_V_ez!(V_out::Array{T,3}, V_src::Array{T,5}, Kp::T, lz::Int)
        k_lo, t_k = _ks_k_bracket(K_grid, Kp)
        k_hi = k_lo + 1
        fill!(V_out, zero(T))
        @inbounds for lp in 1:nz
            ztr = z_trans[lz, lp]
            ztr < T(1e-20) && continue
            for je in 1:n_e, ia in 1:n_a, ib in 1:n_b
                v_lo = V_src[ib, ia, je, k_lo, lp]
                v_interp = muladd(t_k, V_src[ib, ia, je, k_hi, lp] - v_lo, v_lo)
                V_out[ib, ia, je] += ztr * v_interp
            end
        end
        return V_out
    end

    # Helper to evaluate aggregate liquid bond demand B = ∫ b' dμ
    function _agg_liquid_policy(b_pol_3d::Array{T,3}, d_vec::Vector{T})
        acc = zero(T)
        @inbounds for k in eachindex(d_vec)
            acc += d_vec[k] * b_pol_3d[k]
        end
        return acc
    end

    d0 = copy(vec(ss.distribution))
    s0 = sum(d0)
    s0 > zero(T) && (d0 ./= s0)
    d = copy(d0)
    d_next = similar(d)

    converged = false
    final_iter = 0
    best_r2_K = zero(T)
    best_r2_rb = zero(T)
    K_path = fill(K_ss, T_sim)
    rb_path = fill(rb_ss, T_sim)

    for outer in 1:max_outer
        final_iter = outer

        # Step 1: Solve PLM-conditioned Bellman system V_plm(b, a, e, K, z) over (K', z')
        n_v_sweeps = outer == 1 ? 16 : 10
        for _ in 1:n_v_sweeps
            max_dv = zero(T)
            for lz in 1:nz, kK in 1:n_K_2a
                Kv = K_grid[kK]
                zv = z_grid[lz]
                Kp = exp(b_K[1] + b_K[2] * log(Kv) + b_K[3] * zv)
                _fill_V_ez!(V_ez, V_plm, Kp, lz)
                rb_node = has_rb ? clamp(b_rb[1] + b_rb[2] * (log(Kv) - logKss) + b_rb[3] * zv,
                                         rb_ss - T(0.05), r_ceil) : zero(T)
                p_node = _make_2a_prices(Kv, zv, rb_node)
                _, _, _, _, V_step = _two_asset_hh_solve(
                    ip, grid, income, p_node; hh_solver=:egm,
                    max_iter=1, tol=T(1e-6), howard_steps=0, init_value=V_ez)
                @inbounds for je in 1:n_e, ia in 1:n_a, ib in 1:n_b
                    vn = V_step[ib, ia, je]
                    dv = abs(vn - V_plm[ib, ia, je, kK, lz])
                    dv > max_dv && (max_dv = dv)
                    V_plm_new[ib, ia, je, kK, lz] = vn
                end
            end
            copyto!(V_plm, V_plm_new)
            max_dv < T(1e-5) && break
        end

        # Step 2: Simulate forward with PLM expectations + liquid bond market clearing
        copyto!(d, d0)
        K_path[1] = K_ss
        for t in 1:T_sim
            K_t = K_path[t]
            lz = z_idx[t]
            z_t = z_real[t]
            Kp = exp(b_K[1] + b_K[2] * log(max(K_t, T(1e-6))) + b_K[3] * z_t)
            _fill_V_ez!(V_ez, V_plm, Kp, lz)

            rb_guess = has_rb ? b_rb[1] + b_rb[2] * (log(max(K_t, T(1e-6))) - logKss) + b_rb[3] * z_t : zero(T)
            p_base = _make_2a_prices(K_t, z_t, rb_guess)
            r_a_t = p_base[:r_a]
            rb_lo = max(T(-0.05), rb_ss - T(0.04))
            rb_hi = min(r_ceil, r_a_t - T(1e-4), rb_ss + T(0.04))
            rb_hi < rb_lo && (rb_lo = rb_ss - T(0.02); rb_hi = min(r_ceil, rb_ss + T(0.02)))
            rb_0 = has_rb ? clamp(rb_guess, rb_lo, rb_hi) : zero(T)

            p0 = _make_2a_prices(K_t, z_t, rb_0)
            _, b_pol, a_pol, _, _ = _two_asset_hh_solve(
                ip, grid, income, p0; hh_solver=:egm,
                max_iter=1, tol=T(1e-6), howard_steps=0, init_value=V_ez)
            rb_t = rb_0

            if has_rb
                err0 = _agg_liquid_policy(b_pol, d) - B_target
                best_err = abs(err0)
                best_b_pol = b_pol
                best_a_pol = a_pol
                if best_err > T(1e-4) * max(one(T), abs(B_target))
                    step_rb = err0 > zero(T) ? -T(1e-3) : T(1e-3)
                    rb_1 = clamp(rb_0 + step_rb, rb_lo, rb_hi)
                    if abs(rb_1 - rb_0) > T(1e-10)
                        p1 = _make_2a_prices(K_t, z_t, rb_1)
                        _, bp1, ap1, _, _ = _two_asset_hh_solve(
                            ip, grid, income, p1; hh_solver=:egm,
                            max_iter=1, tol=T(1e-6), howard_steps=0, init_value=V_ez)
                        err1 = _agg_liquid_policy(bp1, d) - B_target
                        if abs(err1) < best_err
                            best_err = abs(err1)
                            rb_t = rb_1
                            best_b_pol = bp1
                            best_a_pol = ap1
                        end
                        slope = (err1 - err0) / (rb_1 - rb_0)
                        if isfinite(slope) && slope > T(1e-8)
                            rb_2 = clamp(rb_1 - err1 / slope, rb_lo, rb_hi)
                            if abs(rb_2 - rb_1) > T(1e-10) && abs(rb_2 - rb_0) > T(1e-10)
                                p2 = _make_2a_prices(K_t, z_t, rb_2)
                                _, bp2, ap2, _, _ = _two_asset_hh_solve(
                                    ip, grid, income, p2; hh_solver=:egm,
                                    max_iter=1, tol=T(1e-6), howard_steps=0, init_value=V_ez)
                                err2 = _agg_liquid_policy(bp2, d) - B_target
                                if abs(err2) < best_err
                                    rb_t = rb_2
                                    best_b_pol = bp2
                                    best_a_pol = ap2
                                end
                            end
                        end
                    end
                end
                b_pol = best_b_pol
                a_pol = best_a_pol
            end

            rb_path[t] = rb_t
            if t < T_sim
                _young_push!(d_next, d, b_pol, a_pol, grid, Pi)
                sn = sum(d_next)
                if sn > zero(T) && abs(sn - one(T)) > T(1e-12)
                    d_next ./= sn
                end
                d, d_next = d_next, d
                K_next = zero(T)
                @inbounds for je in 1:n_e
                    e_off = (je - 1) * n_b * n_a
                    for ia in 1:n_a
                        a_val = a_grid[ia]
                        a_off = e_off + (ia - 1) * n_b
                        for ib in 1:n_b
                            K_next += d[a_off + ib] * a_val
                        end
                    end
                end
                K_next = max(K_next, T(1e-6))
                isfinite(K_next) || (K_next = K_ss)
                K_path[t + 1] = K_next
            end
        end

        idx = (T_burn + 1):(T_sim - 1)
        length(idx) < 3 && break
        logK_idx = log.(max.(K_path[idx], T(1e-8)))
        X = hcat(ones(T, length(idx)), logK_idx, z_real[idx])
        y = log.(max.(K_path[idx .+ 1], T(1e-8)))
        b_K_new = X \ y
        yhat = X * b_K_new
        ss_res = sum((y .- yhat) .^ 2)
        ss_tot = sum((y .- mean(y)) .^ 2)
        best_r2_K = ss_tot > zero(T) ? one(T) - ss_res / ss_tot : one(T)

        diff_max = maximum(abs.(b_K_new .- b_K))
        b_rb_new = b_rb
        if has_rb
            X_rb = hcat(ones(T, length(idx)), logK_idx .- logKss, z_real[idx])
            y_rb = rb_path[idx]
            ss_tot_rb = sum((y_rb .- mean(y_rb)) .^ 2)
            if ss_tot_rb > T(1e-18)
                b_rb_new = X_rb \ y_rb
                yhat_rb = X_rb * b_rb_new
                ss_res_rb = sum((y_rb .- yhat_rb) .^ 2)
                best_r2_rb = one(T) - ss_res_rb / ss_tot_rb
            else
                b_rb_new = T[mean(y_rb), zero(T), zero(T)]
                best_r2_rb = one(T)
            end
            diff_max = max(diff_max, maximum(abs.(b_rb_new .- b_rb)))
        end

        if diff_max < T(tol)
            b_K = b_K_new
            b_rb = b_rb_new
            converged = true
            break
        end
        b_K = T(damping) .* b_K_new .+ (one(T) - T(damping)) .* b_K
        if has_rb
            b_rb = T(damping) .* b_rb_new .+ (one(T) - T(damping)) .* b_rb
        end
    end

    plm_coefficients = Dict{Symbol,Vector{T}}(:K => copy(b_K))
    r_squared = Dict{Symbol,T}(:K => best_r2_K)
    if has_rb
        plm_coefficients[:r_b] = copy(b_rb)
        r_squared[:r_b] = best_r2_rb
    end
    return (; plm_coefficients, r_squared, converged, iterations=final_iter)
end

# =============================================================================
# Den Haan (2010) accuracy test
# =============================================================================

"""
    DenHaanAccuracy{T}

Result of the Den Haan (2010) dynamic accuracy test for a Krusell-Smith solution.

# Fields
- `aggregate::Symbol` — the aggregate compared (`:K` for Aiyagari, `:r` for Huggett)
- `dh_max::T` — maximum error between the reference and PLM-only paths (percent for `:K`,
  percentage points of the rate for `:r`)
- `dh_mean::T` — mean absolute error (same units)
- `sigma_ref::T` — standard deviation of the reference aggregate
- `sigma_plm::T` — standard deviation of the PLM-only aggregate
- `ref_path::Vector{T}` — reference (explicit cross-sectional simulation) path
- `plm_path::Vector{T}` — PLM-only path (law of motion iterated on its own forecasts)
- `T_sim::Int` / `T_burn::Int` — simulation length / burn-in
- `source::Symbol` — where the aggregate law of motion came from: `:plm` (the Krusell-Smith
  fitted PLM) or `:linear` (recovered from an `:ssj`/`:reiter` linear solution). For
  `:linear` the statistic also carries linearization error — see
  [`test_den_haan(::HADSGESolution)`](@ref).
"""
struct DenHaanAccuracy{T<:AbstractFloat}
    aggregate::Symbol
    dh_max::T
    dh_mean::T
    sigma_ref::T
    sigma_plm::T
    ref_path::Vector{T}
    plm_path::Vector{T}
    T_sim::Int
    T_burn::Int
    source::Symbol

    # `source` is a trailing keyword so the established 9-positional contract is unchanged.
    function DenHaanAccuracy{T}(aggregate, dh_max, dh_mean, sigma_ref, sigma_plm,
                                ref_path, plm_path, T_sim, T_burn;
                                source::Symbol=:plm) where {T<:AbstractFloat}
        new{T}(aggregate, dh_max, dh_mean, sigma_ref, sigma_plm, ref_path, plm_path,
               T_sim, T_burn, source)
    end
end

"""
    _den_haan_core(spec, ss, b, T_sim, T_burn, rho_z, sigma_z, rng, source, z_channel)
        → DenHaanAccuracy

Shared Den Haan (2010) machinery: given an aggregate law of motion
`log K' = b₁ + b₂ log K + b₃ z` and a price convention `z_channel` (see `_ks_prices`),
simulate the aggregate two ways under the SAME shock path and compare.
"""
function _den_haan_core(spec::_CompiledSpec{T}, ss::HASteadyState{T}, b::Vector{T},
                        T_sim::Int, T_burn::Int, rho_z::T, sigma_z::T,
                        rng, source::Symbol, z_channel::Symbol) where {T<:AbstractFloat}
    ip = _hh(spec).individual
    grid = _hh(spec).grid
    income = _hh(spec).income

    params = copy(_hh(spec).het_params)
    for (k, v) in (:alpha => T(0.36), :delta => T(0.025), :Z => one(T), :L => one(T))
        haskey(params, k) || (params[k] = T(v))
    end

    n_z = 3; n_K = 7
    z_grid, z_trans = _ks_build_z_grid(rho_z, sigma_z, n_z)
    K_ss = ss.aggregates[:K]
    K_grid = _ks_build_K_grid(K_ss, rho_z, sigma_z, n_K)
    z_idx = zeros(Int, T_sim); z_idx[1] = div(n_z + 1, 2)
    z_cdf = cumsum(z_trans; dims=2)
    for t in 2:T_sim
        u = rand(rng, T); j = z_idx[t - 1]
        z_idx[t] = clamp(searchsortedfirst(view(z_cdf, j, :), u), 1, n_z)
    end
    z_real = T[z_grid[z_idx[t]] for t in 1:T_sim]

    c_ss = ss.policies[:consumption]
    c0 = Array{T,4}(undef, size(c_ss, 1), size(c_ss, 2), n_K, n_z)
    for lz in 1:n_z, kK in 1:n_K
        @views c0[:, :, kK, lz] .= c_ss
    end
    c_pol, _ = _ks_egm_solve(ip, grid, income, b, z_grid, z_trans, K_grid,
                             _default_cobb_douglas_price_fn, params;
                             max_iter=1000, tol=T(1e-6), init_policy=c0,
                             z_channel=z_channel)
    K_ref = _ks_simulate(c_pol, ss, grid, income, z_idx, z_grid, K_grid,
                         _default_cobb_douglas_price_fn, params;
                         z_channel=z_channel, ip=ip)

    logK_plm = zeros(T, T_sim); logK_plm[1] = log(K_ss)
    for t in 1:(T_sim - 1)
        logK_plm[t + 1] = b[1] + b[2] * logK_plm[t] + b[3] * z_real[t]
    end
    K_plm = exp.(logK_plm)

    idx = (T_burn + 1):T_sim
    err = T(100) .* abs.(log.(K_ref[idx]) .- logK_plm[idx])
    return DenHaanAccuracy{T}(:K, maximum(err), Statistics.mean(err),
                              Statistics.std(log.(K_ref[idx])),
                              Statistics.std(logK_plm[idx]),
                              K_ref, K_plm, T_sim, T_burn; source=source)
end

"""
    reproduce(ks::KrusellSmithSolution) -> ReproReport

Re-run `solve(spec; method=:krusell_smith, seed=…)` from the recorded seed and
compare `plm_coefficients` bit-for-bit. Requires `seed=` on the original solve.
"""
function reproduce(ks::KrusellSmithSolution)
    m = ks.manifest
    m === nothing && return _no_manifest_report("KrusellSmithSolution")
    m.seed === nothing && return _no_seed_report(m, "solve(spec; method=:krusell_smith, seed=N)")
    s = m.settings
    fresh = solve(ks.spec; method=:krusell_smith, ss=ks.steady_state,
                  seed=m.seed,
                  T_sim=Int(get(s, "T_sim", 11000)),
                  T_burn=Int(get(s, "T_burn", get(s, "burnin", 1000))),
                  max_outer=Int(get(s, "max_outer", 20)),
                  rho_z=get(s, "rho_z", 0.95),
                  sigma_z=get(s, "sigma_z", 0.007),
                  z_channel=Symbol(get(s, "z_channel", "tfp")),
                  rho_e=get(s, "rho_e", 0.9),
                  sigma_e=get(s, "sigma_e", 0.2),
                  n_z=Int(get(s, "n_z", 5)),
                  n_K=Int(get(s, "n_K", 4)))
    diffs = ReproFieldDiff[]
    keys_u = sort(collect(union(keys(ks.plm_coefficients), keys(fresh.plm_coefficients))))
    for k in keys_u
        a = get(ks.plm_coefficients, k, eltype(ks.steady_state.distribution)[])
        b = get(fresh.plm_coefficients, k, eltype(fresh.steady_state.distribution)[])
        push!(diffs, _repro_field_diff("plm_coefficients.$k", a, b))
    end
    return _finalize_repro(diffs, m)
end

"""
    test_den_haan(ks::KrusellSmithSolution; T_sim=10000, burnin=1000,
                  rho_z=0.95, sigma_z=0.007, z_channel=nothing,
                  seed=nothing, rng=nothing) -> DenHaanAccuracy
    test_den_haan(sol::HADSGESolution; T_sim=10000, burnin=1000, T_fit=2000,
                  rho_z=nothing, sigma_z=nothing, seed=nothing, rng=nothing) -> DenHaanAccuracy

Den Haan (2010) accuracy test for a Krusell-Smith or linearized HA-DSGE solution.
Simulates the aggregate two ways under the same shock path: a **reference** path
from the explicit cross-sectional (Young) or linear simulation, and a **PLM-only**
path that iterates the fitted aggregate law of motion on its own forecasts.
Defaults to `z_channel = :tfp` (or the `z_channel` recorded in `ks.manifest`, if present).

# Keyword Arguments
- `T_sim::Int=10000`: total simulation length including burn-in.
- `burnin::Int=1000`: initial periods discarded before computing accuracy statistics.
- `T_fit::Int=2000`: additional simulation length used to fit the linear PLM on `HADSGESolution`.
- `rho_z::Union{Nothing,Real}=0.95`: aggregate productivity AR(1) persistence.
- `sigma_z::Union{Nothing,Real}=0.007`: aggregate productivity innovation standard deviation.
- `z_channel::Union{Nothing,Symbol}=nothing`: aggregate shock channel (`:tfp` or `:effective_capital`).
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed for reproducible shocks.
- `rng::Union{Random.AbstractRNG,Nothing}=nothing`: optional random number generator.
"""
function test_den_haan(ks::KrusellSmithSolution{T};
                       T_sim::Int=10000, burnin::Int=1000,
                       rho_z::Real=0.95, sigma_z::Real=0.007,
                       z_channel::Union{Nothing,Symbol}=nothing,
                       seed::Union{Integer,Nothing}=nothing,
                       rng::Union{Random.AbstractRNG,Nothing}=nothing) where {T<:AbstractFloat}
    T_sim > burnin + 10 || throw(ArgumentError(
        "den_haan_test: T_sim ($T_sim) must exceed burnin + 10 ($(burnin + 10)) — increase T_sim or decrease burnin."))
    _den_haan_check_model(ks.spec)
    b = ks.plm_coefficients[:K]
    length(b) == 3 || throw(DimensionMismatch(
        "den_haan_test: PLM coefficient vector has length $(length(b)), expected 3 (for log K' = b1 + b2*log K + b3*z) — pass a z-augmented Krusell-Smith PLM."))
    eff_channel = if z_channel !== nothing
        z_channel
    elseif ks.manifest !== nothing && haskey(ks.manifest.settings, "z_channel")
        Symbol(ks.manifest.settings["z_channel"])
    else
        :tfp
    end
    rng_use = seed !== nothing ? Random.Xoshiro(Int(seed)) : (rng !== nothing ? rng : Random.Xoshiro(98765))
    return _den_haan_core(ks.spec, ks.steady_state, Vector{T}(b), T_sim, burnin,
                          T(rho_z), T(sigma_z), rng_use, :plm, eff_channel)
end

# Shared model guard for both methods.
function _den_haan_check_model(spec::_CompiledSpec)
    if _hh(spec).model === :huggett
        throw(ArgumentError(
            "den_haan_test: only implemented for capital models (:aiyagari — :krusell_smith and :one_asset_hank), got :$(_hh(spec).model) — Huggett clearing depends on the wealth distribution and requires a distribution-augmented PLM."))
    end
    return nothing
end

"""
    test_den_haan(sol::HADSGESolution; T_sim=2000, burnin=200, T_fit=4000,
                  rho_z=0.95, sigma_z=0.007, seed=nothing, rng=nothing) → DenHaanAccuracy

Den Haan (2010) accuracy test for a **linearized** HA solution (`:ssj` or `:reiter`).

Recovers the solution's implied two-state aggregate law `log K_{t+1} = b₁ + b₂ log K_t + b₃ z_t`
by simulating the linear solution under AR(1) TFP shocks (aligned in timing and
`sigma_z` scaling across both `:ssj` and `:reiter`), then compares the reference
Young cross-sectional simulation against the law iterated on its own forecasts.
"""
function test_den_haan(sol::HADSGESolution{T};
                       T_sim::Int=2000, burnin::Int=200, T_fit::Int=4000,
                       rho_z::Real=0.95, sigma_z::Real=0.007,
                       seed::Union{Integer,Nothing}=nothing,
                       rng::Union{Random.AbstractRNG,Nothing}=nothing) where {T<:AbstractFloat}
    T_sim > burnin + 10 || throw(ArgumentError(
        "den_haan_test: T_sim ($T_sim) must exceed burnin + 10 ($(burnin + 10)) — increase T_sim or decrease burnin."))
    T_fit > 100 || throw(ArgumentError(
        "den_haan_test: T_fit ($T_fit) must exceed 100 to fit the implied law of motion — increase T_fit."))
    _den_haan_check_model(sol.spec)
    sol.method in (:ssj, :reiter) || throw(ArgumentError(
        "den_haan_test: HADSGESolution method must be :ssj or :reiter, got :$(sol.method) — pass a KrusellSmithSolution or solve with :ssj / :reiter."))

    ss = sol.steady_state
    K_ss = ss.aggregates[:K]
    ρ = T(rho_z); σ = T(sigma_z)

    # Recover implied aggregate law of motion with consistent shock scaling and
    # predetermined-capital timing across both `:ssj` (end-of-period K) and `:reiter`
    # (start-of-period predetermined K).
    eff_seed = seed !== nothing ? Int(seed) : (rng !== nothing ? Int(rand(rng, UInt32)) : 98765)
    rng_fit = Random.Xoshiro(eff_seed)
    eps_std = randn(rng_fit, T, T_fit, 1)

    sigma_sol = T(get(sol.spec.param_values, :sigma_z,
                      get(_hh(sol.spec).het_params, :sigma_z, one(T))))
    shock_scale = sigma_sol > zero(T) ? (σ / sigma_sol) : σ
    Y = simulate(sol, T_fit; shock_draws=shock_scale .* eps_std)

    obs_names = _ha_obs_names(sol)
    iK = findfirst(==("K"), obs_names)
    iK === nothing && (iK = 1)
    dK_raw = Vector{T}(@view Y[:, iK])

    # Align to start-of-period capital K_t: `:ssj` reports end-of-period K_{t+1}
    # at period t (D_obs[K] != 0), whereas `:reiter` reports predetermined K_t (D_obs[K] == 0).
    dK = if sol.method === :ssj && abs(sol.D_obs[iK, 1]) > T(1e-12)
        vcat(zero(T), dK_raw[1:(T_fit - 1)])
    else
        dK_raw
    end

    z_path = zeros(T, T_fit)
    z_path[1] = σ * eps_std[1, 1]
    for t in 2:T_fit
        z_path[t] = ρ * z_path[t - 1] + σ * eps_std[t, 1]
    end

    logK = log.(K_ss .+ dK)
    all(isfinite, logK) || throw(ConvergenceError(
        "den_haan_test: linearized solution drove aggregate capital non-positive at sigma_z = $sigma_z — reduce shock std dev sigma_z.";
        iters=T_fit))

    n_fit = T_fit - 1
    X = hcat(ones(T, n_fit), logK[1:n_fit], z_path[1:n_fit])
    b = Vector{T}(X \ logK[2:(n_fit + 1)])

    return _den_haan_core(sol.spec, ss, b, T_sim, burnin, ρ, σ,
                          Random.Xoshiro(eff_seed), :linear, :tfp)
end
