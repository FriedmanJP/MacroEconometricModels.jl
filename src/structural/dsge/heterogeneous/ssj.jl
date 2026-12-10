# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Sequence-Space Jacobian (SSJ) solver for heterogeneous agent DSGE models.

Implements the fake news algorithm of Auclert, Bardóczy, Rognlie & Straub (2021)
for computing T×T Jacobians of aggregate outcomes with respect to price sequences,
plus a brute-force numerical Jacobian as a robust fallback.  The Ho-Kalman
realization algorithm converts IRF sequences into minimal state-space form.

# References
- Auclert, A., Bardóczy, B., Rognlie, M., & Straub, L. (2021). Using the
  sequence-space Jacobian to solve and estimate heterogeneous-agent models.
  *Econometrica*, 89(5), 2375–2408.
- Ho, B. L., & Kalman, R. E. (1966). Effective construction of linear
  state-variable models from input/output functions. *Regelungstechnik*,
  14(12), 545–548.
"""


# =============================================================================
# Fake-news helpers (Auclert, Bardóczy, Rognlie & Straub 2021)
# =============================================================================

"""
    _ssj_needs_labor(output_var) → Bool

Whether an SSJ output variable is a labor aggregate and therefore needs an hours
policy alongside consumption and savings.
"""
_ssj_needs_labor(output_var::Symbol) =
    output_var in (:N, :n, :hours, :labor, :L, :L_s, :L_supply, :efficiency_labor)

"""
    _ssj_outcome_vector(output_var, c_pol, a_pol, n_pol=nothing, income=nothing) → Vector{T}

Individual-level outcome that is aggregated to `output_var`, flattened to an
`N = n_a·n_e` vector (column-major, income slowest — matching the transition
matrix index convention). Asset/capital/bond aggregates (`:K`, `:A`, `:B`,
`:assets`, `:a`, `:savings`) use the savings policy `a'(a,e)`; consumption
aggregates (`:C`, `:c`, `:consumption`) use the consumption policy `c(a,e)`.

With an endogenous-labor model, pass the hours policy `n_pol` to enable the
labor aggregates: `:N`, `:n`, `:hours` give mean hours `∫n dμ`, and `:L`
(which also needs `income`) gives efficiency units `∫e·n dμ` — the quantity that
enters the production function. The two coincide only when every income state
is 1.

This threads `output_var` through the aggregation (closing #240/H-16 for the SSJ
path), replacing the old hardcoded `_aggregate(...; var_index=1)` asset-only
aggregation.
"""
function _ssj_outcome_vector(output_var::Symbol, c_pol::AbstractMatrix{T},
                             a_pol::AbstractMatrix{T},
                             n_pol::Union{Nothing,AbstractMatrix{T}}=nothing,
                             income::Union{Nothing,IncomeProcess{T}}=nothing) where {T<:AbstractFloat}
    if output_var in (:C, :c, :consumption)
        return vec(c_pol)
    elseif output_var in (:N, :n, :hours, :labor)
        n_pol === nothing && throw(ArgumentError(
            "_ssj_outcome_vector: output :$output_var needs an hours policy, which " *
            "only an endogenous-labor model has (IndividualProblem(...; labor=...))."))
        return vec(n_pol)
    elseif output_var in (:L, :L_s, :L_supply, :efficiency_labor)
        (n_pol === nothing || income === nothing) && throw(ArgumentError(
            "_ssj_outcome_vector: output :$output_var needs both an hours policy and " *
            "the income process (efficiency units are ∫e·n dμ)."))
        n_a, n_e = size(n_pol)
        out = Vector{T}(undef, n_a * n_e)
        @inbounds for j in 1:n_e
            ej = income.states[j]
            for i in 1:n_a
                out[(j - 1) * n_a + i] = ej * n_pol[i, j]
            end
        end
        return out
    else
        # :K, :A, :B, :assets, :a, :savings → asset/savings aggregate
        return vec(a_pol)
    end
end

"""
    _egm_backward_step(ip, grid, income, prices, c_next) → (c_now, a_now)

Perform ONE Endogenous Grid Method backward step: given the *continuation*
consumption policy `c_next` (`n_a × n_e`, the policy in force next period) and the
*current* prices, return the current-period consumption and savings policies.

This is the single-iteration kernel of `_egm_solve`; iterating it to a fixed point
reproduces `_egm_solve`, while applying it a fixed number of times backward from
the terminal steady state produces the anticipation effects the fake-news
sequence-space Jacobian needs (households respond *before* an announced future
price change).
"""
function _egm_backward_step(ip::IndividualProblem{T}, grid::HAGrid{T},
                            income::IncomeProcess{T}, prices::Dict{Symbol,T},
                            c_next::AbstractMatrix{T};
                            prices_next::Dict{Symbol,T}=prices,
                            Pi::AbstractMatrix{T}=income.transition) where {T<:AbstractFloat}
    a_grid = grid.grids[1]
    n_a = length(a_grid)
    n_e = length(income.states)
    size(Pi) == (n_e, n_e) || throw(DimensionMismatch(
        "_egm_backward_step: transition matrix Pi has size $(size(Pi)), expected ($n_e, $n_e)."))
    size(c_next) == (n_a, n_e) || throw(DimensionMismatch(
        "_egm_backward_step: c_next has size $(size(c_next)), expected ($n_a, $n_e)."))
    a_min = ip.borrowing_constraint[1]

    beta = ip.beta
    u_prime = ip.utility_prime
    u_prime_inv = ip.utility_prime_inv
    e_vals = income.states
    r = prices[:r]
    w = get(prices, :w, one(T))
    w_next = get(prices_next, :w, w)

    ls = ip.labor
    has_labor = ls !== nothing
    ghh = has_labor && ls.kind === :ghh
    gross_R = zeros(T, n_e)
    net_inc = zeros(T, n_e)
    ghh_disutil_now = zeros(T, n_e)
    ghh_disutil_next = zeros(T, n_e)
    @inbounds for j in 1:n_e
        b0 = ip.budget_fn(zero(T), e_vals[j], prices)
        gross_R[j] = ip.budget_fn(one(T), e_vals[j], prices) - b0
        if !has_labor
            net_inc[j] = b0
        elseif ghh
            ytil, _, dj = _ghh_net_income(ls, w * e_vals[j])
            _, _, dj_next = _ghh_net_income(ls, w_next * e_vals[j])
            net_inc[j] = (b0 - w * e_vals[j]) + ytil
            ghh_disutil_now[j] = dj
            ghh_disutil_next[j] = dj_next
        else
            net_inc[j] = b0 - w * e_vals[j]
        end
    end

    c_now = zeros(T, n_a, n_e)
    a_now = zeros(T, n_a, n_e)
    emu = zeros(T, n_a)
    c_endo = zeros(T, n_a)
    a_endo = zeros(T, n_a)

    @inbounds for j in 1:n_e
        fill!(emu, zero(T))
        for jp in 1:n_e
            p_j = Pi[j, jp]
            if ghh
                dj_p = ghh_disutil_next[jp]
                for i in 1:n_a
                    emu[i] += p_j * u_prime(max(c_next[i, jp] - dj_p, T(1e-12)))
                end
            else
                for i in 1:n_a
                    emu[i] += p_j * u_prime(c_next[i, jp])
                end
            end
        end
        for i in 1:n_a
            c_endo[i] = u_prime_inv(beta * (one(T) + r) * emu[i])
        end
        if has_labor && !ghh
            we = w * e_vals[j]
            for i in 1:n_a
                lab_inc = we * labor_supply(ls, we, u_prime(c_endo[i]))
                a_endo[i] = (c_endo[i] + a_grid[i] - net_inc[j] - lab_inc) / gross_R[j]
            end
        else
            for i in 1:n_a
                a_endo[i] = (c_endo[i] + a_grid[i] - net_inc[j]) / gross_R[j]
            end
        end
        for i in 1:n_a
            a_val = a_grid[i]
            if a_val < a_endo[1]
                if has_labor && !ghh
                    c_now[i, j] = _solve_constrained_c(ls, u_prime, a_val, j,
                                                       gross_R, net_inc, w,
                                                       e_vals[j], a_min)
                else
                    coh = has_labor ? (gross_R[j] * a_val + net_inc[j]) :
                                      ip.budget_fn(a_val, e_vals[j], prices)
                    c_now[i, j] = max(coh - a_min, T(1e-10))
                end
                a_now[i, j] = a_min
            else
                c_now[i, j] = _linear_interp(a_endo, c_endo, a_val)
                coh = if has_labor && !ghh
                    we = w * e_vals[j]
                    gross_R[j] * a_val + net_inc[j] +
                        we * labor_supply(ls, we, u_prime(c_now[i, j]))
                elseif has_labor
                    gross_R[j] * a_val + net_inc[j]
                else
                    ip.budget_fn(a_val, e_vals[j], prices)
                end
                a_now[i, j] = max(coh - c_now[i, j], a_min)
            end
            if ghh
                c_now[i, j] += ghh_disutil_now[j]
            end
        end
    end
    return c_now, a_now
end

# =============================================================================
# _ssj_jacobian — fake-news sequence-space Jacobian (Auclert et al. 2021)
# =============================================================================

"""
    _ssj_jacobian(ss, ip, grid, income, input_var, output_var; T_horizon=300, dx=1e-4)
        → Matrix{T}

Compute the `T×T` sequence-space Jacobian `J[t,s] = ∂O_t/∂I_s` of aggregate output
`output_var` with respect to the price sequence `input_var` using the **fake-news
algorithm** of Auclert, Bardóczy, Rognlie & Straub (2021).

The aggregate output at date `t` is `O_t = Σ_{a,e} y_t(a,e)·D_t(a,e)`, where `y_t`
is the individual policy in force at date `t` (the savings policy `a'` for asset
aggregates, the consumption policy for consumption aggregates) and `D_t` is the
distribution entering date `t`. A one-date-`s` MIT price shock affects `O_t`
through two channels: the **policy** channel (households at every date `t ≤ s`
respond to the anticipated shock) and the **distribution** channel (perturbed
past policies shift `D_t` for `t ≥ 1`). The resulting Jacobian is therefore
**dense** — in particular `J[t,s] ≠ 0` for `t < s` (anticipation of a future
price change) — not the lower-triangular Toeplitz matrix a naive brute force with
`t<s` zeroed would produce.

# Algorithm (fake news)
1. **Backward** — for anticipation horizon `s = 0, …, T-1`, iterate the household
   problem one EGM step backward from the terminal steady state (perturbing the
   current price only at horizon 0, otherwise carrying the perturbed continuation)
   to obtain the date-0 policy response. Record the aggregate-output response `dY[s]`
   (policy channel, distribution held at `D*`) and the induced one-step distribution
   change `dD[s] = (Λ(a^{(s)}) − Λ*)·D*`. This is `O(T)` backward steps, not `T`
   full re-solves.
2. **Expectation vectors** — `curlyE[u] = (Λ*')^u · y*` propagate the steady-state
   outcome vector under the steady-state dynamics.
3. **Fake-news matrix** — `F[0,s] = dY[s]`, `F[t,s] = curlyE[t-1]'·dD[s]` for `t ≥ 1`.
4. **Jacobian** — the cumulative-sum recursion `J[t,s] = J[t-1,s-1] + F[t,s]`
   (base `J[t,s] = F[t,s]` on the first row/column).

Because both `Λ(a^{(s)})` and `Λ*` are column-stochastic, `dD[s]` conserves mass
(`sum(dD[s]) ≈ 0`) and the forward push needs no renormalization.

# Arguments
- `ss::HASteadyState{T}` — stationary equilibrium
- `ip::IndividualProblem{T}` — household problem
- `grid::HAGrid{T}` — asset grid
- `income::IncomeProcess{T}` — income process
- `input_var::Symbol` — price to perturb (e.g., `:r`, `:w`)
- `output_var::Symbol` — aggregate to measure (`:K`/`:A`/`:B` → savings, `:C` → consumption)
- `T_horizon::Int` — sequence length (default 300)
- `dx::Real` — finite-difference step (default 1e-4)

# Returns
- `J::Matrix{T}` — `T_horizon × T_horizon` dense Jacobian matrix

# References
- Auclert, A., Bardóczy, B., Rognlie, M., & Straub, L. (2021). Using the
  sequence-space Jacobian to solve and estimate heterogeneous-agent models.
  *Econometrica*, 89(5), 2375–2408.
"""
function _ssj_jacobian(ss::HASteadyState{T}, ip::IndividualProblem{T},
                        grid::HAGrid{T}, income::IncomeProcess{T},
                        input_var::Symbol, output_var::Symbol;
                        T_horizon::Int=300, dx::Real=T(1e-4),
                        transition_fn=nothing,
                        central::Bool=(transition_fn !== nothing)) where {T<:AbstractFloat}
    if grid.n_dims == 2
        return _ssj_jacobian_two_asset(ss, ip, grid, income, input_var, output_var;
                                       T_horizon=T_horizon, dx=dx)
    end
    grid.n_dims == 1 || throw(ArgumentError(
        "SSJ Jacobian: one-asset SSJ requires a 1-D or 2-D grid, got grid.n_dims = $(grid.n_dims) — pass a 1-D or 2-D HAGrid."))
    ip.n_asset_dims == 1 || throw(ArgumentError(
        "SSJ Jacobian: one-asset SSJ requires n_asset_dims == 1, got $(ip.n_asset_dims) — pass a matching IndividualProblem."))
    haskey(ss.prices, input_var) || throw(ArgumentError(
        "SSJ Jacobian: input variable :$input_var not found in steady-state prices $(sort!(collect(keys(ss.prices)))) — pass a valid steady-state price key."))

    dx_T = T(dx)
    Th = T_horizon

    # ── Steady-state objects ────────────────────────────────────────────────
    prices_ss = copy(ss.prices)
    c_pol_ss = ss.policies[:consumption]         # continuation seed for backward iteration
    a_pol_ss = ss.policies[:savings]
    D_ss = vec(ss.distribution)                  # N-vector (column-major: income slowest)
    sD = sum(D_ss)
    sD > zero(T) && (D_ss = D_ss ./ sD)          # keep a probability vector

    Pi_ss = transition_fn === nothing ? income.transition : Matrix{T}(transition_fn(prices_ss))
    Lambda_ss = _build_transition_matrix(a_pol_ss, grid, Pi_ss)

    # Outcome vector aggregated to output_var (savings for asset aggregates).
    # Labor aggregates additionally need the hours policy, which responds to the
    # wage — so it is recomputed at the perturbed prices inside the loop below.
    want_labor = _ssj_needs_labor(output_var)
    n_pol_ss = want_labor ? labor_policy(ip, grid, income, prices_ss, c_pol_ss) : nothing
    y_out_ss = _ssj_outcome_vector(output_var, c_pol_ss, a_pol_ss, n_pol_ss, income)

    # ── Expectation vectors: curlyE[u] = (Λ*')^{u-1} y_out_ss ────────────────
    curlyE = Vector{Vector{T}}(undef, Th)
    curlyE[1] = copy(y_out_ss)
    for u in 2:Th
        curlyE[u] = Lambda_ss' * curlyE[u-1]
    end

    # ── Backward iteration: policy + distribution response per horizon ───────
    # Supports both standard price shocks and endogenous aggregate-driven
    # Markov transitions Π_t(I_t) (Auclert et al. 2021 Appendix B).
    dY = zeros(T, Th)
    dD = Vector{Vector{T}}(undef, Th)
    prices_plus = copy(prices_ss)
    prices_plus[input_var] = prices_ss[input_var] + dx_T
    Pi_plus = transition_fn === nothing ? Pi_ss : Matrix{T}(transition_fn(prices_plus))

    if central
        prices_minus = copy(prices_ss)
        prices_minus[input_var] = prices_ss[input_var] - dx_T
        Pi_minus = transition_fn === nothing ? Pi_ss : Matrix{T}(transition_fn(prices_minus))
        inv2dx = inv(T(2) * dx_T)
        c_cont_p = c_pol_ss
        c_cont_m = c_pol_ss
        for s in 1:Th
            pr_p = s == 1 ? prices_plus : prices_ss
            pr_m = s == 1 ? prices_minus : prices_ss
            pr_next_p = s == 2 ? prices_plus : prices_ss
            pr_next_m = s == 2 ? prices_minus : prices_ss
            Pi_p = s == 1 ? Pi_plus : Pi_ss
            Pi_m = s == 1 ? Pi_minus : Pi_ss
            c_p, a_p = _egm_backward_step(ip, grid, income, pr_p, c_cont_p;
                                          prices_next=pr_next_p, Pi=Pi_p)
            c_m, a_m = _egm_backward_step(ip, grid, income, pr_m, c_cont_m;
                                          prices_next=pr_next_m, Pi=Pi_m)
            n_p = want_labor ? labor_policy(ip, grid, income, pr_p, c_p) : nothing
            n_m = want_labor ? labor_policy(ip, grid, income, pr_m, c_m) : nothing
            y_p = _ssj_outcome_vector(output_var, c_p, a_p, n_p, income)
            y_m = _ssj_outcome_vector(output_var, c_m, a_m, n_m, income)
            dY[s] = dot(y_p .- y_m, D_ss) * inv2dx
            Lam_p = _build_transition_matrix(a_p, grid, Pi_p)
            Lam_m = _build_transition_matrix(a_m, grid, Pi_m)
            dD[s] = (Lam_p * D_ss .- Lam_m * D_ss) .* inv2dx
            c_cont_p = c_p
            c_cont_m = c_m
        end
    else
        c_cont = c_pol_ss                            # perturbed continuation policy
        for s in 1:Th
            prices_step = s == 1 ? prices_plus : prices_ss
            prices_next_step = s == 2 ? prices_plus : prices_ss
            Pi_step = s == 1 ? Pi_plus : Pi_ss
            c_now, a_now = _egm_backward_step(ip, grid, income, prices_step, c_cont;
                                              prices_next=prices_next_step, Pi=Pi_step)
            n_now = want_labor ? labor_policy(ip, grid, income, prices_step, c_now) : nothing
            y_now = _ssj_outcome_vector(output_var, c_now, a_now, n_now, income)
            dY[s] = dot(y_now .- y_out_ss, D_ss) / dx_T
            Lambda_now = _build_transition_matrix(a_now, grid, Pi_step)
            dD[s] = (Lambda_now * D_ss .- Lambda_ss * D_ss) ./ dx_T
            c_cont = c_now
        end
    end

    # ── Fake-news matrix F ───────────────────────────────────────────────────
    F = zeros(T, Th, Th)
    @inbounds for s in 1:Th
        F[1, s] = dY[s]
    end
    @inbounds for t in 2:Th
        e = curlyE[t-1]
        for s in 1:Th
            F[t, s] = dot(e, dD[s])
        end
    end

    # ── Jacobian via the cumulative-sum recursion ────────────────────────────
    J = zeros(T, Th, Th)
    @inbounds for s in 1:Th
        J[1, s] = F[1, s]
    end
    @inbounds for t in 2:Th
        J[t, 1] = F[t, 1]
        for s in 2:Th
            J[t, s] = J[t-1, s-1] + F[t, s]
        end
    end

    return J
end

"""
    _ssj_jacobian_two_asset(...) → Matrix

Fake-news Jacobian for a two-asset household. The one-step backward operator
is a single nested-EGM policy improvement given continuation `V`.
"""
function _ssj_jacobian_two_asset(ss::HASteadyState{T}, ip::IndividualProblem{T},
                                  grid::HAGrid{T}, income::IncomeProcess{T},
                                  input_var::Symbol, output_var::Symbol;
                                  T_horizon::Int=300, dx::Real=T(1e-4)) where {T<:AbstractFloat}
    haskey(ss.prices, input_var) || throw(ArgumentError(
        "SSJ input :$input_var is not a steady-state price"))
    dx_T = T(dx)
    Th = T_horizon
    prices_ss = copy(ss.prices)
    c_ss = ss.policies[:consumption]
    b_ss = ss.policies[:liquid_savings]
    a_ss = ss.policies[:illiquid_savings]
    V_ss = ss.value_fn
    D_ss = vec(ss.distribution)
    sD = sum(D_ss)
    sD > zero(T) && (D_ss = D_ss ./ sD)
    Lambda_ss = _build_transition_matrix(b_ss, a_ss, grid, income)
    y_ss = _ssj_outcome_vector_two_asset(output_var, c_ss, b_ss, a_ss)

    curlyE = Vector{Vector{T}}(undef, Th)
    curlyE[1] = copy(y_ss)
    for u in 2:Th
        curlyE[u] = Lambda_ss' * curlyE[u-1]
    end

    dY = zeros(T, Th)
    dD = Vector{Vector{T}}(undef, Th)
    V_cont = V_ss
    for s in 1:Th
        prices_step = copy(prices_ss)
        if s == 1
            prices_step[input_var] = prices_ss[input_var] + dx_T
        end
        c_now, b_now, a_now, _, V_now = _two_asset_hh_solve(
            ip, grid, income, prices_step; hh_solver=:egm,
            max_iter=1, tol=T(1e-8), howard_steps=0, init_value=V_cont)
        y_now = _ssj_outcome_vector_two_asset(output_var, c_now, b_now, a_now)
        dY[s] = dot(y_now .- y_ss, D_ss) / dx_T
        isfinite(dY[s]) || (dY[s] = zero(T))
        Lambda_now = _build_transition_matrix(b_now, a_now, grid, income)
        dD[s] = (Lambda_now * D_ss .- Lambda_ss * D_ss) ./ dx_T
        @inbounds for i in eachindex(dD[s])
            isfinite(dD[s][i]) || (dD[s][i] = zero(T))
        end
        V_cont = V_now
    end

    F = zeros(T, Th, Th)
    @inbounds for s in 1:Th
        F[1, s] = dY[s]
    end
    @inbounds for t in 2:Th
        e = curlyE[t-1]
        for s in 1:Th
            F[t, s] = dot(e, dD[s])
        end
    end
    J = zeros(T, Th, Th)
    @inbounds for s in 1:Th
        J[1, s] = F[1, s]
    end
    @inbounds for t in 2:Th
        J[t, 1] = F[t, 1]
        for s in 2:Th
            J[t, s] = J[t-1, s-1] + F[t, s]
        end
    end
    return J
end

function _ssj_outcome_vector_two_asset(output_var::Symbol,
                                       c_pol::AbstractArray{T,3},
                                       b_pol::AbstractArray{T,3},
                                       a_pol::AbstractArray{T,3}) where {T<:AbstractFloat}
    if output_var in (:C, :c, :consumption)
        return vec(c_pol)
    elseif output_var in (:B, :liquid, :liquid_savings)
        return vec(b_pol)
    else
        # :A, :K, :illiquid, :illiquid_savings, :assets, :a, :savings
        return vec(a_pol)
    end
end

# =============================================================================
# _ho_kalman — Ho-Kalman realization algorithm
# =============================================================================

"""
    _ho_kalman(irf_sequence, n_vars, n_shocks, n_reduced)
        → (G1, impact, C_sol, eu, eigenvalues)

Construct a minimal state-space realization from an IRF sequence using the
Ho-Kalman (1966) algorithm.

Given impulse responses h[0], h[1], ..., h[T−1] (each `n_vars × n_shocks`),
build the block-Hankel matrix H and extract a reduced-order state-space model
via truncated SVD:

    x_{t+1} = A x_t + B ε_t
    y_t     = C x_t + D ε_t

The output tuple is mapped to the DSGESolution format:
- `G1::Matrix{T}` — state transition (n_reduced × n_reduced)
- `impact::Matrix{T}` — impact of shocks (n_reduced × n_shocks)
- `C_sol::Vector{T}` — constants (zeros)
- `eu::Vector{Int}` — [1, 1] (existence and uniqueness assumed)
- `eigenvalues::Vector{ComplexF64}` — eigenvalues of G1

# Arguments
- `irf_sequence::Vector{Matrix{T}}` — T-element vector of `n_vars × n_shocks` IRF matrices
- `n_vars::Int` — number of output variables
- `n_shocks::Int` — number of shocks
- `n_reduced::Int` — number of retained states (truncation rank)

# References
- Ho, B. L., & Kalman, R. E. (1966). Effective construction of linear
  state-variable models from input/output functions. *Regelungstechnik*,
  14(12), 545–548.
"""
function _ho_kalman(irf_sequence::Vector{Matrix{T}}, n_vars::Int,
                     n_shocks::Int, n_reduced::Int) where {T<:AbstractFloat}
    T_len = length(irf_sequence)
    T_len >= 2 || throw(ArgumentError(
        "solve (SSJ): Ho-Kalman realization requires at least 2 IRF periods, got T_horizon = $T_len — set T_horizon >= 2."))

    # Use h[1], h[2], ..., h[T-1] (skip h[0] which is the direct impact D)
    # Build block-Hankel matrix:
    #   H = [h[1]   h[2]   ... h[p]  ]
    #       [h[2]   h[3]   ... h[p+1]]
    #       [  ⋮                 ⋮    ]
    #       [h[p]   h[p+1] ... h[2p-1]]
    # where p = floor(T_len/2)

    p = div(T_len - 1, 2)
    p = max(p, 1)

    # Ensure we have enough IRF periods
    n_hankel = min(2 * p, T_len - 1)
    p = div(n_hankel, 2)
    p = max(p, 1)

    # Build Hankel matrix: (p * n_vars) × (p * n_shocks)
    H = zeros(T, p * n_vars, p * n_shocks)
    for i in 1:p
        for j in 1:p
            idx = i + j - 1  # index into irf_sequence (1-based, skip h[0])
            if idx <= T_len - 1
                H[(i-1)*n_vars+1:i*n_vars, (j-1)*n_shocks+1:j*n_shocks] = irf_sequence[idx + 1]
            end
        end
    end

    # Also build shifted Hankel H1 (one step shifted):
    H1 = zeros(T, p * n_vars, p * n_shocks)
    for i in 1:p
        for j in 1:p
            idx = i + j  # shifted by 1
            if idx <= T_len - 1
                H1[(i-1)*n_vars+1:i*n_vars, (j-1)*n_shocks+1:j*n_shocks] = irf_sequence[idx + 1]
            end
        end
    end

    # Truncated SVD of H
    F = svd(H)
    k = min(n_reduced, length(F.S), p * n_vars, p * n_shocks)

    # Prevent zero singular values from causing issues
    s_thresh = max(F.S[1] * T(1e-12), T(1e-30))
    k = max(count(s -> s > s_thresh, F.S[1:k]), 1)

    U_k = F.U[:, 1:k]
    S_k = Diagonal(F.S[1:k])
    V_k = F.Vt[1:k, :]'  # p*n_shocks × k

    S_sqrt = Diagonal(sqrt.(F.S[1:k]))
    S_sqrt_inv = Diagonal(one(T) ./ sqrt.(F.S[1:k]))

    # Extract state-space matrices
    # A = S_sqrt_inv * U_k' * H1 * V_k * S_sqrt_inv
    A = S_sqrt_inv * U_k' * H1 * V_k * S_sqrt_inv
    A = Matrix{T}(A)

    # B = first n_shocks columns of S_sqrt * V_k' → k × n_shocks
    # Actually: B = S_sqrt_inv * U_k' * first block column of H1
    # More robustly: B = first n_shocks columns of (S_sqrt * Vt_k)
    B = S_sqrt * F.Vt[1:k, 1:n_shocks]
    B = Matrix{T}(B)

    # C = first n_vars rows of U_k * S_sqrt → n_vars × k
    C_mat = U_k[1:n_vars, :] * S_sqrt
    C_mat = Matrix{T}(C_mat)

    # For DSGESolution format, we need G1 (state transition) and impact
    # The reduced system is:
    #   x_{t+1} = A x_t + B ε_t
    #   y_t     = C x_t + D ε_t
    #
    # To embed in DSGESolution (y_t = G1 y_{t-1} + impact ε_t + C_sol):
    # We use the state-space matrices directly.
    # G1 is the state transition A, impact is B.
    G1 = A
    impact = B
    C_sol = zeros(T, k)

    eigenvalues = eigvals(ComplexF64.(G1))
    # Determinacy from the realization's spectral radius (#234), not a hardcoded
    # [1,1]. Ho-Kalman realizations of a genuinely-stable (decaying) IRF can land
    # marginally outside the unit circle by numerical roundoff, so allow a small
    # slack (mirrors the Huggett SSJ stability slack) before flagging as explosive.
    rho = maximum(abs, eigenvalues)
    eu = rho <= one(T) + T(1e-6) ? [1, 1] : [0, 0]

    # Direct feed-through D = h[0] — the impact IRF element the block-Hankel
    # deliberately skips (idx+1 indexing above starts at h[1]). Carrying it (with
    # the output map C_mat) lets `irf`/`fevd`/`simulate` report the aggregate
    # C·A^(h-1)·B + D response in (K, r, Y, …) coordinates instead of discarding it.
    D = Matrix{T}(irf_sequence[1])   # n_vars × n_shocks

    return G1, impact, C_sol, eu, eigenvalues, C_mat, D
end

# =============================================================================
# _wrap_hadsge_solution — assemble an HADSGESolution from reduced state-space
# =============================================================================

"""
    _wrap_hadsge_solution(spec, ss, G1, impact, C_sol, eu, eigenvalues, C_obs, D_obs,
                          jacobians, T_horizon, method; explained_variance=1.0)
        → HADSGESolution{T}

Wrap a reduced first-order state-space realization `(G1, impact)` plus its
Ho-Kalman observation map `(C_obs, D_obs)` into the `DSGESolution`/`HADSGESolution`
types so the standard `irf`/`fevd`/`simulate` dispatch reports aggregate outputs.
Used by the Huggett SSJ general-equilibrium path.
"""
function _wrap_hadsge_solution(spec::_CompiledSpec{T}, ss::HASteadyState{T},
                               G1::Matrix{T}, impact::Matrix{T}, C_sol::Vector{T},
                               eu::Vector{Int}, eigenvalues::AbstractVector,
                               C_obs::Matrix{T}, D_obs::Matrix{T},
                               jacobians::Dict{Symbol,Matrix{T}},
                               T_horizon::Int, method::Symbol;
                               explained_variance::T=one(T),
                               obs_names::Vector{String}=String[]) where {T<:AbstractFloat}
    eigenvalues = ComplexF64.(eigenvalues)
    n_red = size(G1, 1)
    endog_names = [Symbol("x_$i") for i in 1:n_red]
    dummy_spec = _CompiledSpec{T}(
        endog_names, [:epsilon], Symbol[], Dict{Symbol,T}(),
        [:(0 + 0) for _ in 1:n_red],
        [((yt, yl, yle, eps, th) -> zero(T)) for _ in 1:n_red],
        0, Int[], zeros(T, n_red), nothing
    )
    Gamma0 = Matrix{T}(I, n_red, n_red)
    linear = LinearDSGE{T}(Gamma0, copy(G1), zeros(T, n_red), copy(impact),
                            zeros(T, n_red, 0), dummy_spec)
    dsge_sol = DSGESolution{T}(G1, impact, C_sol, eu, method, eigenvalues,
                                dummy_spec, linear)
    reduction_basis = Matrix{T}(I, n_red, n_red)
    return HADSGESolution{T}(ss, dsge_sol, method, spec, reduction_basis,
                              T_horizon, n_red, explained_variance, jacobians,
                              C_obs, D_obs, obs_names)
end

# =============================================================================
# _ssj_solve — full SSJ solution pipeline
# =============================================================================

"""
    _ssj_solve(spec, ss; T_horizon=300, n_reduced=30) → HADSGESolution{T}

Full Sequence-Space Jacobian solution. One-asset GE closes go through
[`combine_blocks`](@ref): each `HouseholdSystem` is a [`HetBlock`](@ref)
named by its agent key (several households: `#651`); aggregate
`_NamedEquation`s that define `:r`/`:w`/`:Y` become a firm [`SimpleBlock`](@ref);
market clearing is a residual `SimpleBlock`. Huggett is the household + bond
market special case.

Two-asset models keep the `_ssj_jacobian` helper — a one-unknown capital DAG
cannot close two asset markets. That is an explicit restriction, not a silent
drop of `:two_asset_hank`.

# Arguments
- `spec::_CompiledSpec{T}` — HA-DSGE specification
- `ss::HASteadyState{T}` — pre-computed steady state
- `T_horizon::Int` — Jacobian sequence length (default 300)
- `n_reduced::Int` — number of reduced states in Ho-Kalman (default 30)

# References
- Auclert, A., Bardóczy, B., Rognlie, M., & Straub, L. (2021). Using the
  sequence-space Jacobian to solve and estimate heterogeneous-agent models.
  *Econometrica*, 89(5), 2375–2408.
"""
function _ssj_solve(spec::_CompiledSpec{T}, ss::HASteadyState{T};
                     T_horizon::Int=300,
                     n_reduced::Int=30) where {T<:AbstractFloat}
    if count(a -> a isa HouseholdSystem, values(spec.agents)) > 1
        return _ssj_solve_multipop(spec; ss=ss, T_horizon=T_horizon, n_reduced=n_reduced)
    end
    hh = _hh(spec)
    if hh.grid.n_dims == 2
        return _ssj_solve_two_asset(spec, ss; T_horizon=T_horizon, n_reduced=n_reduced)
    elseif hh.model === :huggett
        return _ssj_solve_huggett(spec, ss; T_horizon=T_horizon, n_reduced=n_reduced)
    else
        return _ssj_solve_production(spec, ss; T_horizon=T_horizon, n_reduced=n_reduced)
    end
end

function _ssj_solve_two_asset(spec::_CompiledSpec{T}, ss::HASteadyState{T};
                              T_horizon::Int, n_reduced::Int) where {T<:AbstractFloat}
    # Two-asset GE needs two unknowns (r_a, r_b). HetBlock + a one-unknown
    # capital DAG cannot close both markets; keep the fake-news helper.
    jacobians = Dict{Symbol,Matrix{T}}()
    in_var = haskey(ss.prices, :r_a) ? :r_a : :r
    J_r_A = _ssj_jacobian(ss, _hh(spec).individual, _hh(spec).grid, _hh(spec).income,
                          in_var, :A; T_horizon=T_horizon)
    n_bad = 0
    @inbounds for i in eachindex(J_r_A)
        if !isfinite(J_r_A[i])
            J_r_A[i] = zero(T)
            n_bad += 1
        end
    end
    n_bad > 0 && @warn "two-asset SSJ: zeroed $n_bad non-finite J_r_A entries"
    jacobians[:J_r_A] = J_r_A
    col1 = _ssj_require_jrA_column(J_r_A)
    irf_seq = [reshape([col1[t]], 1, 1) for t in 1:T_horizon]
    k = max(min(n_reduced, div(T_horizon, 2) - 1), 1)
    local G1, impact, C_sol, eu, eig, C_mat, D
    try
        G1, impact, C_sol, eu, eig, C_mat, D = _ho_kalman(irf_seq, 1, 1, k)
        all(isfinite, G1) || throw(ArgumentError("non-finite Ho-Kalman G1"))
        max_eig = maximum(abs.(eig))
        if max_eig > one(T)
            @warn "two-asset SSJ: Ho-Kalman spectral radius $(max_eig) > 1; " *
                  "returning the unscaled realization"
            eig = ComplexF64.(eig)
        else
            eig = ComplexF64.(eig)
        end
    catch err
        throw(ArgumentError(
            "two-asset SSJ: Ho-Kalman realization failed: $(sprint(showerror, err)). " *
            "Check that J_r_A decays before T_horizon and that the SS cleared."))
    end
    ev = _ssj_explained_variance(J_r_A, k)
    return _wrap_hadsge_solution(spec, ss, G1, impact, C_sol, eu, eig,
                                 C_mat, D, jacobians, T_horizon, :ssj;
                                 explained_variance=ev)
end

function _ssj_require_jrA_column(J::AbstractMatrix{T}) where {T<:AbstractFloat}
    col1 = [J[t, 1] for t in 1:size(J, 1)]
    if maximum(abs, col1) < T(1e-16)
        throw(ArgumentError(
            "two-asset SSJ: first column of J_r_A is numerically zero — " *
            "the household block does not respond to r. Check the steady state and grids."))
    end
    return col1
end

function _ssj_solve_huggett(spec::_CompiledSpec{T}, ss::HASteadyState{T};
                            T_horizon::Int, n_reduced::Int,
                            observables::Union{Nothing,AbstractVector{Symbol}}=nothing) where {T<:AbstractFloat}
    hh_name = only(keys(spec.agents))
    want_c = observables !== nothing && any(o -> o in (:C, :c, :consumption), observables)
    hh_outs = want_c ? Symbol[:A, :C] : Symbol[:A]
    household = HetBlock(spec, ss; inputs=[:r, :w], outputs=hh_outs, name=hh_name)
    bond_market = SimpleBlock(x -> [x[1]];
                              inputs=[:A], outputs=[:bond_mkt],
                              ss_inputs=Dict(:A => household.ss_outputs[:A]),
                              name=:bond_market)
    dag = combine_blocks(household, bond_market; name=:huggett)
    gej = ssj_jacobian(dag; unknowns=[:r], targets=[:bond_mkt], shocks=[:w],
                       T_horizon=T_horizon, target_tol=Inf)
    jacobians = Dict{Symbol,Matrix{T}}(
        :H_U => gej.curlyJ[:bond_mkt][:r],
        :H_Z => gej.curlyJ[:bond_mkt][:w],
    )
    rho = T(get(_hh(spec).het_params, :rho_e, get(spec.param_values, :rho_z, 0.9)))
    sigma_e = T(get(spec.param_values, :sigma_z, get(_hh(spec).het_params, :sigma_e, one(T))))
    dw = T[sigma_e * rho^(t - 1) for t in 1:T_horizon]
    ir = ssj_irf(gej, Dict(:w => dw); residual=false)
    obs_syms = observables === nothing ? Symbol[:r] :
               Symbol[o for o in observables if haskey(ir.paths, o)]
    isempty(obs_syms) && (obs_syms = Symbol[:r])
    irf_mat = Matrix{T}(undef, length(obs_syms), T_horizon)
    for (io, o) in enumerate(obs_syms)
        irf_mat[io, :] .= ir.paths[o]
    end
    return _ssj_realize(spec, ss, irf_mat, [string(o) for o in obs_syms],
                        jacobians, T_horizon, n_reduced)
end

function _ssj_solve_production(spec::_CompiledSpec{T}, ss::HASteadyState{T};
                               T_horizon::Int, n_reduced::Int) where {T<:AbstractFloat}
    household, firm, mkt, has_labor = _ssj_production_blocks(spec, ss)
    # Household prices are the SS prices; firm residuals are evaluated at the
    # same K_ss. Estimation at off-equilibrium θ can leave a wedge — do not
    # warn on every likelihood call (hand-built DAGs keep the default ss_tol).
    dag = combine_blocks(firm, household, mkt; name=:production, ss_tol=T(Inf))
    unknowns = has_labor ? Symbol[:K, :L] : Symbol[:K]
    targets = has_labor ? Symbol[:asset_mkt, :labor_mkt] : Symbol[:asset_mkt]
    gej = ssj_jacobian(dag; unknowns=unknowns, targets=targets, shocks=[:Z],
                       T_horizon=T_horizon, target_tol=Inf)
    jacobians = Dict{Symbol,Matrix{T}}(
        :H_U => gej.H_U,
        :H_Z => gej.H_Z,
    )
    rho = T(get(spec.param_values, :rho_z, get(_hh(spec).het_params, :rho_z, 0.95)))
    sigma_z = T(get(spec.param_values, :sigma_z, get(_hh(spec).het_params, :sigma_z, one(T))))
    dZ = T[sigma_z * rho^(t - 1) for t in 1:T_horizon]
    ir = ssj_irf(gej, Dict(:Z => dZ); residual=false)
    # Expose all aggregate DAG observables in canonical order starting with :K
    cand = has_labor ? (:K, :r, :w, :Y, :L) : (:K, :r, :w, :Y)
    obs_syms = Symbol[o for o in cand if haskey(ir.paths, o)]
    isempty(obs_syms) && (obs_syms = Symbol[:K])
    irf_mat = Matrix{T}(undef, length(obs_syms), T_horizon)
    for (io, o) in enumerate(obs_syms)
        irf_mat[io, :] .= ir.paths[o]
    end
    ev = _ssj_explained_variance(gej.H_U, n_reduced)
    return _ssj_realize(spec, ss, irf_mat, [string(o) for o in obs_syms],
                        jacobians, T_horizon, n_reduced;
                        explained_variance=ev)
end

function _ssj_realize(spec::_CompiledSpec{T}, ss::HASteadyState{T},
                      irf_mat::AbstractMatrix{T},
                      obs_names::Vector{String},
                      jacobians::Dict{Symbol,Matrix{T}},
                      T_horizon::Int, n_reduced::Int;
                      explained_variance::T=one(T)) where {T<:AbstractFloat}
    n_obs = size(irf_mat, 1)
    irf_seq = [reshape(T[irf_mat[i, t] for i in 1:n_obs], n_obs, 1) for t in 1:T_horizon]
    k = max(min(n_reduced, div(T_horizon, 2) - 1), 1)
    G1, impact, C_sol, eu, eig, C_mat, D = _ho_kalman(irf_seq, n_obs, 1, k)
    max_eig = maximum(abs.(eig))
    if max_eig > one(T)
        G1 .*= T(0.999) / max_eig
        eig = ComplexF64.(eigvals(ComplexF64.(G1)))
        eu = [1, 1]
    end
    return _wrap_hadsge_solution(spec, ss, G1, impact, C_sol, eu, eig,
                                 C_mat, D, jacobians, T_horizon, :ssj;
                                 explained_variance=explained_variance,
                                 obs_names=obs_names)
end

function _ssj_realize(spec::_CompiledSpec{T}, ss::HASteadyState{T},
                      irf_col::AbstractVector{T},
                      jacobians::Dict{Symbol,Matrix{T}},
                      T_horizon::Int, n_reduced::Int;
                      explained_variance::T=one(T),
                      obs_names::Vector{String}=String[]) where {T<:AbstractFloat}
    irf_mat = reshape(collect(T, irf_col), 1, T_horizon)
    return _ssj_realize(spec, ss, irf_mat, obs_names, jacobians, T_horizon, n_reduced;
                        explained_variance=explained_variance)
end

function _ssj_explained_variance(J::AbstractMatrix{T}, n_red::Int) where {T<:AbstractFloat}
    F = svd(J)
    total = sum(F.S .^ 2)
    kept = sum(F.S[1:min(n_red, length(F.S))] .^ 2)
    return total > zero(T) ? T(kept / total) : one(T)
end

"""Pack HA steady-state levels into the residual `y` order `spec.endog`."""
function _ha_level_vector(spec::_CompiledSpec{T}, ss::HASteadyState{T}) where {T<:AbstractFloat}
    y = zeros(T, spec.n_endog)
    hp = _hh(spec).het_params
    for (i, v) in enumerate(spec.endog)
        if haskey(ss.aggregates, v)
            y[i] = ss.aggregates[v]
        elseif haskey(ss.prices, v)
            y[i] = ss.prices[v]
        elseif haskey(hp, v)
            y[i] = hp[v]
        elseif v === :Z
            y[i] = one(T)
        end
    end
    return y
end

"""Firm / identity `SimpleBlock` from residuals whose `defines` are `outputs`."""
function _simple_block_from_equations(spec::_CompiledSpec{T}, ss::HASteadyState{T},
                                      outputs::Vector{Symbol},
                                      inputs::Vector{Symbol};
                                      lags::Dict{Symbol,Vector{Int}}=Dict{Symbol,Vector{Int}}(),
                                      ss_inputs::Dict{Symbol,T},
                                      name::Symbol) where {T<:AbstractFloat}
    eqs = _NamedEquation[]
    out_idx = Int[]
    for o in outputs
        j = findfirst(eq -> eq.defines === o, spec.equations)
        j === nothing && throw(ArgumentError(
            "SSJ: no aggregate equation defines :$o. Name it " *
            "(`$o[t] = ...`) so the firm SimpleBlock can be built."))
        push!(eqs, spec.equations[j])
        push!(out_idx, findfirst(==(o), spec.endog))
    end
    in_idx = Dict{Symbol,Int}(i => findfirst(==(i), spec.endog) for i in inputs)
    y0 = _ha_level_vector(spec, ss)
    θ = spec.param_values
    ε0 = zeros(T, spec.n_exog)
    lag_map = Dict{Symbol,Vector{Int}}()
    arg_order = Tuple{Symbol,Int}[]
    for i in inputs
        li = sort(unique(collect(Int, get(lags, i, Int[0]))))
        lag_map[i] = li
        for l in li
            push!(arg_order, (i, l))
        end
    end
    f = function (x)
        S = eltype(x)
        y_t = S.(y0)
        y_lag = S.(y0)
        @inbounds for (k, (var, l)) in enumerate(arg_order)
            idx = in_idx[var]
            if l > 0
                y_lag[idx] = x[k]
            else
                y_t[idx] = x[k]
            end
        end
        S[y_t[out_idx[j]] - eqs[j].residual(y_t, y_lag, y_t, ε0, θ)
          for j in eachindex(outputs)]
    end
    return SimpleBlock(f; inputs=inputs, outputs=outputs, lags=lags,
                       ss_inputs=ss_inputs, name=name)
end

function _ssj_production_blocks(spec::_CompiledSpec{T}, ss::HASteadyState{T}) where {T<:AbstractFloat}
    hh_name = only(keys(spec.agents))
    hh_inputs = Symbol[v for v in (:r, :w) if haskey(ss.prices, v)]
    isempty(hh_inputs) && throw(ArgumentError(
        "SSJ: household HetBlock needs a :r or :w price in the steady state"))
    has_labor = _hh(spec).individual.labor !== nothing
    hh_outputs = has_labor ? Symbol[:A, :L_s] : Symbol[:A]
    household = HetBlock(spec, ss; inputs=hh_inputs, outputs=hh_outputs, name=hh_name)

    K_ss = ss.aggregates[:K]
    Z_ss = haskey(ss.aggregates, :Z) ? ss.aggregates[:Z] :
           T(get(_hh(spec).het_params, :Z, one(T)))

    if has_labor
        L_ss = household.ss_outputs[:L_s]
        firm_outputs = Symbol[v for v in (:r, :w, :Y) if any(eq -> eq.defines === v, spec.equations)]
        if :L in spec.endog && !isempty(firm_outputs)
            firm_inputs = Symbol[:K, :L]
            :Z in spec.endog && push!(firm_inputs, :Z)
            ss_in = Dict{Symbol,T}(:K => K_ss, :L => L_ss)
            :Z in firm_inputs && (ss_in[:Z] = Z_ss)
            firm = _simple_block_from_equations(spec, ss, firm_outputs, firm_inputs;
                                                lags=Dict(:K => [1]),
                                                ss_inputs=ss_in, name=:firm)
        else
            hp = _hh(spec).het_params
            alpha = T(get(spec.param_values, :alpha, get(hp, :alpha, T(0.36))))
            delta = T(get(spec.param_values, :delta, get(hp, :delta, T(0.025))))
            firm = SimpleBlock(
                x -> begin
                    Klag, Lt, Zt = x[1], x[2], x[3]
                    kl = Klag / Lt
                    r = alpha * Zt * kl^(alpha - one(eltype(x))) - delta
                    w = (one(eltype(x)) - alpha) * Zt * kl^alpha
                    Y = Zt * Klag^alpha * Lt^(one(eltype(x)) - alpha)
                    [r, w, Y]
                end;
                inputs=[:K, :L, :Z], outputs=[:r, :w, :Y],
                lags=Dict(:K => [1]),
                ss_inputs=Dict(:K => K_ss, :L => L_ss, :Z => Z_ss),
                name=:firm)
        end
        mkt = SimpleBlock(x -> [x[1] - x[2], x[3] - x[4]];
                          inputs=[:A, :K, :L_s, :L], outputs=[:asset_mkt, :labor_mkt],
                          ss_inputs=Dict(:A => household.ss_outputs[:A], :K => K_ss,
                                         :L_s => L_ss, :L => L_ss),
                          name=:asset_market)
        return household, firm, mkt, true
    end

    firm_outputs = Symbol[v for v in (:r, :w, :Y) if any(eq -> eq.defines === v, spec.equations)]
    isempty(firm_outputs) && throw(ArgumentError(
        "SSJ: expected aggregate equations defining :r and :w (and optionally :Y). " *
        "Write e.g. `r[t] = α * Z[t] * K[t-1]^(α-1) - δ`."))
    firm_inputs = Symbol[:K]
    :Z in spec.endog && push!(firm_inputs, :Z)
    ss_in = Dict{Symbol,T}(:K => K_ss)
    :Z in firm_inputs && (ss_in[:Z] = Z_ss)
    firm = _simple_block_from_equations(spec, ss, firm_outputs, firm_inputs;
                                        lags=Dict(:K => [1]),
                                        ss_inputs=ss_in, name=:firm)

    mkt = SimpleBlock(x -> [x[1] - x[2]];
                      inputs=[:A, :K], outputs=[:asset_mkt],
                      ss_inputs=Dict(:A => household.ss_outputs[:A], :K => K_ss),
                      name=:asset_market)
    return household, firm, mkt, false
end

# =============================================================================
# Multi-population HouseholdSystem SSJ (#651)
# =============================================================================

# Distinct HetBlock output aliases (G-16 closed set). Assigned in agent-key order.
const _MULTIPOP_ASSET_ALIASES = (:A, :B, :assets, :a, :savings, :K)

function _named_households(spec::_CompiledSpec)
    out = Tuple{Symbol,HouseholdSystem}[]
    for (k, v) in pairs(spec.agents)
        v isa HouseholdSystem && push!(out, (k, v))
    end
    return out
end

function _multipop_named_households(spec::_CompiledSpec)
    named = _named_households(spec)
    n = length(named)
    n == 0 && throw(ArgumentError(
        "solve: no HouseholdSystem on spec (agents = $(keys(spec.agents)))"))
    if n != length(spec.agents)
        throw(ArgumentError(
            "solve: mixed agent kinds (" *
            join(string.(keys(spec.agents)), ", ") *
            ") are not supported yet (#651). " *
            "Compose mixed-agent populations in an Economy with explicit @agent blocks."))
    end
    n > length(_MULTIPOP_ASSET_ALIASES) && throw(ArgumentError(
        "solve: at most $(length(_MULTIPOP_ASSET_ALIASES)) HouseholdSystems " *
        "can share one SSJ DAG (#651); got $n."))
    for (k, hh) in named
        hh.grid.n_dims == 1 || throw(ArgumentError(
            "solve: multiple HouseholdSystems require one-asset grids (#651); " *
            "population :$k has n_dims=$(hh.grid.n_dims)."))
    end
    models = unique(hh.model for (_, hh) in named)
    if length(models) > 1 && (:huggett in models)
        throw(ArgumentError(
            "solve: mixed :huggett and production HouseholdSystems (#651). " *
            "Compose distinct populations in an Economy with explicit @agent blocks."))
    end
    return named
end

_household_mass(hh::HouseholdSystem{T}) where {T<:AbstractFloat} =
    T(get(hh.het_params, :mass, one(T)))

function _household_asset_supply(hh::HouseholdSystem{T}, prices::Dict{Symbol,T};
                                 init_policy=nothing,
                                 hh_solver::Symbol=:egm) where {T<:AbstractFloat}
    ip, grid, income = hh.individual, hh.grid, hh.income
    if hh_solver === :vfi
        _, c_pol, a_pol, _ = _vfi_solve(ip, grid, income, prices;
                                        max_iter=1000, tol=T(1e-8), howard_steps=20,
                                        init_policy=init_policy)
    else
        c_pol, a_pol, _ = _egm_solve(ip, grid, income, prices;
                                     max_iter=1000, tol=T(1e-10),
                                     init_policy=init_policy)
    end
    Lambda = _build_transition_matrix(a_pol, grid, income)
    dist, _ = _stationary_dist_young(Lambda; max_iter=10_000, tol=T(1e-12))
    A = _aggregate(dist, grid; var_index=1)
    return (c_pol=c_pol, a_pol=a_pol, dist=dist, A=_household_mass(hh) * A)
end

function _household_ss_from_pe(hh::HouseholdSystem{T}, prices::Dict{Symbol,T},
                               pe) where {T<:AbstractFloat}
    n_a = hh.grid.n_points[1]
    n_e = hh.grid.n_income
    dist_r = reshape(copy(pe.dist), n_a, n_e)
    policies = Dict{Symbol,Array{T}}(:savings => pe.a_pol, :consumption => pe.c_pol)
    gdiag = _ha_grid_diagnostics(pe.a_pol, pe.dist, hh.grid)
    euler_mid = _euler_error_stats(pe.c_pol, pe.a_pol, hh.individual, hh.grid,
                                   hh.income, prices)
    inc_marg = vec(sum(dist_r, dims=1))
    Y_val = sum(inc_marg .* hh.income.states) * get(prices, :w, one(T))
    aggregates = Dict{Symbol,T}(
        :K => pe.A / _household_mass(hh),
        :A => pe.A / _household_mass(hh),
        :Y => Y_val,
        :excess_demand => zero(T),
        :A_policy => gdiag.assets_desired,
        :A_residual => gdiag.clearing_residual,
    )
    value_fn = _policy_value_fn(pe.c_pol, pe.a_pol, hh.individual, hh.grid, hh.income)
    return HASteadyState{T}(
        policies, dist_r, value_fn, copy(prices), aggregates,
        hh.grid, hh.income, true, 0, euler_mid.max, zero(T);
        euler=(midpoints=euler_mid, nodes=euler_mid))
end

function _multipop_is_huggett(named)
    return all(hh.model === :huggett for (_, hh) in named)
end

function _multipop_clearing(others, huggett::Bool, hh_solver::Symbol)
    base = huggett ? _huggett_clearing() : _aiyagari_clearing(_default_cobb_douglas_price_fn)
    warm = Dict{Symbol,Any}()
    return function (r, params)
        K_d0, prices = base(r, params)
        isfinite(K_d0) || return (K_d0, prices)
        extra = zero(typeof(r))
        for (k, hh) in others
            pe = _household_asset_supply(hh, prices;
                                         init_policy=get(warm, k, nothing),
                                         hh_solver=hh_solver)
            warm[k] = pe.c_pol
            extra += pe.A
        end
        return (K_d0 - extra, prices)
    end
end

function _multipop_steady_states(spec::_CompiledSpec{T}, named;
                                 ss=nothing,
                                 hh_solver::Symbol=:egm,
                                 r_bounds=nothing,
                                 max_iter::Int=200,
                                 tol::Real=T(1e-8),
                                 kwargs...) where {T<:AbstractFloat}
    huggett = _multipop_is_huggett(named)
    if ss isa HASteadyState{T}
        pivot_idx = argmax(i -> named[i][2].individual.beta, eachindex(named))
        pivot_key = named[pivot_idx][1]
        ss_map = Dict{Symbol,HASteadyState{T}}(pivot_key => ss)
        other_idxs = [i for i in eachindex(named) if i != pivot_idx]
        other_ss = Vector{HASteadyState{T}}(undef, length(other_idxs))
        _parallel_for(length(other_idxs); greedy=true) do slot
            _, hh = named[other_idxs[slot]]
            pe = _household_asset_supply(hh, ss.prices; hh_solver=hh_solver)
            other_ss[slot] = _household_ss_from_pe(hh, ss.prices, pe)
        end
        for (slot, i) in enumerate(other_idxs)
            ss_map[named[i][1]] = other_ss[slot]
        end
        return ss_map, ss, huggett
    elseif ss isa AbstractDict
        pivot_idx = argmax(i -> named[i][2].individual.beta, eachindex(named))
        return ss, ss[named[pivot_idx][1]], huggett
    end
    # Bisect on the most patient household so `_ha_steady_state` caps r below
    # every population's 1/β − 1 existence bound.
    pivot_idx = argmax(i -> named[i][2].individual.beta, eachindex(named))
    pivot_key, pivot = named[pivot_idx]
    others = Tuple{Symbol,HouseholdSystem}[named[i] for i in eachindex(named) if i != pivot_idx]
    βmax = pivot.individual.beta
    rb = r_bounds === nothing ?
         (huggett ? (T(-0.05), one(T) / βmax - one(T) - T(1e-4)) : (T(-0.01), T(0.04))) :
         r_bounds
    params = copy(pivot.het_params)
    haskey(params, :alpha) || (params[:alpha] = T(0.36))
    haskey(params, :delta) || (params[:delta] = T(0.025))
    haskey(params, :Z) || (params[:Z] = one(T))
    haskey(params, :L) || (params[:L] = one(T))
    m1 = _household_mass(pivot)
    raw_clr = _multipop_clearing(others, huggett, hh_solver)
    clr = if m1 == one(T)
        raw_clr
    else
        function (r, p)
            K_d, prices = raw_clr(r, p)
            isfinite(K_d) || return (K_d, prices)
            return (K_d / m1, prices)
        end
    end
    ss_kwargs = Dict{Symbol,Any}()
    for k in (:K_init, :rtol, :r_atol, :grid_check, :verbose)
        haskey(kwargs, k) && (ss_kwargs[k] = kwargs[k])
    end
    ss_pivot = _ha_steady_state(
        pivot.individual, pivot.grid, pivot.income,
        _default_cobb_douglas_price_fn, params;
        r_bounds=rb, max_iter=max_iter, tol=tol, hh_solver=hh_solver,
        clearing_fn=clr, ss_kwargs...)
    ss_map = Dict{Symbol,HASteadyState{T}}(pivot_key => ss_pivot)
    for (k, hh) in others
        pe = _household_asset_supply(hh, ss_pivot.prices; hh_solver=hh_solver)
        ss_map[k] = _household_ss_from_pe(hh, ss_pivot.prices, pe)
    end
    return ss_map, ss_pivot, huggett
end

function _ssj_multipop_hetblocks(named, ss_map::Dict{Symbol,HASteadyState{T}}) where {T<:AbstractFloat}
    blocks = HetBlock{T}[]
    aliases = Symbol[]
    masses = T[]
    for (i, (k, hh)) in enumerate(named)
        ss = ss_map[k]
        o = _MULTIPOP_ASSET_ALIASES[i]
        inputs = Symbol[v for v in (:r, :w) if haskey(ss.prices, v)]
        isempty(inputs) && throw(ArgumentError(
            "solve: HouseholdSystem :$k has no :r/:w in its steady-state prices (#651)"))
        hb = HetBlock(ss, hh.individual, hh.grid, hh.income;
                      inputs=inputs, outputs=[o], name=k)
        push!(blocks, hb)
        push!(aliases, o)
        push!(masses, _household_mass(hh))
    end
    return blocks, aliases, masses
end

function _ssj_multipop_market(aliases::Vector{Symbol}, masses::Vector{T},
                              ss_in_A::Dict{Symbol,T}, K_ss::T,
                              huggett::Bool) where {T<:AbstractFloat}
    n = length(aliases)
    if huggett
        f = function (x)
            s = zero(eltype(x))
            @inbounds for i in 1:n
                s += masses[i] * x[i]
            end
            return [s]
        end
        return SimpleBlock(f; inputs=aliases, outputs=[:bond_mkt],
                           ss_inputs=ss_in_A, name=:bond_market)
    end
    f = function (x)
        s = -x[n + 1]
        @inbounds for i in 1:n
            s += masses[i] * x[i]
        end
        return [s]
    end
    ins = copy(aliases)
    push!(ins, :K)
    ss_in = copy(ss_in_A)
    ss_in[:K] = K_ss
    return SimpleBlock(f; inputs=ins, outputs=[:asset_mkt],
                       ss_inputs=ss_in, name=:asset_market)
end

# Named aggregate equations close a production-economy firm only when they
# define :r (households price off r). Y-only or empty-of-r leftovers throw so
# Huggett specs and incomplete firm blocks do not silently drop the equations.
function _ssj_multipop_firm_outputs(spec::_CompiledSpec)
    return Symbol[v for v in (:r, :w, :Y) if any(eq -> eq.defines === v, spec.equations)]
end

function _ssj_multipop_require_firm_or_empty(spec::_CompiledSpec)
    outs = _ssj_multipop_firm_outputs(spec)
    (:r in outs || isempty(spec.equations)) && return outs
    throw(ArgumentError(
        "solve: multi-population SSJ found named aggregate equations that do not " *
        "define :r/:w; write those definitions or omit the equations to use the " *
        "built-in Cobb–Douglas firm (#651)."))
end

function _ssj_multipop_firm(named, spec::_CompiledSpec{T}, ss::HASteadyState{T},
                            K_ss::T) where {T<:AbstractFloat}
    firm_outputs = _ssj_multipop_require_firm_or_empty(spec)
    if :r in firm_outputs
        firm_inputs = Symbol[:K]
        :Z in spec.endog && push!(firm_inputs, :Z)
        Z_ss = haskey(ss.aggregates, :Z) ? ss.aggregates[:Z] :
               T(get(named[1][2].het_params, :Z, one(T)))
        ss_in = Dict{Symbol,T}(:K => K_ss)
        :Z in firm_inputs && (ss_in[:Z] = Z_ss)
        return _simple_block_from_equations(spec, ss, firm_outputs, firm_inputs;
                                            lags=Dict(:K => [1]),
                                            ss_inputs=ss_in, name=:firm)
    end
    p = named[1][2].het_params
    alpha = T(get(p, :alpha, get(spec.param_values, :alpha, T(0.36))))
    delta = T(get(p, :delta, get(spec.param_values, :delta, T(0.025))))
    Z = T(get(p, :Z, one(T)))
    L = T(get(p, :L, one(T)))
    return SimpleBlock(
        x -> begin
            Klag, Zt = x[1], x[2]
            kl = Klag / L
            r = alpha * Zt * kl^(alpha - one(eltype(x))) - delta
            w = (one(eltype(x)) - alpha) * Zt * kl^alpha
            Y = Zt * Klag^alpha * L^(one(eltype(x)) - alpha)
            [r, w, Y]
        end;
        inputs=[:K, :Z], outputs=[:r, :w, :Y],
        lags=Dict(:K => [1]),
        ss_inputs=Dict(:K => K_ss, :Z => Z),
        name=:firm)
end

"""
    _ssj_solve_multipop(spec; T_horizon, n_reduced, kwargs...) → HADSGESolution

Sequence-space GE for two or more named [`HouseholdSystem`](@ref)s. Each
population is a [`HetBlock`](@ref) named by its agent key (free names; not
`:household`). Market clearing is a [`SimpleBlock`](@ref); the DAG is assembled
by [`combine_blocks`](@ref). Agent FOCs never enter gensys.
"""
function _ssj_solve_multipop(spec::_CompiledSpec{T};
                             T_horizon::Int=300,
                             n_reduced::Int=30,
                             ss=nothing,
                             method::Symbol=:ssj,
                             kwargs...) where {T<:AbstractFloat}
    named = _multipop_named_households(spec)
    ss_map, ss_rep, huggett = _multipop_steady_states(spec, named; ss=ss, kwargs...)
    het_blocks, aliases, masses = _ssj_multipop_hetblocks(named, ss_map)
    ss_in_A = Dict{Symbol,T}(aliases[i] => het_blocks[i].ss_outputs[aliases[i]]
                             for i in eachindex(aliases))
    # ss_tol/target_tol are Inf because non-pivot populations are partial
    # equilibrium: their market residuals do not hold until the pivot clears.
    if huggett
        _ssj_multipop_require_firm_or_empty(spec)
        mkt = _ssj_multipop_market(aliases, masses, ss_in_A, zero(T), true)
        dag = combine_blocks(het_blocks..., mkt; name=:multipop, ss_tol=T(Inf))
        gej = ssj_jacobian(dag; unknowns=[:r], targets=[:bond_mkt], shocks=[:w],
                           T_horizon=T_horizon, target_tol=Inf)
        rho = T(get(named[1][2].het_params, :rho_e,
                    get(spec.param_values, :rho_z, 0.9)))
        sigma_e = T(get(spec.param_values, :sigma_z,
                        get(named[1][2].het_params, :sigma_e, one(T))))
        dw = T[sigma_e * rho^(t - 1) for t in 1:T_horizon]
        ir = ssj_irf(gej, Dict(:w => dw); residual=false)
        obs_syms = Symbol[:r]
        irf_mat = reshape(collect(T, ir.paths[:r]), 1, T_horizon)
        resid = sum(masses[i] * het_blocks[i].ss_outputs[aliases[i]]
                    for i in eachindex(aliases))
        @info "multipop SSJ: bond-market residual $(resid) after pivot clear (#651)"
    else
        K_ss = zero(T)
        for i in eachindex(named)
            K_ss += masses[i] * ss_map[named[i][1]].aggregates[:K]
        end
        firm = _ssj_multipop_firm(named, spec, ss_rep, K_ss)
        mkt = _ssj_multipop_market(aliases, masses, ss_in_A, K_ss, false)
        dag = combine_blocks(firm, het_blocks..., mkt; name=:multipop, ss_tol=T(Inf))
        gej = ssj_jacobian(dag; unknowns=[:K], targets=[:asset_mkt], shocks=[:Z],
                           T_horizon=T_horizon, target_tol=Inf)
        rho = T(get(spec.param_values, :rho_z,
                    get(named[1][2].het_params, :rho_z, 0.95)))
        sigma_z = T(get(spec.param_values, :sigma_z,
                        get(named[1][2].het_params, :sigma_z, one(T))))
        dZ = T[sigma_z * rho^(t - 1) for t in 1:T_horizon]
        ir = ssj_irf(gej, Dict(:Z => dZ); residual=false)
        obs_syms = Symbol[o for o in (:K, :r, :w, :Y) if haskey(ir.paths, o)]
        isempty(obs_syms) && (obs_syms = Symbol[:K])
        irf_mat = Matrix{T}(undef, length(obs_syms), T_horizon)
        for (io, o) in enumerate(obs_syms)
            irf_mat[io, :] .= ir.paths[o]
        end
        A_ss = sum(masses[i] * het_blocks[i].ss_outputs[aliases[i]]
                   for i in eachindex(aliases))
        @info "multipop SSJ: asset-market residual $(A_ss - K_ss) after pivot clear (#651)"
    end
    jacobians = Dict{Symbol,Matrix{T}}(:H_U => gej.H_U, :H_Z => gej.H_Z)
    ev = _ssj_explained_variance(gej.H_U, n_reduced)
    return _ssj_realize(spec, ss_rep, irf_mat, [string(o) for o in obs_syms],
                        jacobians, T_horizon, n_reduced;
                        explained_variance=ev)
end
