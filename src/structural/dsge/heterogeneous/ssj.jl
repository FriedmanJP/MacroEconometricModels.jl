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
    _infer_return_timing(ss::HASteadyState) → Symbol

Infer the interest-rate timing convention from the steady state:
- `:ex_ante` for pure-exchange zero-net-supply risk-free bond economies
  (Huggett, where `ss.aggregates[:K_demand] == 0`): `r_t` is quoted at date `t`
  on savings `a_t` (entering date-`t` Euler) and paid at date `t+1`.
- `:ex_post` for production/capital economies (`K_demand > 0`): `r_t` is the
  realized marginal product paid at date `t` on predetermined capital `a_{t-1}`
  (entering date-`t` budget), so savings `a_t` earn `r_{t+1}` (entering date-`t` Euler).
"""
@inline function _infer_return_timing(ss::HASteadyState{T}) where {T<:AbstractFloat}
    if haskey(ss.aggregates, :K_demand) && iszero(ss.aggregates[:K_demand])
        return :ex_ante
    end
    return :ex_post
end

"""
    _EGMBackwardWorkspace{T}

Preallocated scratch buffers for `_egm_backward_step` (#1068), avoiding
per-horizon array allocations across fake-news backward sweeps.
"""
struct _EGMBackwardWorkspace{T<:AbstractFloat}
    gross_R::Vector{T}
    gross_R_euler::Vector{T}
    net_inc::Vector{T}
    ghh_disutil_now::Vector{T}
    ghh_disutil_next::Vector{T}
    emu::Vector{T}
    c_endo::Vector{T}
    a_endo::Vector{T}
end

function _EGMBackwardWorkspace{T}(n_a::Int, n_e::Int) where {T<:AbstractFloat}
    return _EGMBackwardWorkspace{T}(
        zeros(T, n_e), zeros(T, n_e), zeros(T, n_e),
        zeros(T, n_e), zeros(T, n_e),
        zeros(T, n_a), zeros(T, n_a), zeros(T, n_a),
    )
end

"""
    _egm_backward_step(ip, grid, income, prices, c_next;
                       prices_next=prices, prices_euler=prices_next,
                       Pi=income.transition, ws=nothing) → (c_now, a_now)

Perform ONE Endogenous Grid Method backward step: given the *continuation*
consumption policy `c_next` (`n_a × n_e`, the policy in force next period),
current budget `prices`, and Euler-return prices `prices_euler` (defaulting to
`prices_next`, i.e. `r_{t+1}` under ex-post production timing; #1069), return
the current-period consumption and savings policies.

Uses after-tax gross returns `gross_R[j] = budget_fn(1, e_j, p) - budget_fn(0, e_j, p)`
for both budget inversion (at `prices`) and Euler inversion (at `prices_euler`),
an `O(n_a)` two-pointer merge over sorted `a_endo -> a_grid`, and optional
preallocated scratch buffers `ws` (#1068).
"""
function _egm_backward_step(ip::IndividualProblem{T}, grid::HAGrid{T},
                            income::IncomeProcess{T}, prices::Dict{Symbol,T},
                            c_next::AbstractMatrix{T};
                            prices_next::Dict{Symbol,T}=prices,
                            prices_euler::Dict{Symbol,T}=prices_next,
                            Pi::AbstractMatrix{T}=income.transition,
                            ws::Union{Nothing,_EGMBackwardWorkspace{T}}=nothing) where {T<:AbstractFloat}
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
    w = get(prices, :w, one(T))
    w_next = get(prices_next, :w, w)

    ls = ip.labor
    has_labor = ls !== nothing
    ghh = has_labor && ls.kind === :ghh

    buf = ws === nothing ? _EGMBackwardWorkspace{T}(n_a, n_e) : ws
    gross_R = buf.gross_R
    gross_R_euler = buf.gross_R_euler
    net_inc = buf.net_inc
    ghh_disutil_now = buf.ghh_disutil_now
    ghh_disutil_next = buf.ghh_disutil_next
    emu = buf.emu
    c_endo = buf.c_endo
    a_endo = buf.a_endo

    same_euler = (prices_euler === prices)
    @inbounds for j in 1:n_e
        ej = e_vals[j]
        b0 = ip.budget_fn(zero(T), ej, prices)
        gross_R[j] = ip.budget_fn(one(T), ej, prices) - b0
        if same_euler
            gross_R_euler[j] = gross_R[j]
        else
            b0_e = ip.budget_fn(zero(T), ej, prices_euler)
            gross_R_euler[j] = ip.budget_fn(one(T), ej, prices_euler) - b0_e
        end
        if !has_labor
            net_inc[j] = b0
        elseif ghh
            ytil, _, dj = _ghh_net_income(ls, w * ej)
            _, _, dj_next = _ghh_net_income(ls, w_next * ej)
            net_inc[j] = (b0 - w * ej) + ytil
            ghh_disutil_now[j] = dj
            ghh_disutil_next[j] = dj_next
        else
            net_inc[j] = b0 - w * ej
        end
    end

    c_now = Matrix{T}(undef, n_a, n_e)
    a_now = Matrix{T}(undef, n_a, n_e)

    @inbounds for j in 1:n_e
        fill!(emu, zero(T))
        for jp in 1:n_e
            wgt = Pi[j, jp] * gross_R_euler[jp]
            if ghh
                dj_p = ghh_disutil_next[jp]
                for i in 1:n_a
                    emu[i] += wgt * u_prime(max(c_next[i, jp] - dj_p, T(1e-12)))
                end
            else
                for i in 1:n_a
                    emu[i] += wgt * u_prime(c_next[i, jp])
                end
            end
        end
        for i in 1:n_a
            c_endo[i] = u_prime_inv(beta * emu[i])
        end
        inv_R = inv(gross_R[j])
        if has_labor && !ghh
            we = w * e_vals[j]
            for i in 1:n_a
                lab_inc = we * labor_supply(ls, we, u_prime(c_endo[i]))
                a_endo[i] = (c_endo[i] + a_grid[i] - net_inc[j] - lab_inc) * inv_R
            end
        else
            for i in 1:n_a
                a_endo[i] = (c_endo[i] + a_grid[i] - net_inc[j]) * inv_R
            end
        end

        # O(n_a) two-pointer merge over sorted a_endo -> a_grid (#1068)
        p_merge = 1
        a_endo_1 = a_endo[1]
        a_endo_end = a_endo[n_a]
        ej = e_vals[j]
        for i in 1:n_a
            a_val = a_grid[i]
            if a_val < a_endo_1
                if has_labor && !ghh
                    c_now[i, j] = _solve_constrained_c(ls, u_prime, a_val, j,
                                                       gross_R, net_inc, w,
                                                       ej, a_min)
                else
                    coh = has_labor ? (gross_R[j] * a_val + net_inc[j]) :
                                      ip.budget_fn(a_val, ej, prices)
                    c_now[i, j] = max(coh - a_min, T(1e-10))
                end
                a_now[i, j] = a_min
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
                c_now[i, j] = c_val
                coh = if has_labor && !ghh
                    we = w * ej
                    gross_R[j] * a_val + net_inc[j] +
                        we * labor_supply(ls, we, u_prime(c_val))
                elseif has_labor
                    gross_R[j] * a_val + net_inc[j]
                else
                    ip.budget_fn(a_val, ej, prices)
                end
                a_now[i, j] = max(coh - c_val, a_min)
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
    _ssj_jacobian_multi(ss, ip, grid, income, input_var, output_vars;
                        T_horizon=300, dx=1e-4, transition_fn=nothing,
                        central=(transition_fn !== nothing),
                        return_timing=_infer_return_timing(ss)) → Dict{Symbol,Matrix{T}}

Compute the `T×T` fake-news sequence-space Jacobians `J_o[t, s] = ∂O_t / ∂I_s`
for ALL `o in output_vars` in a **single** backward EGM pass and shared `dD[s]`
sequence per `input_var` (#1068), using zero-allocation `_young_push!` instead
of per-horizon `SparseMatrixCSC` construction and preallocated `_EGMBackwardWorkspace`.

When `return_timing === :ex_ante` and `input_var === :r` (pure-exchange risk-free
bond models such as Huggett where `r_t` is quoted at `t` and paid at `t+1`), runs
the ex-post pass at horizon `T_horizon + 1` and slices columns `2:(T_horizon + 1)`
so `J_ante[t, s] = J_post[t, s + 1]` matches `_block_evaluate` identically (#1069).
"""
function _ssj_jacobian_multi(ss::HASteadyState{T}, ip::IndividualProblem{T},
                             grid::HAGrid{T}, income::IncomeProcess{T},
                             input_var::Symbol, output_vars::AbstractVector{Symbol};
                             T_horizon::Int=300, dx::Real=T(1e-4),
                             transition_fn=nothing,
                             central::Bool=(transition_fn !== nothing),
                             return_timing::Symbol=_infer_return_timing(ss)) where {T<:AbstractFloat}
    outs = collect(Symbol, output_vars)
    if grid.n_dims == 2
        return _ssj_jacobian_two_asset_multi(ss, ip, grid, income, input_var, outs;
                                             T_horizon=T_horizon, dx=dx)
    end
    grid.n_dims == 1 || throw(ArgumentError(
        "SSJ Jacobian: one-asset SSJ requires a 1-D or 2-D grid, got grid.n_dims = $(grid.n_dims) — pass a 1-D or 2-D HAGrid."))
    ip.n_asset_dims == 1 || throw(ArgumentError(
        "SSJ Jacobian: one-asset SSJ requires n_asset_dims == 1, got $(ip.n_asset_dims) — pass a matching IndividualProblem."))
    haskey(ss.prices, input_var) || throw(ArgumentError(
        "SSJ Jacobian: input variable :$input_var not found in steady-state prices $(sort!(collect(keys(ss.prices)))) — pass a valid steady-state price key."))

    dx_T = T(dx)
    shift_cols = (return_timing === :ex_ante && input_var === :r) ? 1 : 0
    Th = T_horizon + shift_cols

    # ── Steady-state objects ────────────────────────────────────────────────
    prices_ss = copy(ss.prices)
    c_pol_ss = ss.policies[:consumption]
    a_pol_ss = ss.policies[:savings]
    D_ss = vec(ss.distribution)
    sD = sum(D_ss)
    sD > zero(T) && (D_ss = D_ss ./ sD)
    N = length(D_ss)

    Pi_ss = transition_fn === nothing ? income.transition : Matrix{T}(transition_fn(prices_ss))
    Lambda_ss = _build_transition_matrix(a_pol_ss, grid, Pi_ss)
    d_base = Lambda_ss * D_ss

    n_outs = length(outs)
    want_labor = any(_ssj_needs_labor, outs)
    n_pol_ss = want_labor ? labor_policy(ip, grid, income, prices_ss, c_pol_ss) : nothing

    # ── Expectation vectors per output: curlyE[o][u] = (Λ*')^{u-1} y_out_ss ─
    y_ss_list = Vector{Vector{T}}(undef, n_outs)
    curlyE_list = Vector{Vector{Vector{T}}}(undef, n_outs)
    Lambda_ssT = copy(transpose(Lambda_ss))
    for io in 1:n_outs
        y0 = collect(T, _ssj_outcome_vector(outs[io], c_pol_ss, a_pol_ss, n_pol_ss, income))
        y_ss_list[io] = y0
        cE = Vector{Vector{T}}(undef, Th)
        cE[1] = copy(y0)
        for u in 2:Th
            v_next = Vector{T}(undef, N)
            mul!(v_next, Lambda_ssT, cE[u - 1])
            cE[u] = v_next
        end
        curlyE_list[io] = cE
    end

    # ── Single backward iteration per input_var using _young_push! + ws ─────
    dY_list = [zeros(T, Th) for _ in 1:n_outs]
    dD = Vector{Vector{T}}(undef, Th)
    prices_plus = copy(prices_ss)
    prices_plus[input_var] = prices_ss[input_var] + dx_T
    Pi_plus = transition_fn === nothing ? Pi_ss : Matrix{T}(transition_fn(prices_plus))

    n_a = grid.n_points[1]
    n_e = length(income.states)
    ws = _EGMBackwardWorkspace{T}(n_a, n_e)
    d_tmp = Vector{T}(undef, N)

    if central
        prices_minus = copy(prices_ss)
        prices_minus[input_var] = prices_ss[input_var] - dx_T
        Pi_minus = transition_fn === nothing ? Pi_ss : Matrix{T}(transition_fn(prices_minus))
        inv2dx = inv(T(2) * dx_T)
        d_tmp2 = Vector{T}(undef, N)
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
                                          prices_next=pr_next_p, Pi=Pi_p, ws=ws)
            c_m, a_m = _egm_backward_step(ip, grid, income, pr_m, c_cont_m;
                                          prices_next=pr_next_m, Pi=Pi_m, ws=ws)
            n_p = want_labor ? labor_policy(ip, grid, income, pr_p, c_p) : nothing
            n_m = want_labor ? labor_policy(ip, grid, income, pr_m, c_m) : nothing
            for io in 1:n_outs
                y_p = _ssj_outcome_vector(outs[io], c_p, a_p, n_p, income)
                y_m = _ssj_outcome_vector(outs[io], c_m, a_m, n_m, income)
                acc = zero(T)
                @inbounds for k in 1:N
                    acc += (y_p[k] - y_m[k]) * D_ss[k]
                end
                dY_list[io][s] = acc * inv2dx
            end
            _young_push!(d_tmp, D_ss, a_p, grid, Pi_p)
            _young_push!(d_tmp2, D_ss, a_m, grid, Pi_m)
            dd_s = Vector{T}(undef, N)
            @inbounds for k in 1:N
                dd_s[k] = (d_tmp[k] - d_tmp2[k]) * inv2dx
            end
            dD[s] = dd_s
            c_cont_p = c_p
            c_cont_m = c_m
        end
    else
        inv_dx = inv(dx_T)
        c_cont = c_pol_ss
        for s in 1:Th
            prices_step = s == 1 ? prices_plus : prices_ss
            prices_next_step = s == 2 ? prices_plus : prices_ss
            Pi_step = s == 1 ? Pi_plus : Pi_ss
            c_now, a_now = _egm_backward_step(ip, grid, income, prices_step, c_cont;
                                              prices_next=prices_next_step, Pi=Pi_step, ws=ws)
            n_now = want_labor ? labor_policy(ip, grid, income, prices_step, c_now) : nothing
            for io in 1:n_outs
                y_now = _ssj_outcome_vector(outs[io], c_now, a_now, n_now, income)
                y_ss = y_ss_list[io]
                acc = zero(T)
                @inbounds for k in 1:N
                    acc += (y_now[k] - y_ss[k]) * D_ss[k]
                end
                dY_list[io][s] = acc * inv_dx
            end
            _young_push!(d_tmp, D_ss, a_now, grid, Pi_step)
            dd_s = Vector{T}(undef, N)
            @inbounds for k in 1:N
                dd_s[k] = (d_tmp[k] - d_base[k]) * inv_dx
            end
            dD[s] = dd_s
            c_cont = c_now
        end
    end

    # ── Contract curlyE_o against shared dD and cumsum to J_o ───────────────
    result = Dict{Symbol,Matrix{T}}()
    F = Matrix{T}(undef, Th, Th)
    for io in 1:n_outs
        dY = dY_list[io]
        cE = curlyE_list[io]
        @inbounds for s in 1:Th
            F[1, s] = dY[s]
        end
        @inbounds for t in 2:Th
            e = cE[t - 1]
            for s in 1:Th
                F[t, s] = dot(e, dD[s])
            end
        end
        J_full = Matrix{T}(undef, Th, Th)
        @inbounds for s in 1:Th
            J_full[1, s] = F[1, s]
        end
        @inbounds for t in 2:Th
            J_full[t, 1] = F[t, 1]
            for s in 2:Th
                J_full[t, s] = J_full[t - 1, s - 1] + F[t, s]
            end
        end
        result[outs[io]] = shift_cols == 0 ? J_full :
                           Matrix{T}(J_full[1:T_horizon, (1 + shift_cols):(T_horizon + shift_cols)])
    end
    return result
end

"""
    _ssj_jacobian(ss, ip, grid, income, input_var, output_var; T_horizon=300, dx=1e-4)
        → Matrix{T}

Compute the `T×T` sequence-space Jacobian `J[t,s] = ∂O_t/∂I_s` of aggregate output
`output_var` with respect to the price sequence `input_var` using the **fake-news
algorithm** of Auclert, Bardóczy, Rognlie & Straub (2021).
"""
function _ssj_jacobian(ss::HASteadyState{T}, ip::IndividualProblem{T},
                        grid::HAGrid{T}, income::IncomeProcess{T},
                        input_var::Symbol, output_var::Symbol;
                        T_horizon::Int=300, dx::Real=T(1e-4),
                        transition_fn=nothing,
                        central::Bool=(transition_fn !== nothing),
                        return_timing::Symbol=_infer_return_timing(ss)) where {T<:AbstractFloat}
    return _ssj_jacobian_multi(ss, ip, grid, income, input_var, Symbol[output_var];
                               T_horizon=T_horizon, dx=dx,
                               transition_fn=transition_fn, central=central,
                               return_timing=return_timing)[output_var]
end

"""
    _ssj_jacobian_two_asset_multi(...) → Dict{Symbol,Matrix}

Multi-output fake-news Jacobian for a two-asset household: runs ONE backward
nested-EGM sweep per `input_var`, uses zero-allocation 2-asset `_young_push!`,
and contracts `curlyE_o` for every `o in output_vars` against shared `dD[s]`.
"""
function _ssj_jacobian_two_asset_multi(ss::HASteadyState{T}, ip::IndividualProblem{T},
                                       grid::HAGrid{T}, income::IncomeProcess{T},
                                       input_var::Symbol, output_vars::AbstractVector{Symbol};
                                       T_horizon::Int=300, dx::Real=T(1e-4),
                                       shift_cols::Int=0) where {T<:AbstractFloat}
    haskey(ss.prices, input_var) || throw(ArgumentError(
        "SSJ input :$input_var is not a steady-state price"))
    outs = collect(Symbol, output_vars)
    n_outs = length(outs)
    dx_T = T(dx)
    inv_dx = inv(dx_T)
    Th = T_horizon + shift_cols

    prices_ss = copy(ss.prices)
    c_ss = ss.policies[:consumption]
    b_ss = ss.policies[:liquid_savings]
    a_ss = ss.policies[:illiquid_savings]
    V_ss = ss.value_fn
    D_ss = vec(ss.distribution)
    sD = sum(D_ss)
    sD > zero(T) && (D_ss = D_ss ./ sD)
    N = length(D_ss)

    Lambda_ss = _build_transition_matrix(b_ss, a_ss, grid, income)
    d_base = Lambda_ss * D_ss
    Lambda_ssT = copy(transpose(Lambda_ss))

    y_ss_list = Vector{Vector{T}}(undef, n_outs)
    curlyE_list = Vector{Vector{Vector{T}}}(undef, n_outs)
    for io in 1:n_outs
        y0 = collect(T, _ssj_outcome_vector_two_asset(outs[io], c_ss, b_ss, a_ss))
        y_ss_list[io] = y0
        cE = Vector{Vector{T}}(undef, Th)
        cE[1] = copy(y0)
        for u in 2:Th
            v_next = Vector{T}(undef, N)
            mul!(v_next, Lambda_ssT, cE[u - 1])
            cE[u] = v_next
        end
        curlyE_list[io] = cE
    end

    dY_list = [zeros(T, Th) for _ in 1:n_outs]
    dD = Vector{Vector{T}}(undef, Th)
    d_tmp = Vector{T}(undef, N)
    Pi = income.transition
    V_cont = V_ss
    prices_plus = copy(prices_ss)
    prices_plus[input_var] = prices_ss[input_var] + dx_T

    for s in 1:Th
        prices_step = s == 1 ? prices_plus : prices_ss
        c_now, b_now, a_now, _, V_now = _two_asset_hh_solve(
            ip, grid, income, prices_step; hh_solver=:egm,
            max_iter=1, tol=T(1e-8), howard_steps=0, init_value=V_cont)
        for io in 1:n_outs
            y_now = _ssj_outcome_vector_two_asset(outs[io], c_now, b_now, a_now)
            y_ss = y_ss_list[io]
            acc = zero(T)
            @inbounds for k in 1:N
                acc += (y_now[k] - y_ss[k]) * D_ss[k]
            end
            val = acc * inv_dx
            dY_list[io][s] = isfinite(val) ? val : zero(T)
        end
        _young_push!(d_tmp, D_ss, b_now, a_now, grid, Pi)
        dd_s = Vector{T}(undef, N)
        @inbounds for k in 1:N
            v = (d_tmp[k] - d_base[k]) * inv_dx
            dd_s[k] = isfinite(v) ? v : zero(T)
        end
        dD[s] = dd_s
        V_cont = V_now
    end

    result = Dict{Symbol,Matrix{T}}()
    F = Matrix{T}(undef, Th, Th)
    for io in 1:n_outs
        dY = dY_list[io]
        cE = curlyE_list[io]
        @inbounds for s in 1:Th
            F[1, s] = dY[s]
        end
        @inbounds for t in 2:Th
            e = cE[t - 1]
            for s in 1:Th
                F[t, s] = dot(e, dD[s])
            end
        end
        J_full = Matrix{T}(undef, Th, Th)
        @inbounds for s in 1:Th
            J_full[1, s] = F[1, s]
        end
        @inbounds for t in 2:Th
            J_full[t, 1] = F[t, 1]
            for s in 2:Th
                J_full[t, s] = J_full[t - 1, s - 1] + F[t, s]
            end
        end
        result[outs[io]] = shift_cols == 0 ? J_full :
                           Matrix{T}(J_full[1:T_horizon, (1 + shift_cols):(T_horizon + shift_cols)])
    end
    return result
end

function _ssj_jacobian_two_asset(ss::HASteadyState{T}, ip::IndividualProblem{T},
                                  grid::HAGrid{T}, income::IncomeProcess{T},
                                  input_var::Symbol, output_var::Symbol;
                                  T_horizon::Int=300, dx::Real=T(1e-4)) where {T<:AbstractFloat}
    return _ssj_jacobian_two_asset_multi(ss, ip, grid, income, input_var, Symbol[output_var];
                                         T_horizon=T_horizon, dx=dx)[output_var]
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
                     n_shocks::Int, n_reduced::Int;
                     rtol::Real=1e-7, use_prefix::Bool=true) where {T<:AbstractFloat}
    T_len = length(irf_sequence)
    T_len >= 2 || throw(ArgumentError(
        "solve (SSJ): Ho-Kalman realization requires at least 2 IRF periods, got T_horizon = $T_len — set T_horizon >= 2."))

    # Use h[1], h[2], ..., h[T_use-1] (skip h[0] which is the direct impact D).
    # For finite-horizon sequence-space IRFs (T_len >= 20), exclude the
    # terminal 15% boundary zone where the finite-horizon BVP truncation
    # dX_{T+1} = 0 excites backward-growing turnpike reflections μ^{-(T-t)}.
    T_use = (use_prefix && T_len >= 20) ? max(12, floor(Int, 0.85 * T_len)) : T_len

    # Build block-Hankel matrix:
    #   H = [h[1]   h[2]   ... h[p]  ]
    #       [h[2]   h[3]   ... h[p+1]]
    #       [  ⋮                 ⋮    ]
    #       [h[p]   h[p+1] ... h[2p-1]]
    # where p = floor((T_use - 1) / 2)

    p = div(T_use - 1, 2)
    p = max(p, 1)

    # Ensure we have enough IRF periods
    n_hankel = min(2 * p, T_use - 1)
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

    # Guard against identically-zero IRFs and finite-difference fake-news noise
    # floor (dx = 1e-4 => ~1e-8 noise). Default rtol = 1e-7 filters out spurious
    # boundary/FD noise modes while preserving all physical dynamic modes.
    D = Matrix{T}(irf_sequence[1])   # n_vars × n_shocks
    if isempty(F.S) || F.S[1] <= T(1e-30)
        return zeros(T, 1, 1), zeros(T, 1, n_shocks), zeros(T, 1),
               [1, 1], ComplexF64[0.0], zeros(T, n_vars, 1), D
    end
    s_thresh = max(F.S[1] * T(rtol), T(1e-30))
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

    # Direct feed-through D = h[0] already extracted above.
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
                     n_reduced::Int=30,
                     cached_block_jacs::Union{Nothing,AbstractDict}=nothing) where {T<:AbstractFloat}
    if count(a -> a isa HouseholdSystem, values(spec.agents)) > 1
        return _ssj_solve_multipop(spec; ss=ss, T_horizon=T_horizon, n_reduced=n_reduced,
                                   cached_block_jacs=cached_block_jacs)
    end
    hh = _hh(spec)
    if hh.grid.n_dims == 2
        return _ssj_solve_two_asset(spec, ss; T_horizon=T_horizon, n_reduced=n_reduced,
                                    cached_block_jacs=cached_block_jacs)
    elseif hh.model === :huggett
        return _ssj_solve_huggett(spec, ss; T_horizon=T_horizon, n_reduced=n_reduced,
                                  cached_block_jacs=cached_block_jacs)
    else
        return _ssj_solve_production(spec, ss; T_horizon=T_horizon, n_reduced=n_reduced,
                                     cached_block_jacs=cached_block_jacs)
    end
end

function _ssj_solve_two_asset(spec::_CompiledSpec{T}, ss::HASteadyState{T};
                              T_horizon::Int, n_reduced::Int,
                              cached_block_jacs::Union{Nothing,AbstractDict}=nothing) where {T<:AbstractFloat}
    # Genuine two-unknown (K, r_b) general-equilibrium SSJ solve (#1069):
    # closes BOTH illiquid capital (asset_mkt: A - K = 0) and liquid bond
    # (bond_mkt: B - B_supply = 0) markets with Cobb-Douglas firm FOCs
    # (r_a, w, Y with K[t-1] lag), government budget (tau = r_b * B_supply),
    # and an aggregate AR(1) TFP shock Z.
    hh = _hh(spec)
    hh_name = only(keys(spec.agents))
    Th = T_horizon
    hp = hh.het_params

    in_ra = haskey(ss.prices, :r_a) ? :r_a : :r
    has_rb = haskey(ss.prices, :r_b)
    has_w = haskey(ss.prices, :w)
    has_tau = haskey(ss.prices, :tau)
    B_supply = T(get(ss.aggregates, :B_supply, get(hp, :B_supply, zero(T))))
    hh_outs = Symbol[:A, :B, :C]

    # Compute or reuse cached two-asset household fake-news Jacobians
    hh_jacs = nothing
    if cached_block_jacs !== nothing
        entry = get(cached_block_jacs, hh_name, nothing)
        req_ok = entry isa AbstractDict &&
                 haskey(entry, (:A, in_ra)) && size(entry[(:A, in_ra)]) == (Th, Th) &&
                 (!has_rb || (haskey(entry, (:B, :r_b)) && size(entry[(:B, :r_b)]) == (Th, Th)))
        req_ok && (hh_jacs = entry)
    end
    if hh_jacs === nothing
        hh_jacs = Dict{Tuple{Symbol,Symbol},Matrix{T}}()
        j_ra = _ssj_jacobian_two_asset_multi(ss, hh.individual, hh.grid, hh.income,
                                             in_ra, hh_outs; T_horizon=Th, shift_cols=0)
        for o in hh_outs
            hh_jacs[(o, in_ra)] = j_ra[o]
        end
        if has_w
            j_w = _ssj_jacobian_two_asset_multi(ss, hh.individual, hh.grid, hh.income,
                                                :w, hh_outs; T_horizon=Th, shift_cols=0)
            for o in hh_outs
                hh_jacs[(o, :w)] = j_w[o]
            end
        end
        if has_rb
            # Ex-ante liquid bond rate r_b[t] quoted at t and paid at t+1
            j_rb = _ssj_jacobian_two_asset_multi(ss, hh.individual, hh.grid, hh.income,
                                                 :r_b, hh_outs; T_horizon=Th, shift_cols=1)
            for o in hh_outs
                hh_jacs[(o, :r_b)] = j_rb[o]
            end
            if has_tau && !iszero(B_supply)
                j_tau = _ssj_jacobian_two_asset_multi(ss, hh.individual, hh.grid, hh.income,
                                                      :tau, hh_outs; T_horizon=Th, shift_cols=1)
                for o in hh_outs
                    hh_jacs[(o, :tau)] = j_tau[o]
                end
            end
        end
        if cached_block_jacs !== nothing
            cached_block_jacs[hh_name] = hh_jacs
        end
    end

    # Sanitize non-finite entries in household Jacobians
    n_bad = 0
    for (_, M) in hh_jacs
        @inbounds for idx in eachindex(M)
            if !isfinite(M[idx])
                M[idx] = zero(T)
                n_bad += 1
            end
        end
    end
    n_bad > 0 && @warn "two-asset SSJ: zeroed $n_bad non-finite household Jacobian entries"

    J_r_A = hh_jacs[(:A, in_ra)]
    _ssj_require_jrA_column(J_r_A)

    alpha = T(get(spec.param_values, :alpha, get(hp, :alpha, T(0.36))))
    delta = T(get(spec.param_values, :delta, get(hp, :delta, T(0.025))))
    Z_ss  = T(get(ss.aggregates, :Z, get(hp, :Z, one(T))))
    L_ss  = T(get(ss.aggregates, :L, get(hp, :L, one(T))))
    K_ss  = T(get(ss.aggregates, :K, get(ss.aggregates, :A, one(T))))
    r_a_ss = ss.prices[in_ra]
    w_ss = has_w ? ss.prices[:w] : (one(T) - alpha) * Z_ss * (K_ss / L_ss)^alpha
    Y_ss = T(get(ss.aggregates, :Y, Z_ss * K_ss^alpha * L_ss^(one(T) - alpha)))
    rho_z = T(get(spec.param_values, :rho_z, get(hp, :rho_z, T(0.95))))
    sigma_z = T(get(spec.param_values, :sigma_z, get(hp, :sigma_z, one(T))))

    # Firm FOC Toeplitz Jacobians with K[t-1] lag (matches _ssj_production_blocks)
    dr_dK = (alpha - one(T)) * (r_a_ss + delta) / max(K_ss, T(1e-8))
    dw_dK = alpha * w_ss / max(K_ss, T(1e-8))
    dY_dK = alpha * Y_ss / max(K_ss, T(1e-8))
    dr_dZ = (r_a_ss + delta) / max(Z_ss, T(1e-8))
    dw_dZ = w_ss / max(Z_ss, T(1e-8))
    dY_dZ = Y_ss / max(Z_ss, T(1e-8))

    S_lag = zeros(T, Th, Th)
    @inbounds for t in 2:Th
        S_lag[t, t - 1] = one(T)
    end
    Id = Matrix{T}(I, Th, Th)
    J_ra_K = dr_dK .* S_lag
    J_w_K  = dw_dK .* S_lag
    J_Y_K  = dY_dK .* S_lag
    J_ra_Z = dr_dZ .* Id
    J_w_Z  = dw_dZ .* Id
    J_Y_Z  = dY_dZ .* Id

    J_A_w = has_w ? hh_jacs[(:A, :w)] : zeros(T, Th, Th)
    J_B_ra = hh_jacs[(:B, in_ra)]
    J_B_w = has_w ? hh_jacs[(:B, :w)] : zeros(T, Th, Th)
    J_C_ra = hh_jacs[(:C, in_ra)]
    J_C_w = has_w ? hh_jacs[(:C, :w)] : zeros(T, Th, Th)

    dA_dK = J_r_A * J_ra_K .+ J_A_w * J_w_K .- Id
    dA_dZ = J_r_A * J_ra_Z .+ J_A_w * J_w_Z
    dB_dK = J_B_ra * J_ra_K .+ J_B_w * J_w_K
    dB_dZ = J_B_ra * J_ra_Z .+ J_B_w * J_w_Z

    dZ = T[sigma_z * rho_z^(t - 1) for t in 1:Th]
    jacobians = Dict{Symbol,Matrix{T}}(:J_r_A => J_r_A)

    # Attempt genuine two-unknown (K, r_b) GE solve closing BOTH asset_mkt & bond_mkt
    ge_solved = false
    local irf_mat::Matrix{T}, obs_names::Vector{String}, ev::T
    if has_rb
        J_A_rb = copy(hh_jacs[(:A, :r_b)])
        J_B_rb = copy(hh_jacs[(:B, :r_b)])
        J_C_rb = copy(hh_jacs[(:C, :r_b)])
        if has_tau && !iszero(B_supply) && haskey(hh_jacs, (:A, :tau))
            J_A_rb .+= B_supply .* hh_jacs[(:A, :tau)]
            J_B_rb .+= B_supply .* hh_jacs[(:B, :tau)]
            J_C_rb .+= B_supply .* hh_jacs[(:C, :tau)]
        end
        H_U = [dA_dK J_A_rb; dB_dK J_B_rb]
        H_Z = [dA_dZ; dB_dZ]
        fact2 = lu(H_U; check=false)
        if issuccess(fact2)
            du = -(fact2 \ (H_Z * dZ))
            if all(isfinite, du)
                dK = du[1:Th]
                dr_b = du[(Th + 1):(2 * Th)]
                dr_a = J_ra_K * dK .+ J_ra_Z * dZ
                dw   = J_w_K * dK .+ J_w_Z * dZ
                dY   = J_Y_K * dK .+ J_Y_Z * dZ
                dB   = J_B_ra * dr_a .+ J_B_w * dw .+ J_B_rb * dr_b
                dC   = J_C_ra * dr_a .+ J_C_w * dw .+ J_C_rb * dr_b
                obs_names = String["K", "B", "r_a", "r_b", "w", "Y", "C"]
                irf_mat = Matrix{T}(undef, 7, Th)
                irf_mat[1, :] .= dK
                irf_mat[2, :] .= dB
                irf_mat[3, :] .= dr_a
                irf_mat[4, :] .= dr_b
                irf_mat[5, :] .= dw
                irf_mat[6, :] .= dY
                irf_mat[7, :] .= dC
                jacobians[:H_U] = H_U
                jacobians[:H_Z] = H_Z
                ev = _ssj_explained_variance(H_U, n_reduced)
                ge_solved = true
            end
        end
    end

    # Graceful 1-unknown (K) GE fallback if liquid bond market is unspecified or
    # singular on an unconverged coarse grid.
    if !ge_solved
        fact1 = lu(dA_dK; check=false)
        if issuccess(fact1)
            dK = -(fact1 \ (dA_dZ * dZ))
            if all(isfinite, dK)
                dr_a = J_ra_K * dK .+ J_ra_Z * dZ
                dw   = J_w_K * dK .+ J_w_Z * dZ
                dY   = J_Y_K * dK .+ J_Y_Z * dZ
                dC   = J_C_ra * dr_a .+ J_C_w * dw
                obs_names = String["K", "r_a", "w", "Y", "C"]
                irf_mat = Matrix{T}(undef, 5, Th)
                irf_mat[1, :] .= dK
                irf_mat[2, :] .= dr_a
                irf_mat[3, :] .= dw
                irf_mat[4, :] .= dY
                irf_mat[5, :] .= dC
                jacobians[:H_U] = dA_dK
                jacobians[:H_Z] = dA_dZ
                ev = _ssj_explained_variance(dA_dK, n_reduced)
                ge_solved = true
            end
        end
    end

    ge_solved || throw(ArgumentError(
        "two-asset SSJ: clearing Jacobian H_U is singular — check that J_r_A and liquid bond demand respond to prices and that the steady state cleared."))

    return _ssj_realize(spec, ss, irf_mat, obs_names, jacobians, Th, n_reduced;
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
                            observables::Union{Nothing,AbstractVector{Symbol}}=nothing,
                            cached_block_jacs::Union{Nothing,AbstractDict}=nothing) where {T<:AbstractFloat}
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
                       T_horizon=T_horizon, target_tol=Inf,
                       cached_block_jacs=cached_block_jacs)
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
                               T_horizon::Int, n_reduced::Int,
                               cached_block_jacs::Union{Nothing,AbstractDict}=nothing) where {T<:AbstractFloat}
    household, firm, mkt, has_labor = _ssj_production_blocks(spec, ss)
    # Household prices are the SS prices; firm residuals are evaluated at the
    # same K_ss. Estimation at off-equilibrium θ can leave a wedge — do not
    # warn on every likelihood call (hand-built DAGs keep the default ss_tol).
    dag = combine_blocks(firm, household, mkt; name=:production, ss_tol=T(Inf))
    unknowns = has_labor ? Symbol[:K, :L] : Symbol[:K]
    targets = has_labor ? Symbol[:asset_mkt, :labor_mkt] : Symbol[:asset_mkt]
    gej = ssj_jacobian(dag; unknowns=unknowns, targets=targets, shocks=[:Z],
                       T_horizon=T_horizon, target_tol=Inf,
                       cached_block_jacs=cached_block_jacs)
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

function _ssj_realize_recon_relerr(G1::AbstractMatrix{T}, impact::AbstractMatrix{T},
                                   C_mat::AbstractMatrix{T}, D::AbstractMatrix{T},
                                   irf_mat::AbstractMatrix{T}) where {T<:AbstractFloat}
    n_obs, Th = size(irf_mat)
    ref_norm = norm(irf_mat)
    ref_norm <= zero(T) && return zero(T)
    err_sq = zero(T)
    x = zeros(T, size(G1, 1))
    @inbounds for t in 1:Th
        if t == 1
            for i in 1:n_obs
                diff = D[i, 1] - irf_mat[i, 1]
                err_sq += diff * diff
            end
            x .= @view impact[:, 1]
        else
            y_t = C_mat * x
            for i in 1:n_obs
                diff = y_t[i] - irf_mat[i, t]
                err_sq += diff * diff
            end
            x = G1 * x
        end
    end
    return sqrt(err_sq) / ref_norm
end

function _ssj_realize_recon_relerr_seq(G1::AbstractMatrix{T}, impact::AbstractMatrix{T},
                                       C_mat::AbstractMatrix{T}, D::AbstractMatrix{T},
                                       irf_seq::Vector{Matrix{T}},
                                       T_eval::Int=length(irf_seq)) where {T<:AbstractFloat}
    Th = min(T_eval, length(irf_seq))
    Th <= 0 && return zero(T)
    n_obs, n_shk = size(D)
    ref_sq = zero(T)
    err_sq = zero(T)
    X = zeros(T, size(G1, 1), n_shk)
    @inbounds for t in 1:Th
        M_ref = irf_seq[t]
        if t == 1
            for j in 1:n_shk, i in 1:n_obs
                r = M_ref[i, j]
                ref_sq += r * r
                d = D[i, j] - r
                err_sq += d * d
            end
            copyto!(X, impact)
        else
            Y_t = C_mat * X
            for j in 1:n_shk, i in 1:n_obs
                r = M_ref[i, j]
                ref_sq += r * r
                d = Y_t[i, j] - r
                err_sq += d * d
            end
            X = G1 * X
        end
    end
    ref_sq <= zero(T) && return zero(T)
    return sqrt(err_sq / ref_sq)
end

function _ssj_schur_stable_projection(G1::AbstractMatrix{T},
                                      impact::AbstractMatrix{T},
                                      C_mat::AbstractMatrix{T},
                                      stab_tol::T) where {T<:AbstractFloat}
    n = size(G1, 1)
    n <= 1 && return nothing
    S = try
        schur(Matrix{T}(G1))
    catch
        return nothing
    end
    sel = abs.(S.values) .<= stab_tol
    ns = count(sel)
    (ns == 0 || ns == n) && return nothing
    So = try
        ordschur(S, sel)
    catch
        return nothing
    end
    Q1 = So.Z[:, 1:ns]
    Q2 = So.Z[:, (ns + 1):n]
    A11 = Matrix{T}(So.T[1:ns, 1:ns])
    A12 = Matrix{T}(So.T[1:ns, (ns + 1):n])
    A22 = Matrix{T}(So.T[(ns + 1):n, (ns + 1):n])
    B1 = Matrix{T}(Q1' * impact)
    B2 = Matrix{T}(Q2' * impact)
    # Exact real Riesz spectral decoupling via Sylvester equation:
    #   A11 * X - X * A22 + A12 = 0  =>  block-diagonalizes [A11 A12; 0 A22]
    #   so C * A^(h-1) * B = (C*Q1) * A11^(h-1) * (B1 + X*B2) + anti-causal term
    # preserving all causal eigenvalues and residues to machine precision (#1129).
    imp_s = try
        X = LinearAlgebra.sylvester(A11, -A22, A12)
        all(isfinite, X) ? Matrix{T}(B1 + X * B2) : B1
    catch
        B1
    end
    Cm_s = Matrix{T}(C_mat * Q1)
    eig_s = Complex{T}.(So.values[1:ns])
    C_sol_s = zeros(T, ns)
    return (G1=A11, impact=imp_s, C_sol=C_sol_s, eu=[1, 1], eig=eig_s, C_mat=Cm_s)
end

function _ssj_realize_stable_mats(irf_seq::Vector{Matrix{T}},
                                  n_obs::Int, nZ::Int, k::Int;
                                  T_horizon::Int=length(irf_seq)) where {T<:AbstractFloat}
    G1, impact, C_sol, eu, eig, C_mat, D = _ho_kalman(irf_seq, n_obs, nZ, k)
    stab_tol = one(T) + T(1e-6)
    max_eig = isempty(eig) ? zero(T) : maximum(abs, eig)

    # No silent eigenvalue rescaling (#234, #1069, #1129): finite-horizon SSJ
    # truncation (dX_{T+1} = 0 at T_horizon) can excite an O(β^T) anti-causal
    # turnpike mode (|λ| > 1). Strip anti-causal modes via exact Riesz-Schur
    # Sylvester decoupling and unscaled lower Hankel ranks, accepting a stable
    # candidate ONLY if it accurately reproduces the interior sequence response.
    # Genuinely explosive IRFs fail the reconstruction gate and return unscaled
    # with @warn and eu = [0, 0].
    if max_eig > stab_tol
        T_eval = T_horizon >= 20 ? max(12, floor(Int, 0.80 * T_horizon)) : max(4, floor(Int, 0.75 * T_horizon))
        recon_tol = T_horizon < 40 ? T(0.10) : (T_horizon < 80 ? T(0.05) : T(0.02))
        best_err = T(Inf)
        best_cand = nothing

        proj0 = _ssj_schur_stable_projection(G1, impact, C_mat, stab_tol)
        if proj0 !== nothing
            rel0 = _ssj_realize_recon_relerr_seq(proj0.G1, proj0.impact, proj0.C_mat, D, irf_seq, T_eval)
            if rel0 < best_err
                best_err = rel0
                best_cand = (proj0.G1, proj0.impact, proj0.C_sol, proj0.eu, proj0.eig, proj0.C_mat, D)
            end
        end

        for k_try in (min(size(G1, 1), k) - 1):-1:1
            G1_t, imp_t, Cs_t, eu_t, eig_t, Cm_t, D_t = _ho_kalman(irf_seq, n_obs, nZ, k_try)
            if isempty(eig_t) || maximum(abs, eig_t) <= stab_tol
                rel_err = _ssj_realize_recon_relerr_seq(G1_t, imp_t, Cm_t, D_t, irf_seq, T_eval)
                if rel_err < best_err
                    best_err = rel_err
                    best_cand = (G1_t, imp_t, Cs_t, eu_t, eig_t, Cm_t, D_t)
                end
            else
                proj_t = _ssj_schur_stable_projection(G1_t, imp_t, Cm_t, stab_tol)
                if proj_t !== nothing
                    rel_t = _ssj_realize_recon_relerr_seq(proj_t.G1, proj_t.impact, proj_t.C_mat, D_t, irf_seq, T_eval)
                    if rel_t < best_err
                        best_err = rel_t
                        best_cand = (proj_t.G1, proj_t.impact, proj_t.C_sol, proj_t.eu, proj_t.eig, proj_t.C_mat, D_t)
                    end
                end
            end
        end

        if best_cand !== nothing && best_err < recon_tol
            G1, impact, C_sol, eu, eig, C_mat, D = best_cand
        else
            @warn "SSJ realization: Ho-Kalman spectral radius $(round(max_eig; digits=6)) > 1; " *
                  "returning the unscaled realization with eu = [0, 0] (#234, #1069)."
            eu = [0, 0]
        end
    end
    return G1, impact, C_sol, eu, eig, C_mat, D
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
    G1, impact, C_sol, eu, eig, C_mat, D = _ssj_realize_stable_mats(
        irf_seq, n_obs, 1, k; T_horizon=T_horizon)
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
    if hh.model === :huggett
        aggregates[:K_demand] = zero(T)
    end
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
                             cached_block_jacs::Union{Nothing,AbstractDict}=nothing,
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
                           T_horizon=T_horizon, target_tol=Inf,
                           cached_block_jacs=cached_block_jacs)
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
                           T_horizon=T_horizon, target_tol=Inf,
                           cached_block_jacs=cached_block_jacs)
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
