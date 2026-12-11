# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# MacroEconometricModels.jl — Policy Function Iteration (Time Iteration)
#
# References:
#   Coleman (1990), Solving the Stochastic Growth Model
#   Judd (1998), Numerical Methods in Economics, Ch. 11
#   Heer & Maussner (2009), Dynamic General Equilibrium Modeling

"""
    _pfi_euler_step_status(y_guess, y_lag, y_lead, spec; ε, newton_tol, newton_max, ctx) -> (y, converged)

Solve `F(y_t, y_lag, y_lead, ε, θ) = 0` for `y_t` at one point via damped Newton
using `TapeKernel` + exact ForwardDiff Jacobian + `lu!` (with column-pivoted QR
fallback) and backtracking line search (#1059).
"""
function _pfi_euler_step_status(y_guess::AbstractVector{T}, y_lag::AbstractVector{T},
                                y_lead::AbstractVector{T}, spec::_CompiledSpec{T};
                                ε::AbstractVector{T}=zeros(T, spec.n_exog),
                                newton_tol::Real=1e-10, newton_max::Int=50,
                                ctx::Union{Nothing,_DSGEKernelCtx{T}}=nothing) where {T<:AbstractFloat}
    n_eq = spec.n_endog
    ctx_use = ctx === nothing ? _build_dsge_kernel_ctx(spec) : ctx
    ε_use = Vector{T}(ε)

    y = Vector{T}(y_guess)
    R = Vector{T}(undef, n_eq)
    R_trial = Vector{T}(undef, n_eq)
    y_trial = Vector{T}(undef, n_eq)
    J = Matrix{T}(undef, n_eq, n_eq)
    regs = Vector{T}(undef, ctx_use.n_regs)

    ok_r = _eval_residual_ctx!(R, ctx_use, spec, y, y_lag, y_lead, ε_use, regs)
    (!ok_r || !all(isfinite, R)) && return (y, false)
    max_r = maximum(abs, R)
    max_r < newton_tol && return (y, true)
    curr_norm = norm(R)

    for _ in 1:newton_max
        _eval_jac_cur_lead_ctx!(J, nothing, ctx_use, spec, y, y_lag, y_lead, ε_use; want_lead=false)
        all(isfinite, J) || return (y, false)

        delta = if n_eq == 1
            abs(J[1, 1]) > eps(T) || return (y, false)
            T[-R[1] / J[1, 1]]
        else
            F_lu = lu(J; check=false)
            if issuccess(F_lu)
                -(F_lu \ R)
            else
                -(qr(J, ColumnNorm()) \ R)
            end
        end
        all(isfinite, delta) || return (y, false)

        # Backtracking line search
        alpha = one(T)
        accepted = false
        for _ls in 1:10
            @inbounds for i in 1:n_eq
                y_trial[i] = y[i] + alpha * delta[i]
            end
            ok_t = _eval_residual_ctx!(R_trial, ctx_use, spec, y_trial, y_lag, y_lead, ε_use, regs)
            if ok_t && all(isfinite, R_trial)
                t_norm = norm(R_trial)
                if isfinite(t_norm) && t_norm < curr_norm
                    copyto!(y, y_trial)
                    copyto!(R, R_trial)
                    curr_norm = t_norm
                    accepted = true
                    break
                end
            end
            alpha *= T(0.5)
        end
        accepted || return (y, false)

        if maximum(abs, R) < newton_tol
            return (y, true)
        end
    end

    return (y, maximum(abs, R) < newton_tol)
end

"""
    _pfi_euler_step(y_guess, y_lag, E_y_lead, spec; ε) -> Vector{T}

Solve the Euler equation at one grid point via safeguarded AD Newton iteration.

Given lagged state `y_lag` (levels) and next-period variables `E_y_lead` (levels),
find `y_t` (levels) such that `F(y_t, y_lag, E_y_lead, ε, θ) = 0`.
"""
function _pfi_euler_step(y_guess::Vector{T}, y_lag::Vector{T},
                          E_y_lead::Vector{T}, spec::_CompiledSpec{T};
                          ε::AbstractVector{T}=zeros(T, spec.n_exog),
                          newton_tol::Real=1e-10, newton_max::Int=50,
                          ctx::Union{Nothing,_DSGEKernelCtx{T}}=nothing) where {T}
    y, _ = _pfi_euler_step_status(y_guess, y_lag, E_y_lead, spec;
                                  ε=ε, newton_tol=newton_tol, newton_max=newton_max,
                                  ctx=ctx)
    return y
end

"""
    _pfi_nonlinear_leads(y_t, coeffs, state_idx, spec, quad_nodes, quad_weights,
                         state_bounds, multi_indices, ss, impact, ctx) -> Matrix{T}

For `next_state=:nonlinear`, solve the period-(t+1) equilibrium residual
`F(y_{t+1}^{(q)}, y_lag=y_t, y_{t+2}^{(q)}, ε_q, θ) = 0` at each active quadrature
node `q`, warm-started at `y_lead0 + impact * ε_q` (falling back to the linear
impact perturbation if the nonlinear shock solve fails to converge; #1061).
"""
function _pfi_nonlinear_leads(y_t::AbstractVector{T},
                              coeffs::Matrix{T},
                              state_idx::Vector{Int},
                              spec::_CompiledSpec{T},
                              quad_nodes::Matrix{T},
                              quad_weights::Vector{T},
                              state_bounds::Matrix{T},
                              multi_indices::Matrix{Int},
                              ss::Vector{T},
                              impact::Matrix{T},
                              ctx::_DSGEKernelCtx{T},
                              max_deg::Int) where {T<:AbstractFloat}
    n_eq = spec.n_endog
    n_eps = spec.n_exog
    nx = length(state_idx)
    n_basis = size(multi_indices, 1)
    n_quad = length(quad_weights)

    b_buf = Vector{T}(undef, n_basis)
    t_buf = Matrix{T}(undef, max_deg + 1, nx)
    z_buf = Vector{T}(undef, nx)
    x_t = Vector{T}(undef, nx)
    @inbounds for d in 1:nx
        x_t[d] = clamp(y_t[state_idx[d]], state_bounds[d, 1], state_bounds[d, 2])
    end

    y_lead0 = Vector{T}(undef, n_eq)
    _proj_eval!(y_lead0, b_buf, t_buf, z_buf, coeffs, multi_indices,
                state_bounds, ss, x_t, max_deg)

    Y_leads = Matrix{T}(undef, n_eq, n_quad)
    y_guess = Vector{T}(undef, n_eq)
    x_next2 = Vector{T}(undef, nx)
    y_lead2 = Vector{T}(undef, n_eq)

    for q in 1:n_quad
        iszero(quad_weights[q]) && continue
        @inbounds for v in 1:n_eq
            val = y_lead0[v]
            for k in 1:n_eps
                val += impact[v, k] * quad_nodes[q, k]
            end
            y_guess[v] = val
        end
        @inbounds for d in 1:nx
            x_next2[d] = clamp(y_guess[state_idx[d]], state_bounds[d, 1], state_bounds[d, 2])
        end
        _proj_eval!(y_lead2, b_buf, t_buf, z_buf, coeffs, multi_indices,
                    state_bounds, ss, x_next2, max_deg)
        ε_q = n_eps == 0 ? T[] : Vector{T}(@view quad_nodes[q, :])
        y_sh, ok = _pfi_euler_step_status(y_guess, y_t, y_lead2, spec;
                                          ε=ε_q, newton_tol=1e-9, newton_max=25, ctx=ctx)
        if ok && all(isfinite, y_sh)
            Y_leads[:, q] .= y_sh
        else
            Y_leads[:, q] .= y_guess
        end
    end
    return Y_leads
end

"""
    _pfi_integrated_residual!(R_out, y_t, y_lag, coeffs, ...) -> Bool

Evaluate the quadrature-integrated equilibrium residual
`Σ_q w_q F(y_t, y_lag, y_{t+1}^{(q)}, 0, θ)` at a single state node (#1061):
- Evaluates `g` at UNCORRUPTED `x_t = clamp(y_t[state_idx], lo, hi)` ONCE.
- Adds period-(t+1) shock response `y_{t+1}^{(q)} = g(x_t) + impact * ε_q` (`:linear`),
  `g(x_t)` (`:policy`), or pre-solved nonlinear `Y_leads_nl[:, q]` (`:nonlinear`).
- Skips repeating non-lead/static equations across quadrature nodes.
"""
function _pfi_integrated_residual!(R_out::Vector{T},
                                   y_t::AbstractVector{T},
                                   y_lag::AbstractVector{T},
                                   coeffs::Matrix{T},
                                   state_idx::Vector{Int},
                                   spec::_CompiledSpec{T},
                                   quad_nodes::Matrix{T},
                                   quad_weights::Vector{T},
                                   state_bounds::Matrix{T},
                                   multi_indices::Matrix{Int},
                                   ss::Vector{T},
                                   impact::Matrix{T},
                                   ctx::_DSGEKernelCtx{T},
                                   next_state::Symbol,
                                   max_deg::Int,
                                   b_buf::Vector{T},
                                   t_buf::Matrix{T},
                                   z_buf::Vector{T},
                                   F_buf::Vector{T},
                                   regs::Vector{T},
                                   y_lead0::Vector{T},
                                   y_lead_q::Vector{T},
                                   ε_zero::Vector{T};
                                   Y_leads_nl::Union{Nothing,Matrix{T}}=nothing) where {T<:AbstractFloat}
    n_eq = spec.n_endog
    n_eps = spec.n_exog
    nx = length(state_idx)

    if !ctx.any_lead
        ok = _eval_residual_ctx!(R_out, ctx, spec, y_t, y_lag, y_t, ε_zero, regs)
        return ok && all(isfinite, R_out)
    end

    if next_state === :policy
        @inbounds for d in 1:nx
            lo = state_bounds[d, 1]
            hi = state_bounds[d, 2]
            xc = clamp(y_t[state_idx[d]], lo, hi)
            span = hi - lo
            z_buf[d] = span > zero(T) ? clamp(T(2) * (xc - lo) / span - one(T), T(-1), T(1)) : zero(T)
        end
        _chebyshev_basis_point!(b_buf, t_buf, z_buf, multi_indices, max_deg)
        mul!(y_lead0, coeffs, b_buf)
        @inbounds for v in 1:n_eq
            y_lead0[v] += ss[v]
        end
        ok = _eval_residual_ctx!(R_out, ctx, spec, y_t, y_lag, y_lead0, ε_zero, regs)
        return ok && all(isfinite, R_out)
    end

    if next_state === :linear
        @inbounds for d in 1:nx
            lo = state_bounds[d, 1]
            hi = state_bounds[d, 2]
            xc = clamp(y_t[state_idx[d]], lo, hi)
            span = hi - lo
            z_buf[d] = span > zero(T) ? clamp(T(2) * (xc - lo) / span - one(T), T(-1), T(1)) : zero(T)
        end
        _chebyshev_basis_point!(b_buf, t_buf, z_buf, multi_indices, max_deg)
        mul!(y_lead0, coeffs, b_buf)
        @inbounds for v in 1:n_eq
            y_lead0[v] += ss[v]
        end
    end

    fill!(R_out, zero(T))
    has_lead = ctx.has_lead
    use_kernel = ctx.use_kernel
    static_done = false
    all_ok = true
    θ = spec.param_values

    for q in 1:length(quad_weights)
        wq = quad_weights[q]
        iszero(wq) && continue
        if next_state === :nonlinear && Y_leads_nl !== nothing
            @inbounds for v in 1:n_eq
                y_lead_q[v] = Y_leads_nl[v, q]
            end
        else
            @inbounds for v in 1:n_eq
                val = y_lead0[v]
                for k in 1:n_eps
                    val += impact[v, k] * quad_nodes[q, k]
                end
                y_lead_q[v] = val
            end
        end

        if use_kernel
            ok_q = _eval_residual_ctx!(F_buf, ctx, spec, y_t, y_lag, y_lead_q, ε_zero, regs)
            ok_q || (all_ok = false)
            @inbounds for i in 1:n_eq
                if has_lead[i]
                    R_out[i] += wq * F_buf[i]
                elseif !static_done
                    R_out[i] = F_buf[i]
                end
            end
            static_done = true
        else
            @inbounds for i in 1:n_eq
                if !has_lead[i]
                    static_done && continue
                    try
                        R_out[i] = spec.residual_fns[i](y_t, y_lag, y_lead_q, ε_zero, θ)
                    catch e
                        (e isa DomainError || e isa InexactError) || rethrow(e)
                        R_out[i] = T(1e10)
                        all_ok = false
                    end
                else
                    try
                        R_out[i] += wq * spec.residual_fns[i](y_t, y_lag, y_lead_q, ε_zero, θ)
                    catch e
                        (e isa DomainError || e isa InexactError) || rethrow(e)
                        R_out[i] += wq * T(1e10)
                        all_ok = false
                    end
                end
            end
            static_done = true
        end
    end

    return all_ok && all(isfinite, R_out)
end

"""
    _pfi_euler_step_quad(y_guess, y_lag, coeffs, ...) -> (y_sol, F_J_fact)

Solve the quadrature-integrated Coleman time-iteration Euler system at one grid point:
`Σ_q w_q F(y_t, y_lag, y_{t+1}^{(q)}(y_t), 0, θ) = 0`
via exact `TapeKernel` AD Newton + `lu!` + backtracking line search (#1059, #1061).
Also returns the factored Euler Jacobian `F_J_fact` for reuse in genuine linearized
Howard steps (#1060).
"""
function _pfi_euler_step_quad(y_guess::AbstractVector{T},
                              y_lag::AbstractVector{T},
                              coeffs::Matrix{T},
                              state_idx::Vector{Int},
                              spec::_CompiledSpec{T},
                              quad_nodes::Matrix{T},
                              quad_weights::Vector{T},
                              state_bounds::Matrix{T},
                              multi_indices::Matrix{Int},
                              ss::Vector{T},
                              impact::Matrix{T},
                              ctx::_DSGEKernelCtx{T},
                              next_state::Symbol,
                              max_deg::Int;
                              need_factor::Bool=false,
                              newton_tol::Real=1e-10,
                              newton_max::Int=50) where {T<:AbstractFloat}
    n_eq = spec.n_endog
    n_eps = spec.n_exog
    nx = length(state_idx)
    n_basis = size(multi_indices, 1)

    y = Vector{T}(y_guess)
    y_best = copy(y)
    R = Vector{T}(undef, n_eq)
    R_trial = Vector{T}(undef, n_eq)
    y_trial = Vector{T}(undef, n_eq)
    F_buf = Vector{T}(undef, n_eq)
    regs = Vector{T}(undef, ctx.n_regs)
    b_buf = Vector{T}(undef, n_basis)
    db_dx = Matrix{T}(undef, n_basis, nx)
    t_buf = Matrix{T}(undef, max_deg + 1, nx)
    dt_buf = Matrix{T}(undef, max_deg + 1, nx)
    z_buf = Vector{T}(undef, nx)
    scale_fac = Vector{T}(undef, nx)
    y_lead0 = Vector{T}(undef, n_eq)
    y_lead_q = Vector{T}(undef, n_eq)
    ε_zero = zeros(T, n_eps)

    Y_leads_nl = (next_state === :nonlinear && ctx.any_lead) ?
        _pfi_nonlinear_leads(y, coeffs, state_idx, spec, quad_nodes, quad_weights,
                             state_bounds, multi_indices, ss, impact, ctx, max_deg) : nothing

    J_eff = Matrix{T}(undef, n_eq, n_eq)
    Jc_q = Matrix{T}(undef, n_eq, n_eq)
    Jl_q = Matrix{T}(undef, n_eq, n_eq)
    Jl_acc = Matrix{T}(undef, n_eq, n_eq)

    function _compute_jac_and_factor(y_pt::Vector{T})
        fill!(J_eff, zero(T))
        if !ctx.any_lead
            _eval_jac_cur_lead_ctx!(J_eff, nothing, ctx, spec, y_pt, y_lag, y_pt, ε_zero;
                                    want_lead=false)
        elseif next_state === :nonlinear && Y_leads_nl !== nothing
            for q in 1:length(quad_weights)
                wq = quad_weights[q]
                iszero(wq) && continue
                @inbounds for v in 1:n_eq
                    y_lead_q[v] = Y_leads_nl[v, q]
                end
                _eval_jac_cur_lead_ctx!(Jc_q, nothing, ctx, spec, y_pt, y_lag, y_lead_q, ε_zero;
                                        want_lead=false)
                @inbounds for col in 1:n_eq, row in 1:n_eq
                    J_eff[row, col] += wq * Jc_q[row, col]
                end
            end
        else
            @inbounds for d in 1:nx
                lo = state_bounds[d, 1]
                hi = state_bounds[d, 2]
                x_raw = y_pt[state_idx[d]]
                xc = clamp(x_raw, lo, hi)
                span = hi - lo
                if span > zero(T)
                    z_buf[d] = clamp(T(2) * (xc - lo) / span - one(T), T(-1), T(1))
                    scale_fac[d] = (lo < x_raw < hi) ? (T(2) / span) : zero(T)
                else
                    z_buf[d] = zero(T)
                    scale_fac[d] = zero(T)
                end
            end
            _chebyshev_basis_and_deriv_point!(b_buf, db_dx, t_buf, dt_buf,
                                              z_buf, scale_fac, multi_indices, max_deg)
            mul!(y_lead0, coeffs, b_buf)
            @inbounds for v in 1:n_eq
                y_lead0[v] += ss[v]
            end
            dy_lead_dx = coeffs * db_dx

            fill!(Jl_acc, zero(T))
            if next_state === :policy
                _eval_jac_cur_lead_ctx!(J_eff, Jl_acc, ctx, spec, y_pt, y_lag, y_lead0, ε_zero;
                                        want_lead=true)
            else
                for q in 1:length(quad_weights)
                    wq = quad_weights[q]
                    iszero(wq) && continue
                    @inbounds for v in 1:n_eq
                        val = y_lead0[v]
                        for k in 1:n_eps
                            val += impact[v, k] * quad_nodes[q, k]
                        end
                        y_lead_q[v] = val
                    end
                    _eval_jac_cur_lead_ctx!(Jc_q, Jl_q, ctx, spec, y_pt, y_lag, y_lead_q, ε_zero;
                                            want_lead=true)
                    @inbounds for col in 1:n_eq, row in 1:n_eq
                        J_eff[row, col] += wq * Jc_q[row, col]
                        Jl_acc[row, col] += wq * Jl_q[row, col]
                    end
                end
            end
            J_lead_dx = Jl_acc * dy_lead_dx
            @inbounds for d in 1:nx
                si = state_idx[d]
                for row in 1:n_eq
                    J_eff[row, si] += J_lead_dx[row, d]
                end
            end
        end

        if !all(isfinite, J_eff)
            return nothing
        end
        F_lu = lu(copy(J_eff); check=false)
        return issuccess(F_lu) ? F_lu : qr(copy(J_eff), ColumnNorm())
    end

    ok_r = _pfi_integrated_residual!(R, y, y_lag, coeffs, state_idx, spec,
                                     quad_nodes, quad_weights, state_bounds, multi_indices,
                                     ss, impact, ctx, next_state, max_deg,
                                     b_buf, t_buf, z_buf, F_buf, regs, y_lead0, y_lead_q, ε_zero;
                                     Y_leads_nl=Y_leads_nl)
    best_norm = ok_r ? norm(R) : T(Inf)
    F_last = nothing

    if ok_r && maximum(abs, R) < newton_tol
        need_factor && (F_last = _compute_jac_and_factor(y))
        return y, F_last
    end

    for _ in 1:newton_max
        F_J = _compute_jac_and_factor(y)
        F_J === nothing && break
        F_last = F_J
        delta = -(F_J \ R)
        all(isfinite, delta) || break

        alpha = one(T)
        accepted = false
        for _ls in 1:10
            @inbounds for i in 1:n_eq
                y_trial[i] = y[i] + alpha * delta[i]
            end
            ok_t = _pfi_integrated_residual!(R_trial, y_trial, y_lag, coeffs, state_idx, spec,
                                             quad_nodes, quad_weights, state_bounds, multi_indices,
                                             ss, impact, ctx, next_state, max_deg,
                                             b_buf, t_buf, z_buf, F_buf, regs, y_lead0, y_lead_q, ε_zero;
                                             Y_leads_nl=Y_leads_nl)
            if ok_t
                t_norm = norm(R_trial)
                if isfinite(t_norm) && t_norm < best_norm
                    copyto!(y, y_trial)
                    copyto!(y_best, y_trial)
                    copyto!(R, R_trial)
                    best_norm = t_norm
                    accepted = true
                    break
                end
            end
            alpha *= T(0.5)
        end
        accepted || break
        maximum(abs, R) < newton_tol && break
    end

    if need_factor && F_last === nothing
        F_last = _compute_jac_and_factor(y_best)
    end
    return y_best, F_last
end

"""
    pfi_solver(spec::_CompiledSpec{T}; kwargs...) -> ProjectionSolution{T}

Solve DSGE model via Policy Function Iteration (Time Iteration).

At each iteration: (1) solve the quadrature-integrated Euler equation
`Σ_q w_q F(y_t, y_lag, y_{t+1}^{(q)}, 0, θ) = 0` at each grid point via exact
`TapeKernel` AD Newton, (2) refit Chebyshev coefficients using a pre-factored
`basis_matrix`, (3) apply optional damping, genuine linearized Howard steps
reusing the factored per-node Euler Jacobians, and safeguarded thin-QR Anderson
acceleration.

# Keyword Arguments
- `degree::Int=5`: Chebyshev polynomial degree
- `grid::Symbol=:auto`: `:tensor`, `:smolyak`, or `:auto`
- `smolyak_mu=3`: Smolyak exactness level. A scalar gives the isotropic rule `|l|₁ ≤ μ`;
  an `nx`-vector `(μ_1,…,μ_nx)` gives the anisotropic rule `Σ_k l_k/μ_k ≤ 1`.
- `quadrature::Symbol=:auto`: `:gauss_hermite`, `:monomial`, or `:auto`
- `n_quad::Int=5`: quadrature nodes per shock dimension
- `scale::Real=3.0`: state bounds = SS ± scale × σ
- `tol::Real=1e-8`: sup-norm convergence tolerance
- `max_iter::Int=500`: maximum PFI iterations
- `damping::Real=1.0`: policy mixing factor (1.0 = no damping)
- `anderson_m::Int=0`: Anderson acceleration depth (0 = disabled)
- `howard_steps::Int=0`: genuine linearized policy-update steps per outer iteration
  reusing the factored per-node Euler Jacobians (0 = pure time iteration)
- `next_state::Symbol=:linear`: period-(t+1) shock response convention
  (`:linear` = `g(x_t) + impact * ε_q`; `:policy` = deterministic `g(x_t)`;
  `:nonlinear` = nonlinear period-(t+1) solve at `y_lag = y_t, ε = ε_q`)
- `threaded::Bool=true`: multi-thread the per-node Euler and Howard updates
- `verbose::Bool=false`: emit per-iteration `@info` progress when `true` (`@debug` otherwise)
- `initial_coeffs`: optional `n_vars × n_basis` warm-start coefficients
"""
function pfi_solver(spec::_CompiledSpec{T};
                    degree::Int=5,
                    grid::Symbol=:auto,
                    smolyak_mu::Union{Integer,AbstractVector{<:Integer}}=3,
                    quadrature::Symbol=:auto,
                    n_quad::Int=5,
                    scale::Real=3.0,
                    tol::Real=default_abstol(T),
                    max_iter::Int=500,
                    damping::Real=1.0,
                    anderson_m::Int=0,
                    howard_steps::Int=0,
                    next_state::Symbol=:linear,
                    threaded::Bool=true,
                    verbose::Bool=false,
                    initial_coeffs::Union{Nothing,AbstractMatrix{<:Real}}=nothing) where {T<:AbstractFloat}
    next_state in (:linear, :policy, :nonlinear) || throw(ArgumentError(
        "next_state must be :linear, :policy, or :nonlinear, got :$next_state"))
    howard_steps >= 0 || throw(ArgumentError("howard_steps must be ≥ 0"))

    n_eq = spec.n_endog
    n_eps = spec.n_exog
    ss = spec.steady_state

    # Step 1: Setup — single _gensys_qz shared with _compute_state_bounds (#1059)
    ld = linearize(spec)
    state_idx, control_idx = _state_control_indices(ld)
    nx = length(state_idx)

    nx > 0 || throw(ArgumentError("Model has no state variables — PFI requires at least one"))

    if grid == :auto
        grid = nx <= 4 ? :tensor : :smolyak
    end
    if quadrature == :auto
        quadrature = n_eps <= 2 ? :gauss_hermite : :monomial
    end

    result_1st = _gensys_qz(spec, ld)
    G1 = result_1st.G
    impact = result_1st.impact
    ctx = _build_dsge_kernel_ctx(spec)

    # State bounds (reuses result_1st)
    state_bounds = _compute_state_bounds(spec, ld, state_idx, scale; result_1st=result_1st)

    # Grid. `smolyak_mu` may be a scalar (isotropic) or an nx-vector (anisotropic).
    smolyak_level_set = Vector{Vector{Int}}()
    if grid == :tensor
        nodes_unit, multi_indices = _tensor_grid(nx, degree)
    elseif grid == :smolyak
        smolyak_level_set = _smolyak_admissible_levels(_smolyak_level_vector(nx, smolyak_mu))
        nodes_unit, multi_indices = _smolyak_grid_from_levels(smolyak_level_set)
    else
        throw(ArgumentError("grid must be :tensor, :smolyak, or :auto"))
    end
    smolyak_level_matrix = if grid == :smolyak
        L = zeros(Int, length(smolyak_level_set), nx)
        for (i, l) in enumerate(smolyak_level_set)
            L[i, :] = l
        end
        L
    else
        zeros(Int, 0, 0)
    end

    n_nodes = size(nodes_unit, 1)
    n_basis = size(multi_indices, 1)
    n_vars = n_eq
    max_deg = isempty(multi_indices) ? 0 : maximum(multi_indices)

    nodes_phys = _scale_from_unit(nodes_unit, state_bounds)
    basis_matrix = Matrix{T}(_chebyshev_basis_multi(nodes_unit, multi_indices))
    # Factor basis_matrix ONCE and reuse across all iterations & Howard steps (#1059)
    F_basis = factorize(basis_matrix)

    # Quadrature
    if n_eps == 0
        quad_nodes = zeros(T, 1, 0)
        quad_weights = T[one(T)]
    else
        Sigma_e = Matrix{T}(I, n_eps, n_eps)
        if quadrature == :gauss_hermite
            qn, qw = _gauss_hermite_scaled(n_quad, Sigma_e)
        elseif quadrature == :monomial
            qn, qw = _monomial_nodes_weights(n_eps)
        else
            throw(ArgumentError("quadrature must be :gauss_hermite, :monomial, or :auto"))
        end
        quad_nodes = Matrix{T}(qn)
        quad_weights = Vector{T}(qw)
    end

    state_bounds_T = Matrix{T}(state_bounds)
    nodes_phys_T = Matrix{T}(nodes_phys)

    # Step 2: Initial guess from first-order perturbation (multi-RHS solve via F_basis)
    if initial_coeffs !== nothing && size(initial_coeffs) == (n_vars, n_basis)
        coeffs = Matrix{T}(initial_coeffs)
    else
        Y_init = Matrix{T}(undef, n_nodes, n_vars)
        G1_x = G1[:, state_idx]
        @inbounds for j in 1:n_nodes
            for v in 1:n_vars
                acc = zero(T)
                for ii in 1:nx
                    acc += G1_x[v, ii] * (nodes_phys_T[j, ii] - ss[state_idx[ii]])
                end
                Y_init[j, v] = acc
            end
        end
        coeffs = Matrix{T}(transpose(F_basis \ Y_init))
    end

    # Step 3: Time iteration loop
    converged = false
    iter = 0
    sup_norm = T(Inf)
    damp = T(damping)
    tol_T = T(tol)

    # Safeguarded Anderson acceleration history
    anderson_history = anderson_m > 0 ? Vector{T}[] : nothing
    anderson_residuals = anderson_m > 0 ? Vector{T}[] : nothing

    # Pre-allocate buffers for iteration loop
    y_start_nodes = Matrix{T}(undef, n_nodes, n_eq)
    y_h_nodes = Matrix{T}(undef, n_nodes, n_eq)
    y_new_nodes = Matrix{T}(undef, n_nodes, n_eq)
    y_dev_nodes = Matrix{T}(undef, n_nodes, n_eq)
    y_updated_nodes = Matrix{T}(undef, n_nodes, n_eq)
    coeffs_new = Matrix{T}(undef, n_vars, n_basis)
    coeffs_h = Matrix{T}(undef, n_vars, n_basis)
    F_J_nodes = Vector{Any}(undef, n_nodes)

    for k in 1:max_iter
        iter = k

        # (a) Evaluate START-OF-ITERATION policy at all grid points (BLAS GEMM)
        mul!(y_start_nodes, basis_matrix, transpose(coeffs))
        @inbounds for v in 1:n_vars
            ss_v = ss[v]
            for j in 1:n_nodes
                y_start_nodes[j, v] += ss_v
            end
        end

        # (b) Solve quadrature-integrated Euler equation at each grid point (#1059, #1061)
        need_jac_h = howard_steps > 0
        let coeffs_c = coeffs, y_start = y_start_nodes, y_out = y_new_nodes,
            F_Js = F_J_nodes, need_jac_h = need_jac_h, ctx = ctx, max_deg = max_deg,
            ss = ss, nx = nx, state_idx = state_idx, nodes_phys_T = nodes_phys_T,
            spec = spec, quad_nodes = quad_nodes, quad_weights = quad_weights,
            state_bounds_T = state_bounds_T, multi_indices = multi_indices,
            impact = impact, next_state = next_state, n_eq = n_eq
            _parallel_for(n_nodes; threaded=(threaded && n_nodes >= 8), greedy=true) do j
                y_lag = copy(ss)
                @inbounds for ii in 1:nx
                    y_lag[state_idx[ii]] = nodes_phys_T[j, ii]
                end
                y_guess = Vector{T}(@view y_start[j, :])
                y_sol, F_j = _pfi_euler_step_quad(
                    y_guess, y_lag, coeffs_c, state_idx, spec,
                    quad_nodes, quad_weights, state_bounds_T, multi_indices,
                    ss, impact, ctx, next_state, max_deg;
                    need_factor=need_jac_h)
                @inbounds for v in 1:n_eq
                    y_out[j, v] = y_sol[v]
                end
                if need_jac_h
                    F_Js[j] = F_j
                end
            end
        end

        # (c) Refit Chebyshev coefficients in one multi-RHS solve using pre-factored F_basis
        @inbounds for v in 1:n_vars
            ss_v = ss[v]
            for j in 1:n_nodes
                y_dev_nodes[j, v] = y_new_nodes[j, v] - ss_v
            end
        end
        transpose!(coeffs_new, F_basis \ y_dev_nodes)

        # (d) Apply damping
        if damp < one(T)
            @. coeffs_new = (one(T) - damp) * coeffs + damp * coeffs_new
        end

        # (e) Genuine linearized Howard steps reusing factored per-node Euler Jacobians (#1060):
        #     Zero Jacobian recomputations, zero inner Newton loops, respects damping.
        for _h in 1:howard_steps
            mul!(y_h_nodes, basis_matrix, transpose(coeffs_new))
            @inbounds for v in 1:n_vars
                ss_v = ss[v]
                for j in 1:n_nodes
                    y_h_nodes[j, v] += ss_v
                end
            end

            let coeffs_h_cur = coeffs_new, y_h = y_h_nodes, y_out = y_new_nodes,
                F_Js = F_J_nodes, ctx = ctx, max_deg = max_deg,
                ss = ss, nx = nx, state_idx = state_idx, nodes_phys_T = nodes_phys_T,
                spec = spec, quad_nodes = quad_nodes, quad_weights = quad_weights,
                state_bounds_T = state_bounds_T, multi_indices = multi_indices,
                impact = impact, next_state = next_state, n_eq = n_eq,
                n_basis = n_basis, n_eps = n_eps
                _parallel_for(n_nodes; threaded=(threaded && n_nodes >= 8), greedy=true) do j
                    y_cur = Vector{T}(@view y_h[j, :])
                    F_j = F_Js[j]
                    if F_j === nothing
                        @inbounds for v in 1:n_eq
                            y_out[j, v] = y_cur[v]
                        end
                        return nothing
                    end
                    y_lag = copy(ss)
                    @inbounds for ii in 1:nx
                        y_lag[state_idx[ii]] = nodes_phys_T[j, ii]
                    end
                    R_j = Vector{T}(undef, n_eq)
                    R_try = Vector{T}(undef, n_eq)
                    F_buf = Vector{T}(undef, n_eq)
                    regs = Vector{T}(undef, ctx.n_regs)
                    b_buf = Vector{T}(undef, n_basis)
                    t_buf = Matrix{T}(undef, max_deg + 1, nx)
                    z_buf = Vector{T}(undef, nx)
                    y_lead0 = Vector{T}(undef, n_eq)
                    y_lead_q = Vector{T}(undef, n_eq)
                    ε_zero = zeros(T, n_eps)

                    Y_leads_nl = (next_state === :nonlinear && ctx.any_lead) ?
                        _pfi_nonlinear_leads(y_cur, coeffs_h_cur, state_idx, spec,
                                             quad_nodes, quad_weights, state_bounds_T,
                                             multi_indices, ss, impact, ctx, max_deg) : nothing

                    ok_j = _pfi_integrated_residual!(
                        R_j, y_cur, y_lag, coeffs_h_cur, state_idx, spec,
                        quad_nodes, quad_weights, state_bounds_T, multi_indices,
                        ss, impact, ctx, next_state, max_deg,
                        b_buf, t_buf, z_buf, F_buf, regs, y_lead0, y_lead_q, ε_zero;
                        Y_leads_nl=Y_leads_nl)

                    y_res = y_cur
                    if ok_j
                        r_norm = norm(R_j)
                        if r_norm > zero(T)
                            delta_j = -(F_j \ R_j)
                            if all(isfinite, delta_j)
                                y_try = y_cur .+ delta_j
                                ok_t = _pfi_integrated_residual!(
                                    R_try, y_try, y_lag, coeffs_h_cur, state_idx, spec,
                                    quad_nodes, quad_weights, state_bounds_T, multi_indices,
                                    ss, impact, ctx, next_state, max_deg,
                                    b_buf, t_buf, z_buf, F_buf, regs, y_lead0, y_lead_q, ε_zero;
                                    Y_leads_nl=Y_leads_nl)
                                if ok_t && norm(R_try) <= r_norm * T(1.5)
                                    y_res = y_try
                                else
                                    y_try2 = y_cur .+ T(0.5) .* delta_j
                                    ok_t2 = _pfi_integrated_residual!(
                                        R_try, y_try2, y_lag, coeffs_h_cur, state_idx, spec,
                                        quad_nodes, quad_weights, state_bounds_T, multi_indices,
                                        ss, impact, ctx, next_state, max_deg,
                                        b_buf, t_buf, z_buf, F_buf, regs, y_lead0, y_lead_q, ε_zero;
                                        Y_leads_nl=Y_leads_nl)
                                    if ok_t2 && norm(R_try) <= r_norm
                                        y_res = y_try2
                                    end
                                end
                            end
                        end
                    end

                    @inbounds for v in 1:n_eq
                        y_out[j, v] = y_res[v]
                    end
                    return nothing
                end
            end

            @inbounds for v in 1:n_vars
                ss_v = ss[v]
                for j in 1:n_nodes
                    y_dev_nodes[j, v] = y_new_nodes[j, v] - ss_v
                end
            end
            transpose!(coeffs_h, F_basis \ y_dev_nodes)
            if damp < one(T)
                @. coeffs_new = (one(T) - damp) * coeffs_new + damp * coeffs_h
            else
                copyto!(coeffs_new, coeffs_h)
            end
        end

        # Pre-Anderson nodal change (for Anderson safeguarding)
        mul!(y_updated_nodes, basis_matrix, transpose(coeffs_new))
        @inbounds for v in 1:n_vars
            ss_v = ss[v]
            for j in 1:n_nodes
                y_updated_nodes[j, v] += ss_v
            end
        end
        sup_unacc = maximum(abs, y_updated_nodes .- y_start_nodes)

        # (f) Safeguarded thin-QR Anderson acceleration (#1062)
        if anderson_m > 0
            coeffs_vec_new = vec(coeffs_new)
            coeffs_vec_old = vec(coeffs)
            residual_vec = coeffs_vec_new .- coeffs_vec_old

            push!(anderson_history, copy(coeffs_vec_old))
            push!(anderson_residuals, copy(residual_vec))

            if length(anderson_history) >= 2
                coeffs_mixed = _anderson_step(anderson_history, anderson_residuals, anderson_m)
                if all(isfinite, coeffs_mixed)
                    cm_mat = reshape(coeffs_mixed, n_vars, n_basis)
                    mul!(y_h_nodes, basis_matrix, transpose(cm_mat))
                    @inbounds for v in 1:n_vars
                        ss_v = ss[v]
                        for j in 1:n_nodes
                            y_h_nodes[j, v] += ss_v
                        end
                    end
                    sup_aa = maximum(abs, y_h_nodes .- y_start_nodes)
                    if isfinite(sup_aa) && sup_aa <= T(10) * max(sup_unacc, tol_T)
                        copyto!(coeffs_new, cm_mat)
                        copyto!(y_updated_nodes, y_h_nodes)
                    else
                        # Safeguard triggered: keep unaccelerated step and restart history
                        empty!(anderson_history)
                        empty!(anderson_residuals)
                    end
                else
                    empty!(anderson_history)
                    empty!(anderson_residuals)
                end
            end

            while length(anderson_history) > anderson_m + 1
                popfirst!(anderson_history)
                popfirst!(anderson_residuals)
            end
        end

        # (g) Convergence check: ALWAYS against y_start_nodes (start of outer iter; #1060)
        sup_norm = maximum(abs, y_updated_nodes .- y_start_nodes)

        if verbose
            @info "PFI iteration $k: sup-norm = $(sup_norm)"
        elseif get_log_level() <= Logging.Debug
            with_log_level(() -> @debug("PFI iteration $k: sup-norm = $(sup_norm)"), Logging.Debug)
        else
            @debug "PFI iteration $k: sup-norm = $(sup_norm)"
        end

        copyto!(coeffs, coeffs_new)

        if isfinite(sup_norm) && sup_norm < tol_T
            converged = true
            break
        end
    end

    if !converged
        _warn_nonconvergence("pfi_solver", iter, max_iter; metric=sup_norm)
    end

    # Step 4: Package result (reuse ProjectionSolution with method=:pfi)
    return ProjectionSolution{T}(
        coeffs,
        state_bounds_T,
        grid,
        grid == :smolyak ? maximum(maximum.(smolyak_level_set)) : degree,
        Matrix{T}(nodes_unit),
        sup_norm,
        n_basis,
        multi_indices,
        quadrature,
        spec,
        ld,
        impact,
        ss,
        state_idx,
        control_idx,
        converged,
        iter,
        :pfi;
        smolyak_levels=smolyak_level_matrix
    )
end
