# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Perfect foresight (deterministic) solver for DSGE models.

Newton solver on the stacked system with compiled sparse-colored AD Jacobian,
Block-Thomas / SuiteSparse UMFPACK sparse LU linear solves, explicit-pairing
semismooth projected Newton MCP for binding box constraints, boundary-condition
support (`initial_state` / `terminal_state`), trajectory warm-starting, and
adaptive homotopy continuation (#1056, #1057, #1058).

For a model `f(y_t, y_{t-1}, y_{t+1}, ε_t, θ) = 0`:
1. Stack T periods of unknowns: `x = [y_1; y_2; ...; y_T]` (T*n unknowns)
2. Initial condition: `y_0 = initial_state` (defaults to `y_ss`)
3. Terminal condition: `y_{T+1} = terminal_state` (defaults to `y_ss`)
4. Shock path: `ε_1, ..., ε_T` (given)
5. Newton iteration: `J * Δx = -F(x)` with block-tridiagonal sparse Jacobian
"""

# =============================================================================
# Boundary conditions, initial trajectory & warm-start helpers (#1058)
# =============================================================================

function _pf_resolve_state(spec::_CompiledSpec{FT}, state, label::String) where {FT<:AbstractFloat}
    state === nothing && return copy(spec.steady_state)
    n = spec.n_endog
    v = FT.(state)
    if length(v) == n
        return Vector{FT}(v)
    elseif spec.augmented && length(v) == spec.n_original_endog
        out = copy(spec.steady_state)
        orig_idx = _original_var_indices(spec)
        @inbounds for (k, idx) in enumerate(orig_idx)
            out[idx] = v[k]
        end
        return out
    else
        throw(DimensionMismatch(
            "perfect_foresight: $label has length $(length(v)), expected n_endog = $n" *
            (spec.augmented ? " (or n_original_endog = $(spec.n_original_endog))" : "") * "."))
    end
end

function _pf_build_initial_x(spec::_CompiledSpec{FT}, T_periods::Int, shocks::Matrix{FT},
                             y_init::Vector{FT}, y_term::Vector{FT};
                             initial_path::Union{Nothing,AbstractMatrix}=nothing,
                             warm_start::Symbol=:auto) where {FT<:AbstractFloat}
    n = spec.n_endog
    N = T_periods * n

    if initial_path !== nothing
        size(initial_path, 1) == T_periods || throw(DimensionMismatch(
            "perfect_foresight: initial_path has $(size(initial_path, 1)) rows, expected n_periods = $T_periods."))
        ncols = size(initial_path, 2)
        if ncols == n
            x = Vector{FT}(undef, N)
            @inbounds for t in 1:T_periods
                off = (t - 1) * n
                for i in 1:n
                    x[off + i] = FT(initial_path[t, i])
                end
            end
            return x
        elseif spec.augmented && ncols == spec.n_original_endog
            x = _pf_build_initial_x(spec, T_periods, shocks, y_init, y_term;
                                    initial_path=nothing, warm_start=:auto)
            orig_idx = _original_var_indices(spec)
            @inbounds for t in 1:T_periods
                off = (t - 1) * n
                for (k, idx) in enumerate(orig_idx)
                    x[off + idx] = FT(initial_path[t, k])
                end
            end
            return x
        else
            throw(DimensionMismatch(
                "perfect_foresight: initial_path has $ncols columns, expected n_endog = $n" *
                (spec.augmented ? " (or n_original_endog = $(spec.n_original_endog))" : "") * "."))
        end
    end

    if warm_start === :linear
        try
            spec_lin = _copy_compiled_spec(spec; steady_state=y_term)
            ld, _ = _linearize_with_lead(spec_lin)
            f_cur, f_lag, f_lead, f_eps = _extract_raw_jacobians(ld)
            qz = _solve_qz_quadratic(f_cur, f_lag, f_lead, f_eps; warn_cluster=false)
            if qz.eu[1] == 1 && all(isfinite, qz.G) && all(isfinite, qz.impact) &&
               qz.residual < FT(1e-6)
                x = Vector{FT}(undef, N)
                dy = y_init .- y_term
                n_ε = spec.n_exog
                for t in 1:T_periods
                    dy_next = qz.G * dy
                    if n_ε > 0
                        mul!(dy_next, qz.impact, view(shocks, t, :), one(FT), one(FT))
                    end
                    off = (t - 1) * n
                    @inbounds for i in 1:n
                        x[off + i] = y_term[i] + dy_next[i]
                    end
                    dy = dy_next
                end
                if all(isfinite, x)
                    return x
                end
            end
        catch
            # Fall back cleanly to interpolated/flat start if linear RE warm-start fails
        end
    end

    if warm_start !== :flat && y_init != y_term
        x = Vector{FT}(undef, N)
        @inbounds for t in 1:T_periods
            w = FT(t) / FT(T_periods + 1)
            omw = one(FT) - w
            off = (t - 1) * n
            for i in 1:n
                x[off + i] = omw * y_init[i] + w * y_term[i]
            end
        end
        return x
    end

    return repeat(y_term, T_periods)
end

function _pf_unpack_result(x::Vector{FT}, spec::_CompiledSpec{FT}, T_periods::Int,
                           y_term::Vector{FT}, converged::Bool, iter::Int, tol::Real;
                           warn_terminal::Bool=true) where {FT<:AbstractFloat}
    n = spec.n_endog
    path_full = Matrix{FT}(reshape(copy(x), n, T_periods)')
    deviations_full = path_full .- y_term'

    if spec.augmented
        orig_idx = _original_var_indices(spec)
        path = Matrix{FT}(path_full[:, orig_idx])
        deviations = Matrix{FT}(deviations_full[:, orig_idx])
    else
        path = path_full
        deviations = Matrix{FT}(deviations_full)
    end

    warn_terminal && _pf_terminal_warn(deviations_full, tol)
    return PerfectForesightPath{FT}(path, deviations, converged, iter, spec)
end

function _pf_homotopy_continue(step_fn, T_periods::Int, n::Int,
                               shocks::Matrix{FT}, y_init::Vector{FT}, y_term::Vector{FT};
                               max_steps::Int=64) where {FT<:AbstractFloat}
    λ = zero(FT)
    Δλ = FT(0.25)
    min_step = FT(1) / FT(256)
    x_curr = repeat(y_term, T_periods)
    total_iters = 0
    easy_streak = 0
    last_pf = nothing
    dy_boundary = y_init .- y_term

    steps = 0
    while λ < one(FT) && steps < max_steps
        steps += 1
        λ_next = min(one(FT), λ + Δλ)
        shocks_λ = λ_next .* shocks
        y_init_λ = y_term .+ λ_next .* dy_boundary
        pf_step, x_step = step_fn(shocks_λ, y_init_λ, x_curr)
        last_pf = pf_step
        total_iters += pf_step.iterations
        if pf_step.converged
            λ = λ_next
            x_curr = x_step
            if pf_step.iterations <= 8
                easy_streak += 1
                if easy_streak >= 2
                    Δλ = min(FT(0.5), FT(2) * Δλ)
                    easy_streak = 0
                end
            else
                easy_streak = 0
            end
        else
            easy_streak = 0
            Δλ *= FT(0.5)
            Δλ < min_step && break
        end
    end

    return last_pf, x_curr, λ >= one(FT), total_iters
end

"""
    perfect_foresight(spec::_CompiledSpec{FT}; n_periods=100, shock_path=nothing,
                       max_iter=100, tol=1e-8, constraints=DSGEConstraint[],
                       solver=nothing, algorithm=nothing, linear_solver=nothing,
                       sparsity=:auto, initial_state=nothing, terminal_state=nothing,
                       initial_path=nothing, warm_start=:auto, homotopy=false) → PerfectForesightPath{FT}

Solve for the deterministic perfect foresight path given a sequence of shocks and
optional boundary conditions (`initial_state` at ``t = 0`` and `terminal_state` at
``t = T + 1``).

Uses a built-in pure-Julia damped Newton solver over exact compile-time sparsity and
`TapeKernel` automatic differentiation when available, routing small/dense models to
the O(T n³) Block-Thomas kernel and large sparse models (`n ≥ 40`) directly to
SuiteSparse UMFPACK sparse LU with symbolic factorization reuse.

# Keyword Arguments
- `n_periods::Int=100`: number of simulation periods.
- `shock_path::Union{Nothing,AbstractMatrix}=nothing`: `n_periods × n_exog` matrix of shock realizations in units of each shock's declared standard deviation (when shocks are declared `ε ~ Normal(0, σ)`, `shock_path` is multiplied by `spec.shock_L` so an entry of `1.0` equals a `1σ` innovation).
- `max_iter::Int=100`: Newton iteration limit.
- `tol::Real=default_abstol(Float64)`: convergence tolerance (max abs residual).
- `abstol::Real=tol`: absolute residual gate passed to the solver; overrides `tol` for the convergence test.
- `constraints::Vector=DSGEConstraint[]`: variable bounds and nonlinear inequalities.
- `solver::Union{Nothing,Symbol}=nothing`: `:native` (default pure-Julia damped Newton; escalates to projected Newton MCP on binding box bounds), `:nlopt` (SLSQP), `:madnlp` (built-in sparse IPM, default for nonlinear inequalities), or optional weakdeps `:nonlinearsolve` / `:ipopt` (NLP) / `:path` (MCP); auto-detected when `nothing`.
- `algorithm=nothing`: optional algorithm passed to chosen backend (passing a SciML `NonlinearSolve` algorithm routes to the optional `NonlinearSolve` extension).
- `linear_solver=nothing`: optional linear solver passed to the Newton / nonlinear backend.
- `sparsity::Symbol=:auto`: Jacobian assembly mode (`:auto` for sparse block-tridiagonal or `:dense`).
- `initial_state::Union{Nothing,AbstractVector}=nothing`: boundary state `y_0` at `t = 0` (defaults to `spec.steady_state`).
- `terminal_state::Union{Nothing,AbstractVector}=nothing`: boundary state `y_{T+1}` at `t = T + 1` (defaults to `spec.steady_state`, enabling permanent shifts).
- `initial_path::Union{Nothing,AbstractMatrix}=nothing`: optional `n_periods × n_endog` initial trajectory guess.
- `warm_start::Symbol=:auto`: initial trajectory strategy when `initial_path === nothing` (`:auto` interpolates between `initial_state` and `terminal_state`; `:linear` simulates the first-order perturbation solution; `:flat` starts at `terminal_state`).
- `homotopy::Union{Bool,Symbol}=false`: homotopy continuation mode (`false` = single-shot Newton, `true` = adaptive continuation scaling shocks and boundary gap from `λ = 0` to `1`, `:auto` = direct Newton with automatic homotopy fallback on failure).
"""
function perfect_foresight(spec::_CompiledSpec{FT};
        n_periods::Int=100,
        shock_path::Union{Nothing,AbstractMatrix}=nothing,
        max_iter::Int=100,
        tol::Real=default_abstol(Float64),
        abstol::Real=tol,
        constraints::Vector=DSGEConstraint[],
        solver::Union{Nothing,Symbol}=nothing,
        algorithm=nothing,
        linear_solver=nothing,
        sparsity::Symbol=:auto,
        initial_state::Union{Nothing,AbstractVector}=nothing,
        terminal_state::Union{Nothing,AbstractVector}=nothing,
        initial_path::Union{Nothing,AbstractMatrix}=nothing,
        warm_start::Symbol=:auto,
        homotopy::Union{Bool,Symbol}=false) where {FT<:AbstractFloat}
    sparsity in (:auto, :dense) || throw(ArgumentError(
        "perfect_foresight: sparsity must be :auto or :dense, got :$sparsity"))
    warm_start in (:auto, :linear, :flat) || throw(ArgumentError(
        "perfect_foresight: warm_start must be :auto, :linear, or :flat, got :$warm_start"))
    homotopy in (false, true, :auto) || throw(ArgumentError(
        "perfect_foresight: homotopy must be false, true, or :auto, got $homotopy"))
    max_iter >= 1 || throw(ArgumentError(
        "perfect_foresight: max_iter must be >= 1, got $max_iter."))
    (isfinite(abstol) && abstol > 0) || throw(ArgumentError(
        "perfect_foresight: abstol must be finite and > 0, got $abstol."))
    T_periods = n_periods

    n = spec.n_endog
    n_ε = spec.n_exog
    y_ss = spec.steady_state

    isempty(y_ss) &&
        throw(ArgumentError("Must compute steady state first (call compute_steady_state)"))

    y_init = _pf_resolve_state(spec, initial_state, "initial_state")
    y_term = _pf_resolve_state(spec, terminal_state, "terminal_state")

    # Default shock path: zeros (return to terminal state)
    shocks = if shock_path === nothing
        zeros(FT, T_periods, n_ε)
    else
        size(shock_path, 1) == T_periods || throw(DimensionMismatch(
            "perfect_foresight: shock_path has $(size(shock_path, 1)) rows, expected n_periods = $T_periods — pass an n_periods × n_exog shock matrix."))
        size(shock_path, 2) == n_ε || throw(DimensionMismatch(
            "perfect_foresight: shock_path has $(size(shock_path, 2)) columns, expected n_exog = $n_ε — pass an n_periods × n_exog shock matrix."))
        FT.(shock_path)
    end

    x0 = _pf_build_initial_x(spec, T_periods, shocks, y_init, y_term;
                             initial_path=initial_path, warm_start=warm_start)
    init_path_mat = (initial_path !== nothing || warm_start === :linear) ?
                    Matrix{FT}(reshape(copy(x0), n, T_periods)') : nothing

    # Helper to run unconstrained native PF (with optional homotopy continuation)
    function _run_native_with_homotopy(emit_warn::Bool)
        if homotopy === true
            pf_h, x_h, ok_h, it_h = _pf_homotopy_continue(
                T_periods, n, shocks, y_init, y_term) do sh_λ, yi_λ, x_prev
                    _native_perfect_foresight_core(spec, T_periods, sh_λ, yi_λ, y_term, x_prev;
                        max_iter=max_iter, tol=tol, abstol=abstol, sparsity=sparsity,
                        emit_warn=false, warn_terminal=false)
                end
            if !ok_h && emit_warn
                @warn "Perfect foresight homotopy continuation did not reach λ = 1 after $it_h Newton iterations."
            end
            return _pf_unpack_result(x_h, spec, T_periods, y_term, ok_h, it_h, tol;
                                     warn_terminal=emit_warn)
        end

        pf, _ = _native_perfect_foresight_core(spec, T_periods, shocks, y_init, y_term, x0;
            max_iter=max_iter, tol=tol, abstol=abstol, sparsity=sparsity,
            emit_warn=(emit_warn && homotopy === false),
            warn_terminal=(emit_warn && homotopy === false))
        if !pf.converged && homotopy === :auto
            _, x_h, ok_h, it_h = _pf_homotopy_continue(
                T_periods, n, shocks, y_init, y_term) do sh_λ, yi_λ, x_prev
                    _native_perfect_foresight_core(spec, T_periods, sh_λ, yi_λ, y_term, x_prev;
                        max_iter=max_iter, tol=tol, abstol=abstol, sparsity=sparsity,
                        emit_warn=false, warn_terminal=false)
                end
            if !ok_h && emit_warn
                @warn "Perfect foresight solver (with :auto homotopy fallback) did not converge after $(pf.iterations + it_h) Newton iterations."
            end
            return _pf_unpack_result(x_h, spec, T_periods, y_term, ok_h, pf.iterations + it_h, tol;
                                     warn_terminal=emit_warn)
        end
        if emit_warn && homotopy === :auto && pf.converged
            _pf_terminal_warn(pf.deviations, tol)
        end
        return pf
    end

    # If constraints are provided, dispatch to appropriate solver
    if !isempty(constraints)
        _validate_constraints(spec, constraints)
        chosen = _select_solver(constraints, solver)

        if chosen == :native || chosen == :nonlinearsolve
            any(c -> c isa NonlinearConstraint, constraints) &&
                throw(ArgumentError(
                    "Solver :$chosen cannot handle NonlinearConstraint. " *
                    "Use solver=:madnlp (default), solver=:nlopt, or optional solver=:ipopt for nonlinear inequality constraints."))
            lower, upper = _extract_bounds(spec, constraints)
            if chosen == :nonlinearsolve || algorithm !== nothing
                _check_nonlinearsolve_loaded()
                pf = _nonlinearsolve_perfect_foresight(spec, T_periods, shocks;
                            max_iter=max_iter, tol=tol, abstol=abstol,
                            algorithm=algorithm, sparsity=sparsity,
                            initial_state=y_init, terminal_state=y_term,
                            initial_path=init_path_mat)
            else
                pf = _run_native_with_homotopy(false)
            end
            # Check if bounds are satisfied in the converged unconstrained solution
            bounds_ok = pf.converged
            if bounds_ok
                check_indices = spec.augmented ? _original_var_indices(spec) : collect(1:n)
                for t in 1:T_periods, (col, i) in enumerate(check_indices)
                    v = pf.path[t, col]
                    if !isfinite(v) || (isfinite(lower[i]) && v < lower[i] - FT(1e-6)) ||
                       (isfinite(upper[i]) && v > upper[i] + FT(1e-6))
                        bounds_ok = false
                        break
                    end
                end
            end
            if bounds_ok
                _pf_terminal_warn(pf.deviations, tol)
                return pf
            end
            # Escalate to semismooth projected Newton MCP (#556, #1056)
            if homotopy === true
                _, x_h, ok_h, it_h = _pf_homotopy_continue(
                    T_periods, n, shocks, y_init, y_term) do sh_λ, yi_λ, x_prev
                        _projected_newton_pf_core(spec, T_periods, sh_λ, lower, upper, constraints,
                            yi_λ, y_term, x_prev; max_iter=max_iter, tol=tol, abstol=abstol,
                            sparsity=sparsity, emit_warn=false, warn_terminal=false)
                    end
                if !ok_h
                    @warn "Perfect foresight projected Newton homotopy did not reach λ = 1 after $it_h iterations."
                end
                return _pf_unpack_result(x_h, spec, T_periods, y_term, ok_h, it_h, tol)
            end
            pf_pn, _ = _projected_newton_pf_core(spec, T_periods, shocks, lower, upper, constraints,
                y_init, y_term, x0; max_iter=max_iter, tol=tol, abstol=abstol, sparsity=sparsity,
                emit_warn=(homotopy === false), warn_terminal=(homotopy === false))
            if !pf_pn.converged && homotopy === :auto
                _, x_h, ok_h, it_h = _pf_homotopy_continue(
                    T_periods, n, shocks, y_init, y_term) do sh_λ, yi_λ, x_prev
                        _projected_newton_pf_core(spec, T_periods, sh_λ, lower, upper, constraints,
                            yi_λ, y_term, x_prev; max_iter=max_iter, tol=tol, abstol=abstol,
                            sparsity=sparsity, emit_warn=false, warn_terminal=false)
                    end
                if !ok_h
                    @warn "Perfect foresight projected Newton (with :auto homotopy fallback) did not converge after $(pf_pn.iterations + it_h) iterations."
                end
                return _pf_unpack_result(x_h, spec, T_periods, y_term, ok_h, pf_pn.iterations + it_h, tol)
            end
            homotopy === :auto && pf_pn.converged && _pf_terminal_warn(pf_pn.deviations, tol)
            return pf_pn
        elseif chosen == :nlopt
            if homotopy === true
                _, x_h, ok_h, it_h = _pf_homotopy_continue(
                    T_periods, n, shocks, y_init, y_term) do sh_λ, yi_λ, x_prev
                        _nlopt_perfect_foresight_core(spec, T_periods, sh_λ, constraints,
                            yi_λ, y_term, x_prev; algorithm=algorithm, max_iter=max_iter,
                            tol=tol, abstol=abstol, emit_warn=false, warn_terminal=false)
                    end
                if !ok_h
                    @warn "Perfect foresight NLopt homotopy did not reach λ = 1 after $it_h evaluations."
                end
                return _pf_unpack_result(x_h, spec, T_periods, y_term, ok_h, it_h, tol)
            end
            pf_nl, _ = _nlopt_perfect_foresight_core(spec, T_periods, shocks, constraints,
                y_init, y_term, x0; algorithm=algorithm, max_iter=max_iter,
                tol=tol, abstol=abstol,
                emit_warn=(homotopy === false), warn_terminal=(homotopy === false))
            if !pf_nl.converged && homotopy === :auto
                _, x_h, ok_h, it_h = _pf_homotopy_continue(
                    T_periods, n, shocks, y_init, y_term) do sh_λ, yi_λ, x_prev
                        _nlopt_perfect_foresight_core(spec, T_periods, sh_λ, constraints,
                            yi_λ, y_term, x_prev; algorithm=algorithm, max_iter=max_iter,
                            tol=tol, abstol=abstol, emit_warn=false, warn_terminal=false)
                    end
                if !ok_h
                    @warn "Perfect foresight NLopt (with :auto homotopy fallback) did not converge after $(pf_nl.iterations + it_h) evaluations."
                end
                return _pf_unpack_result(x_h, spec, T_periods, y_term, ok_h, pf_nl.iterations + it_h, tol)
            end
            homotopy === :auto && pf_nl.converged && _pf_terminal_warn(pf_nl.deviations, tol)
            return pf_nl
        elseif chosen == :madnlp
            ls = linear_solver === nothing ? MadNLPCore.UmfpackSolver : linear_solver
            if homotopy === true
                _, x_h, ok_h, it_h = _pf_homotopy_continue(
                    T_periods, n, shocks, y_init, y_term) do sh_λ, yi_λ, x_prev
                        _madnlp_perfect_foresight_core(spec, T_periods, sh_λ, constraints,
                            yi_λ, y_term, x_prev; linear_solver=ls, max_iter=max_iter,
                            tol=tol, abstol=abstol, emit_warn=false, warn_terminal=false)
                    end
                if !ok_h
                    @warn "Constrained perfect foresight (MadNLP) homotopy did not reach λ = 1 after $it_h iterations."
                end
                return _pf_unpack_result(x_h, spec, T_periods, y_term, ok_h, it_h, tol;
                                         warn_terminal=false)
            end
            pf_m, _ = _madnlp_perfect_foresight_core(spec, T_periods, shocks, constraints,
                y_init, y_term, x0; linear_solver=ls, max_iter=max_iter,
                tol=tol, abstol=abstol, emit_warn=(homotopy === false), warn_terminal=false)
            if !pf_m.converged && homotopy === :auto
                _, x_h, ok_h, it_h = _pf_homotopy_continue(
                    T_periods, n, shocks, y_init, y_term) do sh_λ, yi_λ, x_prev
                        _madnlp_perfect_foresight_core(spec, T_periods, sh_λ, constraints,
                            yi_λ, y_term, x_prev; linear_solver=ls, max_iter=max_iter,
                            tol=tol, abstol=abstol, emit_warn=false, warn_terminal=false)
                    end
                if !ok_h
                    @warn "Constrained perfect foresight (MadNLP with :auto homotopy fallback) did not converge after $(pf_m.iterations + it_h) iterations."
                end
                return _pf_unpack_result(x_h, spec, T_periods, y_term, ok_h, pf_m.iterations + it_h, tol;
                                         warn_terminal=false)
            end
            return pf_m
        elseif chosen == :path
            _check_path_loaded()
            any(c -> c isa NonlinearConstraint, constraints) &&
                throw(ArgumentError(
                    "PATH solver cannot handle NonlinearConstraint. " *
                    "Use solver=:madnlp, solver=:nlopt, or optional solver=:ipopt."))
            return _path_perfect_foresight(spec, T_periods, shocks, constraints;
                        initial_state=y_init, terminal_state=y_term,
                        initial_path=init_path_mat)
        elseif chosen == :ipopt
            _check_jump_loaded()
            return _jump_perfect_foresight(spec, T_periods, shocks, constraints;
                        initial_state=y_init, terminal_state=y_term,
                        initial_path=init_path_mat)
        else
            throw(ArgumentError("Unknown solver :$chosen. " *
                "Valid options: :native, :nonlinearsolve, :nlopt, :madnlp, :path, :ipopt"))
        end
    end

    # Unconstrained: built-in pure-Julia damped Newton (or optional NonlinearSolve ext)
    if solver === :nonlinearsolve || (solver ∈ (nothing, :native) && algorithm !== nothing)
        _check_nonlinearsolve_loaded()
        return _nonlinearsolve_perfect_foresight(spec, T_periods, shocks;
                    max_iter=max_iter, tol=tol, abstol=abstol, algorithm=algorithm,
                    sparsity=sparsity, initial_state=y_init, terminal_state=y_term,
                    initial_path=init_path_mat)
    elseif solver === nothing || solver === :native
        return _run_native_with_homotopy(true)
    else
        throw(ArgumentError("Unknown or unsupported unconstrained perfect-foresight solver :$solver. " *
            "Use solver=:native (default) or optional solver=:nonlinearsolve."))
    end
end

"""Warn when a perfect-foresight path has not returned to the terminal state by the terminal
period (`‖deviations[end,:]‖∞` ≫ tol), which signals the horizon `T_periods` is too short (S-20 / #224)."""
function _pf_terminal_warn(deviations_full::AbstractMatrix{T}, tol::Real) where {T<:AbstractFloat}
    isempty(deviations_full) && return nothing
    terminal_resid = maximum(abs.(@view deviations_full[end, :]))
    terminal_resid > 100 * T(tol) && @warn "Perfect-foresight path has not returned to the " *
        "steady state by the terminal period (‖deviation‖∞ = $terminal_resid ≫ $(100 * T(tol))); " *
        "increase the horizon T for an accurate transition."
    return nothing
end

# =============================================================================
# Built-in pure-Julia damped Newton perfect foresight solver
# =============================================================================

function _native_perfect_foresight_core(spec::_CompiledSpec{FT}, T_periods::Int,
        shocks::Matrix{FT}, y_init::Vector{FT}, y_term::Vector{FT}, x_start::Vector{FT};
        max_iter::Int=100, tol::Real=1e-8, abstol::Real=tol,
        sparsity::Symbol=:auto, emit_warn::Bool=true,
        warn_terminal::Bool=true) where {FT<:AbstractFloat}

    n = spec.n_endog
    N = T_periods * n

    x = copy(x_start)
    cache = _pf_make_cache(spec, T_periods; sparsity=sparsity)
    J_mat = _PFStackedJac{FT}(cache.J, cache)
    shocks_eff = _pf_effective_shocks(spec, shocks)

    F = Vector{FT}(undef, N)
    F_trial = Vector{FT}(undef, N)
    x_trial = Vector{FT}(undef, N)
    negF = Vector{FT}(undef, N)
    dx = Vector{FT}(undef, N)

    eval_ok = true
    try
        _pf_residual_packed!(F, x, spec, shocks, T_periods;
                             y_init=y_init, y_term=y_term, shocks_eff=shocks_eff)
        eval_ok = all(isfinite, F)
    catch e
        (e isa DomainError || e isa InexactError) ? (eval_ok = false) : rethrow(e)
    end
    abstol_FT = FT(abstol)
    resnorm = !eval_ok ? FT(Inf) : (isempty(F) ? zero(FT) : maximum(abs, F))
    converged = eval_ok && isfinite(resnorm) && resnorm <= abstol_FT
    iter = 0

    for k in 1:max_iter
        (converged || !eval_ok) && break
        iter = k

        _pf_assemble_jacobian!(J_mat, x, spec, shocks, T_periods, cache;
                               y_init=y_init, y_term=y_term, shocks_eff=shocks_eff)
        @. negF = -F
        solved = true
        try
            ldiv!(dx, J_mat, negF)
        catch e
            (e isa SingularException || e isa LinearAlgebra.LAPACKException) ? (solved = false) : rethrow(e)
        end
        if !solved || !all(isfinite, dx)
            break
        end

        f_norm2 = norm(F)
        step_accepted = false
        α = one(FT)
        for _ls in 1:13
            @. x_trial = x + α * dx
            ok = true
            try
                _pf_residual_packed!(F_trial, x_trial, spec, shocks, T_periods;
                                     y_init=y_init, y_term=y_term, shocks_eff=shocks_eff)
                ok = all(isfinite, F_trial)
            catch e
                (e isa DomainError || e isa InexactError) ? (ok = false) : rethrow(e)
            end
            if ok
                trial_inf = isempty(F_trial) ? zero(FT) : maximum(abs, F_trial)
                trial_norm2 = norm(F_trial)
                if trial_inf <= abstol_FT || trial_norm2 < (one(FT) - FT(1e-4) * α) * f_norm2 || trial_inf < resnorm
                    copyto!(x, x_trial)
                    copyto!(F, F_trial)
                    resnorm = trial_inf
                    step_accepted = true
                    break
                end
            end
            α *= FT(0.5)
        end

        if !step_accepted
            break
        end
        converged = resnorm <= abstol_FT
    end

    if !converged && emit_warn
        extra = (sparsity === :auto && !_can_use_compiled_kernel(spec)) ?
            "; sparsity detection may have dropped a kinked entry. Retry with sparsity=:dense" : ""
        @warn "Perfect foresight solver did not converge (‖F‖∞ = $resnorm after $iter iterations)$extra"
    end

    pf = _pf_unpack_result(x, spec, T_periods, y_term, converged, iter, tol;
                           warn_terminal=warn_terminal)
    return pf, x
end

"""
    _native_perfect_foresight(spec, T_periods, shocks;
                              max_iter=100, tol=1e-8, abstol=tol, sparsity=:auto,
                              initial_state=nothing, terminal_state=nothing, initial_path=nothing)

Solve the stacked perfect foresight system using a built-in pure-Julia damped
Newton solver over the cached colored block-tridiagonal Jacobian (`_PFStackedJac`),
routing small/dense models to Block-Thomas and large sparse models to SuiteSparse LU (#1057).
"""
function _native_perfect_foresight(spec::_CompiledSpec{FT}, T_periods::Int,
        shocks::Matrix{FT};
        max_iter::Int=100, tol::Real=1e-8, abstol::Real=tol,
        sparsity::Symbol=:auto,
        initial_state::Union{Nothing,AbstractVector}=nothing,
        terminal_state::Union{Nothing,AbstractVector}=nothing,
        initial_path::Union{Nothing,AbstractMatrix}=nothing) where {FT<:AbstractFloat}
    y_init = _pf_resolve_state(spec, initial_state, "initial_state")
    y_term = _pf_resolve_state(spec, terminal_state, "terminal_state")
    x0 = _pf_build_initial_x(spec, T_periods, shocks, y_init, y_term;
                             initial_path=initial_path, warm_start=:auto)
    pf, _ = _native_perfect_foresight_core(spec, T_periods, shocks, y_init, y_term, x0;
                                           max_iter=max_iter, tol=tol, abstol=abstol,
                                           sparsity=sparsity)
    return pf
end

# =============================================================================
# Projected Newton MCP solver for box-constrained perfect foresight (#1056)
# =============================================================================

"""
    _pf_build_active_set_matrix(J, row_pinned, pinned_col_of_row, n_pinned) -> SparseMatrixCSC

Replace every pinned equation row `r` of sparse matrix `J` with the unit row `e_{col}'`
where `col = pinned_col_of_row[r]`. Performs a single in-place CSC pass over a copy of `J`
when every `(r, col)` slot already lies in `J`'s sparsity pattern, avoiding `findnz` + `sparse`
reallocation on every Newton step (#1056, #1057).
"""
function _pf_build_active_set_matrix(J::SparseMatrixCSC{FT,Int},
                                     row_pinned::Vector{Bool},
                                     pinned_col_of_row::Vector{Int},
                                     n_pinned::Int) where {FT<:AbstractFloat}
    N = size(J, 1)
    n_pinned == 0 && return J

    M = SparseMatrixCSC{FT,Int}(N, N, copy(J.colptr), copy(J.rowval), copy(J.nzval))
    nz = nonzeros(M)
    rv = rowvals(M)
    hits = 0
    @inbounds for col in 1:N
        for p in nzrange(M, col)
            r = rv[p]
            if row_pinned[r]
                if col == pinned_col_of_row[r]
                    nz[p] = one(FT)
                    hits += 1
                else
                    nz[p] = zero(FT)
                end
            end
        end
    end
    hits == n_pinned && return M

    # Rare fallback: a paired (eq_row, var_col) slot was not structurally present in J
    hit_row = fill(false, N)
    @inbounds for col in 1:N
        for p in nzrange(M, col)
            r = rv[p]
            if row_pinned[r] && col == pinned_col_of_row[r]
                hit_row[r] = true
            end
        end
    end
    extra_r = Int[]
    extra_c = Int[]
    @inbounds for r in 1:N
        if row_pinned[r] && !hit_row[r]
            push!(extra_r, r)
            push!(extra_c, pinned_col_of_row[r])
        end
    end
    return M + sparse(extra_r, extra_c, ones(FT, length(extra_r)), N, N)
end

function _projected_newton_pf_core(spec::_CompiledSpec{FT}, T_periods::Int,
        shocks::Matrix{FT}, lower::Vector{FT}, upper::Vector{FT}, constraints::Vector,
        y_init::Vector{FT}, y_term::Vector{FT}, x_start::Vector{FT};
        max_iter::Int=100, tol::Real=1e-8, abstol::Real=tol,
        sparsity::Symbol=:auto, emit_warn::Bool=true,
        warn_terminal::Bool=true) where {FT<:AbstractFloat}

    n = spec.n_endog
    N = T_periods * n

    # Resolve explicit complementarity pairing (var_idx ↔ eq_idx) and sign orientation (#1056)
    pairing = _resolve_mcp_pairing(spec, constraints, lower, upper; y_ref=y_term)
    bounded_pairs = pairing.bounded_pairs

    # Precompute equation-level pairing lookup across all periods
    eq_is_paired = fill(false, n)
    for bp in bounded_pairs
        eq_is_paired[bp.eq_idx] = true
    end
    unpaired_eqs = Int[i for i in 1:n if !eq_is_paired[i]]

    # Stack bounds: repeat per-variable bounds across all periods
    lower_stacked = repeat(lower, T_periods)
    upper_stacked = repeat(upper, T_periods)

    # Initial guess clamped to bounds
    x = clamp.(copy(x_start), lower_stacked, upper_stacked)

    F = zeros(FT, N)
    cache = _pf_make_cache(spec, T_periods; sparsity=sparsity)
    shocks_eff = _pf_effective_shocks(spec, shocks)

    eval_ok = true
    try
        _pf_residual_packed!(F, x, spec, shocks, T_periods;
                             y_init=y_init, y_term=y_term, shocks_eff=shocks_eff)
        eval_ok = all(isfinite, F)
    catch e
        (e isa DomainError || e isa InexactError) ? (eval_ok = false) : rethrow(e)
    end

    # NCP natural residual using explicit (var_idx ↔ eq_idx, orient) pairing (#1056):
    # - Unpaired equations hold as strict equalities: F_eq == 0.
    # - Paired (var, eq, orient): interior ⇒ F_eq == 0;
    #   at lower bound ⇒ orient * F_eq >= 0; at upper bound ⇒ orient * F_eq <= 0.
    bound_tol = FT(1e-10)
    function _ncp_residual(x_v::Vector{FT}, F_v::Vector{FT})
        ncp = zero(FT)
        @inbounds for t in 1:T_periods
            off = (t - 1) * n
            for ei in unpaired_eqs
                v = abs(F_v[off + ei])
                v > ncp && (ncp = v)
            end
            for bp in bounded_pairs
                vc = off + bp.var_idx
                er = off + bp.eq_idx
                lo = lower[bp.var_idx]
                hi = upper[bp.var_idx]
                f_ori = FT(bp.orient) * F_v[er]
                at_lower = isfinite(lo) && x_v[vc] <= lo + bound_tol
                at_upper = isfinite(hi) && x_v[vc] >= hi - bound_tol
                r = if at_lower
                    max(zero(FT), -f_ori)
                elseif at_upper
                    max(zero(FT), f_ori)
                else
                    abs(f_ori)
                end
                r > ncp && (ncp = r)
            end
        end
        return ncp
    end

    abstol_FT = FT(abstol)
    ncp_curr = eval_ok ? _ncp_residual(x, F) : FT(Inf)
    converged = eval_ok && isfinite(ncp_curr) && ncp_curr < abstol_FT
    iter = 0

    x_trial = similar(x)
    F_trial = similar(F)
    rhs = Vector{FT}(undef, N)
    row_pinned = fill(false, N)
    pinned_col_of_row = zeros(Int, N)

    for k in 1:max_iter
        (converged || !eval_ok) && break
        iter = k

        _pf_assemble_jacobian!(cache.J, x, spec, shocks, T_periods, cache;
                               y_init=y_init, y_term=y_term, shocks_eff=shocks_eff)
        J = cache.J

        # Semismooth min-map active set using paired (var_col ↔ eq_row, orient, scale) (#1056):
        # z = x[var_col] - (orient * F[eq_row]) / scale. When pinned, replace row `eq_row`
        # (NOT row `var_col`) with the bound equation `Δx[var_col] = bound - x[var_col]`.
        fill!(row_pinned, false)
        fill!(pinned_col_of_row, 0)
        @. rhs = -F
        n_pinned = 0
        @inbounds for t in 1:T_periods
            off = (t - 1) * n
            for bp in bounded_pairs
                vc = off + bp.var_idx
                er = off + bp.eq_idx
                lo = lower[bp.var_idx]
                hi = upper[bp.var_idx]
                z = x[vc] - (FT(bp.orient) * F[er]) / FT(bp.scale)
                if isfinite(lo) && z <= lo
                    row_pinned[er] = true
                    pinned_col_of_row[er] = vc
                    rhs[er] = lo - x[vc]
                    n_pinned += 1
                elseif isfinite(hi) && z >= hi
                    row_pinned[er] = true
                    pinned_col_of_row[er] = vc
                    rhs[er] = hi - x[vc]
                    n_pinned += 1
                end
            end
        end

        M = _pf_build_active_set_matrix(J, row_pinned, pinned_col_of_row, n_pinned)
        d = try
            M \ rhs
        catch err
            (err isa SingularException || err isa LinearAlgebra.LAPACKException) || rethrow()
            try
                -(J \ F)
            catch err2
                (err2 isa SingularException || err2 isa LinearAlgebra.LAPACKException) || rethrow()
                fill(FT(NaN), N)
            end
        end
        if !all(isfinite, d)
            break
        end

        # Domain-guarded backtracking on the NCP residual (#1056)
        α = one(FT)
        ncp_old = ncp_curr
        step_accepted = false
        best_ncp = FT(Inf)
        best_x = nothing
        best_F = nothing

        for _ls in 1:20
            @. x_trial = clamp(x + α * d, lower_stacked, upper_stacked)
            ok = true
            try
                _pf_residual_packed!(F_trial, x_trial, spec, shocks, T_periods;
                                     y_init=y_init, y_term=y_term, shocks_eff=shocks_eff)
                ok = all(isfinite, F_trial)
            catch e
                (e isa DomainError || e isa InexactError) ? (ok = false) : rethrow(e)
            end
            if ok
                ncp_new = _ncp_residual(x_trial, F_trial)
                if ncp_new < best_ncp
                    best_ncp = ncp_new
                    best_x = copy(x_trial)
                    best_F = copy(F_trial)
                end
                if ncp_new < ncp_old || ncp_new < abstol_FT
                    copyto!(x, x_trial)
                    copyto!(F, F_trial)
                    ncp_curr = ncp_new
                    step_accepted = true
                    break
                end
            end
            α *= FT(0.5)
        end

        if !step_accepted
            # Take smallest valid trial step if one succeeded (allows active-set switching),
            # otherwise stop cleanly instead of corrupting x with a DomainError step.
            if best_x !== nothing && isfinite(best_ncp)
                copyto!(x, best_x)
                copyto!(F, best_F)
                ncp_curr = best_ncp
            else
                break
            end
        end

        if ncp_curr < abstol_FT
            converged = true
            break
        end
    end

    if !converged && emit_warn
        @warn "Perfect foresight projected Newton solver did not converge within max_iter=$max_iter " *
              "iterations (‖F‖_NCP = $ncp_curr > tol=$abstol) — increase max_iter, try homotopy=true, " *
              "or use solver=:path for binding complementarity constraints."
    end

    pf = _pf_unpack_result(x, spec, T_periods, y_term, converged, iter, tol;
                           warn_terminal=warn_terminal)
    return pf, x
end

"""
    _projected_newton_pf(spec, T_periods, shocks, lower, upper;
                         constraints=DSGEConstraint[], max_iter=100, tol=1e-8, abstol=tol,
                         sparsity=:auto, initial_state=nothing, terminal_state=nothing,
                         initial_path=nothing)

Box-constrained perfect foresight via semismooth (min-map) projected Newton with explicit
`(var_idx ↔ eq_idx, orient)` complementarity pairing and domain-guarded backtracking (#1056).
"""
function _projected_newton_pf(spec::_CompiledSpec{FT}, T_periods::Int,
        shocks::Matrix{FT}, lower::Vector{FT}, upper::Vector{FT};
        constraints::Vector=DSGEConstraint[],
        max_iter::Int=100, tol::Real=1e-8, abstol::Real=tol,
        sparsity::Symbol=:auto,
        initial_state::Union{Nothing,AbstractVector}=nothing,
        terminal_state::Union{Nothing,AbstractVector}=nothing,
        initial_path::Union{Nothing,AbstractMatrix}=nothing) where {FT<:AbstractFloat}
    y_init = _pf_resolve_state(spec, initial_state, "initial_state")
    y_term = _pf_resolve_state(spec, terminal_state, "terminal_state")
    x0 = _pf_build_initial_x(spec, T_periods, shocks, y_init, y_term;
                             initial_path=initial_path, warm_start=:auto)
    pf, _ = _projected_newton_pf_core(spec, T_periods, shocks, lower, upper, constraints,
                                      y_init, y_term, x0; max_iter=max_iter, tol=tol,
                                      abstol=abstol, sparsity=sparsity)
    return pf
end

# =============================================================================
# NLopt solver for nonlinear-constrained perfect foresight
# =============================================================================

function _nlopt_perfect_foresight_core(spec::_CompiledSpec{FT}, T_periods::Int,
        shocks::Matrix{FT}, constraints::Vector,
        y_init_ft::Vector{FT}, y_term_ft::Vector{FT}, x_start::Vector{FT};
        algorithm=nothing,
        max_iter::Int=100,
        tol::Real=default_abstol(Float64),
        abstol::Real=tol,
        emit_warn::Bool=true,
        warn_terminal::Bool=true) where {FT<:AbstractFloat}

    max_iter >= 1 || throw(ArgumentError(
        "perfect_foresight (NLopt): max_iter must be >= 1, got $max_iter."))
    eff_tol = Float64(abstol)
    (isfinite(eff_tol) && eff_tol > 0.0) || throw(ArgumentError(
        "perfect_foresight (NLopt): abstol must be finite and > 0, got $abstol."))

    n = spec.n_endog
    n_ε = spec.n_exog
    N = T_periods * n
    θ = spec.param_values
    y_init = Float64.(y_init_ft)
    y_term = Float64.(y_term_ft)
    shocks_f = Float64.(shocks)

    # Warn for large problems
    if N > 1000 && emit_warn
        @warn "NLopt PF with $N decision variables may be slow. " *
              "Consider solver=:madnlp for large-scale sparse interior-point NLP."
    end

    alg_sym = algorithm !== nothing ? algorithm : :LD_SLSQP
    opt = NLopt.Opt(alg_sym, N)

    # Objective: constant zero (feasibility problem) with evaluation counter
    eval_count = Ref(0)
    NLopt.min_objective!(opt, (x, grad) -> begin
        eval_count[] += 1
        if length(grad) > 0
            fill!(grad, 0.0)
        end
        return 0.0
    end)

    # Box bounds: stack per-variable bounds across all periods
    lower, upper = _extract_bounds(spec, constraints)
    lo_stacked = repeat(Float64.(lower), T_periods)
    hi_stacked = repeat(Float64.(upper), T_periods)
    NLopt.lower_bounds!(opt, lo_stacked)
    NLopt.upper_bounds!(opt, hi_stacked)

    # Constraint tolerances scaled strictly inside abstol so L∞ check passes on convergence
    c_tol = max(eff_tol * 0.5, eps(Float64))

    # Equality constraints: model equations f_i(y_t, y_{t-1}, y_{t+1}, ε_t, θ) = 0
    for t in 1:T_periods
        for i in 1:n
            pf_eq = _build_pf_equation(_spec_eq_callable(spec, i), n, n_ε, θ)
            cb = _pf_nlopt_wrap(pf_eq, t, n, n_ε, T_periods, y_init, shocks_f, y_term)
            NLopt.equality_constraint!(opt, cb, c_tol)
        end
    end

    # Inequality constraints: NonlinearConstraint fn(...) <= 0
    for c in constraints
        if c isa NonlinearConstraint
            for t in 1:T_periods
                pf_nlcon = _build_pf_nlcon(c.fn, n, n_ε, θ)
                cb = _pf_nlopt_wrap(pf_nlcon, t, n, n_ε, T_periods, y_init, shocks_f, y_term)
                NLopt.inequality_constraint!(opt, cb, c_tol)
            end
        end
    end

    # Tolerances and evaluation cap forwarded from (max_iter, abstol)
    rel_tol = min(1e-10, eff_tol * 1e-2)
    NLopt.xtol_rel!(opt, rel_tol)
    NLopt.ftol_rel!(opt, rel_tol)
    NLopt.maxeval!(opt, max_iter)

    # Initial guess clamped to bounds
    x0 = clamp.(Float64.(x_start), lo_stacked, hi_stacked)

    (_, min_x, ret) = NLopt.optimize(opt, x0)

    # Check solution quality: verify both equilibrium residuals and nonlinear inequalities <= abstol
    x_sol = Vector{FT}(min_x)
    F_check = zeros(FT, N)
    _pf_residual_packed!(F_check, x_sol, spec, shocks, T_periods;
                         y_init=y_init_ft, y_term=y_term_ft)
    max_viol = isempty(F_check) ? zero(FT) : maximum(abs, F_check)
    for c in constraints
        if c isa NonlinearConstraint
            for t in 1:T_periods
                y_t, y_lag, y_lead = _pf_period_states(x_sol, t, n, T_periods, y_init_ft, y_term_ft)
                ε_t = view(shocks, t, :)
                g_val = c.fn(y_t, y_lag, y_lead, ε_t, θ)
                if !isfinite(g_val)
                    max_viol = FT(Inf)
                elseif FT(g_val) > max_viol
                    max_viol = FT(g_val)
                end
            end
        end
    end

    ok_ret = ret ∈ (:SUCCESS, :FTOL_REACHED, :XTOL_REACHED, :STOPVAL_REACHED,
                    :MAXEVAL_REACHED, :ROUNDOFF_LIMITED)
    converged = ok_ret && isfinite(max_viol) && max_viol <= FT(abstol)
    if !converged && emit_warn
        @warn "Perfect foresight NLopt solver did not converge (status = :$ret, max violation = $max_viol > abstol = $abstol) — check initial guess/constraints or try solver=:madnlp."
    end

    pf = _pf_unpack_result(x_sol, spec, T_periods, y_term_ft, converged, eval_count[], tol;
                           warn_terminal=warn_terminal)
    return pf, x_sol
end

"""
    _nlopt_perfect_foresight(spec, T_periods, shocks, constraints; algorithm=nothing,
                             max_iter=100, tol=default_abstol(Float64), abstol=tol,
                             initial_state=nothing, terminal_state=nothing, initial_path=nothing)

Perfect foresight with nonlinear inequality constraints via NLopt LD_SLSQP.

Formulates as a feasibility problem with equality constraints (model equations)
and inequality constraints (NonlinearConstraint). Box bounds from VariableBound.
"""
function _nlopt_perfect_foresight(spec::_CompiledSpec{FT}, T_periods::Int,
        shocks::Matrix{FT}, constraints::Vector;
        algorithm=nothing,
        max_iter::Int=100,
        tol::Real=default_abstol(Float64),
        abstol::Real=tol,
        initial_state::Union{Nothing,AbstractVector}=nothing,
        terminal_state::Union{Nothing,AbstractVector}=nothing,
        initial_path::Union{Nothing,AbstractMatrix}=nothing) where {FT<:AbstractFloat}
    y_init = _pf_resolve_state(spec, initial_state, "initial_state")
    y_term = _pf_resolve_state(spec, terminal_state, "terminal_state")
    x0 = _pf_build_initial_x(spec, T_periods, shocks, y_init, y_term;
                             initial_path=initial_path, warm_start=:auto)
    pf, _ = _nlopt_perfect_foresight_core(spec, T_periods, shocks, constraints,
                                          y_init, y_term, x0;
                                          algorithm=algorithm, max_iter=max_iter,
                                          tol=tol, abstol=abstol,
                                          emit_warn=true, warn_terminal=true)
    return pf
end

# =============================================================================
# Stacked residual evaluation (#1057, #1058)
# =============================================================================

_pf_use_threads(n::Int) = Threads.nthreads() > 1 && n > 1

_pf_fd_step(x::T) where {T<:AbstractFloat} = max(T(1e-7), T(1e-7) * abs(x))

@inline function _pf_effective_shocks(spec::_CompiledSpec{T}, shocks::AbstractMatrix) where {T}
    if _can_use_compiled_kernel(spec) && spec.shock_L !== nothing && spec.n_exog > 0
        return Matrix{T}(shocks * Matrix{T}(spec.shock_L)')
    end
    return shocks
end

"""Views of `(y_t, y_{t-1}, y_{t+1})` into the stacked path (`y_0 = y_init`, `y_{T+1} = y_term`)."""
function _pf_period_states(x::AbstractVector, t::Int, n::Int, Tp::Int, y_init, y_term=y_init)
    y_t = view(x, (t - 1) * n + 1:t * n)
    y_lag = t == 1 ? y_init : view(x, (t - 2) * n + 1:(t - 1) * n)
    y_lead = t == Tp ? y_term : view(x, t * n + 1:(t + 1) * n)
    return y_t, y_lag, y_lead
end

function _pf_eval_eqs!(F::AbstractVector, spec::_CompiledSpec, y_t, y_lag, y_lead, ε_t, θ)
    return _eval_spec_residuals!(F, spec, y_t, y_lag, y_lead, ε_t, θ)
end

function _pf_residual_at!(F::AbstractVector, x::AbstractVector, t::Int, n::Int, Tp::Int,
                          y_init, y_term, θ, spec::_CompiledSpec, shocks::AbstractMatrix)
    y_t, y_lag, y_lead = _pf_period_states(x, t, n, Tp, y_init, y_term)
    ε_t = view(shocks, t, :)
    off = (t - 1) * n
    _eval_spec_residuals!(view(F, (off + 1):(off + n)), spec, y_t, y_lag, y_lead, ε_t, θ)
    return nothing
end

# Backwards-compatible 9-arg helper (y_init == y_term == y_ss)
_pf_residual_at!(F::AbstractVector, x::AbstractVector, t::Int, n::Int, Tp::Int,
                 y_ss, θ, spec::_CompiledSpec, shocks::AbstractMatrix) =
    _pf_residual_at!(F, x, t, n, Tp, y_ss, y_ss, θ, spec, shocks)

"""
    _pf_residual_packed!(F, x, spec, shocks, T_periods; y_init=spec.steady_state,
                         y_term=spec.steady_state, shocks_eff=nothing)

Stacked residual using views into `x` (no per-period n-vector copies). Dispatches
directly to `ce.kernel` (1 tape pass per period instead of `n` closures) whenever
`spec.compiled isa CompiledEconomy` (#1057). Threads over `t` when `Threads.nthreads() > 1`.
"""
function _pf_residual_packed!(F::AbstractVector, x::AbstractVector, spec::_CompiledSpec{T},
                              shocks::AbstractMatrix, Tp::Int;
                              y_init=spec.steady_state,
                              y_term=spec.steady_state,
                              shocks_eff=nothing) where {T}
    n = spec.n_endog
    if _can_use_compiled_kernel(spec)
        ce = spec.compiled::CompiledEconomy
        kernel = ce.kernel
        θ_full = _spec_theta_full(spec, ce)
        sh_eff = shocks_eff === nothing ? _pf_effective_shocks(spec, shocks) : shocks_eff
        _parallel_for(Tp; threaded=_pf_use_threads(Tp)) do t
            y_t, y_lag, y_lead = _pf_period_states(x, t, n, Tp, y_init, y_term)
            ε_t = view(sh_eff, t, :)
            off = (t - 1) * n
            residual!(view(F, (off + 1):(off + n)), kernel, y_t, y_lag, y_lead, ε_t, θ_full)
        end
        return nothing
    end
    θ = spec.param_values
    _parallel_for(Tp; threaded=_pf_use_threads(Tp)) do t
        _pf_residual_at!(F, x, t, n, Tp, y_init, y_term, θ, spec, shocks)
    end
    return nothing
end

"""
    _pf_residual!(F, x, spec, shocks, T_periods; y_init=spec.steady_state, y_term=spec.steady_state)

Evaluate the stacked residual vector in-place.
"""
function _pf_residual!(F::AbstractVector, x::AbstractVector, spec::_CompiledSpec,
                       shocks::AbstractMatrix, Tp::Int;
                       y_init=spec.steady_state, y_term=spec.steady_state)
    _pf_residual_packed!(F, x, spec, shocks, Tp; y_init=y_init, y_term=y_term)
end

# =============================================================================
# Structural sparsity, coloring, cached CSC & sparse-LU / Block-Thomas cache (#1057)
# =============================================================================

"""Per-thread workspace for colored finite differences of one intra-period block."""
struct _PFThreadWS{T}
    y_plus::Memory{T}
    y_minus::Memory{T}
    F_plus::Memory{T}
    F_minus::Memory{T}
    h::Memory{T}
end

function _pf_thread_ws(n::Int, ::Type{T}) where {T}
    _PFThreadWS{T}(
        fill!(Memory{T}(undef, n), zero(T)),
        fill!(Memory{T}(undef, n), zero(T)),
        fill!(Memory{T}(undef, n), zero(T)),
        fill!(Memory{T}(undef, n), zero(T)),
        fill!(Memory{T}(undef, n), zero(T)),
    )
end

"""
Cached PF Jacobian: intra-period sparsity + coloring, one CSC pattern, compiled `TapeKernel`
AD metadata, lazy Block-Thomas workspaces (allocated only for small/dense models), and
SuiteSparse LU symbolic-factorization reuse for large sparse models (#1057).
"""
struct _PFJacCache{T}
    n::Int
    Tp::Int
    use_sparse_lu::Bool
    use_kernel_ad::Bool
    ce::Union{Nothing,CompiledEconomy}
    θ_full::Vector{T}
    pat_lag::BitMatrix
    pat_t::BitMatrix
    pat_lead::BitMatrix
    colors_lag::Vector{Vector{Int}}
    colors_t::Vector{Vector{Int}}
    colors_lead::Vector{Vector{Int}}
    colors_joint::Vector{Int}
    n_colors_joint::Int
    rows_lag::Vector{Vector{Int}}
    rows_t::Vector{Vector{Int}}
    rows_lead::Vector{Vector{Int}}
    J::SparseMatrixCSC{T,Int}
    # Per-period disjoint CSC entry list `(nz_idx, row_i, col_j, slot)` for zero-dense-block scatter
    period_csc::Vector{Vector{Tuple{Int,Int,Int,Int}}}
    A_blocks::Vector{Matrix{T}}
    B_blocks::Vector{Matrix{T}}
    C_blocks::Vector{Matrix{T}}
    Y_blocks::Vector{Matrix{T}}
    d_blocks::Vector{Vector{T}}
    Lwork::Matrix{T}
    W::Matrix{T}
    vtmp::Vector{T}
    workspaces::Vector{_PFThreadWS{T}}
    csc_valid::Base.RefValue{Bool}
    lu_factor::Base.RefValue{Any}
end

"""
    _PFStackedJac{T}

Block-tridiagonal stacked Jacobian. `ldiv!` runs Block-Thomas for small/dense models
(scattering into `J` lazily only on fallback) or cached SuiteSparse UMFPACK sparse LU
for large sparse models (`n ≥ 40`; #1057).
"""
struct _PFStackedJac{T} <: AbstractMatrix{T}
    J::SparseMatrixCSC{T,Int}
    cache::_PFJacCache{T}
end

Base.size(A::_PFStackedJac) = size(A.J)
Base.getindex(A::_PFStackedJac, i::Integer, j::Integer) = A.J[i, j]
Base.eltype(::Type{_PFStackedJac{T}}) where {T} = T
Base.similar(A::_PFStackedJac{T}) where {T} = _PFStackedJac{T}(similar(A.J), A.cache)
Base.similar(A::_PFStackedJac, ::Type{S}) where {S} = _PFStackedJac{S}(similar(A.J, S), A.cache)
Base.zero(A::_PFStackedJac{T}) where {T} = _PFStackedJac{T}(zero(A.J), A.cache)
function Base.copy(A::_PFStackedJac)
    throw(ArgumentError(
        "PFStackedJac does not support algorithm-side copies; pass algorithm= " *
        "to use the plain sparse matrix path"))
end
function Base.fill!(A::_PFStackedJac, x)
    fill!(A.J, x)
    return A
end

function _pf_sparse_lu_solve!(u::AbstractVector{T}, J::SparseMatrixCSC{T,Int},
                              cache::_PFJacCache{T}, b::AbstractVector) where {T}
    if T === Float64
        F_prev = cache.lu_factor[]
        F = if F_prev === nothing
            F0 = lu(J; check=false)
            issuccess(F0) && (cache.lu_factor[] = F0)
            F0
        else
            F1 = try
                lu!(F_prev, J; check=false)
            catch
                lu(J; check=false)
            end
            if !issuccess(F1)
                F1 = lu(J; check=false)
                issuccess(F1) && (cache.lu_factor[] = F1)
            end
            F1
        end
        if issuccess(F)
            ldiv!(u, F, b)
            return u
        end
    end
    u .= J \ b
    return u
end

function LinearAlgebra.ldiv!(u::AbstractVector, A::_PFStackedJac, b::AbstractVector)
    if A.cache.use_sparse_lu
        return _pf_sparse_lu_solve!(u, A.J, A.cache, b)
    end
    if !_pf_bt_solve!(u, A.cache, b)
        if !A.cache.csc_valid[]
            _pf_scatter_blocks!(A.J, A.cache)
            A.cache.csc_valid[] = true
        end
        _pf_sparse_lu_solve!(u, A.J, A.cache, b)
    end
    return u
end

function LinearAlgebra.ldiv!(A::_PFStackedJac, b::AbstractVector)
    tmp = copy(b)
    ldiv!(b, A, tmp)
    return b
end

function Base.:(\)(A::_PFStackedJac, b::AbstractVector)
    u = similar(b, promote_type(eltype(A), eltype(b)))
    ldiv!(u, A, b)
    return u
end

"""Greedy column coloring: columns sharing a color have disjoint row supports."""
function _pf_greedy_color(pat::AbstractMatrix{Bool})
    n = size(pat, 2)
    n_rows = size(pat, 1)
    color = zeros(Int, n)
    ncolors = 0
    forbidden = falses(n)
    @inbounds for j in 1:n
        has_nz = false
        for i in 1:n_rows
            if pat[i, j]
                has_nz = true
                break
            end
        end
        has_nz || continue
        fill!(forbidden, false)
        for i in 1:n_rows
            pat[i, j] || continue
            for k in 1:j-1
                c = color[k]
                if c > 0 && pat[i, k]
                    forbidden[c] = true
                end
            end
        end
        c = 1
        while c <= ncolors && forbidden[c]
            c += 1
        end
        if c > ncolors
            ncolors = c
        end
        color[j] = c
    end
    groups = [Int[] for _ in 1:ncolors]
    @inbounds for j in 1:n
        color[j] == 0 && continue
        push!(groups[color[j]], j)
    end
    return groups
end

function _pf_pattern_rows(pat::AbstractMatrix{Bool})
    n = size(pat, 2)
    rows = [Int[] for _ in 1:n]
    @inbounds for j in 1:n, i in 1:size(pat, 1)
        pat[i, j] && push!(rows[j], i)
    end
    return rows
end

function _pf_mark_pattern!(pat::AbstractMatrix{Bool}, F0::AbstractVector{T},
                           F1::AbstractVector{T}, j::Int) where {T}
    @inbounds for i in eachindex(F0)
        thresh = max(T(1e-12), T(1e-10) * (abs(F0[i]) + abs(F1[i])))
        if abs(F1[i] - F0[i]) > thresh
            pat[i, j] = true
        end
    end
    return nothing
end

"""
    _pf_detect_sparsity(spec::_CompiledSpec) -> (pat_lag, pat_t, pat_lead)

Return intra-period sparsity patterns of `(∂F/∂y_{t-1}, ∂F/∂y_t, ∂F/∂y_{t+1})`.
Uses exact compile-time `ce.sparsity` with zero numeric probes when `spec.compiled isa CompiledEconomy`
(#1057); falls back to multi-probe numeric detection for hand-built specs.
"""
function _pf_detect_sparsity(spec::_CompiledSpec{T}) where {T}
    if _can_use_compiled_kernel(spec)
        sp = (spec.compiled::CompiledEconomy).sparsity
        return (copy(sp.S_lag), copy(sp.S_cur), copy(sp.S_lead))
    end

    n = spec.n_endog
    n_ε = spec.n_exog
    θ = spec.param_values
    y_ss = spec.steady_state
    if length(y_ss) != n
        y_ss = zeros(T, n)
    end

    probes = Vector{Vector{T}}()
    push!(probes, copy(y_ss))
    y2 = similar(y_ss)
    @inbounds for i in 1:n
        y2[i] = y_ss[i] + T(0.1) * (one(T) + abs(y_ss[i]))
    end
    push!(probes, y2)
    y3 = similar(y_ss)
    @inbounds for i in 1:n
        y3[i] = y_ss[i] + T(0.07) * (iseven(i) ? one(T) : -one(T)) * (one(T) + abs(y_ss[i]))
    end
    push!(probes, y3)
    y4 = similar(y_ss)
    @inbounds for i in 1:n
        y4[i] = y_ss[i] + T(0.5) * (one(T) + abs(y_ss[i]))
    end
    push!(probes, y4)
    y5 = similar(y_ss)
    @inbounds for i in 1:n
        y5[i] = y_ss[i] - T(0.5) * (one(T) + abs(y_ss[i]))
    end
    push!(probes, y5)

    ε_probes = (zeros(T, n_ε), n_ε == 0 ? zeros(T, 0) : fill(T(0.1), n_ε))

    pat_lag = falses(n, n)
    pat_t = falses(n, n)
    pat_lead = falses(n, n)
    F0 = zeros(T, n)
    F1 = zeros(T, n)
    y_work = zeros(T, n)

    for y_p in probes, ε_p in ε_probes
        try
            _pf_eval_eqs!(F0, spec, y_p, y_p, y_p, ε_p, θ)
        catch
            fill!(pat_t, true)
            fill!(pat_lag, true)
            fill!(pat_lead, true)
            @goto done_probes
        end
        for j in 1:n
            h = max(T(1e-6), T(1e-4) * (one(T) + abs(y_p[j])))
            copyto!(y_work, y_p)
            y_work[j] += h
            try
                _pf_eval_eqs!(F1, spec, y_work, y_p, y_p, ε_p, θ)
                _pf_mark_pattern!(pat_t, F0, F1, j)
            catch
                pat_t[:, j] .= true
            end
            copyto!(y_work, y_p)
            y_work[j] += h
            try
                _pf_eval_eqs!(F1, spec, y_p, y_work, y_p, ε_p, θ)
                _pf_mark_pattern!(pat_lag, F0, F1, j)
            catch
                pat_lag[:, j] .= true
            end
            copyto!(y_work, y_p)
            y_work[j] += h
            try
                _pf_eval_eqs!(F1, spec, y_p, y_p, y_work, ε_p, θ)
                _pf_mark_pattern!(pat_lead, F0, F1, j)
            catch
                pat_lead[:, j] .= true
            end
        end
    end
    @label done_probes

    if !any(pat_t) && !any(pat_lag) && !any(pat_lead)
        fill!(pat_t, true)
        fill!(pat_lag, true)
        fill!(pat_lead, true)
    end
    return pat_lag, pat_t, pat_lead
end

function _pf_build_csc_pattern(n::Int, Tp::Int, pat_lag, pat_t, pat_lead, ::Type{T}) where {T}
    N = Tp * n
    rows = Int[]
    cols = Int[]
    sizehint!(rows, 3 * Tp * n)
    sizehint!(cols, 3 * Tp * n)
    for t in 1:Tp
        row_off = (t - 1) * n
        col_off = (t - 1) * n
        @inbounds for j in 1:n, i in 1:n
            if pat_t[i, j]
                push!(rows, row_off + i)
                push!(cols, col_off + j)
            end
        end
        if t >= 2
            col_off_lag = (t - 2) * n
            @inbounds for j in 1:n, i in 1:n
                if pat_lag[i, j]
                    push!(rows, row_off + i)
                    push!(cols, col_off_lag + j)
                end
            end
        end
        if t <= Tp - 1
            col_off_lead = t * n
            @inbounds for j in 1:n, i in 1:n
                if pat_lead[i, j]
                    push!(rows, row_off + i)
                    push!(cols, col_off_lead + j)
                end
            end
        end
    end
    return sparse(rows, cols, ones(T, length(rows)), N, N)
end

function _pf_index_period_csc(J::SparseMatrixCSC{T,Int}, n::Int, Tp::Int) where {T}
    per = [Tuple{Int,Int,Int,Int}[] for _ in 1:Tp]
    rv = rowvals(J)
    @inbounds for col in 1:size(J, 2)
        t_col = (col - 1) ÷ n + 1
        j = (col - 1) % n + 1
        for p in nzrange(J, col)
            row = rv[p]
            t_row = (row - 1) ÷ n + 1
            i = (row - 1) % n + 1
            Δt = t_row - t_col
            slot = Δt == 1 ? 1 : (Δt == 0 ? 2 : 3)  # 1=lag, 2=cur, 3=lead
            push!(per[t_row], (p, i, j, slot))
        end
    end
    return per
end

function _pf_make_cache(spec::_CompiledSpec{T}, Tp::Int; sparsity::Symbol=:auto) where {T}
    n = spec.n_endog
    if sparsity === :dense
        pat_lag = trues(n, n)
        pat_t = trues(n, n)
        pat_lead = trues(n, n)
    else
        pat_lag, pat_t, pat_lead = _pf_detect_sparsity(spec)
    end

    use_kernel_ad = _can_use_compiled_kernel(spec)
    ce = use_kernel_ad ? spec.compiled::CompiledEconomy : nothing
    θ_full = use_kernel_ad ? _spec_theta_full(spec, ce) : T[]
    colors_joint, n_colors_joint = use_kernel_ad ?
        _greedy_column_coloring(hcat(pat_lag, pat_t, pat_lead)) : (Int[], 0)

    nnz_intra = count(pat_lag) + count(pat_t) + count(pat_lead)
    intra_density = n == 0 ? 1.0 : nnz_intra / (3.0 * n * n)
    use_sparse_lu = (sparsity !== :dense) && (n >= 40) && (intra_density <= 0.15)

    colors_lag = use_kernel_ad ? Vector{Int}[] : _pf_greedy_color(pat_lag)
    colors_t = use_kernel_ad ? Vector{Int}[] : _pf_greedy_color(pat_t)
    colors_lead = use_kernel_ad ? Vector{Int}[] : _pf_greedy_color(pat_lead)
    rows_lag = _pf_pattern_rows(pat_lag)
    rows_t = _pf_pattern_rows(pat_t)
    rows_lead = _pf_pattern_rows(pat_lead)

    J = _pf_build_csc_pattern(n, Tp, pat_lag, pat_t, pat_lead, T)
    period_csc = use_sparse_lu ? _pf_index_period_csc(J, n, Tp) : Vector{Tuple{Int,Int,Int,Int}}[]

    # Skip allocating 4 * Tp dense n×n Block-Thomas matrices on large sparse models (#1057)
    A_blocks = use_sparse_lu ? Matrix{T}[] : [zeros(T, n, n) for _ in 1:Tp]
    B_blocks = use_sparse_lu ? Matrix{T}[] : [zeros(T, n, n) for _ in 1:Tp]
    C_blocks = use_sparse_lu ? Matrix{T}[] : [zeros(T, n, n) for _ in 1:Tp]
    Y_blocks = use_sparse_lu ? Matrix{T}[] : [zeros(T, n, n) for _ in 1:Tp]
    d_blocks = use_sparse_lu ? Vector{T}[] : [zeros(T, n) for _ in 1:Tp]
    Lwork = use_sparse_lu ? zeros(T, 0, 0) : zeros(T, n, n)
    W = use_sparse_lu ? zeros(T, 0, 0) : zeros(T, n, n)
    vtmp = use_sparse_lu ? zeros(T, 0) : zeros(T, n)

    nth = _should_thread(_pf_use_threads(Tp)) ? max(1, Threads.nthreads()) : 1
    workspaces = (use_kernel_ad && use_sparse_lu) ? _PFThreadWS{T}[] : [_pf_thread_ws(n, T) for _ in 1:nth]

    _PFJacCache{T}(
        n, Tp, use_sparse_lu, use_kernel_ad, ce, θ_full,
        pat_lag, pat_t, pat_lead,
        colors_lag, colors_t, colors_lead,
        colors_joint, n_colors_joint,
        rows_lag, rows_t, rows_lead,
        J, period_csc,
        A_blocks, B_blocks, C_blocks, Y_blocks, d_blocks,
        Lwork, W, vtmp, workspaces,
        Ref(false), Ref{Any}(nothing),
    )
end

# =============================================================================
# Compiled colored AD + FD fallback + direct CSC / block fill (#1057)
# =============================================================================

function _pf_eval_period_ad(cache::_PFJacCache{T}, t::Int, y_t, y_lag, y_lead, ε_eff) where {T}
    n = cache.n
    Tp = cache.Tp
    n_col = cache.n_colors_joint
    kernel = (cache.ce::CompiledEconomy).kernel
    θ_full = cache.θ_full
    c_lag = view(cache.colors_joint, 1:n)
    c_cur = view(cache.colors_joint, (n + 1):(2n))
    c_lead = view(cache.colors_joint, (2n + 1):(3n))

    return ForwardDiff.jacobian(zeros(T, n_col)) do dv
        D = eltype(dv)
        yl = Vector{D}(undef, n)
        yc = Vector{D}(undef, n)
        yf = Vector{D}(undef, n)
        @inbounds for j in 1:n
            cl = (t > 1)  ? c_lag[j]  : 0
            cc = c_cur[j]
            cf = (t < Tp) ? c_lead[j] : 0
            yl[j] = cl == 0 ? D(y_lag[j])  : y_lag[j]  + dv[cl]
            yc[j] = cc == 0 ? D(y_t[j])    : y_t[j]    + dv[cc]
            yf[j] = cf == 0 ? D(y_lead[j]) : y_lead[j] + dv[cf]
        end
        residual(kernel, yc, yl, yf, ε_eff, θ_full)
    end
end

function _pf_color_fd!(Jblock::AbstractMatrix{T}, groups, rows_of,
                       y_slot, y_t, y_lag, y_lead, ε_t, spec::_CompiledSpec, θ, ws::_PFThreadWS{T},
                       which::Symbol) where {T}
    fill!(Jblock, zero(T))
    isempty(groups) && return nothing
    @inbounds for group in groups
        copyto!(ws.y_plus, y_slot)
        copyto!(ws.y_minus, y_slot)
        for (k, j) in enumerate(group)
            hj = _pf_fd_step(y_slot[j])
            ws.h[k] = hj
            ws.y_plus[j] += hj
            ws.y_minus[j] -= hj
        end
        if which === :t
            _pf_eval_eqs!(ws.F_plus, spec, ws.y_plus, y_lag, y_lead, ε_t, θ)
            _pf_eval_eqs!(ws.F_minus, spec, ws.y_minus, y_lag, y_lead, ε_t, θ)
        elseif which === :lag
            _pf_eval_eqs!(ws.F_plus, spec, y_t, ws.y_plus, y_lead, ε_t, θ)
            _pf_eval_eqs!(ws.F_minus, spec, y_t, ws.y_minus, y_lead, ε_t, θ)
        else
            _pf_eval_eqs!(ws.F_plus, spec, y_t, y_lag, ws.y_plus, ε_t, θ)
            _pf_eval_eqs!(ws.F_minus, spec, y_t, y_lag, ws.y_minus, ε_t, θ)
        end
        for (k, j) in enumerate(group)
            inv2h = inv(2 * ws.h[k])
            for i in rows_of[j]
                Jblock[i, j] = (ws.F_plus[i] - ws.F_minus[i]) * inv2h
            end
        end
    end
    return nothing
end

function _pf_period_blocks!(cache::_PFJacCache{T}, x::AbstractVector, t::Int,
                            spec::_CompiledSpec{T}, shocks::AbstractMatrix,
                            ws::_PFThreadWS{T}, y_init, y_term, shocks_eff) where {T}
    n = cache.n
    Tp = cache.Tp
    y_t, y_lag, y_lead = _pf_period_states(x, t, n, Tp, y_init, y_term)

    if cache.use_kernel_ad && cache.n_colors_joint > 0
        ε_eff = view(shocks_eff, t, :)
        ad_ok = false
        try
            J_comp = _pf_eval_period_ad(cache, t, y_t, y_lag, y_lead, ε_eff)
            if all(isfinite, J_comp)
                A_t = cache.A_blocks[t]
                B_t = cache.B_blocks[t]
                C_t = cache.C_blocks[t]
                fill!(A_t, zero(T))
                fill!(B_t, zero(T))
                fill!(C_t, zero(T))
                c_lag = view(cache.colors_joint, 1:n)
                c_cur = view(cache.colors_joint, (n + 1):(2n))
                c_lead = view(cache.colors_joint, (2n + 1):(3n))
                @inbounds for j in 1:n
                    cc = c_cur[j]
                    if cc > 0
                        for i in cache.rows_t[j]
                            A_t[i, j] = T(J_comp[i, cc])
                        end
                    end
                    if t >= 2
                        cl = c_lag[j]
                        if cl > 0
                            for i in cache.rows_lag[j]
                                B_t[i, j] = T(J_comp[i, cl])
                            end
                        end
                    end
                    if t <= Tp - 1
                        cf = c_lead[j]
                        if cf > 0
                            for i in cache.rows_lead[j]
                                C_t[i, j] = T(J_comp[i, cf])
                            end
                        end
                    end
                end
                ad_ok = true
            end
        catch e
            (e isa DomainError || e isa InexactError || e isa MethodError) || rethrow(e)
        end
        ad_ok && return nothing
    end

    θ = spec.param_values
    ε_t = view(shocks, t, :)
    cl_g = isempty(cache.colors_lag) ? _pf_greedy_color(cache.pat_lag) : cache.colors_lag
    ct_g = isempty(cache.colors_t) ? _pf_greedy_color(cache.pat_t) : cache.colors_t
    cf_g = isempty(cache.colors_lead) ? _pf_greedy_color(cache.pat_lead) : cache.colors_lead

    _pf_color_fd!(cache.A_blocks[t], ct_g, cache.rows_t,
                  y_t, y_t, y_lag, y_lead, ε_t, spec, θ, ws, :t)
    if t >= 2
        _pf_color_fd!(cache.B_blocks[t], cl_g, cache.rows_lag,
                      y_lag, y_t, y_lag, y_lead, ε_t, spec, θ, ws, :lag)
    else
        fill!(cache.B_blocks[t], zero(T))
    end
    if t <= Tp - 1
        _pf_color_fd!(cache.C_blocks[t], cf_g, cache.rows_lead,
                      y_lead, y_t, y_lag, y_lead, ε_t, spec, θ, ws, :lead)
    else
        fill!(cache.C_blocks[t], zero(T))
    end
    return nothing
end

function _pf_compute_blocks!(cache::_PFJacCache{T}, x::AbstractVector, spec::_CompiledSpec{T},
                             shocks::AbstractMatrix, Tp::Int;
                             y_init=spec.steady_state, y_term=spec.steady_state,
                             shocks_eff=nothing) where {T}
    sh_eff = shocks_eff === nothing ? _pf_effective_shocks(spec, shocks) : shocks_eff
    _parallel_for_worksteal(Tp; n_workers=max(1, length(cache.workspaces)),
                            threaded=_pf_use_threads(Tp)) do t, w
        _pf_period_blocks!(cache, x, t, spec, shocks, cache.workspaces[w], y_init, y_term, sh_eff)
    end
    cache.csc_valid[] = false
    return nothing
end

"""Direct parallel fill into `J.nzval` for large sparse models (zero dense `n × n` blocks; #1057)."""
function _pf_fill_csc_direct!(J::SparseMatrixCSC{T,Int}, cache::_PFJacCache{T},
                              x::AbstractVector, spec::_CompiledSpec{T},
                              shocks::AbstractMatrix, Tp::Int,
                              y_init, y_term, shocks_eff) where {T}
    n = cache.n
    nz = nonzeros(J)
    fill!(nz, zero(T))

    if cache.use_kernel_ad && cache.n_colors_joint > 0
        c_joint = cache.colors_joint
        per_csc = cache.period_csc
        _parallel_for(Tp; threaded=_pf_use_threads(Tp)) do t
            entries = per_csc[t]
            isempty(entries) && return nothing
            y_t, y_lag, y_lead = _pf_period_states(x, t, n, Tp, y_init, y_term)
            ε_eff = view(shocks_eff, t, :)
            J_comp = _pf_eval_period_ad(cache, t, y_t, y_lag, y_lead, ε_eff)
            @inbounds for (p, i, j, slot) in entries
                c = c_joint[(slot - 1) * n + j]
                c > 0 && (nz[p] = T(J_comp[i, c]))
            end
        end
        cache.csc_valid[] = true
        return J
    end

    # FD fallback for large non-IR specs
    θ = spec.param_values
    per_csc = cache.period_csc
    nw = max(1, length(cache.workspaces))
    ws_list = isempty(cache.workspaces) ? [_pf_thread_ws(n, T) for _ in 1:nw] : cache.workspaces
    _parallel_for_worksteal(Tp; n_workers=nw, threaded=_pf_use_threads(Tp)) do t, w
        entries = per_csc[t]
        isempty(entries) && return nothing
        ws = ws_list[w]
        y_t, y_lag, y_lead = _pf_period_states(x, t, n, Tp, y_init, y_term)
        ε_t = view(shocks, t, :)
        A_t = zeros(T, n, n)
        B_t = t >= 2 ? zeros(T, n, n) : zeros(T, 0, 0)
        C_t = t <= Tp - 1 ? zeros(T, n, n) : zeros(T, 0, 0)
        _pf_color_fd!(A_t, cache.colors_t, cache.rows_t, y_t, y_t, y_lag, y_lead, ε_t, spec, θ, ws, :t)
        t >= 2 && _pf_color_fd!(B_t, cache.colors_lag, cache.rows_lag, y_lag, y_t, y_lag, y_lead, ε_t, spec, θ, ws, :lag)
        t <= Tp - 1 && _pf_color_fd!(C_t, cache.colors_lead, cache.rows_lead, y_lead, y_t, y_lag, y_lead, ε_t, spec, θ, ws, :lead)
        @inbounds for (p, i, j, slot) in entries
            nz[p] = slot == 1 ? B_t[i, j] : (slot == 2 ? A_t[i, j] : C_t[i, j])
        end
    end
    cache.csc_valid[] = true
    return J
end

function _pf_scatter_blocks!(J::SparseMatrixCSC{T}, cache::_PFJacCache{T}) where {T}
    n = cache.n
    nz = nonzeros(J)
    rv = rowvals(J)
    fill!(nz, zero(T))
    @inbounds for col in 1:size(J, 2)
        t_col = (col - 1) ÷ n + 1
        j = (col - 1) % n + 1
        for p in nzrange(J, col)
            row = rv[p]
            t_row = (row - 1) ÷ n + 1
            i = (row - 1) % n + 1
            Δt = t_row - t_col
            if Δt == 0
                nz[p] = cache.A_blocks[t_row][i, j]
            elseif Δt == 1
                nz[p] = cache.B_blocks[t_row][i, j]
            elseif Δt == -1
                nz[p] = cache.C_blocks[t_row][i, j]
            end
        end
    end
    return nothing
end

function _pf_assemble_jacobian!(J::SparseMatrixCSC, x::AbstractVector, spec::_CompiledSpec,
                                shocks::AbstractMatrix, Tp::Int, cache::_PFJacCache;
                                y_init=spec.steady_state, y_term=spec.steady_state,
                                shocks_eff=nothing)
    sh_eff = shocks_eff === nothing ? _pf_effective_shocks(spec, shocks) : shocks_eff
    if cache.use_sparse_lu
        return _pf_fill_csc_direct!(J, cache, x, spec, shocks, Tp, y_init, y_term, sh_eff)
    end
    _pf_compute_blocks!(cache, x, spec, shocks, Tp; y_init=y_init, y_term=y_term, shocks_eff=sh_eff)
    _pf_scatter_blocks!(J, cache)
    cache.csc_valid[] = true
    return J
end

function _pf_assemble_jacobian!(J::_PFStackedJac, x::AbstractVector, spec::_CompiledSpec,
                                shocks::AbstractMatrix, Tp::Int, cache::_PFJacCache;
                                y_init=spec.steady_state, y_term=spec.steady_state,
                                shocks_eff=nothing)
    sh_eff = shocks_eff === nothing ? _pf_effective_shocks(spec, shocks) : shocks_eff
    if cache.use_sparse_lu
        _pf_fill_csc_direct!(J.J, cache, x, spec, shocks, Tp, y_init, y_term, sh_eff)
        return J
    end
    # Block-Thomas path: skip redundant CSC scatter unless _pf_bt_solve! falls back (#1057)
    _pf_compute_blocks!(cache, x, spec, shocks, Tp; y_init=y_init, y_term=y_term, shocks_eff=sh_eff)
    return J
end

# =============================================================================
# Block-tridiagonal Thomas solve  (J u = b)
# =============================================================================

"""
    _pf_bt_solve!(u, cache, b) → Bool

Block Thomas algorithm on the `T` n×n blocks stored in `cache`. Returns `false`
if `cache` is in direct sparse-LU mode or a diagonal block is singular (caller falls
back to sparse LU).
"""
function _pf_bt_solve!(u::AbstractVector{T}, cache::_PFJacCache{T},
                       b::AbstractVector) where {T}
    cache.use_sparse_lu && return false
    n = cache.n
    Tp = cache.Tp
    A = cache.A_blocks
    B = cache.B_blocks
    C = cache.C_blocks
    Y = cache.Y_blocks
    d = cache.d_blocks
    Lwork = cache.Lwork
    W = cache.W
    vtmp = cache.vtmp

    try
        copyto!(Lwork, A[1])
        F1 = lu(Lwork)
        copyto!(d[1], 1, b, 1, n)
        ldiv!(F1, d[1])
        if Tp > 1
            copyto!(Y[1], C[1])
            ldiv!(F1, Y[1])
        end
        for t in 2:Tp
            mul!(W, B[t], Y[t - 1])
            copyto!(Lwork, A[t])
            Lwork .-= W
            Ft = lu(Lwork)
            mul!(d[t], B[t], d[t - 1])
            off = (t - 1) * n
            @inbounds for i in 1:n
                d[t][i] = b[off + i] - d[t][i]
            end
            ldiv!(Ft, d[t])
            if t < Tp
                copyto!(Y[t], C[t])
                ldiv!(Ft, Y[t])
            end
        end
        copyto!(u, (Tp - 1) * n + 1, d[Tp], 1, n)
        for t in (Tp - 1):-1:1
            mul!(vtmp, Y[t], view(u, t * n + 1:(t + 1) * n))
            off = (t - 1) * n
            @inbounds for i in 1:n
                u[off + i] = d[t][i] - vtmp[i]
            end
        end
        return true
    catch err
        (err isa SingularException || err isa LinearAlgebra.LAPACKException) || rethrow()
        return false
    end
end

# =============================================================================
# Block-tridiagonal sparse Jacobian
# =============================================================================

"""
    _pf_jacobian(x, spec, shocks, T_periods; y_init=spec.steady_state, y_term=spec.steady_state) → SparseMatrixCSC

Build the block-tridiagonal sparse Jacobian of the stacked system.
"""
function _pf_jacobian(x::AbstractVector{FT}, spec::_CompiledSpec{FT},
                      shocks::AbstractMatrix{FT}, Tp::Int;
                      y_init=spec.steady_state, y_term=spec.steady_state) where {FT}
    cache = _pf_make_cache(spec, Tp)
    _pf_assemble_jacobian!(cache.J, x, spec, shocks, Tp, cache; y_init=y_init, y_term=y_term)
    return cache.J
end
