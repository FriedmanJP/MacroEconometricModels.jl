# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Numerical steady-state computation for DSGE models via built-in pure-Julia
Powell Dogleg Trust-Region (with optional NonlinearSolve.jl extension).
"""

"""Max-abs steady-state residual tolerance ‖F(y_ss)‖∞ (shared by the numerical/Optim/NLopt paths)."""
const SS_RESIDUAL_TOL = 1e-6

"""
    _ss_residual_norm(spec, y_ss) -> (resnorm, bad_indices)

Evaluate the steady-state residual `F[i] = f_i(y_ss, y_ss, y_ss, 0, θ)` and return the max-abs
norm `‖F‖∞` together with the indices of equations whose residual exceeds `SS_RESIDUAL_TOL`.
"""
function _ss_residual_norm(spec::_CompiledSpec{T}, y_ss::AbstractVector{T}) where {T<:AbstractFloat}
    θ = spec.param_values
    ε0 = zeros(T, spec.n_exog)
    res = T[abs(T(spec.residual_fns[i](y_ss, y_ss, y_ss, ε0, θ))) for i in eachindex(spec.residual_fns)]
    resnorm = isempty(res) ? zero(T) : maximum(res)
    (resnorm, findall(r -> r > T(SS_RESIDUAL_TOL), res))
end

"""
    compute_steady_state(spec::_CompiledSpec{T}; initial_guess=nothing, method=:auto,
                          ss_fn=nothing, constraints=DSGEConstraint[],
                          solver=nothing, algorithm=nothing)

Compute the deterministic steady state: f(y_ss, y_ss, y_ss, 0, θ) = 0.

Returns a new `_CompiledSpec` with the `steady_state` field filled for
representative-agent residuals. Specs with a known agent kind dispatch to the
family stationary solver (`HASteadyState`, `DCEGMSolution`,
`LifeCycleSteadyState`, `CTSteadyState` / `CTTwoAssetGE`).

# Keyword Arguments
- `initial_guess::Union{Nothing,AbstractVector}=nothing`: starting point for representative-agent steady-state search (defaults to ones when `nothing`).
- `method::Symbol=:auto`: steady-state solution strategy (`:auto` for pure-Julia Dogleg trust-region or `:analytical`).
- `ss_fn::Union{Nothing,Function}=nothing`: analytical steady-state callback `θ -> y_ss::Vector` used with `method=:analytical`.
- `constraints::Vector=DSGEConstraint[]`: variable bounds and nonlinear inequalities.
- `solver::Union{Nothing,Symbol}=nothing`: `:native` (default pure-Julia Dogleg-TR; escalates to Fminbox on binding box bounds), `:optim` (Fminbox), `:nlopt` (SLSQP), `:madnlp` (built-in sparse IPM, default for nonlinear inequalities), or optional weakdeps `:nonlinearsolve` / `:ipopt` (NLP) / `:path` (MCP); auto-detected if `nothing`.
- `algorithm=nothing`: optional algorithm passed to chosen backend (passing a SciML `NonlinearSolve` algorithm routes to the optional `NonlinearSolve` extension).
- `linear_solver=nothing`: optional linear solver passed to the nonlinear steady-state backend.
"""
function compute_steady_state(spec::_CompiledSpec{T};
        initial_guess::Union{Nothing,AbstractVector}=nothing,
        method::Symbol=:auto,
        ss_fn::Union{Nothing,Function}=nothing,
        constraints::Vector=DSGEConstraint[],
        solver::Union{Nothing,Symbol}=nothing,
        algorithm=nothing,
        linear_solver=nothing,
        kwargs...) where {T<:AbstractFloat}
    if _spec_has_household(spec)
        initial_guess !== nothing && throw(ArgumentError(
            "compute_steady_state: initial_guess is for residual-based RA models, not household-agent specs"))
        ss_fn !== nothing && throw(ArgumentError(
            "compute_steady_state: ss_fn is for residual-based RA models, not household-agent specs"))
        !isempty(constraints) && throw(ArgumentError(
            "compute_steady_state: constraints are for residual-based RA models, not household-agent specs"))
        solver !== nothing && throw(ArgumentError(
            "compute_steady_state: solver is for residual-based RA models, not household-agent specs"))
        algorithm !== nothing && throw(ArgumentError(
            "compute_steady_state: algorithm is for residual-based RA models, not household-agent specs"))
        length(spec.agents) > 1 && throw(ArgumentError(
            "compute_steady_state: multiple agent populations (" *
            join(string.(keys(spec.agents)), ", ") *
            ") are not supported directly; compose them in an Economy."))
        return _ha_compute_steady_state(spec; kwargs...)
    end
    if !isempty(spec.agents)
        throw(ArgumentError(
            "compute_steady_state: unsupported non-household agent payload on internal _CompiledSpec."))
    end

    n = spec.n_endog

    # If constraints are provided, dispatch based on solver
    if !isempty(constraints)
        _validate_constraints(spec, constraints)
        chosen = _select_solver(constraints, solver)
        chosen ∉ (:path, :ipopt, :madnlp, :native, :nonlinearsolve, :optim, :nlopt) &&
            throw(ArgumentError("Unknown solver :$chosen. " *
                "Valid options: :native, :nonlinearsolve, :optim, :nlopt, :madnlp, :path, :ipopt"))

        if chosen == :native || chosen == :nonlinearsolve
            lower, upper = _extract_bounds(spec, constraints)
            any(c -> c isa NonlinearConstraint, constraints) &&
                throw(ArgumentError(
                    "Solver :$chosen cannot handle NonlinearConstraint. " *
                    "Use solver=:madnlp (default), solver=:nlopt, or optional solver=:ipopt for nonlinear inequality constraints."))
            if chosen == :nonlinearsolve || algorithm !== nothing
                _check_nonlinearsolve_loaded()
                y_ss = _nonlinearsolve_steady_state(spec, lower, upper;
                            initial_guess=initial_guess, algorithm=algorithm)
            else
                y_ss = _native_steady_state(spec, lower, upper;
                            initial_guess=initial_guess)
            end
            # Check if bounds are violated — escalate to Optim if needed
            bounds_ok = all(i -> isfinite(y_ss[i]) &&
                                  (!isfinite(lower[i]) || y_ss[i] >= lower[i] - T(1e-6)) &&
                                  (!isfinite(upper[i]) || y_ss[i] <= upper[i] + T(1e-6)),
                            1:n)
            if !bounds_ok
                y_ss = _optim_steady_state(spec, lower, upper;
                            initial_guess=initial_guess, algorithm=nothing)
            end
        elseif chosen == :optim
            lower, upper = _extract_bounds(spec, constraints)
            any(c -> c isa NonlinearConstraint, constraints) &&
                throw(ArgumentError(
                    "Optim solver cannot handle NonlinearConstraint. " *
                    "Use solver=:madnlp, solver=:nlopt, or optional solver=:ipopt."))
            y_ss = _optim_steady_state(spec, lower, upper;
                        initial_guess=initial_guess, algorithm=algorithm)
        elseif chosen == :nlopt
            y_ss = _nlopt_steady_state(spec, constraints;
                        initial_guess=initial_guess, algorithm=algorithm)
        elseif chosen == :madnlp
            ls = linear_solver === nothing ? MadNLPCore.UmfpackSolver : linear_solver
            y_ss = _madnlp_compute_steady_state(spec, constraints;
                        initial_guess=initial_guess, linear_solver=ls)
        elseif chosen == :path
            _check_path_loaded()
            any(c -> c isa NonlinearConstraint, constraints) &&
                throw(ArgumentError(
                    "PATH solver cannot handle NonlinearConstraint. " *
                    "Use solver=:madnlp, solver=:nlopt, or optional solver=:ipopt."))
            y_ss = _path_compute_steady_state(spec, constraints;
                        initial_guess=initial_guess)
        else  # :ipopt
            _check_jump_loaded()
            y_ss = _jump_compute_steady_state(spec, constraints;
                        initial_guess=initial_guess)
        end
        return _update_steady_state(spec, Vector{T}(y_ss))
    end

    θ = spec.param_values

    # Linear models: steady state is all zeros (variables are deviations from SS)
    if spec.linear && method == :auto && spec.ss_fn === nothing
        return _update_steady_state(spec, zeros(T, n))
    end

    # Auto-detect: if spec has an analytical ss_fn, use it
    if method == :auto && spec.ss_fn !== nothing
        y_ss = T.(spec.ss_fn(θ))
        length(y_ss) == n || throw(DimensionMismatch(
            "compute_steady_state: analytical ss_fn returned $(length(y_ss)) values, expected $n (matching endogenous variables) — fix ss_fn output length."))
        return _update_steady_state(spec, y_ss)
    end

    if method == :analytical
        fn = ss_fn === nothing ? spec.ss_fn : ss_fn
        fn === nothing && throw(ArgumentError("compute_steady_state: method=:analytical requires an ss_fn function — supply ss_fn or use method=:auto."))
        y_ss = T.(fn(θ))
        length(y_ss) == n || throw(DimensionMismatch(
            "compute_steady_state: analytical ss_fn returned $(length(y_ss)) values, expected $n (matching endogenous variables) — fix ss_fn output length."))
        return _update_steady_state(spec, y_ss)
    end

    # Numerical: use built-in pure-Julia Dogleg-TR (default) or optional
    # NonlinearSolve extension when solver=:nonlinearsolve or SciML algorithm= is
    # requested. Verify equilibrium conditions and reject non-solutions (#214).
    lower = fill(T(-Inf), n)
    upper = fill(T(Inf), n)
    if solver === :nonlinearsolve || (solver ∈ (nothing, :native) && algorithm !== nothing)
        _check_nonlinearsolve_loaded()
        y_ss = _nonlinearsolve_steady_state(spec, lower, upper;
                    initial_guess=initial_guess, algorithm=algorithm)
    elseif solver === nothing || solver === :native
        y_ss = _native_steady_state(spec, lower, upper;
                    initial_guess=initial_guess)
    else
        throw(ArgumentError("Unknown or unsupported unconstrained steady-state solver :$solver. " *
            "Use solver=:native (default) or optional solver=:nonlinearsolve."))
    end
    resnorm, bad = if all(isfinite, y_ss)
        _ss_residual_norm(spec, y_ss)
    else
        (T(Inf), collect(1:n))
    end
    (!isfinite(resnorm) || resnorm > T(SS_RESIDUAL_TOL)) && throw(DSGESolveError(
        "Numerical steady state did not satisfy the equilibrium conditions " *
        "(‖F‖∞ = $resnorm > $(SS_RESIDUAL_TOL); offending equation index/indices: $bad). " *
        "Supply an analytical ss_fn or a better initial_guess, or add bounds via a constrained solver."))

    _update_steady_state(spec, y_ss)
end

"""
    _native_steady_state(spec, lower, upper; initial_guess=nothing)

Solve the steady-state system `f(y, y, y, 0, θ) = 0` using the built-in pure-Julia
Powell Dogleg Trust-Region solver (`_solve_nonlinear_dogleg`) with Moré column
scaling, domain-boundary guards, and column-pivoted QR Levenberg–Marquardt fallback.
"""
function _native_steady_state(spec::_CompiledSpec{T}, lower::Vector{T}, upper::Vector{T};
        initial_guess::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}

    n = spec.n_endog
    if initial_guess !== nothing
        y0 = T.(initial_guess)
    elseif !isempty(spec.steady_state)
        y0 = T.(spec.steady_state)
    else
        y0 = ones(T, n)
    end
    length(y0) == n || throw(DimensionMismatch(
        "compute_steady_state: initial_guess has length $(length(y0)), expected $n (matching endogenous variables) — supply a vector of length $n."))

    has_finite_bounds = any(isfinite, lower) || any(isfinite, upper)
    if has_finite_bounds
        for i in 1:n
            y0[i] = clamp(y0[i], isfinite(lower[i]) ? lower[i] : T(-1e10),
                                   isfinite(upper[i]) ? upper[i] : T(1e10))
        end
    end

    θ = spec.param_values
    ε_zero = zeros(T, spec.n_exog)
    fns = spec.residual_fns

    function ss_residual!(F, y)
        @inbounds for i in eachindex(fns)
            F[i] = fns[i](y, y, y, ε_zero, θ)
        end
        return nothing
    end

    sol = _solve_nonlinear_dogleg(ss_residual!, y0; abstol=T(1e-12), maxiters=1000)

    if !sol.converged
        @warn "Steady state solver did not converge (retcode = $(sol.retcode))"
    end

    return sol.u
end

"""
    _optim_steady_state(spec, lower, upper; initial_guess=nothing, algorithm=nothing)

Box-constrained steady state via Optim.jl Fminbox(LBFGS()).
Minimizes sum-of-squared-residuals subject to variable bounds.
"""
function _optim_steady_state(spec::_CompiledSpec{T}, lower::Vector{T}, upper::Vector{T};
        initial_guess::Union{Nothing,AbstractVector}=nothing,
        algorithm=nothing) where {T<:AbstractFloat}

    n = spec.n_endog
    if initial_guess !== nothing
        y0 = T.(initial_guess)
    elseif !isempty(spec.steady_state)
        y0 = T.(spec.steady_state)
    else
        y0 = ones(T, n)
    end
    length(y0) == n || throw(DimensionMismatch(
        "compute_steady_state: initial_guess has length $(length(y0)), expected $n (matching endogenous variables) — supply a vector of length $n."))

    # Clamp initial guess to bounds, nudging slightly into interior for Fminbox
    eps_nudge = T(1e-8)
    for i in 1:n
        lo = isfinite(lower[i]) ? lower[i] : T(-1e10)
        hi = isfinite(upper[i]) ? upper[i] : T(1e10)
        y0[i] = clamp(y0[i], lo + eps_nudge, hi - eps_nudge)
    end

    # Build objective: sum of squared residuals (vector interface via _vec_wrap)
    ss_obj_splat = _build_ss_objective(spec.residual_fns, spec.n_exog, spec.param_values)
    obj = _vec_wrap(ss_obj_splat)

    alg = algorithm !== nothing ? algorithm : :lbfgsb

    result = _minimize_box(obj, lower, upper, y0;
                method=alg, ad=:forward, iterations=5000, g_tol=T(1e-12))

    if !result.converged
        @warn "Optim steady state solver did not converge. " *
              "Try solver=:madnlp for large-scale interior-point NLP."
    end

    y_ss = Vector{T}(result.minimizer)

    # Verify residuals are near zero
    final_obj = obj(y_ss)
    if final_obj > T(1e-6)
        @warn "Optim converged to non-zero residual (||F||² = $(final_obj)). " *
              "Steady state may not be accurate."
    end

    return y_ss
end

"""
    _nlopt_steady_state(spec, constraints; initial_guess=nothing, algorithm=nothing)

Constrained steady state via NLopt LD_SLSQP.
Handles both VariableBound (box) and NonlinearConstraint (inequality).
"""
function _nlopt_steady_state(spec::_CompiledSpec{T}, constraints::Vector;
        initial_guess::Union{Nothing,AbstractVector}=nothing,
        algorithm=nothing) where {T<:AbstractFloat}

    n = spec.n_endog
    # NLopt.jl only supports Float64 — convert everything, then convert back at return
    if initial_guess !== nothing
        y0 = Float64.(initial_guess)
    elseif !isempty(spec.steady_state)
        y0 = Float64.(spec.steady_state)
    else
        y0 = ones(Float64, n)
    end
    length(y0) == n || throw(DimensionMismatch(
        "compute_steady_state: initial_guess has length $(length(y0)), expected $n (matching endogenous variables) — supply a vector of length $n."))

    # Build objective: sum of squared residuals
    ss_obj_splat = _build_ss_objective(spec.residual_fns, spec.n_exog, spec.param_values)
    nlopt_obj = _nlopt_wrap(ss_obj_splat)

    # Choose algorithm
    alg_sym = algorithm !== nothing ? algorithm : :LD_SLSQP
    opt = NLopt.Opt(alg_sym, n)

    # Set objective
    NLopt.min_objective!(opt, nlopt_obj)

    # Box bounds
    lower, upper = _extract_bounds(spec, constraints)
    NLopt.lower_bounds!(opt, Float64.(lower))
    NLopt.upper_bounds!(opt, Float64.(upper))

    # Nonlinear inequality constraints: fn(y, y, y, 0, θ) <= 0
    for c in constraints
        if c isa NonlinearConstraint
            ss_nlcon_splat = _build_ss_nlcon(c.fn, spec.n_exog, spec.param_values)
            nlopt_con = _nlopt_wrap(ss_nlcon_splat)
            NLopt.inequality_constraint!(opt, nlopt_con, 1e-8)
        end
    end

    # Tolerances
    NLopt.xtol_rel!(opt, 1e-12)
    NLopt.ftol_rel!(opt, 1e-12)
    NLopt.maxeval!(opt, 5000)

    # Clamp initial guess
    lo_f = Float64.(lower)
    hi_f = Float64.(upper)
    for i in 1:n
        y0[i] = clamp(y0[i], isfinite(lo_f[i]) ? lo_f[i] : -1e10,
                               isfinite(hi_f[i]) ? hi_f[i] : 1e10)
    end

    (min_val, min_x, ret) = NLopt.optimize(opt, y0)

    if ret ∉ (:SUCCESS, :FTOL_REACHED, :XTOL_REACHED, :STOPVAL_REACHED)
        # DSGESolveError (not ErrorException): steady-state non-convergence is a legitimate
        # per-θ failure that Bayesian likelihood closures catch and count, not a code bug.
        throw(DSGESolveError(
            "NLopt steady state solver did not converge (return code: $ret). " *
            "Try solver=:madnlp for large-scale interior-point NLP."))
    end

    # Verify residuals are near zero (warn if not — binding constraints make nonzero residual expected)
    if min_val > 1e-6
        @warn "NLopt converged to non-zero residual (||F||² = $(min_val)). " *
              "This is expected when constraints are binding. Verify solution accuracy."
    end

    return Vector{T}(min_x)
end

"""Return a new _CompiledSpec with updated steady_state field."""
function _update_steady_state(spec::_CompiledSpec{T}, y_ss::Vector{T}) where {T}
    _copy_compiled_spec(spec; steady_state=y_ss)
end
