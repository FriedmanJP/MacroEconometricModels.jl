# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

module MacroEconometricModelsNonlinearSolveExt

using MacroEconometricModels
using NonlinearSolve
using LinearAlgebra

import MacroEconometricModels: _CompiledSpec, PerfectForesightPath,
    _PFStackedJac, _pf_make_cache, _pf_residual_packed!,
    _pf_assemble_jacobian!, _original_var_indices, _pf_terminal_warn

# =============================================================================
# Optional NonlinearSolve.jl Steady-State Backend
# =============================================================================

function MacroEconometricModels._nonlinearsolve_steady_state(
        spec::_CompiledSpec{T}, lower::Vector{T}, upper::Vector{T};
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

    θ = spec.param_values
    ε_zero = zeros(T, spec.n_exog)
    fns = spec.residual_fns

    function ss_residual!(F, y, p)
        for i in eachindex(fns)
            F[i] = fns[i](y, y, y, ε_zero, θ)
        end
        return nothing
    end

    function ss_jacobian!(J, y, p)
        F_plus = similar(y)
        F_minus = similar(y)
        for j in 1:n
            h = max(T(1e-7), T(1e-7) * abs(y[j]))
            y_p = copy(y)
            y_m = copy(y)
            y_p[j] += h
            y_m[j] -= h
            ss_residual!(F_plus, y_p, p)
            ss_residual!(F_minus, y_m, p)
            for i in 1:n
                J[i, j] = (F_plus[i] - F_minus[i]) / (2 * h)
            end
        end
        return nothing
    end

    nlfn = NonlinearSolve.NonlinearFunction(ss_residual!; jac=ss_jacobian!)
    has_finite_bounds = any(isfinite, lower) || any(isfinite, upper)

    if has_finite_bounds
        for i in 1:n
            y0[i] = clamp(y0[i], isfinite(lower[i]) ? lower[i] : T(-1e10),
                                   isfinite(upper[i]) ? upper[i] : T(1e10))
        end
        prob = NonlinearSolve.NonlinearProblem(nlfn, y0, nothing; lb=lower, ub=upper)
    else
        prob = NonlinearSolve.NonlinearProblem(nlfn, y0, nothing)
    end

    # Use OpenBLAS column-pivoted QR (never MKLLUFactorization)
    alg = if algorithm !== nothing
        algorithm
    else
        LS = NonlinearSolve.LinearSolve
        linsolve = LS.QRFactorization(LinearAlgebra.ColumnNorm())
        NonlinearSolve.TrustRegion(; linsolve=linsolve)
    end

    sol = Base.invokelatest(NonlinearSolve.solve, prob, alg; abstol=T(1e-10), maxiters=5000)

    if !NonlinearSolve.SciMLBase.successful_retcode(sol.retcode)
        @warn "Steady state solver did not converge (retcode = $(sol.retcode))"
    end

    return Vector{T}(sol.u)
end

# =============================================================================
# Optional NonlinearSolve.jl Perfect-Foresight Backend
# =============================================================================

function MacroEconometricModels._nonlinearsolve_perfect_foresight(
        spec::_CompiledSpec{FT}, T_periods::Int, shocks::Matrix{FT};
        max_iter::Int=100, tol::Real=1e-8, abstol::Real=tol, algorithm=nothing,
        sparsity::Symbol=:auto,
        initial_state::Union{Nothing,AbstractVector}=nothing,
        terminal_state::Union{Nothing,AbstractVector}=nothing,
        initial_path::Union{Nothing,AbstractMatrix}=nothing) where {FT<:AbstractFloat}

    n = spec.n_endog
    y_init = initial_state === nothing ? spec.steady_state : FT.(initial_state)
    y_term = terminal_state === nothing ? spec.steady_state : FT.(terminal_state)
    x0 = if initial_path !== nothing
        vec(Matrix{FT}(initial_path'))
    elseif y_init != y_term
        buf = Vector{FT}(undef, T_periods * n)
        for t in 1:T_periods
            w = FT(t) / FT(T_periods + 1)
            off = (t - 1) * n
            for i in 1:n
                buf[off + i] = (one(FT) - w) * y_init[i] + w * y_term[i]
            end
        end
        buf
    else
        repeat(y_term, T_periods)
    end
    cache = _pf_make_cache(spec, T_periods; sparsity=sparsity)

    function pf_residual!(F, x, p)
        _pf_residual_packed!(F, x, spec, shocks, T_periods; y_init=y_init, y_term=y_term)
        return nothing
    end

    function pf_jacobian!(J, x, p)
        _pf_assemble_jacobian!(J, x, spec, shocks, T_periods, cache; y_init=y_init, y_term=y_term)
        return nothing
    end

    if algorithm === nothing
        J_proto = _PFStackedJac{FT}(cache.J, cache)
        alg = NonlinearSolve.NewtonRaphson(; linsolve=\)
    else
        J_proto = cache.J
        alg = algorithm
    end

    nlfn = NonlinearSolve.NonlinearFunction(pf_residual!; jac=pf_jacobian!, jac_prototype=J_proto)
    prob = NonlinearSolve.NonlinearProblem(nlfn, x0, nothing)

    sol = NonlinearSolve.solve(prob, alg; abstol=FT(abstol), maxiters=max_iter)

    converged = NonlinearSolve.SciMLBase.successful_retcode(sol.retcode)
    if !converged
        extra = sparsity === :auto ?
            "; sparsity detection may have dropped a kinked entry. Retry with sparsity=:dense" : ""
        @warn "Perfect foresight solver did not converge (retcode = $(sol.retcode))$extra"
    end

    iter = try
        sol.stats.nsteps
    catch
        0
    end

    x = Vector{FT}(sol.u)
    path_full = reshape(copy(x), n, T_periods)'
    deviations_full = path_full .- y_term'

    if spec.augmented
        orig_idx = _original_var_indices(spec)
        path = Matrix{FT}(path_full[:, orig_idx])
        deviations = Matrix{FT}(deviations_full[:, orig_idx])
    else
        path = Matrix{FT}(path_full)
        deviations = Matrix{FT}(deviations_full)
    end

    _pf_terminal_warn(deviations_full, tol)
    return PerfectForesightPath{FT}(path, deviations, converged, iter, spec)
end

end # module MacroEconometricModelsNonlinearSolveExt
