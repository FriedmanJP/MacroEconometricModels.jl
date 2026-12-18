# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

module MacroEconometricModelsPATHExt

using MacroEconometricModels
using JuMP
using PATHSolver

# Extension loaded when JuMP + PATHSolver are available.
# Adds PATH-based MCP solvers for constrained SS and PF.
# Shared helpers defined in MacroEconometricModels.src/dsge/constraints.jl.
import MacroEconometricModels: _build_ss_residual_i, _build_pf_equation,
    _extract_bounds, _resolve_mcp_pairing, _spec_eq_callable

# =============================================================================
# MCP Steady State via JuMP + PATHSolver
# =============================================================================

function MacroEconometricModels._path_compute_steady_state(
        spec::MacroEconometricModels._CompiledSpec{T},
        constraints::Vector;
        initial_guess::Union{Nothing,AbstractVector}=nothing) where {T}

    n = spec.n_endog
    n_ε = spec.n_exog
    θ = spec.param_values
    lower, upper = _extract_bounds(spec, constraints)

    model = JuMP.Model(PATHSolver.Optimizer)
    JuMP.set_silent(model)

    # Variables with bounds
    @variable(model, lower[i] <= x[i=1:n] <= upper[i])

    # Initial guess
    ss_guess = if initial_guess !== nothing
        T.(initial_guess)
    elseif !isempty(spec.steady_state)
        spec.steady_state
    else
        ones(T, n)
    end
    for i in 1:n
        JuMP.set_start_value(x[i], ss_guess[i])
    end

    # Resolve explicit complementarity pairing and sign orientation (#1056)
    pairing = _resolve_mcp_pairing(spec, constraints, lower, upper; y_ref=ss_guess)

    # Complementarity: orient_eq * residual_eq(x, x, x, 0, θ) ⟂ x[var_of_eq]
    for eq in 1:n
        v_idx = pairing.eq_to_var[eq]
        orient = pairing.eq_orient[eq]
        wrapper = _build_ss_residual_i(_spec_eq_callable(spec, eq), n_ε, θ)
        op = JuMP.add_nonlinear_operator(model, n, wrapper;
                  name=Symbol(:mcp_ss_eq_, eq))
        if orient < 0.0
            @constraint(model, -op(x...) ⟂ x[v_idx])
        else
            @constraint(model, op(x...) ⟂ x[v_idx])
        end
    end

    JuMP.optimize!(model)
    # Run young-gen GC outside c_api_Path_Solve so PATHSolver.Options C finalizers
    # (c_api_Options_Destroy) never fire re-entrantly inside the next solve's callbacks.
    GC.gc(false)

    status = JuMP.termination_status(model)
    if status != JuMP.LOCALLY_SOLVED && status != JuMP.OPTIMAL
        @warn "MCP steady state: solver status = $status"
    end

    return T.(JuMP.value.(x))
end

# =============================================================================
# MCP Perfect Foresight via JuMP + PATHSolver
# =============================================================================

function MacroEconometricModels._path_perfect_foresight(
        spec::MacroEconometricModels._CompiledSpec{FT},
        T_periods::Int,
        shocks::Matrix{FT},
        constraints::Vector;
        initial_state::Union{Nothing,AbstractVector}=nothing,
        terminal_state::Union{Nothing,AbstractVector}=nothing,
        initial_path::Union{Nothing,AbstractMatrix}=nothing) where {FT}

    n = spec.n_endog
    n_ε = spec.n_exog
    θ = spec.param_values
    y_ss = spec.steady_state
    y_init = initial_state === nothing ? y_ss : FT.(initial_state)
    y_term = terminal_state === nothing ? y_ss : FT.(terminal_state)
    lower, upper = _extract_bounds(spec, constraints)
    pairing = _resolve_mcp_pairing(spec, constraints, lower, upper; y_ref=y_term)

    # Warn about PATH free-tier size limit
    total_vars = n * T_periods
    if total_vars > 300
        @warn "PATH free-tier limit: 300 variables, this problem has $total_vars. " *
              "Obtain a PATH license for larger problems."
    end

    model = JuMP.Model(PATHSolver.Optimizer)
    JuMP.set_silent(model)

    # Stacked variables: x[var, period] for t=1..T
    @variable(model, lower[i] <= x[i=1:n, t=1:T_periods] <= upper[i])

    # Initial guess: explicit initial_path or linear interpolation between y_init and y_term
    for t in 1:T_periods
        w = FT(t) / FT(T_periods + 1)
        for i in 1:n
            val = initial_path !== nothing ? FT(initial_path[t, i]) :
                  (one(FT) - w) * y_init[i] + w * y_term[i]
            JuMP.set_start_value(x[i, t], clamp(val, lower[i], upper[i]))
        end
    end

    # Build one operator per (equation, period) pair using resolved pairing & orientation (#1056)
    n_args = 3 * n + n_ε

    for t in 1:T_periods
        for eq in 1:n
            v_idx = pairing.eq_to_var[eq]
            orient = pairing.eq_orient[eq]
            wrapper = _build_pf_equation(_spec_eq_callable(spec, eq), n, n_ε, θ)
            op = JuMP.add_nonlinear_operator(model, n_args, wrapper;
                      name=Symbol(:mcp_pf_eq_, eq, :_t, t))

            # Boundary conditions: t=0 → y_init, t=T+1 → y_term (#1058)
            expr = if t == 1 && t == T_periods
                op(x[:, t]..., y_init..., y_term..., shocks[t, :]...)
            elseif t == 1
                op(x[:, t]..., y_init..., x[:, t+1]..., shocks[t, :]...)
            elseif t == T_periods
                op(x[:, t]..., x[:, t-1]..., y_term..., shocks[t, :]...)
            else
                op(x[:, t]..., x[:, t-1]..., x[:, t+1]..., shocks[t, :]...)
            end
            if orient < 0.0
                @constraint(model, -expr ⟂ x[v_idx, t])
            else
                @constraint(model, expr ⟂ x[v_idx, t])
            end
        end
    end

    JuMP.optimize!(model)
    # Run young-gen GC outside c_api_Path_Solve so PATHSolver.Options C finalizers
    # (c_api_Options_Destroy) never fire re-entrantly inside the next solve's callbacks.
    GC.gc(false)

    status = JuMP.termination_status(model)
    converged = (status == JuMP.LOCALLY_SOLVED || status == JuMP.OPTIMAL)
    if !converged
        @warn "MCP perfect foresight: solver status = $status"
    end

    # Extract solution path
    path_full = zeros(FT, T_periods, n)
    for t in 1:T_periods, i in 1:n
        path_full[t, i] = FT(JuMP.value(x[i, t]))
    end
    deviations_full = path_full .- y_term'

    # Filter to original variables if augmented
    if spec.augmented
        orig_idx = MacroEconometricModels._original_var_indices(spec)
        path = Matrix{FT}(path_full[:, orig_idx])
        deviations = Matrix{FT}(deviations_full[:, orig_idx])
    else
        path = Matrix{FT}(path_full)
        deviations = Matrix{FT}(deviations_full)
    end

    iter = try
        Int(JuMP.solve_time(model) > 0)
    catch
        0
    end

    MacroEconometricModels.PerfectForesightPath{FT}(path, deviations, converged, iter, spec)
end

end # module
