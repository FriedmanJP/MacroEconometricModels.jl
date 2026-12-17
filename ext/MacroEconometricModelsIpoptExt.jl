# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

module MacroEconometricModelsIpoptExt

using MacroEconometricModels
using JuMP
using Ipopt

# Optional weakdep extension loaded when the user opts into `import Ipopt`.
# Ipopt_jll (EPL-2.0 without Exhibit A) and MUMPS_seq_jll (CeCILL-C) are
# incompatible with GPL-3.0 redistribution, so Ipopt is kept strictly in
# [weakdeps] (issue #930). Private end users may load `import Ipopt` in their
# own Julia session (GPLv3 §2) to use `solver=:ipopt`.
import MacroEconometricModels: _build_ss_objective, _build_ss_nlcon,
    _build_pf_equation, _build_pf_nlcon, _spec_eq_callable

# =============================================================================
# Constrained Steady State via JuMP + Ipopt
# =============================================================================

function MacroEconometricModels._jump_compute_steady_state(
        spec::MacroEconometricModels._CompiledSpec{T},
        constraints::Vector;
        initial_guess::Union{Nothing,AbstractVector}=nothing) where {T}

    n = spec.n_endog
    n_ε = spec.n_exog
    θ = spec.param_values

    model = JuMP.Model(Ipopt.Optimizer)
    JuMP.set_silent(model)

    # Variables
    JuMP.@variable(model, x[1:n])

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

    # Apply variable bounds
    for c in constraints
        if c isa MacroEconometricModels.VariableBound
            idx = findfirst(==(c.var_name), spec.endog)
            c.lower !== nothing && JuMP.set_lower_bound(x[idx], T(c.lower))
            c.upper !== nothing && JuMP.set_upper_bound(x[idx], T(c.upper))
        end
    end

    # Objective: minimize sum of squared residuals at steady state
    ss_obj = _build_ss_objective(spec)
    op_obj = JuMP.add_nonlinear_operator(model, n, ss_obj; name=:ss_objective)
    JuMP.@objective(model, Min, op_obj(x...))

    # Nonlinear inequality constraints
    nl_idx = 0
    for c in constraints
        if c isa MacroEconometricModels.NonlinearConstraint
            nl_idx += 1
            wrapper = _build_ss_nlcon(c.fn, n_ε, θ)
            op_c = JuMP.add_nonlinear_operator(model, n, wrapper;
                        name=Symbol(:nlcon_, nl_idx))
            JuMP.@constraint(model, op_c(x...) <= 0)
        end
    end

    JuMP.optimize!(model)

    status = JuMP.termination_status(model)
    if status != JuMP.LOCALLY_SOLVED && status != JuMP.OPTIMAL
        @warn "Constrained steady state: solver status = $status"
    end

    return T.(JuMP.value.(x))
end

# =============================================================================
# Constrained Perfect Foresight via JuMP + Ipopt
# =============================================================================

function MacroEconometricModels._jump_perfect_foresight(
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

    model = JuMP.Model(Ipopt.Optimizer)
    JuMP.set_silent(model)
    JuMP.set_optimizer_attribute(model, "max_iter", 3000)

    # Variables: x[var, period] for t = 0, 1, ..., T+1
    # t=0 fixed to y_init and t=T+1 fixed to y_term (#1058)
    JuMP.@variable(model, x[1:n, 0:T_periods+1])

    # Fix boundary conditions
    for i in 1:n
        JuMP.fix(x[i, 0], y_init[i]; force=true)
        JuMP.fix(x[i, T_periods + 1], y_term[i]; force=true)
    end

    # Initial guess: explicit initial_path or linear interpolation between y_init and y_term
    for t in 1:T_periods
        w = FT(t) / FT(T_periods + 1)
        for i in 1:n
            val = initial_path !== nothing ? FT(initial_path[t, i]) :
                  (one(FT) - w) * y_init[i] + w * y_term[i]
            JuMP.set_start_value(x[i, t], val)
        end
    end

    # Apply variable bounds at each interior period
    for c in constraints
        if c isa MacroEconometricModels.VariableBound
            idx = findfirst(==(c.var_name), spec.endog)
            for t in 1:T_periods
                c.lower !== nothing && JuMP.set_lower_bound(x[idx, t], FT(c.lower))
                c.upper !== nothing && JuMP.set_upper_bound(x[idx, t], FT(c.upper))
            end
        end
    end

    # Register one operator per equation
    # Each takes 3n + n_ε scalar args: [y_t(1:n), y_lag(n+1:2n), y_lead(2n+1:3n), ε(3n+1:end)]
    n_args = 3 * n + n_ε
    eq_ops = Vector{Any}(undef, n)

    for eq in 1:n
        wrapper = _build_pf_equation(_spec_eq_callable(spec, eq), n, n_ε, θ)
        eq_ops[eq] = JuMP.add_nonlinear_operator(model, n_args, wrapper;
                          name=Symbol(:pf_eq_, eq))
    end

    # Equilibrium constraints for each period
    for t in 1:T_periods
        for eq in 1:n
            JuMP.@constraint(model,
                eq_ops[eq](x[:, t]..., x[:, t-1]..., x[:, t+1]..., shocks[t, :]...) == 0)
        end
    end

    # Nonlinear inequality constraints at each period
    nl_idx = 0
    for c in constraints
        if c isa MacroEconometricModels.NonlinearConstraint
            nl_idx += 1
            wrapper = _build_pf_nlcon(c.fn, n, n_ε, θ)
            op_c = JuMP.add_nonlinear_operator(model, n_args, wrapper;
                        name=Symbol(:pf_nlcon_, nl_idx))
            for t in 1:T_periods
                JuMP.@constraint(model,
                    op_c(x[:, t]..., x[:, t-1]..., x[:, t+1]..., shocks[t, :]...) <= 0)
            end
        end
    end

    # Feasibility problem
    JuMP.@objective(model, Min, 0)

    JuMP.optimize!(model)

    status = JuMP.termination_status(model)
    converged = (status == JuMP.LOCALLY_SOLVED || status == JuMP.OPTIMAL)
    if !converged
        @warn "Constrained perfect foresight: solver status = $status"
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
