# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# MacroEconometricModels.jl — DSGE Constraint Types
#
# Constraint types for constrained steady-state and perfect-foresight solvers.
# These types are always available; the JuMP extension provides the actual solvers.

"""
    DSGEConstraint{T<:AbstractFloat}

Abstract supertype for DSGE model constraints used by constrained steady-state
and perfect-foresight solvers, including box bounds and nonlinear inequalities.

# See Also
[`VariableBound`](@ref), [`NonlinearConstraint`](@ref), [`variable_bound`](@ref), [`nonlinear_constraint`](@ref)
"""
abstract type DSGEConstraint{T<:AbstractFloat} end

"""
    VariableBound{T} <: DSGEConstraint{T}

Box constraint on an endogenous variable: `lower <= var <= upper`.

# Fields
- `var_name::Symbol` — endogenous variable name (must exist in `spec.endog`)
- `lower::Union{T, Nothing}` — lower bound (nothing = unbounded below)
- `upper::Union{T, Nothing}` — upper bound (nothing = unbounded above)
"""
struct VariableBound{T} <: DSGEConstraint{T}
    var_name::Symbol
    lower::Union{T, Nothing}
    upper::Union{T, Nothing}
    # Inner constructor only — suppresses auto outer constructor with unbound T
    function VariableBound{T}(var_name::Symbol, lower::Union{T, Nothing},
                               upper::Union{T, Nothing}) where {T}
        new{T}(var_name, lower, upper)
    end
end

"""
    NonlinearConstraint{T} <: DSGEConstraint{T}

Nonlinear inequality constraint: `fn(y, y_lag, y_lead, e, theta) <= 0`.

The function signature matches compiled `@model` residual functions.
For steady state: evaluated with `y_lag = y_lead = y`, `e = 0`.
For perfect foresight: evaluated at each period `t`.

# Fields
- `fn::Function` — `(y, y_lag, y_lead, e, theta) -> scalar` (must be <= 0 when satisfied)
- `label::String` — display label for diagnostics
"""
struct NonlinearConstraint{T,F} <: DSGEConstraint{T}
    fn::F
    label::String
    # Parameterize on the concrete function type (#254 G-14): a function that receives a
    # NonlinearConstraint specializes on `fn` instead of dispatching through abstract ::Function.
    # Leading {T} preserved — NonlinearConstraint{T}(fn, label) infers F, and
    # ::NonlinearConstraint{T} dispatch still matches (partial parameterization).
    NonlinearConstraint{T}(fn, label) where {T} = new{T,typeof(fn)}(fn, label)
end

"""
    variable_bound(var::Symbol; lower=nothing, upper=nothing) -> VariableBound{Float64}

Create a box bound constraint ``\\text{lower} \\le \\text{var} \\le \\text{upper}`` on an endogenous variable.

# Arguments
- `var::Symbol`: endogenous variable name (must appear in the model specification).

# Keyword Arguments
- `lower::Union{Real,Nothing}=nothing`: lower bound on `var` (`nothing` for unbounded below).
- `upper::Union{Real,Nothing}=nothing`: upper bound on `var` (`nothing` for unbounded above).

# Returns
- `VariableBound{Float64}`: box constraint object for constrained steady-state or perfect-foresight solvers.

# Throws
- `ArgumentError`: if both `lower` and `upper` are `nothing`, or if `lower > upper`.

# Examples
```julia
variable_bound(:i, lower=0.0)                    # ZLB: i_t >= 0
variable_bound(:c, lower=0.0)                    # positivity
variable_bound(:h, lower=0.0, upper=1.0)         # hours in [0, 1]
```
"""
function variable_bound(var::Symbol; lower::Union{Real,Nothing}=nothing,
                         upper::Union{Real,Nothing}=nothing)
    lower === nothing && upper === nothing &&
        throw(ArgumentError("At least one of lower or upper must be specified"))
    T = Float64
    lo = lower === nothing ? nothing : T(lower)
    hi = upper === nothing ? nothing : T(upper)
    lo !== nothing && hi !== nothing && lo > hi &&
        throw(ArgumentError("lower ($lo) must be <= upper ($hi)"))
    VariableBound{T}(var, lo, hi)
end

"""
    nonlinear_constraint(fn::Function; label="constraint") -> NonlinearConstraint{Float64}

Create a nonlinear inequality constraint `fn(y, y_lag, y_lead, e, theta) <= 0`.

# Arguments
- `fn::Function`: constraint function `(y, y_lag, y_lead, e, theta) -> scalar` satisfied when `<= 0`.

# Keyword Arguments
- `label::String="constraint"`: display label used in solver diagnostics and reports.

# Returns
- `NonlinearConstraint{Float64}`: nonlinear inequality constraint object.

# Examples
```julia
# Collateral constraint: debt <= 0.8 * capital
nonlinear_constraint((y, y_lag, y_lead, e, theta) -> y[3] - 0.8 * y[1]; label="collateral")
```
"""
function nonlinear_constraint(fn::Function; label::String="constraint")
    NonlinearConstraint{Float64}(fn, label)
end

# =============================================================================
# Constrained-solver dispatch
# =============================================================================
# MadNLPCore (0.12+, MIT) + SuiteSparse (GPL-2.0+) + NLPModels (MPL-2.0) are
# built-in GPL-3.0-compatible dependencies (#930, #944): `_madnlp_*` methods
# live in src/dsge/madnlp_solvers.jl and handle `solver=:madnlp` (the default
# when `NonlinearConstraint` is present). Ipopt (EPL-2.0 / MUMPS CeCILL-C) and
# PATHSolver (proprietary) are optional weak dependencies whose `_jump_*` and
# `_path_*` methods are loaded by ext/MacroEconometricModelsIpoptExt.jl and
# ext/MacroEconometricModelsPATHExt.jl when the user explicitly opts in
# (`import Ipopt` / `import PATHSolver`).

const _JUMP_INSTALL_MSG = "JuMP + Ipopt not loaded. Ipopt is an optional weak dependency " *
    "(EPL-2.0 / MUMPS CeCILL-C; not bundled in default GPL-3.0-only builds).\n" *
    "Use the built-in GPL-compatible interior-point solver `solver=:madnlp` (default), or for private local use:\n" *
    "  using Pkg; Pkg.add([\"JuMP\", \"Ipopt\"])\n" *
    "Then load: import JuMP, Ipopt"
const _PATH_INSTALL_MSG = "JuMP + PATHSolver not loaded. The PATH MCP solver is optional (proprietary binary).\n" *
    "Install with:\n" *
    "  using Pkg; Pkg.add([\"JuMP\", \"PATHSolver\"])\n" *
    "Then load: import JuMP, PATHSolver"
const _NONLINEARSOLVE_INSTALL_MSG = "NonlinearSolve not loaded. NonlinearSolve is an optional weak dependency.\n" *
    "Use the built-in pure-Julia solver `solver=:native` (default), or install:\n" *
    "  using Pkg; Pkg.add(\"NonlinearSolve\")\n" *
    "Then load: import NonlinearSolve"

# Generic-function declarations. `_madnlp_*` methods live in madnlp_solvers.jl;
# `_jump_*`, `_path_*`, and `_nonlinearsolve_*` methods are added by their optional extensions when loaded.
function _jump_compute_steady_state end
function _jump_perfect_foresight end
function _path_compute_steady_state end
function _path_perfect_foresight end
function _nonlinearsolve_steady_state end
function _nonlinearsolve_perfect_foresight end

"""Check if the optional NonlinearSolve extension is loaded."""
function _nonlinearsolve_available()
    return hasmethod(_nonlinearsolve_steady_state,
                     Tuple{_CompiledSpec{Float64}, Vector{Float64}, Vector{Float64}})
end

"""Throw an informative error if the optional NonlinearSolve extension is not loaded."""
function _check_nonlinearsolve_loaded()
    if !_nonlinearsolve_available()
        throw(ArgumentError(_NONLINEARSOLVE_INSTALL_MSG))
    end
    return nothing
end

"""Check if the optional Ipopt extension is loaded."""
function _ipopt_available()
    return hasmethod(_jump_compute_steady_state, Tuple{_CompiledSpec, Vector})
end

"""Throw an informative error if the optional Ipopt extension is not loaded."""
function _check_jump_loaded()
    if !_ipopt_available()
        throw(ArgumentError(_JUMP_INSTALL_MSG))
    end
    return nothing
end

"""Check if PATHSolver is loaded (extension adds method to `_path_compute_steady_state`)."""
function _path_available()
    return hasmethod(_path_compute_steady_state, Tuple{_CompiledSpec, Vector})
end

"""Throw an informative error if the optional PATHSolver extension is not loaded."""
function _check_path_loaded()
    if !_path_available()
        throw(ArgumentError(_PATH_INSTALL_MSG))
    end
    return nothing
end

"""
    _select_solver(constraints, solver_override) -> Symbol

Auto-detect solver:
- NonlinearConstraints → `:madnlp` (built-in GPL-3.0-compatible sparse IPM)
- Box bounds only → `:native` (pure-Julia Dogleg-TR / damped Newton try, then
  semismooth projected Newton for PF / Optim Fminbox for SS). Interior-point NLP
  solvers (`:madnlp`, `:ipopt`) are deliberately NOT auto-selected for bounds-only
  problems: their formulation holds every model equation as a hard equality,
  so it is infeasible whenever a bound genuinely binds — the binding case is
  a complementarity problem (#556; `:path` is the explicit MCP route).
User override always wins (`:native`, `:optim`, `:nlopt`, `:madnlp`,
optional weakdeps `:nonlinearsolve`, `:ipopt`, and `:path`).
"""
function _select_solver(constraints::Vector, solver_override::Union{Nothing,Symbol})
    solver_override !== nothing && return solver_override
    has_nlcon = any(c -> c isa NonlinearConstraint, constraints)
    if has_nlcon
        return :madnlp
    end
    return :native
end

"""
    _validate_constraints(spec, constraints)

Check that all variable names in constraints exist in `spec.endog`.
"""
function _validate_constraints(spec::_CompiledSpec{T}, constraints::Vector) where {T}
    for c in constraints
        if c isa VariableBound
            idx = findfirst(==(c.var_name), spec.endog)
            idx === nothing && throw(ArgumentError(
                "Variable :$(c.var_name) not found in endogenous variables $(spec.endog)"))
        elseif c isa NonlinearConstraint
            try
                y_test = ones(T, spec.n_endog)
                ε_test = zeros(T, spec.n_exog)
                val = c.fn(y_test, y_test, y_test, ε_test, spec.param_values)
                val isa Real || throw(ArgumentError(
                    "Constraint '$(c.label)' fn must return a scalar, got $(typeof(val))"))
            catch e
                e isa ArgumentError && rethrow(e)
                throw(ArgumentError(
                    "Constraint '$(c.label)' fn failed validation: $e"))
            end
        end
    end
    return nothing
end

# =============================================================================
# Shared helpers for JuMP extensions (no JuMP dependency, just closures)
# =============================================================================

"""
Build a callable for the steady-state objective (sum of squared residuals).
Takes n scalar args. Returns scalar. ForwardDiff-compatible via `S<:Real`.
"""
function _build_ss_objective(residual_fns, n_ε, θ)
    function ss_obj(args::Real...)
        S = promote_type(typeof.(args)...)
        y = S[args...]
        ε_z = zeros(S, n_ε)
        total = zero(S)
        for fn in residual_fns
            try
                r = fn(y, y, y, ε_z, θ)
                total += r^2
            catch e
                (e isa DomainError || e isa InexactError) && return S(NaN)
                rethrow(e)
            end
        end
        return total
    end
    return ss_obj
end

"""
Build a callable for a single residual equation i at steady state.
Takes n scalar args (the SS values). Returns scalar residual.
"""
function _build_ss_residual_i(residual_fn, n_ε, θ)
    function ss_res(args::Real...)
        S = promote_type(typeof.(args)...)
        y = S[args...]
        ε_z = zeros(S, n_ε)
        try
            return residual_fn(y, y, y, ε_z, θ)
        catch e
            (e isa DomainError || e isa InexactError) && return S(NaN)
            rethrow(e)
        end
    end
    return ss_res
end

"""
Build a callable for a nonlinear constraint at steady state.
"""
function _build_ss_nlcon(cfn, n_ε, θ)
    function ss_nlcon(args::Real...)
        S = promote_type(typeof.(args)...)
        y = S[args...]
        ε_z = zeros(S, n_ε)
        cfn(y, y, y, ε_z, θ)
    end
    return ss_nlcon
end

"""
Build a callable for one equilibrium equation in the perfect foresight system.
Takes 3n + n_ε scalar args: [y_t; y_lag; y_lead; ε_t].
"""
function _build_pf_equation(fn, n, n_ε, θ)
    function pf_eq(args::Real...)
        S = promote_type(typeof.(args)...)
        a = S[args...]
        y_t    = a[1:n]
        y_lag  = a[n+1:2n]
        y_lead = a[2n+1:3n]
        ε_t    = a[3n+1:3n+n_ε]
        try
            return fn(y_t, y_lag, y_lead, ε_t, θ)
        catch e
            (e isa DomainError || e isa InexactError) && return S(NaN)
            rethrow(e)
        end
    end
    return pf_eq
end

"""
Build a callable for a nonlinear inequality constraint in the perfect foresight system.
"""
function _build_pf_nlcon(cfn, n, n_ε, θ)
    function pf_nlcon(args::Real...)
        S = promote_type(typeof.(args)...)
        a = S[args...]
        y_t    = a[1:n]
        y_lag  = a[n+1:2n]
        y_lead = a[2n+1:3n]
        ε_t    = a[3n+1:3n+n_ε]
        cfn(y_t, y_lag, y_lead, ε_t, θ)
    end
    return pf_nlcon
end

"""Extract variable bounds from constraints as lower/upper vectors."""
function _extract_bounds(spec::_CompiledSpec{T}, constraints::Vector) where {T}
    n = spec.n_endog
    FT = isempty(spec.steady_state) ? Float64 : eltype(spec.steady_state)
    lower = fill(FT(-Inf), n)
    upper = fill(FT(Inf), n)
    for c in constraints
        if c isa VariableBound
            idx = findfirst(==(c.var_name), spec.endog)
            c.lower !== nothing && (lower[idx] = FT(c.lower))
            c.upper !== nothing && (upper[idx] = FT(c.upper))
        end
    end
    return lower, upper
end

# =============================================================================
# Adapter wrappers: splatted-scalar closures → vector interfaces
# =============================================================================

"""Wrap a splatted-scalar closure `f(args::Real...)` as `f(x::AbstractVector)` for Optim.jl."""
_vec_wrap(f) = x -> f(x...)

"""
Wrap a splatted-scalar closure for NLopt's `(x::Vector, grad::Vector)` callback.
Computes gradient in-place via ForwardDiff when `length(grad) > 0`.
"""
function _nlopt_wrap(f)
    function nlopt_cb(x::Vector, grad::Vector)
        if length(grad) > 0
            ForwardDiff.gradient!(grad, z -> f(z...), x)
        end
        return f(x...)
    end
    return nlopt_cb
end

"""
Wrap a PF equation/constraint for NLopt. Each constraint depends on variables at
periods (t-1, t, t+1), so only a `3n + n_ε` slice of the full `T*n` stacked vector
matters. This adapter extracts the relevant slice, computes the local gradient via
ForwardDiff, and scatters it into the full-length gradient vector.

Arguments:
- `f` — splatted-scalar closure from `_build_pf_equation` or `_build_pf_nlcon`
- `t` — period index (1-based)
- `n` — number of endogenous variables
- `n_ε` — number of exogenous shocks
- `T_periods` — total periods
- `y_ss` — steady state vector (for boundary conditions)
- `shocks` — T_periods × n_ε shock matrix
"""
function _pf_nlopt_wrap(f, t::Int, n::Int, n_ε::Int, T_periods::Int,
                         y_ss::Vector, shocks::Matrix)
    function pf_nlopt_cb(x::Vector, grad::Vector)
        # Extract y_t from stacked vector
        y_t = x[(t-1)*n+1 : t*n]

        # y_{t-1}: boundary at t=1
        y_lag = t == 1 ? y_ss : x[(t-2)*n+1 : (t-1)*n]

        # y_{t+1}: boundary at t=T
        y_lead = t == T_periods ? y_ss : x[t*n+1 : (t+1)*n]

        ε_t = shocks[t, :]

        # Build local args for the splatted closure: [y_t; y_lag; y_lead; ε_t]
        local_args = vcat(y_t, y_lag, y_lead, ε_t)
        val = f(local_args...)

        if length(grad) > 0
            fill!(grad, 0.0)
            # Compute local gradient w.r.t. local_args
            local_grad = ForwardDiff.gradient(z -> f(z...), local_args)

            # Scatter: first n entries → ∂f/∂y_t → grad[(t-1)*n+1 : t*n]
            grad[(t-1)*n+1 : t*n] .= local_grad[1:n]

            # Next n entries → ∂f/∂y_{t-1} → grad[(t-2)*n+1 : (t-1)*n] (if t > 1)
            if t > 1
                grad[(t-2)*n+1 : (t-1)*n] .= local_grad[n+1:2n]
            end

            # Next n entries → ∂f/∂y_{t+1} → grad[t*n+1 : (t+1)*n] (if t < T)
            if t < T_periods
                grad[t*n+1 : (t+1)*n] .= local_grad[2n+1:3n]
            end
            # ε_t entries are not decision variables — no scatter needed
        end

        return val
    end
    return pf_nlopt_cb
end
