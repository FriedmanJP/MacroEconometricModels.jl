# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
OccBin occasionally binding constraint solver — constraint parsing and regime derivation.

Implements the piecewise-linear solution method of Guerrieri & Iacoviello (2015).

References:
- Guerrieri, L., & Iacoviello, M. (2015). OccBin: A toolkit for solving dynamic models
  with occasionally binding constraints easily. Journal of Monetary Economics, 70, 22-38.
"""

# =============================================================================
# Constraint Parsing
# =============================================================================

function _is_log_scaled_var(spec::_CompiledSpec, var::Symbol)::Bool
    ce = spec.compiled
    if ce isa CompiledEconomy
        orig_idx = findfirst(==(var), ce.original_endog)
        if orig_idx !== nothing && orig_idx <= length(ce.scale)
            return ce.scale[orig_idx] === :log
        end
        if !isempty(ce.lowered_ir.blocks)
            for v in ce.lowered_ir.blocks[1].variables
                v.name === var && return v.scale === :log
            end
        end
    end
    ir = spec.ir
    if ir isa EconomyIR && !isempty(ir.blocks)
        for v in ir.blocks[1].variables
            v.name === var && return v.scale === :log
        end
    end
    return false
end

function _transform_occbin_bound(var::Symbol, bound_val::T, is_log::Bool) where {T<:AbstractFloat}
    if is_log
        bound_val > zero(T) || throw(ArgumentError(
            "OccBin: constraint bound for :log-scaled variable :$var must be strictly positive " *
            "(in levels), got $bound_val."))
        return T(log(bound_val))
    end
    return bound_val
end

"""
    parse_constraint(expr::Expr, spec::_CompiledSpec{T}) → OccBinConstraint{T}

Parse a constraint expression of the form `:(var[t] >= bound)` or `:(var[t] <= bound)`.

# Arguments
- `expr` — constraint expression, e.g. `:(i[t] >= 0)` or `:(y[t] <= 1.0)`
- `spec` — DSGE model specification (used to validate variable names)

# Returns
An `OccBinConstraint{T}` with extracted variable, bound, and direction.

# Throws
- `ArgumentError` if the variable is not found in `spec.endog`
- `ArgumentError` if the expression is not a valid constraint format
"""
function parse_constraint(expr::Expr, spec::_CompiledSpec{T}) where {T<:AbstractFloat}
    # Parse the constraint expression (allowing model parameter names on the RHS)
    variable, bound_raw, direction = _parse_constraint_expr(expr, T, spec.param_values)

    # Validate variable exists in endogenous
    variable in spec.endog || throw(ArgumentError(
        "Constrained variable :$variable not found in endogenous variables $(spec.endog)"))

    # Transform positive level bounds consistently for :log-scaled variables
    bound = _transform_occbin_bound(variable, T(bound_raw), _is_log_scaled_var(spec, variable))

    # Build the binding expression: var[t] = bound
    bind_expr = Expr(:(=), Expr(:ref, variable, :t), bound)

    OccBinConstraint{T}(expr, variable, bound, direction, bind_expr)
end

"""
    _parse_constraint_expr(expr::Expr, ::Type{T}, param_values=Dict{Symbol,T}()) → (variable, bound, direction)

Extract variable name, bound value, and direction from a constraint expression.

Supported forms:
- `:(var[t] >= bound)` → (:var, bound, :geq)
- `:(var[t] <= bound)` → (:var, bound, :leq)
"""
function _parse_constraint_expr(expr::Expr, ::Type{T},
                                param_values::AbstractDict{Symbol}=Dict{Symbol,T}()) where {T}
    # Constraint must be a comparison: (call >= lhs rhs) or (call <= lhs rhs)
    expr.head == :call || throw(ArgumentError(
        "Constraint must be a comparison (>= or <=), got expression with head :$(expr.head)"))

    length(expr.args) == 3 || throw(ArgumentError(
        "Constraint must have exactly two operands, got $(length(expr.args) - 1)"))

    op = expr.args[1]
    lhs = expr.args[2]
    rhs = expr.args[3]

    if op === :(>=)
        direction = :geq
    elseif op === :(<=)
        direction = :leq
    else
        throw(ArgumentError(
            "Constraint operator must be >= or <=, got $op"))
    end

    variable = _extract_constrained_var(lhs)
    bound = _eval_bound(rhs, T, param_values)

    return (variable, bound, direction)
end

"""
    _extract_constrained_var(lhs) → Symbol

Extract the variable name from the LHS of a constraint (expected form: `var[t]`).
"""
function _extract_constrained_var(lhs)
    if lhs isa Expr && lhs.head == :ref && length(lhs.args) == 2 &&
       lhs.args[1] isa Symbol && lhs.args[2] === :t
        return lhs.args[1]::Symbol
    end
    throw(ArgumentError(
        "Constraint LHS must be var[t], got: $lhs"))
end

"""
    _eval_bound(rhs, ::Type{T}) → T

Evaluate the RHS bound of a constraint to a numeric value of type `T`.

Uses a small recursive numeric evaluator (NOT `eval`) that supports only numeric
literals, unary `+`/`-`, and binary `+ - * / ^`. Runtime `eval` is avoided because
it runs in module global scope (world-age hazard, silent symbol resolution against
package globals, and — worst — it would happily evaluate arbitrary calls such as
`sin(1)`). Each numeric literal leaf is converted to `T` immediately so all
arithmetic runs in `T`; this makes `:(2^-3)` evaluate as `2.0^-3.0 == 0.125`
instead of throwing the `DomainError` that runtime `^(Int, negative Int)` raises.
"""
function _eval_bound(rhs, ::Type{T},
                     param_values::AbstractDict{Symbol}=Dict{Symbol,T}()) where {T}
    if rhs isa Number
        return T(rhs)                       # leaf → float immediately
    elseif rhs isa Symbol
        haskey(param_values, rhs) && return T(param_values[rhs])
        throw(ArgumentError("Constraint bound must be a numeric literal or model parameter expression, " *
            "got unknown symbol: $rhs"))
    elseif rhs isa Expr && rhs.head === :call && length(rhs.args) >= 2
        op = rhs.args[1]
        vals = [_eval_bound(a, T, param_values) for a in rhs.args[2:end]]
        if op === :+
            length(vals) == 1 && return +(vals[1])
            length(vals) == 2 && return vals[1] + vals[2]
        elseif op === :-
            length(vals) == 1 && return -(vals[1])
            length(vals) == 2 && return vals[1] - vals[2]
        elseif op === :* && length(vals) == 2
            return vals[1] * vals[2]
        elseif op === :/ && length(vals) == 2
            return vals[1] / vals[2]
        elseif op === :^ && length(vals) == 2
            return vals[1] ^ vals[2]
        end
        throw(ArgumentError("Unsupported operator/arity in constraint bound: $rhs " *
            "(only unary ± and binary + - * / ^ on numeric/parameter expressions are allowed)"))
    else
        throw(ArgumentError("Constraint bound must be a numeric literal or model parameter expression, " *
            "got: $rhs ($(typeof(rhs)))"))
    end
end

# =============================================================================
# Alternative Regime Derivation
# =============================================================================

"""
    _defining_equation_index(spec, var) → Int

Index of the equation that defines endogenous `var`: an attached `:binding`
regime from `@constraints` complementarity, otherwise the unique `defines === var` equation.

# Throws
- `ArgumentError` if zero or several equations define `var` and no `:binding`
  regime disambiguates.
"""
function _defining_equation_index(spec::_CompiledSpec, var::Symbol)
    bind_idxs = findall(spec.equations) do eq
        haskey(eq.regimes, :binding) &&
            (eq.defines === var || eq.regimes[:binding].defines === var)
    end
    if length(bind_idxs) == 1
        return bind_idxs[1]
    elseif length(bind_idxs) > 1
        names = [spec.equations[i].name for i in bind_idxs]
        throw(ArgumentError(
            "OccBin: multiple :binding regimes for :$var on $(join(names, ", "))."))
    end
    idxs = findall(eq -> eq.defines === var, spec.equations)
    if length(idxs) == 1
        return idxs[1]
    elseif isempty(idxs)
        throw(ArgumentError(
            "OccBin: no equation defines :$var. Name the defining equation " *
            "(e.g. `taylor: $var[t] = ...`) or write `constraint: <eqname> = $var[t] >= bound`."))
    else
        names = [spec.equations[i].name for i in idxs]
        throw(ArgumentError(
            "OccBin: $(length(idxs)) equations define :$var ($(join(names, ", "))). " *
            "Disambiguate with `constraint: <eqname> = $var[t] >= bound`."))
    end
end

"""
    _derive_alternative_regime(spec, constraint) → _CompiledSpec{T}

Construct the alternative (binding) regime by replacing the constrained
variable's defining equation with `var[t] = bound` (residual `y_t[var_idx] - bound`)
and dropping it from the forward-looking set. The defining equation is the one
with `defines === constraint.variable`, or the equation that already carries a
`:binding` regime from `@constraints` complementarity.
"""
function _derive_alternative_regime(spec::_CompiledSpec{T}, constraint::OccBinConstraint{T}) where {T}
    var_idx = findfirst(==(constraint.variable), spec.endog)
    var_idx === nothing && throw(ArgumentError(
        "Variable :$(constraint.variable) not found in endogenous variables"))

    bound = constraint.bound
    eq_idx = _defining_equation_index(spec, constraint.variable)

    old_eq = spec.equations[eq_idx]
    use_attached_binding = false
    if haskey(old_eq.regimes, :binding)
        bind_eq = old_eq.regimes[:binding]
        if bind_eq.expr isa Expr && bind_eq.expr.head === :(=) &&
           length(bind_eq.expr.args) == 2 && bind_eq.expr.args[2] isa Real
            b_attached = T(bind_eq.expr.args[2])
            use_attached_binding = isapprox(b_attached, bound; atol=T(1e-12), rtol=T(1e-12))
        else
            y_test = isempty(spec.steady_state) ? zeros(T, spec.n_endog) : copy(spec.steady_state)
            y_test[var_idx] = bound
            ε0 = zeros(T, spec.n_exog)
            r_test = try
                bind_eq.residual(y_test, y_test, y_test, ε0, spec.param_values)
            catch e
                (_benign_solve_error(e) || e isa InexactError) ? T(NaN) : rethrow(e)
            end
            use_attached_binding = isfinite(r_test) && abs(r_test) <= T(1e-10)
        end
    end
    if use_attached_binding
        bind_eq = old_eq.regimes[:binding]
        bind_fn = bind_eq.residual
        bind_expr = bind_eq.expr
    else
        bind_fn = (y_t, y_lag, y_lead, epsilon, theta) -> y_t[var_idx] - bound
        bind_expr = constraint.bind_expr
    end
    new_equations = copy(spec.equations)
    new_equations[eq_idx] = _NamedEquation(old_eq.name, old_eq.defines,
                                          bind_expr, bind_fn;
                                          timing=_TimingInfo(),
                                          regimes=old_eq.regimes)

    # #223 ([T124]): forward_indices are lead VARIABLE indices — recompute the
    # set over the new equation list (the replaced equation may hold the only
    # occurrence of some lead variable; the static bound itself has no leads).
    new_fwd_vars = Set{Int}()
    for eq in new_equations
        union!(new_fwd_vars, _lead_variable_indices(eq.expr, spec.endog))
    end
    new_forward_indices = sort!(collect(new_fwd_vars))
    n_expect_new = length(new_forward_indices)

    _copy_compiled_spec(spec; equations=new_equations,
                     n_expect=n_expect_new, forward_indices=new_forward_indices)
end

# =============================================================================
# Regime Extraction (Linearized Matrices)
# =============================================================================

"""
    _extract_regime(spec::_CompiledSpec{T}) → OccBinRegime{T}

Extract the linearized coefficient matrices (A, B, C, D) from a `_CompiledSpec`
using numerical Jacobians evaluated at the steady state.

The linearized system is: `B * y_t = C * y_{t-1} + A * y_{t+1} + D * epsilon_t`

Where:
- `A` = Jacobian w.r.t. y_{t+1} (lead/expectation terms)
- `B` = Jacobian w.r.t. y_t (contemporaneous terms)
- `C` = Jacobian w.r.t. y_{t-1} (lagged terms)
- `D` = Jacobian w.r.t. epsilon_t (shock impact)

Note: Uses `_dsge_jacobian` and `_dsge_jacobian_shocks` from linearize.jl.
"""
function _extract_regime(spec::_CompiledSpec{T}) where {T}
    isempty(spec.steady_state) &&
        throw(ArgumentError("Must compute steady state first (call compute_steady_state)"))

    y_ss = spec.steady_state

    # Compute numerical Jacobians at steady state
    f_0 = _dsge_jacobian(spec, y_ss, :current)     # df/dy_t      → B
    f_1 = _dsge_jacobian(spec, y_ss, :lag)          # df/dy_{t-1}  → A (lag coefficients)
    f_lead = _dsge_jacobian(spec, y_ss, :lead)      # df/dy_{t+1}  → C (lead coefficients)
    f_eps = _dsge_jacobian_shocks(spec, y_ss)       # df/d_epsilon  → D

    # Return OccBinRegime with the convention:
    # A = f_1 (lag), B = f_0 (current), C = f_lead (lead), D = f_eps (shocks)
    OccBinRegime{T}(f_1, f_0, f_lead, f_eps)
end

"""
    _regime_constant(spec::_CompiledSpec{T}) → Vector{T}

Compute the constant (residual) vector at the steady state for a given regime.

For the reference regime, this is zero (by definition of steady state).
For the alternative (binding) regime, this is non-zero when the constraint
bound differs from the steady-state value.

The full linearized system is: A·ŷ_{t-1} + B·ŷ_t + C·ŷ_{t+1} + D·ε_t + d = 0
where d = f(y_ss, y_ss, y_ss, 0, θ) is the residual at steady state.
"""
function _regime_constant(spec::_CompiledSpec{T}) where {T}
    y_ss = spec.steady_state
    θ = spec.param_values
    ε_zero = zeros(T, spec.n_exog)
    n = spec.n_endog

    d = zeros(T, n)
    _eval_spec_residuals!(d, spec, y_ss, y_ss, y_ss, ε_zero, θ)
    return d
end

# =============================================================================
# One-Constraint OccBin Solver (Guerrieri & Iacoviello 2015)
# =============================================================================

"""
    _map_regime(violvec::BitVector) → (regimes::Vector{Int}, starts::Vector{Int})

Identify contiguous blocks of binding (1) and non-binding (0) periods from a
violation indicator vector.

# Examples
```
violvec = BitVector([0, 0, 1, 1, 1, 0, 0, 1, 0, 0])
regimes, starts = _map_regime(violvec)
# regimes = [0, 1, 0, 1, 0]
# starts  = [1, 3, 6, 8, 9]
```
"""
function _map_regime(violvec::BitVector)
    nperiods = length(violvec)
    nperiods == 0 && return (Int[], Int[])

    regimes = Int[violvec[1] ? 1 : 0]
    starts = Int[1]

    for t in 2:nperiods
        current = violvec[t] ? 1 : 0
        if current != regimes[end]
            push!(regimes, current)
            push!(starts, t)
        end
    end

    return (regimes, starts)
end

"""
    _backward_iteration(ref::OccBinRegime{T}, alt::OccBinRegime{T},
                        d_ref::Vector{T}, d_alt::Vector{T},
                        P::Matrix{T}, Q::Matrix{T},
                        violvec::BitVector, shock_path::Matrix{T})

Compute time-varying decision rules by backward iteration from the last
binding period, following Guerrieri & Iacoviello (2015).

The linearized system is: A·ŷ_{t-1} + B·ŷ_t + C·ŷ_{t+1} + D·ε_t + d = 0

where `d` is the constant (residual at steady state), zero for the reference
regime and potentially non-zero for the alternative regime when the constraint
bound differs from the steady-state value.

At the terminal boundary the unconstrained solution applies: ŷ_{t+1} = P·ŷ_t.
Substituting backward through the binding/non-binding regimes yields
time-varying policy matrices P_tv[:,:,t] and constant vectors D_tv[:,t].

# Returns
- `P_tv` — n × n × T_max array of time-varying transition matrices
- `D_tv` — n × T_max matrix of time-varying constants (includes shocks + regime constants)
- `E` — n × n_shocks impact matrix (unused, kept for API compatibility)
"""
# Last period index in `1:nperiods` with any non-zero shock realization (0 if all zero).
function _last_nonzero_shock_period(shock_path::AbstractMatrix{T}, nperiods::Int) where {T}
    nr = min(nperiods, size(shock_path, 1))
    nc = size(shock_path, 2)
    nc == 0 && return 0
    for t in nr:-1:1
        @inbounds for j in 1:nc
            !iszero(shock_path[t, j]) && return t
        end
    end
    return 0
end

# Exact perfect-foresight linear path under anticipated multi-period shocks (#1131):
# solves A·y_{t-1} + B·y_t + C·y_{t+1} + D·ε_t + d_ref = 0 with terminal law
# y_{T_shk+1} = P·y_{T_shk} by factoring (B + C·P) once and recursing D_tv backward.
function _simulate_anticipated_linear(ref::OccBinRegime{T}, d_ref::Vector{T},
                                      P::Matrix{T}, Q::Matrix{T},
                                      init::Vector{T}, shock_path::AbstractMatrix{T},
                                      nperiods::Int) where {T}
    n = size(P, 1)
    nperiods == 0 && return zeros(T, 0, n)
    T_shk = _last_nonzero_shock_period(shock_path, nperiods)
    if T_shk <= 1 && all(iszero, d_ref)
        return _simulate_linear(P, Q, init, shock_path, nperiods)
    end
    T_eff = max(T_shk, 1)
    M_ref = ref.B + ref.C * P
    F_ref = lu(M_ref; check=false)
    use_lu = issuccess(F_ref)
    inv_ref = use_lu ? Matrix{T}(undef, 0, 0) : robust_inv(M_ref)

    D_tv = zeros(T, n, T_eff)
    n_shk = size(ref.D, 2)
    rhs = zeros(T, n)
    for t in T_eff:-1:1
        copyto!(rhs, d_ref)
        if t <= size(shock_path, 1) && n_shk > 0
            mul!(rhs, ref.D, @view(shock_path[t, :]), one(T), one(T))
        end
        if t < T_eff
            mul!(rhs, ref.C, @view(D_tv[:, t + 1]), one(T), one(T))
        end
        if use_lu
            D_tv[:, t] = -(F_ref \ rhs)
        else
            D_tv[:, t] = -(inv_ref * rhs)
        end
    end

    path = zeros(T, nperiods, n)
    y_prev = copy(init)
    for t in 1:nperiods
        y_curr = P * y_prev
        if t <= T_eff
            y_curr .+= @view(D_tv[:, t])
        end
        path[t, :] = y_curr
        y_prev = y_curr
    end
    return path
end

function _backward_iteration(ref::OccBinRegime{T}, alt::OccBinRegime{T},
                             d_ref::Vector{T}, d_alt::Vector{T},
                             P::Matrix{T}, Q::Matrix{T},
                             violvec::BitVector, shock_path::Matrix{T};
                             anticipated::Bool=false) where {T}
    n = size(P, 1)
    nperiods = length(violvec)

    # Find the last binding period; when `anticipated=true`, extend backward horizon
    # to cover any anticipated post-binding shocks as well (#1131).
    T_bind = something(findlast(violvec), 0)
    T_shk = anticipated ? _last_nonzero_shock_period(shock_path, nperiods) : 0
    T_max = max(T_bind, T_shk)

    # If neither binding periods nor anticipated future shocks exist, return trivially
    if T_max == 0
        return (zeros(T, n, n, 0), zeros(T, n, 0), Q)
    end

    # Allocate time-varying decision rules
    P_tv = zeros(T, n, n, T_max)
    D_tv = zeros(T, n, T_max)

    # Start at T_max: the next period (T_max+1) uses the unconstrained P
    P_next = P  # ŷ_{T_max+1} = P · ŷ_{T_max}

    # Backward iteration from T_max down to 1
    for t in T_max:-1:1
        # Select regime for period t
        binding = violvec[t]
        rgm = binding ? alt : ref
        d = binding ? d_alt : d_ref

        # (B + C · P_next) · ŷ_t = -A · ŷ_{t-1} - D · ε_t - d - C · D_next
        invmat = robust_inv(rgm.B + rgm.C * P_next)
        P_tv[:, :, t] = -invmat * rgm.A

        if maximum(abs.(P_tv[:, :, t])) > T(1e10)
            throw(ConvergenceError("OccBin backward iteration diverged (max|P_tv| > 1e10 at period $t). " *
                  "The alternative (binding) regime is likely indeterminate. " *
                  "This commonly occurs in simple NK models at the ZLB. " *
                  "Consider adding model frictions (habits, investment adj. costs) or reducing shock magnitude."))
        end

        # Constant: D_tv_t = -invmat * (D · ε_t + d + C · D_tv_{t+1})
        # At T_max, D_tv_{t+1} = 0 (unconstrained regime has no constant in deviations)
        if t == T_max
            D_tv[:, t] = -invmat * (rgm.D * shock_path[t, :] + d)
        else
            D_tv[:, t] = -invmat * (rgm.D * shock_path[t, :] + d + rgm.C * D_tv[:, t + 1])
        end

        P_next = P_tv[:, :, t]
    end

    return (P_tv, D_tv, Q)
end

"""
    _simulate_piecewise(P_tv, D_tv, P_lin::Matrix{T}, Q_lin::Matrix{T}, init::Vector{T},
                        shock_path::Matrix{T}, nperiods::Int, T_max::Int) → Matrix{T}

Simulate the piecewise-linear path using time-varying decision rules for
periods `1..T_max` and the unconstrained linear rule `P_lin * y_{t-1} + Q_lin * ε_t`
for periods `(T_max + 1)..nperiods`.

# Returns
- `path` — `nperiods × n` matrix of simulated deviations from steady state
"""
function _simulate_piecewise(P_tv::Array{T,3}, D_tv::Matrix{T},
                             P_lin::Matrix{T}, Q_lin::Matrix{T},
                             init::Vector{T}, shock_path::Matrix{T},
                             nperiods::Int, T_max::Int) where {T}
    n = size(P_lin, 1)
    nperiods == 0 && return zeros(T, 0, n)
    T_max <= 0 && return _simulate_linear(P_lin, Q_lin, init, shock_path, nperiods)

    path = zeros(T, nperiods, n)

    # Period 1: use time-varying rule
    path[1, :] = P_tv[:, :, 1] * init + D_tv[:, 1]

    # Periods 2..T_max: time-varying rules
    for t in 2:T_max
        path[t, :] = P_tv[:, :, t] * path[t - 1, :] + D_tv[:, t]
    end

    # Periods T_max+1..nperiods: unconstrained linear rule WITH post-binding shocks
    n_shocks = size(Q_lin, 2)
    for t in (T_max + 1):nperiods
        if n_shocks > 0 && t <= size(shock_path, 1)
            path[t, :] = P_lin * path[t - 1, :] + Q_lin * shock_path[t, :]
        else
            path[t, :] = P_lin * path[t - 1, :]
        end
    end

    return path
end

# 6-argument convenience overload (zero post-binding shocks)
function _simulate_piecewise(P_tv::Array{T,3}, D_tv::Matrix{T},
                             P_lin::Matrix{T}, init::Vector{T},
                             nperiods::Int, T_max::Int) where {T}
    _simulate_piecewise(P_tv, D_tv, P_lin, zeros(T, size(P_lin, 1), 0),
                        init, zeros(T, nperiods, 0), nperiods, T_max)
end

"""
    _simulate_linear(P::Matrix{T}, Q::Matrix{T}, init::Vector{T},
                     shock_path::Matrix{T}, nperiods::Int) → Matrix{T}

Simulate the standard unconstrained linear path:
`y_t = P · y_{t-1} + Q · ε_t`

# Returns
- `path` — nperiods × n matrix of simulated deviations from steady state
"""
function _simulate_linear(P::Matrix{T}, Q::Matrix{T}, init::Vector{T},
                          shock_path::Matrix{T}, nperiods::Int) where {T}
    n = size(P, 1)
    path = zeros(T, nperiods, n)

    y_prev = init
    for t in 1:nperiods
        path[t, :] = P * y_prev + Q * shock_path[t, :]
        y_prev = path[t, :]
    end

    return path
end

function _lu_is_well_conditioned(F_lu, ::Type{T}) where {T<:AbstractFloat}
    issuccess(F_lu) || return false
    dU = abs.(diag(F_lu.U))
    dmax = maximum(dU; init=zero(T))
    dmin = minimum(dU; init=zero(T))
    return dmax > zero(T) && dmin > T(1e-12) * dmax
end

"""
    _apply_curb_retrench!(new_col::BitVector, old_col::BitVector) -> BitVector

Limit constraint relaxation to at most one period per iteration, scanning **backward**
from the end of the horizon (`nperiods:-1:1`) so a binding spell shortens from its
exit rather than opening an interior gap (Guerrieri & Iacoviello 2015).
"""
function _apply_curb_retrench!(new_col::BitVector, old_col::BitVector)
    relaxed = false
    @inbounds for t in length(old_col):-1:1
        if old_col[t] && !new_col[t]
            if relaxed
                new_col[t] = true
            else
                relaxed = true
            end
        end
    end
    return new_col
end

"""
    _evaluate_constraint(path, P, Q, shock_path, spec, constraint, violvec_current;
                         ref=nothing, d_ref=nothing, init=nothing,
                         alt_other=nothing, d_other=nothing, other_binding=nothing) → BitVector

Evaluate which periods should have `constraint` binding along the actual piecewise path.

- For **non-binding** periods: check whether the simulated level `path[t, var_idx] + ss_val`
  violates `constraint.bound`.
- For **binding** periods: compute the counterfactual (notional/shadow) value of the
  constrained variable by evaluating the single-release structural regime (`ref` in
  1-constraint OccBin, or `alt_other` when the other constraint remains binding in
  2-constraint OccBin) at the actual piecewise trajectory `(y_{t-1}, y_t, y_{t+1}, ε_t)`
  with `y_{t+1} = t < nperiods ? path[t+1, :] : P * path[t, :]`.

# Returns
- `violvec` — `BitVector` of length `nperiods`; `true` = constraint should bind
"""
function _evaluate_constraint(path::Matrix{T}, P::Matrix{T}, Q::Matrix{T},
                              shock_path::Matrix{T}, spec::_CompiledSpec{T},
                              constraint::OccBinConstraint{T},
                              violvec_current::BitVector;
                              ref::Union{Nothing,OccBinRegime{T}}=nothing,
                              d_ref::Union{Nothing,Vector{T}}=nothing,
                              init::Union{Nothing,Vector{T}}=nothing,
                              alt_other::Union{Nothing,OccBinRegime{T}}=nothing,
                              d_other::Union{Nothing,Vector{T}}=nothing,
                              other_binding::Union{Nothing,BitVector}=nothing) where {T}
    var_idx = findfirst(==(constraint.variable), spec.endog)
    nperiods = size(path, 1)
    n = size(P, 1)
    nperiods == 0 && return falses(0)

    bound = constraint.bound
    ss_val = spec.steady_state[var_idx]
    tol_c = T(1e-11) * max(one(T), abs(bound))
    init_vec = init === nothing ? zeros(T, n) : init

    ref_use = ref === nothing ? _extract_regime(spec) : ref
    d_ref_use = d_ref === nothing ? _regime_constant(spec) : d_ref
    F_ref = lu(ref_use.B; check=false)
    ref_ok = _lu_is_well_conditioned(F_ref, T)

    F_other = alt_other === nothing ? nothing : lu(alt_other.B; check=false)
    other_ok = F_other !== nothing && _lu_is_well_conditioned(F_other, T)

    eq_idx = try
        _defining_equation_index(spec, constraint.variable)
    catch e
        e isa ArgumentError ? nothing : rethrow(e)
    end

    violvec = falses(nperiods)
    for t in 1:nperiods
        if violvec_current[t]
            use_other = other_binding !== nothing && other_binding[t] && alt_other !== nothing
            rgm_rel = use_other ? alt_other : ref_use
            d_rel = use_other ? d_other : d_ref_use
            F_rel = use_other ? F_other : F_ref
            rel_ok = use_other ? other_ok : ref_ok

            y_prev = t == 1 ? init_vec : path[t - 1, :]
            y_curr = path[t, :]
            y_next = t < nperiods ? path[t + 1, :] : (P * y_curr)
            ε_t = shock_path[t, :]

            notional_dev = T(NaN)
            if rel_ok
                rhs = -(rgm_rel.A * y_prev + rgm_rel.C * y_next + rgm_rel.D * ε_t + d_rel)
                y_rel = F_rel \ rhs
                if all(isfinite, y_rel)
                    notional_dev = y_rel[var_idx]
                end
            end
            if !isfinite(notional_dev) && eq_idx !== nothing &&
               abs(rgm_rel.B[eq_idx, var_idx]) > T(1e-12)
                r_e = dot(@view(rgm_rel.A[eq_idx, :]), y_prev) +
                      dot(@view(rgm_rel.B[eq_idx, :]), y_curr) +
                      dot(@view(rgm_rel.C[eq_idx, :]), y_next) +
                      dot(@view(rgm_rel.D[eq_idx, :]), ε_t) +
                      d_rel[eq_idx]
                notional_dev = y_curr[var_idx] - r_e / rgm_rel.B[eq_idx, var_idx]
            end
            if !isfinite(notional_dev)
                notional_dev = (P * y_prev + Q * ε_t)[var_idx]
            end

            notional_val = notional_dev + ss_val
            if constraint.direction === :geq
                violvec[t] = notional_val < bound - tol_c
            else  # :leq
                violvec[t] = notional_val > bound + tol_c
            end
        else
            # Period was non-binding: use the actual simulated value
            level_val = path[t, var_idx] + ss_val
            if constraint.direction === :geq
                violvec[t] = level_val < bound - tol_c
            else  # :leq
                violvec[t] = level_val > bound + tol_c
            end
        end
    end

    return violvec
end

"""
    _guess_verify_one(ref::OccBinRegime{T}, alt::OccBinRegime{T},
                      d_ref::Vector{T}, d_alt::Vector{T},
                      P::Matrix{T}, Q::Matrix{T},
                      spec::_CompiledSpec{T}, constraint::OccBinConstraint{T},
                      shock_path::Matrix{T}, nperiods::Int;
                      init=zeros(T, size(P, 1)), maxiter::Int=100,
                      curb_retrench::Bool=false) → (path, regime_history, converged, iterations)

Run the guess-and-verify loop for a single occasionally binding constraint.
"""
function _guess_verify_one(ref::OccBinRegime{T}, alt::OccBinRegime{T},
                           d_ref::Vector{T}, d_alt::Vector{T},
                           P::Matrix{T}, Q::Matrix{T},
                           spec::_CompiledSpec{T}, constraint::OccBinConstraint{T},
                           shock_path::Matrix{T}, nperiods::Int;
                           init::Vector{T}=zeros(T, size(P, 1)),
                           maxiter::Int=100,
                           curb_retrench::Bool=false,
                           anticipated::Bool=false) where {T}
    n = size(P, 1)

    # Initial guess: no violations
    violvec = falses(nperiods)
    path = zeros(T, nperiods, n)
    converged = false
    iterations = 0
    seen = BitVector[]                    # regime patterns already visited (cycle detection)

    for iter in 1:maxiter
        iterations = iter
        violvec_old = copy(violvec)
        push!(seen, BitVector(violvec_old))

        T_bind = findlast(violvec)

        if T_bind === nothing
            # No binding periods: respect `anticipated=true` perfect-foresight expectations (#1131)
            path = anticipated ?
                _simulate_anticipated_linear(ref, d_ref, P, Q, init, shock_path, nperiods) :
                _simulate_linear(P, Q, init, shock_path, nperiods)
        else
            # Backward iteration to get time-varying decision rules (extending to post-binding anticipated shocks)
            P_tv, D_tv, _ = _backward_iteration(ref, alt, d_ref, d_alt, P, Q, violvec, shock_path;
                                                anticipated=anticipated)
            T_eff = size(D_tv, 2)
            # Simulate piecewise-linear path (retaining post-binding shocks for t > T_eff)
            path = _simulate_piecewise(P_tv, D_tv, P, Q, init, shock_path, nperiods, T_eff)
        end

        # Evaluate constraint along the actual piecewise trajectory
        violvec = _evaluate_constraint(path, P, Q, shock_path, spec, constraint, violvec_old;
                                       ref=ref, d_ref=d_ref, init=init)

        # Optionally curb retrenchment (relax at most one period from the end of the spell)
        if curb_retrench
            _apply_curb_retrench!(violvec, violvec_old)
        end

        # Check convergence: violvec hasn't changed
        if violvec == violvec_old
            converged = true
            break
        end
        # Oscillation: the new guess repeats an earlier (non-immediate) regime pattern, so
        # the fixed-point iteration is cycling and will never settle (S-21 / #224).
        if any(v -> v == violvec, seen)
            @warn "OccBin guess-and-verify is oscillating between regime patterns; " *
                  "stopping without convergence (try curb_retrench=true or a longer horizon)"
            converged = false
            break
        end
    end

    if !converged
        @warn "OccBin guess-and-verify did not converge after $maxiter iterations"
    end

    regime_history = reshape(Int.(violvec), nperiods, 1)

    return (path, regime_history, converged, iterations)
end

# =============================================================================
# HA / kind guards (#654)
# =============================================================================

"""Nominal policy-rate names OccBin may constrain on an HA aggregate block."""
const _OCCBIN_HA_NOMINAL = (:i, :R)

function _occbin_ha_error(msg::AbstractString)
    throw(ArgumentError(string(msg, " See #654.")))
end

"""Variable name of a constraint `Expr` or `OccBinConstraint`, if parseable."""
function _occbin_constraint_var(c, ::Type{T}) where {T}
    c isa OccBinConstraint && return c.variable
    if c isa Expr && c.head == :call && length(c.args) == 3
        lhs = c.args[2]
        if lhs isa Expr && lhs.head == :ref && length(lhs.args) == 2 &&
           lhs.args[1] isa Symbol && lhs.args[2] === :t
            return lhs.args[1]::Symbol
        end
    end
    c isa Expr && return _parse_constraint_expr(c, T)[1]
    return nothing
end

"""
    _occbin_check_kind!(spec, var)

Reject kinds OccBin cannot treat, and shipped real-HANK / `n_endog==0`.

`HouseholdSystem` remaps `solve(; method=:gensys)` to `:ssj` and returns
`HADSGESolution`, which has no `.G1` (it lives on `linear_solution`). Dummy CD
residuals on shipped examples are not an OccBin system. Continuous-time
state constraints stay in the HJB.
"""
function _occbin_check_kind!(spec::_CompiledSpec, var::Union{Symbol,Nothing})
    isempty(spec.agents) && return nothing
    for a in values(spec.agents)
        if a isa HouseholdSystem
            ok = spec.n_endog > 0 && var !== nothing &&
                 var in _OCCBIN_HA_NOMINAL && var in spec.endog
            ok || _occbin_ha_error(
                "OccBin on heterogeneous-agent models requires a nominal policy rate " *
                "(:i or :R) in the aggregate equations (n_endog > 0).")
        else
            _occbin_ha_error("OccBin is not implemented for agent payload $(typeof(a)).")
        end
    end
    return nothing
end

_occbin_check_kind!(spec::_CompiledSpec, c, ::Type{T}) where {T} =
    _occbin_check_kind!(spec, _occbin_constraint_var(c, T))

function _occbin_aggregate_spec(spec::_CompiledSpec{T}) where {T<:AbstractFloat}
    isempty(spec.agents) && return spec
    return _copy_compiled_spec(spec; agents=NamedTuple())
end

function _occbin_prepare_spec(spec::_CompiledSpec{T}) where {T<:AbstractFloat}
    work = _occbin_aggregate_spec(spec)
    isempty(work.steady_state) || return work
    return compute_steady_state(work)
end

"""
    _align_alt_spec(alt_spec, ref_spec) -> _CompiledSpec{T}

Align an explicit alternative-regime `_CompiledSpec` onto `ref_spec.endog`, `ref_spec.exog`,
and `ref_spec.steady_state`:
- Preserves auxiliary state equations from `ref_spec` when `alt_spec` drops lead/lag `>= 2` auxiliaries.
- Permutes/wraps `alt_spec` residual closures into `ref_spec` variable and shock ordering.
- Forces `steady_state = copy(ref_spec.steady_state)` so linearization and `_regime_constant`
  are ALWAYS evaluated around the reference steady state `y^{*,ref}` (Guerrieri & Iacoviello 2015).
"""
function _align_alt_spec(alt_spec::_CompiledSpec{T},
                         ref_spec::_CompiledSpec{T}) where {T<:AbstractFloat}
    if alt_spec.endog == ref_spec.endog && alt_spec.exog == ref_spec.exog
        return _copy_compiled_spec(alt_spec; steady_state=copy(ref_spec.steady_state))
    end

    n_ref = ref_spec.n_endog
    n_alt = alt_spec.n_endog
    ref_idx_map = Dict{Symbol,Int}(v => i for (i, v) in enumerate(ref_spec.endog))
    exog_ref_map = Dict{Symbol,Int}(v => i for (i, v) in enumerate(ref_spec.exog))

    alt_to_ref = Vector{Int}(undef, n_alt)
    for j in 1:n_alt
        v = alt_spec.endog[j]
        pos = get(ref_idx_map, v, 0)
        pos == 0 && throw(ArgumentError(
            "OccBin: alternative regime variable :$v not found in reference spec variables $(ref_spec.endog)."))
        alt_to_ref[j] = pos
    end

    alt_var_set = Set{Symbol}(alt_spec.endog)
    for v in ref_spec.original_endog
        v in alt_var_set || throw(ArgumentError(
            "OccBin: reference variable :$v is missing from alternative regime variables $(alt_spec.endog)."))
    end

    n_exog_alt = alt_spec.n_exog
    exog_to_ref = Vector{Int}(undef, n_exog_alt)
    for k in 1:n_exog_alt
        s = alt_spec.exog[k]
        pos = get(exog_ref_map, s, 0)
        pos == 0 && throw(ArgumentError(
            "OccBin: alternative regime shock :$s not found in reference spec shocks $(ref_spec.exog)."))
        exog_to_ref[k] = pos
    end

    alt_pv = alt_spec.param_values
    wrapped_alt_eqs = Vector{_NamedEquation}(undef, n_alt)
    for i in 1:n_alt
        eq_a = alt_spec.equations[i]
        fn_a = _spec_eq_callable(alt_spec, i)
        wrapped_fn = let fn = fn_a, a2r = alt_to_ref, e2r = exog_to_ref, pv = alt_pv
            (y_t, y_lag, y_lead, eps, _theta) -> begin
                yt_a  = [y_t[p] for p in a2r]
                yl_a  = [y_lag[p] for p in a2r]
                yle_a = [y_lead[p] for p in a2r]
                ep_a  = isempty(e2r) ? eltype(eps)[] : [eps[q] for q in e2r]
                fn(yt_a, yl_a, yle_a, ep_a, pv)
            end
        end
        wrapped_alt_eqs[i] = _NamedEquation(eq_a.name, eq_a.defines, eq_a.expr, wrapped_fn;
                                            timing=eq_a.timing, regimes=eq_a.regimes)
    end

    aligned_eqs = Vector{Union{Nothing,_NamedEquation}}(nothing, n_ref)
    alt_used = falses(n_alt)

    # Keep ref_spec auxiliary equations for any auxiliary states dropped in alt_spec
    for r in 1:n_ref
        eq_r = ref_spec.equations[r]
        v_def = eq_r.defines
        if v_def !== nothing && !(v_def in alt_var_set)
            aligned_eqs[r] = eq_r
        end
    end
    missing_aux = Set{Symbol}(v for v in ref_spec.endog if !(v in alt_var_set))
    if !isempty(missing_aux)
        for r in 1:n_ref
            aligned_eqs[r] !== nothing && continue
            if ref_spec.endog[r] in missing_aux
                aligned_eqs[r] = ref_spec.equations[r]
            end
        end
    end

    # Match alt equations to reference rows by `defines`, then `name`, then remaining order
    for r in 1:n_ref
        aligned_eqs[r] !== nothing && continue
        d_r = ref_spec.equations[r].defines
        d_r === nothing && continue
        idx = findfirst(i -> !alt_used[i] && wrapped_alt_eqs[i].defines === d_r, 1:n_alt)
        if idx !== nothing
            aligned_eqs[r] = wrapped_alt_eqs[idx]
            alt_used[idx] = true
        end
    end
    for r in 1:n_ref
        aligned_eqs[r] !== nothing && continue
        nm_r = ref_spec.equations[r].name
        idx = findfirst(i -> !alt_used[i] && wrapped_alt_eqs[i].name === nm_r, 1:n_alt)
        if idx !== nothing
            aligned_eqs[r] = wrapped_alt_eqs[idx]
            alt_used[idx] = true
        end
    end
    rem_alt = findall(!, alt_used)
    rem_pos = 1
    for r in 1:n_ref
        aligned_eqs[r] !== nothing && continue
        rem_pos <= length(rem_alt) || throw(ArgumentError(
            "OccBin: alternative regime equation count ($n_alt) cannot fill $n_ref reference equations after auxiliary alignment."))
        aligned_eqs[r] = wrapped_alt_eqs[rem_alt[rem_pos]]
        rem_pos += 1
    end

    final_eqs = _NamedEquation[e::_NamedEquation for e in aligned_eqs]
    new_fwd_vars = Set{Int}()
    for eq in final_eqs
        union!(new_fwd_vars, _lead_variable_indices(eq.expr, ref_spec.endog))
    end
    new_fwd = sort!(collect(new_fwd_vars))
    return _copy_compiled_spec(ref_spec;
        equations=final_eqs,
        n_expect=length(new_fwd),
        forward_indices=new_fwd,
        steady_state=copy(ref_spec.steady_state),
        compiled=nothing)
end

function _occbin_prepare_alt_spec(alt_spec::_CompiledSpec{T},
                                  ref_spec::_CompiledSpec{T}) where {T<:AbstractFloat}
    work = _occbin_aggregate_spec(alt_spec)
    return _align_alt_spec(work, ref_spec)
end

"""Attach an internal IRF callback to a copy of `spec` without altering `OccBinSolution` fields."""
function _attach_occbin_irf_callback(spec::_CompiledSpec{T}, cb::Function) where {T<:AbstractFloat}
    isempty(spec.equations) && return spec
    eq1 = spec.equations[1]
    new_regimes = copy(eq1.regimes)
    new_regimes[:occbin_irf_solver] = _NamedEquation(:occbin_irf_solver, nothing, :occbin_irf_solver, cb)
    new_eqs = copy(spec.equations)
    new_eqs[1] = _NamedEquation(eq1.name, eq1.defines, eq1.expr, eq1.residual;
                                timing=eq1.timing, regimes=new_regimes)
    return _copy_compiled_spec(spec; equations=new_eqs)
end

function _prepare_occbin_shock_path(shock_path::Matrix{T}, nperiods::Int,
                                    n_exog::Int) where {T<:AbstractFloat}
    n_cols = size(shock_path, 2)
    n_cols == n_exog || throw(DimensionMismatch(
        "occbin_solve: shock_path has $n_cols columns, expected n_exog = $n_exog."))
    out = zeros(T, nperiods, n_exog)
    n_copy = min(size(shock_path, 1), nperiods)
    if n_copy > 0 && n_exog > 0
        out[1:n_copy, :] .= @view shock_path[1:n_copy, :]
    end
    return out
end

function _solve_one_with_extend(ref_regime::OccBinRegime{T}, alt_regime::OccBinRegime{T},
                                d_ref::Vector{T}, d_alt::Vector{T},
                                P::Matrix{T}, Q::Matrix{T},
                                spec::_CompiledSpec{T}, constraint::OccBinConstraint{T},
                                shock_in::Matrix{T}, nperiods::Int, init::Vector{T};
                                max_iter::Int=100, curb_retrench::Bool=false,
                                anticipated::Bool=false,
                                warn_terminal::Bool=true,
                                truncate_to_orig::Bool=true) where {T<:AbstractFloat}
    orig_nperiods = nperiods
    shock_cur = shock_in
    pw_path, regime_history, converged, iterations =
        _guess_verify_one(ref_regime, alt_regime, d_ref, d_alt, P, Q,
                          spec, constraint, shock_cur, nperiods;
                          init=init, maxiter=max_iter, curb_retrench=curb_retrench,
                          anticipated=anticipated)

    if converged && nperiods > 0 && any(regime_history[end, :] .== 1)
        orig_pw, orig_rh = pw_path, regime_history
        orig_conv, orig_iter = converged, iterations
        max_nperiods = 2000
        extended = false
        while any(regime_history[end, :] .== 1) && nperiods < max_nperiods
            next_np = max(min(nperiods * 2, max_nperiods), size(shock_cur, 1))
            next_np <= nperiods && break
            nperiods = next_np
            new_shock_path = zeros(T, nperiods, size(shock_cur, 2))
            new_shock_path[1:size(shock_cur, 1), :] .= shock_cur
            shock_cur = new_shock_path
            ext_res = try
                _guess_verify_one(ref_regime, alt_regime, d_ref, d_alt, P, Q,
                                  spec, constraint, shock_cur, nperiods;
                                  init=init, maxiter=max_iter, curb_retrench=curb_retrench,
                                  anticipated=anticipated)
            catch e
                e isa ConvergenceError ? nothing : rethrow(e)
            end
            if ext_res === nothing
                converged = false
                break
            end
            pw_path, regime_history, converged, iterations = ext_res
            !converged && break
            extended = true
        end
        if extended && converged && !any(regime_history[end, :] .== 1)
            if truncate_to_orig
                pw_path = pw_path[1:orig_nperiods, :]
                regime_history = regime_history[1:orig_nperiods, :]
            end
        else
            pw_path, regime_history = orig_pw, orig_rh
            converged, iterations = orig_conv, orig_iter
            if warn_terminal && any(regime_history[end, :] .== 1)
                @warn "OccBin: constraint binding at terminal period ($orig_nperiods). " *
                      "Consider increasing n_periods."
            end
        end
    end

    return (pw_path, regime_history, converged, iterations)
end

function _solve_one_piecewise(ref_regime::OccBinRegime{T}, alt_regime::OccBinRegime{T},
                              d_ref::Vector{T}, d_alt::Vector{T},
                              P::Matrix{T}, Q::Matrix{T},
                              spec::_CompiledSpec{T}, constraint::OccBinConstraint{T},
                              shock_work::Matrix{T}, nperiods::Int;
                              max_iter::Int=100, curb_retrench::Bool=false,
                              anticipated::Bool=false) where {T<:AbstractFloat}
    n = spec.n_endog
    n_exog = size(shock_work, 2)
    init0 = zeros(T, n)

    # Perfect-foresight multi-period shocks (anticipated=true) OR single-period shock at t=1
    # (when ε_t = 0 for all t >= 2, sequential unanticipated equals single-shot from t=1).
    has_later_shocks = nperiods >= 2 && any(!iszero, @view shock_work[2:nperiods, :])
    if anticipated || !has_later_shocks
        return _solve_one_with_extend(ref_regime, alt_regime, d_ref, d_alt, P, Q,
                                      spec, constraint, shock_work, nperiods, init0;
                                      max_iter=max_iter, curb_retrench=curb_retrench,
                                      anticipated=anticipated,
                                      warn_terminal=true, truncate_to_orig=true)
    end

    # Guerrieri & Iacoviello (2015) §2.2 sequential unanticipated shocks:
    # at each period t, observe ε_t with E_t[ε_{t+k}] = 0 for k >= 1 and carry state y_{t-1}.
    pw_path = zeros(T, nperiods, n)
    regime_history = zeros(Int, nperiods, 1)
    y_prev = copy(init0)
    all_converged = true
    total_iters = 0

    plan_valid = false
    plan_path = zeros(T, 0, n)
    plan_rh = zeros(Int, 0, 1)
    plan_pos = 0
    base_lookahead = min(max(nperiods, 40), 200)

    for t in 1:nperiods
        has_shock_t = n_exog > 0 && any(!iszero, @view shock_work[t, :])
        if t > 1 && !has_shock_t && plan_valid && plan_pos <= size(plan_path, 1)
            pw_path[t, :] = plan_path[plan_pos, :]
            regime_history[t, :] = plan_rh[plan_pos, :]
            y_prev = pw_path[t, :]
            plan_pos += 1
        else
            H_t = max(nperiods - t + 1, base_lookahead)
            sub_shocks = zeros(T, H_t, n_exog)
            if n_exog > 0
                sub_shocks[1, :] .= @view shock_work[t, :]
            end
            sub_pw, sub_rh, sub_conv, sub_iter = _solve_one_with_extend(
                ref_regime, alt_regime, d_ref, d_alt, P, Q,
                spec, constraint, sub_shocks, H_t, y_prev;
                max_iter=max_iter, curb_retrench=curb_retrench,
                warn_terminal=(t == nperiods), truncate_to_orig=false)
            pw_path[t, :] = sub_pw[1, :]
            regime_history[t, :] = sub_rh[1, :]
            y_prev = pw_path[t, :]
            all_converged &= sub_conv
            total_iters += sub_iter
            if sub_conv && !any(sub_rh[end, :] .== 1)
                plan_path = sub_pw
                plan_rh = sub_rh
                plan_pos = 2
                plan_valid = true
            else
                plan_valid = false
            end
        end
    end

    return (pw_path, regime_history, all_converged, total_iters)
end

function _package_occbin_solution(spec::_CompiledSpec{T}, linear_path::Matrix{T},
                                  pw_path::Matrix{T}, regime_history::Matrix{Int},
                                  converged::Bool, iterations::Int,
                                  constraints::Vector{OccBinConstraint{T}}) where {T<:AbstractFloat}
    if spec.augmented
        orig_idx = _original_var_indices(spec)
        vnames = [string(s) for s in spec.original_endog]
        return OccBinSolution{T}(
            linear_path[:, orig_idx], pw_path[:, orig_idx], spec.steady_state[orig_idx],
            regime_history, converged, iterations,
            spec, vnames, constraints
        )
    else
        return OccBinSolution{T}(
            linear_path, pw_path, spec.steady_state,
            regime_history, converged, iterations,
            spec, spec.varnames, constraints
        )
    end
end

"""
G1 / impact of the OccBin reference. Never reads `HADSGESolution.G1` (#654).

For HA, the reference is gensys on the stripped aggregate block (Taylor / NKPC),
not the SSJ reduced `linear_solution` in synthetic coordinates.
"""
function _occbin_transition(sol)
    if sol isa HADSGESolution
        _occbin_ha_error(
            "OccBin on HA must use the aggregate (Taylor / NKPC) block, not " *
            "HADSGESolution.G1. Shipped real-HANK has real r only.")
    end
    return sol.G1, sol.impact
end

function _occbin_reference_solution(spec::_CompiledSpec{T}) where {T<:AbstractFloat}
    work = _occbin_prepare_spec(spec)
    sol = solve(work; method=:gensys, silent=true)
    is_determined(sol) || @warn "Reference model solution is not determined (eu=$(sol.eu))"
    return work, sol
end

"""
    occbin_solve(spec::_CompiledSpec{T}, constraint::OccBinConstraint{T};
                 shock_path::Matrix{T}=zeros(T, 40, spec.n_exog),
                 n_periods::Int=size(shock_path, 1),
                 max_iter::Int=100,
                 curb_retrench::Bool=false,
                 anticipated::Bool=false) → OccBinSolution{T}

Solve a DSGE model with a single occasionally binding constraint using the
piecewise-linear algorithm of Guerrieri & Iacoviello (2015).

# Keyword Arguments
- `shock_path` — `T_periods × n_exog` matrix of shock realizations
- `n_periods` — number of periods to simulate (default: rows of `shock_path`)
- `max_iter` — maximum guess-and-verify iterations (default: `100`)
- `curb_retrench` — limit relaxation to one period per iteration from spell exit (default: `false`)
- `anticipated` — if `false` (default, Guerrieri & Iacoviello 2015 §2.2), solve sequential
  period-by-period unanticipated shocks carrying state `y_{t-1}` with `E_t[ε_{t+k}] = 0` for
  `k >= 1`; if `true`, treat the entire `shock_path` as perfectly anticipated at `t = 1`.
"""
function occbin_solve(spec::_CompiledSpec{T}, constraint::OccBinConstraint{T};
                      shock_path::Matrix{T}=zeros(T, 40, spec.n_exog),
                      n_periods::Int=size(shock_path, 1),
                      max_iter::Int=100,
                      curb_retrench::Bool=false,
                      anticipated::Bool=false) where {T<:AbstractFloat}
    nperiods = n_periods
    _occbin_check_kind!(spec, constraint.variable)
    spec, sol = _occbin_reference_solution(spec)
    P, Q = _occbin_transition(sol)

    # Derive alternative regime (constraint binding)
    alt_spec = _derive_alternative_regime(spec, constraint)

    # Extract linearized coefficient matrices and constants around spec.steady_state
    ref_regime = _extract_regime(spec)
    alt_regime = _extract_regime(alt_spec)
    d_ref = _regime_constant(spec)
    d_alt = _regime_constant(alt_spec)

    shock_work = _prepare_occbin_shock_path(shock_path, nperiods, spec.n_exog)
    init = zeros(T, spec.n_endog)
    linear_path = anticipated ?
        _simulate_anticipated_linear(ref_regime, d_ref, P, Q, init, shock_work, nperiods) :
        _simulate_linear(P, Q, init, shock_work, nperiods)

    pw_path, regime_history, converged, iterations = _solve_one_piecewise(
        ref_regime, alt_regime, d_ref, d_alt, P, Q,
        spec, constraint, shock_work, nperiods;
        max_iter=max_iter, curb_retrench=curb_retrench, anticipated=anticipated)

    return _package_occbin_solution(spec, linear_path, pw_path, regime_history,
                                    converged, iterations, [constraint])
end

function occbin_solve(spec::_CompiledSpec{T}, expr::Expr; kwargs...) where {T<:AbstractFloat}
    _occbin_check_kind!(spec, expr, T)
    occbin_solve(spec, parse_constraint(expr, spec); kwargs...)
end

function occbin_solve(spec::_CompiledSpec{T}, expr::Expr, alt_spec::_CompiledSpec{T}; kwargs...) where {T<:AbstractFloat}
    _occbin_check_kind!(spec, expr, T)
    occbin_solve(spec, parse_constraint(expr, spec), alt_spec; kwargs...)
end

"""
    occbin_solve(spec::_CompiledSpec{T}, constraint::OccBinConstraint{T},
                 alt_spec::_CompiledSpec{T}; kwargs...) → OccBinSolution{T}

Variant that accepts an explicit alternative regime specification instead of
deriving it automatically from the constraint. `alt_spec` is aligned onto
`spec.endog` and linearized around `spec.steady_state` (`y^{*,ref}`).
"""
function occbin_solve(spec::_CompiledSpec{T}, constraint::OccBinConstraint{T},
                      alt_spec::_CompiledSpec{T};
                      shock_path::Matrix{T}=zeros(T, 40, spec.n_exog),
                      n_periods::Int=size(shock_path, 1),
                      max_iter::Int=100,
                      curb_retrench::Bool=false,
                      anticipated::Bool=false) where {T<:AbstractFloat}
    nperiods = n_periods
    _occbin_check_kind!(spec, constraint.variable)
    spec, sol = _occbin_reference_solution(spec)
    P, Q = _occbin_transition(sol)
    alt_prepared = _occbin_prepare_alt_spec(alt_spec, spec)

    # Extract regimes and constants around spec.steady_state
    ref_regime = _extract_regime(spec)
    alt_regime = _extract_regime(alt_prepared)
    d_ref = _regime_constant(spec)
    d_alt = _regime_constant(alt_prepared)

    shock_work = _prepare_occbin_shock_path(shock_path, nperiods, spec.n_exog)
    init = zeros(T, spec.n_endog)
    linear_path = anticipated ?
        _simulate_anticipated_linear(ref_regime, d_ref, P, Q, init, shock_work, nperiods) :
        _simulate_linear(P, Q, init, shock_work, nperiods)

    pw_path, regime_history, converged, iterations = _solve_one_piecewise(
        ref_regime, alt_regime, d_ref, d_alt, P, Q,
        spec, constraint, shock_work, nperiods;
        max_iter=max_iter, curb_retrench=curb_retrench, anticipated=anticipated)

    # Retain explicit alt_spec for downstream irf(sol, H) calls
    spec_out = let sp_ref = spec, c_ref = constraint, a_ref = alt_prepared
        _attach_occbin_irf_callback(spec, (horizon::Int, shock, shock_size::Real,
                                           mi::Int, cr::Bool, ant::Bool) -> begin
            s_idx = _resolve_occbin_shock(shock, sp_ref, "irf")
            sp_irf = zeros(T, horizon, sp_ref.n_exog)
            horizon >= 1 && (sp_irf[1, s_idx] = T(shock_size))
            sol_irf = occbin_solve(sp_ref, c_ref, a_ref;
                                   shock_path=sp_irf, n_periods=horizon,
                                   max_iter=mi, curb_retrench=cr, anticipated=ant)
            OccBinIRF{T}(sol_irf.linear_path, sol_irf.piecewise_path,
                         sol_irf.regime_history, sol_irf.varnames,
                         string(sp_ref.exog[s_idx]))
        end)
    end

    return _package_occbin_solution(spec_out, linear_path, pw_path, regime_history,
                                    converged, iterations, [constraint])
end

# =============================================================================
# Two-Constraint OccBin Solver (Guerrieri & Iacoviello 2015)
# =============================================================================

"""
    _find_last_binding_two(violvec::BitMatrix) → Int

Find the last period where either constraint binds in a two-constraint setting.

# Returns
- The index of the last period where `violvec[t, 1]` or `violvec[t, 2]` is true,
  or 0 if no constraint ever binds.
"""
function _find_last_binding_two(violvec::BitMatrix)
    nperiods = size(violvec, 1)
    for t in nperiods:-1:1
        if violvec[t, 1] || violvec[t, 2]
            return t
        end
    end
    return 0
end

"""
    _backward_iteration_two(ref, alt1, alt2, alt12,
                             d_ref, d_alt1, d_alt2, d_alt12,
                             P, Q, violvec::BitMatrix, shock_path)

Compute time-varying decision rules by backward iteration for the two-constraint
case, following Guerrieri & Iacoviello (2015).

For each period t, the regime is selected based on (violvec[t,1], violvec[t,2]):
- (false, false) → reference regime (ref, d_ref)
- (true,  false) → alternative 1 (alt1, d_alt1)  — constraint 1 binding
- (false, true)  → alternative 2 (alt2, d_alt2)  — constraint 2 binding
- (true,  true)  → alternative 12 (alt12, d_alt12) — both constraints binding

# Returns
- `P_tv` — n × n × T_max array of time-varying transition matrices
- `D_tv` — n × T_max matrix of time-varying constants
- `E` — n × n_shocks impact matrix (for API compatibility)
"""
function _backward_iteration_two(ref::OccBinRegime{T}, alt1::OccBinRegime{T},
                                  alt2::OccBinRegime{T}, alt12::OccBinRegime{T},
                                  d_ref::Vector{T}, d_alt1::Vector{T},
                                  d_alt2::Vector{T}, d_alt12::Vector{T},
                                  P::Matrix{T}, Q::Matrix{T},
                                  violvec::BitMatrix, shock_path::Matrix{T};
                                  anticipated::Bool=false) where {T}
    n = size(P, 1)
    nperiods = size(violvec, 1)

    # Find the last binding period (either constraint), extending to post-binding
    # anticipated shocks when `anticipated=true` (#1131).
    T_bind = _find_last_binding_two(violvec)
    T_shk = anticipated ? _last_nonzero_shock_period(shock_path, nperiods) : 0
    T_max = max(T_bind, T_shk)

    # If no binding periods or anticipated future shocks, return trivially
    if T_max == 0
        return (zeros(T, n, n, 0), zeros(T, n, 0), Q)
    end

    # Allocate time-varying decision rules
    P_tv = zeros(T, n, n, T_max)
    D_tv = zeros(T, n, T_max)

    # Start at T_max: the next period uses the unconstrained P
    P_next = P

    # Backward iteration from T_max down to 1
    for t in T_max:-1:1
        # Select regime for period t based on (c1_binding, c2_binding)
        c1 = violvec[t, 1]
        c2 = violvec[t, 2]

        if c1 && c2
            rgm = alt12
            d = d_alt12
        elseif c1
            rgm = alt1
            d = d_alt1
        elseif c2
            rgm = alt2
            d = d_alt2
        else
            rgm = ref
            d = d_ref
        end

        # (B + C · P_next) · ŷ_t = -A · ŷ_{t-1} - D · ε_t - d - C · D_next
        invmat = robust_inv(rgm.B + rgm.C * P_next)
        P_tv[:, :, t] = -invmat * rgm.A

        if maximum(abs.(P_tv[:, :, t])) > T(1e10)
            throw(ConvergenceError("OccBin backward iteration diverged (max|P_tv| > 1e10 at period $t). " *
                  "The alternative (binding) regime is likely indeterminate. " *
                  "Consider adding model frictions or reducing shock magnitude."))
        end

        # Constant: D_tv_t = -invmat * (D · ε_t + d + C · D_tv_{t+1})
        if t == T_max
            D_tv[:, t] = -invmat * (rgm.D * shock_path[t, :] + d)
        else
            D_tv[:, t] = -invmat * (rgm.D * shock_path[t, :] + d + rgm.C * D_tv[:, t + 1])
        end

        P_next = P_tv[:, :, t]
    end

    return (P_tv, D_tv, Q)
end

"""
    _guess_verify_two(ref, alt1, alt2, alt12,
                       d_ref, d_alt1, d_alt2, d_alt12,
                       P, Q, spec, c1, c2, shock_path, nperiods;
                       maxiter=100, curb_retrench=false)

Run the guess-and-verify loop for two occasionally binding constraints.

1. Initial guess: violvec = falses(nperiods, 2)
2. Backward iteration (4 regimes) → time-varying decision rules
3. Simulate piecewise-linear path
4. Evaluate both constraints independently → new violvec
5. Repeat until violvec converges or maxiter reached

When `curb_retrench=true`, each constraint can only relax (switch from binding
to non-binding) by one period per iteration, which helps prevent oscillation.

# Returns
- `path` — nperiods × n simulated piecewise-linear path (deviations from SS)
- `regime_history` — nperiods × 2 matrix of regime indicators (0=slack, 1=binding)
- `converged` — whether the guess-and-verify loop converged
- `iterations` — number of iterations used
"""
function _guess_verify_two(ref::OccBinRegime{T}, alt1::OccBinRegime{T},
                            alt2::OccBinRegime{T}, alt12::OccBinRegime{T},
                            d_ref::Vector{T}, d_alt1::Vector{T},
                            d_alt2::Vector{T}, d_alt12::Vector{T},
                            P::Matrix{T}, Q::Matrix{T},
                            spec::_CompiledSpec{T}, c1::OccBinConstraint{T},
                            c2::OccBinConstraint{T},
                            shock_path::Matrix{T}, nperiods::Int;
                            init::Vector{T}=zeros(T, size(P, 1)),
                            maxiter::Int=100, curb_retrench::Bool=false,
                            anticipated::Bool=false) where {T}
    n = size(P, 1)

    # Initial guess: no violations for either constraint
    violvec = falses(nperiods, 2)
    path = zeros(T, nperiods, n)
    converged = false
    iterations = 0
    seen = BitMatrix[]                    # regime patterns already visited (cycle detection)

    for iter in 1:maxiter
        iterations = iter
        violvec_old = copy(violvec)
        push!(seen, BitMatrix(violvec_old))

        T_bind = _find_last_binding_two(violvec)

        if T_bind == 0
            # No binding periods: respect `anticipated=true` perfect-foresight expectations (#1131)
            path = anticipated ?
                _simulate_anticipated_linear(ref, d_ref, P, Q, init, shock_path, nperiods) :
                _simulate_linear(P, Q, init, shock_path, nperiods)
        else
            # Backward iteration with 4 regimes (extending to post-binding anticipated shocks)
            P_tv, D_tv, _ = _backward_iteration_two(ref, alt1, alt2, alt12,
                                                      d_ref, d_alt1, d_alt2, d_alt12,
                                                      P, Q, violvec, shock_path;
                                                      anticipated=anticipated)
            T_eff = size(D_tv, 2)
            # Simulate piecewise-linear path (retaining post-binding shocks for t > T_eff)
            path = _simulate_piecewise(P_tv, D_tv, P, Q, init, shock_path, nperiods, T_eff)
        end

        # Evaluate each constraint using single-release regimes along the piecewise path:
        # releasing c1 while c2 binds uses alt2 (0,1); releasing c2 while c1 binds uses alt1 (1,0).
        violvec_c1_old = BitVector(violvec_old[:, 1])
        violvec_c2_old = BitVector(violvec_old[:, 2])

        violvec_c1_new = _evaluate_constraint(path, P, Q, shock_path, spec, c1, violvec_c1_old;
                                              ref=ref, d_ref=d_ref, init=init,
                                              alt_other=alt2, d_other=d_alt2,
                                              other_binding=violvec_c2_old)
        violvec_c2_new = _evaluate_constraint(path, P, Q, shock_path, spec, c2, violvec_c2_old;
                                              ref=ref, d_ref=d_ref, init=init,
                                              alt_other=alt1, d_other=d_alt1,
                                              other_binding=violvec_c1_old)

        # Apply curb_retrench backward from spell exit (nperiods:-1:1)
        if curb_retrench
            _apply_curb_retrench!(violvec_c1_new, violvec_c1_old)
            _apply_curb_retrench!(violvec_c2_new, violvec_c2_old)
        end

        # Assemble new violvec
        violvec_new = falses(nperiods, 2)
        violvec_new[:, 1] = violvec_c1_new
        violvec_new[:, 2] = violvec_c2_new

        # Check convergence: violvec hasn't changed
        if violvec_new == violvec_old
            violvec = violvec_new
            converged = true
            break
        end

        # Cycle detection: stop immediately if repeating an earlier regime pattern
        if any(v -> v == violvec_new, seen)
            @warn "OccBin two-constraint guess-and-verify is oscillating between regime patterns; " *
                  "stopping without convergence (try curb_retrench=true or a longer horizon)"
            violvec = violvec_new
            converged = false
            break
        end

        violvec = violvec_new
    end

    if !converged
        @warn "OccBin two-constraint guess-and-verify did not converge after $maxiter iterations"
    end

    regime_history = Matrix{Int}(violvec)

    return (path, regime_history, converged, iterations)
end

function _solve_two_with_extend(ref_regime::OccBinRegime{T}, alt1_regime::OccBinRegime{T},
                                alt2_regime::OccBinRegime{T}, alt12_regime::OccBinRegime{T},
                                d_ref::Vector{T}, d_alt1::Vector{T},
                                d_alt2::Vector{T}, d_alt12::Vector{T},
                                P::Matrix{T}, Q::Matrix{T},
                                spec::_CompiledSpec{T}, c1::OccBinConstraint{T},
                                c2::OccBinConstraint{T},
                                shock_in::Matrix{T}, nperiods::Int, init::Vector{T};
                                max_iter::Int=100, curb_retrench::Bool=false,
                                anticipated::Bool=false,
                                warn_terminal::Bool=true,
                                truncate_to_orig::Bool=true) where {T<:AbstractFloat}
    orig_nperiods = nperiods
    shock_cur = shock_in
    pw_path, regime_history, converged, iterations =
        _guess_verify_two(ref_regime, alt1_regime, alt2_regime, alt12_regime,
                          d_ref, d_alt1, d_alt2, d_alt12,
                          P, Q, spec, c1, c2, shock_cur, nperiods;
                          init=init, maxiter=max_iter, curb_retrench=curb_retrench,
                          anticipated=anticipated)

    _terminal_binding_two(rh) = size(rh, 1) > 0 && (rh[end, 1] == 1 || rh[end, 2] == 1)
    if converged && _terminal_binding_two(regime_history)
        orig_pw, orig_rh = pw_path, regime_history
        orig_conv, orig_iter = converged, iterations
        max_nperiods = 2000
        extended = false
        while _terminal_binding_two(regime_history) && nperiods < max_nperiods
            next_np = max(min(nperiods * 2, max_nperiods), size(shock_cur, 1))
            next_np <= nperiods && break
            nperiods = next_np
            new_shock_path = zeros(T, nperiods, size(shock_cur, 2))
            new_shock_path[1:size(shock_cur, 1), :] .= shock_cur
            shock_cur = new_shock_path
            ext_res = try
                _guess_verify_two(ref_regime, alt1_regime, alt2_regime, alt12_regime,
                                  d_ref, d_alt1, d_alt2, d_alt12,
                                  P, Q, spec, c1, c2, shock_cur, nperiods;
                                  init=init, maxiter=max_iter, curb_retrench=curb_retrench,
                                  anticipated=anticipated)
            catch e
                e isa ConvergenceError ? nothing : rethrow(e)
            end
            if ext_res === nothing
                converged = false
                break
            end
            pw_path, regime_history, converged, iterations = ext_res
            !converged && break
            extended = true
        end
        if extended && converged && !_terminal_binding_two(regime_history)
            if truncate_to_orig
                pw_path = pw_path[1:orig_nperiods, :]
                regime_history = regime_history[1:orig_nperiods, :]
            end
        else
            pw_path, regime_history = orig_pw, orig_rh
            converged, iterations = orig_conv, orig_iter
            if warn_terminal && _terminal_binding_two(regime_history)
                @warn "OccBin: constraint binding at terminal period ($orig_nperiods). " *
                      "Consider increasing n_periods."
            end
        end
    end

    return (pw_path, regime_history, converged, iterations)
end

function _solve_two_piecewise(ref_regime::OccBinRegime{T}, alt1_regime::OccBinRegime{T},
                              alt2_regime::OccBinRegime{T}, alt12_regime::OccBinRegime{T},
                              d_ref::Vector{T}, d_alt1::Vector{T},
                              d_alt2::Vector{T}, d_alt12::Vector{T},
                              P::Matrix{T}, Q::Matrix{T},
                              spec::_CompiledSpec{T}, c1::OccBinConstraint{T},
                              c2::OccBinConstraint{T},
                              shock_work::Matrix{T}, nperiods::Int;
                              max_iter::Int=100, curb_retrench::Bool=false,
                              anticipated::Bool=false) where {T<:AbstractFloat}
    n = spec.n_endog
    n_exog = size(shock_work, 2)
    init0 = zeros(T, n)

    has_later_shocks = nperiods >= 2 && any(!iszero, @view shock_work[2:nperiods, :])
    if anticipated || !has_later_shocks
        return _solve_two_with_extend(ref_regime, alt1_regime, alt2_regime, alt12_regime,
                                      d_ref, d_alt1, d_alt2, d_alt12,
                                      P, Q, spec, c1, c2, shock_work, nperiods, init0;
                                      max_iter=max_iter, curb_retrench=curb_retrench,
                                      anticipated=anticipated,
                                      warn_terminal=true, truncate_to_orig=true)
    end

    pw_path = zeros(T, nperiods, n)
    regime_history = zeros(Int, nperiods, 2)
    y_prev = copy(init0)
    all_converged = true
    total_iters = 0

    plan_valid = false
    plan_path = zeros(T, 0, n)
    plan_rh = zeros(Int, 0, 2)
    plan_pos = 0
    base_lookahead = min(max(nperiods, 40), 200)

    for t in 1:nperiods
        has_shock_t = n_exog > 0 && any(!iszero, @view shock_work[t, :])
        if t > 1 && !has_shock_t && plan_valid && plan_pos <= size(plan_path, 1)
            pw_path[t, :] = plan_path[plan_pos, :]
            regime_history[t, :] = plan_rh[plan_pos, :]
            y_prev = pw_path[t, :]
            plan_pos += 1
        else
            H_t = max(nperiods - t + 1, base_lookahead)
            sub_shocks = zeros(T, H_t, n_exog)
            if n_exog > 0
                sub_shocks[1, :] .= @view shock_work[t, :]
            end
            sub_pw, sub_rh, sub_conv, sub_iter = _solve_two_with_extend(
                ref_regime, alt1_regime, alt2_regime, alt12_regime,
                d_ref, d_alt1, d_alt2, d_alt12,
                P, Q, spec, c1, c2, sub_shocks, H_t, y_prev;
                max_iter=max_iter, curb_retrench=curb_retrench,
                warn_terminal=(t == nperiods), truncate_to_orig=false)
            pw_path[t, :] = sub_pw[1, :]
            regime_history[t, :] = sub_rh[1, :]
            y_prev = pw_path[t, :]
            all_converged &= sub_conv
            total_iters += sub_iter
            if sub_conv && !(sub_rh[end, 1] == 1 || sub_rh[end, 2] == 1)
                plan_path = sub_pw
                plan_rh = sub_rh
                plan_pos = 2
                plan_valid = true
            else
                plan_valid = false
            end
        end
    end

    return (pw_path, regime_history, all_converged, total_iters)
end

"""
    occbin_solve(spec::_CompiledSpec{T}, c1::OccBinConstraint{T}, c2::OccBinConstraint{T};
                 shock_path, n_periods, max_iter, curb_retrench, anticipated) → OccBinSolution{T}

Solve a DSGE model with two occasionally binding constraints using the
piecewise-linear algorithm of Guerrieri & Iacoviello (2015).
"""
function occbin_solve(spec::_CompiledSpec{T}, e1::Expr, e2::Expr; kwargs...) where {T<:AbstractFloat}
    _occbin_check_kind!(spec, e1, T)
    _occbin_check_kind!(spec, e2, T)
    occbin_solve(spec, parse_constraint(e1, spec), parse_constraint(e2, spec); kwargs...)
end

function occbin_solve(spec::_CompiledSpec{T}, c1::OccBinConstraint{T}, c2::OccBinConstraint{T};
                      shock_path::Matrix{T}=zeros(T, 40, spec.n_exog),
                      n_periods::Int=size(shock_path, 1),
                      max_iter::Int=100,
                      curb_retrench::Bool=false,
                      anticipated::Bool=false) where {T<:AbstractFloat}
    nperiods = n_periods
    _occbin_check_kind!(spec, c1.variable)
    _occbin_check_kind!(spec, c2.variable)
    spec, sol = _occbin_reference_solution(spec)
    P, Q = _occbin_transition(sol)

    # Collision: two constraints that replace the same named defining equation cannot be
    # stacked sequentially. Require the explicit Dict overload.
    eq1 = _defining_equation_index(spec, c1.variable)
    eq2 = _defining_equation_index(spec, c2.variable)
    eq1 == eq2 && throw(ArgumentError(
        "OccBin: constraints on :$(c1.variable) and :$(c2.variable) replace the same defining " *
        "equation ($(spec.equations[eq1].name)). Pass explicit alternative regimes via the " *
        "Dict overload: occbin_solve(spec, c1, c2, Dict((1,0)=>alt1, (0,1)=>alt2, (1,1)=>alt12); ...)."))

    # Derive 3 alternative regime specifications
    alt1_spec = _derive_alternative_regime(spec, c1)
    alt2_spec = _derive_alternative_regime(spec, c2)
    alt12_spec = _derive_alternative_regime(alt1_spec, c2)

    ref_regime = _extract_regime(spec)
    alt1_regime = _extract_regime(alt1_spec)
    alt2_regime = _extract_regime(alt2_spec)
    alt12_regime = _extract_regime(alt12_spec)

    d_ref = _regime_constant(spec)
    d_alt1 = _regime_constant(alt1_spec)
    d_alt2 = _regime_constant(alt2_spec)
    d_alt12 = _regime_constant(alt12_spec)

    shock_work = _prepare_occbin_shock_path(shock_path, nperiods, spec.n_exog)
    init = zeros(T, spec.n_endog)
    linear_path = anticipated ?
        _simulate_anticipated_linear(ref_regime, d_ref, P, Q, init, shock_work, nperiods) :
        _simulate_linear(P, Q, init, shock_work, nperiods)

    pw_path, regime_history, converged, iterations = _solve_two_piecewise(
        ref_regime, alt1_regime, alt2_regime, alt12_regime,
        d_ref, d_alt1, d_alt2, d_alt12,
        P, Q, spec, c1, c2, shock_work, nperiods;
        max_iter=max_iter, curb_retrench=curb_retrench, anticipated=anticipated)

    return _package_occbin_solution(spec, linear_path, pw_path, regime_history,
                                    converged, iterations, [c1, c2])
end

"""
    occbin_solve(spec::_CompiledSpec{T}, c1::OccBinConstraint{T}, c2::OccBinConstraint{T},
                 alt_specs::Dict; kwargs...) → OccBinSolution{T}

Variant that accepts explicit alternative regime specifications as a Dict mapping
regime indicators `(1,0)`, `(0,1)`, `(1,1)` to `_CompiledSpec`. Each alternative
spec is aligned onto `spec.endog` and linearized around `spec.steady_state`.
"""
function occbin_solve(spec::_CompiledSpec{T}, c1::OccBinConstraint{T}, c2::OccBinConstraint{T},
                      alt_specs::Dict;
                      shock_path::Matrix{T}=zeros(T, 40, spec.n_exog),
                      n_periods::Int=size(shock_path, 1),
                      max_iter::Int=100,
                      curb_retrench::Bool=false,
                      anticipated::Bool=false) where {T<:AbstractFloat}
    nperiods = n_periods
    _occbin_check_kind!(spec, c1.variable)
    _occbin_check_kind!(spec, c2.variable)
    spec, sol = _occbin_reference_solution(spec)
    P, Q = _occbin_transition(sol)

    haskey(alt_specs, (1, 0)) || throw(ArgumentError("alt_specs must contain key (1,0) for constraint 1 binding"))
    haskey(alt_specs, (0, 1)) || throw(ArgumentError("alt_specs must contain key (0,1) for constraint 2 binding"))
    haskey(alt_specs, (1, 1)) || throw(ArgumentError("alt_specs must contain key (1,1) for both constraints binding"))

    alt1_spec = _occbin_prepare_alt_spec(alt_specs[(1, 0)], spec)
    alt2_spec = _occbin_prepare_alt_spec(alt_specs[(0, 1)], spec)
    alt12_spec = _occbin_prepare_alt_spec(alt_specs[(1, 1)], spec)

    ref_regime = _extract_regime(spec)
    alt1_regime = _extract_regime(alt1_spec)
    alt2_regime = _extract_regime(alt2_spec)
    alt12_regime = _extract_regime(alt12_spec)

    d_ref = _regime_constant(spec)
    d_alt1 = _regime_constant(alt1_spec)
    d_alt2 = _regime_constant(alt2_spec)
    d_alt12 = _regime_constant(alt12_spec)

    shock_work = _prepare_occbin_shock_path(shock_path, nperiods, spec.n_exog)
    init = zeros(T, spec.n_endog)
    linear_path = anticipated ?
        _simulate_anticipated_linear(ref_regime, d_ref, P, Q, init, shock_work, nperiods) :
        _simulate_linear(P, Q, init, shock_work, nperiods)

    pw_path, regime_history, converged, iterations = _solve_two_piecewise(
        ref_regime, alt1_regime, alt2_regime, alt12_regime,
        d_ref, d_alt1, d_alt2, d_alt12,
        P, Q, spec, c1, c2, shock_work, nperiods;
        max_iter=max_iter, curb_retrench=curb_retrench, anticipated=anticipated)

    alt_dict_prep = Dict{Tuple{Int,Int},_CompiledSpec{T}}(
        (1, 0) => alt1_spec, (0, 1) => alt2_spec, (1, 1) => alt12_spec)
    spec_out = let sp_ref = spec, c1_ref = c1, c2_ref = c2, ad_ref = alt_dict_prep
        _attach_occbin_irf_callback(spec, (horizon::Int, shock, shock_size::Real,
                                           mi::Int, cr::Bool, ant::Bool) -> begin
            s_idx = _resolve_occbin_shock(shock, sp_ref, "irf")
            sp_irf = zeros(T, horizon, sp_ref.n_exog)
            horizon >= 1 && (sp_irf[1, s_idx] = T(shock_size))
            sol_irf = occbin_solve(sp_ref, c1_ref, c2_ref, ad_ref;
                                   shock_path=sp_irf, n_periods=horizon,
                                   max_iter=mi, curb_retrench=cr, anticipated=ant)
            OccBinIRF{T}(sol_irf.linear_path, sol_irf.piecewise_path,
                         sol_irf.regime_history, sol_irf.varnames,
                         string(sp_ref.exog[s_idx]))
        end)
    end

    return _package_occbin_solution(spec_out, linear_path, pw_path, regime_history,
                                    converged, iterations, [c1, c2])
end

function _resolve_occbin_shock(shock::Union{Int,Symbol,String}, spec::_CompiledSpec,
                                fname::AbstractString)
    if shock isa Int
        1 <= shock <= spec.n_exog || throw(ArgumentError(
            "$fname: shock=$shock out of range [1, $(spec.n_exog)]"))
        return shock
    end
    sym = Symbol(shock)
    idx = findfirst(==(sym), spec.exog)
    idx === nothing && throw(ArgumentError(
        "$fname: unknown shock :$sym; available shocks: $(spec.exog)"))
    return idx
end

"""
    occbin_irf(spec::_CompiledSpec{T}, constraint::OccBinConstraint{T},
               shock::Union{Int,Symbol,String}, horizon::Int;
               shock_size::Real=one(T), max_iter::Int=100) → OccBinIRF{T}

Compute impulse response functions under an occasionally binding constraint.

Compares the unconstrained linear IRF with the piecewise-linear OccBin IRF.

# Arguments
- `spec` — DSGE model specification
- `constraint` — the occasionally binding constraint
- `shock` — shock index (1-based) or name (`Symbol` / `String`) to perturb
- `horizon` — number of periods for the IRF

# Keyword Arguments
- `shock_size` — size of the shock (default: 1.0)
- `max_iter` — max guess-and-verify iterations (default: 100)
"""
function occbin_irf(spec::_CompiledSpec{T}, constraint::OccBinConstraint{T},
                    shock::Union{Int,Symbol,String}, horizon::Int;
                    shock_size::Real=one(T), max_iter::Int=100,
                    curb_retrench::Bool=false,
                    anticipated::Bool=false) where {T<:AbstractFloat}
    s_idx = _resolve_occbin_shock(shock, spec, "occbin_irf")

    shock_path = zeros(T, horizon, spec.n_exog)
    horizon >= 1 && (shock_path[1, s_idx] = T(shock_size))

    sol = occbin_solve(spec, constraint; shock_path=shock_path,
                       n_periods=horizon, max_iter=max_iter,
                       curb_retrench=curb_retrench, anticipated=anticipated)

    shock_name = string(spec.exog[s_idx])
    OccBinIRF{T}(sol.linear_path, sol.piecewise_path, sol.regime_history,
                  sol.varnames, shock_name)
end

"""
    occbin_irf(spec::_CompiledSpec{T}, c1::OccBinConstraint{T}, c2::OccBinConstraint{T},
               shock::Union{Int,Symbol,String}, horizon::Int;
               shock_size::Real=one(T), max_iter::Int=100,
               curb_retrench::Bool=false, anticipated::Bool=false) → OccBinIRF{T}

Two-constraint variant of OccBin IRF.
"""
function occbin_irf(spec::_CompiledSpec{T}, c1::OccBinConstraint{T}, c2::OccBinConstraint{T},
                    shock::Union{Int,Symbol,String}, horizon::Int;
                    shock_size::Real=one(T), max_iter::Int=100,
                    curb_retrench::Bool=false,
                    anticipated::Bool=false) where {T<:AbstractFloat}
    s_idx = _resolve_occbin_shock(shock, spec, "occbin_irf")

    shock_path = zeros(T, horizon, spec.n_exog)
    horizon >= 1 && (shock_path[1, s_idx] = T(shock_size))

    sol = occbin_solve(spec, c1, c2; shock_path=shock_path,
                       n_periods=horizon, max_iter=max_iter,
                       curb_retrench=curb_retrench, anticipated=anticipated)

    shock_name = string(spec.exog[s_idx])
    OccBinIRF{T}(sol.linear_path, sol.piecewise_path, sol.regime_history,
                  sol.varnames, shock_name)
end

"""
    irf(sol::OccBinSolution{T}, horizon::Int;
        shock::Union{Int,Symbol,String}=1, shock_size::Real=one(T),
        max_iter::Int=100, curb_retrench::Bool=false, anticipated::Bool=false) → OccBinIRF{T}

Compute OccBin IRF from a solved OccBin model. Uses the constraint(s), explicit alternative
regimes (if any), or HA sequence-space solver retained in `sol`. Preferred over `occbin_irf`.

# Keyword Arguments
- `shock::Union{Int,Symbol,String}=1`: shock index or name.
- `shock_size::Real=one(T)`: initial shock impulse size in standard deviations.
- `max_iter::Int=100`: maximum OccBin guess-and-verify regime iterations.
- `curb_retrench::Bool=false`: slow regime retrenchment by one period per iteration to prevent cycling.
- `anticipated::Bool=false`: whether future shocks along a multi-period path are anticipated at `t = 1`.
"""
function irf(sol::OccBinSolution{T}, horizon::Int;
             shock::Union{Int,Symbol,String}=1, shock_size::Real=one(T),
             max_iter::Int=100, curb_retrench::Bool=false,
             anticipated::Bool=false) where {T<:AbstractFloat}
    if !isempty(sol.spec.equations) && haskey(sol.spec.equations[1].regimes, :occbin_irf_solver)
        cb = sol.spec.equations[1].regimes[:occbin_irf_solver].residual
        return cb(horizon, shock, shock_size, max_iter, curb_retrench, anticipated)
    end
    if length(sol.constraints) == 1
        occbin_irf(sol.spec, sol.constraints[1], shock, horizon;
                   shock_size=shock_size, max_iter=max_iter,
                   curb_retrench=curb_retrench, anticipated=anticipated)
    elseif length(sol.constraints) == 2
        occbin_irf(sol.spec, sol.constraints[1], sol.constraints[2],
                   shock, horizon; shock_size=shock_size, max_iter=max_iter,
                   curb_retrench=curb_retrench, anticipated=anticipated)
    else
        throw(ArgumentError(
            "irf(::OccBinSolution): expected 1 or 2 constraints, got $(length(sol.constraints)) — pass an OccBinSolution with 1 or 2 constraints."))
    end
end
