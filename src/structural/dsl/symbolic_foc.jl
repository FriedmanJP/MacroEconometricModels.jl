# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Pure-Julia symbolic differentiation (`sym_diff`), algebraic simplification, and
automatic intertemporal Euler/FOC derivation (`OptimizeFOCPass`) over
[`SymExpr`](@ref) trees (`DSL-02`, #998).

Requires zero external symbolic-algebra packages.
"""

# =============================================================================
# Algebraic Simplification & Time Shifting Over SymExpr
# =============================================================================

function _is_zero_const(se::SymExpr)
    return se.kind === :const && (se.val::Float64) == 0.0
end

function _is_one_const(se::SymExpr)
    return se.kind === :const && (se.val::Float64) == 1.0
end

"""
    _simplify_sym(se::SymExpr) -> SymExpr

Bottom-up algebraic simplifier for [`SymExpr`](@ref) trees (constant folding,
additive/multiplicative identities, cancellation, and double negation).
"""
function _simplify_sym(se::SymExpr)::SymExpr
    if se.kind === :expect
        inner = _simplify_sym(se.args[1])
        inner.kind === :const && return inner
        return sym_expect(inner, se.val::ExpectationNode)
    end
    se.kind === :call || return se
    op = se.val::Symbol
    sargs = SymExpr[_simplify_sym(a) for a in se.args]
    nargs = length(sargs)

    if nargs == 1
        a = sargs[1]
        if a.kind === :const
            v = a.val::Float64
            op === :-    && return sym_const(-v == 0.0 ? 0.0 : -v)
            op === :exp  && return sym_const(exp(v))
            op === :log  && v > 0 && return sym_const(log(v))
            op === :sqrt && v >= 0 && return sym_const(sqrt(v))
            op === :abs  && return sym_const(abs(v))
        end
        if op === :- && a.kind === :call && a.val === :- && length(a.args) == 1
            return a.args[1]
        end
        return sym_call(op, a)
    elseif nargs == 2
        a, b = sargs[1], sargs[2]
        if a.kind === :const && b.kind === :const
            va, vb = a.val::Float64, b.val::Float64
            op === :+ && return sym_const(va + vb)
            op === :- && return sym_const(va - vb)
            op === :* && return sym_const(va * vb)
            op === :/ && vb != 0.0 && return sym_const(va / vb)
            op === :^ && (va > 0.0 || isinteger(vb)) && return sym_const(va ^ vb)
            op === :expm1_div && return sym_const(_expm1_div(va, vb))
        end
        if op === :+
            _is_zero_const(a) && return b
            _is_zero_const(b) && return a
            if b.kind === :call && b.val === :- && length(b.args) == 1
                return _simplify_sym(sym_call(:-, a, b.args[1]))
            end
        elseif op === :-
            a == b && return sym_const(0.0)
            _is_zero_const(b) && return a
            _is_zero_const(a) && return _simplify_sym(sym_call(:-, b))
            if b.kind === :call && b.val === :- && length(b.args) == 1
                return _simplify_sym(sym_call(:+, a, b.args[1]))
            end
        elseif op === :*
            (_is_zero_const(a) || _is_zero_const(b)) && return sym_const(0.0)
            _is_one_const(a) && return b
            _is_one_const(b) && return a
            if a.kind === :const && (a.val::Float64) == -1.0
                return _simplify_sym(sym_call(:-, b))
            end
            if b.kind === :const && (b.val::Float64) == -1.0
                return _simplify_sym(sym_call(:-, a))
            end
        elseif op === :/
            a == b && return sym_const(1.0)
            _is_zero_const(a) && return sym_const(0.0)
            _is_one_const(b) && return a
            if b.kind === :const && (b.val::Float64) == -1.0
                return _simplify_sym(sym_call(:-, a))
            end
        elseif op === :^
            _is_zero_const(b) && return sym_const(1.0)
            _is_one_const(b) && return a
            _is_one_const(a) && return sym_const(1.0)
            (_is_zero_const(a) && b.kind === :const && (b.val::Float64) > 0.0) && return sym_const(0.0)
        elseif op === :expm1_div
            _is_zero_const(a) && return sym_const(0.0)
            _is_zero_const(b) && return a
        end
        return sym_call(op, a, b)
    end
    return sym_call(op, sargs)
end

function _shift_symexpr(se::SymExpr, delta::Int; zero_future_shocks::Bool=true)::SymExpr
    delta == 0 && return se
    k = se.kind
    if k === :var
        name, off = se.val::Tuple{Symbol,Int}
        return sym_var(name, off + delta)
    elseif k === :shock
        name, off = se.val::Tuple{Symbol,Int}
        new_off = off + delta
        if zero_future_shocks && new_off > 0
            return sym_const(0.0)
        end
        return sym_shock(name, new_off)
    elseif k === :call
        return sym_call(se.val::Symbol, SymExpr[
            _shift_symexpr(a, delta; zero_future_shocks=zero_future_shocks) for a in se.args
        ])
    elseif k === :expect
        node = se.val::ExpectationNode
        inner = _shift_symexpr(se.args[1], delta; zero_future_shocks=zero_future_shocks)
        return sym_expect(inner, node)
    end
    return se
end

# =============================================================================
# Pure-Julia Symbolic Differentiation Engine
# =============================================================================

"""
    sym_diff(se::SymExpr, target::SymExpr) -> SymExpr

Compute the exact symbolic partial derivative ``\\partial \\text{se} / \\partial \\text{target}``
over pure-data [`SymExpr`](@ref) trees and simplify the result algebraically.

`target` is typically a resolved variable reference `sym_var(:C, 0)` or
`sym_var(:K, -1)`, or a parameter reference `sym_param(:β)`.
"""
function sym_diff(se::SymExpr, target::SymExpr)::SymExpr
    return _simplify_sym(_sym_diff_raw(se, target))
end

function _sym_diff_raw(se::SymExpr, target::SymExpr)::SymExpr
    se == target && return sym_const(1.0)
    k = se.kind
    if k === :const || k === :var || k === :shock || k === :param || k === :ident || k === :ref
        return sym_const(0.0)
    elseif k === :expect
        d_inner = _sym_diff_raw(se.args[1], target)
        _is_zero_const(d_inner) && return sym_const(0.0)
        return sym_expect(d_inner, se.val::ExpectationNode)
    elseif k === :call
        op = se.val::Symbol
        nargs = length(se.args)
        if nargs == 1
            a = se.args[1]
            da = _simplify_sym(_sym_diff_raw(a, target))
            _is_zero_const(da) && return sym_const(0.0)
            if op === :-
                return sym_call(:-, da)
            elseif op === :exp
                return sym_call(:*, sym_call(:exp, a), da)
            elseif op === :log
                return sym_call(:/, da, a)
            elseif op === :sqrt
                return sym_call(:/, da, sym_call(:*, sym_const(2.0), sym_call(:sqrt, a)))
            elseif op === :sin
                return sym_call(:*, sym_call(:cos, a), da)
            elseif op === :cos
                return sym_call(:*, sym_call(:-, sym_call(:sin, a)), da)
            elseif op === :tanh
                th = sym_call(:tanh, a)
                return sym_call(:*, sym_call(:-, sym_const(1.0), sym_call(:^, th, sym_const(2.0))), da)
            elseif op === :sinh
                return sym_call(:*, sym_call(:cosh, a), da)
            elseif op === :cosh
                return sym_call(:*, sym_call(:sinh, a), da)
            else
                throw(SpecificationError(
                    "sym_diff: symbolic differentiation is not supported for unary operator `:$op`.";
                    context="sym_diff"))
            end
        elseif nargs == 2
            a, b = se.args[1], se.args[2]
            da = _simplify_sym(_sym_diff_raw(a, target))
            db = _simplify_sym(_sym_diff_raw(b, target))
            (_is_zero_const(da) && _is_zero_const(db)) && return sym_const(0.0)
            if op === :+
                return sym_call(:+, da, db)
            elseif op === :-
                return sym_call(:-, da, db)
            elseif op === :*
                t1 = _is_zero_const(da) ? sym_const(0.0) : sym_call(:*, da, b)
                t2 = _is_zero_const(db) ? sym_const(0.0) : sym_call(:*, a, db)
                return sym_call(:+, t1, t2)
            elseif op === :/
                if _is_zero_const(db)
                    return sym_call(:/, da, b)
                end
                num = sym_call(:-, sym_call(:*, da, b), sym_call(:*, a, db))
                den = sym_call(:^, b, sym_const(2.0))
                return sym_call(:/, num, den)
            elseif op === :^
                if _is_zero_const(db)
                    # Constant exponent rule: b * a^(b - 1) * da
                    bm1 = _simplify_sym(sym_call(:-, b, sym_const(1.0)))
                    return sym_call(:*, sym_call(:*, b, sym_call(:^, a, bm1)), da)
                elseif _is_zero_const(da)
                    # Exponential rule: a^b * log(a) * db
                    return sym_call(:*, sym_call(:*, se, sym_call(:log, a)), db)
                else
                    # General power rule: a^b * (db * log(a) + b * da / a)
                    term = sym_call(:+, sym_call(:*, db, sym_call(:log, a)),
                                    sym_call(:/, sym_call(:*, b, da), a))
                    return sym_call(:*, se, term)
                end
            elseif op === :expm1_div
                term_x = _is_zero_const(da) ? sym_const(0.0) :
                    sym_call(:*, sym_call(:exp, sym_call(:*, b, a)), da)
                _is_zero_const(db) && return term_x
                dp_expr = sym_call(:/, sym_call(:-, sym_call(:*, a, sym_call(:exp, sym_call(:*, b, a))), se), b)
                return sym_call(:+, term_x, sym_call(:*, dp_expr, db))
            else
                throw(SpecificationError(
                    "sym_diff: symbolic differentiation is not supported for binary operator `:$op`.";
                    context="sym_diff"))
            end
        end
    end
    throw(SpecificationError(
        "sym_diff: unsupported expression `$se`.";
        context="sym_diff"))
end

# =============================================================================
# OptimizeFOCPass — Automatic Intertemporal Euler/FOC Derivation
# =============================================================================

"""
    OptimizeFOCPass <: AbstractIRPass

Compiler pass that automatically derives exact intertemporal first-order
conditions and Lagrange-multiplier equations from [`OptimizeIR`](@ref)
(`@optimize` blocks), forwarding box/inequality constraints to the unified
constraint list and leaving rational-inattention `@optimize` blocks ready for
LQG extraction.
"""
struct OptimizeFOCPass <: AbstractIRPass end

function _collect_var_offsets!(out::Set{Int}, se::SymExpr, vname::Symbol)
    if se.kind === :var
        name, off = se.val::Tuple{Symbol,Int}
        name === vname && push!(out, off)
    elseif se.kind === :call || se.kind === :expect
        for a in se.args
            _collect_var_offsets!(out, a, vname)
        end
    end
    return out
end

function _derive_optimize_focs(
    opt::OptimizeIR,
    existing_eq_labels::Set{Symbol},
    existing_vars::Set{Symbol}=Set{Symbol}(),
)
    aux_vars = VariableDecl[]
    new_eqs = EquationIR[]
    forwarded_cons = ConstraintIR[]
    foc_labels = Symbol[]

    # Build period-t Lagrangian: L_t = flow_t + sum_j λ_j[t] * (rhs_j - lhs_j)
    L_t = opt.flow
    for c in opt.constraints
        if c.kind === :equality
            mult_name = Symbol("λ_", c.label)
            push!(aux_vars, VariableDecl(mult_name; auxiliary=true))
            g_t = sym_call(:-, c.rhs, c.lhs)
            L_t = sym_call(:+, L_t, sym_call(:*, sym_var(mult_name, 0), g_t))
            if !(c.label in existing_eq_labels)
                push!(new_eqs, EquationIR(c.label, c.lhs, c.rhs; auxiliary=false))
            end
        else
            push!(forwarded_cons, c)
        end
    end

    β = opt.discount
    is_ri = opt.info !== nothing
    ez = opt.recursive

    # Overflow-free log-normalized Epstein-Zin value, certainty-equivalent & SDF kernel
    K_ez_1 = nothing
    if ez !== nothing
        lv_sym = :__ez_lv
        lce_sym = :__ez_lce
        push!(aux_vars, VariableDecl(lv_sym; auxiliary=true))
        push!(aux_vars, VariableDecl(lce_sym; auxiliary=true))

        # 0 = E_t[expm1_div(lv[t+1] - lce[t], 1 - γ)]  <=>  μ_t = (E_t[V_{t+1}^{1-γ}])^{1/(1-γ)}
        p_rra = _simplify_sym(sym_call(:-, sym_const(1.0), ez.risk_aversion))
        ce_rhs = sym_call(:expm1_div, sym_call(:-, sym_var(lv_sym, 1), sym_var(lce_sym, 0)), p_rra)
        push!(new_eqs, EquationIR(:__eq_ez_lce, sym_const(0.0), ce_rhs; defines=lce_sym, auxiliary=true))

        # 0 = (1-β)*expm1_div(log(flow_t) - lv[t], 1-1/ψ) + β*expm1_div(lce[t] - lv[t], 1-1/ψ)
        inv_psi = sym_call(:/, sym_const(1.0), ez.ies)
        q_ies = _simplify_sym(sym_call(:-, sym_const(1.0), inv_psi))
        v_t1 = sym_call(:*, sym_call(:-, sym_const(1.0), ez.discount),
                        sym_call(:expm1_div, sym_call(:-, sym_call(:log, opt.flow), sym_var(lv_sym, 0)), q_ies))
        v_t2 = sym_call(:*, ez.discount,
                        sym_call(:expm1_div, sym_call(:-, sym_var(lce_sym, 0), sym_var(lv_sym, 0)), q_ies))
        push!(new_eqs, EquationIR(:__eq_ez_lv, sym_const(0.0), sym_call(:+, v_t1, v_t2);
                                  defines=lv_sym, auxiliary=true))

        if ez.value_var !== nothing
            if !(ez.value_var in existing_vars)
                push!(aux_vars, VariableDecl(ez.value_var; auxiliary=false))
            end
            push!(new_eqs, EquationIR(Symbol("__eq_ez_val_", ez.value_var),
                                      sym_var(ez.value_var, 0), sym_call(:exp, sym_var(lv_sym, 0));
                                      defines=ez.value_var, auxiliary=false))
        end
        if ez.ce_var !== nothing
            if !(ez.ce_var in existing_vars)
                push!(aux_vars, VariableDecl(ez.ce_var; auxiliary=false))
            end
            push!(new_eqs, EquationIR(Symbol("__eq_ez_ce_", ez.ce_var),
                                      sym_var(ez.ce_var, 0), sym_call(:exp, sym_var(lce_sym, 0));
                                      defines=ez.ce_var, auxiliary=false))
        end

        # 1-step EZ intertemporal kernel in flow units:
        # K_{t,t+1} = β * exp(-(1/ψ)*(log(flow_{t+1}) - log(flow_t)) + (1/ψ - γ)*(lv_{t+1} - lce_t))
        flow_lead = _shift_symexpr(opt.flow, 1; zero_future_shocks=true)
        log_flow_growth = sym_call(:-, sym_call(:log, flow_lead), sym_call(:log, opt.flow))
        log_v_innov = sym_call(:-, sym_var(lv_sym, 1), sym_var(lce_sym, 0))
        ez_exp = sym_call(:+,
                          sym_call(:*, sym_call(:-, inv_psi), log_flow_growth),
                          sym_call(:*, sym_call(:-, inv_psi, ez.risk_aversion), log_v_innov))
        K_ez_1 = sym_call(:*, ez.discount, sym_call(:exp, ez_exp))
    end

    for choice in opt.choices
        offsets = sort!(collect(_collect_var_offsets!(Set{Int}(), L_t, choice)); rev=true)
        isempty(offsets) && throw(SpecificationError(
            "@optimize: choice variable `:$choice` does not appear in flow or constraints.";
            context="OptimizeFOCPass"))

        foc_expr = sym_const(0.0)
        if is_ri
            # Static certainty-equivalent steady-state FOC ∂L_t / ∂u_t = 0
            # (dynamic RI policy is computed by the LQG RI solver via extract_lqg_ri)
            foc_expr = sym_diff(L_t, sym_var(choice, 0))
        else
            for s in offsets
                dL = sym_diff(L_t, sym_var(choice, s))
                _is_zero_const(dL) && continue
                term = if s == 0
                    dL
                elseif s == -1
                    shifted = _shift_symexpr(dL, 1; zero_future_shocks=true)
                    if K_ez_1 !== nothing
                        sym_expect(sym_call(:*, K_ez_1, shifted))
                    else
                        sym_call(:*, β, sym_expect(shifted))
                    end
                elseif s < -1
                    shifted = _shift_symexpr(dL, -s; zero_future_shocks=true)
                    if K_ez_1 !== nothing
                        K_prod = K_ez_1
                        for m in 1:(-s - 1)
                            K_prod = sym_call(:*, K_prod, _shift_symexpr(K_ez_1, m; zero_future_shocks=true))
                        end
                        sym_expect(sym_call(:*, K_prod, shifted))
                    else
                        sym_call(:*, sym_call(:^, β, sym_const(Float64(-s))), sym_expect(shifted))
                    end
                else
                    # Rare s > 0: shifted backward by -s, weighted by β^(-s)
                    shifted = _shift_symexpr(dL, -s; zero_future_shocks=true)
                    sym_call(:*, sym_call(:^, β, sym_const(Float64(-s))), shifted)
                end
                foc_expr = _is_zero_const(foc_expr) ? term : sym_call(:+, foc_expr, term)
            end
        end
        foc_expr = _simplify_sym(foc_expr)
        lbl = Symbol("foc_", choice)
        push!(foc_labels, lbl)
        push!(new_eqs, EquationIR(lbl, foc_expr, sym_const(0.0); defines=choice, auxiliary=false))
    end

    return (aux_vars=aux_vars, new_eqs=new_eqs, forwarded_cons=forwarded_cons, foc_labels=foc_labels)
end
