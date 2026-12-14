# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Pure-`SymExpr` symbolic steady-state planner (`CompiledSSPlan`, `SSBlockStep`,
`VarDomain`, `build_ss_plan`) for the automatic non-stochastic steady-state
(Auto-NSSS) engine.

Performs four fully parameter-parametric compile-time stages with zero external
dependencies, zero `Core.eval`, and zero `Base.invokelatest`:
1. Steady-state canonicalization (offset collapse, shock annihilation, auxiliary
   alias elimination) and bounded fixed-point algebraic simplification.
2. Iterative closed-form variable isolation into topological SSA assignments
   with safe constant/parameter/alias micro-substitution.
3. Exact AST domain inference (`:free`, `:positive`, `:unit`) respecting
   declared `VariableDecl` bounds and log-scale metadata.
4. Sparse Dulmage-Mendelsohn / Tarjan SCC decomposition, affine block
   extraction with single-pass CSC Jacobian + RHS tapes, and greedy causal
   algebraic tearing of coupled nonlinear SCCs into minimal tear cores.
"""

# =============================================================================
# Internal Plan & Domain Types (Unexported)
# =============================================================================

struct VarDomain
    kind::Symbol    # :free, :positive, :unit
    lower::Float64  # -Inf if free; 0.0 for :positive/:unit (or tighter explicit bound)
    upper::Float64  # +Inf if free/:positive; 1.0 for :unit (or tighter explicit bound)
    is_log::Bool    # true iff VariableDecl.scale === :log
    init::Float64   # VariableDecl.init (NaN if unspecified)
end

struct SSBlockStep
    kind::Symbol                           # :closed_form_tape, :linear_block, :scalar_1d, :torn_nonlinear
    vars::Vector{Int}                      # full variable indices owned/written by this step
    eqs::Vector{Int}                       # original equation indices in this step
    tear_vars::Vector{Int}                 # :torn_nonlinear only (length m >= 1)
    slave_vars::Vector{Int}                # :torn_nonlinear only (length k - m, topological)
    slave_tape::Union{Nothing,TapeKernel}  # :torn_nonlinear SSA slave evaluator (n_exog == 0)
    res_tape::TapeKernel                   # SSA / residual bytecode kernel (n_exog == 0)
    S_sub::BitMatrix                       # :linear_block (k×k) or :torn_nonlinear (m×m)
    jac_nz_tape::Union{Nothing,TapeKernel} # :linear_block single-pass [A_nz..., b...] tape
    csc_colptr::Vector{Int}                # :linear_block CSC colptr (length k + 1)
    csc_rowval::Vector{Int}                # :linear_block CSC rowval (length nnz)
    colors::Vector{Int}                    # precomputed column coloring of S_sub
    n_colors::Int
    is_homogeneous::Bool                   # :linear_block with all b_i symbolically 0.0
end

struct CompiledSSPlan
    ny::Int
    domains::Vector{VarDomain}
    steps::Vector{SSBlockStep}
    orig_indices::Vector{Int}
    all_level_no_aux::Bool
    ε0::Vector{Float64}
    max_regs::Int
    all_closed_form::Bool
    all_zero_homogeneous::Bool
    valid::Bool
end

# =============================================================================
# SymExpr Predicates & Lightweight Utilities
# =============================================================================

const _SS_ZERO = sym_const(0.0)
const _SS_ONE  = sym_const(1.0)
const _SS_NEG1 = sym_const(-1.0)

@inline _ss_is_const(se::SymExpr)::Bool = se.kind === :const
@inline _ss_cval(se::SymExpr)::Float64 = se.val::Float64
@inline _ss_is_zero(se::SymExpr)::Bool = se.kind === :const && (se.val::Float64) == 0.0
@inline _ss_is_one(se::SymExpr)::Bool = se.kind === :const && (se.val::Float64) == 1.0
@inline _ss_is_neg1(se::SymExpr)::Bool = se.kind === :const && (se.val::Float64) == -1.0
@inline _ss_is_var(se::SymExpr)::Bool = se.kind === :var
@inline _ss_vname(se::SymExpr)::Symbol = (se.val::Tuple{Symbol,Int})[1]
@inline _ss_norm_const(x::Float64)::SymExpr = sym_const(x == 0.0 ? 0.0 : x)

function _ss_has_any_var(se::SymExpr)::Bool
    k = se.kind
    k === :var && return true
    if k === :call || k === :expect
        for a in se.args
            _ss_has_any_var(a) && return true
        end
    end
    return false
end

function _ss_contains_var(se::SymExpr, vname::Symbol)::Bool
    k = se.kind
    if k === :var
        return (se.val::Tuple{Symbol,Int})[1] === vname
    elseif k === :call || k === :expect
        for a in se.args
            _ss_contains_var(a, vname) && return true
        end
    end
    return false
end

function _ss_collect_var_indices!(
    out::Set{Int},
    se::SymExpr,
    endog_idx::Dict{Symbol,Int},
)::Set{Int}
    k = se.kind
    if k === :var
        idx = get(endog_idx, (se.val::Tuple{Symbol,Int})[1], 0)
        idx != 0 && push!(out, idx)
    elseif k === :call || k === :expect
        for a in se.args
            _ss_collect_var_indices!(out, a, endog_idx)
        end
    end
    return out
end

function _ss_ast_size(se::SymExpr, limit::Int=256)::Int
    if se.kind === :call || se.kind === :expect
        tot = 1
        for a in se.args
            tot += _ss_ast_size(a, limit - tot)
            tot > limit && return tot
        end
        return tot
    end
    return 1
end

function _ss_has_literal_zero_div(se::SymExpr)::Bool
    se.kind === :call || return false
    op = se.val::Symbol
    if op === :/ && length(se.args) == 2 && _ss_is_zero(se.args[2])
        return true
    end
    for a in se.args
        _ss_has_literal_zero_div(a) && return true
    end
    return false
end

function _ss_is_even_int_const(se::SymExpr)::Bool
    se.kind === :const || return false
    v = se.val::Float64
    return isfinite(v) && isinteger(v) && abs(v) <= 1e9 && iseven(Int(v))
end

function _ss_is_int_const(se::SymExpr)::Bool
    se.kind === :const || return false
    v = se.val::Float64
    return isfinite(v) && isinteger(v) && abs(v) <= 1e9
end

function _ss_subst_vars(se::SymExpr, subs::Dict{Symbol,SymExpr})::SymExpr
    isempty(subs) && return se
    k = se.kind
    if k === :var
        vname = (se.val::Tuple{Symbol,Int})[1]
        rep = get(subs, vname, nothing)
        return rep === nothing ? se : rep
    elseif k === :call
        changed = false
        nargs = length(se.args)
        new_args = Vector{SymExpr}(undef, nargs)
        @inbounds for i in 1:nargs
            ai = se.args[i]
            ni = _ss_subst_vars(ai, subs)
            new_args[i] = ni
            if ni !== ai
                changed = true
            end
        end
        return changed ? sym_call(se.val::Symbol, new_args) : se
    elseif k === :expect
        inner = _ss_subst_vars(se.args[1], subs)
        return inner === se.args[1] ? se : sym_expect(inner, se.val::ExpectationNode)
    end
    return se
end

# Evaluate a parameter/constant-only expression at baseline parameter values
# (used ONLY as a sign guard for `(c * v)^p` domain inference, never baked into plans).
function _ss_eval_param_only(
    se::SymExpr,
    param_idx::Dict{Symbol,Int},
    param_values::Vector{Float64},
)::Float64
    k = se.kind
    if k === :const
        return se.val::Float64
    elseif k === :param
        idx = get(param_idx, se.val::Symbol, 0)
        return idx == 0 ? NaN : param_values[idx]
    elseif k === :call
        op = se.val::Symbol
        nargs = length(se.args)
        if nargs == 1
            v = _ss_eval_param_only(se.args[1], param_idx, param_values)
            isfinite(v) || return NaN
            op === :-    && return -v
            op === :exp  && return exp(v)
            op === :log  && return v > 0.0 ? log(v) : NaN
            op === :sqrt && return v >= 0.0 ? sqrt(v) : NaN
            op === :abs  && return abs(v)
            op === :sin  && return sin(v)
            op === :cos  && return cos(v)
            op === :tanh && return tanh(v)
            op === :sinh && return sinh(v)
            op === :cosh && return cosh(v)
            return NaN
        elseif nargs == 2
            a = _ss_eval_param_only(se.args[1], param_idx, param_values)
            b = _ss_eval_param_only(se.args[2], param_idx, param_values)
            (isfinite(a) && isfinite(b)) || return NaN
            op === :+ && return a + b
            op === :- && return a - b
            op === :* && return a * b
            op === :/ && return b != 0.0 ? a / b : NaN
            op === :^ && return (a > 0.0 || (a == 0.0 && b >= 0.0) || (isinteger(b) && (a != 0.0 || b >= 0.0))) ? a ^ b : NaN
            op === :max && return max(a, b)
            op === :min && return min(a, b)
            op === :expm1_div && return _expm1_div(a, b)
            return NaN
        end
    end
    return NaN
end

# =============================================================================
# Stage 1: Steady-State Canonicalization & Bounded Fixed-Point Simplifier
# =============================================================================

function _ss_collapse(se::SymExpr)::SymExpr
    k = se.kind
    if k === :var
        name, off = se.val::Tuple{Symbol,Int}
        return off == 0 ? se : sym_var(name, 0)
    elseif k === :shock
        return _SS_ZERO
    elseif k === :expect
        return _ss_collapse(se.args[1])
    elseif k === :call
        op = se.val::Symbol
        nargs = length(se.args)
        new_args = Vector{SymExpr}(undef, nargs)
        @inbounds for i in 1:nargs
            new_args[i] = _ss_collapse(se.args[i])
        end
        return sym_call(op, new_args)
    elseif k === :const
        v = se.val::Float64
        return v == 0.0 ? _SS_ZERO : se
    end
    return se
end

# Collect variables that appear as direct multiplicative denominator factors in
# raw collapsed equations (making v == 0 impossible on original ce.kernel).
function _collect_direct_divisors!(out::Set{Symbol}, se::SymExpr, in_den::Bool)
    k = se.kind
    if k === :var
        in_den && push!(out, (se.val::Tuple{Symbol,Int})[1])
    elseif k === :call
        op = se.val::Symbol
        nargs = length(se.args)
        if op === :* && nargs == 2
            _collect_direct_divisors!(out, se.args[1], in_den)
            _collect_direct_divisors!(out, se.args[2], in_den)
        elseif op === :/ && nargs == 2
            _collect_direct_divisors!(out, se.args[1], in_den)
            _collect_direct_divisors!(out, se.args[2], !in_den)
        elseif op === :- && nargs == 1
            _collect_direct_divisors!(out, se.args[1], in_den)
        elseif op === :^ && nargs == 2
            a, b = se.args[1], se.args[2]
            if b.kind === :const
                bv = b.val::Float64
                if bv < 0.0
                    _collect_direct_divisors!(out, a, !in_den)
                elseif bv > 0.0
                    _collect_direct_divisors!(out, a, in_den)
                end
            else
                if in_den
                    _collect_direct_divisors!(out, a, true)
                end
                _collect_direct_divisors!(out, b, false)
            end
        else
            for a in se.args
                _collect_direct_divisors!(out, a, false)
            end
        end
    end
    return out
end

function _ss_negate(se::SymExpr)::SymExpr
    if _ss_is_const(se)
        return _ss_norm_const(-_ss_cval(se))
    elseif se.kind === :call && se.val === :- && length(se.args) == 1
        return se.args[1]
    elseif se.kind === :call && se.val === :- && length(se.args) == 2
        return sym_call(:-, se.args[2], se.args[1])
    elseif se.kind === :call && se.val === :* && length(se.args) == 2 && _ss_is_const(se.args[1])
        c = -_ss_cval(se.args[1])
        c == 1.0 && return se.args[2]
        c == -1.0 && return sym_call(:-, se.args[2])
        return sym_call(:*, _ss_norm_const(c), se.args[2])
    end
    return sym_call(:-, se)
end

# Multiplicative factor-power canonicalizer (handles *, /, ^, exp products/ratios)
function _collect_mul_factors!(
    coeff::Base.RefValue{Float64},
    bases::Vector{SymExpr},
    exps::Vector{SymExpr},
    base_pos::Dict{SymExpr,Int},
    exp_arg_terms::Vector{SymExpr},
    se::SymExpr,
    sign_exp::Int, # +1 for numerator, -1 for denominator
)::Bool
    # Returns false if a literal division by 0.0 is encountered (abort cancellation)
    if _ss_is_const(se)
        v = _ss_cval(se)
        if sign_exp < 0
            v == 0.0 && return false
            coeff[] /= v
        else
            coeff[] *= v
        end
        return true
    elseif se.kind === :call
        op = se.val::Symbol
        nargs = length(se.args)
        if op === :- && nargs == 1
            coeff[] = -coeff[]
            return _collect_mul_factors!(coeff, bases, exps, base_pos, exp_arg_terms, se.args[1], sign_exp)
        elseif op === :* && nargs == 2
            _collect_mul_factors!(coeff, bases, exps, base_pos, exp_arg_terms, se.args[1], sign_exp) || return false
            return _collect_mul_factors!(coeff, bases, exps, base_pos, exp_arg_terms, se.args[2], sign_exp)
        elseif op === :/ && nargs == 2
            _ss_is_zero(se.args[2]) && return false
            _collect_mul_factors!(coeff, bases, exps, base_pos, exp_arg_terms, se.args[1], sign_exp) || return false
            return _collect_mul_factors!(coeff, bases, exps, base_pos, exp_arg_terms, se.args[2], -sign_exp)
        elseif op === :exp && nargs == 1
            arg = sign_exp > 0 ? se.args[1] : _ss_negate(se.args[1])
            push!(exp_arg_terms, arg)
            return true
        elseif op === :^ && nargs == 2
            base = se.args[1]
            pexp = se.args[2]
            if _ss_is_one(base) || (_ss_is_zero(pexp) && !_ss_is_zero(base))
                return true
            end
            if base.kind === :call && base.val === :exp && length(base.args) == 1
                e_eff = sign_exp > 0 ? pexp : _ss_negate(pexp)
                push!(exp_arg_terms, _ss_simplify_pass(sym_call(:*, base.args[1], e_eff)))
                return true
            end
            # Flatten nested (u^e1)^e2 when safe (avoiding even-integer root sign flip)
            if base.kind === :call && base.val === :^ && length(base.args) == 2
                u = base.args[1]
                e1 = base.args[2]
                if _ss_is_int_const(pexp) || !_ss_is_even_int_const(e1)
                    base = u
                    pexp = _ss_simplify_pass(sym_call(:*, e1, pexp))
                end
            end
            if _ss_is_zero(base)
                # Keep 0^p untouched if negative/symbolic exponent or in denominator
                if sign_exp < 0 || !(_ss_is_const(pexp) && _ss_cval(pexp) > 0.0)
                    return false
                end
                coeff[] = 0.0
                return true
            end
            e_eff = sign_exp > 0 ? pexp : _ss_negate(pexp)
            _add_mul_factor!(bases, exps, base_pos, base, e_eff)
            return true
        end
    end
    # General base with exponent +1 or -1
    e_eff = sign_exp > 0 ? _SS_ONE : _SS_NEG1
    _add_mul_factor!(bases, exps, base_pos, se, e_eff)
    return true
end

function _add_mul_factor!(
    bases::Vector{SymExpr},
    exps::Vector{SymExpr},
    base_pos::Dict{SymExpr,Int},
    base::SymExpr,
    e::SymExpr,
)
    pos = get(base_pos, base, 0)
    if pos == 0
        push!(bases, base)
        push!(exps, e)
        base_pos[base] = length(bases)
    else
        exps[pos] = _ss_simplify_add(sym_call(:+, exps[pos], e))
    end
    return nothing
end

function _ss_is_neg_exp(e::SymExpr)::Bool
    if _ss_is_const(e)
        return _ss_cval(e) < 0.0
    elseif e.kind === :call && e.val === :- && length(e.args) == 1
        return true
    end
    return false
end

function _ss_build_pow(base::SymExpr, e::SymExpr)::SymExpr
    _ss_is_one(e) && return base
    _ss_is_zero(e) && return _SS_ONE
    _ss_is_one(base) && return _SS_ONE
    if _ss_is_const(base) && _ss_is_const(e)
        va, vb = _ss_cval(base), _ss_cval(e)
        if va > 0.0 || (va == 0.0 && vb > 0.0) || (isinteger(vb) && (va != 0.0 || vb >= 0.0))
            r = va ^ vb
            isfinite(r) && return _ss_norm_const(r)
        end
    end
    return sym_call(:^, base, e)
end

function _ss_simplify_mul(se::SymExpr)::SymExpr
    coeff = Ref(1.0)
    bases = SymExpr[]
    exps = SymExpr[]
    base_pos = Dict{SymExpr,Int}()
    exp_arg_terms = SymExpr[]

    ok = _collect_mul_factors!(coeff, bases, exps, base_pos, exp_arg_terms, se, 1)
    ok || return se

    c = coeff[]
    if !isfinite(c)
        return se
    end
    if c == 0.0
        # Guard against literal 0/0 hidden inside factors
        return _ss_has_literal_zero_div(se) ? se : _SS_ZERO
    end

    num_factors = SymExpr[]
    den_factors = SymExpr[]

    # Merge exp(a) * exp(b) / exp(c) -> exp(a + b - c)
    if !isempty(exp_arg_terms)
        acc = exp_arg_terms[1]
        for i in 2:length(exp_arg_terms)
            acc = sym_call(:+, acc, exp_arg_terms[i])
        end
        acc_s = _ss_simplify_add(acc)
        if !_ss_is_zero(acc_s)
            if _ss_is_const(acc_s)
                ev = exp(_ss_cval(acc_s))
                if isfinite(ev)
                    c *= ev
                else
                    push!(num_factors, sym_call(:exp, acc_s))
                end
            else
                push!(num_factors, sym_call(:exp, acc_s))
            end
        end
    end

    for i in eachindex(bases)
        b = bases[i]
        e = exps[i]
        _ss_is_zero(e) && continue
        if _ss_is_neg_exp(e)
            pe = _ss_simplify_pass(_ss_negate(e))
            push!(den_factors, _ss_build_pow(b, pe))
        else
            push!(num_factors, _ss_build_pow(b, e))
        end
    end

    if isempty(num_factors) && isempty(den_factors)
        return _ss_norm_const(c)
    end

    # Pull leading negative sign outside fraction so -(a / b) matches +(a / b) in additive cancellation
    if !isempty(den_factors) && c < 0.0
        pos_num = if isempty(num_factors)
            _ss_norm_const(-c)
        else
            acc = num_factors[1]
            for i in 2:length(num_factors)
                acc = sym_call(:*, acc, num_factors[i])
            end
            (-c == 1.0) ? acc : sym_call(:*, _ss_norm_const(-c), acc)
        end
        den_expr = den_factors[1]
        for i in 2:length(den_factors)
            den_expr = sym_call(:*, den_expr, den_factors[i])
        end
        return sym_call(:-, sym_call(:/, pos_num, den_expr))
    end

    # Build numerator
    num_expr = if isempty(num_factors)
        _ss_norm_const(c)
    else
        acc = num_factors[1]
        for i in 2:length(num_factors)
            acc = sym_call(:*, acc, num_factors[i])
        end
        if c == 1.0
            acc
        elseif c == -1.0
            _ss_negate(acc)
        else
            sym_call(:*, _ss_norm_const(c), acc)
        end
    end

    isempty(den_factors) && return num_expr

    den_expr = den_factors[1]
    for i in 2:length(den_factors)
        den_expr = sym_call(:*, den_expr, den_factors[i])
    end
    return sym_call(:/, num_expr, den_expr)
end

# Split a single multiplicative term into (coeff_expr, core_expr) for additive
# like-term collection.
# - If the term has endogenous vars: coeff_expr is variable-free, core_expr has
#   only variable-dependent factors.
# - If the term is variable-free: coeff_expr is numeric Float64 const, core_expr
#   is the symbolic parameter core (or _SS_ONE for pure constants).
function _split_add_term(term::SymExpr, sgn::Float64)::Tuple{SymExpr,SymExpr,Bool}
    has_v = _ss_has_any_var(term)
    if !has_v
        if _ss_is_const(term)
            return (_ss_norm_const(sgn * _ss_cval(term)), _SS_ONE, false)
        elseif term.kind === :call && term.val === :- && length(term.args) == 1
            return _split_add_term(term.args[1], -sgn)
        elseif term.kind === :call && term.val === :* && length(term.args) == 2
            if _ss_is_const(term.args[1])
                return (_ss_norm_const(sgn * _ss_cval(term.args[1])), term.args[2], false)
            elseif _ss_is_const(term.args[2])
                return (_ss_norm_const(sgn * _ss_cval(term.args[2])), term.args[1], false)
            end
        end
        return (_ss_norm_const(sgn), term, false)
    end

    # Variable-containing term: separate variable-free multiplicative factors from var core
    coeff = Ref(sgn)
    bases = SymExpr[]
    exps = SymExpr[]
    base_pos = Dict{SymExpr,Int}()
    exp_arg_terms = SymExpr[]
    ok = _collect_mul_factors!(coeff, bases, exps, base_pos, exp_arg_terms, term, 1)
    if !ok
        return (_ss_norm_const(sgn), term, true)
    end

    p_num = SymExpr[]
    p_den = SymExpr[]
    v_num = SymExpr[]
    v_den = SymExpr[]

    if !isempty(exp_arg_terms)
        acc = exp_arg_terms[1]
        for i in 2:length(exp_arg_terms)
            acc = sym_call(:+, acc, exp_arg_terms[i])
        end
        acc_s = _ss_simplify_add(acc)
        if !_ss_is_zero(acc_s)
            ex_node = sym_call(:exp, acc_s)
            if _ss_has_any_var(acc_s)
                push!(v_num, ex_node)
            else
                push!(p_num, ex_node)
            end
        end
    end

    for i in eachindex(bases)
        b = bases[i]
        e = exps[i]
        _ss_is_zero(e) && continue
        is_v = _ss_has_any_var(b) || _ss_has_any_var(e)
        if _ss_is_neg_exp(e)
            pe = _ss_simplify_pass(_ss_negate(e))
            node = _ss_build_pow(b, pe)
            push!(is_v ? v_den : p_den, node)
        else
            node = _ss_build_pow(b, e)
            push!(is_v ? v_num : p_num, node)
        end
    end

    c = coeff[]
    c_expr = _assemble_quot(c, p_num, p_den)
    v_expr = _assemble_quot(1.0, v_num, v_den)
    return (c_expr, v_expr, true)
end

function _assemble_quot(c::Float64, num_factors::Vector{SymExpr}, den_factors::Vector{SymExpr})::SymExpr
    if isempty(num_factors) && isempty(den_factors)
        return _ss_norm_const(c)
    end
    if !isempty(den_factors) && c < 0.0
        pos_num = if isempty(num_factors)
            _ss_norm_const(-c)
        else
            acc = num_factors[1]
            for i in 2:length(num_factors)
                acc = sym_call(:*, acc, num_factors[i])
            end
            (-c == 1.0) ? acc : sym_call(:*, _ss_norm_const(-c), acc)
        end
        den_expr = den_factors[1]
        for i in 2:length(den_factors)
            den_expr = sym_call(:*, den_expr, den_factors[i])
        end
        return sym_call(:-, sym_call(:/, pos_num, den_expr))
    end
    num_expr = if isempty(num_factors)
        _ss_norm_const(c)
    else
        acc = num_factors[1]
        for i in 2:length(num_factors)
            acc = sym_call(:*, acc, num_factors[i])
        end
        if c == 1.0
            acc
        elseif c == -1.0
            _ss_negate(acc)
        else
            sym_call(:*, _ss_norm_const(c), acc)
        end
    end
    isempty(den_factors) && return num_expr
    den_expr = den_factors[1]
    for i in 2:length(den_factors)
        den_expr = sym_call(:*, den_expr, den_factors[i])
    end
    return sym_call(:/, num_expr, den_expr)
end

function _collect_add_terms!(
    terms::Vector{Tuple{Float64,SymExpr}},
    se::SymExpr,
    sgn::Float64,
)
    if se.kind === :call
        op = se.val::Symbol
        nargs = length(se.args)
        if op === :+ && nargs == 2
            _collect_add_terms!(terms, se.args[1], sgn)
            _collect_add_terms!(terms, se.args[2], sgn)
            return nothing
        elseif op === :- && nargs == 2
            _collect_add_terms!(terms, se.args[1], sgn)
            _collect_add_terms!(terms, se.args[2], -sgn)
            return nothing
        elseif op === :- && nargs == 1
            _collect_add_terms!(terms, se.args[1], -sgn)
            return nothing
        elseif op === :* && nargs == 2
            # Distribute pure numeric scalar over small additive sum (e.g. 0.25*(x+x+x+x))
            a, b = se.args[1], se.args[2]
            if _ss_is_const(a) && b.kind === :call && (b.val === :+ || b.val === :-) &&
               _ss_ast_size(b, 32) <= 32
                _collect_add_terms!(terms, b, sgn * _ss_cval(a))
                return nothing
            elseif _ss_is_const(b) && a.kind === :call && (a.val === :+ || a.val === :-) &&
                   _ss_ast_size(a, 32) <= 32
                _collect_add_terms!(terms, a, sgn * _ss_cval(b))
                return nothing
            end
        end
    end
    push!(terms, (sgn, se))
    return nothing
end

function _ss_simplify_add(se::SymExpr; allow_factor::Bool=true)::SymExpr
    raw_terms = Tuple{Float64,SymExpr}[]
    _collect_add_terms!(raw_terms, se, 1.0)

    const_sum = 0.0
    # Ordered grouping for deterministic output
    p_cores = SymExpr[]
    p_coeffs = Float64[]
    p_pos = Dict{SymExpr,Int}()

    v_cores = SymExpr[]
    v_coeff_lists = Vector{SymExpr}[]
    v_pos = Dict{SymExpr,Int}()

    for (sgn, t) in raw_terms
        sgn == 0.0 && continue
        _ss_is_zero(t) && continue
        ce, core, is_v = _split_add_term(t, sgn)
        if !is_v
            cv = _ss_cval(ce)
            if _ss_is_one(core)
                const_sum += cv
            else
                pos = get(p_pos, core, 0)
                if pos == 0
                    push!(p_cores, core)
                    push!(p_coeffs, cv)
                    p_pos[core] = length(p_cores)
                else
                    p_coeffs[pos] += cv
                end
            end
        else
            pos = get(v_pos, core, 0)
            if pos == 0
                push!(v_cores, core)
                push!(v_coeff_lists, SymExpr[ce])
                v_pos[core] = length(v_cores)
            else
                push!(v_coeff_lists[pos], ce)
            end
        end
    end

    out_terms = Tuple{Bool,SymExpr}[] # (is_neg, positive_expr)

    # Emit variable-dependent terms first
    for i in eachindex(v_cores)
        core = v_cores[i]
        clist = v_coeff_lists[i]
        c_tot = if length(clist) == 1
            clist[1]
        else
            acc = clist[1]
            for j in 2:length(clist)
                acc = sym_call(:+, acc, clist[j])
            end
            _ss_simplify_add(acc)
        end
        _ss_is_zero(c_tot) && continue
        if _ss_is_one(c_tot)
            push!(out_terms, (false, core))
        elseif _ss_is_neg1(c_tot)
            push!(out_terms, (true, core))
        elseif _ss_is_const(c_tot) && _ss_cval(c_tot) < 0.0
            push!(out_terms, (true, _ss_simplify_mul(sym_call(:*, _ss_norm_const(-_ss_cval(c_tot)), core))))
        elseif c_tot.kind === :call && c_tot.val === :- && length(c_tot.args) == 1
            push!(out_terms, (true, _ss_simplify_mul(sym_call(:*, c_tot.args[1], core))))
        else
            push!(out_terms, (false, _ss_simplify_mul(sym_call(:*, c_tot, core))))
        end
    end
    n_v_out = length(out_terms)

    # Emit variable-free symbolic parameter terms
    for i in eachindex(p_cores)
        cv = p_coeffs[i]
        abs(cv) == 0.0 && continue
        core = p_cores[i]
        if cv == 1.0
            push!(out_terms, (false, core))
        elseif cv == -1.0
            push!(out_terms, (true, core))
        elseif cv < 0.0
            push!(out_terms, (true, _ss_simplify_mul(sym_call(:*, _ss_norm_const(-cv), core))))
        else
            push!(out_terms, (false, _ss_simplify_mul(sym_call(:*, _ss_norm_const(cv), core))))
        end
    end

    # Emit numeric constant term
    if const_sum != 0.0
        if const_sum < 0.0
            push!(out_terms, (true, _ss_norm_const(-const_sum)))
        else
            push!(out_terms, (false, _ss_norm_const(const_sum)))
        end
    end

    isempty(out_terms) && return _SS_ZERO

    # Pass A1: Factor out variable-containing factors common to ALL additive terms
    # (e.g. `EA_Q` in `(EA_GAMMAUDER*EA_Q*EA_U - EA_GAMMAU*EA_Q)` or `EA_Q - EA_BETA*(...)*EA_Q`,
    # and `US_PIC * EA_Y` in `EA_BFYTARGET*US_PIC*EA_Y + log(...)*US_PIC*EA_Y`).
    # Fast-path guard: impossible unless EVERY additive term contains a variable (n_v_out == n_out).
    n_out = length(out_terms)
    if allow_factor && 2 <= n_out <= 12 && n_v_out == n_out
        common_facs = nothing
        for (_, ex) in out_terms
            c_ref = Ref(1.0)
            bs = SymExpr[]
            es = SymExpr[]
            bpos = Dict{SymExpr,Int}()
            et = SymExpr[]
            if !_collect_mul_factors!(c_ref, bs, es, bpos, et, ex, 1)
                common_facs = nothing
                break
            end
            term_facs = Tuple{SymExpr,SymExpr}[]
            for idx in eachindex(bs)
                b_i, e_i = bs[idx], es[idx]
                (_ss_is_zero(e_i) || _ss_is_neg_exp(e_i)) && continue
                _ss_has_any_var(b_i) || continue
                push!(term_facs, (b_i, e_i))
            end
            if common_facs === nothing
                common_facs = term_facs
            else
                tset = Set{Tuple{SymExpr,SymExpr}}(term_facs)
                filter!(p -> p in tset, common_facs)
            end
            isempty(common_facs) && break
        end
        if common_facs !== nothing && !isempty(common_facs)
            F = _ss_build_pow(common_facs[1][1], common_facs[1][2])
            for ci in 2:length(common_facs)
                F = sym_call(:*, F, _ss_build_pow(common_facs[ci][1], common_facs[ci][2]))
            end
            F = _ss_simplify_mul(F)
            inner_acc = nothing
            for (is_n, ex) in out_terms
                qt = _ss_simplify_mul(sym_call(:/, ex, F))
                t_s = is_n ? _ss_negate(qt) : qt
                inner_acc = inner_acc === nothing ? t_s : sym_call(:+, inner_acc, t_s)
            end
            if inner_acc !== nothing
                inner_s = _ss_simplify_add(inner_acc; allow_factor=false)
                _ss_is_zero(inner_s) && return _SS_ZERO
                return _ss_simplify_mul(sym_call(:*, F, inner_s))
            end
        end
    end

    # Pass A2: Subset common single-variable power factor collection (e.g. Calvo
    # `W^(1-η) - (1-ξ)*Wtilde^(1-η) - ξ*C(PIC)*W^(1-η) -> (1 - ξ*C(PIC))*W^(1-η) - (1-ξ)*Wtilde^(1-η)`
    # and `PH^(1-θ) - ... - ξ*(PH/PIC)^(1-θ)*K -> (1 - ξ*K/PIC^(1-θ))*PH^(1-θ) - ...`).
    if allow_factor && 2 <= n_v_out && n_out <= 6
        for i in 1:n_v_out
            _, ex_i = out_terms[i]
            tgt_info = _extract_single_vpow_core(ex_i)
            tgt_info === nothing && continue
            vname, T_node = tgt_info
            # Fast-path guard: skip unless another variable term actually mentions `vname`
            has_other_v = false
            for j in 1:n_v_out
                if j != i && _ss_contains_var(out_terms[j][2], vname)
                    has_other_v = true
                    break
                end
            end
            has_other_v || continue
            matched_idx = Int[]
            quot_acc = nothing
            for j in 1:n_v_out
                is_nj, ex_j = out_terms[j]
                (j == i || _ss_contains_var(ex_j, vname)) || continue
                dec = _decompose_affine_target(ex_j, T_node, vname)
                if dec !== nothing && !_ss_is_zero(dec[1]) && _ss_is_zero(dec[2])
                    push!(matched_idx, j)
                    qj = is_nj ? _ss_negate(dec[1]) : dec[1]
                    quot_acc = quot_acc === nothing ? qj : sym_call(:+, quot_acc, qj)
                end
            end
            if length(matched_idx) >= 2 && quot_acc !== nothing
                q_sum = _ss_simplify_add(quot_acc; allow_factor=false)
                mset = Set{Int}(matched_idx)
                new_terms = Tuple{Bool,SymExpr}[]
                if !_ss_is_zero(q_sum)
                    comb = _ss_simplify_mul(sym_call(:*, q_sum, T_node))
                    if comb.kind === :call && comb.val === :- && length(comb.args) == 1
                        push!(new_terms, (true, comb.args[1]))
                    else
                        push!(new_terms, (false, comb))
                    end
                end
                for j in 1:n_out
                    !(j in mset) && push!(new_terms, out_terms[j])
                end
                out_terms = new_terms
                break
            end
        end
        isempty(out_terms) && return _SS_ZERO
    end

    # Prefer starting with a positive term if any exists
    first_pos = findfirst(t -> !t[1], out_terms)
    if first_pos !== nothing && first_pos > 1
        t_pos = out_terms[first_pos]
        deleteat!(out_terms, first_pos)
        pushfirst!(out_terms, t_pos)
    end

    is_neg0, ex0 = out_terms[1]
    acc = is_neg0 ? _ss_negate(ex0) : ex0
    for i in 2:length(out_terms)
        is_n, ex = out_terms[i]
        acc = is_n ? sym_call(:-, acc, ex) : sym_call(:+, acc, ex)
    end
    return acc
end

# If `ex` is `param_coeff * v` or `param_coeff * v^p` (single endogenous variable `v`,
# variable-free non-negative exponent `p`), return `(vname, v_or_vpow)`.
function _extract_single_vpow_core(ex::SymExpr)::Union{Nothing,Tuple{Symbol,SymExpr}}
    if _ss_is_var(ex)
        return (_ss_vname(ex), ex)
    elseif ex.kind !== :call
        return nothing
    end
    op = ex.val::Symbol
    if op === :^ && length(ex.args) == 2 &&
       _ss_is_var(ex.args[1]) && !_ss_has_any_var(ex.args[2]) &&
       !_ss_is_zero(ex.args[2]) && !_ss_is_neg_exp(ex.args[2])
        return (_ss_vname(ex.args[1]), ex)
    end
    (op === :* || op === :/ || (op === :- && length(ex.args) == 1)) || return nothing
    c_ref = Ref(1.0)
    bs = SymExpr[]
    es = SymExpr[]
    bpos = Dict{SymExpr,Int}()
    et = SymExpr[]
    _collect_mul_factors!(c_ref, bs, es, bpos, et, ex, 1) || return nothing
    isempty(et) || return nothing
    found_v = Symbol("")
    found_T = nothing
    for idx in eachindex(bs)
        b_i, e_i = bs[idx], es[idx]
        _ss_is_zero(e_i) && continue
        if _ss_has_any_var(b_i) || _ss_has_any_var(e_i)
            (_ss_is_var(b_i) && !_ss_has_any_var(e_i) && !_ss_is_neg_exp(e_i)) || return nothing
            found_T === nothing || return nothing
            found_v = _ss_vname(b_i)
            found_T = _ss_build_pow(b_i, e_i)
        end
    end
    return found_T === nothing ? nothing : (found_v, found_T)
end

function _ss_simplify_pass(se::SymExpr)::SymExpr
    k = se.kind
    if k === :const
        v = se.val::Float64
        return v == 0.0 ? _SS_ZERO : se
    elseif k === :expect
        inner = _ss_simplify_pass(se.args[1])
        return inner
    elseif k !== :call
        return se
    end

    op = se.val::Symbol
    nargs = length(se.args)
    sargs = Vector{SymExpr}(undef, nargs)
    @inbounds for i in 1:nargs
        sargs[i] = _ss_simplify_pass(se.args[i])
    end

    if nargs == 1
        a = sargs[1]
        if _ss_is_const(a)
            v = _ss_cval(a)
            if op === :-
                return _ss_norm_const(-v)
            elseif op === :exp
                r = exp(v)
                isfinite(r) && return _ss_norm_const(r)
            elseif op === :log && v > 0.0
                return _ss_norm_const(log(v))
            elseif op === :sqrt && v >= 0.0
                return _ss_norm_const(sqrt(v))
            elseif op === :abs
                return _ss_norm_const(abs(v))
            elseif op === :sin
                return _ss_norm_const(sin(v))
            elseif op === :cos
                return _ss_norm_const(cos(v))
            elseif op === :tanh
                return _ss_norm_const(tanh(v))
            elseif op === :sinh
                r = sinh(v)
                isfinite(r) && return _ss_norm_const(r)
            elseif op === :cosh
                r = cosh(v)
                isfinite(r) && return _ss_norm_const(r)
            end
        end
        if op === :-
            return _ss_negate(a)
        elseif op === :log
            _ss_is_one(a) && return _SS_ZERO
            if a.kind === :call && a.val === :exp && length(a.args) == 1
                return a.args[1]
            end
        elseif op === :exp
            _ss_is_zero(a) && return _SS_ONE
            if a.kind === :call && a.val === :log && length(a.args) == 1
                return a.args[1]
            end
        elseif op === :sqrt
            _ss_is_zero(a) && return _SS_ZERO
            _ss_is_one(a) && return _SS_ONE
        end
        return sym_call(op, a)
    elseif nargs == 2
        a, b = sargs[1], sargs[2]
        if _ss_is_const(a) && _ss_is_const(b)
            va, vb = _ss_cval(a), _ss_cval(b)
            if op === :+
                return _ss_norm_const(va + vb)
            elseif op === :-
                return _ss_norm_const(va - vb)
            elseif op === :*
                return _ss_norm_const(va * vb)
            elseif op === :/ && vb != 0.0
                return _ss_norm_const(va / vb)
            elseif op === :^ && (va > 0.0 || (va == 0.0 && vb > 0.0) || (isinteger(vb) && (va != 0.0 || vb >= 0.0)))
                r = va ^ vb
                isfinite(r) && return _ss_norm_const(r)
            elseif op === :expm1_div
                r = _expm1_div(va, vb)
                isfinite(r) && return _ss_norm_const(r)
            elseif op === :max
                return _ss_norm_const(max(va, vb))
            elseif op === :min
                return _ss_norm_const(min(va, vb))
            end
        end

        if op === :+ || op === :-
            return _ss_simplify_add(sym_call(op, a, b))
        elseif op === :* || op === :/
            return _ss_simplify_mul(sym_call(op, a, b))
        elseif op === :^
            _ss_is_zero(b) && !_ss_is_zero(a) && return _SS_ONE
            _ss_is_one(b) && return a
            _ss_is_one(a) && return _SS_ONE
            (_ss_is_zero(a) && _ss_is_const(b) && _ss_cval(b) > 0.0) && return _SS_ZERO
            if a.kind === :call && a.val === :exp && length(a.args) == 1
                return _ss_simplify_pass(sym_call(:exp, _ss_simplify_mul(sym_call(:*, a.args[1], b))))
            elseif a.kind === :call && a.val === :^ && length(a.args) == 2
                u, e1 = a.args[1], a.args[2]
                if _ss_is_int_const(b) || !_ss_is_even_int_const(e1)
                    prod_e = _ss_simplify_mul(sym_call(:*, e1, b))
                    _ss_is_one(prod_e) && return u
                    _ss_is_zero(prod_e) && !_ss_is_zero(u) && return _SS_ONE
                    return sym_call(:^, u, prod_e)
                end
            elseif a.kind === :call && (a.val === :* || a.val === :/) && length(a.args) == 2
                # Pass A3: Extract exact reciprocal-exponent variable factor out of `(rest * u^e1)^b`
                # when `e1 * b == ±1` (e.g. `(-(q_sum * W^(1-η)) / (ξ - 1))^(1/(1-η)) -> (q_sum / (1 - ξ))^(1/(1-η)) * W`)
                c_ref = Ref(1.0)
                bs = SymExpr[]
                es = SymExpr[]
                bpos = Dict{SymExpr,Int}()
                et = SymExpr[]
                if _collect_mul_factors!(c_ref, bs, es, bpos, et, a, 1) && c_ref[] != 0.0 && isempty(et)
                    pulled_num = SymExpr[]
                    pulled_den = SymExpr[]
                    rem_num = SymExpr[]
                    rem_den = SymExpr[]
                    for idx in eachindex(bs)
                        b_i, e_i = bs[idx], es[idx]
                        _ss_is_zero(e_i) && continue
                        if _ss_has_any_var(b_i) && !_ss_is_even_int_const(e_i)
                            pe = _ss_simplify_mul(sym_call(:*, e_i, b))
                            if _ss_is_one(pe)
                                push!(pulled_num, b_i)
                                continue
                            elseif _ss_is_neg1(pe)
                                push!(pulled_den, b_i)
                                continue
                            else
                                pe_neg = _ss_simplify_mul(sym_call(:*, _ss_negate(e_i), b))
                                if _ss_is_one(pe_neg)
                                    push!(pulled_den, b_i)
                                    continue
                                elseif _ss_is_neg1(pe_neg)
                                    push!(pulled_num, b_i)
                                    continue
                                end
                            end
                        end
                        if _ss_is_neg_exp(e_i)
                            push!(rem_den, _ss_build_pow(b_i, _ss_simplify_pass(_ss_negate(e_i))))
                        else
                            push!(rem_num, _ss_build_pow(b_i, e_i))
                        end
                    end
                    if !isempty(pulled_num) || !isempty(pulled_den)
                        c_eff = c_ref[]
                        if c_eff < 0.0
                            # Absorb `-1` into a bare subtraction factor `(x - y)` -> `(y - x)`
                            absorbed = false
                            for ri in eachindex(rem_den)
                                f = rem_den[ri]
                                if f.kind === :call && f.val === :- && length(f.args) == 2
                                    rem_den[ri] = sym_call(:-, f.args[2], f.args[1])
                                    c_eff = -c_eff
                                    absorbed = true
                                    break
                                end
                            end
                            if !absorbed
                                for ri in eachindex(rem_num)
                                    f = rem_num[ri]
                                    if f.kind === :call && f.val === :- && length(f.args) == 2
                                        rem_num[ri] = sym_call(:-, f.args[2], f.args[1])
                                        c_eff = -c_eff
                                        break
                                    end
                                end
                            end
                        end
                        rest = _assemble_quot(c_eff, rem_num, rem_den)
                        rest_pow = _ss_is_one(rest) ? _SS_ONE : sym_call(:^, rest, b)
                        !_ss_is_one(rest_pow) && pushfirst!(pulled_num, rest_pow)
                        return _ss_simplify_mul(_assemble_quot(1.0, pulled_num, pulled_den))
                    end
                end
            end
            return sym_call(:^, a, b)
        elseif op === :expm1_div
            _ss_is_zero(a) && return _SS_ZERO
            _ss_is_zero(b) && return a
            return sym_call(:expm1_div, a, b)
        end
        return sym_call(op, a, b)
    end
    return sym_call(op, sargs)
end

function _ss_simplify(se::SymExpr; max_passes::Int=4)::SymExpr
    cur = se
    for _ in 1:max_passes
        nxt = _ss_simplify_pass(cur)
        nxt == cur && return nxt
        cur = nxt
    end
    return cur
end

# Cancel common multiplicative factor `v` from an equation `v * G = 0` when
# `v in nonzero_vars` AND `G` still depends on at least one endogenous variable.
function _ss_cancel_common_nonzero_factor(
    se::SymExpr,
    nonzero_vars::Set{Symbol},
)::SymExpr
    isempty(nonzero_vars) && return se
    raw_terms = Tuple{Float64,SymExpr}[]
    _collect_add_terms!(raw_terms, se, 1.0)
    isempty(raw_terms) && return se

    # Find variables appearing as direct positive-exponent multiplicative factors in every term
    common = nothing
    for (_, t) in raw_terms
        term_vars = Set{Symbol}()
        _collect_mul_positive_vars!(term_vars, t)
        if common === nothing
            common = intersect(term_vars, nonzero_vars)
        else
            intersect!(common, term_vars)
        end
        isempty(common) && return se
    end
    (common === nothing || isempty(common)) && return se

    cur = se
    for vname in sort!(collect(common))
        vnode = sym_var(vname, 0)
        # Divide each additive term by vnode and simplify
        rterms = Tuple{Float64,SymExpr}[]
        _collect_add_terms!(rterms, cur, 1.0)
        div_acc = nothing
        for (sgn, t) in rterms
            qt = _ss_simplify_mul(sym_call(:/, t, vnode))
            term_s = sgn < 0.0 ? _ss_negate(qt) : qt
            div_acc = div_acc === nothing ? term_s : sym_call(:+, div_acc, term_s)
        end
        div_acc === nothing && continue
        cand = _ss_simplify(div_acc)
        # Only cancel if residual still constrains at least one endogenous variable
        if _ss_has_any_var(cand) && !_ss_has_literal_zero_div(cand)
            cur = cand
        end
    end
    return cur
end

function _collect_mul_positive_vars!(out::Set{Symbol}, se::SymExpr)
    k = se.kind
    if k === :var
        push!(out, (se.val::Tuple{Symbol,Int})[1])
    elseif k === :call
        op = se.val::Symbol
        nargs = length(se.args)
        if op === :* && nargs == 2
            _collect_mul_positive_vars!(out, se.args[1])
            _collect_mul_positive_vars!(out, se.args[2])
        elseif op === :/ && nargs == 2
            _collect_mul_positive_vars!(out, se.args[1])
        elseif op === :- && nargs == 1
            _collect_mul_positive_vars!(out, se.args[1])
        elseif op === :^ && nargs == 2 && _ss_is_var(se.args[1]) &&
               _ss_is_const(se.args[2]) && _ss_cval(se.args[2]) >= 1.0
            push!(out, _ss_vname(se.args[1]))
        end
    end
    return out
end

# =============================================================================
# Stage 2: Symbolic Variable Isolation (`_try_isolate_var`)
# =============================================================================

# Decompose `expr` as `A * target + B` where neither `A` nor `B` contains `vname`.
# Supports splitting `(u * w)^p` or `(u / w)^p` when `target == v^p` (exact for
# positive variables / integer powers in DSGE Calvo & CES equations).
function _decompose_affine_target(
    expr::SymExpr,
    target::SymExpr,
    vname::Symbol,
)::Union{Nothing,Tuple{SymExpr,SymExpr}}
    expr == target && return (_SS_ONE, _SS_ZERO)
    !_ss_contains_var(expr, vname) && return (_SS_ZERO, expr)

    expr.kind === :call || return nothing
    op = expr.val::Symbol
    nargs = length(expr.args)

    if nargs == 1 && op === :-
        sub = _decompose_affine_target(expr.args[1], target, vname)
        sub === nothing && return nothing
        return (_ss_negate(sub[1]), _ss_negate(sub[2]))
    elseif nargs == 2
        a, b = expr.args[1], expr.args[2]
        if op === :+
            da = _decompose_affine_target(a, target, vname)
            da === nothing && return nothing
            db = _decompose_affine_target(b, target, vname)
            db === nothing && return nothing
            return (sym_call(:+, da[1], db[1]), sym_call(:+, da[2], db[2]))
        elseif op === :-
            da = _decompose_affine_target(a, target, vname)
            da === nothing && return nothing
            db = _decompose_affine_target(b, target, vname)
            db === nothing && return nothing
            return (sym_call(:-, da[1], db[1]), sym_call(:-, da[2], db[2]))
        elseif op === :*
            ha = _ss_contains_var(a, vname)
            hb = _ss_contains_var(b, vname)
            (ha && hb) && return nothing
            if !ha
                db = _decompose_affine_target(b, target, vname)
                db === nothing && return nothing
                return (sym_call(:*, a, db[1]), sym_call(:*, a, db[2]))
            else
                da = _decompose_affine_target(a, target, vname)
                da === nothing && return nothing
                return (sym_call(:*, da[1], b), sym_call(:*, da[2], b))
            end
        elseif op === :/
            _ss_contains_var(b, vname) && return nothing
            da = _decompose_affine_target(a, target, vname)
            da === nothing && return nothing
            return (sym_call(:/, da[1], b), sym_call(:/, da[2], b))
        elseif op === :^ && target.kind === :call && target.val === :^ && length(target.args) == 2
            # Match (u * w)^p or (u / w)^p against target = v^p
            tp_base = target.args[1]
            tp_exp = target.args[2]
            if b == tp_exp && !_ss_contains_var(b, vname)
                if a.kind === :call && a.val === :* && length(a.args) == 2
                    u, w = a.args[1], a.args[2]
                    if u == tp_base && !_ss_contains_var(w, vname)
                        return (sym_call(:^, w, tp_exp), _SS_ZERO)
                    elseif w == tp_base && !_ss_contains_var(u, vname)
                        return (sym_call(:^, u, tp_exp), _SS_ZERO)
                    end
                elseif a.kind === :call && a.val === :/ && length(a.args) == 2
                    u, w = a.args[1], a.args[2]
                    if u == tp_base && !_ss_contains_var(w, vname)
                        return (sym_call(:/, _SS_ONE, sym_call(:^, w, tp_exp)), _SS_ZERO)
                    end
                end
            end
        end
    end
    return nothing
end

# Collect candidate invertible wrapper subexpressions containing `vname`
function _collect_wrapper_targets!(
    out::Vector{SymExpr},
    seen::Set{SymExpr},
    se::SymExpr,
    vname::Symbol,
)
    _ss_contains_var(se, vname) || return nothing
    se.kind === :call || return nothing
    op = se.val::Symbol
    nargs = length(se.args)
    if (op === :log || op === :exp || op === :sqrt) && nargs == 1
        if !(se in seen)
            push!(seen, se)
            push!(out, se)
        end
    elseif op === :^ && nargs == 2 && !_ss_contains_var(se.args[2], vname)
        if !(se in seen)
            push!(seen, se)
            push!(out, se)
        end
        # Also register base^p when se is (base / c)^p or (c * base)^p
        base = se.args[1]
        if base.kind === :call && (base.val === :/ || base.val === :*) && length(base.args) == 2
            u, w = base.args[1], base.args[2]
            if _ss_contains_var(u, vname) && !_ss_contains_var(w, vname)
                alt = sym_call(:^, u, se.args[2])
                if !(alt in seen)
                    push!(seen, alt)
                    push!(out, alt)
                end
            elseif base.val === :* && _ss_contains_var(w, vname) && !_ss_contains_var(u, vname)
                alt = sym_call(:^, w, se.args[2])
                if !(alt in seen)
                    push!(seen, alt)
                    push!(out, alt)
                end
            end
        end
    elseif op === :/ && nargs == 2 && !_ss_contains_var(se.args[1], vname) && _ss_contains_var(se.args[2], vname)
        recip = sym_call(:/, _SS_ONE, se.args[2])
        if !(recip in seen)
            push!(seen, recip)
            push!(out, recip)
        end
    elseif op === :expm1_div && nargs == 2 && !_ss_contains_var(se.args[2], vname)
        if !(se in seen)
            push!(seen, se)
            push!(out, se)
        end
    end
    # Recurse into linear/multiplicative parents so outer wrappers are tried before inner ones
    if op === :+ || op === :- || op === :* || op === :/
        for a in se.args
            _collect_wrapper_targets!(out, seen, a, vname)
        end
    end
    return nothing
end

# Extract monomial form `coeff * base^exp` for a single additive term with respect to `vname`
function _extract_monomial_var(
    term::SymExpr,
    vname::Symbol,
)::Union{Nothing,Tuple{SymExpr,SymExpr,SymExpr}}
    # Returns (coeff, base_of_v, exp_expr) where coeff & exp_expr are free of vname
    # and base_of_v is either sym_var(vname, 0) or affine in vname (e.g. 1 + r_ib)
    if !_ss_contains_var(term, vname)
        return (term, sym_var(vname, 0), _SS_ZERO)
    end
    coeff = Ref(1.0)
    bases = SymExpr[]
    exps = SymExpr[]
    base_pos = Dict{SymExpr,Int}()
    exp_arg_terms = SymExpr[]
    ok = _collect_mul_factors!(coeff, bases, exps, base_pos, exp_arg_terms, term, 1)
    ok || return nothing
    for ea in exp_arg_terms
        _ss_contains_var(ea, vname) && return nothing
    end

    v_base = nothing
    v_exp = nothing
    p_num = SymExpr[]
    p_den = SymExpr[]
    if !isempty(exp_arg_terms)
        acc = exp_arg_terms[1]
        for i in 2:length(exp_arg_terms)
            acc = sym_call(:+, acc, exp_arg_terms[i])
        end
        push!(p_num, sym_call(:exp, _ss_simplify_add(acc)))
    end

    for i in eachindex(bases)
        b = bases[i]
        e = exps[i]
        _ss_is_zero(e) && continue
        _ss_contains_var(e, vname) && return nothing
        if _ss_contains_var(b, vname)
            # Check if b itself is affine in vname (e.g. v or 1 + v or c * v)
            lin_b = _decompose_affine_target(b, sym_var(vname, 0), vname)
            lin_b === nothing && return nothing
            # Normalize b = c*v when B == 0 so (c*v)^e splits cleanly into c^e * v^e
            A_b = _ss_simplify(lin_b[1])
            B_b = _ss_simplify(lin_b[2])
            if _ss_is_zero(B_b)
                if !_ss_is_one(A_b)
                    push!(p_num, _ss_build_pow(A_b, e))
                end
                b_canon = sym_var(vname, 0)
            else
                b_canon = b
            end
            if v_base === nothing
                v_base = b_canon
                v_exp = e
            elseif v_base == b_canon
                v_exp = _ss_simplify_add(sym_call(:+, v_exp, e))
            else
                return nothing
            end
        else
            if _ss_is_neg_exp(e)
                push!(p_den, _ss_build_pow(b, _ss_simplify_pass(_ss_negate(e))))
            else
                push!(p_num, _ss_build_pow(b, e))
            end
        end
    end

    v_base === nothing && return (term, sym_var(vname, 0), _SS_ZERO)
    c_expr = _ss_simplify(_assemble_quot(coeff[], p_num, p_den))
    return (c_expr, v_base, v_exp)
end

# Check if all denominators containing `vname` in `expr` share a single denominator `D`
function _find_common_var_denom(expr::SymExpr, vname::Symbol)::Union{Nothing,SymExpr}
    raw_terms = Tuple{Float64,SymExpr}[]
    _collect_add_terms!(raw_terms, expr, 1.0)
    cand_den = nothing
    for (_, t) in raw_terms
        _ss_contains_var(t, vname) || continue
        if t.kind === :call && t.val === :/ && length(t.args) == 2 && _ss_contains_var(t.args[2], vname)
            d = t.args[2]
            if cand_den === nothing
                cand_den = d
            elseif cand_den != d
                return nothing
            end
        end
    end
    return cand_den
end

"""
    _try_isolate_var(expr::SymExpr, vname::Symbol; positive_v::Bool=false, depth::Int=0) -> Union{Nothing,SymExpr}

Attempt to solve `expr == 0` symbolically for endogenous variable `vname` as an
explicit `SymExpr` in all remaining variables and parameters. Returns `nothing`
if `vname` cannot be cleanly isolated or if the resulting expression exceeds the
AST size bound.
"""
function _try_isolate_var(
    expr::SymExpr,
    vname::Symbol;
    positive_v::Bool=false,
    param_idx::Union{Nothing,Dict{Symbol,Int}}=nothing,
    param_values::Union{Nothing,Vector{Float64}}=nothing,
    peeled_baseline::Union{Nothing,Dict{Symbol,Float64}}=nothing,
    depth::Int=0,
)::Union{Nothing,SymExpr}
    depth > 4 && return nothing
    _ss_contains_var(expr, vname) || return nothing

    # Rule 0: Single quotient num / den == 0  =>  num == 0
    if expr.kind === :call && expr.val === :/ && length(expr.args) == 2 &&
       _ss_contains_var(expr.args[1], vname) && !_ss_contains_var(expr.args[2], vname)
        return _try_isolate_var(expr.args[1], vname; positive_v=positive_v,
                                param_idx=param_idx, param_values=param_values,
                                peeled_baseline=peeled_baseline, depth=depth + 1)
    end

    vnode = sym_var(vname, 0)

    # Rule 1: Direct affine A * v + B == 0  =>  v = -B / A
    lin = _decompose_affine_target(expr, vnode, vname)
    if lin !== nothing
        A = _ss_simplify(lin[1])
        _ss_is_zero(A) && return nothing
        # Refuse dividing by a coefficient `A` that vanishes at baseline BEFORE
        # `_ss_simplify(-B / A)` can silently cancel `0 / 0 -> 1` (e.g. quest3 eq[17]).
        if param_idx !== nothing && param_values !== nothing && peeled_baseline !== nothing &&
           _has_baseline_zero_mul_factor(A, param_idx, param_values, peeled_baseline)
            return nothing
        end
        B = _ss_simplify(lin[2])
        if _ss_is_zero(B)
            # NEVER return `v = 0` from a variable-coupled product `A(other_vars) * v == 0`
            # (would discard the true economic equilibrium branch `A(other_vars) == 0`).
            _ss_has_any_var(A) && return nothing
            return _SS_ZERO
        end
        rhs = _ss_simplify(sym_call(:/, _ss_negate(B), A))
        if !_ss_contains_var(rhs, vname) && !_ss_has_literal_zero_div(rhs) && _ss_ast_size(rhs, 200) <= 200
            return rhs
        end
        return nothing
    end

    # Rule 2: Affine in a single invertible wrapper U(inner(v))
    # Covers log(v), exp(v), sqrt(v), v^p, (A*v+B)^p, 1/(A*v+B), expm1_div(inner, p)
    targets = SymExpr[]
    seen = Set{SymExpr}()
    _collect_wrapper_targets!(targets, seen, expr, vname)
    for tgt in targets
        dec = _decompose_affine_target(expr, tgt, vname)
        dec === nothing && continue
        A = _ss_simplify(dec[1])
        _ss_is_zero(A) && continue
        if param_idx !== nothing && param_values !== nothing && peeled_baseline !== nothing &&
           _has_baseline_zero_mul_factor(A, param_idx, param_values, peeled_baseline)
            continue
        end
        B = _ss_simplify(dec[2])
        if _ss_is_zero(B)
            _ss_has_any_var(A) && continue
            rhs_u = _SS_ZERO
        else
            rhs_u = _ss_simplify(sym_call(:/, _ss_negate(B), A))
        end
        (_ss_contains_var(rhs_u, vname) || _ss_has_literal_zero_div(rhs_u)) && continue

        op = tgt.val::Symbol
        next_eq = if op === :log
            sym_call(:-, tgt.args[1], _ss_simplify(sym_call(:exp, rhs_u)))
        elseif op === :exp
            (_ss_is_zero(rhs_u) || (_ss_is_const(rhs_u) && _ss_cval(rhs_u) <= 0.0)) && continue
            sym_call(:-, tgt.args[1], _ss_simplify(sym_call(:log, rhs_u)))
        elseif op === :sqrt
            (_ss_is_const(rhs_u) && _ss_cval(rhs_u) < 0.0) && continue
            sym_call(:-, tgt.args[1], _ss_simplify(sym_call(:^, rhs_u, sym_const(2.0))))
        elseif op === :^
            p = tgt.args[2]
            _ss_is_zero(p) && continue
            inv_p = _ss_simplify(sym_call(:/, _SS_ONE, p))
            _ss_has_literal_zero_div(inv_p) && continue
            # Note: if rhs_u == 0 and p > 0, base == 0; otherwise base == rhs_u^(1/p)
            rhs_base = if _ss_is_zero(rhs_u)
                (_ss_is_const(p) && _ss_cval(p) > 0.0) ? _SS_ZERO : continue
            else
                _ss_simplify(sym_call(:^, rhs_u, inv_p))
            end
            sym_call(:-, tgt.args[1], rhs_base)
        elseif op === :/
            # 1 / den == rhs_u  =>  rhs_u * den - 1 == 0
            _ss_is_zero(rhs_u) && continue
            if param_idx !== nothing && param_values !== nothing && peeled_baseline !== nothing &&
               _has_baseline_zero_mul_factor(rhs_u, param_idx, param_values, peeled_baseline)
                continue
            end
            sym_call(:-, sym_call(:*, rhs_u, tgt.args[2]), _SS_ONE)
        elseif op === :expm1_div
            # expm1_div(inner, p) == 0  <=>  inner == 0
            _ss_is_zero(rhs_u) || continue
            tgt.args[1]
        else
            continue
        end
        sol = _try_isolate_var(_ss_simplify(next_eq), vname; positive_v=positive_v,
                               param_idx=param_idx, param_values=param_values,
                               peeled_baseline=peeled_baseline, depth=depth + 1)
        sol !== nothing && return sol
    end

    # Rule 3: Two-term equations:
    # (a) Recursive utility / nested power fixed point: c1 * v = c2 * (inner(v))^r
    #     => (c1/c2)^(1/r) * v^(1/r) - inner(v) = 0 (e.g. Epstein-Zin V = ((1-β)F^q + β V^q)^(1/q))
    # (b) Homogeneous monomial ratio: A * u^p + B * u^q == 0 (p != q)
    #     => u = (-B / A)^(1 / (p - q)) (e.g. Taylor rules r = C*r^crr, labor supply l + B*l^(1+φ) = 0)
    raw_terms = Tuple{Float64,SymExpr}[]
    _collect_add_terms!(raw_terms, expr, 1.0)
    if length(raw_terms) == 2
        s1, t1 = raw_terms[1]
        s2, t2 = raw_terms[2]
        e1 = s1 < 0.0 ? _ss_negate(t1) : t1
        e2 = s2 < 0.0 ? _ss_negate(t2) : t2

        # (3a) Nested power fixed point: c_lhs * v == c_rhs * (inner)^r
        for (lhs_c, rhs_c) in ((e1, _ss_negate(e2)), (e2, _ss_negate(e1)))
            lin_l = _decompose_affine_target(lhs_c, vnode, vname)
            if lin_l !== nothing && _ss_is_zero(_ss_simplify(lin_l[2]))
                A_l = _ss_simplify(lin_l[1])
                _ss_is_zero(A_l) && continue
                pow_info = _extract_outer_pow_term(rhs_c, vname)
                if pow_info !== nothing
                    c_r, inner_r, r_exp = pow_info
                    if !_ss_is_one(r_exp) && !_ss_is_zero(r_exp) &&
                       !_ss_contains_var(r_exp, vname) && _ss_contains_var(inner_r, vname)
                        inv_r = _ss_simplify(sym_call(:/, _SS_ONE, r_exp))
                        if !_ss_has_literal_zero_div(inv_r)
                            # Raise both sides to inv_r: (A_l / c_r)^inv_r * v^inv_r - inner_r = 0
                            ratio = _ss_simplify(sym_call(:/, A_l, c_r))
                            lifted = _ss_simplify(sym_call(
                                :-,
                                sym_call(:*, sym_call(:^, ratio, inv_r), sym_call(:^, vnode, inv_r)),
                                inner_r,
                            ))
                            sol = _try_isolate_var(lifted, vname; positive_v=positive_v,
                                                   param_idx=param_idx, param_values=param_values,
                                                   peeled_baseline=peeled_baseline, depth=depth + 1)
                            sol !== nothing && return sol
                        end
                    end
                end
            end
        end

        # (3b) Homogeneous monomial ratio A * u^p + B * u^q == 0
        m1 = _extract_monomial_var(e1, vname)
        m2 = _extract_monomial_var(e2, vname)
        if m1 !== nothing && m2 !== nothing
            A1, u1, p1 = m1
            A2, u2, p2 = m2
            if u1 == u2 || _ss_is_zero(p1) || _ss_is_zero(p2)
                u_eff = _ss_is_zero(p1) ? u2 : u1
                p_diff = _ss_simplify(sym_call(:-, p1, p2))
                if !_ss_is_zero(p_diff) && !_ss_has_literal_zero_div(p_diff)
                    # Guard against cancelling a potentially zero variable u == 0
                    # Allowed if one exponent is 0, or v is positive, or u != v (e.g. 1 + r_ib),
                    # or either exponent is non-integer/symbolic (which already enforces u > 0).
                    safe_cancel = _ss_is_zero(p1) || _ss_is_zero(p2) || positive_v ||
                                  (u_eff != vnode) || !_ss_is_int_const(p1) || !_ss_is_int_const(p2)
                    if safe_cancel
                        if param_idx !== nothing && param_values !== nothing && peeled_baseline !== nothing &&
                           _has_baseline_zero_mul_factor(A1, param_idx, param_values, peeled_baseline)
                            # Skip dividing by baseline-zero monomial coefficient A1
                        else
                            rhs_ratio = _ss_simplify(sym_call(:/, _ss_negate(A2), A1))
                            if !_ss_contains_var(rhs_ratio, vname) && !_ss_has_literal_zero_div(rhs_ratio)
                                inv_pd = _ss_simplify(sym_call(:/, _SS_ONE, p_diff))
                                if !_ss_has_literal_zero_div(inv_pd)
                                    target_val = _ss_simplify(sym_call(:^, rhs_ratio, inv_pd))
                                    sol = _try_isolate_var(_ss_simplify(sym_call(:-, u_eff, target_val)),
                                                           vname; positive_v=positive_v,
                                                           param_idx=param_idx, param_values=param_values,
                                                           peeled_baseline=peeled_baseline, depth=depth + 1)
                                    sol !== nothing && return sol
                                end
                            end
                        end
                    end
                end
            end
        end
    end

    # Rule 3c: Shifted-base power equation k_lin * u + k_pow * u^p == 0 where u = a*v + b
    # (e.g. interest-rate smoothing rules `1 + r = C * (1 + r)^rho`)
    if length(raw_terms) >= 3
        for tgt in targets
            (tgt.kind === :call && tgt.val === :^ && length(tgt.args) == 2) || continue
            u_base, p_exp = tgt.args[1], tgt.args[2]
            (u_base.kind === :call && (u_base.val === :+ || u_base.val === :-)) || continue
            _ss_contains_var(p_exp, vname) && continue
            lin_u = _decompose_affine_target(u_base, vnode, vname)
            lin_u === nothing && continue
            A_u = _ss_simplify(lin_u[1])
            B_u = _ss_simplify(lin_u[2])
            (_ss_is_zero(A_u) || _ss_is_zero(B_u)) && continue

            # Partition additive terms into those matching `coeff * u_base^p_exp` vs linear in `v`
            pow_coeffs = SymExpr[]
            rem_expr = _SS_ZERO
            ok_part = true
            for (sgn, t) in raw_terms
                et = sgn < 0.0 ? _ss_negate(t) : t
                dec_t = _decompose_affine_target(et, tgt, vname)
                if dec_t !== nothing && !_ss_is_zero(_ss_simplify(dec_t[1])) && _ss_is_zero(_ss_simplify(dec_t[2]))
                    push!(pow_coeffs, dec_t[1])
                else
                    rem_expr = _ss_is_zero(rem_expr) ? et : sym_call(:+, rem_expr, et)
                end
            end
            (!ok_part || isempty(pow_coeffs)) && continue

            lin_rem = _decompose_affine_target(rem_expr, vnode, vname)
            lin_rem === nothing && continue
            A_r = _ss_simplify(lin_rem[1])
            B_r = _ss_simplify(lin_rem[2])
            _ss_is_zero(A_r) && continue
            k_lin = _ss_simplify(sym_call(:/, A_r, A_u))
            _ss_is_zero(_ss_simplify(sym_call(:-, B_r, sym_call(:*, k_lin, B_u)))) || continue

            k_pow = pow_coeffs[1]
            for j in 2:length(pow_coeffs)
                k_pow = sym_call(:+, k_pow, pow_coeffs[j])
            end
            k_pow = _ss_simplify(k_pow)
            p_diff = _ss_simplify(sym_call(:-, _SS_ONE, p_exp))
            (_ss_is_zero(p_diff) || _ss_has_literal_zero_div(p_diff)) && continue
            rhs_ratio = _ss_simplify(sym_call(:/, _ss_negate(k_pow), k_lin))
            (_ss_contains_var(rhs_ratio, vname) || _ss_has_literal_zero_div(rhs_ratio)) && continue
            inv_pd = _ss_simplify(sym_call(:/, _SS_ONE, p_diff))
            _ss_has_literal_zero_div(inv_pd) && continue
            u_sol = _ss_simplify(sym_call(:^, rhs_ratio, inv_pd))
            sol = _try_isolate_var(_ss_simplify(sym_call(:-, u_base, u_sol)),
                                   vname; positive_v=positive_v,
                                   param_idx=param_idx, param_values=param_values,
                                   peeled_baseline=peeled_baseline, depth=depth + 1)
            sol !== nothing && return sol
        end
    end

    # Rule 4: Clear a single common denominator D(v) (e.g. c*v/(1 - v) - d == 0 or A/v + B == 0)
    den = _find_common_var_denom(expr, vname)
    if den !== nothing && _ss_ast_size(den, 32) <= 32
        # Never clear D(v) when EVERY term mentioning `vname` vanishes at baseline
        # (e.g. `other + 0.0 / (1 + v) == 0`, where clearing manufactures `v = 0 / other - 1` = 0/0).
        all_v_terms_zero_bl = false
        if param_idx !== nothing && param_values !== nothing && peeled_baseline !== nothing
            seen_v_term = false
            all_v_terms_zero_bl = true
            for (_, t) in raw_terms
                _ss_contains_var(t, vname) || continue
                seen_v_term = true
                if !_has_baseline_zero_mul_factor(t, param_idx, param_values, peeled_baseline)
                    all_v_terms_zero_bl = false
                    break
                end
            end
            all_v_terms_zero_bl = seen_v_term && all_v_terms_zero_bl
        end
        if !all_v_terms_zero_bl
            cleared_terms = SymExpr[]
            for (sgn, t) in raw_terms
                qt = _ss_simplify_mul(sym_call(:*, t, den))
                push!(cleared_terms, sgn < 0.0 ? _ss_negate(qt) : qt)
            end
            if !isempty(cleared_terms)
                acc = cleared_terms[1]
                for i in 2:length(cleared_terms)
                    acc = sym_call(:+, acc, cleared_terms[i])
                end
                cleared = _ss_simplify(acc)
                if _ss_ast_size(cleared, 200) <= 200 && cleared != expr
                    sol = _try_isolate_var(cleared, vname; positive_v=positive_v,
                                           param_idx=param_idx, param_values=param_values,
                                           peeled_baseline=peeled_baseline, depth=depth + 1)
                    sol !== nothing && return sol
                end
            end
        end
    end

    return nothing
end

# Recognize `c * inner^r` where `c` and `r` do not contain `vname`
function _extract_outer_pow_term(
    se::SymExpr,
    vname::Symbol,
)::Union{Nothing,Tuple{SymExpr,SymExpr,SymExpr}}
    if se.kind === :call && se.val === :^ && length(se.args) == 2 &&
       _ss_contains_var(se.args[1], vname) && !_ss_contains_var(se.args[2], vname)
        return (_SS_ONE, se.args[1], se.args[2])
    elseif se.kind === :call && se.val === :- && length(se.args) == 1
        sub = _extract_outer_pow_term(se.args[1], vname)
        sub === nothing && return nothing
        return (_ss_negate(sub[1]), sub[2], sub[3])
    elseif se.kind === :call && se.val === :* && length(se.args) == 2
        a, b = se.args[1], se.args[2]
        if !_ss_contains_var(a, vname)
            sub = _extract_outer_pow_term(b, vname)
            sub === nothing && return nothing
            return (_ss_simplify(sym_call(:*, a, sub[1])), sub[2], sub[3])
        elseif !_ss_contains_var(b, vname)
            sub = _extract_outer_pow_term(a, vname)
            sub === nothing && return nothing
            return (_ss_simplify(sym_call(:*, sub[1], b)), sub[2], sub[3])
        end
    elseif se.kind === :call && se.val === :/ && length(se.args) == 2 && !_ss_contains_var(se.args[2], vname)
        sub = _extract_outer_pow_term(se.args[1], vname)
        sub === nothing && return nothing
        return (_ss_simplify(sym_call(:/, sub[1], se.args[2])), sub[2], sub[3])
    end
    return nothing
end

# Detect exact 1-to-1 variable alias `v1 == v2` from a simplified 2-variable equation
function _try_detect_var_alias(
    expr::SymExpr,
    v1_name::Symbol,
    v2_name::Symbol,
)::Bool
    v1 = sym_var(v1_name, 0)
    v2 = sym_var(v2_name, 0)
    lin = _decompose_affine_target(expr, v1, v1_name)
    if lin !== nothing
        A = _ss_simplify(lin[1])
        if !_ss_is_zero(A)
            B = _ss_simplify(lin[2])
            rhs = _ss_simplify(sym_call(:/, _ss_negate(B), A))
            rhs == v2 && return true
        end
    end
    # Also recognize log(v1) == log(v2) or exp(v1) == exp(v2)
    for fn in (:log, :exp)
        t1 = sym_call(fn, v1)
        t2 = sym_call(fn, v2)
        d1 = _decompose_affine_target(expr, t1, v1_name)
        if d1 !== nothing
            A = _ss_simplify(d1[1])
            if !_ss_is_zero(A)
                rhs = _ss_simplify(sym_call(:/, _ss_negate(_ss_simplify(d1[2])), A))
                rhs == t2 && return true
            end
        end
    end
    return false
end

# =============================================================================
# Stage 3: Exact AST Domain Inference (`VarDomain`)
# =============================================================================

function _eval_baseline_expr(
    se::SymExpr,
    param_idx::Dict{Symbol,Int},
    param_values::Vector{Float64},
    peeled_baseline::Dict{Symbol,Float64},
)::Float64
    k = se.kind
    if k === :const
        return se.val::Float64
    elseif k === :param
        idx = get(param_idx, se.val::Symbol, 0)
        return idx == 0 ? NaN : param_values[idx]
    elseif k === :var
        return get(peeled_baseline, (se.val::Tuple{Symbol,Int})[1], NaN)
    elseif k === :call
        op = se.val::Symbol
        nargs = length(se.args)
        if nargs == 1
            v = _eval_baseline_expr(se.args[1], param_idx, param_values, peeled_baseline)
            isfinite(v) || return NaN
            op === :-    && return -v
            op === :exp  && return exp(v)
            op === :log  && return v > 0.0 ? log(v) : NaN
            op === :sqrt && return v >= 0.0 ? sqrt(v) : NaN
            op === :abs  && return abs(v)
            op === :sin  && return sin(v)
            op === :cos  && return cos(v)
            op === :tanh && return tanh(v)
            op === :sinh && return sinh(v)
            op === :cosh && return cosh(v)
            return NaN
        elseif nargs == 2
            a = _eval_baseline_expr(se.args[1], param_idx, param_values, peeled_baseline)
            b = _eval_baseline_expr(se.args[2], param_idx, param_values, peeled_baseline)
            (isfinite(a) && isfinite(b)) || return NaN
            op === :+ && return a + b
            op === :- && return a - b
            op === :* && return a * b
            op === :/ && return b != 0.0 ? a / b : NaN
            op === :^ && return (a > 0.0 || (a == 0.0 && b >= 0.0) || (isinteger(b) && (a != 0.0 || b >= 0.0))) ? a ^ b : NaN
            op === :max && return max(a, b)
            op === :min && return min(a, b)
            op === :expm1_div && return _expm1_div(a, b)
            return NaN
        end
    end
    return NaN
end

function _is_strictly_positive_expr(
    se::SymExpr,
    has_pos::Vector{Bool},
    endog_idx::Dict{Symbol,Int},
    param_idx::Dict{Symbol,Int},
    param_values::Vector{Float64},
    peeled_baseline::Dict{Symbol,Float64},
)::Bool
    k = se.kind
    if k === :const
        return _ss_cval(se) > 0.0
    elseif k === :param
        idx = get(param_idx, se.val::Symbol, 0)
        return idx != 0 && isfinite(param_values[idx]) && param_values[idx] > 0.0
    elseif k === :var
        vname = (se.val::Tuple{Symbol,Int})[1]
        idx = get(endog_idx, vname, 0)
        if idx != 0 && has_pos[idx]
            return true
        end
        pv = get(peeled_baseline, vname, NaN)
        return isfinite(pv) && pv > 0.0
    elseif k === :call
        op = se.val::Symbol
        nargs = length(se.args)
        if op === :exp && nargs == 1
            return true
        elseif op === :sqrt && nargs == 1
            return _is_strictly_positive_expr(se.args[1], has_pos, endog_idx, param_idx, param_values, peeled_baseline)
        elseif (op === :* || op === :/ || op === :+) && nargs == 2
            return _is_strictly_positive_expr(se.args[1], has_pos, endog_idx, param_idx, param_values, peeled_baseline) &&
                   _is_strictly_positive_expr(se.args[2], has_pos, endog_idx, param_idx, param_values, peeled_baseline)
        elseif op === :^ && nargs == 2
            return _is_strictly_positive_expr(se.args[1], has_pos, endog_idx, param_idx, param_values, peeled_baseline)
        end
        # Fallback for variable-free or peeled-baseline-only expressions (e.g. 1 - alpha, exp(eps_l) - 1)
        bv = _eval_baseline_expr(se, param_idx, param_values, peeled_baseline)
        return isfinite(bv) && bv > 0.0
    end
    return false
end

# Extract effective sign and unsigned expression of an additive term using baseline param signs
function _strip_term_sign(
    sgn::Float64,
    term::SymExpr,
    param_idx::Dict{Symbol,Int},
    param_values::Vector{Float64},
    peeled_baseline::Dict{Symbol,Float64},
)::Tuple{Float64,SymExpr}
    eff = sgn
    cur = term
    while true
        if _ss_is_const(cur)
            v = _ss_cval(cur)
            if v < 0.0
                eff = -eff
                cur = _ss_norm_const(-v)
            end
            break
        elseif cur.kind === :call && cur.val === :- && length(cur.args) == 1
            eff = -eff
            cur = cur.args[1]
        elseif cur.kind === :call && cur.val === :* && length(cur.args) == 2
            a, b = cur.args[1], cur.args[2]
            va = _eval_baseline_expr(a, param_idx, param_values, peeled_baseline)
            if isfinite(va) && va < 0.0
                eff = -eff
                cur = sym_call(:*, _ss_negate(a), b)
                continue
            end
            vb = _eval_baseline_expr(b, param_idx, param_values, peeled_baseline)
            if isfinite(vb) && vb < 0.0
                eff = -eff
                cur = sym_call(:*, a, _ss_negate(b))
                continue
            end
            break
        elseif cur.kind === :call && cur.val === :/ && length(cur.args) == 2
            a, b = cur.args[1], cur.args[2]
            va = _eval_baseline_expr(a, param_idx, param_values, peeled_baseline)
            if isfinite(va) && va < 0.0
                eff = -eff
                cur = sym_call(:/, _ss_negate(a), b)
                continue
            end
            vb = _eval_baseline_expr(b, param_idx, param_values, peeled_baseline)
            if isfinite(vb) && vb < 0.0
                eff = -eff
                cur = sym_call(:/, a, _ss_negate(b))
                continue
            end
            break
        else
            bv = _eval_baseline_expr(cur, param_idx, param_values, peeled_baseline)
            if isfinite(bv) && bv < 0.0
                eff = -eff
                cur = _ss_negate(cur)
            end
            break
        end
    end
    return (eff, cur)
end

# If `term` is a product/quotient of strictly positive factors times a single
# unknown-sign variable `v^e` (with e non-even-int and nonzero), return `v`'s index.
function _sole_unknown_pos_var(
    term::SymExpr,
    has_pos::Vector{Bool},
    vars::Vector{VariableDecl},
    endog_idx::Dict{Symbol,Int},
    param_idx::Dict{Symbol,Int},
    param_values::Vector{Float64},
    peeled_baseline::Dict{Symbol,Float64},
)::Int
    if _ss_is_var(term)
        idx = get(endog_idx, _ss_vname(term), 0)
        return (idx != 0 && !has_pos[idx] && vars[idx].scale !== :log) ? idx : 0
    end
    coeff = Ref(1.0)
    bases = SymExpr[]
    exps = SymExpr[]
    base_pos = Dict{SymExpr,Int}()
    exp_terms = SymExpr[]
    _collect_mul_factors!(coeff, bases, exps, base_pos, exp_terms, term, 1) || return 0
    coeff[] > 0.0 || return 0

    cand_idx = 0
    for i in eachindex(bases)
        b = bases[i]
        e = exps[i]
        _ss_is_zero(e) && continue
        if _is_strictly_positive_expr(b, has_pos, endog_idx, param_idx, param_values, peeled_baseline)
            continue
        end
        if _ss_is_var(b) && !_ss_is_even_int_const(e)
            idx = get(endog_idx, _ss_vname(b), 0)
            if idx != 0 && vars[idx].scale !== :log
                if cand_idx == 0 || cand_idx == idx
                    cand_idx = idx
                    continue
                end
            end
        end
        return 0
    end
    return (cand_idx != 0 && !has_pos[cand_idx]) ? cand_idx : 0
end

function _infer_ss_domains(
    eq_exprs::Vector{SymExpr},
    vars::Vector{VariableDecl},
    endog_idx::Dict{Symbol,Int},
    param_idx::Dict{Symbol,Int},
    param_values::Vector{Float64};
    peeled_rhs::Vector{Tuple{Int,Int,SymExpr}}=Tuple{Int,Int,SymExpr}[],
    peeled_baseline::Dict{Symbol,Float64}=Dict{Symbol,Float64}(),
    active_eqs::Union{Nothing,Vector{SymExpr}}=nothing,
)::Vector{VarDomain}
    ny = length(vars)
    has_pos = fill(false, ny)
    has_ub1 = fill(false, ny)
    ratio_pairs = Tuple{Int,Int}[] # (i, j) where (v_i / v_j)^non_int or (v_i * v_j)^non_int > 0

    # 1. Explicit VariableDecl bounds
    @inbounds for i in 1:ny
        v = vars[i]
        v.scale === :log && continue
        lb, ub = v.bounds
        if isfinite(lb) && lb >= 0.0
            has_pos[i] = true
        end
        if isfinite(ub) && ub <= 1.0
            has_ub1[i] = true
        end
    end

    # Helper: inspect `arg > 0` constraint from log(arg), sqrt(arg), or arg^non_int_p
    function _record_pos_arg(arg::SymExpr)
        if _ss_is_var(arg)
            idx = get(endog_idx, _ss_vname(arg), 0)
            if idx != 0 && vars[idx].scale !== :log
                has_pos[idx] = true
            end
            return nothing
        end
        arg.kind === :call || return nothing
        op = arg.val::Symbol
        nargs = length(arg.args)
        if op === :- && nargs == 2
            # 1 - v > 0  =>  v < 1
            if _ss_is_one(arg.args[1]) && _ss_is_var(arg.args[2])
                idx = get(endog_idx, _ss_vname(arg.args[2]), 0)
                if idx != 0 && vars[idx].scale !== :log
                    has_ub1[idx] = true
                end
            end
        elseif (op === :* || op === :/) && nargs == 2
            a, b = arg.args[1], arg.args[2]
            if _ss_is_var(a) && !_ss_has_any_var(b)
                bv = _ss_eval_param_only(b, param_idx, param_values)
                if isfinite(bv) && bv > 0.0
                    idx = get(endog_idx, _ss_vname(a), 0)
                    if idx != 0 && vars[idx].scale !== :log
                        has_pos[idx] = true
                    end
                end
            elseif op === :* && _ss_is_var(b) && !_ss_has_any_var(a)
                av = _ss_eval_param_only(a, param_idx, param_values)
                if isfinite(av) && av > 0.0
                    idx = get(endog_idx, _ss_vname(b), 0)
                    if idx != 0 && vars[idx].scale !== :log
                        has_pos[idx] = true
                    end
                end
            elseif _ss_is_var(a) && _ss_is_var(b)
                i1 = get(endog_idx, _ss_vname(a), 0)
                i2 = get(endog_idx, _ss_vname(b), 0)
                if i1 != 0 && i2 != 0 && i1 != i2 && vars[i1].scale !== :log && vars[i2].scale !== :log
                    push!(ratio_pairs, (i1, i2))
                end
            elseif op === :* && _ss_is_var(a) && b.kind === :call && b.val === :- && length(b.args) == 2 &&
                   _ss_is_one(b.args[1]) && !_ss_has_any_var(b.args[2])
                bv = _ss_eval_param_only(b, param_idx, param_values)
                if isfinite(bv) && bv > 0.0
                    idx = get(endog_idx, _ss_vname(a), 0)
                    if idx != 0 && vars[idx].scale !== :log
                        has_pos[idx] = true
                    end
                end
            end
        end
        return nothing
    end

    function _walk_domain(se::SymExpr)
        se.kind === :call || return nothing
        op = se.val::Symbol
        nargs = length(se.args)
        if (op === :log || op === :sqrt) && nargs == 1
            _record_pos_arg(se.args[1])
        elseif op === :^ && nargs == 2
            # Non-integer constant or symbolic exponent enforces base > 0
            if !_ss_is_int_const(se.args[2])
                _record_pos_arg(se.args[1])
            end
        end
        for a in se.args
            _walk_domain(a)
        end
        return nothing
    end

    for eq in eq_exprs
        _walk_domain(eq)
    end

    # Fixed-point transitive positivity propagation across:
    # (a) positive product/ratio pairs `(u / v)^p`, `(u * v)^p`
    # (b) positive peeled assignments `v = pos_expr`
    # (c) positive-balance equations `c*v^e == sum(pos_terms)` (requires at least one
    #     seeded positive variable or `exp(...)` so pure linear zero-SS models stay `:free`)
    prop_eqs = active_eqs === nothing ? eq_exprs : active_eqs
    has_any_pos_seed = any(has_pos)
    if !has_any_pos_seed
        # Check if any equation contains exp(...) alongside a variable
        for eq in prop_eqs
            if _ss_contains_op(eq, :exp)
                has_any_pos_seed = true
                break
            end
        end
    end

    if has_any_pos_seed || !isempty(ratio_pairs)
        raw_terms = Tuple{Float64,SymExpr}[]
        for _ in 1:16
            changed = false
            for (i1, i2) in ratio_pairs
                if has_pos[i1] && !has_pos[i2]
                    has_pos[i2] = true
                    changed = true
                elseif has_pos[i2] && !has_pos[i1]
                    has_pos[i1] = true
                    changed = true
                end
            end
            for (vi, _, rhs) in peeled_rhs
                if !has_pos[vi] && vars[vi].scale !== :log &&
                   _is_strictly_positive_expr(rhs, has_pos, endog_idx, param_idx, param_values, peeled_baseline)
                    has_pos[vi] = true
                    changed = true
                end
            end
            if has_any_pos_seed
                for eq in prop_eqs
                    empty!(raw_terms)
                    _collect_add_terms!(raw_terms, eq, 1.0)
                    nt = length(raw_terms)
                    nt >= 2 || continue

                    # Partition additive terms by effective sign at baseline
                    pos_side = SymExpr[]
                    neg_side = SymExpr[]
                    for (sgn, t) in raw_terms
                        eff, ut = _strip_term_sign(sgn, t, param_idx, param_values, peeled_baseline)
                        if eff > 0.0
                            push!(pos_side, ut)
                        else
                            push!(neg_side, ut)
                        end
                    end
                    (isempty(pos_side) || isempty(neg_side)) && continue

                    # If one side has a single term `pos_factors * v^e` and ALL terms on the
                    # opposite side are strictly positive (with >= 1 variable or exp), v > 0!
                    for (single_side, other_side) in ((pos_side, neg_side), (neg_side, pos_side))
                        length(single_side) == 1 || continue
                        all_other_pos = true
                        other_has_seed = false
                        for ot in other_side
                            if !_is_strictly_positive_expr(ot, has_pos, endog_idx, param_idx, param_values, peeled_baseline)
                                all_other_pos = false
                                break
                            end
                            if _ss_has_any_var(ot) || _ss_contains_op(ot, :exp)
                                other_has_seed = true
                            end
                        end
                        (all_other_pos && other_has_seed) || continue
                        vi = _sole_unknown_pos_var(single_side[1], has_pos, vars, endog_idx,
                                                   param_idx, param_values, peeled_baseline)
                        if vi != 0
                            # Do not override variables known to be 0 or negative in peeled_baseline
                            bv = get(peeled_baseline, vars[vi].name, NaN)
                            if isnan(bv) || bv > 0.0
                                has_pos[vi] = true
                                changed = true
                            end
                        end
                    end
                end
            end
            changed || break
        end
    end

    domains = Vector{VarDomain}(undef, ny)
    @inbounds for i in 1:ny
        v = vars[i]
        lb_decl, ub_decl = v.bounds
        is_log = v.scale === :log
        if is_log
            domains[i] = VarDomain(:free, -Inf, Inf, true, v.init)
        elseif has_pos[i] && has_ub1[i]
            lb = isfinite(lb_decl) ? max(0.0, lb_decl) : 0.0
            ub = isfinite(ub_decl) ? min(1.0, ub_decl) : 1.0
            domains[i] = VarDomain(:unit, lb, ub, false, v.init)
        elseif has_pos[i]
            lb = isfinite(lb_decl) ? max(0.0, lb_decl) : 0.0
            domains[i] = VarDomain(:positive, lb, ub_decl, false, v.init)
        else
            ub = has_ub1[i] ? (isfinite(ub_decl) ? min(1.0, ub_decl) : 1.0) : ub_decl
            domains[i] = VarDomain(:free, lb_decl, ub, false, v.init)
        end
    end
    return domains
end

function _ss_contains_op(se::SymExpr, target_op::Symbol)::Bool
    se.kind === :call || return false
    se.val === target_op && return true
    for a in se.args
        _ss_contains_op(a, target_op) && return true
    end
    return false
end

# =============================================================================
# Stage 4a: Sparse Dulmage-Mendelsohn / Tarjan SCC Decomposition
# =============================================================================

function _ss_dm_scc_pairs(
    eq_neighbors::Vector{Vector{Int}},
    n::Int,
)::Vector{Tuple{Vector{Int},Vector{Int}}}
    n == 0 && return Tuple{Vector{Int},Vector{Int}}[]
    length(eq_neighbors) == n || return [(collect(1:n), collect(1:length(eq_neighbors)))]

    # Deterministic greedy initial matching + Kuhn augmenting paths on sparse adjacency lists
    match_var = zeros(Int, n) # match_var[v] = eq assigned to local var v
    match_eq = zeros(Int, n)
    @inbounds for eq in 1:n
        for v in eq_neighbors[eq]
            if match_var[v] == 0
                match_var[v] = eq
                match_eq[eq] = v
                break
            end
        end
    end

    visited = zeros(Int, n)
    stamp = 0
    function _augment(eq::Int, cur_stamp::Int)::Bool
        @inbounds for v in eq_neighbors[eq]
            if visited[v] != cur_stamp
                visited[v] = cur_stamp
                prev_eq = match_var[v]
                if prev_eq == 0 || _augment(prev_eq, cur_stamp)
                    match_var[v] = eq
                    match_eq[eq] = v
                    return true
                end
            end
        end
        return false
    end

    for eq in 1:n
        if match_eq[eq] == 0
            stamp += 1
            _augment(eq, stamp)
        end
    end

    if any(==(0), match_var)
        return [(collect(1:n), collect(1:n))]
    end

    # Tarjan SCC emitting components in bottom-up (reverse topological) solve order
    index_counter = Ref(0)
    indices = zeros(Int, n)
    lowlink = zeros(Int, n)
    on_stack = fill(false, n)
    stack = Int[]
    pairs = Tuple{Vector{Int},Vector{Int}}[]

    function _strongconnect(v::Int)
        index_counter[] += 1
        idx_v = index_counter[]
        indices[v] = idx_v
        lowlink[v] = idx_v
        push!(stack, v)
        on_stack[v] = true

        eq = match_var[v]
        for w in eq_neighbors[eq]
            w == v && continue
            if indices[w] == 0
                _strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elseif on_stack[w]
                lowlink[v] = min(lowlink[v], indices[w])
            end
        end

        if lowlink[v] == indices[v]
            v_blk = Int[]
            e_blk = Int[]
            while true
                w = pop!(stack)
                on_stack[w] = false
                push!(v_blk, w)
                push!(e_blk, match_var[w])
                w == v && break
            end
            sort!(v_blk)
            sort!(e_blk)
            push!(pairs, (v_blk, e_blk))
        end
    end

    for v in 1:n
        if indices[v] == 0
            _strongconnect(v)
        end
    end
    return pairs
end

# =============================================================================
# Stage 4b: Parametric Affine Block Extractor (`:linear_block`)
# =============================================================================

function _decompose_block_affine_expr(
    se::SymExpr,
    blk_var_loc::Dict{Symbol,Int},
)::Union{Nothing,Tuple{Dict{Int,SymExpr},SymExpr}}
    k = se.kind
    if k === :var
        loc = get(blk_var_loc, (se.val::Tuple{Symbol,Int})[1], 0)
        if loc != 0
            return (Dict{Int,SymExpr}(loc => _SS_ONE), _SS_ZERO)
        else
            return (Dict{Int,SymExpr}(), se)
        end
    elseif k !== :call
        return (Dict{Int,SymExpr}(), se)
    end

    op = se.val::Symbol
    nargs = length(se.args)
    if nargs == 1 && op === :-
        sub = _decompose_block_affine_expr(se.args[1], blk_var_loc)
        sub === nothing && return nothing
        coeffs = Dict{Int,SymExpr}(j => _ss_negate(c) for (j, c) in sub[1])
        return (coeffs, _ss_negate(sub[2]))
    elseif nargs == 2 && (op === :+ || op === :-)
        da = _decompose_block_affine_expr(se.args[1], blk_var_loc)
        da === nothing && return nothing
        db = _decompose_block_affine_expr(se.args[2], blk_var_loc)
        db === nothing && return nothing
        coeffs = copy(da[1])
        for (j, cb) in db[1]
            c_add = op === :+ ? cb : _ss_negate(cb)
            if haskey(coeffs, j)
                coeffs[j] = sym_call(:+, coeffs[j], c_add)
            else
                coeffs[j] = c_add
            end
        end
        b_out = op === :+ ? sym_call(:+, da[2], db[2]) : sym_call(:-, da[2], db[2])
        return (coeffs, b_out)
    elseif nargs == 2 && op === :*
        da = _decompose_block_affine_expr(se.args[1], blk_var_loc)
        da === nothing && return nothing
        db = _decompose_block_affine_expr(se.args[2], blk_var_loc)
        db === nothing && return nothing
        has_a = !isempty(da[1])
        has_b = !isempty(db[1])
        (has_a && has_b) && return nothing
        if !has_a
            scale = se.args[1]
            coeffs = Dict{Int,SymExpr}(j => sym_call(:*, scale, c) for (j, c) in db[1])
            return (coeffs, sym_call(:*, scale, db[2]))
        else
            scale = se.args[2]
            coeffs = Dict{Int,SymExpr}(j => sym_call(:*, c, scale) for (j, c) in da[1])
            return (coeffs, sym_call(:*, da[2], scale))
        end
    elseif nargs == 2 && op === :/
        db = _decompose_block_affine_expr(se.args[2], blk_var_loc)
        (db === nothing || !isempty(db[1])) && return nothing
        da = _decompose_block_affine_expr(se.args[1], blk_var_loc)
        da === nothing && return nothing
        den = se.args[2]
        coeffs = Dict{Int,SymExpr}(j => sym_call(:/, c, den) for (j, c) in da[1])
        return (coeffs, sym_call(:/, da[2], den))
    else
        # Nonlinear op: allowed iff it contains NO variable from blk_var_loc
        for a in se.args
            _contains_any_in_dict(a, blk_var_loc) && return nothing
        end
        return (Dict{Int,SymExpr}(), se)
    end
end

function _contains_any_in_dict(se::SymExpr, d::Dict{Symbol,Int})::Bool
    k = se.kind
    if k === :var
        return haskey(d, (se.val::Tuple{Symbol,Int})[1])
    elseif k === :call || k === :expect
        for a in se.args
            _contains_any_in_dict(a, d) && return true
        end
    end
    return false
end

function _try_build_linear_block_step(
    eq_exprs_blk::Vector{SymExpr},
    v_blk::Vector{Int},
    e_blk::Vector{Int},
    ce::CompiledEconomy,
)::Union{Nothing,SSBlockStep}
    k = length(v_blk)
    blk_var_loc = Dict{Symbol,Int}(ce.endog[v_blk[j]] => j for j in 1:k)

    # Extract symbolic rows A[i, j] and b[i]
    col_entries = [Tuple{Int,SymExpr}[] for _ in 1:k]
    b_exprs = Vector{SymExpr}(undef, k)
    S_sub = falses(k, k)

    for i in 1:k
        dec = _decompose_block_affine_expr(eq_exprs_blk[i], blk_var_loc)
        dec === nothing && return nothing
        row_coeffs, b_raw = dec
        b_s = _ss_simplify(b_raw)
        _ss_has_literal_zero_div(b_s) && return nothing
        b_exprs[i] = b_s
        for (j, c_raw) in row_coeffs
            c_s = _ss_simplify(c_raw)
            _ss_has_literal_zero_div(c_s) && return nothing
            _ss_is_zero(c_s) && continue
            S_sub[i, j] = true
            push!(col_entries[j], (i, c_s))
        end
    end

    # Build CSC structure in exact sorted column-major order
    csc_colptr = Vector{Int}(undef, k + 1)
    csc_rowval = Int[]
    nz_exprs = SymExpr[]
    csc_colptr[1] = 1
    for j in 1:k
        ents = col_entries[j]
        sort!(ents; by=first)
        for (row, expr) in ents
            push!(csc_rowval, row)
            push!(nz_exprs, expr)
        end
        csc_colptr[j + 1] = length(csc_rowval) + 1
    end

    ny = length(ce.endog)
    np = length(ce.param_index)
    empty_exog = Dict{Symbol,Int}()

    all_lin_exprs = vcat(nz_exprs, b_exprs)
    jac_nz_tape = compile_tape(
        all_lin_exprs,
        ce.endog_index,
        empty_exog,
        ce.param_index;
        n_endog=ny,
        n_exog=0,
        n_params=np,
        enable_cse=true,
    )
    res_tape = compile_tape(
        eq_exprs_blk,
        ce.endog_index,
        empty_exog,
        ce.param_index;
        n_endog=ny,
        n_exog=0,
        n_params=np,
        enable_cse=true,
    )

    is_hom = all(_ss_is_zero, b_exprs)
    return SSBlockStep(
        :linear_block,
        v_blk,
        e_blk,
        Int[],
        Int[],
        nothing,
        res_tape,
        S_sub,
        jac_nz_tape,
        csc_colptr,
        csc_rowval,
        Int[],
        0,
        is_hom,
    )
end

# =============================================================================
# Stage 4c: Greedy Causal Algebraic Tearing (`:torn_nonlinear`)
# =============================================================================

function _expr_has_sub_under_domain_op(se::SymExpr)::Bool
    se.kind === :call || return false
    op = se.val::Symbol
    nargs = length(se.args)
    if (op === :log || op === :sqrt) && nargs == 1
        return _expr_contains_sub(se.args[1])
    elseif op === :^ && nargs == 2 && !_ss_is_int_const(se.args[2])
        return _expr_contains_sub(se.args[1])
    end
    for a in se.args
        _expr_has_sub_under_domain_op(a) && return true
    end
    return false
end

function _expr_contains_sub(se::SymExpr)::Bool
    se.kind === :call || return false
    op = se.val::Symbol
    if op === :- && length(se.args) == 2
        return true
    elseif op === :+ && length(se.args) == 2
        for a in se.args
            if a.kind === :call && a.val === :- && length(a.args) == 1
                return true
            end
        end
    end
    for a in se.args
        _expr_contains_sub(a) && return true
    end
    return false
end

function _isolation_cost(
    orig_lhs_vname::Symbol,
    eq_expr::SymExpr,
    vname::Symbol,
    rhs::SymExpr,
    dom::VarDomain,
)::Int
    is_orig_lhs = (orig_lhs_vname === vname)
    has_fragile = _expr_has_sub_under_domain_op(rhs)
    if has_fragile
        return is_orig_lhs ? 4 : 6
    end
    # Check if linear in vname
    lin = _decompose_affine_target(eq_expr, sym_var(vname, 0), vname)
    if lin !== nothing
        A = _ss_simplify(lin[1])
        if is_orig_lhs && (_ss_is_one(A) || _ss_is_neg1(A))
            return 0
        elseif is_orig_lhs
            return 1
        elseif !_ss_has_any_var(A)
            if dom.kind !== :free && _expr_contains_sub(rhs)
                return 4
            end
            return 2
        else
            if dom.kind !== :free && _expr_contains_sub(rhs)
                return 5
            end
            return 3
        end
    end
    return is_orig_lhs ? 2 : 3
end

# True iff `se` contains a block-local variable inside a subtraction/negated sum
# (e.g. `QC^ρ - a*HC^ρ` or `1 - a*PH^(1-μ)`), which would throw DomainError if placed
# under `^p` (non-integer/symbolic `p`), `sqrt`, or `log`.
function _expr_has_blk_var_sub(se::SymExpr, blk_var_loc::Dict{Symbol,Int})::Bool
    _contains_any_in_dict(se, blk_var_loc) || return false
    rterms = Tuple{Float64,SymExpr}[]
    _collect_add_terms!(rterms, se, 1.0)
    if length(rterms) >= 2
        has_pos_t = false
        has_neg_t = false
        for (sgn, t) in rterms
            eff = sgn
            if _ss_is_const(t) && _ss_cval(t) < 0.0
                eff = -eff
            elseif t.kind === :call && t.val === :* && length(t.args) == 2 &&
                   _ss_is_const(t.args[1]) && _ss_cval(t.args[1]) < 0.0
                eff = -eff
            end
            eff > 0.0 ? (has_pos_t = true) : (has_neg_t = true)
        end
        (has_pos_t && has_neg_t) && return true
    end
    if se.kind === :call
        for a in se.args
            _expr_has_blk_var_sub(a, blk_var_loc) && return true
        end
    end
    return false
end

# True iff `rhs` creates a fragile domain inversion: a block-local subtraction under
# `arg^p` (non-integer/symbolic `p`), `sqrt(arg)`, or `log(arg)` (allowing an
# author-written forward `exp(v) = rhs` equation's outermost `log`).
function _is_fragile_slave_inversion(
    rhs::SymExpr,
    blk_var_loc::Dict{Symbol,Int},
    is_orig_exp_lhs::Bool,
    is_outer::Bool=true,
)::Bool
    rhs.kind === :call || return false
    op = rhs.val::Symbol
    nargs = length(rhs.args)
    if op === :log && nargs == 1
        if !(is_outer && is_orig_exp_lhs) && _expr_has_blk_var_sub(rhs.args[1], blk_var_loc)
            return true
        end
        return _is_fragile_slave_inversion(rhs.args[1], blk_var_loc, false, false)
    elseif op === :sqrt && nargs == 1
        _expr_has_blk_var_sub(rhs.args[1], blk_var_loc) && return true
        return _is_fragile_slave_inversion(rhs.args[1], blk_var_loc, false, false)
    elseif op === :^ && nargs == 2 && !_ss_is_int_const(rhs.args[2])
        _expr_has_blk_var_sub(rhs.args[1], blk_var_loc) && return true
        return _is_fragile_slave_inversion(rhs.args[1], blk_var_loc, false, false)
    end
    for a in rhs.args
        _is_fragile_slave_inversion(a, blk_var_loc, false, false) && return true
    end
    return false
end

# True iff `arg` is guaranteed non-sign-ambiguous (contains no `:free` block-local
# variable outside `exp(...)`) when raised to a non-integer/symbolic power `p` or `sqrt`.
function _is_safe_pow_base_in_blk(
    arg::SymExpr,
    domains::Vector{VarDomain},
    blk_var_loc::Dict{Symbol,Int},
    v_blk::Vector{Int},
)::Bool
    k = arg.kind
    if k === :var
        loc = get(blk_var_loc, (arg.val::Tuple{Symbol,Int})[1], 0)
        loc == 0 && return true # upstream already-solved variable
        return domains[v_blk[loc]].kind !== :free
    elseif k === :call
        op = arg.val::Symbol
        op === :exp && return true
        for a in arg.args
            _is_safe_pow_base_in_blk(a, domains, blk_var_loc, v_blk) || return false
        end
        return true
    end
    return true
end

# True iff isolating `vname` introduced a fractional/symbolic power or `sqrt` over a
# base containing a `:free` block-local variable (guarding against even-power sign loss
# such as `u = (y_e / ...)^(1/alpha)` when `y_e` is `:free` and `1/alpha = 4`).
function _has_unsafe_free_pow_inversion(
    rhs::SymExpr,
    domains::Vector{VarDomain},
    blk_var_loc::Dict{Symbol,Int},
    v_blk::Vector{Int},
)::Bool
    rhs.kind === :call || return false
    op = rhs.val::Symbol
    nargs = length(rhs.args)
    if op === :sqrt && nargs == 1
        if _contains_any_in_dict(rhs.args[1], blk_var_loc) &&
           !_is_safe_pow_base_in_blk(rhs.args[1], domains, blk_var_loc, v_blk)
            return true
        end
    elseif op === :^ && nargs == 2 && !_ss_is_int_const(rhs.args[2])
        if _contains_any_in_dict(rhs.args[1], blk_var_loc) &&
           !_is_safe_pow_base_in_blk(rhs.args[1], domains, blk_var_loc, v_blk)
            return true
        end
    end
    for a in rhs.args
        _has_unsafe_free_pow_inversion(a, domains, blk_var_loc, v_blk) && return true
    end
    return false
end

function _eval_neutral_probe(
    se::SymExpr,
    domains::Vector{VarDomain},
    blk_var_loc::Dict{Symbol,Int},
    endog_idx::Dict{Symbol,Int},
    param_idx::Dict{Symbol,Int},
    param_values::Vector{Float64},
    peeled_baseline::Dict{Symbol,Float64},
)::Float64
    k = se.kind
    if k === :const
        return se.val::Float64
    elseif k === :param
        idx = get(param_idx, se.val::Symbol, 0)
        return idx == 0 ? NaN : param_values[idx]
    elseif k === :var
        vname = (se.val::Tuple{Symbol,Int})[1]
        pv = get(peeled_baseline, vname, NaN)
        isfinite(pv) && return pv
        idx = get(endog_idx, vname, 0)
        idx == 0 && return NaN
        d = domains[idx]
        loc = get(blk_var_loc, vname, 0)
        if loc != 0
            # Distinct positive probe values per block-local var avoid false cancellation in `x - y`
            # AND never map block-local `:free` levels (e.g. `k, lab, y, EA_Y`) to 0.0
            if d.is_log
                return 0.13 + 0.07 * sin(1.3 * loc)
            elseif d.kind === :unit
                return 0.5 + 0.07 * sin(1.3 * loc)
            else
                return 1.0 + 0.07 * sin(1.3 * loc)
            end
        end
        # Upstream already-solved variables: `:free` may be steady-state zero (e.g. friction `EA_GAMMAB`)
        if d.is_log
            return 0.0
        elseif d.kind === :unit
            return 0.5
        elseif d.kind === :positive
            return 1.0
        else
            return 0.0
        end
    elseif k === :call
        op = se.val::Symbol
        nargs = length(se.args)
        if nargs == 1
            v = _eval_neutral_probe(se.args[1], domains, blk_var_loc, endog_idx, param_idx, param_values, peeled_baseline)
            isfinite(v) || return NaN
            op === :-    && return -v
            op === :exp  && return exp(v)
            op === :log  && return v > 0.0 ? log(v) : NaN
            op === :sqrt && return v >= 0.0 ? sqrt(v) : NaN
            op === :abs  && return abs(v)
            op === :sin  && return sin(v)
            op === :cos  && return cos(v)
            op === :tanh && return tanh(v)
            op === :sinh && return sinh(v)
            op === :cosh && return cosh(v)
            return NaN
        elseif nargs == 2
            a = _eval_neutral_probe(se.args[1], domains, blk_var_loc, endog_idx, param_idx, param_values, peeled_baseline)
            b = _eval_neutral_probe(se.args[2], domains, blk_var_loc, endog_idx, param_idx, param_values, peeled_baseline)
            (isfinite(a) && isfinite(b)) || return NaN
            op === :+ && return a + b
            op === :- && return a - b
            op === :* && return a * b
            op === :/ && return b != 0.0 ? a / b : NaN
            op === :^ && return (a > 0.0 || (a == 0.0 && b >= 0.0) || (isinteger(b) && (a != 0.0 || b >= 0.0))) ? a ^ b : NaN
            op === :max && return max(a, b)
            op === :min && return min(a, b)
            op === :expm1_div && return _expm1_div(a, b)
            return NaN
        end
    end
    return NaN
end

function _collect_mul_leaf_factors!(out::Vector{SymExpr}, se::SymExpr)
    if se.kind === :call && se.val === :* && length(se.args) == 2
        _collect_mul_leaf_factors!(out, se.args[1])
        _collect_mul_leaf_factors!(out, se.args[2])
    elseif se.kind === :call && se.val === :- && length(se.args) == 1
        _collect_mul_leaf_factors!(out, se.args[1])
    else
        push!(out, se)
    end
    return out
end

function _collect_orig_denom_factors!(out::Set{SymExpr}, se::SymExpr)
    se.kind === :call || return out
    op = se.val::Symbol
    nargs = length(se.args)
    if op === :/ && nargs == 2
        fs = SymExpr[]
        _collect_mul_leaf_factors!(fs, se.args[2])
        for f in fs
            push!(out, f)
            if f.kind === :call && f.val === :^ && length(f.args) == 2
                push!(out, f.args[1])
            end
        end
    elseif op === :^ && nargs == 2 && _ss_is_const(se.args[2]) && _ss_cval(se.args[2]) < 0.0
        push!(out, se.args[1])
    end
    for a in se.args
        _collect_orig_denom_factors!(out, a)
    end
    return out
end

# Reject any candidate isolation that divides by (or raises to a negative power) a
# zero-valued baseline parameter/peeled expression, or a newly introduced non-block-local
# denominator factor that vanishes at the upstream neutral point.
function _has_zero_denom(
    se::SymExpr,
    orig_denoms::Set{SymExpr},
    domains::Vector{VarDomain},
    blk_var_loc::Dict{Symbol,Int},
    endog_idx::Dict{Symbol,Int},
    param_idx::Dict{Symbol,Int},
    param_values::Vector{Float64},
    peeled_baseline::Dict{Symbol,Float64},
    check_neutral::Bool,
)::Bool
    se.kind === :call || return false
    op = se.val::Symbol
    nargs = length(se.args)
    if op === :/ && nargs == 2
        fs = SymExpr[]
        _collect_mul_leaf_factors!(fs, se.args[2])
        for df in fs
            bv = _eval_baseline_expr(df, param_idx, param_values, peeled_baseline)
            if isfinite(bv) && abs(bv) < 1e-12
                return true
            end
            if check_neutral && !(df in orig_denoms)
                base_chk = (df.kind === :call && df.val === :^ && length(df.args) == 2) ? df.args[1] : df
                if !(base_chk in orig_denoms)
                    nv = _eval_neutral_probe(df, domains, blk_var_loc, endog_idx, param_idx, param_values, peeled_baseline)
                    if isfinite(nv) && abs(nv) < 1e-12
                        return true
                    end
                end
            end
        end
    elseif op === :^ && nargs == 2
        ev = _eval_baseline_expr(se.args[2], param_idx, param_values, peeled_baseline)
        if isfinite(ev) && ev < 0.0
            base = se.args[1]
            bv = _eval_baseline_expr(base, param_idx, param_values, peeled_baseline)
            if isfinite(bv) && abs(bv) < 1e-12
                return true
            end
            if check_neutral && !(base in orig_denoms)
                nv = _eval_neutral_probe(base, domains, blk_var_loc, endog_idx, param_idx, param_values, peeled_baseline)
                if isfinite(nv) && abs(nv) < 1e-12
                    return true
                end
            end
        end
    end
    for a in se.args
        _has_zero_denom(a, orig_denoms, domains, blk_var_loc, endog_idx, param_idx, param_values,
                        peeled_baseline, check_neutral) && return true
    end
    return false
end

# Count negative block-local terms in a top-level subtractive expression `pos_terms - blk_var_terms`
# (unwrapping outer single-factor quotients/scalings such as `/ (1 - ω)`). Returns `0` when there
# is no positive/negative balance (e.g. pure forward sums or Calvo quotients `num / (1 - disc * ...)`).
function _count_top_level_neg_blk_terms(
    sol::SymExpr,
    blk_var_loc::Dict{Symbol,Int},
    param_idx::Dict{Symbol,Int},
    param_values::Vector{Float64},
    peeled_baseline::Dict{Symbol,Float64},
)::Int
    num = sol
    # Unwrap outer quotient `num / den` and scalar scaling `c * num`
    while num.kind === :call && length(num.args) == 2
        op = num.val::Symbol
        if op === :/
            num = num.args[1]
        elseif op === :*
            a, b = num.args[1], num.args[2]
            if a.kind === :call && (a.val === :+ || a.val === :-) &&
               !(b.kind === :call && (b.val === :+ || b.val === :-))
                num = a
            elseif b.kind === :call && (b.val === :+ || b.val === :-) &&
                   !(a.kind === :call && (a.val === :+ || a.val === :-))
                num = b
            else
                break
            end
        else
            break
        end
    end

    rterms = Tuple{Float64,SymExpr}[]
    _collect_add_terms!(rterms, num, 1.0)
    length(rterms) >= 2 || return 0

    has_pos_t = false
    n_neg_blk = 0
    for (sgn, t) in rterms
        eff, ut = _strip_term_sign(sgn, t, param_idx, param_values, peeled_baseline)
        if eff > 0.0
            has_pos_t = true
        elseif _contains_any_in_dict(ut, blk_var_loc)
            n_neg_blk += 1
        end
    end
    return has_pos_t ? n_neg_blk : 0
end

# True iff `se` has a multiplicative factor evaluating to 0.0 at baseline
function _has_baseline_zero_mul_factor(
    se::SymExpr,
    param_idx::Dict{Symbol,Int},
    param_values::Vector{Float64},
    peeled_baseline::Dict{Symbol,Float64},
)::Bool
    bv = _eval_baseline_expr(se, param_idx, param_values, peeled_baseline)
    if isfinite(bv) && abs(bv) < 1e-12
        return true
    end
    se.kind === :call || return false
    op = se.val::Symbol
    nargs = length(se.args)
    if op === :* && nargs == 2
        return _has_baseline_zero_mul_factor(se.args[1], param_idx, param_values, peeled_baseline) ||
               _has_baseline_zero_mul_factor(se.args[2], param_idx, param_values, peeled_baseline)
    elseif op === :/ && nargs == 2
        return _has_baseline_zero_mul_factor(se.args[1], param_idx, param_values, peeled_baseline)
    elseif op === :- && nargs == 1
        return _has_baseline_zero_mul_factor(se.args[1], param_idx, param_values, peeled_baseline)
    end
    return false
end

function _contains_possibly_zero_free_var(
    se::SymExpr,
    domains::Vector{VarDomain},
    endog_idx::Dict{Symbol,Int},
    nonzero_vars::Set{Symbol},
    peeled_baseline::Dict{Symbol,Float64},
)::Bool
    k = se.kind
    if k === :var
        vname = (se.val::Tuple{Symbol,Int})[1]
        vname in nonzero_vars && return false
        pv = get(peeled_baseline, vname, NaN)
        if isfinite(pv)
            return abs(pv) < 1e-12
        end
        idx = get(endog_idx, vname, 0)
        idx == 0 && return false
        d = domains[idx]
        return d.kind === :free && !d.is_log
    elseif k === :call
        op = se.val::Symbol
        op === :exp && return false
        for a in se.args
            _contains_possibly_zero_free_var(a, domains, endog_idx, nonzero_vars, peeled_baseline) && return true
        end
    end
    return false
end

# Reject `0.0 * (...) / free_var` (`0/0 = NaN`) isolations such as `EA_RER = 0.0 / EA_BF`
function _is_zero_over_free_indeterminate(
    se::SymExpr,
    domains::Vector{VarDomain},
    endog_idx::Dict{Symbol,Int},
    param_idx::Dict{Symbol,Int},
    param_values::Vector{Float64},
    peeled_baseline::Dict{Symbol,Float64},
    nonzero_vars::Set{Symbol},
)::Bool
    se.kind === :call || return false
    op = se.val::Symbol
    nargs = length(se.args)
    if op === :/ && nargs == 2
        if _has_baseline_zero_mul_factor(se.args[1], param_idx, param_values, peeled_baseline) &&
           _contains_possibly_zero_free_var(se.args[2], domains, endog_idx, nonzero_vars, peeled_baseline)
            return true
        end
    end
    for a in se.args
        _is_zero_over_free_indeterminate(a, domains, endog_idx, param_idx, param_values,
                                         peeled_baseline, nonzero_vars) && return true
    end
    return false
end

function _build_torn_nonlinear_step(
    eq_exprs_blk::Vector{SymExpr},
    orig_lhs_blk::Vector{Symbol},
    orig_lhs_exp_blk::Vector{Symbol},
    v_blk::Vector{Int},
    e_blk::Vector{Int},
    domains::Vector{VarDomain},
    peeled_baseline::Dict{Symbol,Float64},
    nonzero_vars::Set{Symbol},
    ce::CompiledEconomy,
)::SSBlockStep
    k = length(v_blk)
    ny = length(ce.endog)
    np = length(ce.param_index)
    empty_exog = Dict{Symbol,Int}()

    blk_var_loc = Dict{Symbol,Int}(ce.endog[v_blk[j]] => j for j in 1:k)

    # Local sparse incidence: eq_vars[i] = local var indices in eq i; var_eqs[j] = local eqs using var j
    eq_vars = Vector{Vector{Int}}(undef, k)
    var_eqs = [Int[] for _ in 1:k]
    S_full = falses(k, k)
    tmp_set = Set{Int}()
    for i in 1:k
        empty!(tmp_set)
        _collect_local_vars!(tmp_set, eq_exprs_blk[i], blk_var_loc)
        vs = sort!(collect(tmp_set))
        eq_vars[i] = vs
        for j in vs
            S_full[i, j] = true
            push!(var_eqs[j], i)
        end
    end

    # Precompute symbolic isolability table ONLY on nonzeros of S_full,
    # rejecting fragile CES backwards inversions, sign-ambiguous `:free` fractional powers,
    # and divisions by zero-valued or neutral-zero newly introduced denominators
    iso_rhs = Dict{Tuple{Int,Int},SymExpr}()
    iso_cost = Dict{Tuple{Int,Int},Int}()
    orig_denoms = Set{SymExpr}()
    for i in 1:k
        eq_i = eq_exprs_blk[i]
        lhs_i = orig_lhs_blk[i]
        lhs_exp_i = orig_lhs_exp_blk[i]
        empty!(orig_denoms)
        _collect_orig_denom_factors!(orig_denoms, eq_i)
        for j in eq_vars[i]
            vidx = v_blk[j]
            vname = ce.endog[vidx]
            dom = domains[vidx]
            pos_v = dom.kind === :positive || dom.kind === :unit
            sol = _try_isolate_var(eq_i, vname; positive_v=pos_v,
                                   param_idx=ce.param_index, param_values=ce.param_values,
                                   peeled_baseline=peeled_baseline)
            sol === nothing && continue
            is_exp_lhs = (lhs_exp_i === vname)
            _is_fragile_slave_inversion(sol, blk_var_loc, is_exp_lhs) && continue
            if !is_exp_lhs && _has_unsafe_free_pow_inversion(sol, domains, blk_var_loc, v_blk)
                continue
            end
            if _has_zero_denom(sol, orig_denoms, domains, blk_var_loc, ce.endog_index,
                               ce.param_index, ce.param_values, peeled_baseline, true)
                continue
            end
            if _is_zero_over_free_indeterminate(sol, domains, ce.endog_index,
                                                ce.param_index, ce.param_values,
                                                peeled_baseline, nonzero_vars)
                continue
            end
            n_neg_blk = (pos_v && lhs_i !== vname) ?
                _count_top_level_neg_blk_terms(sol, blk_var_loc, ce.param_index, ce.param_values, peeled_baseline) : 0
            # On large coupled nonlinear blocks (k > 50), forbid backwards multi-term resource/budget
            # subtractions into `:positive`/`:unit` slaves; on smaller blocks, penalize via cost only
            if k > 50 && n_neg_blk >= 2
                continue
            end
            iso_rhs[(i, j)] = sol
            iso_cost[(i, j)] = _isolation_cost(lhs_i, eq_i, vname, sol, dom) + (n_neg_blk > 0 ? 3 : 0)
        end
    end

    # Helper to fall back to untorn full k × k block
    function _make_untorn_step()::SSBlockStep
        res_tape = compile_tape(
            eq_exprs_blk,
            ce.endog_index,
            empty_exog,
            ce.param_index;
            n_endog=ny,
            n_exog=0,
            n_params=np,
            enable_cse=true,
        )
        colors, n_colors = k > 1 ? _greedy_column_coloring(S_full) : (Int[], 0)
        return SSBlockStep(
            :torn_nonlinear,
            v_blk,
            e_blk,
            copy(v_blk),
            Int[],
            nothing,
            res_tape,
            S_full,
            nothing,
            Int[],
            Int[],
            colors,
            n_colors,
            false,
        )
    end

    isempty(iso_rhs) && return _make_untorn_step()

    # Greedy causal tearing state
    assigned_var = fill(false, k)
    used_eq = fill(false, k)
    is_res_eq = fill(false, k)
    rem_deg = Int[length(eq_vars[i]) for i in 1:k]

    tear_locs = Int[]
    slave_locs = Int[]
    slave_exprs = SymExpr[]

    # Scratch arrays for zero-alloc candidate lookahead simulation
    sim_assigned = Vector{Bool}(undef, k)
    sim_used = Vector{Bool}(undef, k)
    sim_deg = Vector{Int}(undef, k)
    sim_queue = Int[]
    sizehint!(sim_queue, k)

    # Propagate all equations with rem_deg == 1 (two-tier: safe cost <= 3 first, then <= 6)
    function _propagate_slaves!()
        while true
            # First mark any rem_deg == 0 unused equations as tear residuals
            for i in 1:k
                if !used_eq[i] && rem_deg[i] == 0
                    used_eq[i] = true
                    is_res_eq[i] = true
                end
            end

            # Find best assignable (eq i, var j) among unused eqs with rem_deg == 1
            best_i = 0
            best_j = 0
            best_c = typemax(Int)
            for i in 1:k
                (!used_eq[i] && rem_deg[i] == 1) || continue
                # Find the single unassigned var in eq i
                j_rem = 0
                for j in eq_vars[i]
                    if !assigned_var[j]
                        j_rem = j
                        break
                    end
                end
                j_rem == 0 && continue
                c = get(iso_cost, (i, j_rem), typemax(Int))
                if c < best_c || (c == best_c && (j_rem < best_j || (j_rem == best_j && i < best_i)))
                    best_c = c
                    best_i = i
                    best_j = j_rem
                end
            end

            best_i == 0 && break

            # Commit slave assignment: var best_j solved by eq best_i
            assigned_var[best_j] = true
            used_eq[best_i] = true
            push!(slave_locs, best_j)
            push!(slave_exprs, iso_rhs[(best_i, best_j)])
            for ei in var_eqs[best_j]
                rem_deg[ei] -= 1
            end
        end
        return nothing
    end

    # Lightweight cascade simulation for candidate tear variable `v_cand`
    function _simulate_tear(v_cand::Int)::Tuple{Int,Int,Int}
        copyto!(sim_assigned, assigned_var)
        copyto!(sim_used, used_eq)
        copyto!(sim_deg, rem_deg)
        empty!(sim_queue)

        sim_assigned[v_cand] = true
        for ei in var_eqs[v_cand]
            sim_deg[ei] -= 1
            if !sim_used[ei] && sim_deg[ei] == 1
                push!(sim_queue, ei)
            end
        end

        n_unlocked = 0
        bad_cost = 0
        n_res = 0
        head = 1
        while head <= length(sim_queue)
            ei = sim_queue[head]
            head += 1
            sim_used[ei] && continue
            if sim_deg[ei] == 0
                sim_used[ei] = true
                n_res += 1
                continue
            end
            sim_deg[ei] == 1 || continue
            j_rem = 0
            for j in eq_vars[ei]
                if !sim_assigned[j]
                    j_rem = j
                    break
                end
            end
            j_rem == 0 && continue
            c = get(iso_cost, (ei, j_rem), typemax(Int))
            c == typemax(Int) && continue

            sim_assigned[j_rem] = true
            sim_used[ei] = true
            n_unlocked += 1
            if c > 3
                bad_cost += (c - 3)
            end
            for ej in var_eqs[j_rem]
                sim_deg[ej] -= 1
                if !sim_used[ej] && sim_deg[ej] <= 1
                    push!(sim_queue, ej)
                end
            end
        end
        return (n_unlocked, bad_cost, n_res)
    end

    # Main tearing loop
    while true
        _propagate_slaves!()
        all(assigned_var) && break

        # Check if any unused equation has rem_deg == 1 whose remaining var is non-isolable
        forced_var = 0
        for i in 1:k
            if !used_eq[i] && rem_deg[i] == 1
                for j in eq_vars[i]
                    if !assigned_var[j]
                        forced_var = j
                        break
                    end
                end
                forced_var != 0 && break
            end
        end

        chosen = forced_var
        if chosen == 0
            # Collect candidate unassigned variables appearing in minimum-degree unused equations
            min_deg = typemax(Int)
            for i in 1:k
                if !used_eq[i] && rem_deg[i] >= 2 && rem_deg[i] < min_deg
                    min_deg = rem_deg[i]
                end
            end

            cand_deg = zeros(Int, k)
            cand_tot = zeros(Int, k)
            for i in 1:k
                (!used_eq[i] && rem_deg[i] >= 2) || continue
                is_min = (rem_deg[i] == min_deg)
                for j in eq_vars[i]
                    if !assigned_var[j]
                        cand_tot[j] += 1
                        is_min && (cand_deg[j] += 1)
                    end
                end
            end

            cands = Int[j for j in 1:k if !assigned_var[j] && cand_deg[j] > 0]
            if isempty(cands)
                cands = Int[j for j in 1:k if !assigned_var[j]]
            end
            sort!(cands; by=j -> (-cand_deg[j], -cand_tot[j], j))
            n_eval = min(length(cands), 32)

            best_score = (-1, typemin(Int), -1, -1, typemin(Int))
            for idx in 1:n_eval
                vc = cands[idx]
                n_unl, bad_c, _ = _simulate_tear(vc)
                dom_pref = domains[v_blk[vc]].kind === :free ? 0 : 1
                # Maximize unlocked slaves, strongly penalize fragile inversions, break ties cleanly
                score = (n_unl, -bad_c, cand_deg[vc], dom_pref, -vc)
                if score > best_score
                    best_score = score
                    chosen = vc
                end
            end
        end

        chosen == 0 && return _make_untorn_step()

        assigned_var[chosen] = true
        push!(tear_locs, chosen)
        for ei in var_eqs[chosen]
            rem_deg[ei] -= 1
        end
    end

    # Collect residual equations (any equation not used for a slave)
    res_locs = Int[i for i in 1:k if !used_eq[i] || is_res_eq[i]]
    m = length(tear_locs)

    # Validate squareness and non-trivial reduction
    if m == 0 || m >= k || length(res_locs) != m
        return _make_untorn_step()
    end

    # Compute exact transitive reduced tear incidence S_tear (m × m) through slave_locs
    dep_mask = [falses(m) for _ in 1:k]
    @inbounds for t in 1:m
        dep_mask[tear_locs[t]][t] = true
    end
    slave_tmp = Set{Int}()
    for s_idx in eachindex(slave_locs)
        sl = slave_locs[s_idx]
        empty!(slave_tmp)
        _collect_local_vars!(slave_tmp, slave_exprs[s_idx], blk_var_loc)
        dm = dep_mask[sl]
        for u in slave_tmp
            dm .|= dep_mask[u]
        end
    end

    S_tear = falses(m, m)
    for r in 1:m
        ei = res_locs[r]
        for u in eq_vars[ei]
            dm = dep_mask[u]
            @inbounds for t in 1:m
                dm[t] && (S_tear[r, t] = true)
            end
        end
    end

    # Verify structural nonsingularity (perfect matching on S_tear)
    tear_neighbors = Vector{Vector{Int}}(undef, m)
    for r in 1:m
        tear_neighbors[r] = Int[t for t in 1:m if S_tear[r, t]]
        isempty(tear_neighbors[r]) && return _make_untorn_step()
    end
    if !_has_perfect_matching(tear_neighbors, m)
        return _make_untorn_step()
    end

    # Compile compact topological SSA slave_tape + m-output tear res_tape
    tear_vars = Int[v_blk[t] for t in tear_locs]
    slave_vars = Int[v_blk[s] for s in slave_locs]
    slave_vnames = Symbol[ce.endog[vi] for vi in slave_vars]
    slave_tape = _compile_ssa_tape(
        slave_exprs,
        slave_vnames,
        ce.endog_index,
        ce.param_index;
        n_endog=ny,
        n_params=np,
    )
    tear_eq_exprs = SymExpr[eq_exprs_blk[r] for r in res_locs]
    res_tape = compile_tape(
        tear_eq_exprs,
        ce.endog_index,
        empty_exog,
        ce.param_index;
        n_endog=ny,
        n_exog=0,
        n_params=np,
        enable_cse=true,
    )
    colors, n_colors = m > 1 ? _greedy_column_coloring(S_tear) : (Int[], 0)

    return SSBlockStep(
        :torn_nonlinear,
        v_blk,
        e_blk,
        tear_vars,
        slave_vars,
        slave_tape,
        res_tape,
        S_tear,
        nothing,
        Int[],
        Int[],
        colors,
        n_colors,
        false,
    )
end

function _collect_local_vars!(
    out::Set{Int},
    se::SymExpr,
    blk_var_loc::Dict{Symbol,Int},
)
    k = se.kind
    if k === :var
        loc = get(blk_var_loc, (se.val::Tuple{Symbol,Int})[1], 0)
        loc != 0 && push!(out, loc)
    elseif k === :call || k === :expect
        for a in se.args
            _collect_local_vars!(out, a, blk_var_loc)
        end
    end
    return out
end

function _has_perfect_matching(neighbors::Vector{Vector{Int}}, n::Int)::Bool
    match_v = zeros(Int, n)
    visited = zeros(Int, n)
    stamp = 0
    function _dfs(r::Int, st::Int)::Bool
        @inbounds for c in neighbors[r]
            if visited[c] != st
                visited[c] = st
                if match_v[c] == 0 || _dfs(match_v[c], st)
                    match_v[c] = r
                    return true
                end
            end
        end
        return false
    end
    for r in 1:n
        stamp += 1
        _dfs(r, stamp) || return false
    end
    return true
end

# =============================================================================
# Topological SSA Tape Compiler (CSE-Safe Register Forwarding)
# =============================================================================

function _compile_ssa_tape(
    exprs::AbstractVector{SymExpr},
    target_var_names::AbstractVector{Symbol},
    endog_idx::Dict{Symbol,Int},
    param_idx::Dict{Symbol,Int};
    n_endog::Int=length(endog_idx),
    n_params::Int=length(param_idx),
)::TapeKernel
    ops = TapeOp[]
    consts = Float64[]
    const_map = Dict{Float64,Int32}()
    cse_map = Dict{SymExpr,Int32}()
    reg_counter = Ref(Int32(0))
    empty_exog = Dict{Symbol,Int}()

    @inbounds for i in eachindex(exprs)
        vnode = sym_var(target_var_names[i], 0)
        delete!(cse_map, vnode)
        r = _compile_sym_node!(ops, consts, const_map, cse_map, reg_counter,
                               exprs[i], endog_idx, empty_exog, param_idx)
        push!(ops, TapeOp(OP_STORE_OUT, r, Int32(i)))
        cse_map[vnode] = r
    end
    return TapeKernel(ops, consts, Int(reg_counter[]), length(exprs), n_endog, 0, n_params)
end

# =============================================================================
# Top-Level Symbolic Plan Builder (`build_ss_plan`)
# =============================================================================

function _has_any_nonlinear_op(se::SymExpr)::Bool
    se.kind === :call || return false
    op = se.val::Symbol
    nargs = length(se.args)
    if op === :+ || op === :-
        for a in se.args
            _has_any_nonlinear_op(a) && return true
        end
        return false
    elseif op === :* && nargs == 2
        a, b = se.args[1], se.args[2]
        (_ss_has_any_var(a) && _ss_has_any_var(b)) && return true
        return _has_any_nonlinear_op(a) || _has_any_nonlinear_op(b)
    elseif op === :/ && nargs == 2
        a, b = se.args[1], se.args[2]
        _ss_has_any_var(b) && return true
        return _has_any_nonlinear_op(a) || _has_any_nonlinear_op(b)
    else
        return _ss_has_any_var(se)
    end
end

# Allow Stage 2b (Pass B) substitution only for compact expressions that depend on <= 1
# unsolved variable (e.g. `R = PIC / BETA`, `PIC4 = PIC^4`, `Wtilde = K * W`) OR are pure
# multiplicative/divisive/power quotients (e.g. `RK = GAMMAUDER * Q`, `FH = MC*H/(1 - d)`),
# never multi-variable sums/subtractions (such as `c = y - inve - ...` or `H = G + HC + HI`).
function _is_compact_passb_rhs(
    rhs::SymExpr,
    unsolved_map::Dict{Symbol,Int},
)::Bool
    uvs = Set{Int}()
    _collect_local_vars!(uvs, rhs, unsolved_map)
    length(uvs) <= 1 && return true
    cur = rhs
    while cur.kind === :call
        op = cur.val::Symbol
        nargs = length(cur.args)
        if op === :- && nargs == 1
            cur = cur.args[1]
        elseif op === :/ && nargs == 2
            cur = cur.args[1]
        else
            break
        end
    end
    if cur.kind === :call && (cur.val === :+ || cur.val === :-) && length(cur.args) == 2
        return false
    end
    if cur.kind === :call && (cur.val === :^ || cur.val === :sqrt || cur.val === :log) && !isempty(cur.args)
        inner = cur.args[1]
        if inner.kind === :call && (inner.val === :+ || inner.val === :-) && length(inner.args) == 2
            u_in = Set{Int}()
            _collect_local_vars!(u_in, inner, unsolved_map)
            length(u_in) >= 2 && return false
        end
    end
    return true
end

function _extract_lhs_exp_var(lhs::SymExpr)::Symbol
    if lhs.kind === :call
        op = lhs.val::Symbol
        nargs = length(lhs.args)
        if op === :exp && nargs == 1 && lhs.args[1].kind === :var &&
           (lhs.args[1].val::Tuple{Symbol,Int})[2] == 0
            return (lhs.args[1].val::Tuple{Symbol,Int})[1]
        elseif (op === :* || op === :/) && nargs == 2
            s1 = _extract_lhs_exp_var(lhs.args[1])
            s1 !== Symbol("") && return s1
            if op === :*
                return _extract_lhs_exp_var(lhs.args[2])
            end
        end
    end
    return Symbol("")
end

function build_ss_plan(ce::CompiledEconomy)::CompiledSSPlan
    ny = length(ce.endog)
    ne = length(ce.exog)
    orig_indices = Int[i for i in 1:ny if !ce.is_auxiliary[i]]
    all_level_no_aux = (length(orig_indices) == ny) && all(==(:level), ce.scale)
    ε0 = zeros(Float64, ne)

    if ny == 0
        return CompiledSSPlan(0, VarDomain[], SSBlockStep[], orig_indices, all_level_no_aux,
                              ε0, ce.kernel.n_regs, true, true, true)
    end
    if isempty(ce.lowered_ir.blocks) || length(ce.lowered_ir.blocks[1].equations) != ny
        vars_empty = VarDomain[VarDomain(:free, -Inf, Inf, false, NaN) for _ in 1:ny]
        return CompiledSSPlan(ny, vars_empty, SSBlockStep[], orig_indices, all_level_no_aux,
                              ε0, ce.kernel.n_regs, false, false, false)
    end

    blk = ce.lowered_ir.blocks[1]
    eqs_ir = blk.equations
    vars_ir = blk.variables
    np = length(ce.param_index)
    empty_exog = Dict{Symbol,Int}()

    # -------------------------------------------------------------------------
    # Stage 1a: Steady-state collapse & raw divisor nonzero collection
    # -------------------------------------------------------------------------
    eq_exprs = Vector{SymExpr}(undef, ny)
    orig_lhs_var = Vector{Symbol}(undef, ny)
    orig_lhs_exp_var = Vector{Symbol}(undef, ny)
    div_nonzero = Set{Symbol}()

    for i in 1:ny
        eq_i = eqs_ir[i]
        orig_lhs_var[i] = if eq_i.lhs.kind === :var && (eq_i.lhs.val::Tuple{Symbol,Int})[2] == 0
            (eq_i.lhs.val::Tuple{Symbol,Int})[1]
        else
            Symbol("")
        end
        orig_lhs_exp_var[i] = _extract_lhs_exp_var(eq_i.lhs)
        col = _ss_collapse(residual_expr(eq_i))
        _collect_direct_divisors!(div_nonzero, col, false)
        eq_exprs[i] = col
    end

    # -------------------------------------------------------------------------
    # Stage 1b: O(n) Auxiliary Alias & Zero Pre-Pass (__lag_*, __lead_*, __news_*)
    # -------------------------------------------------------------------------
    eq_active = fill(true, ny)
    var_solved = fill(false, ny)
    pre_zero_steps = Tuple{Int,Int,SymExpr}[]
    deferred_aliases = Tuple{Int,Int,SymExpr}[] # (var_idx, eq_idx, sym_var(target, 0))

    aux_parent = zeros(Int, ny)       # aux_parent[v] = target var index (>0) or -1 for zero
    aux_eq_of = zeros(Int, ny)
    for i in 1:ny
        ex = eq_exprs[i]
        # Match trivial aux - 0 = 0 or 0 - aux = 0 or aux - base = 0
        if ex.kind === :call && ex.val === :- && length(ex.args) == 2
            a, b = ex.args[1], ex.args[2]
            if _ss_is_var(a) && _ss_is_zero(b)
                va = ce.endog_index[_ss_vname(a)]
                if ce.is_auxiliary[va] && aux_parent[va] == 0
                    aux_parent[va] = -1
                    aux_eq_of[va] = i
                end
            elseif _ss_is_zero(a) && _ss_is_var(b)
                vb = ce.endog_index[_ss_vname(b)]
                if ce.is_auxiliary[vb] && aux_parent[vb] == 0
                    aux_parent[vb] = -1
                    aux_eq_of[vb] = i
                end
            elseif _ss_is_var(a) && _ss_is_var(b)
                va = ce.endog_index[_ss_vname(a)]
                vb = ce.endog_index[_ss_vname(b)]
                if va != vb
                    if ce.is_auxiliary[va] && !ce.is_auxiliary[vb] && aux_parent[va] == 0
                        aux_parent[va] = vb
                        aux_eq_of[va] = i
                    elseif ce.is_auxiliary[vb] && !ce.is_auxiliary[va] && aux_parent[vb] == 0
                        aux_parent[vb] = va
                        aux_eq_of[vb] = i
                    elseif ce.is_auxiliary[va] && ce.is_auxiliary[vb]
                        hi, lo = va > vb ? (va, vb) : (vb, va)
                        if aux_parent[hi] == 0
                            aux_parent[hi] = lo
                            aux_eq_of[hi] = i
                        end
                    end
                end
            end
        end
    end

    # Path-compress auxiliary chains with cycle guard
    aux_subs = Dict{Symbol,SymExpr}()
    aux_resolved = zeros(Int, ny) # 0=unresolved, -1=zero, >0=root var
    aux_chain_order = Int[]
    function _resolve_aux(v::Int, depth::Int)::Int
        depth > ny && return 0
        aux_resolved[v] != 0 && return aux_resolved[v]
        p = aux_parent[v]
        p == 0 && return v
        if p == -1
            aux_resolved[v] = -1
            push!(aux_chain_order, v)
            return -1
        end
        r = _resolve_aux(p, depth + 1)
        if r == 0 || r == v
            return 0 # cycle guard
        end
        aux_resolved[v] = r
        push!(aux_chain_order, v)
        return r
    end

    for v in 1:ny
        if aux_parent[v] != 0
            r = _resolve_aux(v, 0)
            if r == -1
                ei = aux_eq_of[v]
                eq_active[ei] = false
                var_solved[v] = true
                aux_subs[ce.endog[v]] = _SS_ZERO
            elseif r > 0 && r != v
                ei = aux_eq_of[v]
                eq_active[ei] = false
                var_solved[v] = true
                aux_subs[ce.endog[v]] = sym_var(ce.endog[r], 0)
            end
        end
    end
    for v in aux_chain_order
        r = aux_resolved[v]
        ei = aux_eq_of[v]
        if r == -1
            push!(pre_zero_steps, (v, ei, _SS_ZERO))
        elseif r > 0 && r != v
            push!(deferred_aliases, (v, ei, sym_var(ce.endog[r], 0)))
        end
    end

    # Apply auxiliary substitutions and run Stage 1 fixed-point algebraic simplification
    for i in 1:ny
        eq_active[i] || continue
        ex = isempty(aux_subs) ? eq_exprs[i] : _ss_subst_vars(eq_exprs[i], aux_subs)
        eq_exprs[i] = _ss_simplify(ex)
    end

    # Initial AST domain pass + common nonzero-factor cancellation (e.g. xi = xi * (...))
    active_exprs_init = SymExpr[eq_exprs[i] for i in 1:ny if eq_active[i]]
    domains_init = _infer_ss_domains(active_exprs_init, vars_ir, ce.endog_index,
                                     ce.param_index, ce.param_values)
    nonzero_vars = copy(div_nonzero)
    for j in 1:ny
        if domains_init[j].kind === :positive || domains_init[j].kind === :unit
            push!(nonzero_vars, ce.endog[j])
        end
    end
    for i in 1:ny
        eq_active[i] || continue
        eq_exprs[i] = _ss_cancel_common_nonzero_factor(eq_exprs[i], nonzero_vars)
    end

    # -------------------------------------------------------------------------
    # Stage 2: Iterative Closed-Form Peeling & Safe Micro-Substitution
    # -------------------------------------------------------------------------
    # Track unsolved variables per active equation and inverted index var -> active eqs
    eq_unsolved = [Set{Int}() for _ in 1:ny]
    var_to_eqs = [Set{Int}() for _ in 1:ny]

    function _refresh_eq_vars!(ei::Int)
        empty!(eq_unsolved[ei])
        _ss_collect_var_indices!(eq_unsolved[ei], eq_exprs[ei], ce.endog_index)
        filter!(j -> !var_solved[j], eq_unsolved[ei])
        for j in eq_unsolved[ei]
            push!(var_to_eqs[j], ei)
        end
        return nothing
    end

    for i in 1:ny
        eq_active[i] || continue
        _refresh_eq_vars!(i)
    end

    peeled_prefix = Tuple{Int,Int,SymExpr}[]
    append!(peeled_prefix, pre_zero_steps)

    # Worklist of equations to re-check for peeling (degree 1) or alias detection (degree 2)
    check_queue = Int[i for i in 1:ny if eq_active[i] && (length(eq_unsolved[i]) <= 2)]
    in_queue = falses(ny)
    for i in check_queue
        in_queue[i] = true
    end
    sub_buf = Dict{Symbol,SymExpr}()

    function _enqueue!(ei::Int)
        if eq_active[ei] && !in_queue[ei]
            in_queue[ei] = true
            push!(check_queue, ei)
        end
    end

    function _apply_micro_sub!(v_sub::Int, rep::SymExpr)
        empty!(sub_buf)
        sub_buf[ce.endog[v_sub]] = rep
        touched = collect(var_to_eqs[v_sub])
        sort!(touched)
        empty!(var_to_eqs[v_sub])
        for ej in touched
            eq_active[ej] || continue
            # Remove old incidence links before rewriting
            for u in eq_unsolved[ej]
                delete!(var_to_eqs[u], ej)
            end
            ex_new = _ss_simplify(_ss_subst_vars(eq_exprs[ej], sub_buf))
            ex_new = _ss_cancel_common_nonzero_factor(ex_new, nonzero_vars)
            eq_exprs[ej] = ex_new
            _refresh_eq_vars!(ej)
            if length(eq_unsolved[ej]) <= 2
                _enqueue!(ej)
            end
        end
        return nothing
    end

    # Track baseline values of peeled variables incrementally (sign & zero-denom guard only)
    peeled_bl = Dict{Symbol,Float64}()
    for (vi, _, rhs) in pre_zero_steps
        bv = _eval_baseline_expr(rhs, ce.param_index, ce.param_values, peeled_bl)
        if isfinite(bv)
            peeled_bl[ce.endog[vi]] = bv
        end
    end
    empty_denoms_stage2 = Set{SymExpr}()
    empty_loc_stage2 = Dict{Symbol,Int}()

    function _run_peel_queue!()
        q_head = 1
        while q_head <= length(check_queue)
            ei = check_queue[q_head]
            q_head += 1
            in_queue[ei] = false
            eq_active[ei] || continue

            # Re-filter solved vars in case some were solved without micro-substitution
            filter!(j -> !var_solved[j], eq_unsolved[ei])
            deg = length(eq_unsolved[ei])

            if deg == 1
                v_idx = first(eq_unsolved[ei])
                vname = ce.endog[v_idx]
                pos_v = domains_init[v_idx].kind === :positive || domains_init[v_idx].kind === :unit
                rhs = _try_isolate_var(eq_exprs[ei], vname; positive_v=pos_v,
                                       param_idx=ce.param_index, param_values=ce.param_values,
                                       peeled_baseline=peeled_bl)
                rhs === nothing && continue
                if _has_zero_denom(rhs, empty_denoms_stage2, domains_init, empty_loc_stage2,
                                   ce.endog_index, ce.param_index, ce.param_values,
                                   peeled_bl, false) ||
                   _is_zero_over_free_indeterminate(rhs, domains_init, ce.endog_index,
                                                    ce.param_index, ce.param_values,
                                                    peeled_bl, nonzero_vars)
                    continue
                end

                eq_active[ei] = false
                var_solved[v_idx] = true
                push!(peeled_prefix, (v_idx, ei, rhs))
                bv = _eval_baseline_expr(rhs, ce.param_index, ce.param_values, peeled_bl)
                if isfinite(bv)
                    peeled_bl[vname] = bv
                end

                # Safe micro-substitution: inline ONLY tiny constants or single parameters
                if rhs.kind === :const || rhs.kind === :param
                    _apply_micro_sub!(v_idx, rhs)
                else
                    # Mark v_idx solved in all dependent equations without inlining RHS
                    touched = sort!(collect(var_to_eqs[v_idx]))
                    empty!(var_to_eqs[v_idx])
                    for ej in touched
                        eq_active[ej] || continue
                        delete!(eq_unsolved[ej], v_idx)
                        if length(eq_unsolved[ej]) <= 2
                            _enqueue!(ej)
                        end
                    end
                end
            elseif deg == 2
                # Safe 1-to-1 variable alias detection (e.g. C = Y, E_LL0 = E_LL, EA_Q = EA_PI)
                it = iterate(eq_unsolved[ei])
                u1, st1 = it
                u2, _ = iterate(eq_unsolved[ei], st1)
                # Prefer eliminating the variable whose name matches orig_lhs_var (or larger index)
                n1, n2 = ce.endog[u1], ce.endog[u2]
                if _try_detect_var_alias(eq_exprs[ei], n1, n2)
                    elim, keep = if ce.is_auxiliary[u1] && !ce.is_auxiliary[u2]
                        (u1, u2)
                    elseif ce.is_auxiliary[u2] && !ce.is_auxiliary[u1]
                        (u2, u1)
                    elseif orig_lhs_var[ei] === n1
                        (u1, u2)
                    elseif orig_lhs_var[ei] === n2
                        (u2, u1)
                    else
                        u1 > u2 ? (u1, u2) : (u2, u1)
                    end
                    delete!(var_to_eqs[keep], ei)
                    eq_active[ei] = false
                    var_solved[elim] = true
                    rep_node = sym_var(ce.endog[keep], 0)
                    push!(deferred_aliases, (elim, ei, rep_node))
                    # Propagate nonzero & domain status from eliminated alias to kept representative
                    if ce.endog[elim] in nonzero_vars
                        push!(nonzero_vars, ce.endog[keep])
                    end
                    if domains_init[keep].kind === :free && domains_init[elim].kind !== :free &&
                       vars_ir[keep].scale !== :log
                        domains_init[keep] = domains_init[elim]
                    end
                    _apply_micro_sub!(elim, rep_node)
                end
            end
        end
        empty!(check_queue)
        return nothing
    end

    _run_peel_queue!()

    # -------------------------------------------------------------------------
    # Stage 2b (Pass B): Bounded Compact Monomial Elimination & Re-Peeling
    # -------------------------------------------------------------------------
    # Eliminates single-use recursive helpers (e.g. Calvo FH/GH/FX/GX/FI/GI,
    # sw07 gam1..3/gamw1..3) and cancellation-verified compact proportional
    # substitutions (e.g. RK = GAMMAUDER*Q, Wtilde = K*W, R = PIC/BETA) into
    # `deferred_aliases`, exposing ratio/power cancellations and decoupling
    # monetary, utilization, and dispersion subsystems before Stage 3 & Stage 4.
    has_nl_active = false
    for i in 1:ny
        if eq_active[i] && _has_any_nonlinear_op(eq_exprs[i])
            has_nl_active = true
            break
        end
    end

    if has_nl_active
        # Compute topological DM-SCC partition before Pass B so eliminations stay
        # strictly SCC-local: never invert 1×1 SCCs (e.g. `exp(s) = V^(1-γ)` or
        # standalone `wflex`), never eliminate an upstream variable from a downstream
        # equation, and never introduce backward edges that merge distinct DM-SCCs.
        pb_rem_vars = Int[j for j in 1:ny if !var_solved[j]]
        pb_rem_eqs = Int[i for i in 1:ny if eq_active[i]]
        eq_scc_pb = zeros(Int, ny)
        var_scc_pb = zeros(Int, ny)
        scc_size_pb = Int[]
        if length(pb_rem_vars) == length(pb_rem_eqs) && !isempty(pb_rem_vars)
            n_pb = length(pb_rem_vars)
            pb_var_pos = Dict{Int,Int}(pb_rem_vars[loc] => loc for loc in 1:n_pb)
            pb_nbrs = Vector{Vector{Int}}(undef, n_pb)
            for r in 1:n_pb
                ei_r = pb_rem_eqs[r]
                filter!(j -> !var_solved[j], eq_unsolved[ei_r])
                nbrs = Int[]
                for vi in eq_unsolved[ei_r]
                    loc = get(pb_var_pos, vi, 0)
                    loc != 0 && push!(nbrs, loc)
                end
                sort!(nbrs)
                pb_nbrs[r] = nbrs
            end
            pb_sccs = _ss_dm_scc_pairs(pb_nbrs, n_pb)
            scc_size_pb = Vector{Int}(undef, length(pb_sccs))
            for (sc_idx, (v_locs, e_locs)) in enumerate(pb_sccs)
                scc_size_pb[sc_idx] = length(v_locs)
                for loc in v_locs
                    var_scc_pb[pb_rem_vars[loc]] = sc_idx
                end
                for loc in e_locs
                    eq_scc_pb[pb_rem_eqs[loc]] = sc_idx
                end
            end
        end

        all_var_ids = collect(1:ny)
        orig_denoms_pb = Set{SymExpr}()
        unsolved_map_pb = Dict{Symbol,Int}()
        cand_eqs_pb = Tuple{Bool,Int,Int}[]
        cand_vars_pb = Tuple{Bool,Int,Int}[]
        eq_ver_pb = ones(Int, ny)
        var_ver_pb = ones(Int, ny)
        failed_sig_pb = Dict{Int,Tuple{Int,Int}}()

        function _refresh_unsolved_map_pb!()
            empty!(unsolved_map_pb)
            for j in 1:ny
                !var_solved[j] && (unsolved_map_pb[ce.endog[j]] = j)
            end
        end

        function _eq_sig_pb(ei::Int)::Tuple{Int,Int}
            s = 0
            for u in eq_unsolved[ei]
                s += var_ver_pb[u]
            end
            return (eq_ver_pb[ei], s)
        end

        _refresh_unsolved_map_pb!()

        for _round in 1:3
            changed_pb = false
            empty!(cand_eqs_pb)
            for ei in 1:ny
                eq_active[ei] || continue
                sc_ei = eq_scc_pb[ei]
                (sc_ei > 0 && scc_size_pb[sc_ei] >= 2) || continue
                filter!(j -> !var_solved[j], eq_unsolved[ei])
                deg = length(eq_unsolved[ei])
                if 2 <= deg <= 4
                    # Prioritize explicit variable definitions (`orig_lhs_var != ""`) before
                    # equilibrium ratios so forward substitutions (e.g. FH & GH into pricing FOC)
                    # cancel common factors directly (`EA_H / EA_H -> 1`).
                    push!(cand_eqs_pb, (orig_lhs_var[ei] === Symbol(""), deg, ei))
                end
            end
            sort!(cand_eqs_pb)

            for (_, _, ei) in cand_eqs_pb
                eq_active[ei] || continue
                sc_ei = eq_scc_pb[ei]
                (sc_ei > 0 && scc_size_pb[sc_ei] >= 2) || continue
                filter!(j -> !var_solved[j], eq_unsolved[ei])
                deg = length(eq_unsolved[ei])
                (2 <= deg <= 4) || continue

                sig = _eq_sig_pb(ei)
                get(failed_sig_pb, ei, (0, 0)) == sig && continue

                lhs_i = orig_lhs_var[ei]
                lhs_exp_i = orig_lhs_exp_var[ei]
                empty!(orig_denoms_pb)
                _collect_orig_denom_factors!(orig_denoms_pb, eq_exprs[ei])

                # Order candidate variables: orig_lhs_var first, then fewest other active eqs
                # Only allow eliminating variables belonging to `ei`'s own DM-SCC (`var_scc == sc_ei`).
                empty!(cand_vars_pb)
                for v_idx in eq_unsolved[ei]
                    var_scc_pb[v_idx] == sc_ei || continue
                    vname = ce.endog[v_idx]
                    vname === lhs_exp_i && continue
                    n_other = 0
                    for ej in var_to_eqs[v_idx]
                        (ej != ei && eq_active[ej]) && (n_other += 1)
                    end
                    (1 <= n_other <= 8) || continue
                    push!(cand_vars_pb, (vname !== lhs_i, n_other, v_idx))
                end
                sort!(cand_vars_pb)

                committed_ei = false
                for (_, n_other, v_elim) in cand_vars_pb
                    other_eqs = Int[ej for ej in var_to_eqs[v_elim] if ej != ei && eq_active[ej]]
                    isempty(other_eqs) && continue
                    # SCC topological guard: at least one target eq must be in `sc_ei` itself,
                    # and NO target eq may lie in an upstream SCC (`eq_scc < sc_ei`).
                    has_same_scc = false
                    has_upstream_scc = false
                    for ej in other_eqs
                        sc_ej = eq_scc_pb[ej]
                        if sc_ej == sc_ei
                            has_same_scc = true
                        elseif sc_ej < sc_ei
                            has_upstream_scc = true
                            break
                        end
                    end
                    (!has_same_scc || has_upstream_scc) && continue
                    # Exact incidence prefilter for Case 2 (n_other >= 2):
                    # substitution can only drop |eq_unsolved[ej]| if rhs shares >= 1 unsolved var with ej.
                    if length(other_eqs) >= 2
                        has_overlap = false
                        for ej in other_eqs
                            for u in eq_unsolved[ei]
                                if u != v_elim && (u in eq_unsolved[ej])
                                    has_overlap = true
                                    break
                                end
                            end
                            has_overlap && break
                        end
                        has_overlap || continue
                    end

                    vname = ce.endog[v_elim]
                    pos_v = domains_init[v_elim].kind === :positive || domains_init[v_elim].kind === :unit
                    rhs = _try_isolate_var(eq_exprs[ei], vname; positive_v=pos_v,
                                           param_idx=ce.param_index, param_values=ce.param_values,
                                           peeled_baseline=peeled_bl)
                    rhs === nothing && continue

                    max_rhs_sz = length(other_eqs) == 1 ? 96 : 64
                    _ss_ast_size(rhs, max_rhs_sz + 1) <= max_rhs_sz || continue
                    _is_compact_passb_rhs(rhs, unsolved_map_pb) || continue
                    _is_fragile_slave_inversion(rhs, unsolved_map_pb, false) && continue
                    _has_unsafe_free_pow_inversion(rhs, domains_init, unsolved_map_pb, all_var_ids) && continue
                    _has_zero_denom(rhs, orig_denoms_pb, domains_init, unsolved_map_pb,
                                    ce.endog_index, ce.param_index, ce.param_values,
                                    peeled_bl, true) && continue
                    _is_zero_over_free_indeterminate(rhs, domains_init, ce.endog_index,
                                                     ce.param_index, ce.param_values,
                                                     peeled_bl, nonzero_vars) && continue

                    sort!(other_eqs)

                    # Tentatively substitute v_elim -> rhs into all other_eqs
                    empty!(sub_buf)
                    sub_buf[vname] = rhs
                    tent_exprs = Vector{SymExpr}(undef, length(other_eqs))
                    tent_sets = Vector{Set{Int}}(undef, length(other_eqs))
                    all_ok = true
                    any_reduced = false
                    for (idx_o, ej) in enumerate(other_eqs)
                        ex_new = _ss_simplify(_ss_subst_vars(eq_exprs[ej], sub_buf))
                        ex_new = _ss_cancel_common_nonzero_factor(ex_new, nonzero_vars)
                        if _ss_is_zero(ex_new) || !_ss_has_any_var(ex_new) ||
                           _ss_has_literal_zero_div(ex_new) || _ss_ast_size(ex_new, 321) > 320
                            all_ok = false
                            break
                        end
                        u_new = Set{Int}()
                        _ss_collect_var_indices!(u_new, ex_new, ce.endog_index)
                        filter!(j -> !var_solved[j] && j != v_elim, u_new)
                        if isempty(u_new)
                            all_ok = false
                            break
                        end
                        if length(u_new) < length(eq_unsolved[ej])
                            any_reduced = true
                        end
                        tent_exprs[idx_o] = ex_new
                        tent_sets[idx_o] = u_new
                    end
                    all_ok || continue

                    # Case 1 (single-use helper in same SCC): commit if safe & bounded
                    # Case 2 (multi-use 2..8): commit iff >= 1 eq strictly drops unsolved var count
                    if length(other_eqs) == 1 || any_reduced
                        for u in eq_unsolved[ei]
                            delete!(var_to_eqs[u], ei)
                            var_ver_pb[u] += 1
                        end
                        eq_active[ei] = false
                        var_solved[v_elim] = true
                        push!(deferred_aliases, (v_elim, ei, rhs))
                        empty!(var_to_eqs[v_elim])

                        for (idx_o, ej) in enumerate(other_eqs)
                            for u in eq_unsolved[ej]
                                delete!(var_to_eqs[u], ej)
                                var_ver_pb[u] += 1
                            end
                            eq_exprs[ej] = tent_exprs[idx_o]
                            eq_unsolved[ej] = tent_sets[idx_o]
                            eq_ver_pb[ej] += 1
                            for u in eq_unsolved[ej]
                                push!(var_to_eqs[u], ej)
                                var_ver_pb[u] += 1
                            end
                            if length(eq_unsolved[ej]) <= 2
                                _enqueue!(ej)
                            end
                        end

                        n_peeled_before = length(peeled_prefix)
                        n_alias_before = length(deferred_aliases)
                        _run_peel_queue!()
                        if length(peeled_prefix) > n_peeled_before || length(deferred_aliases) > n_alias_before
                            # Bump versions of newly solved/aliased variables and refresh unsolved map
                            for p_idx in (n_peeled_before + 1):length(peeled_prefix)
                                var_ver_pb[peeled_prefix[p_idx][1]] += 1
                            end
                            for a_idx in (n_alias_before + 1):length(deferred_aliases)
                                var_ver_pb[deferred_aliases[a_idx][1]] += 1
                            end
                            # Conservative bump on all active eqs that lost a variable during peeling
                            for k_eq in 1:ny
                                eq_active[k_eq] && (eq_ver_pb[k_eq] += 1)
                            end
                        end
                        _refresh_unsolved_map_pb!()
                        changed_pb = true
                        committed_ei = true
                        break
                    end
                end
                if !committed_ei
                    failed_sig_pb[ei] = sig
                end
            end
            changed_pb || break
        end
    end

    # -------------------------------------------------------------------------
    # Stage 3: Final AST Domain Inference on Simplified Equations
    # -------------------------------------------------------------------------
    # Reuse baseline values of Stage 2/2b peeled variables (sign & zero-denom guard only)
    peeled_baseline = peeled_bl

    # Include both active equations and peeled RHS expressions (so peeled vars keep accurate domains)
    active_eqs_list = SymExpr[eq_exprs[i] for i in 1:ny if eq_active[i]]
    domain_exprs = SymExpr[]
    sizehint!(domain_exprs, ny)
    append!(domain_exprs, active_eqs_list)
    for (_, _, rhs) in peeled_prefix
        push!(domain_exprs, rhs)
    end
    domains = _infer_ss_domains(domain_exprs, vars_ir, ce.endog_index,
                                ce.param_index, ce.param_values;
                                peeled_rhs=peeled_prefix,
                                peeled_baseline=peeled_baseline,
                                active_eqs=active_eqs_list)
    # Preserve any positive/unit domain discovered before Stage 2b elimination on
    # active and deferred-alias vars (never re-mark Stage 2 peeled 0/negative vars)
    peeled_set = falses(ny)
    for (vi, _, _) in peeled_prefix
        peeled_set[vi] = true
    end
    @inbounds for j in 1:ny
        if domains[j].kind === :free && domains_init[j].kind !== :free && !vars_ir[j].auxiliary &&
           vars_ir[j].scale !== :log
            if !peeled_set[j]
                domains[j] = domains_init[j]
            end
        end
    end

    # -------------------------------------------------------------------------
    # Stage 4: Reduced DM-SCC + Affine Blocks + Greedy Tearing + SSA Batching
    # -------------------------------------------------------------------------
    steps = SSBlockStep[]
    pending_vars = Int[]
    pending_eqs = Int[]
    pending_exprs = SymExpr[]

    function _flush_closed_form!()
        n_p = length(pending_vars)
        n_p == 0 && return nothing
        if n_p > 1
            # Stable topological sort inside closed-form batch so dependencies
            # (e.g. deferred_aliases `c, l` before `V` before `s`) always evaluate first.
            pos_of = Dict{Int,Int}()
            sizehint!(pos_of, n_p)
            for idx in 1:n_p
                pos_of[pending_vars[idx]] = idx
            end
            indeg = zeros(Int, n_p)
            dependents = [Int[] for _ in 1:n_p]
            dep_set = Set{Int}()
            for idx in 1:n_p
                empty!(dep_set)
                _ss_collect_var_indices!(dep_set, pending_exprs[idx], ce.endog_index)
                for vj in dep_set
                    p = get(pos_of, vj, 0)
                    if p != 0 && p != idx
                        indeg[idx] += 1
                        push!(dependents[p], idx)
                    end
                end
            end
            order = Int[]
            sizehint!(order, n_p)
            emitted = falses(n_p)
            while length(order) < n_p
                picked = 0
                for idx in 1:n_p
                    if !emitted[idx] && indeg[idx] == 0
                        picked = idx
                        break
                    end
                end
                picked == 0 && break
                emitted[picked] = true
                push!(order, picked)
                for dep in dependents[picked]
                    indeg[dep] -= 1
                end
            end
            if length(order) == n_p
                pending_vars[:] = pending_vars[order]
                pending_eqs[:] = pending_eqs[order]
                pending_exprs[:] = pending_exprs[order]
            end
        end
        vnames = Symbol[ce.endog[vi] for vi in pending_vars]
        tape = _compile_ssa_tape(
            pending_exprs,
            vnames,
            ce.endog_index,
            ce.param_index;
            n_endog=ny,
            n_params=np,
        )
        push!(steps, SSBlockStep(
            :closed_form_tape,
            copy(pending_vars),
            copy(pending_eqs),
            Int[],
            Int[],
            nothing,
            tape,
            falses(0, 0),
            nothing,
            Int[],
            Int[],
            Int[],
            0,
            all(_ss_is_zero, pending_exprs),
        ))
        empty!(pending_vars)
        empty!(pending_eqs)
        empty!(pending_exprs)
        return nothing
    end

    # Seed pending batch with Stage 2 peeled prefix
    for (vi, ei, rhs) in peeled_prefix
        push!(pending_vars, vi)
        push!(pending_eqs, ei)
        push!(pending_exprs, rhs)
    end

    rem_vars = Int[j for j in 1:ny if !var_solved[j]]
    rem_eqs = Int[i for i in 1:ny if eq_active[i]]

    if length(rem_vars) != length(rem_eqs)
        # Structural count mismatch (rare degenerate system): mark invalid so caller falls back
        return CompiledSSPlan(ny, domains, SSBlockStep[], orig_indices, all_level_no_aux,
                              ε0, ce.kernel.n_regs, false, false, false)
    end

    n_rem = length(rem_vars)
    if n_rem > 0
        rem_var_pos = Dict{Int,Int}(rem_vars[loc] => loc for loc in 1:n_rem)
        eq_neighbors = Vector{Vector{Int}}(undef, n_rem)
        for r in 1:n_rem
            ei = rem_eqs[r]
            nbrs = Int[]
            for vi in eq_unsolved[ei]
                loc = get(rem_var_pos, vi, 0)
                loc != 0 && push!(nbrs, loc)
            end
            sort!(nbrs)
            eq_neighbors[r] = nbrs
        end

        scc_pairs = _ss_dm_scc_pairs(eq_neighbors, n_rem)

        for (v_loc_blk, e_loc_blk) in scc_pairs
            k = length(v_loc_blk)
            v_blk = Int[rem_vars[loc] for loc in v_loc_blk]
            e_blk = Int[rem_eqs[loc] for loc in e_loc_blk]

            if k == 1
                vi = v_blk[1]
                ei = e_blk[1]
                vname = ce.endog[vi]
                pos_v = domains[vi].kind === :positive || domains[vi].kind === :unit
                rhs = _try_isolate_var(eq_exprs[ei], vname; positive_v=pos_v,
                                       param_idx=ce.param_index, param_values=ce.param_values,
                                       peeled_baseline=peeled_baseline)
                if rhs !== nothing && (_has_zero_denom(rhs, Set{SymExpr}(), domains, Dict{Symbol,Int}(),
                                                       ce.endog_index, ce.param_index, ce.param_values,
                                                       peeled_baseline, false) ||
                                       _is_zero_over_free_indeterminate(rhs, domains, ce.endog_index,
                                                                        ce.param_index, ce.param_values,
                                                                        peeled_baseline, nonzero_vars))
                    rhs = nothing
                end
                if rhs !== nothing
                    push!(pending_vars, vi)
                    push!(pending_eqs, ei)
                    push!(pending_exprs, rhs)
                    bv = _eval_baseline_expr(rhs, ce.param_index, ce.param_values, peeled_baseline)
                    if isfinite(bv)
                        peeled_baseline[vname] = bv
                    end
                else
                    _flush_closed_form!()
                    rtape = compile_tape(
                        SymExpr[eq_exprs[ei]],
                        ce.endog_index,
                        empty_exog,
                        ce.param_index;
                        n_endog=ny,
                        n_exog=0,
                        n_params=np,
                        enable_cse=true,
                    )
                    push!(steps, SSBlockStep(
                        :scalar_1d,
                        v_blk,
                        e_blk,
                        Int[],
                        Int[],
                        nothing,
                        rtape,
                        falses(0, 0),
                        nothing,
                        Int[],
                        Int[],
                        Int[],
                        0,
                        false,
                    ))
                end
            else
                eq_exprs_blk = SymExpr[eq_exprs[ei] for ei in e_blk]
                _flush_closed_form!()

                # Try pure affine block extraction first (:linear_block)
                lin_step = _try_build_linear_block_step(eq_exprs_blk, v_blk, e_blk, ce)
                if lin_step !== nothing
                    push!(steps, lin_step)
                else
                    orig_lhs_blk = Symbol[orig_lhs_var[ei] for ei in e_blk]
                    orig_lhs_exp_blk = Symbol[orig_lhs_exp_var[ei] for ei in e_blk]
                    torn_step = _build_torn_nonlinear_step(
                        eq_exprs_blk, orig_lhs_blk, orig_lhs_exp_blk, v_blk, e_blk,
                        domains, peeled_baseline, nonzero_vars, ce)
                    push!(steps, torn_step)
                end
            end
        end
    end

    # Append deferred aliases in reverse elimination order so every base var is already solved
    for idx in length(deferred_aliases):-1:1
        vi, ei, rhs = deferred_aliases[idx]
        push!(pending_vars, vi)
        push!(pending_eqs, ei)
        push!(pending_exprs, rhs)
    end
    _flush_closed_form!()

    # Verify complete coverage of all ny variables
    covered = falses(ny)
    for st in steps
        for vi in st.vars
            covered[vi] = true
        end
    end
    valid = all(covered)

    # Compute max register workspace requirement across ce.kernel and all step tapes
    max_regs = ce.kernel.n_regs
    for st in steps
        st.res_tape.n_regs > max_regs && (max_regs = st.res_tape.n_regs)
        if st.slave_tape !== nothing && st.slave_tape.n_regs > max_regs
            max_regs = st.slave_tape.n_regs
        end
        if st.jac_nz_tape !== nothing && st.jac_nz_tape.n_regs > max_regs
            max_regs = st.jac_nz_tape.n_regs
        end
    end

    all_closed_form = valid && all(
        s -> s.kind === :closed_form_tape || (s.kind === :linear_block && s.is_homogeneous),
        steps,
    )

    # True iff every variable is unconstrained free level AND every equation is
    # symbolically zero at y = 0 (homogeneous linear/zero steady state)
    all_free_level = all(d -> d.kind === :free && !d.is_log, domains)
    all_zero_hom = false
    if valid && all_free_level && all_closed_form
        zero_subs = Dict{Symbol,SymExpr}(vn => _SS_ZERO for vn in ce.endog)
        all_zero_hom = all(steps) do s
            if s.kind === :linear_block
                return s.is_homogeneous
            elseif s.kind === :closed_form_tape
                s.is_homogeneous && return true
                for ei in s.eqs
                    ex0 = _ss_simplify(_ss_subst_vars(eq_exprs[ei], zero_subs))
                    (_ss_is_zero(ex0) && !_ss_has_literal_zero_div(ex0)) || return false
                end
                return true
            else
                return false
            end
        end
    end

    return CompiledSSPlan(
        ny,
        domains,
        steps,
        orig_indices,
        all_level_no_aux,
        ε0,
        max_regs,
        all_closed_form,
        all_zero_hom,
        valid,
    )
end
