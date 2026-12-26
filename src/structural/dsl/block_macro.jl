# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Hygienic native-Julia [`@block`](@ref) and [`@model`](@ref) macro front-ends
lowering directly to Tier 1 [`BlockIR`](@ref) / [`EconomyIR`](@ref) (`DSL-02`, #998).

Sub-directives (`@inputs`, `@outputs`, `@parameters`, `@variables`, `@var`,
`@shocks`, `@information`, `@equations`, `@steady_state`, `@calibrate`,
`@constraints`, `@optimize`, `@objective`, `@choose`, `@subject_to`) are parsed
directly inside the enclosing `@block` / `@model` macro so they never collide
with macros from external packages.
"""

# =============================================================================
# AST Unwrapping & Normalization Helpers (Macro-Expansion Time)
# =============================================================================

function _unwrap_block_stmts(ex)
    if ex isa Expr && ex.head === :block
        return Any[a for a in ex.args if !(a isa LineNumberNode)]
    end
    return Any[ex]
end

function _unwrap_single_block(ex)
    if ex isa Expr && ex.head === :block
        stmts = Any[a for a in ex.args if !(a isa LineNumberNode)]
        length(stmts) == 1 && return stmts[1]
    end
    return ex
end

function _extract_symbol_list(args)
    out = Symbol[]
    for a in args
        a isa LineNumberNode && continue
        if a isa Symbol
            push!(out, a)
        elseif a isa Expr && a.head === :tuple
            for el in a.args
                el isa Symbol || throw(SpecificationError(
                    "Expected symbol in list, got `$el`."; context="@block/@model"))
                push!(out, el)
            end
        elseif a isa Expr && a.head === :block
            append!(out, _extract_symbol_list(a.args))
        else
            throw(SpecificationError(
                "Expected symbol or comma-separated symbols, got `$a`.";
                context="@block/@model"))
        end
    end
    return out
end

function _eval_const_number(ex)
    ex isa Real && return Float64(ex)
    if ex isa Symbol
        ex === :Inf && return Inf
        ex === :pi || ex === :π && return Float64(pi)
        return nothing
    end
    if ex isa Expr && ex.head === :call
        op = ex.args[1]
        vals = [_eval_const_number(a) for a in ex.args[2:end]]
        any(isnothing, vals) && return nothing
        if op === :- && length(vals) == 1
            return -vals[1]
        elseif op === :+ && length(vals) == 1
            return vals[1]
        elseif op === :+ && length(vals) == 2
            return vals[1] + vals[2]
        elseif op === :- && length(vals) == 2
            return vals[1] - vals[2]
        elseif op === :* && length(vals) == 2
            return vals[1] * vals[2]
        elseif op === :/ && length(vals) == 2
            return vals[1] / vals[2]
        elseif op === :^ && length(vals) == 2
            return vals[1] ^ vals[2]
        end
    end
    return nothing
end

function _has_var_ref(se::SymExpr)::Bool
    se.kind === :ref && return true
    se.kind === :var && return true
    se.kind === :call && return any(_has_var_ref, se.args)
    se.kind === :expect && return _has_var_ref(se.args[1])
    return false
end

# =============================================================================
# Sub-Block Parsers -> Quoted Pure-Data IR Construction Expressions
# =============================================================================

function _is_comma_param_assign(ex)::Bool
    ex isa Expr || return false
    if ex.head === :(=) && length(ex.args) == 2
        lhs, rhs = ex.args[1], ex.args[2]
        lhs isa Expr && lhs.head === :tuple && return true
        return _is_comma_param_assign(rhs)
    end
    return false
end

function _parse_param_stmt(stmt, mod)
    if _is_comma_param_assign(stmt)
        throw(SpecificationError(
            "@parameters: comma-separated assignments like `a = 1.0, b = 2.0` are parsed by Julia as tuple assignment (`$stmt`). " *
            "Use space-separated `@parameters a = 1.0 b = 2.0` or a `@parameters begin ... end` block.";
            context="@parameters"))
    end
    if stmt isa Expr && stmt.head === :tuple
        out = Any[]
        for el in stmt.args
            append!(out, _parse_param_stmt(el, mod))
        end
        return out
    end
    if stmt isa Expr && stmt.head === :(:=) && length(stmt.args) == 2 && stmt.args[1] isa Symbol
        pname = stmt.args[1]::Symbol
        rhs = _unwrap_single_block(stmt.args[2])
        se = parse_symexpr(rhs)
        return Any[:($mod.ParameterDecl($(QuoteNode(pname)); derived_expr=$(QuoteNode(se)), role=:derived))]
    elseif stmt isa Expr && stmt.head === :(=) && length(stmt.args) == 2 && stmt.args[1] isa Symbol
        pname = stmt.args[1]::Symbol
        rhs = _unwrap_single_block(stmt.args[2])
        if rhs isa Expr && rhs.head === :call && length(rhs.args) == 3 &&
           (rhs.args[1] === :∈ || rhs.args[1] === :in) &&
           rhs.args[3] isa Expr && rhs.args[3].head === :tuple && length(rhs.args[3].args) == 2
            val_ex = rhs.args[2]
            lb_ex = rhs.args[3].args[1]
            ub_ex = rhs.args[3].args[2]
            return Any[:($mod.ParameterDecl($(QuoteNode(pname)), $(esc(val_ex));
                                            bounds=($(esc(lb_ex)), $(esc(ub_ex)))))]
        else
            return Any[:($mod.ParameterDecl($(QuoteNode(pname)), $(esc(rhs))))]
        end
    end
    throw(SpecificationError(
        "@parameters: invalid declaration `$stmt`; expected `p = val`, `p = val ∈ (lb, ub)`, or `p := expr`.";
        context="@parameters"))
end

function _parse_var_stmt(stmt, mod)
    if stmt isa Symbol
        return Any[:($mod.VariableDecl($(QuoteNode(stmt))))]
    elseif stmt isa Expr && stmt.head === :tuple
        out = Any[]
        for el in stmt.args
            append!(out, _parse_var_stmt(el, mod))
        end
        return out
    elseif stmt isa Expr && stmt.head === :macrocall && stmt.args[1] === Symbol("@var")
        vargs = Any[a for a in stmt.args[2:end] if !(a isa LineNumberNode)]
        isempty(vargs) && throw(SpecificationError("@var requires a variable name."; context="@variables"))
        spec_arg = vargs[1]
        vname = :_
        lb_ex = :(-Inf)
        ub_ex = :(Inf)
        if spec_arg isa Symbol
            vname = spec_arg
        elseif spec_arg isa Expr && spec_arg.head === :call && length(spec_arg.args) == 3
            op = spec_arg.args[1]
            spec_arg.args[2] isa Symbol || throw(SpecificationError(
                "@var: expected variable symbol on LHS of `$spec_arg`."; context="@variables"))
            vname = spec_arg.args[2]::Symbol
            if op === :> || op === :(>=)
                lb_ex = esc(spec_arg.args[3])
            elseif op === :< || op === :(<=)
                ub_ex = esc(spec_arg.args[3])
            elseif (op === :∈ || op === :in) && spec_arg.args[3] isa Expr &&
                   spec_arg.args[3].head === :tuple && length(spec_arg.args[3].args) == 2
                lb_ex = esc(spec_arg.args[3].args[1])
                ub_ex = esc(spec_arg.args[3].args[2])
            else
                throw(SpecificationError(
                    "@var: unsupported domain expression `$spec_arg`."; context="@variables"))
            end
        else
            throw(SpecificationError("@var: invalid variable specifier `$spec_arg`."; context="@variables"))
        end

        scale_ex = QuoteNode(:level)
        init_ex = :(NaN)
        for opt in vargs[2:end]
            if opt isa Expr && opt.head === :(=) && length(opt.args) == 2 && opt.args[1] isa Symbol
                k = opt.args[1]::Symbol
                if k === :scale
                    scale_ex = opt.args[2]
                elseif k === :init
                    init_ex = esc(opt.args[2])
                else
                    throw(SpecificationError("@var: unknown option `:$k`."; context="@variables"))
                end
            else
                throw(SpecificationError("@var: invalid option `$opt`."; context="@variables"))
            end
        end
        return Any[:($mod.VariableDecl($(QuoteNode(vname)); bounds=($lb_ex, $ub_ex),
                                       scale=$scale_ex, init=$init_ex))]
    end
    throw(SpecificationError(
        "@variables: invalid declaration `$stmt`; expected `y`, `y1, y2`, or `@var y > 0 scale=:log`.";
        context="@variables"))
end

function _parse_shock_stmt(stmt, mod, shock_exprs, corr_exprs)
    if stmt isa Symbol
        push!(shock_exprs, :($mod.ShockDecl($(QuoteNode(stmt)))))
        return
    elseif stmt isa Expr && stmt.head === :tuple
        for el in stmt.args
            _parse_shock_stmt(el, mod, shock_exprs, corr_exprs)
        end
        return
    elseif stmt isa Expr && stmt.head === :call && length(stmt.args) == 3 && stmt.args[1] === :~
        sname = stmt.args[2]
        sname isa Symbol || throw(SpecificationError(
            "@shocks: shock name must be a Symbol, got `$sname`."; context="@shocks"))
        dist = stmt.args[3]
        if dist isa Expr && dist.head === :call && dist.args[1] === :Normal && length(dist.args) == 3
            sd_ex = dist.args[3]
            if sd_ex isa Symbol
                push!(shock_exprs, :($mod.ShockDecl($(QuoteNode(sname)); distribution=:Normal,
                                                    std_param=$(QuoteNode(sd_ex)))))
            else
                push!(shock_exprs, :($mod.ShockDecl($(QuoteNode(sname)); distribution=:Normal,
                                                    std=$(esc(sd_ex)))))
            end
            return
        else
            throw(SpecificationError(
                "@shocks: unsupported distribution `$dist`; expected `Normal(0, σ)`.";
                context="@shocks"))
        end
    elseif stmt isa Expr && stmt.head === :(=) && length(stmt.args) == 2 &&
           stmt.args[1] isa Expr && stmt.args[1].head === :call &&
           stmt.args[1].args[1] === :corr && length(stmt.args[1].args) == 3
        s1 = stmt.args[1].args[2]
        s2 = stmt.args[1].args[3]
        (s1 isa Symbol && s2 isa Symbol) || throw(SpecificationError(
            "@shocks: corr(ε1, ε2) requires shock symbols."; context="@shocks"))
        rhs = _unwrap_single_block(stmt.args[2])
        v = _eval_const_number(rhs)
        if v !== nothing
            push!(corr_exprs, :(($(QuoteNode(s1)), $(QuoteNode(s2)), $v)))
        else
            se = parse_symexpr(rhs)
            push!(corr_exprs, :(($(QuoteNode(s1)), $(QuoteNode(s2)), $(QuoteNode(se)))))
        end
        return
    elseif stmt isa Expr && stmt.head === :call && length(stmt.args) == 3 && stmt.args[1] === :(=>) &&
           stmt.args[2] isa Expr && stmt.args[2].head === :tuple && length(stmt.args[2].args) == 2
        s1 = stmt.args[2].args[1]
        s2 = stmt.args[2].args[2]
        s1 = s1 isa QuoteNode ? s1.value : s1
        s2 = s2 isa QuoteNode ? s2.value : s2
        (s1 isa Symbol && s2 isa Symbol) || throw(SpecificationError(
            "@shocks: correlation pair requires shock symbols."; context="@shocks"))
        rhs = stmt.args[3]
        v = _eval_const_number(rhs)
        if v !== nothing
            push!(corr_exprs, :(($(QuoteNode(s1)), $(QuoteNode(s2)), $v)))
        else
            se = parse_symexpr(rhs)
            push!(corr_exprs, :(($(QuoteNode(s1)), $(QuoteNode(s2)), $(QuoteNode(se)))))
        end
        return
    end
    throw(SpecificationError(
        "@shocks: invalid declaration `$stmt`; expected `ε`, `ε ~ Normal(0, σ)`, or `corr(ε1, ε2) = ρ`.";
        context="@shocks"))
end

function _parse_info_call_to_decl(
    name::Symbol,
    call_ex,
    mod;
    noise_override::Union{Nothing,Symbol}=nothing,
    discount_ex=nothing,
    blocks_pairs::Vector{Pair{Symbol,SymExpr}}=Pair{Symbol,SymExpr}[],
    extra_bindings::Vector{Pair{Symbol,SymExpr}}=Pair{Symbol,SymExpr}[],
)
    call_ex isa Expr && call_ex.head === :call || throw(SpecificationError(
        "@information: expected information structure constructor call, got `$call_ex`.";
        context="@information"))

    ctor = call_ex.args[1]
    kind = if ctor === :FullInformation
        :full
    elseif ctor === :Shannon
        :shannon
    elseif ctor === :StickyInformation
        :sticky
    elseif ctor === :CognitiveDiscounting
        :cognitive
    elseif ctor === :NoisyChannel
        :noisy
    else
        throw(SpecificationError(
            "@information: unsupported information structure `$ctor`.";
            context="@information"))
    end

    bindings = copy(extra_bindings)
    blocks_out = copy(blocks_pairs)
    noise_sym = kind === :sticky || kind === :noisy ? :idiosyncratic : :common
    units_sym = :bits
    all_literal = true
    literal_kw_exprs = Any[]
    literal_pos_exprs = Any[]

    for arg in call_ex.args[2:end]
        if arg isa Expr && (arg.head === :kw || arg.head === :(=)) && length(arg.args) == 2 && arg.args[1] isa Symbol
            k = arg.args[1]::Symbol
            v = arg.args[2]
            if k === :noise && v isa QuoteNode && v.value isa Symbol
                noise_sym = v.value
                push!(literal_kw_exprs, Expr(:kw, k, v))
            elseif k === :units && v isa QuoteNode && v.value isa Symbol
                units_sym = v.value
                push!(literal_kw_exprs, Expr(:kw, k, v))
            elseif k === :signal && v isa QuoteNode && v.value isa Symbol
                all_literal = false
                push!(blocks_out, :__signal => sym_var(v.value, 0))
            else
                num = _eval_const_number(v)
                if num !== nothing
                    push!(bindings, k => sym_const(num))
                    push!(literal_kw_exprs, Expr(:kw, k, num))
                else
                    all_literal = false
                    push!(bindings, k => parse_symexpr(v))
                end
            end
        elseif arg isa Expr && arg.head === :parameters
            for kw in arg.args
                if kw isa Expr && (kw.head === :kw || kw.head === :(=)) && kw.args[1] isa Symbol
                    k = kw.args[1]::Symbol
                    v = kw.args[2]
                    if k === :noise && v isa QuoteNode && v.value isa Symbol
                        noise_sym = v.value
                        push!(literal_kw_exprs, Expr(:kw, k, v))
                    elseif k === :units && v isa QuoteNode && v.value isa Symbol
                        units_sym = v.value
                        push!(literal_kw_exprs, Expr(:kw, k, v))
                    elseif k === :signal && v isa QuoteNode && v.value isa Symbol
                        all_literal = false
                        push!(blocks_out, :__signal => sym_var(v.value, 0))
                    else
                        num = _eval_const_number(v)
                        if num !== nothing
                            push!(bindings, k => sym_const(num))
                            push!(literal_kw_exprs, Expr(:kw, k, num))
                        else
                            all_literal = false
                            push!(bindings, k => parse_symexpr(v))
                        end
                    end
                end
            end
        else
            # Positional argument: e.g. StickyInformation(λ), CognitiveDiscounting(m)
            pos_key = kind === :sticky ? :lambda : (kind === :cognitive ? :m : :arg)
            num = _eval_const_number(arg)
            if num !== nothing
                push!(bindings, pos_key => sym_const(num))
                push!(literal_pos_exprs, num)
            else
                all_literal = false
                push!(bindings, pos_key => parse_symexpr(arg))
            end
        end
    end

    if kind === :shannon
        push!(bindings, :__units => sym_const(units_sym === :bits ? 1.0 : 0.0))
    end
    if noise_override !== nothing
        noise_sym = noise_override
    end

    disc_se = discount_ex === nothing ? nothing : parse_symexpr(discount_ex)
    struct_ex = if all_literal
        Expr(:call, :($mod.$ctor), literal_pos_exprs..., literal_kw_exprs...)
    else
        :(nothing)
    end

    return :($mod.InformationDecl(
        $(QuoteNode(name)),
        $(QuoteNode(kind)),
        $struct_ex,
        $(QuoteNode(bindings)),
        $(QuoteNode(noise_sym)),
        $(QuoteNode(disc_se)),
        $(QuoteNode(blocks_out)),
    ))
end

function _parse_information_directive(args, mod, info_exprs)
    clean = Any[a for a in args if !(a isa LineNumberNode)]
    isempty(clean) && throw(SpecificationError("@information requires arguments."; context="@information"))

    # Multi-block form: @information :firms begin channel = Shannon(...); ... end
    if length(clean) == 2 && clean[1] isa QuoteNode && clean[1].value isa Symbol &&
       clean[2] isa Expr && clean[2].head === :block
        iname = clean[1].value::Symbol
        chan_ex = nothing
        noise_ov = nothing
        disc_ex = nothing
        blocks_pairs = Pair{Symbol,SymExpr}[]
        weight_bindings = Pair{Symbol,SymExpr}[]
        for st in _unwrap_block_stmts(clean[2])
            if st isa Expr && st.head === :(=) && st.args[1] === :channel
                chan_ex = _unwrap_single_block(st.args[2])
            elseif st isa Expr && st.head === :(=) && st.args[1] === :noise
                nv = _unwrap_single_block(st.args[2])
                (nv isa QuoteNode && nv.value isa Symbol) || throw(SpecificationError(
                    "@information: `noise` must be `:common` or `:idiosyncratic`.";
                    context="@information"))
                noise_ov = nv.value
            elseif st isa Expr && st.head === :(=) && st.args[1] === :discount
                disc_ex = _unwrap_single_block(st.args[2])
            elseif st isa Expr && st.head === :call && st.args[1] === :(=>) &&
                   st.args[2] isa QuoteNode && st.args[2].value isa Symbol
                bname = st.args[2].value::Symbol
                rhs = st.args[3]
                if rhs isa Expr && rhs.head === :call && rhs.args[1] === :track && length(rhs.args) >= 2
                    target_se = parse_symexpr(rhs.args[2])
                    push!(blocks_pairs, bname => target_se)
                    for kw in rhs.args[3:end]
                        if kw isa Expr && (kw.head === :kw || kw.head === :(=)) && kw.args[1] === :weight
                            push!(weight_bindings, Symbol("__weight_", bname) => parse_symexpr(kw.args[2]))
                        end
                    end
                else
                    push!(blocks_pairs, bname => parse_symexpr(rhs))
                end
            else
                throw(SpecificationError(
                    "@information :$iname: unsupported statement `$st`.";
                    context="@information"))
            end
        end
        chan_ex === nothing && throw(SpecificationError(
            "@information :$iname: missing `channel = Shannon(...)` declaration.";
            context="@information"))
        push!(info_exprs, _parse_info_call_to_decl(iname, chan_ex, mod;
            noise_override=noise_ov, discount_ex=disc_ex,
            blocks_pairs=blocks_pairs, extra_bindings=weight_bindings))
        return
    end

    # Single-channel or block-of-channels form
    stmts = length(clean) == 1 ? _unwrap_block_stmts(clean[1]) : clean
    for st in stmts
        if st isa Expr && st.head === :call && length(st.args) == 3 && st.args[1] === :(=>) &&
           st.args[2] isa QuoteNode && st.args[2].value isa Symbol
            push!(info_exprs, _parse_info_call_to_decl(st.args[2].value::Symbol, st.args[3], mod))
        elseif st isa Expr && st.head === :call &&
               st.args[1] ∈ (:FullInformation, :Shannon, :StickyInformation, :CognitiveDiscounting, :NoisyChannel)
            push!(info_exprs, _parse_info_call_to_decl(:default, st, mod))
        else
            throw(SpecificationError(
                "@information: expected `:name => Shannon(...)`, `Shannon(...)`, or `@information :name begin ... end`, got `$st`.";
                context="@information"))
        end
    end
end

function _parse_equation_stmt(stmt, idx::Int)
    stmt isa Expr && stmt.head === :(=) && length(stmt.args) == 2 || throw(SpecificationError(
        "@equations: expected `lhs = rhs` or `:label => lhs = rhs`, got `$stmt`.";
        context="@equations"))
    raw_lhs = stmt.args[1]
    raw_rhs = _unwrap_single_block(stmt.args[2])

    label = Symbol("eq_", idx)
    lhs_ex = raw_lhs
    if raw_lhs isa Expr && raw_lhs.head === :call && length(raw_lhs.args) == 3 &&
       raw_lhs.args[1] === :(=>) && raw_lhs.args[2] isa QuoteNode && raw_lhs.args[2].value isa Symbol
        label = raw_lhs.args[2].value::Symbol
        lhs_ex = raw_lhs.args[3]
    end
    lhs_se = parse_symexpr(lhs_ex)
    rhs_se = parse_symexpr(raw_rhs)
    def = (lhs_se.kind === :ref || lhs_se.kind === :var) && (lhs_se.val::Tuple{Symbol,Int})[2] == 0 ?
          (lhs_se.val::Tuple{Symbol,Int})[1] : nothing
    return EquationIR(label, lhs_se, rhs_se; defines=def)
end

function _subst_ss_locals(se::SymExpr, locals::Dict{Symbol,SymExpr})
    if se.kind === :ident && haskey(locals, se.val::Symbol)
        return locals[se.val::Symbol]
    elseif !isempty(se.args)
        return SymExpr(se.kind, se.val, SymExpr[_subst_ss_locals(a, locals) for a in se.args])
    end
    return se
end

function _parse_ss_stmt(stmt, locals::Dict{Symbol,SymExpr}=Dict{Symbol,SymExpr}())
    if stmt isa Expr && stmt.head === :local && length(stmt.args) == 1
        inner = stmt.args[1]
        inner isa Expr && inner.head === :(=) && length(inner.args) == 2 && inner.args[1] isa Symbol ||
            throw(SpecificationError(
                "@steady_state: expected `local name = expr`, got `$stmt`."; context="@steady_state"))
        rhs_se = _subst_ss_locals(parse_symexpr(_unwrap_single_block(inner.args[2])), locals)
        locals[inner.args[1]::Symbol] = rhs_se
        return nothing
    end
    stmt isa Expr && stmt.head === :(=) && length(stmt.args) == 2 && stmt.args[1] isa Symbol ||
        throw(SpecificationError(
            "@steady_state: expected `var = expr` or `local tmp = expr`, got `$stmt`."; context="@steady_state"))
    rhs_se = _subst_ss_locals(parse_symexpr(_unwrap_single_block(stmt.args[2])), locals)
    return stmt.args[1]::Symbol => rhs_se
end

function _parse_calibrate_stmt(stmt)
    stmt isa Expr && stmt.head === :(=) && length(stmt.args) == 2 || throw(SpecificationError(
        "@calibrate: expected `lhs = rhs => param`, got `$stmt`."; context="@calibrate"))
    lhs_ex = stmt.args[1]
    rhs_full = _unwrap_single_block(stmt.args[2])
    rhs_full isa Expr && rhs_full.head === :call && length(rhs_full.args) == 3 &&
        rhs_full.args[1] === :(=>) && rhs_full.args[3] isa Symbol ||
        throw(SpecificationError(
            "@calibrate: expected `lhs = rhs => param`, got `$stmt`."; context="@calibrate"))
    rhs_ex = rhs_full.args[2]
    p_sym = rhs_full.args[3]::Symbol
    return CalibrationTargetIR(sym_call(:-, parse_symexpr(lhs_ex), parse_symexpr(rhs_ex)), p_sym)
end

function _parse_constraint_stmt(stmt, idx::Int; allow_equality::Bool=false)
    label = Symbol("con_", idx)
    body = stmt

    # Handle `:label => lhs = rhs` (equality inside @subject_to)
    if allow_equality && stmt isa Expr && stmt.head === :(=) && length(stmt.args) == 2
        raw_lhs = stmt.args[1]
        raw_rhs = _unwrap_single_block(stmt.args[2])
        if raw_lhs isa Expr && raw_lhs.head === :call && length(raw_lhs.args) == 3 &&
           raw_lhs.args[1] === :(=>) && raw_lhs.args[2] isa QuoteNode && raw_lhs.args[2].value isa Symbol
            label = raw_lhs.args[2].value::Symbol
            lhs_se = parse_symexpr(raw_lhs.args[3])
            rhs_se = parse_symexpr(raw_rhs)
            return ConstraintIR(label, :equality, lhs_se, :(==), rhs_se)
        else
            return ConstraintIR(label, :equality, parse_symexpr(raw_lhs), :(==), parse_symexpr(raw_rhs))
        end
    end

    if body isa Expr && body.head === :call && length(body.args) == 3 &&
       body.args[1] === :(=>) && body.args[2] isa QuoteNode && body.args[2].value isa Symbol
        label = body.args[2].value::Symbol
        body = body.args[3]
    end

    # Complementarity: (i[t] >= 0) ⟂ :taylor
    if body isa Expr && body.head === :call && length(body.args) == 3 && body.args[1] === :⟂
        ineq = body.args[2]
        tgt = body.args[3]
        (tgt isa QuoteNode && tgt.value isa Symbol) || throw(SpecificationError(
            "@constraints: complementarity target after `⟂` must be a `:label` symbol, got `$tgt`.";
            context="@constraints"))
        ineq isa Expr && ineq.head === :call && length(ineq.args) == 3 &&
            ineq.args[1] ∈ (:<=, :>=) || throw(SpecificationError(
                "@constraints: complementarity LHS must be an inequality `<=` or `>=`, got `$ineq`.";
                context="@constraints"))
        return ConstraintIR(label, :complementarity,
                            parse_symexpr(ineq.args[2]), ineq.args[1]::Symbol,
                            parse_symexpr(ineq.args[3]); target_eq=tgt.value::Symbol)
    end

    # Box or nonlinear inequality: lhs <= rhs or lhs >= rhs
    if body isa Expr && body.head === :call && length(body.args) == 3 && body.args[1] ∈ (:<=, :>=)
        op = body.args[1]::Symbol
        lhs_se = parse_symexpr(body.args[2])
        rhs_se = parse_symexpr(body.args[3])
        is_box = lhs_se.kind === :ref && (lhs_se.val::Tuple{Symbol,Int})[2] == 0 && !_has_var_ref(rhs_se)
        kind = is_box ? :box : :inequality
        return ConstraintIR(label, kind, lhs_se, op, rhs_se)
    end

    throw(SpecificationError(
        "@constraints: unsupported constraint `$stmt`."; context="@constraints"))
end

function _parse_recursive_ez_call(call_ex, discount_se::Union{Nothing,SymExpr})
    (call_ex isa Expr && call_ex.head === :call && call_ex.args[1] === :EpsteinZin) ||
        throw(SpecificationError(
            "@objective: `recursive=...` expects `EpsteinZin(β, γ, ψ)` or `EpsteinZin(beta=..., gamma=..., psi=...)`, got `$call_ex`.";
            context="@optimize"))
    pos_args = Any[]
    kw_map = Dict{Symbol,Any}()
    for arg in call_ex.args[2:end]
        if arg isa Expr && (arg.head === :kw || arg.head === :(=)) && length(arg.args) == 2 && arg.args[1] isa Symbol
            kw_map[arg.args[1]::Symbol] = arg.args[2]
        elseif arg isa Expr && arg.head === :parameters
            for kw in arg.args
                if kw isa Expr && (kw.head === :kw || kw.head === :(=)) && length(kw.args) == 2 && kw.args[1] isa Symbol
                    kw_map[kw.args[1]::Symbol] = kw.args[2]
                end
            end
        else
            push!(pos_args, arg)
        end
    end

    beta_se = discount_se
    gamma_se = nothing
    psi_se = nothing
    if length(pos_args) == 3
        beta_se = parse_symexpr(pos_args[1])
        gamma_se = parse_symexpr(pos_args[2])
        psi_se = parse_symexpr(pos_args[3])
    elseif length(pos_args) == 2
        gamma_se = parse_symexpr(pos_args[1])
        psi_se = parse_symexpr(pos_args[2])
    elseif !isempty(pos_args)
        throw(SpecificationError(
            "@objective EpsteinZin: expected 2 or 3 positional arguments `(γ, ψ)` or `(β, γ, ψ)`, got $(length(pos_args)).";
            context="@optimize"))
    end

    haskey(kw_map, :beta) && (beta_se = parse_symexpr(kw_map[:beta]))
    haskey(kw_map, :discount) && (beta_se = parse_symexpr(kw_map[:discount]))
    haskey(kw_map, :gamma) && (gamma_se = parse_symexpr(kw_map[:gamma]))
    haskey(kw_map, :risk_aversion) && (gamma_se = parse_symexpr(kw_map[:risk_aversion]))
    haskey(kw_map, :psi) && (psi_se = parse_symexpr(kw_map[:psi]))
    haskey(kw_map, :ies) && (psi_se = parse_symexpr(kw_map[:ies]))

    val_sym = nothing
    if haskey(kw_map, :value) || haskey(kw_map, :value_var)
        raw_v = get(kw_map, :value, get(kw_map, :value_var, nothing))
        val_sym = raw_v isa QuoteNode ? raw_v.value::Symbol :
                  (raw_v isa Symbol ? raw_v : throw(SpecificationError(
                      "@objective EpsteinZin: `value` must be a Symbol, got `$raw_v`."; context="@optimize")))
    end
    ce_sym = nothing
    if haskey(kw_map, :ce) || haskey(kw_map, :ce_var)
        raw_c = get(kw_map, :ce, get(kw_map, :ce_var, nothing))
        ce_sym = raw_c isa QuoteNode ? raw_c.value::Symbol :
                 (raw_c isa Symbol ? raw_c : throw(SpecificationError(
                     "@objective EpsteinZin: `ce` must be a Symbol, got `$raw_c`."; context="@optimize")))
    end

    beta_se === nothing && throw(SpecificationError(
        "@objective EpsteinZin requires a discount factor `β` (either positional or via `discount=...`).";
        context="@optimize"))
    gamma_se === nothing && throw(SpecificationError(
        "@objective EpsteinZin requires risk aversion `γ`."; context="@optimize"))
    psi_se === nothing && throw(SpecificationError(
        "@objective EpsteinZin requires elasticity of intertemporal substitution `ψ`.";
        context="@optimize"))

    return beta_se, EpsteinZinIR(beta_se, gamma_se, psi_se, val_sym, ce_sym)
end

function _parse_optimize_block(body, mod, info_exprs)
    discount_se = nothing
    flow_se = nothing
    recursive_ex = nothing
    choices = Symbol[]
    cons = ConstraintIR[]
    opt_info = nothing

    for st in _unwrap_block_stmts(body)
        if st isa Expr && st.head === :macrocall
            mname = st.args[1]
            margs = Any[a for a in st.args[2:end] if !(a isa LineNumberNode)]
            if mname === Symbol("@objective")
                for a in margs
                    if a isa Expr && a.head === :(=) && a.args[1] === :discount
                        discount_se = parse_symexpr(_unwrap_single_block(a.args[2]))
                    elseif a isa Expr && a.head === :(=) && a.args[1] === :flow
                        flow_se = parse_symexpr(_unwrap_single_block(a.args[2]))
                    elseif a isa Expr && a.head === :(=) && a.args[1] === :recursive
                        recursive_ex = _unwrap_single_block(a.args[2])
                    else
                        throw(SpecificationError(
                            "@objective: expected `discount=...`, `recursive=EpsteinZin(...)`, and `flow=...`, got `$a`.";
                            context="@optimize"))
                    end
                end
            elseif mname === Symbol("@choose")
                append!(choices, _extract_symbol_list(margs))
            elseif mname === Symbol("@subject_to")
                length(margs) == 1 || throw(SpecificationError(
                    "@subject_to expects a single block or constraint."; context="@optimize"))
                for (ci, cst) in enumerate(_unwrap_block_stmts(margs[1]))
                    push!(cons, _parse_constraint_stmt(cst, ci; allow_equality=true))
                end
            elseif mname === Symbol("@information")
                length(margs) == 1 || throw(SpecificationError(
                    "@optimize @information expects a channel name or constructor call.";
                    context="@optimize"))
                arg = margs[1]
                if arg isa QuoteNode && arg.value isa Symbol
                    opt_info = arg.value::Symbol
                elseif arg isa Expr && arg.head === :call && arg.args[1] === :(=>) &&
                       arg.args[2] isa QuoteNode && arg.args[2].value isa Symbol
                    opt_info = arg.args[2].value::Symbol
                    push!(info_exprs, _parse_info_call_to_decl(opt_info, arg.args[3], mod))
                elseif arg isa Expr && arg.head === :call
                    opt_info = :__opt_info
                    push!(info_exprs, _parse_info_call_to_decl(opt_info, arg, mod))
                else
                    throw(SpecificationError(
                        "@optimize @information: unsupported argument `$arg`.";
                        context="@optimize"))
                end
            else
                throw(SpecificationError(
                    "@optimize: unsupported sub-directive `$mname`."; context="@optimize"))
            end
        else
            throw(SpecificationError(
                "@optimize: unexpected statement `$st` (use @objective, @choose, @subject_to, @information).";
                context="@optimize"))
        end
    end

    recursive_ir = nothing
    if recursive_ex !== nothing
        discount_se, recursive_ir = _parse_recursive_ez_call(recursive_ex, discount_se)
    end

    discount_se === nothing && throw(SpecificationError(
        "@optimize requires `@objective discount=... flow=...` or `@objective recursive=EpsteinZin(...) flow=...`.";
        context="@optimize"))
    flow_se === nothing && throw(SpecificationError(
        "@optimize requires `@objective ... flow=...`."; context="@optimize"))
    isempty(choices) && throw(SpecificationError(
        "@optimize requires `@choose ...` with at least one choice variable."; context="@optimize"))

    return OptimizeIR(discount_se, flow_se, choices, cons; info=opt_info, recursive=recursive_ir)
end

function _lower_block_ast(bname::Symbol, body, mod)
    inputs = Symbol[]
    outputs = Symbol[]
    param_exprs = Any[]
    var_exprs = Any[]
    shock_exprs = Any[]
    corr_exprs = Any[]
    info_exprs = Any[]
    eqs = EquationIR[]
    cons = ConstraintIR[]
    ss_exprs = Pair{Symbol,SymExpr}[]
    cals = CalibrationTargetIR[]
    opt_ir = nothing

    for st in _unwrap_block_stmts(body)
        if st isa Expr && st.head === :macrocall
            mname = st.args[1]
            margs = Any[a for a in st.args[2:end] if !(a isa LineNumberNode)]
            if mname === Symbol("@inputs")
                append!(inputs, _extract_symbol_list(margs))
            elseif mname === Symbol("@outputs")
                append!(outputs, _extract_symbol_list(margs))
            elseif mname === Symbol("@parameters")
                for a in margs, pst in _unwrap_block_stmts(a)
                    append!(param_exprs, _parse_param_stmt(pst, mod))
                end
            elseif mname === Symbol("@variables")
                for a in margs, vst in _unwrap_block_stmts(a)
                    append!(var_exprs, _parse_var_stmt(vst, mod))
                end
            elseif mname === Symbol("@shocks")
                for a in margs, sst in _unwrap_block_stmts(a)
                    _parse_shock_stmt(sst, mod, shock_exprs, corr_exprs)
                end
            elseif mname === Symbol("@information")
                _parse_information_directive(margs, mod, info_exprs)
            elseif mname === Symbol("@equations")
                for a in margs, est in _unwrap_block_stmts(a)
                    push!(eqs, _parse_equation_stmt(est, length(eqs) + 1))
                end
            elseif mname === Symbol("@steady_state")
                ss_locals = Dict{Symbol,SymExpr}()
                for a in margs, sst in _unwrap_block_stmts(a)
                    parsed_ss = _parse_ss_stmt(sst, ss_locals)
                    parsed_ss !== nothing && push!(ss_exprs, parsed_ss)
                end
            elseif mname === Symbol("@calibrate")
                for a in margs, cst in _unwrap_block_stmts(a)
                    push!(cals, _parse_calibrate_stmt(cst))
                end
            elseif mname === Symbol("@constraints")
                for a in margs, cst in _unwrap_block_stmts(a)
                    push!(cons, _parse_constraint_stmt(cst, length(cons) + 1))
                end
            elseif mname === Symbol("@optimize")
                length(margs) == 1 || throw(SpecificationError(
                    "@optimize expects a `begin ... end` block."; context="@block/@model"))
                opt_ir === nothing || throw(SpecificationError(
                    "Only one @optimize block is allowed per @block / @model.";
                    context="@block/@model"))
                opt_ir = _parse_optimize_block(margs[1], mod, info_exprs)
            else
                throw(SpecificationError(
                    "Unknown directive `$mname` inside @block/@model `:$bname`.";
                    context="@block/@model"))
            end
        else
            throw(SpecificationError(
                "Unexpected top-level statement `$st` inside @block/@model `:$bname` " *
                "(use @parameters, @variables, @shocks, @information, @equations, @optimize, @steady_state, @calibrate, @constraints).";
                context="@block/@model"))
        end
    end

    blk_ir_ex = :($mod.BlockIR(
        $(QuoteNode(bname));
        inputs=$(QuoteNode(inputs)),
        outputs=$(QuoteNode(outputs)),
        parameters=$mod.ParameterDecl[$(param_exprs...)],
        variables=$mod.VariableDecl[$(var_exprs...)],
        shocks=$mod.ShockDecl[$(shock_exprs...)],
        information=$mod.InformationDecl[$(info_exprs...)],
        equations=$(QuoteNode(eqs)),
        constraints=$(QuoteNode(cons)),
        steady_state_exprs=$(QuoteNode(ss_exprs)),
        calibrations=$(QuoteNode(cals)),
        optimize=$(QuoteNode(opt_ir)),
    ))
    return blk_ir_ex, corr_exprs
end

# =============================================================================
# Public Macros: @block and @model
# =============================================================================

"""
    @block Name begin ... end
    @block begin ... end

Define a reusable, hygienic structural macroeconomic [`EquationBlock`](@ref)
backed by pure-data [`BlockIR`](@ref) with optional `@inputs` / `@outputs`
ports, `@parameters` (including `:=` derived parameters and domain bounds),
`@variables` (`@var x > 0 scale=:log`), `@shocks`, `@information`, `@equations`,
`@optimize`, `@steady_state`, `@calibrate`, and `@constraints`.
"""
macro block(name_or_body, maybe_body=nothing)
    mod = @__MODULE__
    if maybe_body === nothing
        bname = :block
        body = name_or_body
    else
        name_or_body isa Symbol || throw(SpecificationError(
            "@block name must be a Symbol, got `$name_or_body`."; context="@block"))
        bname = name_or_body
        body = maybe_body
    end
    blk_ir_ex, _ = _lower_block_ast(bname, body, mod)
    return :($mod.EquationBlock($blk_ir_ex))
end

"""
    @model Name begin ... end
    @model Name linear=true begin ... end
    @model begin ... end

Define and compile a standalone representative-agent [`Economy`](@ref) using
native Julia syntax with zero operator-precedence hacks.

Supports `@parameters` (free `α = 0.36 ∈ (0, 1)` and derived `r_ss := ...`),
`@variables` (`@var k > 0 scale=:log`), `@shocks` (`ε ~ Normal(0, σ)` and
`corr(ε1, ε2) = ρ`), `@information` (`Shannon`, `StickyInformation`,
`CognitiveDiscounting`, `NoisyChannel`, or multi-block shared capacity),
`@equations` (`:label => lhs = rhs` with `𝔼[...]` / `𝔼[... | t - k]` /
`𝔼[... | :info]`), `@optimize` (automatic symbolic FOCs + Bellman/LQG RI
lowering), `@steady_state`, `@calibrate`, and unified `@constraints`
(`:zlb => (i[t] >= 0) ⟂ :taylor`, box bounds with parameter expressions, and
nonlinear inequalities). Pass `linear=true` for pre-linearized deviation models
whose constant intercepts are preserved in `C`.
"""
macro model(args...)
    mod = @__MODULE__
    isempty(args) && throw(SpecificationError(
        "@model requires a `begin ... end` body."; context="@model"))
    body = args[end]
    mname = :model
    is_linear = false
    for a in args[1:end-1]
        if a isa Symbol
            mname = a
        elseif a isa Expr && a.head === :(=) && length(a.args) == 2 && a.args[1] === :linear
            val = a.args[2]
            val isa Bool || throw(SpecificationError(
                "@model `linear=...` option must be a Bool literal, got `$val`."; context="@model"))
            is_linear = val
        else
            throw(SpecificationError(
                "@model name must be a Symbol (with optional `linear=true`), got `$a`."; context="@model"))
        end
    end
    blk_ir_ex, corr_exprs = _lower_block_ast(mname, body, mod)
    meta_ex = is_linear ? :(Pair{Symbol,Any}[:linear => true]) : :(Pair{Symbol,Any}[])
    return :(let _blk = $mod.EquationBlock($blk_ir_ex)
        $mod.Economy(_blk;
            name=$(QuoteNode(mname)),
            shock_correlations=Tuple{Symbol,Symbol,Any}[$(corr_exprs...)],
            metadata=$meta_ex,
            compile_now=true,
        )
    end)
end
