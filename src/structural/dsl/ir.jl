# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Tier 1 pure-data multi-level intermediate representation (`EconomyIR`, `BlockIR`,
`AgentBlockIR`, `InformationDecl`, `ExpectationNode`, `SymExpr`) and programmatic
block constructors (`EquationBlock`, `AgentBlock`) for the v2.0 structural macro
compiler (`DSL-01`, #997).

All IR types are immutable, closure-free pure data structures so they serialize
losslessly in JLD2 v2 and compile deterministically with zero `Core.eval` or
`Base.invokelatest`.
"""

# =============================================================================
# ExpectationNode & SymExpr — Pure-Data Symbolic AST
# =============================================================================

"""
    ExpectationNode(info::Symbol=:full, vintage::Int=0, mode::Symbol=:default)

Pure-data metadata attached to an explicit expectation node `𝔼[...]` inside
[`SymExpr`](@ref).

# Fields
- `info::Symbol`: `:full` for full-information rational expectations, or the
  name of a declared [`InformationDecl`](@ref) (e.g. `:firms`).
- `vintage::Int`: information timing offset (`0` for date `t`, `-k` with `k ≥ 1`
  for lagged information sets `t - k`).
- `mode::Symbol`: `:default` (delegates to the channel's `noise` attribute),
  `:consensus`, or `:individual`.
"""
struct ExpectationNode
    info::Symbol
    vintage::Int
    mode::Symbol

    function ExpectationNode(info::Symbol=:full, vintage::Int=0, mode::Symbol=:default)
        vintage <= 0 || throw(SpecificationError(
            "ExpectationNode: vintage must be <= 0 (0 for t, -k for t-k), got $vintage.";
            context="ExpectationNode"))
        mode ∈ (:default, :consensus, :individual) || throw(SpecificationError(
            "ExpectationNode: mode must be :default, :consensus, or :individual, got :$mode.";
            context="ExpectationNode"))
        new(info, vintage, mode)
    end
end

"""
    SymExpr(kind::Symbol, val::Any, args::Vector{SymExpr})

Pure-data, immutable symbolic expression tree used across compiler passes,
symbolic FOC differentiation, and zero-`eval` `MacroEconometricModels.TapeKernel` lowering.

# Fields
- `kind::Symbol`: canonical node tag in `{:const, :var, :shock, :param, :ident, :ref, :call, :expect}`.
- `val::Any`: node payload (`Float64` for `:const`, `Tuple{Symbol,Int}` for `:var`/`:shock`/`:ref`, `Symbol` for `:param`/`:ident`/`:call`, or [`ExpectationNode`](@ref) for `:expect`).
- `args::Vector{SymExpr}`: child operand subexpressions (empty for leaf nodes, operator arguments for `:call`, `[inner]` for `:expect`).

# See Also
[`ExpectationNode`](@ref), `MacroEconometricModels.parse_symexpr`, `MacroEconometricModels.to_expr`, `MacroEconometricModels.sym_diff`
"""
struct SymExpr
    kind::Symbol
    val::Any
    args::Vector{SymExpr}
end

"""
    sym_const(x::Real) -> SymExpr

Construct a numeric constant [`SymExpr`](@ref) leaf node.

# Arguments
- `x::Real`: numeric literal converted to `Float64`.

# Returns
- `SymExpr`: `:const` expression node storing `Float64(x)`.

# See Also
[`SymExpr`](@ref), `MacroEconometricModels.sym_param`, `MacroEconometricModels.sym_call`
"""
sym_const(x::Real) = SymExpr(:const, Float64(x), SymExpr[])

"""
    sym_var(name::Symbol, offset::Int=0) -> SymExpr

Construct a resolved endogenous variable reference `name[t + offset]`.

# Arguments
- `name::Symbol`: declared endogenous variable identifier.
- `offset::Int=0`: integer time lead/lag offset relative to period `t` (`-1` for lag, `0` for contemporaneous, `+1` for lead).

# Returns
- `SymExpr`: `:var` expression node storing `(name, offset)`.

# See Also
[`SymExpr`](@ref), `MacroEconometricModels.sym_ref`, `MacroEconometricModels.sym_shock`
"""
sym_var(name::Symbol, offset::Int=0) = SymExpr(:var, (name, offset), SymExpr[])

"""
    sym_shock(name::Symbol, offset::Int=0) -> SymExpr

Construct a resolved exogenous shock reference `name[t + offset]`.

# Arguments
- `name::Symbol`: declared exogenous shock identifier.
- `offset::Int=0`: integer time offset relative to period `t`.

# Returns
- `SymExpr`: `:shock` expression node storing `(name, offset)`.

# See Also
[`SymExpr`](@ref), `MacroEconometricModels.sym_var`, [`ShockDecl`](@ref)
"""
sym_shock(name::Symbol, offset::Int=0) = SymExpr(:shock, (name, offset), SymExpr[])

"""
    sym_param(name::Symbol) -> SymExpr

Construct a resolved parameter reference [`SymExpr`](@ref).

# Arguments
- `name::Symbol`: declared free or derived parameter identifier.

# Returns
- `SymExpr`: `:param` expression node storing `name`.

# See Also
[`SymExpr`](@ref), [`ParameterDecl`](@ref), `MacroEconometricModels.sym_ident`
"""
sym_param(name::Symbol) = SymExpr(:param, name, SymExpr[])

"""
    sym_ident(name::Symbol) -> SymExpr

Construct an unresolved bare identifier [`SymExpr`](@ref) prior to scope
resolution in `MacroEconometricModels.ScopePortCheckPass`.

# Arguments
- `name::Symbol`: bare identifier symbol.

# Returns
- `SymExpr`: `:ident` expression node storing `name`.

# See Also
[`SymExpr`](@ref), `MacroEconometricModels.sym_param`, `MacroEconometricModels.ScopePortCheckPass`
"""
sym_ident(name::Symbol) = SymExpr(:ident, name, SymExpr[])

"""
    sym_ref(name::Symbol, offset::Int=0) -> SymExpr

Construct an unresolved time-indexed variable or shock reference
`name[t + offset]` prior to `MacroEconometricModels.ScopePortCheckPass`.

# Arguments
- `name::Symbol`: referenced variable or shock identifier.
- `offset::Int=0`: integer time lead/lag offset relative to period `t`.

# Returns
- `SymExpr`: `:ref` expression node storing `(name, offset)`.

# See Also
[`SymExpr`](@ref), `MacroEconometricModels.sym_var`, `MacroEconometricModels.sym_shock`
"""
sym_ref(name::Symbol, offset::Int=0) = SymExpr(:ref, (name, offset), SymExpr[])

"""
    sym_call(op::Symbol, args::SymExpr...) -> SymExpr
    sym_call(op::Symbol, args::Vector{SymExpr}) -> SymExpr

Construct a pure mathematical function or operator call node in [`SymExpr`](@ref).

# Arguments
- `op::Symbol`: operator or elementary function symbol (e.g., `:+`, `:-`, `:*`, `:/`, `:^`, `:exp`, `:log`).
- `args`: one or more child [`SymExpr`](@ref) operands (passed variadically or as a `Vector{SymExpr}`).

# Returns
- `SymExpr`: `:call` expression node applying `op` to `args`.

# See Also
[`SymExpr`](@ref), `MacroEconometricModels.sym_const`, `MacroEconometricModels.sym_diff`
"""
sym_call(op::Symbol, args::SymExpr...) = SymExpr(:call, op, SymExpr[args...])
sym_call(op::Symbol, args::Vector{SymExpr}) = SymExpr(:call, op, args)

"""
    sym_expect(inner::SymExpr; info::Symbol=:full, vintage::Int=0, mode::Symbol=:default) -> SymExpr
    sym_expect(inner::SymExpr, node::ExpectationNode) -> SymExpr

Construct an explicit conditional expectation node ``\\mathbb{E}[\\text{inner} \\mid \\cdot]``
in [`SymExpr`](@ref).

# Arguments
- `inner::SymExpr`: symbolic expression inside the expectation operator.
- `node::ExpectationNode`: preconstructed [`ExpectationNode`](@ref) metadata (for the two-argument method).

# Keyword Arguments
- `info::Symbol=:full`: information structure name (`:full` for full-information rational expectations, or a declared [`InformationDecl`](@ref) name).
- `vintage::Int=0`: conditioning information timing offset (`<= 0`; `0` for date `t`, `-k` for lagged information set `t - k`).
- `mode::Symbol=:default`: expectation aggregation mode (`:default`, `:consensus`, or `:individual`).

# Returns
- `SymExpr`: `:expect` expression node wrapping `inner`.

# Throws
- `SpecificationError`: if `vintage > 0` or `mode` is not in `(:default, :consensus, :individual)`.

# See Also
[`ExpectationNode`](@ref), `MacroEconometricModels.ExpectationLiftPass`, [`InformationDecl`](@ref)
"""
sym_expect(inner::SymExpr; info::Symbol=:full, vintage::Int=0, mode::Symbol=:default) =
    SymExpr(:expect, ExpectationNode(info, vintage, mode), SymExpr[inner])
sym_expect(inner::SymExpr, node::ExpectationNode) =
    SymExpr(:expect, node, SymExpr[inner])

function Base.:(==)(a::SymExpr, b::SymExpr)
    a.kind === b.kind || return false
    a.val == b.val || return false
    length(a.args) == length(b.args) || return false
    @inbounds for i in eachindex(a.args)
        a.args[i] == b.args[i] || return false
    end
    return true
end

function Base.hash(a::SymExpr, h::UInt)
    h = hash(a.kind, hash(:SymExpr, h))
    h = hash(a.val, h)
    for c in a.args
        h = hash(c, h)
    end
    return h
end

# Ergonomic arithmetic overloading for programmatic SymExpr construction
Base.:+(a::SymExpr, b::SymExpr) = sym_call(:+, a, b)
Base.:+(a::SymExpr, b::Real)    = sym_call(:+, a, sym_const(b))
Base.:+(a::Real, b::SymExpr)    = sym_call(:+, sym_const(a), b)
Base.:+(a::SymExpr)             = a
Base.:-(a::SymExpr, b::SymExpr) = sym_call(:-, a, b)
Base.:-(a::SymExpr, b::Real)    = sym_call(:-, a, sym_const(b))
Base.:-(a::Real, b::SymExpr)    = sym_call(:-, sym_const(a), b)
Base.:-(a::SymExpr)             = sym_call(:-, a)
Base.:*(a::SymExpr, b::SymExpr) = sym_call(:*, a, b)
Base.:*(a::SymExpr, b::Real)    = sym_call(:*, a, sym_const(b))
Base.:*(a::Real, b::SymExpr)    = sym_call(:*, sym_const(a), b)
Base.:/(a::SymExpr, b::SymExpr) = sym_call(:/, a, b)
Base.:/(a::SymExpr, b::Real)    = sym_call(:/, a, sym_const(b))
Base.:/(a::Real, b::SymExpr)    = sym_call(:/, sym_const(a), b)
Base.:^(a::SymExpr, b::SymExpr) = sym_call(:^, a, b)
Base.:^(a::SymExpr, b::Real)    = sym_call(:^, a, sym_const(b))
Base.:^(a::Real, b::SymExpr)    = sym_call(:^, sym_const(a), b)
Base.:^(a::SymExpr, b::Integer) = sym_call(:^, a, sym_const(b))
Base.exp(a::SymExpr)            = sym_call(:exp, a)
Base.log(a::SymExpr)            = sym_call(:log, a)
Base.sqrt(a::SymExpr)           = sym_call(:sqrt, a)
Base.abs(a::SymExpr)            = sym_call(:abs, a)

# =============================================================================
# SymExpr <-> Julia Expr Conversion (Including Exact 𝔼[...] AST Unwrapping)
# =============================================================================

function _parse_dsl_time_index(ex)
    ex === :t && return 0
    if ex isa Expr && ex.head === :call && length(ex.args) == 3
        op = ex.args[1]
        if op === :+ && ex.args[2] === :t && ex.args[3] isa Integer
            return Int(ex.args[3])
        elseif op === :- && ex.args[2] === :t && ex.args[3] isa Integer
            return -Int(ex.args[3])
        elseif op === :+ && ex.args[3] === :t && ex.args[2] isa Integer
            return Int(ex.args[2])
        end
    end
    throw(SpecificationError(
        "Invalid time index `$ex`: expected `t`, `t + k`, or `t - k` with integer `k`.";
        context="parse_symexpr"))
end

function _split_expectation_bar(arg)
    # Julia parses `expr | t - k` with equal precedence for `|` and `-` (left-assoc):
    #   Expr(:call, :-, Expr(:call, :|, expr, :t), k)
    if arg isa Expr && arg.head === :call && length(arg.args) == 3 &&
       (arg.args[1] === :- || arg.args[1] === :+) &&
       arg.args[2] isa Expr && arg.args[2].head === :call &&
       length(arg.args[2].args) == 3 && arg.args[2].args[1] === :| &&
       arg.args[2].args[3] === :t && arg.args[3] isa Integer
        lhs = arg.args[2].args[2]
        rhs = Expr(:call, arg.args[1], :t, arg.args[3])
        return lhs, rhs
    elseif arg isa Expr && arg.head === :call && length(arg.args) == 3 && arg.args[1] === :|
        return arg.args[2], arg.args[3]
    end
    return arg, nothing
end

function _parse_expectation_ref(ex::Expr)
    length(ex.args) >= 2 || throw(SpecificationError(
        "Empty expectation `𝔼[]` is not allowed.";
        context="parse_symexpr"))

    inner_raw, bar_rhs = _split_expectation_bar(ex.args[2])
    info = :full
    vintage = 0
    mode = :default
    has_vintage = false
    has_mode = false

    if bar_rhs !== nothing
        if bar_rhs isa QuoteNode && bar_rhs.value isa Symbol
            sym = bar_rhs.value
            if sym ∈ (:consensus, :individual, :default)
                mode = sym
                has_mode = true
            else
                info = sym
            end
        elseif bar_rhs === :t || (bar_rhs isa Expr && bar_rhs.head === :call &&
                                  length(bar_rhs.args) == 3 && bar_rhs.args[1] ∈ (:+, :-))
            vintage = _parse_dsl_time_index(bar_rhs)
            has_vintage = true
        elseif bar_rhs isa Expr && bar_rhs.head === :ref && length(bar_rhs.args) == 2 &&
               bar_rhs.args[1] isa Symbol
            info = bar_rhs.args[1]::Symbol
            vintage = _parse_dsl_time_index(bar_rhs.args[2])
            has_vintage = true
        else
            throw(SpecificationError(
                "Invalid conditioning expression `$bar_rhs` in `𝔼[... | ...]`.";
                context="parse_symexpr"))
        end
    end

    # Optional comma-separated trailing qualifiers: `t - k`, `:individual`, `:consensus`
    for extra in ex.args[3:end]
        if extra isa QuoteNode && extra.value isa Symbol
            sym = extra.value
            if sym ∈ (:default, :consensus, :individual)
                has_mode && throw(SpecificationError(
                    "Duplicate expectation mode qualifier `:$sym` in `$ex`.";
                    context="parse_symexpr"))
                mode = sym
                has_mode = true
            else
                throw(SpecificationError(
                    "Unknown expectation qualifier `:$sym` in `$ex`; expected `:consensus`, `:individual`, or `:default`.";
                    context="parse_symexpr"))
            end
        elseif extra === :t || (extra isa Expr && extra.head === :call &&
                                length(extra.args) == 3 && extra.args[1] ∈ (:+, :-))
            has_vintage && throw(SpecificationError(
                "Duplicate time vintage qualifier `$extra` in `$ex`.";
                context="parse_symexpr"))
            vintage = _parse_dsl_time_index(extra)
            has_vintage = true
        else
            throw(SpecificationError(
                "Invalid trailing argument `$extra` in expectation `$ex`.";
                context="parse_symexpr"))
        end
    end

    vintage <= 0 || throw(SpecificationError(
        "Expectation conditioning vintage must be <= 0 (found `t + $vintage` in `$ex`).";
        context="parse_symexpr"))

    inner = parse_symexpr(inner_raw)
    return sym_expect(inner, ExpectationNode(info, vintage, mode))
end

"""
    parse_symexpr(ex) -> SymExpr

Parse a Julia expression (or numeric literal / `Symbol` / existing `SymExpr`)
into a canonical pure-data [`SymExpr`](@ref).

Recognizes ONLY `𝔼[...]` (`\\bbE`) as the explicit expectation operator; ASCII
`E[t]` is parsed as an ordinary variable reference `:E`.
"""
function parse_symexpr(ex)
    ex isa SymExpr && return ex
    ex isa Real && return sym_const(ex)
    ex isa Symbol && return sym_ident(ex)
    ex isa Expr || throw(SpecificationError(
        "Unsupported expression `$ex` of type $(typeof(ex)) in parse_symexpr.";
        context="parse_symexpr"))

    if ex.head === :block
        stmts = [a for a in ex.args if !(a isa LineNumberNode)]
        length(stmts) == 1 || throw(SpecificationError(
            "Expected single expression inside block, got $(length(stmts)) statements.";
            context="parse_symexpr"))
        return parse_symexpr(stmts[1])
    elseif ex.head === :ref
        length(ex.args) >= 2 || throw(SpecificationError(
            "Malformed indexing expression `$ex`.";
            context="parse_symexpr"))
        head_sym = ex.args[1]
        if head_sym === :𝔼
            return _parse_expectation_ref(ex)
        end
        head_sym isa Symbol || throw(SpecificationError(
            "Expected variable symbol in indexing expression `$ex`.";
            context="parse_symexpr"))
        length(ex.args) == 2 || throw(SpecificationError(
            "Variable reference `$ex` expects a single time index (e.g. `$(head_sym)[t]`).";
            context="parse_symexpr"))
        offset = _parse_dsl_time_index(ex.args[2])
        return sym_ref(head_sym, offset)
    elseif ex.head === :call
        op = ex.args[1]
        op isa Symbol || throw(SpecificationError(
            "Unsupported call target `$op` in `$ex`.";
            context="parse_symexpr"))
        raw_args = ex.args[2:end]
        if op === :+ && length(raw_args) == 1
            return parse_symexpr(raw_args[1])
        end
        parsed = SymExpr[parse_symexpr(a) for a in raw_args]
        # Left-fold n-ary + and * into binary nodes for uniform differentiation & CSE
        if (op === :+ || op === :*) && length(parsed) > 2
            acc = sym_call(op, parsed[1], parsed[2])
            for i in 3:length(parsed)
                acc = sym_call(op, acc, parsed[i])
            end
            return acc
        end
        return sym_call(op, parsed)
    elseif ex.head === :comparison
        # Handle simple binary comparison if Julia produces :comparison
        length(ex.args) == 3 || throw(SpecificationError(
            "Chained comparisons `$ex` are not supported in SymExpr.";
            context="parse_symexpr"))
        return sym_call(ex.args[2]::Symbol, parse_symexpr(ex.args[1]), parse_symexpr(ex.args[3]))
    end

    throw(SpecificationError(
        "Unsupported expression head `:$(ex.head)` in `$ex`.";
        context="parse_symexpr"))
end

function _offset_to_expr(offset::Int)
    offset == 0 && return :t
    return offset > 0 ? Expr(:call, :+, :t, offset) : Expr(:call, :-, :t, -offset)
end

"""
    to_expr(se::SymExpr) -> Any

Convert a pure-data [`SymExpr`](@ref) back into a standard Julia expression
(`Float64`, `Symbol`, or `Expr`) for display, inspection, or round-trip parsing.

# Arguments
- `se::SymExpr`: symbolic expression tree to render.

# Returns
- `Any`: equivalent Julia literal, symbol, or AST `Expr`.

# Throws
- `SpecificationError`: if `se.kind` is not a recognized canonical node kind.

# See Also
[`SymExpr`](@ref), `MacroEconometricModels.parse_symexpr`
"""
function to_expr(se::SymExpr)
    k = se.kind
    if k === :const
        return se.val::Float64
    elseif k === :param || k === :ident
        return se.val::Symbol
    elseif k === :var || k === :shock || k === :ref
        name, offset = se.val::Tuple{Symbol,Int}
        return Expr(:ref, name, _offset_to_expr(offset))
    elseif k === :call
        op = se.val::Symbol
        return Expr(:call, op, (to_expr(a) for a in se.args)...)
    elseif k === :expect
        node = se.val::ExpectationNode
        inner_ex = to_expr(se.args[1])
        if node.info === :full && node.vintage == 0 && node.mode === :default
            return Expr(:ref, :𝔼, inner_ex)
        elseif node.info === :full && node.mode === :default
            return Expr(:ref, :𝔼, Expr(:call, :|, inner_ex, _offset_to_expr(node.vintage)))
        else
            bar_ex = Expr(:call, :|, inner_ex, QuoteNode(node.info))
            ref_args = Any[:𝔼, bar_ex]
            node.vintage < 0 && push!(ref_args, _offset_to_expr(node.vintage))
            node.mode !== :default && push!(ref_args, QuoteNode(node.mode))
            return Expr(:ref, ref_args...)
        end
    end
    throw(SpecificationError("Unknown SymExpr kind `:$k`."; context="to_expr"))
end

Base.show(io::IO, se::SymExpr) = print(io, to_expr(se))

# =============================================================================
# Pure-Data IR Declaration Structs
# =============================================================================

"""
    ParameterDecl

Pure-data parameter declaration inside [`BlockIR`](@ref) / [`EconomyIR`](@ref).

Supports free parameters (`derived_expr === nothing`) and derived DAG parameters
(`derived_expr isa SymExpr`, e.g., `r_ss := 1 / β - 1 + δ`).

# Fields
- `name::Symbol`: parameter identifier.
- `value::Float64`: baseline numerical value (`NaN` for purely derived parameters prior to evaluation).
- `bounds::Tuple{Float64,Float64}`: lower and upper admissibility bounds `(lb, ub)` with `lb <= ub`.
- `derived_expr::Union{Nothing,SymExpr}`: symbolic defining expression for derived parameters (`nothing` for free parameters).
- `role::Symbol`: parameter role in `{:free, :derived, :calibrated, :information, :shock}`.
- `description::String`: optional human-readable description.

# See Also
[`ParameterPartition`](@ref), [`BlockIR`](@ref), [`EconomyIR`](@ref)
"""
struct ParameterDecl
    name::Symbol
    value::Float64
    bounds::Tuple{Float64,Float64}
    derived_expr::Union{Nothing,SymExpr}
    role::Symbol
    description::String

    function ParameterDecl(
        name::Symbol,
        value::Real=NaN;
        bounds::Tuple{Real,Real}=(-Inf, Inf),
        derived_expr::Union{Nothing,SymExpr}=nothing,
        role::Symbol=(derived_expr === nothing ? :free : :derived),
        description::AbstractString="",
    )
        lb, ub = Float64(bounds[1]), Float64(bounds[2])
        lb <= ub || throw(ArgumentError(
            "ParameterDecl `:$name`: lower bound $lb exceeds upper bound $ub."))
        role ∈ (:free, :derived, :calibrated, :information, :shock) || throw(ArgumentError(
            "ParameterDecl `:$name`: invalid role `:$role`."))
        val = Float64(value)
        if derived_expr === nothing && !isnan(val) &&
           ((isfinite(lb) && val < lb) || (isfinite(ub) && val > ub))
            throw(SpecificationError(
                "ParameterDecl `:$name`: default value $val lies outside declared bounds ($lb, $ub).";
                context="@parameters"))
        end
        new(name, val, (lb, ub), derived_expr, role, String(description))
    end
end

function Base.:(==)(a::ParameterDecl, b::ParameterDecl)
    val_eq = (isnan(a.value) && isnan(b.value)) || (a.value == b.value)
    return a.name === b.name && val_eq && a.bounds == b.bounds &&
           a.derived_expr == b.derived_expr && a.role === b.role &&
           a.description == b.description
end

"""
    VariableDecl

Pure-data endogenous variable declaration inside [`BlockIR`](@ref) /
[`EconomyIR`](@ref).

Set `scale = :log` for automatic log-level substitution
``x_t \\mapsto \\exp(\\tilde{x}_t)`` during `MacroEconometricModels.LogScaleTransformPass`.

# Fields
- `name::Symbol`: endogenous variable identifier.
- `bounds::Tuple{Float64,Float64}`: lower and upper domain bounds `(lb, ub)` with `lb <= ub`.
- `scale::Symbol`: variable representation (`:level` or `:log`).
- `init::Float64`: optional steady-state initial guess (`NaN` if unspecified).
- `auxiliary::Bool`: `true` for compiler-generated auxiliary lag/lead/expectation variables.
- `description::String`: optional human-readable description.

# See Also
`MacroEconometricModels.LogScaleTransformPass`, [`BlockIR`](@ref), [`EconomyIR`](@ref)
"""
struct VariableDecl
    name::Symbol
    bounds::Tuple{Float64,Float64}
    scale::Symbol
    init::Float64
    auxiliary::Bool
    description::String

    function VariableDecl(
        name::Symbol;
        bounds::Tuple{Real,Real}=(-Inf, Inf),
        scale::Symbol=:level,
        init::Real=NaN,
        auxiliary::Bool=false,
        description::AbstractString="",
    )
        lb, ub = Float64(bounds[1]), Float64(bounds[2])
        lb <= ub || throw(ArgumentError(
            "VariableDecl `:$name`: lower bound $lb exceeds upper bound $ub."))
        scale ∈ (:level, :log) || throw(ArgumentError(
            "VariableDecl `:$name`: `scale` must be `:level` or `:log`, got `:$scale`."))
        new(name, (lb, ub), scale, Float64(init), auxiliary, String(description))
    end
end

function Base.:(==)(a::VariableDecl, b::VariableDecl)
    init_eq = (isnan(a.init) && isnan(b.init)) || (a.init == b.init)
    return a.name === b.name && a.bounds == b.bounds && a.scale === b.scale &&
           init_eq && a.auxiliary == b.auxiliary && a.description == b.description
end

"""
    ShockDecl

Pure-data exogenous shock declaration inside [`BlockIR`](@ref) /
[`EconomyIR`](@ref) with literal or parameter-linked standard deviation and
distribution tag.

# Fields
- `name::Symbol`: exogenous shock identifier.
- `std::Float64`: baseline non-negative shock standard deviation.
- `distribution::Symbol`: shock distribution tag (e.g., `:Normal`).
- `std_param::Union{Nothing,Symbol}`: optional parameter symbol dynamically supplying the shock standard deviation (`nothing` when fixed to `std`).
- `description::String`: optional human-readable description.

# See Also
[`shock_covariance`](@ref), [`BlockIR`](@ref), [`EconomyIR`](@ref)
"""
struct ShockDecl
    name::Symbol
    std::Float64
    distribution::Symbol
    std_param::Union{Nothing,Symbol}
    description::String

    function ShockDecl(
        name::Symbol;
        std::Real=1.0,
        distribution::Symbol=:Normal,
        std_param::Union{Nothing,Symbol}=nothing,
        description::AbstractString="",
    )
        s = Float64(std)
        (!isnan(s) && s >= 0.0) || throw(ArgumentError(
            "ShockDecl `:$name`: `std` must be non-negative, got $std."))
        new(name, s, distribution, std_param, String(description))
    end
end

"""
    InformationDecl
    InformationDecl(name::Symbol, structure::AbstractInformationStructure; param_bindings=Pair{Symbol,SymExpr}[], noise=information_noise(structure), discount=nothing, blocks=Pair{Symbol,SymExpr}[])
    InformationDecl(name::Symbol, kind::Symbol; structure=nothing, param_bindings=Pair{Symbol,SymExpr}[], noise=..., discount=nothing, blocks=Pair{Symbol,SymExpr}[])

Pure-data declaration of an agent or block information structure inside
[`BlockIR`](@ref) / [`EconomyIR`](@ref).

Stores a concrete [`AbstractInformationStructure`](@ref) (`structure`) and/or
symbolic parameter bindings (`param_bindings`, e.g., `:capacity => sym_param(:κ)`)
so estimation pipelines can update information friction parameters dynamically
without recompiling the IR and classify them strictly into `θ_dyn`.

# Fields
- `name::Symbol`: unique information-set identifier referenced by `𝔼[... | :name]`.
- `kind::Symbol`: information structure tag (`:full`, `:shannon`, `:sticky`, `:cognitive`, `:noisy`, or `:custom`).
- `structure::Union{Nothing,AbstractInformationStructure}`: concrete information structure instance when constructed directly (`nothing` for purely symbolic declarations).
- `param_bindings::Vector{Pair{Symbol,SymExpr}}`: symbolic bindings from channel attributes to model parameters or expressions.
- `noise::Symbol`: noise correlation convention (`:common` or `:idiosyncratic`).
- `discount::Union{Nothing,SymExpr}`: optional symbolic discount factor expression for dynamic rational inattention problems.
- `blocks::Vector{Pair{Symbol,SymExpr}}`: optional multi-block attention weight specifications pairing block names with symbolic weights.

# Keyword Arguments
- `structure::Union{Nothing,AbstractInformationStructure}=nothing`: optional concrete information structure when constructing from `kind::Symbol`.
- `param_bindings::Vector{Pair{Symbol,SymExpr}}=Pair{Symbol,SymExpr}[]`: symbolic parameter bindings for dynamic updates.
- `noise::Symbol=information_noise(structure)`: noise mode (`:common` or `:idiosyncratic`; defaults to `:common` when `structure === nothing`).
- `discount::Union{Nothing,SymExpr}=nothing`: optional symbolic discount factor for LQG rational inattention.
- `blocks::Vector{Pair{Symbol,SymExpr}}=Pair{Symbol,SymExpr}[]`: optional multi-block attention allocation weights.

# See Also
[`ExpectationNode`](@ref), `MacroEconometricModels.ExpectationLiftPass`, [`HasInformationFriction`](@ref)
"""
struct InformationDecl
    name::Symbol
    kind::Symbol
    structure::Union{Nothing,AbstractInformationStructure}
    param_bindings::Vector{Pair{Symbol,SymExpr}}
    noise::Symbol
    discount::Union{Nothing,SymExpr}
    blocks::Vector{Pair{Symbol,SymExpr}}

    function InformationDecl(
        name::Symbol,
        kind::Symbol,
        structure::Union{Nothing,AbstractInformationStructure},
        param_bindings::Vector{Pair{Symbol,SymExpr}},
        noise::Symbol,
        discount::Union{Nothing,SymExpr},
        blocks::Vector{Pair{Symbol,SymExpr}},
    )
        noise ∈ (:common, :idiosyncratic) || throw(ArgumentError(
            "InformationDecl `:$name`: `noise` must be `:common` or `:idiosyncratic`, got `:$noise`."))
        new(name, kind, structure, param_bindings, noise, discount, blocks)
    end
end

_info_kind(::FullInformation)               = :full
_info_kind(::Shannon)                       = :shannon
_info_kind(::StickyInformation)             = :sticky
_info_kind(::CognitiveDiscounting)          = :cognitive
_info_kind(::NoisyChannel)                  = :noisy
_info_kind(::AbstractInformationStructure)  = :custom

function InformationDecl(
    name::Symbol,
    structure::AbstractInformationStructure;
    param_bindings::Vector{Pair{Symbol,SymExpr}}=Pair{Symbol,SymExpr}[],
    noise::Symbol=information_noise(structure),
    discount::Union{Nothing,SymExpr}=nothing,
    blocks::Vector{Pair{Symbol,SymExpr}}=Pair{Symbol,SymExpr}[],
)
    return InformationDecl(name, _info_kind(structure), structure, param_bindings,
                           noise, discount, blocks)
end

function InformationDecl(
    name::Symbol,
    kind::Symbol;
    structure::Union{Nothing,AbstractInformationStructure}=nothing,
    param_bindings::Vector{Pair{Symbol,SymExpr}}=Pair{Symbol,SymExpr}[],
    noise::Symbol=(structure === nothing ? :common : information_noise(structure)),
    discount::Union{Nothing,SymExpr}=nothing,
    blocks::Vector{Pair{Symbol,SymExpr}}=Pair{Symbol,SymExpr}[],
)
    return InformationDecl(name, kind, structure, param_bindings, noise, discount, blocks)
end

function Base.:(==)(a::InformationDecl, b::InformationDecl)
    return a.name === b.name && a.kind === b.kind && a.structure == b.structure &&
           a.param_bindings == b.param_bindings && a.noise === b.noise &&
           a.discount == b.discount && a.blocks == b.blocks
end

"""
    EquationIR

Pure-data structural equation ``\\text{lhs} = \\text{rhs}`` inside
[`BlockIR`](@ref) with a stable label, optional defined variable, auxiliary
flag, and optional alternate regime specifications.

# Fields
- `label::Symbol`: stable equation identifier used in diagnostics and complementarity targeting.
- `lhs::SymExpr`: left-hand-side symbolic expression.
- `rhs::SymExpr`: right-hand-side symbolic expression.
- `defines::Union{Nothing,Symbol}`: optional contemporaneous variable symbol explicitly defined by the equation (`nothing` if implicit).
- `auxiliary::Bool`: `true` if synthesized by a compiler pass (e.g., lag/lead augmentation or expectation lifting).
- `regimes::Vector{Pair{Symbol,Tuple{SymExpr,SymExpr}}}`: optional alternate regime `(lhs, rhs)` pairs keyed by regime name.

# See Also
[`SymExpr`](@ref), [`BlockIR`](@ref), [`ConstraintIR`](@ref)
"""
struct EquationIR
    label::Symbol
    lhs::SymExpr
    rhs::SymExpr
    defines::Union{Nothing,Symbol}
    auxiliary::Bool
    regimes::Vector{Pair{Symbol,Tuple{SymExpr,SymExpr}}}

    function EquationIR(
        label::Symbol,
        lhs::SymExpr,
        rhs::SymExpr;
        defines::Union{Nothing,Symbol}=nothing,
        auxiliary::Bool=false,
        regimes::Vector{Pair{Symbol,Tuple{SymExpr,SymExpr}}}=Pair{Symbol,Tuple{SymExpr,SymExpr}}[],
    )
        new(label, lhs, rhs, defines, auxiliary, regimes)
    end
end

"""
    residual_expr(eq::EquationIR) -> SymExpr

Return the residual expression `lhs - rhs` of `eq`.
"""
residual_expr(eq::EquationIR) = sym_call(:-, eq.lhs, eq.rhs)

function Base.:(==)(a::EquationIR, b::EquationIR)
    return a.label === b.label && a.lhs == b.lhs && a.rhs == b.rhs &&
           a.defines === b.defines && a.auxiliary == b.auxiliary &&
           a.regimes == b.regimes
end

"""
    ConstraintIR

Pure-data unified constraint representation supporting box bounds (`:box`),
nonlinear inequalities (`:inequality`), equalities (`:equality`), and named
complementarity conditions (`:complementarity`, pairing `lhs op rhs` with
`target_eq`).

# Fields
- `label::Symbol`: unique constraint identifier.
- `kind::Symbol`: constraint category in `{:box, :inequality, :complementarity, :equality}`.
- `lhs::SymExpr`: left-hand-side symbolic expression.
- `op::Symbol`: relational operator in `{:<=, :>=, :(==)}`.
- `rhs::SymExpr`: right-hand-side symbolic expression.
- `target_eq::Union{Nothing,Symbol}`: label of the structural equation relaxed when a `:complementarity` constraint binds (`nothing` otherwise).

# See Also
[`EquationIR`](@ref), [`BlockIR`](@ref), [`EconomyIR`](@ref)
"""
struct ConstraintIR
    label::Symbol
    kind::Symbol
    lhs::SymExpr
    op::Symbol
    rhs::SymExpr
    target_eq::Union{Nothing,Symbol}

    function ConstraintIR(
        label::Symbol,
        kind::Symbol,
        lhs::SymExpr,
        op::Symbol,
        rhs::SymExpr;
        target_eq::Union{Nothing,Symbol}=nothing,
    )
        kind ∈ (:box, :inequality, :complementarity, :equality) || throw(ArgumentError(
            "ConstraintIR `:$label`: invalid kind `:$kind`."))
        op ∈ (:<=, :>=, :(==)) || throw(ArgumentError(
            "ConstraintIR `:$label`: invalid operator `:$op`."))
        new(label, kind, lhs, op, rhs, target_eq)
    end
end

function Base.:(==)(a::ConstraintIR, b::ConstraintIR)
    return a.label === b.label && a.kind === b.kind && a.lhs == b.lhs &&
           a.op === b.op && a.rhs == b.rhs && a.target_eq === b.target_eq
end

"""
    CalibrationTargetIR(expr::SymExpr, param::Symbol)

Pure-data steady-state calibration target solving `expr == 0` for `param`
during [`steady_state`](@ref).

# Fields
- `expr::SymExpr`: symbolic residual expression evaluated at steady state.
- `param::Symbol`: parameter identifier solved jointly with steady-state variables to zero `expr`.

# See Also
[`ParameterDecl`](@ref), [`steady_state`](@ref), [`EconomyIR`](@ref)
"""
struct CalibrationTargetIR
    expr::SymExpr
    param::Symbol
end

Base.:(==)(a::CalibrationTargetIR, b::CalibrationTargetIR) =
    a.expr == b.expr && a.param === b.param

"""
    EpsteinZin{T<:AbstractFloat}
    EpsteinZin(beta, gamma, psi; value=nothing, ce=nothing)
    EpsteinZin(; beta=0.99, gamma=10.0, psi=1.5, value=nothing, ce=nothing)

Recursive Epstein–Zin–Weil utility descriptor for `@optimize` objectives and
structural model configuration.

Represents the recursive aggregator

```math
V_t = \\Big[(1-\\beta)\\, u_t^{1-1/\\psi} + \\beta\\, \\mu_t(V_{t+1})^{1-1/\\psi}\\Big]^{\\frac{1}{1-1/\\psi}},
\\qquad
\\mu_t(V_{t+1}) = \\big(\\mathbb{E}_t[V_{t+1}^{1-\\gamma}]\\big)^{\\frac{1}{1-\\gamma}}
```

with smooth limits as ``\\psi \\to 1`` and ``\\gamma \\to 1`` lowered into
overflow-free log-normalized certainty-equivalent equations.

# Fields
- `beta::T`: subjective discount factor in ``(0, 1)``.
- `gamma::T`: coefficient of relative risk aversion (``> 0``).
- `psi::T`: elasticity of intertemporal substitution (``> 0``).
- `value_var::Union{Nothing,Symbol}`: optional user variable bound to recursive value ``V_t`` (set via constructor keyword `value=nothing`).
- `ce_var::Union{Nothing,Symbol}`: optional user variable bound to certainty equivalent ``\\mu_t`` (set via constructor keyword `ce=nothing`).

# Keyword Arguments
- `beta::Real=0.99`: subjective discount factor in ``(0, 1)``.
- `gamma::Real=10.0`: relative risk aversion parameter (``> 0``).
- `psi::Real=1.5`: elasticity of intertemporal substitution (``> 0``).
- `value::Union{Nothing,Symbol}=nothing`: optional variable name bound to ``V_t``.
- `ce::Union{Nothing,Symbol}=nothing`: optional variable name bound to ``\\mu_t``.

# See Also
[`EpsteinZinIR`](@ref), [`OptimizeIR`](@ref), `MacroEconometricModels.OptimizeFOCPass`
"""
struct EpsteinZin{T<:AbstractFloat}
    beta::T
    gamma::T
    psi::T
    value_var::Union{Nothing,Symbol}
    ce_var::Union{Nothing,Symbol}

    function EpsteinZin{T}(
        beta::T,
        gamma::T,
        psi::T,
        value_var::Union{Nothing,Symbol},
        ce_var::Union{Nothing,Symbol},
    ) where {T<:AbstractFloat}
        (isfinite(beta) && zero(T) < beta < one(T)) || throw(ArgumentError(
            "EpsteinZin: `beta` must lie in (0, 1), got $beta."))
        (isfinite(gamma) && gamma > zero(T)) || throw(ArgumentError(
            "EpsteinZin: `gamma` must be strictly positive, got $gamma."))
        (isfinite(psi) && psi > zero(T)) || throw(ArgumentError(
            "EpsteinZin: `psi` must be strictly positive, got $psi."))
        new{T}(beta, gamma, psi, value_var, ce_var)
    end
end

EpsteinZin(beta::T, gamma::T, psi::T, value_var::Union{Nothing,Symbol},
           ce_var::Union{Nothing,Symbol}) where {T<:AbstractFloat} =
    EpsteinZin{T}(beta, gamma, psi, value_var, ce_var)

function EpsteinZin(
    beta::Real,
    gamma::Real,
    psi::Real;
    value::Union{Nothing,Symbol}=nothing,
    ce::Union{Nothing,Symbol}=nothing,
)
    T = float(promote_type(typeof(beta), typeof(gamma), typeof(psi)))
    return EpsteinZin{T}(T(beta), T(gamma), T(psi), value, ce)
end

EpsteinZin(; beta::Real=0.99, gamma::Real=10.0, psi::Real=1.5,
           value::Union{Nothing,Symbol}=nothing,
           ce::Union{Nothing,Symbol}=nothing) =
    EpsteinZin(beta, gamma, psi; value=value, ce=ce)

"""
    EpsteinZinIR

Pure-data symbolic IR descriptor for recursive Epstein–Zin–Weil preferences
inside [`OptimizeIR`](@ref).

# Fields
- `discount::SymExpr`: symbolic discount factor expression ``\\beta``.
- `risk_aversion::SymExpr`: symbolic relative risk aversion expression ``\\gamma``.
- `ies::SymExpr`: symbolic elasticity of intertemporal substitution expression ``\\psi``.
- `value_var::Union{Nothing,Symbol}`: optional model variable name bound to ``V_t``.
- `ce_var::Union{Nothing,Symbol}`: optional model variable name bound to ``\\mu_t``.

# See Also
[`EpsteinZin`](@ref), [`OptimizeIR`](@ref), `MacroEconometricModels.OptimizeFOCPass`
"""
struct EpsteinZinIR
    discount::SymExpr
    risk_aversion::SymExpr
    ies::SymExpr
    value_var::Union{Nothing,Symbol}
    ce_var::Union{Nothing,Symbol}
end

EpsteinZinIR(discount::SymExpr, risk_aversion::SymExpr, ies::SymExpr;
             value_var::Union{Nothing,Symbol}=nothing,
             ce_var::Union{Nothing,Symbol}=nothing) =
    EpsteinZinIR(discount, risk_aversion, ies, value_var, ce_var)

function Base.:(==)(a::EpsteinZinIR, b::EpsteinZinIR)
    return a.discount == b.discount && a.risk_aversion == b.risk_aversion &&
           a.ies == b.ies && a.value_var === b.value_var && a.ce_var === b.ce_var
end

"""
    OptimizeIR

Pure-data representation of an intertemporal optimization problem (`@optimize`)
for automatic symbolic first-order condition derivation via
`MacroEconometricModels.OptimizeFOCPass` and direct Bellman or LQG rational-inattention
lowering.

# Fields
- `discount::SymExpr`: symbolic intertemporal discount factor expression.
- `flow::SymExpr`: symbolic per-period objective (utility, flow bundle, or profit) expression.
- `choices::Vector{Symbol}`: endogenous control variable symbols chosen by the optimizer.
- `constraints::Vector{ConstraintIR}`: equality or inequality constraints attached to the optimization problem.
- `info::Union{Nothing,Symbol}`: optional [`InformationDecl`](@ref) name conditioning expectations in the objective (`nothing` for full information).
- `recursive::Union{Nothing,EpsteinZinIR}`: optional recursive preference specification (`nothing` for standard time-additive expected utility).

# See Also
`MacroEconometricModels.OptimizeFOCPass`, [`EpsteinZinIR`](@ref), [`BlockIR`](@ref), [`extract_lqg_ri`](@ref)
"""
struct OptimizeIR
    discount::SymExpr
    flow::SymExpr
    choices::Vector{Symbol}
    constraints::Vector{ConstraintIR}
    info::Union{Nothing,Symbol}
    recursive::Union{Nothing,EpsteinZinIR}

    function OptimizeIR(
        discount::SymExpr,
        flow::SymExpr,
        choices::Vector{Symbol},
        constraints::Vector{ConstraintIR},
        info::Union{Nothing,Symbol},
        recursive::Union{Nothing,EpsteinZinIR},
    )
        new(discount, flow, choices, constraints, info, recursive)
    end

    function OptimizeIR(
        discount::SymExpr,
        flow::SymExpr,
        choices::Vector{Symbol},
        constraints::Vector{ConstraintIR};
        info::Union{Nothing,Symbol}=nothing,
        recursive::Union{Nothing,EpsteinZinIR}=nothing,
    )
        new(discount, flow, choices, constraints, info, recursive)
    end
end

function Base.:(==)(a::OptimizeIR, b::OptimizeIR)
    return a.discount == b.discount && a.flow == b.flow &&
           a.choices == b.choices && a.constraints == b.constraints &&
           a.info === b.info && a.recursive == b.recursive
end

"""
    AgentStateDecl

Pure-data idiosyncratic state-variable specification inside
[`AgentBlockIR`](@ref) covering both continuous states on discretized grids and
discrete choice or regime states.

# Fields
- `name::Symbol`: idiosyncratic state identifier.
- `bounds::Tuple{Float64,Float64}`: continuous state domain `(lb, ub)`.
- `grid::Symbol`: discretization grid kind (`:double_exp`, `:geometric`, `:uniform`, `:power`, or `:custom`).
- `n_points::Int`: number of grid nodes along this state dimension.
- `discrete::Bool`: `true` for discrete choice/regime states, `false` for continuous states.
- `values::Vector{Symbol}`: enumerated regime symbols when `discrete == true`.
- `absorbing::Vector{Symbol}`: subset of `values` representing absorbing discrete states (e.g., `:retire`).
- `taste_scale::Float64`: extreme-value taste-shock scale parameter for discrete-continuous choice smoothing.

# See Also
[`AgentBlockIR`](@ref), [`@agent`](@ref), [`build_grid`](@ref)
"""
struct AgentStateDecl
    name::Symbol
    bounds::Tuple{Float64,Float64}
    grid::Symbol
    n_points::Int
    discrete::Bool
    values::Vector{Symbol}
    absorbing::Vector{Symbol}
    taste_scale::Float64

    function AgentStateDecl(
        name::Symbol;
        bounds::Tuple{Real,Real}=(0.0, 1.0),
        grid::Symbol=:double_exp,
        n_points::Int=100,
        discrete::Bool=false,
        values::Vector{Symbol}=Symbol[],
        absorbing::Vector{Symbol}=Symbol[],
        taste_scale::Real=0.0,
    )
        new(name, (Float64(bounds[1]), Float64(bounds[2])), grid, n_points,
            discrete, values, absorbing, Float64(taste_scale))
    end
end

function Base.:(==)(a::AgentStateDecl, b::AgentStateDecl)
    return a.name === b.name && a.bounds == b.bounds && a.grid === b.grid &&
           a.n_points == b.n_points && a.discrete == b.discrete &&
           a.values == b.values && a.absorbing == b.absorbing &&
           a.taste_scale == b.taste_scale
end

"""
    BlockIR

Pure-data intermediate representation of a single aggregate structural block
produced by [`@block`](@ref), [`@model`](@ref), or [`EquationBlock`](@ref).

# Fields
- `name::Symbol`: unique block identifier.
- `inputs::Vector{Symbol}`: aggregate input port symbols consumed from upstream blocks.
- `outputs::Vector{Symbol}`: aggregate output port symbols exported to downstream blocks.
- `parameters::Vector{ParameterDecl}`: declared free and derived parameters owned by the block.
- `variables::Vector{VariableDecl}`: declared endogenous variables owned by the block.
- `shocks::Vector{ShockDecl}`: declared exogenous shocks owned by the block.
- `information::Vector{InformationDecl}`: information structures declared within the block.
- `equations::Vector{EquationIR}`: structural equilibrium equations.
- `constraints::Vector{ConstraintIR}`: box, inequality, equality, and complementarity constraints.
- `steady_state_exprs::Vector{Pair{Symbol,SymExpr}}`: optional analytical steady-state override formulas keyed by variable symbol.
- `calibrations::Vector{CalibrationTargetIR}`: steady-state parameter calibration targets.
- `optimize::Union{Nothing,OptimizeIR}`: optional `@optimize` specification lowered by `MacroEconometricModels.OptimizeFOCPass`.

# See Also
[`EquationBlock`](@ref), [`EconomyIR`](@ref), [`@block`](@ref)
"""
struct BlockIR
    name::Symbol
    inputs::Vector{Symbol}
    outputs::Vector{Symbol}
    parameters::Vector{ParameterDecl}
    variables::Vector{VariableDecl}
    shocks::Vector{ShockDecl}
    information::Vector{InformationDecl}
    equations::Vector{EquationIR}
    constraints::Vector{ConstraintIR}
    steady_state_exprs::Vector{Pair{Symbol,SymExpr}}
    calibrations::Vector{CalibrationTargetIR}
    optimize::Union{Nothing,OptimizeIR}

    function BlockIR(
        name::Symbol;
        inputs::Vector{Symbol}=Symbol[],
        outputs::Vector{Symbol}=Symbol[],
        parameters::Vector{ParameterDecl}=ParameterDecl[],
        variables::Vector{VariableDecl}=VariableDecl[],
        shocks::Vector{ShockDecl}=ShockDecl[],
        information::Vector{InformationDecl}=InformationDecl[],
        equations::Vector{EquationIR}=EquationIR[],
        constraints::Vector{ConstraintIR}=ConstraintIR[],
        steady_state_exprs::Vector{Pair{Symbol,SymExpr}}=Pair{Symbol,SymExpr}[],
        calibrations::Vector{CalibrationTargetIR}=CalibrationTargetIR[],
        optimize::Union{Nothing,OptimizeIR}=nothing,
    )
        new(name, inputs, outputs, parameters, variables, shocks, information,
            equations, constraints, steady_state_exprs, calibrations, optimize)
    end
end

function Base.:(==)(a::BlockIR, b::BlockIR)
    return a.name === b.name && a.inputs == b.inputs && a.outputs == b.outputs &&
           a.parameters == b.parameters && a.variables == b.variables &&
           a.shocks == b.shocks && a.information == b.information &&
           a.equations == b.equations && a.constraints == b.constraints &&
           a.steady_state_exprs == b.steady_state_exprs &&
           a.calibrations == b.calibrations && a.optimize == b.optimize
end

"""
    AgentBlockIR

Pure-data intermediate representation of a heterogeneous-agent population block
(discrete infinite-horizon, finite-age OLG, continuous-time HJB-KFE, or
discrete-continuous choice) produced by [`@agent`](@ref).

# Fields
- `name::Symbol`: unique agent block identifier.
- `clock::Symbol`: time formulation (`:discrete` or `:continuous`).
- `horizon::Symbol`: agent lifetime horizon (`:infinite` or `:finite`).
- `ages::Union{Nothing,UnitRange{Int}}`: finite life-cycle age range `1:J` when `horizon === :finite` (`nothing` otherwise).
- `inputs::Vector{Symbol}`: aggregate price or policy input port symbols.
- `outputs::Vector{Symbol}`: aggregate cross-sectional output port symbols.
- `parameters::Vector{ParameterDecl}`: agent-level parameters.
- `states::Vector{AgentStateDecl}`: idiosyncratic continuous and discrete state declarations.
- `shocks::Vector{ShockDecl}`: idiosyncratic shock declarations.
- `controls::Vector{Symbol}`: agent control variable symbols (e.g., `:c`, `:a_next`, `:l`).
- `discount::Union{Nothing,SymExpr}`: symbolic discount factor or discount rate expression.
- `flow::Union{Nothing,SymExpr}`: symbolic per-period flow utility or payoff expression.
- `transitions::Vector{Pair{Symbol,SymExpr}}`: state transition or continuous-time drift laws keyed by state symbol.
- `terminal::Union{Nothing,SymExpr}`: optional terminal value/bequest expression for finite-horizon agents.
- `constraints::Vector{ConstraintIR}`: individual budget, borrowing, or adjustment constraints.
- `aggregates::Vector{Pair{Symbol,SymExpr}}`: cross-sectional aggregation definitions mapping output ports to individual expressions.
- `information::Union{Nothing,InformationDecl}`: optional pre-GE information structure attached to the agent block.
- `demographics::Vector{Pair{Symbol,Any}}`: finite-horizon demographic settings (survival probabilities, earnings profiles, retirement age).
- `processes::Vector{Pair{Symbol,Any}}`: [`AbstractStochasticProcess`](@ref) descriptors bound to idiosyncratic shocks.

# See Also
[`AgentBlock`](@ref), [`@agent`](@ref), [`AgentStateDecl`](@ref), [`EconomyIR`](@ref)
"""
struct AgentBlockIR
    name::Symbol
    clock::Symbol
    horizon::Symbol
    ages::Union{Nothing,UnitRange{Int}}
    inputs::Vector{Symbol}
    outputs::Vector{Symbol}
    parameters::Vector{ParameterDecl}
    states::Vector{AgentStateDecl}
    shocks::Vector{ShockDecl}
    controls::Vector{Symbol}
    discount::Union{Nothing,SymExpr}
    flow::Union{Nothing,SymExpr}
    transitions::Vector{Pair{Symbol,SymExpr}}
    terminal::Union{Nothing,SymExpr}
    constraints::Vector{ConstraintIR}
    aggregates::Vector{Pair{Symbol,SymExpr}}
    information::Union{Nothing,InformationDecl}
    demographics::Vector{Pair{Symbol,Any}}
    processes::Vector{Pair{Symbol,Any}}

    function AgentBlockIR(
        name::Symbol;
        clock::Symbol=:discrete,
        horizon::Symbol=:infinite,
        ages::Union{Nothing,UnitRange{Int}}=nothing,
        inputs::Vector{Symbol}=Symbol[],
        outputs::Vector{Symbol}=Symbol[],
        parameters::Vector{ParameterDecl}=ParameterDecl[],
        states::Vector{AgentStateDecl}=AgentStateDecl[],
        shocks::Vector{ShockDecl}=ShockDecl[],
        controls::Vector{Symbol}=Symbol[],
        discount::Union{Nothing,SymExpr}=nothing,
        flow::Union{Nothing,SymExpr}=nothing,
        transitions::Vector{Pair{Symbol,SymExpr}}=Pair{Symbol,SymExpr}[],
        terminal::Union{Nothing,SymExpr}=nothing,
        constraints::Vector{ConstraintIR}=ConstraintIR[],
        aggregates::Vector{Pair{Symbol,SymExpr}}=Pair{Symbol,SymExpr}[],
        information::Union{Nothing,InformationDecl}=nothing,
        demographics::Vector{Pair{Symbol,Any}}=Pair{Symbol,Any}[],
        processes::Vector{Pair{Symbol,Any}}=Pair{Symbol,Any}[],
    )
        clock ∈ (:discrete, :continuous) || throw(ArgumentError(
            "AgentBlockIR `:$name`: clock must be `:discrete` or `:continuous`, got `:$clock`."))
        horizon ∈ (:infinite, :finite) || throw(ArgumentError(
            "AgentBlockIR `:$name`: horizon must be `:infinite` or `:finite`, got `:$horizon`."))
        new(name, clock, horizon, ages, inputs, outputs, parameters, states,
            shocks, controls, discount, flow, transitions, terminal,
            constraints, aggregates, information, demographics, processes)
    end
end

function Base.:(==)(a::AgentBlockIR, b::AgentBlockIR)
    return a.name === b.name && a.clock === b.clock && a.horizon === b.horizon &&
           a.ages == b.ages && a.inputs == b.inputs && a.outputs == b.outputs &&
           a.parameters == b.parameters && a.states == b.states &&
           a.shocks == b.shocks && a.controls == b.controls &&
           a.discount == b.discount && a.flow == b.flow &&
           a.transitions == b.transitions && a.terminal == b.terminal &&
           a.constraints == b.constraints && a.aggregates == b.aggregates &&
           a.information == b.information && a.demographics == b.demographics &&
           a.processes == b.processes
end

"""
    EconomyIR

Top-level pure-data intermediate representation of a complete macroeconomic
model combining zero or more [`BlockIR`](@ref)s and [`AgentBlockIR`](@ref)s
with shared parameters, variables, shocks, shock correlations, information
structures, constraints, steady-state overrides, and calibrations.

# Fields
- `name::Symbol`: economy identifier.
- `blocks::Vector{BlockIR}`: constituent aggregate equation blocks.
- `agents::Vector{AgentBlockIR}`: constituent heterogeneous-agent blocks.
- `parameters::Vector{ParameterDecl}`: unified free and derived parameter declarations across the economy.
- `variables::Vector{VariableDecl}`: endogenous variable declarations across the economy.
- `shocks::Vector{ShockDecl}`: exogenous shock declarations across the economy.
- `shock_correlations::Vector{Tuple{Symbol,Symbol,Any}}`: pairwise off-diagonal shock correlation specifications `(shock_i, shock_j, corr_or_param)`.
- `information::Vector{InformationDecl}`: economy-wide and block-level information structure declarations.
- `constraints::Vector{ConstraintIR}`: unified box, inequality, equality, and complementarity constraints.
- `steady_state_exprs::Vector{Pair{Symbol,SymExpr}}`: analytical steady-state override formulas keyed by variable symbol.
- `calibrations::Vector{CalibrationTargetIR}`: steady-state parameter calibration targets.
- `metadata::Vector{Pair{Symbol,Any}}`: auxiliary key-value metadata (e.g., GE `unknowns`, `targets`, `shocks`, or shock persistence defaults).

# See Also
[`Economy`](@ref), [`CompiledEconomy`](@ref), [`compile`](@ref), [`BlockIR`](@ref), [`AgentBlockIR`](@ref)
"""
struct EconomyIR
    name::Symbol
    blocks::Vector{BlockIR}
    agents::Vector{AgentBlockIR}
    parameters::Vector{ParameterDecl}
    variables::Vector{VariableDecl}
    shocks::Vector{ShockDecl}
    shock_correlations::Vector{Tuple{Symbol,Symbol,Any}}
    information::Vector{InformationDecl}
    constraints::Vector{ConstraintIR}
    steady_state_exprs::Vector{Pair{Symbol,SymExpr}}
    calibrations::Vector{CalibrationTargetIR}
    metadata::Vector{Pair{Symbol,Any}}

    function EconomyIR(
        name::Symbol=:economy;
        blocks::Vector{BlockIR}=BlockIR[],
        agents::Vector{AgentBlockIR}=AgentBlockIR[],
        parameters::Vector{ParameterDecl}=ParameterDecl[],
        variables::Vector{VariableDecl}=VariableDecl[],
        shocks::Vector{ShockDecl}=ShockDecl[],
        shock_correlations::Vector{Tuple{Symbol,Symbol,Any}}=Tuple{Symbol,Symbol,Any}[],
        information::Vector{InformationDecl}=InformationDecl[],
        constraints::Vector{ConstraintIR}=ConstraintIR[],
        steady_state_exprs::Vector{Pair{Symbol,SymExpr}}=Pair{Symbol,SymExpr}[],
        calibrations::Vector{CalibrationTargetIR}=CalibrationTargetIR[],
        metadata::Vector{Pair{Symbol,Any}}=Pair{Symbol,Any}[],
    )
        new(name, blocks, agents, parameters, variables, shocks,
            shock_correlations, information, constraints, steady_state_exprs,
            calibrations, metadata)
    end
end

function Base.:(==)(a::EconomyIR, b::EconomyIR)
    return a.name === b.name && a.blocks == b.blocks && a.agents == b.agents &&
           a.parameters == b.parameters && a.variables == b.variables &&
           a.shocks == b.shocks && a.shock_correlations == b.shock_correlations &&
           a.information == b.information && a.constraints == b.constraints &&
           a.steady_state_exprs == b.steady_state_exprs &&
           a.calibrations == b.calibrations && a.metadata == b.metadata
end

# =============================================================================
# Programmatic Normalization Helpers & Dual-Surface Block Wrappers
# =============================================================================

function _norm_params(items)
    out = ParameterDecl[]
    for item in items
        if item isa ParameterDecl
            push!(out, item)
        elseif item isa Pair && item.first isa Symbol
            k, v = item.first::Symbol, item.second
            if v isa Real
                push!(out, ParameterDecl(k, v))
            elseif v isa SymExpr
                push!(out, ParameterDecl(k; derived_expr=v, role=:derived))
            elseif v isa Expr
                push!(out, ParameterDecl(k; derived_expr=parse_symexpr(v), role=:derived))
            elseif v isa Symbol
                push!(out, ParameterDecl(k; derived_expr=sym_ident(v), role=:derived))
            else
                throw(SpecificationError(
                    "Invalid parameter specification `$item`: expected `ParameterDecl` or `:name => value/expr`.";
                    context="EquationBlock"))
            end
        else
            throw(SpecificationError(
                "Invalid parameter specification `$item`: expected `ParameterDecl` or `:name => value/expr`.";
                context="EquationBlock"))
        end
    end
    return out
end

function _norm_variables(items)
    out = VariableDecl[]
    for item in items
        if item isa VariableDecl
            push!(out, item)
        elseif item isa Symbol
            push!(out, VariableDecl(item))
        elseif item isa Tuple && length(item) == 2 && item[1] isa Symbol && item[2] isa Symbol
            push!(out, VariableDecl(item[1]; scale=item[2]))
        elseif item isa Pair && item.first isa Symbol && item.second isa Symbol
            push!(out, VariableDecl(item.first; scale=item.second))
        else
            throw(SpecificationError(
                "Invalid variable specification `$item`: expected `VariableDecl`, `:name`, or `(:name, :log)`.";
                context="EquationBlock"))
        end
    end
    return out
end

function _norm_shocks(items)
    out = ShockDecl[]
    for item in items
        if item isa ShockDecl
            push!(out, item)
        elseif item isa Symbol
            push!(out, ShockDecl(item))
        elseif item isa Pair && item.first isa Symbol
            k, v = item.first::Symbol, item.second
            if v isa Real
                push!(out, ShockDecl(k; std=v))
            elseif v isa Symbol
                push!(out, ShockDecl(k; std_param=v))
            else
                throw(SpecificationError(
                    "Invalid shock specification `$item`: expected `ShockDecl`, `:name`, `:name => std`, or `:name => :std_param`.";
                    context="EquationBlock"))
            end
        else
            throw(SpecificationError(
                "Invalid shock specification `$item`: expected `ShockDecl`, `:name`, `:name => std`, or `:name => :std_param`.";
                context="EquationBlock"))
        end
    end
    return out
end

function _norm_information(items)
    if items isa AbstractInformationStructure
        items isa FullInformation && return InformationDecl[]
        return InformationDecl[InformationDecl(:default, items)]
    elseif items isa InformationDecl
        return InformationDecl[items]
    end
    out = InformationDecl[]
    for item in items
        if item isa InformationDecl
            push!(out, item)
        elseif item isa Pair && item.first isa Symbol && item.second isa AbstractInformationStructure
            push!(out, InformationDecl(item.first, item.second))
        else
            throw(SpecificationError(
                "Invalid information specification `$item`: expected `InformationDecl` or `:name => AbstractInformationStructure`.";
                context="EquationBlock"))
        end
    end
    return out
end

function _split_eq_expr(ex)
    if ex isa Expr && (ex.head === :(=) || (ex.head === :call && length(ex.args) == 3 && ex.args[1] === :(==)))
        lhs_raw = ex.head === :(=) ? ex.args[1] : ex.args[2]
        rhs_raw = ex.head === :(=) ? ex.args[2] : ex.args[3]
        return parse_symexpr(lhs_raw), parse_symexpr(rhs_raw)
    end
    return parse_symexpr(ex), sym_const(0.0)
end

function _norm_equations(items)
    out = EquationIR[]
    for (idx, item) in enumerate(items)
        if item isa EquationIR
            push!(out, item)
        elseif item isa Pair && item.first isa Symbol
            lhs, rhs = _split_eq_expr(item.second)
            def = (lhs.kind === :ref || lhs.kind === :var) && (lhs.val::Tuple{Symbol,Int})[2] == 0 ?
                  (lhs.val::Tuple{Symbol,Int})[1] : nothing
            push!(out, EquationIR(item.first::Symbol, lhs, rhs; defines=def))
        elseif item isa Expr || item isa SymExpr
            lhs, rhs = _split_eq_expr(item)
            def = (lhs.kind === :ref || lhs.kind === :var) && (lhs.val::Tuple{Symbol,Int})[2] == 0 ?
                  (lhs.val::Tuple{Symbol,Int})[1] : nothing
            push!(out, EquationIR(Symbol("eq_", idx), lhs, rhs; defines=def))
        else
            throw(SpecificationError(
                "Invalid equation specification `$item`.";
                context="EquationBlock"))
        end
    end
    return out
end

function _norm_ss_exprs(items)
    out = Pair{Symbol,SymExpr}[]
    if items isa Union{NamedTuple,AbstractDict}
        for (k, v) in pairs(items)
            push!(out, Symbol(k) => (v isa SymExpr ? v : parse_symexpr(v)))
        end
        return out
    end
    for item in items
        if item isa Pair && item.first isa Symbol
            k, v = item.first::Symbol, item.second
            push!(out, k => (v isa SymExpr ? v : parse_symexpr(v)))
        else
            throw(SpecificationError(
                "Invalid steady_state specification `$item`: expected `:var => expr`.";
                context="EquationBlock"))
        end
    end
    return out
end

function _norm_exogenous_dict(exog)::Dict{Symbol,Float64}
    out = Dict{Symbol,Float64}()
    iter = if exog isa Union{NamedTuple,AbstractDict}
        pairs(exog)
    elseif exog isa AbstractVector{<:Pair}
        exog
    else
        throw(SpecificationError(
            "Invalid exogenous specification of type `$(typeof(exog))`: expected `NamedTuple`, `AbstractDict`, or `AbstractVector{<:Pair}`.";
            context="Economy"))
    end
    for (k, v) in iter
        out[Symbol(k)] = Float64(v)
    end
    return out
end

function _set_meta_pair!(out::Vector{Pair{Symbol,Any}}, key::Symbol, val)
    for i in eachindex(out)
        if out[i].first === key
            out[i] = key => val
            return out
        end
    end
    push!(out, key => val)
    return out
end

function _norm_econ_metadata(
    metadata;
    unknowns=nothing,
    targets=nothing,
    ge_shocks=nothing,
    exogenous=nothing,
    bounds=nothing,
    initial_guess=nothing,
    shock_rho=nothing,
    shock_sigma=nothing,
)::Vector{Pair{Symbol,Any}}
    out = Pair{Symbol,Any}[]
    if metadata !== nothing
        iter = if metadata isa Union{NamedTuple,AbstractDict}
            pairs(metadata)
        elseif metadata isa AbstractVector{<:Pair}
            metadata
        else
            throw(SpecificationError(
                "Invalid metadata specification of type `$(typeof(metadata))`: expected `NamedTuple`, `AbstractDict`, `AbstractVector{<:Pair}`, or `nothing`.";
                context="Economy"))
        end
        for (k_raw, v_raw) in iter
            k = Symbol(k_raw)
            v = (k === :ge_exogenous && v_raw isa Union{NamedTuple,AbstractVector{<:Pair}}) ?
                _norm_exogenous_dict(v_raw) : v_raw
            _set_meta_pair!(out, k, v)
        end
    end
    unknowns !== nothing && _set_meta_pair!(out, :ge_unknowns, Symbol[Symbol(u) for u in unknowns])
    targets !== nothing && _set_meta_pair!(out, :ge_targets, Symbol[Symbol(t) for t in targets])
    ge_shocks !== nothing && _set_meta_pair!(out, :ge_shocks, Symbol[Symbol(s) for s in ge_shocks])
    exogenous !== nothing && _set_meta_pair!(out, :ge_exogenous, _norm_exogenous_dict(exogenous))
    bounds !== nothing && _set_meta_pair!(out, :ge_bounds, bounds)
    initial_guess !== nothing && _set_meta_pair!(out, :ge_guess, Float64[Float64(x) for x in initial_guess])
    shock_rho !== nothing && _set_meta_pair!(out, :shock_rho, Float64(shock_rho))
    shock_sigma !== nothing && _set_meta_pair!(out, :shock_sigma, Float64(shock_sigma))
    return out
end

function _norm_calibrations(items)
    out = CalibrationTargetIR[]
    for item in items
        if item isa CalibrationTargetIR
            push!(out, item)
        elseif item isa Pair && item.second isa Symbol
            lhs, rhs = _split_eq_expr(item.first)
            push!(out, CalibrationTargetIR(sym_call(:-, lhs, rhs), item.second::Symbol))
        else
            throw(SpecificationError(
                "Invalid calibration target `$item`: expected `CalibrationTargetIR` or `:(lhs = rhs) => :param`.";
                context="EquationBlock"))
        end
    end
    return out
end

# Thread-safe transient cache for compiled EquationBlock / AgentBlock TapeKernels
mutable struct _BlockKernelCache
    @atomic payload::Any
    const lock::ReentrantLock
end
_BlockKernelCache() = _BlockKernelCache(nothing, ReentrantLock())
Base.:(==)(::_BlockKernelCache, ::_BlockKernelCache) = true
Base.isequal(::_BlockKernelCache, ::_BlockKernelCache) = true
Base.hash(::_BlockKernelCache, h::UInt) = hash(:_BlockKernelCache, h)

"""
    EquationBlock(ir::BlockIR) <: AbstractBlock
    EquationBlock(name::Symbol; inputs=Symbol[], outputs=Symbol[], params=ParameterDecl[], variables=VariableDecl[], shocks=ShockDecl[], information=InformationDecl[], equations=EquationIR[], constraints=ConstraintIR[], steady_state=Pair{Symbol,SymExpr}[], calibrations=CalibrationTargetIR[], optimize=nothing) -> EquationBlock

Programmatic dual-surface wrapper around [`BlockIR`](@ref), enabling both
macro-constructed and loop-constructed aggregate blocks on the exact same
pure-data IR.

# Fields
- `ir::BlockIR`: underlying pure-data [`BlockIR`](@ref) specification.
- `kernel_cache::_BlockKernelCache`: thread-safe transient cache storing compiled block `TapeKernel`s across steady-state, transition, and SSJ evaluations.

# Keyword Arguments
- `inputs::AbstractVector{Symbol}=Symbol[]`: aggregate input port symbols consumed from upstream blocks.
- `outputs::AbstractVector{Symbol}=Symbol[]`: aggregate output port symbols exposed to downstream blocks.
- `params=ParameterDecl[]`: parameter declarations (`ParameterDecl` or `:name => value/expr` pairs).
- `variables=VariableDecl[]`: endogenous variable declarations (`VariableDecl`, `:name`, or `(:name, :log)`).
- `shocks=ShockDecl[]`: exogenous shock declarations (`ShockDecl`, `:name`, `:name => std`, or `:name => :std_param`).
- `information=InformationDecl[]`: information structures (`AbstractInformationStructure`, `InformationDecl`, or `:name => structure` pairs).
- `equations=EquationIR[]`: structural equations (`EquationIR`, `:label => expr`, `Expr`, or `SymExpr`).
- `constraints::AbstractVector{ConstraintIR}=ConstraintIR[]`: block constraints.
- `steady_state=Pair{Symbol,SymExpr}[]`: analytical steady-state override `:var => expr` pairs.
- `calibrations=CalibrationTargetIR[]`: calibration targets (`CalibrationTargetIR` or `:(lhs = rhs) => :param`).
- `optimize::Union{Nothing,OptimizeIR}=nothing`: optional intertemporal [`OptimizeIR`](@ref) specification.

# See Also
[`BlockIR`](@ref), [`@block`](@ref), [`Economy`](@ref)
"""
struct EquationBlock <: AbstractBlock
    ir::BlockIR
    kernel_cache::_BlockKernelCache
end

EquationBlock(ir::BlockIR) = EquationBlock(ir, _BlockKernelCache())
Base.:(==)(a::EquationBlock, b::EquationBlock) = a.ir == b.ir
Base.isequal(a::EquationBlock, b::EquationBlock) = isequal(a.ir, b.ir)
Base.hash(a::EquationBlock, h::UInt) = hash(a.ir, hash(:EquationBlock, h))

function EquationBlock(
    name::Symbol;
    inputs::AbstractVector{Symbol}=Symbol[],
    outputs::AbstractVector{Symbol}=Symbol[],
    params=ParameterDecl[],
    variables=VariableDecl[],
    shocks=ShockDecl[],
    information=InformationDecl[],
    equations=EquationIR[],
    constraints::AbstractVector{ConstraintIR}=ConstraintIR[],
    steady_state=Pair{Symbol,SymExpr}[],
    calibrations=CalibrationTargetIR[],
    optimize::Union{Nothing,OptimizeIR}=nothing,
)
    ir = BlockIR(
        name;
        inputs=Symbol[inputs...],
        outputs=Symbol[outputs...],
        parameters=_norm_params(params),
        variables=_norm_variables(variables),
        shocks=_norm_shocks(shocks),
        information=_norm_information(information),
        equations=_norm_equations(equations),
        constraints=ConstraintIR[constraints...],
        steady_state_exprs=_norm_ss_exprs(steady_state),
        calibrations=_norm_calibrations(calibrations),
        optimize=optimize,
    )
    return EquationBlock(ir)
end

block_name(b::EquationBlock) = b.ir.name
block_ports(b::EquationBlock) = (inputs=b.ir.inputs, outputs=b.ir.outputs)
function block_parameters(b::EquationBlock)
    d = Dict{Symbol,Float64}()
    for p in b.ir.parameters
        if p.derived_expr === nothing && !isnan(p.value)
            d[p.name] = p.value
        end
    end
    return d
end
function block_capabilities(b::EquationBlock)
    caps = AbstractBlockCapability[HasFlatResiduals(), HasPerturbation(), HasMITTransition()]
    if !isempty(b.ir.information)
        push!(caps, HasInformationFriction())
        if any(i -> i.kind === :shannon, b.ir.information)
            push!(caps, HasRationalInattention())
        end
    end
    return Tuple(caps)
end

"""
    AgentBlock(ir::AgentBlockIR) <: AbstractAgentBlock

Programmatic dual-surface wrapper around [`AgentBlockIR`](@ref) implementing
the [`AbstractAgentBlock`](@ref) protocol for heterogeneous-agent populations
declared with [`@agent`](@ref).

# Fields
- `ir::AgentBlockIR`: underlying pure-data [`AgentBlockIR`](@ref) specification.
- `kernel_cache::_BlockKernelCache`: thread-safe transient cache storing compiled agent `TapeKernel`s across Bellman, simulation, and SSJ evaluations.

# See Also
[`AgentBlockIR`](@ref), [`@agent`](@ref), [`AbstractAgentBlock`](@ref), [`Economy`](@ref)
"""
struct AgentBlock <: AbstractAgentBlock
    ir::AgentBlockIR
    kernel_cache::_BlockKernelCache
end

AgentBlock(ir::AgentBlockIR) = AgentBlock(ir, _BlockKernelCache())
Base.:(==)(a::AgentBlock, b::AgentBlock) = a.ir == b.ir
Base.isequal(a::AgentBlock, b::AgentBlock) = isequal(a.ir, b.ir)
Base.hash(a::AgentBlock, h::UInt) = hash(a.ir, hash(:AgentBlock, h))

block_name(b::AgentBlock) = b.ir.name
block_ports(b::AgentBlock) = (inputs=b.ir.inputs, outputs=b.ir.outputs)
function block_parameters(b::AgentBlock)
    d = Dict{Symbol,Float64}()
    for p in b.ir.parameters
        if p.derived_expr === nothing && !isnan(p.value)
            d[p.name] = p.value
        end
    end
    return d
end
function block_capabilities(b::AgentBlock)
    has_disc = any(s -> s.discrete, b.ir.states)
    n_cont = count(s -> !s.discrete, b.ir.states)
    caps = AbstractBlockCapability[HasMITTransition()]
    if !has_disc
        push!(caps, HasMitSSJ())
        if b.ir.clock === :discrete && b.ir.horizon === :infinite
            push!(caps, HasFakeNewsSSJ())
            push!(caps, HasGlobalVFI())
            if n_cont == 1
                push!(caps, HasReiter())
                push!(caps, HasWinberry())
            end
        elseif b.ir.clock === :continuous && n_cont == 1
            push!(caps, HasFakeNewsSSJ())
        end
    end
    if b.ir.information !== nothing && b.ir.information.kind !== :full
        push!(caps, HasInformationFriction())
        if b.ir.information.kind === :shannon
            push!(caps, HasRationalInattention())
        end
    end
    return Tuple(caps)
end
