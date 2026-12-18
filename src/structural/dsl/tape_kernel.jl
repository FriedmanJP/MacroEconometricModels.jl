# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Tier 3 zero-`eval` packed and Dual-safe bytecode residual kernels
(`MacroEconometricModels.TapeKernel`, `MacroEconometricModels.PackedKernel`) for the v2.0 structural macro
compiler (`DSL-01`, #997).

Both kernels execute with zero `Core.eval`, zero `Base.invokelatest`, zero
dynamic dispatch on `Vector{Function}`, zero `Dict` lookups in hot loops, and
full generic compatibility with `Float32`, `Float64`, and nested
`ForwardDiff.Dual` numbers across states, shocks, and parameters.
"""

# =============================================================================
# Abstract Kernel Supertype & Bytecode Opcodes
# =============================================================================

"""
    AbstractResidualKernel

Abstract supertype for compiled structural-model residual evaluators.

Concrete subtypes evaluate dynamic equilibrium residual systems
``F(y_t, y_{t-1}, y_{t+1}, \\varepsilon_t, \\theta)`` in-place via
[`residual!`](@ref) or out-of-place via [`residual`](@ref) with zero runtime
`eval`, zero dynamic dispatch, and full `ForwardDiff.Dual` compatibility.

# See Also
`MacroEconometricModels.TapeKernel`, `MacroEconometricModels.PackedKernel`, [`residual!`](@ref), [`residual`](@ref)
"""
abstract type AbstractResidualKernel end

const OP_LOAD_CONST  = UInt8(1)
const OP_LOAD_CUR    = UInt8(2)
const OP_LOAD_LAG    = UInt8(3)
const OP_LOAD_LEAD   = UInt8(4)
const OP_LOAD_SHOCK  = UInt8(5)
const OP_LOAD_PARAM  = UInt8(6)

const OP_ADD         = UInt8(10)
const OP_SUB         = UInt8(11)
const OP_MUL         = UInt8(12)
const OP_DIV         = UInt8(13)
const OP_POW         = UInt8(14)
const OP_POW_INT     = UInt8(15)
const OP_NEG         = UInt8(16)

const OP_EXP         = UInt8(20)
const OP_LOG         = UInt8(21)
const OP_SQRT        = UInt8(22)
const OP_ABS         = UInt8(23)
const OP_SIN         = UInt8(24)
const OP_COS         = UInt8(25)
const OP_TANH        = UInt8(26)
const OP_SINH        = UInt8(27)
const OP_COSH        = UInt8(28)
const OP_EXPM1_DIV   = UInt8(29)

const OP_MAX         = UInt8(30)
const OP_MIN         = UInt8(31)
const OP_LT          = UInt8(32)
const OP_LE          = UInt8(33)
const OP_GT          = UInt8(34)
const OP_GE          = UInt8(35)
const OP_EQ          = UInt8(36)
const OP_IFELSE      = UInt8(37)
const OP_CLAMP       = UInt8(38)

const OP_STORE_OUT   = UInt8(40)

const _SUPPORTED_UNARY_OPS = Dict{Symbol,UInt8}(
    :-    => OP_NEG,
    :exp  => OP_EXP,
    :log  => OP_LOG,
    :sqrt => OP_SQRT,
    :abs  => OP_ABS,
    :sin  => OP_SIN,
    :cos  => OP_COS,
    :tanh => OP_TANH,
    :sinh => OP_SINH,
    :cosh => OP_COSH,
)

const _SUPPORTED_BINARY_OPS = Dict{Symbol,UInt8}(
    :+    => OP_ADD,
    :-    => OP_SUB,
    :*    => OP_MUL,
    :/    => OP_DIV,
    :^    => OP_POW,
    :max  => OP_MAX,
    :min  => OP_MIN,
    :<    => OP_LT,
    :<=   => OP_LE,
    :>    => OP_GT,
    :>=   => OP_GE,
    :(==)      => OP_EQ,
    :expm1_div => OP_EXPM1_DIV,
)

const _SUPPORTED_TERNARY_OPS = Dict{Symbol,UInt8}(
    :ifelse => OP_IFELSE,
    :clamp  => OP_CLAMP,
)

"""
    TapeOp(op::UInt8, dst::Int32, arg1::Int32, arg2::Int32, arg3::Int32)

Compact `isbits` register-bytecode instruction stored inside a `MacroEconometricModels.TapeKernel`.

# Fields
- `op::UInt8`: numeric opcode identifying the load, arithmetic, transcendental, comparison, conditional, or store operation.
- `dst::Int32`: destination register index written by the instruction (or source register for `OP_STORE_OUT`).
- `arg1::Int32`: first operand register index, constant-pool index, variable/shock/parameter slot, or output slot.
- `arg2::Int32`: second operand register index or integer exponent (`0` when unused).
- `arg3::Int32`: third operand register index for ternary operations such as `ifelse` and `clamp` (`0` when unused).

# See Also
`MacroEconometricModels.TapeKernel`, [`residual!`](@ref)
"""
struct TapeOp
    op::UInt8
    dst::Int32
    arg1::Int32
    arg2::Int32
    arg3::Int32
end

TapeOp(op::UInt8, dst::Integer, arg1::Integer) =
    TapeOp(op, Int32(dst), Int32(arg1), Int32(0), Int32(0))
TapeOp(op::UInt8, dst::Integer, arg1::Integer, arg2::Integer) =
    TapeOp(op, Int32(dst), Int32(arg1), Int32(arg2), Int32(0))
TapeOp(op::UInt8, dst::Integer, arg1::Integer, arg2::Integer, arg3::Integer) =
    TapeOp(op, Int32(dst), Int32(arg1), Int32(arg2), Int32(arg3))

"""
    TapeKernel <: AbstractResidualKernel

Flat, thread-safe, `ForwardDiff.Dual`-compatible register bytecode kernel
compiled directly from [`SymExpr`](@ref) trees with common subexpression
elimination and zero `Core.eval` or `Base.invokelatest`.

# Fields
- `ops::Vector{TapeOp}`: flat sequence of `MacroEconometricModels.TapeOp` bytecode instructions executed in linear order.
- `consts::Vector{Float64}`: deduplicated floating-point literal constant pool indexed by load instructions.
- `n_regs::Int`: number of temporary scalar registers required during evaluation.
- `n_out::Int`: number of residual equations produced by the kernel.
- `n_endog::Int`: number of endogenous state/control variables expected in `y_t`, `y_lag`, and `y_lead`.
- `n_exog::Int`: number of exogenous shock variables expected in `ε`.
- `n_params::Int`: number of full parameter entries expected in `θ`.

# See Also
[`AbstractResidualKernel`](@ref), `MacroEconometricModels.TapeOp`, `MacroEconometricModels.PackedKernel`, [`residual!`](@ref)
"""
struct TapeKernel <: AbstractResidualKernel
    ops::Vector{TapeOp}
    consts::Vector{Float64}
    n_regs::Int
    n_out::Int
    n_endog::Int
    n_exog::Int
    n_params::Int
end

function Base.:(==)(a::TapeKernel, b::TapeKernel)
    return a.ops == b.ops && a.consts == b.consts && a.n_regs == b.n_regs &&
           a.n_out == b.n_out && a.n_endog == b.n_endog &&
           a.n_exog == b.n_exog && a.n_params == b.n_params
end

"""
    PackedKernel{F} <: AbstractResidualKernel

Single concrete packed-function residual evaluator wrapping an in-place
callable `fn!(F, y_t, y_lag, y_lead, ε, θ)` that indexes flat parameter and
state vectors with zero dynamic dispatch and zero `Dict` lookups.

# Fields
- `fn!::F`: concrete callable (`fn!`) computing residuals in-place as `fn!(F, y_t, y_lag, y_lead, ε, θ)`.
- `n_out::Int`: number of residual equations written into `F`.
- `n_endog::Int`: number of endogenous variables expected in `y_t`, `y_lag`, and `y_lead`.
- `n_exog::Int`: number of exogenous shocks expected in `ε`.
- `n_params::Int`: number of parameters expected in `θ`.

# See Also
[`AbstractResidualKernel`](@ref), `MacroEconometricModels.TapeKernel`, [`residual!`](@ref)
"""
struct PackedKernel{F} <: AbstractResidualKernel
    fn!::F
    n_out::Int
    n_endog::Int
    n_exog::Int
    n_params::Int
end

# =============================================================================
# Compilation: Vector{SymExpr} -> TapeKernel (with Compile-Time CSE)
# =============================================================================

function _compile_sym_node!(
    ops::Vector{TapeOp},
    consts::Vector{Float64},
    const_map::Dict{Float64,Int32},
    cse_map::Dict{SymExpr,Int32},
    reg_counter::Base.RefValue{Int32},
    se::SymExpr,
    endog_idx::Dict{Symbol,Int},
    exog_idx::Dict{Symbol,Int},
    param_idx::Dict{Symbol,Int},
)::Int32
    cached = get(cse_map, se, Int32(0))
    cached != Int32(0) && return cached

    k = se.kind
    dst = Int32(0)

    if k === :const
        val = se.val::Float64
        cidx = get(const_map, val, Int32(0))
        if cidx == Int32(0)
            push!(consts, val)
            cidx = Int32(length(consts))
            const_map[val] = cidx
        end
        reg_counter[] += Int32(1)
        dst = reg_counter[]
        push!(ops, TapeOp(OP_LOAD_CONST, dst, cidx))
    elseif k === :var
        name, offset = se.val::Tuple{Symbol,Int}
        vidx = get(endog_idx, name, 0)
        vidx == 0 && throw(SpecificationError(
            "compile_tape: unknown endogenous variable `:$name`.";
            context="compile_tape"))
        op = if offset == 0
            OP_LOAD_CUR
        elseif offset == -1
            OP_LOAD_LAG
        elseif offset == 1
            OP_LOAD_LEAD
        else
            throw(SpecificationError(
                "compile_tape: variable `:$name` has un-augmented offset $offset (must be in {-1, 0, +1}).";
                context="compile_tape"))
        end
        reg_counter[] += Int32(1)
        dst = reg_counter[]
        push!(ops, TapeOp(op, dst, vidx))
    elseif k === :shock
        name, offset = se.val::Tuple{Symbol,Int}
        offset == 0 || throw(SpecificationError(
            "compile_tape: shock `:$name` has un-augmented offset $offset (must be 0).";
            context="compile_tape"))
        sidx = get(exog_idx, name, 0)
        sidx == 0 && throw(SpecificationError(
            "compile_tape: unknown exogenous shock `:$name`.";
            context="compile_tape"))
        reg_counter[] += Int32(1)
        dst = reg_counter[]
        push!(ops, TapeOp(OP_LOAD_SHOCK, dst, sidx))
    elseif k === :param
        pname = se.val::Symbol
        pidx = get(param_idx, pname, 0)
        pidx == 0 && throw(SpecificationError(
            "compile_tape: unknown parameter `:$pname`.";
            context="compile_tape"))
        reg_counter[] += Int32(1)
        dst = reg_counter[]
        push!(ops, TapeOp(OP_LOAD_PARAM, dst, pidx))
    elseif k === :call
        op_sym = se.val::Symbol
        nargs = length(se.args)
        if nargs == 1
            opcode = get(_SUPPORTED_UNARY_OPS, op_sym, UInt8(0))
            opcode == UInt8(0) && throw(SpecificationError(
                "compile_tape: unsupported unary operator `:$op_sym`.";
                context="compile_tape"))
            r1 = _compile_sym_node!(ops, consts, const_map, cse_map, reg_counter,
                                    se.args[1], endog_idx, exog_idx, param_idx)
            reg_counter[] += Int32(1)
            dst = reg_counter[]
            push!(ops, TapeOp(opcode, dst, r1))
        elseif nargs == 2
            # Emit OP_POW_INT for exact integer constant exponents (faster & ForwardDiff-safe at 0)
            if op_sym === :^ && se.args[2].kind === :const
                ev = se.args[2].val::Float64
                if isfinite(ev) && isinteger(ev) && abs(ev) <= 1024.0
                    r1 = _compile_sym_node!(ops, consts, const_map, cse_map, reg_counter,
                                            se.args[1], endog_idx, exog_idx, param_idx)
                    reg_counter[] += Int32(1)
                    dst = reg_counter[]
                    push!(ops, TapeOp(OP_POW_INT, dst, r1, Int32(ev)))
                    cse_map[se] = dst
                    return dst
                end
            end
            opcode = get(_SUPPORTED_BINARY_OPS, op_sym, UInt8(0))
            opcode == UInt8(0) && throw(SpecificationError(
                "compile_tape: unsupported binary operator `:$op_sym`.";
                context="compile_tape"))
            r1 = _compile_sym_node!(ops, consts, const_map, cse_map, reg_counter,
                                    se.args[1], endog_idx, exog_idx, param_idx)
            r2 = _compile_sym_node!(ops, consts, const_map, cse_map, reg_counter,
                                    se.args[2], endog_idx, exog_idx, param_idx)
            reg_counter[] += Int32(1)
            dst = reg_counter[]
            push!(ops, TapeOp(opcode, dst, r1, r2))
        elseif nargs == 3
            opcode = get(_SUPPORTED_TERNARY_OPS, op_sym, UInt8(0))
            opcode == UInt8(0) && throw(SpecificationError(
                "compile_tape: unsupported ternary operator `:$op_sym`.";
                context="compile_tape"))
            r1 = _compile_sym_node!(ops, consts, const_map, cse_map, reg_counter,
                                    se.args[1], endog_idx, exog_idx, param_idx)
            r2 = _compile_sym_node!(ops, consts, const_map, cse_map, reg_counter,
                                    se.args[2], endog_idx, exog_idx, param_idx)
            r3 = _compile_sym_node!(ops, consts, const_map, cse_map, reg_counter,
                                    se.args[3], endog_idx, exog_idx, param_idx)
            reg_counter[] += Int32(1)
            dst = reg_counter[]
            push!(ops, TapeOp(opcode, dst, r1, r2, r3))
        else
            throw(SpecificationError(
                "compile_tape: operator `:$op_sym` with $nargs arguments is not supported.";
                context="compile_tape"))
        end
    else
        throw(SpecificationError(
            "compile_tape: unlowered SymExpr node kind `:$k` (val = $(se.val)).";
            context="compile_tape"))
    end

    cse_map[se] = dst
    return dst
end

"""
    compile_tape(exprs, endog_idx, exog_idx, param_idx;
                 n_endog=length(endog_idx), n_exog=length(exog_idx),
                 n_params=length(param_idx), enable_cse=true) -> TapeKernel

Lower a vector of resolved, canonically augmented [`SymExpr`](@ref) trees into
a flat, zero-`eval` `MacroEconometricModels.TapeKernel`.
"""
function compile_tape(
    exprs::AbstractVector{SymExpr},
    endog_idx::Dict{Symbol,Int},
    exog_idx::Dict{Symbol,Int},
    param_idx::Dict{Symbol,Int};
    n_endog::Int=length(endog_idx),
    n_exog::Int=length(exog_idx),
    n_params::Int=length(param_idx),
    enable_cse::Bool=true,
)::TapeKernel
    ops = TapeOp[]
    consts = Float64[]
    const_map = Dict{Float64,Int32}()
    cse_map = Dict{SymExpr,Int32}()
    reg_counter = Ref(Int32(0))

    for (i, expr) in enumerate(exprs)
        r = _compile_sym_node!(ops, consts, const_map, cse_map, reg_counter,
                               expr, endog_idx, exog_idx, param_idx)
        push!(ops, TapeOp(OP_STORE_OUT, r, Int32(i)))
        if !enable_cse
            empty!(cse_map)
        end
    end

    return TapeKernel(ops, consts, Int(reg_counter[]), length(exprs), n_endog, n_exog, n_params)
end

# =============================================================================
# Dual-Safe, Bounds-Validated Evaluation
# =============================================================================

@inline _primal_float(x::ForwardDiff.Dual) = _primal_float(ForwardDiff.value(x))
@inline _primal_float(x::Real) = Float64(x)

@inline function _expm1_div(x::T, p::T) where {T<:Real}
    u = p * x
    if abs(_primal_float(u)) < 1e-4
        c6 = one(T) / T(7)
        c5 = (one(T) + u * c6) / T(6)
        c4 = (one(T) + u * c5) / T(5)
        c3 = (one(T) + u * c4) / T(4)
        c2 = (one(T) + u * c3) / T(3)
        c1 = (one(T) + u * c2) / T(2)
        return x * (one(T) + u * c1)
    else
        return expm1(u) / p
    end
end

@inline function _exec_tape_op!(
    regs::AbstractVector{T},
    op::TapeOp,
    consts::Vector{Float64},
    y_t::AbstractVector,
    y_lag::AbstractVector,
    y_lead::AbstractVector,
    ε::AbstractVector,
    θ::AbstractVector,
) where {T<:Real}
    code = op.op
    @inbounds if code == OP_LOAD_CONST
        regs[op.dst] = T(consts[op.arg1])
    elseif code == OP_LOAD_CUR
        regs[op.dst] = T(y_t[op.arg1])
    elseif code == OP_LOAD_LAG
        regs[op.dst] = T(y_lag[op.arg1])
    elseif code == OP_LOAD_LEAD
        regs[op.dst] = T(y_lead[op.arg1])
    elseif code == OP_LOAD_SHOCK
        regs[op.dst] = T(ε[op.arg1])
    elseif code == OP_LOAD_PARAM
        regs[op.dst] = T(θ[op.arg1])
    elseif code == OP_ADD
        regs[op.dst] = regs[op.arg1] + regs[op.arg2]
    elseif code == OP_SUB
        regs[op.dst] = regs[op.arg1] - regs[op.arg2]
    elseif code == OP_MUL
        regs[op.dst] = regs[op.arg1] * regs[op.arg2]
    elseif code == OP_DIV
        regs[op.dst] = regs[op.arg1] / regs[op.arg2]
    elseif code == OP_POW
        regs[op.dst] = regs[op.arg1] ^ regs[op.arg2]
    elseif code == OP_POW_INT
        regs[op.dst] = regs[op.arg1] ^ Int(op.arg2)
    elseif code == OP_NEG
        regs[op.dst] = -regs[op.arg1]
    elseif code == OP_EXP
        regs[op.dst] = exp(regs[op.arg1])
    elseif code == OP_LOG
        regs[op.dst] = log(regs[op.arg1])
    elseif code == OP_SQRT
        regs[op.dst] = sqrt(regs[op.arg1])
    elseif code == OP_ABS
        regs[op.dst] = abs(regs[op.arg1])
    elseif code == OP_SIN
        regs[op.dst] = sin(regs[op.arg1])
    elseif code == OP_COS
        regs[op.dst] = cos(regs[op.arg1])
    elseif code == OP_TANH
        regs[op.dst] = tanh(regs[op.arg1])
    elseif code == OP_SINH
        regs[op.dst] = sinh(regs[op.arg1])
    elseif code == OP_COSH
        regs[op.dst] = cosh(regs[op.arg1])
    elseif code == OP_EXPM1_DIV
        regs[op.dst] = _expm1_div(regs[op.arg1], regs[op.arg2])
    elseif code == OP_MAX
        regs[op.dst] = max(regs[op.arg1], regs[op.arg2])
    elseif code == OP_MIN
        regs[op.dst] = min(regs[op.arg1], regs[op.arg2])
    elseif code == OP_LT
        regs[op.dst] = ifelse(regs[op.arg1] < regs[op.arg2], one(T), zero(T))
    elseif code == OP_LE
        regs[op.dst] = ifelse(regs[op.arg1] <= regs[op.arg2], one(T), zero(T))
    elseif code == OP_GT
        regs[op.dst] = ifelse(regs[op.arg1] > regs[op.arg2], one(T), zero(T))
    elseif code == OP_GE
        regs[op.dst] = ifelse(regs[op.arg1] >= regs[op.arg2], one(T), zero(T))
    elseif code == OP_EQ
        regs[op.dst] = ifelse(regs[op.arg1] == regs[op.arg2], one(T), zero(T))
    elseif code == OP_IFELSE
        regs[op.dst] = ifelse(regs[op.arg1] != zero(T), regs[op.arg2], regs[op.arg3])
    elseif code == OP_CLAMP
        regs[op.dst] = clamp(regs[op.arg1], regs[op.arg2], regs[op.arg3])
    end
    return nothing
end

"""
    residual!(F, kernel::AbstractResidualKernel, y_t, y_lag, y_lead, ε, θ; regs=Vector{T}(undef, k.n_regs)) -> F

Evaluate compiled structural model residuals in-place into `F` with zero
`Core.eval`, zero `Dict` lookups, and full `ForwardDiff.Dual` propagation
across states, shocks, and parameters.

# Arguments
- `F::AbstractVector{T}`: preallocated output buffer of length `>= kernel.n_out`.
- `kernel::AbstractResidualKernel`: compiled `MacroEconometricModels.TapeKernel` or `MacroEconometricModels.PackedKernel`.
- `y_t::AbstractVector`: contemporaneous endogenous variable vector of length `>= kernel.n_endog`.
- `y_lag::AbstractVector`: lagged endogenous variable vector of length `>= kernel.n_endog`.
- `y_lead::AbstractVector`: lead endogenous variable vector of length `>= kernel.n_endog`.
- `ε::AbstractVector`: exogenous shock vector of length `>= kernel.n_exog`.
- `θ::AbstractVector`: full parameter vector of length `>= kernel.n_params`.

# Keyword Arguments
- `regs::AbstractVector{T}=Vector{T}(undef, k.n_regs)`: optional caller-supplied register scratch workspace of length `>= k.n_regs` for zero-allocation `MacroEconometricModels.TapeKernel` evaluation.

# Returns
- `F`: the mutated residual vector.

# Throws
- `DimensionMismatch`: if `F`, `y_t`, `y_lag`, `y_lead`, `ε`, `θ`, or `regs` is shorter than the kernel dimensions.

# See Also
[`residual`](@ref), `MacroEconometricModels.TapeKernel`, `MacroEconometricModels.PackedKernel`
"""
function residual!(
    F::AbstractVector{T},
    k::TapeKernel,
    y_t::AbstractVector,
    y_lag::AbstractVector,
    y_lead::AbstractVector,
    ε::AbstractVector,
    θ::AbstractVector;
    regs::AbstractVector{T}=Vector{T}(undef, k.n_regs),
) where {T<:Real}
    length(F) >= k.n_out || throw(DimensionMismatch(
        "residual!: output buffer length $(length(F)) < n_out $(k.n_out)."))
    length(y_t) >= k.n_endog || throw(DimensionMismatch(
        "residual!: y_t length $(length(y_t)) < n_endog $(k.n_endog)."))
    length(y_lag) >= k.n_endog || throw(DimensionMismatch(
        "residual!: y_lag length $(length(y_lag)) < n_endog $(k.n_endog)."))
    length(y_lead) >= k.n_endog || throw(DimensionMismatch(
        "residual!: y_lead length $(length(y_lead)) < n_endog $(k.n_endog)."))
    length(ε) >= k.n_exog || throw(DimensionMismatch(
        "residual!: ε length $(length(ε)) < n_exog $(k.n_exog)."))
    length(θ) >= k.n_params || throw(DimensionMismatch(
        "residual!: θ length $(length(θ)) < n_params $(k.n_params)."))
    length(regs) >= k.n_regs || throw(DimensionMismatch(
        "residual!: register buffer length $(length(regs)) < n_regs $(k.n_regs)."))

    ops = k.ops
    consts = k.consts
    @inbounds for idx in eachindex(ops)
        op = ops[idx]
        if op.op == OP_STORE_OUT
            F[op.arg1] = regs[op.dst]
        else
            _exec_tape_op!(regs, op, consts, y_t, y_lag, y_lead, ε, θ)
        end
    end
    return F
end

function residual!(
    F::AbstractVector,
    k::PackedKernel,
    y_t::AbstractVector,
    y_lag::AbstractVector,
    y_lead::AbstractVector,
    ε::AbstractVector,
    θ::AbstractVector,
)
    length(F) >= k.n_out || throw(DimensionMismatch(
        "residual!: output buffer length $(length(F)) < n_out $(k.n_out)."))
    length(y_t) >= k.n_endog || throw(DimensionMismatch(
        "residual!: y_t length $(length(y_t)) < n_endog $(k.n_endog)."))
    length(y_lag) >= k.n_endog || throw(DimensionMismatch(
        "residual!: y_lag length $(length(y_lag)) < n_endog $(k.n_endog)."))
    length(y_lead) >= k.n_endog || throw(DimensionMismatch(
        "residual!: y_lead length $(length(y_lead)) < n_endog $(k.n_endog)."))
    length(ε) >= k.n_exog || throw(DimensionMismatch(
        "residual!: ε length $(length(ε)) < n_exog $(k.n_exog)."))
    length(θ) >= k.n_params || throw(DimensionMismatch(
        "residual!: θ length $(length(θ)) < n_params $(k.n_params)."))
    k.fn!(F, y_t, y_lag, y_lead, ε, θ)
    return F
end

"""
    residual(kernel::AbstractResidualKernel, y_t, y_lag, y_lead, ε, θ) -> Vector

Allocating wrapper around [`residual!`](@ref) promoting the output element type
from `(y_t, y_lag, y_lead, ε, θ)` (supporting `Float32`, `Float64`, and
`ForwardDiff.Dual`).
"""
function residual(
    k::AbstractResidualKernel,
    y_t::AbstractVector,
    y_lag::AbstractVector,
    y_lead::AbstractVector,
    ε::AbstractVector,
    θ::AbstractVector,
)
    T = float(promote_type(eltype(y_t), eltype(y_lag), eltype(y_lead), eltype(ε), eltype(θ)))
    F = Vector{T}(undef, k.n_out)
    residual!(F, k, y_t, y_lag, y_lead, ε, θ)
    return F
end

"""
    _eval_derived_tape!(θ_full, k::TapeKernel, target_indices::Vector{Int}) -> θ_full

Evaluate topologically ordered `:=` derived parameters in-place into `θ_full`,
allowing downstream derived expressions to read earlier derived values directly
from `θ_full` with full `ForwardDiff.Dual` propagation.
"""
function _eval_derived_tape!(
    θ_full::AbstractVector{T},
    k::TapeKernel,
    target_indices::Vector{Int},
) where {T<:Real}
    k.n_out == 0 && return θ_full
    length(θ_full) >= k.n_params || throw(DimensionMismatch(
        "_eval_derived_tape!: θ_full length $(length(θ_full)) < n_params $(k.n_params)."))
    length(target_indices) == k.n_out || throw(DimensionMismatch(
        "_eval_derived_tape!: target_indices length $(length(target_indices)) != n_out $(k.n_out)."))

    regs = Vector{T}(undef, k.n_regs)
    empty_vec = Vector{T}(undef, 0)
    ops = k.ops
    consts = k.consts
    @inbounds for idx in eachindex(ops)
        op = ops[idx]
        if op.op == OP_STORE_OUT
            θ_full[target_indices[op.arg1]] = regs[op.dst]
        else
            _exec_tape_op!(regs, op, consts, empty_vec, empty_vec, empty_vec, empty_vec, θ_full)
        end
    end
    return θ_full
end

const _EMPTY_FLOAT64_VEC = Float64[]

"""
    _eval_ssa_tape!(y, k::TapeKernel, target_indices::Vector{Int}, θ_full;
                    regs=Vector{T}(undef, k.n_regs), ε0=_EMPTY_FLOAT64_VEC) -> y

Evaluate a topologically ordered SSA assignment tape in-place into `y`, storing
each `OP_STORE_OUT` directly into `y[target_indices[i]]` so downstream operations
immediately observe earlier assignments. Bounds-validated and compatible with
`Float64`, `Float32`, and `ForwardDiff.Dual` vectors.
"""
function _eval_ssa_tape!(
    y::AbstractVector{T},
    k::TapeKernel,
    target_indices::Vector{Int},
    θ_full::AbstractVector;
    regs::AbstractVector{T}=Vector{T}(undef, k.n_regs),
    ε0::AbstractVector=_EMPTY_FLOAT64_VEC,
) where {T<:Real}
    k.n_out == 0 && return y
    ny = length(y)
    ny >= k.n_endog || throw(DimensionMismatch(
        "_eval_ssa_tape!: y length $ny < n_endog $(k.n_endog)."))
    length(ε0) >= k.n_exog || throw(DimensionMismatch(
        "_eval_ssa_tape!: ε0 length $(length(ε0)) < n_exog $(k.n_exog)."))
    length(θ_full) >= k.n_params || throw(DimensionMismatch(
        "_eval_ssa_tape!: θ_full length $(length(θ_full)) < n_params $(k.n_params)."))
    length(target_indices) == k.n_out || throw(DimensionMismatch(
        "_eval_ssa_tape!: target_indices length $(length(target_indices)) != n_out $(k.n_out)."))
    length(regs) >= k.n_regs || throw(DimensionMismatch(
        "_eval_ssa_tape!: register buffer length $(length(regs)) < n_regs $(k.n_regs)."))
    @inbounds for i in eachindex(target_indices)
        ti = target_indices[i]
        (1 <= ti <= ny) || throw(BoundsError(y, ti))
    end

    ops = k.ops
    consts = k.consts
    @inbounds for idx in eachindex(ops)
        op = ops[idx]
        if op.op == OP_STORE_OUT
            y[target_indices[op.arg1]] = regs[op.dst]
        else
            _exec_tape_op!(regs, op, consts, y, y, y, ε0, θ_full)
        end
    end
    return y
end
