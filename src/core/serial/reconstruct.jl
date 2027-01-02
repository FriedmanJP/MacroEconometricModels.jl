# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# ─────────────────────────────────────────────────────────────────────────────
# Declarative Serialization Schema Protocol (INFRA-01 / #1008)
# ─────────────────────────────────────────────────────────────────────────────

"""
    serial_fields(::Type{T}) -> Tuple{Vararg{Symbol}}

Return the ordered tuple of struct field names serialized for type `T` by the
JLD2 v2 serialization engine. Defaults to `fieldnames(T)` and may be specialized
for types that omit transient caches (such as `Economy`).

# Arguments
- `::Type{T}`: Concrete or abstract model/result type.

# Returns
- `Tuple{Vararg{Symbol}}`: Field names written into and read from the JLD2 payload group.

# See Also
[`serial_construct`](@ref), [`save_model`](@ref), [`load_model`](@ref)
"""
serial_fields(::Type{T}) where {T} = fieldnames(T)
serial_fields(::Type{<:Economy}) = (:name, :blocks, :ir)
serial_fields(::Type{EquationBlock}) = (:ir,)
serial_fields(::Type{AgentBlock}) = (:ir,)

_as_symbol(x::Symbol) = x
_as_symbol(x::AbstractString) = Symbol(x)

function _resolve_ser_type(name::AbstractString)
    sym = Symbol(name)
    isdefined(MacroEconometricModels, sym) || throw(SerializationError(
        "serialized nested type '$name' is not defined in this build of MacroEconometricModels"))
    T = getfield(MacroEconometricModels, sym)
    T isa Type || throw(SerializationError("serialized type tag '$name' does not name a type"))
    return T
end

_deser_struct(d::AbstractDict) =
    _from_serializable(_resolve_ser_type(String(d["__struct__"])), d, SERIALIZATION_FORMAT_VERSION)

function _infer_float_param(args)
    for a in args
        P = _infer_float_param_value(a)
        P !== nothing && return P
    end
    return nothing
end

function _infer_float_param_value(a)
    a isa AbstractFloat && return typeof(a)
    if a isa AbstractArray
        E = eltype(a)
        E <: AbstractFloat && return E
        E <: Complex{<:AbstractFloat} && return real(E)
        a isa AbstractRange && return nothing
        return _infer_float_param(a)
    elseif a isa Tuple || a isa NamedTuple || a isa AbstractDict
        return _infer_float_param(a isa Tuple ? a : values(a))
    elseif isstructtype(typeof(a)) && !(a isa Symbol || a isa AbstractString || a isa Function || a isa Type || a isa Module)
        for p in typeof(a).parameters
            p isa DataType && p <: AbstractFloat && return p
        end
        for i in 1:nfields(a)
            isdefined(a, i) || continue
            P = _infer_float_param_value(getfield(a, i))
            P !== nothing && return P
        end
    end
    return nothing
end

function _coerce_struct_args(C, vals::Vector{Any})
    body = Base.unwrap_unionall(C)
    (body isa DataType && fieldcount(body) == length(vals)) || return vals
    return Any[(FT = fieldtype(body, i); FT isa Type && !Base.has_free_typevars(FT) ?
                _coerce_val(FT, vals[i]) : vals[i]) for i in eachindex(vals)]
end

function _try_construct(C, fnames::Tuple, raw_vals::Vector{Any})
    vals = _coerce_struct_args(C, raw_vals)
    n = length(vals)
    try return (true, C(vals...)) catch e; (e isa MethodError || e isa TypeError) || rethrow() end
    try return (true, C(; NamedTuple{fnames}(Tuple(vals))...)) catch e; (e isa MethodError || e isa TypeError) || rethrow() end
    tried_k = Set{Int}()
    for m in methods(C)
        k = m.nargs - 1
        (0 < k < n && !(k in tried_k)) || continue
        kws = try Base.kwarg_decl(m) catch; Symbol[] end
        isempty(kws) && continue
        push!(tried_k, k)
        kw_nt = NamedTuple{fnames[(k + 1):end]}(Tuple(vals[(k + 1):end]))
        try return (true, C(vals[1:k]...; kw_nt...)) catch e; (e isa MethodError || e isa TypeError) || rethrow() end
    end
    return (false, nothing)
end

function _generic_construct(T, args; type_params=nothing)
    fnames = fieldnames(T)
    vals = Any[a for a in args]
    candidates = Any[]
    if type_params !== nothing && T isa UnionAll
        Tc = _apply_type_params(T, type_params)
        Tc !== T && push!(candidates, Tc)
    end
    if T isa UnionAll
        P = _infer_float_param(vals)
        if P !== nothing
            try Tp = T{P}; !(Tp in candidates) && push!(candidates, Tp) catch; end
        end
    end
    !(T in candidates) && push!(candidates, T)
    for C in candidates
        ok, res = _try_construct(C, fnames, vals)
        ok && return res
    end
    return first(candidates)(vals...)
end

"""
    serial_construct(::Type{T}, nt::NamedTuple; type_params=nothing) -> T

Reconstruct an instance of `T` from the deserialized field `NamedTuple` `nt`
and optional `type_params` metadata stored in a JLD2 v2 container.

# Arguments
- `::Type{T}`: Target struct type resolved from the serialization registry.
- `nt::NamedTuple`: Deserialized field values keyed by `serial_fields(T)`.

# Keyword Arguments
- `type_params=nothing`: Optional serialized type parameter tags for `UnionAll` types.

# Returns
- `T`: Reconstructed model or result instance.

# See Also
[`serial_fields`](@ref), [`load_model`](@ref)
"""
serial_construct(::Type{T}, nt::NamedTuple; type_params=nothing) where {T} =
    _generic_construct(T, collect(Any, values(nt)); type_params=type_params)

struct _NoSerialDefault end

"""
    serial_field_default(::Type{T}, ::Val{F})

Optional backward-compatible default value for field `F` of type `T` when
deserializing an older JLD2 v2 payload that predates field `F`. Returns
`_NoSerialDefault()` by default so missing required fields throw `SerializationError`.
"""
serial_field_default(::Type, ::Val) = _NoSerialDefault()

function serial_field_default(::Type{T}, ::Val{:dates}) where {T}
    body = Base.unwrap_unionall(T)
    return (body isa DataType && hasfield(body, :dates) && Nothing <: fieldtype(body, :dates)) ?
           nothing : _NoSerialDefault()
end

function serial_field_default(::Type{T}, ::Val{:varnames}) where {T}
    body = Base.unwrap_unionall(T)
    return (body isa DataType && hasfield(body, :varnames) && Nothing <: fieldtype(body, :varnames)) ?
           nothing : _NoSerialDefault()
end

function serial_field_default(::Type{T}, ::Val{:frequency}) where {T}
    body = Base.unwrap_unionall(T)
    if body isa DataType && hasfield(body, :frequency)
        FT = fieldtype(body, :frequency)
        FT === Frequency && return Other
        Nothing <: FT && return nothing
    end
    return _NoSerialDefault()
end

serial_field_default(::Type{<:CrossSectionData}, ::Val{:obs_labels}) = String[]
serial_field_default(::Type{<:CrossSectionData}, ::Val{:weights}) = nothing
serial_field_default(::Type{<:DIDResult}, ::Val{:band_type}) = :pointwise
serial_field_default(::Type{<:DIDResult}, ::Val{:crit_value}) = NaN
serial_field_default(::Type{<:DIDResult}, ::Val{:group_time_axis}) = :calendar
serial_field_default(::Type{<:DIDResult}, ::Val{:all_times}) = nothing
serial_field_default(::Type{<:DIDResult}, ::Val{:group_time_se}) = nothing
serial_field_default(::Type{<:DIDResult}, ::Val{:cell_ng}) = nothing
serial_field_default(::Type{<:DIDResult}, ::Val{:cell_infl}) = nothing

function _from_serializable(::Type{T}, p::AbstractDict, ::Int) where {T}
    fnames = serial_fields(T)
    vals = Vector{Any}(undef, length(fnames))
    for (i, f) in enumerate(fnames)
        key = String(f)
        if haskey(p, key)
            vals[i] = _deser_field(p[key])
        else
            def = serial_field_default(T, Val(f))
            def isa _NoSerialDefault && throw(SerializationError(
                "field '$key' of $(nameof(T)) is missing from the payload — the file " *
                "was saved by an incompatible schema version. " *
                "Re-create and re-save the object with the current version."))
            vals[i] = def
        end
    end
    return serial_construct(T, NamedTuple{fnames}(Tuple(vals));
                            type_params=get(p, "__type_params__", nothing))
end

# ─────────────────────────────────────────────────────────────────────────────
# Minimal semantic overrides (security allowlist, IR recompile, derived fields)
# ─────────────────────────────────────────────────────────────────────────────

const _SYMEXPR_ALLOWED_KINDS = (:const, :var, :shock, :param, :ident, :ref, :call, :expect)
const _SYMEXPR_ALLOWED_CALLS = (
    :+, :-, :*, :/, :^, :exp, :expm1, :expm1_div, :log, :sqrt, :abs,
    :sin, :cos, :tan, :tanh, :sinh, :cosh,
    :max, :min, :<, :<=, :>, :>=, :(==), :ifelse, :clamp,
)

function serial_construct(::Type{SymExpr}, nt::NamedTuple; type_params=nothing)
    kind = _as_symbol(nt.kind)
    kind in _SYMEXPR_ALLOWED_KINDS || throw(SerializationError("invalid SymExpr kind :$kind"))
    val = nt.val
    if (kind === :var || kind === :shock || kind === :ref) && val isa Tuple && length(val) == 2
        val = (_as_symbol(val[1]), Int(val[2]))
    elseif (kind === :param || kind === :ident || kind === :call) && !(val isa Symbol)
        val = _as_symbol(val)
    end
    kind === :call && ((val isa Symbol && val in _SYMEXPR_ALLOWED_CALLS) ||
        throw(SerializationError("disallowed SymExpr call operator :$val")))
    return SymExpr(kind, val, SymExpr[a for a in nt.args])
end

function serial_construct(::Type{<:Economy}, nt::NamedTuple; type_params=nothing)
    blks = AbstractBlock[nt.blocks...]; ir = nt.ir
    ir isa EconomyIR || throw(SerializationError("Economy.ir is not an EconomyIR"))
    ce = isempty(ir.agents) && all(b -> b isa EquationBlock, blks) ? compile(ir) : nothing
    return Economy(_as_symbol(nt.name), blks, ir, ce)
end

function serial_construct(::Type{EquationBlock}, nt::NamedTuple; type_params=nothing)
    nt.ir isa BlockIR || throw(SerializationError("EquationBlock.ir is not a BlockIR"))
    return EquationBlock(nt.ir)
end

function serial_construct(::Type{AgentBlock}, nt::NamedTuple; type_params=nothing)
    nt.ir isa AgentBlockIR || throw(SerializationError("AgentBlock.ir is not an AgentBlockIR"))
    return AgentBlock(nt.ir)
end

function serial_construct(::Type{<:EconomySteadyState}, nt::NamedTuple; type_params=nothing)
    T = eltype(nt.values) <: AbstractFloat ? eltype(nt.values) :
        (nt.residual_norm isa AbstractFloat ? typeof(nt.residual_norm) : Float64)
    econ = nt.economy
    econ isa Economy || throw(SerializationError("EconomySteadyState.economy is not an Economy"))
    return EconomySteadyState{T}(
        Vector{T}(nt.values), Vector{T}(nt.original), Vector{T}(nt.params),
        T(nt.residual_norm), Bool(nt.converged), econ,
    )
end

serial_construct(::Type{StateTransition}, nt::NamedTuple; type_params=nothing) =
    StateTransition(nt.state_var, nt.gamma, nt.threshold, _as_symbol(nt.method))

serial_construct(::Type{<:HouseholdSystem}, nt::NamedTuple; type_params=nothing) =
    HouseholdSystem{typeof(nt.individual.beta)}(nt.individual, nt.income, nt.grid,
        nt.aggregation, nt.het_params; model=_as_symbol(nt.model), distribution=_as_symbol(nt.distribution))

serial_construct(::Type{<:ObservationModel}, nt::NamedTuple; type_params=nothing) =
    ObservationModel{typeof(nt.hp_lambda)}(nt.name, nt.equations, nt.params,
        _as_symbol(nt.cov_mode), nt.cov_exprs, Bool(nt.cov_is_cholesky),
        _as_symbol(nt.prefilter), nt.hp_lambda)

function serial_construct(::Type{<:PriorSpec}, nt::NamedTuple; type_params=nothing)
    T = eltype(nt.lower) <: AbstractFloat ? eltype(nt.lower) : Float64
    return PriorSpec{T}(Symbol.(nt.param_names),
        Union{Nothing,UnivariateDistribution}[x for x in nt.marginals],
        JointPrior{T}[x for x in nt.joints], Vector{T}(nt.lower), Vector{T}(nt.upper))
end

serial_construct(::Type{<:DSGEStateSpace}, nt::NamedTuple; type_params=nothing) =
    DSGEStateSpace{eltype(nt.G1)}(nt.G1, nt.impact, nt.Z, nt.d, nt.H, nt.Q)

serial_construct(::Type{<:NonlinearStateSpace}, nt::NamedTuple; type_params=nothing) =
    NonlinearStateSpace{eltype(nt.hx)}(
        nt.hx, nt.gx, nt.eta, nt.steady_state, nt.state_indices, nt.control_indices,
        Int(nt.order), nt.hxx, nt.gxx, nt.hsigmasigma, nt.gsigmasigma, nt.hxxx, nt.gxxx,
        nt.hsigmax, nt.gsigmax, nt.hsigmasigmasigma, nt.gsigmasigmasigma, nt.Z, nt.d, nt.H)

serial_construct(::Type{<:ProjectionStateSpace}, nt::NamedTuple; type_params=nothing) =
    ProjectionStateSpace{eltype(nt.coefficients)}(
        nt.coefficients, nt.multi_indices, Int(nt.max_degree), nt.steady_state,
        nt.state_indices, nt.control_indices, nt.impact, nt.state_bounds,
        nt.scale, nt.shift, nt.Z, nt.d, nt.H)

function serial_construct(::Type{<:SSJGEJacobian}, nt::NamedTuple; type_params=nothing)
    T = eltype(nt.H_U) <: AbstractFloat ? eltype(nt.H_U) : Float64
    H_U = Matrix{T}(nt.H_U); fact = lu(H_U; check=false)
    issuccess(fact) || throw(SingularSystemError(
        "load_model: clearing Jacobian H_U for SSJGEJacobian is singular — verify targets $(nt.targets) respond to unknowns $(nt.unknowns)."))
    return SSJGEJacobian{T}(nt.model, Symbol.(nt.unknowns), Symbol.(nt.targets),
        Symbol.(nt.shocks), Int(nt.T_horizon), H_U, Matrix{T}(nt.H_Z), nt.curlyJ, fact)
end

function serial_construct(::Type{<:SimpleBlock}, nt::NamedTuple; type_params=nothing)
    name = _as_symbol(nt.name); _assert_ssj_callable(nt.f, "SimpleBlock", name, "f")
    return SimpleBlock(nt.f; inputs=Symbol.(nt.inputs), outputs=Symbol.(nt.outputs),
                       ss_inputs=nt.ss_inputs, lags=nt.lags, name=name)
end

function serial_construct(::Type{<:HetBlock}, nt::NamedTuple; type_params=nothing)
    T = eltype(nt.steady_state.distribution) <: AbstractFloat ? eltype(nt.steady_state.distribution) : Float64
    return HetBlock(nt.steady_state, nt.individual, nt.grid, nt.income;
                    inputs=Symbol.(nt.inputs), outputs=Symbol.(nt.outputs),
                    name=_as_symbol(nt.name), dx=T(nt.dx))
end

function serial_construct(::Type{<:MitBlock}, nt::NamedTuple; type_params=nothing)
    name = _as_symbol(nt.name); _assert_ssj_callable(nt.evaluate, "MitBlock", name, "evaluate")
    T = valtype(nt.ss_inputs) <: AbstractFloat ? valtype(nt.ss_inputs) : Float64
    return MitBlock(nt.evaluate, T; inputs=Symbol.(nt.inputs), outputs=Symbol.(nt.outputs),
                    ss_inputs=nt.ss_inputs, ss_outputs=nt.ss_outputs, name=name, dx=T(nt.dx))
end

function serial_construct(::Type{<:DCEGMProblem}, nt::NamedTuple; type_params=nothing)
    prob = _generic_construct(DCEGMProblem, collect(Any, values(nt)); type_params=type_params)
    _assert_serializable_dcegm_callables(prob)
    return prob
end

function serial_construct(::Type{<:ObservationTrends}, nt::NamedTuple; type_params=nothing)
    T = Float64
    for v in nt.constants; v isa AbstractFloat && (T = typeof(v); break); end
    _tt(x) = x isa Symbol ? x : (x isa AbstractString ? Symbol(x) : T(x))
    return ObservationTrends{T}(Symbol.(nt.observables),
        Union{T,Symbol}[_tt(x) for x in nt.constants],
        Union{T,Symbol}[_tt(x) for x in nt.linears],
        Union{T,Symbol}[_tt(x) for x in nt.quadratics])
end

# ── Internal _CompiledSpec (pure-data EconomyIR -> TapeKernel; zero Core.eval) ──

function _to_serializable(m::_CompiledSpec)
    d = Dict{String,Any}(
        "endog" => m.endog, "exog" => m.exog, "params" => m.params,
        "param_values" => _ser_field(m.param_values), "n_expect" => m.n_expect,
        "forward_indices" => m.forward_indices, "original_endog" => m.original_endog,
        "augmented" => m.augmented, "max_lag" => m.max_lag, "max_lead" => m.max_lead,
        "linear" => m.linear, "steady_state" => m.steady_state, "varnames" => m.varnames,
        "bellman_utility" => _ser_field(m.bellman_utility), "bellman_beta" => _ser_field(m.bellman_beta),
        "bellman_consumption" => m.bellman_consumption, "bellman_controls" => m.bellman_controls,
        "agents" => _ser_field(m.agents), "ir" => _ser_field(m.ir), "shock_L" => _ser_field(m.shock_L))
    m.ir === nothing && (d["eq_meta"] = Any[Dict{String,Any}(
        "name" => eq.name, "defines" => eq.defines, "expr" => _ser_field(eq.expr),
        "timing" => _ser_field(eq.timing)) for eq in m.equations])
    return d
end

function _from_serializable(::Type{<:_CompiledSpec}, p::AbstractDict, ::Int)
    ss_vec = _deser_field(p["steady_state"]); pv = _deser_field(p["param_values"])
    T = eltype(ss_vec) <: AbstractFloat ? eltype(ss_vec) : (valtype(pv) <: AbstractFloat ? valtype(pv) : Float64)
    endog = Symbol[_as_symbol(s) for s in _deser_field(p["endog"])]
    exog = Symbol[_as_symbol(s) for s in _deser_field(p["exog"])]
    params = Symbol[_as_symbol(s) for s in _deser_field(p["params"])]
    param_values = Dict{Symbol,T}(_as_symbol(k) => convert(T, v) for (k, v) in pv)
    steady_state = isempty(ss_vec) ? T[] : T[convert(T, x) for x in ss_vec]
    varnames = String[string(s) for s in _deser_field(p["varnames"])]
    bc = (c = _deser_field(p["bellman_consumption"]); c === nothing ? nothing : _as_symbol(c))
    bctrls = Symbol[_as_symbol(s) for s in _deser_field(p["bellman_controls"])]
    bu = _deser_field(p["bellman_utility"]); bb = _deser_field(p["bellman_beta"])
    agents = _deser_field(p["agents"])
    agents isa NamedTuple || throw(SerializationError("_CompiledSpec.agents is not a NamedTuple"))
    ir = _deser_field(p["ir"]); linear = Bool(p["linear"])
    if ir isa EconomyIR && isempty(agents) && !isempty(ir.blocks)
        ce = compile(ir)
        θ_free = Float64[haskey(param_values, ce.partition.free_params[j]) ?
            Float64(param_values[ce.partition.free_params[j]]) : ce.param_values[j]
            for j in eachindex(ce.partition.free_params)]
        s64 = _compiled_spec_from_ir(ir, ce, θ_free, Float64.(steady_state);
            linear=linear, include_steady_state=!isempty(steady_state), varnames=varnames,
            bellman_utility=bu, bellman_beta=bb, bellman_consumption=bc, bellman_controls=bctrls)
        T === Float64 && return s64
        return _CompiledSpec{T}(s64.endog, s64.exog, s64.params,
            Dict{Symbol,T}(k => convert(T, v) for (k, v) in s64.param_values),
            s64.equations, s64.n_expect, s64.forward_indices,
            T.(s64.steady_state), s64.ss_fn; original_endog=s64.original_endog,
            original_equations=s64.original_equations, augmented=s64.augmented,
            max_lag=s64.max_lag, max_lead=s64.max_lead, linear=s64.linear,
            bellman_utility=bu, bellman_beta=bb, bellman_consumption=bc,
            bellman_controls=bctrls, agents=agents, ir=ir, shock_L=s64.shock_L,
            compiled=s64.compiled, varnames=varnames)
    end
    eqs = haskey(p, "eq_meta") ?
        _NamedEquation[_NamedEquation(_as_symbol(em["name"]),
            em["defines"] === nothing ? nothing : _as_symbol(em["defines"]),
            _deser_field(em["expr"]), (a, b, c, e, th) -> zero(T);
            timing=get(em, "timing", nothing) === nothing ? _TimingInfo() : _deser_field(em["timing"]))
            for em in p["eq_meta"]] :
        ((!isempty(agents) && isempty(endog)) ? _NamedEquation[] :
         _NamedEquation[_NamedEquation(Symbol("eq_", i), nothing, :(0 + 0), (a, b, c, e, th) -> zero(T))
                        for i in eachindex(endog)])
    return _CompiledSpec{T}(endog, exog, params, param_values, eqs,
        Int(p["n_expect"]), Int[Int(i) for i in _deser_field(p["forward_indices"])], steady_state, nothing;
        original_endog=Symbol[_as_symbol(s) for s in _deser_field(p["original_endog"])],
        augmented=Bool(p["augmented"]), max_lag=Int(p["max_lag"]), max_lead=Int(p["max_lead"]),
        linear=linear, bellman_utility=bu, bellman_beta=bb, bellman_consumption=bc,
        bellman_controls=bctrls, agents=agents, ir=(ir isa EconomyIR ? ir : nothing),
        shock_L=_deser_field(p["shock_L"]), varnames=varnames)
end
