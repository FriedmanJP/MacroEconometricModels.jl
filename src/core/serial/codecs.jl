# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# ─────────────────────────────────────────────────────────────────────────────
# Field-value flattening & decoding (struct ↔ plain values, INFRA-01 / #1008)
# ─────────────────────────────────────────────────────────────────────────────

# Plain scalar/leaf types that JLD2 stores robustly without custom codecs.
_is_plain_eltype(::Type{S}) where {S} = S <: Union{Number,AbstractString,Symbol,Char,Bool,Enum}

function _is_mem_struct(x)
    x isa Function && return false
    T = typeof(x)
    isstructtype(T) || return false
    return parentmodule(T) === MacroEconometricModels
end

# ─────────────────────────────────────────────────────────────────────────────
# Module resolution (UUID-aware via Base.loaded_modules; zero Main fragility)
# ─────────────────────────────────────────────────────────────────────────────

const _FAST_MODULES = (
    MacroEconometricModels, Base, Core, Main,
    LinearAlgebra, Statistics, Distributions, SpecialFunctions, Dates, SparseArrays,
)

function _encode_module_ref(m::Module)
    pid = Base.PkgId(m)
    return (String(nameof(m)), pid.uuid === nothing ? nothing : string(pid.uuid))
end

function _resolve_module(modname::AbstractString, uuid_str::Union{Nothing,AbstractString}=nothing)::Module
    msym = Symbol(modname)
    for m in _FAST_MODULES
        nameof(m) === msym && return m
    end
    if uuid_str !== nothing && !isempty(uuid_str)
        try
            pid = Base.PkgId(Base.UUID(String(uuid_str)), String(modname))
            haskey(Base.loaded_modules, pid) && return Base.loaded_modules[pid]
        catch
        end
    end
    for (pid, mod) in Base.loaded_modules
        (pid.name == modname || nameof(mod) === msym) && return mod
    end
    if isdefined(Main, msym)
        val = getfield(Main, msym)
        val isa Module && return val
    end
    throw(SerializationError(
        "module '$modname' referenced by the serialized file is not loaded in this session"))
end

# ─────────────────────────────────────────────────────────────────────────────
# Pure-data Type descriptor encoding / decoding (zero Core.eval)
# ─────────────────────────────────────────────────────────────────────────────

const _PRIMITIVE_TYPE_MAP = Dict{String,Type}(
    "Float64" => Float64,
    "Float32" => Float32,
    "Float16" => Float16,
    "Int64" => Int64,
    "Int32" => Int32,
    "Int16" => Int16,
    "Int8" => Int8,
    "UInt64" => UInt64,
    "UInt32" => UInt32,
    "UInt16" => UInt16,
    "UInt8" => UInt8,
    "Bool" => Bool,
    "Symbol" => Symbol,
    "String" => String,
    "Char" => Char,
    "ComplexF64" => ComplexF64,
    "ComplexF32" => ComplexF32,
    "Any" => Any,
    "Nothing" => Nothing,
    "Missing" => Missing,
    "Number" => Number,
    "Real" => Real,
    "AbstractFloat" => AbstractFloat,
    "Integer" => Integer,
    "AbstractString" => AbstractString,
    "Function" => Function,
    "Distribution" => Distribution,
    "UnivariateDistribution" => UnivariateDistribution,
    "MultivariateDistribution" => MultivariateDistribution,
    "MatrixDistribution" => MatrixDistribution,
    "Expr" => Expr,
    "Date" => Date,
    "DateTime" => DateTime,
)

const _PRIMITIVE_TYPE_REV = Dict{Type,String}(v => k for (k, v) in _PRIMITIVE_TYPE_MAP)

function _encode_type_param(p)
    p isa Type && return _encode_type(p)
    p isa Union{Int,Bool,Symbol} && return p
    return "__any__"
end

function _decode_type_param(p)
    p === "__any__" && return Any
    p isa AbstractDict && haskey(p, "__type__") && return _decode_type(p)
    p isa AbstractString && haskey(_PRIMITIVE_TYPE_MAP, p) && return _PRIMITIVE_TYPE_MAP[p]
    return p
end

function _encode_type(T::Type)
    haskey(_PRIMITIVE_TYPE_REV, T) && return _PRIMITIVE_TYPE_REV[T]
    if T isa Union
        return Dict{String,Any}("__type__" => "Union",
                                "types" => Any[_encode_type(t) for t in Base.uniontypes(T)])
    end
    if T === Tuple
        return Dict{String,Any}("__type__" => "Tuple", "params" => nothing)
    end
    if T isa DataType && T <: Tuple
        return Dict{String,Any}("__type__" => "Tuple",
                                "params" => Any[_encode_type_param(p) for p in T.parameters])
    end
    if T isa DataType && T <: Array
        return Dict{String,Any}("__type__" => "Array",
                                "eltype" => _encode_type(eltype(T)),
                                "ndims" => ndims(T))
    end
    if T isa UnionAll
        body = Base.unwrap_unionall(T)
        if body isa DataType && body.name === Array.body.body.name
            ep = body.parameters[1]
            if ep isa Type && !(ep isa TypeVar)
                return Dict{String,Any}("__type__" => "Array",
                                        "eltype" => _encode_type(ep),
                                        "ndims" => nothing)
            end
        end
        if body isa DataType && parentmodule(body) === MacroEconometricModels
            return Dict{String,Any}("__type__" => "MEM",
                                    "name" => String(nameof(body)),
                                    "params" => nothing)
        end
        return "Any"
    end
    if T isa DataType && T <: Dict
        return Dict{String,Any}("__type__" => "Dict",
                                "k" => _encode_type(keytype(T)),
                                "v" => _encode_type(valtype(T)))
    end
    if T isa DataType && T <: Set
        return Dict{String,Any}("__type__" => "Set",
                                "eltype" => _encode_type(eltype(T)))
    end
    if T isa DataType && T <: Pair
        return Dict{String,Any}("__type__" => "Pair",
                                "a" => _encode_type(T.parameters[1]),
                                "b" => _encode_type(T.parameters[2]))
    end
    if T isa DataType && T <: SparseMatrixCSC
        return Dict{String,Any}("__type__" => "SparseMatrixCSC",
                                "tv" => _encode_type(T.parameters[1]),
                                "ti" => _encode_type(T.parameters[2]))
    end
    if T isa DataType && parentmodule(T) === MacroEconometricModels
        ps = isempty(T.parameters) ? nothing : Any[_encode_type_param(p) for p in T.parameters]
        return Dict{String,Any}("__type__" => "MEM",
                                "name" => String(nameof(T)),
                                "params" => ps)
    end
    return "Any"
end

function _decode_type(desc)::Type
    if desc isa AbstractString
        return get(_PRIMITIVE_TYPE_MAP, String(desc), Any)
    end
    desc isa AbstractDict || return Any
    kind = String(get(desc, "__type__", "Any"))
    if kind == "Union"
        ts = Type[_decode_type(t) for t in desc["types"]]
        return Union{ts...}
    elseif kind == "Tuple"
        ps = desc["params"]
        ps === nothing && return Tuple
        dps = Any[_decode_type_param(p) for p in ps]
        return Tuple{dps...}
    elseif kind == "Array"
        E = _decode_type(desc["eltype"])
        nd = desc["ndims"]
        return nd === nothing ? Array{E} : Array{E,Int(nd)}
    elseif kind == "Dict"
        K = _decode_type(desc["k"])
        V = _decode_type(desc["v"])
        return Dict{K,V}
    elseif kind == "Set"
        E = _decode_type(desc["eltype"])
        return Set{E}
    elseif kind == "Pair"
        A = _decode_type(desc["a"])
        B = _decode_type(desc["b"])
        return Pair{A,B}
    elseif kind == "SparseMatrixCSC"
        Tv = _decode_type(desc["tv"])
        Ti = _decode_type(desc["ti"])
        return SparseMatrixCSC{Tv,Ti}
    elseif kind == "MEM"
        Tw = _resolve_ser_type(String(desc["name"]))
        ps = desc["params"]
        ps === nothing && return Tw
        return _apply_type_params(Tw, ps)
    end
    return Any
end

function _encode_type_params(::Type{T}) where {T}
    T isa DataType || return nothing
    isempty(T.parameters) && return nothing
    return Any[_encode_type_param(p) for p in T.parameters]
end

function _apply_type_params(Tw, raw_params)
    (raw_params === nothing || !(Tw isa UnionAll)) && return Tw
    ps = Any[_decode_type_param(p) for p in raw_params]
    # Only instantiate when every type parameter resolved cleanly (skip Any placeholders
    # produced for concrete closure/callable type parameters).
    any(p -> p === Any, ps) && return Tw
    try
        return Tw{ps...}
    catch
        for k in (length(ps) - 1):-1:1
            try
                return Tw{ps[1:k]...}
            catch
            end
        end
        return Tw
    end
end

# Coerce a decoded value to match an expected container element/value type `E`.
function _coerce_val(E::Type, v)
    Base.has_free_typevars(E) && return v
    v isa E && return v
    if E === Symbol && v isa AbstractString
        return Symbol(v)
    elseif E <: AbstractFloat && v isa Real
        return convert(E, v)
    elseif E <: Integer && v isa Integer
        return convert(E, v)
    elseif E <: AbstractString && v isa AbstractString
        return convert(E, v)
    elseif E <: Pair && v isa Pair
        A = E isa DataType ? E.parameters[1] : Any
        B = E isa DataType ? E.parameters[2] : Any
        return Pair{A,B}(_coerce_val(A, v.first), _coerce_val(B, v.second))
    elseif E <: Tuple && v isa Tuple && E isa DataType && length(E.parameters) == length(v)
        return Tuple(_coerce_val(E.parameters[i], v[i]) for i in eachindex(v))
    elseif E <: Array && v isa AbstractArray
        if E isa DataType
            El = eltype(E)
            Nd = ndims(E)
            if ndims(v) == Nd
                out = Array{El,Nd}(undef, size(v)...)
                @inbounds for i in eachindex(v)
                    out[i] = _coerce_val(El, v[i])
                end
                return out
            end
        elseif E isa UnionAll
            body = Base.unwrap_unionall(E)
            if body isa DataType && body.name === Array.body.body.name
                El = body.parameters[1]
                if El isa Type && !(El isa TypeVar)
                    out = Array{El}(undef, size(v)...)
                    @inbounds for i in eachindex(v)
                        out[i] = _coerce_val(El, v[i])
                    end
                    return out
                end
            end
        end
    elseif E <: Dict && v isa AbstractDict && E isa DataType
        K, V = keytype(E), valtype(E)
        d = Dict{K,V}()
        for (dk, dv) in v
            d[_coerce_val(K, dk)] = _coerce_val(V, dv)
        end
        return d
    end
    try
        return convert(E, v)
    catch
        return v
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Dedicated leaf codecs
# ─────────────────────────────────────────────────────────────────────────────

_ser_field(x::ReproManifest) = _manifest_to_dict(x)
_ser_field(x::AbstractCovarianceEstimator) = _cov_to_dict(x)

function _ser_field(ex::Expr)
    clean = Base.remove_linenums!(deepcopy(ex))
    Dict{String,Any}("__expr__" => String(clean.head),
                     "args" => Any[_ser_expr_arg(a) for a in clean.args])
end
_ser_expr_arg(x::Union{Symbol,Number,AbstractString,Bool,Nothing}) = x
_ser_expr_arg(x::QuoteNode) = Dict{String,Any}("__quotenode__" => _ser_expr_arg(x.value))
function _ser_expr_arg(x::GlobalRef)
    mname, muuid = _encode_module_ref(x.mod)
    Dict{String,Any}("__globalref__" => [mname, String(x.name)], "uuid" => muuid)
end
_ser_expr_arg(x::Expr) = _ser_field(x)
_ser_expr_arg(x) = throw(SerializationError(
    "Expr leaf of type $(typeof(x)) cannot be serialized; payload must stay plain"))

function _deser_expr(d::AbstractDict)
    args = Any[_deser_expr_arg(a) for a in d["args"]]
    Expr(Symbol(d["__expr__"]), args...)
end
function _deser_globalref(d::AbstractDict)
    pair = d["__globalref__"]
    mod = _resolve_module(String(pair[1]), get(d, "uuid", nothing))
    return GlobalRef(mod, Symbol(pair[2]))
end
_deser_expr_arg(d::AbstractDict) = haskey(d, "__quotenode__") ? QuoteNode(_deser_expr_arg(d["__quotenode__"])) :
    haskey(d, "__globalref__") ? _deser_globalref(d) :
    haskey(d, "__expr__") ? _deser_expr(d) : _deser_field(d)
_deser_expr_arg(x) = x

function _ser_field(nt::NamedTuple)
    Dict{String,Any}("__namedtuple__" => true,
                     "keys" => String[string(k) for k in keys(nt)],
                     "values" => Any[_ser_field(v) for v in values(nt)])
end
function _deser_namedtuple(d::AbstractDict)
    ks = Symbol.(d["keys"])
    vs = Tuple(_deser_field(v) for v in d["values"])
    NamedTuple{Tuple(ks)}(vs)
end

_ser_field(p::Pair) = Dict{String,Any}("__pair__" => true,
    "first" => _ser_field(p.first), "second" => _ser_field(p.second))
_deser_pair(d::AbstractDict) = _deser_field(d["first"]) => _deser_field(d["second"])

function _is_named_function(f::Function)
    n = nameof(f)
    startswith(string(n), "#") && return false
    m = parentmodule(f)
    isdefined(m, n) && getfield(m, n) === f
end

# Strict by default (INFRA-01 #1008): never silently drop anonymous closures.
function _ser_field(f::Function)
    _is_named_function(f) || throw(SerializationError(
        "anonymous function $(typeof(f)) cannot be serialized; define it as a named function or a callable struct"))
    mname, muuid = _encode_module_ref(parentmodule(f))
    Dict{String,Any}("__function__" => String(nameof(f)),
                     "module" => mname,
                     "uuid" => muuid)
end

function _deser_function(d::AbstractDict)
    modname = String(d["module"]); fname = Symbol(d["__function__"])
    mod = _resolve_module(modname, get(d, "uuid", nothing))
    isdefined(mod, fname) && return getfield(mod, fname)
    throw(SerializationError(
        "function '$modname.$fname' referenced by the file is not defined in this session"))
end

function _assert_named_function_constraint(c::FunctionConstraint)
    _is_named_function(c.g) || throw(SerializationError(
        "FunctionConstraint :$(c.name) wraps an anonymous function; define it as a named function to make the OPP result saveable"))
    return c
end
function _ser_field(c::FunctionConstraint)
    _assert_named_function_constraint(c)
    return _struct_to_dict(c)
end

function _assert_serializable_ip_callables(ip::IndividualProblem)
    for (val, name) in (
        (ip.utility, "utility"),
        (ip.utility_prime, "utility_prime"),
        (ip.utility_prime_inv, "utility_prime_inv"),
        (ip.budget_fn, "budget_fn"),
        (ip.adjustment_cost, "adjustment_cost"),
    )
        if val isa Function && !_is_named_function(val)
            throw(SerializationError(
                "IndividualProblem.$name is an anonymous function; save_model needs a named function or a callable struct (see CRRAUtility)"))
        end
    end
    return nothing
end
function _ser_field(ip::IndividualProblem)
    _assert_serializable_ip_callables(ip)
    return _struct_to_dict(ip)
end

function _assert_ssj_callable(val, kind::AbstractString, name::Symbol, field::AbstractString)
    if val isa Function
        _is_named_function(val) && return nothing
        throw(SerializationError(
            "$kind :$name has an anonymous $field; define it as a named function or a callable struct to make the model saveable"))
    end
    _is_mem_struct(val) && return nothing
    throw(SerializationError(
        "$kind :$name has an anonymous $field; define it as a named function or a callable struct to make the model saveable"))
end

function _to_serializable(b::SimpleBlock)
    _assert_ssj_callable(b.f, "SimpleBlock", b.name, "f")
    return _capture_fields(b)
end
function _to_serializable(b::MitBlock)
    _assert_ssj_callable(b.evaluate, "MitBlock", b.name, "evaluate")
    return _capture_fields(b)
end

function _assert_serializable_dcegm_callables(prob::DCEGMProblem)
    for (val, name) in (
        (prob.utility, "utility"),
        (prob.utility_prime, "utility_prime"),
        (prob.utility_prime_inv, "utility_prime_inv"),
        (prob.income, "income"),
    )
        if val isa Function && !_is_named_function(val)
            throw(SerializationError(
                "DCEGMProblem.$name is an anonymous function; save_model needs a named function or a callable struct (see CRRAUtility)"))
        end
    end
    return nothing
end
function _to_serializable(prob::DCEGMProblem)
    _assert_serializable_dcegm_callables(prob)
    return _capture_fields(prob)
end
function _ser_field(prob::DCEGMProblem)
    _assert_serializable_dcegm_callables(prob)
    return _struct_to_dict(prob)
end

function _to_serializable(s::IntermediarySystem)
    for pr in s.aggregation
        if pr.second isa Function && !_is_named_function(pr.second)
            throw(SerializationError(
                "IntermediarySystem.aggregation[:$(pr.first)] is an anonymous function; save_model needs a named function or a callable struct"))
        end
    end
    return _capture_fields(s)
end

# StateSpaceModel.builder is a documented transient construction closure that
# reloads as `nothing` (not persisted across sessions).
function _to_serializable(m::StateSpaceModel)
    d = Dict{String,Any}()
    for f in fieldnames(typeof(m))
        d[String(f)] = (f === :builder) ? nothing : _ser_field(getfield(m, f))
    end
    return d
end

# ─────────────────────────────────────────────────────────────────────────────
# Sparse, Factorization, Dates, Ranges, Sets, LinearAlgebra wrappers
# ─────────────────────────────────────────────────────────────────────────────

function _ser_field(S::SparseMatrixCSC)
    Dict{String,Any}("__sparse__" => true, "m" => S.m, "n" => S.n,
                     "colptr" => S.colptr, "rowval" => S.rowval, "nzval" => S.nzval)
end
_deser_sparse(d::AbstractDict) = SparseMatrixCSC(Int(d["m"]), Int(d["n"]),
    Vector{Int}(d["colptr"]), Vector{Int}(d["rowval"]), d["nzval"])

_ser_field(::Factorization) = nothing

_ser_field(d::Date) = Dict{String,Any}("__date__" => Dates.value(d))
_deser_date(d::AbstractDict) = Date(Dates.UTInstant{Day}(Day(Int64(d["__date__"]))))

_ser_field(dt::DateTime) = Dict{String,Any}("__datetime__" => Dates.value(dt))
_deser_datetime(d::AbstractDict) = DateTime(Dates.UTInstant{Millisecond}(Millisecond(Int64(d["__datetime__"]))))

_ser_field(r::UnitRange) = Dict{String,Any}("__unitrange__" => true, "start" => r.start, "stop" => r.stop)
_deser_unitrange(d::AbstractDict) = (d["start"]):(d["stop"])

_ser_field(r::StepRange) = Dict{String,Any}("__steprange__" => true,
    "start" => r.start, "step" => r.step, "stop" => r.stop)
_deser_steprange(d::AbstractDict) = (d["start"]):(d["step"]):(d["stop"])

_ser_field(r::LinRange) = Dict{String,Any}("__linrange__" => true,
    "start" => r.start, "stop" => r.stop, "len" => r.len)
_deser_linrange(d::AbstractDict) = LinRange(d["start"], d["stop"], Int(d["len"]))

_ser_field(r::StepRangeLen) = Dict{String,Any}("__steprangelen__" => true,
    "first" => first(r), "last" => last(r), "len" => length(r))
_deser_steprangelen(d::AbstractDict) = range(d["first"], d["last"]; length=Int(d["len"]))

function _ser_field(s::AbstractSet)
    Dict{String,Any}("__set__" => true,
                     "eltype" => _encode_type(eltype(s)),
                     "elements" => Any[_ser_field(x) for x in s])
end
function _deser_set(d::AbstractDict)
    E = _decode_type(d["eltype"])
    out = Set{E}()
    for v in d["elements"]
        push!(out, _coerce_val(E, _deser_field(v)))
    end
    return out
end

_ser_field(A::SubArray) = _ser_field(collect(A))

_ser_field(A::Symmetric) = Dict{String,Any}("__symmetric__" => true,
    "data" => _ser_field(parent(A)), "uplo" => String(string(A.uplo)))
_deser_symmetric(d::AbstractDict) = Symmetric(_deser_field(d["data"]), Symbol(d["uplo"]))

_ser_field(A::Hermitian) = Dict{String,Any}("__hermitian__" => true,
    "data" => _ser_field(parent(A)), "uplo" => String(string(A.uplo)))
_deser_hermitian(d::AbstractDict) = Hermitian(_deser_field(d["data"]), Symbol(d["uplo"]))

_ser_field(A::Diagonal) = Dict{String,Any}("__diagonal__" => true, "diag" => _ser_field(A.diag))
_deser_diagonal(d::AbstractDict) = Diagonal(_deser_field(d["diag"]))

_ser_field(A::Adjoint) = Dict{String,Any}("__adjoint__" => true, "parent" => _ser_field(parent(A)))
_deser_adjoint(d::AbstractDict) = adjoint(_deser_field(d["parent"]))

_ser_field(A::Transpose) = Dict{String,Any}("__transpose__" => true, "parent" => _ser_field(parent(A)))
_deser_transpose(d::AbstractDict) = transpose(_deser_field(d["parent"]))

_ser_field(A::UpperTriangular) = Dict{String,Any}("__uppertriangular__" => true, "data" => _ser_field(parent(A)))
_deser_uppertriangular(d::AbstractDict) = UpperTriangular(_deser_field(d["data"]))

_ser_field(A::LowerTriangular) = Dict{String,Any}("__lowertriangular__" => true, "data" => _ser_field(parent(A)))
_deser_lowertriangular(d::AbstractDict) = LowerTriangular(_deser_field(d["data"]))

# ─────────────────────────────────────────────────────────────────────────────
# Expanded Distributions.jl codecs (univariate, multivariate, matrix, mixture)
# ─────────────────────────────────────────────────────────────────────────────

const _STANDARD_DIST_NAMES = (
    :Normal, :Gamma, :Beta, :InverseGamma, :Uniform, :LogNormal, :Exponential,
    :TDist, :Cauchy, :Chisq, :FDist, :Laplace, :Logistic, :Weibull, :Pareto,
    :Rayleigh, :Geometric, :Poisson, :Binomial, :NegativeBinomial, :Bernoulli,
    :BetaPrime, :Erlang, :Frechet, :GeneralizedExtremeValue, :GeneralizedPareto,
    :Gumbel, :InverseGaussian, :Levy, :LogitNormal, :NoncentralChisq,
    :NoncentralF, :NoncentralT, :PGeneralizedGaussian, :Semicircle, :SkewNormal,
    :SymTriangularDist, :TriangularDist, :Arcsine, :NormalCanon,
    :NormalInverseGaussian,
)

const _DISTRIBUTION_CTORS = let d = Dict{String,Function}()
    for sym in _STANDARD_DIST_NAMES
        if isdefined(Distributions, sym)
            T = getfield(Distributions, sym)
            d[String(sym)] = (ps) -> T(ps...)
        end
    end
    d
end

_sym_matrix(M::AbstractMatrix) = Symmetric(0.5 .* (Matrix{Float64}(M) .+ Matrix{Float64}(M)'))

function _ser_field(d::Distribution)
    if d isa InverseGamma1
        return Dict{String,Any}("__distribution__" => "InverseGamma1",
                                "s" => d.s, "nu" => d.nu)
    elseif d isa LocationScale
        return Dict{String,Any}("__distribution__" => "Affine",
                                "mu" => d.μ, "sigma" => d.σ,
                                "base" => _ser_field(d.ρ))
    elseif d isa Truncated
        return Dict{String,Any}("__distribution__" => "Truncated",
                                "lower" => d.lower, "upper" => d.upper,
                                "base" => _ser_field(d.untruncated))
    elseif d isa MvNormal
        return Dict{String,Any}("__distribution__" => "MvNormal",
                                "mu" => Vector{Float64}(Distributions.mean(d)),
                                "Sigma" => Matrix{Float64}(Distributions.cov(d)))
    elseif d isa MvTDist
        return Dict{String,Any}("__distribution__" => "MvTDist",
                                "df" => Float64(d.df),
                                "mu" => Vector{Float64}(d.μ),
                                "Sigma" => Matrix{Float64}(d.Σ))
    elseif d isa Wishart
        return Dict{String,Any}("__distribution__" => "Wishart",
                                "df" => Float64(d.df),
                                "S" => Matrix{Float64}(d.S))
    elseif d isa InverseWishart
        return Dict{String,Any}("__distribution__" => "InverseWishart",
                                "df" => Float64(d.df),
                                "Psi" => Matrix{Float64}(d.Ψ))
    elseif d isa Dirichlet
        return Dict{String,Any}("__distribution__" => "Dirichlet",
                                "alpha" => Vector{Float64}(d.alpha))
    elseif d isa LKJ
        return Dict{String,Any}("__distribution__" => "LKJ",
                                "d" => Int(d.d), "eta" => Float64(d.η))
    elseif d isa Distributions.Product
        return Dict{String,Any}("__distribution__" => "Product",
                                "v" => Any[_ser_field(c) for c in d.v])
    elseif d isa MixtureModel
        return Dict{String,Any}("__distribution__" => "MixtureModel",
                                "components" => Any[_ser_field(c) for c in Distributions.components(d)],
                                "probs" => Vector{Float64}(Distributions.probs(d)))
    end
    name = string(nameof(typeof(d)))
    if haskey(_DISTRIBUTION_CTORS, name)
        return Dict{String,Any}("__distribution__" => name,
                                "params" => collect(Distributions.params(d)))
    end
    throw(SerializationError(
        "Distribution subtype $(typeof(d)) cannot be serialized; only standard " *
        "Distributions.jl types (plus InverseGamma1, affine, truncated, and mixture wrappers) are supported"))
end

function _deser_distribution(d::AbstractDict)
    name = String(d["__distribution__"])
    if name == "InverseGamma1"
        return InverseGamma1(d["s"], d["nu"])
    elseif name == "Affine"
        return d["mu"] + d["sigma"] * _deser_field(d["base"])
    elseif name == "Truncated"
        return truncated(_deser_field(d["base"]), d["lower"], d["upper"])
    elseif name == "MvNormal"
        return MvNormal(Vector{Float64}(_deser_field(d["mu"])),
                        _sym_matrix(_deser_field(d["Sigma"])))
    elseif name == "MvTDist"
        return MvTDist(Float64(d["df"]), Vector{Float64}(_deser_field(d["mu"])),
                       Matrix(_sym_matrix(_deser_field(d["Sigma"]))))
    elseif name == "Wishart"
        return Wishart(Float64(d["df"]), Matrix(_sym_matrix(_deser_field(d["S"]))))
    elseif name == "InverseWishart"
        return InverseWishart(Float64(d["df"]), Matrix(_sym_matrix(_deser_field(d["Psi"]))))
    elseif name == "Dirichlet"
        return Dirichlet(Vector{Float64}(_deser_field(d["alpha"])))
    elseif name == "LKJ"
        return LKJ(Int(d["d"]), Float64(d["eta"]))
    elseif name == "Product"
        cs = UnivariateDistribution[_deser_field(c) for c in d["v"]]
        return Distributions.product_distribution(cs)
    elseif name == "MixtureModel"
        cs = [_deser_field(c) for c in d["components"]]
        ps = Vector{Float64}(_deser_field(d["probs"]))
        E = typeof(first(cs))
        if all(c -> typeof(c) === E, cs)
            return MixtureModel(E[c for c in cs], ps)
        end
        return MixtureModel(Distribution[c for c in cs], ps)
    elseif haskey(_DISTRIBUTION_CTORS, name)
        return _DISTRIBUTION_CTORS[name](_deser_field(d["params"]))
    end
    throw(SerializationError("unknown distribution '$name' in serialized payload"))
end

# ─────────────────────────────────────────────────────────────────────────────
# Generic recursive field encoder (with exact typed container preservation)
# ─────────────────────────────────────────────────────────────────────────────

function _ser_field(x)
    x === nothing && return nothing
    x isa Missing && return missing
    x isa Enum && return x
    (x isa Number || x isa AbstractString || x isa Symbol || x isa Char) && return x
    if x isa AbstractArray
        E = eltype(x)
        if _is_plain_eltype(E)
            return x
        end
        return Dict{String,Any}(
            "__typed_array__" => true,
            "eltype" => _encode_type(E),
            "size" => collect(Int, size(x)),
            "data" => Any[_ser_field(v) for v in x],
        )
    end
    x isa Tuple && return map(_ser_field, x)
    if x isa AbstractDict
        K, V = keytype(x), valtype(x)
        if _is_plain_eltype(K) && _is_plain_eltype(V) && !isempty(x)
            return x
        end
        return Dict{String,Any}(
            "__typed_dict__" => true,
            "key_type" => _encode_type(K),
            "val_type" => _encode_type(V),
            "keys" => Any[_ser_field(k) for k in keys(x)],
            "vals" => Any[_ser_field(v) for v in values(x)],
        )
    end
    _is_mem_struct(x) && return _struct_to_dict(x)
    return x
end

function _capture_fields(m)
    d = Dict{String,Any}()
    for f in serial_fields(typeof(m))
        d[String(f)] = _ser_field(getfield(m, f))
    end
    return d
end

function _struct_to_dict(m)
    d = _to_serializable(m)
    d["__struct__"] = String(nameof(typeof(m)))
    tp = _encode_type_params(typeof(m))
    tp !== nothing && (d["__type_params__"] = tp)
    return d
end

_extract_manifest(m) = hasfield(typeof(m), :manifest) ? getfield(m, :manifest) : nothing

function _cov_to_dict(c::AbstractCovarianceEstimator)
    d = Dict{String,Any}("__estimator__" => string(nameof(typeof(c))))
    for f in fieldnames(typeof(c))
        d[String(f)] = getfield(c, f)
    end
    return d
end

function _cov_from_dict(d::AbstractDict)
    name = String(d["__estimator__"])
    if name == "NeweyWestEstimator"
        return NeweyWestEstimator(Int(d["bandwidth"]), _as_symbol(d["kernel"]), Bool(d["prewhiten"]))
    elseif name == "WhiteEstimator"
        return WhiteEstimator(_as_symbol(get(d, "variant", :hc0)))
    elseif name == "DriscollKraayEstimator"
        return DriscollKraayEstimator(Int(d["bandwidth"]), _as_symbol(d["kernel"]))
    end
    throw(SerializationError("unknown covariance estimator '$name' in serialized LPModel"))
end

# ─────────────────────────────────────────────────────────────────────────────
# Field-value reconstruction (plain values → exact typed Julia values)
# ─────────────────────────────────────────────────────────────────────────────

function _narrow_decoded_array(vals::AbstractArray)
    isempty(vals) && return vals
    E = typeof(first(vals))
    isconcretetype(E) || return vals
    all(v -> typeof(v) === E, vals) || return vals
    eltype(vals) === E && return vals
    out = similar(vals, E)
    copyto!(out, vals)
    return out
end

_narrow_concrete(a::AbstractArray) = _narrow_decoded_array(a)

function _deser_typed_array(d::AbstractDict)
    E = _decode_type(d["eltype"])
    sz = Tuple(Int.(d["size"]))
    raw = d["data"]
    out = Array{E}(undef, sz...)
    @inbounds for i in eachindex(raw)
        out[i] = _coerce_val(E, _deser_field(raw[i]))
    end
    return out
end

function _deser_typed_dict(d::AbstractDict)
    K = _decode_type(d["key_type"])
    V = _decode_type(d["val_type"])
    out = Dict{K,V}()
    ks = d["keys"]; vs = d["vals"]
    @inbounds for i in eachindex(ks)
        out[_coerce_val(K, _deser_field(ks[i]))] = _coerce_val(V, _deser_field(vs[i]))
    end
    return out
end

function _deser_field(x)
    if x isa AbstractDict
        haskey(x, "__typed_array__")   && return _deser_typed_array(x)
        haskey(x, "__typed_dict__")    && return _deser_typed_dict(x)
        haskey(x, "__expr__")          && return _deser_expr(x)
        haskey(x, "__quotenode__")     && return QuoteNode(_deser_expr_arg(x["__quotenode__"]))
        haskey(x, "__globalref__")     && return _deser_globalref(x)
        haskey(x, "__namedtuple__")    && return _deser_namedtuple(x)
        haskey(x, "__pair__")          && return _deser_pair(x)
        haskey(x, "__function__")      && return _deser_function(x)
        haskey(x, "__sparse__")        && return _deser_sparse(x)
        haskey(x, "__date__")          && return _deser_date(x)
        haskey(x, "__datetime__")      && return _deser_datetime(x)
        haskey(x, "__unitrange__")     && return _deser_unitrange(x)
        haskey(x, "__steprange__")     && return _deser_steprange(x)
        haskey(x, "__linrange__")      && return _deser_linrange(x)
        haskey(x, "__steprangelen__")  && return _deser_steprangelen(x)
        haskey(x, "__set__")           && return _deser_set(x)
        haskey(x, "__symmetric__")     && return _deser_symmetric(x)
        haskey(x, "__hermitian__")     && return _deser_hermitian(x)
        haskey(x, "__diagonal__")      && return _deser_diagonal(x)
        haskey(x, "__adjoint__")       && return _deser_adjoint(x)
        haskey(x, "__transpose__")     && return _deser_transpose(x)
        haskey(x, "__uppertriangular__") && return _deser_uppertriangular(x)
        haskey(x, "__lowertriangular__") && return _deser_lowertriangular(x)
        haskey(x, "__distribution__")  && return _deser_distribution(x)
        haskey(x, "__manifest__")      && return _manifest_from_dict(x)
        haskey(x, "__estimator__")     && return _cov_from_dict(x)
        haskey(x, "__struct__")        && return _deser_struct(x)
        _is_plain_eltype(valtype(x)) && return x
        return Dict(k => _deser_field(v) for (k, v) in x)
    end
    if x isa AbstractArray
        _is_plain_eltype(eltype(x)) && return x
        mapped = map(_deser_field, x)
        return mapped isa AbstractArray ? _narrow_decoded_array(mapped) : mapped
    end
    x isa Tuple && return map(_deser_field, x)
    return x
end

function _assert_plain_payload(x)
    if x isa AbstractDict
        foreach(_assert_plain_payload, values(x)); return
    end
    if x isa AbstractArray
        _is_plain_eltype(eltype(x)) && return
        foreach(_assert_plain_payload, x); return
    end
    x isa Tuple && (foreach(_assert_plain_payload, x); return)
    x isa Union{Number,AbstractString,Symbol,Char,Bool,Enum,Nothing,Missing} && return
    throw(SerializationError("non-plain payload leaf $(typeof(x))"))
end
