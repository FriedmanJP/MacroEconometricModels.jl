# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

_as_symbol(x::Symbol) = x
_as_symbol(x::AbstractString) = Symbol(x)

# Resolve a nested `__struct__` tag to its concrete type. Nested types need no
# `_SERIALIZABLE_TYPES` entry — they are looked up by name in the package module.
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

# Infer a `T<:AbstractFloat` type parameter from the reconstructed field values
# (the first float scalar/array wins). Recurses into nested arrays, tuples,
# NamedTuples, and dict values. Returns `nothing` for non-float or non-parametric
# types, in which case the un-parameterized constructor is used.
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
        a isa AbstractRange && return nothing  # PathFloorConstraint.horizons may be 1:typemax(Int)
        for x in a
            P = _infer_float_param_value(x)
            P !== nothing && return P
        end
        return nothing
    end
    if a isa Tuple    # e.g. PropensityScoreConfig.trimming::Tuple{T,T}
        for t in a
            P = _infer_float_param_value(t)
            P !== nothing && return P
        end
        return nothing
    end
    if a isa NamedTuple    # e.g. DispersionTest.nb2::NamedTuple{…,NTuple{4,T}}
        for v in values(a)
            P = _infer_float_param_value(v)
            P !== nothing && return P
        end
        return nothing
    end
    if a isa AbstractDict
        for v in values(a)
            P = _infer_float_param_value(v)
            P !== nothing && return P
        end
        return nothing
    end
    if isstructtype(typeof(a)) && !(a isa Symbol || a isa AbstractString || a isa Function || a isa Type || a isa Module)
        T_a = typeof(a)
        for p in T_a.parameters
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

# Construct `T` from positional field values. Parametric types with an inner
# constructor expose only `T{P}(fields...)`; a struct with an un-parameterized
# inner constructor (e.g. `VARModel`) exposes only `T(fields...)`; a struct with
# no inner constructor has both. Try the parameterized form first, fall back.
function _generic_construct(T, args)
    if T isa UnionAll
        P = _infer_float_param(args)
        if P !== nothing
            try
                return T{P}(args...)
            catch e
                (e isa MethodError || e isa TypeError) || rethrow()
            end
        end
    end
    try
        return T(args...)
    catch e
        e isa MethodError || rethrow()
        fnames = fieldnames(T)
        if length(fnames) == length(args)
            return T(; (f => v for (f, v) in zip(fnames, args))...)
        end
        rethrow()
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Per-type reconstruction
# ─────────────────────────────────────────────────────────────────────────────

# Helper for explicit overrides: raise SerializationError (never raw KeyError) on missing keys.
@inline function _req_key(p::AbstractDict, key::AbstractString, typename::AbstractString)
    haskey(p, key) || throw(SerializationError(
        "field '$key' of $typename is missing from the payload — re-create and re-save the object with the current version."))
    return p[key]
end

# Generic reconstruction: deserialize each public field and route through the
# type's real constructor (validation preserved). Strict v2: every field must be present.
function _from_serializable(::Type{T}, p::AbstractDict, ::Int) where {T}
    args = Any[]
    for f in fieldnames(T)
        key = String(f)
        haskey(p, key) || throw(SerializationError(
            "field '$key' of $(nameof(T)) is missing from the payload — the file " *
            "was saved by an incompatible schema version. " *
            "Re-create and re-save the object with the current version."))
        push!(args, _deser_field(p[key]))
    end
    return _generic_construct(T, args)
end

# ── explicit overrides where the constructor is not a plain positional call ──

function _from_serializable(::Type{VARModel}, p::AbstractDict, ::Int)
    dates_raw = _req_key(p, "dates", "VARModel")
    dates = dates_raw === nothing ? nothing : String[string(d) for d in dates_raw]
    VARModel(p["Y"], p["p"], p["B"], p["U"], p["Sigma"], p["aic"], p["bic"], p["hqic"], p["varnames"], dates)
end

# `manifest` is a keyword-defaulted constructor argument, not a positional field.
function _from_serializable(::Type{BVARPosterior}, p::AbstractDict, ::Int)
    T = eltype(p["B_draws"])
    mani = _manifest_from_dict(_req_key(p, "manifest", "BVARPosterior"))
    BVARPosterior{T}(p["B_draws"], p["Sigma_draws"], p["n_draws"], p["p"], p["n"],
                     p["data"], _as_symbol(p["prior"]), _as_symbol(p["sampler"]),
                     p["varnames"]; manifest=mani)
end

function _from_serializable(::Type{RegModel}, p::AbstractDict, ::Int)
    T = eltype(p["y"])
    omitted = Bool.(_req_key(p, "omitted", "RegModel"))
    RegModel{T}(p["y"], p["X"], p["beta"], p["vcov_mat"], p["residuals"], p["fitted"],
                p["ssr"], p["tss"], p["r2"], p["adj_r2"], p["f_stat"], p["f_pval"],
                p["loglik"], p["aic"], p["bic"], p["varnames"], _as_symbol(p["method"]),
                _as_symbol(p["cov_type"]), p["weights"], p["Z"], p["endogenous"],
                p["first_stage_f"], p["sargan_stat"], p["sargan_pval"],
                p["cragg_donald_f"], p["kleibergen_paap_f"], p["stock_yogo_10pct"],
                _req_key(p, "kclass_k", "RegModel"),
                _req_key(p, "kappa_hat", "RegModel"),
                omitted,
                _req_key(p, "depvar", "RegModel"))
end

function _from_serializable(::Type{LogitModel}, p::AbstractDict, ::Int)
    T = eltype(p["y"])
    LogitModel{T}(p["y"], p["X"], p["beta"], p["vcov_mat"], p["residuals"], p["fitted"],
                  p["loglik"], p["loglik_null"], p["pseudo_r2"], p["aic"], p["bic"],
                  p["varnames"], p["converged"], p["iterations"], _as_symbol(p["cov_type"]),
                  _req_key(p, "depvar", "LogitModel"))
end

function _from_serializable(::Type{ProbitModel}, p::AbstractDict, ::Int)
    T = eltype(p["y"])
    ProbitModel{T}(p["y"], p["X"], p["beta"], p["vcov_mat"], p["residuals"], p["fitted"],
                   p["loglik"], p["loglik_null"], p["pseudo_r2"], p["aic"], p["bic"],
                   p["varnames"], p["converged"], p["iterations"], _as_symbol(p["cov_type"]),
                   _req_key(p, "depvar", "ProbitModel"))
end

function _from_serializable(::Type{LPModel}, p::AbstractDict, ::Int)
    cov = _cov_from_dict(p["cov_estimator"])
    LPModel(p["Y"], p["shock_var"], p["response_vars"], p["horizon"], p["lags"],
            p["B"], p["residuals"], p["vcov"], p["T_eff"], cov, p["varnames"])
end

# Nested config struct inside `StateLPModel`: its inner constructor recomputes the
# derived `F_values` field from (state_var, gamma, threshold, method), so route
# through that 4-argument constructor rather than the full field list.
function _from_serializable(::Type{StateTransition}, p::AbstractDict, ::Int)
    StateTransition(p["state_var"], p["gamma"], p["threshold"], _as_symbol(p["method"]))
end

# `SVARPattern` only exposes a keyword inner constructor (`long_run`).
function _from_serializable(::Type{SVARPattern}, p::AbstractDict, ::Int)
    SVARPattern(p["A"], p["B"]; long_run=_deser_field(p["long_run"]))
end

# Inner constructor validates `:exact/:over/:under/:set`; coerce a stored string.
function _from_serializable(::Type{IdentificationStatus}, p::AbstractDict, ::Int)
    IdentificationStatus(_as_symbol(p["status"]),
                         Vector{Int}(p["ranks"]),
                         Vector{Int}(p["orders"]),
                         Int(p["n_overidentifying"]))
end

# Keyword inner constructor: 29 positionals + `fitted` / `fitted_filtered`.
function _from_serializable(::Type{MSRegModel}, p::AbstractDict, ::Int)
    Tf = eltype(p["y"])
    dates_raw = _req_key(p, "dates", "MSRegModel")
    dates_val = dates_raw === nothing ? nothing : String[string(d) for d in dates_raw]
    MSRegModel{Tf}(
        _as_symbol(p["model_type"]),
        p["y"], p["X"], p["k_regimes"], p["p"],
        p["mu"], p["coefs"], p["se_coefs"], p["ar"], p["se_ar"],
        p["sigma2"], p["se_sigma2"], p["P"], p["ergodic"], p["expected_durations"],
        p["filtered_prob"], p["smoothed_prob"], p["residuals"],
        p["loglik"], p["aic"], p["bic"],
        p["n"], p["n_params"], p["switching_var"], p["switching_ar"],
        p["converged"], p["iterations"], p["xnames"], p["yname"];
        fitted=p["fitted"],
        fitted_filtered=p["fitted_filtered"],
        dates=dates_val,
    )
end

# ── v2.0 Pure-Data DSL / IR / _CompiledSpec (zero Core.eval / invokelatest) ──

_vec_as(::Type{E}, v) where {E} = E[x for x in v]

const _SYMEXPR_ALLOWED_KINDS = (:const, :var, :shock, :param, :ident, :ref, :call, :expect)
const _SYMEXPR_ALLOWED_CALLS = (
    :+, :-, :*, :/, :^,
    :exp, :log, :sqrt, :abs, :sin, :cos, :tan, :tanh, :sinh, :cosh,
    :max, :min, :<, :<=, :>, :>=, :(==), :ifelse, :clamp,
)

function _from_serializable(::Type{SymExpr}, p::AbstractDict, ::Int)
    kind = _as_symbol(p["kind"])
    kind in _SYMEXPR_ALLOWED_KINDS || throw(SerializationError("invalid SymExpr kind :$kind"))
    val = _deser_field(p["val"])
    if (kind === :var || kind === :shock || kind === :ref) && val isa Tuple && length(val) == 2
        val = (_as_symbol(val[1]), Int(val[2]))
    elseif (kind === :param || kind === :ident || kind === :call) && !(val isa Symbol)
        val = _as_symbol(val)
    end
    if kind === :call
        (val isa Symbol && val in _SYMEXPR_ALLOWED_CALLS) ||
            throw(SerializationError("disallowed SymExpr call operator :$val"))
    end
    args_raw = _deser_field(p["args"])
    return SymExpr(kind, val, SymExpr[a for a in args_raw])
end

function _from_serializable(::Type{ExpectationNode}, p::AbstractDict, ::Int)
    return ExpectationNode(_as_symbol(p["info"]), Int(p["vintage"]), _as_symbol(p["mode"]))
end

function _from_serializable(::Type{ParameterDecl}, p::AbstractDict, ::Int)
    b = _deser_field(p["bounds"])
    return ParameterDecl(
        _as_symbol(p["name"]), Float64(p["value"]);
        bounds=(Float64(b[1]), Float64(b[2])),
        derived_expr=_deser_field(p["derived_expr"]),
        role=_as_symbol(p["role"]),
        description=String(p["description"]),
    )
end

function _from_serializable(::Type{VariableDecl}, p::AbstractDict, ::Int)
    b = _deser_field(p["bounds"])
    return VariableDecl(
        _as_symbol(p["name"]);
        bounds=(Float64(b[1]), Float64(b[2])),
        scale=_as_symbol(p["scale"]),
        init=Float64(p["init"]),
        auxiliary=Bool(p["auxiliary"]),
        description=String(p["description"]),
    )
end

function _from_serializable(::Type{ShockDecl}, p::AbstractDict, ::Int)
    sp = _deser_field(p["std_param"])
    return ShockDecl(
        _as_symbol(p["name"]);
        std=Float64(p["std"]),
        distribution=_as_symbol(p["distribution"]),
        std_param=(sp === nothing ? nothing : _as_symbol(sp)),
        description=String(p["description"]),
    )
end

function _from_serializable(::Type{InformationDecl}, p::AbstractDict, ::Int)
    pb = Pair{Symbol,SymExpr}[_as_symbol(pr.first) => pr.second for pr in _deser_field(p["param_bindings"])]
    bl = Pair{Symbol,SymExpr}[_as_symbol(pr.first) => pr.second for pr in _deser_field(p["blocks"])]
    return InformationDecl(
        _as_symbol(p["name"]),
        _as_symbol(p["kind"]),
        _deser_field(p["structure"]),
        pb,
        _as_symbol(p["noise"]),
        _deser_field(p["discount"]),
        bl,
    )
end

function _from_serializable(::Type{EquationIR}, p::AbstractDict, ::Int)
    def = _deser_field(p["defines"])
    regs = Pair{Symbol,Tuple{SymExpr,SymExpr}}[
        _as_symbol(pr.first) => (pr.second[1], pr.second[2])
        for pr in _deser_field(p["regimes"])
    ]
    return EquationIR(
        _as_symbol(p["label"]),
        _deser_field(p["lhs"]),
        _deser_field(p["rhs"]);
        defines=(def === nothing ? nothing : _as_symbol(def)),
        auxiliary=Bool(p["auxiliary"]),
        regimes=regs,
    )
end

function _from_serializable(::Type{ConstraintIR}, p::AbstractDict, ::Int)
    te = _deser_field(p["target_eq"])
    return ConstraintIR(
        _as_symbol(p["label"]),
        _as_symbol(p["kind"]),
        _deser_field(p["lhs"]),
        _as_symbol(p["op"]),
        _deser_field(p["rhs"]);
        target_eq=(te === nothing ? nothing : _as_symbol(te)),
    )
end

function _from_serializable(::Type{CalibrationTargetIR}, p::AbstractDict, ::Int)
    return CalibrationTargetIR(_deser_field(p["expr"]), _as_symbol(p["param"]))
end

function _from_serializable(::Type{OptimizeIR}, p::AbstractDict, ::Int)
    inf = _deser_field(p["info"])
    return OptimizeIR(
        _deser_field(p["discount"]),
        _deser_field(p["flow"]),
        Symbol[_as_symbol(c) for c in _deser_field(p["choices"])],
        ConstraintIR[c for c in _deser_field(p["constraints"])];
        info=(inf === nothing ? nothing : _as_symbol(inf)),
    )
end

function _from_serializable(::Type{BlockIR}, p::AbstractDict, ::Int)
    ss_pairs = Pair{Symbol,SymExpr}[
        _as_symbol(pr.first) => pr.second for pr in _deser_field(p["steady_state_exprs"])
    ]
    return BlockIR(
        _as_symbol(p["name"]);
        inputs=Symbol[_as_symbol(s) for s in _deser_field(p["inputs"])],
        outputs=Symbol[_as_symbol(s) for s in _deser_field(p["outputs"])],
        parameters=ParameterDecl[x for x in _deser_field(p["parameters"])],
        variables=VariableDecl[x for x in _deser_field(p["variables"])],
        shocks=ShockDecl[x for x in _deser_field(p["shocks"])],
        information=InformationDecl[x for x in _deser_field(p["information"])],
        equations=EquationIR[x for x in _deser_field(p["equations"])],
        constraints=ConstraintIR[x for x in _deser_field(p["constraints"])],
        steady_state_exprs=ss_pairs,
        calibrations=CalibrationTargetIR[x for x in _deser_field(p["calibrations"])],
        optimize=_deser_field(p["optimize"]),
    )
end

function _from_serializable(::Type{AgentStateDecl}, p::AbstractDict, ::Int)
    b = _deser_field(p["bounds"])
    return AgentStateDecl(
        _as_symbol(p["name"]);
        bounds=(Float64(b[1]), Float64(b[2])),
        grid=_as_symbol(p["grid"]),
        n_points=Int(p["n_points"]),
        discrete=Bool(p["discrete"]),
        values=Symbol[_as_symbol(s) for s in _deser_field(p["values"])],
        absorbing=Symbol[_as_symbol(s) for s in _deser_field(p["absorbing"])],
        taste_scale=Float64(p["taste_scale"]),
    )
end

function _from_serializable(::Type{AgentBlockIR}, p::AbstractDict, ::Int)
    tr_p = Pair{Symbol,SymExpr}[_as_symbol(pr.first) => pr.second for pr in _deser_field(p["transitions"])]
    ag_p = Pair{Symbol,SymExpr}[_as_symbol(pr.first) => pr.second for pr in _deser_field(p["aggregates"])]
    dm_p = Pair{Symbol,Any}[_as_symbol(pr.first) => pr.second for pr in _deser_field(p["demographics"])]
    pr_p = Pair{Symbol,Any}[_as_symbol(pr.first) => pr.second for pr in _deser_field(p["processes"])]
    return AgentBlockIR(
        _as_symbol(p["name"]);
        clock=_as_symbol(p["clock"]),
        horizon=_as_symbol(p["horizon"]),
        ages=_deser_field(p["ages"]),
        inputs=Symbol[_as_symbol(s) for s in _deser_field(p["inputs"])],
        outputs=Symbol[_as_symbol(s) for s in _deser_field(p["outputs"])],
        parameters=ParameterDecl[x for x in _deser_field(p["parameters"])],
        states=AgentStateDecl[x for x in _deser_field(p["states"])],
        shocks=ShockDecl[x for x in _deser_field(p["shocks"])],
        controls=Symbol[_as_symbol(s) for s in _deser_field(p["controls"])],
        discount=_deser_field(p["discount"]),
        flow=_deser_field(p["flow"]),
        transitions=tr_p,
        terminal=_deser_field(p["terminal"]),
        constraints=ConstraintIR[x for x in _deser_field(p["constraints"])],
        aggregates=ag_p,
        information=_deser_field(p["information"]),
        demographics=dm_p,
        processes=pr_p,
    )
end

function _from_serializable(::Type{EconomyIR}, p::AbstractDict, ::Int)
    sc = Tuple{Symbol,Symbol,Any}[
        (_as_symbol(t[1]), _as_symbol(t[2]), t[3])
        for t in _deser_field(p["shock_correlations"])
    ]
    ss_p = Pair{Symbol,SymExpr}[
        _as_symbol(pr.first) => pr.second
        for pr in _deser_field(p["steady_state_exprs"])
    ]
    md = Pair{Symbol,Any}[
        _as_symbol(pr.first) => pr.second
        for pr in _deser_field(p["metadata"])
    ]
    return EconomyIR(
        _as_symbol(p["name"]);
        blocks=BlockIR[x for x in _deser_field(p["blocks"])],
        agents=AgentBlockIR[x for x in _deser_field(p["agents"])],
        parameters=ParameterDecl[x for x in _deser_field(p["parameters"])],
        variables=VariableDecl[x for x in _deser_field(p["variables"])],
        shocks=ShockDecl[x for x in _deser_field(p["shocks"])],
        shock_correlations=sc,
        information=InformationDecl[x for x in _deser_field(p["information"])],
        constraints=ConstraintIR[x for x in _deser_field(p["constraints"])],
        steady_state_exprs=ss_p,
        calibrations=CalibrationTargetIR[x for x in _deser_field(p["calibrations"])],
        metadata=md,
    )
end

function _to_serializable(e::Economy)
    return Dict{String,Any}(
        "name" => e.name,
        "blocks" => Any[_ser_field(b) for b in e.blocks],
        "ir" => _ser_field(e.ir),
    )
end

function _from_serializable(::Type{Economy}, p::AbstractDict, ::Int)
    name = _as_symbol(p["name"])
    blks_vec = _deser_field(p["blocks"])
    blks = Tuple(blks_vec)
    ir = _deser_field(p["ir"])
    ir isa EconomyIR || throw(SerializationError("Economy.ir is not an EconomyIR"))
    ce = isempty(ir.agents) && all(b -> b isa EquationBlock, blks) ? compile(ir) : nothing
    return Economy(name, blks, ir, ce)
end
_from_serializable(::Type{<:Economy}, p::AbstractDict, ver::Int) =
    _from_serializable(Economy, p, ver)

function _from_serializable(::Type{ObsEquationIR}, p::AbstractDict, ::Int)
    return ObsEquationIR(_as_symbol(p["name"]), _deser_field(p["expr"]), _deser_field(p["noise_sd"]))
end

function _from_serializable(::Type{ObservationModel}, p::AbstractDict, ::Int)
    hp = _deser_field(p["hp_lambda"])
    T = hp isa AbstractFloat ? typeof(hp) : Float64
    eqs = ObsEquationIR[x for x in _deser_field(p["equations"])]
    params = ParameterDecl[x for x in _deser_field(p["params"])]
    cov_raw = _deser_field(p["cov_exprs"])
    cov_exprs = isempty(cov_raw) ? Matrix{SymExpr}(undef, 0, 0) : Matrix{SymExpr}(cov_raw)
    return ObservationModel{T}(
        _as_symbol(p["name"]),
        eqs,
        params,
        _as_symbol(p["cov_mode"]),
        cov_exprs,
        Bool(p["cov_is_cholesky"]),
        _as_symbol(p["prefilter"]),
        T(hp),
    )
end
_from_serializable(::Type{<:ObservationModel}, p::AbstractDict, ver::Int) =
    _from_serializable(ObservationModel, p, ver)

function _from_serializable(::Type{JointPrior}, p::AbstractDict, ::Int)
    pnames = Symbol[_as_symbol(s) for s in _deser_field(p["param_names"])]
    dist = _deser_field(p["dist"])
    lower = _deser_field(p["lower"])
    T = eltype(lower) <: AbstractFloat ? eltype(lower) : Float64
    return JointPrior{T,typeof(dist)}(pnames, dist, Vector{T}(lower), Vector{T}(_deser_field(p["upper"])))
end
_from_serializable(::Type{<:JointPrior}, p::AbstractDict, ver::Int) =
    _from_serializable(JointPrior, p, ver)

function _from_serializable(::Type{PriorSpec}, p::AbstractDict, ::Int)
    pnames = Symbol[_as_symbol(s) for s in _deser_field(p["param_names"])]
    margs = Union{Nothing,UnivariateDistribution}[x for x in _deser_field(p["marginals"])]
    lower = _deser_field(p["lower"])
    T = eltype(lower) <: AbstractFloat ? eltype(lower) : Float64
    jts = JointPrior{T}[x for x in _deser_field(p["joints"])]
    return PriorSpec{T}(pnames, margs, jts, Vector{T}(lower), Vector{T}(_deser_field(p["upper"])))
end
_from_serializable(::Type{<:PriorSpec}, p::AbstractDict, ver::Int) =
    _from_serializable(PriorSpec, p, ver)

function _from_serializable(::Type{EstimationProblem}, p::AbstractDict, ::Int)
    model = _deser_field(p["model"])
    obs = _deser_field(p["observation"])
    data = _deser_field(p["data"])
    T = eltype(data) <: AbstractFloat ? eltype(data) : Float64
    raw_data = _deser_field(p["raw_data"])
    dates = _deser_field(p["dates"])
    priors = _deser_field(p["priors"])
    moments = _deser_field(p["moments"])
    prefilter = _deser_field(p["prefilter"])
    solver = _deser_field(p["solver"])
    theta0 = Vector{T}(_deser_field(p["theta0"]))
    pnames = Symbol[_as_symbol(s) for s in _deser_field(p["param_names"])]
    part = _deser_field(p["partition"])
    rib = _deser_field(p["ri_param_builder"])
    riep = _as_symbol(p["ri_estimate_param"])
    return EstimationProblem{T,typeof(model),typeof(obs),typeof(priors),typeof(solver)}(
        model, obs, Matrix{T}(data), raw_data, dates, priors, moments,
        prefilter, solver, theta0, pnames, part, rib, riep,
    )
end
_from_serializable(::Type{<:EstimationProblem}, p::AbstractDict, ver::Int) =
    _from_serializable(EstimationProblem, p, ver)

function _from_serializable(::Type{EconomySteadyState}, p::AbstractDict, ::Int)
    vals = _deser_field(p["values"])
    T = eltype(vals) <: AbstractFloat ? eltype(vals) : Float64
    econ = _deser_field(p["economy"])
    return EconomySteadyState{T,typeof(econ)}(
        Vector{T}(vals),
        Vector{T}(_deser_field(p["original"])),
        Vector{T}(_deser_field(p["params"])),
        T(p["residual_norm"]),
        Bool(p["converged"]),
        econ,
    )
end
_from_serializable(::Type{<:EconomySteadyState}, p::AbstractDict, ver::Int) =
    _from_serializable(EconomySteadyState, p, ver)

function _from_serializable(::Type{MultiBlockSteadyState}, p::AbstractDict, ::Int)
    rn = _deser_field(p["residual_norm"])
    T = rn isa AbstractFloat ? typeof(rn) : Float64
    aggs = Dict{Symbol,T}(_as_symbol(k) => T(v) for (k, v) in _deser_field(p["aggregates"]))
    prs = Dict{Symbol,T}(_as_symbol(k) => T(v) for (k, v) in _deser_field(p["prices"]))
    bst = Dict{Symbol,Any}(_as_symbol(k) => v for (k, v) in _deser_field(p["block_states"]))
    pms = Dict{Symbol,T}(_as_symbol(k) => T(v) for (k, v) in _deser_field(p["params"]))
    econ = _deser_field(p["economy"])
    return MultiBlockSteadyState{T,typeof(econ)}(aggs, prs, bst, pms, T(rn), Bool(p["converged"]), econ)
end
_from_serializable(::Type{<:MultiBlockSteadyState}, p::AbstractDict, ver::Int) =
    _from_serializable(MultiBlockSteadyState, p, ver)

function _from_serializable(::Type{SSJEconomySolution}, p::AbstractDict, ::Int)
    G1 = _deser_field(p["G1"])
    T = eltype(G1) <: AbstractFloat ? eltype(G1) : Float64
    econ = _deser_field(p["economy"])
    ss = _deser_field(p["steady_state"])
    tj_raw = _deser_field(p["total_J"])
    tj = Dict{Tuple{Symbol,Symbol},Matrix{T}}(
        (_as_symbol(k[1]), _as_symbol(k[2])) => Matrix{T}(v) for (k, v) in tj_raw
    )
    ip_raw = _deser_field(p["irf_paths"])
    ip = Dict{Symbol,Dict{Symbol,Vector{T}}}(
        _as_symbol(sk) => Dict{Symbol,Vector{T}}(_as_symbol(vk) => Vector{T}(vv) for (vk, vv) in sv)
        for (sk, sv) in ip_raw
    )
    return SSJEconomySolution{T,typeof(econ)}(
        econ, ss,
        Symbol[_as_symbol(s) for s in _deser_field(p["unknowns"])],
        Symbol[_as_symbol(s) for s in _deser_field(p["targets"])],
        Symbol[_as_symbol(s) for s in _deser_field(p["shocks"])],
        Int(p["T_horizon"]),
        Matrix{T}(_deser_field(p["H_U"])),
        Matrix{T}(_deser_field(p["H_Z"])),
        Matrix{T}(_deser_field(p["G_U"])),
        tj,
        Matrix{T}(G1),
        Matrix{T}(_deser_field(p["impact"])),
        Matrix{T}(_deser_field(p["C_obs"])),
        Matrix{T}(_deser_field(p["D_obs"])),
        String[string(s) for s in _deser_field(p["obs_names"])],
        String[string(s) for s in _deser_field(p["shock_names"])],
        Vector{ComplexF64}(_deser_field(p["eigenvalues"])),
        Vector{Int}(_deser_field(p["eu"])),
        T(p["explained_variance"]),
        ip,
    )
end
_from_serializable(::Type{<:SSJEconomySolution}, p::AbstractDict, ver::Int) =
    _from_serializable(SSJEconomySolution, p, ver)

function _from_serializable(::Type{EconomyTransition}, p::AbstractDict, ::Int)
    mr = _deser_field(p["max_residual"])
    T = mr isa AbstractFloat ? typeof(mr) : Float64
    econ = _deser_field(p["economy"])
    ss = _deser_field(p["steady_state"])
    paths = Dict{Symbol,Vector{T}}(_as_symbol(k) => Vector{T}(v) for (k, v) in _deser_field(p["paths"]))
    shocks = Dict{Symbol,Vector{T}}(_as_symbol(k) => Vector{T}(v) for (k, v) in _deser_field(p["shocks"]))
    return EconomyTransition{T,typeof(econ)}(
        econ, ss, paths, shocks, Int(p["T_periods"]), T(mr), Bool(p["converged"]), _deser_field(p["native"]))
end
_from_serializable(::Type{<:EconomyTransition}, p::AbstractDict, ver::Int) =
    _from_serializable(EconomyTransition, p, ver)

function _from_serializable(::Type{DiscreteHAAgentBlock}, p::AbstractDict, ::Int)
    dx = _deser_field(p["dx"])
    T = dx isa AbstractFloat ? typeof(dx) : Float64
    info = _deser_field(p["information"])
    pms = Dict{Symbol,T}(_as_symbol(k) => T(v) for (k, v) in _deser_field(p["params"]))
    return DiscreteHAAgentBlock{T,typeof(info)}(
        _as_symbol(p["name"]),
        Symbol[_as_symbol(s) for s in _deser_field(p["inputs"])],
        Symbol[_as_symbol(s) for s in _deser_field(p["outputs"])],
        _deser_field(p["individual"]),
        _deser_field(p["grid"]),
        _deser_field(p["income"]),
        pms,
        _as_symbol(p["model"]),
        _as_symbol(p["distribution"]),
        info,
        T(dx),
    )
end
_from_serializable(::Type{<:DiscreteHAAgentBlock}, p::AbstractDict, ver::Int) =
    _from_serializable(DiscreteHAAgentBlock, p, ver)

function _from_serializable(::Type{ContinuousTimeAgentBlock}, p::AbstractDict, ::Int)
    dx = _deser_field(p["dx"])
    T = dx isa AbstractFloat ? typeof(dx) : Float64
    m = _deser_field(p["model"])
    info = _deser_field(p["information"])
    pms = Dict{Symbol,T}(_as_symbol(k) => T(v) for (k, v) in _deser_field(p["params"]))
    return ContinuousTimeAgentBlock{T,typeof(m),typeof(info)}(
        _as_symbol(p["name"]),
        Symbol[_as_symbol(s) for s in _deser_field(p["inputs"])],
        Symbol[_as_symbol(s) for s in _deser_field(p["outputs"])],
        m, pms, info, T(p["dt"]), T(dx),
    )
end
_from_serializable(::Type{<:ContinuousTimeAgentBlock}, p::AbstractDict, ver::Int) =
    _from_serializable(ContinuousTimeAgentBlock, p, ver)

function _from_serializable(::Type{LifeCycleAgentBlock}, p::AbstractDict, ::Int)
    dx = _deser_field(p["dx"])
    T = dx isa AbstractFloat ? typeof(dx) : Float64
    info = _deser_field(p["information"])
    pms = Dict{Symbol,T}(_as_symbol(k) => T(v) for (k, v) in _deser_field(p["params"]))
    return LifeCycleAgentBlock{T,typeof(info)}(
        _as_symbol(p["name"]),
        Symbol[_as_symbol(s) for s in _deser_field(p["inputs"])],
        Symbol[_as_symbol(s) for s in _deser_field(p["outputs"])],
        _deser_field(p["model"]), pms, info, T(dx),
    )
end
_from_serializable(::Type{<:LifeCycleAgentBlock}, p::AbstractDict, ver::Int) =
    _from_serializable(LifeCycleAgentBlock, p, ver)

function _from_serializable(::Type{DCEGMAgentBlock}, p::AbstractDict, ::Int)
    info = _deser_field(p["information"])
    prob = _deser_field(p["problem"])
    T = eltype(prob.asset_grid) <: AbstractFloat ? eltype(prob.asset_grid) : Float64
    pms = Dict{Symbol,T}(_as_symbol(k) => T(v) for (k, v) in _deser_field(p["params"]))
    return DCEGMAgentBlock{T,typeof(prob),typeof(info)}(
        _as_symbol(p["name"]),
        Symbol[_as_symbol(s) for s in _deser_field(p["inputs"])],
        Symbol[_as_symbol(s) for s in _deser_field(p["outputs"])],
        prob, _deser_field(p["firm"]), pms, info,
    )
end
_from_serializable(::Type{<:DCEGMAgentBlock}, p::AbstractDict, ver::Int) =
    _from_serializable(DCEGMAgentBlock, p, ver)

function _from_serializable(::Type{LumpyFirmAgentBlock}, p::AbstractDict, ::Int)
    dx = _deser_field(p["dx"])
    T = dx isa AbstractFloat ? typeof(dx) : Float64
    info = _deser_field(p["information"])
    pms = Dict{Symbol,T}(_as_symbol(k) => T(v) for (k, v) in _deser_field(p["params"]))
    return LumpyFirmAgentBlock{T,typeof(info)}(
        _as_symbol(p["name"]),
        Symbol[_as_symbol(s) for s in _deser_field(p["inputs"])],
        Symbol[_as_symbol(s) for s in _deser_field(p["outputs"])],
        _deser_field(p["firm"]), pms, info, T(dx),
    )
end
_from_serializable(::Type{<:LumpyFirmAgentBlock}, p::AbstractDict, ver::Int) =
    _from_serializable(LumpyFirmAgentBlock, p, ver)

function _from_serializable(::Type{IntermediaryAgentBlock}, p::AbstractDict, ::Int)
    dx = _deser_field(p["dx"])
    T = dx isa AbstractFloat ? typeof(dx) : Float64
    info = _deser_field(p["information"])
    pms = Dict{Symbol,T}(_as_symbol(k) => T(v) for (k, v) in _deser_field(p["params"]))
    return IntermediaryAgentBlock{T,typeof(info)}(
        _as_symbol(p["name"]),
        Symbol[_as_symbol(s) for s in _deser_field(p["inputs"])],
        Symbol[_as_symbol(s) for s in _deser_field(p["outputs"])],
        _deser_field(p["system"]), pms, info, T(dx),
    )
end
_from_serializable(::Type{<:IntermediaryAgentBlock}, p::AbstractDict, ver::Int) =
    _from_serializable(IntermediaryAgentBlock, p, ver)

_from_serializable(::Type{InformationDecoratedBlock}, p::AbstractDict, ::Int) =
    InformationDecoratedBlock(_deser_field(p["block"]), _deser_field(p["info"]))
_from_serializable(::Type{<:InformationDecoratedBlock}, p::AbstractDict, ver::Int) =
    _from_serializable(InformationDecoratedBlock, p, ver)

_from_serializable(::Type{AgentInformationBlock}, p::AbstractDict, ::Int) =
    AgentInformationBlock(_deser_field(p["block"]), _deser_field(p["info"]))
_from_serializable(::Type{<:AgentInformationBlock}, p::AbstractDict, ver::Int) =
    _from_serializable(AgentInformationBlock, p, ver)

# ── Internal _CompiledSpec (nested inside DSGESolution / LinearDSGE / etc.) ──

function _to_serializable(m::_CompiledSpec)
    d = Dict{String,Any}(
        "endog" => m.endog,
        "exog" => m.exog,
        "params" => m.params,
        "param_values" => _ser_field(m.param_values),
        "n_expect" => m.n_expect,
        "forward_indices" => m.forward_indices,
        "original_endog" => m.original_endog,
        "augmented" => m.augmented,
        "max_lag" => m.max_lag,
        "max_lead" => m.max_lead,
        "linear" => m.linear,
        "steady_state" => m.steady_state,
        "varnames" => m.varnames,
        "bellman_utility" => _ser_field(m.bellman_utility),
        "bellman_beta" => _ser_field(m.bellman_beta),
        "bellman_consumption" => m.bellman_consumption,
        "bellman_controls" => m.bellman_controls,
        "agents" => _ser_field(m.agents),
        "ir" => _ser_field(m.ir),
        "shock_L" => _ser_field(m.shock_L),
    )
    if m.ir === nothing
        d["eq_meta"] = Any[
            Dict{String,Any}(
                "name" => eq.name,
                "defines" => eq.defines,
                "expr" => _ser_field(eq.expr),
                "timing" => _ser_field(eq.timing),
            )
            for eq in m.equations
        ]
    end
    return d
end

function _from_serializable_compiled_spec(p::AbstractDict, ::Int)
    T = Float64
    ss_raw = p["steady_state"]
    if ss_raw isa AbstractArray && eltype(ss_raw) <: AbstractFloat
        T = eltype(ss_raw)
    else
        pv0 = p["param_values"]
        if pv0 isa AbstractDict
            for v in values(pv0)
                if v isa AbstractFloat
                    T = typeof(v)
                    break
                end
            end
        end
    end

    endog = Symbol[_as_symbol(s) for s in _deser_field(p["endog"])]
    exog = Symbol[_as_symbol(s) for s in _deser_field(p["exog"])]
    params = Symbol[_as_symbol(s) for s in _deser_field(p["params"])]
    pv = _deser_field(p["param_values"])
    param_values = Dict{Symbol,T}(_as_symbol(k) => convert(T, v) for (k, v) in pv)
    ss_vec = _deser_field(p["steady_state"])
    steady_state = isempty(ss_vec) ? T[] : T[convert(T, x) for x in ss_vec]
    varnames = String[string(s) for s in _deser_field(p["varnames"])]
    bellman_controls = Symbol[_as_symbol(s) for s in _deser_field(p["bellman_controls"])]
    bellman_consumption = let c = _deser_field(p["bellman_consumption"])
        c === nothing ? nothing : _as_symbol(c)
    end
    bellman_utility = _deser_field(p["bellman_utility"])
    bellman_beta = _deser_field(p["bellman_beta"])
    agents = _deser_field(p["agents"])
    agents isa NamedTuple || throw(SerializationError("_CompiledSpec.agents is not a NamedTuple"))
    ir = _deser_field(p["ir"])
    linear = Bool(p["linear"])

    # Pure-data EconomyIR path: recompile live TapeKernel closures with ZERO Core.eval / invokelatest
    if ir isa EconomyIR && isempty(agents) && !isempty(ir.blocks)
        ce = compile(ir)
        n_free = length(ce.partition.free_params)
        θ_free = Float64[
            haskey(param_values, ce.partition.free_params[j]) ?
                Float64(param_values[ce.partition.free_params[j]]) :
                ce.param_values[j]
            for j in 1:n_free
        ]
        spec64 = _compiled_spec_from_ir(
            ir, ce, θ_free, Float64.(steady_state);
            linear=linear,
            include_steady_state=!isempty(steady_state),
            varnames=varnames,
            bellman_utility=bellman_utility,
            bellman_beta=bellman_beta,
            bellman_consumption=bellman_consumption,
            bellman_controls=bellman_controls,
        )
        T === Float64 && return spec64
        pv_T = Dict{Symbol,T}(k => convert(T, v) for (k, v) in spec64.param_values)
        return _CompiledSpec{T}(
            spec64.endog, spec64.exog, spec64.params, pv_T,
            spec64.equations, spec64.residual_fns,
            spec64.n_expect, spec64.forward_indices,
            T[convert(T, x) for x in spec64.steady_state], spec64.ss_fn;
            original_endog=spec64.original_endog,
            original_equations=spec64.original_equations,
            augmented=spec64.augmented,
            max_lag=spec64.max_lag,
            max_lead=spec64.max_lead,
            linear=spec64.linear,
            bellman_utility=bellman_utility,
            bellman_beta=bellman_beta,
            bellman_consumption=bellman_consumption,
            bellman_controls=bellman_controls,
            agents=agents,
            ir=ir,
            shock_L=spec64.shock_L,
            compiled=ce,
            varnames=varnames,
        )
    end

    # Agent-only or non-IR placeholder _CompiledSpec (e.g. HASteadyState / HADSGESolution)
    original_endog = Symbol[_as_symbol(s) for s in _deser_field(p["original_endog"])]
    n_expect = Int(p["n_expect"])
    forward_indices = Int[Int(i) for i in _deser_field(p["forward_indices"])]
    n_endog = length(endog)
    eqs = if haskey(p, "eq_meta")
        meta = p["eq_meta"]
        _NamedEquation[
            let nm = _as_symbol(em["name"]),
                def = (em["defines"] === nothing ? nothing : _as_symbol(em["defines"])),
                ex = _deser_field(em["expr"]),
                tm = (haskey(em, "timing") && em["timing"] !== nothing ? _deser_field(em["timing"]) : _TimingInfo())
                _NamedEquation(nm, def, ex, (a, b, c, e, th) -> zero(T); timing=tm)
            end
            for em in meta
        ]
    elseif !isempty(agents) && n_endog == 0
        _NamedEquation[]
    else
        _NamedEquation[_NamedEquation(Symbol("eq_", i), nothing, :(0 + 0), (a, b, c, e, th) -> zero(T)) for i in 1:n_endog]
    end
    rfns = Function[eq.residual for eq in eqs]
    return _CompiledSpec{T}(
        endog, exog, params, param_values, eqs, rfns,
        n_expect, forward_indices, steady_state, nothing;
        original_endog=original_endog,
        augmented=Bool(p["augmented"]),
        max_lag=Int(p["max_lag"]),
        max_lead=Int(p["max_lead"]),
        linear=linear,
        bellman_utility=bellman_utility,
        bellman_beta=bellman_beta,
        bellman_consumption=bellman_consumption,
        bellman_controls=bellman_controls,
        agents=agents,
        ir=(ir isa EconomyIR ? ir : nothing),
        shock_L=_deser_field(p["shock_L"]),
        varnames=varnames,
    )
end

_from_serializable(::Type{_CompiledSpec}, p::AbstractDict, ver::Int) =
    _from_serializable_compiled_spec(p, ver)
_from_serializable(::Type{<:_CompiledSpec}, p::AbstractDict, ver::Int) =
    _from_serializable_compiled_spec(p, ver)

# 18 positionals + keyword accuracy / value-function fields. A generic
# 23-positional call misses the inner constructor.
function _from_serializable(::Type{ProjectionSolution}, p::AbstractDict, ::Int)
    coef = _deser_field(p["coefficients"])
    T = eltype(coef)
    T <: AbstractFloat || (T = Float64)
    ProjectionSolution{T}(
        coef,
        _deser_field(p["state_bounds"]),
        _as_symbol(p["grid_type"]),
        Int(p["degree"]),
        _deser_field(p["collocation_nodes"]),
        T(p["residual_norm"]),
        Int(p["n_basis"]),
        Matrix{Int}(_deser_field(p["multi_indices"])),
        _as_symbol(p["quadrature"]),
        _deser_field(p["spec"]),
        _deser_field(p["linear"]),
        _deser_field(p["impact"]),
        _deser_field(p["steady_state"]),
        Vector{Int}(_deser_field(p["state_indices"])),
        Vector{Int}(_deser_field(p["control_indices"])),
        Bool(p["converged"]),
        Int(p["iterations"]),
        _as_symbol(p["method"]);
        euler_error=T(p["euler_error"]),
        smolyak_levels=Matrix{Int}(_deser_field(p["smolyak_levels"])),
        refinements=Int(p["refinements"]),
        value_fn=_deser_field(p["value_fn"]),
        value_coefficients=_deser_field(p["value_coefficients"]),
    )
end

# ── DSER-05 Bayesian DSGE ────────────────────────────────────────────────────

function _from_serializable(::Type{DSGEPrior}, p::AbstractDict, ::Int)
    names = Symbol[_as_symbol(s) for s in _deser_field(p["param_names"])]
    dists_raw = _deser_field(p["distributions"])
    dists = Distribution[d for d in dists_raw]
    lower = _deser_field(p["lower"])
    T = eltype(lower)
    T <: AbstractFloat || (T = Float64)
    DSGEPrior{T}(names, dists, Vector{T}(lower), Vector{T}(_deser_field(p["upper"])))
end

# Inner ctors take the raw observation matrices and recompute H_inv / log_det_H.
function _from_serializable(::Type{DSGEStateSpace}, p::AbstractDict, ::Int)
    G1 = _deser_field(p["G1"])
    T = eltype(G1)
    T <: AbstractFloat || (T = Float64)
    DSGEStateSpace{T}(
        Matrix{T}(G1),
        Matrix{T}(_deser_field(p["impact"])),
        Matrix{T}(_deser_field(p["Z"])),
        Vector{T}(_deser_field(p["d"])),
        Matrix{T}(_deser_field(p["H"])),
        Matrix{T}(_deser_field(p["Q"])),
    )
end

function _from_serializable(::Type{NonlinearStateSpace}, p::AbstractDict, ::Int)
    hx = _deser_field(p["hx"])
    T = eltype(hx)
    T <: AbstractFloat || (T = Float64)
    _matT(x) = x === nothing ? nothing : Matrix{T}(x)
    _vecT(x) = x === nothing ? nothing : Vector{T}(x)
    NonlinearStateSpace{T}(
        Matrix{T}(hx),
        Matrix{T}(_deser_field(p["gx"])),
        Matrix{T}(_deser_field(p["eta"])),
        Vector{T}(_deser_field(p["steady_state"])),
        Vector{Int}(_deser_field(p["state_indices"])),
        Vector{Int}(_deser_field(p["control_indices"])),
        Int(p["order"]),
        _matT(_deser_field(p["hxx"])),
        _matT(_deser_field(p["gxx"])),
        _vecT(_deser_field(p["hsigmasigma"])),
        _vecT(_deser_field(p["gsigmasigma"])),
        _matT(_deser_field(p["hxxx"])),
        _matT(_deser_field(p["gxxx"])),
        _matT(_deser_field(p["hsigmax"])),
        _matT(_deser_field(p["gsigmax"])),
        _vecT(_deser_field(p["hsigmasigmasigma"])),
        _vecT(_deser_field(p["gsigmasigmasigma"])),
        Matrix{T}(_deser_field(p["Z"])),
        Vector{T}(_deser_field(p["d"])),
        Matrix{T}(_deser_field(p["H"])),
    )
end

function _from_serializable(::Type{ProjectionStateSpace}, p::AbstractDict, ::Int)
    coef = _deser_field(p["coefficients"])
    T = eltype(coef)
    T <: AbstractFloat || (T = Float64)
    ProjectionStateSpace{T}(
        Matrix{T}(coef),
        Matrix{Int}(_deser_field(p["multi_indices"])),
        Int(p["max_degree"]),
        Vector{T}(_deser_field(p["steady_state"])),
        Vector{Int}(_deser_field(p["state_indices"])),
        Vector{Int}(_deser_field(p["control_indices"])),
        Matrix{T}(_deser_field(p["impact"])),
        Matrix{T}(_deser_field(p["state_bounds"])),
        Vector{T}(_deser_field(p["scale"])),
        Vector{T}(_deser_field(p["shift"])),
        Matrix{T}(_deser_field(p["Z"])),
        Vector{T}(_deser_field(p["d"])),
        Matrix{T}(_deser_field(p["H"])),
    )
end

function _from_serializable(::Type{BayesianDSGE}, p::AbstractDict, ::Int)
    theta = _deser_field(p["theta_draws"])
    T = eltype(theta)
    T <: AbstractFloat || (T = Float64)
    me = _deser_field(p["measurement_error"])
    mani = _deser_field(_req_key(p, "manifest", "BayesianDSGE"))
    BayesianDSGE{T}(
        Matrix{T}(theta),
        Vector{T}(_deser_field(p["log_posterior"])),
        Symbol[_as_symbol(s) for s in _deser_field(p["param_names"])],
        _deser_field(p["priors"]),
        T(p["log_marginal_likelihood"]),
        _as_symbol(p["method"]),
        T(p["acceptance_rate"]),
        Vector{T}(_deser_field(p["ess_history"])),
        Vector{T}(_deser_field(p["phi_schedule"])),
        _deser_field(p["spec"]),
        _deser_field(p["solution"]),
        _deser_field(p["state_space"]),
        Int(p["n_failed_draws"]),
        Int(p["n_lik_evals"]),
        _as_symbol(p["solved_at"]),
        Matrix{T}(_deser_field(p["data"])),
        Symbol[_as_symbol(s) for s in _deser_field(p["observables"])],
        me === nothing ? nothing : Vector{T}(me),
        _as_symbol(p["solver"]),
        _deser_field(p["solver_kwargs"]),
        _deser_field(p["prefilter"]),
        _deser_field(p["trends"]);
        n_chains=Int(_req_key(p, "n_chains", "BayesianDSGE")),
        manifest=mani,
    )
end

function _from_serializable(::Type{BayesianDSGESimulation}, p::AbstractDict, ::Int)
    q = _deser_field(p["quantiles"])
    T = eltype(q)
    T <: AbstractFloat || (T = Float64)
    mani = _deser_field(_req_key(p, "manifest", "BayesianDSGESimulation"))
    BayesianDSGESimulation{T}(
        Array{T,3}(q),
        Matrix{T}(_deser_field(p["point_estimate"])),
        Int(p["T_periods"]),
        String[string(s) for s in _deser_field(p["variables"])],
        Vector{T}(_deser_field(p["quantile_levels"])),
        Array{T,3}(_deser_field(p["all_paths"]));
        manifest=mani,
    )
end

function _from_serializable(::Type{PrefilterSpec}, p::AbstractDict, ::Int)
    intercepts = _deser_field(p["intercepts"])
    T = eltype(intercepts)
    T <: AbstractFloat || (T = Float64)
    PrefilterSpec{T}(
        _as_symbol(p["transform"]),
        Symbol[_as_symbol(s) for s in _deser_field(p["observables"])],
        Vector{T}(intercepts),
        Vector{T}(_deser_field(p["slopes"])),
        Vector{T}(_deser_field(p["initial_levels"])),
        Vector{T}(_deser_field(p["final_levels"])),
        Matrix{T}(_deser_field(p["removed"])),
        T(p["lambda"]),
        Int(p["n_dropped"]),
    )
end

function _to_serializable(ip::IndividualProblem)
    _assert_serializable_ip_callables(ip)
    return _capture_fields(ip)
end

function _from_serializable(::Type{IndividualProblem}, p::AbstractDict, ::Int)
    beta = _deser_field(p["beta"])
    T = typeof(beta)
    T <: AbstractFloat || (T = Float64)
    labor = _deser_field(_req_key(p, "labor", "IndividualProblem"))
    IndividualProblem{T}(
        _deser_field(p["utility"]),
        _deser_field(p["utility_prime"]),
        _deser_field(p["utility_prime_inv"]),
        T(beta),
        _deser_field(p["budget_fn"]),
        Vector{T}(_deser_field(p["borrowing_constraint"])),
        _deser_field(p["adjustment_cost"]),
        Int(p["n_asset_dims"]);
        labor=labor,
    )
end

function _from_serializable(::Type{HouseholdSystem}, p::AbstractDict, ::Int)
    individual = _deser_field(p["individual"])
    individual isa IndividualProblem || throw(SerializationError(
        "HouseholdSystem.individual is not an IndividualProblem"))
    T = typeof(individual.beta)
    T <: AbstractFloat || (T = Float64)
    agg_raw = _deser_field(p["aggregation"])
    aggregation = Pair{Symbol,Function}[
        _as_symbol(pr.first) => pr.second for pr in agg_raw
    ]
    het = _deser_field(p["het_params"])
    het_params = Dict{Symbol,T}(_as_symbol(k) => convert(T, v) for (k, v) in het)
    HouseholdSystem{T}(
        individual,
        _deser_field(p["income"]),
        _deser_field(p["grid"]),
        aggregation,
        het_params;
        model=_as_symbol(p["model"]),
        distribution=_as_symbol(p["distribution"]),
    )
end

# ── DSER-07 HA results ───────────────────────────────────────────────────────

function _ha_symbol_array_dict(::Type{T}, raw) where {T}
    Dict{Symbol,Array{T}}(_as_symbol(k) => T.(v) for (k, v) in raw)
end
function _ha_symbol_t_dict(::Type{T}, raw) where {T}
    Dict{Symbol,T}(_as_symbol(k) => convert(T, v) for (k, v) in raw)
end
function _ha_symbol_vec_dict(::Type{T}, raw) where {T}
    Dict{Symbol,Vector{T}}(_as_symbol(k) => Vector{T}(v) for (k, v) in raw)
end
function _ha_symbol_mat_dict(::Type{T}, raw) where {T}
    Dict{Symbol,Matrix{T}}(_as_symbol(k) => Matrix{T}(v) for (k, v) in raw)
end

# 11 positionals + parametric= / euler=. Policies / prices / aggregates must
# re-enter as the declared Dict{Symbol,…} types, not Dict{Any,Any}.
function _from_serializable(::Type{HASteadyState}, p::AbstractDict, ::Int)
    dist = _deser_field(p["distribution"])
    T = eltype(dist)
    T <: AbstractFloat || (T = Float64)
    HASteadyState{T}(
        _ha_symbol_array_dict(T, _deser_field(p["policies"])),
        T.(dist),
        T.(_deser_field(p["value_fn"])),
        _ha_symbol_t_dict(T, _deser_field(p["prices"])),
        _ha_symbol_t_dict(T, _deser_field(p["aggregates"])),
        _deser_field(p["grid"]),
        _deser_field(p["income"]),
        Bool(p["converged"]),
        Int(p["iterations"]),
        T(p["euler_error"]),
        T(p["excess_demand"]);
        parametric=_deser_field(p["parametric"]),
        euler=_deser_field(p["euler"]),
    )
end

function _from_serializable(::Type{HADSGESolution}, p::AbstractDict, ::Int)
    ss = _deser_field(p["steady_state"])
    T = eltype(ss.distribution)
    T <: AbstractFloat || (T = Float64)
    jac_raw = _deser_field(p["jacobians"])
    jacobians = jac_raw === nothing ? nothing : _ha_symbol_mat_dict(T, jac_raw)
    obs_names = haskey(p, "obs_names") ? collect(String, p["obs_names"]) : String[]
    HADSGESolution{T}(
        ss,
        _deser_field(p["linear_solution"]),
        _as_symbol(p["method"]),
        _deser_field(p["spec"]),
        Matrix{T}(_deser_field(p["reduction_basis"])),
        Int(p["n_full_states"]),
        Int(p["n_reduced"]),
        T(p["explained_variance"]),
        jacobians,
        Matrix{T}(_deser_field(p["C_obs"])),
        Matrix{T}(_deser_field(p["D_obs"])),
        obs_names,
    )
end

function _from_serializable(::Type{KrusellSmithSolution}, p::AbstractDict, ::Int)
    ss = _deser_field(p["steady_state"])
    T = eltype(ss.distribution)
    T <: AbstractFloat || (T = Float64)
    mani = _deser_field(_req_key(p, "manifest", "KrusellSmithSolution"))
    KrusellSmithSolution{T}(
        ss,
        _ha_symbol_vec_dict(T, _deser_field(p["plm_coefficients"])),
        _ha_symbol_t_dict(T, _deser_field(p["r_squared"])),
        _deser_field(p["spec"]),
        Bool(p["converged"]),
        Int(p["iterations"]);
        manifest=mani,
    )
end

# 9 positionals + source= keyword.
function _from_serializable(::Type{DenHaanAccuracy}, p::AbstractDict, ::Int)
    ref = _deser_field(p["ref_path"])
    T = eltype(ref)
    T <: AbstractFloat || (T = Float64)
    DenHaanAccuracy{T}(
        _as_symbol(p["aggregate"]),
        T(p["dh_max"]),
        T(p["dh_mean"]),
        T(p["sigma_ref"]),
        T(p["sigma_plm"]),
        Vector{T}(ref),
        Vector{T}(_deser_field(p["plm_path"])),
        Int(p["T_sim"]),
        Int(p["T_burn"]);
        source=_as_symbol(p["source"]),
    )
end

# ── DSER-08 SSJ blocks ───────────────────────────────────────────────────────

function _ssj_curlyJ(::Type{T}, raw) where {T}
    out = Dict{Symbol,Dict{Symbol,Matrix{T}}}()
    for (k, inner) in raw
        d = Dict{Symbol,Matrix{T}}()
        for (ik, M) in inner
            d[_as_symbol(ik)] = Matrix{T}(M)
        end
        out[_as_symbol(k)] = d
    end
    return out
end

function _ssj_float_from_dict(raw, default::Type=Float64)
    for v in values(raw)
        v isa AbstractFloat && return typeof(v)
        if v isa AbstractArray && eltype(v) <: AbstractFloat
            return eltype(v)
        end
    end
    return default
end

function _assert_ssj_callable_loaded(val, kind::AbstractString, name::Symbol, field::AbstractString)
    val === nothing && throw(SerializationError(
        "$kind :$name has an anonymous $field; define it as a named function or a callable struct to make the model saveable"))
    _assert_ssj_callable(val, kind, name, field)
end

function _from_serializable_simpleblock(p::AbstractDict, ::Int)
    name = _as_symbol(p["name"])
    f = _deser_field(p["f"])
    _assert_ssj_callable_loaded(f, "SimpleBlock", name, "f")
    ss_in_raw = _deser_field(p["ss_inputs"])
    T = _ssj_float_from_dict(ss_in_raw)
    lags_raw = _deser_field(p["lags"])
    lags = Dict{Symbol,Vector{Int}}(_as_symbol(k) => Vector{Int}(v) for (k, v) in lags_raw)
    SimpleBlock(f;
        inputs=Symbol[_as_symbol(s) for s in _deser_field(p["inputs"])],
        outputs=Symbol[_as_symbol(s) for s in _deser_field(p["outputs"])],
        ss_inputs=_ha_symbol_t_dict(T, ss_in_raw),
        lags=lags,
        name=name)
end
_from_serializable(::Type{SimpleBlock}, p::AbstractDict, ver::Int) =
    _from_serializable_simpleblock(p, ver)
_from_serializable(::Type{<:SimpleBlock}, p::AbstractDict, ver::Int) =
    _from_serializable_simpleblock(p, ver)

function _from_serializable_hetblock(p::AbstractDict, ::Int)
    ss = _deser_field(p["steady_state"])
    T = eltype(ss.distribution)
    T <: AbstractFloat || (T = Float64)
    HetBlock(ss, _deser_field(p["individual"]), _deser_field(p["grid"]),
             _deser_field(p["income"]);
             inputs=Symbol[_as_symbol(s) for s in _deser_field(p["inputs"])],
             outputs=Symbol[_as_symbol(s) for s in _deser_field(p["outputs"])],
             name=_as_symbol(p["name"]),
             dx=T(p["dx"]))
end
_from_serializable(::Type{HetBlock}, p::AbstractDict, ver::Int) =
    _from_serializable_hetblock(p, ver)
_from_serializable(::Type{<:HetBlock}, p::AbstractDict, ver::Int) =
    _from_serializable_hetblock(p, ver)

function _from_serializable_mitblock(p::AbstractDict, ::Int)
    name = _as_symbol(p["name"])
    ev = _deser_field(p["evaluate"])
    _assert_ssj_callable_loaded(ev, "MitBlock", name, "evaluate")
    ss_in_raw = _deser_field(p["ss_inputs"])
    T = _ssj_float_from_dict(ss_in_raw)
    MitBlock(ev, T;
        inputs=Symbol[_as_symbol(s) for s in _deser_field(p["inputs"])],
        outputs=Symbol[_as_symbol(s) for s in _deser_field(p["outputs"])],
        ss_inputs=_ha_symbol_t_dict(T, ss_in_raw),
        ss_outputs=_ha_symbol_t_dict(T, _deser_field(p["ss_outputs"])),
        name=name,
        dx=T(p["dx"]))
end
_from_serializable(::Type{MitBlock}, p::AbstractDict, ver::Int) =
    _from_serializable_mitblock(p, ver)
_from_serializable(::Type{<:MitBlock}, p::AbstractDict, ver::Int) =
    _from_serializable_mitblock(p, ver)

function _from_serializable_ssjmodel(p::AbstractDict, ::Int)
    blocks_raw = _deser_field(p["blocks"])
    blocks = AbstractSSJBlock[b for b in blocks_raw]
    ss_raw = _deser_field(p["ss_values"])
    T = _ssj_float_from_dict(ss_raw)
    SSJModel{T}(
        _as_symbol(p["name"]),
        blocks,
        Symbol[_as_symbol(s) for s in _deser_field(p["exogenous"])],
        Symbol[_as_symbol(s) for s in _deser_field(p["endogenous"])],
        _ha_symbol_t_dict(T, ss_raw),
    )
end
_from_serializable(::Type{SSJModel}, p::AbstractDict, ver::Int) =
    _from_serializable_ssjmodel(p, ver)
_from_serializable(::Type{<:SSJModel}, p::AbstractDict, ver::Int) =
    _from_serializable_ssjmodel(p, ver)

function _from_serializable_ssjgejacobian(p::AbstractDict, ::Int)
    H_U_raw = _deser_field(p["H_U"])
    T = eltype(H_U_raw)
    T <: AbstractFloat || (T = Float64)
    H_U = Matrix{T}(H_U_raw)
    H_Z = Matrix{T}(_deser_field(p["H_Z"]))
    curlyJ = _ssj_curlyJ(T, _deser_field(p["curlyJ"]))
    fact = lu(H_U; check=false)
    issuccess(fact) || throw(SingularSystemError(
        "load_model: clearing Jacobian H_U for SSJGEJacobian is singular — verify targets $(p["targets"]) respond to unknowns $(p["unknowns"])."))
    SSJGEJacobian{T}(
        _deser_field(p["model"]),
        Symbol[_as_symbol(s) for s in _deser_field(p["unknowns"])],
        Symbol[_as_symbol(s) for s in _deser_field(p["targets"])],
        Symbol[_as_symbol(s) for s in _deser_field(p["shocks"])],
        Int(p["T_horizon"]),
        H_U, H_Z, curlyJ, fact,
    )
end
_from_serializable(::Type{SSJGEJacobian}, p::AbstractDict, ver::Int) =
    _from_serializable_ssjgejacobian(p, ver)
_from_serializable(::Type{<:SSJGEJacobian}, p::AbstractDict, ver::Int) =
    _from_serializable_ssjgejacobian(p, ver)

function _from_serializable_ssjir(p::AbstractDict, ::Int)
    paths = _deser_field(p["paths"])
    T = _ssj_float_from_dict(paths)
    SSJImpulseResponse{T}(
        _ha_symbol_vec_dict(T, paths),
        _ha_symbol_vec_dict(T, _deser_field(p["first_order"])),
        _ha_symbol_vec_dict(T, _deser_field(p["correction"])),
        _ha_symbol_vec_dict(T, _deser_field(p["shocks"])),
        Symbol[_as_symbol(s) for s in _deser_field(p["unknowns"])],
        Symbol[_as_symbol(s) for s in _deser_field(p["targets"])],
        Int(p["order"]),
        Int(p["T_horizon"]),
        _ha_symbol_t_dict(T, _deser_field(p["target_residual"])),
    )
end
_from_serializable(::Type{SSJImpulseResponse}, p::AbstractDict, ver::Int) =
    _from_serializable_ssjir(p, ver)
_from_serializable(::Type{<:SSJImpulseResponse}, p::AbstractDict, ver::Int) =
    _from_serializable_ssjir(p, ver)

# ── DSER-10 DCEGM / firms / intermediary ─────────────────────────────────────

function _dcegm_vecarray3(::Type{T}, raw) where {T}
    out = Array{Vector{T},3}(undef, size(raw)...)
    @inbounds for i in eachindex(raw)
        out[i] = Vector{T}(raw[i])
    end
    return out
end

function _from_serializable_dcegmproblem(p::AbstractDict, ::Int)
    inc = _deser_field(p["income_process"])
    T = eltype(inc.states)
    T <: AbstractFloat || (T = Float64)
    prob = DCEGMProblem(;
        beta=T(p["beta"]),
        R=T(p["R"]),
        utility=_deser_field(p["utility"]),
        utility_prime=_deser_field(p["utility_prime"]),
        utility_prime_inv=_deser_field(p["utility_prime_inv"]),
        income=_deser_field(p["income"]),
        options=Symbol[_as_symbol(s) for s in _deser_field(p["options"])],
        absorbing=Bool[Bool(x) for x in _deser_field(p["absorbing"])],
        asset_grid=Vector{T}(_deser_field(p["asset_grid"])),
        income_process=inc,
        n_periods=Int(p["n_periods"]),
        taste_shock_scale=T(p["taste_shock_scale"]),
        credit_limit=T(p["credit_limit"]),
    )
    _assert_serializable_dcegm_callables(prob)
    return prob
end
_from_serializable(::Type{DCEGMProblem}, p::AbstractDict, ver::Int) =
    _from_serializable_dcegmproblem(p, ver)
_from_serializable(::Type{<:DCEGMProblem}, p::AbstractDict, ver::Int) =
    _from_serializable_dcegmproblem(p, ver)

# DCEGMSystem removed in v2.0 (DSL-05 #1001); DCEGMProblem round-trips directly.

function _from_serializable_dcegmsolution(p::AbstractDict, ::Int)
    M_raw = _deser_field(p["M"])
    T = Float64
    if !isempty(M_raw)
        el = eltype(first(M_raw))
        el <: AbstractFloat && (T = el)
    end
    DCEGMSolution{T}(
        _dcegm_vecarray3(T, M_raw),
        _dcegm_vecarray3(T, _deser_field(p["c"])),
        _dcegm_vecarray3(T, _deser_field(p["v"])),
        Array{T,3}(_deser_field(p["ev_constrained"])),
        Array{Int,3}(_deser_field(p["n_kinks"])),
        _deser_field(p["prob"]),
        Int(p["n_periods"]),
        Bool(p["converged"]),
        Int(p["iterations"]),
        T(p["sup_diff"]),
    )
end
_from_serializable(::Type{DCEGMSolution}, p::AbstractDict, ver::Int) =
    _from_serializable_dcegmsolution(p, ver)
_from_serializable(::Type{<:DCEGMSolution}, p::AbstractDict, ver::Int) =
    _from_serializable_dcegmsolution(p, ver)

function _from_serializable(::Type{DCEGMFirm}, p::AbstractDict, ::Int)
    DCEGMFirm(; alpha=p["alpha"], delta=p["delta"], Z=p["Z"], L=p["L"])
end
_from_serializable(::Type{<:DCEGMFirm}, p::AbstractDict, ver::Int) =
    _from_serializable(DCEGMFirm, p, ver)

function _from_serializable_intermediarysystem(p::AbstractDict, ::Int)
    grid = _deser_field(p["grid"])
    T = eltype(grid.grids[1])
    T <: AbstractFloat || (T = Float64)
    agg_raw = _deser_field(p["aggregation"])
    aggregation = Pair{Symbol,Function}[
        _as_symbol(pr.first) => pr.second for pr in agg_raw
    ]
    het = _deser_field(p["het_params"])
    het_params = Dict{Symbol,T}(_as_symbol(k) => convert(T, v) for (k, v) in het)
    IntermediarySystem{T}(
        grid,
        _deser_field(p["xi"]),
        T(p["kappa"]), T(p["beta"]), T(p["sigma"]), T(p["lambda"]),
        T(p["zeta1"]), T(p["zeta2"]), T(p["R"]), T(p["rk"]),
        T(p["Z"]), T(p["alpha"]), T(p["n_enter"]),
        het_params, aggregation,
        _as_symbol(p["model"]), _as_symbol(p["distribution"]),
    )
end
_from_serializable(::Type{IntermediarySystem}, p::AbstractDict, ver::Int) =
    _from_serializable_intermediarysystem(p, ver)
_from_serializable(::Type{<:IntermediarySystem}, p::AbstractDict, ver::Int) =
    _from_serializable_intermediarysystem(p, ver)

function _from_serializable_intermediarype(p::AbstractDict, ::Int)
    V = _deser_field(p["V"])
    T = eltype(V)
    T <: AbstractFloat || (T = Float64)
    IntermediaryPE{T}(
        Matrix{T}(V),
        Matrix{T}(_deser_field(p["l_policy"])),
        Matrix{T}(_deser_field(p["b_policy"])),
        _ha_symbol_t_dict(T, _deser_field(p["prices"])),
        Bool(p["converged"]),
        Int(p["iterations"]),
    )
end
_from_serializable(::Type{IntermediaryPE}, p::AbstractDict, ver::Int) =
    _from_serializable_intermediarype(p, ver)
_from_serializable(::Type{<:IntermediaryPE}, p::AbstractDict, ver::Int) =
    _from_serializable_intermediarype(p, ver)

function _from_serializable_intermediaryss(p::AbstractDict, ::Int)
    dist = _deser_field(p["distribution"])
    T = eltype(dist)
    T <: AbstractFloat || (T = Float64)
    IntermediarySteadyState{T}(
        _deser_field(p["system"]),
        Matrix{T}(_deser_field(p["V"])),
        Matrix{T}(_deser_field(p["l_policy"])),
        Matrix{T}(_deser_field(p["b_policy"])),
        Matrix{T}(dist),
        _ha_symbol_t_dict(T, _deser_field(p["prices"])),
        _ha_symbol_t_dict(T, _deser_field(p["aggregates"])),
        _deser_field(p["grid"]),
        _deser_field(p["xi"]),
        Bool(p["converged"]),
        Int(p["iterations"]),
        T(p["excess_demand"]),
    )
end
_from_serializable(::Type{IntermediarySteadyState}, p::AbstractDict, ver::Int) =
    _from_serializable_intermediaryss(p, ver)
_from_serializable(::Type{<:IntermediarySteadyState}, p::AbstractDict, ver::Int) =
    _from_serializable_intermediaryss(p, ver)

# ── DSER-09 OLG / continuous-time ────────────────────────────────────────────
# CTTwoAssetSolution has a 12-positional keyword inner constructor; the
# trailing diagnostics (kfe_residual, hjb_iterations, bdelta, adelta) are
# keywords, so the generic 16-field positional call misses it.

function _from_serializable_cttwoassetsolution(p::AbstractDict, ::Int)
    b = Vector(_deser_field(p["b"]))
    T = eltype(b)
    T <: AbstractFloat || (T = Float64)
    b = Vector{T}(b)
    a = Vector{T}(_deser_field(p["a"]))
    V = Array{T,3}(_deser_field(p["V"]))
    c = Array{T,3}(_deser_field(p["c"]))
    d = Array{T,3}(_deser_field(p["d"]))
    sb = Array{T,3}(_deser_field(p["sb"]))
    sa = Array{T,3}(_deser_field(p["sa"]))
    g = Array{T,3}(_deser_field(p["g"]))
    gen = _deser_field(p["gen"])
    gen isa SparseMatrixCSC || throw(SerializationError(
        "CTTwoAssetSolution.gen is not a SparseMatrixCSC"))
    CTTwoAssetSolution{T}(
        b, a, V, c, d, sb, sa, g, T(p["B"]), T(p["A"]), gen, Bool(p["hjb_converged"]);
        kfe_residual=T(p["kfe_residual"]),
        hjb_iterations=Int(p["hjb_iterations"]),
        bdelta=Vector{T}(_deser_field(p["bdelta"])),
        adelta=Vector{T}(_deser_field(p["adelta"])),
    )
end
_from_serializable(::Type{CTTwoAssetSolution}, p::AbstractDict, ver::Int) =
    _from_serializable_cttwoassetsolution(p, ver)
_from_serializable(::Type{<:CTTwoAssetSolution}, p::AbstractDict, ver::Int) =
    _from_serializable_cttwoassetsolution(p, ver)

function _from_serializable(::Type{ObservationTrends}, p::AbstractDict, ::Int)
    function _trend_term(x, ::Type{S}) where {S}
        x isa Symbol && return x
        x isa AbstractString && return Symbol(x)
        return S(x)
    end
    constants = _deser_field(p["constants"])
    T = Float64
    for v in constants
        if v isa AbstractFloat
            T = typeof(v)
            break
        end
    end
    ObservationTrends{T}(
        Symbol[_as_symbol(s) for s in _deser_field(p["observables"])],
        Union{T,Symbol}[_trend_term(x, T) for x in constants],
        Union{T,Symbol}[_trend_term(x, T) for x in _deser_field(p["linears"])],
        Union{T,Symbol}[_trend_term(x, T) for x in _deser_field(p["quadratics"])],
    )
end
