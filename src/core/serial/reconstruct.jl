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
    return T(args...)
end

# ─────────────────────────────────────────────────────────────────────────────
# Per-type reconstruction
# ─────────────────────────────────────────────────────────────────────────────

# Generic reconstruction: deserialize each public field and route through the
# type's real constructor (validation preserved). Forward-safe: a v1 loader
# knows exactly the v1 field set via `fieldnames(T)`.
function _from_serializable(::Type{T}, p::AbstractDict, ::Int) where {T}
    args = Any[]
    for (i, f) in enumerate(fieldnames(T))
        key = String(f)
        # A field added to the struct after the file was written must surface as
        # the format's typed error, not a raw KeyError (#538). Trailing `manifest`
        # is the RSER-13 exception: older files default it to `nothing`. PVAR
        # bootstrap IRF fields were added in the same change without a format
        # bump; a v1 payload without them also defaults to `nothing`.
        if !haskey(p, key)
            if f === :manifest || f === :boot_irf || f === :boot_lower ||
               f === :boot_upper || f === :boot_draws || f === :model
                push!(args, nothing)
                continue
            end
            if f === :first_stage_F
                push!(args, NaN)   # IV-GMM diagnostic added in v0.9.7 (#815)
                continue
            end
            if f === :alpha && T <: QuantileRegModel
                push!(args, 1 - DEFAULT_CI_MICRO)  # added in v1.1.2 (#936)
                continue
            end
            if f === :conf_level && (T <: BaiPerronResult || T <: CorTestResult)
                push!(args, T <: BaiPerronResult ? DEFAULT_CI_MACRO : 0.95)  # added in v1.1.2 (#939, #940)
                continue
            end
            if f === :converged && T <: NowcastDFM
                push!(args, true)
                continue
            end
            if f === :iterations && T <: NowcastDFM
                push!(args, Int(_deser_field(p["n_iter"])))
                continue
            end
            if f === :depvar && i <= fieldcount(T) && fieldtype(T, i) <: AbstractString
                push!(args, "y")  # added in v1.1.5 (#972)
                continue
            end
            if f === :dates && i <= fieldcount(T)
                push!(args, fieldtype(T, i) >: Nothing ? nothing : String[])  # added in v1.1.5 (#973)
                continue
            end
            if f === :omitted && (T <: PanelRegModel || T <: ARDLModel || T <: DIDResult)
                len = if T <: PanelRegModel
                    length(_deser_field(p["beta"]))
                elseif T <: ARDLModel
                    length(_deser_field(p["coef"]))
                else
                    length(_deser_field(p["att"]))
                end
                push!(args, fill(false, len))  # added in v1.1.5 (#980)
                continue
            end
            throw(SerializationError(
                "field '$key' of $(nameof(T)) is missing from the payload — the file " *
                "was saved by an older package version, before this field existed. " *
                "Re-create and re-save the object with the current version."))
        end
        push!(args, _deser_field(p[key]))
    end
    return _generic_construct(T, args)
end

# ── explicit overrides where the constructor is not a plain positional call ──

function _from_serializable(::Type{VARModel}, p::AbstractDict, ::Int)
    dates_raw = get(p, "dates", nothing)
    dates = dates_raw === nothing ? nothing : String[string(d) for d in dates_raw]
    VARModel(p["Y"], p["p"], p["B"], p["U"], p["Sigma"], p["aic"], p["bic"], p["hqic"], p["varnames"], dates)
end

# `manifest` is a keyword-defaulted constructor argument, not a positional field.
function _from_serializable(::Type{BVARPosterior}, p::AbstractDict, ::Int)
    T = eltype(p["B_draws"])
    mani = _manifest_from_dict(get(p, "manifest", nothing))
    BVARPosterior{T}(p["B_draws"], p["Sigma_draws"], p["n_draws"], p["p"], p["n"],
                     p["data"], _as_symbol(p["prior"]), _as_symbol(p["sampler"]),
                     p["varnames"]; manifest=mani)
end

function _from_serializable(::Type{RegModel}, p::AbstractDict, ::Int)
    T = eltype(p["y"])
    omitted_raw = get(p, "omitted", nothing)
    omitted = omitted_raw === nothing ? fill(false, length(p["beta"])) : Bool.(omitted_raw)
    RegModel{T}(p["y"], p["X"], p["beta"], p["vcov_mat"], p["residuals"], p["fitted"],
                p["ssr"], p["tss"], p["r2"], p["adj_r2"], p["f_stat"], p["f_pval"],
                p["loglik"], p["aic"], p["bic"], p["varnames"], _as_symbol(p["method"]),
                _as_symbol(p["cov_type"]), p["weights"], p["Z"], p["endogenous"],
                p["first_stage_f"], p["sargan_stat"], p["sargan_pval"],
                p["cragg_donald_f"], p["kleibergen_paap_f"], p["stock_yogo_10pct"],
                get(p, "kclass_k", nothing), get(p, "kappa_hat", nothing), omitted,
                get(p, "depvar", "y"))
end

function _from_serializable(::Type{LogitModel}, p::AbstractDict, ::Int)
    T = eltype(p["y"])
    LogitModel{T}(p["y"], p["X"], p["beta"], p["vcov_mat"], p["residuals"], p["fitted"],
                  p["loglik"], p["loglik_null"], p["pseudo_r2"], p["aic"], p["bic"],
                  p["varnames"], p["converged"], p["iterations"], _as_symbol(p["cov_type"]),
                  get(p, "depvar", "y"))
end

function _from_serializable(::Type{ProbitModel}, p::AbstractDict, ::Int)
    T = eltype(p["y"])
    ProbitModel{T}(p["y"], p["X"], p["beta"], p["vcov_mat"], p["residuals"], p["fitted"],
                   p["loglik"], p["loglik_null"], p["pseudo_r2"], p["aic"], p["bic"],
                   p["varnames"], p["converged"], p["iterations"], _as_symbol(p["cov_type"]),
                   get(p, "depvar", "y"))
end

function _from_serializable(::Type{LPModel}, p::AbstractDict, ::Int)
    cov = _cov_from_dict(p["cov_estimator"])
    LPModel(p["Y"], p["shock_var"], p["response_vars"], p["horizon"], p["lags"],
            p["B"], p["residuals"], p["vcov"], p["T_eff"], cov, p["varnames"])
end

# v1 StateSpaceModel payloads written before `G` was added omit `"G"`; default
# missing `"G"` to `nothing` here rather than relaxing the generic missing-key
# check for unrelated types that carry a required `:G` field.
function _from_serializable_statespace(p::AbstractDict, ::Int)
    args = Any[]
    for f in fieldnames(StateSpaceModel)
        key = String(f)
        if !haskey(p, key)
            if f === :G
                push!(args, nothing)
                continue
            end
            throw(SerializationError(
                "field '$key' of StateSpaceModel is missing from the payload — the file " *
                "was saved by an older package version, before this field existed. " *
                "Re-create and re-save the object with the current version."))
        end
        push!(args, _deser_field(p[key]))
    end
    return _generic_construct(StateSpaceModel, args)
end
_from_serializable(::Type{StateSpaceModel}, p::AbstractDict, ver::Int) =
    _from_serializable_statespace(p, ver)
_from_serializable(::Type{<:StateSpaceModel}, p::AbstractDict, ver::Int) =
    _from_serializable_statespace(p, ver)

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
    dates_raw = get(p, "dates", nothing)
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

# Nested `NamedEquation.residual` is ignored — recompiled from `expr` once the
# owning `ModelSpec` has `endog` / `exog` / `params`. Standalone load uses a
# placeholder; `ModelSpec` reconstruction replaces it.
function _from_serializable(::Type{NamedEquation}, p::AbstractDict, ::Int)
    name = _as_symbol(p["name"])
    defines = p["defines"] === nothing ? nothing : _as_symbol(_deser_field(p["defines"]))
    expr = _deser_field(p["expr"])
    expr isa Expr || throw(SerializationError("NamedEquation.expr is not an Expr"))
    timing = _deser_field(p["timing"])
    timing isa TimingInfo || throw(SerializationError("NamedEquation.timing is not a TimingInfo"))
    regimes_raw = _deser_field(get(p, "regimes", Dict{Symbol,NamedEquation}()))
    regimes = Dict{Symbol,NamedEquation}()
    if regimes_raw isa AbstractDict
        for (k, v) in regimes_raw
            v isa NamedEquation || continue
            regimes[_as_symbol(k)] = v
        end
    end
    NamedEquation(name, defines, expr, identity; timing=timing, regimes=regimes)
end

function _from_serializable(::Type{ModelSpec}, p::AbstractDict, ver::Int)
    _from_serializable_modelspec(p, ver)
end
function _from_serializable(::Type{<:ModelSpec}, p::AbstractDict, ver::Int)
    _from_serializable_modelspec(p, ver)
end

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

function _to_serializable(m::ModelSpec)
    d = _capture_fields(m)
    d["had_ss_fn"] = m.ss_fn !== nothing
    return d
end

function _from_serializable_modelspec(p::AbstractDict, ver::Int)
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

    function _as_named_eq(eq)
        eq isa NamedEquation && return eq
        eq isa AbstractDict && return _from_serializable(NamedEquation, eq, ver)
        throw(SerializationError("ModelSpec equation payload is not a NamedEquation"))
    end

    equations = NamedEquation[_recompile_named_equation(_as_named_eq(eq), endog, exog, params)
                              for eq in _deser_field(p["equations"])]
    residual_fns = Function[eq.residual for eq in equations]

    original_endog = Symbol[_as_symbol(s) for s in _deser_field(p["original_endog"])]
    # Parser stores `identity` residuals on `original_equations` (pre-augmentation
    # AST, including deep exog news lags). Display uses `.expr`, not `.residual`.
    original_equations = NamedEquation[_as_named_eq(eq)
                                       for eq in _deser_field(p["original_equations"])]

    n_expect = Int(p["n_expect"])
    forward_indices = Int[Int(i) for i in _deser_field(p["forward_indices"])]
    ss_vec = _deser_field(p["steady_state"])
    steady_state = isempty(ss_vec) ? T[] : T[convert(T, x) for x in ss_vec]
    varnames = String[string(s) for s in _deser_field(p["varnames"])]
    bellman_controls = Symbol[_as_symbol(s) for s in _deser_field(p["bellman_controls"])]
    bellman_consumption = let c = _deser_field(p["bellman_consumption"])
        c === nothing ? nothing : _as_symbol(c)
    end
    ir = _deser_field(p["ir"])
    ir isa ModelIR || throw(SerializationError("ModelSpec.ir is not a ModelIR"))
    linear = Bool(p["linear"])
    had_ss_fn = Bool(get(p, "had_ss_fn", false))
    ss_fn = _recompile_ss_fn_from_ir(ir, params, length(endog), linear, had_ss_fn)
    agents = _deser_field(p["agents"])
    agents isa NamedTuple || throw(SerializationError("ModelSpec.agents is not a NamedTuple"))

    return ModelSpec{T}(
        endog, exog, params, param_values, equations, residual_fns,
        n_expect, forward_indices, steady_state, ss_fn;
        original_endog=original_endog,
        original_equations=original_equations,
        augmented=Bool(p["augmented"]),
        max_lag=Int(p["max_lag"]),
        max_lead=Int(p["max_lead"]),
        linear=linear,
        bellman_utility=_deser_field(p["bellman_utility"]),
        bellman_beta=_deser_field(p["bellman_beta"]),
        bellman_consumption=bellman_consumption,
        bellman_controls=bellman_controls,
        agents=agents,
        ir=ir,
        varnames=varnames,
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
    mani = _deser_field(get(p, "manifest", nothing))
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
        n_chains=Int(get(p, "n_chains", 1)),
        manifest=mani,
    )
end

function _from_serializable(::Type{BayesianDSGESimulation}, p::AbstractDict, ::Int)
    q = _deser_field(p["quantiles"])
    T = eltype(q)
    T <: AbstractFloat || (T = Float64)
    mani = _deser_field(get(p, "manifest", nothing))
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
    labor = _deser_field(get(p, "labor", nothing))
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
    )
end

function _from_serializable(::Type{KrusellSmithSolution}, p::AbstractDict, ::Int)
    ss = _deser_field(p["steady_state"])
    T = eltype(ss.distribution)
    T <: AbstractFloat || (T = Float64)
    mani = _deser_field(get(p, "manifest", nothing))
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

function _from_serializable(::Type{DCEGMSystem}, p::AbstractDict, ::Int)
    DCEGMSystem(_deser_field(p["problem"]))
end
_from_serializable(::Type{<:DCEGMSystem}, p::AbstractDict, ver::Int) =
    _from_serializable(DCEGMSystem, p, ver)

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
