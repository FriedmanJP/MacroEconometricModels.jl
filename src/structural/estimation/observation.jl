# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Declarative measurement-equation layer (`@observe`, `ObservationModel`,
`ObsEquationIR`, `bind_data`, `compile_observation`) decoupling empirical
observables, measurement error covariance `H(θ_obs)`, deterministic trends,
prefilters, and survey expectations from structural [`Economy`](@ref) models
(`DSL-04`, #1000).

Key guarantees:
- Pure-data IR (`ObservationModel`, `ObsEquationIR`) with zero closures and
  zero `Core.eval` / `Base.invokelatest`.
- Swapping observables, measurement errors, or trends never mutates or
  recompiles the structural `Economy` (observation-side lag/consensus
  augmentation happens strictly inside `compile_observation`).
- Supports growth rates (`100 * (y[t] - y[t - 1]) + mu_y + Normal(0, sigma_me)`),
  deterministic linear/quadratic trends (`t`, `t^2`), diagonal or full PSD
  parameterized `H(θ_obs)`, and survey expectations / lagged revisions
  (`𝔼[π[t + 1] | :firms]`, `𝔼[π[t + 1] | :firms, t - 1]`,
  `𝔼[π[t + 1] | firms[t - 1]]`) across `FullInformation`,
  `CognitiveDiscounting`, `StickyInformation`, and `Shannon` RI.
- Automatic `TimeSeriesData` column binding by observable name plus `NaN`
  missing-data preservation and `PrefilterSpec` tracking.
"""

# =============================================================================
# Pure-Data Observation IR Types
# =============================================================================

"""
    ObsEquationIR(name::Symbol, expr::SymExpr, noise_sd::Union{Nothing,SymExpr})

Pure-data intermediate representation of a single measurement equation:
`name[t] = expr + v_t`, where `v_t ~ Normal(0, noise_sd)` (or zero when
`noise_sd === nothing` and no shared covariance matrix is set).

# Fields
- `name::Symbol`: observable series name matched to columns of `TimeSeriesData`.
- `expr::SymExpr`: symbolic right-hand-side expression mapping structural variables, lags, trends, and expectations to the observable.
- `noise_sd::Union{Nothing,SymExpr}`: optional symbolic measurement-error standard deviation (`nothing` when noiseless or governed by a shared covariance matrix).
"""
struct ObsEquationIR
    name::Symbol
    expr::SymExpr
    noise_sd::Union{Nothing,SymExpr}
end

"""
    ObservationModel{T<:AbstractFloat}

Immutable pure-data observation model mapping structural model variables,
lags, survey expectations, and deterministic trends to observed time series.

# Fields
- `name::Symbol` — display name of the observation block
- `equations::Vector{ObsEquationIR}` — ordered measurement equations
- `obs_names::Vector{Symbol}` — observable variable names (matched to `TimeSeriesData`)
- `params::Vector{ParameterDecl}` — observation-only parameters (`μ_y`, `σ_me`, trend slopes, covariance parameters) kept strictly outside `@model @parameters`
- `cov_mode::Symbol` — `:diagonal` (from `+ Normal(0, sd)` terms), `:zero`, `:auto`, or `:matrix` (full PSD parameterized `H(θ_obs)`)
- `cov_exprs::Matrix{SymExpr}` — `n_obs × n_obs` symbolic entries when `cov_mode === :matrix`, else `0×0`
- `cov_is_cholesky::Bool` — when `true` and `cov_mode === :matrix`, `H = L * L'` where `L` is lower-triangular from `cov_exprs` (guaranteed PSD)
- `prefilter::Symbol` — default prefilter (`:none`, `:demean`, `:first_diff`, `:hp`, `:hamilton`, `:bk`)
- `hp_lambda::T` — smoothing parameter when `prefilter === :hp`
"""
struct ObservationModel{T<:AbstractFloat}
    name::Symbol
    equations::Vector{ObsEquationIR}
    obs_names::Vector{Symbol}
    params::Vector{ParameterDecl}
    cov_mode::Symbol
    cov_exprs::Matrix{SymExpr}
    cov_is_cholesky::Bool
    prefilter::Symbol
    hp_lambda::T

    function ObservationModel{T}(name::Symbol,
                                 equations::Vector{ObsEquationIR},
                                 params::Vector{ParameterDecl},
                                 cov_mode::Symbol,
                                 cov_exprs::Matrix{SymExpr},
                                 cov_is_cholesky::Bool,
                                 prefilter::Symbol,
                                 hp_lambda::T) where {T<:AbstractFloat}
        isempty(equations) && throw(SpecificationError(
            "ObservationModel: must contain at least one measurement equation.";
            context="ObservationModel"))
        obs_names = Symbol[eq.name for eq in equations]
        length(unique(obs_names)) == length(obs_names) || throw(SpecificationError(
            "ObservationModel: duplicate observable names in $obs_names.";
            context="ObservationModel"))
        cov_mode in (:diagonal, :zero, :auto, :matrix) || throw(ArgumentError(
            "ObservationModel: cov_mode must be :diagonal, :zero, :auto, or :matrix, got :$cov_mode."))
        if cov_mode === :matrix
            n = length(obs_names)
            size(cov_exprs) == (n, n) || throw(DimensionMismatch(
                "ObservationModel: cov_exprs must be $(n)×$(n), got $(size(cov_exprs))."))
        end
        prefilter in (:none, :demean, :first_diff, :hp, :hamilton, :bk) || throw(ArgumentError(
            "ObservationModel: unsupported prefilter :$prefilter."))
        new{T}(name, equations, obs_names, params, cov_mode, cov_exprs,
               cov_is_cholesky, prefilter, hp_lambda)
    end
end

Base.length(obs::ObservationModel) = length(obs.obs_names)

"""
    observation_param_defaults(obs::ObservationModel{T}) -> Dict{Symbol,T}

Return a dictionary mapping each observation-only parameter name declared in
`obs.params` with a finite default value to its numeric value of type `T`.

# Arguments
- `obs::ObservationModel{T}`: pure-data observation model.

# Returns
- `Dict{Symbol,T}`: default values for declared observation-only parameters.
"""
function observation_param_defaults(obs::ObservationModel{T}) where {T<:AbstractFloat}
    d = Dict{Symbol,T}()
    for p in obs.params
        if !isnan(p.value)
            d[p.name] = T(p.value)
        end
    end
    return d
end

"""
    ObservationModel(observables::AbstractVector{Symbol};
                     measurement_error=nothing,
                     trends=nothing,
                     prefilter::Symbol=:none,
                     hp_lambda::Real=1600.0,
                     params::Vector{ParameterDecl}=ParameterDecl[],
                     name::Symbol=:obs) -> ObservationModel{Float64}

Programmatic convenience constructor creating a direct-selection
[`ObservationModel`](@ref) where each `obs_i[t] ~ obs_i[t]`.

# Keyword Arguments
- `measurement_error=nothing`: measurement-error specification (`nothing` for zero error, `:auto`, a length-`n` vector of standard deviations/parameter symbols, or an `n × n` covariance matrix).
- `trends=nothing`: optional deterministic trend expressions added to each measurement equation.
- `prefilter::Symbol=:none`: default data prefilter (`:none`, `:demean`, `:first_diff`, `:hp`, `:hamilton`, or `:bk`).
- `hp_lambda::Real=1600.0`: Hodrick-Prescott smoothing parameter used when `prefilter === :hp`.
- `params::Vector{ParameterDecl}=ParameterDecl[]`: optional observation-only parameter declarations.
- `name::Symbol=:obs`: display name of the observation block.
"""
function ObservationModel(observables::AbstractVector{Symbol};
                          measurement_error=nothing,
                          trends=nothing,
                          prefilter::Symbol=:none,
                          hp_lambda::Real=1600.0,
                          params::Vector{ParameterDecl}=ParameterDecl[],
                          name::Symbol=:obs)
    isempty(observables) && throw(ArgumentError(
        "ObservationModel: observables must be non-empty."))
    n = length(observables)
    cov_mode = :zero
    sd_exprs = Union{Nothing,SymExpr}[nothing for _ in 1:n]
    cov_mat = Matrix{SymExpr}(undef, 0, 0)

    if measurement_error === :auto
        cov_mode = :auto
    elseif measurement_error isa AbstractVector
        length(measurement_error) == n || throw(DimensionMismatch(
            "ObservationModel: measurement_error length ($(length(measurement_error))) must match observables ($n)."))
        cov_mode = :diagonal
        for i in 1:n
            sd_exprs[i] = measurement_error[i] isa Symbol ?
                sym_ident(measurement_error[i]) : sym_const(Float64(measurement_error[i]))
        end
    elseif measurement_error isa AbstractMatrix
        size(measurement_error) == (n, n) || throw(DimensionMismatch(
            "ObservationModel: measurement_error matrix must be $(n)×$(n), got $(size(measurement_error))."))
        cov_mode = :matrix
        cov_mat = Matrix{SymExpr}(undef, n, n)
        for j in 1:n, i in 1:n
            v = measurement_error[i, j]
            cov_mat[i, j] = v isa SymExpr ? v :
                            (v isa Symbol ? sym_ident(v) : sym_const(Float64(v)))
        end
    elseif measurement_error !== nothing
        throw(ArgumentError(
            "ObservationModel: measurement_error must be nothing, :auto, a Vector of SDs, or an n×n Matrix."))
    end

    eqs = Vector{ObsEquationIR}(undef, n)
    for (i, nm) in enumerate(observables)
        se = sym_var(nm, 0)
        if trends isa AbstractDict && haskey(trends, nm)
            tr = trends[nm]
            if hasproperty(tr, :constant) && tr.constant !== nothing
                c_se = tr.constant isa Symbol ? sym_ident(tr.constant) : sym_const(Float64(tr.constant))
                se = sym_call(:+, se, c_se)
            end
            if hasproperty(tr, :linear) && tr.linear !== nothing
                l_se = tr.linear isa Symbol ? sym_ident(tr.linear) : sym_const(Float64(tr.linear))
                se = sym_call(:+, se, sym_call(:*, l_se, sym_ident(:t)))
            end
            if hasproperty(tr, :quadratic) && tr.quadratic !== nothing
                q_se = tr.quadratic isa Symbol ? sym_ident(tr.quadratic) : sym_const(Float64(tr.quadratic))
                se = sym_call(:+, se, sym_call(:*, q_se, sym_call(:^, sym_ident(:t), sym_const(2.0))))
            end
        end
        eqs[i] = ObsEquationIR(nm, se, sd_exprs[i])
    end

    return ObservationModel{Float64}(name, eqs, copy(params), cov_mode, cov_mat,
                                     false, prefilter, Float64(hp_lambda))
end

function Base.show(io::IO, obs::ObservationModel{T}) where {T}
    print(io, "ObservationModel{$T}(:", obs.name,
          ", observables=[", join(string.(obs.obs_names), ", "), "]",
          ", cov=:", obs.cov_mode)
    if obs.prefilter !== :none
        print(io, ", prefilter=:", obs.prefilter)
    end
    if !isempty(obs.params)
        print(io, ", params=[", join(string.([p.name for p in obs.params]), ", "), "]")
    end
    print(io, ")")
end

# =============================================================================
# Hygienic @observe Macro
# =============================================================================

function _is_normal_noise_call(ex)
    return ex isa Expr && ex.head === :call && length(ex.args) == 3 &&
           (ex.args[1] === :Normal ||
            (ex.args[1] isa Expr && ex.args[1].head === :. &&
             ex.args[1].args[end] == QuoteNode(:Normal)))
end

function _peel_noise_term(ex)
    # Extracts `+ Normal(mu, sd)` or bare `Normal(mu, sd)` from a measurement RHS.
    # Returns `(det_expr, noise_sd_expr_or_nothing)`
    if _is_normal_noise_call(ex)
        mu_ex = ex.args[2]
        sd_ex = ex.args[3]
        return mu_ex, sd_ex
    end
    if ex isa Expr && ex.head === :call && ex.args[1] === :+
        det_args = Any[]
        noise_sd = nothing
        for a in ex.args[2:end]
            if _is_normal_noise_call(a)
                noise_sd === nothing || throw(SpecificationError(
                    "@observe: at most one `+ Normal(0, sd)` term per measurement equation.";
                    context="@observe"))
                mu_ex = a.args[2]
                if !(mu_ex isa Real && mu_ex == 0)
                    push!(det_args, mu_ex)
                end
                noise_sd = a.args[3]
            else
                push!(det_args, a)
            end
        end
        det_ex = isempty(det_args) ? 0.0 :
                 (length(det_args) == 1 ? det_args[1] : Expr(:call, :+, det_args...))
        return det_ex, noise_sd
    end
    return ex, nothing
end

function _parse_obs_lhs(lhs)
    if lhs isa Symbol
        return lhs
    elseif lhs isa Expr && lhs.head === :ref && length(lhs.args) == 2 &&
           lhs.args[1] isa Symbol && lhs.args[2] === :t
        return lhs.args[1]
    end
    throw(SpecificationError(
        "@observe: left-hand side must be `obs[t]` or `obs`, got `$lhs`.";
        context="@observe"))
end

function _parse_obs_parameters_block(arg)
    stmts = (arg isa Expr && arg.head === :block) ? arg.args : Any[arg]
    out = ParameterDecl[]
    for st in stmts
        st isa LineNumberNode && continue
        if _is_comma_param_assign(st)
            throw(SpecificationError(
                "@observe @parameters: comma-separated assignments like `a = 1.0, b = 2.0` are parsed by Julia as tuple assignment (`$st`). " *
                "Use space-separated `@parameters a = 1.0 b = 2.0` or a `@parameters begin ... end` block.";
                context="@observe"))
        end
        if st isa Expr && st.head === :(=) && length(st.args) == 2 && st.args[1] isa Symbol
            nm = st.args[1]::Symbol
            rhs = st.args[2]
            val = rhs isa Real ? Float64(rhs) :
                  (rhs isa Expr && rhs.head === :call && rhs.args[1] === :- && length(rhs.args) == 2 && rhs.args[2] isa Real ?
                   -Float64(rhs.args[2]) :
                   throw(SpecificationError("@observe @parameters: expected numeric default for :$nm, got `$rhs`."; context="@observe")))
            push!(out, ParameterDecl(nm, val; bounds=(-Inf, Inf)))
        elseif st isa Symbol
            push!(out, ParameterDecl(st, NaN; bounds=(-Inf, Inf)))
        else
            throw(SpecificationError("@observe @parameters: unsupported declaration `$st`."; context="@observe"))
        end
    end
    return out
end

function _parse_observe_body(name::Symbol, body::Expr)
    body.head === :block || throw(SpecificationError(
        "@observe: expected a `begin ... end` block."; context="@observe"))

    eqs = ObsEquationIR[]
    params = ParameterDecl[]
    cov_mode = :zero
    cov_exprs = Matrix{SymExpr}(undef, 0, 0)
    cov_is_chol = false
    prefilter = :none
    hp_lambda = 1600.0
    explicit_cov = false

    for ex in body.args
        ex isa LineNumberNode && continue
        if ex isa Expr && ex.head === :macrocall
            mname = ex.args[1]
            margs = [a for a in ex.args[2:end] if !(a isa LineNumberNode)]
            if mname === Symbol("@parameters")
                isempty(margs) && throw(SpecificationError(
                    "@observe @parameters: expected one or more declarations or a `begin ... end` block."; context="@observe"))
                for ma in margs
                    append!(params, _parse_obs_parameters_block(ma))
                end
            elseif mname === Symbol("@prefilter")
                isempty(margs) && throw(SpecificationError(
                    "@observe @prefilter: expected filter symbol (e.g. :demean, :hp).";
                    context="@observe"))
                pf = margs[1]
                prefilter = pf isa QuoteNode ? pf.value :
                            (pf isa Symbol ? pf : throw(SpecificationError(
                                "@observe @prefilter: expected Symbol, got `$pf`."; context="@observe")))
                for kv in margs[2:end]
                    if kv isa Expr && (kv.head === :(=) || kv.head === :kw) && kv.args[1] === :lambda
                        hp_lambda = Float64(kv.args[2])
                    end
                end
            elseif mname === Symbol("@covariance")
                isempty(margs) && throw(SpecificationError(
                    "@observe @covariance: expected :auto, :zero, or matrix literal."; context="@observe"))
                explicit_cov = true
                c_arg = margs[1]
                if c_arg === :cholesky && length(margs) == 2
                    cov_is_chol = true
                    c_arg = margs[2]
                elseif c_arg isa QuoteNode && c_arg.value === :cholesky && length(margs) == 2
                    cov_is_chol = true
                    c_arg = margs[2]
                end
                if c_arg isa QuoteNode && c_arg.value in (:auto, :zero, :diagonal)
                    cov_mode = c_arg.value
                elseif c_arg isa Expr && c_arg.head === :vcat
                    rows = Any[]
                    for r in c_arg.args
                        if r isa Expr && r.head === :row
                            push!(rows, r.args)
                        else
                            push!(rows, Any[r])
                        end
                    end
                    nr = length(rows)
                    nc = nr == 0 ? 0 : length(rows[1])
                    nr == nc && nr >= 1 || throw(SpecificationError(
                        "@observe @covariance: matrix must be square and non-empty.";
                        context="@observe"))
                    cov_exprs = Matrix{SymExpr}(undef, nr, nc)
                    for i in 1:nr, j in 1:nc
                        cov_exprs[i, j] = parse_symexpr(rows[i][j])
                    end
                    cov_mode = :matrix
                else
                    throw(SpecificationError(
                        "@observe @covariance: unsupported specification `$c_arg`.";
                        context="@observe"))
                end
            else
                throw(SpecificationError(
                    "@observe: unknown directive `$mname`. Supported: @parameters, @prefilter, @covariance.";
                    context="@observe"))
            end
        elseif ex isa Expr && ((ex.head === :call && length(ex.args) == 3 && ex.args[1] === :~) ||
                               (ex.head === :(=) && length(ex.args) == 2))
            lhs = ex.head === :(=) ? ex.args[1] : ex.args[2]
            rhs = ex.head === :(=) ? ex.args[2] : ex.args[3]
            oname = _parse_obs_lhs(lhs)
            det_ex, sd_ex = _peel_noise_term(rhs)
            det_se = parse_symexpr(det_ex)
            sd_se = sd_ex === nothing ? nothing : parse_symexpr(sd_ex)
            push!(eqs, ObsEquationIR(oname, det_se, sd_se))
        else
            throw(SpecificationError(
                "@observe: expected `obs[t] ~ rhs` or directive, got `$ex`.";
                context="@observe"))
        end
    end

    if !explicit_cov
        cov_mode = any(eq -> eq.noise_sd !== nothing, eqs) ? :diagonal : :zero
    end
    return ObservationModel{Float64}(name, eqs, params, cov_mode, cov_exprs,
                                     cov_is_chol, prefilter, hp_lambda)
end

"""
    @observe [Name] begin
        @parameters begin
            mu_y = 0.4
            sigma_me = 0.01
        end
        dy_obs[t] ~ 100 * (y[t] - y[t - 1]) + mu_y + Normal(0, sigma_me)
        pi_exp_obs[t] ~ 𝔼[pi[t + 1] | :firms] + Normal(0, 0.05)
    end -> ObservationModel{Float64}

Declare a first-class, pure-data [`ObservationModel`](@ref) separating
measurement equations, growth rates, deterministic trends, parameterized
measurement-error covariance `H(θ_obs)`, and survey expectations from the
structural [`Economy`](@ref).
"""
macro observe(args...)
    if length(args) == 1
        obs_model = _parse_observe_body(:obs, args[1])
        return QuoteNode(obs_model)
    elseif length(args) == 2 && args[1] isa Symbol
        obs_model = _parse_observe_body(args[1], args[2])
        return QuoteNode(obs_model)
    else
        throw(SpecificationError(
            "@observe: expected `@observe begin ... end` or `@observe Name begin ... end`.";
            context="@observe"))
    end
end

# =============================================================================
# Data Binding (TimeSeriesData Name Matching + Matrix Orientation + Prefilter)
# =============================================================================

"""
    bind_data(obs::ObservationModel, data; prefilter=obs.prefilter, hp_lambda=obs.hp_lambda)
        -> (data_mat::Matrix{Float64}, prefilter_spec, dates)

Bind observed data to `obs.obs_names`:
- For [`TimeSeriesData`](@ref): matches columns strictly by observable name
  (reordering automatically, throwing an `ArgumentError` if any declared
  observable is missing from `data.varnames`), preserving `NaN` missing entries
  and date stamps.
- For `AbstractMatrix`: validates and orients via `_orient_data` to `n_obs × T_obs`.
Applies `apply_prefilter` when `prefilter !== :none`.

# Keyword Arguments
- `prefilter::Symbol=obs.prefilter`: prefilter applied to the bound matrix (`:none`, `:demean`, `:first_diff`, `:hp`, `:hamilton`, or `:bk`).
- `hp_lambda::Real=obs.hp_lambda`: Hodrick-Prescott smoothing parameter used when `prefilter === :hp`.
"""
function bind_data(obs::ObservationModel, data::TimeSeriesData;
                   prefilter::Symbol=obs.prefilter,
                   hp_lambda::Real=obs.hp_lambda)
    n_obs = length(obs.obs_names)
    col_names = string.(data.varnames)
    col_idx = Vector{Int}(undef, n_obs)
    for (i, nm) in enumerate(obs.obs_names)
        s = string(nm)
        j = findfirst(==(s), col_names)
        j === nothing && throw(ArgumentError(
            "bind_data: observable :$nm not found in TimeSeriesData columns $(data.varnames)."))
        col_idx[i] = j
    end
    T_obs = size(data.data, 1)
    # n_obs × T_obs internal orientation
    mat = Matrix{Float64}(undef, n_obs, T_obs)
    @inbounds for t in 1:T_obs, i in 1:n_obs
        mat[i, t] = Float64(data.data[t, col_idx[i]])
    end
    pf_spec = nothing
    if prefilter !== :none
        mat, pf_spec = apply_prefilter(mat, prefilter;
                                       observables=obs.obs_names,
                                       lambda=hp_lambda)
    end
    n_drop = pf_spec === nothing ? 0 : pf_spec.n_dropped
    ts_dts = _ts_dates(data)
    bound_dts = ts_dts === nothing ? nothing : ts_dts[(n_drop + 1):end]
    return (data=mat, prefilter=pf_spec, dates=bound_dts)
end

function bind_data(obs::ObservationModel, data::AbstractMatrix;
                   prefilter::Symbol=obs.prefilter,
                   hp_lambda::Real=obs.hp_lambda)
    n_obs = length(obs.obs_names)
    mat = _orient_data(data, n_obs, Float64)
    pf_spec = nothing
    if prefilter !== :none
        mat, pf_spec = apply_prefilter(mat, prefilter;
                                       observables=obs.obs_names,
                                       lambda=hp_lambda)
    end
    return (data=mat, prefilter=pf_spec, dates=nothing)
end

# =============================================================================
# Dual-Safe Symbolic Affine Extraction for Measurement Equations
# =============================================================================

struct _ObsAffine{R<:Real}
    c0::R                                              # constant term
    t1::R                                              # linear trend coeff on t
    t2::R                                              # quadratic trend coeff on t^2
    vars::Dict{Tuple{Symbol,Int},R}                    # (var_name, lag_offset <= 0) => coeff
    exps::Vector{Tuple{ExpectationNode,Symbol,Int,R}}  # (enode, var_name, lead_offset, coeff)
end

function _obs_affine_zero(::Type{R}) where {R<:Real}
    return _ObsAffine{R}(zero(R), zero(R), zero(R),
                         Dict{Tuple{Symbol,Int},R}(),
                         Tuple{ExpectationNode,Symbol,Int,R}[])
end

function _obs_affine_const(val::R) where {R<:Real}
    return _ObsAffine{R}(val, zero(R), zero(R),
                         Dict{Tuple{Symbol,Int},R}(),
                         Tuple{ExpectationNode,Symbol,Int,R}[])
end

function _obs_is_pure_const(a::_ObsAffine)
    return iszero(a.t1) && iszero(a.t2) && isempty(a.vars) && isempty(a.exps)
end

function _obs_scale(a::_ObsAffine{R}, s::R) where {R<:Real}
    vs = Dict{Tuple{Symbol,Int},R}(k => v * s for (k, v) in a.vars)
    es = Tuple{ExpectationNode,Symbol,Int,R}[(e, vn, off, c * s) for (e, vn, off, c) in a.exps]
    return _ObsAffine{R}(a.c0 * s, a.t1 * s, a.t2 * s, vs, es)
end

function _obs_add(a::_ObsAffine{R}, b::_ObsAffine{R}, sgn::R=one(R)) where {R<:Real}
    vs = copy(a.vars)
    for (k, v) in b.vars
        vs[k] = get(vs, k, zero(R)) + sgn * v
    end
    es = copy(a.exps)
    for (e, vn, off, c) in b.exps
        push!(es, (e, vn, off, sgn * c))
    end
    return _ObsAffine{R}(a.c0 + sgn * b.c0, a.t1 + sgn * b.t1, a.t2 + sgn * b.t2, vs, es)
end

function _eval_obs_scalar(se::SymExpr, pvals::AbstractDict{Symbol,R}) where {R<:Real}
    if se.kind === :const
        return R(se.val)
    elseif se.kind === :ident || se.kind === :param
        nm = se.val::Symbol
        haskey(pvals, nm) || throw(SpecificationError(
            "ObservationModel: parameter :$nm has no value in θ_obs/model parameters.";
            context="compile_observation"))
        return pvals[nm]
    elseif se.kind === :call
        op = se.val::Symbol
        xs = R[_eval_obs_scalar(a, pvals) for a in se.args]
        if op === :+
            return length(xs) == 1 ? xs[1] : sum(xs)
        elseif op === :-
            return length(xs) == 1 ? -xs[1] : xs[1] - xs[2]
        elseif op === :*
            return prod(xs)
        elseif op === :/
            return xs[1] / xs[2]
        elseif op === :^
            return xs[1] ^ xs[2]
        elseif op === :exp
            return exp(xs[1])
        elseif op === :log
            return log(xs[1])
        elseif op === :sqrt
            return sqrt(xs[1])
        elseif op === :abs
            return abs(xs[1])
        end
    end
    throw(SpecificationError(
        "ObservationModel: cannot evaluate scalar noise/covariance expression $(se).";
        context="compile_observation"))
end

function _extract_obs_affine(se::SymExpr, pvals::AbstractDict{Symbol,R},
                             model_vars::Set{Symbol}) where {R<:Real}
    if se.kind === :const
        return _obs_affine_const(R(se.val))
    elseif se.kind === :ident || se.kind === :param
        nm = se.val::Symbol
        if nm === :t || nm === :trend
            return _ObsAffine{R}(zero(R), one(R), zero(R),
                                 Dict{Tuple{Symbol,Int},R}(),
                                 Tuple{ExpectationNode,Symbol,Int,R}[])
        elseif haskey(pvals, nm)
            return _obs_affine_const(pvals[nm])
        elseif nm in model_vars
            return _ObsAffine{R}(zero(R), zero(R), zero(R),
                                 Dict{Tuple{Symbol,Int},R}((nm, 0) => one(R)),
                                 Tuple{ExpectationNode,Symbol,Int,R}[])
        else
            throw(SpecificationError(
                "ObservationModel: unknown symbol :$nm (not in model variables or observation/model parameters).";
                context="compile_observation"))
        end
    elseif se.kind === :var || se.kind === :ref
        nm, off = se.val::Tuple{Symbol,Int}
        nm in model_vars || throw(SpecificationError(
            "ObservationModel: variable :$nm not found in model variables $(sort(collect(model_vars))).";
            context="compile_observation"))
        if off > 0
            # Bare lead inside @observe treated as full-information expectation 𝔼[nm[t+off]]
            en = ExpectationNode(:full, 0, :default)
            return _ObsAffine{R}(zero(R), zero(R), zero(R),
                                 Dict{Tuple{Symbol,Int},R}(),
                                 Tuple{ExpectationNode,Symbol,Int,R}[(en, nm, off, one(R))])
        end
        return _ObsAffine{R}(zero(R), zero(R), zero(R),
                             Dict{Tuple{Symbol,Int},R}((nm, off) => one(R)),
                             Tuple{ExpectationNode,Symbol,Int,R}[])
    elseif se.kind === :expect
        en = se.val::ExpectationNode
        inner = se.args[1]
        # Decompose inner linear combination of variables/constants
        a_in = _extract_obs_affine_inner(inner, pvals, model_vars)
        es = Tuple{ExpectationNode,Symbol,Int,R}[]
        for ((vn, off), coeff) in a_in.vars
            push!(es, (en, vn, off, coeff))
        end
        return _ObsAffine{R}(a_in.c0, zero(R), zero(R),
                             Dict{Tuple{Symbol,Int},R}(), es)
    elseif se.kind === :call
        op = se.val::Symbol
        if op === :+
            acc = _obs_affine_zero(R)
            for a in se.args
                acc = _obs_add(acc, _extract_obs_affine(a, pvals, model_vars), one(R))
            end
            return acc
        elseif op === :-
            if length(se.args) == 1
                return _obs_scale(_extract_obs_affine(se.args[1], pvals, model_vars), -one(R))
            else
                a1 = _extract_obs_affine(se.args[1], pvals, model_vars)
                a2 = _extract_obs_affine(se.args[2], pvals, model_vars)
                return _obs_add(a1, a2, -one(R))
            end
        elseif op === :*
            parts = [_extract_obs_affine(a, pvals, model_vars) for a in se.args]
            nonconst_idx = findall(p -> !_obs_is_pure_const(p), parts)
            if isempty(nonconst_idx)
                return _obs_affine_const(prod(p.c0 for p in parts))
            elseif length(nonconst_idx) == 1
                idx = nonconst_idx[1]
                sc = one(R)
                for (k, p) in enumerate(parts)
                    k != idx && (sc *= p.c0)
                end
                return _obs_scale(parts[idx], sc)
            else
                # Allow t * t -> t^2
                if length(nonconst_idx) == 2 &&
                   all(k -> iszero(parts[k].c0) && iszero(parts[k].t2) &&
                            isempty(parts[k].vars) && isempty(parts[k].exps), nonconst_idx)
                    sc = one(R)
                    for (k, p) in enumerate(parts)
                        sc *= (k in nonconst_idx ? p.t1 : p.c0)
                    end
                    return _ObsAffine{R}(zero(R), zero(R), sc,
                                         Dict{Tuple{Symbol,Int},R}(),
                                         Tuple{ExpectationNode,Symbol,Int,R}[])
                end
                throw(SpecificationError(
                    "ObservationModel: nonlinear product of model variables in measurement equation $(se).";
                    context="compile_observation"))
            end
        elseif op === :/
            a1 = _extract_obs_affine(se.args[1], pvals, model_vars)
            a2 = _extract_obs_affine(se.args[2], pvals, model_vars)
            _obs_is_pure_const(a2) || throw(SpecificationError(
                "ObservationModel: denominator in measurement equation must be a parameter/constant.";
                context="compile_observation"))
            return _obs_scale(a1, inv(a2.c0))
        elseif op === :^
            a1 = _extract_obs_affine(se.args[1], pvals, model_vars)
            a2 = _extract_obs_affine(se.args[2], pvals, model_vars)
            if _obs_is_pure_const(a1) && _obs_is_pure_const(a2)
                return _obs_affine_const(a1.c0 ^ a2.c0)
            elseif _obs_is_pure_const(a2) && a2.c0 == 2 &&
                   iszero(a1.c0) && iszero(a1.t2) && isempty(a1.vars) && isempty(a1.exps)
                return _ObsAffine{R}(zero(R), zero(R), a1.t1 * a1.t1,
                                     Dict{Tuple{Symbol,Int},R}(),
                                     Tuple{ExpectationNode,Symbol,Int,R}[])
            end
            throw(SpecificationError(
                "ObservationModel: unsupported power in measurement equation $(se).";
                context="compile_observation"))
        elseif op in (:log, :exp, :sqrt)
            # Constant function of parameters
            a1 = _extract_obs_affine(se.args[1], pvals, model_vars)
            _obs_is_pure_const(a1) || throw(SpecificationError(
                "ObservationModel: `$op(...)` on model variable requires linear/log-linearized model variable (use `scale=:log` in `@model`).";
                context="compile_observation"))
            v = op === :log ? log(a1.c0) : (op === :exp ? exp(a1.c0) : sqrt(a1.c0))
            return _obs_affine_const(v)
        end
    end
    throw(SpecificationError(
        "ObservationModel: unsupported expression $(se) in measurement equation.";
        context="compile_observation"))
end

function _extract_obs_affine_inner(se::SymExpr, pvals::AbstractDict{Symbol,R},
                                   model_vars::Set{Symbol}) where {R<:Real}
    if se.kind === :const
        return _obs_affine_const(R(se.val))
    elseif se.kind === :ident || se.kind === :param
        nm = se.val::Symbol
        if haskey(pvals, nm)
            return _obs_affine_const(pvals[nm])
        elseif nm in model_vars
            return _ObsAffine{R}(zero(R), zero(R), zero(R),
                                 Dict{Tuple{Symbol,Int},R}((nm, 0) => one(R)),
                                 Tuple{ExpectationNode,Symbol,Int,R}[])
        end
    elseif se.kind === :var || se.kind === :ref
        nm, off = se.val::Tuple{Symbol,Int}
        nm in model_vars || throw(SpecificationError(
            "ObservationModel: variable :$nm inside 𝔼[...] not found in model variables.";
            context="compile_observation"))
        return _ObsAffine{R}(zero(R), zero(R), zero(R),
                             Dict{Tuple{Symbol,Int},R}((nm, off) => one(R)),
                             Tuple{ExpectationNode,Symbol,Int,R}[])
    elseif se.kind === :call
        op = se.val::Symbol
        if op === :+
            acc = _obs_affine_zero(R)
            for a in se.args
                acc = _obs_add(acc, _extract_obs_affine_inner(a, pvals, model_vars), one(R))
            end
            return acc
        elseif op === :-
            if length(se.args) == 1
                return _obs_scale(_extract_obs_affine_inner(se.args[1], pvals, model_vars), -one(R))
            end
            return _obs_add(_extract_obs_affine_inner(se.args[1], pvals, model_vars),
                            _extract_obs_affine_inner(se.args[2], pvals, model_vars), -one(R))
        elseif op === :*
            parts = [_extract_obs_affine_inner(a, pvals, model_vars) for a in se.args]
            nonconst = findall(p -> !_obs_is_pure_const(p), parts)
            if isempty(nonconst)
                return _obs_affine_const(prod(p.c0 for p in parts))
            elseif length(nonconst) == 1
                idx = nonconst[1]
                sc = one(R)
                for (k, p) in enumerate(parts)
                    k != idx && (sc *= p.c0)
                end
                return _obs_scale(parts[idx], sc)
            end
        end
    end
    throw(SpecificationError(
        "ObservationModel: expected affine expression inside 𝔼[...], got $(se).";
        context="compile_observation"))
end

# =============================================================================
# Solution Extraction & Zero-Recompilation State-Space Compilation
# =============================================================================

function _resolve_channel_info(econ, channel::Symbol, pvals::AbstractDict{Symbol,R}) where {R<:Real}
    channel === :full && return FullInformation()
    econ === nothing && return FullInformation()
    if econ isa Economy
        for decl in econ.ir.information
            if decl.name === channel || decl.name === :default
                return _instantiate_info_decl(decl, pvals)
            end
        end
        for blk in econ.blocks
            b_info = block_information(blk, pvals)
            if !(b_info isa FullInformation)
                return b_info
            end
        end
    end
    return FullInformation()
end

function _instantiate_info_decl(decl::InformationDecl, pvals::AbstractDict{Symbol,R}) where {R<:Real}
    if decl.structure isa AbstractInformationStructure && isempty(decl.param_bindings)
        return decl.structure
    end
    k = decl.kind
    _getp(sym, def) = begin
        for (bk, se) in decl.param_bindings
            if bk === sym
                return Float64(ForwardDiff.value(_eval_obs_scalar(se, pvals)))
            end
        end
        return Float64(def)
    end
    if k === :cognitive_discounting
        def_m = decl.structure isa CognitiveDiscounting ? decl.structure.m : 0.85
        return CognitiveDiscounting(_getp(:m, def_m))
    elseif k === :sticky_information
        def_l = decl.structure isa StickyInformation ? decl.structure.lambda : 0.25
        return StickyInformation(_getp(:lambda, def_l))
    elseif k === :shannon
        has_cap = any(p -> p.first === :capacity, decl.param_bindings) ||
                  (decl.structure isa Shannon && decl.structure.capacity !== nothing)
        if has_cap
            def_c = decl.structure isa Shannon && decl.structure.capacity !== nothing ? decl.structure.capacity : 1.0
            return Shannon(; capacity=_getp(:capacity, def_c))
        else
            def_w = decl.structure isa Shannon && decl.structure.cost !== nothing ? decl.structure.cost : 1.0
            return Shannon(; cost=_getp(:cost, def_w))
        end
    elseif k === :noisy || k === :noisy_channel
        noise_sym = decl.structure isa NoisyChannel ? decl.structure.noise : decl.noise
        has_prec = any(p -> p.first === :precision, decl.param_bindings)
        has_sv = any(p -> p.first === :sigma_v, decl.param_bindings)
        has_ns = any(p -> p.first === :noise_std, decl.param_bindings)
        if has_prec
            def_p = (decl.structure isa NoisyChannel && size(decl.structure.H) == (1, 1) &&
                     decl.structure.Sigma_v[1, 1] > 0) ?
                    Float64(decl.structure.H[1, 1]^2 / decl.structure.Sigma_v[1, 1]) : 1.0
            return NoisyChannel(; precision=_getp(:precision, def_p), noise=noise_sym)
        elseif has_sv || has_ns
            sig_v = _getp(has_sv ? :sigma_v : :noise_std, 1.0)
            (isfinite(sig_v) && sig_v >= 0.0) || throw(ArgumentError(
                "NoisyChannel: `sigma_v` must be finite and non-negative, got $sig_v."))
            H_mat = decl.structure isa NoisyChannel ? Matrix{Float64}(decl.structure.H) : ones(Float64, 1, 1)
            k_s = size(H_mat, 1)
            Sv_mat = Matrix{Float64}((sig_v^2) * I, k_s, k_s)
            return NoisyChannel(H_mat, Sv_mat; noise=noise_sym)
        elseif decl.structure isa NoisyChannel
            return decl.structure
        end
        return NoisyChannel(; precision=1.0, noise=noise_sym)
    end
    return decl.structure isa AbstractInformationStructure ? decl.structure : FullInformation()
end

function _extract_base_ss_info(sol::DSGESolution{T}, econ) where {T<:AbstractFloat}
    n = size(sol.G1, 1)
    n_shk = size(sol.impact, 2)
    var_syms = Symbol[sol.spec.endog...]
    C_map = Matrix{T}(I, n, n)
    D_map = zeros(T, n, n_shk)
    ss_vec = isempty(sol.spec.steady_state) ? zeros(T, n) : copy(sol.spec.steady_state)
    if sol.spec.linear && !all(iszero, sol.C_sol)
        ss_vec = (I - sol.G1) \ sol.C_sol
    end
    Q = Matrix{T}(I, n_shk, n_shk)
    return (G1=sol.G1, impact=sol.impact, C_map=C_map, D_map=D_map,
            Q=Q, var_syms=var_syms, ss_vec=ss_vec, is_ri=false, ri_nx=0, ri_A=nothing)
end

function _extract_base_ss_info(sol::PerturbationSolution{T}, econ) where {T<:AbstractFloat}
    n_s = length(sol.state_indices)
    n_c = length(sol.control_indices)
    n = n_s + n_c
    n_shk = size(sol.eta, 2)
    # PerturbationSolution stores v_t = [x_{t-1}; ε_t] so hx is n_s × (n_s + n_shk)
    # and gx is n_c × (n_s + n_shk), with [1:n_s] = state loadings and [(n_s+1):end]
    # = shock impact loadings (matching DSGESolution.impact directly; #1130).
    hx_s = n_s > 0 ? (@view sol.hx[:, 1:n_s]) : zeros(T, 0, 0)
    eta_x = n_s > 0 ? (@view sol.hx[:, (n_s + 1):(n_s + n_shk)]) : zeros(T, 0, n_shk)
    gx_s = n_c > 0 ? (@view sol.gx[:, 1:n_s]) : zeros(T, 0, n_s)
    eta_y = n_c > 0 ? (@view sol.gx[:, (n_s + 1):(n_s + n_shk)]) : zeros(T, 0, n_shk)
    G1 = zeros(T, n, n)
    if n_s > 0
        G1[sol.state_indices, sol.state_indices] .= hx_s
        n_c > 0 && (G1[sol.control_indices, sol.state_indices] .= gx_s)
    end
    impact = zeros(T, n, n_shk)
    n_s > 0 && (impact[sol.state_indices, :] .= eta_x)
    n_c > 0 && (impact[sol.control_indices, :] .= eta_y)
    var_syms = Symbol[sol.spec.endog...]
    return (G1=G1, impact=impact, C_map=Matrix{T}(I, n, n), D_map=zeros(T, n, n_shk),
            Q=Matrix{T}(I, n_shk, n_shk), var_syms=var_syms,
            ss_vec=copy(sol.steady_state), is_ri=false, ri_nx=0, ri_A=nothing)
end

function _extract_base_ss_info(sol::ProjectionSolution{T}, econ) where {T<:AbstractFloat}
    n = length(sol.steady_state)
    n_shk = size(sol.impact, 2)
    qz = _gensys_qz(sol.spec, sol.linear; warn_cluster=false)
    G1 = size(qz.G) == (n, n) && all(isfinite, qz.G) ? Matrix{T}(qz.G) : zeros(T, n, n)
    var_syms = Symbol[sol.spec.endog...]
    return (G1=G1, impact=Matrix{T}(sol.impact), C_map=Matrix{T}(I, n, n),
            D_map=zeros(T, n, n_shk), Q=Matrix{T}(I, n_shk, n_shk), var_syms=var_syms,
            ss_vec=copy(sol.steady_state), is_ri=false, ri_nx=0, ri_A=nothing)
end

function _extract_base_ss_info(sol::HADSGESolution{T}, econ) where {T<:AbstractFloat}
    lin = sol.linear_solution
    agg_names = Symbol.(_ha_obs_names(sol))
    n_v = length(agg_names)
    ss_vec = T[get(sol.steady_state.aggregates, nm, get(sol.steady_state.prices, nm, zero(T)))
               for nm in agg_names]
    n_shk = size(lin.impact, 2)
    D_map = size(sol.D_obs) == (n_v, n_shk) ? sol.D_obs : zeros(T, n_v, n_shk)
    return (G1=lin.G1, impact=lin.impact, C_map=sol.C_obs, D_map=D_map,
            Q=Matrix{T}(I, n_shk, n_shk), var_syms=agg_names,
            ss_vec=ss_vec, is_ri=false, ri_nx=0, ri_A=nothing)
end

function _extract_base_ss_info(sol::SSJEconomySolution{T}, econ) where {T<:AbstractFloat}
    var_syms = Symbol.(sol.variables)
    ss_vec = T[get(sol.steady_state.aggregates, nm, get(sol.steady_state.prices, nm, zero(T)))
               for nm in var_syms]
    n_shk = size(sol.impact, 2)
    return (G1=sol.G1, impact=sol.impact, C_map=sol.C_obs, D_map=sol.D_obs,
            Q=Matrix{T}(I, n_shk, n_shk), var_syms=var_syms,
            ss_vec=ss_vec, is_ri=false, ri_nx=0, ri_A=nothing)
end

function _extract_base_ss_info(sol::SimsKalmanSolution{T}, econ) where {T<:AbstractFloat}
    jm = _riss_joint_matrices(sol)
    n_x = jm.n
    n_aug = size(jm.T_joint, 1) # 2 * n_x: [x_t; xhat_t]
    n_shk = size(jm.R_joint, 2)
    # Build canonical variable names for x_1..x_nx (or Economy endogenous names if provided)
    var_syms = if econ isa Economy && length(econ.ir.variables) >= n_x
        Symbol[v.name for v in econ.ir.variables[1:n_x]]
    elseif !isempty(sol.problem.state_names)
        Symbol.(sol.problem.state_names)
    elseif n_x == 1
        Symbol[:x]
    else
        Symbol[Symbol("x_", i) for i in 1:n_x]
    end
    C_map = zeros(T, n_x, n_aug)
    for i in 1:n_x
        C_map[i, i] = one(T)
    end
    D_map = zeros(T, n_x, n_shk)
    return (G1=Matrix{T}(jm.T_joint), impact=Matrix{T}(jm.R_joint), C_map=C_map, D_map=D_map,
            Q=Matrix{T}(I, n_shk, n_shk), var_syms=var_syms,
            ss_vec=zeros(T, n_x), is_ri=true, ri_nx=n_x, ri_A=Matrix{T}(sol.problem.A))
end

# Generic NamedTuple base (used by exact AD Dual solution path!)
function _extract_base_ss_info(sol::NamedTuple, econ)
    return sol
end

function _economy_shock_cov(econ::Economy, pvals::AbstractDict{Symbol,R}) where {R<:Real}
    ce = _ensure_compiled(econ)
    shocks = ce.lowered_ir.blocks[1].shocks
    n_shk = length(shocks)
    Q = Matrix{R}(I, n_shk, n_shk)
    for (j, sd) in enumerate(shocks)
        if sd.std_param !== nothing && haskey(pvals, sd.std_param)
            s = pvals[sd.std_param]
            Q[j, j] = s * s
        elseif isfinite(sd.std) && sd.std != 1.0
            s = R(sd.std)
            Q[j, j] = s * s
        end
    end
    shk_idx = Dict{Symbol,Int}(sd.name => j for (j, sd) in enumerate(shocks))
    for (s1, s2, corr_v) in ce.lowered_ir.shock_correlations
        i1 = get(shk_idx, s1, 0)
        i2 = get(shk_idx, s2, 0)
        if i1 > 0 && i2 > 0 && i1 != i2
            rho = corr_v isa Symbol && haskey(pvals, corr_v) ? pvals[corr_v] :
                  (corr_v isa SymExpr ? _eval_obs_scalar(corr_v, pvals) : R(corr_v))
            cov12 = rho * sqrt(Q[i1, i1] * Q[i2, i2])
            Q[i1, i2] = cov12
            Q[i2, i1] = cov12
        end
    end
    return Q
end

"""
    compile_observation(obs::ObservationModel, sol, θ_obs=Dict{Symbol,Float64}();
                        T_obs=0, econ=nothing, data=nothing) -> NamedTuple

Compile `obs` against a solved structural model `sol` into linear Gaussian
state-space matrices `(G1, impact, Z, d, H, Q, trend_mat, obs_names, state_space)`
with **zero mutation or recompilation** of `econ`:
- Evaluates observation-only parameters `θ_obs` (Dual-safe for `ForwardDiff`).
- Augments ONLY the observation-side state space when equations reference lags
  `y[t - k]`, contemporaneous feed-through `D_map`, or sticky-information
  consensus expectations `𝔼[x[t + h] | :sticky]`.
- Resolves survey expectations `𝔼[x[t + h] | :channel]` and lagged revisions
  `𝔼[x[t + h] | :channel, t - k]` across `FullInformation`,
  `CognitiveDiscounting`, `StickyInformation`, and `Shannon` RI.

# Keyword Arguments
- `T_obs::Int=0`: number of observed time periods used when evaluating deterministic trend matrices (`0` infers from `data` or skips trend materialization).
- `econ=nothing`: optional [`Economy`](@ref) providing baseline parameter values and information-structure definitions.
- `data=nothing`: optional observation matrix (`n_obs × T_obs`) used to infer `T_obs` or `:auto` measurement-error scaling.
"""
function compile_observation(obs::ObservationModel, sol,
                             theta_obs::AbstractDict=Dict{Symbol,Float64}();
                             T_obs::Int=0,
                             econ=nothing,
                             data=nothing)
    base = _extract_base_ss_info(sol, econ)
    R = promote_type(eltype(base.G1), eltype(base.impact), eltype(base.C_map),
                     isempty(theta_obs) ? Float64 : promote_type(typeof.(values(theta_obs))...))

    # Build merged parameter dictionary (model params + obs defaults + theta_obs overrides)
    pvals = Dict{Symbol,R}()
    if econ isa Economy
        for p in econ.ir.parameters
            if p.derived_expr === nothing && !isnan(p.value)
                pvals[p.name] = R(p.value)
            end
        end
        for b in econ.blocks
            for (k, v) in block_parameters(b)
                pvals[Symbol(k)] = R(v)
            end
        end
    elseif sol isa DSGESolution || sol isa PerturbationSolution || sol isa ProjectionSolution
        for (k, v) in sol.spec.param_values
            pvals[k] = R(v)
        end
    end
    for p in obs.params
        if !isnan(p.value)
            pvals[p.name] = R(p.value)
        end
    end
    for (k, v) in theta_obs
        pvals[Symbol(k)] = R(v)
    end

    var_syms = base.var_syms::Vector{Symbol}
    var_set = Set{Symbol}(var_syms)
    var_idx = Dict{Symbol,Int}(v => i for (i, v) in enumerate(var_syms))
    ss_vec = R.(base.ss_vec)

    n_obs = length(obs.equations)
    affines = Vector{_ObsAffine{R}}(undef, n_obs)
    max_lag = 0
    sticky_terms = Tuple{Int,Int,Symbol,Int,R,R}[] # (obs_row, var_i, channel, h, lambda, coeff)

    for (i, eq) in enumerate(obs.equations)
        aff = _extract_obs_affine(eq.expr, pvals, var_set)
        affines[i] = aff
        for ((_, off), _) in aff.vars
            off < 0 && (max_lag = max(max_lag, -off))
        end
        for (en, vn, off, coeff) in aff.exps
            en.vintage < 0 && (max_lag = max(max_lag, -en.vintage))
            info = _resolve_channel_info(econ, en.info, pvals)
            if info isa StickyInformation && en.vintage == 0
                push!(sticky_terms, (i, var_idx[vn], en.info, max(off, 0), R(info.lambda), coeff))
            elseif info isa StickyInformation && en.vintage < 0
                # Need consensus state plus lag of consensus state; track via sticky augmentation
                push!(sticky_terms, (i, var_idx[vn], en.info, max(off, 0), R(info.lambda), coeff))
            end
        end
    end

    G1_0 = Matrix{R}(base.G1)
    B_0 = Matrix{R}(base.impact)
    C_0 = Matrix{R}(base.C_map)
    D_0 = Matrix{R}(base.D_map)
    Q_0 = Matrix{R}(base.Q)

    n_x = size(G1_0, 1)
    n_shk = size(B_0, 2)
    need_feedthrough = !all(iszero, D_0)

    # Core step-0 state dimension (with optional feedthrough shock state)
    n_core = need_feedthrough ? (n_x + n_shk) : n_x
    G1_core = zeros(R, n_core, n_core)
    B_core = zeros(R, n_core, n_shk)
    C_core = zeros(R, length(var_syms), n_core)
    if need_feedthrough
        G1_core[1:n_x, 1:n_x] .= G1_0
        G1_core[1:n_x, (n_x + 1):n_core] .= B_0
        for j in 1:n_shk
            B_core[n_x + j, j] = one(R)
        end
        C_core[:, 1:n_x] .= C_0
        C_core[:, (n_x + 1):n_core] .= D_0
    else
        G1_core .= G1_0
        B_core .= B_0
        C_core .= C_0
    end

    # Augment with observation-only lags (1..max_lag) AND sticky-info consensus states
    # State vector layout: [s_t; s_{t-1}; ...; s_{t-max_lag}; f_1..f_k; f_lags...]
    n_lag_blocks = max_lag + 1
    n_base_aug = n_core * n_lag_blocks

    # Unique sticky consensus forecasts (var_i, channel, h, lambda)
    sticky_keys = Tuple{Int,Symbol,Int,R}[]
    sticky_key_idx = Dict{Tuple{Int,Symbol,Int},Int}()
    for (_, vi, ch, h, lam, _) in sticky_terms
        k = (vi, ch, h)
        if !haskey(sticky_key_idx, k)
            push!(sticky_keys, (vi, ch, h, lam))
            sticky_key_idx[k] = length(sticky_keys)
        end
    end
    n_sticky = length(sticky_keys)
    # Also keep 1..max_lag lags of sticky consensus states if any lagged sticky revision exists
    sticky_max_lag = 0
    for aff in affines
        for (en, _, _, _) in aff.exps
            if en.vintage < 0 && _resolve_channel_info(econ, en.info, pvals) isa StickyInformation
                sticky_max_lag = max(sticky_max_lag, -en.vintage)
            end
        end
    end
    n_sticky_total = n_sticky * (sticky_max_lag + 1)
    n_total = n_base_aug + n_sticky_total

    G1_aug = zeros(R, n_total, n_total)
    B_aug = zeros(R, n_total, n_shk)

    # Top block: core state evolution
    G1_aug[1:n_core, 1:n_core] .= G1_core
    B_aug[1:n_core, :] .= B_core
    # Lag shift blocks: s_{t-k} = s_{t-(k-1)}
    for k in 1:max_lag
        r_sl = (k * n_core + 1):((k + 1) * n_core)
        c_sl = ((k - 1) * n_core + 1):(k * n_core)
        for j in 1:n_core
            G1_aug[r_sl[j], c_sl[j]] = one(R)
        end
    end

    # Sticky consensus blocks: f_t = (1 - λ) f_{t-1} + λ * (C_core[vi, :] * G1_core^h) * s_t
    # Since s_t = G1_core * s_{t-1} + B_core * ε_t:
    # f_t = (1 - λ) f_{t-1} + λ * w' * G1_core * s_{t-1} + λ * w' * B_core * ε_t
    for (sk, (vi, _, h, lam)) in enumerate(sticky_keys)
        row_f = n_base_aug + sk
        Gh = h == 0 ? Matrix{R}(I, n_core, n_core) : G1_core ^ h
        w_row = vec(C_core[vi:vi, :] * Gh)
        G1_aug[row_f, row_f] = one(R) - lam
        G1_aug[row_f, 1:n_core] .= lam .* (G1_core' * w_row)
        B_aug[row_f, :] .= lam .* (B_core' * w_row)
    end
    for k in 1:sticky_max_lag
        for sk in 1:n_sticky
            r_idx = n_base_aug + k * n_sticky + sk
            c_idx = n_base_aug + (k - 1) * n_sticky + sk
            G1_aug[r_idx, c_idx] = one(R)
        end
    end

    # Assemble Z, d, and deterministic trend_mat
    Z = zeros(R, n_obs, n_total)
    d = zeros(R, n_obs)
    has_trend = false
    for aff in affines
        if !iszero(aff.t1) || !iszero(aff.t2)
            has_trend = true
            break
        end
    end
    trend_mat = (has_trend && T_obs > 0) ? zeros(R, n_obs, T_obs) : nothing

    for (i, aff) in enumerate(affines)
        d_i = aff.c0
        # Contemporaneous & lagged model variables
        for ((vn, off), coeff) in aff.vars
            vi = var_idx[vn]
            d_i += coeff * ss_vec[vi]
            lag_k = -off # >= 0
            c_sl = (lag_k * n_core + 1):((lag_k + 1) * n_core)
            Z[i, c_sl] .+= coeff .* vec(@view C_core[vi, :])
        end
        # Survey expectations & lagged revisions
        for (en, vn, off, coeff) in aff.exps
            vi = var_idx[vn]
            d_i += coeff * ss_vec[vi]
            info = _resolve_channel_info(econ, en.info, pvals)
            lag_k = -en.vintage # >= 0
            h_eff = max(off + lag_k, 0) # forecast horizon from information vintage t - lag_k

            if info isa StickyInformation
                sk = sticky_key_idx[(vi, en.info, max(off, 0))]
                col_f = n_base_aug + lag_k * n_sticky + sk
                Z[i, col_f] += coeff
            elseif base.is_ri && (info isa Shannon || en.info !== :full)
                # RI state vector is [x_t (1:ri_nx); xhat_t (ri_nx+1:2*ri_nx)]
                # 𝔼[x_{t+off} | t - lag_k, RI] = A^(off + lag_k) * xhat_{t - lag_k}
                ri_nx = base.ri_nx::Int
                ri_A = Matrix{R}(base.ri_A)
                Ah = h_eff == 0 ? Matrix{R}(I, ri_nx, ri_nx) : ri_A ^ h_eff
                c_sl = (lag_k * n_core + ri_nx + 1):(lag_k * n_core + 2 * ri_nx)
                Z[i, c_sl] .+= coeff .* vec(@view Ah[vi, :])
            elseif info isa CognitiveDiscounting
                m = R(info.m)
                Gh = h_eff == 0 ? Matrix{R}(I, n_core, n_core) : (m .* G1_core) ^ h_eff
                w_row = vec(C_core[vi:vi, :] * Gh)
                c_sl = (lag_k * n_core + 1):((lag_k + 1) * n_core)
                Z[i, c_sl] .+= coeff .* w_row
            else
                # FullInformation (or default FIRE): 𝔼_{t - lag_k}[x_{t + off}] = C * G1^(off + lag_k) * s_{t - lag_k}
                Gh = h_eff == 0 ? Matrix{R}(I, n_core, n_core) : G1_core ^ h_eff
                w_row = vec(C_core[vi:vi, :] * Gh)
                c_sl = (lag_k * n_core + 1):((lag_k + 1) * n_core)
                Z[i, c_sl] .+= coeff .* w_row
            end
        end
        d[i] = d_i
        if trend_mat !== nothing
            for t in 1:T_obs
                tt = R(t)
                trend_mat[i, t] = aff.t1 * tt + aff.t2 * tt * tt
            end
        end
    end

    # Assemble measurement-error covariance H(θ_obs)
    H = zeros(R, n_obs, n_obs)
    if obs.cov_mode === :diagonal
        for (i, eq) in enumerate(obs.equations)
            if eq.noise_sd !== nothing
                sd = _eval_obs_scalar(eq.noise_sd, pvals)
                H[i, i] = sd * sd
            end
        end
    elseif obs.cov_mode === :auto
        if data !== nothing
            for i in 1:n_obs
                vals = filter(isfinite, Float64.(vec(@view data[i, :])))
                s_i = length(vals) >= 2 ? 0.1 * std(vals) : 0.01
                s_i = max(s_i, 1e-4)
                H[i, i] = R(s_i * s_i)
            end
        else
            for i in 1:n_obs
                H[i, i] = R(1e-4)
            end
        end
    elseif obs.cov_mode === :matrix
        M = Matrix{R}(undef, n_obs, n_obs)
        for j in 1:n_obs, i in 1:n_obs
            M[i, j] = _eval_obs_scalar(obs.cov_exprs[i, j], pvals)
        end
        if obs.cov_is_cholesky
            L = LowerTriangular(M)
            H .= Matrix{R}(L * L')
        else
            H .= (M + M') / 2
            if R <: AbstractFloat
                ev_min = minimum(eigvals(Symmetric(Matrix{Float64}(H))))
                ev_min >= -1e-10 || throw(ArgumentError(
                    "ObservationModel: parameterized covariance H(θ_obs) is not positive semidefinite (min eig = $ev_min)."))
            end
        end
    end

    ss_obj = R <: AbstractFloat ?
        DSGEStateSpace{R}(G1_aug, B_aug, Z, d, H, Q_0) : nothing

    return (G1=G1_aug, impact=B_aug, Z=Z, d=d, H=H, Q=Q_0,
            trend_mat=trend_mat, obs_names=obs.obs_names, state_space=ss_obj)
end
