# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Internal compiled solver specification (`_CompiledSpec{T,A}`) backing the
representative-agent and heterogeneous-agent structural solvers.

All public models are constructed via the v2.0 `@model` / `@agent` / `Economy`
/ `Presets` DSL and lowered onto pure-data [`EconomyIR`](@ref) + zero-`eval`
[`TapeKernel`](@ref). `_CompiledSpec` carries the flat arrays expected by the
perturbation, projection, perfect-foresight, OccBin, and estimation kernels
alongside the originating pure-data `EconomyIR` so JLD2 v2 reload and `_respec`
reconstruct executable kernels exclusively through `TapeKernel` with zero
`Core.eval` and zero `Base.invokelatest`.
"""

# =============================================================================
# Empty agent collection — RA / residual-only models
# =============================================================================

const _NoAgents = NamedTuple{(), Tuple{}}

# =============================================================================
# Internal named equations & timing metadata
# =============================================================================

struct _TimingInfo
    max_lag::Int
    max_lead::Int
    has_lead::Bool
end

_TimingInfo() = _TimingInfo(0, 0, false)

struct _NamedEquation
    name::Symbol
    defines::Union{Nothing,Symbol}
    expr::Any
    residual::Function
    timing::_TimingInfo
    regimes::Dict{Symbol,_NamedEquation}
end

function _NamedEquation(name::Symbol, defines::Union{Nothing,Symbol}, expr,
                        residual::Function;
                        timing::_TimingInfo=_TimingInfo(),
                        regimes::Dict{Symbol,_NamedEquation}=Dict{Symbol,_NamedEquation}())
    _NamedEquation(name, defines, expr, residual, timing, regimes)
end

# =============================================================================
# _CompiledSpec — internal solver-backend view of an Economy
# =============================================================================

struct _CompiledSpec{T<:AbstractFloat, A<:NamedTuple}
    endog::Vector{Symbol}
    exog::Vector{Symbol}
    params::Vector{Symbol}
    param_values::Dict{Symbol,T}
    n_endog::Int
    n_exog::Int
    n_params::Int
    equations::Vector{_NamedEquation}
    n_expect::Int
    forward_indices::Vector{Int}
    original_endog::Vector{Symbol}
    original_equations::Vector{_NamedEquation}
    n_original_endog::Int
    n_original_eq::Int
    augmented::Bool
    max_lag::Int
    max_lead::Int
    linear::Bool
    ss_fn::Union{Nothing,Function}
    steady_state::Vector{T}
    varnames::Vector{String}
    bellman_utility::Any
    bellman_beta::Any
    bellman_consumption::Union{Nothing,Symbol}
    bellman_controls::Vector{Symbol}
    agents::A
    ir::Union{Nothing,EconomyIR}
    shock_L::Union{Nothing,Matrix{T}}
    compiled::Union{Nothing,CompiledEconomy{TapeKernel}}
end

function _coerce_named_equations(equations, residual_fns=nothing)
    eqs = collect(equations)
    isempty(eqs) && return _NamedEquation[]
    if residual_fns === nothing
        first(eqs) isa _NamedEquation && return _NamedEquation[eqs...]
        n = length(eqs)
        out = Vector{_NamedEquation}(undef, n)
        for i in 1:n
            eq_i = eqs[i]
            out[i] = eq_i isa _NamedEquation ? eq_i : _NamedEquation(Symbol("eq_", i), nothing, eq_i, identity)
        end
        return out
    end
    fns = collect(Function, residual_fns)
    n = length(eqs)
    out = Vector{_NamedEquation}(undef, n)
    for i in 1:n
        fn = i <= length(fns) ? fns[i] : identity
        eq_i = eqs[i]
        if eq_i isa _NamedEquation
            out[i] = eq_i.residual === fn ? eq_i :
                _NamedEquation(eq_i.name, eq_i.defines, eq_i.expr, fn;
                               timing=eq_i.timing, regimes=eq_i.regimes)
        else
            out[i] = _NamedEquation(Symbol("eq_", i), nothing, eq_i, fn)
        end
    end
    return out
end

function _CompiledSpec{T}(endog, exog, params, param_values, equations,
                          n_expect::Integer, forward_indices, steady_state,
                          ss_fn::Union{Nothing,Function}=nothing;
                          original_endog::Vector{Symbol}=Symbol[endog...],
                          original_equations=nothing,
                          augmented::Bool=false,
                          max_lag::Int=1,
                          max_lead::Int=1,
                          linear::Bool=false,
                          bellman_utility=nothing,
                          bellman_beta=nothing,
                          bellman_consumption::Union{Nothing,Symbol}=nothing,
                          bellman_controls::AbstractVector=Symbol[],
                          agents::NamedTuple=NamedTuple(),
                          ir::Union{Nothing,EconomyIR}=nothing,
                          shock_L::Union{Nothing,AbstractMatrix}=nothing,
                          compiled::Union{Nothing,CompiledEconomy{TapeKernel}}=nothing,
                          varnames::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
    endog = collect(Symbol, endog)
    exog = collect(Symbol, exog)
    params = collect(Symbol, params)
    equations = _coerce_named_equations(equations)
    if original_equations === nothing
        original_equations = equations
    else
        original_equations = _coerce_named_equations(original_equations)
    end
    n_endog = length(endog)
    n_exog = length(exog)
    n_params = length(params)
    n_original_endog = length(original_endog)
    n_original_eq = length(original_equations)
    A = typeof(agents)
    if A === _NoAgents
        length(equations) == n_endog || throw(ArgumentError(
            "_CompiledSpec: expected $(n_endog) equations (one per endogenous after " *
            "augmentation), got $(length(equations))"))
    end
    if varnames !== nothing && length(varnames) != n_endog
        throw(ArgumentError(
            "varnames length $(length(varnames)) ≠ n_endog $n_endog"))
    end
    n_exp = Int(n_expect)
    length(forward_indices) == n_exp || throw(ArgumentError(
        "_CompiledSpec: forward_indices length $(length(forward_indices)) ≠ n_expect $n_exp"))
    for i in forward_indices
        1 <= i <= n_endog || throw(ArgumentError(
            "_CompiledSpec: forward_indices entry $i is outside 1:$n_endog"))
    end
    vnames = varnames === nothing ? [string(s) for s in endog] : copy(varnames)
    pv_T = param_values isa Dict{Symbol,T} ? param_values :
           Dict{Symbol,T}(Symbol(k) => T(v) for (k, v) in param_values)
    ss_T = steady_state isa Vector{T} ? steady_state : T[T(x) for x in steady_state]
    L_T = shock_L === nothing ? nothing : Matrix{T}(shock_L)
    return _CompiledSpec{T,A}(
        endog, exog, params, pv_T, n_endog, n_exog, n_params,
        equations, n_exp, collect(Int, forward_indices),
        original_endog, collect(_NamedEquation, original_equations),
        n_original_endog, n_original_eq, augmented, max_lag, max_lead, linear,
        ss_fn, ss_T, vnames,
        bellman_utility, bellman_beta, bellman_consumption,
        Symbol[bellman_controls...], agents, ir, L_T, compiled)
end

function _CompiledSpec{T}(endog, exog, params, param_values, equations,
                          residual_fns::AbstractVector,
                          n_expect::Integer, forward_indices, steady_state,
                          ss_fn::Union{Nothing,Function}=nothing;
                          agents::NamedTuple=NamedTuple(),
                          kwargs...) where {T<:AbstractFloat}
    n_endog = length(endog)
    if typeof(agents) === _NoAgents
        length(residual_fns) == n_endog || throw(ArgumentError(
            "_CompiledSpec: residual_fns length $(length(residual_fns)) ≠ n_endog $n_endog"))
    end
    eqs = _coerce_named_equations(equations, residual_fns)
    return _CompiledSpec{T}(
        endog, exog, params, param_values, eqs,
        n_expect, forward_indices, steady_state, ss_fn;
        agents=agents, kwargs...)
end

function _copy_compiled_spec(spec::_CompiledSpec{T};
                             endog=spec.endog,
                             exog=spec.exog,
                             params=spec.params,
                             param_values=spec.param_values,
                             equations=spec.equations,
                             residual_fns=nothing,
                             n_expect=spec.n_expect,
                             forward_indices=spec.forward_indices,
                             steady_state=spec.steady_state,
                             ss_fn=spec.ss_fn,
                             original_endog=spec.original_endog,
                             original_equations=spec.original_equations,
                             augmented=spec.augmented,
                             max_lag=spec.max_lag,
                             max_lead=spec.max_lead,
                             linear=spec.linear,
                             bellman_utility=spec.bellman_utility,
                             bellman_beta=spec.bellman_beta,
                             bellman_consumption=spec.bellman_consumption,
                             bellman_controls=spec.bellman_controls,
                             agents=spec.agents,
                             ir=spec.ir,
                             shock_L=spec.shock_L,
                             compiled=(equations === spec.equations &&
                                       residual_fns === nothing &&
                                       endog === spec.endog &&
                                       exog === spec.exog &&
                                       param_values === spec.param_values ?
                                       spec.compiled : nothing),
                             varnames=spec.varnames) where {T<:AbstractFloat}
    n = length(endog)
    if varnames !== nothing && length(varnames) < n
        varnames = vcat(varnames, [string(s) for s in endog[length(varnames)+1:end]])
    end
    eqs_use = residual_fns === nothing ? equations : _coerce_named_equations(equations, residual_fns)
    _CompiledSpec{T}(
        endog, exog, params, param_values, eqs_use,
        n_expect, forward_indices, steady_state, ss_fn;
        original_endog=original_endog,
        original_equations=original_equations,
        augmented=augmented,
        max_lag=max_lag,
        max_lead=max_lead,
        linear=linear,
        bellman_utility=bellman_utility,
        bellman_beta=bellman_beta,
        bellman_consumption=bellman_consumption,
        bellman_controls=bellman_controls,
        agents=agents,
        ir=ir,
        shock_L=shock_L,
        compiled=compiled,
        varnames=varnames === nothing ? nothing : copy(varnames),
    )
end

# Implemented in `src/structural/dsl/solvers.jl` once steady-state / shock helpers load.
function _respec_from_ir end
function _shock_covariance_from_ce end

function _get_eq_slice_kernels(ce::CompiledEconomy{TapeKernel})::Vector{TapeKernel}
    cache = ce.ss_plan_cache
    ks = @atomic :acquire cache.eq_kernels
    ks !== nothing && return ks::Vector{TapeKernel}
    return lock(cache.lock) do
        ks2 = @atomic :monotonic cache.eq_kernels
        ks2 !== nothing && return ks2::Vector{TapeKernel}
        eqs_ir = ce.lowered_ir.blocks[1].equations
        ny = length(eqs_ir)
        ne = length(ce.exog)
        np = length(ce.partition.all_params)
        built = Vector{TapeKernel}(undef, ny)
        for i in 1:ny
            built[i] = compile_tape(
                SymExpr[residual_expr(eqs_ir[i])],
                ce.endog_index, ce.exog_index, ce.param_index;
                n_endog=ny, n_exog=ne, n_params=np,
            )
        end
        @atomic :release cache.eq_kernels = built
        return built
    end
end

function _spec_theta_from_dict(ce::CompiledEconomy{TapeKernel}, pv::AbstractDict)
    V = valtype(pv)
    S = (V <: Real && V !== Any) ? V : Float64
    if !isempty(ce.derived_target_indices)
        free_p = ce.partition.free_params
        θ_free = Vector{S}(undef, length(free_p))
        @inbounds for j in eachindex(free_p)
            p = free_p[j]
            θ_free[j] = haskey(pv, p) ? S(pv[p]) : S(ce.param_values[j])
        end
        return _build_full_params(ce, θ_free)
    end
    all_p = ce.partition.all_params
    θ_full = Vector{S}(undef, length(all_p))
    @inbounds for i in eachindex(all_p)
        p = all_p[i]
        θ_full[i] = haskey(pv, p) ? S(pv[p]) : S(ce.param_values[i])
    end
    return θ_full
end

@inline function _spec_effective_shocks(L::Union{Nothing,AbstractMatrix}, ε::AbstractVector)
    if L === nothing || isempty(ε) || (eltype(ε) <: AbstractFloat && all(iszero, ε))
        return ε
    end
    return L * ε
end

struct _CompiledEqResidual <: Function
    ce::CompiledEconomy{TapeKernel}
    eq_idx::Int
end

function (f::_CompiledEqResidual)(y_t, y_lag, y_lead, ε, θ=nothing)
    ce = f.ce
    ki = _get_eq_slice_kernels(ce)[f.eq_idx]
    θ_vec = θ isa AbstractDict ? _spec_theta_from_dict(ce, θ) : ce.param_values
    ε_eff = if isempty(ε) || (eltype(ε) <: AbstractFloat && all(iszero, ε))
        ε
    else
        _, L_ε = _shock_covariance_from_ce(ce, Float64[ForwardDiff.value(x) for x in θ_vec])
        L_ε * ε
    end
    S = promote_type(
        eltype(y_t), eltype(y_lag), eltype(y_lead),
        isempty(ε_eff) ? eltype(y_t) : eltype(ε_eff),
        eltype(θ_vec),
    )
    F1 = Vector{S}(undef, 1)
    residual!(F1, ki, y_t, y_lag, y_lead, ε_eff, θ_vec)
    return @inbounds F1[1]
end

struct _SpecSingleEqFn{SP<:_CompiledSpec} <: Function
    spec::SP
    eq_idx::Int
end

@inline (f::_SpecSingleEqFn)(y_t, y_lag, y_lead, ε, θ=f.spec.param_values) =
    _eval_spec_residual(f.spec, f.eq_idx, y_t, y_lag, y_lead, ε, θ)

@inline _spec_eq_callable(spec::_CompiledSpec, i::Int) = _SpecSingleEqFn(spec, i)

function _eval_spec_residuals!(
    F::AbstractVector,
    spec::_CompiledSpec{T},
    y_t::AbstractVector,
    y_lag::AbstractVector,
    y_lead::AbstractVector,
    ε::AbstractVector,
    θ::AbstractDict=spec.param_values,
) where {T<:AbstractFloat}
    ce = spec.compiled
    if ce !== nothing && length(ce.endog) == spec.n_endog &&
       length(ce.exog) == spec.n_exog && ce.kernel.n_out == spec.n_endog
        if θ === spec.param_values
            θ_vec = T === Float64 && length(ce.param_values) == length(ce.partition.all_params) ?
                    ce.param_values : _spec_theta_from_dict(ce, θ)
            ε_eff = _spec_effective_shocks(spec.shock_L, ε)
            return residual!(F, ce.kernel, y_t, y_lag, y_lead, ε_eff, θ_vec)
        else
            θ_vec = _spec_theta_from_dict(ce, θ)
            ε_eff = if isempty(ε) || (eltype(ε) <: AbstractFloat && all(iszero, ε))
                ε
            else
                _, L_ε = _shock_covariance_from_ce(ce, Float64[ForwardDiff.value(x) for x in θ_vec])
                L_ε * ε
            end
            return residual!(F, ce.kernel, y_t, y_lag, y_lead, ε_eff, θ_vec)
        end
    end
    eqs = spec.equations
    @inbounds for i in 1:spec.n_endog
        F[i] = eqs[i].residual(y_t, y_lag, y_lead, ε, θ)
    end
    return F
end

function _eval_spec_residual(
    spec::_CompiledSpec{T},
    i::Int,
    y_t::AbstractVector,
    y_lag::AbstractVector,
    y_lead::AbstractVector,
    ε::AbstractVector,
    θ::AbstractDict=spec.param_values,
) where {T<:AbstractFloat}
    ce = spec.compiled
    if ce !== nothing && length(ce.endog) == spec.n_endog &&
       length(ce.exog) == spec.n_exog && ce.kernel.n_out == spec.n_endog
        ki = _get_eq_slice_kernels(ce)[i]
        θ_vec, ε_eff = if θ === spec.param_values
            tv = T === Float64 && length(ce.param_values) == length(ce.partition.all_params) ?
                 ce.param_values : _spec_theta_from_dict(ce, θ)
            (tv, _spec_effective_shocks(spec.shock_L, ε))
        else
            tv = _spec_theta_from_dict(ce, θ)
            ee = if isempty(ε) || (eltype(ε) <: AbstractFloat && all(iszero, ε))
                ε
            else
                _, L_ε = _shock_covariance_from_ce(ce, Float64[ForwardDiff.value(x) for x in tv])
                L_ε * ε
            end
            (tv, ee)
        end
        S = promote_type(
            eltype(y_t), eltype(y_lag), eltype(y_lead),
            isempty(ε_eff) ? eltype(y_t) : eltype(ε_eff),
            eltype(θ_vec),
        )
        F1 = Vector{S}(undef, 1)
        residual!(F1, ki, y_t, y_lag, y_lead, ε_eff, θ_vec)
        return @inbounds F1[1]
    end
    return spec.equations[i].residual(y_t, y_lag, y_lead, ε, θ)
end

function _respec(spec::_CompiledSpec{T,A}, new_pv) where {T<:AbstractFloat,A}
    if spec.ir !== nothing
        return _respec_from_ir(spec, new_pv)
    end
    return _copy_compiled_spec(spec; param_values=new_pv, steady_state=T[])
end

function _original_var_indices(spec::_CompiledSpec)
    spec.augmented || return collect(1:spec.n_endog)
    return [findfirst(==(v), spec.endog) for v in spec.original_endog]
end

_has_agents(spec::_CompiledSpec) = !isempty(spec.agents)
_spec_has_household(spec::_CompiledSpec) = any(v -> v isa HouseholdSystem, values(spec.agents))

function _walk_expr(f::Function, ex)
    if ex isa Expr
        f(ex)
        for a in ex.args
            _walk_expr(f, a)
        end
    end
end

function _is_time_ref(ex, varset::Vector{Symbol})
    return ex isa Expr && ex.head == :ref && length(ex.args) == 2 &&
        ex.args[1] isa Symbol && ex.args[1] ∈ varset
end

function _parse_time_index(ex)
    if ex === :t
        return 0
    elseif ex isa Expr && ex.head == :call && length(ex.args) == 3 && ex.args[2] === :t
        op = ex.args[1]
        offset = ex.args[3]
        if op === :(+)
            return Int(offset)
        elseif op === :(-)
            return -Int(offset)
        end
    end
    throw(SpecificationError(
        "unrecognized time index expression `$ex` — use `[t]`, `[t-k]`, or `[t+k]`.";
        context="_parse_time_index"))
end

function _lead_variable_indices(eq::Expr, endog::Vector{Symbol})
    vars = Set{Int}()
    _walk_expr(eq) do ex
        if _is_time_ref(ex, endog)
            idx = _parse_time_index(ex.args[2])
            if idx > 0
                push!(vars, findfirst(==(ex.args[1]), endog))
            end
        end
    end
    return sort!(collect(vars))
end
function _walk_symexpr_leads!(vars::Set{Int}, se::SymExpr, endog::Vector{Symbol})
    if (se.kind === :var || se.kind === :ref) && se.val isa Tuple{Symbol,Int}
        vname, offset = se.val::Tuple{Symbol,Int}
        if offset > 0
            idx = findfirst(==(vname), endog)
            idx !== nothing && push!(vars, idx)
        end
    end
    for a in se.args
        _walk_symexpr_leads!(vars, a, endog)
    end
    return vars
end

function _lead_variable_indices(se::SymExpr, endog::Vector{Symbol})
    vars = Set{Int}()
    _walk_symexpr_leads!(vars, se, endog)
    return sort!(collect(vars))
end

_lead_variable_indices(::Nothing, ::Vector{Symbol}) = Int[]
