# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Unified internal optimization facade (`src/math/optimize.jl`, #989).

Consolidates all unconstrained, box-constrained, and 1D scalar optimization
calls behind `_minimize_unconstrained`, `_minimize_box`, and `_minimize_1d`,
returning concrete `_OptResult{T}` / `_Opt1DResult{T}` values with single-pass
`ForwardDiff` + `DiffResults` gradient evaluation (`Optim.NLSolversBase.only_fg!`).
"""

"""
    _OptResult{T<:AbstractFloat}

Concrete optimization result returned by `_minimize_unconstrained` and
`_minimize_box`.
"""
struct _OptResult{T<:AbstractFloat}
    minimizer::Vector{T}
    minimum::T
    converged::Bool
    iterations::Int
end

"""
    _Opt1DResult{T<:AbstractFloat}

Concrete scalar optimization result returned by `_minimize_1d`.
"""
struct _Opt1DResult{T<:AbstractFloat}
    minimizer::T
    minimum::T
    converged::Bool
    iterations::Int
end

_opt_lbfgs(m) = m === nothing ? Optim.LBFGS() : Optim.LBFGS(m=m)
_opt_bfgs(_) = Optim.BFGS()
_opt_nelder_mead(_) = Optim.NelderMead()
_opt_lbfgsb(m) = m === nothing ? Optim.LBFGSB() : Optim.LBFGSB(m=m)
_opt_fminbox_lbfgs(m) = Optim.Fminbox(m === nothing ? Optim.LBFGS() : Optim.LBFGS(m=m))
_opt_fminbox_nm(_) = Optim.Fminbox(Optim.NelderMead())

# Read-only compiler barrier: returns abstract Optim.AbstractOptimizer so callers do not
# specialize a 6-way optimizer union per objective closure.
const _OPTIMIZER_RESOLVERS = Dict{Symbol,Function}(
    :lbfgs         => _opt_lbfgs,
    :bfgs          => _opt_bfgs,
    :nelder_mead   => _opt_nelder_mead,
    :lbfgsb        => _opt_lbfgsb,
    :fminbox_lbfgs => _opt_fminbox_lbfgs,
    :fminbox_nm    => _opt_fminbox_nm,
)

"""Resolve a Symbol or `Optim.AbstractOptimizer` into a concrete optimizer algorithm."""
function _resolve_optimizer(method::Symbol; m::Union{Nothing,Int}=nothing)::Optim.AbstractOptimizer
    fn = get(_OPTIMIZER_RESOLVERS, method, nothing)
    fn === nothing && throw(ArgumentError(
        "Unknown optimizer :$method. Valid options: :lbfgs, :bfgs, :nelder_mead, :lbfgsb, :fminbox_lbfgs, :fminbox_nm."))
    return (fn(m))::Optim.AbstractOptimizer
end
_resolve_optimizer(alg::Optim.AbstractOptimizer; m::Union{Nothing,Int}=nothing) = alg

@inline _is_gradient_optimizer(alg) =
    alg isa Optim.FirstOrderOptimizer ||
    alg isa Optim.LBFGSB ||
    (alg isa Optim.Fminbox && alg.method isa Optim.FirstOrderOptimizer)

"""Build canonical Optim 2.3 `Optim.Options` from optional keyword tolerances."""
function _build_optim_options(;
        iterations::Int=1000,
        g_tol::Union{Nothing,Real}=nothing,
        f_reltol::Union{Nothing,Real}=nothing,
        f_abstol::Union{Nothing,Real}=nothing,
        x_abstol::Union{Nothing,Real}=nothing,
        x_reltol::Union{Nothing,Real}=nothing,
        allow_f_increases::Bool=true,
        show_trace::Bool=false,
        store_trace::Bool=false,
        time_limit::Union{Nothing,Real}=nothing)
    kw = Pair{Symbol,Any}[
        :iterations => iterations,
        :allow_f_increases => allow_f_increases,
        :show_trace => show_trace,
        :store_trace => store_trace,
    ]
    g_tol !== nothing && push!(kw, :g_abstol => g_tol)
    f_reltol !== nothing && push!(kw, :f_reltol => f_reltol)
    f_abstol !== nothing && push!(kw, :f_abstol => f_abstol)
    x_abstol !== nothing && push!(kw, :x_abstol => x_abstol)
    x_reltol !== nothing && push!(kw, :x_reltol => x_reltol)
    time_limit !== nothing && push!(kw, :time_limit => Float64(time_limit))
    return Optim.Options(; kw...)
end

"""
Build a single-pass `(f, ∇f)` callback backed by per-call `ForwardDiff.GradientConfig`
and `DiffResults.GradientResult` (never shared across threads).
"""
function _make_diffresults_fg(f::F, x0::Vector{T}, dr, cfg) where {F,T<:AbstractFloat}
    function fg!(Fv, G, x)
        if G !== nothing
            try
                ForwardDiff.gradient!(dr, f, x, cfg)
                val = ForwardDiff.DiffResults.value(dr)
                g = ForwardDiff.DiffResults.gradient(dr)
                if isfinite(val) && all(isfinite, g)
                    copyto!(G, g)
                    return Fv === nothing ? nothing : T(val)
                else
                    fill!(G, zero(T))
                    return Fv === nothing ? nothing : T(Inf)
                end
            catch e
                (e isa DomainError || e isa InexactError) || rethrow(e)
                fill!(G, zero(T))
                return Fv === nothing ? nothing : T(Inf)
            end
        elseif Fv !== nothing
            val = try
                T(f(x))
            catch e
                (e isa DomainError || e isa InexactError) ? T(Inf) : rethrow(e)
            end
            return isfinite(val) ? val : T(Inf)
        end
        return nothing
    end
    return fg!
end

"""Probe once whether `f` is Dual-compatible and produces finite gradient at `x0`."""
function _probe_forwarddiff(f::F, x0::Vector{T}) where {F,T<:AbstractFloat}
    dr = ForwardDiff.DiffResults.GradientResult(copy(x0))
    cfg = ForwardDiff.GradientConfig(f, x0)
    ok = try
        ForwardDiff.gradient!(dr, f, x0, cfg)
        isfinite(ForwardDiff.DiffResults.value(dr)) &&
            all(isfinite, ForwardDiff.DiffResults.gradient(dr))
    catch e
        (e isa MethodError || e isa TypeError || e isa InexactError || e isa DomainError) ? false : rethrow(e)
    end
    return ok, dr, cfg
end

"""Concrete-algorithm function barriers for unconstrained optimization."""
function _optimize_with_alg(alg::Optim.ZerothOrderOptimizer, f::F, x0_vec::Vector{T},
        opts, grad!, fg!, ::Symbol) where {F,T<:AbstractFloat}
    res = if fg! !== nothing
        Optim.optimize(Optim.NLSolversBase.only_fg!(fg!), x0_vec, alg, opts)
    elseif grad! !== nothing
        Optim.optimize(f, grad!, x0_vec, alg, opts)
    else
        Optim.optimize(f, x0_vec, alg, opts)
    end
    return _OptResult{T}(
        Vector{T}(Optim.minimizer(res)),
        T(Optim.minimum(res)),
        Bool(Optim.converged(res)),
        Int(Optim.iterations(res)),
    )
end

function _optimize_with_alg(alg::Optim.AbstractOptimizer, f::F, x0_vec::Vector{T},
        opts, grad!, fg!, ad::Symbol) where {F,T<:AbstractFloat}
    res = if fg! !== nothing
        Optim.optimize(Optim.NLSolversBase.only_fg!(fg!), x0_vec, alg, opts)
    elseif grad! !== nothing
        Optim.optimize(f, grad!, x0_vec, alg, opts)
    elseif _is_gradient_optimizer(alg) && ad === :forward
        dr = ForwardDiff.DiffResults.GradientResult(copy(x0_vec))
        cfg = ForwardDiff.GradientConfig(f, x0_vec)
        ad_fg! = _make_diffresults_fg(f, x0_vec, dr, cfg)
        Optim.optimize(Optim.NLSolversBase.only_fg!(ad_fg!), x0_vec, alg, opts)
    elseif _is_gradient_optimizer(alg) && ad === :auto
        ok, dr, cfg = _probe_forwarddiff(f, x0_vec)
        if ok
            ad_fg! = _make_diffresults_fg(f, x0_vec, dr, cfg)
            Optim.optimize(Optim.NLSolversBase.only_fg!(ad_fg!), x0_vec, alg, opts)
        else
            Optim.optimize(f, x0_vec, alg, opts)
        end
    else
        Optim.optimize(f, x0_vec, alg, opts)
    end
    return _OptResult{T}(
        Vector{T}(Optim.minimizer(res)),
        T(Optim.minimum(res)),
        Bool(Optim.converged(res)),
        Int(Optim.iterations(res)),
    )
end

"""Concrete-algorithm function barriers for box-constrained optimization."""
function _optimize_box_derivative_free(alg, f::F, lo_vec::Vector{T}, hi_vec::Vector{T},
        x0_vec::Vector{T}, opts, grad!, fg!) where {F,T<:AbstractFloat}
    res = if fg! !== nothing
        Optim.optimize(Optim.NLSolversBase.only_fg!(fg!), lo_vec, hi_vec, x0_vec, alg, opts)
    elseif grad! !== nothing
        Optim.optimize(f, grad!, lo_vec, hi_vec, x0_vec, alg, opts)
    else
        Optim.optimize(f, lo_vec, hi_vec, x0_vec, alg, opts)
    end
    return _OptResult{T}(
        Vector{T}(Optim.minimizer(res)),
        T(Optim.minimum(res)),
        Bool(Optim.converged(res)),
        Int(Optim.iterations(res)),
    )
end

_optimize_box_with_alg(alg::Optim.ZerothOrderOptimizer, f::F, lo_vec::Vector{T},
        hi_vec::Vector{T}, x0_vec::Vector{T}, opts, grad!, fg!, ::Symbol) where {F,T<:AbstractFloat} =
    _optimize_box_derivative_free(alg, f, lo_vec, hi_vec, x0_vec, opts, grad!, fg!)

_optimize_box_with_alg(alg::Optim.Fminbox{<:Optim.ZerothOrderOptimizer}, f::F, lo_vec::Vector{T},
        hi_vec::Vector{T}, x0_vec::Vector{T}, opts, grad!, fg!, ::Symbol) where {F,T<:AbstractFloat} =
    _optimize_box_derivative_free(alg, f, lo_vec, hi_vec, x0_vec, opts, grad!, fg!)

function _optimize_box_with_alg(alg::Optim.AbstractOptimizer, f::F, lo_vec::Vector{T},
        hi_vec::Vector{T}, x0_vec::Vector{T}, opts, grad!, fg!, ad::Symbol) where {F,T<:AbstractFloat}
    res = if fg! !== nothing
        Optim.optimize(Optim.NLSolversBase.only_fg!(fg!), lo_vec, hi_vec, x0_vec, alg, opts)
    elseif grad! !== nothing
        Optim.optimize(f, grad!, lo_vec, hi_vec, x0_vec, alg, opts)
    elseif _is_gradient_optimizer(alg) && ad === :forward
        dr = ForwardDiff.DiffResults.GradientResult(copy(x0_vec))
        cfg = ForwardDiff.GradientConfig(f, x0_vec)
        ad_fg! = _make_diffresults_fg(f, x0_vec, dr, cfg)
        Optim.optimize(Optim.NLSolversBase.only_fg!(ad_fg!), lo_vec, hi_vec, x0_vec, alg, opts)
    elseif _is_gradient_optimizer(alg) && ad === :auto
        ok, dr, cfg = _probe_forwarddiff(f, x0_vec)
        if ok
            ad_fg! = _make_diffresults_fg(f, x0_vec, dr, cfg)
            Optim.optimize(Optim.NLSolversBase.only_fg!(ad_fg!), lo_vec, hi_vec, x0_vec, alg, opts)
        else
            Optim.optimize(f, lo_vec, hi_vec, x0_vec, alg, opts)
        end
    else
        Optim.optimize(f, lo_vec, hi_vec, x0_vec, alg, opts)
    end
    return _OptResult{T}(
        Vector{T}(Optim.minimizer(res)),
        T(Optim.minimum(res)),
        Bool(Optim.converged(res)),
        Int(Optim.iterations(res)),
    )
end

"""
    _minimize_unconstrained(f, x0; method=:lbfgs, grad!=nothing, fg!=nothing,
                            ad=:auto, iterations=1000, g_tol=nothing,
                            f_reltol=nothing, f_abstol=nothing, x_abstol=nothing,
                            allow_f_increases=true, show_trace=false,
                            store_trace=false, time_limit=nothing) -> _OptResult{T}

Unified unconstrained minimizer. For gradient-based methods (`:lbfgs`, `:bfgs`)
without a caller-provided `grad!`/`fg!`, uses single-pass `ForwardDiff` +
`DiffResults` (`ad=:forward` or `:auto` with transparent FD fallback for
non-Dual-compatible objectives).
"""
function _minimize_unconstrained(f::F, x0::AbstractVector;
        method=:lbfgs,
        m::Union{Nothing,Int}=nothing,
        grad! = nothing,
        fg! = nothing,
        ad::Symbol=:auto,
        iterations::Int=1000,
        g_tol::Union{Nothing,Real}=nothing,
        f_reltol::Union{Nothing,Real}=nothing,
        f_abstol::Union{Nothing,Real}=nothing,
        x_abstol::Union{Nothing,Real}=nothing,
        x_reltol::Union{Nothing,Real}=nothing,
        allow_f_increases::Bool=true,
        show_trace::Bool=false,
        store_trace::Bool=false,
        time_limit::Union{Nothing,Real}=nothing) where {F}
    T = float(eltype(x0))
    x0_vec = Vector{T}(x0)
    alg = _resolve_optimizer(method; m=m)
    eff_g_tol = (g_tol === nothing && _is_gradient_optimizer(alg)) ? default_abstol(T) : g_tol
    eff_f_abstol = (f_abstol === nothing && f_reltol === nothing && !_is_gradient_optimizer(alg)) ?
                   default_abstol(T) : f_abstol
    opts = _build_optim_options(;
        iterations=iterations, g_tol=eff_g_tol, f_reltol=f_reltol,
        f_abstol=eff_f_abstol, x_abstol=x_abstol, x_reltol=x_reltol,
        allow_f_increases=allow_f_increases, show_trace=show_trace,
        store_trace=store_trace, time_limit=time_limit)
    return (_optimize_with_alg(alg, f, x0_vec, opts, grad!, fg!, ad))::_OptResult{T}
end

"""
    _minimize_box(f, lower, upper, x0; method=:lbfgsb, grad!=nothing, fg!=nothing,
                  ad=:auto, iterations=1000, g_tol=nothing, f_reltol=nothing,
                  f_abstol=nothing, x_abstol=nothing, show_trace=false) -> _OptResult{T}

Unified box-constrained minimizer defaulting to native `Optim.LBFGSB()` (also
supporting `:fminbox_lbfgs` and `:fminbox_nm`) with single-pass `ForwardDiff` +
`DiffResults` gradient evaluation.
"""
function _minimize_box(f::F, lower::AbstractVector, upper::AbstractVector,
        x0::AbstractVector;
        method=:lbfgsb,
        m::Union{Nothing,Int}=nothing,
        grad! = nothing,
        fg! = nothing,
        ad::Symbol=:auto,
        iterations::Int=1000,
        g_tol::Union{Nothing,Real}=nothing,
        f_reltol::Union{Nothing,Real}=nothing,
        f_abstol::Union{Nothing,Real}=nothing,
        x_abstol::Union{Nothing,Real}=nothing,
        x_reltol::Union{Nothing,Real}=nothing,
        allow_f_increases::Bool=true,
        show_trace::Bool=false) where {F}
    T = float(promote_type(eltype(x0), eltype(lower), eltype(upper)))
    lo_vec = Vector{T}(lower)
    hi_vec = Vector{T}(upper)
    x0_vec = Vector{T}(x0)
    alg = _resolve_optimizer(method; m=m)
    eff_g_tol = (g_tol === nothing && _is_gradient_optimizer(alg)) ? default_abstol(T) : g_tol
    eff_f_abstol = (f_abstol === nothing && f_reltol === nothing && !_is_gradient_optimizer(alg)) ?
                   default_abstol(T) : f_abstol
    opts = _build_optim_options(;
        iterations=iterations, g_tol=eff_g_tol, f_reltol=f_reltol,
        f_abstol=eff_f_abstol, x_abstol=x_abstol, x_reltol=x_reltol,
        allow_f_increases=allow_f_increases, show_trace=show_trace)
    return (_optimize_box_with_alg(alg, f, lo_vec, hi_vec, x0_vec, opts, grad!, fg!, ad))::_OptResult{T}
end

"""
    _minimize_1d(f, lo, hi; iterations=1000, rel_tol=nothing, abs_tol=nothing) -> _Opt1DResult{T}

Unified 1D bounded scalar minimizer using Brent's method.
"""
function _minimize_1d(f::F, lo::Real, hi::Real;
        iterations::Int=1000,
        rel_tol::Union{Nothing,Real}=nothing,
        abs_tol::Union{Nothing,Real}=nothing) where {F}
    T = float(promote_type(typeof(lo), typeof(hi)))
    eff_rel = rel_tol === nothing ? default_reltol(T) : T(rel_tol)
    eff_abs = abs_tol === nothing ? default_abstol(T) : T(abs_tol)
    res = Optim.optimize(f, T(lo), T(hi), Optim.Brent();
                         iterations=iterations, rel_tol=eff_rel, abs_tol=eff_abs)
    return _Opt1DResult{T}(
        T(Optim.minimizer(res)),
        T(Optim.minimum(res)),
        Bool(Optim.converged(res)),
        Int(Optim.iterations(res)),
    )
end
