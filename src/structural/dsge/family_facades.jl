# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Family `irf` / `fevd` / `simulate` façades (#648).

Included after OLG / CT / DCEGM types so the methods can name those payloads.
Returns the same `ImpulseResponse` / `FEVD` types the RA path uses.
"""

function _fevd_from_irf(ir::ImpulseResponse{T}) where {T<:AbstractFloat}
    decomp, props = _fevd_accumulate(ir)
    return FEVD{T}(decomp, props, ir.variables, ir.shocks)
end

function _path_to_irf(values::AbstractMatrix{T}, var_names,
                      shock_name::AbstractString) where {T<:AbstractFloat}
    H, n = size(values)
    point = reshape(Matrix{T}(values), H, n, 1)
    return ImpulseResponse{T}(point, zeros(T, H, n, 1), zeros(T, H, n, 1),
                              H, collect(String, var_names), [String(shock_name)], :none)
end

const _MIT_TAIL_TOL = 0.01

function _warn_mit_terminal(persist, horizon)
    p = float(persist)
    (p > 0 && p < 1 && horizon >= 2) || return
    tail = p^(horizon - 1)
    tail > _MIT_TAIL_TOL || return
    hmin = ceil(Int, log(_MIT_TAIL_TOL) / log(p)) + 1
    @warn "MIT terminal condition assumes the shock has decayed; persist^($(horizon-1)) = $(round(tail; sigdigits=2)). Use horizon ≥ $hmin for an unbiased tail."
end

function _ct_z_path(Zbar::T, horizon::Int, shock_size, persist) where {T<:AbstractFloat}
    horizon >= 2 || throw(ArgumentError("irf/simulate: horizon must be ≥ 2 (MIT path length)"))
    _warn_mit_terminal(persist, horizon)
    return [Zbar * (one(T) + T(shock_size) * T(persist)^(n - 1)) for n in 1:horizon]
end

const _SOLVE_FACADE_KW = (:method, :solver, :solver_kwargs, :ss, :algorithm,
                          :initial_guess, :T_horizon, :n_reduced, :hh_solver,
                          :max_iter, :tol, :verbose, :K_init, :r_bounds,
                          :grid_check, :n_moments, :n_quad, :price_fn)

function _split_solve_kwargs(kwargs)
    solve_kw = Dict{Symbol,Any}()
    rest = Dict{Symbol,Any}()
    for (k, v) in pairs(kwargs)
        (k in _SOLVE_FACADE_KW ? solve_kw : rest)[k] = v
    end
    return solve_kw, rest
end

"""
    irf(m::CTAiyagari{T}, horizon::Int; ss=nothing, shock_size=0.01, persist=0, dt=0.25, kwargs...) -> ImpulseResponse{T}

Wrap [`ct_mit_shock`](@ref) as an [`ImpulseResponse`](@ref) in deviations from the
stationary equilibrium.

# Arguments
- `m::CTAiyagari{T}`: continuous-time Aiyagari model specification.
- `horizon::Int`: number of MIT transition steps (`horizon >= 2`).

# Keyword Arguments
- `ss::Union{Nothing,CTSteadyState{T}}=nothing`: precomputed stationary equilibrium (computed via `ct_steady_state(m)` when `nothing`).
- `shock_size::Real=0.01`: initial relative TFP shock size.
- `persist::Real=0`: shock persistence (`0` for one-period impulse; `0 < persist < 1` for AR(1) decay).
- `dt::Real=0.25`: time step size passed to [`ct_mit_shock`](@ref).

# Returns
- `ImpulseResponse{T}`: deviations of `(K, r, w, C, Z)` from steady state.
"""
function irf(m::CTAiyagari{T}, horizon::Int;
             ss::Union{Nothing,CTSteadyState{T}}=nothing,
             shock_size::Real=T(0.01), persist::Real=zero(T),
             dt::Real=0.25, kwargs...) where {T<:AbstractFloat}
    ss0 = ss === nothing ? ct_steady_state(m) : ss
    tr = ct_mit_shock(m, ss0, _ct_z_path(m.Z, horizon, shock_size, persist); dt=dt, kwargs...)
    da = ss0.a[2] - ss0.a[1]
    C_ss = sum(ss0.c .* ss0.g) * da
    vals = hcat(tr.K .- ss0.K, tr.r .- ss0.r, tr.w .- ss0.w, tr.C .- C_ss, tr.Z .- m.Z)
    return _path_to_irf(vals, ("K", "r", "w", "C", "Z"), "Z")
end

"""
    irf(m::CTTwoAsset{T}, horizon::Int; ge=nothing, shock_size=0.01, persist=0, dt=0.25, kwargs...) -> ImpulseResponse{T}

Wrap [`ct_two_asset_mit`](@ref) as an [`ImpulseResponse`](@ref) in deviations
from the two-asset stationary general equilibrium.

# Arguments
- `m::CTTwoAsset{T}`: continuous-time two-asset HANK model specification.
- `horizon::Int`: number of MIT transition steps (`horizon >= 2`).

# Keyword Arguments
- `ge::Union{Nothing,CTTwoAssetGE{T}}=nothing`: precomputed two-asset stationary GE (computed via `ct_two_asset_ge(m)` when `nothing`).
- `shock_size::Real=0.01`: initial relative TFP shock size.
- `persist::Real=0`: shock persistence (`0` for one-period impulse; `0 < persist < 1` for AR(1) decay).
- `dt::Real=0.25`: time step size passed to [`ct_two_asset_mit`](@ref).

# Returns
- `ImpulseResponse{T}`: deviations of `(K, r_a, r_b, w, B, Z)` from steady state.
"""
function irf(m::CTTwoAsset{T}, horizon::Int;
             ge::Union{Nothing,CTTwoAssetGE{T}}=nothing,
             shock_size::Real=T(0.01), persist::Real=zero(T),
             dt::Real=0.25, kwargs...) where {T<:AbstractFloat}
    ge0 = ge === nothing ? ct_two_asset_ge(m) : ge
    tr = ct_two_asset_mit(m, ge0, _ct_z_path(m.Z, horizon, shock_size, persist); dt=dt, kwargs...)
    vals = hcat(tr.K .- ge0.K, tr.r_a .- ge0.r_a, tr.r_b .- ge0.r_b,
                tr.w .- ge0.w, tr.B .- ge0.B, tr.Z .- m.Z)
    return _path_to_irf(vals, ("K", "r_a", "r_b", "w", "B", "Z"), "Z")
end

fevd(m::CTAiyagari, horizon::Int; kwargs...) = _fevd_from_irf(irf(m, horizon; kwargs...))
fevd(m::CTTwoAsset, horizon::Int; kwargs...) = _fevd_from_irf(irf(m, horizon; kwargs...))

"""
    simulate(m::CTAiyagari{T}, T_periods::Int; ss=nothing, shock_size=0, persist=0, dt=0.25, kwargs...) -> Matrix{T}

Simulate aggregate levels `(K, r, w, C, Z)` of a continuous-time Aiyagari model along a deterministic MIT shock path.

# Arguments
- `m::CTAiyagari{T}`: continuous-time Aiyagari model specification.
- `T_periods::Int`: number of simulation steps (`T_periods >= 2`).

# Keyword Arguments
- `ss::Union{Nothing,CTSteadyState{T}}=nothing`: precomputed stationary equilibrium (computed when `nothing`).
- `shock_size::Real=0`: initial relative TFP shock size.
- `persist::Real=0`: AR(1) persistence parameter of the shock path.
- `dt::Real=0.25`: time step size passed to [`ct_mit_shock`](@ref).

# Returns
- `Matrix{T}`: `T_periods × 5` matrix with columns `[K, r, w, C, Z]`.
"""
function simulate(m::CTAiyagari{T}, T_periods::Int;
                  ss::Union{Nothing,CTSteadyState{T}}=nothing,
                  shock_size::Real=zero(T), persist::Real=zero(T),
                  dt::Real=0.25, kwargs...) where {T<:AbstractFloat}
    ss0 = ss === nothing ? ct_steady_state(m) : ss
    tr = ct_mit_shock(m, ss0, _ct_z_path(m.Z, T_periods, shock_size, persist); dt=dt, kwargs...)
    return hcat(tr.K, tr.r, tr.w, tr.C, tr.Z)
end

"""
    simulate(m::CTTwoAsset{T}, T_periods::Int; ge=nothing, shock_size=0, persist=0, dt=0.25, kwargs...) -> Matrix{T}

Simulate aggregate levels `(K, r_a, r_b, w, B, Z)` of a continuous-time two-asset model along a deterministic MIT shock path.

# Arguments
- `m::CTTwoAsset{T}`: continuous-time two-asset model specification.
- `T_periods::Int`: number of simulation steps (`T_periods >= 2`).

# Keyword Arguments
- `ge::Union{Nothing,CTTwoAssetGE{T}}=nothing`: precomputed two-asset stationary GE (computed when `nothing`).
- `shock_size::Real=0`: initial relative TFP shock size.
- `persist::Real=0`: AR(1) persistence parameter of the shock path.
- `dt::Real=0.25`: time step size passed to [`ct_two_asset_mit`](@ref).

# Returns
- `Matrix{T}`: `T_periods × 6` matrix with columns `[K, r_a, r_b, w, B, Z]`.
"""
function simulate(m::CTTwoAsset{T}, T_periods::Int;
                  ge::Union{Nothing,CTTwoAssetGE{T}}=nothing,
                  shock_size::Real=zero(T), persist::Real=zero(T),
                  dt::Real=0.25, kwargs...) where {T<:AbstractFloat}
    ge0 = ge === nothing ? ct_two_asset_ge(m) : ge
    tr = ct_two_asset_mit(m, ge0, _ct_z_path(m.Z, T_periods, shock_size, persist); dt=dt, kwargs...)
    return hcat(tr.K, tr.r_a, tr.r_b, tr.w, tr.B, tr.Z)
end

"""
    irf(eq::DCEGMEquilibrium, horizon; shock_size=0.01, persist=0, kwargs...)

MIT impulse response of a DCEGM stationary GE (`method=:mit`). `K` is
predetermined on impact. Extra keywords go to [`dcegm_mit`](@ref).
"""
function irf(eq::DCEGMEquilibrium{T}, horizon::Int;
             shock_size::Real=T(0.01), persist::Real=zero(T),
             kwargs...) where {T<:AbstractFloat}
    Zbar = eq.firm.Z
    tr = dcegm_mit(eq, _ct_z_path(Zbar, horizon, shock_size, persist); kwargs...)
    vals = hcat(tr.K .- eq.K, tr.r .- eq.r, tr.w .- eq.w, tr.Y .- eq.Y, tr.Z .- Zbar)
    return _path_to_irf(vals, ("K", "r", "w", "Y", "Z"), "Z")
end

fevd(eq::DCEGMEquilibrium, horizon::Int; kwargs...) =
    _fevd_from_irf(irf(eq, horizon; kwargs...))

function simulate(eq::DCEGMEquilibrium{T}, T_periods::Int;
                  shock_size::Real=zero(T), persist::Real=zero(T),
                  kwargs...) where {T<:AbstractFloat}
    tr = dcegm_mit(eq, _ct_z_path(eq.firm.Z, T_periods, shock_size, persist); kwargs...)
    return hcat(tr.K, tr.r, tr.w, tr.Y, tr.Z)
end

function irf(::DCEGMSolution, ::Int; kwargs...)
    throw(ArgumentError(
        "irf(::DCEGMSolution) needs a DCEGMEquilibrium; use irf(dcegm_steady_state(prob, firm), H) " *
        "or irf(prob, H; firm=...)"))
end
function fevd(::DCEGMSolution, ::Int; kwargs...)
    throw(ArgumentError(
        "fevd(::DCEGMSolution) needs a DCEGMEquilibrium; use fevd(dcegm_steady_state(prob, firm), H)"))
end
function simulate(::DCEGMSolution, ::Int; kwargs...)
    throw(ArgumentError(
        "simulate(::DCEGMSolution) needs a DCEGMEquilibrium; use simulate(dcegm_steady_state(prob, firm), T)"))
end

function irf(ss::LifeCycleSteadyState{T}, horizon::Int;
             shock_size::Real=T(0.01), persist::Real=zero(T),
             kwargs...) where {T<:AbstractFloat}
    m = ss.spec
    tr = lifecycle_transition(m, _ct_z_path(m.Z, max(horizon, 3), shock_size, persist);
                              ss=ss, k0=ss.K, kwargs...)
    n = min(horizon, length(tr.K))
    vals = hcat(tr.K[1:n] .- ss.K, tr.r[1:n] .- ss.r, tr.w[1:n] .- ss.w,
                tr.Y[1:n] .- ss.Y, tr.Z[1:n] .- m.Z)
    return _path_to_irf(vals, ("K", "r", "w", "Y", "Z"), "Z")
end

fevd(ss::LifeCycleSteadyState, horizon::Int; kwargs...) =
    _fevd_from_irf(irf(ss, horizon; kwargs...))

function simulate(ss::LifeCycleSteadyState{T}, T_periods::Int;
                  shock_size::Real=zero(T), persist::Real=zero(T),
                  kwargs...) where {T<:AbstractFloat}
    m = ss.spec
    tr = lifecycle_transition(m, _ct_z_path(m.Z, max(T_periods, 3), shock_size, persist);
                              ss=ss, k0=ss.K, kwargs...)
    n = min(T_periods, length(tr.K))
    return hcat(tr.K[1:n], tr.r[1:n], tr.w[1:n], tr.Y[1:n], tr.Z[1:n])
end

function irf(spec::_CompiledSpec, horizon::Int; kwargs...)
    sk, rest = _split_solve_kwargs(kwargs)
    return irf(solve(spec; sk...), horizon; rest...)
end

function fevd(spec::_CompiledSpec, horizon::Int; kwargs...)
    sk, rest = _split_solve_kwargs(kwargs)
    return fevd(solve(spec; sk...), horizon; rest...)
end

function simulate(spec::_CompiledSpec, T_periods::Int; kwargs...)
    sk, rest = _split_solve_kwargs(kwargs)
    return simulate(solve(spec; sk...), T_periods; rest...)
end
