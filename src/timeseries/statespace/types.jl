# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Type definitions for the public linear-Gaussian state-space module (EV-37, #445).

A thin, documented front end over the consolidated Kalman kernel
(`src/core/kalman_kernel.jl`) — it adds NO sixth filter. The general single-block
state-space form (Durbin & Koopman 2012; Harvey 1989) is

    yₜ = Z αₜ + d + εₜ,   εₜ ~ N(0, H)                    (observation)
    αₜ₊₁ = T αₜ + c + R ηₜ,   ηₜ ~ N(0, Q)                (state)

which the estimation adapter maps onto the kernel's

    xₜ = b + Tt xₜ₋₁ + η̃ₜ,   Cov(η̃) = RQR = R Q R'
    yₜ = d + Z xₜ + νₜ,       Cov(ν) = Hobs

with the issue's state offset `c` → kernel `b`, the pre-formed `RQR`, and the
observation offset `d` passed straight through.
"""

# =============================================================================
# StateSpaceModel
# =============================================================================

"""
    StateSpaceModel{T} <: AbstractStateSpaceModel{T}

A user-specified linear-Gaussian state-space model together with (optionally) the
Kalman filter / RTS smoother output and prediction-error-decomposition MLE results.

# Fields

**System matrices & initialization**
- `Z::Matrix{T}`      — observation matrix (`n_obs × n_state`)
- `H::Matrix{T}`      — observation-noise covariance (`n_obs × n_obs`)
- `Tt::Matrix{T}`     — state-transition matrix (`n_state × n_state`)
- `Q::Matrix{T}`      — state-noise covariance (`r × r`, `r = size(R,2)`)
- `d::Vector{T}`      — observation intercept (`n_obs`, zeros if absent)
- `c::Vector{T}`      — state intercept (`n_state`, zeros if absent)
- `R::Matrix{T}`      — state-noise loading (`n_state × r`, identity if absent)
- `G::Union{Nothing,Matrix{T}}` — cross-covariance `Cov(ηₜ, εₜ)` (`r × n_obs`, `nothing` if uncorrelated)
- `a1::Vector{T}`     — initial state mean (`n_state`)
- `P1::Matrix{T}`     — initial state covariance (`n_state × n_state`)
- `init_mode::Symbol` — kernel initialization mode (`:diffuse`/`:kappa`/`:stationary`/`:explicit`)

**Data & fit output (empty when the model is an unfitted spec)**
- `y::Matrix{T}`               — data (`T_obs × n_obs`, rows = time; `NaN` = missing)
- `filtered_state::Matrix{T}`  — `aₜ|ₜ` (`T_obs × n_state`)
- `filtered_cov::Array{T,3}`   — `Pₜ|ₜ` (`n_state × n_state × T_obs`)
- `smoothed_state::Matrix{T}`  — `aₜ|T` (`T_obs × n_state`)
- `smoothed_cov::Array{T,3}`   — `Pₜ|T` (`n_state × n_state × T_obs`)
- `innovations::Matrix{T}`     — one-step prediction errors `vₜ` (`T_obs × n_obs`)
- `std_residuals::Matrix{T}`   — standardized innovations `vₜ / √Fₜ` (`T_obs × n_obs`)
- `loglik::T`                  — maximized prediction-error-decomposition log-likelihood
- `theta::Vector{T}`           — estimated hyper-parameters θ̂ (empty for fixed-matrix specs)
- `param_names::Vector{String}`— labels for `theta` (for `report()`)
- `builder::Union{Nothing,Function}` — closure `θ -> NamedTuple(Z,H,T,Q,...)` (parametric form)
- `converged::Bool`            — optimizer convergence flag
- `method::Symbol`             — `:mle` (parametric fit) / `:filter` (fixed-matrix run) / `:spec`

**Dimensions**
- `n_obs::Int`, `n_state::Int`, `T_obs::Int`
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
- `Z_tv::Union{Nothing,Array{T,3}}`: optional time-varying observation matrix (`n_obs × n_state × T_obs`) for models such as dynamic regression / TVP (`nothing` when `Z` is time-invariant).
"""
struct StateSpaceModel{T<:AbstractFloat} <: AbstractStateSpaceModel{T}
    Z::Matrix{T}
    H::Matrix{T}
    Tt::Matrix{T}
    Q::Matrix{T}
    d::Vector{T}
    c::Vector{T}
    R::Matrix{T}
    G::Union{Nothing,Matrix{T}}
    a1::Vector{T}
    P1::Matrix{T}
    init_mode::Symbol
    y::Matrix{T}
    filtered_state::Matrix{T}
    filtered_cov::Array{T,3}
    smoothed_state::Matrix{T}
    smoothed_cov::Array{T,3}
    innovations::Matrix{T}
    std_residuals::Matrix{T}
    loglik::T
    theta::Vector{T}
    param_names::Vector{String}
    builder::Union{Nothing,Function}
    converged::Bool
    method::Symbol
    n_obs::Int
    n_state::Int
    T_obs::Int
    dates::Union{Nothing,Vector{String}}
    Z_tv::Union{Nothing,Array{T,3}}
end

StateSpaceModel{T}(Z, H, Tt, Q, d, c, R, G, a1, P1, init_mode, y, filtered_state,
                   filtered_cov, smoothed_state, smoothed_cov, innovations,
                   std_residuals, loglik, theta, param_names, builder, converged,
                   method, n_obs, n_state, T_obs) where {T<:AbstractFloat} =
    StateSpaceModel{T}(Z, H, Tt, Q, d, c, R, G, a1, P1, init_mode, y, filtered_state,
                       filtered_cov, smoothed_state, smoothed_cov, innovations,
                       std_residuals, loglik, theta, param_names, builder, converged,
                       method, n_obs, n_state, T_obs, nothing, nothing)

StateSpaceModel{T}(Z, H, Tt, Q, d, c, R, G, a1, P1, init_mode, y, filtered_state,
                   filtered_cov, smoothed_state, smoothed_cov, innovations,
                   std_residuals, loglik, theta, param_names, builder, converged,
                   method, n_obs, n_state, T_obs, dates) where {T<:AbstractFloat} =
    StateSpaceModel{T}(Z, H, Tt, Q, d, c, R, G, a1, P1, init_mode, y, filtered_state,
                       filtered_cov, smoothed_state, smoothed_cov, innovations,
                       std_residuals, loglik, theta, param_names, builder, converged,
                       method, n_obs, n_state, T_obs, dates, nothing)

StateSpaceModel(Z, H, Tt, Q, d, c, R, G, a1, P1, init_mode, y, filtered_state,
                filtered_cov, smoothed_state, smoothed_cov, innovations,
                std_residuals, loglik, theta, param_names, builder, converged,
                method, n_obs, n_state, T_obs) =
    StateSpaceModel{eltype(Z)}(Z, H, Tt, Q, d, c, R, G, a1, P1, init_mode, y, filtered_state,
                               filtered_cov, smoothed_state, smoothed_cov, innovations,
                               std_residuals, loglik, theta, param_names, builder, converged,
                               method, n_obs, n_state, T_obs)

StateSpaceModel(Z, H, Tt, Q, d, c, R, G, a1, P1, init_mode, y, filtered_state,
                filtered_cov, smoothed_state, smoothed_cov, innovations,
                std_residuals, loglik, theta, param_names, builder, converged,
                method, n_obs, n_state, T_obs, dates) =
    StateSpaceModel{eltype(Z)}(Z, H, Tt, Q, d, c, R, G, a1, P1, init_mode, y, filtered_state,
                               filtered_cov, smoothed_state, smoothed_cov, innovations,
                               std_residuals, loglik, theta, param_names, builder, converged,
                               method, n_obs, n_state, T_obs, dates)

# -----------------------------------------------------------------------------
# Fixed-matrix constructor — fully specifies the system (unfitted spec).
# -----------------------------------------------------------------------------
"""
    StateSpaceModel(Z, H, T_mat, Q; d=nothing, c=nothing, R=nothing, G=nothing,
                    a1=nothing, P1=nothing, init_mode=:kappa, kappa=1e6)

Build an (unfitted) `StateSpaceModel` from fixed system matrices. `d`/`c` default to
zero vectors, `R` to the identity, `G` to `nothing` (uncorrelated state and observation
disturbances; otherwise an `r × n_obs` matrix `Cov(ηₜ, εₜ)`), and the initial `(a1, P1)`
are formed via the kernel's `_kalman_init` under `init_mode` (`:kappa` by default). Filter,
smooth, and log-likelihood-evaluate it with [`estimate_statespace`](@ref); forecast with
[`forecast`](@ref) once fitted; compute the asymptotic solution with
[`steady_state_kalman`](@ref).

`init_mode` selects the initial covariance when `a1`/`P1` are not supplied:
`:kappa` (the default) puts `kappa*I` on every state direction; `:diffuse` puts
`kappa` only on the nonstationary subspace and the stationary Lyapunov solution
elsewhere, and warns when it does so; `:stationary` solves the Lyapunov equation
(and errors if the transition is not stable). The two large-kappa modes coincide
only when every direction is nonstationary, as in a pure local level.

!!! warning "`a1` and `P1` go together"
    Supplying only one raises an `ArgumentError`. A half-specified initialization
    used to be silently discarded, which returned a different model from the one
    written -- and the quieter one, so nothing signalled the loss.
"""
function StateSpaceModel(Z::AbstractMatrix, H::AbstractMatrix,
                         T_mat::AbstractMatrix, Q::AbstractMatrix;
                         d=nothing, c=nothing, R=nothing, G=nothing,
                         a1=nothing, P1=nothing,
                         init_mode::Symbol=:kappa, kappa::Real=1e6)
    T = G === nothing ?
        float(promote_type(eltype(Z), eltype(H), eltype(T_mat), eltype(Q))) :
        float(promote_type(eltype(Z), eltype(H), eltype(T_mat), eltype(Q), eltype(G)))
    Zm = Matrix{T}(Z); Hm = Matrix{T}(H); Tm = Matrix{T}(T_mat); Qm = Matrix{T}(Q)
    n_obs, n_state = size(Zm)
    size(Hm) == (n_obs, n_obs) || throw(ArgumentError("H must be n_obs×n_obs = $((n_obs, n_obs)), got $(size(Hm))"))
    size(Tm) == (n_state, n_state) || throw(ArgumentError("T must be n_state×n_state = $((n_state, n_state)), got $(size(Tm))"))
    Rm = R === nothing ? Matrix{T}(I, n_state, size(Qm, 1)) : Matrix{T}(R)
    size(Rm, 1) == n_state || throw(ArgumentError("R must have n_state=$n_state rows, got $(size(Rm,1))"))
    size(Qm) == (size(Rm, 2), size(Rm, 2)) || throw(ArgumentError("Q must be r×r with r=size(R,2)=$(size(Rm,2)), got $(size(Qm))"))
    Gm = if G === nothing
        nothing
    else
        Gm0 = Matrix{T}(G)
        size(Gm0) == (size(Rm, 2), n_obs) ||
            throw(ArgumentError("G must be r×n_obs = $((size(Rm, 2), n_obs)), got $(size(Gm0))"))
        Gm0
    end
    dv = d === nothing ? zeros(T, n_obs) : Vector{T}(d)
    cv = c === nothing ? zeros(T, n_state) : Vector{T}(c)
    length(dv) == n_obs || throw(ArgumentError("d must have length n_obs=$n_obs"))
    length(cv) == n_state || throw(ArgumentError("c must have length n_state=$n_state"))
    RQR = Matrix{T}(Hermitian(Rm * Qm * Rm'))
    mode = init_mode
    # #512: a half-specified initialization is unambiguously a mistake. Silently
    # dropping the supplied half returns a DIFFERENT model from the one written --
    # and the quieter, more plausible-looking log-likelihood at that, so nothing
    # prompts the user to look. `_kalman_init` already refuses :explicit without
    # both; the constructor just never let it get there.
    if (a1 === nothing) != (P1 === nothing)
        given, missing_one = a1 === nothing ? ("P1", "a1") : ("a1", "P1")
        throw(ArgumentError(
            "StateSpaceModel: a1 and P1 must be supplied together (got $given without " *
            "$missing_one). Supply both for an explicit initialization, or neither to " *
            "use init_mode=:$(init_mode)."))
    end
    if a1 !== nothing && P1 !== nothing
        mode = :explicit
        a_init = Vector{T}(a1); P_init = Matrix{T}(P1)
        length(a_init) == n_state || throw(ArgumentError(
            "a1 must have length n_state=$n_state, got $(length(a_init))"))
        size(P_init) == (n_state, n_state) || throw(ArgumentError(
            "P1 must be n_state×n_state = $((n_state, n_state)), got $(size(P_init))"))
    else
        a_init, P_init = _kalman_init(mode, Tm, RQR, n_state; kappa=T(kappa))
    end
    empty3 = Array{T,3}(undef, n_state, n_state, 0)
    StateSpaceModel{T}(Zm, Hm, Tm, Qm, dv, cv, Rm, Gm, a_init, P_init, mode,
                       Matrix{T}(undef, 0, n_obs),
                       Matrix{T}(undef, 0, n_state), empty3,
                       Matrix{T}(undef, 0, n_state), empty3,
                       Matrix{T}(undef, 0, n_obs), Matrix{T}(undef, 0, n_obs),
                       T(NaN), T[], String[], nothing, false, :spec,
                       n_obs, n_state, 0)
end

# -----------------------------------------------------------------------------
# Parametric-builder constructor — carries a closure for MLE.
# -----------------------------------------------------------------------------
"""
    StateSpaceModel(build::Function, θ0::AbstractVector; init_mode=:kappa, kappa=1e6,
                    param_names=nothing)

Build an (unfitted) parametric `StateSpaceModel`. `build(θ)` must return a
`NamedTuple` with fields `Z, H, T, Q` and optional `d, c, R, G, a1, P1`. The system is
materialized at `θ0`; pass the result to [`estimate_statespace`](@ref) to maximize the
log-likelihood over θ.
"""
function StateSpaceModel(build::Function, θ0::AbstractVector;
                         init_mode::Symbol=:kappa, kappa::Real=1e6,
                         param_names=nothing)
    nt = build(collect(float(eltype(θ0)).(θ0)))
    ss0 = _ss_from_namedtuple(nt; init_mode=init_mode, kappa=kappa)
    T = eltype(ss0.Z)
    names = param_names === nothing ? ["θ$i" for i in 1:length(θ0)] : collect(String.(param_names))
    StateSpaceModel{T}(ss0.Z, ss0.H, ss0.Tt, ss0.Q, ss0.d, ss0.c, ss0.R, ss0.G, ss0.a1, ss0.P1,
                       ss0.init_mode, ss0.y, ss0.filtered_state, ss0.filtered_cov,
                       ss0.smoothed_state, ss0.smoothed_cov, ss0.innovations, ss0.std_residuals,
                       ss0.loglik, Vector{T}(θ0), names, build, false, :spec,
                       ss0.n_obs, ss0.n_state, ss0.T_obs)
end

# Materialize a StateSpaceModel spec from a builder NamedTuple.
function _ss_from_namedtuple(nt; init_mode::Symbol=:kappa, kappa::Real=1e6)
    haskey(nt, :Z) && haskey(nt, :H) && haskey(nt, :T) && haskey(nt, :Q) ||
        throw(ArgumentError("state-space builder must return a NamedTuple with fields Z, H, T, Q"))
    StateSpaceModel(nt.Z, nt.H, nt.T, nt.Q;
                    d=get(nt, :d, nothing), c=get(nt, :c, nothing), R=get(nt, :R, nothing),
                    G=get(nt, :G, nothing), a1=get(nt, :a1, nothing), P1=get(nt, :P1, nothing),
                    init_mode=init_mode, kappa=kappa)
end

# -----------------------------------------------------------------------------
# StatsAPI + accessors
# -----------------------------------------------------------------------------
StatsAPI.loglikelihood(ss::StateSpaceModel) = ss.loglik
StatsAPI.nobs(ss::StateSpaceModel) = ss.T_obs
StatsAPI.coef(ss::StateSpaceModel) = ss.theta
StatsAPI.coefnames(ss::StateSpaceModel) =
    !isempty(ss.param_names) && length(ss.param_names) == length(ss.theta) ?
    copy(ss.param_names) : String["theta_$i" for i in eachindex(ss.theta)]
StatsAPI.dof(ss::StateSpaceModel) = length(ss.theta)
StatsAPI.aic(ss::StateSpaceModel{T}) where {T} = isfinite(ss.loglik) ? -2 * ss.loglik + 2 * length(ss.theta) : T(NaN)
StatsAPI.bic(ss::StateSpaceModel{T}) where {T} =
    (isfinite(ss.loglik) && ss.T_obs > 0) ? -2 * ss.loglik + length(ss.theta) * log(T(ss.T_obs)) : T(NaN)
StatsAPI.residuals(ss::StateSpaceModel) = ss.innovations
function StatsAPI.fitted(ss::StateSpaceModel{T}) where {T}
    isfitted(ss) || return Matrix{T}(undef, 0, ss.n_obs)
    return ss.y .- ss.innovations
end
StatsAPI.predict(ss::StateSpaceModel) = fitted(ss)

"""
    StatsAPI.isfitted(ss::StateSpaceModel) -> Bool

`true` once the model carries filter/smoother output (`method != :spec`).
"""
StatsAPI.isfitted(ss::StateSpaceModel) = ss.method !== :spec && ss.T_obs > 0

# =============================================================================
# StateSpaceForecast (API-02 / #1024)
# =============================================================================

"""
    StateSpaceForecast{T<:AbstractFloat} <: AbstractForecastResult{T}

Out-of-sample `h`-step-ahead forecast returned by `forecast(ss::StateSpaceModel, h; conf_level=DEFAULT_CI_MACRO)`.

# Fields
- `mean::Matrix{T}`: point forecasts (`h × n_obs`)
- `se::Matrix{T}`: observation-forecast standard errors (`h × n_obs`)
- `ci_lower::Matrix{T}`: lower confidence band (`h × n_obs`)
- `ci_upper::Matrix{T}`: upper confidence band (`h × n_obs`)
- `state::Matrix{T}`: forecast state paths (`h × n_state`)
- `state_cov::Array{T,3}`: predictive state covariances (`n_state × n_state × h`)
- `obs_cov::Array{T,3}`: predictive observation covariances (`n_obs × n_obs × h`)
- `horizon::Int`: forecast horizon `h`
- `conf_level::T`: confidence level used for `ci_lower` / `ci_upper`
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
struct StateSpaceForecast{T<:AbstractFloat} <: AbstractForecastResult{T}
    mean::Matrix{T}
    se::Matrix{T}
    ci_lower::Matrix{T}
    ci_upper::Matrix{T}
    state::Matrix{T}
    state_cov::Array{T,3}
    obs_cov::Array{T,3}
    horizon::Int
    conf_level::T
    dates::Union{Nothing,Vector{String}}
end

StateSpaceForecast{T}(mean, se, ci_lower, ci_upper, state, state_cov, obs_cov,
                      horizon, conf_level) where {T<:AbstractFloat} =
    StateSpaceForecast{T}(mean, se, ci_lower, ci_upper, state, state_cov, obs_cov,
                          horizon, conf_level, nothing)

point_forecast(fc::StateSpaceForecast) = fc.mean
point_estimate(fc::StateSpaceForecast) = fc.mean
has_uncertainty(::StateSpaceForecast) = true
uncertainty_bounds(fc::StateSpaceForecast) = (fc.ci_lower, fc.ci_upper)
default_ci_level(fc::StateSpaceForecast) = Float64(fc.conf_level)

function Base.show(io::IO, fc::StateSpaceForecast{T}) where {T}
    n_obs = size(fc.mean, 2)
    pct = _ci_pct(fc.conf_level)
    if get(io, :compact, false)
        print(io, "StateSpaceForecast{$T}(horizon=$(fc.horizon), n_obs=$n_obs, conf=$(pct)%)")
        return nothing
    end
    data = Matrix{Any}(undef, fc.horizon, 4)
    for i in 1:fc.horizon
        data[i, 1] = i
        data[i, 2] = _fmt(fc.mean[i, 1])
        data[i, 3] = _fmt(fc.ci_lower[i, 1])
        data[i, 4] = _fmt(fc.ci_upper[i, 1])
    end
    title = n_obs == 1 ? "State-Space Forecast (h=$(fc.horizon), $(pct)% CI)" :
                         "State-Space Forecast — Series 1 of $n_obs (h=$(fc.horizon), $(pct)% CI)"
    _pretty_table(io, data;
        title = title,
        column_labels = ["Horizon", "Forecast", "$(pct)% Lower", "$(pct)% Upper"],
        alignment = [:r, :r, :r, :r])
    return nothing
end

Base.show(io::IO, ::MIME"text/plain", fc::StateSpaceForecast) = show(io, fc)
report(fc::StateSpaceForecast) = show(stdout, fc)
report(io::IO, fc::StateSpaceForecast) = show(io, fc)

# =============================================================================
# Display
# =============================================================================
function Base.show(io::IO, ss::StateSpaceModel{T}) where {T}
    if !isfitted(ss)
        print(io, "StateSpaceModel{$T} (unfitted spec: n_obs=$(ss.n_obs), n_state=$(ss.n_state))")
    else
        print(io, "StateSpaceModel{$T} ($(ss.method): T_obs=$(ss.T_obs), n_state=$(ss.n_state), loglik=$(_fmt(ss.loglik; digits=4)))")
    end
end

function Base.show(io::IO, ::MIME"text/plain", ss::StateSpaceModel{T}) where {T}
    if get(io, :compact, false)
        show(io, ss)
    else
        report(io, ss)
    end
end
