# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Prediction-error-decomposition MLE and filter/smoother driver for the public
state-space module (EV-37, #445). All filtering/smoothing is routed through the
consolidated kernel `_kalman_filter!` / `_rts_smoother` (`src/core/kalman_kernel.jl`)
— NO sixth filter is introduced here.

The exact Durbin–Koopman (2002) simulation smoother is implemented in
`src/timeseries/statespace/sim_smoother.jl` (`kalman_simulation_smoother`).
"""

# -----------------------------------------------------------------------------
# Data coercion — accept Vector / Matrix / TimeSeriesData, return T_obs × n_obs.
# -----------------------------------------------------------------------------
_ss_data(y::AbstractVector{<:Real}) = reshape(Float64.(y), :, 1)
_ss_data(y::AbstractMatrix{<:Real}) = Matrix{Float64}(y)
_ss_data(td::TimeSeriesData) = Matrix{Float64}(td.data)

# -----------------------------------------------------------------------------
# Log-likelihood-only kernel run (used inside the optimizer; zero storage alloc).
# `ykern` is n_obs × T_obs; state intercept c → kernel `b`; RQR pre-formed.
# -----------------------------------------------------------------------------
function _ss_loglik(Z::AbstractMatrix, Hobs::AbstractMatrix, Tt::AbstractMatrix, Q::AbstractMatrix,
                    d::AbstractVector, c::AbstractVector, R::AbstractMatrix,
                    a1::AbstractVector, P1::AbstractMatrix, ykern::AbstractMatrix;
                    G::Union{Nothing,AbstractMatrix}=nothing)
    S = float(promote_type(eltype(ykern), eltype(Z), eltype(Hobs), eltype(Tt), eltype(Q),
                           eltype(d), eltype(c), eltype(R), eltype(a1), eltype(P1),
                           G === nothing ? Bool : eltype(G)))
    Zm = Matrix{S}(Z)
    Hm = Matrix{S}(Hobs)
    _symmetrize!(Hm)
    Tm = Matrix{S}(Tt)
    Qm = Matrix{S}(Q)
    Rm = Matrix{S}(R)
    RQR = Matrix{S}(Rm * Qm * Rm')
    _symmetrize!(RQR)
    dvec = all(iszero, d) ? nothing : Vector{S}(d)
    cvec = all(iszero, c) ? nothing : Vector{S}(c)
    G_kern = G === nothing ? nothing : Matrix{S}(Rm * Matrix{S}(G))
    return _kalman_filter!(nothing, ykern, Zm, Tm, RQR, Hm;
                           d=dvec, b=cvec, a0=Vector{S}(a1), P0=Matrix{S}(P1),
                           predict_first=false, G=G_kern)
end

# Build system matrices from builder θ (supporting ForwardDiff.Dual without constructing
# StateSpaceModel{T<:AbstractFloat}) and evaluate its prediction-error log-likelihood.
function _ss_loglik_from_build(build::Function, θ::AbstractVector, ykern::Matrix{T};
                               init_mode::Symbol, kappa::Real) where {T<:AbstractFloat}
    nt = build(θ)
    haskey(nt, :Z) && haskey(nt, :H) && haskey(nt, :T) && haskey(nt, :Q) ||
        throw(ArgumentError("state-space builder must return a NamedTuple with fields Z, H, T, Q"))
    d_in = get(nt, :d, nothing)
    c_in = get(nt, :c, nothing)
    R_in = get(nt, :R, nothing)
    G_in = get(nt, :G, nothing)
    a1_in = get(nt, :a1, nothing)
    P1_in = get(nt, :P1, nothing)
    if (a1_in === nothing) != (P1_in === nothing)
        given, missing_one = a1_in === nothing ? ("P1", "a1") : ("a1", "P1")
        throw(ArgumentError(
            "StateSpaceModel: a1 and P1 must be supplied together (got $given without $missing_one)."))
    end
    S = float(promote_type(T, eltype(nt.Z), eltype(nt.H), eltype(nt.T), eltype(nt.Q),
                           d_in === nothing ? Bool : eltype(d_in),
                           c_in === nothing ? Bool : eltype(c_in),
                           R_in === nothing ? Bool : eltype(R_in),
                           G_in === nothing ? Bool : eltype(G_in),
                           a1_in === nothing ? Bool : eltype(a1_in),
                           P1_in === nothing ? Bool : eltype(P1_in)))
    Zm = Matrix{S}(nt.Z)
    Hm = Matrix{S}(nt.H)
    _symmetrize!(Hm)
    Tm = Matrix{S}(nt.T)
    Qm = Matrix{S}(nt.Q)
    n_obs, n_state = size(Zm)
    Rm = R_in === nothing ? Matrix{S}(I, n_state, size(Qm, 1)) : Matrix{S}(R_in)
    RQR = Matrix{S}(Rm * Qm * Rm')
    _symmetrize!(RQR)
    dvec = (d_in === nothing || all(iszero, d_in)) ? nothing : Vector{S}(d_in)
    cvec = (c_in === nothing || all(iszero, c_in)) ? nothing : Vector{S}(c_in)
    G_kern = G_in === nothing ? nothing : Matrix{S}(Rm * Matrix{S}(G_in))
    use_exact_diffuse = (a1_in === nothing && P1_in === nothing && init_mode === :diffuse)
    a_init, P_init = if a1_in !== nothing && P1_in !== nothing
        Vector{S}(a1_in), Matrix{S}(P1_in)
    elseif use_exact_diffuse
        zeros(S, n_state), zeros(S, n_state, n_state)
    else
        _kalman_init(init_mode, Tm, RQR, n_state; kappa=kappa)
    end
    return _kalman_filter!(nothing, ykern, Zm, Tm, RQR, Hm;
                           d=dvec, b=cvec, a0=a_init, P0=P_init,
                           predict_first=false, G=G_kern,
                           init_mode=(use_exact_diffuse ? :diffuse : nothing),
                           kappa=kappa)
end

# -----------------------------------------------------------------------------
# Full filter + smoother driver — populates all fit arrays for a materialized spec.
# Returns a NamedTuple consumed by the finalizers.
# -----------------------------------------------------------------------------
function _ss_filter_smooth(spec::StateSpaceModel{T}, y::Matrix{T};
                           kappa::Real=1e6) where {T<:AbstractFloat}
    n_obs, n_state = spec.n_obs, spec.n_state
    T_obs = size(y, 1)
    ykern = Matrix{T}(permutedims(y))                    # n_obs × T_obs
    RQR = Matrix{T}(Hermitian(spec.R * spec.Q * spec.R'))
    Hh  = Matrix{T}(Hermitian(spec.H))
    dvec = all(iszero, spec.d) ? nothing : spec.d
    cvec = all(iszero, spec.c) ? nothing : spec.c
    G_kern = spec.G === nothing ? nothing : Matrix{T}(spec.R * spec.G)
    store = KalmanFilterStore{T}(n_state, T_obs; innovations=true)
    if spec.Z_tv !== nothing && size(spec.Z_tv, 3) == T_obs && spec.G === nothing
        ll = _tvz_kalman_filter!(store, ykern, spec.Z_tv, spec.Tt, RQR, Hh;
                                 d=dvec, b=cvec, a0=spec.a1, P0=spec.P1,
                                 predict_first=false)
    else
        use_exact_diffuse = (spec.init_mode === :diffuse)
        ll = _kalman_filter!(store, ykern, spec.Z, spec.Tt, RQR, Hh;
                             d=dvec, b=cvec, a0=spec.a1, P0=spec.P1,
                             predict_first=false, G=G_kern,
                             init_mode=(use_exact_diffuse ? :diffuse : nothing),
                             kappa=kappa)
    end
    a_smooth, P_smooth, _ = _rts_smoother(store, spec.Tt; G=G_kern, y=ykern)

    filtered_state = Matrix{T}(permutedims(store.a_filt))   # T_obs × n_state
    smoothed_state = Matrix{T}(permutedims(a_smooth))
    filtered_cov = copy(store.P_filt)
    smoothed_cov = copy(P_smooth)

    innov = fill(T(NaN), T_obs, n_obs)
    stdres = fill(T(NaN), T_obs, n_obs)
    for t in 1:T_obs
        (store.v === nothing || !isassigned(store.v, t)) && continue
        v = store.v[t]; F = store.F[t]
        obs_idx = findall(!isnan, @view(y[t, :]))
        isempty(obs_idx) && continue
        length(v) == length(obs_idx) || continue
        innov[t, obs_idx] = v
        if length(obs_idx) == 1
            f = F[1, 1]
            stdres[t, obs_idx[1]] = f > 0 ? v[1] / sqrt(f) : T(NaN)
        else
            L = safe_cholesky(Hermitian(Matrix{T}(F)))
            stdres[t, obs_idx] = L \ v
        end
    end
    return (loglik=ll, filtered_state=filtered_state, filtered_cov=filtered_cov,
            smoothed_state=smoothed_state, smoothed_cov=smoothed_cov,
            innovations=innov, std_residuals=stdres)
end

# Assemble a fitted StateSpaceModel from a spec + fit NamedTuple.
function _ss_assemble(spec::StateSpaceModel{T}, y::Matrix{T}, fit, θ::Vector{T},
                      names::Vector{String}, builder, converged::Bool,
                      method::Symbol;
                      dates::Union{Nothing,Vector{String}}=nothing,
                      Z_tv::Union{Nothing,Array{T,3}}=spec.Z_tv) where {T<:AbstractFloat}
    StateSpaceModel{T}(spec.Z, spec.H, spec.Tt, spec.Q, spec.d, spec.c, spec.R, spec.G,
                       spec.a1, spec.P1, spec.init_mode, y,
                       fit.filtered_state, fit.filtered_cov,
                       fit.smoothed_state, fit.smoothed_cov,
                       fit.innovations, fit.std_residuals, fit.loglik,
                       θ, names, builder, converged, method,
                       spec.n_obs, spec.n_state, size(y, 1), dates, Z_tv)
end

function _ss_extract_dates(y, dates::Union{Nothing,AbstractVector}, T_obs::Int)
    if dates !== nothing
        return _coerce_model_dates(dates; len=T_obs)
    elseif y isa TimeSeriesData
        !isempty(y.dates) && return String[_format_date(x, y.frequency) for x in y.dates]
        if !isempty(y.time_index) && all(v -> 1000 <= v <= 3000, y.time_index)
            return String[string(v) for v in y.time_index]
        end
    end
    return nothing
end

# =============================================================================
# estimate_statespace — public MLE / filter entry points
# =============================================================================
"""
    estimate_statespace(y, build::Function, θ0::AbstractVector; init_mode=:kappa,
                        kappa=1e6, param_names=nothing, theta_transform=identity,
                        display_names=nothing, max_iter=1000, tol=nothing) -> StateSpaceModel

Maximize the prediction-error-decomposition log-likelihood of the parametric
state-space model `build(θ)` over θ via L-BFGS, then filter and RTS-smooth at θ̂.
`build(θ)` must return a `NamedTuple` with `Z, H, T, Q` (and optional `d, c, R, a1, P1`);
it is responsible for enforcing the positivity of variance blocks (typically by
exponentiating log-variance parameters).

`theta_transform`/`display_names` control how θ̂ is presented in `report()` (e.g. the
convenience wrappers pass `exp` to show natural variances). `y` may be an
`AbstractVector`, an `AbstractMatrix` (`T_obs × n_obs`), or a `TimeSeriesData`.

    estimate_statespace(y, ss::StateSpaceModel) -> StateSpaceModel

Filter and smooth a fixed-matrix spec (no optimization); `loglik` is the evaluated
prediction-error-decomposition log-likelihood.

# Keyword Arguments
- `init_mode::Symbol=:kappa`: State initialization mode (`:kappa`, `:diffuse`, `:stationary`, or `:explicit`).
- `kappa::Real=1e6`: Diffuse variance scale used when `init_mode=:kappa`.
- `param_names=nothing`: Optional parameter labels for `theta`.
- `theta_transform=identity`: Transformation applied to `θ̂` before display in `report()`.
- `theta_inverse=nothing`: Optional inverse transformation mapping display-space parameters back to unconstrained `θ` for numerical Jacobian/delta-method standard errors (`nothing` uses finite differences of `theta_transform`).
- `display_names=nothing`: Optional display labels overriding `param_names` in `report()`.
- `max_iter::Int=1000`: Maximum L-BFGS optimization iterations.
- `tol::Union{Nothing,Real}=nothing`: Gradient convergence tolerance (`nothing` uses `default_abstol(T)`).
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
function estimate_statespace(y, build::Function, θ0::AbstractVector;
                             init_mode::Symbol=:kappa, kappa::Real=1e6,
                             param_names=nothing, theta_transform=identity,
                             theta_inverse=nothing,
                             display_names=nothing, max_iter::Int=1000,
                             tol::Union{Nothing,Real}=nothing,
                             dates::Union{Nothing,AbstractVector}=nothing)
    ydat = _ss_data(y)
    any(isinf, ydat) && throw(DataValidationError(
        "estimate_statespace: y contains Inf/-Inf values; remove or replace non-finite entries (NaN is permitted for missing observations)."))
    dts = _ss_extract_dates(y, dates, size(ydat, 1))
    T = eltype(ydat)
    tol_T = tol === nothing ? default_abstol(T) : T(tol)
    ykern = Matrix{T}(permutedims(ydat))
    θ0v = collect(T.(θ0))
    nll = θ -> -_ss_loglik_from_build(build, θ, ykern; init_mode=init_mode, kappa=kappa)
    res = _suppress_warnings() do
        _minimize_unconstrained(nll, θ0v;
            method=:lbfgs, ad=:auto, iterations=max_iter, g_tol=tol_T)
    end
    θ̂ = res.minimizer
    converged = res.converged
    spec = _ss_from_namedtuple(build(θ̂); init_mode=init_mode, kappa=kappa)
    fit = _ss_filter_smooth(spec, ydat; kappa=kappa)
    θ_disp = Vector{T}(theta_transform(θ̂))
    stored_builder = if theta_transform === identity
        build
    elseif theta_inverse !== nothing
        θ -> build(theta_inverse(θ))
    else
        nothing
    end
    names = display_names !== nothing ? collect(String.(display_names)) :
            (param_names !== nothing ? collect(String.(param_names)) :
             ["θ$i" for i in 1:length(θ̂)])
    converged || _warn_nonconvergence("estimate_statespace", res.iterations, max_iter;
                                      metric=res.minimum)
    return _ss_assemble(spec, ydat, fit, θ_disp, names, stored_builder, converged, :mle; dates=dts)
end

function estimate_statespace(y, ss::StateSpaceModel;
                             dates::Union{Nothing,AbstractVector}=nothing)
    ydat = _ss_data(y)
    any(isinf, ydat) && throw(DataValidationError(
        "estimate_statespace: y contains Inf/-Inf values; remove or replace non-finite entries (NaN is permitted for missing observations)."))
    dts = _ss_extract_dates(y, dates, size(ydat, 1))
    T = eltype(ss.Z)
    ydat = Matrix{T}(ydat)
    fit = _ss_filter_smooth(ss, ydat)
    return _ss_assemble(ss, ydat, fit, ss.theta, ss.param_names, ss.builder, true, :filter;
                        dates=something(dts, ss.dates, Some(nothing)))
end

# =============================================================================
# Convenience wrappers
# =============================================================================
"""
    estimate_local_level(y; init_mode=:kappa, kappa=1e6) -> StateSpaceModel

Fit the local-level (random-walk-plus-noise) model

    yₜ = μₜ + εₜ,   εₜ ~ N(0, σ²_ε);   μₜ₊₁ = μₜ + ηₜ,   ηₜ ~ N(0, σ²_η)

by prediction-error-decomposition MLE. `report()` displays σ̂²_ε and σ̂²_η. For the Nile
series (`load_example(:nile)`) this recovers σ̂²_ε ≈ 15099, σ̂²_η ≈ 1469.1
(Durbin & Koopman 2012, §2).

# Keyword Arguments
- `init_mode::Symbol=:kappa`: State initialization mode (`:kappa`, `:diffuse`, `:stationary`, or `:explicit`).
- `kappa::Real=1e6`: Diffuse variance scale used when `init_mode=:kappa`.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
function estimate_local_level(y; init_mode::Symbol=:kappa, kappa::Real=1e6,
                              dates::Union{Nothing,AbstractVector}=nothing)
    ydat = _ss_data(y)
    size(ydat, 2) == 1 || throw(ArgumentError(
        "estimate_local_level requires a univariate series (got $(size(ydat, 2)) columns)"))
    any(isinf, ydat) && throw(DataValidationError(
        "estimate_local_level: y contains Inf/-Inf values (NaN is permitted for missing observations)."))
    y_valid = vec(ydat[.!isnan.(ydat[:, 1]), 1])
    length(y_valid) >= 2 || throw(DataValidationError(
        "estimate_local_level requires at least 2 non-NaN observations (got $(length(y_valid)))."))
    v0 = max(var(y_valid), 1.0)
    build = θ -> (Z=reshape([1.0], 1, 1), H=reshape([exp(θ[1])], 1, 1),
                  T=reshape([1.0], 1, 1), Q=reshape([exp(θ[2])], 1, 1))
    θ0 = [log(v0 / 2), log(v0 / 2)]
    dts = _ss_extract_dates(y, dates, size(ydat, 1))
    return estimate_statespace(ydat, build, θ0; init_mode=init_mode, kappa=kappa,
                               theta_transform=(θ -> exp.(θ)),
                               theta_inverse=(θ -> log.(θ)),
                               display_names=["σ²_ε", "σ²_η"],
                               dates=dts)
end

"""
    estimate_local_linear_trend(y; init_mode=:kappa, kappa=1e6) -> StateSpaceModel

Fit the local-linear-trend (integrated random walk with drift) structural model

    yₜ = μₜ + εₜ;   μₜ₊₁ = μₜ + βₜ + ξₜ;   βₜ₊₁ = βₜ + ζₜ

with `εₜ ~ N(0,σ²_ε)`, `ξₜ ~ N(0,σ²_ξ)` (level), `ζₜ ~ N(0,σ²_ζ)` (slope). `report()`
displays σ̂²_ε, σ̂²_ξ, σ̂²_ζ. The state is `[μₜ, βₜ]`.

# Keyword Arguments
- `init_mode::Symbol=:kappa`: State initialization mode (`:kappa`, `:diffuse`, `:stationary`, or `:explicit`).
- `kappa::Real=1e6`: Diffuse variance scale used when `init_mode=:kappa`.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
function estimate_local_linear_trend(y; init_mode::Symbol=:kappa, kappa::Real=1e6,
                                     dates::Union{Nothing,AbstractVector}=nothing)
    ydat = _ss_data(y)
    size(ydat, 2) == 1 || throw(ArgumentError(
        "estimate_local_linear_trend requires a univariate series (got $(size(ydat, 2)) columns)"))
    any(isinf, ydat) && throw(DataValidationError(
        "estimate_local_linear_trend: y contains Inf/-Inf values (NaN is permitted for missing observations)."))
    y_valid = vec(ydat[.!isnan.(ydat[:, 1]), 1])
    length(y_valid) >= 2 || throw(DataValidationError(
        "estimate_local_linear_trend requires at least 2 non-NaN observations (got $(length(y_valid)))."))
    v0 = max(var(y_valid), 1.0)
    build = θ -> (Z=[1.0 0.0], H=reshape([exp(θ[1])], 1, 1),
                  T=[1.0 1.0; 0.0 1.0],
                  Q=[exp(θ[2]) 0.0; 0.0 exp(θ[3])],
                  R=[1.0 0.0; 0.0 1.0])
    θ0 = [log(v0 / 2), log(v0 / 10), log(v0 / 100)]
    dts = _ss_extract_dates(y, dates, size(ydat, 1))
    return estimate_statespace(ydat, build, θ0; init_mode=init_mode, kappa=kappa,
                               theta_transform=(θ -> exp.(θ)),
                               theta_inverse=(θ -> log.(θ)),
                               display_names=["σ²_ε", "σ²_ξ", "σ²_ζ"],
                               dates=dts)
end

# -----------------------------------------------------------------------------
# Basic Structural Model (Harvey 1989) helpers & public estimator
# -----------------------------------------------------------------------------
function _bsm_infer_period(y, s::Union{Nothing,Int})
    if s !== nothing
        s >= 2 || throw(ArgumentError(
            "estimate_basic_structural: seasonal period s must be >= 2, got $s"))
        return s
    end
    if y isa TimeSeriesData
        f = frequency(y)
        f === Monthly && return 12
        f === Quarterly && return 4
        f === SemiAnnual && return 2
        throw(ArgumentError(
            "estimate_basic_structural: cannot infer seasonal period s for frequency $f; pass s >= 2 explicitly."))
    end
    throw(ArgumentError(
        "estimate_basic_structural: seasonal period s must be supplied for non-TimeSeriesData input (e.g. s=4 or s=12)."))
end

function _bsm_matrices(θ::AbstractVector, s::Int, seasonal::Symbol)
    S = float(eltype(θ))
    m = s + 1
    Z = zeros(S, 1, m)
    Z[1, 1] = one(S)
    Z[1, 3] = one(S)
    H = fill(exp(θ[1]), 1, 1)
    Tm = zeros(S, m, m)
    Tm[1, 1] = one(S)
    Tm[1, 2] = one(S)
    Tm[2, 2] = one(S)
    if seasonal === :dummy
        for j in 3:m
            Tm[3, j] = -one(S)
        end
        for j in 4:m
            Tm[j, j - 1] = one(S)
        end
        Rm = zeros(S, m, 3)
        Rm[1, 1] = one(S)
        Rm[2, 2] = one(S)
        Rm[3, 3] = one(S)
        Q = Matrix{S}(Diagonal([exp(θ[2]), exp(θ[3]), exp(θ[4])]))
        return (Z=Z, H=H, T=Tm, Q=Q, R=Rm)
    end
    idx = 3
    n_harm = div(s, 2)
    for j in 1:n_harm
        λ = S(2 * π * j / s)
        if s % 2 == 0 && j == n_harm
            Tm[idx, idx] = -one(S)
            Z[1, idx] = one(S)
            idx += 1
        else
            c_λ = cos(λ)
            s_λ = sin(λ)
            Tm[idx, idx] = c_λ
            Tm[idx, idx + 1] = s_λ
            Tm[idx + 1, idx] = -s_λ
            Tm[idx + 1, idx + 1] = c_λ
            Z[1, idx] = one(S)
            idx += 2
        end
    end
    qdiag = fill(exp(θ[4]), m)
    qdiag[1] = exp(θ[2])
    qdiag[2] = exp(θ[3])
    Q = Matrix{S}(Diagonal(qdiag))
    Rm = Matrix{S}(I, m, m)
    return (Z=Z, H=H, T=Tm, Q=Q, R=Rm)
end

"""
    estimate_basic_structural(y; s=nothing, seasonal=:dummy, init_mode=:kappa,
                              kappa=1e6, max_iter=1000, tol=nothing, dates=nothing) -> StateSpaceModel

Fit Harvey's (1989) Basic Structural Model (local linear trend plus seasonal state block)
by prediction-error-decomposition MLE via the Kalman filter and RTS smoother:

    yₜ = μₜ + γₜ + εₜ,       εₜ ~ N(0, σ²_ε)
    μₜ₊₁ = μₜ + βₜ + ξₜ,     ξₜ ~ N(0, σ²_ξ)
    βₜ₊₁ = βₜ + ζₜ,          ζₜ ~ N(0, σ²_ζ)

where `γₜ` is an `(s - 1)`-state seasonal component of period `s` using either the
dummy-variable specification (`seasonal=:dummy`, `γₜ₊₁ = -∑ⱼ γₜ₊₁₋ⱼ + ωₜ`) or the
trigonometric harmonic specification (`seasonal=:trigonometric`). Missing (`NaN`)
observations at leading, interior, or trailing positions are handled natively by the
Kalman likelihood.

# Arguments
- `y`: univariate `AbstractVector`, single-column `AbstractMatrix`, or `TimeSeriesData`.

# Keyword Arguments
- `s::Union{Nothing,Int}=nothing`: seasonal period (`>= 2`). When `nothing`, inferred from `TimeSeriesData` frequency (`Monthly => 12`, `Quarterly => 4`, `SemiAnnual => 2`).
- `seasonal::Symbol=:dummy`: seasonal state specification (`:dummy` or `:trigonometric`).
- `init_mode::Symbol=:kappa`: state initialization mode (`:kappa`, `:diffuse`, or `:explicit`).
- `kappa::Real=1e6`: diffuse variance scale used when `init_mode=:kappa`.
- `max_iter::Int=1000`: maximum L-BFGS optimization iterations.
- `tol::Union{Nothing,Real}=nothing`: gradient convergence tolerance (`nothing` uses `default_abstol(T)`).
- `dates::Union{Nothing,AbstractVector}=nothing`: optional calendar date labels aligned to the sample.

# Returns
Fitted [`StateSpaceModel`](@ref) with state dimension `s + 1` (`[μₜ, βₜ, γₜ, …]`) and
`theta = [σ̂²_ε, σ̂²_ξ, σ̂²_ζ, σ̂²_ω]`.

# References
- Harvey, A. C. (1989). *Forecasting, Structural Time Series Models and the Kalman Filter*. Cambridge University Press.
- Durbin, J., & Koopman, S. J. (2012). *Time Series Analysis by State Space Methods* (2nd ed.). Oxford University Press.
"""
function estimate_basic_structural(y; s::Union{Nothing,Int}=nothing,
                                   seasonal::Symbol=:dummy,
                                   init_mode::Symbol=:kappa,
                                   kappa::Real=1e6,
                                   max_iter::Int=1000,
                                   tol::Union{Nothing,Real}=nothing,
                                   dates::Union{Nothing,AbstractVector}=nothing)
    seasonal ∈ (:dummy, :trigonometric) || throw(ArgumentError(
        "estimate_basic_structural: seasonal must be :dummy or :trigonometric, got :$seasonal"))
    ydat = _ss_data(y)
    size(ydat, 2) == 1 || throw(ArgumentError(
        "estimate_basic_structural requires a univariate series (got $(size(ydat, 2)) columns)"))
    any(isinf, ydat) && throw(DataValidationError(
        "estimate_basic_structural: y contains Inf/-Inf values (NaN is permitted for missing observations)."))
    s_eff = _bsm_infer_period(y, s)
    y_valid = vec(ydat[.!isnan.(ydat[:, 1]), 1])
    length(y_valid) >= s_eff + 1 || throw(DataValidationError(
        "estimate_basic_structural requires at least s + 1 = $(s_eff + 1) non-NaN observations (got $(length(y_valid)))."))
    v_raw = var(y_valid)
    v0 = (isfinite(v_raw) && v_raw > zero(v_raw)) ? v_raw : 1.0
    θ0 = [log(v0 / 2), log(v0 / 10), log(v0 / 100), log(v0 / 10)]
    build = θ -> _bsm_matrices(θ, s_eff, seasonal)
    dts = _ss_extract_dates(y, dates, size(ydat, 1))
    return estimate_statespace(ydat, build, θ0;
                               init_mode=init_mode, kappa=kappa,
                               theta_transform=(θ -> exp.(θ)),
                               theta_inverse=(θ -> log.(θ)),
                               display_names=["σ²_ε", "σ²_ξ", "σ²_ζ", "σ²_ω"],
                               max_iter=max_iter, tol=tol, dates=dts)
end

"""
    estimate_tvp_reg(y, X; include_intercept=true, init_mode=:kappa, kappa=1e6,
                     max_iter=1000, tol=default_abstol(Float64)) -> StateSpaceModel

Time-varying-parameter regression with random-walk coefficients:

    yₜ = Xₜ βₜ + εₜ,   εₜ ~ N(0, σ²_ε);   βₜ₊₁ = βₜ + ηₜ,   ηₜ ~ N(0, diag(σ²_η))

The observation matrix `Zₜ = Xₜ` is time-varying, so this uses a per-period observation
row; the coefficient path `βₜ` is recovered as the smoothed state. When
`include_intercept=true` a leading column of ones is prepended to `X`. Hyper-parameters
(`σ²_ε` and the diagonal `σ²_η` per coefficient) are estimated by MLE; `report()` displays
them. The smoothed coefficient paths are in `smoothed_state` (columns follow `X`'s columns).

# Keyword Arguments
- `include_intercept::Bool=true`: Prepend a column of ones to `X` for a time-varying intercept.
- `init_mode::Symbol=:kappa`: State initialization mode (`:kappa`, `:diffuse`, `:stationary`, or `:explicit`).
- `kappa::Real=1e6`: Diffuse variance scale used when `init_mode=:kappa`.
- `max_iter::Int=1000`: Maximum L-BFGS optimization iterations.
- `tol::Real=default_abstol(Float64)`: Gradient convergence tolerance.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
function estimate_tvp_reg(y, X::AbstractMatrix; include_intercept::Bool=true,
                          init_mode::Symbol=:kappa, kappa::Real=1e6,
                          max_iter::Int=1000, tol::Real=default_abstol(Float64),
                          dates::Union{Nothing,AbstractVector}=nothing)
    ydat = _ss_data(y)
    size(ydat, 2) == 1 || throw(ArgumentError("estimate_tvp_reg requires a univariate y"))
    any(isinf, ydat) && throw(DataValidationError(
        "estimate_tvp_reg: y contains Inf/-Inf values (NaN is permitted for missing observations)."))
    Tn = size(ydat, 1)
    Xm = Matrix{Float64}(X)
    _validate_data(Xm, "X")
    size(Xm, 1) == Tn || throw(ArgumentError("X must have the same number of rows as y ($Tn)"))
    Xf = include_intercept ? hcat(ones(Float64, Tn), Xm) : Xm
    k = size(Xf, 2)
    Tt = Matrix{Float64}(I, k, k)
    Rr = Matrix{Float64}(I, k, k)

    # Validate init_mode upfront (note: :stationary is invalid for random-walk T = I)
    _kalman_init(init_mode, Tt, Matrix{Float64}(I, k, k), k; kappa=kappa)

    # Filter out NaN observations when seeding initial variance (supports arbitrary missing y_t)
    y_col = vec(ydat[:, 1])
    y_valid = y_col[.!isnan.(y_col)]
    isempty(y_valid) && throw(DataValidationError("estimate_tvp_reg: y contains no non-NaN observations"))
    v0 = max(length(y_valid) > 1 ? var(y_valid) : 1.0, 1.0)
    θ0 = vcat(log(v0), fill(log(v0 / (100 * k)), k))   # [log σ²_ε, log σ²_η(1..k)]

    ll_of = θ -> _tvp_loglik(y_col, Xf, θ, Tt, Rr; init_mode=init_mode, kappa=kappa)
    nll = θ -> -ll_of(θ)
    res = _suppress_warnings() do
        _minimize_unconstrained(nll, θ0;
            method=:lbfgs, ad=:auto, iterations=max_iter, g_tol=tol)
    end
    θ̂ = res.minimizer
    converged = res.converged

    fit = _tvp_filter_smooth(y_col, Xf, θ̂, Tt, Rr; init_mode=init_mode, kappa=kappa)
    Hh = reshape([exp(θ̂[1])], 1, 1)
    Qq = Matrix(Diagonal(exp.(θ̂[2:end])))
    # Store most recent covariate row X[end:end, :] in Z for forecast(ss, h) and full Z_t path in Z_tv
    Z_tv = Array{Float64,3}(undef, 1, k, Tn)
    @inbounds for t in 1:Tn, j in 1:k
        Z_tv[1, j, t] = Xf[t, j]
    end
    spec = StateSpaceModel(Xf[end:end, :], Hh, Tt, Qq; R=Rr, init_mode=init_mode, kappa=kappa)
    θ_disp = exp.(θ̂)
    names = vcat("σ²_ε", ["σ²_η[$(j)]" for j in 1:k])
    converged || _warn_nonconvergence("estimate_tvp_reg", res.iterations, max_iter;
                                      metric=res.minimum)
    dts = _ss_extract_dates(y, dates, Tn)
    return _ss_assemble(spec, ydat, fit, θ_disp, names, nothing, converged, :mle; dates=dts, Z_tv=Z_tv)
end

# Time-varying-Z Kalman: type-generic in θ (supporting ForwardDiff.Dual for exact AD)
# with pre-allocated buffers and O(k^2) exact Joseph covariance updates.
function _tvp_loglik(y::AbstractVector{T}, X::Matrix{T}, θ::AbstractVector{S},
                     Tt::Matrix{T}, R::Matrix{T};
                     init_mode::Symbol=:kappa, kappa::Real=1e6) where {T<:AbstractFloat,S<:Real}
    W = promote_type(T, float(S))
    k = size(X, 2)
    H = exp(W(θ[1]))
    Qd = Vector{W}(undef, k)
    @inbounds for j in 1:k
        Qd[j] = exp(W(θ[j + 1]))
    end
    Tm = Matrix{W}(Tt)
    Rm = Matrix{W}(R)
    RQR = Matrix{W}(Rm * Diagonal(Qd) * Rm')
    _symmetrize!(RQR)
    a1_init, P1_init = _suppress_warnings() do
        _kalman_init(init_mode, Tm, RQR, k; kappa=W(kappa))
    end
    a = Vector{W}(a1_init)
    a_pred = Vector{W}(undef, k)
    P = Matrix{W}(P1_init)
    P_pred = Matrix{W}(undef, k, k)
    P_tmp = Matrix{W}(undef, k, k)
    PZ = Vector{W}(undef, k)
    Kk = Vector{W}(undef, k)
    w_vec = Vector{W}(undef, k)
    Zt_vec = Vector{W}(undef, k)
    ll = zero(W)
    log2pi = W(log(2π))
    eps_W = W(_kalman_eps(W))
    for t in 1:length(y)
        if t == 1
            copyto!(a_pred, a)
            copyto!(P_pred, P)
            _symmetrize!(P_pred)
        else
            mul!(a_pred, Tm, a)
            mul!(P_tmp, Tm, P)
            mul!(P_pred, P_tmp, Tm')
            @inbounds for i in eachindex(P_pred, RQR)
                P_pred[i] += RQR[i]
            end
            _symmetrize!(P_pred)
        end
        yt = @inbounds y[t]
        if isnan(yt)
            copyto!(a, a_pred)
            copyto!(P, P_pred)
            continue
        end
        @inbounds for j in 1:k
            Zt_vec[j] = W(X[t, j])
        end
        mul!(PZ, P_pred, Zt_vec)
        f = dot(Zt_vec, PZ) + H
        f = f > zero(W) ? f : eps_W
        inv_f = one(W) / f
        v = W(yt) - dot(Zt_vec, a_pred)
        @inbounds for j in 1:k
            Kk[j] = PZ[j] * inv_f
            a[j] = a_pred[j] + Kk[j] * v
        end
        # O(k^2) exact Joseph update
        copyto!(P, P_pred)
        @inbounds for j in 1:k, i in 1:k
            P[i, j] -= Kk[i] * PZ[j]
        end
        mul!(w_vec, P, Zt_vec)
        @inbounds for j in 1:k
            kj = Kk[j]
            wj = w_vec[j]
            for i in 1:j
                val = P[i, j] - W(0.5) * (w_vec[i] * kj + Kk[i] * wj) + H * Kk[i] * kj
                P[i, j] = val
                P[j, i] = val
            end
        end
        ll += -W(0.5) * (log2pi + log(f) + (v * v) * inv_f)
    end
    return ll
end

function _tvp_filter_smooth(y::AbstractVector{T}, X::Matrix{T}, θ::AbstractVector,
                            Tt::Matrix{T}, R::Matrix{T};
                            init_mode::Symbol=:kappa, kappa::Real=1e6) where {T<:AbstractFloat}
    k = size(X, 2); n = length(y)
    H = exp(T(θ[1]))
    Qd = exp.(T.(θ[2:end]))
    RQR = Matrix{T}(R * Diagonal(Qd) * R')
    a_pred = zeros(T, k, n); P_pred = zeros(T, k, k, n)
    a_filt = zeros(T, k, n); P_filt = zeros(T, k, k, n)
    innov = fill(T(NaN), n, 1); stdres = fill(T(NaN), n, 1)
    a1_init, P1_init = _suppress_warnings() do
        _kalman_init(init_mode, Tt, RQR, k; kappa=T(kappa))
    end
    a = Vector{T}(a1_init); P = Matrix{T}(P1_init)
    ll = zero(T); log2pi = T(log(2π))
    @inbounds for t in 1:n
        if t == 1
            ap = copy(a); Pp = (P + P') / 2
        else
            ap = Tt * a; Pp = Tt * P * Tt' + RQR; Pp = (Pp + Pp') / 2
        end
        a_pred[:, t] = ap; P_pred[:, :, t] = Pp
        yt = y[t]
        if isnan(yt)
            a = ap; P = Pp
        else
            Zt = @view X[t, :]
            PZ = Pp * Zt; f = dot(Zt, PZ) + H; f = f > 0 ? f : eps(T)
            v = yt - dot(Zt, ap); Kk = PZ ./ f
            a = ap + Kk * v; IKH = I - Kk * Zt'
            P = IKH * Pp * IKH' + H * (Kk * Kk'); P = (P + P') / 2
            ll += -T(0.5) * (log2pi + log(f) + v^2 / f)
            innov[t, 1] = v; stdres[t, 1] = v / sqrt(f)
        end
        a_filt[:, t] = a; P_filt[:, :, t] = P
    end
    # RTS smoother (time-invariant Tt)
    a_sm = copy(a_filt); P_sm = copy(P_filt)
    @inbounds for t in (n-1):-1:1
        Jt = _rts_smoother_gain(Matrix{T}(P_filt[:, :, t]), Tt, P_pred[:, :, t+1])
        a_sm[:, t] = a_filt[:, t] + Jt * (a_sm[:, t+1] - a_pred[:, t+1])
        Ps = P_filt[:, :, t] + Jt * (P_sm[:, :, t+1] - P_pred[:, :, t+1]) * Jt'
        P_sm[:, :, t] = (Ps + Ps') / 2
    end
    return (loglik=ll, filtered_state=Matrix{T}(permutedims(a_filt)), filtered_cov=P_filt,
            smoothed_state=Matrix{T}(permutedims(a_sm)), smoothed_cov=P_sm,
            innovations=innov, std_residuals=stdres)
end
