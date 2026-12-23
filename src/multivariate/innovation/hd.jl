# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Historical Decomposition for frequentist and Bayesian VAR models.

Decomposes observed variable movements into contributions from individual structural shocks.
Theory: y_t = Σ_{s=0}^{t-1} Θ_s ε_{t-s} + initial_conditions
where Θ_s = Φ_s * P (structural MA coefficients) and P = L * Q (impact matrix).
"""


# =============================================================================
# Abstract Type
# =============================================================================

"""
    AbstractHistoricalDecomposition <: AbstractAnalysisResult

Abstract supertype for frequentist and Bayesian historical decomposition results.

Concrete subtypes store shock-by-shock historical contributions, initial condition components,
actual observed series, and metadata for verification and reporting.

# See Also
[`HistoricalDecomposition`](@ref), [`BayesianHistoricalDecomposition`](@ref), [`historical_decomposition`](@ref)
"""
abstract type AbstractHistoricalDecomposition <: AbstractAnalysisResult end

# =============================================================================
# Result Types
# =============================================================================

"""
    HistoricalDecomposition{T} <: AbstractHistoricalDecomposition

Frequentist historical decomposition result separating each observed series into
structural shock contributions and initial-condition dynamics.

# Fields
- `contributions::Array{T,3}`: Shock contributions (`T_eff × n_vars × n_shocks`).
- `initial_conditions::Matrix{T}`: Initial condition component (`T_eff × n_vars`).
- `actual::Matrix{T}`: Actual observed data values (`T_eff × n_vars`).
- `shocks::Matrix{T}`: Identified structural shocks (`T_eff × n_shocks`).
- `T_eff::Int`: Effective number of time periods.
- `variables::Vector{String}`: Variable names.
- `shock_names::Vector{String}`: Structural shock names.
- `method::Symbol`: Identification method used.
- `n_effective::Int`: Accepted rotations used for a set-ID summary (`method=:sign`/`:narrative`); `0` for point-ID methods.
- `dates::Union{Nothing,Vector{String}}=nothing`: Optional observation date labels (also accepted as a keyword argument in the convenience constructor).
"""
struct HistoricalDecomposition{T<:AbstractFloat} <: AbstractHistoricalDecomposition
    contributions::Array{T,3}      # T_eff × n_vars × n_shocks
    initial_conditions::Matrix{T}  # T_eff × n_vars
    actual::Matrix{T}              # T_eff × n_vars
    shocks::Matrix{T}              # T_eff × n_shocks
    T_eff::Int
    variables::Vector{String}
    shock_names::Vector{String}
    method::Symbol
    n_effective::Int
    dates::Union{Nothing,Vector{String}}
end

HistoricalDecomposition{T}(contributions, initial_conditions, actual, shocks, T_eff,
        variables, shock_names, method; n_effective::Int=0, dates=nothing) where {T} =
    HistoricalDecomposition{T}(contributions, initial_conditions, actual, shocks, T_eff,
        variables, shock_names, method, n_effective, dates)

"""
    BayesianHistoricalDecomposition{T} <: AbstractHistoricalDecomposition

Bayesian historical decomposition with posterior quantiles and point estimates across draws.

# Fields
- `quantiles::Array{T,4}`: Contribution quantiles (`T_eff × n_vars × n_shocks × n_quantiles`).
- `point_estimate::Array{T,3}`: Posterior point-estimate contributions (`T_eff × n_vars × n_shocks`).
- `initial_quantiles::Array{T,3}`: Initial condition quantiles (`T_eff × n_vars × n_quantiles`).
- `initial_point_estimate::Matrix{T}`: Posterior point-estimate initial conditions (`T_eff × n_vars`).
- `shocks_point_estimate::Matrix{T}`: Posterior point-estimate structural shocks (`T_eff × n_shocks`).
- `actual::Matrix{T}`: Actual observed data values (`T_eff × n_vars`).
- `T_eff::Int`: Effective number of time periods.
- `variables::Vector{String}`: Variable names.
- `shock_names::Vector{String}`: Structural shock names.
- `quantile_levels::Vector{T}`: Quantile levels (e.g., `[0.16, 0.5, 0.84]`).
- `method::Symbol`: Identification method used.
- `n_requested::Int`: Number of posterior or rotation draws requested.
- `n_effective::Int`: Number of usable draws retained after stationarity and identification filtering.
- `n_failed::Int`: Number of dropped draws.
- `dates::Union{Nothing,Vector{String}}=nothing`: Optional observation date labels (also accepted as a keyword argument in the convenience constructor).
- `manifest::Union{ReproManifest,Nothing}=nothing`: Optional reproducibility manifest (also accepted as a keyword argument in the convenience constructor).
"""
struct BayesianHistoricalDecomposition{T<:AbstractFloat} <: AbstractHistoricalDecomposition
    quantiles::Array{T,4}           # T_eff × n_vars × n_shocks × n_quantiles
    point_estimate::Array{T,3}                # T_eff × n_vars × n_shocks
    initial_quantiles::Array{T,3}   # T_eff × n_vars × n_quantiles
    initial_point_estimate::Matrix{T}         # T_eff × n_vars
    shocks_point_estimate::Matrix{T}          # T_eff × n_shocks
    actual::Matrix{T}               # T_eff × n_vars
    T_eff::Int
    variables::Vector{String}
    shock_names::Vector{String}
    quantile_levels::Vector{T}
    method::Symbol
    # MC honesty counts (#244): posterior/rotation draws requested, usable, and dropped.
    n_requested::Int
    n_effective::Int
    n_failed::Int
    dates::Union{Nothing,Vector{String}}
    manifest::Union{ReproManifest,Nothing}
end

BayesianHistoricalDecomposition{T}(quantiles, point_estimate, initial_quantiles,
        initial_point_estimate, shocks_point_estimate, actual, T_eff, variables,
        shock_names, quantile_levels, method, n_requested, n_effective, n_failed;
        dates=nothing, manifest=nothing) where {T} =
    BayesianHistoricalDecomposition{T}(quantiles, point_estimate, initial_quantiles,
        initial_point_estimate, shocks_point_estimate, actual, T_eff, variables,
        shock_names, quantile_levels, method, n_requested, n_effective, n_failed,
        dates, manifest)

# =============================================================================
# Helper Functions
# =============================================================================

"""
Compute structural MA coefficients Θ_s = Φ_s * P for s = 0, ..., horizon-1.
Returns Vector{Matrix{T}} of length horizon.

Uses `_compute_ma_coefficients` from identification.jl to avoid code duplication.
"""
function _compute_structural_ma_coefficients(model::VARModel{T}, Q::AbstractMatrix{T},
                                              horizon::Int) where {T<:AbstractFloat}
    L = safe_cholesky(model.Sigma)
    P = L * Q  # Impact matrix

    # Reuse existing function from identification.jl (returns Phi[1:horizon] with 0-indexing convention)
    Phi = _compute_ma_coefficients(model, horizon - 1)

    # Structural MA coefficients: Θ_s = Φ_s * P
    [Phi[s] * P for s in 1:horizon]
end

"""
Compute historical decomposition contributions from structural shocks and MA coefficients.
HD[t, i, j] = Σ_{s=0}^{t-1} Θ_s[i, j] * ε_j(t-s)
"""
function _compute_hd_contributions(shocks::AbstractMatrix{T}, Theta::Vector{Matrix{T}}) where {T<:AbstractFloat}
    T_eff, n_shocks = size(shocks)
    n_vars = size(Theta[1], 1)
    horizon = length(Theta)

    contributions = zeros(T, T_eff, n_vars, n_shocks)

    @inbounds for t in 1:T_eff
        for i in 1:n_vars
            for j in 1:n_shocks
                # Sum over lags s = 0, ..., min(t-1, horizon-1)
                for s in 0:min(t-1, horizon-1)
                    if t - s >= 1
                        contributions[t, i, j] += Theta[s+1][i, j] * shocks[t-s, j]
                    end
                end
            end
        end
    end

    contributions
end

"""
Compute initial conditions as residual: actual - total shock contributions.
"""
function _compute_initial_conditions(actual::Matrix{T},
                                      contributions::Array{T,3}) where {T<:AbstractFloat}
    T_eff, n_vars = size(actual)
    initial = zeros(T, T_eff, n_vars)

    @inbounds for t in 1:T_eff
        for i in 1:n_vars
            total_shock = sum(@view contributions[t, i, :])
            initial[t, i] = actual[t, i] - total_shock
        end
    end

    initial
end

"""
Compute initial conditions independently via the VAR(p) deterministic companion recursion:
  `y_t^{init} = c + Σ_{ℓ=1}^p A_ℓ y_{t-ℓ}^{init}` for `t = 1, …, T_eff`,
seeded from pre-sample lags `model.Y[1:p, :]` (with zero structural shocks).

Because `y_t^{init}` is propagated forward purely from initial lags and deterministic terms
rather than subtracted from `actual - contributions`, `verify_decomposition(hd)` genuinely
tests the structural moving-average identity `actual ≈ initial_conditions + Σ_j contributions`.
"""
function _compute_initial_conditions_companion(model::VARModel{T}) where {T<:AbstractFloat}
    p, n = model.p, nvars(model)
    T_obs = size(model.Y, 1)
    T_eff = T_obs - p
    A = extract_ar_coefficients(model.B, n, p)
    intercept = @view model.B[1, :]

    # Propagate any deterministic exogenous driver absent from B (e.g., Case 4/5 VECM linear trend
    # preserved in `to_var(vecm).U`); identically zero for OLS/BVAR/Cases 1-3 VARModel.
    has_exog_det = false
    exog_det = nothing
    if !isempty(model.U) && size(model.U, 1) == T_eff
        Y_eff, X = construct_var_matrices(model.Y, p)
        diff_u = (Y_eff - X * model.B) .- model.U
        if maximum(abs, diff_u) > T(1e-12) * max(one(T), maximum(abs, Y_eff))
            has_exog_det = true
            exog_det = diff_u
        end
    end

    Y_det = zeros(T, T_obs, n)
    @inbounds Y_det[1:p, :] = @view model.Y[1:p, :]
    @inbounds for t in (p + 1):T_obs
        for i in 1:n
            Y_det[t, i] = intercept[i]
        end
        for l in 1:p
            Al = A[l]
            for i in 1:n
                acc = zero(T)
                for j in 1:n
                    acc += Al[i, j] * Y_det[t - l, j]
                end
                Y_det[t, i] += acc
            end
        end
        if has_exog_det
            for i in 1:n
                Y_det[t, i] += exog_det[t - p, i]
            end
        end
    end
    return Y_det[(p + 1):T_obs, :]
end

"""
Per-Q historical decomposition computed over the full effective sample `1:T_eff`
(using all MA lags `0:(T_eff-1)` and independent companion-recursion initial conditions)
and sliced to the final `min(horizon, T_eff)` periods when `horizon < T_eff`.
"""
function _hd_from_Q(model::VARModel{T}, Q::AbstractMatrix{T}, horizon::Int,
                    actual::Matrix{T}) where {T<:AbstractFloat}
    T_eff = size(actual, 1)
    T_out = min(horizon, T_eff)
    shocks_full = structural_shocks(model, Q)
    Theta_full = _compute_structural_ma_coefficients(model, Q, T_eff)
    contrib_full = _compute_hd_contributions(shocks_full, Theta_full)
    init_full = _compute_initial_conditions_companion(model)
    if T_out == T_eff
        return contrib_full, init_full, shocks_full
    end
    idx = (T_eff - T_out + 1):T_eff
    return contrib_full[idx, :, :], init_full[idx, :], shocks_full[idx, :]
end

# =============================================================================
# Frequentist Historical Decomposition
# =============================================================================

# Resolve the IRF horizon used for identification inside `historical_decomposition`.
# Decouples the restriction/identification IRF horizon (`irf_horizon`) from the HD sample window
# `T_out` so short HD windows do not truncate multi-horizon sign/zero restrictions and long HD
# windows do not compute unnecessarily long IRFs on every rotation attempt.
function _resolve_hd_irf_horizon(T_out::Int, restrictions, irf_horizon::Union{Nothing,Int})
    if irf_horizon !== nothing
        irf_horizon >= 1 || throw(ArgumentError("irf_horizon must be positive, got $irf_horizon"))
        return irf_horizon
    end
    if restrictions isa SVARRestrictions
        h_z = isempty(restrictions.zeros) ? 1 :
              maximum(_restriction_horizon(zr) for zr in restrictions.zeros) + 1
        h_s = isempty(restrictions.signs) ? 1 :
              maximum(_restriction_horizon(sr) for sr in restrictions.signs) + 1
        return max(1, h_z, h_s)
    end
    return T_out
end

"""
    historical_decomposition(model::VARModel, horizon; method=:cholesky, ...) -> HistoricalDecomposition

Compute historical decomposition for a VAR model.

Decomposes observed data into contributions from each structural shock plus initial conditions.

# Arguments
- `model::VARModel`: Estimated VAR model
- `horizon::Int`: Maximum horizon for MA coefficient computation (typically T_eff)

# Keyword Arguments
- `method::Symbol=:cholesky`: Identification method
- `check_func=nothing`: Sign restriction check function (for method=:sign or :narrative)
- `narrative_check=nothing`: Narrative restriction check function (for method=:narrative)
- `max_draws::Int=1000`: Maximum draws for sign/narrative identification
- `shock_names::Union{Nothing,Vector{String}}=nothing`: Optional labels for structural shocks
- `transition_var=nothing`: Transition variable (for method=:smooth_transition)
- `regime_indicator=nothing`: Regime indicator (for method=:external_volatility)
- `restrictions=nothing`: Structured zero/sign restrictions (`SVARRestrictions`) for `method=:arias`
- `irf_horizon::Union{Nothing,Int}=nothing`: Optional IRF horizon for identification (defaults to covering all restriction horizons or `T_out`)
- `rng::AbstractRNG=Random.default_rng()`: Random number generator for stochastic identification
- `seed::Union{Integer,Nothing}=nothing`: Optional integer seed overriding `rng`
- `normalize::Union{Nothing,Symbol}=nothing`: Shock normalization (`:unit_variance` or `:unit_effect`)
- `shock_size::Union{Nothing,Pair}=nothing`: Target `(variable => value)` impact scale when `normalize=:unit_effect`
- `instruments`: Instrument vector/matrix for `method=:proxy` (length `T` or `T_eff`)
- `pattern`: `SVARPattern` for `method=:ab`
- `target`: Variable index or name for `method=:max_share`
- `horizons` / `band`: Time- or frequency-domain window for `:max_share`

# Methods
`:cholesky`, `:sign`, `:narrative`, `:long_run`, `:proxy`, `:ab`, `:max_share`, `:svec`,
`:fastica`, `:jade`, `:sobi`, `:dcov`, `:hsic`,
`:student_t`, `:mixture_normal`, `:pml`, `:skew_normal`, `:nongaussian_ml`,
`:markov_switching`, `:garch`, `:smooth_transition`, `:external_volatility`

Note: `:smooth_transition` requires `transition_var` kwarg.
      `:external_volatility` requires `regime_indicator` kwarg.
      `:proxy` requires `instruments` and is partial when `k < n`.
      `:ab` requires `pattern::SVARPattern`.
      `:max_share` requires `target` and is partial; pass `horizons` or `band`.
      Default `normalize=:unit_effect`; structural shocks are recovered as
      `B₀ \\ u` when `Q` is not orthogonal.

For `:sign`/`:narrative`, each accepted rotation gets its own HD; the reported
contributions, initial conditions, and shocks are the pointwise median.
`n_effective` is the number of accepted rotations. The adding-up identity of
the pointwise-median HD is not required (Fry & Pagan 2011).

# Returns
`HistoricalDecomposition` containing:
- `contributions`: Shock contributions (T_eff × n_vars × n_shocks)
- `initial_conditions`: Initial condition effects (T_eff × n_vars)
- `actual`: Actual data values
- `shocks`: Structural shocks
- `n_effective`: Accepted rotations for `:sign`/`:narrative` (0 otherwise)

# Examples
```julia
model = estimate_var(Y, 2)
hd = historical_decomposition(model, size(Y, 1) - 2)
verify_decomposition(hd)  # Check decomposition identity
```
"""
function historical_decomposition(model::VARModel{T}, horizon::Int=effective_nobs(model);
    method::Symbol=:cholesky, check_func=nothing, narrative_check=nothing,
    max_draws::Int=1000,
    shock_names::Union{Nothing,Vector{String}}=nothing,
    transition_var::Union{Nothing,AbstractVector}=nothing,
    regime_indicator::Union{Nothing,AbstractVector{Int}}=nothing,
    restrictions=nothing,
    irf_horizon::Union{Nothing,Int}=nothing,
    rng::AbstractRNG=Random.default_rng(),
    seed::Union{Integer,Nothing}=nothing,
    normalize::Union{Nothing,Symbol}=nothing,
    shock_size::Union{Nothing,Pair}=nothing,
    kwargs...
) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)

    _validate_data(model.Sigma, "Sigma")
    _validate_data(model.B, "B")
    _validate_compute_Q_kwargs(method, kwargs; caller="historical_decomposition", include_common=true)
    horizon >= 1 || throw(ArgumentError("horizon must be positive, got $horizon"))
    n = nvars(model)
    T_eff = effective_nobs(model)

    # Compute full-sample shock convolutions before slicing to the final T_out periods
    T_out = min(horizon, T_eff)
    id_h = _resolve_hd_irf_horizon(T_out, restrictions, irf_horizon)
    slice_idx = (T_eff - T_out + 1):T_eff

    actual_full = model.Y[(model.p + 1):end, :]
    actual_out = T_out == T_eff ? actual_full : actual_full[slice_idx, :]
    hd_dates = (model.dates !== nothing && length(model.dates) >= size(model.Y, 1)) ?
        copy(model.dates[(model.p + slice_idx[1]):(model.p + slice_idx[end])]) : nothing
    snames = if shock_names !== nothing
        length(shock_names) == n || throw(ArgumentError(
            "shock_names length ($(length(shock_names))) must match " *
            "nvars ($n)",
        ))
        Vector{String}(shock_names)
    elseif _is_set_identified(method)
        _default_shock_names(n)
    else
        model.varnames
    end
    if _is_partial(method)
        @warn "historical_decomposition: method=:$method is partially identified; contributions of unidentified shocks are not identified."
    end

    # SID-05/19: HD of each accepted rotation, then pointwise median. The adding-up
    # identity of the median HD is not required (Fry–Pagan; SID-17).
    if _is_set_identified(method)
        Qs, n_acc, wts = if method === :arias
            isnothing(restrictions) && throw(ArgumentError("arias requires restrictions"))
            haskey(kwargs, :Q) && kwargs[:Q] !== nothing && throw(ArgumentError(
                "historical_decomposition: cannot supply both custom rotation Q and method=:arias"))
            s = identify_arias(model, restrictions, id_h;
                               _arias_freq_kwargs(max_draws; rng=rng, kwargs...)...)
            s.Q_draws, length(s.Q_draws), s.weights
        else
            haskey(kwargs, :Q) && kwargs[:Q] !== nothing && throw(ArgumentError(
                "historical_decomposition: cannot supply both custom rotation Q and method=:$method"))
            _check_unknown_kwargs("historical_decomposition(method=:$method)", kwargs, ())
            isnothing(check_func) && throw(ArgumentError(
                method === :narrative ? "Need check_func and narrative_check for narrative" :
                                        "Need check_func for sign"))
            method === :narrative && isnothing(narrative_check) &&
                throw(ArgumentError("Need check_func and narrative_check for narrative"))
            s = method === :sign ?
                identify_sign(model, check_func, id_h; max_draws=max_draws, store_all=true, rng=rng) :
                identify_narrative(model, check_func, narrative_check, id_h;
                                   max_draws=max_draws, store_all=true, rng=rng)
            s.Q_draws, s.n_accepted, nothing
        end
        all_contrib = zeros(T, n_acc, T_out, n, n)
        all_init = zeros(T, n_acc, T_out, n)
        all_shocks = zeros(T, n_acc, T_out, n)
        for i in 1:n_acc
            contrib, init, shk = _hd_from_Q(model, Qs[i], T_out, actual_full)
            all_contrib[i, :, :, :] = contrib
            all_init[i, :, :] = init
            all_shocks[i, :, :] = shk
        end
        contributions = zeros(T, T_out, n, n)
        initial_conditions = zeros(T, T_out, n)
        shocks = zeros(T, T_out, n)
        @inbounds for t in 1:T_out, i in 1:n
            if wts === nothing
                initial_conditions[t, i] = quantile(@view(all_init[:, t, i]), T(0.5))
                shocks[t, i] = quantile(@view(all_shocks[:, t, i]), T(0.5))
                for j in 1:n
                    contributions[t, i, j] = quantile(@view(all_contrib[:, t, i, j]), T(0.5))
                end
            else
                initial_conditions[t, i] = _weighted_quantile(all_init[:, t, i], wts, T(0.5))
                shocks[t, i] = _weighted_quantile(all_shocks[:, t, i], wts, T(0.5))
                for j in 1:n
                    contributions[t, i, j] = _weighted_quantile(all_contrib[:, t, i, j], wts, T(0.5))
                end
            end
        end
        return HistoricalDecomposition{T}(
            contributions, initial_conditions, actual_out, shocks, T_out,
            model.varnames, snames, method, n_acc, hd_dates
        )
    end

    Q = if method === :proxy && normalize !== nothing
        compute_Q(model, method; horizon=id_h, check_func=check_func,
                  narrative_check=narrative_check, restrictions=restrictions,
                  max_draws=max_draws, transition_var=transition_var,
                  regime_indicator=regime_indicator, rng=rng, kwargs...,
                  normalize=normalize)
    else
        compute_Q(model, method; horizon=id_h, check_func=check_func,
                  narrative_check=narrative_check, restrictions=restrictions,
                  max_draws=max_draws, transition_var=transition_var,
                  regime_indicator=regime_indicator, rng=rng, kwargs...)
    end
    eff_norm = normalize === nothing ? :unit_variance : normalize
    apply_ue = (eff_norm === :unit_effect) && (method !== :proxy || shock_size !== nothing)
    if apply_ue
        Q = _apply_irf_scale(Q, model, _unit_effect_specs(Q, model, shock_size))
    end
    contributions, initial_conditions, shocks = _hd_from_Q(model, Q, T_out, actual_full)

    HistoricalDecomposition{T}(
        contributions, initial_conditions, actual_out, shocks, T_out,
        model.varnames, snames, method, 0, hd_dates
    )
end

# =============================================================================
# Structural LP Historical Decomposition
# =============================================================================

"""
    historical_decomposition(slp::StructuralLP{T}, T_hd::Int) -> HistoricalDecomposition{T}

Compute historical decomposition from structural LP.

Uses LP-estimated IRFs as the structural MA coefficients Θ_h and the structural
shocks from the underlying VAR identification.

# Arguments
- `slp`: Structural LP result
- `T_hd`: Number of time periods for decomposition (≤ T_eff of underlying VAR)

# Returns
`HistoricalDecomposition{T}` with contributions, initial conditions, and actual data.
"""
function historical_decomposition(slp::StructuralLP{T}, T_hd::Int=effective_nobs(slp.var_model);
    shock_names::Union{Nothing,Vector{String}}=nothing
) where {T<:AbstractFloat}
    T_hd >= 1 || throw(ArgumentError("T_hd must be positive, got $T_hd"))
    H = size(slp.irf.values, 1)
    T_eff = effective_nobs(slp.var_model)
    T_out = min(T_hd, T_eff)

    # LP IRFs as structural MA coefficients
    Theta = [Matrix{T}(slp.irf.values[s, :, :]) for s in 1:H]

    # Compute full-sample shock convolutions over 1:T_eff before slicing to the final T_out periods
    # (consistent with historical_decomposition(::VARModel, horizon)).
    shocks_full = slp.structural_shocks
    contrib_full = _compute_hd_contributions(shocks_full, Theta)
    actual_full = slp.var_model.Y[(slp.var_model.p+1):end, :]
    init_full = _compute_initial_conditions(actual_full, contrib_full)

    slice_idx = (T_eff - T_out + 1):T_eff
    shocks = T_out == T_eff ? shocks_full : shocks_full[slice_idx, :]
    contributions = T_out == T_eff ? contrib_full : contrib_full[slice_idx, :, :]
    actual = T_out == T_eff ? actual_full : actual_full[slice_idx, :]
    initial_conditions = T_out == T_eff ? init_full : init_full[slice_idx, :]

    snames = isnothing(shock_names) ? slp.irf.shocks : shock_names
    vm = slp.var_model
    hd_dates = (vm.dates !== nothing && length(vm.dates) >= size(vm.Y, 1)) ?
        copy(vm.dates[(vm.p + slice_idx[1]):(vm.p + slice_idx[end])]) : nothing
    HistoricalDecomposition{T}(
        contributions, initial_conditions, actual, shocks, T_out,
        slp.var_model.varnames, snames, slp.method, 0, hd_dates
    )
end

# =============================================================================
# Bayesian Historical Decomposition
# =============================================================================

"""
    historical_decomposition(post::BVARPosterior, horizon; data=..., ...) -> BayesianHistoricalDecomposition

Compute Bayesian historical decomposition from posterior draws with posterior quantiles.

# Arguments
- `post::BVARPosterior`: Posterior draws from `estimate_bvar`
- `horizon::Int`: Maximum horizon for MA coefficients

# Keyword Arguments
- `data::AbstractMatrix`: Override data matrix (defaults to `post.data`)
- `method::Symbol=:cholesky`: Identification method
- `quantiles::Vector{<:Real}=[0.16, 0.5, 0.84]`: Posterior quantile levels
- `central::Union{Nothing,Symbol}=nothing`: Canonical central tendency summary (`:mean` or `:median`, overrides `point_estimate` when specified)
- `point_estimate::Symbol=:mean`: Central tendency summary (`:mean` or `:median`)
- `check_func=nothing`: Sign restriction check function
- `narrative_check=nothing`: Narrative restriction check function
- `shock_names::Union{Nothing,Vector{String}}=nothing`: Optional labels for structural shocks
- `max_draws::Int=1000`: Maximum draws for sign/narrative identification
- `transition_var=nothing`: Transition variable (for method=:smooth_transition)
- `regime_indicator=nothing`: Regime indicator (for method=:external_volatility)
- `restrictions=nothing`: Structured zero/sign restrictions (`SVARRestrictions`)
- `normalize::Union{Nothing,Symbol}=nothing`: Shock normalization (`:unit_variance` or `:unit_effect`)
- `shock_size::Union{Nothing,Pair}=nothing`: Target `(variable => value)` impact scale when `normalize=:unit_effect`
- `n_draws::Union{Nothing,Int}=nothing`: Optional cap on the number of posterior draws processed (`1:min(n_draws, post.n_draws)`).
- `threaded::Bool=true`: Parallelize across posterior draws
- `seed::Union{Integer,Nothing}=nothing`: Optional integer seed overriding `rng`
- `rng::AbstractRNG=Random.default_rng()`: Random number generator for stochastic identification
- `instruments`: Instrument vector/matrix for `method=:proxy`

# Methods
`:cholesky`, `:sign`, `:narrative`, `:long_run`, `:proxy`, `:ab`,
`:fastica`, `:jade`, `:sobi`, `:dcov`, `:hsic`,
`:student_t`, `:mixture_normal`, `:pml`, `:skew_normal`, `:nongaussian_ml`,
`:markov_switching`, `:garch`, `:smooth_transition`, `:external_volatility`

Note: `:smooth_transition` requires `transition_var` kwarg.
      `:external_volatility` requires `regime_indicator` kwarg.
      `:proxy` requires `instruments` and is partial when `k < n`.
      Set `threaded=true` (default) to parallelize across posterior draws with
      thread-count-invariant per-draw `Xoshiro` seeds (pair `Threads.nthreads() > 1`
      with `BLAS.set_num_threads(1)` / `OPENBLAS_NUM_THREADS=1` for best scaling;
      single-thread BLAS is also scoped automatically during parallel processing).

# Returns
`BayesianHistoricalDecomposition` with posterior quantiles and means.

# Examples
```julia
post = estimate_bvar(Y, 2; n_draws=500)
hd = historical_decomposition(post, 198)
```
"""
function historical_decomposition(post::BVARPosterior, horizon::Int=0;
    data::AbstractMatrix=Matrix{Float64}(undef, 0, 0), method::Symbol=:cholesky,
    quantiles::Vector{<:Real}=[0.16, 0.5, 0.84], point_estimate::Symbol=:mean,
    central::Union{Nothing,Symbol}=nothing,
    check_func=nothing, narrative_check=nothing,
    shock_names::Union{Nothing,Vector{String}}=nothing,
    max_draws::Int=1000,
    transition_var::Union{Nothing,AbstractVector}=nothing,
    regime_indicator::Union{Nothing,AbstractVector{Int}}=nothing,
    restrictions=nothing,
    irf_horizon::Union{Nothing,Int}=nothing,
    normalize::Union{Nothing,Symbol}=nothing,
    shock_size::Union{Nothing,Pair}=nothing,
    n_draws::Union{Nothing,Int}=nothing,
    threaded::Bool=true,
    seed::Union{Integer,Nothing}=nothing,
    rng::AbstractRNG=Random.default_rng(),
    kwargs...
)
    post = _subsample_bvar_posterior(post, n_draws)
    est_central = _resolve_bvar_central(point_estimate, central)
    rng = _resolve_repro_rng(rng, seed)
    pass_kwargs = (; pairs(kwargs)...)
    use_data = isempty(data) ? post.data : data
    isempty(use_data) && throw(ArgumentError("Data required for historical decomposition"))
    _validate_narrative_data(method, use_data)
    method === :arias && throw(ArgumentError(
        "historical_decomposition(BVARPosterior; method=:arias) uses a single unweighted " *
        "rotation per draw; call historical_decomposition(identify_arias_bayesian(post, restrictions, irf_horizon), horizon) " *
        "for the weighted posterior identified-set summary"))
    _validate_compute_Q_kwargs(method, kwargs; caller="historical_decomposition(::BVARPosterior)", include_common=true)

    p, n = post.p, post.n
    horizon >= 0 || throw(ArgumentError("horizon must be non-negative (0 for full sample), got $horizon"))
    samples = post.n_draws
    ET = eltype(use_data)
    T_eff = size(use_data, 1) - p
    T_out = horizon == 0 ? T_eff : min(horizon, T_eff)
    id_h = _resolve_hd_irf_horizon(T_out, restrictions, irf_horizon)
    slice_idx = (T_eff - T_out + 1):T_eff
    actual_full = ET.(use_data[(p + 1):end, :])
    actual_out = T_out == T_eff ? actual_full : actual_full[slice_idx, :]

    # Storage for all posterior draws (written at draw index s, then compacted in order)
    all_contributions = zeros(ET, samples, T_out, n, n)
    all_initial = zeros(ET, samples, T_out, n)
    all_shocks = zeros(ET, samples, T_out, n)

    b_vecs, sigmas = extract_chain_parameters(post)
    apply_ue = _unit_effect_requested(normalize)

    # Match statistical-ID columns to posterior-mean impact (SID-04 / MV1-H09) so
    # permutation & sign flips do not average shock contributions toward zero across draws.
    match_columns = _should_match_columns(method)
    P_ref = nothing
    if match_columns
        m_mean = posterior_mean_model(post; data=use_data)
        try
            Q_mean = compute_Q(m_mean, method; horizon=id_h, check_func=check_func,
                               narrative_check=narrative_check, restrictions=restrictions,
                               max_draws=max_draws, transition_var=transition_var,
                               regime_indicator=regime_indicator, rng=rng, pass_kwargs...)
            P_ref = Matrix{ET}(safe_cholesky(m_mean.Sigma) * Q_mean)
        catch e
            e isa IdentificationError || rethrow(e)
            @warn "Column matching skipped because the reference Q could not be identified from the posterior-mean model; using first identified draw as P_ref"
        end
    end

    # Pre-generate per-draw seeds sequentially so threaded=false == threaded=true and 1T == NT (#945)
    seeds = rand(rng, UInt64, samples)
    statuses = fill(Int8(2), samples)  # 0 = ok, 1 = non-stationary, 2 = unidentified

    use_parallel = threaded && Threads.nthreads() > 1 && samples > 1 &&
                   _is_parallel_safe_bvar_id_method(method) &&
                   !(match_columns && P_ref === nothing)

    if use_parallel && _should_thread()
        P_ref_fixed = P_ref
        _with_parallel_region() do
            Threads.@threads :dynamic for s in 1:samples
                local_rng = Random.Xoshiro(seeds[s])
                m = parameters_to_model(b_vecs[s, :], sigmas[s, :], p, n, use_data;
                                        varnames=post.varnames)
                if !is_stationary(m)
                    statuses[s] = Int8(1)
                    continue
                end
                try
                    Q = compute_Q(m, method; horizon=id_h, check_func=check_func,
                                  narrative_check=narrative_check, restrictions=restrictions,
                                  max_draws=max_draws, transition_var=transition_var,
                                  regime_indicator=regime_indicator, rng=local_rng, pass_kwargs...)
                    Q, _ = _maybe_match_Q(Q, m, P_ref_fixed)
                    if apply_ue
                        Q = _apply_irf_scale(Q, m, _unit_effect_specs(Q, m, shock_size))
                    end
                    contributions, initial_cond, shocks = _hd_from_Q(m, Q, T_out, actual_full)
                    all_contributions[s, :, :, :] = contributions
                    all_initial[s, :, :] = initial_cond
                    all_shocks[s, :, :] = shocks
                    statuses[s] = Int8(0)
                catch e
                    e isa IdentificationError || rethrow(e)
                    statuses[s] = Int8(2)
                end
            end
        end
    else
        P_ref_cur = P_ref
        for s in 1:samples
            local_rng = Random.Xoshiro(seeds[s])
            m = parameters_to_model(b_vecs[s, :], sigmas[s, :], p, n, use_data;
                                    varnames=post.varnames)
            if !is_stationary(m)
                statuses[s] = Int8(1)
                continue
            end
            try
                Q = compute_Q(m, method; horizon=id_h, check_func=check_func,
                              narrative_check=narrative_check, restrictions=restrictions,
                              max_draws=max_draws, transition_var=transition_var,
                              regime_indicator=regime_indicator, rng=local_rng, pass_kwargs...)
                if P_ref_cur === nothing && match_columns
                    P_ref_cur = Matrix{ET}(safe_cholesky(m.Sigma) * Q)
                end
                Q, _ = _maybe_match_Q(Q, m, P_ref_cur)
                if apply_ue
                    Q = _apply_irf_scale(Q, m, _unit_effect_specs(Q, m, shock_size))
                end
                contributions, initial_cond, shocks = _hd_from_Q(m, Q, T_out, actual_full)
                all_contributions[s, :, :, :] = contributions
                all_initial[s, :, :] = initial_cond
                all_shocks[s, :, :] = shocks
                statuses[s] = Int8(0)
            catch e
                e isa IdentificationError || rethrow(e)
                statuses[s] = Int8(2)
            end
        end
    end

    valid_idx = findall(==(Int8(0)), statuses)
    valid_count = length(valid_idx)
    n_nonstationary = count(==(Int8(1)), statuses)
    n_unidentified = count(==(Int8(2)), statuses)

    valid_count == 0 && throw(IdentificationError(
        "All posterior draws failed identification or were non-stationary " *
        "(unidentified=$n_unidentified, non-stationary=$n_nonstationary)"))
    n_nonstationary > samples ÷ 2 && @warn "$n_nonstationary/$samples posterior draws non-stationary, skipped"
    frac_u = ET(n_unidentified) / ET(samples)
    frac_u > ET(0.5) && @warn "$n_unidentified/$samples posterior draws unidentified ($n_nonstationary non-stationary)"

    # Compact valid draws in-place in deterministic index order (k <= valid_idx[k] always)
    @inbounds for (k, s) in enumerate(valid_idx)
        if k != s
            all_contributions[k, :, :, :] = @view all_contributions[s, :, :, :]
            all_initial[k, :, :] = @view all_initial[s, :, :]
            all_shocks[k, :, :] = @view all_shocks[s, :, :]
        end
    end

    # Compute quantiles and means
    q_vec = ET.(quantiles)
    nq = length(quantiles)

    contrib_q = zeros(ET, T_out, n, n, nq)
    contrib_m = zeros(ET, T_out, n, n)
    initial_q = zeros(ET, T_out, n, nq)
    initial_m = zeros(ET, T_out, n)
    shocks_m = zeros(ET, T_out, n)

    _central = est_central == :median ? median : mean
    if _should_thread(threaded) && T_out * n * n > 1000
        ti_pairs = [(t, i) for t in 1:T_out for i in 1:n]
        _with_parallel_region() do
            Threads.@threads :dynamic for idx in eachindex(ti_pairs)
                t, i = ti_pairs[idx]
                @inbounds begin
                    d_init = @view all_initial[1:valid_count, t, i]
                    initial_q[t, i, :] = quantile(d_init, q_vec)
                    initial_m[t, i] = _central(d_init)

                    d_shock = @view all_shocks[1:valid_count, t, i]
                    shocks_m[t, i] = _central(d_shock)

                    for j in 1:n
                        d = @view all_contributions[1:valid_count, t, i, j]
                        contrib_q[t, i, j, :] = quantile(d, q_vec)
                        contrib_m[t, i, j] = _central(d)
                    end
                end
            end
        end
    else
        @inbounds for t in 1:T_out
            for i in 1:n
                # Initial conditions
                d_init = @view all_initial[1:valid_count, t, i]
                initial_q[t, i, :] = quantile(d_init, q_vec)
                initial_m[t, i] = _central(d_init)

                # Shocks
                d_shock = @view all_shocks[1:valid_count, t, i]
                shocks_m[t, i] = _central(d_shock)

                for j in 1:n
                    d = @view all_contributions[1:valid_count, t, i, j]
                    contrib_q[t, i, j, :] = quantile(d, q_vec)
                    contrib_m[t, i, j] = _central(d)
                end
            end
        end
    end

    snames = if shock_names !== nothing
        length(shock_names) == n || throw(ArgumentError(
            "shock_names length ($(length(shock_names))) must match n ($n)",
        ))
        Vector{String}(shock_names)
    else
        post.varnames
    end
    # MC honesty (#244): non-stationary / unidentified posterior draws are
    # skipped (valid_count usable).
    hd_dates = (post.dates !== nothing && length(post.dates) >= size(use_data, 1)) ?
        copy(post.dates[(p + slice_idx[1]):(p + slice_idx[end])]) :
        ((post.dates !== nothing && length(post.dates) == T_eff) ? copy(post.dates[slice_idx]) : nothing)
    result = BayesianHistoricalDecomposition{ET}(
        contrib_q, contrib_m, initial_q, initial_m, shocks_m, actual_out, T_out,
        post.varnames, snames, q_vec, method,
        samples, valid_count, samples - valid_count;
        dates=hd_dates
    )
    return _with_manifest(result, capture_manifest(; seed=seed,
        settings=Dict{String,Any}("method" => String(method), "max_draws" => max_draws)))
end

# =============================================================================
# Arias et al. (2018) Historical Decomposition
# =============================================================================

"""
    historical_decomposition(model::VARModel, restrictions::SVARRestrictions, horizon; ...) -> BayesianHistoricalDecomposition

Compute historical decomposition using Arias et al. (2018) identification with importance weights.

# Arguments
- `model::VARModel`: Estimated VAR model
- `restrictions::SVARRestrictions`: Zero and sign restrictions
- `horizon::Int`: Maximum horizon for MA coefficients

# Keyword Arguments
- `n_draws::Int=1000`: Number of accepted draws
- `n_rotations::Int=1000`: Maximum rotation attempts per draw
- `quantiles::Vector{<:Real}=[0.16, 0.5, 0.84]`: Quantile levels for weighted quantiles
- `shock_names::Union{Nothing,Vector{String}}=nothing`: Optional labels for structural shocks
- `rng::AbstractRNG=Random.default_rng()`: Random number generator for Haar draws
- `seed::Union{Integer,Nothing}=nothing`: Optional integer seed overriding `rng`
- `n_narrative_sims::Int=1000`: Monte Carlo simulations used to evaluate narrative importance weights

# Returns
`BayesianHistoricalDecomposition` with weighted posterior quantiles and means.

# Examples
```julia
r = SVARRestrictions(3; signs=[sign_restriction(1, 1, :positive)])
hd = historical_decomposition(model, r, 198; n_draws=500)
```
"""
function historical_decomposition(model::VARModel{T}, restrictions::SVARRestrictions, horizon::Int=effective_nobs(model);
    n_draws::Int=1000, n_rotations::Int=1000,
    irf_horizon::Union{Nothing,Int}=nothing,
    quantiles::Vector{<:Real}=[0.16, 0.5, 0.84],
    shock_names::Union{Nothing,Vector{String}}=nothing,
    rng::AbstractRNG=Random.default_rng(),
    seed::Union{Integer,Nothing}=nothing,
    n_narrative_sims::Int=1000
) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)

    n = nvars(model)
    restrictions.n_vars == n || throw(DimensionMismatch(
        "historical_decomposition: restriction dimension ($(restrictions.n_vars)) must match model variable count ($n)."))

    horizon >= 1 || throw(ArgumentError("horizon must be positive, got $horizon"))
    T_eff = effective_nobs(model)
    T_out = min(horizon, T_eff)
    id_h = _resolve_hd_irf_horizon(T_out, restrictions, irf_horizon)
    slice_idx = (T_eff - T_out + 1):T_eff
    actual_full = model.Y[(model.p + 1):end, :]
    actual_out = T_out == T_eff ? actual_full : actual_full[slice_idx, :]

    # Use identify_arias to get valid Q draws with weights
    arias_result = identify_arias(model, restrictions, id_h; n_draws=n_draws, n_rotations=n_rotations,
                                 rng=rng, n_narrative_sims=n_narrative_sims)

    n_acc = length(arias_result.Q_draws)
    weights = arias_result.weights

    # Compute full-sample HD for each accepted draw, then slice to final T_out periods
    all_contributions = zeros(T, n_acc, T_out, n, n)
    all_initial = zeros(T, n_acc, T_out, n)
    all_shocks = zeros(T, n_acc, T_out, n)

    for (idx, Q) in enumerate(arias_result.Q_draws)
        contributions, initial_cond, shocks = _hd_from_Q(model, Q, T_out, actual_full)

        all_contributions[idx, :, :, :] = contributions
        all_initial[idx, :, :] = initial_cond
        all_shocks[idx, :, :] = shocks
    end

    # Compute weighted quantiles and means
    q_vec = T.(quantiles)
    nq = length(quantiles)

    contrib_q = zeros(T, T_out, n, n, nq)
    contrib_m = zeros(T, T_out, n, n)
    initial_q = zeros(T, T_out, n, nq)
    initial_m = zeros(T, T_out, n)
    shocks_m = zeros(T, T_out, n)

    @inbounds for t in 1:T_out
        for i in 1:n
            # Initial conditions (weighted)
            d_init = @view all_initial[:, t, i]
            initial_m[t, i] = sum(weights .* d_init)
            for (qi, q) in enumerate(q_vec)
                initial_q[t, i, qi] = _weighted_quantile(d_init, weights, q)
            end

            # Shocks (weighted)
            d_shock = @view all_shocks[:, t, i]
            shocks_m[t, i] = sum(weights .* d_shock)

            for j in 1:n
                d = @view all_contributions[:, t, i, j]
                contrib_m[t, i, j] = sum(weights .* d)
                for (qi, q) in enumerate(q_vec)
                    contrib_q[t, i, j, qi] = _weighted_quantile(d, weights, q)
                end
            end
        end
    end

    snames = if shock_names !== nothing
        length(shock_names) == nvars(model) || throw(ArgumentError(
            "shock_names length ($(length(shock_names))) must match " *
            "nvars ($(nvars(model)))",
        ))
        Vector{String}(shock_names)
    else
        _default_shock_names(nvars(model))
    end
    # MC honesty (#244): n_acc rotations survived Arias sign/zero restrictions
    # out of n_draws.
    hd_dates = (model.dates !== nothing && length(model.dates) >= size(model.Y, 1)) ?
        copy(model.dates[(model.p + slice_idx[1]):(model.p + slice_idx[end])]) : nothing
    BayesianHistoricalDecomposition{T}(
        contrib_q, contrib_m, initial_q, initial_m, shocks_m, actual_out, T_out,
        model.varnames, snames, q_vec, :arias,
        n_draws, n_acc, max(0, n_draws - n_acc);
        dates=hd_dates
    )
end  # manifest attached by the public historical_decomposition(BVARPosterior) path

"""Bayesian HD from stored rotations (no re-sampling)."""
function _bayesian_hd_from_Qs(model::VARModel{T}, Qs, weights, horizon::Int,
                              varnames::Vector{String}, shock_names::Vector{String},
                              method::Symbol, n_requested::Int, n_failed::Int;
                              quantiles::Vector{<:Real}=[0.16, 0.5, 0.84],
                              uniform_unweighted::Bool=false) where {T<:AbstractFloat}
    horizon >= 1 || throw(ArgumentError("horizon must be positive, got $horizon"))
    n = nvars(model)
    T_eff = effective_nobs(model)
    T_out = min(horizon, T_eff)
    slice_idx = (T_eff - T_out + 1):T_eff
    actual_full = model.Y[(model.p + 1):end, :]
    actual_out = T_out == T_eff ? actual_full : actual_full[slice_idx, :]
    n_acc = length(Qs)
    all_contributions = zeros(T, n_acc, T_out, n, n)
    all_initial = zeros(T, n_acc, T_out, n)
    all_shocks = zeros(T, n_acc, T_out, n)
    _parallel_for(n_acc) do idx
        contrib, init, shk = _hd_from_Q(model, Qs[idx], T_out, actual_full)
        all_contributions[idx, :, :, :] = contrib
        all_initial[idx, :, :] = init
        all_shocks[idx, :, :] = shk
    end
    q_vec = T.(quantiles)
    nq = length(quantiles)
    contrib_q = zeros(T, T_out, n, n, nq)
    contrib_m = zeros(T, T_out, n, n)
    initial_q = zeros(T, T_out, n, nq)
    initial_m = zeros(T, T_out, n)
    shocks_m = zeros(T, T_out, n)
    @inbounds for t in 1:T_out, i in 1:n
        d_init = @view all_initial[:, t, i]
        initial_m[t, i] = _setid_quantile(d_init, weights, T(0.5); uniform_unweighted=uniform_unweighted)
        for (qi, q) in enumerate(q_vec)
            initial_q[t, i, qi] = _setid_quantile(d_init, weights, q; uniform_unweighted=uniform_unweighted)
        end
        d_shock = @view all_shocks[:, t, i]
        shocks_m[t, i] = _setid_quantile(d_shock, weights, T(0.5); uniform_unweighted=uniform_unweighted)
        for j in 1:n
            d = @view all_contributions[:, t, i, j]
            contrib_m[t, i, j] = _setid_quantile(d, weights, T(0.5); uniform_unweighted=uniform_unweighted)
            for (qi, q) in enumerate(q_vec)
                contrib_q[t, i, j, qi] = _setid_quantile(d, weights, q; uniform_unweighted=uniform_unweighted)
            end
        end
    end
    hd_dates = (model.dates !== nothing && length(model.dates) >= size(model.Y, 1)) ?
        copy(model.dates[(model.p + slice_idx[1]):(model.p + slice_idx[end])]) : nothing
    BayesianHistoricalDecomposition{T}(
        contrib_q, contrib_m, initial_q, initial_m, shocks_m, actual_out, T_out,
        varnames, shock_names, q_vec, method,
        n_requested, n_acc, n_failed;
        dates=hd_dates
    )
end

"""
    historical_decomposition(model, s::SignIdentifiedSet, horizon=effective_nobs(model))

Historical decomposition of each stored rotation, summarised by weighted quantiles.
Consumes `s.Q_draws` rather than re-sampling.
"""
function historical_decomposition(model::VARModel{T}, s::SignIdentifiedSet{T},
                                  horizon::Int=effective_nobs(model);
                                  quantiles::Vector{<:Real}=[0.16, 0.5, 0.84],
                                  shock_names::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
    snames = isnothing(shock_names) ? s.shocks : shock_names
    _bayesian_hd_from_Qs(model, s.Q_draws, s.weights, horizon, s.variables, snames, :sign,
                         s.n_total, max(0, s.n_total - s.n_accepted);
                         quantiles=quantiles, uniform_unweighted=true)
end

function historical_decomposition(
    model::VARModel{T}, s::AriasSVARResult{T},
    horizon::Int=effective_nobs(model);
    quantiles::AbstractVector{<:Real}=[0.16, 0.5, 0.84],
    shock_names::Union{Nothing,Vector{String}}=nothing,
) where {T<:AbstractFloat}
    n_acc = length(s.Q_draws)
    snames = isnothing(shock_names) ? s.shock_names : Vector{String}(shock_names)
    return _bayesian_hd_from_Qs(
        model, s.Q_draws, s.weights, horizon, s.varnames, snames, :arias,
        n_acc, 0; quantiles=quantiles, uniform_unweighted=false,
    )
end

"""
    historical_decomposition(r::BayesianSetIdentifiedSVAR, horizon=0;
                             post=nothing, data=Matrix{Float64}(undef, 0, 0),
                             quantiles=[0.16, 0.5, 0.84], central=:mean,
                             shock_names=nothing) -> BayesianHistoricalDecomposition

Importance-weighted posterior historical decomposition from a [`BayesianSetIdentifiedSVAR`](@ref)
returned by [`identify_arias_bayesian`](@ref). Pairs each accepted rotation `r.Q_draws[k]` with
its exact originating reduced-form posterior draw `(B^(s), Σ^(s))` (`s = r._draw_indices[k]`)
and aggregates contributions, initial conditions, and structural shocks using `r.weights`.
"""
function historical_decomposition(
    r::BayesianSetIdentifiedSVAR{T}, horizon::Int=0;
    post::Union{Nothing,BVARPosterior}=nothing,
    data::AbstractMatrix=Matrix{Float64}(undef, 0, 0),
    quantiles::AbstractVector{<:Real}=[0.16, 0.5, 0.84],
    central::Symbol=:mean,
    shock_names::Union{Nothing,Vector{String}}=nothing,
) where {T<:AbstractFloat}
    central in (:mean, :median) ||
        throw(ArgumentError("central must be :mean or :median, got :$central"))
    horizon >= 0 || throw(ArgumentError("horizon must be non-negative (0 for full sample), got $horizon"))
    use_post = post !== nothing ? post : r._post
    use_post === nothing && throw(ArgumentError(
        "historical_decomposition(::BayesianSetIdentifiedSVAR) requires the originating " *
        "BVARPosterior (pass `post=...`) when `r._post` is not stored"))
    use_data = isempty(data) ? use_post.data : data
    isempty(use_data) && throw(ArgumentError("Data required for historical decomposition"))

    n_acc = length(r.Q_draws)
    n_acc >= 1 || throw(ArgumentError("BayesianSetIdentifiedSVAR has no accepted draws"))
    p, n = use_post.p, use_post.n
    T_eff = size(use_data, 1) - p
    T_eff >= 1 || throw(ArgumentError("Data has too few rows ($(size(use_data, 1))) for lag order p=$p"))
    T_out = horizon == 0 ? T_eff : min(horizon, T_eff)
    slice_idx = (T_eff - T_out + 1):T_eff
    actual_full = T.(use_data[(p + 1):end, :])
    actual_out = T_out == T_eff ? actual_full : actual_full[slice_idx, :]

    draw_indices = if length(r._draw_indices) == n_acc
        r._draw_indices
    elseif isempty(r._draw_indices) && use_post.n_draws == n_acc
        collect(1:n_acc)
    else
        throw(ArgumentError(
            "BayesianSetIdentifiedSVAR lacks matching posterior draw indices " *
            "(got $(length(r._draw_indices)) for $n_acc accepted draws and $(use_post.n_draws) posterior draws)"))
    end

    b_vecs, sigmas = extract_chain_parameters(use_post)
    all_contributions = zeros(T, n_acc, T_out, n, n)
    all_initial = zeros(T, n_acc, T_out, n)
    all_shocks = zeros(T, n_acc, T_out, n)
    _parallel_for(n_acc) do idx
        s = draw_indices[idx]
        m = parameters_to_model(b_vecs[s, :], sigmas[s, :], p, n, use_data; varnames=r.varnames)
        contrib, init, shk = _hd_from_Q(m, r.Q_draws[idx], T_out, actual_full)
        all_contributions[idx, :, :, :] = contrib
        all_initial[idx, :, :] = init
        all_shocks[idx, :, :] = shk
    end

    w_raw = T.(r.weights)
    wsum = sum(w_raw)
    w = (wsum > zero(T) && isfinite(wsum)) ? (w_raw ./ wsum) : fill(one(T) / T(n_acc), n_acc)
    q_vec = T.(quantiles)
    nq = length(q_vec)
    contrib_q = zeros(T, T_out, n, n, nq)
    contrib_m = zeros(T, T_out, n, n)
    initial_q = zeros(T, T_out, n, nq)
    initial_m = zeros(T, T_out, n)
    shocks_m = zeros(T, T_out, n)

    @inbounds for t in 1:T_out, i in 1:n
        d_init = @view all_initial[:, t, i]
        initial_m[t, i] = central === :median ? _weighted_quantile(d_init, w, T(0.5)) : sum(w .* d_init)
        for (qi, q) in enumerate(q_vec)
            initial_q[t, i, qi] = _weighted_quantile(d_init, w, q)
        end
        d_shock = @view all_shocks[:, t, i]
        shocks_m[t, i] = central === :median ? _weighted_quantile(d_shock, w, T(0.5)) : sum(w .* d_shock)
        for j in 1:n
            d = @view all_contributions[:, t, i, j]
            contrib_m[t, i, j] = central === :median ? _weighted_quantile(d, w, T(0.5)) : sum(w .* d)
            for (qi, q) in enumerate(q_vec)
                contrib_q[t, i, j, qi] = _weighted_quantile(d, w, q)
            end
        end
    end

    snames = if shock_names !== nothing
        length(shock_names) == n || throw(ArgumentError(
            "shock_names length ($(length(shock_names))) must match n ($n)"))
        Vector{String}(shock_names)
    else
        copy(r.varnames)
    end
    n_req = n_acc + r.n_unidentified
    hd_dates = (use_post.dates !== nothing && length(use_post.dates) >= size(use_data, 1)) ?
        copy(use_post.dates[(p + slice_idx[1]):(p + slice_idx[end])]) :
        ((use_post.dates !== nothing && length(use_post.dates) == T_eff) ? copy(use_post.dates[slice_idx]) : nothing)
    return BayesianHistoricalDecomposition{T}(
        contrib_q, contrib_m, initial_q, initial_m, shocks_m, actual_out, T_out,
        copy(r.varnames), snames, q_vec, :arias,
        n_req, n_acc, r.n_unidentified;
        dates=hd_dates
    )
end

function historical_decomposition(
    model::VARModel{T}, r::UhligSVARResult{T},
    horizon::Int=effective_nobs(model);
    shock_names::Union{Nothing,Vector{String}}=nothing,
) where {T<:AbstractFloat}
    horizon >= 1 || throw(ArgumentError("horizon must be positive, got $horizon"))
    T_eff = effective_nobs(model)
    T_out = min(horizon, T_eff)
    slice_idx = (T_eff - T_out + 1):T_eff
    actual_full = model.Y[(model.p + 1):end, :]
    actual_out = T_out == T_eff ? actual_full : actual_full[slice_idx, :]
    contributions, initial_conditions, shocks = _hd_from_Q(model, r.Q, T_out, actual_full)
    snames = isnothing(shock_names) ? r.shock_names : Vector{String}(shock_names)
    hd_dates = (model.dates !== nothing && length(model.dates) >= size(model.Y, 1)) ?
        copy(model.dates[(model.p + slice_idx[1]):(model.p + slice_idx[end])]) : nothing
    return HistoricalDecomposition{T}(
        contributions, initial_conditions, actual_out, shocks, T_out,
        r.varnames, snames, :uhlig, 0, hd_dates
    )
end

# =============================================================================
# Accessor Functions
# =============================================================================

"""
    contribution(hd::HistoricalDecomposition, var, shock) -> Vector

Get contribution time series for specific variable and shock.

# Arguments
- `hd`: Historical decomposition result
- `var`: Variable index (Int) or name (String)
- `shock`: Shock index (Int) or name (String)

# Examples
```julia
contrib_y1_s1 = contribution(hd, 1, 1)  # Contribution of shock 1 to variable 1
contrib_y1_s1 = contribution(hd, "Var 1", "Shock 1")
```
"""
function contribution(hd::HistoricalDecomposition{T}, var::Int, shock::Int) where {T}
    1 <= var <= length(hd.variables) || throw(ArgumentError(
        "contribution: variable index $var out of bounds (1:$(length(hd.variables)))."))
    1 <= shock <= length(hd.shock_names) || throw(ArgumentError(
        "contribution: shock index $shock out of bounds (1:$(length(hd.shock_names)))."))
    hd.contributions[:, var, shock]
end

function contribution(hd::HistoricalDecomposition, var::String, shock::String)
    var_idx = findfirst(==(var), hd.variables)
    shock_idx = findfirst(==(shock), hd.shock_names)
    isnothing(var_idx) && throw(ArgumentError("Variable '$var' not found"))
    isnothing(shock_idx) && throw(ArgumentError("Shock '$shock' not found"))
    contribution(hd, var_idx, shock_idx)
end

"""
    contribution(hd::BayesianHistoricalDecomposition, var, shock; stat=:mean) -> Vector

Get contribution time series for specific variable and shock (Bayesian).

# Arguments
- `hd`: Bayesian historical decomposition result
- `var`: Variable index (Int) or name (String)
- `shock`: Shock index (Int) or name (String)
- `stat`: `:mean`, `:median`, or quantile index (Int)
"""
function contribution(hd::BayesianHistoricalDecomposition{T}, var::Int, shock::Int;
                      stat::Union{Symbol,Int}=:mean) where {T}
    1 <= var <= length(hd.variables) || throw(ArgumentError(
        "contribution: variable index $var out of bounds (1:$(length(hd.variables)))."))
    1 <= shock <= length(hd.shock_names) || throw(ArgumentError(
        "contribution: shock index $shock out of bounds (1:$(length(hd.shock_names)))."))

    if stat === :mean
        return hd.point_estimate[:, var, shock]
    elseif stat === :median
        med_idx = findfirst(q -> isapprox(q, T(0.5); atol=T(1e-6)), hd.quantile_levels)
        med_idx === nothing && throw(ArgumentError(
            "contribution: stat=:median requires 0.5 in hd.quantile_levels (got $(hd.quantile_levels))"))
        return hd.quantiles[:, var, shock, med_idx]
    elseif stat isa Int
        1 <= stat <= length(hd.quantile_levels) || throw(ArgumentError(
            "contribution: quantile index $stat out of bounds (1:$(length(hd.quantile_levels)))."))
        return hd.quantiles[:, var, shock, stat]
    else
        throw(ArgumentError("stat must be :mean, :median, or a quantile index (Int)"))
    end
end

function contribution(hd::BayesianHistoricalDecomposition, var::String, shock::String; stat=:mean)
    var_idx = findfirst(==(var), hd.variables)
    shock_idx = findfirst(==(shock), hd.shock_names)
    isnothing(var_idx) && throw(ArgumentError("Variable '$var' not found"))
    isnothing(shock_idx) && throw(ArgumentError("Shock '$shock' not found"))
    contribution(hd, var_idx, shock_idx; stat=stat)
end

"""
    total_shock_contribution(hd::AbstractHistoricalDecomposition, var) -> Vector

Compute the sum of historical contributions from all structural shocks to a target variable
at each effective sample period.

# Arguments
- `hd::AbstractHistoricalDecomposition`: Frequentist or Bayesian historical decomposition result.
- `var::Union{Int,String}`: Variable index or variable name in `hd.variables`.

# Returns
- `Vector{T}`: Length-`T_eff` vector equal to the sum of all shock contributions (posterior point estimates for [`BayesianHistoricalDecomposition`](@ref)).
"""
function total_shock_contribution(hd::HistoricalDecomposition{T}, var::Int) where {T}
    1 <= var <= length(hd.variables) || throw(ArgumentError(
        "total_shock_contribution: variable index $var out of bounds (1:$(length(hd.variables)))."))
    vec(sum(hd.contributions[:, var, :], dims=2))
end

function total_shock_contribution(hd::HistoricalDecomposition, var::String)
    var_idx = findfirst(==(var), hd.variables)
    isnothing(var_idx) && throw(ArgumentError("Variable '$var' not found"))
    total_shock_contribution(hd, var_idx)
end

function total_shock_contribution(hd::BayesianHistoricalDecomposition{T}, var::Int) where {T}
    1 <= var <= length(hd.variables) || throw(ArgumentError(
        "total_shock_contribution: variable index $var out of bounds (1:$(length(hd.variables)))."))
    vec(sum(hd.point_estimate[:, var, :], dims=2))
end

function total_shock_contribution(hd::BayesianHistoricalDecomposition, var::String)
    var_idx = findfirst(==(var), hd.variables)
    isnothing(var_idx) && throw(ArgumentError("Variable '$var' not found"))
    total_shock_contribution(hd, var_idx)
end

"""
    verify_decomposition(hd::HistoricalDecomposition; tol=1e-10) -> Bool

Verify that the sum of shock contributions plus initial conditions matches the actual series
within tolerance `tol` across all variables and periods.

# Arguments
- `hd::HistoricalDecomposition{T}`: Frequentist historical decomposition result.

# Keyword Arguments
- `tol::T=T(1e-10)`: Maximum absolute reconstruction discrepancy permitted (`T(1e-6)` for [`BayesianHistoricalDecomposition`](@ref)).

# Returns
- `Bool`: `true` if every variable satisfies `maximum(abs.(reconstructed .- actual)) <= tol`.

# Examples
```julia
hd = historical_decomposition(model, horizon)
@assert verify_decomposition(hd) "Decomposition identity failed"
```
"""
function verify_decomposition(hd::HistoricalDecomposition{T}; tol::T=T(1e-10)) where {T}
    n_vars = length(hd.variables)
    for i in 1:n_vars
        total_contrib = total_shock_contribution(hd, i)
        reconstructed = total_contrib .+ hd.initial_conditions[:, i]
        max_diff = maximum(abs.(reconstructed .- hd.actual[:, i]))
        max_diff > tol && return false
    end
    true
end

"""
    verify_decomposition(hd::BayesianHistoricalDecomposition; tol=1e-6) -> Bool

Verify that mean contributions + mean initial_conditions ≈ actual (approximately, due to averaging).
"""
function verify_decomposition(hd::BayesianHistoricalDecomposition{T}; tol::T=T(1e-6)) where {T}
    n_vars = length(hd.variables)
    for i in 1:n_vars
        total_contrib = total_shock_contribution(hd, i)
        reconstructed = total_contrib .+ hd.initial_point_estimate[:, i]
        max_diff = maximum(abs.(reconstructed .- hd.actual[:, i]))
        max_diff > tol && return false
    end
    true
end

# =============================================================================
# Publication-Quality Show Methods
# =============================================================================

# Display helpers are defined in display_utils.jl

function Base.show(io::IO, hd::HistoricalDecomposition{T}) where {T}
    n_vars = length(hd.variables)
    n_shocks = length(hd.shock_names)

    sample_span = (hd.dates !== nothing && length(hd.dates) >= hd.T_eff && hd.T_eff > 0) ?
        "$(hd.dates[1]) – $(hd.dates[hd.T_eff])" : "1 – $(hd.T_eff)"
    # Specification table
    spec_data = Any[
        "Identification method" string(hd.method);
        "Variables" n_vars;
        "Shocks" n_shocks;
        "Sample (adjusted)" sample_span;
        "Time periods" hd.T_eff
    ]
    hd.n_effective > 0 && (spec_data = vcat(spec_data, ["Accepted rotations" hd.n_effective]))
    _pretty_table(io, spec_data;
        title = "Historical Decomposition",
        column_labels = ["Specification", ""],
        alignment = [:l, :r],
    )

    # Summary statistics for each variable
    summary_data = Matrix{Any}(undef, n_vars, n_shocks + 2)
    for i in 1:n_vars
        summary_data[i, 1] = hd.variables[i]
        for j in 1:n_shocks
            summary_data[i, j + 1] = _fmt(mean(abs.(hd.contributions[:, i, j])); digits=4)
        end
        summary_data[i, end] = _fmt(mean(abs.(hd.initial_conditions[:, i])); digits=4)
    end

    col_labels = vcat(["Variable"], ["shock: " * s for s in hd.shock_names], ["Initial"])
    _pretty_table(io, summary_data;
        title = "Contribution Summary (mean absolute contribution)",
        column_labels = col_labels,
        alignment = vcat([:l], fill(:r, n_shocks + 1)),
    )

    # Verification status. Pointwise-median set-ID HD need not add up (Fry–Pagan).
    status = if hd.n_effective > 0
        "Not required (pointwise median)"
    else
        verify_decomposition(hd) ? "Passed" : "FAILED"
    end
    conc_data = Any["Decomposition identity" status]
    _pretty_table(io, conc_data;
        column_labels = ["", ""],
        alignment = [:l, :l],
    )
end

function Base.show(io::IO, hd::BayesianHistoricalDecomposition{T}) where {T}
    n_vars = length(hd.variables)
    n_shocks = length(hd.shock_names)
    nq = length(hd.quantile_levels)

    # Specification table
    q_str = join([_quantile_pct_label(q) for q in hd.quantile_levels], ", ")
    sample_span = (hd.dates !== nothing && length(hd.dates) >= hd.T_eff && hd.T_eff > 0) ?
        "$(hd.dates[1]) – $(hd.dates[hd.T_eff])" : "1 – $(hd.T_eff)"
    spec_data = Any[
        "Identification method" string(hd.method);
        "Variables" n_vars;
        "Shocks" n_shocks;
        "Sample (adjusted)" sample_span;
        "Time periods" hd.T_eff;
        "Quantiles" q_str
    ]
    if hd.n_requested > 0 && hd.n_failed > 0   # MC honesty (#244)
        spec_data = vcat(spec_data,
            Any["Effective draws" "$(hd.n_effective)/$(hd.n_requested) ($(hd.n_failed) dropped)"])
    end
    _pretty_table(io, spec_data;
        title = "Bayesian Historical Decomposition",
        column_labels = ["Specification", ""],
        alignment = [:l, :r],
    )

    # Summary statistics for each variable (posterior means)
    summary_data = Matrix{Any}(undef, n_vars, n_shocks + 2)
    for i in 1:n_vars
        summary_data[i, 1] = hd.variables[i]
        for j in 1:n_shocks
            summary_data[i, j + 1] = _fmt(mean(abs.(hd.point_estimate[:, i, j])); digits=4)
        end
        summary_data[i, end] = _fmt(mean(abs.(hd.initial_point_estimate[:, i])); digits=4)
    end

    col_labels = vcat(["Variable"], ["shock: " * s for s in hd.shock_names], ["Initial"])
    _pretty_table(io, summary_data;
        title = "Posterior Mean Contribution Summary (mean absolute)",
        column_labels = col_labels,
        alignment = vcat([:l], fill(:r, n_shocks + 1)),
    )
    _manifest_footer(io, hd.manifest)
end
