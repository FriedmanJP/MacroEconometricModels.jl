# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
VAR estimation via OLS with StatsAPI interface.
"""


# =============================================================================
# Core Estimation
# =============================================================================

"""
    estimate_var(Y::AbstractMatrix{T}, p::Int; check_stability::Bool=true,
                 varnames::Union{Vector{String},Nothing}=nothing,
                 dates::Union{Nothing,Vector{String}}=nothing) -> VARModel{T}

Estimate VAR(p) via OLS: ``Y_t = c + A_1 Y_{t-1} + \\dots + A_p Y_{t-p} + u_t``.

# Arguments
- `Y::AbstractMatrix{T}`: Data matrix (`T_obs × n`).
- `p::Int`: Number of lags.

# Keyword Arguments
- `check_stability::Bool=true`: Emit a warning if the estimated VAR companion matrix is non-stationary.
- `varnames::Union{Vector{String},Nothing}=nothing`: Optional variable names (defaults to `["y1", ..., "yn"]`).
- `dates::Union{Nothing,Vector{String}}=nothing`: Optional length-`T_obs` observation date labels attached to the model.

# Returns
- `VARModel{T}`: Estimated VAR with coefficients, residuals, ML covariance matrix, and information criteria.
"""
function estimate_var(Y::AbstractMatrix{T}, p::Int; check_stability::Bool=true,
                      varnames::Union{Vector{String},Nothing}=nothing,
                      dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
    _validate_data(Y, "Y")
    T_obs, n = size(Y)
    validate_var_inputs(T_obs, n, p)
    dates !== nothing && length(dates) != T_obs && throw(ArgumentError(
        "dates length ($(length(dates))) must equal number of observations ($T_obs)"))

    Y_eff, X = construct_var_matrices(Y, p)
    T_eff, k = size(Y_eff, 1), size(X, 2)

    # OLS: B = (X'X)⁻¹X'Y (preserve element precision T, e.g. Float32)
    T_eff_T = T(T_eff)
    B = Matrix{T}(robust_inv(X'X) * (X' * Y_eff))
    U = Y_eff - X * B

    # Residual covariance, ML estimate (denominator T_eff). This is the right choice for the
    # information criteria and the Gaussian log-likelihood. Coefficient standard errors instead
    # use the small-sample dof-adjusted covariance U'U/(T_eff−k) inside `vcov` (audit F-01:
    # the previous `max(T_eff-k, T_eff)` could never select T_eff−k, so SEs were too small).
    Sigma = Matrix{T}((U'U) ./ T_eff_T)

    # Information criteria (ML estimate). Penalty uses the *system* parameter
    # count n·k = n(1 + n p) (Lütkepohl 2005 eq. 4.3.2),
    # not the per-equation regressor count k = 1+n p. The latter under-penalizes
    # by a factor ~n and makes select_lag_order return max_p on short samples (#522).
    Sigma_ml = Sigma
    log_det = T(logdet_safe(Sigma_ml))
    k_sys = T(n * k)
    aic = T(log_det + T(2) * k_sys / T_eff_T)
    bic = T(log_det + k_sys * log(T_eff_T) / T_eff_T)
    hqic = T(log_det + T(2) * k_sys * log(log(T_eff_T)) / T_eff_T)

    vn = something(varnames, ["y$i" for i in 1:n])
    dts = dates === nothing ? nothing : copy(dates)
    model = VARModel(Y, p, B, U, Sigma, aic, bic, hqic, vn, dts)

    # Check stationarity via companion matrix eigenvalues
    if check_stability
        F = companion_matrix(B, n, p)
        max_modulus = maximum(abs.(eigvals(F)))
        if max_modulus >= one(T)
            @warn "Estimated VAR is non-stationary (max eigenvalue modulus = $(round(max_modulus, digits=4))). " *
                  "Consider differencing the data or using a VECM specification."
        end
    end

    model
end

@float_fallback estimate_var Y

"""Estimate VAR from DataFrame. Use `vars` to select columns."""
function estimate_var(df::DataFrame, p::Int; vars::Vector{Symbol}=Symbol[], check_stability::Bool=true)
    vn = isempty(vars) ? String.(names(df)) : String.(vars)
    data = isempty(vars) ? Matrix(df) : Matrix(df[:, vars])
    estimate_var(Float64.(data), p; check_stability=check_stability, varnames=vn)
end

# =============================================================================
# StatsAPI Interface
# =============================================================================

StatsAPI.fit(::Type{VARModel}, Y::AbstractMatrix, p::Int) = estimate_var(Y, p)
StatsAPI.fit(::Type{VARModel}, df::DataFrame, p::Int; vars::Vector{Symbol}=Symbol[]) =
    estimate_var(df, p; vars=vars)

StatsAPI.coef(model::VARModel) = model.B
StatsAPI.residuals(model::VARModel) = model.U
StatsAPI.dof(model::VARModel) = length(model.B)
StatsAPI.dof_residual(model::VARModel) = size(model.U, 1) - size(model.B, 1)
StatsAPI.nobs(model::VARModel) = size(model.Y, 1)
StatsAPI.aic(model::VARModel) = model.aic
StatsAPI.bic(model::VARModel) = model.bic
StatsAPI.islinear(::VARModel) = true

"""Covariance of vectorized coefficients: Σ̂_dof ⊗ (X'X)⁻¹ with the dof-adjusted Σ̂_dof = U'U/(T_eff−k)."""
function StatsAPI.vcov(model::VARModel{T}) where {T}
    _, X = construct_var_matrices(model.Y, model.p)
    T_eff, k = size(X, 1), size(X, 2)
    dof = T_eff > k ? T_eff - k : T_eff          # small-sample adjustment for coefficient SEs
    Sigma_dof = (model.U' * model.U) / T(dof)
    kron(Sigma_dof, robust_inv(X'X))
end

"""In-sample fitted values."""
StatsAPI.predict(model::VARModel) = @view(model.Y[(model.p+1):end, :]) - model.U

"""Out-of-sample forecasts for `steps` periods."""
function StatsAPI.predict(model::VARModel{T}, steps::Int) where {T}
    steps < 1 && throw(ArgumentError("steps must be positive"))

    n, p, B = nvars(model), model.p, model.B
    forecasts = Matrix{T}(undef, steps, n)
    intercept = @view B[1, :]
    A = extract_ar_coefficients(B, n, p)
    # History ring buffer (last `p` observations); shifted in place each step rather than
    # rebuilt with `vcat`. (#210 box C)
    history = copy(model.Y[(end-p+1):end, :])

    @inbounds for h in 1:steps
        y_hat = copy(intercept)
        for lag in 1:p
            y_hat .+= A[lag] * @view(history[end-lag+1, :])
        end
        forecasts[h, :] = y_hat
        # In-place ring shift: drop the oldest row, append `y_hat` as the newest.
        for r in 1:(p - 1)
            @views history[r, :] .= history[r + 1, :]
        end
        @views history[p, :] .= y_hat
    end
    forecasts
end

"""R² for each equation."""
function StatsAPI.r2(model::VARModel{T}) where {T}
    Y_eff = @view model.Y[(model.p+1):end, :]
    [1 - var(@view(model.U[:, i])) / var(@view(Y_eff[:, i])) for i in 1:nvars(model)]
end

"""Gaussian log-likelihood."""
function StatsAPI.loglikelihood(model::VARModel{T}) where {T}
    n, T_eff = nvars(model), effective_nobs(model)
    -T(T_eff * n / 2) * log(T(2π)) - T(T_eff / 2) * logdet_safe(model.Sigma) - T(T_eff * n / 2)
end

StatsAPI.stderror(model::VARModel) = _safe_diag_se(vcov(model))

"""Confidence intervals at given level (default 68%, `DEFAULT_CI_MACRO`)."""
function StatsAPI.confint(model::VARModel{T}; level::Real=DEFAULT_CI_MACRO) where {T}
    lv = _validate_conf_level(level)
    B_vec, se = vec(model.B), stderror(model)
    crit = T(quantile(TDist(dof_residual(model)), 1 - (1 - lv) / 2))
    hcat(B_vec .- crit .* se, B_vec .+ crit .* se)
end

# =============================================================================
# Model Selection
# =============================================================================

# =============================================================================
# Forecasting
# =============================================================================

"""
    forecast(model::VARModel, h; ci_method=:bootstrap, n_boot=500, conf_level=DEFAULT_CI_MACRO,
             stationary_only=false, rng=Random.default_rng(), seed=nothing) -> VARForecast{T}

Forecast from VAR model for `h` steps ahead with optional confidence intervals.

The point forecast iterates the VAR recursion forward using the estimated
coefficients and the last `p` observations. Confidence bands are formed by one
of:

- `:bootstrap` (default) — **Kilian (1998) bootstrap-B**. Each replication draws
  a pseudo-sample `Y*` by resampling the residuals and iterating the VAR with the
  point estimate, **re-estimates** the coefficients on `Y*`, and then simulates
  the future path from the *true* last-`p` observations using the re-estimated
  coefficients plus fresh resampled future shocks. This propagates both future
  innovation uncertainty and coefficient-estimation uncertainty, so the bands are
  wider (and closer to nominal coverage in small samples) than a residual-only
  bootstrap. Cost: `n_boot` VAR re-estimations.
- `:analytic` — Lütkepohl (2005, §3.5) known-coefficient forecast MSE
  `Σ_y(h) = Σ_{i=0}^{h-1} Φ_i Σ_u Φ_i'` with symmetric Gaussian bands
  `point ± z·√diag`. This ignores coefficient-estimation uncertainty (the leading
  asymptotic term); use `:bootstrap` for finite-sample parameter uncertainty.
- `:none` — point forecast only (zero-width bands).

# Arguments
- `model::VARModel{T}`: Estimated VAR model.
- `h::Int`: Forecast horizon (number of steps ahead).

# Keyword Arguments
- `ci_method::Symbol=:bootstrap`: Confidence interval method (`:bootstrap`, `:analytic`, or `:none`).
- `n_boot::Int=500`: Number of bootstrap replications when `ci_method=:bootstrap`.
- `conf_level::Real=DEFAULT_CI_MACRO`: Nominal confidence level for intervals (default `0.68`).
- `stationary_only::Bool=false`: Reject bootstrap draws whose re-estimated companion matrix is non-stationary.
- `rng::AbstractRNG=Random.default_rng()`: Random number generator for bootstrap resampling.
- `seed::Union{Integer,Nothing}=nothing`: Optional integer seed overriding `rng`.

# Returns
`VARForecast{T}` with point forecasts and CIs.

# Examples
```julia
model = estimate_var(Y, 4)
fc = forecast(model, 12)  # 12-step ahead forecast with bootstrap-B CIs
```
"""
function forecast(model::VARModel{T}, h::Int;
                  ci_method::Symbol=:bootstrap,
                  n_boot::Int=500,
                  conf_level::Real=DEFAULT_CI_MACRO,
                  stationary_only::Bool=false,
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Integer,Nothing}=nothing) where {T}
    rng = _resolve_repro_rng(rng, seed)
    h < 1 && throw(ArgumentError("Forecast horizon must be positive"))
    _validate_conf_level(conf_level)
    ci_method ∈ (:none, :bootstrap, :analytic) ||
        throw(ArgumentError("ci_method must be :none, :bootstrap, or :analytic"))

    n = nvars(model)
    p = model.p
    point = predict(model, h)

    ci_lower = zeros(T, h, n)
    ci_upper = zeros(T, h, n)

    sim_draws = nothing
    if ci_method == :bootstrap
        T_eff = effective_nobs(model)
        k = ncoefs(model)
        # Center residuals and apply Stine (1987) finite-sample dof rescaling √(T_eff / (T_eff - k))
        U_res = model.U .- mean(model.U; dims=1)
        if T_eff > k
            U_res .*= sqrt(T(T_eff) / T(T_eff - k))
        end
        Y_init = model.Y[1:p, :]                     # first p obs seed the pseudo-sample
        last_p = model.Y[(end - p + 1):end, :]       # true origin for the forward path
        sim = Array{T,3}(undef, n_boot, h, n)

        rep = 0
        attempts = 0
        max_attempts = stationary_only ? 20 * n_boot : n_boot
        while rep < n_boot && attempts < max_attempts
            attempts += 1
            # Bootstrap-B: rebuild a pseudo-sample from the point estimate, re-estimate.
            U_boot = U_res[rand(rng, 1:T_eff, T_eff), :]
            Y_boot = _simulate_var(Y_init, model.B, U_boot, T_eff + p)
            m_star = _suppress_warnings(() -> estimate_var(Y_boot, p; check_stability=false))
            if stationary_only
                max_mod = maximum(abs.(eigvals(companion_matrix(m_star.B, n, p))))
                max_mod >= one(T) && continue        # discard explosive re-estimate
            end
            # Forward path from the TRUE last-p obs with the re-estimated coefficients.
            future = U_res[rand(rng, 1:T_eff, h), :]
            path = _simulate_var(last_p, m_star.B, future, p + h)
            rep += 1
            @inbounds sim[rep, :, :] = @view path[(p + 1):(p + h), :]
        end
        if rep == 0
            throw(ConvergenceError(
                "forecast(::VARModel): 0/$n_boot $(stationary_only ? "stationary " : "")bootstrap forecast draws obtained after $attempts attempts — model may be explosive; disable stationary_only or inspect VAR stability.";
                iters=attempts))
        end
        if rep < n_boot
            @warn "Only $rep/$n_boot $(stationary_only ? "stationary " : "")bootstrap forecast draws obtained after $attempts attempts"
            sim = sim[1:rep, :, :]
        end
        sim_draws = sim  # retain for panel-space quantile mapping (#524)

        alpha_half = (1 - T(conf_level)) / 2
        for hi in 1:h, j in 1:n
            d = @view sim[:, hi, j]
            ci_lower[hi, j] = quantile(d, alpha_half)
            ci_upper[hi, j] = quantile(d, 1 - alpha_half)
        end

    elseif ci_method == :analytic
        # Lütkepohl §3.5 known-coefficient forecast MSE via the MA(∞) coefficients
        # Φ_0 = I, Φ_i = Σ_{j=1}^{min(i,p)} Φ_{i-j} A_j (eq. 2.1.22).
        A = extract_ar_coefficients(model.B, n, p)
        Phi = Vector{Matrix{T}}(undef, h)            # Phi[i+1] = Φ_i, i = 0 … h-1
        Phi[1] = Matrix{T}(I, n, n)
        for i in 1:(h - 1)
            acc = zeros(T, n, n)
            for j in 1:min(i, p)
                acc .+= Phi[i - j + 1] * A[j]
            end
            Phi[i + 1] = acc
        end
        z = T(quantile(Normal(), 1 - (1 - T(conf_level)) / 2))
        mse = zeros(T, n, n)
        for hi in 1:h
            mse .+= Phi[hi] * model.Sigma * Phi[hi]'
            for j in 1:n
                se = sqrt(max(mse[j, j], zero(T)))
                ci_lower[hi, j] = point[hi, j] - z * se
                ci_upper[hi, j] = point[hi, j] + z * se
            end
        end
    end

    fc_dates = model.dates === nothing ? nothing : copy(model.dates)
    VARForecast{T}(point, ci_lower, ci_upper, h, ci_method, T(conf_level), model.varnames, sim_draws, fc_dates)
end

"""
    select_lag_order(Y::AbstractMatrix{T}, max_p::Int; criterion::Symbol=:bic) -> Int

Select optimal VAR lag order in `1:max_p` via an information criterion (`:aic`, `:bic`, or `:hqic`).

All candidates are estimated on the common sample `t = max_p + 1, ..., T` (Lütkepohl
2005 §4.3): each candidate `p` drops the same `max_p` initial
conditions, so the `log det Σ̃` terms are computed on identical data and the
criteria are comparable across `p`. Ragged per-candidate samples bias the
selection toward `max_p` on short samples.

# Arguments
- `Y::AbstractMatrix{T}`: `T_obs × n` multivariate time-series matrix.
- `max_p::Int`: Maximum candidate lag order (`>= 1`).

# Keyword Arguments
- `criterion::Symbol=:bic`: Information criterion minimized across `1:max_p` (`:aic`, `:bic`, or `:hqic`).

# Returns
- `Int`: Selected optimal lag order `p` in `1:max_p`.
"""
function select_lag_order(Y::AbstractMatrix{T}, max_p::Int; criterion::Symbol=:bic) where {T<:AbstractFloat}
    _validate_data(Y, "Y")
    max_p < 1 && throw(ArgumentError("max_p must be positive"))
    criterion in (:aic, :bic, :hqic) || throw(ArgumentError("Unknown criterion: $criterion"))
    T_obs, n = size(Y)
    n < 1 && throw(ArgumentError("Number of variables must be positive, got n=$n"))
    max_feasible_p = fld(T_obs - 2, n + 1)
    max_feasible_p < 1 && throw(ArgumentError(
        "Not enough observations (T=$T_obs, n=$n) to estimate even VAR(1) via OLS (need T > $(n + 2))."))
    eff_max_p = min(max_p, max_feasible_p)

    ic = map(1:eff_max_p) do p
        m = _suppress_warnings(() -> estimate_var(@view(Y[(eff_max_p - p + 1):end, :]), p; check_stability=false))
        criterion == :aic ? m.aic : criterion == :bic ? m.bic : m.hqic
    end
    argmin(ic)
end
