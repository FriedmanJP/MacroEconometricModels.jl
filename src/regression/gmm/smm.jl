# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Simulated Method of Moments (SMM) estimation.

References:
- Ruge-Murcia, F. (2012). "Estimating Nonlinear DSGE Models by the Simulated Method
  of Moments." Journal of Economic Dynamics and Control, 36(6), 914-938.
- Lee, B.-S. & Ingram, B. F. (1991). "Simulation Estimation of Time-Series Models."
  Journal of Econometrics, 47(2-3), 197-205.
"""


# =============================================================================
# SMMModel Type
# =============================================================================

"""
    SMMModel{T} <: AbstractGMMModel

Simulated Method of Moments estimator.

Shares the `AbstractGMMModel` interface with `GMMModel` --- `coef`, `vcov`, `nobs`,
`stderror`, `show`, `refs`, `report`, `j_test` all work.

# Fields
- `theta::Vector{T}` --- estimated parameters
- `vcov::Matrix{T}` --- asymptotic covariance matrix
- `n_moments::Int` --- number of moment conditions
- `n_params::Int` --- number of parameters
- `n_obs::Int` --- number of data observations
- `weighting::GMMWeighting{T}` --- weighting specification
- `W::Matrix{T}` --- final weighting matrix
- `g_bar::Vector{T}` --- moment discrepancy at solution
- `J_stat::T` --- Hansen J-test statistic
- `J_pvalue::T` --- J-test p-value
- `converged::Bool` --- convergence flag
- `iterations::Int` --- optimizer iterations
- `sim_ratio::Int` --- tau = simulation periods / data periods
"""
struct SMMModel{T<:AbstractFloat} <: AbstractGMMModel
    theta::Vector{T}
    vcov::Matrix{T}
    n_moments::Int
    n_params::Int
    n_obs::Int
    weighting::GMMWeighting{T}
    W::Matrix{T}
    g_bar::Vector{T}
    J_stat::T
    J_pvalue::T
    converged::Bool
    iterations::Int
    sim_ratio::Int
    manifest::Union{ReproManifest,Nothing}

    function SMMModel{T}(theta, vcov, n_moments, n_params, n_obs, weighting, W,
                          g_bar, J_stat, J_pvalue, converged, iterations,
                          sim_ratio, manifest::Union{ReproManifest,Nothing}=nothing) where {T<:AbstractFloat}
        length(theta) == n_params || throw(DimensionMismatch(
            "SMMModel: length(theta)=$(length(theta)) does not match n_params=$n_params — supply a parameter vector of length $n_params."))
        size(vcov) == (n_params, n_params) || throw(DimensionMismatch(
            "SMMModel: size(vcov)=$(size(vcov)) does not match ($n_params, $n_params) — supply a $n_params × $n_params covariance matrix."))
        size(W) == (n_moments, n_moments) || throw(DimensionMismatch(
            "SMMModel: size(W)=$(size(W)) does not match ($n_moments, $n_moments) — supply an $n_moments × $n_moments weighting matrix."))
        length(g_bar) == n_moments || throw(DimensionMismatch(
            "SMMModel: length(g_bar)=$(length(g_bar)) does not match n_moments=$n_moments — supply a moment vector of length $n_moments."))
        n_moments >= n_params || throw(IdentificationError(
            "SMMModel: order condition fails with n_moments=$n_moments < n_params=$n_params — supply at least $n_params moment conditions.";
            rank=n_moments, required_rank=n_params))
        sim_ratio >= 1 || throw(ArgumentError(
            "SMMModel: sim_ratio must be ≥ 1, got sim_ratio=$sim_ratio — set sim_ratio to at least 1."))
        new{T}(theta, vcov, n_moments, n_params, n_obs, weighting, W,
               g_bar, J_stat, J_pvalue, converged, iterations, sim_ratio, manifest)
    end
end

# =============================================================================
# StatsAPI Interface
# =============================================================================

StatsAPI.coef(m::SMMModel) = m.theta
StatsAPI.vcov(m::SMMModel) = m.vcov
StatsAPI.nobs(m::SMMModel) = m.n_obs
StatsAPI.dof(m::SMMModel) = m.n_params
StatsAPI.islinear(::SMMModel) = false
StatsAPI.stderror(m::SMMModel) = sqrt.(max.(diag(m.vcov), zero(eltype(m.theta))))

is_overidentified(m::SMMModel) = m.n_moments > m.n_params
overid_df(m::SMMModel) = m.n_moments - m.n_params

function StatsAPI.confint(m::SMMModel{T}; level::Real=DEFAULT_CI_MICRO) where {T}
    lv = _validate_conf_level(level)
    se = stderror(m)
    z = T(_conf_z(lv))
    hcat(m.theta .- z .* se, m.theta .+ z .* se)
end

# =============================================================================
# Display
# =============================================================================

function Base.show(io::IO, m::SMMModel{T};
                   conf_level::Real=DEFAULT_CI_MICRO) where {T}
    banner = m.converged ? nothing :
        "Warning: Convergence not achieved after $(m.iterations) iterations."
    left_pairs = Pair{String,Any}[
        "Parameters" => m.n_params,
        "Moments"    => m.n_moments,
        "Weighting"  => string(m.weighting.method),
        "Converged"  => _yesno(m.converged),
        "Iterations" => m.iterations,
    ]
    right_pairs = Pair{String,Any}[
        "Number of obs"  => m.n_obs,
        "Sim ratio (τ)"  => m.sim_ratio,
    ]
    if is_overidentified(m)
        pv_str = isnan(m.J_pvalue) ? "n/a" : _format_pvalue(m.J_pvalue)
        push!(right_pairs, "Hansen J($(overid_df(m)))" => _fmt(m.J_stat))
        push!(right_pairs, "Prob > J" => pv_str)
    else
        push!(right_pairs, "Overid. df" => 0)
    end
    _estimation_header(io, "SMM Estimation Result", left_pairs, right_pairs;
                       banner_warning=banner)

    se = stderror(m)
    param_names = ["θ[$i]" for i in 1:m.n_params]
    _coef_table(io, "Coefficients", param_names, m.theta, se;
                dist=:z, level=conf_level)
    _degenerate_fit_banner(io, m.theta)
    if is_overidentified(m) && isnan(m.J_pvalue)
        _show_note(io, "Note: the J-statistic under identity weighting is not χ²-distributed; " *
                       "the p-value is invalid — use two-step weighting for the J-test.")
    end
    _sig_legend(io)
    _manifest_footer(io, m.manifest)
end

# =============================================================================
# J-Test
# =============================================================================

"""
    test_hansen_j(m::SMMModel{T}) -> HansenJTestResult{T}

Hansen's J-test for overidentifying restrictions on an SMM model.

H0: All moment conditions are valid (E[g(theta_0)] = 0)
H1: Some moment conditions are violated

The p-value is COMPUTED here from the stored J statistic
(`1 - cdf(Chisq(df), J)`), never echoed: `estimate_smm` stores `NaN`
(and records `:identity` weighting) whenever `W` is not efficient, and
under `:identity` no valid χ² p-value exists (same M-29 policy as
`test_hansen_j(::GMMModel)`).

# Returns
[`HansenJTestResult`](@ref) (`<: StatsAPI.HypothesisTest`).
"""
function test_hansen_j(m::SMMModel{T}) where {T}
    df = overid_df(m)
    if df <= 0
        return HansenJTestResult{T}(zero(T), one(T), 0, false,
                "Model is just-identified, J-test not applicable")
    end
    if m.weighting.method == :identity
        return HansenJTestResult{T}(m.J_stat, T(NaN), df, false,
                "J-statistic under identity weighting is not χ²-distributed; " *
                "p-value invalid — re-estimate with efficient weighting")
    end
    pv = T(1 - cdf(Chisq(df), m.J_stat))
    HansenJTestResult{T}(m.J_stat, pv, df, pv < T(0.05), "")
end

# =============================================================================
# Moment Functions
# =============================================================================

"""
    autocovariance_moments(data::AbstractMatrix{T}; lags::Int=1, standardize::Bool=false) -> Vector{T}

Compute standard DSGE moment vector from data matrix.

Returns: `[upper-triangle variance-covariance elements; diagonal autocovariances at each lag]`

For k variables, lags L: `k*(k+1)/2 + k*L` moments total.

When `standardize=true`, variance-covariance elements become correlations
(diagonal → 1) and lag autocovariances become autocorrelations. This prevents
level-scale variables (e.g. capital stock) from dominating the SMM objective.

# Arguments
- `data` --- T_obs x k data matrix
- `lags` --- number of autocovariance lags (default: 1)
- `standardize` --- scale-normalize to correlations / autocorrelations (default: false)
"""
function autocovariance_moments(data::AbstractMatrix{T}; lags::Int=1,
                                standardize::Bool=false) where {T<:AbstractFloat}
    n, k = size(data)
    means = vec(mean(data, dims=1))
    data_c = data .- means'

    # Per-variable sample variances (1/n), used for optional standardization.
    vars = T[dot(data_c[:, i], data_c[:, i]) / n for i in 1:k]

    moments = T[]

    # Upper triangle of variance-covariance matrix (1/n divisor)
    for i in 1:k
        for j in i:k
            cov_ij = dot(data_c[:, i], data_c[:, j]) / n
            if standardize
                denom = sqrt(max(vars[i], eps(T)) * max(vars[j], eps(T)))
                push!(moments, cov_ij / denom)
            else
                push!(moments, cov_ij)
            end
        end
    end

    # Diagonal autocovariances at each lag (1/n divisor)
    for lag in 1:lags
        for i in 1:k
            acov = dot(data_c[(lag+1):n, i], data_c[1:(n-lag), i]) / n
            if standardize
                push!(moments, acov / max(vars[i], eps(T)))
            else
                push!(moments, acov)
            end
        end
    end

    moments
end

autocovariance_moments(data::AbstractMatrix{<:Real}; kwargs...) =
    autocovariance_moments(Float64.(data); kwargs...)

"""
    autocovariance_moment_contributions(data::AbstractMatrix{T}; lags::Int=1) -> Matrix{T}

Per-observation moment contributions matching [`autocovariance_moments`](@ref).

Returns an `n × q` matrix `H` whose per-column mean is *exactly* the moment vector
`autocovariance_moments(data; lags)` (same column ordering: variance-covariance block
`i ≤ j` first, then the diagonal autocovariance block for each lag). This decomposes
each moment into the per-observation influence contributions needed for a valid SMM
long-run (HAC) moment covariance `Ω` — evaluating a demeaning moment function one row
at a time yields identically-zero rows and a degenerate `Ω`.

For `k` variables and `L` lags: `q = k*(k+1)/2 + k*L` columns. The variance-covariance
contribution is `(x_{t,i} − x̄_i)(x_{t,j} − x̄_j)`; the lag-`ℓ` autocovariance
contribution is `(x_{t,i} − x̄_i)(x_{t−ℓ,i} − x̄_i)` for `t > ℓ` and `0` otherwise (so
the `/n` divisor of `autocovariance_moments` is reproduced by the column mean).

# Arguments
- `data` --- T_obs × k data matrix
- `lags` --- number of autocovariance lags (default: 1)
- `standardize` --- match `autocovariance_moments(...; standardize=true)` scaling
"""
function autocovariance_moment_contributions(data::AbstractMatrix{T}; lags::Int=1,
                                             standardize::Bool=false) where {T<:AbstractFloat}
    n, k = size(data)
    means  = vec(mean(data, dims=1))
    data_c = data .- means'
    vars = T[dot(data_c[:, i], data_c[:, i]) / n for i in 1:k]
    q = k * (k + 1) ÷ 2 + k * lags
    H = zeros(T, n, q)
    col = 0
    # Variance-covariance block, i <= j (matches autocovariance_moments loop order)
    for i in 1:k
        for j in i:k
            col += 1
            scale = standardize ? sqrt(max(vars[i], eps(T)) * max(vars[j], eps(T))) : one(T)
            @views H[:, col] .= (data_c[:, i] .* data_c[:, j]) ./ scale
        end
    end
    # Diagonal autocovariance block, same order as autocovariance_moments
    for lag in 1:lags
        for i in 1:k
            col += 1
            scale = standardize ? max(vars[i], eps(T)) : one(T)
            @inbounds for t in (lag+1):n
                H[t, col] = (data_c[t, i] * data_c[t-lag, i]) / scale  # 0 for t<=lag ⇒ column mean uses /n divisor
            end
        end
    end
    H
end

autocovariance_moment_contributions(data::AbstractMatrix{<:Real}; kwargs...) =
    autocovariance_moment_contributions(Float64.(data); kwargs...)

# =============================================================================
# Weighting Matrix
# =============================================================================

"""
    _moment_covariance(H; hac, bandwidth) -> Matrix{T}

Internal: long-run covariance of the per-observation moment contributions `H`
(an `n × q` matrix). Shared by `smm_weighting_matrix` (inverted) and
`smm_data_covariance` (raw). `long_run_covariance` demeans internally.
"""
function _moment_covariance(H::AbstractMatrix{T};
                             hac::Bool=true, bandwidth::Int=0) where {T<:AbstractFloat}
    if hac
        lrcov(H; bandwidth=(bandwidth == 0 ? :andrews : bandwidth), kernel=:bartlett)
    else
        Hc = H .- mean(H, dims=1)
        (Hc' * Hc) / size(H, 1)
    end
end

"""
    smm_weighting_matrix(data::AbstractMatrix{T}, contributions_fn::Function;
                          hac::Bool=true, bandwidth::Int=0) -> Matrix{T}

Compute the optimal SMM weighting matrix `W = Ω⁻¹` from per-observation moment
contributions. `Ω` is the long-run (Bartlett-HAC) covariance of `contributions_fn(data)`.

# Arguments
- `data` — T_obs × k data matrix
- `contributions_fn` — function returning the `n × q` matrix of per-observation moment
  contributions whose column-mean equals the moment vector (e.g.
  [`autocovariance_moment_contributions`](@ref)); NOT the mean moment vector
- `hac` — use HAC (Newey-West/Bartlett) long-run covariance (default: true)
- `bandwidth` — HAC bandwidth, 0 = automatic (Newey-West 1994)

Inversion uses `safe_cholesky` (minimal jitter only if `Ω` is not positive-definite),
replacing the previous blanket `1e-8·I` regularization.
"""
function smm_weighting_matrix(data::AbstractMatrix{T}, contributions_fn::Function;
                               hac::Bool=true, bandwidth::Int=0) where {T<:AbstractFloat}
    Omega = _moment_covariance(contributions_fn(data); hac=hac, bandwidth=bandwidth)
    Omega_sym = Hermitian((Omega + Omega') / 2)
    # Guarded inversion: safe_cholesky adds minimal scale-relative jitter ONLY if Ω is
    # not positive-definite (removes the old 1e-8·I blanket fallback). W = Ω⁻¹ = L⁻ᵀL⁻¹.
    L = safe_cholesky(Matrix{T}(Omega_sym); silent=true)
    Linv = inv(L)
    Matrix{T}(Linv' * Linv)
end

"""
    smm_data_covariance(data::AbstractMatrix{T}, contributions_fn::Function;
                          hac::Bool=true, bandwidth::Int=0) -> Matrix{T}

Compute the long-run covariance `Ω` of the per-observation moment contributions
`contributions_fn(data)` (`n × q`) for the sandwich SE formula.
"""
function smm_data_covariance(data::AbstractMatrix{T}, contributions_fn::Function;
                              hac::Bool=true, bandwidth::Int=0) where {T<:AbstractFloat}
    _moment_covariance(contributions_fn(data); hac=hac, bandwidth=bandwidth)
end

# =============================================================================
# SMM Estimation
# =============================================================================

"""
    estimate_smm(simulator_fn, moments_fn, theta0, data;
                 sim_ratio=5, burn=100, weighting=:two_step,
                 contributions_fn=nothing, bounds=nothing,
                 hac=true, bandwidth=0, max_iter=1000, tol=nothing,
                 seed=nothing, rng=Random.default_rng()) -> SMMModel{T}

Estimate parameters via Simulated Method of Moments.

Minimizes `Q(theta) = (m_data - m_sim(theta))' W (m_data - m_sim(theta))` where
`m_data` are data moments and `m_sim(theta)` are simulated moments.

# Arguments
- `simulator_fn(theta, T_periods, burn; rng)` --- simulates T_periods obs after discarding burn
- `moments_fn(data) -> Vector{T}` --- computes moment vector from any T x k data matrix
- `theta0` --- initial parameter guess
- `data` --- observed data matrix (T x k)

# Keyword Arguments
- `sim_ratio::Int=5`: simulation length ratio (simulation periods / data periods).
- `burn::Int=100`: burn-in periods discarded by `simulator_fn`.
- `weighting::Symbol=:two_step`: weighting scheme (`:identity` or `:two_step`).
- `contributions_fn::Union{Nothing,Function}=nothing`: returns the ``n \\times q`` matrix of
  per-observation moment contributions whose column mean equals `moments_fn(data)`
  (e.g. `d -> autocovariance_moment_contributions(d; lags=1)`). Required for a valid
  two-step optimal weighting matrix ``\\Omega^{-1}`` and sandwich SEs; when `nothing`,
  two-step falls back to identity weighting (with a warning) and SEs use ``\\Omega = I``.
- `bounds::Union{Nothing,ParameterTransform}=nothing`: optional parameter bounds.
- `hac::Bool=true`: use HAC covariance estimation for the weighting matrix.
- `bandwidth::Int=0`: HAC bandwidth (`0` selects automatic bandwidth).
- `max_iter::Int=1000`: maximum optimizer iterations.
- `tol::Union{Nothing,Real}=nothing`: convergence tolerance (defaults to `default_abstol(T)`).
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.
- `rng=Random.default_rng()`: random number generator (copied inside objective for common random numbers).

# References
- Ruge-Murcia (2012), Lee & Ingram (1991)
"""
function estimate_smm(simulator_fn::Function, moments_fn::Function,
                      theta0::AbstractVector, data::AbstractMatrix;
                      sim_ratio::Int=5, burn::Int=100,
                      weighting::Symbol=:two_step,
                      contributions_fn::Union{Nothing,Function}=nothing,
                      bounds::Union{Nothing,ParameterTransform}=nothing,
                      hac::Bool=true, bandwidth::Int=0,
                      max_iter::Int=1000, tol::Union{Nothing,Real}=nothing,
                      seed::Union{Integer,Nothing}=nothing,
                      rng=Random.default_rng())
    rng = _resolve_repro_rng(rng, seed)
    T_type = eltype(data) <: AbstractFloat ? eltype(data) : Float64
    data_T = Matrix{T_type}(data)
    theta0_T = T_type.(theta0)
    tol_T = tol === nothing ? default_abstol(T_type) : T_type(tol)

    n_obs = size(data_T, 1)
    n_params = length(theta0_T)
    T_sim = sim_ratio * n_obs

    # HAC bandwidth: with genuine per-observation moment contributions the automatic
    # Newey-West (1994) selector inside long_run_covariance is well-defined, so pass the
    # requested bandwidth through (0 ⇒ auto-select). (The old ad-hoc default worked
    # around a NaN caused by the degenerate single-row contribution bug, now fixed.)
    bw = bandwidth

    # Compute data moments
    m_data = moments_fn(data_T)
    n_moments = length(m_data)

    n_moments >= n_params || throw(IdentificationError(
        "estimate_smm: order condition fails with n_moments=$n_moments < n_params=$n_params — supply at least $n_params moment conditions.";
        rank=n_moments, required_rank=n_params))

    # Set up parameter transform
    has_bounds = bounds !== nothing
    if has_bounds
        phi0 = to_unconstrained(bounds, theta0_T)
    else
        phi0 = copy(theta0_T)
    end

    # SMM objective: Q(theta) = g(theta)' W g(theta) where g(theta) = m_data - m_sim(theta)
    # CRITICAL: use copy(rng) so the same random draws are used every call,
    # making m_sim(theta) a deterministic function of theta for smooth optimization.
    function smm_moment_discrepancy(theta_or_phi)
        theta = has_bounds ? to_constrained(bounds, theta_or_phi) : theta_or_phi
        sim_data = simulator_fn(theta, T_sim, burn; rng=copy(rng))
        m_sim = moments_fn(Matrix{T_type}(sim_data))
        m_data .- m_sim
    end

    function smm_objective(phi, W)
        g = smm_moment_discrepancy(phi)
        dot(g, W * g)
    end

    # ------------------------------------------------------------------
    # Step 1: Identity weighting
    # ------------------------------------------------------------------
    W1 = Matrix{T_type}(I, n_moments, n_moments)
    obj1(phi) = smm_objective(phi, W1)

    # Primary: NelderMead (derivative-free, robust for simulation-based objectives)
    result1 = _minimize_unconstrained(obj1, phi0;
        method=:nelder_mead, iterations=max_iter, f_reltol=tol_T)
    if !result1.converged
        # Fallback: LBFGS
        result1_lbfgs = _minimize_unconstrained(obj1, phi0;
            method=:lbfgs, ad=:auto, iterations=max_iter, f_reltol=tol_T)
        if result1_lbfgs.minimum < result1.minimum
            result1 = result1_lbfgs
        end
    end

    phi_hat = result1.minimizer
    converged = result1.converged
    iterations = result1.iterations

    # ------------------------------------------------------------------
    # Step 2: Optimal weighting (if two_step AND contributions_fn available)
    # ------------------------------------------------------------------
    if weighting == :two_step && contributions_fn === nothing
        @warn "estimate_smm: two-step weighting requires `contributions_fn` (per-observation moment contributions whose column-mean equals moments_fn(data)) for a valid Ω; falling back to identity weighting."
    end
    use_optimal = weighting == :two_step && contributions_fn !== nothing
    # The stored weighting honestly records what W was: any non-efficient path
    # (explicit :identity, or the silent two-step fallback above) is :identity,
    # so j_test/show report the M-29 NaN policy instead of a χ² p-value.
    stored_method = use_optimal ? weighting : :identity
    if use_optimal
        W2 = smm_weighting_matrix(data_T, contributions_fn; hac=hac, bandwidth=bw)

        obj2(phi) = smm_objective(phi, W2)
        result2 = _minimize_unconstrained(obj2, phi_hat;
            method=:nelder_mead, iterations=max_iter, f_reltol=tol_T)
        if !result2.converged
            result2_lbfgs = _minimize_unconstrained(obj2, phi_hat;
                method=:lbfgs, ad=:auto, iterations=max_iter, f_reltol=tol_T)
            if result2_lbfgs.minimum < result2.minimum
                result2 = result2_lbfgs
            end
        end

        phi_hat = result2.minimizer
        W_final = W2
        converged = result2.converged
        iterations += result2.iterations
    else
        W_final = W1
    end
    converged || _warn_nonconvergence("estimate_smm", iterations, max_iter)

    # Map back to constrained space
    theta_hat = has_bounds ? to_constrained(bounds, phi_hat) : phi_hat

    # Final moment discrepancy
    g_bar = smm_moment_discrepancy(phi_hat)

    # ------------------------------------------------------------------
    # Numerical Jacobian of simulated moments w.r.t. theta
    # ------------------------------------------------------------------
    function sim_moments(theta)
        sim_data = simulator_fn(theta, T_sim, burn; rng=copy(rng))
        m = moments_fn(Matrix{T_type}(sim_data))
        # Replace NaN/Inf with large values to keep Jacobian finite
        replace!(x -> isfinite(x) ? x : T_type(1e10), m)
        m
    end
    D = numerical_gradient(sim_moments, theta_hat)

    # If Jacobian still contains non-finite values, fall back to zero (will produce
    # large SE but won't crash)
    if any(!isfinite, D)
        D = zeros(T_type, n_moments, n_params)
    end

    # ------------------------------------------------------------------
    # Variance-covariance computation
    # ------------------------------------------------------------------
    # Simulation correction factor: (1 + 1/tau) accounts for simulation noise
    sim_correction = one(T_type) + one(T_type) / T_type(sim_ratio)

    bread = D' * W_final * D
    # Regularize if needed to avoid singular matrix
    if any(!isfinite, bread) || det(bread) == zero(T_type)
        bread = bread + T_type(1e-8) * I
        # Replace any remaining NaN/Inf
        for i in eachindex(bread)
            if !isfinite(bread[i])
                bread[i] = zero(T_type)
            end
        end
        bread = bread + T_type(1e-8) * I
    end
    bread_inv = robust_inv(bread)

    if use_optimal
        # Efficient GMM (W = Omega^{-1}): V = (1 + 1/tau) * (D'WD)^{-1} / n
        vcov = sim_correction * bread_inv / T_type(n_obs)
    else
        # Sandwich: V = (1 + 1/tau) * (D'WD)^{-1} D'W Omega W D (D'WD)^{-1} / n
        # Ω from per-observation contributions when available; else the degenerate Ω = I
        # (documented, keeps SEs finite for legacy identity-weighting callers).
        Omega = contributions_fn !== nothing ?
            smm_data_covariance(data_T, contributions_fn; hac=hac, bandwidth=bw) :
            Matrix{T_type}(I, n_moments, n_moments)
        meat = D' * W_final * Omega * W_final * D
        vcov = sim_correction * (bread_inv * meat * bread_inv) / T_type(n_obs)
    end

    # NOTE: `D = ∂m_sim/∂θ` is already differentiated w.r.t. the CONSTRAINED parameters
    # `θ` (the simulator receives constrained values), so `vcov = (D'WD)^{-1}/n` is the
    # asymptotic covariance of θ̂ directly. No transform-Jacobian correction is applied:
    # doing so (`J θθ' with J=∂θ/∂φ`) would double-count the bounds map and deflate the
    # SEs by (∂θ/∂φ)² — a pre-existing bug that was masked by the previously-degenerate
    # weighting matrix (fixed alongside the optimal-weighting correction, #172).

    # Ensure symmetric
    vcov = (vcov + vcov') / 2

    # ------------------------------------------------------------------
    # J-statistic (Hansen overidentification test)
    # ------------------------------------------------------------------
    # The χ²(m−k) limit requires efficient weighting; under identity W the
    # quadratic form has no valid p-value (M-29 policy) — store NaN.
    J_stat, J_pvalue = if n_moments > n_params
        J = T_type(n_obs) * dot(g_bar, W_final * g_bar)
        J = max(J, zero(T_type))
        df = n_moments - n_params
        (J, use_optimal ? one(T_type) - cdf(Chisq(df), J) : T_type(NaN))
    else
        (zero(T_type), one(T_type))
    end

    weighting_spec = GMMWeighting{T_type}(stored_method, max_iter, tol_T)

    result = SMMModel{T_type}(
        theta_hat, vcov, n_moments, n_params, n_obs, weighting_spec,
        W_final, g_bar, J_stat, J_pvalue, converged, iterations, sim_ratio
    )
    return _with_manifest(result, capture_manifest(; seed=seed,
        settings=Dict{String,Any}("sim_ratio" => sim_ratio, "burn" => burn,
                                  "weighting" => String(weighting))))
end
