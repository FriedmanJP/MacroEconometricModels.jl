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
    pv = T(ccdf(Chisq(df), m.J_stat))
    HansenJTestResult{T}(m.J_stat, pv, df, pv < T(0.05), "")
end

# =============================================================================
# Moment Functions
# =============================================================================

"""
    autocovariance_moments(data::AbstractMatrix{T}; lags::Int=1, standardize::Bool=false) -> Vector{T}

Compute standard DSGE moment vector from data matrix.

When `standardize=false` (default): returns `[upper-triangle variance-covariance elements;
diagonal autocovariances at each lag]` (`k*(k+1)/2 + k*lags` moments).

When `standardize=true`: returns `[strictly off-diagonal correlations (i < j); diagonal
autocorrelations at each lag]` (`k*(k-1)/2 + k*lags` non-trivial moments, excluding the
`k` constant-1 diagonal entries so they do not inflate overidentification degrees of freedom).

# Arguments
- `data` --- T_obs x k data matrix
- `lags` --- number of autocovariance lags (default: 1)
- `standardize` --- scale-normalize to non-trivial correlations / autocorrelations (default: false)
"""
function autocovariance_moments(data::AbstractMatrix{T}; lags::Int=1,
                                standardize::Bool=false) where {T<:AbstractFloat}
    n, k = size(data)
    means = vec(mean(data, dims=1))
    data_c = data .- means'

    # Per-variable sample variances (1/n), used for optional standardization.
    vars = T[dot(data_c[:, i], data_c[:, i]) / n for i in 1:k]

    moments = T[]

    # Contemporaneous block: full upper triangle (i <= j) when unstandardized;
    # strictly off-diagonal correlations (i < j) when standardized (drops constant-1 diag).
    for i in 1:k
        j_start = standardize ? (i + 1) : i
        for j in j_start:k
            cov_ij = dot(data_c[:, i], data_c[:, j]) / n
            if standardize
                denom = sqrt(max(vars[i], eps(T)) * max(vars[j], eps(T)))
                push!(moments, cov_ij / denom)
            else
                push!(moments, cov_ij)
            end
        end
    end

    # Diagonal autocovariances / autocorrelations at each lag (1/n divisor)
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
    autocovariance_moment_contributions(data::AbstractMatrix{T}; lags::Int=1,
                                        standardize::Bool=false) -> Matrix{T}

Per-observation moment influence contributions matching [`autocovariance_moments`](@ref).

Returns an `n × q` matrix `H` whose per-column mean equals
`autocovariance_moments(data; lags, standardize)` and whose long-run covariance equals the
asymptotic covariance `Ω` of the moment vector.

- When `standardize=false`: `q = k*(k+1)/2 + k*lags`; contributions are
  `(x_{t,i} − x̄_i)(x_{t,j} − x̄_j)` and `1{t>ℓ}(x_{t,i} − x̄_i)(x_{t−ℓ,i} − x̄_i)`.
- When `standardize=true`: `q = k*(k-1)/2 + k*lags` (drops constant-1 diagonals) and
  includes the exact delta-method denominator influence terms for sample correlations
  `z_{t,i} z_{t,j} + ρ̂_{ij}(1 − (z_{t,i}² + z_{t,j}²)/2)` and sample autocorrelations
  `1{t>ℓ} z_{t,i} z_{t−ℓ,i} + r̂_i(ℓ)(1 − z_{t,i}²)`, giving exact zero variance on
  identically correlated series and matching Bartlett's asymptotic variance formula.

# Arguments
- `data` --- T_obs × k data matrix
- `lags` --- number of autocovariance lags (default: 1)
- `standardize` --- match `autocovariance_moments(...; standardize=true)` with delta-method IF
"""
function autocovariance_moment_contributions(data::AbstractMatrix{T}; lags::Int=1,
                                             standardize::Bool=false) where {T<:AbstractFloat}
    n, k = size(data)
    means = vec(mean(data, dims=1))
    data_c = data .- means'
    vars = T[dot(data_c[:, i], data_c[:, i]) / n for i in 1:k]
    q = standardize ? (k * (k - 1) ÷ 2 + k * lags) : (k * (k + 1) ÷ 2 + k * lags)
    H = zeros(T, n, q)
    col = 0
    if standardize
        Z = Matrix{T}(undef, n, k)
        @inbounds for i in 1:k
            inv_sd = inv(sqrt(max(vars[i], eps(T))))
            for t in 1:n
                Z[t, i] = data_c[t, i] * inv_sd
            end
        end
        # Off-diagonal correlations (i < j) with exact delta-method variance adjustment
        for i in 1:k
            for j in (i + 1):k
                col += 1
                rho_ij = dot(@view(Z[:, i]), @view(Z[:, j])) / n
                @inbounds for t in 1:n
                    zi = Z[t, i]
                    zj = Z[t, j]
                    H[t, col] = zi * zj + rho_ij * (one(T) - T(0.5) * (zi * zi + zj * zj))
                end
            end
        end
        # Diagonal autocorrelations with exact delta-method variance adjustment
        for lag in 1:lags
            for i in 1:k
                col += 1
                r_il = dot(@view(Z[(lag+1):n, i]), @view(Z[1:(n-lag), i])) / n
                @inbounds for t in 1:n
                    zi = Z[t, i]
                    num_t = t > lag ? (zi * Z[t - lag, i]) : zero(T)
                    H[t, col] = num_t + r_il * (one(T) - zi * zi)
                end
            end
        end
    else
        # Variance-covariance block, i <= j (matches autocovariance_moments loop order)
        for i in 1:k
            for j in i:k
                col += 1
                @views H[:, col] .= data_c[:, i] .* data_c[:, j]
            end
        end
        # Diagonal autocovariance block, same order as autocovariance_moments
        for lag in 1:lags
            for i in 1:k
                col += 1
                @inbounds for t in (lag+1):n
                    H[t, col] = data_c[t, i] * data_c[t-lag, i]
                end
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

# Safe central/one-sided finite-difference Jacobian for SMM: never replaces NaN/Inf
# with 1e10 (which would explode D and collapse SEs toward zero).
function _smm_safe_jacobian(f::Function, x::AbstractVector{T}, m::Int;
                            step::T=T(1e-7)) where {T<:AbstractFloat}
    k = length(x)
    f0 = f(x)
    J = zeros(T, m, k)
    for j in 1:k
        xp = copy(x); xp[j] += step
        xm = copy(x); xm[j] -= step
        fp = f(xp)
        fm = f(xm)
        ok_p = all(isfinite, fp)
        ok_m = all(isfinite, fm)
        if ok_p && ok_m
            @views J[:, j] .= (fp .- fm) ./ (T(2) * step)
        elseif ok_p && all(isfinite, f0)
            @views J[:, j] .= (fp .- f0) ./ step
        elseif ok_m && all(isfinite, f0)
            @views J[:, j] .= (f0 .- fm) ./ step
        end
    end
    J
end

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

    sim_ratio >= 1 || throw(ArgumentError(
        "estimate_smm: sim_ratio must be ≥ 1, got sim_ratio=$sim_ratio."))
    max_iter > 0 || throw(ArgumentError(
        "estimate_smm: max_iter must be positive, got max_iter=$max_iter."))
    tol_T > 0 || throw(ArgumentError(
        "estimate_smm: tol must be positive, got tol=$tol_T."))
    weighting in (:identity, :two_step, :iterated) || throw(ArgumentError(
        "estimate_smm: unknown weighting method :$weighting — choose :identity, :two_step, or :iterated."))

    n_obs = size(data_T, 1)
    n_params = length(theta0_T)
    T_sim = sim_ratio * n_obs

    bw = bandwidth

    # Compute data moments
    m_data = moments_fn(data_T)
    n_moments = length(m_data)

    n_moments >= n_params || throw(IdentificationError(
        "estimate_smm: order condition fails with n_moments=$n_moments < n_params=$n_params — supply at least $n_params moment conditions.";
        rank=n_moments, required_rank=n_params))

    # Set up parameter transform (validate bounds and nudge exact boundary theta0 to interior)
    has_bounds = bounds !== nothing
    if has_bounds
        theta0_int = _nudge_to_interior(bounds, theta0_T, "estimate_smm")
        phi0 = to_unconstrained(bounds, theta0_int)
    else
        phi0 = copy(theta0_T)
    end

    # SMM objective: Q(theta) = g(theta)' W g(theta) where g(theta) = m_data - m_sim(theta)
    function smm_moment_discrepancy(theta_or_phi)
        theta = has_bounds ? to_constrained(bounds, theta_or_phi) : theta_or_phi
        sim_data = simulator_fn(theta, T_sim, burn; rng=copy(rng))
        m_sim = moments_fn(Matrix{T_type}(sim_data))
        m_data .- m_sim
    end

    function smm_objective(phi, W)
        g = smm_moment_discrepancy(phi)
        all(isfinite, g) || return T_type(Inf)
        val = dot(g, W * g)
        isfinite(val) ? val : T_type(Inf)
    end

    function _smm_minimize(obj_fn, start_phi)
        res = _minimize_unconstrained(obj_fn, start_phi;
            method=:nelder_mead, iterations=max_iter, f_reltol=tol_T)
        if !res.converged
            res_lbfgs = _minimize_unconstrained(obj_fn, start_phi;
                method=:lbfgs, ad=:auto, iterations=max_iter, f_reltol=tol_T)
            if res_lbfgs.minimum < res.minimum
                res = res_lbfgs
            end
        end
        res
    end

    # ------------------------------------------------------------------
    # Step 1: Identity weighting
    # ------------------------------------------------------------------
    W1 = Matrix{T_type}(I, n_moments, n_moments)
    result1 = _smm_minimize(phi -> smm_objective(phi, W1), phi0)

    phi_hat = result1.minimizer
    converged = result1.converged
    iterations = result1.iterations

    # ------------------------------------------------------------------
    # Step 2+: Optimal (:two_step) or Iterated (:iterated) weighting
    # ------------------------------------------------------------------
    if weighting in (:two_step, :iterated) && contributions_fn === nothing
        @warn "estimate_smm: :$weighting weighting requires `contributions_fn` (per-observation moment contributions whose column-mean equals moments_fn(data)) for a valid Ω; falling back to identity weighting."
    end
    use_optimal = weighting in (:two_step, :iterated) && contributions_fn !== nothing
    stored_method = use_optimal ? weighting : :identity

    if weighting == :two_step && use_optimal
        W2 = smm_weighting_matrix(data_T, contributions_fn; hac=hac, bandwidth=bw)
        result2 = _smm_minimize(phi -> smm_objective(phi, W2), phi_hat)
        phi_hat = result2.minimizer
        W_final = W2
        converged = result2.converged
        iterations += result2.iterations
    elseif weighting == :iterated && use_optimal
        # Iterated SMM: alternate model-implied weighting matrix W(θ^{(k-1)}) = Ω(θ^{(k-1)})⁻¹
        # (from simulated moment contributions at θ^{(k-1)}) and parameter minimization until
        # fixed-point convergence.
        W_data = smm_weighting_matrix(data_T, contributions_fn; hac=hac, bandwidth=bw)
        W_curr = W_data
        max_outer = min(max_iter, 15)
        iter_conv = false
        for outer in 1:max_outer
            theta_curr = has_bounds ? to_constrained(bounds, phi_hat) : phi_hat
            sim_curr = simulator_fn(theta_curr, T_sim, burn; rng=copy(rng))
            sim_mat = Matrix{T_type}(sim_curr)
            W_cand = if all(isfinite, sim_mat)
                try
                    Wc = smm_weighting_matrix(sim_mat, contributions_fn; hac=hac, bandwidth=bw)
                    all(isfinite, Wc) ? Wc : W_data
                catch _err
                    (_is_numerical_fallback_error(_err) || _err isa ArgumentError) || rethrow(_err)
                    W_data
                end
            else
                W_data
            end
            res_k = _smm_minimize(phi -> smm_objective(phi, W_cand), phi_hat)
            iterations += res_k.iterations
            theta_next = has_bounds ? to_constrained(bounds, res_k.minimizer) : res_k.minimizer
            step_diff = norm(theta_next .- theta_curr)
            phi_hat = res_k.minimizer
            W_curr = W_cand
            if step_diff < max(tol_T, T_type(1e-6)) && res_k.converged
                iter_conv = true
                break
            end
        end
        W_final = W_curr
        converged = iter_conv
    else
        W_final = W1
    end
    converged || _warn_nonconvergence("estimate_smm", iterations, max_iter)

    # Map back to constrained space
    theta_hat = has_bounds ? to_constrained(bounds, phi_hat) : phi_hat

    # Final moment discrepancy
    g_bar = smm_moment_discrepancy(phi_hat)

    # ------------------------------------------------------------------
    # Numerical Jacobian of simulated moments in unconstrained space when
    # bounded (never perturbs outside parameter bounds), mapped via delta method.
    # ------------------------------------------------------------------
    function sim_moments_work(work_vec)
        theta = has_bounds ? to_constrained(bounds, work_vec) : work_vec
        sim_data = simulator_fn(theta, T_sim, burn; rng=copy(rng))
        moments_fn(Matrix{T_type}(sim_data))
    end
    work_hat = has_bounds ? phi_hat : theta_hat
    D = _smm_safe_jacobian(sim_moments_work, work_hat, n_moments)

    # ------------------------------------------------------------------
    # Variance-covariance computation (rank-guarded; never fabricate finite SEs
    # from a ridge on zero-column or rank-deficient Jacobians)
    # ------------------------------------------------------------------
    # Simulation correction factor: (1 + 1/tau) accounts for simulation noise
    sim_correction = one(T_type) + one(T_type) / T_type(sim_ratio)

    col_norms = T_type[norm(@view D[:, j]) for j in 1:n_params]
    d_max_norm = maximum(col_norms; init=zero(T_type))
    bread = D' * W_final * D
    if !all(isfinite, bread)
        vcov_work = fill(T_type(NaN), n_params, n_params)
    else
        bread_sym = Symmetric((bread .+ bread') ./ 2)
        F_b = eigen(bread_sym)
        b_ev = F_b.values
        b_max = maximum(abs, b_ev; init=zero(T_type))
        tol_b = max(b_max * sqrt(eps(T_type)), eps(T_type)^2)
        if b_max <= eps(T_type)^2
            vcov_work = fill(T_type(NaN), n_params, n_params)
        else
            inv_ev = T_type[ev > tol_b ? one(T_type) / ev : zero(T_type) for ev in b_ev]
            bread_pinv = Matrix{T_type}(F_b.vectors * Diagonal(inv_ev) * F_b.vectors')
            if use_optimal
                # Efficient SMM (W = Omega^{-1}): V = (1 + 1/tau) * (D'WD)^{+} / n
                vcov_work = sim_correction * bread_pinv / T_type(n_obs)
            else
                # Sandwich: V = (1 + 1/tau) * (D'WD)^{+} D'W Omega W D (D'WD)^{+} / n
                Omega = contributions_fn !== nothing ?
                    smm_data_covariance(data_T, contributions_fn; hac=hac, bandwidth=bw) :
                    Matrix{T_type}(I, n_moments, n_moments)
                meat = D' * W_final * Omega * W_final * D
                vcov_work = sim_correction * (bread_pinv * meat * bread_pinv) / T_type(n_obs)
            end
            # Mark any unidentified coordinate (zero Jacobian column or non-trivial
            # nullspace projection) with NaN rather than returning 0 or ridge-fabricated SEs.
            if minimum(b_ev) <= tol_b
                for j in 1:n_params
                    zero_col = col_norms[j] <= sqrt(eps(T_type)) * max(d_max_norm, one(T_type))
                    null_load = zero(T_type)
                    @inbounds for k_ev in eachindex(b_ev)
                        if b_ev[k_ev] <= tol_b
                            null_load += F_b.vectors[j, k_ev]^2
                        end
                    end
                    if zero_col || null_load > T_type(1e-6)
                        vcov_work[j, :] .= T_type(NaN)
                        vcov_work[:, j] .= T_type(NaN)
                    end
                end
            end
        end
    end

    # Map unconstrained covariance back to constrained parameter space via diagonal ∂θ/∂φ
    # elementwise so 0.0 * NaN off-diagonals cannot pollute identified coordinates.
    vcov = if has_bounds
        d_jac = diag(transform_jacobian(bounds, phi_hat))
        V_out = Matrix{T_type}(undef, n_params, n_params)
        @inbounds for j in 1:n_params, i in 1:n_params
            V_out[i, j] = d_jac[i] * vcov_work[i, j] * d_jac[j]
        end
        V_out
    else
        copy(vcov_work)
    end
    vcov = (vcov + vcov') / 2

    # ------------------------------------------------------------------
    # J-statistic (Hansen overidentification test, Lee & Ingram 1991; Duffie & Singleton 1993):
    # J_SMM = (n / (1 + 1/tau)) * g_bar' W g_bar -> Chisq(q - k) under H0.
    # ------------------------------------------------------------------
    J_stat, J_pvalue = if n_moments > n_params
        J = (T_type(n_obs) / sim_correction) * dot(g_bar, W_final * g_bar)
        J = max(J, zero(T_type))
        df = n_moments - n_params
        (J, use_optimal ? T_type(ccdf(Chisq(df), J)) : T_type(NaN))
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
