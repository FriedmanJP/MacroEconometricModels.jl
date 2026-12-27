# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Generalized Method of Moments (GMM) estimation framework.

Provides flexible GMM estimation with support for:
- One-step, two-step, and iterated GMM
- Optimal weighting matrix estimation with HAC correction
- Hansen's J-test for overidentification
- Numerical gradient computation

References:
- Hansen, L. P. (1982). "Large Sample Properties of Generalized Method of Moments
  Estimators." Econometrica, 50(4), 1029-1054.
- Newey, W. K., & McFadden, D. (1994). "Large Sample Estimation and Hypothesis
  Testing." Handbook of Econometrics, Vol. 4.
"""


# =============================================================================
# GMM Types
# =============================================================================

"""
    AbstractGMMModel <: StatsAPI.StatisticalModel

Abstract supertype for Generalized Method of Moments (GMM) and Simulated Method of
Moments (SMM) estimation results.

# See Also
[`GMMModel`](@ref), [`SMMModel`](@ref), [`estimate_gmm`](@ref)
"""
abstract type AbstractGMMModel <: StatsAPI.StatisticalModel end

"""
    GMMWeighting{T<:AbstractFloat}
    GMMWeighting(; method=:two_step, max_iter=100, tol=default_abstol(Float64))

GMM weighting matrix specification controlling one-step, two-step, iterated, or
continuously updated (CUE) estimation.

# Fields
- `method::Symbol`: weighting method (`:identity`, `:optimal`, `:two_step`, `:iterated`, or `:cue`).
- `max_iter::Int`: maximum iterations for iterated or CUE GMM.
- `tol::T`: convergence tolerance.

# Keyword Arguments
- `method::Symbol=:two_step`: weighting method for the convenience constructor.
- `max_iter::Int=100`: maximum iteration count (`>= 1`).
- `tol::Real=default_abstol(Float64)`: positive convergence tolerance.
"""
struct GMMWeighting{T<:AbstractFloat}
    method::Symbol
    max_iter::Int
    tol::T

    function GMMWeighting{T}(method::Symbol, max_iter::Int, tol::T) where {T<:AbstractFloat}
        method ∉ (:identity, :optimal, :two_step, :iterated, :cue) && throw(ArgumentError(
            "GMMWeighting: unknown weighting method :$method — choose :identity, :optimal, :two_step, :iterated, or :cue."))
        max_iter > 0 || throw(ArgumentError(
            "GMMWeighting: max_iter must be positive, got max_iter=$max_iter — set max_iter ≥ 1."))
        tol > 0 || throw(ArgumentError(
            "GMMWeighting: tol must be positive, got tol=$tol — set tol > 0 (e.g., 1e-8)."))
        new{T}(method, max_iter, tol)
    end
end

GMMWeighting(; method::Symbol=:two_step, max_iter::Int=100, tol::Real=default_abstol(Float64)) =
    GMMWeighting{Float64}(method, max_iter, Float64(tol))

"""
    GMMModel{T<:AbstractFloat} <: AbstractGMMModel

Generalized Method of Moments estimation result minimizing ``g(\\theta)' W g(\\theta)``
where ``g(\\theta) = \\frac{1}{n} \\sum_{i=1}^n g_i(\\theta)``.

# Fields
- `theta::Vector{T}`: estimated parameter vector.
- `vcov::Matrix{T}`: asymptotic covariance matrix of `theta`.
- `n_moments::Int`: number of moment conditions.
- `n_params::Int`: number of estimated parameters.
- `n_obs::Int`: number of observations.
- `weighting::GMMWeighting{T}`: weighting matrix specification.
- `W::Matrix{T}`: final weighting matrix.
- `g_bar::Vector{T}`: sample mean moment vector evaluated at `theta`.
- `J_stat::T`: Hansen overidentification J-test statistic.
- `J_pvalue::T`: p-value for Hansen's J-test.
- `converged::Bool`: optimizer convergence indicator.
- `iterations::Int`: number of iterations completed.
- `first_stage_F::T`: minimum excluded-instrument partial first-stage F-statistic when `X` and `Z` are supplied to [`estimate_gmm`](@ref); `NaN` otherwise.
- `j_df::Int`: effective overidentifying degrees of freedom used to compute `J_pvalue` (`max(eff_rank - n_params, 0)` when `Ω̂` is rank-deficient, else `n_moments - n_params`).
"""
struct GMMModel{T<:AbstractFloat} <: AbstractGMMModel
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
    first_stage_F::T
    j_df::Int

    function GMMModel{T}(theta::Vector{T}, vcov::Matrix{T}, n_moments::Int, n_params::Int,
                         n_obs::Int, weighting::GMMWeighting{T}, W::Matrix{T}, g_bar::Vector{T},
                         J_stat::T, J_pvalue::T, converged::Bool, iterations::Int,
                         first_stage_F::Real=T(NaN),
                         j_df::Int=(n_moments - n_params)) where {T<:AbstractFloat}
        length(theta) == n_params || throw(DimensionMismatch(
            "GMMModel: length(theta)=$(length(theta)) does not match n_params=$n_params — supply a parameter vector of length $n_params."))
        size(vcov) == (n_params, n_params) || throw(DimensionMismatch(
            "GMMModel: size(vcov)=$(size(vcov)) does not match ($n_params, $n_params) — supply a $n_params × $n_params covariance matrix."))
        size(W) == (n_moments, n_moments) || throw(DimensionMismatch(
            "GMMModel: size(W)=$(size(W)) does not match ($n_moments, $n_moments) — supply an $n_moments × $n_moments weighting matrix."))
        length(g_bar) == n_moments || throw(DimensionMismatch(
            "GMMModel: length(g_bar)=$(length(g_bar)) does not match n_moments=$n_moments — supply a moment vector of length $n_moments."))
        n_moments >= n_params || throw(IdentificationError(
            "GMMModel: order condition fails with n_moments=$n_moments < n_params=$n_params — supply at least $n_params moment conditions.";
            rank=n_moments, required_rank=n_params))
        J_stat >= 0 || throw(ArgumentError(
            "GMMModel: Hansen J-statistic must be non-negative, got J_stat=$J_stat — verify positive semi-definiteness of weighting matrix W."))
        # NaN marks an invalid p-value (J is not χ² under :identity weighting)
        (isnan(J_pvalue) || 0 <= J_pvalue <= 1) || throw(ArgumentError(
            "GMMModel: J_pvalue must lie in [0, 1] or be NaN, got J_pvalue=$J_pvalue — supply a valid χ² tail probability."))
        new{T}(theta, vcov, n_moments, n_params, n_obs, weighting, W, g_bar,
               J_stat, J_pvalue, converged, iterations, T(first_stage_F), j_df)
    end
end

GMMModel(theta::Vector{T}, vcov::Matrix{T}, n_moments::Int, n_params::Int,
         n_obs::Int, weighting::GMMWeighting{T}, W::Matrix{T}, g_bar::Vector{T},
         J_stat::T, J_pvalue::T, converged::Bool, iterations::Int,
         first_stage_F::Real=T(NaN), j_df::Int=(n_moments - n_params)) where {T<:AbstractFloat} =
    GMMModel{T}(theta, vcov, n_moments, n_params, n_obs, weighting, W, g_bar,
                J_stat, J_pvalue, converged, iterations, first_stage_F, j_df)

is_overidentified(model::GMMModel) = model.n_moments > model.n_params
overid_df(model::GMMModel) = model.n_moments - model.n_params

function Base.show(io::IO, m::GMMModel{T};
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
        "Number of obs" => m.n_obs,
    ]
    if is_overidentified(m)
        pv_str = isnan(m.J_pvalue) ? "n/a" : _format_pvalue(m.J_pvalue)
        push!(right_pairs, "Hansen J($(m.j_df))" => _fmt(m.J_stat))
        push!(right_pairs, "Prob > J" => pv_str)
    else
        push!(right_pairs, "Overid. df" => 0)
    end
    if isfinite(m.first_stage_F)
        push!(right_pairs, "1st-stage F" => _fmt(m.first_stage_F; digits=2))
    end
    _estimation_header(io, "GMM Estimation Result", left_pairs, right_pairs;
                       banner_warning=banner)

    # Coefficient table
    se = sqrt.(max.(diag(m.vcov), zero(T)))
    param_names = ["θ[$i]" for i in 1:m.n_params]
    _coef_table(io, "Coefficients", param_names, m.theta, se;
                dist=:z, level=conf_level)
    _degenerate_fit_banner(io, m.theta)

    if is_overidentified(m) && isnan(m.J_pvalue)
        _show_note(io, "Note: the J-statistic under identity weighting is not χ²-distributed; " *
                       "the p-value is invalid — use two-step/optimal weighting for the J-test.")
    end
    if isfinite(m.first_stage_F) && m.first_stage_F < T(10)
        _show_note(io, "Weak instruments: 1st-stage F = $(_fmt(m.first_stage_F; digits=2)) < 10 " *
                       "(Stock & Yogo 2005).")
    end
    _sig_legend(io)
end

# StatsAPI interface for GMMModel
StatsAPI.coef(model::GMMModel) = model.theta
StatsAPI.vcov(model::GMMModel) = model.vcov
StatsAPI.nobs(model::GMMModel) = model.n_obs
StatsAPI.dof(model::GMMModel) = model.n_params
StatsAPI.islinear(::GMMModel) = false
StatsAPI.stderror(model::GMMModel) = sqrt.(max.(diag(model.vcov), zero(eltype(model.vcov))))

function StatsAPI.confint(model::GMMModel{T}; level::Real=DEFAULT_CI_MICRO) where {T}
    lv = _validate_conf_level(level)
    se = stderror(model)
    z = T(_conf_z(lv))
    hcat(model.theta .- z .* se, model.theta .+ z .* se)
end

# =============================================================================
# Numerical Gradient
# =============================================================================

"""
    numerical_gradient(f::Function, x::AbstractVector{T}; step::T=T(1e-7)) -> Matrix{T}

Compute the numerical Jacobian of vector-valued function `f` at `x` using central finite
differences.

# Arguments
- `f::Function`: function mapping parameter vector `x` to a moment vector.
- `x::AbstractVector{T}`: evaluation point.

# Keyword Arguments
- `step::T=T(1e-7)`: central finite-difference step size.

# Returns
- `Matrix{T}`: ``n_{\\text{moments}} \\times n_{\\text{params}}`` Jacobian matrix.
"""
function numerical_gradient(f::Function, x::AbstractVector{T}; step::T=T(1e-7)) where {T<:AbstractFloat}
    n = length(x)
    f0 = f(x)
    m = length(f0)

    J = Matrix{T}(undef, m, n)

    @inbounds for j in 1:n
        x_plus = copy(x)
        x_minus = copy(x)
        x_plus[j] += step
        x_minus[j] -= step

        J[:, j] = (f(x_plus) - f(x_minus)) / (2 * step)
    end

    J
end

# =============================================================================
# GMM Objective Function
# =============================================================================

"""
    gmm_objective(moment_fn::Function, theta::AbstractVector{T}, data,
                  W::AbstractMatrix{T}) -> T

Compute GMM objective: Q(θ) = g(θ)'W g(θ)

where g(θ) = (1/n) Σᵢ gᵢ(θ,data)

Arguments:
- moment_fn: Function (theta, data) -> Matrix of moment conditions (n × q)
- theta: Parameter vector
- data: Data passed to moment function
- W: Weighting matrix (q × q)

Returns:
- GMM objective value
"""
function gmm_objective(moment_fn::Function, theta::AbstractVector{T}, data,
                       W::AbstractMatrix{T}) where {T<:AbstractFloat}
    G = moment_fn(theta, data)  # n × q matrix
    g_bar = vec(mean(G, dims=1))  # Sample mean of moments
    g_bar' * W * g_bar
end

# =============================================================================
# Weighting Matrix Estimation
# =============================================================================

"""
    identity_weighting(n_moments::Int, ::Type{T}=Float64) -> Matrix{T}

Construct an ``n_{\\text{moments}} \\times n_{\\text{moments}}`` identity weighting matrix
for one-step GMM estimation.

# Arguments
- `n_moments::Int`: number of moment conditions.
- `T::Type{<:AbstractFloat}=Float64`: element floating-point type.

# Returns
- `Matrix{T}`: identity matrix of size `(n_moments, n_moments)`.
"""
function identity_weighting(n_moments::Int, ::Type{T}=Float64) where {T<:AbstractFloat}
    Matrix{T}(I, n_moments, n_moments)
end

"""
Internal: compute optimal GMM weighting matrix `W = Ω̂⁻¹` alongside regularization flag,
effective numerical rank of `Ω̂`, and symmetrized `Ω̂`.
"""
function _optimal_weighting_matrix_info(moment_fn::Function, theta::AbstractVector{T}, data;
                                        hac::Bool=true, bandwidth::Int=0) where {T<:AbstractFloat}
    G = moment_fn(theta, data)  # n × q
    n, q = size(G)
    if n <= 1
        return (W=Matrix{T}(I, q, q), regularized=true, eff_rank=0, Omega=zeros(T, q, q))
    end

    # Demean
    G_demean = G .- mean(G, dims=1)

    if hac
        # HAC covariance with Newey-West kernel
        Omega = lrcov(G_demean; bandwidth=(bandwidth == 0 ? :andrews : bandwidth), kernel=:bartlett)
    else
        # Simple covariance (i.i.d. assumption)
        Omega = (G_demean' * G_demean) / n
    end

    # Ensure positive definite and invert with scale-relative ridge if near-singular
    Omega_mat = Matrix{T}(T(0.5) .* (Omega .+ Omega'))
    eigvals_O = eigvals(Symmetric(Omega_mat))
    max_ev = maximum(abs, eigvals_O; init=zero(T))
    if max_ev <= zero(T)
        return (W=Matrix{T}(I, q, q), regularized=true, eff_rank=0, Omega=Omega_mat)
    end
    tol_ev = max_ev * sqrt(eps(T))
    eff_rank = count(>(tol_ev), eigvals_O)
    if minimum(eigvals_O) < tol_ev
        ridge = max(max_ev * T(1e-8), floatmin(T))
        Omega_reg = Omega_mat + ridge * I
        W_reg = Matrix{T}(robust_inv(Symmetric(Omega_reg); silent=true,
                                     rcond_tol=T(100) * eps(T)))
        return (W=W_reg, regularized=true, eff_rank=eff_rank, Omega=Omega_mat)
    end

    W = Matrix{T}(robust_inv(Symmetric(Omega_mat); silent=true))
    return (W=W, regularized=false, eff_rank=q, Omega=Omega_mat)
end

"""
    optimal_weighting_matrix(moment_fn::Function, theta::AbstractVector{T}, data;
                             hac::Bool=true, bandwidth::Int=0) -> Matrix{T}

Compute the optimal GMM weighting matrix ``W = \\hat{\\Omega}^{-1}`` from demeaned
per-observation moment conditions, using Newey–West HAC covariance when `hac=true`
and i.i.d. sample covariance otherwise.

# Arguments
- `moment_fn::Function`: moment function `(theta, data) -> Matrix` of size ``n \\times q``.
- `theta::AbstractVector{T}`: current parameter vector.
- `data`: data object passed to `moment_fn`.

# Keyword Arguments
- `hac::Bool=true`: apply Bartlett-kernel HAC covariance estimation for serial correlation.
- `bandwidth::Int=0`: HAC lag truncation bandwidth (`0` selects Andrews automatic bandwidth).

# Returns
- `Matrix{T}`: ``q \\times q`` symmetric positive-definite optimal weighting matrix.
"""
function optimal_weighting_matrix(moment_fn::Function, theta::AbstractVector{T}, data;
                                  hac::Bool=true, bandwidth::Int=0) where {T<:AbstractFloat}
    _optimal_weighting_matrix_info(moment_fn, theta, data; hac=hac, bandwidth=bandwidth).W
end

# =============================================================================
# GMM Optimization
# =============================================================================

"""
    minimize_gmm(moment_fn::Function, theta0::AbstractVector{T}, data,
                 W::AbstractMatrix{T}; max_iter::Int=100, tol::T=T(1e-8)) -> NamedTuple

Minimize GMM objective using Optim.jl (LBFGS with NelderMead fallback).

Returns:
- theta: Minimizer
- objective: Final objective value
- converged: Convergence flag
- iterations: Number of iterations
"""
function minimize_gmm(moment_fn::Function, theta0::AbstractVector{T}, data,
                      W::AbstractMatrix{T}; max_iter::Int=100, tol::Real=default_abstol(T),
                      warn_nonconv::Bool=true) where {T<:AbstractFloat}
    tol_T = T(tol)
    obj(t) = gmm_objective(moment_fn, t, data, W)

    # Primary: LBFGS
    result = _minimize_unconstrained(obj, theta0;
        method=:lbfgs, ad=:auto, iterations=max_iter, f_reltol=tol_T)

    if !result.converged
        # Fallback: NelderMead
        result_nm = _minimize_unconstrained(obj, theta0;
            method=:nelder_mead, iterations=max_iter * 10, f_reltol=tol_T)
        if result_nm.minimum < result.minimum
            result = result_nm
        end
    end

    conv = result.converged
    iters = result.iterations
    warn_nonconv && (conv || _warn_nonconvergence("minimize_gmm", iters, max_iter))

    (theta=result.minimizer, objective=result.minimum,
     converged=conv, iterations=iters)
end

# =============================================================================
# Main GMM Estimation
# =============================================================================

"""
Evaluate the Continuous Updating Estimator (CUE) objective at `theta`:
`ḡ(θ)' S(θ)⁻¹ ḡ(θ)` where `S(θ)` is recomputed from `moment_fn(θ, data)`.
"""
function _gmm_cue_objective(theta::AbstractVector{T}, moment_fn::Function, data;
                            hac::Bool=true, bandwidth::Int=0,
                            fixed_bw::Union{Nothing,Int}=nothing) where {T<:AbstractFloat}
    G = moment_fn(theta, data)
    all(isfinite, G) || return T(Inf)
    n, q = size(G)
    g_bar = vec(mean(G, dims=1))
    if n <= 1
        return T(dot(g_bar, g_bar))
    end
    G_demean = G .- g_bar'
    Omega = if hac
        if fixed_bw !== nothing
            fixed_bw == 0 ? (G_demean' * G_demean) / n :
                lrcov(G_demean; bandwidth=fixed_bw, kernel=:bartlett)
        else
            lrcov(G_demean; bandwidth=(bandwidth == 0 ? :andrews : bandwidth), kernel=:bartlett)
        end
    else
        (G_demean' * G_demean) / n
    end
    all(isfinite, Omega) || return T(Inf)
    Omega_sym = Hermitian((Omega + Omega') / 2)
    eigvals_O = eigvals(Omega_sym)
    max_ev = maximum(abs, eigvals_O)
    max_ev <= zero(T) && return T(Inf)
    tol_ev = max_ev * sqrt(eps(T))
    W = if minimum(eigvals_O) < tol_ev
        ridge = max(max_ev * T(1e-8), floatmin(T))
        Omega_reg = Matrix{T}(Omega_sym) + ridge * I
        Matrix{T}(robust_inv(Symmetric(Omega_reg); silent=true,
                             rcond_tol=T(100) * eps(T)))
    else
        Matrix{T}(robust_inv(Matrix(Omega_sym); silent=true))
    end
    val = T(dot(g_bar, W * g_bar))
    isfinite(val) ? val : T(Inf)
end

"""Minimize the CUE objective `ḡ(θ)' S(θ)⁻¹ ḡ(θ)` directly with respect to `θ`."""
function _minimize_gmm_cue(moment_fn::Function, theta0::AbstractVector{T}, data;
                           hac::Bool=true, bandwidth::Int=0,
                           max_iter::Int=100, tol::Real=default_abstol(T)) where {T<:AbstractFloat}
    tol = T(tol)
    G0 = moment_fn(theta0, data)
    n_obs, n_moments = size(G0)
    if n_obs <= 1
        W1 = identity_weighting(n_moments, T)
        r1 = minimize_gmm(moment_fn, theta0, data, W1; max_iter=max_iter, tol=tol, warn_nonconv=false)
        return (theta=r1.theta, objective=r1.objective, converged=r1.converged, iterations=r1.iterations)
    end

    # Warm-start from 1-step identity GMM (avoids |θ| -> ∞ CUE plateaus) unless theta0 is already better
    W1 = identity_weighting(n_moments, T)
    r1 = minimize_gmm(moment_fn, theta0, data, W1; max_iter=max_iter, tol=tol, warn_nonconv=false)
    q_init = _gmm_cue_objective(theta0, moment_fn, data; hac=hac, bandwidth=bandwidth)
    q_step1 = _gmm_cue_objective(r1.theta, moment_fn, data; hac=hac, bandwidth=bandwidth)
    theta_curr = (isfinite(q_step1) && q_step1 <= q_init) ? copy(r1.theta) : copy(theta0)
    total_iter = r1.iterations
    converged = false
    best_obj = min(q_init, q_step1)

    if hac && bandwidth == 0
        # Hold discrete NW truncation lag fixed per smooth L-BFGS pass, updating if optimal bw shifts
        bw_curr = optimal_bandwidth_andrews(
            let Gc = moment_fn(theta_curr, data); Gc .- mean(Gc, dims=1) end;
            kernel=:bartlett
        )
        for _ in 1:3
            obj_pass(t) = _gmm_cue_objective(t, moment_fn, data; hac=true, fixed_bw=bw_curr)
            res = _minimize_unconstrained(obj_pass, theta_curr;
                method=:lbfgs, ad=:auto, iterations=max_iter, f_reltol=tol)
            total_iter += res.iterations
            cand = res.minimizer
            converged = res.converged
            if !converged
                res_nm = _minimize_unconstrained(obj_pass, theta_curr;
                    method=:nelder_mead, iterations=max_iter * 10, f_reltol=tol)
                total_iter += res_nm.iterations
                if res_nm.minimum < res.minimum
                    cand = res_nm.minimizer
                    converged = res_nm.converged
                end
            end
            theta_curr = Vector{T}(cand)
            G_new = moment_fn(theta_curr, data)
            bw_new = optimal_bandwidth_andrews(G_new .- mean(G_new, dims=1); kernel=:bartlett)
            best_obj = _gmm_cue_objective(theta_curr, moment_fn, data; hac=true, bandwidth=0)
            bw_new == bw_curr && break
            bw_curr = bw_new
        end
    else
        obj_direct(t) = _gmm_cue_objective(t, moment_fn, data; hac=hac, bandwidth=bandwidth)
        res = _minimize_unconstrained(obj_direct, theta_curr;
            method=:lbfgs, ad=:auto, iterations=max_iter, f_reltol=tol)
        total_iter += res.iterations
        cand = res.minimizer
        converged = res.converged
        best_obj = T(res.minimum)
        if !converged
            res_nm = _minimize_unconstrained(obj_direct, theta_curr;
                method=:nelder_mead, iterations=max_iter * 10, f_reltol=tol)
            total_iter += res_nm.iterations
            if res_nm.minimum < res.minimum
                cand = res_nm.minimizer
                converged = res_nm.converged
                best_obj = T(res_nm.minimum)
            end
        end
        theta_curr = Vector{T}(cand)
    end

    (theta=theta_curr, objective=best_obj, converged=converged, iterations=total_iter)
end

"""
    estimate_gmm(moment_fn::Function, theta0::AbstractVector{T}, data;
                 weighting::Symbol=:two_step, max_iter::Int=100,
                 tol::Real=default_abstol(T), hac::Bool=true, bandwidth::Int=0,
                 bounds::Union{Nothing,ParameterTransform}=nothing,
                 X=nothing, Z=nothing, endogenous=nothing) -> GMMModel{T}

Estimate parameters via Generalized Method of Moments, minimizing
``Q(\\theta) = g(\\theta)' W g(\\theta)`` where ``g(\\theta) = \\frac{1}{n} \\sum_{i=1}^n g_i(\\theta)``.

# Arguments
- `moment_fn::Function`: function `(theta, data) -> Matrix` returning ``n \\times q`` moment contributions.
- `theta0::AbstractVector{T}`: initial parameter vector.
- `data`: data passed to `moment_fn`.

# Keyword Arguments
- `weighting::Symbol=:two_step`: weighting method (`:identity`, `:optimal`, `:two_step`, `:iterated`, or `:cue`).
- `max_iter::Int=100`: maximum iterations for optimization and iterated GMM updates.
- `tol::Real=default_abstol(T)`: convergence tolerance.
- `hac::Bool=true`: use HAC covariance estimation for the optimal weighting matrix.
- `bandwidth::Int=0`: HAC bandwidth (`0` selects Andrews automatic bandwidth).
- `bounds::Union{Nothing,ParameterTransform}=nothing`: optional parameter bounds via [`ParameterTransform`](@ref); optimization runs in unconstrained space with delta-method standard errors.
- `X=nothing`: optional ``n \\times k`` regressor matrix for Stock–Yogo first-stage F diagnostics.
- `Z=nothing`: optional ``n \\times m`` instrument matrix paired with `X` for first-stage F diagnostics.
- `endogenous=nothing`: column indices of `X` treated as endogenous (defaults to all non-constant columns).

# Returns
- `GMMModel{T}`: estimation result with parameter estimates, asymptotic covariance, and Hansen J-test statistics.
"""
function estimate_gmm(moment_fn::Function, theta0::AbstractVector{T}, data;
                      weighting::Symbol=:two_step, max_iter::Int=100,
                      tol::Real=default_abstol(T), hac::Bool=true, bandwidth::Int=0,
                      bounds::Union{Nothing,ParameterTransform}=nothing,
                      X=nothing, Z=nothing,
                      endogenous=nothing) where {T<:AbstractFloat}
    tol_T = T(tol)
    n_params = length(theta0)

    # Get dimensions from initial moment evaluation
    has_bounds = bounds !== nothing
    theta0_eval = has_bounds ? _nudge_to_interior(bounds, theta0, "estimate_gmm") : Vector{T}(theta0)
    G0 = moment_fn(theta0_eval, data)
    n_obs, n_moments = size(G0)

    n_obs >= 1 || throw(ArgumentError("estimate_gmm: moment function returned 0 observations."))
    (n_obs == 1 || n_obs > n_params) || throw(ArgumentError(
        "estimate_gmm: need n_obs > n_params (got n_obs=$n_obs, n_params=$n_params)."))

    n_moments >= n_params || throw(IdentificationError(
        "estimate_gmm: order condition fails with n_moments=$n_moments < n_params=$n_params — supply at least $n_params moment conditions.";
        rank=n_moments, required_rank=n_params))

    # Set up parameter transform
    if has_bounds
        working_theta0 = to_unconstrained(bounds, theta0_eval)
        # Wrap moment function to work in unconstrained space
        working_fn = (phi, d) -> moment_fn(to_constrained(bounds, phi), d)
    else
        working_fn = moment_fn
        working_theta0 = theta0_eval
    end

    # Weighting specification
    weighting_spec = GMMWeighting{T}(weighting, max_iter, tol_T)
    w_regularized = false

    # Estimation based on weighting method
    if weighting == :identity
        # One-step GMM with identity weighting
        W = identity_weighting(n_moments, T)
        result = minimize_gmm(working_fn, working_theta0, data, W; max_iter=max_iter, tol=tol, warn_nonconv=false)
        theta_hat = result.theta
        W_final = W
        converged = result.converged
        iterations = result.iterations
        converged || _warn_nonconvergence("estimate_gmm (:identity)", iterations, max_iter)

    elseif weighting == :optimal || weighting == :two_step
        # Two-step efficient GMM: obtain consistent Step-1 identity estimate first so
        # W2 = Ω̂(θ̂₁)⁻¹ does not depend on an arbitrary starting value theta0.
        W1 = identity_weighting(n_moments, T)
        result1 = minimize_gmm(working_fn, working_theta0, data, W1; max_iter=max_iter, tol=tol, warn_nonconv=false)

        if n_obs == 1
            theta_hat = result1.theta
            W_final = W1
            w_regularized = true
            converged = result1.converged
            iterations = result1.iterations
            converged || _warn_nonconvergence("estimate_gmm (:$weighting)", iterations, max_iter)
        else
            w2_info = _optimal_weighting_matrix_info(working_fn, result1.theta, data; hac=hac, bandwidth=bandwidth)
            W2 = w2_info.W
            w_regularized = w2_info.regularized
            result2 = minimize_gmm(working_fn, result1.theta, data, W2; max_iter=max_iter, tol=tol, warn_nonconv=false)

            theta_hat = result2.theta
            W_final = W2
            converged = result2.converged
            iterations = result1.iterations + result2.iterations
            converged || _warn_nonconvergence("estimate_gmm (:$weighting)", result2.iterations, max_iter)
        end

    elseif weighting == :iterated
        # Iterated GMM: start from consistent 1-step identity estimate, alternate W(θ) and θ
        # until fixed-point convergence, and evaluate final W_final at θ̂.
        W1 = identity_weighting(n_moments, T)
        result0 = minimize_gmm(working_fn, working_theta0, data, W1; max_iter=max_iter, tol=tol, warn_nonconv=false)
        if n_obs == 1
            theta_hat = result0.theta
            W_final = W1
            w_regularized = true
            converged = result0.converged
            iterations = result0.iterations
        else
            theta_curr = copy(result0.theta)
            converged = false
            total_iter = result0.iterations
            outer_iters = 0

            for iter in 1:max_iter
                outer_iters = iter
                w_info = _optimal_weighting_matrix_info(working_fn, theta_curr, data; hac=hac, bandwidth=bandwidth)
                result = minimize_gmm(working_fn, theta_curr, data, w_info.W; max_iter=max_iter, tol=tol, warn_nonconv=false)
                total_iter += result.iterations

                if norm(result.theta - theta_curr) < tol
                    theta_curr = result.theta
                    converged = true
                    break
                end

                theta_curr = result.theta
            end

            theta_hat = theta_curr
            w_final_info = _optimal_weighting_matrix_info(working_fn, theta_hat, data; hac=hac, bandwidth=bandwidth)
            W_final = w_final_info.W
            w_regularized = w_final_info.regularized
            iterations = total_iter
            converged || _warn_nonconvergence("estimate_gmm (:iterated)", outer_iters, max_iter)
        end

    elseif weighting == :cue
        # Continuous Updating Estimator (Hansen, Heaton & Yaron 1996):
        # minimize ḡ(θ)' S(θ)⁻¹ ḡ(θ) directly with parameter-dependent S(θ)
        res_cue = _minimize_gmm_cue(working_fn, working_theta0, data;
                                    hac=hac, bandwidth=bandwidth,
                                    max_iter=max_iter, tol=tol)
        theta_hat = res_cue.theta
        if n_obs <= 1
            W_final = identity_weighting(n_moments, T)
            w_regularized = true
        else
            w_cue_info = _optimal_weighting_matrix_info(working_fn, theta_hat, data; hac=hac, bandwidth=bandwidth)
            W_final = w_cue_info.W
            w_regularized = w_cue_info.regularized
        end
        converged = res_cue.converged
        iterations = res_cue.iterations
        converged || _warn_nonconvergence("estimate_gmm (:cue)", iterations, max_iter)

    else
        throw(ArgumentError(
            "estimate_gmm: unknown weighting method :$weighting — choose :identity, :optimal, :two_step, :iterated, or :cue."))
    end

    # Map back to constrained space if bounded
    if has_bounds
        phi_hat = theta_hat
        theta_hat = to_constrained(bounds, phi_hat)
    end

    # Compute final moment conditions (using original moment_fn with constrained theta)
    G_final = moment_fn(theta_hat, data)
    g_bar = vec(mean(G_final, dims=1))

    # Asymptotic covariance
    # V = (G'WG)^{-1} * G'W * Ω * W * G * (G'WG)^{-1}
    # where G is the Jacobian of g w.r.t. theta and Ω is the moment covariance

    # Jacobian (in unconstrained space for numerical stability)
    dg_dtheta = numerical_gradient(t -> vec(mean(working_fn(t, data), dims=1)),
                                   has_bounds ? phi_hat : theta_hat)

    # Sandwich formula
    bread = dg_dtheta' * W_final * dg_dtheta
    bread_inv = robust_inv(bread)

    # Compute Ω_final whenever needed (sandwich under :identity or regularized W, or rank-guarded J)
    need_omega_final = (n_obs > 1) && (weighting == :identity || w_regularized)
    Omega_final = if need_omega_final
        G_demean = G_final .- mean(G_final, dims=1)
        Om = if hac
            lrcov(G_demean; bandwidth=(bandwidth == 0 ? :andrews : bandwidth),
                  kernel=:bartlett)
        else
            (G_demean' * G_demean) / n_obs
        end
        Matrix{T}(T(0.5) .* (Om .+ Om'))
    else
        nothing
    end

    # For full-rank efficient GMM (W = Ω^{-1}), the variance simplifies to (G'WG)^{-1} / n.
    # Whenever W was regularized (rank-deficient / collinear Ω̂) or weighting == :identity,
    # apply the full sandwich (G'WG)^{-1} (G'W Ω̂ W G) (G'WG)^{-1} / n so ridge artifacts cancel.
    # Single-observation moments (n_obs == 1, e.g. analytical DSGE GMM) use V = (G'WG)^{-1}.
    if n_obs == 1
        vcov = bread_inv
    elseif weighting in (:optimal, :two_step, :iterated, :cue) && !w_regularized
        vcov = bread_inv / n_obs
    else
        meat = dg_dtheta' * W_final * Omega_final * W_final * dg_dtheta
        vcov = (bread_inv * meat * bread_inv) / n_obs
    end

    # Delta method SE correction for transforms
    if has_bounds
        J_transform = transform_jacobian(bounds, phi_hat)
        vcov = J_transform * vcov * J_transform'
    end

    # Hansen's J-test for overidentification. The χ²(m−k) limit requires full-rank efficient
    # weighting W = Ω̂⁻¹ (Hansen 1982). Under :identity or n_obs == 1, p-value is NaN.
    # When Ω̂ is rank-deficient (w_regularized), project ḡ onto the positive eigenspace of Ω̂
    # with effective degrees of freedom eff_rank - n_params (returning NaN p-value if <= 0).
    J_stat, J_pvalue, J_df = if n_moments > n_params
        if n_obs == 1 || weighting == :identity
            J = max(T(n_obs) * T(dot(g_bar, W_final * g_bar)), zero(T))
            (J, T(NaN), n_moments - n_params)
        elseif w_regularized
            F_om = eigen(Symmetric(Omega_final))
            max_ev = maximum(abs, F_om.values; init=zero(T))
            tol_ev = max_ev * sqrt(eps(T))
            eff_rank = 0
            q_form = zero(T)
            if max_ev > zero(T)
                @inbounds for idx_ev in eachindex(F_om.values)
                    ev_k = F_om.values[idx_ev]
                    if ev_k > tol_ev
                        eff_rank += 1
                        proj = dot(@view(F_om.vectors[:, idx_ev]), g_bar)
                        q_form += (proj * proj) / ev_k
                    end
                end
            end
            J = max(T(n_obs) * q_form, zero(T))
            df_eff = max(eff_rank - n_params, 0)
            pv = df_eff > 0 ? T(ccdf(Chisq(df_eff), J)) : T(NaN)
            (J, pv, df_eff)
        else
            J = max(T(n_obs) * T(dot(g_bar, W_final * g_bar)), zero(T))
            df = n_moments - n_params
            (J, T(ccdf(Chisq(df), J)), df)
        end
    else
        (zero(T), one(T), 0)  # Just identified
    end

    fs_F = _gmm_first_stage_F(X, Z, endogenous, T)
    if isfinite(fs_F) && fs_F < T(10)
        @warn "Weak instruments: first-stage F = $(round(fs_F, digits=2)) < 10 (Stock & Yogo 2005)"
    end

    GMMModel{T}(theta_hat, vcov, n_moments, n_params, n_obs, weighting_spec,
                W_final, g_bar, J_stat, J_pvalue, converged, iterations, fs_F, J_df)
end

"""Real-valued starting-value fallback (e.g. `Vector{Int}`) promoting to `Float64`."""
function estimate_gmm(moment_fn::Function, theta0::AbstractVector{<:Real}, data; kwargs...)
    estimate_gmm(moment_fn, Float64.(theta0), data; kwargs...)
end

"""Partial first-stage F for IV-GMM when `X` and `Z` are supplied; else `NaN`."""
function _gmm_first_stage_F(X, Z, endogenous, ::Type{T}) where {T<:AbstractFloat}
    (X === nothing || Z === nothing) && return T(NaN)
    Xm = Matrix{T}(X)
    Zm = Matrix{T}(Z)
    size(Xm, 1) == size(Zm, 1) || throw(ArgumentError(
        "estimate_gmm: X row count ($(size(Xm, 1))) must equal Z row count ($(size(Zm, 1))) — align regressor and instrument matrices."))
    idx = if endogenous === nothing
        Int[j for j in 1:size(Xm, 2) if maximum(abs, Xm[:, j] .- Xm[1, j]) > T(1e-12)]
    else
        Vector{Int}(endogenous)
    end
    isempty(idx) && return T(NaN)
    _first_stage_f(Xm, Zm, idx)
end

# =============================================================================
# J-Test and Model Diagnostics
# =============================================================================

"""
    HansenJTestResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest

Hansen (1982) J-test result for overidentifying restrictions in GMM/SMM models.

# Fields
- `statistic::T` — Hansen J test statistic
- `pvalue::T` — χ²(df) p-value (`NaN` under inefficient `:identity` weighting)
- `df::Int` — overidentifying degrees of freedom (`n_moments - n_params`)
- `reject_05::Bool` — whether H₀ is rejected at the 5% level
- `message::String` — diagnostic note (empty when valid χ² inference applies)
"""
struct HansenJTestResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest
    statistic::T
    pvalue::T
    df::Int
    reject_05::Bool
    message::String
end

StatsAPI.pvalue(r::HansenJTestResult) = r.pvalue

function Base.show(io::IO, r::HansenJTestResult{T}) where {T}
    rows = Any[
        "J-statistic" _fmt(r.statistic)
        "p-value"     isnan(r.pvalue) ? "NaN" : _format_pvalue(r.pvalue)
        "df"          string(r.df)
        "Reject (5%)" r.reject_05 ? "Yes" : "No"
    ]
    if !isempty(r.message)
        rows = vcat(rows, Any["Note" r.message])
    end
    _pretty_table(io, rows; title="Hansen J-Test for Overidentifying Restrictions",
                  column_labels=["Statistic", "Value"], alignment=[:l, :r])
end

report(r::HansenJTestResult) = show(stdout, r)
report(io::IO, r::HansenJTestResult) = show(io, r)

"""
    test_hansen_j(model::GMMModel{T}) -> HansenJTestResult{T}

Hansen's J-test for overidentifying restrictions.

H0: All moment conditions are valid (E[g(θ₀)] = 0)
H1: Some moment conditions are violated

# Returns
[`HansenJTestResult`](@ref) (`<: StatsAPI.HypothesisTest`).
"""
function test_hansen_j(model::GMMModel{T}) where {T<:AbstractFloat}
    df_nom = overid_df(model)

    if df_nom <= 0
        return HansenJTestResult{T}(zero(T), one(T), 0, false,
                "Model is just-identified, J-test not applicable")
    end

    df_eff = model.j_df

    if model.weighting.method == :identity
        return HansenJTestResult{T}(model.J_stat, model.J_pvalue, df_eff, false,
                "J-statistic under identity weighting is not χ²-distributed; " *
                "p-value invalid — re-estimate with :two_step/:optimal weighting")
    end

    if isnan(model.J_pvalue)
        return HansenJTestResult{T}(model.J_stat, T(NaN), df_eff, false,
                "J-test p-value unavailable (rank-deficient moment covariance or single observation)")
    end

    HansenJTestResult{T}(model.J_stat, model.J_pvalue, df_eff,
                         model.J_pvalue < T(0.05), "")
end

"""
    gmm_summary(model::GMMModel{T}) -> NamedTuple

Compute parameter standard errors, z-statistics, two-sided p-values, and Hansen J-test
diagnostics from an estimated [`GMMModel`](@ref).

# Arguments
- `model::GMMModel{T}`: estimated GMM model.

# Returns
- `NamedTuple`: `(theta, se, t_stats, p_values, n_moments, n_params, n_obs, weighting, converged, iterations, j_test, first_stage_F)`.
"""
function gmm_summary(model::GMMModel{T}) where {T<:AbstractFloat}
    se = sqrt.(max.(diag(model.vcov), zero(T)))
    t_stats = model.theta ./ se
    p_values = 2 .* (1 .- cdf.(Normal(), abs.(t_stats)))

    j_result = test_hansen_j(model)

    (theta=model.theta, se=se, t_stats=t_stats, p_values=p_values,
     n_moments=model.n_moments, n_params=model.n_params, n_obs=model.n_obs,
     weighting=model.weighting.method, converged=model.converged,
     iterations=model.iterations, j_test=j_result,
     first_stage_F=model.first_stage_F)
end

# =============================================================================
# Linear GMM Utilities (for Panel VAR and other linear IV models)
# =============================================================================

"""
    linear_gmm_solve(S_ZX::Matrix{T}, S_Zy::AbstractVecOrMat{T},
                      W::Matrix{T}) -> Vector{T}

Solve linear GMM analytically: E[Z'(y - Xβ)] = 0.

Given pre-aggregated cross-products S_ZX = Σ_i Z_i'X_i and S_Zy = Σ_i Z_i'y_i:

    β = (S_ZX' W S_ZX)⁻¹ S_ZX' W S_Zy

# Arguments
- `S_ZX` — q × k aggregated instrument-regressor cross-product
- `S_Zy` — q × 1 (or q-vector) aggregated instrument-response cross-product
- `W` — q × q weighting matrix

# Returns
- Parameter vector β (length k)
"""
function linear_gmm_solve(S_ZX::Matrix{T}, S_Zy::AbstractVecOrMat{T},
                           W::Matrix{T}) where {T<:AbstractFloat}
    bread = S_ZX' * W * S_ZX
    rhs = S_ZX' * W * (S_Zy isa AbstractVector ? S_Zy : vec(S_Zy))
    robust_inv(bread) * rhs
end

"""
    gmm_sandwich_vcov(S_ZX::Matrix{T}, W::Matrix{T},
                       D_e::Matrix{T}) -> Matrix{T}

Robust sandwich covariance for one-step GMM:

    V = (S_ZX' W S_ZX)⁻¹ S_ZX' W D_e W S_ZX (S_ZX' W S_ZX)⁻¹

where D_e = Σ_i (Z_i e_i)(Z_i e_i)' is the robust moment covariance.

# Arguments
- `S_ZX` — q × k aggregated instrument-regressor cross-product
- `W` — q × q weighting matrix
- `D_e` — q × q robust moment covariance

# Returns
- k × k covariance matrix
"""
function gmm_sandwich_vcov(S_ZX::Matrix{T}, W::Matrix{T},
                            D_e::Matrix{T}) where {T<:AbstractFloat}
    bread_inv = robust_inv(S_ZX' * W * S_ZX)
    bread_inv * (S_ZX' * W * D_e * W * S_ZX) * bread_inv
end

"""
    andrews_lu_mmsc(j_stat::T, n_instruments::Int, n_params::Int,
                     n_obs::Int; hq_criterion::Real=2.1) -> NamedTuple

Andrews-Lu (2001) Model and Moment Selection Criteria based on Hansen J-statistic.

    MMSC_BIC  = J - (c - b) × log(n)
    MMSC_AIC  = J - (c - b) × 2
    MMSC_HQIC = J - Q(c - b) × log(log(n))

where c = moment conditions, b = parameters, n = observations.
Lower values indicate better model specification.

# Arguments
- `j_stat` — Hansen J-test statistic
- `n_instruments` — number of moment conditions (c)
- `n_params` — number of parameters (b)
- `n_obs` — number of observations (n)
- `hq_criterion` — penalty parameter Q for HQIC (default 2.1)

# Returns
NamedTuple `(bic, aic, hqic)`.

# References
- Andrews, D. & Lu, B. (2001). Journal of Econometrics 101(1), 123-164.
"""
function andrews_lu_mmsc(j_stat::T, n_instruments::Int, n_params::Int,
                          n_obs::Int; hq_criterion::Real=2.1) where {T<:AbstractFloat}
    excess = n_instruments - n_params
    bic  = j_stat - T(excess) * log(T(n_obs))
    aic  = j_stat - T(excess) * T(2)
    hqic = j_stat - T(hq_criterion) * T(excess) * log(log(T(n_obs)))
    (bic=bic, aic=aic, hqic=hqic)
end
