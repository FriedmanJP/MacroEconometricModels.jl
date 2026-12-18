# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Moment-based non-Gaussian SVAR identification by GMM (Keweloh 2021; Lanne & Luoto 2021).

Parameterises ``B₀ = L Q(θ)`` with Givens angles and estimates ``θ`` from
coskewness / cokurtosis moment conditions (Keweloh 2021, eqs. 7–9) using the
package GMM kernel. Covariance moments ``E[εε' - I] = 0`` hold by the ``LQ``
parameterisation. Identification requires at most one Gaussian shock.

References:
- Keweloh, S. A. (2021). "A Generalized Method of Moments Estimator for Structural
  Vector Autoregressions Based on Higher Moments."
- Lanne, M. & Luoto, J. (2021). "GMM Estimation of Non-Gaussian Structural Vector Autoregression."
- Lewis, D. J. (2025). "Identification based on higher moments in macroeconometrics."
"""


# =============================================================================
# Result Type
# =============================================================================

"""
    NonGaussianGMMResult{T} <: AbstractNonGaussianSVAR

Result from moment-based non-Gaussian GMM SVAR identification.

# Fields
- `B0::Matrix{T}` — structural impact matrix (n × n)
- `Q::Matrix{T}` — rotation matrix (`B₀ = L Q`)
- `theta::Vector{T}` — Givens angles
- `vcov::Matrix{T}` — sandwich covariance of `theta`
- `se::Matrix{T}` — delta-method standard errors for `B₀`
- `J::T` — Hansen J statistic
- `J_pvalue::T` — J-test p-value
- `moments::Symbol` — `:coskewness`, `:cokurtosis`, or `:both`
- `weighting::Symbol` — `:two_step` or `:cue`
- `shocks::Matrix{T}` — structural shocks (T_eff × n)
- `varnames::Vector{String}`
- `shock_names::Vector{String}`
"""
struct NonGaussianGMMResult{T<:AbstractFloat} <: AbstractNonGaussianSVAR
    B0::Matrix{T}
    Q::Matrix{T}
    theta::Vector{T}
    vcov::Matrix{T}
    se::Matrix{T}
    J::T
    J_pvalue::T
    moments::Symbol
    weighting::Symbol
    shocks::Matrix{T}
    varnames::Vector{String}
    shock_names::Vector{String}
end

function Base.show(io::IO, r::NonGaussianGMMResult{T}) where {T}
    n = size(r.B0, 1)
    spec = Any[
        "Variables"    n;
        "Moments"      string(r.moments);
        "Weighting"    string(r.weighting);
        "J-statistic"  _fmt(r.J);
        "J p-value"    _format_pvalue(r.J_pvalue);
        "Givens angles" length(r.theta)
    ]
    _pretty_table(io, spec;
        title = "Non-Gaussian GMM Identification Result",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )
    _show_B0_ses(io, r.B0, r.se)
end

# =============================================================================
# Keweloh (2021) moment conditions, eqs. 7–9
# =============================================================================

"""Number of Keweloh moment conditions for `n` shocks and a moment family."""
function _keweloh_n_moments(n::Int, moments::Symbol)
    npairs = n * (n - 1)           # ordered i ≠ j
    nsym = n * (n - 1) ÷ 2         # unordered i < j (symmetric cokurtosis)
    if moments === :coskewness
        npairs
    elseif moments === :cokurtosis
        npairs + nsym
    elseif moments === :both
        2 * npairs + nsym
    else
        throw(ArgumentError("moments must be :coskewness, :cokurtosis, or :both, got :$moments"))
    end
end

"""
Per-observation Keweloh moments.

- `:coskewness` — ``E[ε_i² ε_j] = 0`` for ``i ≠ j`` (third-moment block)
- `:cokurtosis` — ``E[ε_i³ ε_j] = 0`` for ``i ≠ j`` and ``E[ε_i² ε_j²] − 1 = 0``
  for ``i < j`` (fourth-moment block)
- `:both` — concatenate the two blocks

`data.Z` is the Cholesky-whitened residual matrix (T_eff × n); shocks are `Z Q(θ)`.
"""
function _keweloh_moment_matrix(theta::AbstractVector{Tθ}, data) where {Tθ<:Real}
    Z = data.Z
    n = data.n
    kind = data.moments
    Tacc = float(promote_type(Tθ, eltype(Z)))
    Q = _givens_to_orthogonal(theta, n)
    ε = Z * Q
    Tobs = size(ε, 1)
    q = _keweloh_n_moments(n, kind)
    M = Matrix{Tacc}(undef, Tobs, q)
    col = 1
    if kind === :coskewness || kind === :both
        for i in 1:n, j in 1:n
            i == j && continue
            @inbounds for t in 1:Tobs
                M[t, col] = ε[t, i]^2 * ε[t, j]
            end
            col += 1
        end
    end
    if kind === :cokurtosis || kind === :both
        for i in 1:n, j in 1:n
            i == j && continue
            @inbounds for t in 1:Tobs
                M[t, col] = ε[t, i]^3 * ε[t, j]
            end
            col += 1
        end
        for i in 1:(n - 1), j in (i + 1):n
            @inbounds for t in 1:Tobs
                M[t, col] = ε[t, i]^2 * ε[t, j]^2 - one(Tacc)
            end
            col += 1
        end
    end
    M
end

# =============================================================================
# Estimation
# =============================================================================

"""
    identify_gmm_moments(model::VARModel; moments::Symbol=:both,
                         weighting::Symbol=:two_step, cov_type::Symbol=:sandwich,
                         hac::Bool=true, bandwidth::Int=0, max_iter::Int=100,
                         tol::Real=default_abstol(T), n_starts::Int=1,
                         rng::AbstractRNG=Random.default_rng(),
                         seed::Union{Integer,Nothing}=nothing) -> NonGaussianGMMResult

Identify ``B₀ = L Q(θ)`` from higher-moment conditions (Keweloh 2021; Lanne & Luoto 2021).

`moments` selects the Keweloh (2021, eqs. 7–9) block: third-moment coskewness,
fourth-moment cokurtosis, or both. `weighting=:two_step` is Hansen two-step GMM;
`:cue` is the Continuous Updating Estimator minimizing ``\\bar{g}(\\theta)' S(\\theta)^{-1} \\bar{g}(\\theta)``
directly. Sandwich standard errors for `θ` are converted to ``B₀`` SEs by the
delta method. Covariance moments are automatic under the ``LQ`` parameterisation.

# Keyword Arguments
- `moments::Symbol=:both`: higher-moment block (`:coskewness`, `:cokurtosis`, or `:both`).
- `weighting::Symbol=:two_step`: GMM weighting scheme (`:two_step` or `:cue`).
- `cov_type::Symbol=:sandwich`: asymptotic covariance estimator (`:sandwich`).
- `hac::Bool=true`: use Newey–West HAC weighting matrix in GMM estimation.
- `bandwidth::Int=0`: HAC truncation lag (`0` selects automatic bandwidth).
- `max_iter::Int=100`: maximum GMM optimization iterations per start.
- `tol::Real=default_abstol(T)`: convergence tolerance for the GMM optimizer.
- `n_starts::Int=1`: number of Givens-angle starting points (first start at `0`, remaining random).
- `rng::AbstractRNG=Random.default_rng()`: random number generator for multi-start initialization.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.
"""
function identify_gmm_moments(model::VARModel{T};
                              moments::Symbol=:both,
                              weighting::Symbol=:two_step,
                              cov_type::Symbol=:sandwich,
                              hac::Bool=true,
                              bandwidth::Int=0,
                              max_iter::Int=100,
                              tol::Real=default_abstol(T),
                              n_starts::Int=1,
                              rng::AbstractRNG=Random.default_rng(),
                              seed::Union{Integer,Nothing}=nothing) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    moments in (:coskewness, :cokurtosis, :both) || throw(ArgumentError(
        "moments must be :coskewness, :cokurtosis, or :both, got :$moments"))
    weighting in (:two_step, :cue) || throw(ArgumentError(
        "weighting must be :two_step or :cue, got :$weighting"))
    cov_type === :sandwich || throw(ArgumentError(
        "cov_type must be :sandwich, got :$cov_type"))
    n_starts >= 1 || throw(ArgumentError("n_starts must be ≥ 1"))

    n = nvars(model)
    n >= 2 || throw(ArgumentError("GMM moment identification requires n ≥ 2 variables"))
    n_angles = n * (n - 1) ÷ 2
    q = _keweloh_n_moments(n, moments)
    q >= n_angles || throw(ArgumentError(
        "moments=:$moments supplies $q conditions for $n_angles Givens angles"))

    L = Matrix{T}(safe_cholesky(model.Sigma))
    Z = Matrix{T}(model.U / L')
    data = (Z=Z, n=n, moments=moments)

    starts = Vector{Vector{T}}(undef, n_starts)
    starts[1] = zeros(T, n_angles)
    for s in 2:n_starts
        starts[s] = T(π) .* (rand(rng, T, n_angles) .- T(0.5))
    end

    best = nothing
    for θ0 in starts
        gmm = estimate_gmm(_keweloh_moment_matrix, θ0, data;
                           weighting=weighting, hac=hac, bandwidth=bandwidth,
                           max_iter=max_iter, tol=tol)
        if best === nothing || gmm.J_stat < best.J_stat
            best = gmm
        end
    end

    theta = best.theta
    Q = _givens_to_orthogonal(theta, n)
    B0 = L * Q
    shocks = Z * Q
    col_signs = ones(T, n)
    for j in 1:n
        if B0[j, j] < 0
            B0[:, j] .*= -one(T)
            Q[:, j] .*= -one(T)
            shocks[:, j] .*= -one(T)
            col_signs[j] = -one(T)
        end
    end
    D_s = Diagonal(col_signs)

    n_L = n * (n + 1) ÷ 2
    vcov_out, se_B0 = try
        p_L, V_joint = _twostep_gmm_joint_vcov(
            theta, best.W,
            (ϑ, Zp) -> _keweloh_moment_matrix(ϑ, (Z=Zp, n=n, moments=moments)),
            model.U, L, n; hac=hac, bandwidth=bandwidth, row_offset=0)
        se_j, _ = _delta_B0_se(vcat(theta, p_L), V_joint, z -> begin
            Lp = _unpack_lower(view(z, (n_angles + 1):(n_angles + n_L)), n)
            Qp = _givens_to_orthogonal(view(z, 1:n_angles), n) * D_s
            Lp * Qp
        end, n)
        (V_joint, se_j)
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        se_fb, _ = _delta_B0_se(theta, best.vcov, ϑ -> L * _givens_to_orthogonal(ϑ, n) * D_s, n)
        (Matrix{T}(best.vcov), se_fb)
    end

    varnames = copy(model.varnames)
    shock_names = ["Shock $j" for j in 1:n]
    NonGaussianGMMResult{T}(B0, Q, theta, vcov_out, se_B0,
                            T(best.J_stat), T(best.J_pvalue), moments, weighting,
                            shocks, varnames, shock_names)
end
