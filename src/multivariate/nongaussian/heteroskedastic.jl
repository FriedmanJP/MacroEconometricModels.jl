# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Heteroskedasticity-based SVAR identification (Lewis 2025, Section 3).

Exploits time-varying second moments (changes in the volatility regime) to identify
structural shocks without distributional assumptions. Methods: Markov-switching,
GARCH, smooth transition, external volatility instruments.

References:
- Lewis, D. J. (2025). "Identification based on higher moments in macroeconometrics."
- Lewis, D. J. (2021). "Identifying shocks via time-varying volatility."
- Sentana, E. & Fiorentini, G. (2001). "Identification, estimation and testing of conditionally heteroskedastic factor models."
- Rigobon, R. (2003). "Identification through heteroskedasticity."
- Lanne, M. & Lütkepohl, H. (2008). "Identifying monetary policy shocks via changes in volatility."
- Normandin, M. & Phaneuf, L. (2004). "Monetary policy shocks."
- Lütkepohl, H. & Netšunajev, A. (2017). "Structural vector autoregressions with smooth transition in variances."
"""

import ForwardDiff

# =============================================================================
# Result Types
# =============================================================================

"""
    MarkovSwitchingSVARResult{T} <: AbstractNonGaussianSVAR

Result from Markov-switching heteroskedasticity SVAR identification.

# Fields
- `B0::Matrix{T}` — structural impact matrix
- `Q::Matrix{T}` — rotation matrix
- `Sigma_regimes::Vector{Matrix{T}}` — covariance per regime
- `Lambda::Vector{Vector{T}}` — relative variances per regime
- `regime_probs::Matrix{T}` — smoothed regime probabilities (T × K)
- `transition_matrix::Matrix{T}` — Markov transition probabilities (K × K)
- `loglik::T`
- `converged::Bool`
- `iterations::Int`
- `n_regimes::Int`
- `se::Matrix{T}` — delta-method SEs of B₀
- `vcov::Matrix{T}` — parameter-space covariance (θ_Givens, log Λ₂…K)
- `classification_quality::T` — mean of max smoothed regime probability
- `shocks::Matrix{T}` — structural shocks ``ε_t = B_0^{-1} u_t``
- `shock_names::Vector{String}` — labels for the n structural shocks
- `Sigma_emp::Vector{Matrix{T}}` — empirical smoothed regime covariances `Σ̂_k` used by `test_restrictions` (defaults to `Sigma_regimes` in legacy constructors)
"""
struct MarkovSwitchingSVARResult{T<:AbstractFloat} <: AbstractNonGaussianSVAR
    B0::Matrix{T}
    Q::Matrix{T}
    Sigma_regimes::Vector{Matrix{T}}
    Lambda::Vector{Vector{T}}
    regime_probs::Matrix{T}
    transition_matrix::Matrix{T}
    loglik::T
    converged::Bool
    iterations::Int
    n_regimes::Int
    se::Matrix{T}
    vcov::Matrix{T}
    classification_quality::T
    shocks::Matrix{T}
    shock_names::Vector{String}
    Sigma_emp::Vector{Matrix{T}}
end

function MarkovSwitchingSVARResult{T}(B0, Q, Sigma_regimes, Lambda, regime_probs,
                                       transition_matrix, loglik, converged,
                                       iterations, n_regimes, se, vcov,
                                       classification_quality, shocks,
                                       shock_names::Vector{String}) where {T<:AbstractFloat}
    MarkovSwitchingSVARResult{T}(B0, Q, Sigma_regimes, Lambda, regime_probs,
                                  transition_matrix, loglik, converged, iterations,
                                  n_regimes, se, vcov, classification_quality, shocks,
                                  shock_names, [copy(S) for S in Sigma_regimes])
end

function MarkovSwitchingSVARResult{T}(B0, Q, Sigma_regimes, Lambda, regime_probs,
                                       transition_matrix, loglik, converged,
                                       iterations, n_regimes, se, vcov,
                                       classification_quality, shocks) where {T<:AbstractFloat}
    n = size(B0, 1)
    MarkovSwitchingSVARResult{T}(B0, Q, Sigma_regimes, Lambda, regime_probs,
                                  transition_matrix, loglik, converged, iterations,
                                  n_regimes, se, vcov, classification_quality, shocks,
                                  _default_shock_names(n))
end

function MarkovSwitchingSVARResult{T}(B0, Q, Sigma_regimes, Lambda, regime_probs,
                                       transition_matrix, loglik, converged,
                                       iterations, n_regimes, se, vcov,
                                       classification_quality) where {T<:AbstractFloat}
    n = size(B0, 1)
    MarkovSwitchingSVARResult{T}(B0, Q, Sigma_regimes, Lambda, regime_probs,
                                  transition_matrix, loglik, converged, iterations,
                                  n_regimes, se, vcov, classification_quality,
                                  zeros(T, 0, 0), _default_shock_names(n))
end

function MarkovSwitchingSVARResult{T}(B0, Q, Sigma_regimes, Lambda, regime_probs,
                                       transition_matrix, loglik, converged,
                                       iterations, n_regimes) where {T<:AbstractFloat}
    n = size(B0, 1)
    MarkovSwitchingSVARResult{T}(B0, Q, Sigma_regimes, Lambda, regime_probs,
                                  transition_matrix, loglik, converged, iterations,
                                  n_regimes, fill(T(NaN), n, n), zeros(T, 0, 0), T(NaN))
end

function MarkovSwitchingSVARResult(B0, Q, Sigma_regimes, Lambda, regime_probs,
                                    transition_matrix, loglik, converged,
                                    iterations, n_regimes, se, vcov,
                                    classification_quality, shocks,
                                    shock_names::Vector{String})
    T = eltype(B0)
    MarkovSwitchingSVARResult{T}(B0, Q, Sigma_regimes, Lambda, regime_probs,
                                  transition_matrix, loglik, converged, iterations,
                                  n_regimes, se, vcov, classification_quality, shocks,
                                  shock_names)
end

function MarkovSwitchingSVARResult(B0, Q, Sigma_regimes, Lambda, regime_probs,
                                    transition_matrix, loglik, converged,
                                    iterations, n_regimes, se, vcov,
                                    classification_quality, shocks)
    T = eltype(B0)
    MarkovSwitchingSVARResult{T}(B0, Q, Sigma_regimes, Lambda, regime_probs,
                                  transition_matrix, loglik, converged, iterations,
                                  n_regimes, se, vcov, classification_quality, shocks)
end

function MarkovSwitchingSVARResult(B0, Q, Sigma_regimes, Lambda, regime_probs,
                                    transition_matrix, loglik, converged,
                                    iterations, n_regimes, se, vcov,
                                    classification_quality)
    T = eltype(B0)
    MarkovSwitchingSVARResult{T}(B0, Q, Sigma_regimes, Lambda, regime_probs,
                                  transition_matrix, loglik, converged, iterations,
                                  n_regimes, se, vcov, classification_quality)
end

function MarkovSwitchingSVARResult(B0, Q, Sigma_regimes, Lambda, regime_probs,
                                    transition_matrix, loglik, converged,
                                    iterations, n_regimes)
    T = eltype(B0)
    MarkovSwitchingSVARResult{T}(B0, Q, Sigma_regimes, Lambda, regime_probs,
                                  transition_matrix, loglik, converged, iterations,
                                  n_regimes)
end

function Base.show(io::IO, r::MarkovSwitchingSVARResult{T}) where {T}
    n = size(r.B0, 1)
    spec = Any[
        "Variables"  n;
        "Regimes"    r.n_regimes;
        "Log-likelihood" _fmt(r.loglik; digits=4);
        "Classification" _fmt(r.classification_quality; digits=4);
        "Converged"  r.converged ? "Yes" : "No";
        "Iterations" r.iterations
    ]
    _pretty_table(io, spec;
        title = "Markov-Switching SVAR Identification Result",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )
    _show_B0_ses(io, r.B0, r.se)
end

"""
    GARCHSVARResult{T} <: AbstractNonGaussianSVAR

Result from GARCH-based SVAR identification.

# Fields
- `B0::Matrix{T}` — structural impact matrix
- `Q::Matrix{T}` — rotation matrix
- `garch_params::Matrix{T}` — (n × 3): [ω, α, β] per shock
- `cond_var::Matrix{T}` — (T_eff × n) conditional variances
- `shocks::Matrix{T}` — structural shocks
- `loglik::T`
- `converged::Bool`
- `iterations::Int`
- `se::Matrix{T}` — delta-method SEs of B₀
- `vcov::Matrix{T}` — parameter-space covariance (θ_Givens, GARCH)
- `shock_names::Vector{String}` — labels for the n structural shocks
"""
struct GARCHSVARResult{T<:AbstractFloat} <: AbstractNonGaussianSVAR
    B0::Matrix{T}
    Q::Matrix{T}
    garch_params::Matrix{T}
    cond_var::Matrix{T}
    shocks::Matrix{T}
    loglik::T
    converged::Bool
    iterations::Int
    se::Matrix{T}
    vcov::Matrix{T}
    shock_names::Vector{String}
end

function GARCHSVARResult{T}(B0, Q, garch_params, cond_var, shocks, loglik,
                             converged, iterations, se, vcov) where {T<:AbstractFloat}
    n = size(B0, 1)
    GARCHSVARResult{T}(B0, Q, garch_params, cond_var, shocks, loglik, converged,
                        iterations, se, vcov, _default_shock_names(n))
end

function GARCHSVARResult{T}(B0, Q, garch_params, cond_var, shocks, loglik,
                             converged, iterations) where {T<:AbstractFloat}
    n = size(B0, 1)
    GARCHSVARResult{T}(B0, Q, garch_params, cond_var, shocks, loglik, converged,
                        iterations, fill(T(NaN), n, n), zeros(T, 0, 0))
end

function GARCHSVARResult(B0, Q, garch_params, cond_var, shocks, loglik,
                          converged, iterations)
    T = eltype(B0)
    GARCHSVARResult{T}(B0, Q, garch_params, cond_var, shocks, loglik, converged,
                        iterations)
end

function Base.show(io::IO, r::GARCHSVARResult{T}) where {T}
    n = size(r.B0, 1)
    spec = Any[
        "Variables"      n;
        "Log-likelihood" _fmt(r.loglik; digits=4);
        "Converged"      r.converged ? "Yes" : "No";
        "Iterations"     r.iterations
    ]
    _pretty_table(io, spec;
        title = "GARCH-SVAR Identification Result",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )
    garch_data = Matrix{Any}(undef, n, 4)
    for i in 1:n
        garch_data[i, 1] = "Shock $i"
        garch_data[i, 2] = _fmt(r.garch_params[i, 1])
        garch_data[i, 3] = _fmt(r.garch_params[i, 2])
        garch_data[i, 4] = _fmt(r.garch_params[i, 3])
    end
    _pretty_table(io, garch_data;
        title = "GARCH Parameters",
        column_labels = ["", "ω", "α", "β"],
        alignment = [:l, :r, :r, :r],
    )
    _show_B0_ses(io, r.B0, r.se)
end

"""
    SmoothTransitionSVARResult{T} <: AbstractNonGaussianSVAR

Result from smooth-transition heteroskedasticity SVAR identification.

# Fields
- `B0::Matrix{T}` — structural impact matrix
- `Q::Matrix{T}` — rotation matrix
- `Sigma_regimes::Vector{Matrix{T}}` — covariance matrices for extreme regimes
- `Lambda::Vector{Vector{T}}` — relative variances per regime
- `gamma::T` — transition speed parameter
- `threshold::T` — transition location parameter
- `transition_var::Vector{T}` — transition variable values
- `G_values::Vector{T}` — transition function G(s_t) values
- `loglik::T`
- `converged::Bool`
- `iterations::Int`
- `se::Matrix{T}` — delta-method SEs of B₀
- `vcov::Matrix{T}` — parameter-space covariance (vech L, θ, log Λ, xγ, c)
- `residuals::Matrix{T}` — VAR residuals used in the likelihood
- `shock_names::Vector{String}` — labels for the n structural shocks
"""
struct SmoothTransitionSVARResult{T<:AbstractFloat} <: AbstractNonGaussianSVAR
    B0::Matrix{T}
    Q::Matrix{T}
    Sigma_regimes::Vector{Matrix{T}}
    Lambda::Vector{Vector{T}}
    gamma::T
    threshold::T
    transition_var::Vector{T}
    G_values::Vector{T}
    loglik::T
    converged::Bool
    iterations::Int
    se::Matrix{T}
    vcov::Matrix{T}
    residuals::Matrix{T}
    shock_names::Vector{String}
end

function SmoothTransitionSVARResult{T}(B0, Q, Sigma_regimes, Lambda, gamma, threshold,
                                       transition_var, G_values, loglik, converged,
                                       iterations, se, vcov, residuals) where {T<:AbstractFloat}
    n = size(B0, 1)
    SmoothTransitionSVARResult{T}(B0, Q, Sigma_regimes, Lambda, gamma, threshold,
                                  transition_var, G_values, loglik, converged,
                                  iterations, se, vcov, residuals,
                                  _default_shock_names(n))
end

function SmoothTransitionSVARResult{T}(B0, Q, Sigma_regimes, Lambda, gamma, threshold,
                                       transition_var, G_values, loglik, converged,
                                       iterations) where {T<:AbstractFloat}
    n = size(B0, 1)
    SmoothTransitionSVARResult{T}(B0, Q, Sigma_regimes, Lambda, gamma, threshold,
                                  transition_var, G_values, loglik, converged,
                                  iterations, fill(T(NaN), n, n), zeros(T, 0, 0),
                                  zeros(T, 0, 0))
end

function SmoothTransitionSVARResult{T}(B0, Q, Sigma_regimes, Lambda, gamma, threshold,
                                       transition_var, G_values, loglik, converged,
                                       iterations, se, vcov) where {T<:AbstractFloat}
    n = size(B0, 1)
    se_m, vcov_m = _coerce_se_vcov(se, vcov, n, T)
    SmoothTransitionSVARResult{T}(B0, Q, Sigma_regimes, Lambda, gamma, threshold,
                                  transition_var, G_values, loglik, converged,
                                  iterations, se_m, vcov_m, zeros(T, 0, 0))
end

function SmoothTransitionSVARResult(B0, Q, Sigma_regimes, Lambda, gamma, threshold,
                                    transition_var, G_values, loglik, converged,
                                    iterations)
    T = eltype(B0)
    SmoothTransitionSVARResult{T}(B0, Q, Sigma_regimes, Lambda, gamma, threshold,
                                  transition_var, G_values, loglik, converged,
                                  iterations)
end

function Base.show(io::IO, r::SmoothTransitionSVARResult{T}) where {T}
    n = size(r.B0, 1)
    se_γ, se_c = _st_gamma_threshold_se(r)
    spec = Any[
        "Variables"      n;
        "γ (speed)"      _fmt(r.gamma; digits=2);
        "γ SE"           se_γ === nothing ? "—" : _fmt(se_γ; digits=2);
        "Threshold"      _fmt(r.threshold; digits=4);
        "Threshold SE"   se_c === nothing ? "—" : _fmt(se_c; digits=4);
        "Log-likelihood" _fmt(r.loglik; digits=4);
        "Converged"      r.converged ? "Yes" : "No";
        "Iterations"     r.iterations
    ]
    _pretty_table(io, spec;
        title = "Smooth-Transition SVAR Identification Result",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )
    _show_B0_ses(io, r.B0, r.se)
end

"""
    ExternalVolatilitySVARResult{T} <: AbstractNonGaussianSVAR

Result from external volatility instrument SVAR identification.

# Fields
- `B0::Matrix{T}` — structural impact matrix
- `Q::Matrix{T}` — rotation matrix
- `Sigma_regimes::Vector{Matrix{T}}` — covariance per regime
- `Lambda::Vector{Vector{T}}` — relative variances per regime
- `regime_indices::Vector{Vector{Int}}` — observation indices per regime
- `loglik::T`
- `se::Matrix{T}` — delta-method SEs of B₀
- `vcov::Matrix{T}` — parameter-space covariance (θ_Givens, log Λ₂…K)
- `shocks::Matrix{T}` — structural shocks ``ε_t = B_0^{-1} u_t``
- `shock_names::Vector{String}` — labels for the n structural shocks
"""
struct ExternalVolatilitySVARResult{T<:AbstractFloat} <: AbstractNonGaussianSVAR
    B0::Matrix{T}
    Q::Matrix{T}
    Sigma_regimes::Vector{Matrix{T}}
    Lambda::Vector{Vector{T}}
    regime_indices::Vector{Vector{Int}}
    loglik::T
    se::Matrix{T}
    vcov::Matrix{T}
    shocks::Matrix{T}
    shock_names::Vector{String}
end

function ExternalVolatilitySVARResult{T}(B0, Q, Sigma_regimes, Lambda,
                                          regime_indices, loglik, se,
                                          vcov, shocks) where {T<:AbstractFloat}
    n = size(B0, 1)
    ExternalVolatilitySVARResult{T}(B0, Q, Sigma_regimes, Lambda, regime_indices,
                                     loglik, se, vcov, shocks, _default_shock_names(n))
end

function ExternalVolatilitySVARResult{T}(B0, Q, Sigma_regimes, Lambda,
                                          regime_indices, loglik, se,
                                          vcov) where {T<:AbstractFloat}
    n = size(B0, 1)
    ExternalVolatilitySVARResult{T}(B0, Q, Sigma_regimes, Lambda, regime_indices,
                                     loglik, se, vcov, zeros(T, 0, 0),
                                     _default_shock_names(n))
end

function ExternalVolatilitySVARResult{T}(B0, Q, Sigma_regimes, Lambda,
                                          regime_indices, loglik) where {T<:AbstractFloat}
    n = size(B0, 1)
    ExternalVolatilitySVARResult{T}(B0, Q, Sigma_regimes, Lambda, regime_indices,
                                     loglik, fill(T(NaN), n, n), zeros(T, 0, 0))
end

function ExternalVolatilitySVARResult(B0, Q, Sigma_regimes, Lambda, regime_indices, loglik)
    T = eltype(B0)
    ExternalVolatilitySVARResult{T}(B0, Q, Sigma_regimes, Lambda, regime_indices, loglik)
end

function Base.show(io::IO, r::ExternalVolatilitySVARResult{T}) where {T}
    n = size(r.B0, 1)
    K = length(r.Sigma_regimes)
    spec = Any[
        "Variables"      n;
        "Regimes"        K;
        "Log-likelihood" _fmt(r.loglik; digits=4)
    ]
    _pretty_table(io, spec;
        title = "External Volatility SVAR Identification Result",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )
    _show_B0_ses(io, r.B0, r.se)
end

# =============================================================================
# Display / SE helpers
# =============================================================================

function _show_B0_ses(io::IO, B0::AbstractMatrix{T}, se::AbstractMatrix;
                      level::Real=get(io, :conf_level, DEFAULT_CI_MACRO)) where {T}
    lv = _validate_conf_level(level)
    n = size(B0, 1)
    se_m = size(se) == (n, n) ? Matrix{T}(se) : fill(T(NaN), n, n)
    names = ["B₀[$i,$j]" for j in 1:n for i in 1:n]
    _coef_table(io, "Structural Impact Matrix (B₀)", names, vec(B0), vec(se_m);
                dist=:z, level=lv)
end

function _coerce_se_vcov(se, vcov, n::Int, ::Type{T}) where {T<:AbstractFloat}
    se_m = if se === nothing
        fill(T(NaN), n, n)
    elseif se isa AbstractMatrix && size(se) == (n, n)
        Matrix{T}(se)
    else
        fill(T(NaN), n, n)
    end
    vcov_m = if vcov === nothing || !(vcov isa AbstractMatrix)
        zeros(T, 0, 0)
    else
        Matrix{T}(vcov)
    end
    se_m, vcov_m
end

function _st_gamma_threshold_se(r::SmoothTransitionSVARResult{T}) where {T<:AbstractFloat}
    n = size(r.B0, 1)
    n_L = n * (n + 1) ÷ 2
    n_angles = n * (n - 1) ÷ 2
    pdim = n_L + n_angles + n + 2
    size(r.vcov) == (pdim, pdim) || return nothing, nothing
    idx_xγ = n_L + n_angles + n + 1
    idx_c = pdim
    se_c = sqrt(max(r.vcov[idx_c, idx_c], zero(T)))
    σs = std(r.transition_var)
    σs > 0 || return nothing, se_c
    logγ_lo = log(T(1e-3) / σs)
    logγ_hi = log(T(20) / σs)
    xγ = _st_x_from_gamma(r.gamma, logγ_lo, logγ_hi)
    dγ = ForwardDiff.derivative(x -> _st_gamma_from_x(x, logγ_lo, logγ_hi), xγ)
    se_γ = abs(dγ) * sqrt(max(r.vcov[idx_xγ, idx_xγ], zero(T)))
    se_γ, se_c
end

# (_finite_se!, _spd_inv, _delta_B0_se are defined in src/nongaussian/shared.jl)

# =============================================================================
# K-regime joint ML kernel (Lanne–Lütkepohl–Maciejowska 2010)
# =============================================================================

"""Two-regime start; falls back to an unchecked eigen if λ-gap is tiny."""
function _two_regime_start(Σ1::Matrix{T}, Σ2::Matrix{T}) where {T<:AbstractFloat}
    try
        return _eigendecomposition_id(Σ1, Σ2)
    catch e
        e isa IdentificationError || rethrow()
        L1 = Matrix{T}(safe_cholesky(Σ1; silent=true))
        M = Symmetric(L1 \ Σ2 / L1')
        E = eigen(M)
        λ = max.(real.(E.values), T(1e-4))
        Q = real.(E.vectors)
        idx = sortperm(λ)
        λ = λ[idx]
        Q = Q[:, idx]
        B0 = L1 * Q
        return B0, Q, λ
    end
end

"""`logdet + tr(Σ⁻¹ S)` with a large penalty if `Σ` is not PD. Dual-friendly."""
function _logdet_tr(Σ, S, Tθ)
    Hs = (Σ + Σ') * Tθ(0.5)
    d = det(Hs)
    d > zero(d) || return Tθ(1e8) + abs(d)
    log(d) + tr(Hs \ S)
end

function _logdet_quad(Σ, u, n, Tθ)
    Hs = (Σ + Σ') * Tθ(0.5)
    d = det(Hs)
    d > zero(d) || return Tθ(1e8) + abs(d)
    log(d) + dot(u, Hs \ u)
end

function _k_regime_B_from_params(params, n::Int)
    Tθ = eltype(params)
    B = Matrix{Tθ}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        B[i, j] = params[(j - 1) * n + i]
    end
    B
end

"""Negative concentrated K-regime criterion. Dual-friendly. Free `B`, `Λ₁ = I`."""
function _k_regime_nll(params, n::Int, K::Int, Tks, Sigma_hats)
    Tθ = eltype(params)
    B = _k_regime_B_from_params(params, n)
    nB = n * n
    nll = zero(Tθ)
    ridge = Tθ(1e-10)
    floor_λ = Tθ(1e-12)
    for k in 1:K
        if k == 1
            Σ = B * B'
        else
            i0 = nB + (k - 2) * n
            λ = Vector{Tθ}(undef, n)
            @inbounds for j in 1:n
                λ[j] = max(exp(params[i0 + j]), floor_λ)
            end
            Σ = B * Diagonal(λ) * B'
        end
        Σ = Σ + ridge * I
        nll += Tθ(Tks[k]) * _logdet_tr(Σ, Sigma_hats[k], Tθ)
    end
    nll
end

function _k_regime_B0(params, n::Int)
    _k_regime_B_from_params(params, n)
end

function _k_regime_pack(B, Lambdas, n::Int, K::Int)
    T = eltype(B)
    p = vec(Matrix{T}(B))
    for k in 2:K
        append!(p, log.(max.(Lambdas[k], T(1e-12))))
    end
    p
end

function _k_regime_unpack(params::AbstractVector, n::Int, K::Int)
    Tθ = eltype(params)
    B = _k_regime_B_from_params(params, n)
    nB = n * n
    Lambdas = Vector{Vector{Tθ}}(undef, K)
    Lambdas[1] = ones(Tθ, n)
    for k in 2:K
        i0 = nB + (k - 2) * n
        Lambdas[k] = [exp(params[i0 + j]) for j in 1:n]
    end
    Q = Matrix{Tθ}(I, n, n)
    try
        L = cholesky(Hermitian(B * B')).L
        Q = Matrix(L) \ B
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
    end
    B, Q, Lambdas
end

function _k_regime_normalize(B, Q, Lambdas, n::Int, K::Int)
    idx = sortperm(Lambdas[2])
    B = B[:, idx]
    Q = Q[:, idx]
    Lambdas = [λ[idx] for λ in Lambdas]
    for j in 1:n
        if B[j, j] < 0
            B[:, j] .*= -one(eltype(B))
            Q[:, j] .*= -one(eltype(Q))
        end
    end
    B, Q, Lambdas, idx
end

"""Joint ML of free `B` with `Λ₁ = I` and `Λ₂…K` given regime covariances."""
function _k_regime_ml(Sigma_hats::Vector{Matrix{T}}, Tks::AbstractVector;
                      max_iter::Int=200, tol::T=T(1e-8)) where {T<:AbstractFloat}
    K = length(Sigma_hats)
    n = size(Sigma_hats[1], 1)
    K >= 2 || throw(ArgumentError("need at least 2 regimes"))
    B0, Q, λ = _two_regime_start(Matrix{T}(Sigma_hats[1]), Matrix{T}(Sigma_hats[2]))
    Lambdas = Vector{Vector{T}}(undef, K)
    Lambdas[1] = ones(T, n)
    Lambdas[2] = max.(λ, T(1e-8))
    B0i = robust_inv(B0; silent=true)
    for k in 3:K
        Lambdas[k] = max.(diag(B0i * Sigma_hats[k] * B0i'), T(1e-8))
    end
    params0 = _k_regime_pack(B0, Lambdas, n, K)
    Tks_T = T[T(t) for t in Tks]
    obj = p -> begin
        v = try
            _k_regime_nll(p, n, K, Tks_T, Sigma_hats)
        catch _err
            _is_optimizer_fallback_error(_err) || rethrow(_err)
            T(1e20)
        end
        isfinite(v) ? v : T(1e20)
    end
    conv = true
    nit = 0
    p = params0
    # K=2 identification is the eigendecomposition (Lanne–Lütkepohl). LBFGS on
    # Optim v1 can report a lower nll at a spurious rotation (Julia 1.10 CI).
    if K > 2
        nll0 = obj(params0)
        result = _minimize_unconstrained(obj, params0; method=:lbfgs, ad=:forward,
                                         iterations=max_iter, g_tol=tol,
                                         f_reltol=T(1e-12))
        p_opt = Vector{T}(result.minimizer)
        p = obj(p_opt) <= nll0 ? p_opt : params0
        conv = result.converged
        nit = result.iterations
    end
    B, Q, Lambdas = _k_regime_unpack(p, n, K)
    B, Q, Lambdas, idx = _k_regime_normalize(B, Q, Lambdas, n, K)
    Lfac = Matrix{T}(safe_cholesky(B * B'; silent=true))
    Q = Lfac \ B
    p = _k_regime_pack(B, Lambdas, n, K)
    (B, Q, Lambdas, p, Lfac, conv, nit, idx)
end

function _k_regime_lambda(params, n::Int, k::Int)
    Tθ = eltype(params)
    nB = n * n
    k == 1 && return ones(Tθ, n)
    i0 = nB + (k - 2) * n
    [max(exp(params[i0 + j]), Tθ(1e-12)) for j in 1:n]
end

"""Full Gaussian nll of the K-regime SVAR. Dual-friendly."""
function _k_regime_full_nll(params, U, regimes, n::Int, K::Int)
    Tθ = eltype(params)
    B = _k_regime_B_from_params(params, n)
    ridge = Tθ(1e-10)
    log2π = log(Tθ(2) * Tθ(π))
    half = Tθ(0.5)
    Σinv = Vector{Matrix{Tθ}}(undef, K)
    ld = Vector{Tθ}(undef, K)
    for k in 1:K
        λ = _k_regime_lambda(params, n, k)
        Σ = B * Diagonal(λ) * B' + ridge * I
        Hs = (Σ + Σ') * Tθ(0.5)
        d = det(Hs)
        if d <= zero(d)
            ld[k] = Tθ(1e8)
            Σinv[k] = Matrix{Tθ}(I, n, n)
        else
            ld[k] = log(d)
            Σinv[k] = Hs \ I
        end
    end
    nll = zero(Tθ)
    T_obs = size(U, 1)
    @inbounds for t in 1:T_obs
        k = regimes[t]
        u = view(U, t, :)
        nll += half * (Tθ(n) * log2π + ld[k] + dot(u, Σinv[k] * u))
    end
    nll
end

function _k_regime_obs_nll(params, u, k::Int, n::Int, K::Int)
    Tθ = eltype(params)
    B = _k_regime_B_from_params(params, n)
    λ = _k_regime_lambda(params, n, k)
    Σ = B * Diagonal(λ) * B' + Tθ(1e-10) * I
    half = Tθ(0.5)
    log2π = log(Tθ(2) * Tθ(π))
    half * (Tθ(n) * log2π + _logdet_quad(Σ, u, n, Tθ))
end

function _sandwich_meat(params::Vector{T}, U, regimes, n::Int, K::Int) where {T<:AbstractFloat}
    T_obs = size(U, 1)
    p = length(params)
    meat = zeros(T, p, p)
    for t in 1:T_obs
        g = ForwardDiff.gradient(
            θ -> _k_regime_obs_nll(θ, view(U, t, :), regimes[t], n, K), params)
        meat .+= g * g'
    end
    meat
end

function _external_vcov(p::Vector{T}, U, regimes, n::Int, K::Int) where {T<:AbstractFloat}
    nll = θ -> _k_regime_full_nll(θ, U, regimes, n, K)
    H = _fd_hessian_from_grad(nll, p)
    Hinv = _spd_inv(H)
    meat = try
        _sandwich_meat(p, U, regimes, n, K)
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        return Hinv
    end
    V = Hinv * meat * Hinv
    any(!isfinite, V) ? Hinv : Matrix{T}((V + V') / 2)
end

function _k_regime_conc_ll(B, Lambdas, Tks, Sigma_hats)
    T = eltype(B)
    n = size(B, 1)
    K = length(Tks)
    ll = zero(T)
    log2π = log(T(2) * T(π))
    for k in 1:K
        Σ = B * Diagonal(Lambdas[k]) * B' + T(1e-10) * I
        ll -= T(0.5) * T(Tks[k]) * (T(n) * log2π + _logdet_tr(Σ, Sigma_hats[k], T))
    end
    ll
end

"""Restricted K-regime ML with zeros on B₀. Dual-friendly objective."""
function _k_regime_restricted_ml(B0::Matrix{T}, Lambdas, mask::BitMatrix,
                                  Sigma_hats, Tks; max_iter::Int=200) where {T<:AbstractFloat}
    n = size(B0, 1)
    K = length(Tks)
    free = .!mask
    n_free = count(free)
    B_start = copy(B0)
    B_start[mask] .= zero(T)
    logΛ0 = T[]
    for k in 2:K
        append!(logΛ0, log.(max.(Lambdas[k], T(1e-8))))
    end
    p0 = vcat(B_start[free], logΛ0)
    Tks_T = T[T(t) for t in Tks]
    obj = p -> begin
        Tθ = eltype(p)
        B = zeros(Tθ, n, n)
        B[free] = p[1:n_free]
        nll = zero(Tθ)
        for k in 1:K
            if k == 1
                λ = ones(Tθ, n)
            else
                i0 = n_free + (k - 2) * n
                λ = [exp(clamp(p[i0 + j], Tθ(-25), Tθ(25))) for j in 1:n]
            end
            Σ = B * Diagonal(λ) * B' + Tθ(1e-10) * I
            all(isfinite, Σ) || return Tθ(1e20)
            nll += Tθ(Tks_T[k]) * _logdet_tr(Σ, Sigma_hats[k], Tθ)
        end
        isfinite(nll) ? nll : Tθ(1e20)
    end
    res = _minimize_unconstrained(obj, p0; method=:lbfgs, ad=:forward,
                                  iterations=max_iter, g_tol=T(1e-8),
                                  allow_f_increases=true)
    p = Vector{T}(res.minimizer)
    B = zeros(T, n, n)
    B[free] = p[1:n_free]
    Lambdas_r = Vector{Vector{T}}(undef, K)
    Lambdas_r[1] = ones(T, n)
    for k in 2:K
        i0 = n_free + (k - 2) * n
        Lambdas_r[k] = exp.(clamp.(p[i0+1:i0+n], T(-25), T(25)))
    end
    _k_regime_conc_ll(B, Lambdas_r, Tks_T, Sigma_hats), B
end

function _st_restricted_nll(params, U, s, sigma_s, n::Int, logγ_lo, logγ_hi,
                             free::BitMatrix, n_free::Int)
    Tθ = eltype(params)
    B = zeros(Tθ, n, n)
    B[free] = params[1:n_free]
    logΛ = view(params, (n_free + 1):(n_free + n))
    xγ = params[n_free + n + 1]
    cc = params[n_free + n + 2]
    γ = _st_gamma_from_x(xγ, logγ_lo, logγ_hi)
    half = Tθ(0.5)
    log2π = log(Tθ(2) * Tθ(π))
    floor_d = Tθ(1e-12)
    nll = zero(Tθ)
    T_obs = size(U, 1)
    ridge = Tθ(1e-10)
    for t in 1:T_obs
        G_t = _logistic_transition(s[t], γ, cc, sigma_s)
        λterm = Vector{Tθ}(undef, n)
        @inbounds for j in 1:n
            λj = exp(logΛ[j])
            λterm[j] = max(one(Tθ) + G_t * (λj - one(Tθ)), floor_d)
        end
        Σ = B * Diagonal(λterm) * B' + ridge * I
        u = view(U, t, :)
        nll += half * (Tθ(n) * log2π + _logdet_quad(Σ, u, n, Tθ))
    end
    nll
end

function _garch_restricted_nll(params, U, cond_var, free::BitMatrix, n_free::Int, n::Int)
    Tθ = eltype(params)
    B = zeros(Tθ, n, n)
    B[free] = params[1:n_free]
    shocks = U * (B \ I)'
    T_obs = size(U, 1)
    nll = zero(Tθ)
    log2π = log(Tθ(2) * Tθ(π))
    half = Tθ(0.5)
    @inbounds for t in 1:T_obs, j in 1:n
        nll += half * (log2π + log(cond_var[t, j]) + shocks[t, j]^2 / cond_var[t, j])
    end
    nll += Tθ(T_obs) * log(max(abs(det(B)), Tθ(1e-16)))
    nll
end

function _ms_complete_nll(params, U, smoothed, n::Int, K::Int)
    Tθ = eltype(params)
    B = _k_regime_B_from_params(params, n)
    ridge = Tθ(1e-10)
    log2π = log(Tθ(2) * Tθ(π))
    half = Tθ(0.5)
    Σinv = Vector{Matrix{Tθ}}(undef, K)
    ld = Vector{Tθ}(undef, K)
    for k in 1:K
        λ = _k_regime_lambda(params, n, k)
        Σ = B * Diagonal(λ) * B' + ridge * I
        Hs = (Σ + Σ') * Tθ(0.5)
        d = det(Hs)
        if d <= zero(d)
            ld[k] = Tθ(1e8)
            Σinv[k] = Matrix{Tθ}(I, n, n)
        else
            ld[k] = log(d)
            Σinv[k] = Hs \ I
        end
    end
    nll = zero(Tθ)
    T_obs = size(U, 1)
    @inbounds for t in 1:T_obs
        u = view(U, t, :)
        for k in 1:K
            w = Tθ(smoothed[t, k])
            w <= 0 && continue
            nll += w * half * (Tθ(n) * log2π + ld[k] + dot(u, Σinv[k] * u))
        end
    end
    nll
end

"""
Observed-data negative log-likelihood of the Markov-switching SVAR via the
log-sum-exp Hamilton forward filter. Dual-friendly for `ForwardDiff.hessian`,
yielding exact observed-data information (Louis' Missing Information Principle).
"""
function _ms_observed_nll(params, U, P::AbstractMatrix, n::Int, K::Int)
    Tθ = eltype(params)
    B = _k_regime_B_from_params(params, n)
    ridge = Tθ(1e-10)
    log2π = log(Tθ(2) * Tθ(π))
    half = Tθ(0.5)
    nlog2π = Tθ(n) * log2π

    Σinv = Vector{Matrix{Tθ}}(undef, K)
    ld = Vector{Tθ}(undef, K)
    for k in 1:K
        λ = _k_regime_lambda(params, n, k)
        Σ = B * Diagonal(λ) * transpose(B) + ridge * I
        Hs = (Σ + transpose(Σ)) * half
        d = det(Hs)
        if d <= zero(d)
            ld[k] = Tθ(1e8)
            Σinv[k] = Matrix{Tθ}(I, n, n)
        else
            ld[k] = log(d)
            Σinv[k] = Hs \ I
        end
    end

    # Ergodic initial state distribution from P
    Pf = Matrix{Float64}(P)
    A = [transpose(Pf) - I; ones(Float64, 1, K)]
    b = [zeros(Float64, K); 1.0]
    xi_0_f = try
        (transpose(A) * A) \ (transpose(A) * b)
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        fill(1.0 / K, K)
    end
    xi_0_f = max.(xi_0_f, 1e-12)
    xi_0_f ./= sum(xi_0_f)

    xi_pred = Tθ.(xi_0_f)
    PT = Tθ.(Pf)
    log_joint = Vector{Tθ}(undef, K)
    w_filt = Vector{Tθ}(undef, K)
    loglik = zero(Tθ)
    T_obs = size(U, 1)
    floor_p = Tθ(1e-300)

    @inbounds for t in 1:T_obs
        u = view(U, t, :)
        for k in 1:K
            log_eta = -half * (nlog2π + ld[k] + dot(u, Σinv[k] * u))
            p_k = xi_pred[k] > floor_p ? xi_pred[k] : floor_p
            log_joint[k] = log(p_k) + log_eta
        end
        m = log_joint[1]
        for k in 2:K
            if log_joint[k] > m
                m = log_joint[k]
            end
        end
        s_exp = zero(Tθ)
        for k in 1:K
            wk = exp(log_joint[k] - m)
            w_filt[k] = wk
            s_exp += wk
        end
        s_safe = s_exp > floor_p ? s_exp : floor_p
        loglik += m + log(s_safe)
        inv_s = one(Tθ) / s_safe
        for k in 1:K
            w_filt[k] *= inv_s
        end
        if t < T_obs
            xi_next = transpose(PT) * w_filt
            for k in 1:K
                xi_pred[k] = xi_next[k]
            end
        end
    end
    -loglik
end

"""Align a full-sample (`T_full = size(model.Y, 1)`) or residual-sample (`T_obs = size(model.U, 1)`) vector to `model.U`."""
function _align_var_series(v::AbstractVector, model::VARModel, name::String)
    T_obs = size(model.U, 1)
    T_full = size(model.Y, 1)
    nv = length(v)
    nv >= T_obs || throw(DimensionMismatch(
        "$name length ($nv) must be ≥ T_obs ($T_obs)."))
    if nv == T_obs
        return v
    elseif nv == T_full
        return @view v[(model.p + 1):T_full]
    else
        return @view v[(nv - T_obs + 1):nv]
    end
end

# =============================================================================
# Hamilton Filter/Smoother
# =============================================================================

"""Hamilton (1989) forward filter for Markov-switching model (log-sum-exp stabilized)."""
function _hamilton_filter(U::Matrix{T}, Sigma_regimes::Vector{Matrix{T}},
                          transition_matrix::Matrix{T}) where {T<:AbstractFloat}
    T_obs, n = size(U)
    K = length(Sigma_regimes)

    # Precompute
    Sigma_invs = [robust_inv(S) for S in Sigma_regimes]
    logdet_Sigmas = [logdet_safe(S) for S in Sigma_regimes]

    filtered_probs = zeros(T, T_obs, K)
    predicted_probs = zeros(T, T_obs, K)
    loglik = zero(T)

    # Initial probabilities: ergodic distribution
    P = transition_matrix
    A = [P' - I; ones(T, 1, K)]
    b = [zeros(T, K); one(T)]
    xi_0 = try
        (A' * A) \ (A' * b)
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        fill(one(T) / K, K)
    end
    xi_0 = max.(xi_0, floatmin(T))
    xi_0 ./= sum(xi_0)

    predicted_probs[1, :] = xi_0
    log_joint = Vector{T}(undef, K)
    half = T(0.5)
    nlog2pi = T(n) * log(T(2π))
    tiny = floatmin(T)

    for t in 1:T_obs
        u = @view U[t, :]
        xi_pred = t == 1 ? xi_0 : @view(predicted_probs[t, :])

        @inbounds for k in 1:K
            log_eta = -half * (nlog2pi + logdet_Sigmas[k] + dot(u, Sigma_invs[k] * u))
            log_joint[k] = log(max(xi_pred[k], tiny)) + log_eta
        end

        m = maximum(log_joint)
        if !isfinite(m)
            filtered_probs[t, :] .= one(T) / K
            loglik += log(tiny)
        else
            s_exp = zero(T)
            @inbounds for k in 1:K
                w = exp(log_joint[k] - m)
                log_joint[k] = w
                s_exp += w
            end
            s_safe = max(s_exp, tiny)
            loglik += m + log(s_safe)
            inv_s = one(T) / s_safe
            @inbounds for k in 1:K
                filtered_probs[t, k] = log_joint[k] * inv_s
            end
        end

        if t < T_obs
            predicted_probs[t + 1, :] = P' * @view(filtered_probs[t, :])
        end
    end

    (filtered_probs, predicted_probs, loglik)
end

"""Kim (1994) backward smoother for Markov-switching model."""
function _hamilton_smoother(filtered_probs::Matrix{T}, predicted_probs::Matrix{T},
                            transition_matrix::Matrix{T}) where {T<:AbstractFloat}
    T_obs, K = size(filtered_probs)
    smoothed = zeros(T, T_obs, K)
    smoothed[T_obs, :] = filtered_probs[T_obs, :]

    P = transition_matrix
    for t in (T_obs-1):-1:1
        for i in 1:K
            s = zero(T)
            for j in 1:K
                pred_j = max(predicted_probs[t + 1, j], eps(T))
                s += P[i, j] * smoothed[t + 1, j] / pred_j
            end
            smoothed[t, i] = filtered_probs[t, i] * s
        end
        # Normalize
        total = sum(smoothed[t, :])
        if total > 0
            smoothed[t, :] /= total
        end
    end
    smoothed
end

"""EM step for Markov-switching covariances and transition matrix.

Uses Kim (1994) joint smoothed probabilities for the transition matrix update:
  ξ_{t-1,t|T}(i,j) = ξ_{t|T}(j) · P[i,j] · ξ_{t-1|t-1}(i) / ξ_{t|t-1}(j)
"""
function _ms_em_step(U::Matrix{T}, smoothed::Matrix{T}, filtered::Matrix{T},
                      predicted::Matrix{T}, P::Matrix{T}, K::Int) where {T<:AbstractFloat}
    T_obs, n = size(U)

    # Update covariance matrices (uses smoothed probabilities as weights)
    Sigma_new = Vector{Matrix{T}}(undef, K)
    for k in 1:K
        w = max.(smoothed[:, k], eps(T))
        w_sum = sum(w)
        Sigma_k = zeros(T, n, n)
        for t in 1:T_obs
            u = @view U[t, :]
            Sigma_k .+= w[t] * (u * u')
        end
        Sigma_new[k] = Symmetric(Sigma_k / w_sum)
        # Regularize
        Sigma_new[k] = Sigma_new[k] + eps(T) * I
    end

    # Update transition matrix using Kim (1994) / Hamilton (1994 Ch.22)
    # joint smoothed probabilities instead of marginal products
    P_new = zeros(T, K, K)
    for t in 2:T_obs
        for i in 1:K
            for j in 1:K
                pred_j = max(predicted[t, j], eps(T))
                joint_ij = smoothed[t, j] * P[i, j] * filtered[t-1, i] / pred_j
                P_new[i, j] += joint_ij
            end
        end
    end
    # Normalize rows
    for i in 1:K
        row_sum = sum(P_new[i, :])
        if row_sum > 0
            P_new[i, :] /= row_sum
        else
            P_new[i, :] .= one(T) / K
        end
    end

    (Sigma_new, P_new)
end

# =============================================================================
# Public API: Markov-Switching
# =============================================================================

function _ms_chunk_init(U::Matrix{T}, K::Int) where {T<:AbstractFloat}
    T_obs, n = size(U)
    Sigma_regimes = Vector{Matrix{T}}(undef, K)
    chunk = max(T_obs ÷ K, 1)
    for k in 1:K
        idx_start = (k - 1) * chunk + 1
        idx_end = k == K ? T_obs : min(k * chunk, T_obs)
        U_k = U[idx_start:idx_end, :]
        Sigma_regimes[k] = cov(U_k) + eps(T) * I
    end
    P = zeros(T, K, K)
    for i in 1:K, j in 1:K
        P[i, j] = i == j ? T(0.9) : T(0.1) / (K - 1)
    end
    Sigma_regimes, P
end

function _ms_dirichlet_init(U::Matrix{T}, K::Int, rng::AbstractRNG) where {T<:AbstractFloat}
    T_obs, n = size(U)
    P = zeros(T, K, K)
    for i in 1:K
        α = ones(Float64, K)
        α[i] = 8.0
        P[i, :] = T.(rand(rng, Dirichlet(α)))
    end
    π = T.(rand(rng, Dirichlet(ones(Float64, K))))
    labels = Vector{Int}(undef, T_obs)
    @inbounds for t in 1:T_obs
        u = rand(rng)
        c = zero(T)
        labels[t] = K
        for k in 1:K
            c += π[k]
            if u <= c
                labels[t] = k
                break
            end
        end
    end
    Sigma_regimes = Vector{Matrix{T}}(undef, K)
    Σfull = cov(U) + eps(T) * I
    for k in 1:K
        idx = findall(==(k), labels)
        if length(idx) < n + 1
            Sigma_regimes[k] = Σfull + T(0.05 * k) * I
        else
            Sigma_regimes[k] = cov(U[idx, :]) + eps(T) * I
        end
    end
    Sigma_regimes, P
end

function _ms_em_run(U::Matrix{T}, K::Int, max_iter::Int, tol::T,
                     Sigma_regimes, P) where {T<:AbstractFloat}
    loglik_old = T(-Inf)
    converged = false
    iter = 0
    smoothed = zeros(T, size(U, 1), K)
    for it in 1:max_iter
        iter = it
        filtered, predicted, loglik = _hamilton_filter(U, Sigma_regimes, P)
        smoothed = _hamilton_smoother(filtered, predicted, P)
        if abs(loglik - loglik_old) < tol * abs(loglik_old + one(T))
            converged = true
            break
        end
        loglik_old = loglik
        Sigma_regimes, P = _ms_em_step(U, smoothed, filtered, predicted, P, K)
    end
    filtered, predicted, loglik = _hamilton_filter(U, Sigma_regimes, P)
    smoothed = _hamilton_smoother(filtered, predicted, P)
    (Sigma=Sigma_regimes, P=P, smoothed=smoothed, loglik=loglik,
     converged=converged, iter=iter)
end

"""Permute MS states so regime 1 has the smallest `tr(Σ)`.

EM labels are arbitrary. `B₀` is unit-variance in regime 1, so a quiet/loud
swap rescales columns — Procrustes vs the DGP `B₀` is ≈1.08 on the two-regime
recovery DGP (Julia 1.10 CI). Ties keep the original order.
"""
function _ms_order_regimes(Sigma::Vector{Matrix{T}}, P::Matrix{T},
                           smoothed::Matrix{T}) where {T<:AbstractFloat}
    idx = sortperm([tr(S) for S in Sigma])
    idx == eachindex(Sigma) && return Sigma, P, smoothed
    (Sigma[idx], P[idx, idx], smoothed[:, idx])
end

"""
    identify_markov_switching(model::VARModel; n_regimes::Int=2, max_iter::Int=500,
                              tol::T=T(1e-6), n_starts::Int=5,
                              rng::AbstractRNG=Random.default_rng(),
                              seed::Union{Integer,Nothing}=nothing) -> MarkovSwitchingSVARResult

Identify SVAR via Markov-switching heteroskedasticity (Lanne & Lütkepohl 2008;
Lanne–Lütkepohl–Maciejowska 2010).

Estimates regime-specific covariances by EM, then identifies a common `B₀` and
`Λ₂…K` by joint ML (`Σ_k = B Λ_k B'`, `Λ₁ = I`). States are ordered so regime 1
is the lowest-trace (quiet) covariance; `B₀` is unit-variance in that regime.
Multiple Dirichlet starts (`n_starts`, default 5); the start with the highest
likelihood is returned.

# Keyword Arguments
- `n_regimes::Int=2`: number of Markov volatility regimes (`>= 2`).
- `max_iter::Int=500`: maximum EM iterations per start.
- `tol::T=T(1e-6)`: EM log-likelihood convergence tolerance.
- `n_starts::Int=5`: number of EM initializations (one chunked deterministic start plus Dirichlet draws).
- `rng::AbstractRNG=Random.default_rng()`: random number generator for Dirichlet starts.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# References
- Lanne, M., & Lütkepohl, H. (2008). Identifying Monetary Policy Shocks via Changes in Volatility. *Journal of Money, Credit and Banking*, 40(6), 1131–1149.
- Lanne, M., Lütkepohl, H., & Maciejowska, K. (2010). Structural vector autoregressions with Markov switching. *Journal of Economic Dynamics and Control*, 34(2), 121–131.
- Rigobon, R. (2003). Identification Through Heteroskedasticity. *Review of Economics and Statistics*, 85(4), 777–792.
"""
function identify_markov_switching(model::VARModel{T}; n_regimes::Int=2,
                                    max_iter::Int=500,
                                    tol::T=T(1e-6),
                                    n_starts::Int=5,
                                    rng::AbstractRNG=Random.default_rng(),
                                    seed::Union{Integer,Nothing}=nothing) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    n = nvars(model)
    K = n_regimes
    K >= 2 || throw(ArgumentError("n_regimes must be ≥ 2, got $K"))
    n_starts >= 1 || throw(ArgumentError("n_starts must be ≥ 1, got $n_starts"))

    seeds = rand(rng, UInt64, n_starts)
    packed = Vector{NamedTuple}(undef, n_starts)
    _parallel_for(n_starts; greedy=true) do s
        rng_s = Random.Xoshiro(seeds[s])
        Σ0, P0 = s == 1 ? _ms_chunk_init(model.U, K) : _ms_dirichlet_init(model.U, K, rng_s)
        packed[s] = _ms_em_run(model.U, K, max_iter, tol, Σ0, P0)
    end
    best = 1
    best_ll = T(-Inf)
    for s in 1:n_starts
        if packed[s].loglik > best_ll
            best_ll = packed[s].loglik
            best = s
        end
    end
    st = packed[best]
    Sigma, P, smoothed0 = _ms_order_regimes(st.Sigma, st.P, st.smoothed)
    Tks = vec(sum(smoothed0, dims=1))
    B0, _, Lambdas, p, _, _, _, _ = _k_regime_ml(Sigma, Tks)
    Sigma_struct = [Matrix{T}(Symmetric(B0 * Diagonal(Lambdas[k]) * B0')) + eps(T) * I for k in 1:K]
    filtered, predicted, loglik = _hamilton_filter(model.U, Sigma_struct, P)
    smoothed = _hamilton_smoother(filtered, predicted, P)
    total_iter = st.iter
    converged = st.converged

    # For K >= 3, Σ_k = B₀ Λ_k B₀' is overidentified; run constrained EM iterations
    # so (B₀, Λ_k, P, smoothed) maximize the structured Markov-switching log-likelihood.
    if K >= 3
        max_cem = min(max_iter, 30)
        for _ in 1:max_cem
            Sigma_w, P_cand = _ms_em_step(model.U, smoothed, filtered, predicted, P, K)
            Tks_w = vec(sum(smoothed, dims=1))
            B0_c, _, Lambdas_c, p_c, _, _, _, _ = _k_regime_ml(Sigma_w, Tks_w)
            Sigma_c = [Matrix{T}(Symmetric(B0_c * Diagonal(Lambdas_c[k]) * B0_c')) + eps(T) * I for k in 1:K]
            filt_c, pred_c, ll_c = _hamilton_filter(model.U, Sigma_c, P_cand)
            if isfinite(ll_c) && ll_c >= loglik - T(1e-10)
                rel_impr = abs(ll_c - loglik)
                B0, Lambdas, p = B0_c, Lambdas_c, p_c
                Sigma_struct, P = Sigma_c, P_cand
                filtered, predicted, loglik = filt_c, pred_c, ll_c
                smoothed = _hamilton_smoother(filtered, predicted, P)
                total_iter += 1
                if rel_impr < tol * abs(loglik + one(T))
                    converged = true
                    break
                end
            else
                break
            end
        end
        # Ensure regime 1 remains lowest-trace after constrained updates
        ord = sortperm([tr(S) for S in Sigma_struct])
        if ord[1] != 1
            Sigma_struct = Sigma_struct[ord]
            P = P[ord, ord]
            smoothed = smoothed[:, ord]
            lam1 = max.(Lambdas[ord[1]], T(1e-8))
            B0 = B0 * Diagonal(sqrt.(lam1))
            Lambdas = [k == 1 ? ones(T, n) : max.(Lambdas[ord[k]] ./ lam1, T(1e-8)) for k in 1:K]
            Q_tmp = Matrix{T}(I, n, n)
            B0, _, Lambdas, _ = _k_regime_normalize(B0, Q_tmp, Lambdas, n, K)
            p = _k_regime_pack(B0, Lambdas, n, K)
            Sigma_struct = [Matrix{T}(Symmetric(B0 * Diagonal(Lambdas[k]) * B0')) + eps(T) * I for k in 1:K]
            filtered, predicted, loglik = _hamilton_filter(model.U, Sigma_struct, P)
            smoothed = _hamilton_smoother(filtered, predicted, P)
        end
    end

    cq = mean(maximum(smoothed, dims=2))

    # Unconditional orthogonal Q preserving B₀ column directions & signs across regimes
    w_bar = vec(mean(smoothed, dims=1))
    lambda_bar = zeros(T, n)
    for k in 1:K
        lambda_bar .+= w_bar[k] .* Lambdas[k]
    end
    Q = _heteroskedastic_uncond_Q(B0, lambda_bar)

    # Observed-data Hessian via Hamilton forward filter (Louis' Missing Information Principle)
    se = fill(T(NaN), n, n)
    V = zeros(T, 0, 0)
    try
        nll_obs = θ -> _ms_observed_nll(θ, model.U, P, n, K)
        V = _spd_inv(_fd_hessian_from_grad(nll_obs, p))
        se, _ = _delta_B0_se(p, V, θ -> _k_regime_B0(θ, n), n)
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        se = fill(T(NaN), n, n)
        V = zeros(T, 0, 0)
    end

    # Empirical smoothed regime covariances for data-based restriction LR tests
    # (keeping Sigma_regimes == B0 * Λ_k * B0' for structural consistency).
    Sigma_emp = Vector{Matrix{T}}(undef, K)
    T_u = size(model.U, 1)
    for k in 1:K
        wk = max.(smoothed[:, k], eps(T))
        wsum = sum(wk)
        Sk = zeros(T, n, n)
        @inbounds for t in 1:T_u
            u = @view model.U[t, :]
            Sk .+= wk[t] .* (u * u')
        end
        Sigma_emp[k] = Matrix{T}(Symmetric(Sk ./ wsum)) + eps(T) * I
    end

    shocks = Matrix{T}((robust_inv(B0) * model.U')')
    MarkovSwitchingSVARResult{T}(B0, Q, Sigma_struct, Lambdas, smoothed, P,
                                  loglik, converged, total_iter, K, se, V, T(cq),
                                  shocks, _default_shock_names(n), Sigma_emp)
end

# =============================================================================
# GARCH(1,1) Helpers
# =============================================================================

"""GARCH(1,1) conditional variance filter: h_t = ω + α ε²_{t-1} + β h_{t-1}. Dual-friendly."""
function _garch11_filter(omega, alpha, beta, epsilon_sq)
    T_obs = length(epsilon_sq)
    Tθ = promote_type(typeof(omega), eltype(epsilon_sq))
    h = Vector{Tθ}(undef, T_obs)
    den = one(Tθ) - Tθ(alpha) - Tθ(beta)
    den = den < Tθ(1e-12) ? Tθ(1e-12) : den
    h[1] = Tθ(omega) / den
    @inbounds for t in 2:T_obs
        ht = Tθ(omega) + Tθ(alpha) * epsilon_sq[t - 1] + Tθ(beta) * h[t - 1]
        h[t] = ht < Tθ(1e-12) ? Tθ(1e-12) : ht
    end
    h
end

"""Smooth strictly-stationary GARCH(1,1) unpacking: ω > 0, α > 0, β > 0, α + β < 0.995."""
function _garch_unpack_shock(p)
    Tθ = eltype(p)
    omega = exp(clamp(p[1], Tθ(-20), Tθ(20)))
    s_tot = Tθ(0.995) / (one(Tθ) + exp(-clamp(p[2], Tθ(-30), Tθ(30))))
    frac = one(Tθ) / (one(Tθ) + exp(-clamp(p[3], Tθ(-30), Tθ(30))))
    alpha = s_tot * frac
    beta = s_tot * (one(Tθ) - frac)
    omega, alpha, beta
end

function _garch_pack_shock(omega::T, alpha::T, beta::T) where {T<:AbstractFloat}
    s_tot = clamp(alpha + beta, T(1e-6), T(0.994))
    frac = clamp(alpha / s_tot, T(1e-6), one(T) - T(1e-6))
    p1 = clamp(log(max(omega, T(1e-12))), T(-20), T(20))
    p2 = -log(T(0.995) / s_tot - one(T))
    p3 = -log(one(T) / frac - one(T))
    T[p1, p2, p3]
end

"""Smooth strictly-stationary unit-variance-targeted GARCH(1,1) unpacking (ω = 1 - α - β)."""
function _garch_unpack_ab(p)
    Tθ = eltype(p)
    s_tot = Tθ(0.995) / (one(Tθ) + exp(-clamp(p[1], Tθ(-30), Tθ(30))))
    frac = one(Tθ) / (one(Tθ) + exp(-clamp(p[2], Tθ(-30), Tθ(30))))
    alpha = s_tot * frac
    beta = s_tot * (one(Tθ) - frac)
    alpha, beta
end

function _garch_pack_ab(alpha::T, beta::T) where {T<:AbstractFloat}
    s_tot = clamp(alpha + beta, T(1e-6), T(0.994))
    frac = clamp(alpha / s_tot, T(1e-6), one(T) - T(1e-6))
    T[-log(T(0.995) / s_tot - one(T)), -log(one(T) / frac - one(T))]
end

"""Pre-whitened GARCH-SVAR negative log-likelihood in (θ, unconstrained GARCH) params.
Uses `shocks = Z_L * Q` (zero matrix inversions inside L-BFGS / AD). Dual-friendly."""
function _garch_svar_nll_whitened(params, Z_L, logdet_L, n::Int; flip_last::Bool=false)
    Tθ = eltype(params)
    n_angles = n * (n - 1) ÷ 2
    Q = n_angles == 0 ? Matrix{Tθ}(I, n, n) :
        _givens_to_orthogonal(view(params, 1:n_angles), n)
    if flip_last && n > 1
        S_last = Diagonal(Tθ[j < n ? one(Tθ) : -one(Tθ) for j in 1:n])
        Q = Q * S_last
    end
    shocks = Z_L * Q
    T_obs = size(Z_L, 1)
    nll = zero(Tθ)
    log2π = log(Tθ(2) * Tθ(π))
    half = Tθ(0.5)
    for j in 1:n
        i0 = n_angles + (j - 1) * 3
        omega, alpha, beta = _garch_unpack_shock(view(params, (i0 + 1):(i0 + 3)))
        resid_sq = shocks[:, j] .^ 2
        h = _garch11_filter(omega, alpha, beta, resid_sq)
        @inbounds for t in 1:T_obs
            nll += half * (log2π + log(h[t]) + resid_sq[t] / h[t])
        end
    end
    nll += Tθ(T_obs) * Tθ(logdet_L)
    nll
end

"""Pre-whitened per-observation GARCH-SVAR log-likelihood vector `[ℓ_1, ..., ℓ_T]`."""
function _garch_svar_obs_ll_vec_whitened(params, Z_L, logdet_L, n::Int; flip_last::Bool=false)
    Tθ = eltype(params)
    n_angles = n * (n - 1) ÷ 2
    Q = n_angles == 0 ? Matrix{Tθ}(I, n, n) :
        _givens_to_orthogonal(view(params, 1:n_angles), n)
    if flip_last && n > 1
        S_last = Diagonal(Tθ[j < n ? one(Tθ) : -one(Tθ) for j in 1:n])
        Q = Q * S_last
    end
    shocks = Z_L * Q
    T_obs = size(Z_L, 1)
    log2π = log(Tθ(2) * Tθ(π))
    half = Tθ(0.5)
    ell = fill(-Tθ(logdet_L), T_obs)
    for j in 1:n
        i0 = n_angles + (j - 1) * 3
        omega, alpha, beta = _garch_unpack_shock(view(params, (i0 + 1):(i0 + 3)))
        resid_sq = shocks[:, j] .^ 2
        h = _garch11_filter(omega, alpha, beta, resid_sq)
        @inbounds for t in 1:T_obs
            ell[t] -= half * (log2π + log(h[t]) + resid_sq[t] / h[t])
        end
    end
    ell
end

"""GARCH-SVAR negative log-likelihood in (θ, unconstrained GARCH) params. Dual-friendly."""
function _garch_svar_nll(params, U, Lmat, n::Int; flip_last::Bool=false)
    Tθ = promote_type(eltype(params), eltype(Lmat))
    Z_L = transpose(LowerTriangular(Lmat) \ transpose(U))
    logdet_L = sum(i -> log(max(abs(Lmat[i, i]), Tθ(1e-16))), 1:n)
    _garch_svar_nll_whitened(params, Z_L, logdet_L, n; flip_last=flip_last)
end

"""Per-observation GARCH-SVAR log-likelihood vector `[ℓ_1, ..., ℓ_T]` for score matrix `G_t`."""
function _garch_svar_obs_ll_vec(params, U, Lmat, n::Int; flip_last::Bool=false)
    Tθ = promote_type(eltype(params), eltype(Lmat))
    Z_L = transpose(LowerTriangular(Lmat) \ transpose(U))
    logdet_L = sum(i -> log(max(abs(Lmat[i, i]), Tθ(1e-16))), 1:n)
    _garch_svar_obs_ll_vec_whitened(params, Z_L, logdet_L, n; flip_last=flip_last)
end

"""
Free-`B` unit-variance-targeted GARCH-SVAR negative log-likelihood (`ω_j = 1 - α_j - β_j`)
with dynamic GARCH re-filtering. Used by `test_restrictions(::GARCHSVARResult)` so
restricted (`B[mask] = 0`) and unrestricted (`all free`) models are strictly nested.
"""
function _garch_free_nll(params, U, free::BitMatrix, n_free::Int, n::Int)
    Tθ = eltype(params)
    B = zeros(Tθ, n, n)
    B[free] = view(params, 1:n_free)
    dB = abs(det(B))
    dB <= Tθ(1e-14) && return Tθ(1e12)
    shocks = U * transpose(inv(B))
    T_obs = size(U, 1)
    nll = zero(Tθ)
    log2π = log(Tθ(2) * Tθ(π))
    half = Tθ(0.5)
    for j in 1:n
        i0 = n_free + (j - 1) * 2
        alpha, beta = _garch_unpack_ab(view(params, (i0 + 1):(i0 + 2)))
        omega = max(one(Tθ) - alpha - beta, Tθ(1e-6))
        resid_sq = shocks[:, j] .^ 2
        h = _garch11_filter(omega, alpha, beta, resid_sq)
        @inbounds for t in 1:T_obs
            nll += half * (log2π + log(h[t]) + resid_sq[t] / h[t])
        end
    end
    nll += Tθ(T_obs) * log(dB)
    nll
end

"""GARCH(1,1) log-likelihood (negative, for minimization)."""
function _garch11_loglik(params::AbstractVector{T}, epsilon_sq::AbstractVector{T}) where {T<:AbstractFloat}
    omega, alpha, beta = _garch_unpack_shock(params)
    h = _garch11_filter(omega, alpha, beta, epsilon_sq)
    T_obs = length(epsilon_sq)
    log2π = log(T(2π))
    half = T(0.5)
    nll = zero(T)
    @inbounds for t in 1:T_obs
        nll += half * (log2π + log(h[t]) + epsilon_sq[t] / h[t])
    end
    nll
end

"""Estimate GARCH(1,1) parameters for a single series."""
function _estimate_garch11(epsilon_sq::Vector{T}) where {T<:AbstractFloat}
    α0, β0 = T(0.05), T(0.90)
    # Unconditional variance of zero-mean ε is E[ε²] = mean(ε²), not var(ε²)
    var_eps = max(mean(epsilon_sq), eps(T))
    params0 = _garch_pack_shock(var_eps * (one(T) - α0 - β0), α0, β0)

    obj = p -> begin
        ll = _garch11_loglik(p, epsilon_sq)
        ifelse(isfinite(ll), ll, T(1e20))
    end
    result = _minimize_unconstrained(obj, params0; method=:nelder_mead, iterations=150)

    omega, alpha, beta = _garch_unpack_shock(result.minimizer)
    h = _garch11_filter(omega, alpha, beta, epsilon_sq)
    (omega, alpha, beta, h)
end

# =============================================================================
# Public API: GARCH
# =============================================================================

"""
    identify_garch(model::VARModel; max_iter::Int=500, tol::T=T(1e-6)) -> GARCHSVARResult

Identify SVAR via GARCH-based heteroskedasticity (Normandin & Phaneuf 2004).

Iterative procedure:
1. Start with Cholesky `B₀`
2. Compute structural shocks ``\\varepsilon_t = B_0^{-1} u_t``
3. Fit GARCH(1,1) to each ``\\varepsilon_{j,t}``
4. Use conditional covariances to re-estimate `B₀`
5. Repeat until convergence

# Keyword Arguments
- `max_iter::Int=500`: maximum alternating GARCH/rotation iterations.
- `tol::T=T(1e-6)`: relative log-likelihood convergence tolerance.

# References
- Normandin, M., & Phaneuf, L. (2004). Monetary policy shocks: Testing identification conditions under time-varying conditional volatility. *Journal of Monetary Economics*, 51(6), 1217–1243.
"""
function identify_garch(model::VARModel{T}; max_iter::Int=500,
                         tol::T=T(1e-6)) where {T<:AbstractFloat}
    n = nvars(model)
    T_obs = size(model.U, 1)

    # Initialize with Cholesky: B₀ = L * Q(θ), start at Q = I (θ = 0)
    L = safe_cholesky(model.Sigma)
    L_mat = Matrix(L)
    n_angles = n * (n - 1) ÷ 2
    angles = zeros(T, n_angles)
    log_det_B0_inv = -sum(log(L_mat[i, i]) for i in 1:n)

    # Precompute whitened residuals: Z = U * L⁻ᵀ, so shocks = Z * Q
    L_inv_t = Matrix{T}(robust_inv(L_mat)')
    Z = model.U * L_inv_t

    garch_params = zeros(T, n, 3)
    cond_var = ones(T, T_obs, n)
    loglik_old = T(-Inf)
    converged = false
    iter = 0

    # Stage 1: brief alternating warm-start to locate basin before joint L-BFGS MLE
    ws_cap = max_iter == 1 ? 1 : min(max_iter, 3)
    for it in 1:ws_cap
        iter = it

        # Build B₀ from current Givens angles, compute structural shocks
        Q = n_angles == 0 ? Matrix{T}(I, n, n) : _givens_to_orthogonal(angles, n)
        shocks = Z * Q

        # Fit GARCH(1,1) to each structural shock series
        loglik = zero(T)
        for j in 1:n
            resid_sq = shocks[:, j] .^ 2
            omega, alpha, beta, h = _estimate_garch11(resid_sq)
            garch_params[j, :] = [omega, alpha, beta]
            cond_var[:, j] = h

            for t in 1:T_obs
                loglik -= T(0.5) * (log(T(2π)) + log(h[t]) + resid_sq[t] / h[t])
            end
        end
        loglik += T_obs * log_det_B0_inv

        # Check warm-start convergence
        if abs(loglik - loglik_old) < tol * abs(loglik_old + one(T))
            converged = true
            loglik_old = loglik
            break
        end
        loglik_old = loglik

        if max_iter > 1 && n_angles > 0
            obj = theta -> begin
                Q_t = _givens_to_orthogonal(theta, n)
                shocks_t = Z * Q_t
                val = zero(T)
                for t in 1:T_obs
                    for j in 1:n
                        val += shocks_t[t, j]^2 / cond_var[t, j]
                    end
                end
                val
            end
            result_opt = _minimize_unconstrained(obj, angles; method=:nelder_mead, iterations=200)
            angles = result_opt.minimizer
        end
    end

    # Stage 2: joint L-BFGS MLE directly over (θ, ω, α, β) so ∇ nll_joint = 0
    if max_iter > 1
        p_ws = Vector{T}(angles)
        for j in 1:n
            append!(p_ws, _garch_pack_shock(garch_params[j, 1], garch_params[j, 2],
                                             garch_params[j, 3]))
        end
        logdet_L = -log_det_B0_inv
        nll_joint_fn = p -> _garch_svar_nll_whitened(p, Z, logdet_L, n)
        best_p = copy(p_ws)
        best_nll = T(nll_joint_fn(best_p))
        rem_iters = max(max_iter - iter, 50)

        starts_j = Vector{T}[p_ws]
        if n_angles > 0 && norm(angles) > T(1e-3)
            p_zero = copy(p_ws)
            p_zero[1:n_angles] .= zero(T)
            push!(starts_j, p_zero)
        end

        joint_conv = false
        for p0 in starts_j
            res_j = try
                _minimize_unconstrained(nll_joint_fn, p0; method=:lbfgs, ad=:forward,
                                        iterations=rem_iters, g_tol=min(tol, T(1e-7)),
                                        f_reltol=T(1e-12), allow_f_increases=true)
            catch _err
                _is_optimizer_fallback_error(_err) || rethrow(_err)
                nothing
            end
            res_j === nothing && continue
            iter += res_j.iterations
            val = T(res_j.minimum)
            if isfinite(val) && val < best_nll
                best_nll = val
                best_p = Vector{T}(res_j.minimizer)
                joint_conv = res_j.converged
            elseif isfinite(val) && abs(val - best_nll) <= T(1e-8) && res_j.converged
                joint_conv = true
            end
        end
        angles = n_angles == 0 ? T[] : best_p[1:n_angles]
        converged = joint_conv || converged
        loglik_old = -best_nll
        for j in 1:n
            i0 = n_angles + (j - 1) * 3
            om, al, be = _garch_unpack_shock(view(best_p, (i0 + 1):(i0 + 3)))
            garch_params[j, 1] = om
            garch_params[j, 2] = al
            garch_params[j, 3] = be
        end
    end

    # Final B₀ and Q with sign normalization, synchronized shocks & cond_var
    Q = n_angles == 0 ? Matrix{T}(I, n, n) : _givens_to_orthogonal(angles, n)
    B0 = L_mat * Q
    for j in 1:n
        if B0[j, j] < 0
            B0[:, j] *= -one(T)
            Q[:, j] *= -one(T)
        end
    end
    B0_inv = robust_inv(B0)
    shocks = Matrix{T}((B0_inv * model.U')')
    for j in 1:n
        cond_var[:, j] = _garch11_filter(garch_params[j, 1], garch_params[j, 2],
                                         garch_params[j, 3], shocks[:, j] .^ 2)
    end
    loglik_final = T_obs * log_det_B0_inv
    @inbounds for j in 1:n, t in 1:T_obs
        loglik_final -= T(0.5) * (log(T(2π)) + log(cond_var[t, j]) + shocks[t, j]^2 / cond_var[t, j])
    end

    Qp = copy(Q)
    flip_last = n > 1 && det(Qp) < zero(T)
    flip_last && (Qp[:, n] .*= -one(T))
    angles_vcov = n <= 1 ? angles : _orthogonal_to_givens(Qp, n)
    p_garch = Vector{T}(angles_vcov)
    for j in 1:n
        append!(p_garch, _garch_pack_shock(garch_params[j, 1], garch_params[j, 2],
                                            garch_params[j, 3]))
    end
    n_2 = length(p_garch)
    n_L = n * (n + 1) ÷ 2
    se = fill(T(NaN), n, n)
    V = zeros(T, 0, 0)
    try
        p_L, Delta1 = _stage1_cholesky_influence(model.U, L_mat)
        x_joint = vcat(p_garch, p_L)
        logdet_L = -log_det_B0_inv
        nll_fixed = phi -> _garch_svar_nll_whitened(phi, Z, logdet_L, n; flip_last=flip_last)
        H_22 = _fd_hessian_from_grad(nll_fixed, p_garch)
        U_t = Matrix{T}(transpose(model.U))
        H_21 = _fd_cross_hessian_from_grad(pl -> begin
            Lp = _unpack_lower(pl, n)
            ld = sum(i -> log(max(abs(Lp[i, i]), T(1e-16))), 1:n)
            Zp = Matrix{T}(transpose(LowerTriangular(Lp) \ U_t))
            ForwardDiff.gradient(
                phi -> _garch_svar_nll_whitened(phi, Zp, ld, n; flip_last=flip_last),
                p_garch)
        end, p_L, n_2)
        G_t = Matrix{T}(ForwardDiff.jacobian(
            phi -> _garch_svar_obs_ll_vec_whitened(phi, Z, logdet_L, n; flip_last=flip_last),
            p_garch))
        V = _twostep_ml_joint_vcov(Delta1, G_t, H_22, H_21, :hessian)
        S_last = flip_last ? Diagonal(T[j < n ? one(T) : -one(T) for j in 1:n]) : I
        se, _ = _delta_B0_se(x_joint, V, x -> begin
            Lp = _unpack_lower(view(x, (n_2 + 1):(n_2 + n_L)), n)
            Qθ = n_angles == 0 ? Matrix{eltype(x)}(I, n, n) :
                 _givens_to_orthogonal(view(x, 1:n_angles), n) * S_last
            Lp * Qθ
        end, n)
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        se = fill(T(NaN), n, n)
        V = zeros(T, 0, 0)
    end

    GARCHSVARResult{T}(B0, Q, garch_params, cond_var, shocks, loglik_final, converged, iter,
                        se, V)
end

# =============================================================================
# Smooth Transition
# =============================================================================

"""Logistic transition: G(s) = 1 / (1 + exp(-γ(s - c)/σs)). Dual-friendly (no AbstractFloat bound)."""
_logistic_transition(s, gamma, c) = _logistic_transition(s, gamma, c, one(gamma))
function _logistic_transition(s, gamma, c, sigma_s)
    z = gamma * (s - c) / sigma_s
    one(z) / (one(z) + exp(-z))
end

"""Pack lower-triangular L as `[log diag(L); strictly-lower column-major]`."""
function _st_pack_L(L::AbstractMatrix{T}) where {T<:AbstractFloat}
    n = size(L, 1)
    v = Vector{T}(undef, n * (n + 1) ÷ 2)
    k = 1
    for i in 1:n
        v[k] = log(max(L[i, i], T(1e-12)))
        k += 1
    end
    for j in 1:(n - 1)
        for i in (j + 1):n
            v[k] = L[i, j]
            k += 1
        end
    end
    v
end

"""Unpack a free Cholesky factor. Dual-friendly."""
function _st_unpack_L(v, n::Int)
    Tθ = eltype(v)
    L = zeros(Tθ, n, n)
    k = 1
    for i in 1:n
        L[i, i] = exp(v[k])
        k += 1
    end
    for j in 1:(n - 1)
        for i in (j + 1):n
            L[i, j] = v[k]
            k += 1
        end
    end
    L
end

"""Forward substitution Lz = u for lower-triangular L. Dual-friendly."""
function _st_forward_sub(L, u)
    n = length(u)
    Tθ = promote_type(eltype(L), eltype(u))
    z = Vector{Tθ}(undef, n)
    @inbounds for i in 1:n
        acc = Tθ(u[i])
        for j in 1:(i - 1)
            acc -= L[i, j] * z[j]
        end
        z[i] = acc / L[i, i]
    end
    z
end

"""Negative Gaussian log-likelihood of the smooth-transition SVAR. Dual-friendly."""
function _smooth_transition_nll(params, U::AbstractMatrix, s::AbstractVector,
                                sigma_s, n::Int, logγ_lo, logγ_hi)
    n_L = n * (n + 1) ÷ 2
    n_angles = n * (n - 1) ÷ 2
    L = _st_unpack_L(view(params, 1:n_L), n)
    θ = view(params, (n_L + 1):(n_L + n_angles))
    logΛ = view(params, (n_L + n_angles + 1):(n_L + n_angles + n))
    xγ = params[n_L + n_angles + n + 1]
    cc = params[n_L + n_angles + n + 2]
    Q = _givens_to_orthogonal(θ, n)
    Tθ = eltype(params)
    half = Tθ(0.5)
    log2π = log(Tθ(2) * Tθ(π))
    floor_d = Tθ(1e-12)
    logdetL = zero(Tθ)
    for i in 1:n
        logdetL += log(L[i, i])
    end
    γ = _st_gamma_from_x(xγ, logγ_lo, logγ_hi)
    nll = zero(Tθ)
    T_obs = size(U, 1)
    for t in 1:T_obs
        G_t = _logistic_transition(s[t], γ, cc, sigma_s)
        z = _st_forward_sub(L, view(U, t, :))
        acc = zero(Tθ)
        for j in 1:n
            λj = exp(logΛ[j])
            d_j = max(one(Tθ) + G_t * (λj - one(Tθ)), floor_d)
            εj = zero(Tθ)
            for i in 1:n
                εj += Q[i, j] * z[i]
            end
            acc += log(d_j) + εj^2 / d_j
        end
        nll += half * (Tθ(n) * log2π + Tθ(2) * logdetL + acc)
    end
    nll
end

"""Map the unbounded γ-score to a bounded γ ∈ [γ_lo, γ_hi]."""
function _st_gamma_from_x(xγ, logγ_lo, logγ_hi)
    logγ = logγ_lo + (logγ_hi - logγ_lo) / (one(xγ) + exp(-xγ))
    exp(logγ)
end

function _st_x_from_gamma(γ, logγ_lo, logγ_hi)
    logγ = log(γ)
    p = (logγ - logγ_lo) / (logγ_hi - logγ_lo)
    p = clamp(p, oftype(p, 1e-8), oftype(p, 1 - 1e-8))
    log(p / (one(p) - p))
end

"""
    identify_smooth_transition(model::VARModel, transition_var::AbstractVector;
                               max_iter::Int=500, tol::T=T(1e-6)) -> SmoothTransitionSVARResult

Identify SVAR via smooth-transition heteroskedasticity (Lütkepohl & Netšunajev 2017).

Joint ML over `(θ_Givens, Λ, γ, c)` with
```math
\\Sigma_t = B_0 [I + G(s_t)(\\Lambda - I)] B_0', \\qquad B_0 = L Q(\\theta)
```
where ``G(s_t) = 1/(1 + \\exp(-\\gamma(s_t - c)/\\mathrm{std}(s)))``. `L` is
initialized from the median-split G=0 Cholesky and estimated jointly with
`(θ, Λ, γ, c)` so `B₀B₀'` is the G=0 pole, not the unconditional covariance.
`log γ` is bounded so `γ ∈ [10^{-3}, 20]/std(s)`.

# Arguments
- `model::VARModel`: estimated reduced-form VAR model.
- `transition_var::AbstractVector`: transition variable ``s_t`` (e.g., a lagged endogenous variable).

# Keyword Arguments
- `max_iter::Int=500`: maximum L-BFGS iterations for joint maximum likelihood.
- `tol::T=T(1e-6)`: gradient convergence tolerance.

# References
- Lütkepohl, H., & Netšunajev, A. (2017). Structural vector autoregressions with smooth transition in variances. *Journal of Economic Dynamics and Control*, 84, 43–57.
"""
function identify_smooth_transition(model::VARModel{T}, transition_var::AbstractVector;
                                     max_iter::Int=500,
                                     tol::T=T(1e-6)) where {T<:AbstractFloat}
    n = nvars(model)
    T_obs = size(model.U, 1)
    s = Vector{T}(_align_var_series(transition_var, model, "identify_smooth_transition: transition_var"))
    sigma_s = std(s)
    sigma_s > zero(T) || throw(ArgumentError(
        "transition variable has zero variance; cannot scale γ."))

    # Split kernel: starting point, not the estimator.
    gamma_init = one(T) / sigma_s
    c_init = median(s)
    G_vals = [_logistic_transition(s[t], gamma_init, c_init, sigma_s) for t in 1:T_obs]
    low_idx = findall(g -> g < T(0.5), G_vals)
    high_idx = findall(g -> g >= T(0.5), G_vals)
    if length(low_idx) < n + 1 || length(high_idx) < n + 1
        ord = sortperm(s)
        mid = max(n + 1, T_obs ÷ 2)
        low_idx = ord[1:min(mid, T_obs - 1)]
        high_idx = ord[(length(low_idx) + 1):T_obs]
    end
    U_low = @view model.U[low_idx, :]
    U_high = @view model.U[high_idx, :]
    Sigma1 = (transpose(U_low) * U_low) / T(length(low_idx))
    Sigma2 = (transpose(U_high) * U_high) / T(length(high_idx))
    Sigma1 = Matrix{T}(Symmetric(Sigma1 + eps(T) * I))
    Sigma2 = Matrix{T}(Symmetric(Sigma2 + eps(T) * I))

    B0_split, Q_split, Lambda_raw = _eigendecomposition_id(Sigma1, Sigma2)
    Lambda_init = max.(Lambda_raw, T(1e-8))

    # B₀ = L Q(θ). L starts at chol(Σ_{G=0}) from the split kernel and is
    # estimated jointly so the G=0 pole is not frozen at the split/unconditional Σ.
    L_init = Matrix{T}(safe_cholesky(Sigma1))
    Q_init = Q_split
    if det(Q_init) < 0
        Q_init = copy(Q_init)
        Q_init[:, n] .*= -one(T)
    end
    θ_init = _orthogonal_to_givens(Q_init, n)

    γ_lo = T(1e-3) / sigma_s
    γ_hi = T(20) / sigma_s
    logγ_lo = log(γ_lo)
    logγ_hi = log(γ_hi)
    xγ_init = _st_x_from_gamma(gamma_init, logγ_lo, logγ_hi)

    n_L = n * (n + 1) ÷ 2
    n_angles = n * (n - 1) ÷ 2
    params0 = vcat(_st_pack_L(L_init), θ_init, log.(Lambda_init), xγ_init, c_init)

    obj = p -> _smooth_transition_nll(p, model.U, s, sigma_s, n, logγ_lo, logγ_hi)
    result = _minimize_unconstrained(obj, params0; method=:lbfgs, ad=:forward,
                                     iterations=max_iter, g_tol=min(tol, T(1e-8)),
                                     f_reltol=T(1e-12), allow_f_increases=true)

    p_opt = result.minimizer
    L_mat = Matrix{T}(_st_unpack_L(view(p_opt, 1:n_L), n))
    θ_opt = p_opt[(n_L + 1):(n_L + n_angles)]
    Λ_opt = exp.(p_opt[(n_L + n_angles + 1):(n_L + n_angles + n)])
    gamma_opt = _st_gamma_from_x(p_opt[n_L + n_angles + n + 1], logγ_lo, logγ_hi)
    c_opt = p_opt[n_L + n_angles + n + 2]
    Q = _givens_to_orthogonal(θ_opt, n)
    B0 = L_mat * Q

    idx = sortperm(Λ_opt)
    Λ_opt = Λ_opt[idx]
    Q = Q[:, idx]
    B0 = B0[:, idx]
    for j in 1:n
        if B0[j, j] < 0
            B0[:, j] .*= -one(T)
            Q[:, j] .*= -one(T)
        end
    end

    Sigma_G0 = B0 * B0'
    Sigma_G1 = B0 * Diagonal(Λ_opt) * B0'
    G_final = [_logistic_transition(s[t], gamma_opt, c_opt, sigma_s) for t in 1:T_obs]
    loglik_final = -obj(p_opt)

    flip_last = n_angles > 0 && det(Q) < zero(T)
    Qp = copy(Q)
    flip_last && (Qp[:, n] .*= -one(T))
    θ_canon = n_angles == 0 ? T[] : _orthogonal_to_givens(Qp, n)
    p_canon = vcat(_st_pack_L(L_mat), θ_canon, log.(max.(Λ_opt, T(1e-12))),
                   p_opt[n_L + n_angles + n + 1], T(c_opt))
    S_last = flip_last ? Diagonal(T[j < n ? one(T) : -one(T) for j in 1:n]) : I
    se = fill(T(NaN), n, n)
    V = zeros(T, 0, 0)
    try
        V = _spd_inv(_fd_hessian_from_grad(obj, p_canon))
        B0_fn = p -> begin
            Lp = _st_unpack_L(view(p, 1:n_L), n)
            Qp_p = n_angles == 0 ? Matrix{eltype(p)}(I, n, n) :
                   _givens_to_orthogonal(p[(n_L + 1):(n_L + n_angles)], n) * S_last
            Lp * Qp_p
        end
        se, _ = _delta_B0_se(p_canon, V, B0_fn, n)
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        se = fill(T(NaN), n, n)
        V = zeros(T, 0, 0)
    end

    SmoothTransitionSVARResult{T}(B0, Q, [Matrix{T}(Sigma_G0), Matrix{T}(Sigma_G1)],
                                   [ones(T, n), Vector{T}(Λ_opt)],
                                   T(gamma_opt), T(c_opt), s, G_final, T(loglik_final),
                                   result.converged, result.iterations,
                                   se, V, Matrix{T}(model.U))
end

# =============================================================================
# Public API: External Volatility
# =============================================================================

"""
    identify_external_volatility(model::VARModel, regime_indicator::AbstractVector{Int};
                                 regimes::Int=2) -> ExternalVolatilitySVARResult

Identify SVAR via externally specified volatility regimes (Rigobon 2003;
Lanne–Lütkepohl–Maciejowska 2010).

Uses a known regime indicator (e.g., NBER recessions, financial crises) to split
the sample, then jointly estimates `B₀` and `Λ₂…K` from all `K` regime covariances.
A regime with fewer than `n + 1` observations throws `ArgumentError`.

# Arguments
- `model::VARModel`: estimated reduced-form VAR model.
- `regime_indicator::AbstractVector{Int}`: integer vector of regime labels (`1, 2, ..., K`).

# Keyword Arguments
- `regimes::Int=2`: number of distinct volatility regimes (`>= 2`).

# References
- Rigobon, R. (2003). Identification Through Heteroskedasticity. *Review of Economics and Statistics*, 85(4), 777–792.
- Lanne, M., Lütkepohl, H., & Maciejowska, K. (2010). Structural vector autoregressions with Markov switching. *Journal of Economic Dynamics and Control*, 34(2), 121–131.
"""
function identify_external_volatility(model::VARModel{T},
                                       regime_indicator::AbstractVector{Int};
                                       regimes::Int=2) where {T<:AbstractFloat}
    n = nvars(model)
    T_obs = size(model.U, 1)
    K = regimes

    K >= 2 || throw(ArgumentError("regimes must be ≥ 2, got $K"))
    reg_aligned = Vector{Int}(_align_var_series(
        regime_indicator, model, "identify_external_volatility: regime_indicator"))
    all(k -> 1 <= k <= K, reg_aligned) || throw(ArgumentError(
        "identify_external_volatility: regime labels must lie in 1:$K"))

    regime_indices = [findall(==(k), reg_aligned) for k in 1:K]

    Sigma_regimes = Vector{Matrix{T}}(undef, K)
    for k in 1:K
        idx = regime_indices[k]
        if length(idx) < n + 1
            throw(ArgumentError(
                "regime $k has $(length(idx)) observations; need at least $(n + 1)"))
        end
        Uk = @view model.U[idx, :]
        # Zero-mean MLE covariance consistent with _k_regime_full_nll
        Sigma_regimes[k] = Matrix{T}(Symmetric((transpose(Uk) * Uk) / T(length(idx)))) + eps(T) * I
    end

    Tks = T[T(length(idx)) for idx in regime_indices]
    B0, _, Lambda_vecs, p, _, _, _, _ = _k_regime_ml(Sigma_regimes, Tks)

    w_bar = Tks ./ sum(Tks)
    lambda_bar = zeros(T, n)
    for k in 1:K
        lambda_bar .+= w_bar[k] .* Lambda_vecs[k]
    end
    Q = _heteroskedastic_uncond_Q(B0, lambda_bar)

    loglik = -T(_k_regime_full_nll(p, model.U, reg_aligned, n, K))

    se = fill(T(NaN), n, n)
    V = zeros(T, 0, 0)
    try
        V = _external_vcov(p, model.U, reg_aligned, n, K)
        se, _ = _delta_B0_se(p, V, θ -> _k_regime_B0(θ, n), n)
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        se = fill(T(NaN), n, n)
        V = zeros(T, 0, 0)
    end

    shocks = Matrix{T}((robust_inv(B0) * model.U')')
    ExternalVolatilitySVARResult{T}(B0, Q, Sigma_regimes, Lambda_vecs, regime_indices,
                                     loglik, se, V, shocks)
end
