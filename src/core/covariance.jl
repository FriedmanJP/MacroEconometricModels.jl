# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Robust Covariance Estimators for Time Series Regression.

This module provides heteroscedasticity and autocorrelation consistent (HAC) covariance
estimators commonly used in time series econometrics:

- Newey-West HAC estimator (Newey & West, 1987)
- White heteroscedasticity-robust estimator (HC0-HC3)
- Driscoll-Kraay estimator for panel data (Driscoll & Kraay, 1998)
- Long-run variance/covariance estimation

References:
- Newey, W. K., & West, K. D. (1987). A Simple, Positive Semi-definite, Heteroskedasticity
  and Autocorrelation Consistent Covariance Matrix.
- Newey, W. K., & West, K. D. (1994). Automatic Lag Selection in Covariance Matrix Estimation.
- Andrews, D. W. K., & Monahan, J. C. (1992). An Improved Heteroskedasticity and
  Autocorrelation Consistent Covariance Matrix Estimator. Econometrica 60(4):953-966.
- Driscoll, J. C., & Kraay, A. C. (1998). Consistent Covariance Matrix Estimation with
  Spatially Dependent Panel Data.
"""


# =============================================================================
# Abstract Types
# =============================================================================

"""
    AbstractCovarianceEstimator

Abstract supertype for robust regression covariance matrix estimators.

Concrete subtypes configure heteroskedasticity-consistent, autocorrelation-robust (HAC),
and spatial-panel covariance computations dispatched through [`robust_vcov`](@ref).

# See Also
[`NeweyWestEstimator`](@ref), [`WhiteEstimator`](@ref), [`DriscollKraayEstimator`](@ref), [`robust_vcov`](@ref)
"""
abstract type AbstractCovarianceEstimator end

# =============================================================================
# Covariance Estimator Types
# =============================================================================

"""
    NeweyWestEstimator <: AbstractCovarianceEstimator

Newey–West HAC covariance estimator configuration.

# Fields
- `bandwidth::Int`: truncation lag (`0` selects the automatic Andrews 1991 plug-in bandwidth).
- `kernel::Symbol`: kernel function (`:bartlett`, `:parzen`, `:quadratic_spectral`, or `:tukey_hanning`).
- `prewhiten::Bool`: whether to apply Andrews–Monahan (1992) AR(1)/VAR(1) prewhitening.

# Constructors
- `NeweyWestEstimator(; bandwidth::Int=0, kernel::Symbol=:bartlett, prewhiten::Bool=false)`

# See Also
[`newey_west`](@ref), [`robust_vcov`](@ref), [`AbstractCovarianceEstimator`](@ref)
"""
struct NeweyWestEstimator <: AbstractCovarianceEstimator
    bandwidth::Int
    kernel::Symbol
    prewhiten::Bool

    function NeweyWestEstimator(bandwidth::Int, kernel::Symbol, prewhiten::Bool)
        bandwidth < 0 && throw(ArgumentError("bandwidth must be non-negative"))
        # Normalize the :qs short alias shared with cointreg (#535). Deliberately
        # NOT aliased: :newey_west / :nw are covariance-TYPE symbols (and :nw94 a
        # bandwidth rule), not kernels — silently mapping them to :bartlett would
        # trade an informative error for a guess.
        k = kernel === :qs ? :quadratic_spectral : kernel
        k ∉ (:bartlett, :parzen, :quadratic_spectral, :tukey_hanning) &&
            throw(ArgumentError(
                "kernel must be :bartlett, :parzen, :qs/:quadratic_spectral, " *
                "or :tukey_hanning; got :$kernel"))
        new(bandwidth, k, prewhiten)
    end
end

NeweyWestEstimator(; bandwidth::Int=0, kernel::Symbol=:bartlett, prewhiten::Bool=false) =
    NeweyWestEstimator(bandwidth, kernel, prewhiten)
NeweyWestEstimator(bandwidth::Int; kernel::Symbol=:bartlett, prewhiten::Bool=false) =
    NeweyWestEstimator(bandwidth, kernel, prewhiten)
NeweyWestEstimator(bandwidth::Int, kernel::Symbol; prewhiten::Bool=false) =
    NeweyWestEstimator(bandwidth, kernel, prewhiten)

"""
    WhiteEstimator <: AbstractCovarianceEstimator

White heteroskedasticity-consistent covariance estimator configuration (`:hc0`, `:hc1`,
`:hc2`, or `:hc3`). Does not adjust for serial correlation.

# Fields
- `variant::Symbol`: heteroskedasticity-consistent weighting variant (`:hc0`, `:hc1`, `:hc2`, or `:hc3`; default `:hc0`).

# Constructors
- `WhiteEstimator(; variant::Symbol=:hc0)`

# See Also
[`white_vcov`](@ref), [`robust_vcov`](@ref), [`AbstractCovarianceEstimator`](@ref)
"""
struct WhiteEstimator <: AbstractCovarianceEstimator
    variant::Symbol

    function WhiteEstimator(variant::Symbol)
        variant ∉ (:hc0, :hc1, :hc2, :hc3) &&
            throw(ArgumentError("variant must be :hc0, :hc1, :hc2, or :hc3; got :$variant"))
        new(variant)
    end
end

WhiteEstimator(; variant::Symbol=:hc0) = WhiteEstimator(variant)

"""
    DriscollKraayEstimator <: AbstractCovarianceEstimator

Driscoll–Kraay covariance estimator configuration for panel data with cross-sectional and
temporal dependence.

# Fields
- `bandwidth::Int`: truncation lag (`0` selects the automatic Andrews 1991 plug-in bandwidth).
- `kernel::Symbol`: kernel function (`:bartlett`, `:parzen`, `:quadratic_spectral`, or `:tukey_hanning`).

# Constructors
- `DriscollKraayEstimator(; bandwidth::Int=0, kernel::Symbol=:bartlett)`

# See Also
[`driscoll_kraay`](@ref), [`robust_vcov`](@ref), [`AbstractCovarianceEstimator`](@ref)
"""
struct DriscollKraayEstimator <: AbstractCovarianceEstimator
    bandwidth::Int
    kernel::Symbol

    function DriscollKraayEstimator(bandwidth::Int, kernel::Symbol)
        bandwidth < 0 && throw(ArgumentError("bandwidth must be non-negative"))
        k = kernel === :qs ? :quadratic_spectral : kernel
        k ∉ (:bartlett, :parzen, :quadratic_spectral, :tukey_hanning) &&
            throw(ArgumentError(
                "kernel must be :bartlett, :parzen, :qs/:quadratic_spectral, " *
                "or :tukey_hanning; got :$kernel"))
        new(bandwidth, k)
    end
end

DriscollKraayEstimator(; bandwidth::Int=0, kernel::Symbol=:bartlett) =
    DriscollKraayEstimator(bandwidth, kernel)
DriscollKraayEstimator(bandwidth::Int; kernel::Symbol=:bartlett) =
    DriscollKraayEstimator(bandwidth, kernel)

# =============================================================================
# Kernel Functions
# =============================================================================

"""
    kernel_weight(j::Int, bandwidth::Real, kernel::Symbol, ::Type{T}=Float64) -> T

Compute kernel weight for lag `j` given real non-negative `bandwidth` and kernel type.

Kernels:
- `:bartlett` (Newey-West): `w(x) = 1 - |x|` for `x = j / (bandwidth + 1)`, `|x| ≤ 1`
- `:parzen`: quartic spline kernel with `x = j / bandwidth`
- `:quadratic_spectral` (Andrews): optimal for Gaussian data with `x = j / bandwidth`
- `:tukey_hanning`: cosine kernel with `x = j / bandwidth`
"""
function kernel_weight(j::Int, bandwidth::Real, kernel::Symbol, ::Type{T}=Float64) where {T<:AbstractFloat}
    # Normalize the :qs short alias shared with cointreg (#535)
    kernel = kernel === :qs ? :quadratic_spectral : kernel
    kernel ∈ (:bartlett, :parzen, :quadratic_spectral, :tukey_hanning) ||
        throw(ArgumentError("Unknown kernel: $kernel"))
    bandwidth < 0 && throw(ArgumentError("bandwidth must be non-negative; got $bandwidth"))
    j == 0 && return one(T)
    bw = T(bandwidth)
    bw == zero(T) && return zero(T)
    # Newey-West (1987) Bartlett truncates at bandwidth + 1; Andrews (1991)
    # Parzen, quadratic-spectral, and Tukey-Hanning scale lag j directly by bandwidth.
    x = kernel === :bartlett ? T(j) / (bw + one(T)) : T(j) / bw
    # Only compact-support kernels truncate at |x|>1. The quadratic-spectral kernel
    # has infinite support and is nonzero for all x, so it must NOT short-circuit here.
    kernel !== :quadratic_spectral && abs(x) > one(T) && return zero(T)

    if kernel === :bartlett
        one(T) - abs(x)
    elseif kernel === :parzen
        ax = abs(x)
        ax <= T(0.5) ? one(T) - T(6) * ax^2 + T(6) * ax^3 : T(2) * (one(T) - ax)^3
    elseif kernel === :quadratic_spectral
        pi_T = T(pi)
        z = T(6) * pi_T * x / T(5)
        T(25) / (T(12) * pi_T^2 * x^2) * (sin(z) / z - cos(z))
    else # :tukey_hanning
        (one(T) + cos(T(pi) * x)) / T(2)
    end
end

# =============================================================================
# Automatic Bandwidth Selection
# =============================================================================

"""
    optimal_bandwidth_andrews(residuals::AbstractVector{T}; kernel::Symbol=:bartlett) -> Int

Automatic HAC truncation-lag selection via the Andrews (1991) parametric AR(1)
plug-in:

    m = ĉ_kernel · (α̂(q) · n)^{1/(2q+1)}

where `q` is the kernel's characteristic (Parzen) exponent — `q=1` for Bartlett,
`q=2` for Parzen / quadratic-spectral / Tukey–Hanning — `ĉ_kernel` is the Andrews
(1991, Table I) kernel constant, and `α̂(q)` is the AR(1) plug-in

    α̂(1) = 4ρ̂² / (1−ρ̂²)²     (Bartlett)
    α̂(2) = 4ρ̂² / (1−ρ̂)⁴      (Parzen / QS / Tukey–Hanning)

`kernel` MUST match the kernel used to weight the sample autocovariances, so the
selected bandwidth is kernel-consistent (earlier versions always used the
Bartlett constant with the `q=2` plug-in regardless of kernel — a mislabel).

A loose Schwert (1989) ceiling `⌊12·(n/100)^{1/4}⌋` guards against runaway
bandwidths on near-integrated series; this replaces the earlier degenerate
`⌊n^{1/3}⌋` clamp, which bound almost always and threw away the plug-in.

Reference: Andrews, D.W.K. (1991), *Econometrica* 59(3):817–858, Table I.
"""
function optimal_bandwidth_andrews(residuals::AbstractVector{T};
                                   kernel::Symbol=:bartlett) where {T<:AbstractFloat}
    k_norm = kernel === :qs ? :quadratic_spectral : kernel
    k_norm in (:bartlett, :parzen, :quadratic_spectral, :tukey_hanning) ||
        throw(ArgumentError("Unknown kernel: $kernel"))
    n = length(residuals)
    n < 4 && return 0

    # AR(1) coefficient (same estimator the prewhitening path uses)
    r_lag = @view residuals[1:end-1]
    r_lead = @view residuals[2:end]
    denom = dot(r_lag, r_lag)
    (denom == zero(T) || !isfinite(denom)) && return 0
    rho = dot(r_lag, r_lead) / denom
    isfinite(rho) || return 0
    # Signed clamp: α(1) is even in ρ, but α(2) = 4ρ²/(1−ρ)⁴ depends on the sign of ρ
    # (Andrews 1991, Eq. 6.4); using abs(ρ) blows up bandwidth on negative AR(1).
    rho_clamped = clamp(rho, T(-0.99), T(0.99))

    # Andrews (1991) plug-in: kernel-specific constant + characteristic exponent q
    m = if k_norm == :bartlett
        alpha = 4 * rho_clamped^2 / (1 - rho_clamped^2)^2     # α(1), q=1
        ceil(Int, T(1.1447) * (alpha * n)^(one(T) / 3))
    elseif k_norm == :parzen
        alpha = 4 * rho_clamped^2 / (1 - rho_clamped)^4       # α(2), q=2 (signed ρ)
        ceil(Int, T(2.6614) * (alpha * n)^(one(T) / 5))
    elseif k_norm == :quadratic_spectral
        alpha = 4 * rho_clamped^2 / (1 - rho_clamped)^4
        ceil(Int, T(1.3221) * (alpha * n)^(one(T) / 5))
    else # :tukey_hanning
        alpha = 4 * rho_clamped^2 / (1 - rho_clamped)^4
        ceil(Int, T(1.7462) * (alpha * n)^(one(T) / 5))
    end

    m = max(m, 0)
    # Loose Schwert (1989) safety ceiling (not the degenerate n^(1/3) clamp)
    schwert = floor(Int, 12 * (T(n) / 100)^(one(T) / 4))
    min(m, schwert)
end

"""
    optimal_bandwidth_andrews(residuals::AbstractMatrix{T}; kernel::Symbol=:bartlett) -> Int

Multivariate version: average the kernel-consistent optimal bandwidth across columns.
"""
function optimal_bandwidth_andrews(residuals::AbstractMatrix{T};
                                   kernel::Symbol=:bartlett) where {T<:AbstractFloat}
    k_norm = kernel === :qs ? :quadratic_spectral : kernel
    k_norm in (:bartlett, :parzen, :quadratic_spectral, :tukey_hanning) ||
        throw(ArgumentError("Unknown kernel: $kernel"))
    n_vars = size(residuals, 2)
    n_vars == 0 && return 0
    round(Int, mean(optimal_bandwidth_andrews(@view residuals[:, j]; kernel=k_norm) for j in 1:n_vars))
end

# =============================================================================
# Newey-West HAC Estimator
# =============================================================================

"""
    _prewhiten_moments(G::AbstractMatrix{T}; radius_cap=0.97) -> (Ghat, A)

Andrews–Monahan (1992) VAR(1) prewhitening of the moment matrix `G` (rows `g_t`,
`n × k`). Fits `g_t = A g_{t-1} + ε_t` by multivariate least squares and returns
the `(n-1) × k` whitened residuals `Ĝ = Glead − Glag·B` together with the VAR(1)
matrix `A = B'` (where `B = (Glag'Glag)^{-1} Glag'Glead`). The whitened series is
NOT spliced with a first observation — it has exactly `n-1` rows.

Returns `(nothing, nothing)` when the fitted VAR(1) is not stable (spectral radius
`≥ radius_cap`), so the caller can fall back to no prewhitening rather than
recolor through a near-singular `(I − A)^{-1}`.
"""
function _prewhiten_moments(G::AbstractMatrix{T}; radius_cap::T=T(0.97)) where {T<:AbstractFloat}
    n = size(G, 1)
    n ≤ 2 && return (nothing, nothing)
    Glag  = @view G[1:n-1, :]
    Glead = @view G[2:n, :]
    # Multiple-response LS: g_t' ≈ g_{t-1}' B ⇒ B = (Glag'Glag)^{-1}(Glag'Glead) (k×k),
    # so the VAR(1) matrix in g_t = A g_{t-1} + ε_t is A = B'.
    B = robust_inv(Glag' * Glag) * (Glag' * Glead)
    A = Matrix{T}(B')
    ev = maximum(abs, eigvals(A))
    (isfinite(ev) && ev < radius_cap) || return (nothing, nothing)
    Ghat = Glead .- Glag * B                 # (n-1)×k whitened residuals (no spliced row)
    return (Ghat, A)
end

"""
    _hac_meat(M::AbstractMatrix{T}, bw::Int, kernel::Symbol) -> Matrix{T}

Shared HAC "meat" kernel: the UN-normalized weighted sum of sample autocovariances

    S = Γ₀ + Σ_{j=1}^{jmax} w(j) (Γⱼ + Γⱼ'),   Γⱼ = M[(j+1):m, :]' M[1:(m-j), :]

for a moment matrix `M` (rows `m`, columns `k`), kernel weights `w(j) = kernel_weight(j, bw, kernel)`.
Compact kernels truncate at `j = bw`; the quadratic-spectral kernel has infinite support and
sums to `m-1`. No division by `m` (the sandwich meat convention used by `newey_west`).

This is the single autocovariance-accumulation code path shared by `newey_west` and the
long-run-variance API (`lrcov`/`lrvar` divide the same accumulator by `T`). Kept byte-identical
to the historical inline loop so rerouting `newey_west` through it is numerically exact.
"""
function _hac_meat(M::AbstractMatrix{T}, bw::Real, kernel::Symbol) where {T<:AbstractFloat}
    k_norm = kernel === :qs ? :quadratic_spectral : kernel
    m = size(M, 1)
    S = M' * M
    bw_T = T(bw)
    jmax = if bw_T <= zero(T)
        0
    elseif k_norm === :quadratic_spectral
        m - 1
    elseif k_norm === :bartlett
        min(floor(Int, bw_T + one(T)), m - 1)
    else
        min(floor(Int, bw_T), m - 1)
    end
    @inbounds for j in 1:jmax
        w = kernel_weight(j, bw_T, k_norm, T)
        w == zero(T) && continue
        Mt  = @view M[(j+1):m, :]
        Mtj = @view M[1:(m-j), :]
        Gamma_j = Mt' * Mtj  # k × k
        S .+= w * (Gamma_j + Gamma_j')
    end
    return S
end

function _nw94_kernel_params(kernel::Symbol, ::Type{T}) where {T<:AbstractFloat}
    k_norm = kernel === :qs ? :quadratic_spectral : kernel
    if k_norm === :bartlett
        return (T(2) / 9, 1, T(1.1447))
    elseif k_norm === :parzen
        return (T(4) / 25, 2, T(2.6614))
    elseif k_norm === :quadratic_spectral
        return (T(2) / 25, 2, T(1.3221))
    elseif k_norm === :tukey_hanning
        return (T(1) / 5, 2, T(1.7462))
    else
        throw(ArgumentError("Unknown kernel: $kernel"))
    end
end

"""
    optimal_bandwidth_nw94(U::AbstractVecOrMat{T}; kernel::Symbol=:bartlett,
                           prewhiten::Bool=false) -> Int

Compute the Newey & West (1994) data-dependent nonparametric plug-in bandwidth for HAC
estimation (distinct from the parametric AR(1) plug-in in [`optimal_bandwidth_andrews`](@ref)).

Multivariate inputs are aggregated to a scalar series by equal weights
``h_t = \\sum_i U_{ti}``. Uses a pilot lag ``n = \\lfloor c (T/100)^{m} \\rfloor``
(``c = 4``, or ``3`` when `prewhiten=true`), weighted autocovariance sums
``s^{(0)} = \\gamma_0 + 2 \\sum_j \\sigma_j`` and
``s^{(q)} = 2 \\sum_j j^q \\sigma_j``, and kernel-specific constants
``b = \\gamma ((s^{(q)} / s^{(0)})^2 T)^{1/(2q+1)}`` rounded to an integer truncation lag.

# Arguments
- `U::AbstractVecOrMat{T}`: vector or `T × k` matrix of score or residual series.

# Keyword Arguments
- `kernel::Symbol=:bartlett`: kernel weighting scheme (`:bartlett`, `:parzen`, `:quadratic_spectral`/`:qs`, or `:tukey_hanning`).
- `prewhiten::Bool=false`: whether `U` has been VAR(1)-prewhitened (adjusts the pilot lag constant from `4` to `3`).

# Returns
- `Int`: non-negative integer truncation lag for use with [`lrvar`](@ref).

# References
- Newey, W. K., & West, K. D. (1994). Automatic Lag Selection in Covariance Matrix Estimation. *Review of Economic Studies*, 61(4), 631–653.
"""
function optimal_bandwidth_nw94(U::AbstractMatrix{T}; kernel::Symbol=:bartlett,
                                prewhiten::Bool=false) where {T<:AbstractFloat}
    _nw94_kernel_params(kernel, T)
    n, k = size(U)
    k == 0 && return 0
    k == 1 && return _nw94_bandwidth(vec(U), kernel, prewhiten)
    n < 4 && return 0
    h = vec(sum(U, dims=2))
    sig_h = dot(h, h) / T(n)
    sig_tot = sum(abs2, U) / T(n)
    sig_tot <= floatmin(T) && return 0
    # When equal-weight column sums cancel near zero (e.g. [u, -u]), fall back
    # to the mean of per-column NW94 bandwidths across active columns.
    if sig_h <= T(100) * eps(T) * sig_tot
        bw_cols = Int[]
        for j in 1:k
            col = @view U[:, j]
            if (dot(col, col) / T(n)) > floatmin(T)
                push!(bw_cols, _nw94_bandwidth(col, kernel, prewhiten))
            end
        end
        return isempty(bw_cols) ? 0 : round(Int, mean(bw_cols))
    end
    return _nw94_bandwidth(h, kernel, prewhiten)
end
function optimal_bandwidth_nw94(u::AbstractVector{T}; kernel::Symbol=:bartlett,
                                prewhiten::Bool=false) where {T<:AbstractFloat}
    _nw94_bandwidth(collect(u), kernel, prewhiten)
end

function _nw94_bandwidth(h::AbstractVector{T}, kernel::Symbol, prewhiten::Bool) where {T<:AbstractFloat}
    mrate, q, gamma = _nw94_kernel_params(kernel, T)
    n = length(h)
    n < 4 && return 0
    cconst = prewhiten ? T(3) : T(4)
    m = floor(Int, cconst * (T(n) / 100)^mrate)
    m = clamp(m, 1, n - 1)

    sig0 = dot(h, h) / n
    sig0 ≤ floatmin(T) && return 0
    s0 = sig0
    sq = zero(T)
    @inbounds for j in 1:m
        sj = dot(@view(h[(j+1):n]), @view(h[1:(n-j)])) / n
        s0 += 2sj
        sq += 2 * T(j)^q * sj
    end
    (s0 ≤ zero(T) || !isfinite(sq)) && return m
    b = gamma * ((sq / s0)^2 * n)^(one(T) / (2q + 1))
    isfinite(b) || return m
    clamp(round(Int, b), 0, n - 1)
end

"""
    newey_west(X::AbstractMatrix{T}, residuals::AbstractVector{T};
               bandwidth::Int=0, kernel::Symbol=:bartlett, prewhiten::Bool=false,
               XtX_inv::Union{Nothing,AbstractMatrix{T}}=nothing) -> Matrix{T}

Compute Newey-West HAC covariance matrix.

V_NW = (X'X)^{-1} S (X'X)^{-1}
where S = Γ₀ + Σⱼ₌₁ᵐ w(j) (Γⱼ + Γⱼ')

# Arguments
- `X`: Design matrix (n × k)
- `residuals`: Residuals vector (n × 1)
- `bandwidth`: Truncation lag (0 = automatic selection)
- `kernel`: Kernel function
- `prewhiten`: Andrews–Monahan (1992) VAR(1) prewhitening of the moment vector
  `x_t·u_t` with matrix recoloring `S = D S* D'`, `D = (I − Â)^{-1}`; skipped with
  a warning when the fitted moment VAR(1) is near-unit-root (non-stable)
- `XtX_inv`: Pre-computed (X'X)^{-1} for performance (optional)

# Returns
Robust covariance matrix (k × k)

# Performance
Pass `XtX_inv` when calling multiple times with the same X to avoid recomputation.
"""
function newey_west(X::AbstractMatrix{T}, residuals::AbstractVector{T};
                    bandwidth::Int=0, kernel::Symbol=:bartlett,
                    prewhiten::Bool=false,
                    XtX_inv::Union{Nothing,AbstractMatrix{T}}=nothing) where {T<:AbstractFloat}
    n, k = size(X)
    length(residuals) == n || throw(DimensionMismatch(
        "newey_west: X row count ($n) must match residuals length ($(length(residuals)))."))
    bandwidth < 0 && throw(ArgumentError("bandwidth must be non-negative; got $bandwidth"))
    k_norm = kernel === :qs ? :quadratic_spectral : kernel
    k_norm ∈ (:bartlett, :parzen, :quadratic_spectral, :tukey_hanning) ||
        throw(ArgumentError("Unknown kernel: $kernel"))

    # Bread uses the ORIGINAL design matrix — moment prewhitening does not change X'X.
    XtX_inv_use = isnothing(XtX_inv) ? robust_inv(X' * X) : XtX_inv

    # Moment (score) matrix g_t = x_t·u_t (rows), n × k.
    G = X .* residuals

    # Andrews–Monahan (1992) VAR(1) prewhitening of the moment vector. Fall back to the
    # raw moments (with a warning) if the fitted VAR(1) is near a unit root.
    M = G
    recolor_A = nothing
    if prewhiten
        Ghat, A = _prewhiten_moments(G)
        if Ghat === nothing
            @warn "Andrews–Monahan prewhitening skipped: moment VAR(1) is non-stable (near unit root); falling back to no prewhitening."
        else
            M = Ghat
            recolor_A = A
        end
    end

    # Automatic bandwidth selection runs on the (post-prewhitened) moment matrix M
    # per Andrews (1991, Eq. 6.2) and Andrews & Monahan (1992, §2, Step 2).
    bw = bandwidth == 0 ? optimal_bandwidth_andrews(M; kernel=k_norm) : bandwidth

    # Long-run variance S* of the (possibly whitened) moments — the shared HAC-meat kernel
    # (`_hac_meat`) that `lrcov`/`lrvar` also route through (they divide it by T).
    S = _hac_meat(M, bw, k_norm)

    # Recolor: S = D S* D', D = (I − Â)^{-1}.
    if recolor_A !== nothing
        D = robust_inv(Matrix{T}(I, k, k) - recolor_A)
        S = D * S * D'
        S = (S + S') / 2
    end

    # Guard non-PSD kernels (e.g. Tukey–Hanning) while leaving already-PSD meats bit-exact.
    if size(S, 1) > 0 && minimum(eigvals(Hermitian((S + S') / 2))) < zero(T)
        S = _psd_project(S)
    end

    V = XtX_inv_use * S * XtX_inv_use
    # Ensure symmetry (may have tiny floating-point differences from BLAS)
    (V + V') / 2
end

"""
    _psd_project(S) -> Matrix

Symmetrize and project a HAC meat matrix onto the PSD cone (zero out negative
eigenvalues). Bartlett is PSD by construction; Parzen/QS/Tukey–Hanning may not be.
Mirrors the projection used in `lrcov`.
"""
function _psd_project(S::AbstractMatrix{T}) where {T<:AbstractFloat}
    S_sym = Hermitian((S + S') / 2)
    F = eigen(S_sym)
    minimum(F.values) < 0 ?
        Matrix{T}(F.vectors * Diagonal(max.(F.values, zero(T))) * F.vectors') :
        Matrix{T}(S_sym)
end

"""
    newey_west(X::AbstractMatrix{T}, residuals::AbstractMatrix{T};
               bandwidth::Int=0, kernel::Symbol=:bartlett, prewhiten::Bool=false,
               XtX_inv::Union{Nothing,AbstractMatrix{T}}=nothing) -> Matrix{T}

Multivariate ("system") Newey-West for a set of equations that share the design `X`.
Cross-equation (off-diagonal) blocks are populated via the stacked moment vector
`g_t = [x_t·u_{1,t}; …; x_t·u_{n_eq,t}]`, so the returned `(k·n_eq)×(k·n_eq)` matrix
supports cross-equation Wald tests. Under automatic bandwidth (`bandwidth=0`) a single
system bandwidth is used, so a diagonal block may differ slightly from the corresponding
single-equation call that selects its own bandwidth. The bread is `I(n_eq) ⊗ (X'X)^{-1}`.
"""
function newey_west(X::AbstractMatrix{T}, residuals::AbstractMatrix{T};
                    bandwidth::Int=0, kernel::Symbol=:bartlett,
                    prewhiten::Bool=false,
                    XtX_inv::Union{Nothing,AbstractMatrix{T}}=nothing) where {T<:AbstractFloat}
    n, n_eq = size(residuals)
    size(X, 1) == n || throw(DimensionMismatch(
        "newey_west: X row count ($(size(X, 1))) must match residuals row count ($n)."))
    bandwidth < 0 && throw(ArgumentError("bandwidth must be non-negative; got $bandwidth"))
    k_norm = kernel === :qs ? :quadratic_spectral : kernel
    k_norm ∈ (:bartlett, :parzen, :quadratic_spectral, :tukey_hanning) ||
        throw(ArgumentError("Unknown kernel: $kernel"))
    n_eq == 1 && return newey_west(X, vec(residuals); bandwidth, kernel=k_norm, prewhiten, XtX_inv)

    k = size(X, 2)

    # Stacked moment matrix: column block eq holds x_t·u_{eq,t}.
    Xu = zeros(T, n, k * n_eq)
    for eq in 1:n_eq
        idx = ((eq-1)*k + 1):(eq*k)
        @views Xu[:, idx] .= X .* residuals[:, eq]
    end

    M = Xu
    recolor_A = nothing
    if prewhiten
        Ghat, A = _prewhiten_moments(Xu)
        if Ghat === nothing
            @warn "Andrews–Monahan prewhitening skipped: moment VAR(1) is non-stable (near unit root); falling back to no prewhitening."
        else
            M = Ghat
            recolor_A = A
        end
    end

    # Automatic bandwidth selection runs on the (post-prewhitened) stacked moment matrix M.
    bw = bandwidth == 0 ? optimal_bandwidth_andrews(M; kernel=k_norm) : bandwidth

    S = _hac_meat(M, bw, k_norm)
    if recolor_A !== nothing
        D = robust_inv(Matrix{T}(I, k * n_eq, k * n_eq) - recolor_A)
        S = D * S * D'
        S = (S + S') / 2
    end
    S = _psd_project(S)

    XtX_inv_use = isnothing(XtX_inv) ? robust_inv(X' * X) : XtX_inv
    Bread = kron(Matrix{T}(I, n_eq, n_eq), XtX_inv_use)
    V = Bread * S * Bread
    (V + V') / 2
end

# =============================================================================
# White Heteroscedasticity-Robust Estimator
# =============================================================================

"""
    white_vcov(X::AbstractMatrix{T}, residuals::AbstractVector{T}; variant::Symbol=:hc0,
               XtX_inv::Union{Nothing,AbstractMatrix{T}}=nothing) -> Matrix{T}

White heteroscedasticity-robust covariance estimator.

Variants: :hc0, :hc1, :hc2, :hc3

# Arguments
- `X`: Design matrix (n × k)
- `residuals`: Residuals vector (n × 1)
- `variant`: HC variant (:hc0 = standard, :hc1 = small sample, :hc2/:hc3 = leverage-adjusted)
- `XtX_inv`: Pre-computed (X'X)^{-1} for performance (optional)

# Returns
Robust covariance matrix (k × k)

# Performance
Pass `XtX_inv` when calling multiple times with the same X to avoid recomputation.
"""
function white_vcov(X::AbstractMatrix{T}, residuals::AbstractVector{T};
                    variant::Symbol=:hc0,
                    XtX_inv::Union{Nothing,AbstractMatrix{T}}=nothing) where {T<:AbstractFloat}
    n, k = size(X)
    length(residuals) == n || throw(DimensionMismatch(
        "white_vcov: X row count ($n) must match residuals length ($(length(residuals)))."))
    variant in (:hc0, :hc1, :hc2, :hc3) || throw(ArgumentError("Unknown HC variant: $variant"))
    if variant === :hc1 && n <= k
        throw(ArgumentError("white_vcov(:hc1) requires n > k (got n=$n, k=$k)"))
    end

    # Use cached XtX_inv if provided, otherwise compute
    XtX_inv_use = isnothing(XtX_inv) ? robust_inv(X' * X) : XtX_inv

    # Vectorized computation for HC0 and HC1 (most common cases)
    if variant === :hc0
        # Omega = X' * Diagonal(u²) * X = (X .* u)' * (X .* u)
        Xu = X .* residuals
        Omega = Xu' * Xu
    elseif variant === :hc1
        Xu = X .* residuals
        Omega = Xu' * Xu * T(n) / T(n - k)
    else
        # HC2 and HC3 require per-observation leverage adjustment without allocating n×n H.
        # At leverage-1 observations (e.g. singleton dummies), 1 - h_t <= 100*eps(T) and any
        # nonzero residual is floating-point roundoff: zero out its contribution to avoid
        # 0/0 = NaN, negative sqrt, or 1/eps^2 amplification.
        h_diag = vec(sum((X * XtX_inv_use) .* X, dims=2))
        lev_tol = T(100) * eps(T)
        Omega = zeros(T, k, k)
        @inbounds for t in 1:n
            one_minus_h = one(T) - h_diag[t]
            one_minus_h <= lev_tol && continue
            u2 = residuals[t]^2
            u2_adj = variant === :hc2 ? (u2 / one_minus_h) : (u2 / one_minus_h^2)
            x_t = @view X[t, :]
            Omega .+= u2_adj * (x_t * x_t')
        end
    end

    V = XtX_inv_use * Omega * XtX_inv_use
    # Ensure symmetry (may have tiny floating-point differences from BLAS)
    (V + V') / 2
end

"""
    white_vcov(X::AbstractMatrix{T}, residuals::AbstractMatrix{T}; ...) -> Matrix{T}

Multivariate ("system") White estimator for equations sharing the design `X`.
Cross-equation blocks are populated via the stacked moment `g_t=[x_t·u_{1,t};…]`, so the
returned matrix supports cross-equation Wald tests. The per-observation HC scaling
(hc0/hc1/hc2/hc3) uses the common leverage of `X`; the bread is `I(n_eq)⊗(X'X)^{-1}`.
"""
function white_vcov(X::AbstractMatrix{T}, residuals::AbstractMatrix{T};
                    variant::Symbol=:hc0) where {T<:AbstractFloat}
    n, n_eq = size(residuals)
    size(X, 1) == n || throw(DimensionMismatch(
        "white_vcov: X row count ($(size(X, 1))) must match residuals row count ($n)."))
    n_eq == 1 && return white_vcov(X, vec(residuals); variant)

    variant in (:hc0, :hc1, :hc2, :hc3) || throw(ArgumentError("Unknown HC variant: $variant"))
    k = size(X, 2)
    if variant === :hc1 && n <= k
        throw(ArgumentError("white_vcov(:hc1) requires n > k (got n=$n, k=$k)"))
    end
    XtX_inv = robust_inv(X' * X)

    # Per-observation residual scaling s_t, shared across equations (X leverage is common):
    #   hc0/hc1 → 1 ; hc2 → 1/sqrt(1-h_t) ; hc3 → 1/(1-h_t) ; leverage-1 → 0.
    s = if variant === :hc2 || variant === :hc3
        h = vec(sum((X * XtX_inv) .* X, dims=2))
        lev_tol = T(100) * eps(T)
        out = Vector{T}(undef, n)
        @inbounds for t in 1:n
            omh = one(T) - h[t]
            if omh <= lev_tol
                out[t] = zero(T)
            elseif variant === :hc2
                out[t] = one(T) / sqrt(omh)
            else
                out[t] = one(T) / omh
            end
        end
        out
    else
        ones(T, n)
    end

    Xu = zeros(T, n, k * n_eq)
    for eq in 1:n_eq
        idx = ((eq-1)*k + 1):(eq*k)
        @views Xu[:, idx] .= (X .* residuals[:, eq]) .* s
    end
    S = Xu' * Xu
    variant === :hc1 && (S .*= T(n) / T(n - k))

    Bread = kron(Matrix{T}(I, n_eq, n_eq), XtX_inv)
    V = Bread * S * Bread
    (V + V') / 2
end

# =============================================================================
# Driscoll-Kraay Estimator
# =============================================================================

"""
    driscoll_kraay(X::AbstractMatrix{T}, u::AbstractVector{T};
                   bandwidth::Int=0, kernel::Symbol=:bartlett,
                   demean::Bool=false,
                   XtX_inv::Union{Nothing,AbstractMatrix{T}}=nothing) -> Matrix{T}

Driscoll-Kraay standard errors for time series regression.

In a pure time series context, this is equivalent to Newey-West HAC estimation
applied to the moment conditions X'u. For panel data applications, it would
average across cross-sectional units first, but here we treat the data as a
single time series.

# Arguments
- `X`: Design matrix (T × k)
- `u`: Residuals vector (T × 1)
- `bandwidth`: Bandwidth for kernel. If 0, uses optimal bandwidth selection.
- `kernel`: Kernel function (:bartlett, :parzen, :quadratic_spectral, :tukey_hanning)
- `demean`: Subtract column means of moment conditions `X .* u` before HAC accumulation (`false` by default)
- `XtX_inv`: Pre-computed (X'X)^{-1} for performance (optional)

# Returns
Robust covariance matrix (k × k)

# References
- Driscoll, J. C., & Kraay, A. C. (1998). Consistent covariance matrix estimation
  with spatially dependent panel data. Review of Economics and Statistics.

# Performance
Pass `XtX_inv` when calling multiple times with the same X to avoid recomputation.
"""
function driscoll_kraay(X::AbstractMatrix{T}, u::AbstractVector{T};
                        bandwidth::Int=0, kernel::Symbol=:bartlett,
                        demean::Bool=false,
                        XtX_inv::Union{Nothing,AbstractMatrix{T}}=nothing) where {T<:AbstractFloat}
    n, k = size(X)
    length(u) == n || throw(DimensionMismatch(
        "driscoll_kraay: X row count ($n) must match u length ($(length(u)))."))
    bandwidth < 0 && throw(ArgumentError("bandwidth must be non-negative; got $bandwidth"))

    # Moment conditions: g_t = X_t' * u_t (k × 1 for each t)
    G = X .* u  # T × k matrix of moment contributions

    # Use cached XtX_inv if provided, otherwise compute
    XtX_inv_use = isnothing(XtX_inv) ? robust_inv(X' * X) : XtX_inv

    # Compute long-run covariance of moment conditions (un-demeaned score moments by default)
    bw_arg = bandwidth == 0 ? :andrews : bandwidth
    S = lrcov(G; bandwidth=bw_arg, kernel=kernel, demean=demean)

    # Sandwich formula: V = n * (X'X)^(-1) * S * (X'X)^(-1)
    V = n * XtX_inv_use * S * XtX_inv_use

    # Ensure symmetry
    (V + V') / 2
end

"""
    driscoll_kraay(X::AbstractMatrix{T}, U::AbstractMatrix{T};
                   bandwidth::Int=0, kernel::Symbol=:bartlett,
                   demean::Bool=false) -> Matrix{T}

Driscoll-Kraay standard errors for a multi-equation system. Cross-equation blocks are
populated via the stacked moment `g_t=[x_t·u_{1,t};…]`; `S=lrcov(G; demean=demean)` and
`V = n · (I(n_eq)⊗(X'X)^{-1}) S (I(n_eq)⊗(X'X)^{-1})`. Supports cross-equation Wald tests.
"""
function driscoll_kraay(X::AbstractMatrix{T}, U::AbstractMatrix{T};
                        bandwidth::Int=0, kernel::Symbol=:bartlett,
                        demean::Bool=false) where {T<:AbstractFloat}
    n, k = size(X)
    n_eq = size(U, 2)
    size(U, 1) == n || throw(DimensionMismatch(
        "driscoll_kraay: X row count ($n) must match U row count ($(size(U, 1)))."))
    bandwidth < 0 && throw(ArgumentError("bandwidth must be non-negative; got $bandwidth"))

    G = zeros(T, n, k * n_eq)
    for eq in 1:n_eq
        idx = ((eq-1)*k + 1):(eq*k)
        @views G[:, idx] .= X .* U[:, eq]
    end
    bw_arg = bandwidth == 0 ? :andrews : bandwidth
    S = lrcov(G; bandwidth=bw_arg, kernel=kernel, demean=demean)  # /n + PSD-projected internally
    XtX_inv = robust_inv(X' * X)
    Bread = kron(Matrix{T}(I, n_eq, n_eq), XtX_inv)
    V = n * Bread * S * Bread
    (V + V') / 2
end

# =============================================================================
# Covariance Estimator Dispatch
# =============================================================================

"""
    robust_vcov(X::AbstractMatrix{T}, residuals::AbstractVecOrMat{T},
                estimator::AbstractCovarianceEstimator) -> Matrix{T}

Compute a robust parameter covariance matrix by dispatching on the concrete
[`AbstractCovarianceEstimator`](@ref) configuration.

# Arguments
- `X::AbstractMatrix{T}`: `T × k` regression design matrix.
- `residuals::AbstractVecOrMat{T}`: length-`T` residual vector or `T × m` multivariate residual matrix.
- `estimator::AbstractCovarianceEstimator`: estimator specification (`NeweyWestEstimator`,
  `WhiteEstimator`, or `DriscollKraayEstimator`).

# Returns
- `Matrix{T}`: estimated parameter covariance matrix.

# See Also
[`newey_west`](@ref), [`white_vcov`](@ref), [`driscoll_kraay`](@ref), [`AbstractCovarianceEstimator`](@ref)
"""
function robust_vcov(X::AbstractMatrix{T}, residuals::AbstractVector{T},
                     estimator::NeweyWestEstimator) where {T<:AbstractFloat}
    newey_west(X, residuals; bandwidth=estimator.bandwidth, kernel=estimator.kernel,
               prewhiten=estimator.prewhiten)
end

function robust_vcov(X::AbstractMatrix{T}, residuals::AbstractVector{T},
                     estimator::WhiteEstimator) where {T<:AbstractFloat}
    white_vcov(X, residuals; variant=estimator.variant)
end

function robust_vcov(X::AbstractMatrix{T}, residuals::AbstractVector{T},
                     estimator::DriscollKraayEstimator) where {T<:AbstractFloat}
    driscoll_kraay(X, residuals; bandwidth=estimator.bandwidth, kernel=estimator.kernel)
end

function robust_vcov(X::AbstractMatrix{T}, residuals::AbstractMatrix{T},
                     estimator::NeweyWestEstimator) where {T<:AbstractFloat}
    newey_west(X, residuals; bandwidth=estimator.bandwidth, kernel=estimator.kernel,
               prewhiten=estimator.prewhiten)
end

function robust_vcov(X::AbstractMatrix{T}, residuals::AbstractMatrix{T},
                     estimator::WhiteEstimator) where {T<:AbstractFloat}
    white_vcov(X, residuals; variant=estimator.variant)
end

function robust_vcov(X::AbstractMatrix{T}, residuals::AbstractMatrix{T},
                     estimator::DriscollKraayEstimator) where {T<:AbstractFloat}
    driscoll_kraay(X, residuals; bandwidth=estimator.bandwidth, kernel=estimator.kernel)
end

# =============================================================================
# Performance Utilities
# =============================================================================

"""
    precompute_XtX_inv(X::AbstractMatrix{T}) -> Matrix{T}

Pre-compute (X'X)^{-1} for use with covariance estimators.

When calling `newey_west`, `white_vcov`, or `driscoll_kraay` multiple times with
the same design matrix X, pre-computing XtX_inv avoids redundant matrix inversions.

# Examples
```julia
X = randn(100, 5)
XtX_inv = precompute_XtX_inv(X)

# Use with multiple calls
V1 = newey_west(X, residuals1; XtX_inv=XtX_inv)
V2 = newey_west(X, residuals2; XtX_inv=XtX_inv)
V3 = white_vcov(X, residuals3; XtX_inv=XtX_inv)
```
"""
function precompute_XtX_inv(X::AbstractMatrix{T}) where {T<:AbstractFloat}
    robust_inv(X' * X)
end

# =============================================================================
# Covariance Estimator Registry
# =============================================================================

"""
    _COV_REGISTRY

Registry mapping Symbol names to covariance estimator types.
Use `register_cov_estimator!` to add custom estimators.
"""
const _COV_REGISTRY = Dict{Symbol, Type}(
    :newey_west => NeweyWestEstimator,
    :white => WhiteEstimator,
    :driscoll_kraay => DriscollKraayEstimator,
)

"""
    register_cov_estimator!(name::Symbol, ::Type{T}) where {T<:AbstractCovarianceEstimator}

Register a custom covariance estimator type for use in LP and other estimators.

# Examples
```julia
struct MyCovEstimator <: AbstractCovarianceEstimator end
register_cov_estimator!(:my_cov, MyCovEstimator)
```
"""
function register_cov_estimator!(name::Symbol, ::Type{E}) where {E<:AbstractCovarianceEstimator}
    _COV_REGISTRY[name] = E
end
