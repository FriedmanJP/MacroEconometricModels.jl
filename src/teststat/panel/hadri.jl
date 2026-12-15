# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Hadri (2000) LM panel STATIONARITY test.

⚠ Unlike the other four first-generation panel unit-root tests (LLC / IPS /
Breitung / Fisher), Hadri's null hypothesis is *stationarity* — H0: all panels
are (trend-)stationary — and the standardized statistic is **RIGHT-tailed**:
very positive `Z` rejects. It is the panel analogue of the KPSS test.

References:
- Hadri, K. (2000). Testing for stationarity in heterogeneous panel data.
  Econometrics Journal, 3(2), 148-161.
"""

# =============================================================================
# Hadri LM test
# =============================================================================

function _hadri_qs_lrv(r::AbstractVector{T}, S::T) where {T<:AbstractFloat}
    n = length(r)
    n == 0 && return zero(T)
    g0 = dot(r, r) / T(n)
    S <= zero(T) && return g0
    lrv = g0
    c_qs = T(6) * T(pi) / T(5)
    @inbounds for j in 1:(n - 1)
        x = c_qs * T(j) / S
        w = x < T(1e-6) ? (one(T) - x * x / T(10)) : (T(3) / (x * x)) * (sin(x) / x - cos(x))
        abs(w) < T(1e-12) && continue
        gj = dot(@view(r[1:(n - j)]), @view(r[(1 + j):n])) / T(n)
        lrv += T(2) * w * gj
    end
    return max(lrv, zero(T))
end

function _hadri_unit_lrv(r::AbstractVector{T}, Tprime::Int,
                         kernel::Symbol, bandwidth::Union{Int,Symbol}) where {T<:AbstractFloat}
    n = length(r)
    s2_sr = dot(r, r) / T(Tprime)
    if bandwidth isa Int
        bandwidth == 0 && return s2_sr
        if kernel == :bartlett
            return _long_run_variance(r, bandwidth; demean=false)
        else
            return _hadri_qs_lrv(r, T(bandwidth))
        end
    end
    # bandwidth === :auto: Sul-Phillips-Choi (2005) boundary-rule AR(1)-prewhitened
    # Andrews (1991) QS / Bartlett HAC estimator — eliminates severe finite-sample downward
    # bias on stationary AR(1) panels while bounding |ρ| ≤ min(0.75, 1 - T^{-1/2}) to
    # preserve full consistency/power against unit-root I(1) alternatives (RP-H9).
    rho_cap = min(T(0.75), one(T) - one(T) / sqrt(T(n)))
    num_ar = dot(@view(r[1:(n - 1)]), @view(r[2:n]))
    den_ar = dot(@view(r[1:(n - 1)]), @view(r[1:(n - 1)]))
    rho = den_ar > zero(T) ? clamp(num_ar / den_ar, -rho_cap, rho_cap) : zero(T)

    e_pw = Vector{T}(undef, n - 1)
    @inbounds for t in 1:(n - 1)
        e_pw[t] = r[t + 1] - rho * r[t]
    end
    ne = length(e_pw)
    bw_cap = max(1, min(floor(Int, 12 * (ne / 100)^0.25), ne ÷ 3))
    dene = dot(@view(e_pw[1:(ne - 1)]), @view(e_pw[1:(ne - 1)]))
    rhoe = dene > zero(T) ? clamp(dot(@view(e_pw[1:(ne - 1)]), @view(e_pw[2:ne])) / dene, T(-0.9), T(0.9)) : zero(T)
    s2_e = dot(e_pw, e_pw) / T(ne)
    lrv_e = if kernel == :bartlett
        alpha1 = 4 * rhoe^2 / max((one(T) - rhoe^2)^2, T(1e-6))
        bw = clamp(floor(Int, T(1.1447) * (alpha1 * T(ne))^(one(T) / 3)), 0, bw_cap)
        bw == 0 ? s2_e : _long_run_variance(e_pw, bw; demean=false)
    else
        alpha2 = 4 * rhoe^2 / max((one(T) - rhoe)^4, T(1e-6))
        S_T = min(T(1.3221) * (alpha2 * T(ne))^(one(T) / 5), T(bw_cap))
        S_T <= T(1e-6) ? s2_e : _hadri_qs_lrv(e_pw, S_T)
    end
    return lrv_e / (one(T) - rho)^2
end

"""
    test_hadri(X::AbstractMatrix{T}; trend=:constant, hetero=true,
               cs_demean=false, kernel=:qs, bandwidth=:auto) -> HadriResult{T}
    test_hadri(pd::PanelData; var=1, ...) -> HadriResult

Hadri (2000) LM panel stationarity test. `X` is `T×N`; a `PanelData` method is
also provided. Follows the Hadri (2000, Section 4) serial-correlation-robust LM
panel stationarity formulation.

For each unit, regress `yᵢₜ` on a panel-specific intercept (`:constant`) or
intercept+trend (`:trend`), form partial sums `Sᵢₜ = Σ_{j≤t} ε̂ᵢⱼ`, and the LM
statistic `LMᵢ = T⁻² Σₜ Sᵢₜ² / ω̂ᵢ²`, where `ω̂ᵢ²` is a HAC long-run variance
estimator (Quadratic Spectral or Bartlett kernel). With `hetero=true` (default)
each unit uses its own `ω̂ᵢ²`; otherwise the pooled average `N⁻¹ Σ ω̂ᵢ²` is used.
Pass `bandwidth=0` for the i.i.d. short-run variance. Standardize
`Z = √N (LM̄ − ξ) / ζ ~ N(0,1)`, `(ξ, ζ²) = (1/6, 1/45)` (`:constant`) or
`(1/15, 11/6300)` (`:trend`). **Very positive `Z` rejects H0 (stationarity).**

# Keyword Arguments
- `var::Union{Int,Symbol,String}=1`: Variable selector when called on a [`PanelData`](@ref)
- `trend::Symbol=:constant`: Deterministic specification (`:constant` or `:trend`)
- `hetero::Bool=true`: Per-unit `ω̂ᵢ²` (robust to variance heterogeneity) vs. pooled LRV
- `cs_demean::Bool=false`: Subtract the cross-sectional mean at each `t` (crude CSD mitigation)
- `kernel::Symbol=:qs`: HAC kernel for long-run variance (`:qs` Quadratic Spectral or `:bartlett`)
- `bandwidth::Union{Int,Symbol}=:auto`: HAC bandwidth (`:auto` uses Sul–Phillips–Choi 2005 boundary-rule AR(1)-prewhitened Andrews 1991 plug-in HAC; `0` uses short-run i.i.d. variance)

# Examples
```julia
X = cumsum(randn(60, 20); dims=1)    # random-walk (non-stationary) panel
result = test_hadri(X; trend=:constant)
result.pvalue          # small ⇒ reject stationarity (evidence of a unit root)
```

# References
- Hadri (2000). Econometrics Journal, 3(2), 148-161.
- Andrews, D. W. K. (1991). Heteroskedasticity and autocorrelation consistent
  covariance matrix estimation. Econometrica, 59(3), 817-858.
- Sul, D., Phillips, P. C. B., & Choi, C. Y. (2005). Prewhitening bias in HAC
  estimation. Oxford Bulletin of Economics and Statistics, 67(4), 517-546.
"""
function test_hadri(X::AbstractMatrix{T};
                    trend::Symbol=:constant,
                    hetero::Bool=true,
                    cs_demean::Bool=false,
                    kernel::Symbol=:qs,
                    bandwidth::Union{Int,Symbol}=:auto) where {T<:AbstractFloat}
    trend in (:constant, :trend) || throw(ArgumentError(
        "Hadri trend must be :constant or :trend, got :$trend"))
    kernel in (:qs, :bartlett) || throw(ArgumentError(
        "Hadri kernel must be :qs or :bartlett, got :$kernel"))
    (bandwidth === :auto || (bandwidth isa Int && bandwidth >= 0)) || throw(ArgumentError(
        "Hadri bandwidth must be :auto or a non-negative Int, got $bandwidth"))
    deterministic = trend
    Xw = cs_demean ? _cs_demean(X) : X
    T_obs, N = size(Xw)
    T_obs < 10 && throw(ArgumentError("Time dimension T=$T_obs too small for Hadri"))
    N < 2 && throw(ArgumentError("Hadri needs at least N=2 panel units, got N=$N"))
    any(!isfinite, Xw) && throw(ArgumentError("Hadri test does not allow NaN or Inf values"))

    # Deterministic design D and df correction T'.
    D = deterministic == :constant ? reshape(ones(T, T_obs), T_obs, 1) :
        hcat(ones(T, T_obs), T.(1:T_obs))
    Tprime = deterministic == :constant ? T_obs - 1 : T_obs - 2
    DtD_inv = robust_inv(D'D)

    resids = Matrix{T}(undef, T_obs, N)               # ε̂_it per unit
    lrv_units = Vector{T}(undef, N)
    for i in 1:N
        y = @view Xw[:, i]
        b = DtD_inv * (D'y)
        ri = y - D * b
        resids[:, i] = ri
        lrv_units[i] = max(_hadri_unit_lrv(ri, Tprime, kernel, bandwidth), T(1e-30))
    end

    # Pooled long-run variance (Hadri 2000, Section 4, used when hetero=false).
    sig2_pool = max(mean(lrv_units), T(1e-30))

    LM = Vector{T}(undef, N)
    for i in 1:N
        S = zero(T)
        ssum = zero(T)                                # Σ_t S_it²
        @inbounds for t in 1:T_obs
            S += resids[t, i]
            ssum += S * S
        end
        s2 = hetero ? lrv_units[i] : sig2_pool
        LM[i] = ssum / (T_obs^2 * s2)
    end

    LM_bar = mean(LM)
    xi = deterministic == :constant ? T(1//6) : T(1//15)
    zeta2 = deterministic == :constant ? T(1//45) : T(11//6300)
    zeta = sqrt(zeta2)
    Z = sqrt(T(N)) * (LM_bar - xi) / zeta
    pval = T(ccdf(Normal(), Z))                       # RIGHT-tailed stationarity null

    HadriResult{T}(Z, pval, LM_bar, xi, zeta, hetero, deterministic, T_obs, N)
end

test_hadri(X::AbstractMatrix; kwargs...) = test_hadri(Float64.(X); kwargs...)
test_hadri(pd::PanelData; var=nothing, kwargs...) =
    test_hadri(_panel_to_matrix(pd; var=var); kwargs...)
