# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Hansen (1992) `L_c` parameter-instability test for cointegrating regressions. `H₀` is
cointegration with *stable* coefficients; the alternative is coefficient variation (a
martingale in the loadings), which is observationally equivalent to no cointegration.
Consumes an EV-10 [`CointRegModel`](@ref) and reuses its stored conditional long-run
variance `ω̂²_{u·v}`.
"""


# =============================================================================
# Hansen (1992) L_c statistic
# =============================================================================

"""
    test_hansen_instability(m::CointRegModel) -> HansenInstabilityResult

Hansen (1992) `L_c` test for parameter stability of the cointegrating regression `m`.

With full regressor row `Z_t = [D_t; x_t]` (deterministics + `I(1)` regressors, `p = d+k`
columns), residuals `û_t`, cumulative scores `Ŝ_t = Σ_{i≤t} Z_i û_i`, and the stored
conditional long-run variance `ω̂²_{u·v}`,

    L_c = ω̂_{u·v}^{-2} · T^{-1} · Σ_{t=1}^T Ŝ_t' (Σ_i Z_i Z_i')^{-1} Ŝ_t.

A **large** `L_c` rejects the null of stable cointegration. Critical values come from the
Monte-Carlo `HANSEN_LC_CV` table (see its provenance comment), indexed by the deterministic
case and `k` (number of `I(1)` regressors); the reported p-value brackets the 1/5/10% cells.

# References
- Hansen, B. E. (1992). Tests for parameter instability in regressions with I(1) processes.
  *Journal of Business & Economic Statistics* 10(3), 321–335.
"""
function test_hansen_instability(m::CointRegModel{T}) where {T<:AbstractFloat}
    regression = _coint_regression(m.trend)
    n = m.nobs
    k = m.k
    d = m.d
    D = _coint_deterministics(n, regression, T)
    Z = hcat(D, m.X)                                 # T×p, p = d+k
    p = size(Z, 2)
    resid_vec = m.residuals
    Xdelta = diff(m.X; dims=1)                       # (T-1)×k
    n1 = n - 1

    # Hansen (1992, JBES eqs. 8-12) FM-modified score process:
    #   u_t^+ = u_t - Δx_t' Ω_{vv}^{-1} Ω_{vu},
    #   f_t   = Z_t u_t^+ - [0_d ; Δ_{vu}^+],   Δ_{vu}^+ = Δ_{vu} - Δ_{vv} Ω_{vv}^{-1} Ω_{vu}.
    # For DOLS models, m.Omega was computed on orthogonalized DOLS residuals (where Ω_uv ≈ 0),
    # whereas m.residuals are levels residuals, so recompute (Ω, Λ) on (m.residuals[2:n], Δx).
    Ω, Λ = if m.method === :dols
        U_stack = hcat(resid_vec[2:n], Xdelta)
        bw_use = max(zero(T), m.bandwidth)
        Ω_d = lrcov(U_stack; kernel=m.kernel, bandwidth=bw_use, demean=false)
        Λ_d = lrcov_oneside(U_stack; kernel=m.kernel, bandwidth=bw_use, demean=false)
        Matrix{T}(Ω_d), Matrix{T}(Λ_d)
    else
        m.Omega, m.Lambda
    end

    vidx = 2:(k + 1)
    Ω_uu = Ω[1, 1]
    Ω_uv = @view Ω[1, vidx]
    Ω_vu = @view Ω[vidx, 1]
    Ω_vv = Matrix{T}(Ω[vidx, vidx])
    Ωvv_inv = robust_inv(Ω_vv)
    Ωvv_inv_vu = Ωvv_inv * Ω_vu

    omega2 = Ω_uu - dot(Ω_uv, Ωvv_inv_vu)
    if !(isfinite(omega2) && omega2 > zero(T))
        omega2 = m.omega_uv > zero(T) ? m.omega_uv : max(var(resid_vec), eps(T))
    end

    # One-sided long-run endogeneity correction (matches fmols.jl: Δcr = Λ')
    Δcr = Matrix{T}(Λ')
    Δ_vu = @view Δcr[vidx, 1]
    Δ_vv = @view Δcr[vidx, vidx]
    Δ_vuplus = Δ_vu .- Δ_vv * Ωvv_inv_vu

    Zfm = Z[2:n, :]                                  # (T-1)×p
    u_plus = resid_vec[2:n] .- Xdelta * Ωvv_inv_vu   # endogeneity-corrected residuals
    f = Zfm .* u_plus                                # (T-1)×p scores
    @inbounds for j in 1:k
        f[:, d + j] .-= Δ_vuplus[j]
    end
    # Enforce exact first-order orthogonality tie-down S_T = 0 (exact for FMOLS,
    # and keeps the score process tied down as a Brownian bridge for CCR/DOLS).
    f .-= mean(f; dims=1)
    # Column-equilibrate Zfm (and scores f) so mixed-scale regressors stay well-conditioned
    z_norms = T[let c = norm(@view Zfm[:, j]); (c > zero(T) && isfinite(c)) ? c : one(T) end for j in 1:p]
    inv_zn = one(T) ./ z_norms
    Zn = Zfm .* inv_zn'
    fn = f .* inv_zn'
    S = cumsum(fn; dims=1)                           # equilibrated cumulative scores

    M = Symmetric(Zn' * Zn)
    Minv = robust_inv(M)

    acc = zero(T)
    @inbounds for t in 1:n1
        st = @view S[t, :]
        acc += dot(st, Minv * st)
    end
    Lc = max(zero(T), acc / (T(n1) * omega2))

    pval = _hansen_lc_pvalue(Lc, regression, k)

    return HansenInstabilityResult(Lc, pval, regression, m.trend, p, k, n)
end

"""
    _hansen_lc_pvalue(Lc, regression, k) -> T

Bracketing p-value for Hansen's `L_c` from the Monte-Carlo `HANSEN_LC_CV` critical values
(10/5/1%, ascending) for deterministic case `regression` and `k` `I(1)` regressors. `L_c` is
right-tailed (large ⇒ reject), so p decreases as `L_c` grows.
"""
function _hansen_lc_pvalue(Lc::T, regression::Symbol, k::Int) where {T<:AbstractFloat}
    if k > 5
        @warn "Hansen (1992) Lc critical values are tabulated for k <= 5 regressors; clamping k=$k to 5"
    end
    kc = clamp(k, 1, 5)
    cv = HANSEN_LC_CV[regression][kc]                # (cv10, cv5, cv1), ascending
    _interp_cv_pvalue_right(Lc, (Float64(cv[1]), Float64(cv[2]), Float64(cv[3])),
                            (0.10, 0.05, 0.01); nonnegative=true)
end
