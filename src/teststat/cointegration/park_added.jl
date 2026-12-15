# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Park (1990) added-variables (superfluous-time-trends) test `H(p, q)` for spurious-vs-genuine
cointegration. Augments the cointegrating regression with superfluous deterministic trends
`t^{p+1}, …, t^q`; under genuine cointegration (`I(0)` errors) their coefficients are zero
and the long-run-variance-corrected Wald statistic is asymptotically `χ²(q−p)`, whereas under
a spurious regression (`I(1)` errors) it diverges. Consumes an EV-10 [`CointRegModel`](@ref).
"""


# =============================================================================
# Park (1990) H(p, q) added-variables test
# =============================================================================

"""
    test_park_added(m::CointRegModel; q_add=2, kernel=:bartlett, bandwidth=:auto) -> ParkAddedResult

Park (1990) `H(p, q)` test on the cointegrating regression `m`. Let `p` be the highest
deterministic-trend order already present (`0` for `:none`/`:const`, `1` for `:linear`).
The regression is re-estimated by OLS with `q_add` superfluous normalized-time trends
`(t/T)^{p+1}, …, (t/T)^{p+q_add}` appended, and the joint hypothesis that their coefficients
are zero is tested by the long-run-variance-corrected Wald statistic

    H(p, q) = γ̂' ( ω̂² · [(Z'Z)^{-1}]_{AA} )^{-1} γ̂  ~  χ²(q_add),

where `A` indexes the added trends and `ω̂²` is the long-run variance of the augmented-
regression residuals (`lrvar`). A **large** `H` (small p-value) rejects the null of
genuine cointegration in favour of a spurious relationship.

# Arguments
- `m::CointRegModel`: Estimated cointegrating regression model

# Keyword Arguments
- `q_add::Int=2`: Number of superfluous polynomial time trends added (``\\ge 1``)
- `kernel::Symbol=:bartlett`: HAC kernel passed to `lrvar` for residual long-run variance
- `bandwidth=:auto`: Truncation bandwidth (`:auto`/`:nw` for ``\\lfloor 4(T/100)^{1/4} \\rfloor``, or an integer/bandwidth selector forwarded to `lrvar`)

# Returns
- `ParkAddedResult{T}`: Wald statistic `H(p, q)`, asymptotic ``\\chi^2(q_{\\text{add}})`` p-value, and model metadata

# References
- Park, J. Y. (1990). Testing for unit roots and cointegration by adding superfluous
  regressors. CAE Working Paper, Cornell University. (See also Park 1992, *Econometrica*.)
"""
function test_park_added(m::CointRegModel{T}; q_add::Int=2,
                         kernel::Symbol=:bartlett, bandwidth=:auto) where {T<:AbstractFloat}
    q_add >= 1 || throw(ArgumentError("q_add must be ≥ 1; got $q_add"))
    regression = _coint_regression(m.trend)
    n = m.nobs
    k = m.k
    D = _coint_deterministics(n, regression, T)
    d = size(D, 2)
    base_order = m.trend === :linear ? 1 : (m.trend === :none ? -1 : 0)

    # Superfluous normalized-time trends (t/T)^{base_order+1 .. base_order+q_add}.
    tau = T.(1:n) ./ T(n)
    A = Matrix{T}(undef, n, q_add)
    @inbounds for j in 1:q_add
        A[:, j] = tau .^ (base_order + j)
    end

    Z = hcat(D, m.X, A)                              # augmented design T×(d+k+q_add)
    p_all = size(Z, 2)
    aidx = (p_all - q_add + 1):p_all                 # added-trend columns

    # Stage 1 OLS on augmented levels to form stacked (u, Δx) long-run covariance
    theta_ols = Z \ m.y
    u_ols = m.y .- Z * theta_ols
    Xdelta = diff(m.X; dims=1)                       # (T-1)×k
    U = hcat(u_ols[2:n], Xdelta)                     # (T-1)×(1+k)
    n1 = n - 1

    bw = (bandwidth === :auto || bandwidth === :nw) ? floor(Int, 4 * (n / 100)^(2 / 9)) : bandwidth
    Ω = Matrix{T}(lrcov(U; kernel=kernel, bandwidth=bw, demean=false))
    Λ = Matrix{T}(lrcov_oneside(U; kernel=kernel, bandwidth=bw, demean=false))
    Σ = Matrix{T}((U' * U) ./ T(n1))

    vidx = 2:(k + 1)
    Ω_uu = Ω[1, 1]
    Ω_uv = @view Ω[1, vidx]
    Ω_vu = @view Ω[vidx, 1]
    Ω_vv = Matrix{T}(Ω[vidx, vidx])
    Ωvv_inv = robust_inv(Ω_vv)
    Ωvv_inv_vu = Ωvv_inv * Ω_vu
    omega2 = Ω_uu - dot(Ω_uv, Ωvv_inv_vu)
    if !(isfinite(omega2) && omega2 > zero(T))
        omega2 = max(var(u_ols), eps(T))
    end

    # Efficient endogeneity- and serial-correlation-corrected estimation on [D, X, A]:
    # FMOLS when m.method == :fmols; Park (1990, 1992) CCR otherwise.
    gamma, Zinv_aa = if m.method === :fmols
        Δcr = Matrix{T}(Λ')
        Δ_vuplus = Δcr[vidx, 1] .- Δcr[vidx, vidx] * Ωvv_inv_vu
        y_plus = m.y[2:n] .- Xdelta * Ωvv_inv_vu
        Zfm = Z[2:n, :]
        Zfm_inv = Matrix{T}(robust_inv(Symmetric(Zfm' * Zfm)))
        corr = vcat(zeros(T, d), T(n1) .* vec(Δ_vuplus), zeros(T, q_add))
        theta_fm = Zfm_inv * (Zfm' * y_plus .- corr)
        theta_fm[aidx], Zfm_inv[aidx, aidx]
    else
        # Park (1990, 1992) Canonical Cointegrating Regression (CCR) on augmented [D, X, A]
        beta_ols = theta_ols[(d + 1):(d + k)]
        Λ2 = Λ[:, vidx]
        A_tr = robust_inv(Σ) * Λ2
        Xstar = m.X[2:n, :] .- U * A_tr
        bvec = A_tr * beta_ols .+ vcat(zeros(T, 1), vec(Ωvv_inv_vu))
        ystar = m.y[2:n] .- U * bvec
        Zstar = hcat(D[2:n, :], Xstar, A[2:n, :])
        Zst_inv = Matrix{T}(robust_inv(Symmetric(Zstar' * Zstar)))
        theta_ccr = Zst_inv * (Zstar' * ystar)
        theta_ccr[aidx], Zst_inv[aidx, aidx]
    end

    Vaa = omega2 .* Matrix{T}(Zinv_aa)
    H = dot(gamma, robust_inv(Symmetric(Vaa)) * gamma)
    H = max(H, zero(T))

    pval = T(ccdf(Chisq(q_add), H))

    return ParkAddedResult(H, pval, q_add, base_order, regression, m.trend, m.k, n)
end
