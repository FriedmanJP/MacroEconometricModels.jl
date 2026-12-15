# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# =============================================================================
# DOLS — Dynamic OLS, Saikkonen (1991) / Stock–Watson (1993)
# =============================================================================

# The levels regression y_t = D_t'δ + x_t'β + u_t is augmented with the contemporaneous
# value plus `nlag` lags and `nlead` leads of Δx_t; the level-regressor coefficients are the
# efficient long-run estimates. Standard errors are long-run-variance corrected: ω̂ (the HAC
# long-run variance of the DOLS residual) replaces σ² in the OLS covariance (Stock–Watson
# 1993), or a Newey–West sandwich is used when `dols_se=:robust`.

"""
    _make_leadlag(Xdelta, nlag, nlead) -> Matrix

Stack `[Δx_t, Δx_{t−1..t−nlag}, Δx_{t+1..t+nlead}]` column-wise (zeros outside the sample),
matching cointReg's `makeLeadLagMatrix`. `Xdelta` has one row per `t = 2:T`.
"""
function _make_leadlag(Xdelta::Matrix{T}, nlag::Int, nlead::Int) where {T<:AbstractFloat}
    m, k = size(Xdelta)
    blocks = Matrix{T}[Xdelta]
    for i in 1:nlag
        L = zeros(T, m, k)
        @inbounds for r in (i + 1):m
            @views L[r, :] .= Xdelta[r - i, :]
        end
        push!(blocks, L)
    end
    for i in 1:nlead
        L = zeros(T, m, k)
        @inbounds for r in 1:(m - i)
            @views L[r, :] .= Xdelta[r + i, :]
        end
        push!(blocks, L)
    end
    return reduce(hcat, blocks)
end

"""
    _dols_design(y, Z, Xdelta, nlag, nlead; row_range=nothing) -> (Xfull, yt)

Build the truncated DOLS design `Xfull = [Z, Δx_t, lags/leads of Δx]` and aligned response
`yt` over the effective sample `t = (2 + nlag):(T - nlead)` (including contemporaneous
`Δx_t` even when `nlag == nlead == 0`, per Saikkonen 1991 / Stock–Watson 1993).
When `row_range` is supplied (as indices into `1:(T-1)`), restrict to that common sample.
"""
function _dols_design(y::Vector{T}, Z::Matrix{T}, Xdelta::Matrix{T},
                      nlag::Int, nlead::Int;
                      row_range::Union{Nothing,UnitRange{Int}}=nothing) where {T<:AbstractFloat}
    n = length(y)
    dx_all = _make_leadlag(Xdelta, nlag, nlead)      # (T-1)×(k·(1+nlag+nlead))
    Zs = Z[2:n, :]
    all_untrunc = hcat(Zs, dx_all)                   # (T-1) rows
    T1 = size(all_untrunc, 1)                        # = T-1
    rows = row_range === nothing ? ((nlag + 1):(T1 - nlead)) : row_range
    length(rows) > 0 || throw(ArgumentError(
        "sample too short (n=$n) for DOLS(lags=$nlag, leads=$nlead)"))
    Xfull = all_untrunc[rows, :]
    ys = y[2:n]
    yt = ys[rows]
    return Xfull, yt
end

"""
    _dols_ssr(y, Z, Xdelta, nlag, nlead; row_range=nothing) -> (SSR, act_samp, npar)

Residual sum of squares, effective sample size, and column count of the DOLS regression,
for common-sample lead/lag selection.
"""
function _dols_ssr(y::Vector{T}, Z::Matrix{T}, Xdelta::Matrix{T},
                   nlag::Int, nlead::Int;
                   row_range::Union{Nothing,UnitRange{Int}}=nothing) where {T<:AbstractFloat}
    Xfull, yt = _dols_design(y, Z, Xdelta, nlag, nlead; row_range=row_range)
    theta = robust_inv(Symmetric(Xfull' * Xfull)) * (Xfull' * yt)
    resid = yt .- Xfull * theta
    return sum(abs2, resid), length(yt), size(Xfull, 2)
end

"""
    _dols_select_leadlag(y, Z, Xdelta, k, ic; lag_range=nothing, lead_range=nothing) -> (nlag, nlead)

Scale-invariant AIC/BIC selection of DOLS lags and leads evaluated on a **common effective
sample** `(max_lag + 1):(T - 1 - max_lead)` across all candidate pairs `(nlag, nlead)`,
using the exact regressor count `npar = size(Xfull, 2)`. Default search bounds are
`0:kmax` with `kmax = ⌊4(T/100)^{1/4}⌋` (trimmed if needed to keep positive degrees of freedom).
"""
function _dols_select_leadlag(y::Vector{T}, Z::Matrix{T}, Xdelta::Matrix{T},
                              k::Int, ic::Symbol;
                              lag_range::Union{Nothing,AbstractUnitRange{Int}}=nothing,
                              lead_range::Union{Nothing,AbstractUnitRange{Int}}=nothing) where {T<:AbstractFloat}
    n = length(y)
    T1 = size(Xdelta, 1)                              # = n - 1
    d_plus_k = size(Z, 2)
    kmax = max(floor(Int, 4 * (n / 100)^(1 / 4)), 0)
    # Trim default kmax if needed so the common sample has positive residual df.
    while kmax > 0 && (T1 - 2 * kmax) <= d_plus_k + k * (1 + 2 * kmax) + 2
        kmax -= 1
    end
    lr = lag_range === nothing ? (0:kmax) : lag_range
    rr = lead_range === nothing ? (0:kmax) : lead_range
    max_lag = maximum(lr)
    max_lead = maximum(rr)
    common_rows = (max_lag + 1):(T1 - max_lead)
    act_common = length(common_rows)
    act_common > d_plus_k + k || throw(ArgumentError(
        "sample too short (n=$n) for DOLS lead/lag selection over lags=$lr, leads=$rr"))

    best_ic = T(Inf)
    best = (first(lr), first(rr))
    pen = ic === :bic ? log(T(act_common)) : T(2)
    for nlag in lr, nlead in rr
        npar_est = d_plus_k + k * (1 + nlag + nlead)
        act_common <= npar_est + 1 && continue
        SSR, act, npar = _dols_ssr(y, Z, Xdelta, nlag, nlead; row_range=common_rows)
        SSR <= 0 && continue
        crit = T(act) * log(SSR / T(act)) + pen * T(npar)
        if crit < best_ic
            best_ic = crit
            best = (nlag, nlead)
        end
    end
    return best
end

function _estimate_dols(y::Vector{T}, X::Matrix{T}, trend::Symbol, kernel::Symbol,
                        bandwidth, leads, lags, ic::Symbol, dols_se::Symbol) where {T<:AbstractFloat}
    dols_se ∈ (:lrv, :robust) ||
        throw(ArgumentError("dols_se must be :lrv or :robust; got :$dols_se"))
    ic ∈ (:aic, :bic) || throw(ArgumentError("ic must be :aic or :bic; got :$ic"))
    n, k = size(X)
    D, dnames = _cointreg_deter(n, trend, T)
    d = size(D, 2)
    Z = hcat(D, X)
    Xdelta = diff(X; dims=1)                          # (T-1)×k

    # Lead/lag selection (conditional grid when only one of lags/leads is :auto).
    nlag = lags === :auto ? -1 : Int(lags)
    nlead = leads === :auto ? -1 : Int(leads)
    if nlag >= 0 || nlead >= 0
        (lags === :auto || nlag >= 0) && (leads === :auto || nlead >= 0) ||
            throw(ArgumentError("leads/lags must be ≥ 0"))
    end
    if nlag < 0 || nlead < 0
        lr = nlag < 0 ? nothing : (nlag:nlag)
        rr = nlead < 0 ? nothing : (nlead:nlead)
        nlag, nlead = _dols_select_leadlag(y, Z, Xdelta, k, ic; lag_range=lr, lead_range=rr)
    end
    (nlag ≥ 0 && nlead ≥ 0) || throw(ArgumentError("leads/lags must be ≥ 0"))

    # Augmented regression.
    Xfull, yt = _dols_design(y, Z, Xdelta, nlag, nlead)
    length(yt) > size(Xfull, 2) || throw(ArgumentError(
        "effective sample ($(length(yt))) ≤ DOLS regressors ($(size(Xfull, 2))); reduce leads/lags"))
    XtX = Symmetric(Xfull' * Xfull)
    XtX_inv = robust_inv(XtX)
    XtXinv_m = Matrix{T}(XtX_inv)
    theta_all = XtXinv_m * (Xfull' * yt)
    u_dols = yt .- Xfull * theta_all                 # DOLS residuals
    theta_lr = theta_all[1:(d + k)]                  # long-run (level) coefficients

    # Bandwidth: resolved from the univariate DOLS residual when symbolic.
    ures = reshape(u_dols, :, 1)
    bw_num = bandwidth isa Symbol ?
        T(_resolve_bandwidth(ures, _lrv_kernel(kernel), bandwidth)) : T(bandwidth)

    # Long-run variance of the DOLS residual → LRV-corrected OLS covariance, or HAC sandwich.
    ω_resid = lrvar(u_dols; kernel=kernel, bandwidth=bw_num, demean=false)
    vcov_full = if dols_se === :robust
        bw_int = round(Int, bw_num)
        if bw_int <= 0
            # Explicit zero-lag robust (White HC0) sandwich; avoid newey_west(bandwidth=0) auto-Andrews.
            G = Xfull .* u_dols
            XtXinv_m * _hac_meat(G, 0, kernel) * XtXinv_m
        else
            newey_west(Xfull, u_dols; bandwidth=bw_int, kernel=kernel, XtX_inv=XtXinv_m)
        end
    else
        ω_resid .* XtXinv_m
    end
    vcov = Matrix{T}(vcov_full[1:(d + k), 1:(d + k)])

    # Stored stacked (u, Δx) long-run covariance for downstream tests (EV-11/EV-22).
    u4 = u_dols
    Δx_use = Xdelta[(nlag + 1):(size(Xdelta, 1) - nlead), :]
    Ustore = hcat(u4, Δx_use)
    Ω, Λ, Σ = _cointreg_lrv(Ustore; kernel=kernel, bandwidth=bw_num)
    vidx = 2:(k + 1)
    Ω_uv = reshape(Ω[1, vidx], 1, k)
    Ω_vu = reshape(Ω[vidx, 1], k, 1)
    ω_uv = Ω[1, 1] - (Ω_uv*robust_inv(Ω[vidx, vidx])*Ω_vu)[1, 1]

    fitted = Z * theta_lr
    resid = y .- fitted
    varnames = vcat(dnames, _cointreg_xnames(k))

    return CointRegModel{T}(y, X, :dols, trend, kernel, bw_num, theta_lr, vcov,
                            resid, fitted, varnames, n, nlead, nlag, Ω, Λ, Σ, ω_uv, d, k)
end
