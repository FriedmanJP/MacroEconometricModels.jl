# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Arellano-Bond (1991) test for serial correlation in dynamic-panel GMM residuals.

The test is defined on the FIRST-DIFFERENCED residuals (for both :ab and :bb, matching
xtabond2). Under a correctly specified model the level idiosyncratic error ε is serially
uncorrelated, so Δε is MA(1): the AR(1) test rejects (E[Δε_t Δε_{t-1}] = −Var(ε) < 0)
while the AR(2) test does not (E[Δε_t Δε_{t-2}] = 0).
"""


"""
    _pvar_ar_stats(m_pvar::PVARModel{T}) -> (m1, p1, m2, p2)

Internal: Arellano-Bond (1991) serial correlation m-statistics (orders 1 and 2) evaluated
directly from the estimated GMM `PVARModel`'s actual instruments `Z_g`, transformed
residuals, weighting matrix `W`, and Windmeijer covariance `V` (Roodman 2009, eq. 21).
Respects calendar time gaps when pairing lagged FD residuals.
"""
function _pvar_ar_stats(m_pvar::PVARModel{T}) where {T}
    pd = m_pvar.data
    dep_idx = findfirst(==(m_pvar.varnames[1]), pd.varnames)
    dep_idx === nothing && throw(ArgumentError("Dependent variable $(m_pvar.varnames[1]) not found"))
    predet_idx = Int[findfirst(==(v), pd.varnames) for v in m_pvar.predet_names]
    exog_idx = Int[findfirst(==(v), pd.varnames) for v in m_pvar.exog_names]
    N = m_pvar.n_groups
    p = m_pvar.p
    beta = vec(m_pvar.Phi[1, :])
    K = length(beta)
    V = isempty(m_pvar.coef_vcov) ? Matrix{T}(Diagonal(vec(m_pvar.se[1, :]) .^ 2)) : m_pvar.coef_vcov[1]
    is_sys = (m_pvar.method == :system_gmm)
    has_const = is_sys && m_pvar.system_constant
    q = m_pvar.n_instruments
    W = m_pvar.weighting_matrix

    # Pre-build per-group FD residuals, FD regressors, calendar times, and full model X_mod / e_mod / Z_mod
    # iterating strictly over surviving `active_groups` aligned with `instruments` / `residuals_transformed`.
    ag = length(m_pvar.active_groups) == N ? m_pvar.active_groups : collect(1:N)
    n_pre = length(predet_idx)
    n_exo = length(exog_idx)
    fd_es = Vector{Vector{T}}(undef, N)
    fd_dXs = Vector{Matrix{T}}(undef, N)
    fd_ts = Vector{Vector{Int}}(undef, N)
    fd_consec = Vector{BitVector}(undef, N)
    Z_mods = Vector{Matrix{T}}(undef, N)
    e_mods = Vector{Vector{T}}(undef, N)
    S_ZX = zeros(T, q, K)
    valid_g = falses(N)

    for (g, g_id) in enumerate(ag)
        gd = group_data(pd, g_id)
        Y_obs = Matrix{T}(gd.data[:, [dep_idx]])
        Xp_obs = n_pre > 0 ? Matrix{T}(gd.data[:, predet_idx]) : Matrix{T}(undef, size(Y_obs, 1), 0)
        Xe_obs = n_exo > 0 ? Matrix{T}(gd.data[:, exog_idx]) : Matrix{T}(undef, size(Y_obs, 1), 0)
        Y_g, Xp_g, Xe_g, t_grid, _ = _panel_expand_calendar(Y_obs, Xp_obs, Xe_obs, gd.time_index)
        size(Y_g, 1) <= p + 1 && continue
        Z_g = m_pvar.instruments[g]
        E_g = m_pvar.residuals_transformed[g]
        size(Z_g, 2) != q && continue

        # Calendar-aligned design matrix for equation 1 (matching m_pvar.Phi[1, :])
        dep_all_idx = Int[findfirst(==(v), pd.varnames) for v in m_pvar.varnames]
        Y_all_obs = Matrix{T}(gd.data[:, dep_all_idx])
        Y_all_cal, _, _, _, _ = _panel_expand_calendar(Y_all_obs, Xp_obs, Xe_obs, gd.time_index)
        Y_eff_all, X_lag_all = _panel_lag_levels(Y_all_cal, p)
        X_full = X_lag_all
        n_pre > 0 && (X_full = hcat(X_full, Xp_g[(p + 1):end, :]))
        n_exo > 0 && (X_full = hcat(X_full, Xe_g[(p + 1):end, :]))
        Y_eff = Y_eff_all[:, 1:1]
        n_eff_g = size(Y_eff_all, 1)
        valid_eff = Bool[all(isfinite, @view Y_eff_all[r, :]) && all(isfinite, @view X_full[r, :]) for r in 1:n_eff_g]

        dY_full = _panel_first_difference(Y_eff)
        dX_raw_full = _panel_first_difference(X_full)
        keep_fd = findall(s -> all(isfinite, @view dY_full[s, :]) && all(isfinite, @view dX_raw_full[s, :]),
                          axes(dY_full, 1))
        isempty(keep_fd) && continue
        dY = dY_full[keep_fd, :]
        dX_raw = dX_raw_full[keep_fd, :]
        T_fd = size(dY, 1)
        dX = has_const ? hcat(dX_raw, zeros(T, T_fd, 1)) : dX_raw
        e_fd = vec(dY) - dX * beta

        # Model's own transformed X_mod for S_ZX = Σ Z_g' X_mod (calendar-aligned)
        if m_pvar.transformation == :fd
            X_tr = dX_raw
        else
            X_fod_full = _panel_fod(X_full; valid_rows=valid_eff)
            Y_fod_full = _panel_fod(Y_eff_all; valid_rows=valid_eff)
            keep_tr = findall(s -> all(isfinite, @view Y_fod_full[s, :]) && all(isfinite, @view X_fod_full[s, :]),
                              axes(X_fod_full, 1))
            X_tr = X_fod_full[keep_tr, :]
        end
        if is_sys
            Y_lev_full = Y_eff_all[2:end, :]
            X_lev_full = X_full[2:end, :]
            keep_lev = findall(s -> all(isfinite, @view Y_lev_full[s, :]) && all(isfinite, @view X_lev_full[s, :]),
                               axes(Y_lev_full, 1))
            X_lev = X_lev_full[keep_lev, :]
            if has_const
                X_tr = hcat(X_tr, zeros(T, size(X_tr, 1), 1))
                X_lev = hcat(X_lev, ones(T, size(X_lev, 1), 1))
            end
            X_mod = vcat(X_tr, X_lev)
        else
            X_mod = X_tr
        end
        size(X_mod, 1) != size(Z_g, 1) && continue

        # Calendar time stamps for kept FD rows (t = p + 1 + s)
        ts_fd = Int[t_grid[p + 1 + s] for s in keep_fd]
        consec = BitVector([t_grid[p + 1 + s] - t_grid[p + s] == 1 for s in keep_fd])

        fd_es[g] = e_fd
        fd_dXs[g] = dX
        fd_ts[g] = ts_fd
        fd_consec[g] = consec
        Z_mods[g] = Z_g
        e_mods[g] = vec(E_g[:, 1])
        S_ZX .+= Z_g' * X_mod
        valid_g[g] = true
    end

    any(valid_g) || return (m1=T(NaN), p1=one(T), m2=T(NaN), p2=one(T))

    # Estimator linear projection H_est = (S_ZX' W S_ZX)^{-1} S_ZX' W = O_p(1/N)
    # Invariant to scalar rescaling of W (e.g. 1/N vs unscaled).
    H_est = robust_inv(S_ZX' * W * S_ZX; silent=true) * (S_ZX' * W)

    function m_stat(lag::Int)
        r = zero(T)
        T1 = zero(T)
        eX = zeros(T, 1, K)
        Zee = zeros(T, q)
        has_any = false
        g_we = Vector{T}()
        g_Ze = Vector{Vector{T}}()

        for g in 1:N
            valid_g[g] || continue
            e = fd_es[g]; dX = fd_dXs[g]; ts = fd_ts[g]; consec = fd_consec[g]
            Tc = length(e)
            Tc <= lag && continue
            w = zeros(T, Tc)
            any_pair = false
            @inbounds for s in (lag + 1):Tc
                # Require consecutive calendar differences and exact calendar separation == lag
                if consec[s] && consec[s - lag] && (ts[s] - ts[s - lag] == lag)
                    w[s] = e[s - lag]
                    any_pair = true
                end
            end
            any_pair || continue
            has_any = true
            we = dot(w, e)
            r += we
            T1 += we^2
            eX .+= w' * dX
            Ze = Z_mods[g]' * e_mods[g]
            Zee .+= Ze .* we
            push!(g_we, we)
            push!(g_Ze, Ze)
        end
        has_any || return (T(NaN), one(T))

        # Arellano-Bond (1991, eq. 8) / Roodman (2009, eq. 21):
        # vhat = T1 - 2 * eX * H_est * Zee + eX * V * eX'
        # Every term is O_p(N): eX = O_p(N), H_est = O_p(1/N), Zee = O_p(N), V = O_p(1/N).
        term2 = (eX * H_est * Zee)[1]
        term3 = (eX * V * eX')[1]
        vhat = T1 - 2 * term2 + term3
        if !(vhat > zero(T)) || !isfinite(vhat)
            # Influence-function squared sum Σ_i (w_i' e_i - eX H_est Z_i' e_mod_i)^2 >= 0
            eXH = eX * H_est
            v_if = zero(T)
            for idx in eachindex(g_we)
                psi = g_we[idx] - (eXH * g_Ze[idx])[1]
                v_if += psi^2
            end
            vhat = (v_if > zero(T) && isfinite(v_if)) ? v_if : T1
        end
        (vhat <= zero(T) || !isfinite(vhat)) && return (T(NaN), one(T))
        m = r / sqrt(vhat)
        (m, T(2 * ccdf(Normal(), abs(m))))
    end

    m1, pv1 = m_stat(1)
    m2, pv2 = m_stat(2)
    (m1=m1, p1=pv1, m2=m2, p2=pv2)
end

"""
    _pvar_ar_stats(pd, depvar, indepvars, beta, p, V) -> (m1, p1, m2, p2)

Internal: Arellano-Bond m-statistics (orders 1 and 2) from raw panel data and coefficient
vector `beta`. Uses properly unscaled `A_N = inv(Σ_i (Z_i' e_i)(Z_i' e_i)')` (without the
spurious `./ N` blowup), includes `indepvars` in `Z`, and respects calendar time gaps.
"""
function _pvar_ar_stats(pd::PanelData{T}, depvar::Symbol, indepvars::Vector{Symbol},
                        beta::AbstractVector{T}, p::Int, V::Matrix{T}) where {T}
    dep_idx = findfirst(==(String(depvar)), pd.varnames)
    dep_idx === nothing && throw(ArgumentError("Dependent variable $depvar not found"))
    exog_idx = Int[findfirst(==(String(v)), pd.varnames) for v in indepvars]
    any(isnothing, exog_idx) && throw(ArgumentError("Some exogenous variables not found"))
    N = ngroups(pd)
    K = length(beta)

    function m_stat(lag::Int)
        es = Vector{Vector{T}}(); dXs = Matrix{T}[]; Zs = Matrix{T}[]; ws = Vector{Vector{T}}()
        for g in 1:N
            gd = group_data(pd, g)
            Y_g = Matrix{T}(gd.data[:, [dep_idx]])
            size(Y_g, 1) <= p + 1 && continue
            Y_eff, X_lag = _panel_lag_levels(Y_g, p)
            X_full = isempty(exog_idx) ? X_lag :
                     hcat(X_lag, Matrix{T}(gd.data[(p+1):end, exog_idx]))
            dY = _panel_first_difference(Y_eff)
            dX_raw = _panel_first_difference(X_full)
            T_fd = size(dY, 1)
            dX = K > size(dX_raw, 2) ? hcat(dX_raw, zeros(T, T_fd, K - size(dX_raw, 2))) : dX_raw
            e = vec(dY) - dX * beta
            Z_endo = _build_instruments_fd(Y_g, p, 1)
            Z = isempty(exog_idx) ? Z_endo : hcat(Z_endo, dX_raw[:, (p+1):end])
            Tc = min(length(e), size(Z, 1))
            Tc <= lag && continue
            e = e[end-Tc+1:end]
            dXc = dX[end-Tc+1:end, :]
            Zc = Z[end-Tc+1:end, :]
            t_idx = gd.time_index
            w = zeros(T, Tc)
            any_pair = false
            @inbounds for s in (lag + 1):Tc
                t_cur = t_idx[p + 1 + s]
                t_prev = t_idx[p + s]
                t_lag_cur = t_idx[p + 1 + s - lag]
                t_lag_prev = t_idx[p + s - lag]
                if (t_cur - t_prev == 1) && (t_lag_cur - t_lag_prev == 1) && (t_cur - t_lag_cur == lag)
                    w[s] = e[s - lag]
                    any_pair = true
                end
            end
            any_pair || continue
            push!(es, e); push!(dXs, dXc); push!(Zs, Zc); push!(ws, w)
        end
        isempty(es) && return (T(NaN), one(T))

        max_mz = maximum(size(Z, 2) for Z in Zs)
        r = zero(T); T1 = zero(T); eX = zeros(T, 1, K)
        SXZ = zeros(T, K, max_mz); Zee = zeros(T, max_mz); AN = zeros(T, max_mz, max_mz)
        for i in eachindex(es)
            e = es[i]; dXc = dXs[i]; Zc = Zs[i]; w = ws[i]
            if size(Zc, 2) < max_mz
                Zc = hcat(Zc, zeros(T, size(Zc, 1), max_mz - size(Zc, 2)))
            end
            we = dot(w, e)
            r += we
            T1 += we^2
            eX .+= w' * dXc
            Ze = Zc' * e
            SXZ .+= dXc' * Zc
            Zee .+= Ze .* we
            AN .+= Ze * Ze'
        end
        # Unscaled AN = Σ_i (Z_i' e_i)(Z_i' e_i)' = O_p(N), so A_N = AN^{-1} = O_p(1/N)
        A_N = Matrix(robust_inv(Hermitian((AN + AN') / 2); silent=true))
        term2 = (eX * V * SXZ * A_N * Zee)[1]
        term3 = (eX * V * eX')[1]
        vhat = T1 - 2 * term2 + term3
        if !(vhat > zero(T)) || !isfinite(vhat)
            vhat = T1
        end
        (vhat <= zero(T) || !isfinite(vhat)) && return (T(NaN), one(T))
        m = r / sqrt(vhat)
        (m, T(2 * ccdf(Normal(), abs(m))))
    end

    m1, pv1 = m_stat(1)
    m2, pv2 = m_stat(2)
    (m1=m1, p1=pv1, m2=m2, p2=pv2)
end

"""
    ArellanoBondARTestResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest

Arellano–Bond (1991) serial-correlation test result for dynamic-panel GMM residuals.

# Fields
- `statistic::T` — asymptotically `N(0, 1)` m-statistic
- `pvalue::T` — two-sided p-value
- `order::Int` — tested autocorrelation order (`1` or `2`)
"""
struct ArellanoBondARTestResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest
    statistic::T
    pvalue::T
    order::Int
end

StatsAPI.pvalue(r::ArellanoBondARTestResult) = r.pvalue

function Base.show(io::IO, r::ArellanoBondARTestResult{T}) where {T}
    rows = Any[
        "Order"       string(r.order)
        "z-statistic" _fmt(r.statistic)
        "p-value"     _format_pvalue(r.pvalue)
    ]
    _pretty_table(io, rows; title="Arellano-Bond AR($(r.order)) Serial Correlation Test",
                  column_labels=["Statistic", "Value"], alignment=[:l, :r])
end

report(r::ArellanoBondARTestResult) = show(stdout, r)
report(io::IO, r::ArellanoBondARTestResult) = show(io, r)

"""
    test_arellano_bond_ar(m::PanelRegModel; order=2) -> ArellanoBondARTestResult

Arellano-Bond (1991) test for `order`-th order serial correlation in the
first-differenced residuals of a dynamic-panel GMM model (`:ab` or `:bb`).

Under a correctly specified dynamic panel with serially uncorrelated level errors,
first-differenced residuals exhibit negative AR(1) correlation while AR(2)
autocorrelation is zero.

# Arguments
- `m::PanelRegModel`: Dynamic-panel GMM model estimated with `:ab` or `:bb`

# Keyword Arguments
- `order::Int=2`: Serial correlation order to test (`1` or `2`)

# Returns
- `ArellanoBondARTestResult{T}`: Standard normal `m`-statistic, two-sided p-value, and tested `order`

# Throws
- `ArgumentError`: If `m` is not a dynamic-panel GMM model (`:ab`/`:bb`) or `order ∉ (1, 2)`

# References
- Arellano, M., & Bond, S. (1991). Some tests of specification for panel data:
  Monte Carlo evidence and an application to employment equations.
  *Review of Economic Studies*, 58(2), 277–297.
"""
function test_arellano_bond_ar(m::PanelRegModel{T}; order::Int=2) where {T}
    d = m.dynamic_diagnostics
    d === nothing && throw(ArgumentError(
        "test_arellano_bond_ar requires a dynamic-panel model (:ab/:bb); got :$(m.method)"))
    order == 1 && return ArellanoBondARTestResult{T}(T(d.ar1), T(d.ar1_p), 1)
    order == 2 && return ArellanoBondARTestResult{T}(T(d.ar2), T(d.ar2_p), 2)
    throw(ArgumentError("order must be 1 or 2; got $order"))
end

"""
    test_arellano_bond_ar(m::PVARModel; order=2) -> ArellanoBondARTestResult

Arellano–Bond (1991) serial-correlation test for first-differenced residuals of a
GMM-estimated Panel VAR (`:fd_gmm` or `:system_gmm`), respecting interior calendar gaps
and surviving active group alignment.
"""
function test_arellano_bond_ar(m::PVARModel{T}; order::Int=2) where {T}
    m.method in (:fd_gmm, :system_gmm) || throw(ArgumentError(
        "test_arellano_bond_ar requires a GMM-estimated PVARModel (:fd_gmm/:system_gmm); got :$(m.method)"))
    order in (1, 2) || throw(ArgumentError("order must be 1 or 2; got $order"))
    st = _pvar_ar_stats(m)
    order == 1 && return ArellanoBondARTestResult{T}(T(st.m1), T(st.p1), 1)
    return ArellanoBondARTestResult{T}(T(st.m2), T(st.p2), 2)
end
