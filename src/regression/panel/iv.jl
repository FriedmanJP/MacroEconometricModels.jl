# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Panel instrumental-variables estimation: FE-IV, RE-IV (EC2SLS),
FD-IV, and Hausman-Taylor (1981).
"""


# =============================================================================
# Panel First-Stage F-statistic
# =============================================================================

"""
    _panel_first_stage_f(X_endog, Z; n_incl=0) -> T

Minimum EXCLUDED-instrument partial first-stage F across the endogenous columns, on the
transformed (demeaned/differenced/quasi-demeaned) panel data. For each x_j, partial out the
`n_incl` leading included-structural instrument columns W = Z[:, 1:n_incl] and test the joint
significance of the remaining excluded instruments:
    F_j = ((SSR_restricted − SSR_unrestricted) / q) / (SSR_unrestricted / (n − m)),
q = m − n_incl. The previous formula used TSS-about-the-mean with q = m (the overall F of all
instruments), which mechanically inflated as the included controls predicted x_j.
On EC2SLS / Hausman-Taylor instrument sets this is a heuristic (`n_incl` counts leading
included columns; the transformed sets are not cleanly partitioned).
"""
function _panel_first_stage_f(X_endog::Matrix{T}, Z::Matrix{T};
                              n_incl::Int=0, df_absorb::Int=0) where {T<:AbstractFloat}
    n, m = size(Z)
    k_endog = size(X_endog, 2)
    k_endog == 0 && return T(Inf)
    n_incl = clamp(n_incl, 0, m - 1)
    q = m - n_incl
    df2 = n - m - df_absorb
    (q <= 0 || df2 <= 0) && return T(NaN)

    ZtZinv = robust_inv(Z' * Z)
    W = n_incl > 0 ? Z[:, 1:n_incl] : Z[:, 1:0]
    WtWinv = n_incl > 0 ? robust_inv(W' * W) : zeros(T, 0, 0)
    f_min = T(Inf)
    for j in 1:k_endog
        x_j = X_endog[:, j]
        # Unrestricted: x_j on ALL instruments Z
        resid_u = x_j .- Z * (ZtZinv * (Z' * x_j))
        ssr_u = dot(resid_u, resid_u)
        # Restricted: x_j on the leading included-exogenous columns W
        ssr_r = if n_incl > 0
            r = x_j .- W * (WtWinv * (W' * x_j)); dot(r, r)
        else
            dot(x_j, x_j)
        end
        f_j = ((ssr_r - ssr_u) / T(q)) / (ssr_u / T(df2))
        f_min = min(f_min, f_j)
    end
    f_min
end

# =============================================================================
# Panel weak-instrument diagnostics (reuse cross-section helpers on transformed data)
# =============================================================================

"""
    _panel_weak_iv_diagnostics(X, Z, endogenous; cov_type=:cluster, df_absorb=0) -> (cd, kp, sy)

Cragg-Donald F, Kleibergen-Paap rk Wald F, and Stock-Yogo 10% critical value evaluated
on the *already transformed* panel design (`X`, `Z` demeaned / differenced / quasi-demeaned).
`endogenous` indexes the endogenous columns of `X`. `df_absorb` is the number of fixed
effects the transformation removed from the design and is subtracted from the F denominator
degrees of freedom (`xtivreg2, fe`). Returns `(nothing, nothing, nothing)` on failure /
underidentification.
"""
function _panel_weak_iv_diagnostics(X::Matrix{T}, Z::Matrix{T}, endogenous::Vector{Int};
                                    cov_type::Symbol=:cluster,
                                    df_absorb::Int=0) where {T<:AbstractFloat}
    isempty(endogenous) && return (nothing, nothing, nothing)
    cd = try
        v = _cragg_donald_f(X, Z, endogenous; df_absorb=df_absorb)
        isfinite(v) ? v : nothing
    catch _err
        (_is_numerical_fallback_error(_err) || _err isa ArgumentError) || rethrow(_err)
        nothing
    end
    # kp_cov selects the small-sample factor only: the KP meat is heteroskedasticity-robust
    # in every branch — a cluster-robust rk statistic is not implemented, so under
    # cov_type=:cluster the reported KP F ignores within-entity dependence.
    kp_cov = cov_type == :ols ? :hc0 : :hc1
    kp = try
        v = _kleibergen_paap_f(X, Z, endogenous; cov_type=kp_cov, df_absorb=df_absorb)
        isfinite(v) ? v : nothing
    catch _err
        (_is_numerical_fallback_error(_err) || _err isa ArgumentError) || rethrow(_err)
        nothing
    end
    q = size(Z, 2) - (size(X, 2) - length(endogenous))
    sy = try
        let cv = _stock_yogo_cv(length(endogenous), q)
            cv === nothing ? nothing : T(cv)
        end
    catch _err
        (_is_numerical_fallback_error(_err) || _err isa ArgumentError) || rethrow(_err)
        nothing
    end
    (cd, kp, sy)
end

function _warn_weak_panel_iv(fs_f::T, model::Symbol) where {T<:AbstractFloat}
    if isfinite(fs_f) && fs_f < T(10)
        @warn "estimate_xtiv ($model): weak instruments detected (first-stage F = $(round(fs_f, digits=2)) < 10; Staiger & Stock 1997 / Stock & Yogo 2005). 2SLS estimates may be biased and standard errors unreliable."
    end
    return nothing
end

# =============================================================================
# Panel Sargan-Hansen Test
# =============================================================================

"""
    _panel_sargan_test(resid, Z, k_regressors, cov_type, groups) -> (stat, pval) or (nothing, nothing)

Overidentification test for panel IV. Under `cov_type=:ols` this is the classical
homoskedastic Sargan statistic `J = e'P_Z e / σ̂²`; under `:cluster`/`:twoway`/
`:driscoll_kraay` it is the entity-clustered Hansen J `J = g' Ω̂⁻¹ g` with `g = Z'e` and
`Ω̂ = Σ_g s_g s_g'`, `s_g = Z_g'e_g` — consistent under within-entity dependence/
heteroskedasticity. `resid`/`Z` must be the SAME transformed objects (demeaned for FE,
differenced for FD, quasi-demeaned for RE/HT) that produced the 2SLS β, and `groups` the
matching entity index (differenced-panel groups for FD). A fully two-way / DK-HAC overid
statistic is out of scope: `:twoway`/`:driscoll_kraay` reuse the entity-cluster meat.
"""
function _panel_sargan_test(resid::Vector{T}, Z::Matrix{T},
                            k_regressors::Int, cov_type::Symbol,
                            groups::AbstractVector{Int};
                            y::Union{Nothing,Vector{T}}=nothing,
                            X::Union{Nothing,Matrix{T}}=nothing) where {T<:AbstractFloat}
    n, m = size(Z)
    dof_sargan = m - k_regressors
    dof_sargan <= 0 && return (nothing, nothing)

    j_stat = if cov_type == :ols
        ZtZinv = robust_inv(Z' * Z)
        P_Z_e = Z * (ZtZinv * (Z' * resid))
        sigma2 = max(dot(resid, resid) / T(n), T(1e-300))
        dot(resid, P_Z_e) / sigma2
    else
        # Clustered-by-entity optimal 2-step Hansen J (Hansen 1982; Baum-Schaffer-Stillman 2003):
        # build cluster moment covariance S = Σ_g (Z_g' e_g)(Z_g' e_g)' from 2SLS residuals,
        # re-estimate β_GMM2S = argmin_β (y - Xβ)' Z S^{-1} Z' (y - Xβ), and evaluate
        # J(β_GMM2S) = g(β_GMM2S)' S^{-1} g(β_GMM2S) ~ χ²(m - k).
        S = zeros(T, m, m)
        gmap = _group_index_map(groups)
        for idx in values(gmap)
            s_g = @view(Z[idx, :])' * @view(resid[idx])
            S .+= s_g * s_g'
        end
        W = Matrix{T}(robust_inv(Hermitian((S + S') / 2)))
        e_eval = if y !== nothing && X !== nothing
            ZtX = Z' * X
            Zty = Z' * y
            beta_gmm = robust_inv(ZtX' * W * ZtX) * (ZtX' * (W * Zty))
            y .- X * beta_gmm
        else
            resid
        end
        g = Z' * e_eval
        dot(g, W * g)
    end

    j_pval = T(ccdf(Chisq(dof_sargan), max(j_stat, zero(T))))
    (j_stat, j_pval)
end

# =============================================================================
# 2SLS Core
# =============================================================================

"""
    _tsls(y, X, Z) -> (beta, XhXinv, resid, fitted, X_hat)

Core 2SLS: project X onto Z-space, then regress y on projected X.
Returns coefficients, bread matrix, residuals from original X, fitted, and X_hat.
"""
function _tsls(y::Vector{T}, X::Matrix{T}, Z::Matrix{T}) where {T<:AbstractFloat}
    ZtZinv = robust_inv(Z' * Z)
    X_hat = Z * (ZtZinv * (Z' * X))

    XhX = X_hat' * X
    XhXinv = robust_inv(XhX)
    beta = XhXinv * (X_hat' * y)

    fitted = X * beta
    resid = y .- fitted

    (beta, XhXinv, resid, fitted, X_hat)
end

# =============================================================================
# FE-IV Estimation
# =============================================================================

function _estimate_fe_iv(pd::PanelData{T}, y::Vector{T}, X_exog::Matrix{T},
                         X_endog::Matrix{T}, Z_excl::Matrix{T},
                         groups::Vector{Int}, time_ids::Vector{Int},
                         unique_groups::Vector{Int},
                         N::Int, n::Int, exog_names::Vector{Symbol},
                         endog_names::Vector{Symbol},
                         instrument_names::Vector{Symbol},
                         cov_type::Symbol; depvar_name::String="y",
                         collinearity::Symbol=:omit) where {T}
    # Combine exogenous + endogenous into full X, and exogenous + excluded instruments into Z
    if size(X_exog, 2) > 0
        X_exog_dm_chk, _ = _within_demean_matrix(X_exog, groups, unique_groups)
        km_w, _, _ = _resolve_collinearity(X_exog_dm_chk, String.(exog_names), collinearity;
                                           caller="estimate_panel_iv")
        if !all(km_w)
            kw = findall(km_w)
            X_exog = X_exog[:, kw]
            exog_names = exog_names[kw]
        end
    end
    X_full = hcat(X_exog, X_endog)
    Z_full = hcat(X_exog, Z_excl)
    k = size(X_full, 2)
    m_inst = size(Z_full, 2)
    n > N + m_inst || throw(ArgumentError(
        "estimate_panel_iv (:fe): need n > N + n_instruments (n=$n, N=$N, m=$m_inst)"))

    # Within-demean everything
    y_dm, _ = _within_demean(y, groups, unique_groups)
    X_dm, _ = _within_demean_matrix(X_full, groups, unique_groups)
    Z_dm, _ = _within_demean_matrix(Z_full, groups, unique_groups)

    # Also demean just endogenous part for first-stage F
    X_endog_dm, _ = _within_demean_matrix(X_endog, groups, unique_groups)
    X_exog_dm = X_dm[:, 1:size(X_exog, 2)]

    # Strict rank condition check (#980)
    _check_iv_rank(X_exog_dm, X_endog_dm, Z_dm; caller="estimate_xtiv")

    # 2SLS on demeaned data (no intercept)
    beta, XhXinv, resid_dm, _, X_hat = _tsls(y_dm, X_dm, Z_dm)

    # First-stage F on demeaned endogenous (subtract N absorbed entity FEs from df2, RP-H1)
    first_stage_f = _panel_first_stage_f(X_endog_dm, Z_dm; n_incl=size(X_exog, 2),
                                         df_absorb=length(unique_groups))
    endog_idx = collect(size(X_exog, 2)+1:k)
    # Within-demeaning estimates one mean per unit, so N unit effects are absorbed.
    cd_f, kp_f, sy_cv = _panel_weak_iv_diagnostics(X_dm, Z_dm, endog_idx; cov_type=cov_type,
                                                   df_absorb=length(unique_groups))

    # Sargan / 2-step efficient clustered Hansen J test (RP-H8)
    sargan_s, sargan_p = _panel_sargan_test(resid_dm, Z_dm, k, cov_type, groups;
                                            y=y_dm, X=X_dm)

    # Fitted and residuals on original scale
    # Recover group effects: alpha_i = y_bar_i - x_bar_i' * beta
    _, y_gm = _within_demean(y, groups, unique_groups)
    _, X_gm = _within_demean_matrix(X_full, groups, unique_groups)

    fitted_full = zeros(T, n)
    resid_full = zeros(T, n)
    for i in 1:n
        g = groups[i]
        g_idx = searchsortedfirst(unique_groups, g)
        alpha_i = y_gm[g] - dot(X_gm[g], beta)
        fitted_full[i] = dot(@view(X_full[i, :]), beta) + alpha_i
        resid_full[i] = y[i] - fitted_full[i]
    end

    # R-squared variants. Between/overall use the regressor prediction X·β̂, excluding the
    # entity fixed effect α_i (standard fixed/between-effects convention) so between-R² is not trivially 1. (B3/T172)
    xb = X_full * beta
    r2_within, r2_between, r2_overall = _panel_r2(y, fitted_full, groups, unique_groups; xb=xb)

    # Variance components
    dof_fe = max(n - N - k, 1)
    ssr_dm = dot(resid_dm, resid_dm)
    sigma_e2 = ssr_dm / T(dof_fe)
    sigma_e = sqrt(sigma_e2)

    # sigma_u from group effects
    group_effects = zeros(T, N)
    for (j, g) in enumerate(unique_groups)
        group_effects[j] = y_gm[g] - dot(X_gm[g], beta)
    end
    sigma_u2 = var(group_effects; corrected=true)
    sigma_u = sqrt(max(sigma_u2, zero(T)))
    total_var = sigma_u2 + sigma_e2
    rho = total_var > zero(T) ? sigma_u2 / total_var : zero(T)

    # Covariance matrix — use projected X_hat for bread; entity FE is nested in entity
    # clusters (0) but NOT in time / (entity, time) / OLS (N) (B4).
    vcov_mat = _panel_vcov(X_hat, resid_dm, XhXinv, groups, time_ids, cov_type;
                           n_absorbed=0, n_absorbed_time=N,
                           n_absorbed_inter=N, n_absorbed_ols=N)

    # Variable names
    vn = vcat([String(v) for v in exog_names], [String(v) for v in endog_names])
    en = [String(v) for v in endog_names]
    in_ = [String(v) for v in instrument_names]

    PanelIVModel{T}(
        beta, vcov_mat, resid_full, fitted_full, y, X_full, Z_full,
        r2_within, r2_between, r2_overall,
        sigma_u, sigma_e, rho,
        first_stage_f, sargan_s, sargan_p,
        cd_f, kp_f, sy_cv,
        vn, en, in_,
        :fe_iv, cov_type, n, N, pd, depvar_name
    )
end

# =============================================================================
# FD-IV Estimation
# =============================================================================

function _estimate_fd_iv(pd::PanelData{T}, y::Vector{T}, X_exog::Matrix{T},
                         X_endog::Matrix{T}, Z_excl::Matrix{T},
                         groups::Vector{Int}, time_ids::Vector{Int},
                         unique_groups::Vector{Int},
                         N::Int, n::Int, exog_names::Vector{Symbol},
                         endog_names::Vector{Symbol},
                         instrument_names::Vector{Symbol},
                         cov_type::Symbol; depvar_name::String="y",
                         collinearity::Symbol=:omit) where {T}
    X_full = hcat(X_exog, X_endog)
    Z_full = hcat(X_exog, Z_excl)
    k_exog = size(X_exog, 2)
    k_endog = size(X_endog, 2)
    k = size(X_full, 2)
    m_excl = size(Z_excl, 2)

    # First-difference all variables within each group
    dy_list = Vector{T}()
    dX_list = Vector{Vector{T}}()
    dZ_list = Vector{Vector{T}}()
    dX_endog_list = Vector{Vector{T}}()
    dgroups = Int[]
    dtimes = Int[]

    gmap = _group_index_map(groups)
    dt = _panel_time_step(sort(unique(time_ids)))
    for g in unique_groups
        idx = gmap[g]
        t_g = time_ids[idx]
        perm = sortperm(t_g)
        idx_sorted = idx[perm]
        t_sorted = t_g[perm]

        for j in 2:length(idx_sorted)
            if t_sorted[j] == t_sorted[j-1] + dt
                push!(dy_list, y[idx_sorted[j]] - y[idx_sorted[j-1]])
                dx = Vector{T}(undef, k)
                for p in 1:k
                    dx[p] = X_full[idx_sorted[j], p] - X_full[idx_sorted[j-1], p]
                end
                push!(dX_list, dx)

                dz = Vector{T}(undef, size(Z_full, 2))
                for p in 1:size(Z_full, 2)
                    dz[p] = Z_full[idx_sorted[j], p] - Z_full[idx_sorted[j-1], p]
                end
                push!(dZ_list, dz)

                dx_e = Vector{T}(undef, k_endog)
                for p in 1:k_endog
                    dx_e[p] = X_endog[idx_sorted[j], p] - X_endog[idx_sorted[j-1], p]
                end
                push!(dX_endog_list, dx_e)

                push!(dgroups, g)
                push!(dtimes, t_sorted[j])
            end
        end
    end

    n_fd = length(dy_list)
    m_inst = size(Z_full, 2)
    n_fd > m_inst + 1 || throw(ArgumentError(
        "Too few observations after first differencing (n_fd=$n_fd, n_instruments=$m_inst + intercept)"))

    dy = Vector{T}(dy_list)
    dX = zeros(T, n_fd, k)
    dZ = zeros(T, n_fd, size(Z_full, 2))
    dX_endog = zeros(T, n_fd, k_endog)
    for i in 1:n_fd
        dX[i, :] .= dX_list[i]
        dZ[i, :] .= dZ_list[i]
        dX_endog[i, :] .= dX_endog_list[i]
    end

    # Add intercept to differenced data & resolve exogenous collinearity (#1181)
    if k_exog > 0
        dX_chk = hcat(ones(T, n_fd), dX[:, 1:k_exog])
        km_w, _, _ = _resolve_collinearity(dX_chk, vcat(["(Intercept)"], String.(exog_names)),
                                           collinearity; caller="estimate_panel_iv")
        if !all(km_w[2:end])
            kw = findall(km_w[2:end])
            exog_names = exog_names[kw]
            keep_x = vcat(kw, collect((k_exog + 1):k))
            keep_z = vcat(kw, collect((k_exog + 1):size(dZ, 2)))
            dX = dX[:, keep_x]
            dZ = dZ[:, keep_z]
            k_exog = length(kw)
            k = size(dX, 2)
        end
    end
    dX_c = hcat(ones(T, n_fd), dX)
    dZ_c = hcat(ones(T, n_fd), dZ)
    k_full = k + 1

    # Strict rank condition check (#980)
    dX_exog_c = hcat(ones(T, n_fd), dX[:, 1:k_exog])
    _check_iv_rank(dX_exog_c, dX_endog, dZ_c; caller="estimate_xtiv")

    # 2SLS
    beta_full, XhXinv, resid_fd, fitted_fd, X_hat = _tsls(dy, dX_c, dZ_c)
    beta = beta_full[2:end]

    # First-stage F on differenced endogenous
    # dZ_c leads with an intercept then differenced included exogenous.
    first_stage_f = _panel_first_stage_f(dX_endog, dZ_c; n_incl=1 + k_exog)
    # dX_c = [1 | dX_exog | dX_endog]; endogenous cols start after intercept+exog
    endog_idx_fd = collect(2 + k_exog:size(dX_c, 2))
    # Differencing removes the unit effects without estimating them; the one parameter the
    # transformed design does spend (the constant) is an explicit column, so df_absorb = 0.
    cd_f, kp_f, sy_cv = _panel_weak_iv_diagnostics(dX_c, dZ_c, endog_idx_fd; cov_type=cov_type)

    # Sargan / 2-step efficient clustered Hansen J test (RP-H8)
    sargan_s, sargan_p = _panel_sargan_test(resid_fd, dZ_c, k_full, cov_type, dgroups;
                                            y=dy, X=dX_c)

    # Vcov — extract slope portion
    vcov_full = _panel_vcov(X_hat, resid_fd, XhXinv, dgroups, dtimes, cov_type)
    vcov_mat = vcov_full[2:end, 2:end]

    # R-squared
    tss = dot(dy .- mean(dy), dy .- mean(dy))
    tss = max(tss, T(1e-300))
    ssr = dot(resid_fd, resid_fd)
    r2_within = one(T) - ssr / tss
    r2_between = zero(T)
    r2_overall = r2_within

    # Variance
    sigma_e2 = ssr / T(max(n_fd - k_full, 1))
    sigma_e = sqrt(sigma_e2)

    N_fd = length(unique(dgroups))
    vn = vcat([String(v) for v in exog_names], [String(v) for v in endog_names])
    en = [String(v) for v in endog_names]
    in_ = [String(v) for v in instrument_names]

    PanelIVModel{T}(
        beta, vcov_mat, resid_fd, fitted_fd, dy, dX, dZ,
        r2_within, r2_between, r2_overall,
        zero(T), sigma_e, zero(T),
        first_stage_f, sargan_s, sargan_p,
        cd_f, kp_f, sy_cv,
        vn, en, in_,
        :fd_iv, cov_type, n_fd, N_fd, pd, depvar_name
    )
end

# =============================================================================
# RE-IV / EC2SLS Estimation
# =============================================================================

function _estimate_re_iv(pd::PanelData{T}, y::Vector{T}, X_exog::Matrix{T},
                         X_endog::Matrix{T}, Z_excl::Matrix{T},
                         groups::Vector{Int}, time_ids::Vector{Int},
                         unique_groups::Vector{Int},
                         N::Int, n::Int, exog_names::Vector{Symbol},
                         endog_names::Vector{Symbol},
                         instrument_names::Vector{Symbol},
                         cov_type::Symbol; depvar_name::String="y",
                         collinearity::Symbol=:omit) where {T}
    if size(X_exog, 2) > 0
        km_w, _, _ = _resolve_collinearity(hcat(ones(T, n), X_exog),
                                           vcat(["(Intercept)"], String.(exog_names)),
                                           collinearity; caller="estimate_panel_iv")
        if !all(km_w[2:end])
            kw = findall(km_w[2:end])
            X_exog = X_exog[:, kw]
            exog_names = exog_names[kw]
        end
    end
    X_full = hcat(X_exog, X_endog)
    Z_full = hcat(X_exog, Z_excl)
    k = size(X_full, 2)
    n > N || throw(ArgumentError(
        "estimate_panel_iv (:re): need n > N to identify within variance (n=$n, N=$N)"))
    N > k + 1 || throw(ArgumentError(
        "estimate_panel_iv (:re): need N > k + 1 groups for between-2SLS (N=$N, k=$k)"))

    # Step 1: Run FE-IV internally on time-varying columns to get sigma_e^2
    # (filtering out zero-within-variance columns so time-invariant controls are supported)
    y_dm, y_gm = _within_demean(y, groups, unique_groups)
    X_dm, X_gm = _within_demean_matrix(X_full, groups, unique_groups)
    Z_dm, Z_gm = _within_demean_matrix(Z_full, groups, unique_groups)
    tv_x = [p for p in 1:k if norm(@view X_dm[:, p]) > T(1e-12) * max(norm(@view X_full[:, p]), one(T))]
    tv_z = [p for p in 1:size(Z_full, 2) if norm(@view Z_dm[:, p]) > T(1e-12) * max(norm(@view Z_full[:, p]), one(T))]
    if !isempty(tv_x) && length(tv_z) >= length(tv_x)
        _, _, resid_fe, _, _ = _tsls(y_dm, X_dm[:, tv_x], Z_dm[:, tv_z])
        dof_fe = max(n - N - length(tv_x), 1)
    else
        resid_fe = y_dm
        dof_fe = max(n - N, 1)
    end
    ssr_fe = dot(resid_fe, resid_fe)
    sigma_e2 = ssr_fe / T(dof_fe)

    # Step 2: Consistent Between-2SLS for sigma_between^2 (Baltagi 1981 / 2021 §7.1.2, RP-H8)
    gmap = _group_index_map(groups)
    y_bar_n = zeros(T, N)
    X_bar_n = zeros(T, N, k)
    Z_bar_n = zeros(T, N, size(Z_full, 2))
    for (j, g) in enumerate(unique_groups)
        idx = gmap[g]
        y_bar_n[j] = mean(@view y[idx])
        X_bar_n[j, :] .= vec(mean(@view(X_full[idx, :]); dims=1))
        Z_bar_n[j, :] .= vec(mean(@view(Z_full[idx, :]); dims=1))
    end
    X_b_c = hcat(ones(T, N), X_bar_n)
    Z_b_c = hcat(ones(T, N), Z_bar_n)
    _, _, resid_b, _, _ = _tsls(y_bar_n, X_b_c, Z_b_c)
    sigma2_between = dot(resid_b, resid_b) / T(max(N - k - 1, 1))

    # Step 3: Swamy-Arora variance components
    T_i = zeros(T, N)
    for (j, g) in enumerate(unique_groups)
        T_i[j] = T(length(gmap[g]))
    end
    T_bar_harmonic = T(N) / sum(one(T) ./ T_i)
    sigma_u2 = max(sigma2_between - sigma_e2 / T_bar_harmonic, zero(T))

    # Step 4: Compute theta per group
    theta_vec = zeros(T, N)
    for j in 1:N
        denom = T_i[j] * sigma_u2 + sigma_e2
        if denom > zero(T)
            theta_vec[j] = one(T) - sqrt(sigma_e2 / denom)
        end
    end

    # Step 5: Quasi-demean y, X, Z, AND intercept column c_qd = (1 - θ_i) (RP-C1)
    y_qd = copy(y)
    X_qd = copy(X_full)
    Z_qd = copy(Z_full)
    c_qd = Vector{T}(undef, n)
    Z_bar_qd_full = zeros(T, n, size(Z_full, 2))
    for (j, g) in enumerate(unique_groups)
        idx = gmap[g]
        th = theta_vec[j]
        one_m_th = one(T) - th
        ym = y_gm[g]
        xm = X_gm[g]
        zm = Z_gm[g]
        for i in idx
            c_qd[i] = one_m_th
            y_qd[i] = y[i] - th * ym
            for p in 1:k
                X_qd[i, p] = X_full[i, p] - th * xm[p]
            end
            for p in 1:size(Z_full, 2)
                Z_qd[i, p] = Z_full[i, p] - th * zm[p]
                Z_bar_qd_full[i, p] = one_m_th * zm[p]
            end
        end
    end

    # EC2SLS instruments: [c_qd, Z_qd, Z_bar_qd_tv] (only time-varying Z cols added as
    # between instruments so time-invariant columns are never duplicated/collinear)
    Z_ec2sls_c = isempty(tv_z) ? hcat(c_qd, Z_qd) : hcat(c_qd, Z_qd, Z_bar_qd_full[:, tv_z])
    X_qd_c = hcat(c_qd, X_qd)
    k_full = k + 1
    n > size(Z_ec2sls_c, 2) || throw(ArgumentError(
        "estimate_panel_iv (:re): need n > n_instruments (n=$n, m=$(size(Z_ec2sls_c, 2)))"))

    # Strict rank condition check on user-supplied G2SLS instruments [c_qd, Z_qd] (#980):
    # supports time-invariant X_exog while ensuring excluded instruments Z_excl actually identify X_endog.
    k_exog = size(X_exog, 2)
    _check_iv_rank(X_qd_c[:, 1:(1 + k_exog)], X_qd_c[:, (2 + k_exog):k_full], hcat(c_qd, Z_qd);
                   caller="estimate_xtiv")

    # 2SLS
    beta_full, XhXinv, resid_qd, _, X_hat = _tsls(y_qd, X_qd_c, Z_ec2sls_c)
    beta = beta_full[2:end]

    # Original-scale residuals (beta_full[1] is directly α̂ on original scale!)
    fitted_full = X_full * beta .+ beta_full[1]
    resid_full = y .- fitted_full

    # First-stage F on quasi-demeaned endogenous
    X_endog_qd = X_qd[:, (k_exog + 1):k]
    first_stage_f = _panel_first_stage_f(X_endog_qd, Z_ec2sls_c; n_incl=1 + k_exog)
    endog_idx_re = collect((2 + k_exog):k_full)
    cd_f, kp_f, sy_cv = _panel_weak_iv_diagnostics(X_qd_c, Z_ec2sls_c, endog_idx_re; cov_type=cov_type)

    # Sargan / 2-step efficient clustered Hansen J test (RP-H8)
    sargan_s, sargan_p = _panel_sargan_test(resid_qd, Z_ec2sls_c, k_full, cov_type, groups;
                                            y=y_qd, X=X_qd_c)

    # R-squared
    r2_within, r2_between, r2_overall = _panel_r2(y, fitted_full, groups, unique_groups)

    # Variance components
    sigma_e = sqrt(sigma_e2)
    sigma_u = sqrt(sigma_u2)
    total_var = sigma_u2 + sigma_e2
    rho = total_var > zero(T) ? sigma_u2 / total_var : zero(T)

    # Vcov — drop intercept
    vcov_full = _panel_vcov(X_hat, resid_qd, XhXinv, groups, time_ids, cov_type)
    vcov_mat = vcov_full[2:end, 2:end]

    vn = vcat([String(v) for v in exog_names], [String(v) for v in endog_names])
    en = [String(v) for v in endog_names]
    in_ = [String(v) for v in instrument_names]

    PanelIVModel{T}(
        beta, vcov_mat, resid_full, fitted_full, y, X_full, Z_full,
        r2_within, r2_between, r2_overall,
        sigma_u, sigma_e, rho,
        first_stage_f, sargan_s, sargan_p,
        cd_f, kp_f, sy_cv,
        vn, en, in_,
        :re_iv, cov_type, n, N, pd, depvar_name
    )
end

# =============================================================================
# Hausman-Taylor Estimation
# =============================================================================

function _estimate_hausman_taylor(pd::PanelData{T}, y::Vector{T},
                                   X_tv_exog::Matrix{T}, X_tv_endog::Matrix{T},
                                   X_ti_exog::Matrix{T}, X_ti_endog::Matrix{T},
                                   groups::Vector{Int}, time_ids::Vector{Int},
                                   unique_groups::Vector{Int},
                                   N::Int, n::Int,
                                   tv_exog_names::Vector{Symbol},
                                   tv_endog_names::Vector{Symbol},
                                   ti_exog_names::Vector{Symbol},
                                   ti_endog_names::Vector{Symbol},
                                   cov_type::Symbol; depvar_name::String="y",
                                   collinearity::Symbol=:omit) where {T}
    k_tv_exog = size(X_tv_exog, 2)
    k_ti_exog = size(X_ti_exog, 2)
    if k_tv_exog + k_ti_exog > 0
        km_w, _, _ = _resolve_collinearity(
            hcat(ones(T, n), X_tv_exog, X_ti_exog),
            vcat(["(Intercept)"], String.(tv_exog_names), String.(ti_exog_names)),
            collinearity; caller="estimate_panel_iv")
        if !all(km_w[2:end])
            kw_tv = findall(km_w[2:(1 + k_tv_exog)])
            kw_ti = findall(km_w[(2 + k_tv_exog):(1 + k_tv_exog + k_ti_exog)])
            X_tv_exog = X_tv_exog[:, kw_tv]
            tv_exog_names = tv_exog_names[kw_tv]
            X_ti_exog = X_ti_exog[:, kw_ti]
            ti_exog_names = ti_exog_names[kw_ti]
            k_tv_exog = length(kw_tv)
            k_ti_exog = length(kw_ti)
            k_tv_exog >= size(X_ti_endog, 2) || throw(ArgumentError(
                "Hausman-Taylor order condition violated after omitting collinear exogenous variables: " *
                "need k1 >= g2 (k1=$k_tv_exog, g2=$(size(X_ti_endog, 2)))."))
        end
    end
    k_tv_endog = size(X_tv_endog, 2)
    k_ti_endog = size(X_ti_endog, 2)

    # Full X: [tv_exog, tv_endog, ti_exog, ti_endog]
    X_tv = hcat(X_tv_exog, X_tv_endog)
    X_ti = hcat(X_ti_exog, X_ti_endog)
    X_full = hcat(X_tv, X_ti)
    k_tv = k_tv_exog + k_tv_endog
    k_ti = k_ti_exog + k_ti_endog
    k = k_tv + k_ti
    n > N + k_tv || throw(ArgumentError(
        "estimate_panel_iv (:hausman_taylor): need n > N + k_tv (n=$n, N=$N, k_tv=$k_tv)"))
    N > k_ti + 1 || throw(ArgumentError(
        "estimate_panel_iv (:hausman_taylor): need N > k_ti + 1 groups (N=$N, k_ti=$k_ti)"))

    # ---- Step 1: Within estimation for sigma_e^2 ----
    y_dm, y_gm = _within_demean(y, groups, unique_groups)
    X_tv_dm, _ = _within_demean_matrix(X_tv, groups, unique_groups)

    XtX_w = X_tv_dm' * X_tv_dm
    XtXinv_w = robust_inv(XtX_w)
    delta_w = XtXinv_w * (X_tv_dm' * y_dm)
    resid_w = y_dm .- X_tv_dm * delta_w
    ssr_w = dot(resid_w, resid_w)
    dof_w = max(n - N - k_tv, 1)
    sigma_e2 = ssr_w / T(dof_w)

    # ---- Step 2: Estimate sigma_u^2 ----
    # From within residuals, compute sigma_u^2 via between variation
    # Use full residuals from within step: d_i = y_bar_i - x_tv_bar_i' * delta_w
    gmap = _group_index_map(groups)
    T_i = zeros(T, N)
    for (j, g) in enumerate(unique_groups)
        T_i[j] = T(length(gmap[g]))
    end
    T_bar_harmonic = T(N) / sum(one(T) ./ T_i)

    # Validate time-invariance of X_ti within every group (M-7)
    if k_ti > 0
        ti_all_names = vcat(ti_exog_names, ti_endog_names)
        for p in 1:k_ti
            col_scale = max(maximum(abs, @view X_ti[:, p]), one(T))
            for g in unique_groups
                idx = gmap[g]
                c_lo, c_hi = extrema(@view X_ti[idx, p])
                if (c_hi - c_lo) > T(1e-6) * col_scale
                    throw(ArgumentError(
                        "Hausman-Taylor: variable :$(ti_all_names[p]) is not time-invariant within group $g (spread=$(c_hi - c_lo))."))
                end
            end
        end
    end

    # Group mean residuals from the within estimator
    d_bar = zeros(T, N)
    for (j, g) in enumerate(unique_groups)
        idx = gmap[g]
        d_bar[j] = mean(@view y[idx]) - dot(vec(mean(@view(X_tv[idx, :]); dims=1)), delta_w)
    end

    # d_bar_i = intercept + X_ti_i' * gamma + alpha_i + e_bar_i
    # Var(d_bar_i) = sigma_u^2 + sigma_e^2 / T_i
    # Use IV on group means: d_bar = const + X_ti * gamma, instruments = [ti_exog, tv_exog_bar]
    X_ti_bar = zeros(T, N, k_ti)
    X_tv_exog_bar = zeros(T, N, k_tv_exog)
    for (j, g) in enumerate(unique_groups)
        idx = gmap[g]
        if k_ti > 0
            X_ti_bar[j, :] .= vec(mean(@view(X_ti[idx, :]); dims=1))
        end
        if k_tv_exog > 0
            X_tv_exog_bar[j, :] .= vec(mean(@view(X_tv_exog[idx, :]); dims=1))
        end
    end

    X_b = hcat(ones(T, N), X_ti_bar)
    Z_b = hcat(ones(T, N), X_ti_bar[:, 1:k_ti_exog], X_tv_exog_bar)

    ZtZinv_b = robust_inv(Z_b' * Z_b)
    X_hat_b = Z_b * (ZtZinv_b * (Z_b' * X_b))
    XhX_b = X_hat_b' * X_b
    XhXinv_b = robust_inv(XhX_b)
    gamma_b = XhXinv_b * (X_hat_b' * d_bar)
    resid_b = d_bar .- X_b * gamma_b

    sigma2_d = dot(resid_b, resid_b) / T(max(N - k_ti - 1, 1))
    sigma_u2 = max(sigma2_d - sigma_e2 / T_bar_harmonic, zero(T))

    # ---- Step 3: GLS theta and quasi-demean ----
    theta_vec = zeros(T, N)
    for j in 1:N
        denom = T_i[j] * sigma_u2 + sigma_e2
        if denom > zero(T)
            theta_vec[j] = one(T) - sqrt(sigma_e2 / denom)
        end
    end

    # Compute group means for quasi-demeaning (O(n) via gmap, I6)
    X_full_gm = Dict{Int,Vector{T}}()
    for g in unique_groups
        idx = gmap[g]
        X_full_gm[g] = vec(mean(@view(X_full[idx, :]); dims=1))
    end

    y_qd = copy(y)
    X_full_qd = copy(X_full)
    for (j, g) in enumerate(unique_groups)
        idx = gmap[g]
        th = theta_vec[j]
        ym = y_gm[g]
        xm = X_full_gm[g]
        for i in idx
            y_qd[i] = y[i] - th * ym
            for p in 1:k
                X_full_qd[i, p] = X_full[i, p] - th * xm[p]
            end
        end
    end

    # ---- HT instruments ----
    # A = [within-deviations of ALL time-varying vars (exog + endog)]
    # B = [ti_exog (constant within group)]
    # C = [group means of tv_exog]
    # Full instruments: [A, B, C]
    X_tv_all_dm, _ = _within_demean_matrix(X_tv, groups, unique_groups)

    tv_exog_bar_expanded = zeros(T, n, k_tv_exog)
    for g in unique_groups
        idx = gmap[g]
        xm = vec(mean(@view(X_tv_exog[idx, :]); dims=1))
        for i in idx
            tv_exog_bar_expanded[i, :] .= xm
        end
    end

    Z_ht = hcat(X_tv_all_dm, X_ti_exog, tv_exog_bar_expanded)

    # Quasi-demean Z
    Z_ht_gm = Dict{Int,Vector{T}}()
    for g in unique_groups
        idx = gmap[g]
        Z_ht_gm[g] = vec(mean(@view(Z_ht[idx, :]); dims=1))
    end

    Z_ht_qd = copy(Z_ht)
    c_qd = Vector{T}(undef, n)
    for (j, g) in enumerate(unique_groups)
        idx = gmap[g]
        th = theta_vec[j]
        one_m_th = one(T) - th
        zm = Z_ht_gm[g]
        for i in idx
            c_qd[i] = one_m_th
            for p in 1:size(Z_ht, 2)
                Z_ht_qd[i, p] = Z_ht[i, p] - th * zm[p]
            end
        end
    end

    # Add quasi-demeaned intercept (1 - θ_i) (RP-C1)
    X_qd_c = hcat(c_qd, X_full_qd)
    Z_qd_c = hcat(c_qd, Z_ht_qd)
    k_full = k + 1
    n > size(Z_qd_c, 2) || throw(ArgumentError(
        "estimate_panel_iv (:hausman_taylor): need n > n_instruments (n=$n, m=$(size(Z_qd_c, 2)))"))

    # Strict rank condition check (#980)
    k_tv_ex = length(tv_exog_names); k_tv_en = length(tv_endog_names)
    k_ti_ex = length(ti_exog_names); k_ti_en = length(ti_endog_names)
    endog_idx_ht = vcat(collect(2 + k_tv_ex:1 + k_tv_ex + k_tv_en),
                        collect(2 + k_tv_ex + k_tv_en + k_ti_ex:1 + k_tv_ex + k_tv_en + k_ti_ex + k_ti_en))
    exog_idx_ht = setdiff(1:k_full, endog_idx_ht)
    _check_iv_rank(X_qd_c[:, exog_idx_ht], X_qd_c[:, endog_idx_ht], Z_qd_c; caller="estimate_xtiv")

    # 2SLS
    beta_full, XhXinv, resid_qd, _, X_hat = _tsls(y_qd, X_qd_c, Z_qd_c)
    beta = beta_full[2:end]

    # Original-scale residuals
    fitted_full = X_full * beta .+ beta_full[1]
    resid_full = y .- fitted_full

    # First-stage F: endogenous = tv_endog + ti_endog
    X_endog_all = hcat(X_tv_endog, X_ti_endog)
    X_endog_qd = copy(X_endog_all)
    for (j, g) in enumerate(unique_groups)
        idx = gmap[g]
        th = theta_vec[j]
        em = vec(mean(@view(X_endog_all[idx, :]); dims=1))
        for i in idx
            for p in 1:size(X_endog_all, 2)
                X_endog_qd[i, p] = X_endog_all[i, p] - th * em[p]
            end
        end
    end
    # Hausman-Taylor instrument set is non-standard; partial out only the leading intercept
    # (a demeaning) as a conservative heuristic first-stage F.
    first_stage_f = _panel_first_stage_f(X_endog_qd, Z_qd_c; n_incl=1)
    # As for RE: quasi-demeaning retains the constant and absorbs no unit effects.
    cd_f, kp_f, sy_cv = _panel_weak_iv_diagnostics(X_qd_c, Z_qd_c, endog_idx_ht; cov_type=cov_type)

    # Sargan / 2-step efficient clustered Hansen J test (RP-H8)
    sargan_s, sargan_p = _panel_sargan_test(resid_qd, Z_qd_c, k_full, cov_type, groups;
                                            y=y_qd, X=X_qd_c)

    # R-squared
    r2_within, r2_between, r2_overall = _panel_r2(y, fitted_full, groups, unique_groups)

    # Variance components
    sigma_e = sqrt(sigma_e2)
    sigma_u = sqrt(max(sigma_u2, zero(T)))
    total_var = sigma_u2 + sigma_e2
    rho = total_var > zero(T) ? sigma_u2 / total_var : zero(T)

    # Vcov — drop intercept
    vcov_full = _panel_vcov(X_hat, resid_qd, XhXinv, groups, time_ids, cov_type)
    vcov_mat = vcov_full[2:end, 2:end]

    vn = vcat([String(v) for v in tv_exog_names],
              [String(v) for v in tv_endog_names],
              [String(v) for v in ti_exog_names],
              [String(v) for v in ti_endog_names])
    en = vcat([String(v) for v in tv_endog_names],
              [String(v) for v in ti_endog_names])
    in_ = vcat([String(v) for v in tv_exog_names],
               [String(v) for v in ti_exog_names])

    PanelIVModel{T}(
        beta, vcov_mat, resid_full, fitted_full, y, X_full, Z_ht,
        r2_within, r2_between, r2_overall,
        sigma_u, sigma_e, rho,
        first_stage_f, sargan_s, sargan_p,
        cd_f, kp_f, sy_cv,
        vn, en, in_,
        :hausman_taylor, cov_type, n, N, pd, depvar_name
    )
end

# =============================================================================
# Main API: estimate_panel_iv
# =============================================================================

"""
    estimate_panel_iv(pd::PanelData{T}, depvar, exog, endog, instruments=Symbol[];
                      model::Symbol=:fe, cov_type::Symbol=:cluster,
                      time_invariant_exog=Symbol[],
                      time_invariant_endog=Symbol[],
                      collinearity::Symbol=:omit) -> PanelIVModel{T}

Estimate a panel instrumental-variables regression model.

# Arguments
- `pd::PanelData{T}` — panel data container (created via `PanelData` or `xtset`)
- `depvar` — dependent variable name (`Symbol` or `AbstractString`)
- `exog` — exogenous regressors (time-varying for Hausman-Taylor)
- `endog` — endogenous regressors (time-varying for Hausman-Taylor)
- `instruments` — excluded instruments (default `Symbol[]` for Hausman-Taylor)

# Keyword Arguments
- `model::Symbol` — `:fe` (FE-IV), `:re` (EC2SLS), `:fd` (FD-IV), `:hausman_taylor`
- `cov_type::Symbol` — `:ols`, `:cluster` (default)
- `time_invariant_exog` — time-invariant exogenous (Hausman-Taylor only)
- `time_invariant_endog` — time-invariant endogenous (Hausman-Taylor only)
- `collinearity::Symbol=:omit` — rank-deficiency handling for exogenous regressors (`:omit` to drop collinear columns or `:error` to throw `SingularSystemError`)

# Returns
`PanelIVModel{T}` with estimated coefficients, first-stage F, and Sargan test.

# Methods
- **FE-IV** (`model=:fe`): Within-transform then 2SLS. No intercept.
- **RE-IV / EC2SLS** (`model=:re`): Quasi-demean then 2SLS with [Z̃, Z̄ᵢ] instruments.
- **FD-IV** (`model=:fd`): First-difference then 2SLS with intercept.
- **Hausman-Taylor** (`model=:hausman_taylor`): GLS-IV using within-deviations of
  time-varying exogenous as instruments for time-invariant endogenous.

# Examples
```julia
using DataFrames
df = DataFrame(id=repeat(1:50, inner=20), t=repeat(1:20, 50),
               x=randn(1000), z=randn(1000))
df.x_endog = 0.5 .* df.z .+ randn(1000)
df.y = repeat(randn(50), inner=20) .+ 1.5 .* df.x .+ 2.0 .* df.x_endog .+ randn(1000)
pd = xtset(df, :id, :t)
m = estimate_panel_iv(pd, :y, [:x], [:x_endog], [:z])
```

# References
- Baltagi, B. H. (2021). *Econometric Analysis of Panel Data*. 6th ed. Springer, ch. 7.
- Hausman, J. A. & Taylor, W. E. (1981). *Econometrica* 49(6), 1377-1398.
- Baltagi, B. H. (1981). *Econometrica* 49(4), 1049-1054. (EC2SLS)
"""
function estimate_panel_iv(pd::PanelData{T}, depvar::Union{Symbol,AbstractString},
                           exog::AbstractVector, endog::AbstractVector,
                           instruments::AbstractVector=Symbol[];
                           model::Symbol=:fe,
                           cov_type::Symbol=:cluster,
                           time_invariant_exog::AbstractVector=Symbol[],
                           time_invariant_endog::AbstractVector=Symbol[],
                           collinearity::Symbol=:omit) where {T<:AbstractFloat}
    collinearity in (:omit, :error) || throw(ArgumentError(
        "estimate_panel_iv: collinearity must be :omit or :error, got :$collinearity."))
    dep_sym = Symbol(depvar)
    exog_syms = Symbol[Symbol(v) for v in exog]
    endog_syms = Symbol[Symbol(v) for v in endog]
    inst_syms = Symbol[Symbol(v) for v in instruments]
    ti_exog_syms = Symbol[Symbol(v) for v in time_invariant_exog]
    ti_endog_syms = Symbol[Symbol(v) for v in time_invariant_endog]

    model in (:fe, :re, :fd, :hausman_taylor) ||
        throw(ArgumentError("model must be :fe, :re, :fd, or :hausman_taylor; got :$model"))
    cov_type in (:ols, :cluster, :twoway, :driscoll_kraay) ||
        throw(ArgumentError("cov_type must be :ols, :cluster, :twoway, or :driscoll_kraay; got :$cov_type"))

    # ---- Extract data columns & listwise filter (#980) ----
    function _resolve_col(v::Symbol)
        idx = findfirst(==(String(v)), pd.varnames)
        idx === nothing && throw(ArgumentError("Variable :$v not found in panel data. Available: $(pd.varnames)"))
        idx
    end

    if model == :hausman_taylor
        length(exog_syms) >= length(ti_endog_syms) || throw(ArgumentError(
            "Hausman-Taylor order condition violated: need at least as many time-varying exogenous variables (k1=$(length(exog_syms))) as time-invariant endogenous variables (g2=$(length(ti_endog_syms)))."))
        needed_cols = Int[_resolve_col(dep_sym)]
        for list in (exog_syms, endog_syms, ti_exog_syms, ti_endog_syms), v in list
            push!(needed_cols, _resolve_col(v))
        end
        pd, _ = _panel_listwise_filter(pd, unique(needed_cols); caller="estimate_panel_iv")
        n = pd.T_obs
        groups = pd.group_id
        time_ids = pd.time_id
        unique_groups = sort(unique(groups))
        N = length(unique_groups)
        y = pd.data[:, _resolve_col(dep_sym)]
        X_tv_exog = length(exog_syms) > 0 ? hcat([pd.data[:, _resolve_col(v)] for v in exog_syms]...) : zeros(T, n, 0)
        X_tv_endog = length(endog_syms) > 0 ? hcat([pd.data[:, _resolve_col(v)] for v in endog_syms]...) : zeros(T, n, 0)
        X_ti_exog = length(ti_exog_syms) > 0 ? hcat([pd.data[:, _resolve_col(v)] for v in ti_exog_syms]...) : zeros(T, n, 0)
        X_ti_endog = length(ti_endog_syms) > 0 ? hcat([pd.data[:, _resolve_col(v)] for v in ti_endog_syms]...) : zeros(T, n, 0)

        res = _estimate_hausman_taylor(pd, y, X_tv_exog, X_tv_endog,
                                       X_ti_exog, X_ti_endog,
                                       groups, time_ids, unique_groups,
                                       N, n, exog_syms, endog_syms,
                                       ti_exog_syms, ti_endog_syms,
                                       cov_type; depvar_name=string(dep_sym),
                                       collinearity=collinearity)
        _warn_weak_panel_iv(res.first_stage_f, model)
        return res
    end

    # Standard IV models: need instruments
    isempty(inst_syms) && throw(ArgumentError("instruments must be non-empty for IV estimation"))
    isempty(endog_syms) && throw(ArgumentError("endog must be non-empty for IV estimation"))

    needed_cols = Int[_resolve_col(dep_sym)]
    for list in (exog_syms, endog_syms, inst_syms), v in list
        push!(needed_cols, _resolve_col(v))
    end
    pd, _ = _panel_listwise_filter(pd, unique(needed_cols); caller="estimate_panel_iv")

    y = pd.data[:, _resolve_col(dep_sym)]
    n = length(y)
    groups = pd.group_id
    time_ids = pd.time_id
    unique_groups = sort(unique(groups))
    N = length(unique_groups)

    X_exog = length(exog_syms) > 0 ? hcat([pd.data[:, _resolve_col(v)] for v in exog_syms]...) : zeros(T, n, 0)
    X_endog = hcat([pd.data[:, _resolve_col(v)] for v in endog_syms]...)
    Z_excl = hcat([pd.data[:, _resolve_col(v)] for v in inst_syms]...)

    # Order condition
    size(Z_excl, 2) + size(X_exog, 2) >= size(X_exog, 2) + size(X_endog, 2) ||
        throw(ArgumentError("Order condition violated: need at least as many instruments as endogenous variables"))

    res = if model == :fe
        _estimate_fe_iv(pd, y, X_exog, X_endog, Z_excl,
                        groups, time_ids, unique_groups, N, n,
                        exog_syms, endog_syms, inst_syms, cov_type; depvar_name=string(dep_sym),
                        collinearity=collinearity)
    elseif model == :fd
        _estimate_fd_iv(pd, y, X_exog, X_endog, Z_excl,
                        groups, time_ids, unique_groups, N, n,
                        exog_syms, endog_syms, inst_syms, cov_type; depvar_name=string(dep_sym),
                        collinearity=collinearity)
    else
        _estimate_re_iv(pd, y, X_exog, X_endog, Z_excl,
                        groups, time_ids, unique_groups, N, n,
                        exog_syms, endog_syms, inst_syms, cov_type; depvar_name=string(dep_sym),
                        collinearity=collinearity)
    end
    _warn_weak_panel_iv(res.first_stage_f, model)
    return res
end

