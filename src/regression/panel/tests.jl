# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Panel specification tests: Hausman, Breusch-Pagan LM, F-test for FE,
Pesaran CD, Wooldridge serial correlation, Modified Wald groupwise heteroskedasticity.
"""


# =============================================================================
# 1. Hausman Test: FE vs RE
# =============================================================================

# Hausman quadratic form via the Moore-Penrose generalized inverse.
# Returns (chi2, df, nonpsd): chi2 = db'·pinv(dV)·db (NO abs), df = numerical rank of the
# positive part of dV, nonpsd flags a materially negative eigenvalue (indefinite dV). When
# dV is full-rank PSD, pinv == inv and df == k, so this reduces to the classical statistic.
function _hausman_quadratic_form(db::AbstractVector{T}, dV::AbstractMatrix{T}) where {T<:AbstractFloat}
    k = length(db)
    dV_sym = Symmetric((dV .+ dV') ./ 2)
    lambda = eigvals(dV_sym)
    lmax = isempty(lambda) ? zero(T) : maximum(abs, lambda)
    tol = T(k) * eps(T) * max(lmax, one(T))
    r = count(x -> x > tol, lambda)              # numerical rank (positive eigenvalues)
    nonpsd = any(x -> x < -tol, lambda)          # any materially negative eigenvalue
    dV_inv = pinv(Matrix{T}(dV_sym))             # Moore-Penrose generalized inverse
    chi2 = dot(db, dV_inv * db)                  # NO abs() — a genuinely negative form stays negative
    return (chi2, max(r, 1), nonpsd)
end

"""
    test_hausman(fe::PanelRegModel, re::PanelRegModel) -> PanelTestResult{T}

Hausman specification test for fixed vs random effects.

H0: Random effects is consistent (both FE and RE consistent under H0).
H1: Random effects is inconsistent (only FE consistent).

Computes chi2 = (beta_FE - beta_RE)' (V_FE - V_RE)^{-1} (beta_FE - beta_RE)
on the common slope coefficients (intercept excluded from RE).

# Arguments
- `fe::PanelRegModel` — fixed effects model
- `re::PanelRegModel` — random effects model

# Returns
`PanelTestResult{T}` with chi-squared statistic and p-value.

# References
- Hausman, J. A. (1978). *Econometrica* 46(6), 1251-1271.
"""
function test_hausman(fe::PanelRegModel{T}, re::PanelRegModel{T}) where {T}
    fe.method == :fe || throw(ArgumentError("First argument must be a FE model (got :$(fe.method))"))
    re.method == :re || throw(ArgumentError("Second argument must be a RE model (got :$(re.method))"))

    # Validate consistency between the passed FE and RE models (RP-H7)
    fe.depvar == re.depvar || throw(ArgumentError(
        "test_hausman: FE depvar (:$(fe.depvar)) and RE depvar (:$(re.depvar)) do not match"))
    length(fe.y) == length(re.y) && isapprox(fe.y, re.y; rtol=T(1e-8), atol=T(1e-8)) ||
        throw(ArgumentError(
            "test_hausman: FE and RE models must be estimated on the same sample and dependent variable"))

    fe_active = [j for j in eachindex(fe.varnames) if isempty(fe.omitted) || !fe.omitted[j]]
    re_active = [j for j in eachindex(re.varnames) if isempty(re.omitted) || !re.omitted[j]]
    re_pos_map = Dict{String,Int}(re.varnames[j] => j for j in re_active)

    common_fe_idx = Int[]
    common_re_idx = Int[]
    for j in fe_active
        rj = get(re_pos_map, fe.varnames[j], 0)
        if rj > 0
            push!(common_fe_idx, j)
            push!(common_re_idx, rj)
        end
    end
    isempty(common_fe_idx) && throw(ArgumentError(
        "test_hausman: FE and RE models share no common non-omitted regressors " *
        "(FE: $(fe.varnames[fe_active]), RE: $(re.varnames[re_active]))"))

    # Use actual estimated coefficients from the passed FE and RE models
    b_fe = fe.beta[common_fe_idx]
    b_re = re.beta[common_re_idx]

    # Classical (homoskedastic) V_FE under FE's actual specification (respecting twoway/hdfe/omitted)
    V_fe = if fe.cov_type == :ols
        fe.vcov_mat[common_fe_idx, common_fe_idx]
    else
        X_fe_act = fe.X[:, fe_active]
        X_fe_dm = if fe.hdfe !== nothing
            fe_ids = AbstractVector[_hdfe_dimension(fe.data, d) for d in fe.hdfe.absorb]
            dim_w = fe.ar1_rho === nothing ? nothing :
                Union{Nothing,Vector{T}}[d in (:entity, :id, :unit, :group) ?
                    _prais_winsten_fe_weights(fe.data.group_id, fe.data.time_id,
                                              sort(unique(fe.data.group_id)), fe.ar1_rho) : nothing
                    for d in fe.hdfe.absorb]
            ab_h = absorb_fe(fe.y, X_fe_act, fe_ids; drop_singletons=false, dim_weights=dim_w)
            ab_h.X
        elseif fe.ar1_rho !== nothing
            ug_fe = sort(unique(fe.data.group_id))
            d_pw_fe = _prais_winsten_fe_weights(fe.data.group_id, fe.data.time_id, ug_fe, fe.ar1_rho)
            _weighted_within_demean_matrix(X_fe_act, d_pw_fe, fe.data.group_id, ug_fe)[1]
        else
            ug_fe = sort(unique(fe.data.group_id))
            _within_demean_matrix(X_fe_act, fe.data.group_id, ug_fe)[1]
        end
        V_fe_act = (fe.sigma_e^2) .* Matrix{T}(robust_inv(X_fe_dm' * X_fe_dm; silent=true))
        sub_fe = [findfirst(==(j), fe_active) for j in common_fe_idx]
        V_fe_act[sub_fe, sub_fe]
    end

    # Classical (GLS) V_RE under RE's actual specification using quasi-demeaned constant (1 - θ_i) (RP-C1)
    V_re = if re.cov_type == :ols
        re.vcov_mat[common_re_idx, common_re_idx]
    else
        pd_re = re.data
        groups_re = pd_re.group_id
        ug_re = sort(unique(groups_re))
        N_re = length(ug_re)
        n_re = length(re.y)
        X_re_act = re.X[:, re_active]
        k_re = size(X_re_act, 2)
        w_re = re.ar1_rho === nothing ? ones(T, n_re) :
               _prais_winsten_fe_weights(groups_re, pd_re.time_id, ug_re, re.ar1_rho)
        gmap_re = _group_index_map(groups_re)
        sigma_e2_re = re.sigma_e^2
        sigma_u2_re = re.sigma_u^2

        if re.ar1_rho !== nothing
            _, y_gm_re = _weighted_within_demean(re.y, w_re, groups_re, ug_re)
            _, X_gm_re = _weighted_within_demean_matrix(X_re_act, w_re, groups_re, ug_re)
        else
            _, y_gm_re = _within_demean(re.y, groups_re, ug_re)
            _, X_gm_re = _within_demean_matrix(X_re_act, groups_re, ug_re)
        end

        y_qd = copy(re.y)
        X_qd = copy(X_re_act)
        c_qd = Vector{T}(undef, n_re)
        for g in ug_re
            idx = gmap_re[g]
            gi = re.ar1_rho === nothing ? T(length(idx)) : dot(@view(w_re[idx]), @view(w_re[idx]))
            denom = gi * sigma_u2_re + sigma_e2_re
            th = denom > zero(T) ? one(T) - sqrt(sigma_e2_re / denom) : zero(T)
            one_m_th = one(T) - th
            ym = y_gm_re[g]
            xm = X_gm_re[g]
            for i in idx
                wi = w_re[i]
                c_qd[i] = one_m_th * wi
                y_qd[i] = re.y[i] - th * ym * wi
                for p in 1:k_re
                    X_qd[i, p] = X_re_act[i, p] - th * xm[p] * wi
                end
            end
        end
        X_qd_c = hcat(c_qd, X_qd)
        XtXinv_re = Matrix{T}(robust_inv(X_qd_c' * X_qd_c; silent=true))
        b_re_full = XtXinv_re * (X_qd_c' * y_qd)
        resid_re = y_qd .- X_qd_c * b_re_full
        sigma_re2 = dot(resid_re, resid_re) / T(max(n_re - k_re - 1, 1))
        V_re_act = (sigma_re2 .* XtXinv_re)[2:end, 2:end]
        sub_re = [findfirst(==(j), re_active) for j in common_re_idx]
        V_re_act[sub_re, sub_re]
    end

    # ---- Hausman statistic ----
    db = b_fe .- b_re
    dV = V_fe .- V_re
    chi2, df, nonpsd = _hausman_quadratic_form(db, dV)
    if nonpsd
        @warn "Hausman test: V_FE - V_RE is not positive semidefinite (a common finite-sample " *
              "outcome; the asymptotic assumption that RE is efficient under H0 may be violated). " *
              "Reporting the generalized-inverse statistic with df = rank(dV) = $(df); the statistic " *
              "may be negative — interpret with caution."
    end
    pval = chi2 > zero(T) ? T(ccdf(Chisq(df), chi2)) : one(T)

    desc = (nonpsd ? "[non-PSD dV] " : "") * (pval < T(0.05) ?
        "Reject H0: RE inconsistent, use FE (p=$(_format_pvalue(pval)))" :
        "Fail to reject H0: RE is consistent (p=$(_format_pvalue(pval)))")

    PanelTestResult{T}("Hausman test", chi2, pval, df, desc)
end

# =============================================================================
# 2. Breusch-Pagan LM Test: Pooled OLS vs RE
# =============================================================================

"""
    test_breusch_pagan_lm(re::PanelRegModel) -> PanelTestResult{T}

Breusch-Pagan Lagrange multiplier test for random effects.

H0: sigma_u^2 = 0 (pooled OLS is adequate).
H1: sigma_u^2 > 0 (random effects needed).

LM = (nT / (2(T-1))) * [sum_i (sum_t e_it)^2 / (sum_i sum_t e_it^2) - 1]^2

# Arguments
- `re::PanelRegModel` — random effects model (pooled OLS residuals computed internally)

# Returns
`PanelTestResult{T}` with chi-squared(1) statistic and p-value.

# References
- Breusch, T. S. & Pagan, A. R. (1980). *Review of Economic Studies* 47(1), 239-253.
"""
function test_breusch_pagan_lm(re::PanelRegModel{T}) where {T}
    re.method == :re || throw(ArgumentError("Model must be RE (got :$(re.method))"))

    pd = re.data
    groups = pd.group_id
    unique_groups = sort(unique(groups))
    N = length(unique_groups)
    n = length(re.y)

    # Run pooled OLS internally to get residuals
    X_c = hcat(ones(T, n), re.X)
    XtXinv = robust_inv(X_c' * X_c; silent=true)
    beta_ols = XtXinv * (X_c' * re.y)
    e_ols = re.y .- X_c * beta_ols

    # Exact Baltagi & Li (1990) unbalanced Breusch-Pagan LM statistic (RP-H5):
    # LM = [n^2 / (2 * Σ_i T_i(T_i - 1))] * [Σ_i (Σ_t e_it)^2 / (Σ_i Σ_t e_it^2) - 1]^2
    sum_e2 = max(dot(e_ols, e_ols), T(1e-300))

    sum_gi2 = zero(T)
    sum_Ti_Ti_m1 = zero(T)
    gmap = _group_index_map(groups)
    for g in unique_groups
        idx = gmap[g]
        Ti = length(idx)
        sum_gi2 += sum(@view e_ols[idx])^2
        sum_Ti_Ti_m1 += T(Ti) * T(Ti - 1)
    end
    sum_Ti_Ti_m1 > zero(T) || throw(ArgumentError(
        "Breusch-Pagan LM test requires at least one group with >= 2 observations"))

    ratio = sum_gi2 / sum_e2 - one(T)
    LM = (T(n)^2 / (T(2) * sum_Ti_Ti_m1)) * ratio^2

    # Safeguard for very small panels
    LM = max(LM, zero(T))
    pval = T(ccdf(Chisq(1), LM))

    desc = pval < T(0.05) ?
        "Reject H0: Random effects needed (p=$(_format_pvalue(pval)))" :
        "Fail to reject H0: Pooled OLS adequate (p=$(_format_pvalue(pval)))"

    PanelTestResult{T}("Breusch-Pagan LM test", LM, pval, 1, desc)
end

# =============================================================================
# 3. F-test for Fixed Effects
# =============================================================================

"""
    test_fixed_effects(fe::PanelRegModel) -> PanelTestResult{T}

F-test for joint significance of all entity fixed effects.

H0: all alpha_i = 0 (pooled OLS is adequate).
H1: at least one alpha_i != 0 (entity effects present).

F = ((SSR_pooled - SSR_FE) / (N-1)) / (SSR_FE / (NT - N - K))

# Arguments
- `fe::PanelRegModel` — fixed effects model

# Returns
`PanelTestResult{T}` with F(N-1, NT-N-K) statistic and p-value.

# References
- Baltagi, B. H. (2021). *Econometric Analysis of Panel Data*. 6th ed. Springer. Ch. 4.
"""
function test_fixed_effects(fe::PanelRegModel{T}) where {T}
    fe.method == :fe || throw(ArgumentError("Model must be FE (got :$(fe.method))"))

    pd = fe.data
    groups = pd.group_id
    unique_groups = sort(unique(groups))
    N = length(unique_groups)
    n = length(fe.y)
    keep = isempty(fe.omitted) ? collect(1:length(fe.beta)) : findall(.!fe.omitted)
    k_eff = length(keep)

    # Run pooled OLS internally on active regressors
    X_c = hcat(ones(T, n), fe.X[:, keep])
    XtXinv = robust_inv(X_c' * X_c; silent=true)
    beta_ols = XtXinv * (X_c' * fe.y)
    e_ols = fe.y .- X_c * beta_ols
    ssr_pooled = dot(e_ols, e_ols)

    # Exact SSR from FE (respects twoway/HDFE/PW since fe.residuals == resid_dm, M-4)
    ssr_fe = max(dot(fe.residuals, fe.residuals), T(1e-300))

    n_abs = fe.hdfe !== nothing ? fe.hdfe.n_absorbed : N
    df1 = max(n_abs - 1, 1)
    df2 = max(n - n_abs - k_eff, 1)

    f_stat = ((ssr_pooled - ssr_fe) / T(df1)) / (ssr_fe / T(df2))
    f_stat = max(f_stat, zero(T))
    pval = T(ccdf(FDist(df1, df2), f_stat))

    desc = pval < T(0.05) ?
        "Reject H0: Fixed effects significant, use FE (p=$(_format_pvalue(pval)))" :
        "Fail to reject H0: Pooled OLS adequate (p=$(_format_pvalue(pval)))"

    PanelTestResult{T}("F-test for fixed effects", f_stat, pval, (df1, df2), desc)
end

# =============================================================================
# 4. Pesaran CD Test for Cross-Sectional Dependence
# =============================================================================

"""
    test_pesaran_cd(m::PanelRegModel) -> PanelTestResult{T}

Pesaran CD test for cross-sectional dependence in panel residuals.

H0: No cross-sectional dependence.
H1: Cross-sectional dependence present.

CD = sqrt(2 / (N(N-1))) * sum_{i<j} sqrt(T_ij) * rho_ij

where rho_ij is the pairwise residual correlation for groups i, j over
their overlapping time periods.

# Arguments
- `m::PanelRegModel` — any panel regression model (FE, RE, etc.)

# Returns
`PanelTestResult{T}` with standard normal test statistic and p-value.

# References
- Pesaran, M. H. (2004). *Cambridge Working Papers in Economics* No. 0435.
- Pesaran, M. H. (2015). *Econometrica* 83(4), 1481-1507.
"""
function test_pesaran_cd(m::PanelRegModel{T}) where {T}
    m.method == :between && throw(ArgumentError(
        "test_pesaran_cd is not applicable to the :between estimator (no time dimension in group-mean residuals)"))

    pd = m.data
    # Align residuals with (group, time) indices across :fe/:re/:cre, :fd, and :ab/:bb (M-3)
    resid_map = Dict{Int,Dict{Int,T}}()
    if m.method == :fd
        groups_orig = pd.group_id
        time_orig = pd.time_id
        ug_orig = sort(unique(groups_orig))
        gmap = _group_index_map(groups_orig)
        dt = _panel_time_step(sort(unique(time_orig)))
        pos = 0
        for g in ug_orig
            idx = gmap[g]
            t_g = time_orig[idx]
            perm = sortperm(t_g)
            t_sorted = t_g[perm]
            for j in 2:length(t_sorted)
                if t_sorted[j] == t_sorted[j - 1] + dt
                    pos += 1
                    pos <= length(m.residuals) || throw(ArgumentError(
                        "test_pesaran_cd: residual length mismatch for :fd model"))
                    rm = get!(() -> Dict{Int,T}(), resid_map, g)
                    rm[t_sorted[j]] = m.residuals[pos]
                end
            end
        end
    elseif m.method in (:ab, :bb)
        N_g = ngroups(pd)
        pos = 0
        for g in 1:N_g
            gd = group_data(pd, g)
            Ti = size(gd.data, 1)
            T_fd = Ti - 2
            T_fd < 1 && continue
            rm = get!(() -> Dict{Int,T}(), resid_map, g)
            for s in 1:T_fd
                pos += 1
                pos <= length(m.residuals) || throw(ArgumentError(
                    "test_pesaran_cd: residual length mismatch for :$(m.method) model"))
                rm[gd.time_index[2 + s]] = m.residuals[pos]
            end
            # For :bb, skip the T_fd stacked level-equation rows belonging to group g
            if m.method == :bb
                pos += T_fd
            end
        end
    else
        groups = pd.group_id
        time_ids = pd.time_id
        length(m.residuals) == length(groups) || throw(ArgumentError(
            "test_pesaran_cd: residual length ($(length(m.residuals))) does not match panel rows ($(length(groups)))"))
        for (i, g) in enumerate(groups)
            rm = get!(() -> Dict{Int,T}(), resid_map, g)
            rm[time_ids[i]] = m.residuals[i]
        end
    end

    unique_groups = sort(collect(keys(resid_map)))
    N = length(unique_groups)
    N >= 2 || throw(ArgumentError("Need at least 2 groups for Pesaran CD test"))

    # Compute Pesaran (2004) CD statistic using valid overlapping pairs with Tij >= 3 (M-5)
    cd_sum = zero(T)
    n_pairs = 0
    for i in 1:(N-1)
        gi = unique_groups[i]
        ri = resid_map[gi]
        for j in (i+1):N
            gj = unique_groups[j]
            rj = resid_map[gj]

            common_t = intersect(keys(ri), keys(rj))
            Tij = length(common_t)
            Tij < 3 && continue

            ei = T[ri[t] for t in common_t]
            ej = T[rj[t] for t in common_t]
            rho_ij = cor(ei, ej)
            isfinite(rho_ij) || continue

            cd_sum += sqrt(T(Tij)) * rho_ij
            n_pairs += 1
        end
    end
    n_pairs > 0 || throw(ArgumentError(
        "test_pesaran_cd: no unit pairs share at least 3 overlapping time periods with non-degenerate residuals"))

    CD = cd_sum / sqrt(T(n_pairs))
    pval = T(2 * ccdf(Normal(), abs(CD)))

    desc = pval < T(0.05) ?
        "Reject H0: Cross-sectional dependence detected (p=$(_format_pvalue(pval)))" :
        "Fail to reject H0: No cross-sectional dependence (p=$(_format_pvalue(pval)))"

    PanelTestResult{T}("Pesaran CD test", CD, pval, 1, desc)
end

# =============================================================================
# 5. Wooldridge AR(1) Test for Serial Correlation
# =============================================================================

"""
    test_wooldridge_ar(fe::PanelRegModel) -> PanelTestResult{T}

Wooldridge test for first-order serial correlation in FE panel residuals.

H0: No serial correlation in idiosyncratic errors.
H1: AR(1) serial correlation present.

Procedure:
1. Compute first-differences of FE residuals within each group
2. Regress Delta_e_it on Delta_e_i,t-1 (pooled OLS)
3. Test H0: coefficient = -0.5 (under no serial correlation,
   first-differenced iid errors have autocorrelation -0.5)

# Arguments
- `fe::PanelRegModel` — fixed effects model

# Returns
`PanelTestResult{T}` with F(1, N-1) statistic and p-value.

# References
- Wooldridge, J. M. (2002). *Econometric Analysis of Cross Section and Panel Data*. MIT Press. Ch. 10.
- Drukker, D. M. (2003). *Stata Journal* 3(2), 168-177.
"""
function test_wooldridge_ar(fe::PanelRegModel{T}) where {T}
    fe.method == :fe || throw(ArgumentError("Model must be FE (got :$(fe.method))"))

    pd = fe.data
    groups = pd.group_id
    time_ids = pd.time_id
    unique_groups = sort(unique(groups))

    # Compute first-differences of residuals within each group, retaining calendar timestamps (RP-H6)
    de_curr = T[]   # Delta e_it
    de_lag = T[]    # Delta e_i,t-1
    de_groups = Int[]
    gmap = _group_index_map(groups)
    dt = _panel_time_step(sort(unique(time_ids)))

    for g in unique_groups
        idx = gmap[g]
        t_g = time_ids[idx]
        perm = sortperm(t_g)
        idx_sorted = idx[perm]
        t_sorted = t_g[perm]

        # First-differences of residuals (consecutive grid periods only)
        de_g = T[]
        t_de_g = Int[]
        for j in 2:length(idx_sorted)
            if t_sorted[j] == t_sorted[j - 1] + dt
                push!(de_g, fe.residuals[idx_sorted[j]] - fe.residuals[idx_sorted[j - 1]])
                push!(t_de_g, t_sorted[j])
            end
        end

        # Pair (Δe_t, Δe_{t-dt}) ONLY when timestamps are strictly consecutive (never across gaps!)
        for j in 2:length(de_g)
            if t_de_g[j] == t_de_g[j - 1] + dt
                push!(de_curr, de_g[j])
                push!(de_lag, de_g[j - 1])
                push!(de_groups, g)
            end
        end
    end

    n_obs = length(de_curr)
    unique_wgroups = sort(unique(de_groups))
    N_g = length(unique_wgroups)
    (n_obs > 1 && N_g >= 2) || throw(ArgumentError(
        "Too few consecutive observations for Wooldridge AR test (need >= 3 consecutive periods across >= 2 groups)"))

    # Drukker (2003) / Wooldridge (2002 §10.6.3): no-intercept regression of Δe_t on Δe_{t-1}
    # with entity-clustered variance
    denom_lag = max(dot(de_lag, de_lag), T(1e-300))
    rho_hat = dot(de_lag, de_curr) / denom_lag
    resid_w = de_curr .- rho_hat .* de_lag

    meat = zero(T)
    wmap = _group_index_map(de_groups)
    for g in unique_wgroups
        idx = wmap[g]
        s_g = dot(@view(de_lag[idx]), @view(resid_w[idx]))
        meat += s_g^2
    end
    scale = T(N_g) / T(N_g - 1)
    var_rho = scale * meat / (denom_lag^2)

    se_rho = sqrt(max(var_rho, T(1e-300)))
    f_stat = ((rho_hat - T(-0.5)) / se_rho)^2
    f_stat = max(f_stat, zero(T))

    df1 = 1
    df2 = max(N_g - 1, 1)
    pval = T(ccdf(FDist(df1, df2), f_stat))

    desc = pval < T(0.05) ?
        "Reject H0: Serial correlation detected (p=$(_format_pvalue(pval)))" :
        "Fail to reject H0: No serial correlation (p=$(_format_pvalue(pval)))"

    PanelTestResult{T}("Wooldridge AR(1) test", f_stat, pval, (df1, df2), desc)
end

# =============================================================================
# 6. Modified Wald Test for Groupwise Heteroskedasticity
# =============================================================================

"""
    test_modified_wald(fe::PanelRegModel) -> PanelTestResult{T}

Modified Wald test for groupwise heteroskedasticity in FE panel residuals.

H0: sigma_i^2 = sigma^2 for all i (homoskedasticity across groups).
H1: At least one group has different error variance.

W = sum_i (sigma_i^2 - sigma^2)^2 / (2 * sigma_i^4 / T_i)

# Arguments
- `fe::PanelRegModel` — fixed effects model

# Returns
`PanelTestResult{T}` with chi-squared(N - 1) statistic and p-value.

# References
- Greene, W. H. (2018). *Econometric Analysis*. 8th ed. Pearson. Ch. 9.
- Baum, C. F. (2001). *Stata Journal* 1(1), 101-104.
"""
function test_modified_wald(fe::PanelRegModel{T}) where {T}
    fe.method == :fe || throw(ArgumentError("Model must be FE (got :$(fe.method))"))

    pd = fe.data
    groups = pd.group_id
    unique_groups = sort(unique(groups))
    gmap = _group_index_map(groups)

    # Non-normal 4th-moment Modified Wald / studentized score test (Greene 2018; Koenker 1981; RP-H4):
    # Within-FE residuals ê_{it} have Var(ê_{it}) = ((T_i - 1)/T_i) σ² under H0. Rescaling by
    # sqrt(T_i / (T_i - 1)) removes the severe small-T demeaning attenuation of E[ê_{it}^4]
    # (at T=5, (16/25)*3 = 1.92 vs true 3.0). Using the exact finite-T variance formula
    # Var(s_i²) = (μ_4 - σ⁴)/T_i + 2σ⁴/(T_i(T_i - 1)) reduces identically to 2σ⁴/(T_i - 1)
    # under Gaussianity while staying robust to heavy-tailed errors (e.g. t_5).
    # The linear centering identity Σ (T_i - 1)(s_i² - σ̄²) ≡ 0 leaves df = N_used - 1.
    sigma2_i = T[]
    t_len_i = T[]
    group_resids = Vector{Vector{T}}()
    total_ssr = zero(T)
    total_dof = zero(T)
    total_n = zero(T)

    for g in unique_groups
        idx = gmap[g]
        Ti = length(idx)
        Ti >= 2 || continue
        ei = Vector{T}(@view fe.residuals[idx])
        ssr_i = dot(ei, ei)
        s2_unb = ssr_i / T(Ti - 1)
        push!(sigma2_i, s2_unb)
        push!(t_len_i, T(Ti))
        push!(group_resids, ei)
        total_ssr += ssr_i
        total_dof += T(Ti - 1)
        total_n += T(Ti)
    end

    N_used = length(sigma2_i)
    N_used >= 2 || throw(ArgumentError(
        "test_modified_wald requires at least 2 groups with >= 2 observations (got $N_used)"))

    sigma2_bar = total_ssr / total_dof
    sigma4_bar = sigma2_bar * sigma2_bar
    total_e4 = zero(T)
    @inbounds for j in 1:N_used
        Ti = t_len_i[j]
        scale2 = Ti / (Ti - one(T))
        scale4 = scale2 * scale2
        for e_it in group_resids[j]
            e2 = e_it * e_it
            total_e4 += scale4 * e2 * e2
        end
    end
    mu4_pool = total_e4 / total_n
    kappa4_pool = max(mu4_pool - sigma4_bar, zero(T))

    W = zero(T)
    @inbounds for j in 1:N_used
        Ti = t_len_i[j]
        vi = max(kappa4_pool / Ti + (T(2) * sigma4_bar) / (Ti * (Ti - one(T))), T(1e-300))
        W += (sigma2_i[j] - sigma2_bar)^2 / vi
    end

    df_mw = N_used - 1
    pval = T(ccdf(Chisq(df_mw), W))

    desc = pval < T(0.05) ?
        "Reject H0: Groupwise heteroskedasticity detected (p=$(_format_pvalue(pval)))" :
        "Fail to reject H0: Homoskedasticity across groups (p=$(_format_pvalue(pval)))"

    PanelTestResult{T}("Modified Wald test", W, pval, df_mw, desc)
end
