# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Sun & Abraham (2021) interaction-weighted estimator for staggered DiD.

Estimates cohort-specific effects δ_{e,l} = CATT(cohort e, relative period l) from ONE
joint saturated TWFE regression (cohort × relative-period interactions, never-treated as
the clean control), then aggregates to event-time ATTs with period-specific cohort-share
weights and reports the requested window. Because the regression is joint, cohort
coefficients carry a proper cross-cohort covariance for the aggregation SEs.

# References
- Sun, L. & Abraham, S. (2021). *JoE* 225(2), 175-199.
"""


"""
    _estimate_sun_abraham(pd::PanelData{T}, outcome_col::Int, treat_col::Int;
                          leads::Int=0, horizon::Int=5,
                          control_group::Symbol=:never_treated,
                          cluster::Symbol=:unit,
                          conf_level::Real=DEFAULT_CI_MICRO) where {T<:AbstractFloat}

Internal Sun & Abraham (2021) interaction-weighted estimator.

# Algorithm
1. Build ONE saturated design: cohort × relative-period dummies for every treated cohort
   (all l in its support, l ≠ -1); never-treated units are pure zero-row controls.
2. Double-demean (unit + time FE) → OLS → joint δ̂_{e,l} and one clustered covariance V.
3. Period-specific weights: for relative period l, w_{e,l} = n_e / Σ_{e' present at l} n_{e'}
   over the cohorts observed at l (cohorts absent at l get weight 0).
4. Aggregate: ATT(l) = Σ_e w_{e,l} δ̂_{e,l} = (Ω β̂)_l, with covariance att_vcov = Ω V Ω'.
5. Report the requested [-leads, horizon] window.

# Returns
`DIDResult{T}` with interaction-weighted event-time ATTs.

# References
- Sun, L. & Abraham, S. (2021). *JoE* 225(2), 175-199.
"""
# Helper: build per-unit cohort-share weight-estimation influence matrix Φ_w (n_units × n_evt)
# per Sun & Abraham (2021, Proposition 5 / Eq. 18): for unit i in cohort e observed at relative
# period l (among cohorts contributing to event time l), ψ^w_{i,l} = (δ̂_{e,l} - ν̂_l) / N_l.
function _sa_weight_influence(sub_group_id::Vector{Int}, sub_time_id::Vector{Int},
                              timing::Dict{Int,Int}, col_of::Dict{Tuple{Int,Int},Int},
                              beta::Vector{T}, att::Vector{T},
                              event_times_all::Vector{Int}, reference_period::Int,
                              cell_counts::Dict{Tuple{Int,Int},Int},
                              cohorts::Vector{Int}, unit_pos::Dict{Int,Int},
                              has_ref_cohort::Bool, ref_cohort::Int) where {T<:AbstractFloat}
    n_u = length(unit_pos)
    n_evt = length(event_times_all)
    Phi_w = zeros(T, n_u, n_evt)

    # Precompute total active cell observations N_l per event time l
    evt_pos = Dict{Int,Int}(l => ri for (ri, l) in enumerate(event_times_all))
    N_l = zeros(T, n_evt)
    for (ri, l) in enumerate(event_times_all)
        l == reference_period && continue
        s = zero(T)
        for e in cohorts
            haskey(col_of, (e, l)) && (s += T(cell_counts[(e, l)]))
        end
        N_l[ri] = s
    end

    @inbounds for i in eachindex(sub_group_id)
        g = sub_group_id[i]
        e = timing[g]
        (e == 0 || (has_ref_cohort && e == ref_cohort)) && continue
        l = sub_time_id[i] - e
        l == reference_period && continue
        ri = get(evt_pos, l, 0)
        ri > 0 || continue
        k = get(col_of, (e, l), 0)
        (k > 0 && N_l[ri] > zero(T)) || continue
        Phi_w[unit_pos[g], ri] += (beta[k] - att[ri]) / N_l[ri]
    end
    Phi_w
end

# Helper: build per-unit (and per-time / per-obs) aggregated regression influence scores for
# Sun & Abraham so cohort-share uncertainty Φ_w combines seamlessly with regression uncertainty
# (including the cross-term Φ_β'Φ_w + Φ_w'Φ_β) while preserving exact `_did_vcov` FE DoF scaling.
function _sa_regression_vcov_with_weights(X_dm::Matrix{T}, resid::Vector{T},
                                          XtX_inv::Matrix{T}, Omega_full::Matrix{T},
                                          sub_group_id::Vector{Int}, sub_time_id::Vector{Int},
                                          cluster::Symbol, n_u_abs::Int, n_t_abs::Int,
                                          Phi_w::Matrix{T}, unit_pos::Dict{Int,Int}) where {T<:AbstractFloat}
    N_sub, P = size(X_dm)
    E = size(Omega_full, 1)

    # Per-observation aggregated regression influence: score_reg[i, :] = (Omega_full * XtX_inv * X_dm[i, :]) * resid[i]
    # Note: S_obs * S_obs' summed by cluster with c_dof == Omega_full * V_all * Omega_full' exactly.
    M_proj = Omega_full * XtX_inv               # E × P
    S_obs = (X_dm * M_proj') .* resid           # N_sub × E

    # Per-unit regression score matrix (n_u × E)
    n_u = length(unit_pos)
    S_unit_reg = zeros(T, n_u, E)
    @inbounds for i in 1:N_sub
        ui = unit_pos[sub_group_id[i]]
        for ri in 1:E
            S_unit_reg[ui, ri] += S_obs[i, ri]
        end
    end

    # Finite-sample FE DoF factor for unit clustering (matches _did_vcov / _cluster_vcov)
    abs_u = (n_u_abs > 0 && n_t_abs > 0) ? max(n_t_abs - 1, 0) : n_t_abs
    g_u = n_u > 1 ? T(n_u) / T(n_u - 1) : one(T)
    c_u = g_u * T(max(N_sub - 1, 1)) / T(max(N_sub - P - abs_u, 1))

    if cluster == :unit
        # Combined per-unit score: sqrt(c_u) * S_unit_reg + Phi_w (exact PSD; reduces identically
        # to Omega * V * Omega' when Phi_w == 0, e.g., single cohort or homogeneous CATT).
        S_tot = sqrt(c_u) .* S_unit_reg .+ Phi_w
        V = S_tot' * S_tot
        return Matrix{T}((V .+ V') ./ 2)
    else
        # For :time / :twoway: exact regression covariance Omega * V_all * Omega' (preserving
        # full design column count P) plus unit-level cohort-share variance and cross-term
        # (Sun & Abraham 2021, Prop. 5).
        V_all = _did_vcov(X_dm, resid, sub_group_id, sub_time_id, cluster;
                          n_absorbed_unit=n_u_abs, n_absorbed_time=n_t_abs)
        V_reg = Omega_full * V_all * Omega_full'
        V_w = Phi_w' * Phi_w
        cross = S_unit_reg' * Phi_w
        V = V_reg .+ V_w .+ cross .+ cross'
        V = (V .+ V') ./ 2
        ev = eigvals(Symmetric(V))
        if any(ev .< zero(T))
            F = eigen(Symmetric(V))
            V = F.vectors * Diagonal(max.(F.values, zero(T))) * F.vectors'
            V = (V .+ V') ./ 2
        end
        return Matrix{T}(V)
    end
end

function _estimate_sun_abraham(pd::PanelData{T}, outcome_col::Int, treat_col::Int;
                                leads::Int=0, horizon::Int=5,
                                covariate_cols::Vector{Int}=Int[],
                                control_group::Symbol=:never_treated,
                                cluster::Symbol=:unit,
                                conf_level::Real=DEFAULT_CI_MICRO) where {T<:AbstractFloat}
    _validate_conf_level(conf_level)
    timing = _extract_did_timing(pd, treat_col)

    # Identify cohorts and control groups
    cohorts = _cohort_set(timing)
    _require_cohorts(cohorts, "Sun-Abraham")
    n_cohorts = length(cohorts)

    never_treated = Set(g for (g, t) in timing if t == 0)
    if control_group == :never_treated
        isempty(never_treated) &&
            throw(ArgumentError("No never-treated units found. Use control_group=:not_yet_treated"))
    end

    treated_groups = [g for (g, t) in timing if t != 0]
    n_treated = length(treated_groups)
    n_control = length(never_treated)

    all_times = sort(unique(pd.time_id))
    n_times = length(all_times)

    # Event-time grid respecting panel cadence dt (matches twfe.jl / callaway_santanna.jl / bjs.jl)
    grid_vals = sort(unique(vcat(unique(pd.time_id), cohorts)))
    dt = _panel_time_step(grid_vals)
    reference_period = -dt
    event_times_all = collect((-leads * dt):dt:(horizon * dt))
    n_evt_all = length(event_times_all)

    # -----------------------------------------------------------------
    # Sun & Abraham (2021, §4.1) interaction-weighted estimator:
    # - control_group=:never_treated: saturated cohort × relative-period dummies for ALL
    #   l != -1; never-treated units serve as the sole clean control cohort.
    # - control_group=:not_yet_treated:
    #   (a) If no never-treated units exist, drop t >= E_max so last-treated cohort E_max
    #       serves as clean control over t < E_max (saturated regression).
    #   (b) If never-treated units exist (H3), post-treatment CATTs (l >= 0) omit pre-treatment
    #       indicators so ALL untreated observations (never-treated + not-yet-treated t < E_i)
    #       pool as clean controls for λ_t, while pre-treatment leads (l < -1) are estimated on
    #       the untreated subsample Ω₀ and combined via joint stacked influence functions!
    # -----------------------------------------------------------------
    has_ref_cohort = isempty(never_treated) && control_group == :not_yet_treated && !isempty(cohorts)
    ref_cohort = has_ref_cohort ? maximum(cohorts) : 0
    pool_nyt = (control_group == :not_yet_treated) && !isempty(never_treated)

    obs_idx = if has_ref_cohort
        findall(<(ref_cohort), pd.time_id)
    else
        collect(1:pd.T_obs)
    end
    isempty(obs_idx) && throw(ArgumentError(
        "Sun-Abraham: no observations precede the last-treated cohort $ref_cohort."))

    sub_group_id = pd.group_id[obs_idx]
    sub_time_id = pd.time_id[obs_idx]
    sub_y = pd.data[obs_idx, outcome_col]
    N_sub = length(obs_idx)
    n_cov = length(covariate_cols)

    all_sub_units = sort(unique(sub_group_id))
    unit_pos = Dict{Int,Int}(g => i for (i, g) in enumerate(all_sub_units))
    n_u_sub = length(all_sub_units)

    if !pool_nyt
        # Saturated path (:never_treated, or :not_yet_treated with last-treated cohort reference)
        cell_counts = Dict{Tuple{Int,Int}, Int}()
        @inbounds for i in 1:N_sub
            e = timing[sub_group_id[i]]
            (e == 0 || (has_ref_cohort && e == ref_cohort)) && continue
            l = sub_time_id[i] - e
            l == reference_period && continue
            key = (e, l)
            cell_counts[key] = get(cell_counts, key, 0) + 1
        end

        col_key = Tuple{Int,Int}[]
        col_of = Dict{Tuple{Int,Int}, Int}()
        sub_times = sort(unique(sub_time_id))
        for e in cohorts
            (has_ref_cohort && e == ref_cohort) && continue
            for t in sub_times
                l = t - e
                l == reference_period && continue
                key = (e, l)
                haskey(cell_counts, key) || continue
                if !haskey(col_of, key)
                    push!(col_key, key)
                    col_of[key] = length(col_key)
                end
            end
        end
        K = length(col_key)
        K > 0 || throw(ArgumentError(
            "Sun-Abraham: no identified cohort-by-event-time cells remain (need at least two cohorts or never-treated units)."))

        D = zeros(T, N_sub, K)
        @inbounds for i in 1:N_sub
            e = timing[sub_group_id[i]]
            (e == 0 || (has_ref_cohort && e == ref_cohort)) && continue
            l = sub_time_id[i] - e
            l == reference_period && continue
            k = get(col_of, (e, l), 0)
            k > 0 && (D[i, k] = one(T))
        end

        X_raw = n_cov > 0 ? hcat(D, pd.data[obs_idx, covariate_cols]) : D
        y_dm = _double_demean(sub_y, sub_group_id, sub_time_id)
        X_dm = _double_demean_matrix(X_raw, sub_group_id, sub_time_id)
        XtX_inv = Matrix{T}(robust_inv(X_dm' * X_dm; silent=true))
        beta_all = XtX_inv * (X_dm' * y_dm)
        resid = y_dm .- X_dm * beta_all
        n_u_abs = n_u_sub
        n_t_abs = length(unique(sub_time_id))
        beta = beta_all[1:K]

        att = zeros(T, n_evt_all)
        omitted_evt = fill(false, n_evt_all)
        Omega_full = zeros(T, n_evt_all, K + n_cov)
        for (ri, l) in enumerate(event_times_all)
            l == reference_period && continue
            present = [(e, col_of[(e, l)]) for e in cohorts if haskey(col_of, (e, l))]
            if isempty(present)
                att[ri] = T(NaN)
                omitted_evt[ri] = true
                continue
            end
            sizes = T[cell_counts[(e, l)] for (e, _) in present]
            w = sizes ./ sum(sizes)
            for (m, (_, k)) in enumerate(present)
                att[ri] += w[m] * beta[k]
                Omega_full[ri, k] = w[m]
            end
        end

        Phi_w = _sa_weight_influence(sub_group_id, sub_time_id, timing, col_of, beta, att,
                                     event_times_all, reference_period, cell_counts, cohorts,
                                     unit_pos, has_ref_cohort, ref_cohort)
        att_vcov = _sa_regression_vcov_with_weights(X_dm, resid, XtX_inv, Omega_full,
                                                    sub_group_id, sub_time_id, cluster,
                                                    n_u_abs, n_t_abs, Phi_w, unit_pos)

        group_time_att = fill(T(NaN), n_cohorts, n_times)
        cell_ng_mat = zeros(T, n_cohorts, n_times)
        for (ci, e) in enumerate(cohorts)
            for (ti, t) in enumerate(all_times)
                l = t - e
                k = get(col_of, (e, l), 0)
                if k > 0
                    group_time_att[ci, ti] = beta[k]
                    cell_ng_mat[ci, ti] = T(cell_counts[(e, l)])
                end
            end
        end
    else
        # Not-yet-treated control path with never-treated units present (H3):
        # 1) Post-treatment regression (l >= 0): omits pre-treatment indicators so ALL untreated
        #    observations (never-treated + not-yet-treated t < E_i) pool into λ_t.
        # 2) Pre-treatment leads (l < -1, if leads > 1): estimated on untreated subsample Ω₀
        #    with cohort × pre-event-time dummies (reference l = -1).
        # 3) Joint covariance via stacked cluster influence functions + B2 cohort-share term.
        sub_times = sort(unique(sub_time_id))
        post_counts = Dict{Tuple{Int,Int}, Int}()
        @inbounds for i in 1:N_sub
            e = timing[sub_group_id[i]]
            e == 0 && continue
            l = sub_time_id[i] - e
            l >= 0 || continue
            key = (e, l)
            post_counts[key] = get(post_counts, key, 0) + 1
        end
        post_key = Tuple{Int,Int}[]
        post_col_of = Dict{Tuple{Int,Int}, Int}()
        for e in cohorts, t in sub_times
            l = t - e
            l >= 0 || continue
            key = (e, l)
            haskey(post_counts, key) || continue
            if !haskey(post_col_of, key)
                push!(post_key, key)
                post_col_of[key] = length(post_key)
            end
        end
        K_post = length(post_key)
        K_post > 0 || throw(ArgumentError(
            "Sun-Abraham: no identified post-treatment cohort-by-event-time cells remain."))

        D_post = zeros(T, N_sub, K_post)
        @inbounds for i in 1:N_sub
            e = timing[sub_group_id[i]]
            e == 0 && continue
            l = sub_time_id[i] - e
            l >= 0 || continue
            k = get(post_col_of, (e, l), 0)
            k > 0 && (D_post[i, k] = one(T))
        end
        X_post_raw = n_cov > 0 ? hcat(D_post, pd.data[obs_idx, covariate_cols]) : D_post
        y_post_dm = _double_demean(sub_y, sub_group_id, sub_time_id)
        X_post_dm = _double_demean_matrix(X_post_raw, sub_group_id, sub_time_id)
        XtX_post_inv = Matrix{T}(robust_inv(X_post_dm' * X_post_dm; silent=true))
        beta_post_all = XtX_post_inv * (X_post_dm' * y_post_dm)
        resid_post = y_post_dm .- X_post_dm * beta_post_all
        beta_post = beta_post_all[1:K_post]

        att = zeros(T, n_evt_all)
        omitted_evt = fill(false, n_evt_all)
        Omega_post = zeros(T, n_evt_all, K_post + n_cov)
        group_time_att = fill(T(NaN), n_cohorts, n_times)
        cell_ng_mat = zeros(T, n_cohorts, n_times)

        for (ri, l) in enumerate(event_times_all)
            l < 0 && continue
            present = [(e, post_col_of[(e, l)]) for e in cohorts if haskey(post_col_of, (e, l))]
            if isempty(present)
                att[ri] = T(NaN)
                omitted_evt[ri] = true
                continue
            end
            sizes = T[post_counts[(e, l)] for (e, _) in present]
            w = sizes ./ sum(sizes)
            for (m, (_, k)) in enumerate(present)
                att[ri] += w[m] * beta_post[k]
                Omega_post[ri, k] = w[m]
            end
        end
        for (ci, e) in enumerate(cohorts), (ti, t) in enumerate(all_times)
            l = t - e
            l >= 0 || continue
            k = get(post_col_of, (e, l), 0)
            if k > 0
                group_time_att[ci, ti] = beta_post[k]
                cell_ng_mat[ci, ti] = T(post_counts[(e, l)])
            end
        end

        # Stacked observation-level influence matrix across post & pre equations (N_sub × n_evt_all)
        M_post = Omega_post * XtX_post_inv
        S_obs_post = (X_post_dm * M_post') .* resid_post

        # Scale post scores by exact FE DoF factor per cluster level
        n_t_sub = length(unique(sub_time_id))
        P_post = K_post + n_cov

        # Pre-treatment leads on untreated subsample Ω₀ (t < E_i or E_i == 0)
        pre_ris = [ri for (ri, l) in enumerate(event_times_all) if l < 0 && l != reference_period]
        S_obs_pre = zeros(T, N_sub, n_evt_all)
        P_pre = 0
        N_pre_obs = 0
        n_u_pre = 0
        n_t_pre = 0
        pre_col_of = Dict{Tuple{Int,Int}, Int}()
        pre_counts = Dict{Tuple{Int,Int}, Int}()
        beta_pre = T[]

        if !isempty(pre_ris)
            untreat_pos = [i for i in 1:N_sub if timing[sub_group_id[i]] == 0 || sub_time_id[i] < timing[sub_group_id[i]]]
            N_pre_obs = length(untreat_pos)
            if N_pre_obs > 0
                ug_pre = sub_group_id[untreat_pos]
                ut_pre = sub_time_id[untreat_pos]
                uy_pre = sub_y[untreat_pos]
                pre_times_sub = sort(unique(ut_pre))
                @inbounds for i in 1:N_pre_obs
                    e = timing[ug_pre[i]]
                    e == 0 && continue
                    l = ut_pre[i] - e
                    (l < 0 && l != reference_period) || continue
                    key = (e, l)
                    pre_counts[key] = get(pre_counts, key, 0) + 1
                end
                pre_key = Tuple{Int,Int}[]
                for e in cohorts, t in pre_times_sub
                    l = t - e
                    (l < 0 && l != reference_period) || continue
                    key = (e, l)
                    haskey(pre_counts, key) || continue
                    if !haskey(pre_col_of, key)
                        push!(pre_key, key)
                        pre_col_of[key] = length(pre_key)
                    end
                end
                K_pre = length(pre_key)
                if K_pre > 0
                    D_pre = zeros(T, N_pre_obs, K_pre)
                    @inbounds for i in 1:N_pre_obs
                        e = timing[ug_pre[i]]
                        e == 0 && continue
                        l = ut_pre[i] - e
                        k = get(pre_col_of, (e, l), 0)
                        k > 0 && (D_pre[i, k] = one(T))
                    end
                    X_pre_raw = n_cov > 0 ? hcat(D_pre, pd.data[obs_idx[untreat_pos], covariate_cols]) : D_pre
                    y_pre_dm = _double_demean(uy_pre, ug_pre, ut_pre)
                    X_pre_dm = _double_demean_matrix(X_pre_raw, ug_pre, ut_pre)
                    XtX_pre_inv = Matrix{T}(robust_inv(X_pre_dm' * X_pre_dm; silent=true))
                    beta_pre_all = XtX_pre_inv * (X_pre_dm' * y_pre_dm)
                    resid_pre = y_pre_dm .- X_pre_dm * beta_pre_all
                    beta_pre = beta_pre_all[1:K_pre]
                    P_pre = K_pre + n_cov
                    n_u_pre = length(unique(ug_pre))
                    n_t_pre = length(unique(ut_pre))

                    Omega_pre = zeros(T, n_evt_all, P_pre)
                    for ri in pre_ris
                        l = event_times_all[ri]
                        present = [(e, pre_col_of[(e, l)]) for e in cohorts if haskey(pre_col_of, (e, l))]
                        if isempty(present)
                            att[ri] = T(NaN)
                            omitted_evt[ri] = true
                            continue
                        end
                        sizes = T[pre_counts[(e, l)] for (e, _) in present]
                        w = sizes ./ sum(sizes)
                        for (m, (_, k)) in enumerate(present)
                            att[ri] += w[m] * beta_pre[k]
                            Omega_pre[ri, k] = w[m]
                        end
                    end
                    for (ci, e) in enumerate(cohorts), (ti, t) in enumerate(all_times)
                        l = t - e
                        (l < 0 && l != reference_period) || continue
                        k = get(pre_col_of, (e, l), 0)
                        if k > 0
                            group_time_att[ci, ti] = beta_pre[k]
                            cell_ng_mat[ci, ti] = T(pre_counts[(e, l)])
                        end
                    end
                    M_pre = Omega_pre * XtX_pre_inv
                    S_pre_local = (X_pre_dm * M_pre') .* resid_pre
                    @inbounds for (j, orig_i) in enumerate(untreat_pos)
                        for ri in pre_ris
                            S_obs_pre[orig_i, ri] = S_pre_local[j, ri]
                        end
                    end
                else
                    for ri in pre_ris
                        att[ri] = T(NaN)
                        omitted_evt[ri] = true
                    end
                end
            end
        end

        # Cohort-share weight-estimation influence across both post and pre event times (B2)
        Phi_w = _sa_weight_influence(sub_group_id, sub_time_id, timing, post_col_of, beta_post, att,
                                     event_times_all, reference_period, post_counts, cohorts,
                                     unit_pos, false, 0)
        if !isempty(beta_pre)
            Phi_w_pre = _sa_weight_influence(sub_group_id, sub_time_id, timing, pre_col_of, beta_pre, att,
                                             event_times_all, reference_period, pre_counts, cohorts,
                                             unit_pos, false, 0)
            Phi_w .+= Phi_w_pre
        end

        # Combine stacked post + pre observation scores with exact per-block FE DoF scaling
        _sa_dof_scale(N_b, P_b, G_c, n_abs_b) = begin
            gf = G_c > 1 ? T(G_c) / T(G_c - 1) : one(T)
            sqrt(gf * T(max(N_b - 1, 1)) / T(max(N_b - P_b - n_abs_b, 1)))
        end
        abs_u_post = max(n_t_sub - 1, 0)
        abs_t_post = max(n_u_sub - 1, 0)
        abs_h_post = max(n_u_sub + n_t_sub - 1, 0)
        abs_u_pre = (n_u_pre > 0 && n_t_pre > 0) ? max(n_t_pre - 1, 0) : 0
        abs_t_pre = (n_u_pre > 0 && n_t_pre > 0) ? max(n_u_pre - 1, 0) : 0
        abs_h_pre = (n_u_pre > 0 && n_t_pre > 0) ? max(n_u_pre + n_t_pre - 1, 0) : 0

        function _accum_cluster_mat(ids::Vector{Int}, sc_post::T, sc_pre::T)
            cmap = _group_index_map(ids)
            G_c = length(cmap)
            M_c = zeros(T, G_c, n_evt_all)
            row = 0
            @inbounds for idx in values(cmap)
                row += 1
                for i in idx
                    for ri in 1:n_evt_all
                        M_c[row, ri] += sc_post * S_obs_post[i, ri] + sc_pre * S_obs_pre[i, ri]
                    end
                end
            end
            M_c
        end

        sc_u_post = _sa_dof_scale(N_sub, P_post, n_u_sub, abs_u_post)
        sc_u_pre = P_pre > 0 ? _sa_dof_scale(N_pre_obs, P_pre, n_u_pre, abs_u_pre) : zero(T)

        S_unit_reg = zeros(T, n_u_sub, n_evt_all)
        @inbounds for i in 1:N_sub
            ui = unit_pos[sub_group_id[i]]
            for ri in 1:n_evt_all
                S_unit_reg[ui, ri] += sc_u_post * S_obs_post[i, ri] + sc_u_pre * S_obs_pre[i, ri]
            end
        end

        if cluster == :unit
            S_tot = S_unit_reg .+ Phi_w
            V_u = S_tot' * S_tot
            att_vcov = Matrix{T}((V_u .+ V_u') ./ 2)
        elseif cluster == :time
            sc_t_post = _sa_dof_scale(N_sub, P_post, n_t_sub, abs_t_post)
            sc_t_pre = P_pre > 0 ? _sa_dof_scale(N_pre_obs, P_pre, n_t_pre, abs_t_pre) : zero(T)
            M_t = _accum_cluster_mat(sub_time_id, sc_t_post, sc_t_pre)
            V_reg = M_t' * M_t
            S_u_raw = zeros(T, n_u_sub, n_evt_all)
            @inbounds for i in 1:N_sub
                ui = unit_pos[sub_group_id[i]]
                for ri in 1:n_evt_all
                    S_u_raw[ui, ri] += S_obs_post[i, ri] + S_obs_pre[i, ri]
                end
            end
            cross = S_u_raw' * Phi_w
            att_vcov = V_reg .+ (Phi_w' * Phi_w) .+ cross .+ cross'
            att_vcov = (att_vcov .+ att_vcov') ./ 2
            ev = eigvals(Symmetric(att_vcov))
            if any(ev .< zero(T))
                F = eigen(Symmetric(att_vcov))
                att_vcov = F.vectors * Diagonal(max.(F.values, zero(T))) * F.vectors'
            end
            att_vcov = Matrix{T}((att_vcov .+ att_vcov') ./ 2)
        else  # :twoway
            sc_t_post = _sa_dof_scale(N_sub, P_post, n_t_sub, abs_t_post)
            sc_t_pre = P_pre > 0 ? _sa_dof_scale(N_pre_obs, P_pre, n_t_pre, abs_t_pre) : zero(T)
            sc_h_post = _sa_dof_scale(N_sub, P_post, N_sub, abs_h_post)
            sc_h_pre = P_pre > 0 ? _sa_dof_scale(N_pre_obs, P_pre, N_pre_obs, abs_h_pre) : zero(T)
            M_t = _accum_cluster_mat(sub_time_id, sc_t_post, sc_t_pre)
            M_h = sc_h_post .* S_obs_post .+ sc_h_pre .* S_obs_pre
            V_reg = (S_unit_reg' * S_unit_reg) .+ (M_t' * M_t) .- (M_h' * M_h)
            S_u_raw = zeros(T, n_u_sub, n_evt_all)
            @inbounds for i in 1:N_sub
                ui = unit_pos[sub_group_id[i]]
                for ri in 1:n_evt_all
                    S_u_raw[ui, ri] += S_obs_post[i, ri] + S_obs_pre[i, ri]
                end
            end
            cross = S_u_raw' * Phi_w
            att_vcov = V_reg .+ (Phi_w' * Phi_w) .+ cross .+ cross'
            att_vcov = (att_vcov .+ att_vcov') ./ 2
            ev = eigvals(Symmetric(att_vcov))
            if any(ev .< zero(T))
                F = eigen(Symmetric(att_vcov))
                att_vcov = F.vectors * Diagonal(max.(F.values, zero(T))) * F.vectors'
            end
            att_vcov = Matrix{T}((att_vcov .+ att_vcov') ./ 2)
        end
    end

    att_vcov = Matrix{T}((att_vcov .+ att_vcov') ./ 2)
    se = _safe_diag_se(att_vcov)
    for ri in 1:n_evt_all
        omitted_evt[ri] && (se[ri] = T(NaN))
    end

    # Confidence intervals
    z = T(_conf_z(conf_level))
    ci_lower = att .- z .* se
    ci_upper = att .+ z .* se

    # Overall ATT: equal-weighted mean of identified post ATTs; SE via full V_post.
    post_idx = findall(>=(0), event_times_all)
    valid_post = [idx for idx in post_idx if !omitted_evt[idx] && isfinite(att[idx])]
    if !isempty(valid_post)
        n_post = length(valid_post)
        overall_att = mean(att[valid_post])
        wv = fill(one(T) / n_post, n_post)
        Vp = att_vcov[valid_post, valid_post]
        overall_se = sqrt(max(dot(wv, Vp * wv), zero(T)))
    else
        overall_att = zero(T)
        overall_se = zero(T)
    end

    DIDResult{T}(att, se, ci_lower, ci_upper, event_times_all, reference_period,
                 group_time_att, cohorts, overall_att, overall_se,
                 N_sub, pd.n_groups, n_treated, n_control,
                 :sun_abraham, pd.varnames[outcome_col], pd.varnames[treat_col],
                 control_group, cluster, T(conf_level), att_vcov, :universal;
                 omitted=omitted_evt, depvar=pd.varnames[outcome_col],
                 band_type=:pointwise, crit_value=z,
                 group_time_axis=:calendar, all_times=all_times,
                 cell_ng=cell_ng_mat)
end
