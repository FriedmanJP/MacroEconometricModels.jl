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
function _estimate_sun_abraham(pd::PanelData{T}, outcome_col::Int, treat_col::Int;
                                leads::Int=0, horizon::Int=5,
                                covariate_cols::Vector{Int}=Int[],
                                control_group::Symbol=:never_treated,
                                cluster::Symbol=:unit,
                                conf_level::Real=DEFAULT_CI_MICRO) where {T<:AbstractFloat}
    _validate_conf_level(conf_level)
    timing = _extract_treatment_timing(pd, treat_col)

    # Override timing with cohort_id if present
    if pd.cohort_id !== nothing
        for g in 1:pd.n_groups
            mask = pd.group_id .== g
            timing[g] = pd.cohort_id[findfirst(mask)]
        end
    end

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

    reference_period = -1
    event_times_all = collect(-leads:horizon)
    n_evt_all = length(event_times_all)

    # -----------------------------------------------------------------
    # ONE joint saturated interaction-weighted regression (Sun-Abraham 2021, §4.1):
    #   Y_it = α_i + λ_t + Σ_e Σ_{l≠-1} δ_{e,l}·1{cohort_i=e}·1{t-e=l} + X_it'γ + ε_it
    # When there are no never-treated units under :not_yet_treated, the last-treated
    # cohort E_max = max(cohorts) serves as the clean control ONLY over periods t < E_max;
    # observations with t >= E_max are unidentified and MUST be dropped so λ_t does not
    # absorb E_max's treatment effect and contaminate earlier cohorts.
    # -----------------------------------------------------------------
    has_ref_cohort = isempty(never_treated) && control_group == :not_yet_treated && !isempty(cohorts)
    ref_cohort = has_ref_cohort ? maximum(cohorts) : 0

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

    # Record observed (cohort, relative_period) cell counts in the estimation sample
    cell_counts = Dict{Tuple{Int,Int}, Int}()
    @inbounds for i in 1:N_sub
        e = timing[sub_group_id[i]]
        (e == 0 || (has_ref_cohort && e == ref_cohort)) && continue
        l = sub_time_id[i] - e
        l == reference_period && continue
        key = (e, l)
        cell_counts[key] = get(cell_counts, key, 0) + 1
    end

    col_key = Tuple{Int,Int}[]                 # column k ↔ (cohort e, relative period l)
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

    n_cov = length(covariate_cols)
    X_raw = n_cov > 0 ? hcat(D, pd.data[obs_idx, covariate_cols]) : D

    # Double-demean (unit + time FE) then OLS; ONE joint clustered covariance V with FE dof.
    y_dm = _double_demean(sub_y, sub_group_id, sub_time_id)
    X_dm = _double_demean_matrix(X_raw, sub_group_id, sub_time_id)
    beta_all = robust_inv(X_dm' * X_dm; silent=true) * (X_dm' * y_dm)
    resid = y_dm - X_dm * beta_all
    n_u_abs = length(unique(sub_group_id))
    n_t_abs = length(unique(sub_time_id))
    V_all = _did_vcov(X_dm, resid, sub_group_id, sub_time_id, cluster;
                      n_absorbed_unit=n_u_abs, n_absorbed_time=n_t_abs)
    beta = beta_all[1:K]
    V = V_all[1:K, 1:K]

    # -----------------------------------------------------------------
    # Aggregate to event-time ATTs with PERIOD-SPECIFIC observed cohort-share weights.
    # Unidentified horizons (no observed treated cohort with clean controls) are marked
    # NaN / omitted rather than silently collapsing to 0.0.
    # -----------------------------------------------------------------
    att = zeros(T, n_evt_all)
    omitted_evt = fill(false, n_evt_all)
    Omega = zeros(T, n_evt_all, K)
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
            Omega[ri, k] = w[m]
        end
    end

    att_vcov = Omega * V * Omega'
    att_vcov = (att_vcov .+ att_vcov') ./ 2
    se = sqrt.(max.(diag(att_vcov), zero(T)))
    for ri in 1:n_evt_all
        omitted_evt[ri] && (se[ri] = T(NaN))
    end

    # Group-time (cohort × event-time) coefficient matrix for output.
    group_time_att = zeros(T, n_cohorts, n_evt_all)
    for (ci, e) in enumerate(cohorts)
        for (ri, l) in enumerate(event_times_all)
            k = get(col_of, (e, l), 0)
            if k > 0
                group_time_att[ci, ri] = beta[k]
            end
        end
    end

    # Confidence intervals
    z = T(quantile(Normal(), 1 - (1 - conf_level) / 2))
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
                 omitted=omitted_evt, depvar=pd.varnames[outcome_col])
end
