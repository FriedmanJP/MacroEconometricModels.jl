# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Borusyak, Jaravel & Spiess (2024) imputation estimator for staggered DiD.

Estimates unit and time fixed effects on the untreated subsample, imputes
counterfactual Y(0) for treated observations, and aggregates cell-level
treatment effects to event-time ATTs with cohort-size weights.

# References
- Borusyak, K., Jaravel, X. & Spiess, J. (2024). *REStat* 106(2), 391-401.
"""


"""
    _estimate_bjs(pd::PanelData{T}, outcome_col::Int, treat_col::Int;
                   leads::Int=0, horizon::Int=5,
                   control_group::Symbol=:never_treated,
                   cluster::Symbol=:unit,
                   conf_level::Real=DEFAULT_CI_MICRO) where {T<:AbstractFloat}

Internal Borusyak-Jaravel-Spiess (2024) imputation DiD estimator.

# Algorithm
1. Identify untreated observations (never-treated or not-yet-treated at time t)
2. Estimate unit FE (alpha_i) and time FE (gamma_t) iteratively on untreated subsample
3. Impute counterfactual Y(0) = alpha_hat_i + gamma_hat_t for treated observations
4. Compute cell-level treatment effect tau_{it} = Y_{it} - Y(0)_{it}
5. Compute group-time ATT as mean tau per (cohort, time) cell
6. Aggregate to event-time ATTs using cohort-size weights
7. SEs via diagonal influence function approximation

# Arguments
- `pd`: Panel data with outcome and treatment timing columns
- `outcome_col`: Column index of outcome variable
- `treat_col`: Column index of treatment timing variable

# Keyword Arguments
- `leads`: Number of pre-treatment periods (default: 0)
- `horizon`: Post-treatment horizon (default: 5)
- `control_group`: `:never_treated` (default) or `:not_yet_treated`
- `cluster`: SE clustering: `:unit`, `:time`, `:twoway` (default: `:unit`)
- `conf_level`: Confidence level (default: `0.90`, `DEFAULT_CI_MICRO`)

# Returns
`DIDResult{T}` with event-study ATTs, SEs, CIs, and group-time ATTs.

# References
- Borusyak, K., Jaravel, X. & Spiess, J. (2024). *REStat* 106(2), 391-401.
"""
function _estimate_bjs(pd::PanelData{T}, outcome_col::Int, treat_col::Int;
                        leads::Int=0, horizon::Int=5,
                        covariate_cols::Vector{Int}=Int[],
                        control_group::Symbol=:never_treated,
                        cluster::Symbol=:unit,
                        conf_level::Real=DEFAULT_CI_MICRO) where {T<:AbstractFloat}
    _validate_conf_level(conf_level)
    cluster in (:unit, :time, :twoway, :none) ||
        throw(ArgumentError("BJS cluster must be :unit, :time, :twoway, or :none, got :$cluster"))

    timing = _extract_treatment_timing(pd, treat_col)

    # Override timing with cohort_id if present
    if pd.cohort_id !== nothing
        for g in 1:pd.n_groups
            mask = pd.group_id .== g
            timing[g] = pd.cohort_id[findfirst(mask)]
        end
    end

    all_times = sort(unique(pd.time_id))
    n_times = length(all_times)

    # Identify cohorts and control groups
    cohorts = _cohort_set(timing)
    _require_cohorts(cohorts, "Borusyak-Jaravel-Spiess")
    never_treated = [g for (g, t) in timing if t == 0]
    n_cohorts = length(cohorts)
    n_control = length(never_treated)

    if control_group == :never_treated && n_control == 0
        throw(ArgumentError("No never-treated units found. Use control_group=:not_yet_treated"))
    end

    n_treated = length([g for (g, t) in timing if t != 0])
    n_cov = length(covariate_cols)

    # =========================================================================
    # Step 1: Build panel lookup and partition untreated (Ω₀) vs treated (Ω₁)
    # =========================================================================
    panel_row = Dict{Int, Dict{Int, Int}}()
    for i in 1:pd.T_obs
        g = pd.group_id[i]
        t = pd.time_id[i]
        if !haskey(panel_row, g)
            panel_row[g] = Dict{Int, Int}()
        end
        panel_row[g][t] = i
    end

    all_groups = sort(unique(pd.group_id))

    control_y = T[]
    control_g = Int[]
    control_t = Int[]
    control_rows = Int[]

    treated_y = T[]
    treated_g = Int[]
    treated_t = Int[]
    treated_cohort = Int[]
    treated_rows = Int[]

    for g in all_groups
        g_time = timing[g]
        haskey(panel_row, g) || continue
        for t in all_times
            haskey(panel_row[g], t) || continue
            ridx = panel_row[g][t]
            y_val = pd.data[ridx, outcome_col]

            if g_time == 0 || g_time > t
                # In BJS (2024), ALL untreated (i, t) cells form Ω₀ for FE estimation
                push!(control_y, y_val)
                push!(control_g, g)
                push!(control_t, t)
                push!(control_rows, ridx)
            else
                push!(treated_y, y_val)
                push!(treated_g, g)
                push!(treated_t, t)
                push!(treated_cohort, g_time)
                push!(treated_rows, ridx)
            end
        end
    end

    n_ctrl = length(control_y)
    n_treat = length(treated_y)

    if n_ctrl == 0
        throw(ArgumentError("No untreated observations found for FE estimation"))
    end

    # =========================================================================
    # Step 2: Exact two-way FE (+ covariates) solve on untreated subsample Ω₀
    # =========================================================================
    ctrl_groups_unique = sort(unique(control_g))
    ctrl_times_unique = sort(unique(control_t))
    ctrl_U = length(ctrl_groups_unique)
    ctrl_P = length(ctrl_times_unique)
    K_fe = ctrl_U + ctrl_P + n_cov
    unit_col = Dict(g => i for (i, g) in enumerate(ctrl_groups_unique))
    time_col = Dict(t => ctrl_U + j for (j, t) in enumerate(ctrl_times_unique))

    X0 = zeros(T, n_ctrl, K_fe)
    @inbounds for o in 1:n_ctrl
        X0[o, unit_col[control_g[o]]] = one(T)
        X0[o, time_col[control_t[o]]] = one(T)
        if n_cov > 0
            ridx = control_rows[o]
            for c in 1:n_cov
                X0[o, ctrl_U + ctrl_P + c] = pd.data[ridx, covariate_cols[c]]
            end
        end
    end
    G0 = Matrix{T}(X0' * X0)
    Mpinv = Matrix{T}(robust_inv(Hermitian(G0); silent=true))  # handles rank-1 deficiency
    beta_fe = Mpinv * (X0' * control_y)
    resid0 = control_y .- X0 * beta_fe
    dof0 = max(n_ctrl - (ctrl_U + ctrl_P - 1 + n_cov), 1)
    sigma2 = sum(abs2, resid0) / dof0

    _treat_row!(x, g, t, ridx) = begin
        fill!(x, zero(T))
        haskey(unit_col, g) && (x[unit_col[g]] = one(T))
        haskey(time_col, t) && (x[time_col[t]] = one(T))
        if n_cov > 0
            @inbounds for c in 1:n_cov
                x[ctrl_U + ctrl_P + c] = pd.data[ridx, covariate_cols[c]]
            end
        end
        x
    end

    # =========================================================================
    # Step 3: Impute counterfactual ONLY for identified treated cells (BJS Prop. 1)
    # A cell (g, t) is identified iff both α_g and γ_t are estimated from Ω₀ AND
    # its design row lies in row(X0) (guards disconnected bipartite graphs and t >= max(g)).
    # =========================================================================
    tau = fill(T(NaN), n_treat)
    identified = falses(n_treat)
    xrow = zeros(T, K_fe)
    for k in 1:n_treat
        g = treated_g[k]
        t = treated_t[k]
        if haskey(unit_col, g) && haskey(time_col, t)
            _treat_row!(xrow, g, t, treated_rows[k])
            proj_err = norm(xrow .- G0 * (Mpinv * xrow))
            if proj_err <= T(1e-6) * max(one(T), norm(xrow))
                tau[k] = treated_y[k] - dot(xrow, beta_fe)
                identified[k] = true
            end
        end
    end

    # =========================================================================
    # Step 4: Group-time ATT: average identified tau per (cohort, time) cell
    # =========================================================================
    group_time_att = fill(T(NaN), n_cohorts, n_times)
    treated_by_cell = Dict{Tuple{Int,Int}, Vector{Int}}()
    for k in 1:n_treat
        identified[k] || continue
        push!(get!(() -> Int[], treated_by_cell, (treated_cohort[k], treated_t[k])), k)
    end

    for (ci, g_time) in enumerate(cohorts)
        for (ti, t) in enumerate(all_times)
            cell = get(treated_by_cell, (g_time, t), nothing)
            if cell !== nothing
                group_time_att[ci, ti] = mean(@view tau[cell])
            end
        end
    end

    # =========================================================================
    # Step 5: Aggregate to event-time ATTs + BJS (2024) Prop.-6 IF variance
    # Supports :unit, :time, :twoway (Cameron-Gelbach-Miller), and :none (homoskedastic).
    # =========================================================================
    reference_period = -1
    event_times_all = collect(-leads:horizon)
    E = length(event_times_all)
    att_agg = zeros(T, E)
    omitted_evt = fill(false, E)

    evt_of = [treated_t[k] - treated_cohort[k] for k in 1:n_treat]
    We_mat = zeros(T, K_fe, E)
    Ne_vec = zeros(Int, E)

    need_unit = cluster === :unit || cluster === :twoway
    need_time = cluster === :time || cluster === :twoway
    need_obs = cluster === :twoway

    all_units = sort(unique(vcat(treated_g, control_g)))
    unit_idx = Dict(g => i for (i, g) in enumerate(all_units))
    all_t_obs = sort(unique(vcat(treated_t, control_t)))
    time_idx = Dict(t => i for (i, t) in enumerate(all_t_obs))

    Psi_unit = need_unit ? zeros(T, length(all_units), E) : Matrix{T}(undef, 0, 0)
    Psi_time = need_time ? zeros(T, length(all_t_obs), E) : Matrix{T}(undef, 0, 0)

    # For two-way CGM variance V_unit + V_time - V_het, map each (g, t) observation
    # appearing in treated ∪ untreated to a unique observation index for V_het = Ψ_obs'Ψ_obs.
    obs_idx = Dict{Tuple{Int,Int}, Int}()
    if need_obs
        idx_c = 0
        for o in 1:n_ctrl
            key = (control_g[o], control_t[o])
            if !haskey(obs_idx, key)
                idx_c += 1
                obs_idx[key] = idx_c
            end
        end
        for k in 1:n_treat
            identified[k] || continue
            key = (treated_g[k], treated_t[k])
            if !haskey(obs_idx, key)
                idx_c += 1
                obs_idx[key] = idx_c
            end
        end
    end
    Psi_obs = need_obs ? zeros(T, length(obs_idx), E) : Matrix{T}(undef, 0, 0)

    for (ei, e) in enumerate(event_times_all)
        e == reference_period && continue
        e < 0 && continue  # pre-periods handled via Eq. (8) placebo regression below
        Te = [k for k in 1:n_treat if evt_of[k] == e && identified[k]]
        Ne = length(Te)
        if Ne == 0
            att_agg[ei] = T(NaN)
            omitted_evt[ei] = true
            continue
        end
        Ne_vec[ei] = Ne
        att_agg[ei] = mean(@view tau[Te])

        We = @view We_mat[:, ei]
        for k in Te
            We .+= _treat_row!(xrow, treated_g[k], treated_t[k], treated_rows[k])
        end
        We ./= Ne

        if cluster !== :none
            u_e = Mpinv * We
            proj = X0 * u_e
            for k in Te
                s_k = (tau[k] - att_agg[ei]) / Ne
                need_unit && (Psi_unit[unit_idx[treated_g[k]], ei] += s_k)
                need_time && (Psi_time[time_idx[treated_t[k]], ei] += s_k)
                need_obs && (Psi_obs[obs_idx[(treated_g[k], treated_t[k])], ei] += s_k)
            end
            for o in 1:n_ctrl
                s_o = -proj[o] * resid0[o]
                need_unit && (Psi_unit[unit_idx[control_g[o]], ei] += s_o)
                need_time && (Psi_time[time_idx[control_t[o]], ei] += s_o)
                need_obs && (Psi_obs[obs_idx[(control_g[o], control_t[o])], ei] += s_o)
            end
        end
    end

    # BJS (2024) §4.1 Eq. (8): pre-treatment placebo regression on untreated subsample Ω₀
    pre_eis = [ei for (ei, e) in enumerate(event_times_all) if e < 0 && e != reference_period]
    act_eis = Int[]
    G_pre_inv = Matrix{T}(undef, 0, 0)
    sigma2_pre = zero(T)
    if !isempty(pre_eis)
        D_pre = zeros(T, n_ctrl, length(pre_eis))
        @inbounds for o in 1:n_ctrl
            gt = timing[control_g[o]]
            gt == 0 && continue
            ev = control_t[o] - gt
            for (j, ei) in enumerate(pre_eis)
                if ev == event_times_all[ei]
                    D_pre[o, j] = one(T)
                end
            end
        end
        D_tilde = D_pre .- X0 * (Mpinv * (X0' * D_pre))
        tol_col = T(100) * eps(T) * max(n_ctrl, 1)
        act_cols = [j for j in 1:length(pre_eis) if sum(abs2, @view D_tilde[:, j]) > tol_col]
        if !isempty(act_cols)
            act_eis = pre_eis[act_cols]
            D_act = D_tilde[:, act_cols]
            G_pre_inv = Matrix{T}(robust_inv(Hermitian(D_act' * D_act); silent=true))
            delta_pre = G_pre_inv * (D_act' * resid0)
            att_agg[act_eis] .= delta_pre
            e_pre = resid0 .- D_act * delta_pre
            if cluster !== :none
                S_pre = D_act * G_pre_inv
                @inbounds for o in 1:n_ctrl
                    eo = e_pre[o]
                    ui = need_unit ? unit_idx[control_g[o]] : 0
                    ti = need_time ? time_idx[control_t[o]] : 0
                    oi = need_obs ? obs_idx[(control_g[o], control_t[o])] : 0
                    for (j, ei) in enumerate(act_eis)
                        s_o = S_pre[o, j] * eo
                        need_unit && (Psi_unit[ui, ei] += s_o)
                        need_time && (Psi_time[ti, ei] += s_o)
                        need_obs && (Psi_obs[oi, ei] += s_o)
                    end
                end
            else
                dof_pre = max(n_ctrl - (ctrl_U + ctrl_P - 1 + n_cov) - length(act_eis), 1)
                sigma2_pre = sum(abs2, e_pre) / dof_pre
            end
        end
        for ei in pre_eis
            if !(ei in act_eis)
                att_agg[ei] = T(NaN)
                omitted_evt[ei] = true
            end
        end
    end

    if cluster === :unit
        att_vcov = Psi_unit' * Psi_unit
    elseif cluster === :time
        att_vcov = Psi_time' * Psi_time
    elseif cluster === :twoway
        V_u = Psi_unit' * Psi_unit
        V_t = Psi_time' * Psi_time
        V_h = Psi_obs' * Psi_obs
        att_vcov = V_u .+ V_t .- V_h
        att_vcov = (att_vcov .+ att_vcov') ./ 2
        ev = eigvals(Symmetric(att_vcov))
        if any(ev .< zero(T))
            F = eigen(Symmetric(att_vcov))
            att_vcov = F.vectors * Diagonal(max.(F.values, zero(T))) * F.vectors'
        end
    else
        # Homoskedastic Prop.-6 (:none)
        att_vcov = sigma2 .* (We_mat' * (Mpinv * We_mat))
        for ei in 1:E
            Ne_vec[ei] > 0 && (att_vcov[ei, ei] += sigma2 / Ne_vec[ei])
        end
        if !isempty(act_eis)
            att_vcov[act_eis, act_eis] .= sigma2_pre .* G_pre_inv
        end
    end
    att_vcov = Matrix{T}((att_vcov .+ att_vcov') ./ 2)
    se_agg = sqrt.(max.(diag(att_vcov), zero(T)))
    for ei in 1:E
        omitted_evt[ei] && (se_agg[ei] = T(NaN))
    end

    # =========================================================================
    # Step 6: CIs and overall ATT
    # =========================================================================
    z = T(quantile(Normal(), 1 - (1 - conf_level) / 2))
    ci_lower = att_agg .- z .* se_agg
    ci_upper = att_agg .+ z .* se_agg

    post_idx = findall(>=(0), event_times_all)
    valid_post = [idx for idx in post_idx if !omitted_evt[idx] && isfinite(att_agg[idx])]
    if !isempty(valid_post)
        n_post = length(valid_post)
        overall_att = mean(att_agg[valid_post])
        w = fill(one(T) / n_post, n_post)
        Vp = att_vcov[valid_post, valid_post]
        overall_se = sqrt(max(dot(w, Vp * w), zero(T)))
    else
        overall_att = zero(T)
        overall_se = zero(T)
    end

    DIDResult{T}(att_agg, se_agg, ci_lower, ci_upper, event_times_all, reference_period,
                 group_time_att, cohorts, overall_att, overall_se,
                 pd.T_obs, pd.n_groups, n_treated, n_control,
                 :bjs, pd.varnames[outcome_col], pd.varnames[treat_col],
                 control_group, cluster, T(conf_level), att_vcov, :universal;
                 omitted=omitted_evt, depvar=pd.varnames[outcome_col])
end
