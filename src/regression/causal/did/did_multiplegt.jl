# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
de Chaisemartin & D'Haultfoeuille (2020) `did_multiplegt` estimator for staggered DiD.

For binary absorbing treatment, computes cohort-specific DiD effects and aggregates
with cohort-size weights. SEs via unit-level block bootstrap.

# References
- de Chaisemartin, C. & D'Haultfoeuille, X. (2020). *AER* 110(9), 2964-2996.
"""


# =============================================================================
# Point estimate helper
# =============================================================================

"""
    _dcdh_point_estimate(panel, timing, cohorts, never_treated, event_times_all,
                         reference_period, control_group, all_times, n_groups)

Compute de Chaisemartin-D'Haultfoeuille point estimates for all event times.

For each cohort g (switching at time g):
    DID_g(e) = mean(Y_{g+e} - Y_{g-1} | cohort=g) - mean(Y_{g+e} - Y_{g-1} | control)

Aggregates with cohort-size weights: ATT(e) = sum_g w_g * DID_g(e).

Returns `(att, group_time_effects)` where `group_time_effects` is n_cohorts x n_events.
Pass `return_counts=true` to also return the aligned `cell_obs_counts` matrix.
"""
function _dcdh_point_estimate(panel::Dict{Int, Dict{Int, V}},
                              timing::Dict{Int, Int},
                              cohorts::Vector{Int},
                              never_treated::Vector{Int},
                              event_times_all::Vector{Int},
                              reference_period::Int,
                              control_group::Symbol,
                              all_times::Vector{Int},
                              n_groups::Int;
                              cov_panel::Union{Nothing, Dict{Int, Dict{Int, Vector{V}}}}=nothing,
                              return_counts::Bool=false) where {V}
    # Infer float type from panel values
    T_type = if !isempty(panel)
        first_unit = first(panel)
        if !isempty(first_unit.second)
            typeof(first(values(first_unit.second)))
        else
            Float64
        end
    else
        Float64
    end

    n_cohorts = length(cohorts)
    n_evt = length(event_times_all)

    group_time_effects = fill(T_type(NaN), n_cohorts, n_evt)
    cell_obs_counts = zeros(T_type, n_cohorts, n_evt)

    cohort_unit_map = Dict{Int, Vector{Int}}()
    for g_time in cohorts
        cohort_unit_map[g_time] = Int[]
    end
    for (g, t) in timing
        haskey(cohort_unit_map, t) && push!(cohort_unit_map[t], g)
    end

    dt = _panel_time_step(all_times)
    t_min = minimum(all_times)
    t_max = maximum(all_times)

    for (ci, g_time) in enumerate(cohorts)
        cohort_units = cohort_unit_map[g_time]
        cohort_set = Set(cohort_units)
        base_t = g_time - dt

        # Skip if base period is before available data
        base_t < t_min && continue

        for (ei, e) in enumerate(event_times_all)
            if e == reference_period
                group_time_effects[ci, ei] = zero(T_type)
                continue
            end

            t_target = g_time + e * dt
            t_target < t_min && continue
            t_target > t_max && continue

            # Treated group: change in outcome
            dy_treat = T_type[]
            x_treat = Vector{T_type}[]
            for u in cohort_units
                if haskey(panel, u) && haskey(panel[u], t_target) && haskey(panel[u], base_t)
                    push!(dy_treat, panel[u][t_target] - panel[u][base_t])
                    if cov_panel !== nothing && haskey(cov_panel, u) && haskey(cov_panel[u], base_t)
                        push!(x_treat, cov_panel[u][base_t])
                    end
                end
            end
            isempty(dy_treat) && continue

            # Control group selection: strictly clean untreated units at BOTH t_target and g_time
            # (prevents already-treated cohorts from contaminating pre-trend placebos).
            if control_group == :never_treated
                ctrl_units = never_treated
            else  # :not_yet_treated
                ctrl_threshold = max(t_target, g_time)
                ctrl_units = [u for (u, ut) in timing if (ut == 0 || ut > ctrl_threshold) && !(u in cohort_set)]
            end
            isempty(ctrl_units) && continue

            # Control group: change in outcome
            dy_ctrl = T_type[]
            x_ctrl = Vector{T_type}[]
            for u in ctrl_units
                if haskey(panel, u) && haskey(panel[u], t_target) && haskey(panel[u], base_t)
                    push!(dy_ctrl, panel[u][t_target] - panel[u][base_t])
                    if cov_panel !== nothing && haskey(cov_panel, u) && haskey(cov_panel[u], base_t)
                        push!(x_ctrl, cov_panel[u][base_t])
                    end
                end
            end
            isempty(dy_ctrl) && continue

            cell_obs_counts[ci, ei] = T_type(length(dy_treat))
            if cov_panel !== nothing && length(x_treat) == length(dy_treat) &&
               length(x_ctrl) == length(dy_ctrl) && !isempty(x_ctrl[1]) &&
               length(dy_ctrl) > length(x_ctrl[1]) + 1
                p_cov = length(x_ctrl[1])
                W0 = Matrix{T_type}(undef, length(dy_ctrl), 1 + p_cov)
                W1 = Matrix{T_type}(undef, length(dy_treat), 1 + p_cov)
                W0[:, 1] .= one(T_type)
                W1[:, 1] .= one(T_type)
                @inbounds for i in eachindex(x_ctrl), c in 1:p_cov
                    W0[i, 1 + c] = x_ctrl[i][c]
                end
                @inbounds for i in eachindex(x_treat), c in 1:p_cov
                    W1[i, 1 + c] = x_treat[i][c]
                end
                beta0 = robust_inv(Symmetric(Matrix{T_type}(W0' * W0)); silent=true) * (W0' * dy_ctrl)
                group_time_effects[ci, ei] = mean(dy_treat .- W1 * beta0)
            else
                group_time_effects[ci, ei] = mean(dy_treat) - mean(dy_ctrl)
            end
        end
    end

    # Aggregate across cohorts for each event time; unobserved event times stay NaN
    att = fill(T_type(NaN), n_evt)

    for (ei, e) in enumerate(event_times_all)
        if e == reference_period
            att[ei] = zero(T_type)
            continue
        end

        vals = T_type[]
        weights_e = T_type[]

        for ci in 1:n_cohorts
            isnan(group_time_effects[ci, ei]) && continue
            push!(vals, group_time_effects[ci, ei])
            push!(weights_e, cell_obs_counts[ci, ei])
        end

        if !isempty(vals)
            w_total = sum(weights_e)
            w_norm = weights_e ./ w_total
            att[ei] = sum(w_norm .* vals)
        end
    end

    return return_counts ? (att, group_time_effects, cell_obs_counts) : (att, group_time_effects)
end

# =============================================================================
# Main estimator
# =============================================================================

"""
    _estimate_did_multiplegt(pd::PanelData{T}, outcome_col::Int, treat_col::Int;
                              leads::Int=0, horizon::Int=5,
                              covariate_cols::Vector{Int}=Int[],
                              control_group::Symbol=:never_treated,
                              cluster::Symbol=:unit,
                              conf_level::Real=DEFAULT_CI_MICRO,
                              n_boot::Int=200) where {T}

de Chaisemartin & D'Haultfoeuille (2020) estimator for staggered DiD with
binary absorbing treatment.
"""
function _estimate_did_multiplegt(pd::PanelData{T}, outcome_col::Int, treat_col::Int;
                                   leads::Int=0, horizon::Int=5,
                                   covariate_cols::Vector{Int}=Int[],
                                   control_group::Symbol=:never_treated,
                                   cluster::Symbol=:unit,
                                   conf_level::Real=DEFAULT_CI_MICRO,
                                   n_boot::Int=200,
                                   rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    _validate_conf_level(conf_level)
    n_boot >= 1 || throw(ArgumentError("n_boot must be >= 1, got $n_boot"))

    if cluster != :unit
        @warn "did_multiplegt uses unit-level block bootstrap for inference; " *
              "cluster=:$cluster is treated as unit-level."
    end

    timing = _extract_did_timing(pd, treat_col)

    all_times = sort(unique(pd.time_id))

    # Identify cohorts and control groups
    cohorts = _cohort_set(timing)
    _require_cohorts(cohorts, "de Chaisemartin-D'Haultfoeuille")
    never_treated = [g for (g, t) in timing if t == 0]
    n_treated = length([g for (g, t) in timing if t != 0])
    n_control = length(never_treated)

    if control_group == :never_treated && n_control == 0
        throw(ArgumentError("No never-treated units found. Use control_group=:not_yet_treated"))
    end

    # Event-time grid
    reference_period = -1
    event_times_all = collect(-leads:horizon)
    n_evt = length(event_times_all)

    # Build panel lookup: group_id -> time -> outcome value (and optional covariates)
    panel = Dict{Int, Dict{Int, T}}()
    n_cov = length(covariate_cols)
    cov_panel = n_cov > 0 ? Dict{Int, Dict{Int, Vector{T}}}() : nothing
    for i in 1:pd.T_obs
        g = pd.group_id[i]
        t = pd.time_id[i]
        if !haskey(panel, g)
            panel[g] = Dict{Int, T}()
        end
        panel[g][t] = pd.data[i, outcome_col]
        if cov_panel !== nothing
            if !haskey(cov_panel, g)
                cov_panel[g] = Dict{Int, Vector{T}}()
            end
            cov_panel[g][t] = T[pd.data[i, c] for c in covariate_cols]
        end
    end

    # -----------------------------------------------------------------
    # Point estimates (map cohort × event-time onto calendar all_times axis)
    # -----------------------------------------------------------------
    att, group_time_evt, cell_counts_evt = _dcdh_point_estimate(
        panel, timing, cohorts, never_treated,
        event_times_all, reference_period,
        control_group, all_times, pd.n_groups;
        cov_panel=cov_panel, return_counts=true)
    n_times = length(all_times)
    tpos = Dict{Int,Int}(tv => k for (k, tv) in enumerate(all_times))
    dt_cal = _panel_time_step(all_times)
    group_time_att = fill(T(NaN), length(cohorts), n_times)
    cell_ng_mat = zeros(T, length(cohorts), n_times)
    for (ci, g_time) in enumerate(cohorts), (ei, e) in enumerate(event_times_all)
        val = group_time_evt[ci, ei]
        isnan(val) && continue
        ti = get(tpos, g_time + e * dt_cal, nothing)
        ti === nothing && continue
        group_time_att[ci, ti] = val
        cell_ng_mat[ci, ti] = cell_counts_evt[ci, ei]
    end
    omitted_evt = [!isfinite(att[ei]) && event_times_all[ei] != reference_period for ei in 1:n_evt]

    # -----------------------------------------------------------------
    # Bootstrap SEs (NaN-aware pairwise covariance so missing cohorts in a resample
    # do not inject artificial 0.0 draws)
    # -----------------------------------------------------------------
    unit_ids = sort(collect(keys(timing)))
    n_units = length(unit_ids)
    boot_slots = Vector{Union{Nothing, Vector{T}}}(nothing, n_boot)
    boot_seeds = rand(rng, UInt64, n_boot)

    _parallel_for(n_boot) do b
        local_rng = Random.Xoshiro(boot_seeds[b])
        boot_ids = [unit_ids[rand(local_rng, 1:n_units)] for _ in 1:n_units]

        boot_panel = Dict{Int, Dict{Int, T}}()
        boot_timing = Dict{Int, Int}()
        boot_cov = cov_panel !== nothing ? Dict{Int, Dict{Int, Vector{T}}}() : nothing
        for (new_id, orig_id) in enumerate(boot_ids)
            boot_timing[new_id] = timing[orig_id]
            if haskey(panel, orig_id)
                boot_panel[new_id] = panel[orig_id]
            end
            if boot_cov !== nothing && haskey(cov_panel, orig_id)
                boot_cov[new_id] = cov_panel[orig_id]
            end
        end

        boot_cohorts = _cohort_set(boot_timing)
        boot_never = [g for (g, t) in boot_timing if t == 0]

        isempty(boot_cohorts) && return nothing
        if control_group == :never_treated && isempty(boot_never)
            return nothing
        end

        boot_att, _ = _dcdh_point_estimate(boot_panel, boot_timing, boot_cohorts,
                                            boot_never, event_times_all, reference_period,
                                            control_group, all_times, n_units;
                                            cov_panel=boot_cov)

        boot_slots[b] = boot_att
    end
    boot_atts = Vector{T}[v for v in boot_slots if v !== nothing]

    n_valid_boot = length(boot_atts)
    se = zeros(T, n_evt)
    att_vcov = nothing
    if n_valid_boot > 1
        B = Matrix{T}(undef, n_valid_boot, n_evt)
        @inbounds for b in 1:n_valid_boot, ei in 1:n_evt
            B[b, ei] = boot_atts[b][ei]
        end
        if all(isfinite, B)
            att_vcov = Matrix{T}(cov(B))
        else
            V_pw = zeros(T, n_evt, n_evt)
            for i in 1:n_evt, j in i:n_evt
                valid_b = [b for b in 1:n_valid_boot if isfinite(B[b, i]) && isfinite(B[b, j])]
                m_b = length(valid_b)
                if m_b > 1
                    xi = @view B[valid_b, i]
                    xj = @view B[valid_b, j]
                    mi = mean(xi); mj = mean(xj)
                    c_ij = sum((xi .- mi) .* (xj .- mj)) / T(m_b - 1)
                    V_pw[i, j] = c_ij
                    V_pw[j, i] = c_ij
                end
            end
            # Project onto PSD cone if pairwise-complete introduces tiny negative eigenvalues
            ev = eigvals(Symmetric(V_pw))
            if any(ev .< zero(T))
                F = eigen(Symmetric(V_pw))
                V_pw = F.vectors * Diagonal(max.(F.values, zero(T))) * F.vectors'
            end
            att_vcov = Matrix{T}((V_pw .+ V_pw') ./ 2)
        end
        se = _safe_diag_se(att_vcov)
    end
    for ei in 1:n_evt
        omitted_evt[ei] && (se[ei] = T(NaN))
    end

    # CIs
    z = T(_conf_z(conf_level))
    ci_lower = att .- z .* se
    ci_upper = att .+ z .* se

    # Overall ATT: equal-weighted average of identified post-treatment ATTs.
    post_idx = findall(>=(0), event_times_all)
    valid_post = [idx for idx in post_idx if !omitted_evt[idx] && isfinite(att[idx])]
    if !isempty(valid_post)
        overall_att = mean(att[valid_post])
        overall_draws = T[]
        for b in 1:n_valid_boot
            vals_b = @view boot_atts[b][valid_post]
            all(isfinite, vals_b) && push!(overall_draws, mean(vals_b))
        end
        overall_se = length(overall_draws) > 1 ? std(overall_draws) : zero(T)
    else
        overall_att = zero(T)
        overall_se = zero(T)
    end

    DIDResult{T}(att, se, ci_lower, ci_upper, event_times_all, reference_period,
                 group_time_att, cohorts, overall_att, overall_se,
                 pd.T_obs, pd.n_groups, n_treated, n_control,
                 :did_multiplegt, pd.varnames[outcome_col], pd.varnames[treat_col],
                 control_group, cluster, T(conf_level), att_vcov, :universal;
                 omitted=omitted_evt, depvar=pd.varnames[outcome_col],
                 band_type=:pointwise, crit_value=z,
                 group_time_axis=:calendar, all_times=all_times,
                 cell_ng=cell_ng_mat)
end
