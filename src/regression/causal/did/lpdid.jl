# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
LP-DiD engine matching Dube et al. (2025) `lpdid` specification.

Dube, A., Girardi, D., Jordà, Ò. & Taylor, A.M. (2025).
"A Local Projections Approach to Difference-in-Differences."
*Journal of Applied Econometrics*.
"""


# =============================================================================
# Main API
# =============================================================================

"""
    estimate_did_lp(pd::PanelData{T}, outcome, treatment;
                    horizon=5, leads=3, y_lags=0, dy_lags=0,
                    covariates=String[], control_group=:all,
                    treatment_type=:absorbing, stabilization_window=nothing,
                    first_treat_only=false, pre_mean_diff=nothing,
                    reweight=false, balanced_composition=false,
                    cluster=:unit, conf_level=DEFAULT_CI_MICRO,
                    output=:both, post_pooled=nothing,
                    pre_pooled=nothing) -> LPDiDResult{T}

LP-DiD estimator implementing the Dube et al. (2025) clean-control-sample (CCS)
local-projection difference-in-differences specification.

Uses the switching indicator (``\\Delta D_{it}``) as treatment, clean control samples,
and time-only fixed effects (long differencing absorbs unit FE).

# Arguments
- `pd::PanelData{T}`: panel data container.
- `outcome::Union{String,Symbol}`: outcome variable name or symbol.
- `treatment::Union{String,Symbol}`: treatment variable (binary 0/1 or timing column).

# Keyword Arguments
- `horizon::Int=5`: post-treatment event-time horizon.
- `leads::Int=3`: number of pre-treatment leads to estimate.
- `y_lags::Int=0`: number of outcome lags included as controls.
- `dy_lags::Int=0`: number of first-differenced outcome lags included as controls.
- `covariates::AbstractVector=String[]`: additional control variable names.
- `control_group::Symbol=:all`: control restriction (`:all`, `:never_treated`, or `:not_yet_treated`).
- `treatment_type::Symbol=:absorbing`: treatment persistence (`:absorbing`, `:non_absorbing`, or `:one_off`).
- `stabilization_window::Union{Nothing,Int}=nothing`: required stabilization window ``L \\ge 1`` for `:non_absorbing` or `:one_off` treatments.
- `first_treat_only::Bool=false`: use only the first treatment switch per unit.
- `pre_mean_diff::Union{Nothing,Symbol,Int}=nothing`: pre-mean differencing (`:max` or integer `k`).
- `reweight::Bool=false`: apply IPW reweighting for equally weighted ATE.
- `balanced_composition::Bool=false`: restrict to observations in the clean control sample at all horizons.
- `cluster::Symbol=:unit`: standard-error clustering level (`:unit`, `:time`, or `:twoway`).
- `conf_level::Real=DEFAULT_CI_MICRO`: confidence level (default `0.90`).
- `output::Symbol=:both`: estimation output mode (`:both`, `:event`, or `:pooled`).
- `post_pooled::Union{Nothing,Tuple{Int,Int}}=nothing`: pooled post-treatment window `(start, end)`.
- `pre_pooled::Union{Nothing,Tuple{Int,Int}}=nothing`: pooled pre-treatment window `(start, end)`.

# References
- Dube, A., Girardi, D., Jordà, Ò. & Taylor, A.M. (2025). *JAE*.
- Acemoglu, D. et al. (2019). *JPE* 127(1), 47-100.
"""
function estimate_did_lp(pd::PanelData{T}, outcome::Union{String,Symbol},
                         treatment::Union{String,Symbol};
                         horizon::Int=5,
                         leads::Int=3,
                         y_lags::Int=0,
                         dy_lags::Int=0,
                         covariates::AbstractVector=String[],
                         control_group::Symbol=:all,
                         treatment_type::Symbol=:absorbing,
                         stabilization_window::Union{Nothing,Int}=nothing,
                         first_treat_only::Bool=false,
                         pre_mean_diff::Union{Nothing,Symbol,Int}=nothing,
                         reweight::Bool=false,
                         balanced_composition::Bool=false,
                         cluster::Symbol=:unit,
                         conf_level::Real=DEFAULT_CI_MICRO,
                         output::Symbol=:both,
                         post_pooled::Union{Nothing,Tuple{Int,Int}}=nothing,
                         pre_pooled::Union{Nothing,Tuple{Int,Int}}=nothing,
                         ) where {T<:AbstractFloat}
    _validate_conf_level(conf_level)
    horizon >= 0 || throw(ArgumentError("horizon must be non-negative, got $horizon"))
    leads >= 0 || throw(ArgumentError("leads must be non-negative, got $leads"))
    y_lags >= 0 || throw(ArgumentError("y_lags must be non-negative, got $y_lags"))
    dy_lags >= 0 || throw(ArgumentError("dy_lags must be non-negative, got $dy_lags"))
    control_group in (:all, :never_treated, :not_yet_treated) ||
        throw(ArgumentError("control_group must be :all, :never_treated, or :not_yet_treated; got :$control_group"))
    treatment_type in (:absorbing, :non_absorbing, :one_off) ||
        throw(ArgumentError("treatment_type must be :absorbing, :non_absorbing, or :one_off; got :$treatment_type"))
    output in (:both, :event, :pooled) ||
        throw(ArgumentError("output must be :both, :event, or :pooled; got :$output"))
    cluster in (:unit, :time, :twoway) ||
        throw(ArgumentError("cluster must be :unit, :time, or :twoway; got :$cluster"))
    if treatment_type === :absorbing
        stabilization_window !== nothing &&
            throw(ArgumentError("stabilization_window is only valid for treatment_type=:non_absorbing or :one_off"))
    else
        (stabilization_window === nothing || stabilization_window < 1) &&
            throw(ArgumentError("treatment_type=:$treatment_type requires stabilization_window >= 1"))
    end

    pre_window = leads
    post_window = horizon
    ylags = y_lags
    dylags = dy_lags
    nonabsorbing = stabilization_window
    notyet = control_group === :not_yet_treated
    nevertreated = control_group === :never_treated
    firsttreat = first_treat_only
    oneoff = treatment_type === :one_off
    pmd = pre_mean_diff
    nocomp = balanced_composition
    only_pooled = output === :pooled
    only_event = output === :event

    outcome_col = _resolve_varindex(pd, outcome)
    treat_col = _resolve_varindex(pd, treatment)
    cov_cols = [_resolve_varindex(pd, c) for c in covariates]

    # Build panel lookup: group -> (time -> row_index)
    panel_idx = _lpdid_build_panel_lookup(pd)
    all_times = sort(unique(pd.time_id))

    # Detect treatment type and build binary treatment + switching indicator
    # Honor pd.cohort_id when treatment is absorbing (matches estimate_did convention).
    treat_binary, switching, first_treat_time = _lpdid_build_treatment(
        pd, treat_col, panel_idx, all_times;
        use_cohort_id=(treatment_type === :absorbing))

    spec_type = nonabsorbing !== nothing ? (oneoff ? :oneoff : :nonabsorbing) : :absorbing

    # Validate pooled window specifications; default post_pooled=(0, horizon) when output=:pooled
    eff_post_pooled = (only_pooled && post_pooled === nothing && pre_pooled === nothing) ?
                      (0, post_window) : post_pooled
    if eff_post_pooled !== nothing
        (eff_post_pooled[1] >= 0 && eff_post_pooled[1] <= eff_post_pooled[2]) ||
            throw(ArgumentError("post_pooled must satisfy 0 <= start <= end, got $eff_post_pooled"))
    end
    pre_pooled_lags = pre_pooled === nothing ? nothing : _normalize_pre_pooled(pre_pooled)

    # Max horizons needed for CCS
    post_ccs_max = max(post_window, eff_post_pooled !== nothing ? eff_post_pooled[2] : 0)
    pre_ccs_max = max(pre_window, pre_pooled_lags !== nothing ? pre_pooled_lags[2] : 0)

    # Build Clean Control Sample indicators
    ccs_post, ccs_pre = _lpdid_build_ccs(pd, treat_binary, switching, first_treat_time,
                                          panel_idx, all_times,
                                          post_ccs_max, pre_ccs_max, spec_type,
                                          nonabsorbing, nevertreated, notyet, firsttreat)

    # Apply nocomp restriction
    if nocomp
        _lpdid_apply_nocomp!(ccs_post, ccs_pre, post_window, pre_window)
    end

    # Build PMD baseline if needed
    pmd_baseline = _lpdid_build_pmd_baseline(pd, outcome_col, treat_binary, panel_idx, all_times, pmd)

    # Event study regressions
    event_times = collect(-pre_window:post_window)
    n_h = length(event_times)
    reference_period = -1

    coefficients = zeros(T, n_h)
    se_vec = zeros(T, n_h)
    nobs_h = zeros(Int, n_h)
    vcov_all = [zeros(T, 1, 1) for _ in 1:n_h]

    if !only_pooled
        for (hi, h) in enumerate(event_times)
            if h == reference_period
                continue
            end

            ccs_h = h >= 0 ? get(ccs_post, h, Dict{Tuple{Int,Int},Bool}()) :
                             get(ccs_pre, abs(h), Dict{Tuple{Int,Int},Bool}())

            beta, se, nobs, V = _lpdid_horizon_regression(
                pd, outcome_col, cov_cols, switching, ccs_h, panel_idx, all_times,
                h, ylags, dylags, pmd, pmd_baseline, reweight, cluster, T)

            coefficients[hi] = beta
            se_vec[hi] = se
            nobs_h[hi] = nobs
            vcov_all[hi] = V
        end
    end

    # Pooled regressions (skip when only_event=true)
    pooled_post_result = if !only_event
        _lpdid_pooled_regression(
            pd, outcome_col, cov_cols, switching, ccs_post, panel_idx, all_times,
            eff_post_pooled, ylags, dylags, pmd, pmd_baseline, reweight, cluster, conf_level, true, T)
    else
        nothing
    end

    pooled_pre_result = if !only_event && pre_pooled !== nothing
        _lpdid_pooled_regression(
            pd, outcome_col, cov_cols, switching, ccs_pre, panel_idx, all_times,
            pre_pooled, ylags, dylags, pmd, pmd_baseline, reweight, cluster, conf_level, false, T)
    else
        nothing
    end

    z = T(quantile(Normal(), 1 - (1 - conf_level) / 2))
    ci_lower = coefficients .- z .* se_vec
    ci_upper = coefficients .+ z .* se_vec

    LPDiDResult{T}(coefficients, se_vec, ci_lower, ci_upper,
                    event_times, reference_period, nobs_h,
                    pooled_post_result, pooled_pre_result,
                    vcov_all,
                    pd.varnames[outcome_col], pd.varnames[treat_col],
                    pd.T_obs, pd.n_groups, spec_type, pmd, reweight, nocomp,
                    ylags, dylags, pre_window, post_window,
                    cluster, T(conf_level), pd)
end

# =============================================================================
# Input validation
# =============================================================================

function _normalize_pre_pooled(spec::Tuple{Int,Int})
    a, b = spec
    if a < 0 && b < 0
        # Event-time convention, e.g. pre_pooled=(-3, -2) => positive lags (2, 3)
        lo_ev, hi_ev = minmax(a, b)
        return (abs(hi_ev), abs(lo_ev))
    elseif a > 0 && b > 0
        a <= b || throw(ArgumentError(
            "pre_pooled positive lag window must satisfy start <= end, got $spec"))
        return (a, b)
    else
        throw(ArgumentError(
            "pre_pooled bounds must both be negative event times (e.g. (-3, -2)) or both positive lags (e.g. (2, 3)), got $spec"))
    end
end

function _validate_lpdid_inputs(nonabsorbing, notyet, nevertreated, oneoff, only_pooled, only_event)
    notyet && nevertreated && throw(ArgumentError("Cannot combine notyet=true and nevertreated=true"))
    oneoff && nonabsorbing === nothing && throw(ArgumentError("oneoff=true requires nonabsorbing=L"))
    only_pooled && only_event && throw(ArgumentError("Cannot combine only_pooled and only_event"))
end

# =============================================================================
# Panel lookup
# =============================================================================

function _lpdid_build_panel_lookup(pd::PanelData)
    panel_idx = Dict{Int, Dict{Int, Int}}()
    for i in 1:pd.T_obs
        g = pd.group_id[i]
        t = pd.time_id[i]
        if !haskey(panel_idx, g)
            panel_idx[g] = Dict{Int,Int}()
        end
        panel_idx[g][t] = i
    end
    panel_idx
end

# =============================================================================
# Treatment detection and switching indicator
# =============================================================================

function _lpdid_build_treatment(pd::PanelData{T}, treat_col::Int,
                                 panel_idx::Dict{Int,Dict{Int,Int}},
                                 all_times::Vector{Int};
                                 use_cohort_id::Bool=true) where {T}
    # Build binary treatment dict: (g, t) -> 0/1
    treat_binary = Dict{Int, Dict{Int, T}}()
    first_treat_time = Dict{Int, Int}()  # g -> first treatment time

    if use_cohort_id && pd.cohort_id !== nothing
        # Explicit cohort_id override (0 is the sole never-treated sentinel; negative
        # adoption periods are valid event-time cohorts, #598).
        for g in 1:pd.n_groups
            haskey(panel_idx, g) || continue
            first_row = first(values(panel_idx[g]))
            cid = pd.cohort_id[first_row]
            if cid != 0
                first_treat_time[g] = cid
            end
            treat_binary[g] = Dict{Int, T}()
            for (t, _) in panel_idx[g]
                treat_binary[g][t] = (cid != 0 && t >= cid) ? one(T) : zero(T)
            end
        end
    else
        # Auto-detect: binary (0/1) vs timing (period values)
        is_binary = true
        for i in 1:pd.T_obs
            v = pd.data[i, treat_col]
            if !isnan(v) && v != zero(T) && v != one(T)
                is_binary = false
                break
            end
        end

        if is_binary
            # Binary: use directly
            for g in 1:pd.n_groups
                haskey(panel_idx, g) || continue
                treat_binary[g] = Dict{Int, T}()
                for (t, row) in panel_idx[g]
                    treat_binary[g][t] = pd.data[row, treat_col]
                end
                times_g = sort(collect(keys(panel_idx[g])))
                for t in times_g
                    if get(treat_binary[g], t, zero(T)) == one(T)
                        first_treat_time[g] = t
                        break
                    end
                end
            end
        else
            # Timing column: convert to binary (NaN / Inf / <= 0 coded as never-treated)
            for g in 1:pd.n_groups
                haskey(panel_idx, g) || continue
                treat_binary[g] = Dict{Int, T}()
                timing_val = T(NaN)
                for (t, row) in panel_idx[g]
                    v = pd.data[row, treat_col]
                    if isfinite(v) && v > 0
                        timing_val = v
                        break
                    end
                end
                treat_time = isnan(timing_val) ? 0 : round(Int, timing_val)
                if treat_time > 0
                    first_treat_time[g] = treat_time
                end
                for (t, _) in panel_idx[g]
                    treat_binary[g][t] = (treat_time > 0 && t >= treat_time) ? one(T) : zero(T)
                end
            end
        end
    end

    # Build switching indicator: ΔD_{it} = D_{it} - D_{i,t-dt} using regular grid step dt
    dt = _panel_time_step(all_times)
    switching = Dict{Int, Dict{Int, T}}()
    for g in 1:pd.n_groups
        haskey(treat_binary, g) || continue
        switching[g] = Dict{Int, T}()
        times_g = sort(collect(keys(treat_binary[g])))
        for (j, t) in enumerate(times_g)
            if j == 1
                switching[g][t] = T(NaN)  # no previous period
            else
                t_prev = times_g[j-1]
                # Only valid if consecutive on the panel time grid (t_prev == t - dt)
                if t_prev == t - dt
                    d_now = treat_binary[g][t]
                    d_prev = treat_binary[g][t_prev]
                    if isnan(d_now) || isnan(d_prev)
                        switching[g][t] = T(NaN)
                    else
                        switching[g][t] = d_now - d_prev
                    end
                else
                    switching[g][t] = T(NaN)
                end
            end
        end
    end

    return treat_binary, switching, first_treat_time
end

# =============================================================================
# Clean Control Sample (CCS)
# =============================================================================

function _lpdid_build_ccs(pd::PanelData{T}, treat_binary, switching, first_treat_time,
                           panel_idx, all_times,
                           post_max, pre_max, spec_type,
                           nonabsorbing, nevertreated, notyet, firsttreat) where {T}
    ccs_post = Dict{Int, Dict{Tuple{Int,Int}, Bool}}()
    ccs_pre = Dict{Int, Dict{Tuple{Int,Int}, Bool}}()

    if spec_type == :absorbing
        _lpdid_ccs_absorbing!(ccs_post, ccs_pre, pd, treat_binary, switching,
                               panel_idx, all_times, post_max, pre_max)
    elseif spec_type == :nonabsorbing
        L = nonabsorbing
        _lpdid_ccs_nonabsorbing!(ccs_post, ccs_pre, pd, treat_binary, switching,
                                  panel_idx, all_times, post_max, pre_max, L)
    elseif spec_type == :oneoff
        L = nonabsorbing
        _lpdid_ccs_oneoff!(ccs_post, ccs_pre, pd, treat_binary, switching,
                            panel_idx, all_times, post_max, pre_max, L)
    end

    # Apply control group restrictions
    if nevertreated
        _lpdid_restrict_nevertreated!(ccs_post, ccs_pre, switching, first_treat_time, pd)
    end
    if notyet
        _lpdid_restrict_notyet!(ccs_post, ccs_pre, switching, first_treat_time, pd, all_times)
    end
    if firsttreat
        _lpdid_restrict_firsttreat!(ccs_post, ccs_pre, switching, first_treat_time, pd, all_times)
    end

    return ccs_post, ccs_pre
end

# Absorbing CCS: CCS_h = (ΔD==1) OR (D_{t+h*dt}==0)
function _lpdid_ccs_absorbing!(ccs_post, ccs_pre, pd, treat_binary, switching,
                                panel_idx, all_times, post_max, pre_max)
    T_type = eltype(pd.data)
    dt = _panel_time_step(all_times)
    for h in 0:post_max
        ccs_post[h] = Dict{Tuple{Int,Int}, Bool}()
        step_h = h * dt
        for g in 1:pd.n_groups
            haskey(switching, g) || continue
            for t in all_times
                Δ = get(switching[g], t, T_type(NaN))
                isnan(Δ) && continue

                if Δ == 1  # switching on
                    # Check that t+h*dt exists
                    if haskey(panel_idx[g], t + step_h)
                        ccs_post[h][(g, t)] = true
                    end
                elseif Δ == 0
                    # Control: must be untreated at t+h*dt
                    d_at_th = get(get(treat_binary, g, Dict()), t + step_h, T_type(NaN))
                    if !isnan(d_at_th) && d_at_th == 0
                        ccs_post[h][(g, t)] = true
                    end
                end
                # Δ < 0 or Δ > 1 or already treated: excluded
            end
        end
    end

    # Pre-periods: use CCS_0 (same base sample)
    ccs0 = get(ccs_post, 0, Dict{Tuple{Int,Int},Bool}())
    for h in 1:pre_max
        ccs_pre[h] = Dict{Tuple{Int,Int}, Bool}()
        for (key, val) in ccs0
            ccs_pre[h][key] = val
        end
    end
end

# Non-absorbing CCS: no switches in past L periods
function _lpdid_ccs_nonabsorbing!(ccs_post, ccs_pre, pd, treat_binary, switching,
                                   panel_idx, all_times, post_max, pre_max, L)
    T_type = eltype(pd.data)
    dt = _panel_time_step(all_times)

    # CCS_0: no switches in past L periods AND (switching at t OR control at t)
    ccs_post[0] = Dict{Tuple{Int,Int}, Bool}()
    for g in 1:pd.n_groups
        haskey(switching, g) || continue
        for t in all_times
            Δ = get(switching[g], t, T_type(NaN))
            isnan(Δ) && continue
            (Δ == 1 || Δ == 0) || continue  # must be switching or clean control

            # Require ALL L pre-event switches in [t-L*dt, t-dt] to be observed and zero
            # (unobserved boundary or missing-gap switches cannot verify stability).
            clean = true
            for k in 1:L
                Δ_past = get(switching[g], t - k * dt, T_type(NaN))
                if isnan(Δ_past) || abs(Δ_past) > 0
                    clean = false
                    break
                end
            end
            if clean
                ccs_post[0][(g, t)] = true
            end
        end
    end

    # Forward CCS: extend CCS_{h-1} by requiring observed zero switch at t+h*dt
    for h in 1:post_max
        ccs_post[h] = Dict{Tuple{Int,Int}, Bool}()
        prev = ccs_post[h-1]
        step_h = h * dt
        for ((g, t), _) in prev
            Δ_fwd = get(get(switching, g, Dict()), t + step_h, T_type(NaN))
            if !isnan(Δ_fwd) && abs(Δ_fwd) == 0
                ccs_post[h][(g, t)] = true
            end
        end
    end

    # Backward CCS: CCS_1 = CCS_0, then extend backward
    ccs0 = ccs_post[0]
    ccs_pre[1] = Dict{Tuple{Int,Int}, Bool}()
    for (key, val) in ccs0
        ccs_pre[1][key] = val
    end
    for h in 2:pre_max
        ccs_pre[h] = Dict{Tuple{Int,Int}, Bool}()
        prev = ccs_pre[h-1]
        back_step = (h - 1) * dt
        for ((g, t), _) in prev
            # Require the base observation at t-(h-1)*dt is also in CCS_0
            if haskey(ccs0, (g, t - back_step))
                ccs_pre[h][(g, t)] = true
            end
        end
    end
end

# One-off CCS: treatment lasts exactly 1 period
function _lpdid_ccs_oneoff!(ccs_post, ccs_pre, pd, treat_binary, switching,
                             panel_idx, all_times, post_max, pre_max, L)
    T_type = eltype(pd.data)
    dt = _panel_time_step(all_times)

    # CCS_0: current status matches previous AND no treatment in past L periods
    ccs_post[0] = Dict{Tuple{Int,Int}, Bool}()
    for g in 1:pd.n_groups
        haskey(treat_binary, g) || continue
        haskey(switching, g) || continue
        for t in all_times
            Δ = get(switching[g], t, T_type(NaN))
            isnan(Δ) && continue
            d_now = get(treat_binary[g], t, T_type(NaN))
            isnan(d_now) && continue

            # For one-off: treat at t means D=1 and ΔD=1; control means D=0 and ΔD=0
            ok = (d_now == 1 && Δ == 1) || (d_now == 0 && Δ == 0)
            ok || continue

            # Require ALL L past periods [t-L*dt, t-dt] to be observed and untreated (D=0)
            clean = true
            for k in 1:L
                d_past = get(treat_binary[g], t - k * dt, T_type(NaN))
                if isnan(d_past) || d_past != 0
                    clean = false
                    break
                end
            end
            if clean
                ccs_post[0][(g, t)] = true
            end
        end
    end

    # Forward: require observed untreated status at t+h*dt
    for h in 1:post_max
        ccs_post[h] = Dict{Tuple{Int,Int}, Bool}()
        prev = ccs_post[h-1]
        step_h = h * dt
        for ((g, t), _) in prev
            d_fwd = get(get(treat_binary, g, Dict()), t + step_h, T_type(NaN))
            if !isnan(d_fwd) && d_fwd == 0
                ccs_post[h][(g, t)] = true
            end
        end
    end

    # Backward CCS same as non-absorbing
    ccs0 = ccs_post[0]
    ccs_pre[1] = Dict{Tuple{Int,Int}, Bool}()
    for (key, val) in ccs0
        ccs_pre[1][key] = val
    end
    for h in 2:pre_max
        ccs_pre[h] = Dict{Tuple{Int,Int}, Bool}()
        prev = ccs_pre[h-1]
        back_step = (h - 1) * dt
        for ((g, t), _) in prev
            if haskey(ccs0, (g, t - back_step))
                ccs_pre[h][(g, t)] = true
            end
        end
    end
end

# Control group restrictions
function _lpdid_restrict_nevertreated!(ccs_post, ccs_pre, switching, first_treat_time, pd)
    for ccs_dict in values(ccs_post)
        for (g, t) in collect(keys(ccs_dict))
            Δ = get(get(switching, g, Dict()), t, NaN)
            if isnan(Δ) || Δ != 1  # control observation
                if haskey(first_treat_time, g)  # ever treated
                    delete!(ccs_dict, (g, t))
                end
            end
        end
    end
    for ccs_dict in values(ccs_pre)
        for (g, t) in collect(keys(ccs_dict))
            Δ = get(get(switching, g, Dict()), t, NaN)
            if isnan(Δ) || Δ != 1
                if haskey(first_treat_time, g)
                    delete!(ccs_dict, (g, t))
                end
            end
        end
    end
end

function _lpdid_restrict_notyet!(ccs_post, ccs_pre, switching, first_treat_time, pd, all_times)
    # Dube et al. (2025) `notyet`: restrict clean controls strictly to eventually-treated
    # (not-yet-treated) units — excluding never-treated units (!haskey(first_treat_time, g))
    # as well as units already treated by t + h*dt (post) or t (pre).
    dt = _panel_time_step(all_times)
    for (h, ccs_dict) in ccs_post
        step_h = h * dt
        for (g, t) in collect(keys(ccs_dict))
            Δ = get(get(switching, g, Dict()), t, NaN)
            if isnan(Δ) || Δ != 1  # control
                if !haskey(first_treat_time, g) || first_treat_time[g] <= t + step_h
                    delete!(ccs_dict, (g, t))
                end
            end
        end
    end
    for (_, ccs_dict) in ccs_pre
        for (g, t) in collect(keys(ccs_dict))
            Δ = get(get(switching, g, Dict()), t, NaN)
            if isnan(Δ) || Δ != 1
                if !haskey(first_treat_time, g) || first_treat_time[g] <= t
                    delete!(ccs_dict, (g, t))
                end
            end
        end
    end
end

function _lpdid_restrict_firsttreat!(ccs_post, ccs_pre, switching, first_treat_time, pd, all_times)
    # Only keep the first treatment event per unit
    for ccs_dict in values(ccs_post)
        for (g, t) in collect(keys(ccs_dict))
            Δ = get(get(switching, g, Dict()), t, NaN)
            if !isnan(Δ) && Δ == 1  # treated
                if haskey(first_treat_time, g) && first_treat_time[g] != t
                    delete!(ccs_dict, (g, t))
                end
            end
        end
    end
    for ccs_dict in values(ccs_pre)
        for (g, t) in collect(keys(ccs_dict))
            Δ = get(get(switching, g, Dict()), t, NaN)
            if !isnan(Δ) && Δ == 1
                if haskey(first_treat_time, g) && first_treat_time[g] != t
                    delete!(ccs_dict, (g, t))
                end
            end
        end
    end
end

# =============================================================================
# No-composition restriction
# =============================================================================

function _lpdid_apply_nocomp!(ccs_post, ccs_pre, post_window, pre_window)
    # Find intersection of all CCS across horizons
    common = nothing
    for h in 0:post_window
        d = get(ccs_post, h, Dict{Tuple{Int,Int},Bool}())
        if common === nothing
            common = Set(keys(d))
        else
            intersect!(common, keys(d))
        end
    end
    for h in 1:pre_window
        d = get(ccs_pre, h, Dict{Tuple{Int,Int},Bool}())
        if common !== nothing
            intersect!(common, keys(d))
        end
    end
    common === nothing && return

    # Restrict all CCS to common set
    for h in keys(ccs_post)
        for key in collect(keys(ccs_post[h]))
            if !(key in common)
                delete!(ccs_post[h], key)
            end
        end
    end
    for h in keys(ccs_pre)
        for key in collect(keys(ccs_pre[h]))
            if !(key in common)
                delete!(ccs_pre[h], key)
            end
        end
    end
end

# =============================================================================
# PMD baseline
# =============================================================================

function _lpdid_build_pmd_baseline(pd::PanelData{T}, outcome_col, treat_binary,
                                    panel_idx, all_times, pmd) where {T}
    pmd === nothing && return nothing

    dt = _panel_time_step(all_times)
    baseline = Dict{Int, Dict{Int, T}}()
    for g in 1:pd.n_groups
        haskey(panel_idx, g) || continue
        baseline[g] = Dict{Int, T}()
        times_g = sort(collect(keys(panel_idx[g])))

        for t in times_g
            if pmd == :max
                # Mean of all pre-treatment Y values: Y_{i,s} for s < t
                vals = T[]
                for s in times_g
                    s >= t && break
                    y_s = pd.data[panel_idx[g][s], outcome_col]
                    !isnan(y_s) && push!(vals, y_s)
                end
                baseline[g][t] = isempty(vals) ? T(NaN) : mean(vals)
            else
                # PMD with moving average over [t-k*dt, t-dt]
                k = Int(pmd)
                vals = T[]
                for lag in 1:k
                    s = t - lag * dt
                    if haskey(panel_idx[g], s)
                        y_s = pd.data[panel_idx[g][s], outcome_col]
                        !isnan(y_s) && push!(vals, y_s)
                    end
                end
                baseline[g][t] = isempty(vals) ? T(NaN) : mean(vals)
            end
        end
    end
    baseline
end

# =============================================================================
# Time demeaning (NOT double-demean)
# =============================================================================

# With `w` supplied the period means are WEIGHTED: WLS with time dummies partials
# out weighted period means (weighted within-group demeaning), so unweighted demeaning would
# leave part of the time effect in the residual and change the estimand.
# Uses O(n) pre-indexed time buckets via _group_index_map (I6).
function _lpdid_time_demean!(y::Vector{T}, time_ids::Vector{Int},
                             w::Union{Nothing,Vector{T}}=nothing) where {T}
    tmap = _group_index_map(time_ids)
    for idx in values(tmap)
        n_t = length(idx)
        n_t > 0 || continue
        m = zero(T)
        if w === nothing
            @inbounds for i in idx
                m += y[i]
            end
            m /= T(n_t)
        else
            sw = zero(T)
            @inbounds for i in idx
                m += w[i] * y[i]
                sw += w[i]
            end
            sw > zero(T) || continue
            m /= sw
        end
        @inbounds for i in idx
            y[i] -= m
        end
    end
end

# Dube et al. (2025, Proposition 2) IPW weights targeting the equally-weighted ATT
# across treated units: each treated observation (ΔD = 1) receives weight 1, and each
# clean control (ΔD = 0) receives weight p_t / (1 - p_t), where p_t = E[ΔD | t, CCS].
# With weighted within-time demeaning, period t receives WLS weight ½ n_{1t}, yielding
# β̂_h = Σ_t n_{1t} ATT_{t,h} / Σ_t n_{1t}.
function _lpdid_ipw_weights_info(d_vec::Vector{T}, time_ids::Vector{Int}) where {T}
    tmap = _group_index_map(time_ids)
    p_raw_by_t = Dict{Int,T}()
    p_hat_by_t = Dict{Int,T}()
    for (t, idx) in tmap
        s = zero(T)
        @inbounds for i in idx
            s += d_vec[i]
        end
        p_raw = s / T(length(idx))
        p_raw_by_t[t] = p_raw
        p_hat_by_t[t] = clamp(p_raw, T(1e-6), one(T) - T(1e-6))
    end
    w = Vector{T}(undef, length(d_vec))
    @inbounds for i in eachindex(d_vec)
        p = p_hat_by_t[time_ids[i]]
        d = d_vec[i]
        w[i] = d + (one(T) - d) * (p / (one(T) - p))
    end
    return w, tmap, p_raw_by_t, p_hat_by_t
end

function _lpdid_ipw_weights(d_vec::Vector{T}, time_ids::Vector{Int}) where {T}
    w, _, _, _ = _lpdid_ipw_weights_info(d_vec, time_ids)
    w
end

# Two-step M-estimator augmented score matrix for IPW-reweighted LP-DiD (Newey & McFadden 1994;
# Dube et al. 2025): accounts for first-stage estimation of period treatment shares p̂_t = mean(ΔD | t, CCS).
# Differentiating the concentrated WLS score h_β(β, γ̂(β, p), p) w.r.t. p_t yields
#   G_t = (1 / (1 - p̂_t)²) Σ_{j: t_j=t, d_j=0} X̃_j e_j^{unw},
# so the augmented observation score is S_aug[i, :] = X_dm[i, :] * resid[i] + G_{t_i} * (d_i - p̂_{t_i}) / n_{t_i}.
function _lpdid_ipw_augmented_scores(X_dm::Matrix{T}, resid::Vector{T},
                                     X_tilde::Matrix{T}, e_unw::Vector{T},
                                     d_vec::Vector{T}, time_ids::Vector{Int},
                                     tmap::Dict{Int,Vector{Int}},
                                     p_raw_by_t::Dict{Int,T},
                                     p_hat_by_t::Dict{Int,T}) where {T<:AbstractFloat}
    N, K = size(X_dm)
    S_aug = X_dm .* resid
    tol_lo = T(1e-6)
    tol_hi = one(T) - tol_lo
    G_t = zeros(T, K)
    for (t, idx) in tmap
        p_raw = p_raw_by_t[t]
        (p_raw > tol_lo && p_raw < tol_hi) || continue
        p_hat = p_hat_by_t[t]
        inv_om_p2 = one(T) / (one(T) - p_hat)^2
        fill!(G_t, zero(T))
        @inbounds for j in idx
            d_vec[j] == zero(T) || continue
            ej = e_unw[j]
            for k in 1:K
                G_t[k] += X_tilde[j, k] * ej
            end
        end
        inv_nt = one(T) / T(length(idx))
        scale = inv_om_p2 * inv_nt
        @inbounds for i in idx
            dp = (d_vec[i] - p_hat) * scale
            for k in 1:K
                S_aug[i, k] += G_t[k] * dp
            end
        end
    end
    S_aug
end

# =============================================================================
# Per-horizon regression
# =============================================================================

function _lpdid_horizon_regression(pd::PanelData{T}, outcome_col, cov_cols,
                                    switching, ccs_h, panel_idx, all_times,
                                    h, ylags, dylags, pmd, pmd_baseline,
                                    reweight, cluster, ::Type{T}) where {T}
    # Build regression data
    y_vec = T[]
    d_vec = T[]
    x_rows = Vector{T}[]
    unit_ids = Int[]
    time_ids = Int[]

    # At pre-treatment horizons (h < -1), LHS is Y_{t+h*dt} - Y_{t-dt}, so including outcome
    # lags Y_{t-dt}..Y_{t-ylags*dt} or ΔY_{t-dt}..ΔY_{t-dylags*dt} puts the LHS inside the RHS
    # span (R^2 = 1, algebraically annihilating pre-trends). Exclude outcome lags for h < 0.
    dt = _panel_time_step(all_times)
    eff_ylags = h < 0 ? 0 : ylags
    eff_dylags = h < 0 ? 0 : dylags

    for g in 1:pd.n_groups
        haskey(panel_idx, g) || continue
        haskey(switching, g) || continue

        for t in all_times
            get(ccs_h, (g, t), false) || continue

            # Need Y at t+h*dt
            haskey(panel_idx[g], t + h * dt) || continue
            y_fwd = pd.data[panel_idx[g][t + h * dt], outcome_col]
            isnan(y_fwd) && continue

            # Baseline: Y_{t-dt} or PMD
            if pmd_baseline === nothing
                haskey(panel_idx[g], t - dt) || continue
                y_base = pd.data[panel_idx[g][t - dt], outcome_col]
            else
                y_base = get(get(pmd_baseline, g, Dict()), t, T(NaN))
            end
            isnan(y_base) && continue

            # Switching indicator
            Δ = get(switching[g], t, T(NaN))
            isnan(Δ) && continue

            # Build controls
            x_row = T[]
            valid = true

            for l in 1:eff_ylags
                if haskey(panel_idx[g], t - l * dt)
                    val = pd.data[panel_idx[g][t - l * dt], outcome_col]
                    isnan(val) && (valid = false; break)
                    push!(x_row, val)
                else
                    valid = false; break
                end
            end
            !valid && continue

            for l in 1:eff_dylags
                if haskey(panel_idx[g], t - l * dt) && haskey(panel_idx[g], t - (l + 1) * dt)
                    v1 = pd.data[panel_idx[g][t - l * dt], outcome_col]
                    v0 = pd.data[panel_idx[g][t - (l + 1) * dt], outcome_col]
                    (isnan(v1) || isnan(v0)) && (valid = false; break)
                    push!(x_row, v1 - v0)
                else
                    valid = false; break
                end
            end
            !valid && continue

            for c in cov_cols
                if haskey(panel_idx[g], t)
                    val = pd.data[panel_idx[g][t], c]
                    isnan(val) && (valid = false; break)
                    push!(x_row, val)
                else
                    valid = false; break
                end
            end
            !valid && continue

            push!(y_vec, y_fwd - y_base)
            push!(d_vec, Δ)
            push!(x_rows, x_row)
            push!(unit_ids, g)
            push!(time_ids, t)
        end
    end

    N = length(y_vec)
    K_ctrl = isempty(x_rows) || isempty(x_rows[1]) ? 0 : length(x_rows[1])
    K = 1 + K_ctrl
    n_t_abs = N > 0 ? length(unique(time_ids)) : 0
    if N < 3 || N <= K + n_t_abs
        return T(NaN), T(NaN), N, zeros(T, K, K)
    end

    # Build X matrix: [ΔD, controls]
    X = Matrix{T}(undef, N, K)
    for i in 1:N
        X[i, 1] = d_vec[i]
        for j in 1:K_ctrl
            X[i, 1 + j] = x_rows[i][j]
        end
    end

    # Time-only demeaning, weighted by the IPW weights when reweighting so that the
    # partialled-out time effects are the ones WLS would fit (#540).
    w = nothing
    tmap_ipw = nothing
    p_raw_by_t = nothing
    p_hat_by_t = nothing
    if reweight
        w, tmap_ipw, p_raw_by_t, p_hat_by_t = _lpdid_ipw_weights_info(d_vec, time_ids)
    end
    y_tilde = copy(y_vec)
    _lpdid_time_demean!(y_tilde, time_ids, w)
    X_tilde = copy(X)
    for k in 1:K
        col = X_tilde[:, k]
        _lpdid_time_demean!(col, time_ids, w)
        X_tilde[:, k] = col
    end

    y_dm = copy(y_tilde)
    X_dm = copy(X_tilde)
    if w !== nothing
        sw = sqrt.(w)
        @inbounds for i in 1:N
            y_dm[i] *= sw[i]
            for k in 1:K
                X_dm[i, k] *= sw[i]
            end
        end
    end

    # Guard unidentified horizon (no within-time variation in ΔD)
    if sum(abs2, @view X_dm[:, 1]) <= T(1e-12)
        return T(NaN), T(NaN), N, zeros(T, K, K)
    end

    # OLS (or WLS after sqrt-weight transform)
    XtX_inv = Matrix{T}(robust_inv(X_dm' * X_dm; silent=true))
    beta_vec = XtX_inv * (X_dm' * y_dm)
    resid = y_dm - X_dm * beta_vec

    # Clustered VCV with absorbed time-FE DoF adjustment; when reweight=true, augment scores
    # with the first-stage propensity-score estimation influence term (B3).
    V = if w !== nothing
        e_unw = y_tilde .- X_tilde * beta_vec
        S_aug = _lpdid_ipw_augmented_scores(X_dm, resid, X_tilde, e_unw, d_vec, time_ids,
                                            tmap_ipw, p_raw_by_t, p_hat_by_t)
        _did_vcov_from_scores(S_aug, XtX_inv, unit_ids, time_ids, cluster; n_absorbed_time=n_t_abs)
    else
        _did_vcov(X_dm, resid, unit_ids, time_ids, cluster; n_absorbed_time=n_t_abs)
    end

    beta = beta_vec[1]
    se = sqrt(max(V[1, 1], zero(T)))

    return beta, se, N, V
end

# =============================================================================
# Pooled regression
# =============================================================================

function _lpdid_pooled_regression(pd::PanelData{T}, outcome_col, cov_cols,
                                   switching, ccs_dict, panel_idx, all_times,
                                   pooled_spec, ylags, dylags, pmd, pmd_baseline,
                                   reweight, cluster, conf_level, is_post, ::Type{T}) where {T}
    pooled_spec === nothing && return nothing

    dt = _panel_time_step(all_times)
    start_h, end_h = is_post ? pooled_spec : _normalize_pre_pooled(pooled_spec)
    n_win = end_h - start_h + 1

    # Exclude outcome lags in pre-pooled regressions so LHS is never spanned by RHS
    eff_ylags = is_post ? ylags : 0
    eff_dylags = is_post ? dylags : 0

    # Use CCS at the maximum horizon
    ccs_h = get(ccs_dict, end_h, Dict{Tuple{Int,Int},Bool}())

    y_vec = T[]
    d_vec = T[]
    x_rows = Vector{T}[]
    unit_ids = Int[]
    time_ids = Int[]

    for g in 1:pd.n_groups
        haskey(panel_idx, g) || continue
        haskey(switching, g) || continue

        for t in all_times
            get(ccs_h, (g, t), false) || continue

            # Pooled LHS: mean(Y_{t+start*dt} ... Y_{t+end*dt}) - baseline (require full window)
            y_sum = zero(T)
            y_count = 0
            valid = true

            if is_post
                for hh in start_h:end_h
                    if haskey(panel_idx[g], t + hh * dt)
                        val = pd.data[panel_idx[g][t + hh * dt], outcome_col]
                        if !isnan(val)
                            y_sum += val
                            y_count += 1
                        end
                    end
                end
            else
                for hh in start_h:end_h
                    if haskey(panel_idx[g], t - hh * dt)
                        val = pd.data[panel_idx[g][t - hh * dt], outcome_col]
                        if !isnan(val)
                            y_sum += val
                            y_count += 1
                        end
                    end
                end
            end
            y_count == n_win || continue
            y_avg = y_sum / T(n_win)

            # Baseline
            if pmd_baseline === nothing
                haskey(panel_idx[g], t - dt) || continue
                y_base = pd.data[panel_idx[g][t - dt], outcome_col]
            else
                y_base = get(get(pmd_baseline, g, Dict()), t, T(NaN))
            end
            isnan(y_base) && continue

            # Switching
            Δ = get(switching[g], t, T(NaN))
            isnan(Δ) && continue

            # Controls
            x_row = T[]
            for l in 1:eff_ylags
                if haskey(panel_idx[g], t - l * dt)
                    val = pd.data[panel_idx[g][t - l * dt], outcome_col]
                    isnan(val) && (valid = false; break)
                    push!(x_row, val)
                else
                    valid = false; break
                end
            end
            !valid && continue

            for l in 1:eff_dylags
                if haskey(panel_idx[g], t - l * dt) && haskey(panel_idx[g], t - (l + 1) * dt)
                    v1 = pd.data[panel_idx[g][t - l * dt], outcome_col]
                    v0 = pd.data[panel_idx[g][t - (l + 1) * dt], outcome_col]
                    (isnan(v1) || isnan(v0)) && (valid = false; break)
                    push!(x_row, v1 - v0)
                else
                    valid = false; break
                end
            end
            !valid && continue

            for c in cov_cols
                if haskey(panel_idx[g], t)
                    val = pd.data[panel_idx[g][t], c]
                    isnan(val) && (valid = false; break)
                    push!(x_row, val)
                else
                    valid = false; break
                end
            end
            !valid && continue

            push!(y_vec, y_avg - y_base)
            push!(d_vec, Δ)
            push!(x_rows, x_row)
            push!(unit_ids, g)
            push!(time_ids, t)
        end
    end

    N = length(y_vec)
    K_ctrl = isempty(x_rows) || isempty(x_rows[1]) ? 0 : length(x_rows[1])
    K = 1 + K_ctrl
    n_t_abs = N > 0 ? length(unique(time_ids)) : 0
    if N < 3 || N <= K + n_t_abs
        return (coef=T(NaN), se=T(NaN), ci_lower=T(NaN), ci_upper=T(NaN), nobs=N)
    end

    X = Matrix{T}(undef, N, K)
    for i in 1:N
        X[i, 1] = d_vec[i]
        for j in 1:K_ctrl
            X[i, 1 + j] = x_rows[i][j]
        end
    end

    # IPW reweighting (same period-propensity weights + first-stage score adjustment as horizon path)
    w = nothing
    tmap_ipw = nothing
    p_raw_by_t = nothing
    p_hat_by_t = nothing
    if reweight
        w, tmap_ipw, p_raw_by_t, p_hat_by_t = _lpdid_ipw_weights_info(d_vec, time_ids)
    end
    y_tilde = copy(y_vec)
    _lpdid_time_demean!(y_tilde, time_ids, w)
    X_tilde = copy(X)
    for k in 1:K
        col = X_tilde[:, k]
        _lpdid_time_demean!(col, time_ids, w)
        X_tilde[:, k] = col
    end

    y_dm = copy(y_tilde)
    X_dm = copy(X_tilde)
    if w !== nothing
        @inbounds for i in 1:N
            sw = sqrt(w[i])
            y_dm[i] *= sw
            for k in 1:K
                X_dm[i, k] *= sw
            end
        end
    end

    if sum(abs2, @view X_dm[:, 1]) <= T(1e-12)
        return (coef=T(NaN), se=T(NaN), ci_lower=T(NaN), ci_upper=T(NaN), nobs=N)
    end

    XtX_inv = Matrix{T}(robust_inv(X_dm' * X_dm; silent=true))
    beta_vec = XtX_inv * (X_dm' * y_dm)
    resid = y_dm - X_dm * beta_vec
    V = if w !== nothing
        e_unw = y_tilde .- X_tilde * beta_vec
        S_aug = _lpdid_ipw_augmented_scores(X_dm, resid, X_tilde, e_unw, d_vec, time_ids,
                                            tmap_ipw, p_raw_by_t, p_hat_by_t)
        _did_vcov_from_scores(S_aug, XtX_inv, unit_ids, time_ids, cluster; n_absorbed_time=n_t_abs)
    else
        _did_vcov(X_dm, resid, unit_ids, time_ids, cluster; n_absorbed_time=n_t_abs)
    end

    coef = beta_vec[1]
    se = sqrt(max(V[1, 1], zero(T)))
    z = T(quantile(Normal(), 1 - (1 - conf_level) / 2))

    return (coef=coef, se=se, ci_lower=coef - z * se, ci_upper=coef + z * se, nobs=N)
end
