# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Two-Way Fixed Effects (TWFE) Difference-in-Differences estimator.

Estimates event-study regression:
    Y_{it} = alpha_i + gamma_t + sum_k beta_k * 1{t - g_i = k} + X_{it}'delta + epsilon_{it}

where g_i is the treatment adoption time for unit i.
"""


"""
    _resolve_varindex(pd::PanelData, name::Union{String, Symbol}) -> Int

Find column index for a variable name in PanelData.
"""
function _resolve_varindex(pd::PanelData, name::Union{String, Symbol})
    s = string(name)
    idx = findfirst(==(s), pd.varnames)
    idx === nothing && throw(ArgumentError("Variable '$s' not found. Available: $(pd.varnames)"))
    idx
end

"""
    _extract_treatment_timing(pd::PanelData{T}, treat_col::Int) -> Dict{Int, Int}

Extract treatment timing from a column of PanelData.

The treatment column should contain: the time period when treatment starts for each
unit, or a sentinel value (0, -1, or NaN/Inf) for never-treated units.

Returns a Dict mapping group_id -> treatment_time (0 for never-treated).
"""
function _extract_treatment_timing(pd::PanelData{T}, treat_col::Int) where {T<:AbstractFloat}
    gmap = _group_index_map(pd.group_id)
    timing = Dict{Int, Int}()
    @inbounds for g in 1:pd.n_groups
        idx = get(gmap, g, nothing)
        treat_time = 0
        if idx !== nothing
            for i in idx
                v = pd.data[i, treat_col]
                if isfinite(v) && v > zero(T)
                    treat_time = round(Int, v)
                    break
                end
            end
        end
        timing[g] = treat_time
    end
    timing
end

"""
    _extract_did_timing(pd::PanelData{T}, treat_col::Int) -> Dict{Int, Int}

Extract treatment timing per panel group in a single O(n) pass, honoring `pd.cohort_id`
when present and mapping `0`, `-1`, `NaN`, or `Inf` in `treat_col` cleanly to never-treated (`0`).
"""
function _extract_did_timing(pd::PanelData{T}, treat_col::Int) where {T<:AbstractFloat}
    timing = _extract_treatment_timing(pd, treat_col)
    if pd.cohort_id !== nothing
        gmap = _group_index_map(pd.group_id)
        @inbounds for g in 1:pd.n_groups
            idx = get(gmap, g, nothing)
            idx !== nothing && !isempty(idx) && (timing[g] = pd.cohort_id[idx[1]])
        end
    end
    timing
end

"""
    _panel_time_step(sorted_times::AbstractVector{Int}) -> Int

Infer the regular calendar grid step `dt` from a sorted vector of unique `time_id` values
via `gcd` of consecutive positive differences (`1` for annual/unit-step panels, `2` for
biennial panels `[2000, 2002, ...]`, `5` for 5-year panels), preserving interior gap
detection whenever a unit skips a period (e.g. `[1, 2, 3, 5, 6]` has `gcd = 1`).
"""
function _panel_time_step(sorted_times::AbstractVector{Int})
    length(sorted_times) < 2 && return 1
    dt = 0
    @inbounds for j in 2:length(sorted_times)
        d = sorted_times[j] - sorted_times[j - 1]
        d > 0 && (dt = dt == 0 ? d : gcd(dt, d))
    end
    dt > 0 ? dt : 1
end

"""
    _cohort_set(timing) -> Vector{Int}

Sorted distinct adoption periods among treated units.

Only `0` marks a never-treated unit. Negative adoption periods are legitimate — an
event-time panel whose `time_id` is centred on the treatment date has periods like `-3:3`,
and `xtset(...; cohort=)` stores such values verbatim (`src/data/panel.jl`). Filtering on
`t > 0` dropped them from every cohort set while `never_treated` (which tests `t == 0`)
excluded them too, so those units contributed to neither side of any comparison: the
estimators returned `ATT = 0.0` with an empty cohort vector and no warning. Translating the
time axis — something no DiD estimand depends on — changed the answer. (#598)

Note that [`_extract_treatment_timing`](@ref) reads a *treatment-timing column*, whose
documented sentinels are `0`, `-1`, `NaN` and `Inf`, and therefore never yields a negative
adoption period. Negative cohorts reach the estimators only through the explicit
`pd.cohort_id` override, where `0` is the sole never-treated sentinel.
"""
_cohort_set(timing::AbstractDict{Int,Int}) =
    sort(unique([t for (_, t) in timing if t != 0]))

"""
    _require_cohorts(cohorts, method) -> cohorts

Guard against a silently degenerate fit. With no adoption period there is no DiD estimand,
and returning `ATT = 0.0` reads as "no effect" rather than "nothing was estimated" (#598).
"""
function _require_cohorts(cohorts::AbstractVector{Int}, method::AbstractString)
    isempty(cohorts) && throw(ArgumentError(
        "$method found no treated cohort: every unit has adoption period 0 (never " *
        "treated). If units ARE treated, check the encoding — adoption periods must use " *
        "the same values as `time_id`, with 0 reserved for never-treated. On an " *
        "event-time panel whose periods include 0, shift the time axis so that 0 is free."))
    cohorts
end

"""
    _estimate_twfe(pd::PanelData{T}, outcome_col::Int, treat_col::Int;
                   leads::Int=0, horizon::Int=5, covariate_cols::Vector{Int}=Int[],
                   control_group::Symbol=:never_treated,
                   cluster::Symbol=:unit, conf_level::Real=DEFAULT_CI_MICRO) where {T}

Internal TWFE event-study regression.

Algorithm:
1. Extract treatment timing per unit
2. Construct event-time dummies (excluding reference period = -1)
3. Apply double-demeaning (unit + time FE) via Frisch-Waugh
4. OLS with clustered SEs
"""
function _estimate_twfe(pd::PanelData{T}, outcome_col::Int, treat_col::Int;
                        leads::Int=0, horizon::Int=5,
                        covariate_cols::Vector{Int}=Int[],
                        control_group::Symbol=:never_treated,
                        cluster::Symbol=:unit,
                        conf_level::Real=DEFAULT_CI_MICRO,
                        collinearity::Symbol=:omit) where {T<:AbstractFloat}
    _validate_conf_level(conf_level)
    N_obs = pd.T_obs
    timing = _extract_did_timing(pd, treat_col)

    # Identify treated/control groups and require at least one treated cohort (H3)
    cohorts = _cohort_set(timing)
    _require_cohorts(cohorts, "TWFE")
    treated_groups = [g for (g, t) in timing if t != 0]
    control_groups = [g for (g, t) in timing if t == 0]
    n_treated = length(treated_groups)
    n_control = length(control_groups)

    if control_group == :not_yet_treated
        @warn "TWFE event-study regression uses all panel units as implicit controls; " *
              "control_group=:not_yet_treated does not restrict the comparison group. " *
              "Use :callaway_santanna, :sun_abraham, or :did_multiplegt to restrict controls."
    elseif control_group == :never_treated && n_control == 0
        @warn "TWFE event-study regression found no never-treated units (control_group=:never_treated); " *
              "identifying event-time effects from staggered timing comparisons across treated cohorts."
    end

    # Event-time grid respecting panel cadence dt (e.g., biennial dt=2 -> [-4, -2, 0, 2, 4], ref=-2)
    grid_vals = sort(unique(vcat(unique(pd.time_id), cohorts)))
    dt = _panel_time_step(grid_vals)
    reference_period = -dt
    event_times_all = collect((-leads * dt):dt:(horizon * dt))
    event_times_est = filter(!=(reference_period), event_times_all)
    n_dummies = length(event_times_est)

    # Build regression matrices
    # Construct event-time dummies for each observation plus Schmidheiny & Siegloch (2023)
    # endpoint bin dummies for treated observations outside [-leads*dt, horizon*dt] (strictly
    # excluding reference_period = -dt so it remains the sole omitted reference baseline).
    pre_bin_cutoff = min(-leads * dt, reference_period)
    post_bin_cutoff = horizon * dt
    D = zeros(T, N_obs, n_dummies)
    d_pre_bin = zeros(T, N_obs)
    d_post_bin = zeros(T, N_obs)
    has_pre_bin = false
    has_post_bin = false
    y = pd.data[:, outcome_col]

    for i in 1:N_obs
        g = pd.group_id[i]
        t = pd.time_id[i]
        g_time = timing[g]
        if g_time != 0  # treated unit (0 is the only never-treated sentinel, #598)
            evt = t - g_time
            if evt < pre_bin_cutoff
                d_pre_bin[i] = one(T)
                has_pre_bin = true
            elseif evt > post_bin_cutoff
                d_post_bin[i] = one(T)
                has_post_bin = true
            else
                for (j, e) in enumerate(event_times_est)
                    if evt == e
                        D[i, j] = one(T)
                    end
                end
            end
        end
    end

    # Append outside-window endpoint bin columns when populated
    bin_cols = Matrix{T}(undef, N_obs, Int(has_pre_bin) + Int(has_post_bin))
    bin_names = String[]
    bc = 0
    if has_pre_bin
        bc += 1
        bin_cols[:, bc] .= d_pre_bin
        push!(bin_names, "e<$pre_bin_cutoff")
    end
    if has_post_bin
        bc += 1
        bin_cols[:, bc] .= d_post_bin
        push!(bin_names, "e>$post_bin_cutoff")
    end

    # Covariates
    n_cov = length(covariate_cols)
    X_cov = n_cov > 0 ? pd.data[:, covariate_cols] : zeros(T, N_obs, 0)

    # Full regressor matrix: [event_time_dummies, endpoint_bins, covariates]
    X_raw = hcat(D, bin_cols, X_cov)

    # Double-demeaning (Frisch-Waugh for unit + time FE)
    y_dm = _double_demean(y, pd.group_id, pd.time_id)
    X_dm = _double_demean_matrix(X_raw, pd.group_id, pd.time_id)

    # Order-preserving collinearity check (#980)
    x_names = vcat(["e=" * string(e) for e in event_times_est],
                   bin_names,
                   [pd.varnames[c] for c in covariate_cols])
    keep_mask, omit_names, cond_est = _resolve_collinearity(X_dm, x_names, collinearity;
                                                            caller="estimate_did")
    keep_idx = findall(keep_mask)
    isempty(keep_idx) && throw(SingularSystemError(
        "estimate_did: all event-study dummies and covariates are zero or collinear with two-way fixed effects.";
        cond=cond_est, collinear_vars=omit_names))
    X_dm_red = X_dm[:, keep_idx]

    # OLS on kept columns
    beta_red = robust_inv(X_dm_red' * X_dm_red) * (X_dm_red' * y_dm)
    resid = y_dm - X_dm_red * beta_red

    # Clustered SEs with absorbed two-way FE degrees-of-freedom adjustment
    n_u_abs = length(unique(pd.group_id))
    n_t_abs = length(unique(pd.time_id))
    V_red = _did_vcov(X_dm_red, resid, pd.group_id, pd.time_id, cluster;
                      n_absorbed_unit=n_u_abs, n_absorbed_time=n_t_abs)
    beta = zeros(T, size(X_dm, 2))
    beta[keep_idx] .= beta_red
    V = zeros(T, size(X_dm, 2), size(X_dm, 2))
    V[keep_idx, keep_idx] .= V_red
    se_all = sqrt.(max.(diag(V), zero(T)))

    # Extract event-time coefficients
    att_est = beta[1:n_dummies]
    se_est = se_all[1:n_dummies]

    # Insert zero for reference period & omitted flags
    att = zeros(T, length(event_times_all))
    se = zeros(T, length(event_times_all))
    omitted_evt = fill(false, length(event_times_all))
    for (j, e) in enumerate(event_times_est)
        idx = findfirst(==(e), event_times_all)
        att[idx] = att_est[j]
        se[idx] = se_est[j]
        omitted_evt[idx] = !keep_mask[j]
    end

    # CIs
    z = T(quantile(Normal(), 1 - (1 - conf_level) / 2))
    ci_lower = att .- z .* se
    ci_upper = att .+ z .* se

    E = length(event_times_all)
    att_vcov = zeros(T, E, E)
    dummy_pos = [findfirst(==(e), event_times_all) for e in event_times_est]
    @inbounds for a in 1:n_dummies, b in 1:n_dummies
        att_vcov[dummy_pos[a], dummy_pos[b]] = V[a, b]
    end

    # Overall ATT: equal-weighted average of non-omitted post-treatment (event_time >= 0) ATTs.
    post_idx = findall(>=(0), event_times_all)
    valid_post = [idx for idx in post_idx if !omitted_evt[idx]]
    if !isempty(valid_post)
        n_post = length(valid_post)
        overall_att = mean(att[valid_post])
        w = fill(one(T) / n_post, n_post)
        V_post = att_vcov[valid_post, valid_post]
        overall_se = sqrt(max(dot(w, V_post * w), zero(T)))
    else
        overall_att = zero(T)
        overall_se = zero(T)
    end

    DIDResult{T}(att, se, ci_lower, ci_upper, event_times_all, reference_period,
                 nothing, nothing, overall_att, overall_se,
                 N_obs, pd.n_groups, n_treated, n_control,
                 :twfe, pd.varnames[outcome_col], pd.varnames[treat_col],
                 control_group, cluster, T(conf_level), att_vcov, :universal,
                 omitted_evt, pd.varnames[outcome_col], nothing)
end

# =============================================================================
# Double-demeaning helpers
# =============================================================================

function _double_demean_impl(y::Vector{T}, group_id::Vector{Int},
                             time_id::Vector{Int}; max_iter::Int=100,
                             tol::Real=1e-10) where {T<:AbstractFloat}
    n = length(y)
    y_dm = copy(y)
    y_prev = similar(y_dm)
    g_buckets = collect(values(_group_index_map(group_id)))
    t_buckets = collect(values(_group_index_map(time_id)))

    converged = false
    iters = 0
    delta = T(Inf)
    @inbounds for iter in 1:max_iter
        iters = iter
        copyto!(y_prev, y_dm)

        # Demean by unit (O(n) pre-indexed buckets)
        for idx in g_buckets
            m = length(idx)
            s = zero(T)
            for i in idx
                s += y_dm[i]
            end
            mu = s / T(m)
            for i in idx
                y_dm[i] -= mu
            end
        end

        # Demean by time (O(n) pre-indexed buckets)
        for idx in t_buckets
            m = length(idx)
            s = zero(T)
            for i in idx
                s += y_dm[i]
            end
            mu = s / T(m)
            for i in idx
                y_dm[i] -= mu
            end
        end

        # Check convergence
        delta = zero(T)
        for i in 1:n
            d = abs(y_dm[i] - y_prev[i])
            d > delta && (delta = d)
        end
        if delta < tol
            converged = true
            break
        end
    end
    return y_dm, converged, iters, delta
end

"""
    _double_demean(y::Vector{T}, group_id::Vector{Int}, time_id::Vector{Int}) where {T}

Remove unit and time fixed effects via iterative demeaning (Frisch-Waugh).
Converges in a few iterations for balanced panels, more for unbalanced.
"""
function _double_demean(y::Vector{T}, group_id::Vector{Int},
                        time_id::Vector{Int}; max_iter::Int=100,
                        tol::Real=1e-10) where {T<:AbstractFloat}
    y_dm, converged, iters, delta = _double_demean_impl(y, group_id, time_id;
                                                        max_iter=max_iter, tol=tol)
    converged || _warn_nonconvergence("_double_demean", iters, max_iter; metric=delta)
    y_dm
end

"""
    _double_demean_matrix(X::Matrix{T}, group_id::Vector{Int},
                          time_id::Vector{Int}) where {T}

Apply double-demeaning to each column of X.
"""
function _double_demean_matrix(X::Matrix{T}, group_id::Vector{Int},
                               time_id::Vector{Int}; max_iter::Int=100,
                               tol::Real=1e-10) where {T<:AbstractFloat}
    K = size(X, 2)
    X_dm = similar(X)
    any_nonconv = false
    worst_iters = 0
    worst_delta = zero(T)
    for k in 1:K
        col_dm, conv, iters, delta = _double_demean_impl(X[:, k], group_id, time_id;
                                                         max_iter=max_iter, tol=tol)
        X_dm[:, k] = col_dm
        if !conv
            any_nonconv = true
            worst_iters = max(worst_iters, iters)
            worst_delta = max(worst_delta, delta)
        end
    end
    any_nonconv && _warn_nonconvergence("_double_demean_matrix", worst_iters, max_iter;
                                        metric=worst_delta)
    X_dm
end
