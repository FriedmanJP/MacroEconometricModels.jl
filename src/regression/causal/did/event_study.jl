# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Event Study Local Projections with panel fixed effects.

Implements `estimate_did_event_study`: Panel event study LP (Jordà 2005, ANRR 2019).

Uses the switching indicator ΔD_{it} and time-only FE (long differencing absorbs unit FE):

    Y_{i,t+h} - Y_{i,t-1} = γ_t^h + β_h ΔD_{it} + X_{it}'δ^h + ε_{i,t+h}

For LP-DiD with full Dube et al. (2025) clean-control-sample options, see `estimate_did_lp`
in `lpdid.jl`.
"""


"""
    estimate_did_event_study(pd::PanelData{T}, outcome::Union{String,Symbol},
                             treatment::Union{String,Symbol};
                             horizon::Int=5, leads::Int=3, lags::Int=4,
                             covariates::AbstractVector=String[],
                             cluster::Symbol=:unit,
                             conf_level::Real=DEFAULT_CI_MICRO) where {T} -> EventStudyLP{T}

Estimate event study impulse responses using local projections with panel FE.

Uses the switching indicator ``\\Delta D_{it}`` (= 1 only at the treatment onset period)
and time-only FE. Already-treated and future-switching controls (units treated during
``t \\dots t+h``) are excluded so controls remain clean across the horizon. Pre-treatment
horizons ``h < -1`` exclude outcome lags ``Y_{t-1} \\dots Y_{t-\\text{lags}}`` so the LHS
``Y_{t+h} - Y_{t-1}`` is never spanned by RHS controls.

# Arguments
- `pd::PanelData{T}`: Panel data
- `outcome::Union{String,Symbol}`: Outcome variable name
- `treatment::Union{String,Symbol}`: Treatment variable (binary 0/1 or timing column)

# Keyword Arguments
- `horizon::Int=5`: Maximum post-treatment horizon
- `leads::Int=3`: Number of pre-treatment leads to estimate (for pre-trends)
- `lags::Int=4`: Number of outcome lags as controls (applied at post-treatment horizons ``h \\ge 0``)
- `covariates::AbstractVector=String[]`: Additional control variable names
- `cluster::Symbol=:unit`: Clustering level (`:unit`, `:time`, `:twoway`)
- `conf_level::Real=DEFAULT_CI_MICRO`: Confidence level (default: `0.90`, `DEFAULT_CI_MICRO`)

# Returns
`EventStudyLP{T}` with dynamic treatment effect coefficients.

# References
- Jordà, Ò. (2005). *AER* 95(1), 161-182.
- Acemoglu, D. et al. (2019). *JPE* 127(1), 47-100.
"""
function estimate_did_event_study(pd::PanelData{T}, outcome::Union{String,Symbol},
                                  treatment::Union{String,Symbol};
                                  horizon::Int=5,
                                  leads::Int=3, lags::Int=4,
                                  covariates::AbstractVector=String[],
                                  cluster::Symbol=:unit,
                                  conf_level::Real=DEFAULT_CI_MICRO) where {T<:AbstractFloat}
    _validate_conf_level(conf_level)
    horizon >= 0 || throw(ArgumentError("horizon must be non-negative, got $horizon"))
    leads >= 0 || throw(ArgumentError("leads must be non-negative, got $leads"))
    lags >= 0 || throw(ArgumentError("lags must be non-negative, got $lags"))
    cluster in (:unit, :time, :twoway) ||
        throw(ArgumentError("cluster must be :unit, :time, or :twoway, got :$cluster"))
    H = horizon
    outcome_col = _resolve_varindex(pd, outcome)
    treat_col = _resolve_varindex(pd, treatment)
    cov_cols = [_resolve_varindex(pd, c) for c in covariates]

    # Build panel lookup
    panel_idx = Dict{Int, Dict{Int, Int}}()
    for i in 1:pd.T_obs
        g = pd.group_id[i]
        t = pd.time_id[i]
        if !haskey(panel_idx, g)
            panel_idx[g] = Dict{Int, Int}()
        end
        panel_idx[g][t] = i
    end
    all_times = sort(unique(pd.time_id))
    dt = _panel_time_step(all_times)

    # Build treatment info using the LP-DiD infrastructure (honoring pd.cohort_id when set)
    treat_binary, switching, first_treat_time = _lpdid_build_treatment(
        pd, treat_col, panel_idx, all_times; use_cohort_id=true)

    # Event-time grid
    reference_period = -1
    event_times_all = collect(-leads:H)
    n_horizons = length(event_times_all)

    coefficients = zeros(T, n_horizons)
    se_vec = zeros(T, n_horizons)
    B_all = Vector{Matrix{T}}(undef, n_horizons)
    resid_all = Vector{Matrix{T}}(undef, n_horizons)
    vcov_all = Vector{Matrix{T}}(undef, n_horizons)
    T_eff_all = Vector{Int}(undef, n_horizons)

    for (hi, h) in enumerate(event_times_all)
        if h == reference_period
            coefficients[hi] = zero(T)
            se_vec[hi] = zero(T)
            B_all[hi] = zeros(T, 1, 1)
            resid_all[hi] = zeros(T, 0, 1)
            vcov_all[hi] = zeros(T, 1, 1)
            T_eff_all[hi] = 0
            continue
        end

        # At pre-treatment horizons (h < -1), LHS is Y_{t+h} - Y_{t-1}, so including
        # outcome lags Y_{t-1}..Y_{t-lags} places the LHS inside the RHS column span
        # (R^2 = 1, algebraically annihilating pre-trends). Exclude outcome lags for h < 0.
        eff_lags = h < 0 ? 0 : lags

        y_h = T[]
        D_h = T[]
        X_h_rows = Vector{Vector{T}}()
        unit_ids_h = Int[]
        time_ids_h = Int[]

        for g in 1:pd.n_groups
            haskey(panel_idx, g) || continue
            haskey(switching, g) || continue

            for t in all_times
                # Need Y at t+h*dt and Y at t-dt
                haskey(panel_idx[g], t + h * dt) || continue
                haskey(panel_idx[g], t - dt) || continue

                # Get switching indicator
                Δ = get(switching[g], t, T(NaN))
                isnan(Δ) && continue

                # Keep only: switching obs (ΔD=1) and clean control obs (ΔD=0)
                if Δ != 1 && Δ != 0
                    continue
                end
                # Clean-control check: a control unit (ΔD=0) must remain untreated
                # at t AND throughout t+dt..t+h*dt (for h >= 0) or t+h*dt..t (for h < 0).
                if Δ == 0
                    tb_g = get(treat_binary, g, Dict{Int,T}())
                    clean_ctrl = true
                    if h >= 0
                        d_end = get(tb_g, t + h * dt, T(NaN))
                        if isnan(d_end) || d_end != zero(T)
                            clean_ctrl = false
                        else
                            for s in 0:h
                                d_s = get(tb_g, t + s * dt, T(NaN))
                                if !isnan(d_s) && d_s != zero(T)
                                    clean_ctrl = false
                                    break
                                end
                            end
                        end
                    else
                        d_now = get(tb_g, t, T(NaN))
                        if isnan(d_now) || d_now != zero(T)
                            clean_ctrl = false
                        else
                            for s in h:0
                                d_s = get(tb_g, t + s * dt, T(NaN))
                                if !isnan(d_s) && d_s != zero(T)
                                    clean_ctrl = false
                                    break
                                end
                            end
                        end
                    end
                    clean_ctrl || continue
                end

                row_h = panel_idx[g][t + h * dt]
                row_base = panel_idx[g][t - dt]

                y_fwd = pd.data[row_h, outcome_col]
                y_base = pd.data[row_base, outcome_col]
                (isnan(y_fwd) || isnan(y_base)) && continue

                dy = y_fwd - y_base

                # Control lags: Y_{i,t-l*dt} (post-treatment horizons only)
                x_row = T[]
                valid_lags = true
                for l in 1:eff_lags
                    if haskey(panel_idx[g], t - l * dt)
                        val = pd.data[panel_idx[g][t - l * dt], outcome_col]
                        isnan(val) && (valid_lags = false; break)
                        push!(x_row, val)
                    else
                        valid_lags = false
                        break
                    end
                end
                !valid_lags && continue

                # Covariates
                if !isempty(cov_cols)
                    row_t = get(panel_idx[g], t, nothing)
                    row_t === nothing && continue
                    for c in cov_cols
                        val = pd.data[row_t, c]
                        isnan(val) && (valid_lags = false; break)
                        push!(x_row, val)
                    end
                    !valid_lags && continue
                end

                push!(y_h, dy)
                push!(D_h, Δ)
                push!(X_h_rows, x_row)
                push!(unit_ids_h, g)
                push!(time_ids_h, t)
            end
        end

        N_h = length(y_h)
        K_ctrl = isempty(X_h_rows) || isempty(X_h_rows[1]) ? 0 : length(X_h_rows[1])
        n_t_abs = N_h > 0 ? length(unique(time_ids_h)) : 0
        if N_h < 3 || N_h <= 1 + K_ctrl + n_t_abs
            coefficients[hi] = T(NaN)
            se_vec[hi] = T(NaN)
            B_all[hi] = zeros(T, 1 + K_ctrl, 1)
            resid_all[hi] = zeros(T, 0, 1)
            vcov_all[hi] = zeros(T, 1 + K_ctrl, 1 + K_ctrl)
            T_eff_all[hi] = N_h
            continue
        end

        # Assemble X: [ΔD, controls]
        X_full = Matrix{T}(undef, N_h, 1 + K_ctrl)
        for i in 1:N_h
            X_full[i, 1] = D_h[i]
            for j in 1:K_ctrl
                X_full[i, 1 + j] = X_h_rows[i][j]
            end
        end
        y_vec = Vector{T}(y_h)

        # Time-only demeaning (long differencing absorbs unit FE)
        y_dm = copy(y_vec)
        _lpdid_time_demean!(y_dm, time_ids_h)
        X_dm = copy(X_full)
        for k in 1:size(X_dm, 2)
            col = X_dm[:, k]
            _lpdid_time_demean!(col, time_ids_h)
            X_dm[:, k] = col
        end

        # Guard unidentified horizon (no within-time variation in ΔD, e.g. no clean controls)
        if sum(abs2, @view X_dm[:, 1]) <= T(1e-12)
            coefficients[hi] = T(NaN)
            se_vec[hi] = T(NaN)
            B_all[hi] = zeros(T, 1 + K_ctrl, 1)
            resid_all[hi] = zeros(T, 0, 1)
            vcov_all[hi] = zeros(T, 1 + K_ctrl, 1 + K_ctrl)
            T_eff_all[hi] = N_h
            continue
        end

        # OLS
        XtX_inv = robust_inv(X_dm' * X_dm; silent=true)
        beta = XtX_inv * (X_dm' * y_dm)
        resid = y_dm - X_dm * beta

        # Clustered SEs with absorbed time-FE degrees-of-freedom adjustment
        V = _did_vcov(X_dm, resid, unit_ids_h, time_ids_h, cluster; n_absorbed_time=n_t_abs)

        coefficients[hi] = beta[1]
        se_vec[hi] = sqrt(max(V[1, 1], zero(T)))
        B_all[hi] = reshape(beta, :, 1)
        resid_all[hi] = reshape(resid, :, 1)
        vcov_all[hi] = V
        T_eff_all[hi] = N_h
    end

    z = T(quantile(Normal(), 1 - (1 - conf_level) / 2))
    ci_lower = coefficients .- z .* se_vec
    ci_upper = coefficients .+ z .* se_vec

    EventStudyLP{T}(coefficients, se_vec, ci_lower, ci_upper,
                    event_times_all, reference_period,
                    B_all, resid_all, vcov_all, T_eff_all,
                    pd.varnames[outcome_col], pd.varnames[treat_col],
                    pd.T_obs, pd.n_groups, lags, leads, H,
                    false, cluster, T(conf_level), pd)
end
