# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Callaway & Sant'Anna (2021) group-time ATT estimator.

Estimates ATT(g,t) for each cohort g and time t using outcome regression,
then aggregates to event-time ATTs with cohort-size weights.
"""


# Helper: Doubly Robust (Sant'Anna & Zhao 2020; Callaway & Sant'Anna 2021) cell
# ATT(g, t) and per-unit influence function with baseline covariates X.
# Falls back cleanly to Outcome Regression (OR) when a cell is too small or exhibits
# propensity-score separation, and to unconditional diff-in-means when covariates
# have zero within-cell variation.
function _cs_dr_cell(dy_t::Vector{T}, dy_c::Vector{T},
                     X_t::Matrix{T}, X_c::Matrix{T}) where {T<:AbstractFloat}
    n1 = length(dy_t)
    n0 = length(dy_c)
    p_raw = size(X_t, 2)

    # Standardize covariates over the combined (treated ∪ control) cell sample and
    # drop near-constant columns to keep designs well-conditioned.
    X_all = vcat(X_t, X_c)
    keep_cols = Int[]
    mu_x = T[]
    sd_x = T[]
    for j in 1:p_raw
        col = @view X_all[:, j]
        mj = mean(col)
        sj = std(col; corrected=false)
        if isfinite(sj) && sj > T(1e-10)
            push!(keep_cols, j)
            push!(mu_x, mj)
            push!(sd_x, sj)
        end
    end

    if isempty(keep_cols) || n0 <= length(keep_cols) + 1
        # Degenerate covariates or insufficient control degrees of freedom → diff-in-means
        mt = mean(dy_t)
        mc = mean(dy_c)
        att = mt - mc
        infl = Vector{T}(undef, n1 + n0)
        @inbounds for j in 1:n1
            infl[j] = (dy_t[j] - mt) / n1
        end
        @inbounds for j in 1:n0
            infl[n1 + j] = -(dy_c[j] - mc) / n0
        end
        return att, infl
    end

    p_eff = length(keep_cols)
    k = 1 + p_eff
    W1 = Matrix{T}(undef, n1, k)
    W0 = Matrix{T}(undef, n0, k)
    W1[:, 1] .= one(T)
    W0[:, 1] .= one(T)
    @inbounds for (jj, col_idx) in enumerate(keep_cols)
        inv_s = one(T) / sd_x[jj]
        m_j = mu_x[jj]
        for i in 1:n1
            W1[i, 1 + jj] = (X_t[i, col_idx] - m_j) * inv_s
        end
        for i in 1:n0
            W0[i, 1 + jj] = (X_c[i, col_idx] - m_j) * inv_s
        end
    end

    # Step 1: Outcome regression on clean controls (OLS: ΔY_0 ~ W_0)
    G0 = Matrix{T}(W0' * W0)
    G0_inv = Matrix{T}(robust_inv(Symmetric(G0); silent=true))
    beta0 = G0_inv * (W0' * dy_c)
    r1 = dy_t .- W1 * beta0
    r0 = dy_c .- W0 * beta0
    wbar1 = vec(mean(W1; dims=1))

    # Step 2: Logistic propensity score P(G = 1 | W) on combined cell via damped Newton
    use_dr = false
    p_hat = Vector{T}(undef, n1 + n0)
    W_all = vcat(W1, W0)
    G_all = vcat(ones(T, n1), zeros(T, n0))
    if n1 > k && n0 > k
        gamma = zeros(T, k)
        gamma[1] = log(T(n1) / T(n0))
        conv = false
        n_tot = n1 + n0
        ll_cur = T(-Inf)
        for iter in 1:25
            eta = W_all * gamma
            # Numerically stable logistic log-likelihood
            ll = zero(T)
            @inbounds for i in 1:n_tot
                ei = eta[i]
                ll += G_all[i] * ei - (ei > zero(T) ? ei + log1p(exp(-ei)) : log1p(exp(ei)))
                p_hat[i] = ei >= zero(T) ? inv(one(T) + exp(-ei)) : (ex = exp(ei); ex / (one(T) + ex))
            end
            ll_cur = ll
            grad = W_all' * (G_all .- p_hat)
            wt = p_hat .* (one(T) .- p_hat)
            H = Matrix{T}((W_all .* wt)' * W_all)
            # Small ridge check for separation
            if minimum(eigvals(Symmetric(H))) <= T(1e-10) * max(one(T), tr(H))
                break
            end
            step = Matrix{T}(robust_inv(Symmetric(H); silent=true)) * grad
            if !all(isfinite, step)
                break
            end
            # Backtracking line search
            alpha_ls = one(T)
            accepted = false
            for _ in 1:10
                g_try = gamma .+ alpha_ls .* step
                eta_try = W_all * g_try
                ll_try = zero(T)
                @inbounds for i in 1:n_tot
                    ei = eta_try[i]
                    ll_try += G_all[i] * ei - (ei > zero(T) ? ei + log1p(exp(-ei)) : log1p(exp(ei)))
                end
                if isfinite(ll_try) && ll_try >= ll_cur - T(1e-12)
                    gamma = g_try
                    accepted = true
                    break
                end
                alpha_ls *= T(0.5)
            end
            accepted || break
            if maximum(abs, alpha_ls .* step) < T(1e-9)
                conv = true
                break
            end
        end
        if conv
            eta = W_all * gamma
            @inbounds for i in 1:(n1 + n0)
                ei = eta[i]
                p_hat[i] = ei >= zero(T) ? inv(one(T) + exp(-ei)) : (ex = exp(ei); ex / (one(T) + ex))
            end
            p_ctrl = @view p_hat[(n1 + 1):end]
            if all(p -> T(1e-4) < p < one(T) - T(1e-4), p_ctrl)
                use_dr = true
            end
        end
    end

    if use_dr
        # Sant'Anna & Zhao (2020) / Callaway & Sant'Anna (2021) Doubly Robust ATT + IF
        p_ctrl = @view p_hat[(n1 + 1):end]
        w0_raw = p_ctrl ./ (one(T) .- p_ctrl)
        s0 = sum(w0_raw)
        w0 = w0_raw ./ s0
        rbar1 = mean(r1)
        rbar0 = dot(w0, r0)
        att = rbar1 - rbar0

        # Influence function terms (sums to 0 over treated ∪ control):
        # 1) Direct residual variation: (r1 - rbar1)/n1 for treated, -w0*(r0 - rbar0) for controls
        # 2) OR estimation adjustment: -(wbar1 - wbar0_w)' G0_inv W0_j r0_j for controls
        # 3) Logit estimation adjustment: -M_gamma' H_gamma^{-1} W_i (G_i - p_i) for all units
        wbar0_w = vec(W0' * w0)
        or_proj = (wbar1 .- wbar0_w)' * G0_inv
        M_gamma = vec(W0' * (w0 .* (r0 .- rbar0)))
        wt_all = p_hat .* (one(T) .- p_hat)
        H_gamma = Matrix{T}((W_all .* wt_all)' * W_all)
        ps_proj = M_gamma' * Matrix{T}(robust_inv(Symmetric(H_gamma); silent=true))

        infl = Vector{T}(undef, n1 + n0)
        @inbounds for j in 1:n1
            ps_adj = dot(ps_proj, @view W1[j, :]) * (one(T) - p_hat[j])
            infl[j] = (r1[j] - rbar1) / n1 - ps_adj
        end
        @inbounds for j in 1:n0
            w0j = @view W0[j, :]
            or_adj = dot(or_proj, w0j) * r0[j]
            ps_adj = dot(ps_proj, w0j) * (-p_hat[n1 + j])
            infl[n1 + j] = -w0[j] * (r0[j] - rbar0) - or_adj - ps_adj
        end
        return att, infl
    else
        # Exact Outcome Regression (OR) ATT + IF
        att = mean(r1)
        or_proj = wbar1' * G0_inv
        infl = Vector{T}(undef, n1 + n0)
        @inbounds for j in 1:n1
            infl[j] = (r1[j] - att) / n1
        end
        @inbounds for j in 1:n0
            infl[n1 + j] = -dot(or_proj, @view W0[j, :]) * r0[j]
        end
        return att, infl
    end
end

"""
    _estimate_callaway_santanna(pd::PanelData{T}, outcome_col::Int, treat_col::Int;
                                leads::Int=0, horizon::Int=5,
                                covariate_cols::Vector{Int}=Int[],
                                control_group::Symbol=:never_treated,
                                cluster::Symbol=:unit,
                                conf_level::Real=DEFAULT_CI_MICRO,
                                base_period::Symbol=:varying,
                                n_boot::Int=200,
                                rng::AbstractRNG=Random.Xoshiro(1234)) where {T}

Internal Callaway-Sant'Anna (2021) group-time ATT estimator.

Algorithm:
1. Identify cohorts G = unique treatment times
2. For each (g, t): compute ATT(g,t) via unconditional diff-in-means (no covariates)
   or Sant'Anna-Zhao (2020) Doubly Robust (DR) estimation with baseline covariates
   - `:varying` base: pre-treatment uses adjacent preceding period; post uses period before `g`
   - `:universal` base: always uses the immediately preceding observed period before `g`
3. Aggregate: ATT(e) = sum_g w_g * ATT(g, g+e) with observed cell-size weights
4. Analytical unit influence-function covariance V_evt = Φ'Φ and Mammen multiplier-bootstrap
   simultaneous uniform confidence bands (Callaway & Sant'Anna 2021, §4.2).
"""
function _estimate_callaway_santanna(pd::PanelData{T}, outcome_col::Int, treat_col::Int;
                                     leads::Int=0, horizon::Int=5,
                                     covariate_cols::Vector{Int}=Int[],
                                     control_group::Symbol=:never_treated,
                                     cluster::Symbol=:unit,
                                     conf_level::Real=DEFAULT_CI_MICRO,
                                     base_period::Symbol=:varying,
                                     n_boot::Int=200,
                                     rng::AbstractRNG=Random.Xoshiro(1234)) where {T<:AbstractFloat}
    _validate_conf_level(conf_level)

    base_period in (:varying, :universal) ||
        throw(ArgumentError("base_period must be :varying or :universal, got :$base_period"))

    timing = _extract_did_timing(pd, treat_col)

    all_times = sort(unique(pd.time_id))
    n_times = length(all_times)

    # Identify cohorts and control groups
    cohorts = _cohort_set(timing)
    _require_cohorts(cohorts, "Callaway-Sant'Anna")
    never_treated = [g for (g, t) in timing if t == 0]
    n_cohorts = length(cohorts)
    n_control = length(never_treated)

    if control_group == :never_treated && n_control == 0
        throw(ArgumentError("No never-treated units found. Use control_group=:not_yet_treated"))
    end

    # Build panel lookup: dense (unit x time-position) outcome + covariate arrays + presence mask
    tpos = Dict{Int,Int}(tv => k for (k, tv) in enumerate(all_times))
    Ymat = Matrix{T}(undef, pd.n_groups, n_times)
    present = falses(pd.n_groups, n_times)
    n_cov = length(covariate_cols)
    Xarr = n_cov > 0 ? Array{T}(undef, pd.n_groups, n_times, n_cov) : Array{T}(undef, 0, 0, 0)
    for i in 1:pd.T_obs
        g = pd.group_id[i]
        k = tpos[pd.time_id[i]]
        Ymat[g, k] = pd.data[i, outcome_col]
        present[g, k] = true
        if n_cov > 0
            @inbounds for c in 1:n_cov
                Xarr[g, k, c] = pd.data[i, covariate_cols[c]]
            end
        end
    end

    # Compute group-time ATTs + per-cell unit influence-function contributions.
    group_time_att = fill(T(NaN), n_cohorts, n_times)
    group_time_se = fill(T(NaN), n_cohorts, n_times)
    n_units = pd.n_groups
    cell_infl = Dict{Tuple{Int,Int}, Tuple{Vector{Int}, Vector{T}}}()
    cell_ng = Dict{Tuple{Int,Int}, Int}()

    for (ci, g_time) in enumerate(cohorts)
        cohort_units = [g for (g, t) in timing if t == g_time]

        # Universal base period: immediately preceding observed period strictly before g_time
        # (equals g_time - 1 on unit-spaced grids; handles biennial/irregular grids safely).
        pre_pos = findlast(<(g_time), all_times)
        pre_pos === nothing && continue
        universal_base = all_times[pre_pos]

        for (ti, t) in enumerate(all_times)
            # Determine base period for this (g, t) cell
            if base_period == :varying && t < g_time
                ti <= 1 && continue
                base_t = all_times[ti - 1]
            else
                base_t = universal_base
            end

            # Control group selection: exclude units treated at or before max(t, base_t)
            ctrl_threshold = max(t, base_t)
            if control_group == :never_treated
                ctrl_units = never_treated
            else  # :not_yet_treated
                ctrl_units = [u for (u, ut) in timing if ut == 0 || ut > ctrl_threshold]
                ctrl_units = filter(u -> !(u in cohort_units), ctrl_units)
            end
            isempty(ctrl_units) && continue

            kt = tpos[t]
            kb = tpos[base_t]
            t_units = Int[]; dy_treated = T[]
            for u in cohort_units
                if present[u, kt] && present[u, kb]
                    if n_cov > 0
                        okx = true
                        @inbounds for c in 1:n_cov
                            isfinite(Xarr[u, kb, c]) || (okx = false; break)
                        end
                        okx || continue
                    end
                    push!(t_units, u); push!(dy_treated, Ymat[u, kt] - Ymat[u, kb])
                end
            end
            isempty(dy_treated) && continue

            c_units = Int[]; dy_control = T[]
            for u in ctrl_units
                if present[u, kt] && present[u, kb]
                    if n_cov > 0
                        okx = true
                        @inbounds for c in 1:n_cov
                            isfinite(Xarr[u, kb, c]) || (okx = false; break)
                        end
                        okx || continue
                    end
                    push!(c_units, u); push!(dy_control, Ymat[u, kt] - Ymat[u, kb])
                end
            end
            isempty(dy_control) && continue

            n_gt = length(dy_treated); n_ct = length(dy_control)
            infl_units = vcat(t_units, c_units)

            local att_gt::T, infl_vals::Vector{T}
            if n_cov == 0
                mean_t = mean(dy_treated); mean_c = mean(dy_control)
                att_gt = mean_t - mean_c
                infl_vals = Vector{T}(undef, n_gt + n_ct)
                @inbounds for j in 1:n_gt
                    infl_vals[j] = (dy_treated[j] - mean_t) / n_gt
                end
                @inbounds for j in 1:n_ct
                    infl_vals[n_gt + j] = -(dy_control[j] - mean_c) / n_ct
                end
            else
                X_t = Matrix{T}(undef, n_gt, n_cov)
                X_c = Matrix{T}(undef, n_ct, n_cov)
                @inbounds for j in 1:n_gt, c in 1:n_cov
                    X_t[j, c] = Xarr[t_units[j], kb, c]
                end
                @inbounds for j in 1:n_ct, c in 1:n_cov
                    X_c[j, c] = Xarr[c_units[j], kb, c]
                end
                att_gt, infl_vals = _cs_dr_cell(dy_treated, dy_control, X_t, X_c)
            end

            group_time_att[ci, ti] = att_gt
            group_time_se[ci, ti] = sqrt(max(sum(abs2, infl_vals), zero(T)))
            cell_infl[(ci, ti)] = (infl_units, infl_vals)
            cell_ng[(ci, ti)] = n_gt
        end
    end

    # Aggregate to event-time respecting panel cadence dt (matches twfe.jl / sun_abraham.jl / bjs.jl),
    # accumulating the weighted per-unit influence into Φ.
    grid_vals = sort(unique(vcat(all_times, cohorts)))
    dt = _panel_time_step(grid_vals)
    reference_period = -dt
    event_times_all = collect((-leads * dt):dt:(horizon * dt))
    n_evt = length(event_times_all)
    att_agg = zeros(T, n_evt)
    has_est = falses(n_evt)
    Phi = zeros(T, n_units, n_evt)   # Φ[i,ei] = per-unit influence of the event-time-e ATT

    for (ei, e) in enumerate(event_times_all)
        if e == reference_period && base_period == :universal
            att_agg[ei] = zero(T)
            continue
        end

        att_vals = T[]
        weights_e = T[]
        cells_e = Tuple{Int,Int}[]

        for (ci, g_time) in enumerate(cohorts)
            t_target = g_time + e
            ti = get(tpos, t_target, nothing)
            ti === nothing && continue
            isnan(group_time_att[ci, ti]) && continue

            n_obs_cell = T(get(cell_ng, (ci, ti), 0))
            n_obs_cell > zero(T) || continue
            push!(att_vals, group_time_att[ci, ti])
            push!(weights_e, n_obs_cell)
            push!(cells_e, (ci, ti))
        end

        if !isempty(att_vals)
            has_est[ei] = true
            w_total = sum(weights_e)
            w_norm = weights_e ./ w_total
            att_agg[ei] = sum(w_norm .* att_vals)
            @inbounds for (m, cell) in enumerate(cells_e)
                us, vs = cell_infl[cell]
                a = w_norm[m]
                for (u, v) in zip(us, vs)
                    Phi[u, ei] += a * v
                end
                # Cohort-share weight-estimation influence term (Callaway & Sant'Anna 2021, Eq. 3.10):
                # ψ^w_{i,e} = (ATT(g, g+e) - θ_es(e)) / N_e for treated units i ∈ T_{g,e}
                # (us[1:n_gt] are the cell's treated units since infl_units = vcat(t_units, c_units)).
                n_g_cell = cell_ng[cell]
                w_infl_g = (att_vals[m] - att_agg[ei]) / w_total
                for j in 1:n_g_cell
                    Phi[us[j], ei] += w_infl_g
                end
            end
        end
    end

    # Event-time ATT covariance V_evt = Φ'Φ (unit-clustered by construction).
    if cluster != :unit
        @warn "Callaway-Sant'Anna variance uses unit-level (cross-sectional) influence-function " *
              "clustering; cluster=:$cluster is treated as unit-level."
    end
    # Mark unobserved horizons as omitted with NaN ATT/SE/CIs (preserving ref=-dt under :universal).
    omitted_evt = Bool[!has_est[ei] && !(base_period == :universal && event_times_all[ei] == reference_period)
                       for ei in 1:n_evt]
    att_vcov = Phi' * Phi
    att_vcov = (att_vcov .+ att_vcov') ./ 2               # symmetrize FP asymmetry
    se_agg = sqrt.(max.(diag(att_vcov), zero(T)))
    for ei in 1:n_evt
        if omitted_evt[ei]
            att_agg[ei] = T(NaN)
            se_agg[ei] = T(NaN)
        end
    end

    # Simultaneous uniform confidence bands via Mammen (1993) multiplier bootstrap
    # over all active event-time horizons (Callaway & Sant'Anna 2021, §4.2, Algorithm 1).
    z_pw = T(quantile(Normal(), 1 - (1 - conf_level) / 2))
    active_e = [ei for ei in 1:n_evt if se_agg[ei] > T(1e-12) && isfinite(att_agg[ei])]
    c_crit = z_pw
    if length(active_e) >= 2 && n_boot >= 1
        n_act = length(active_e)
        Phi_std = Matrix{T}(undef, n_units, n_act)
        @inbounds for (j, ei) in enumerate(active_e)
            inv_se = one(T) / se_agg[ei]
            for i in 1:n_units
                Phi_std[i, j] = Phi[i, ei] * inv_se
            end
        end
        s5 = sqrt(T(5))
        v_lo = -(s5 - one(T)) / T(2)
        v_hi = (s5 + one(T)) / T(2)
        p_lo = (s5 + one(T)) / (T(2) * s5)
        V_mult = Matrix{T}(undef, n_boot, n_units)
        @inbounds for idx in eachindex(V_mult)
            V_mult[idx] = rand(rng) < p_lo ? v_lo : v_hi
        end
        T_boot = V_mult * Phi_std
        sup_t = Vector{T}(undef, n_boot)
        @inbounds for b in 1:n_boot
            mval = zero(T)
            for j in 1:n_act
                a = abs(T_boot[b, j])
                a > mval && (mval = a)
            end
            sup_t[b] = mval
        end
        c_boot = T(quantile(sup_t, Float64(conf_level)))
        if isfinite(c_boot)
            c_crit = max(c_boot, z_pw)
        end
    end
    ci_lower = att_agg .- c_crit .* se_agg
    ci_upper = att_agg .+ c_crit .* se_agg

    # Overall ATT: equal-weighted mean of estimated post-treatment ATTs; SE via full V_post.
    post_idx = findall(>=(0), event_times_all)
    valid_post = [idx for idx in post_idx if has_est[idx]]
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

    n_treated = length([g for (g, t) in timing if t != 0])

    DIDResult{T}(att_agg, se_agg, ci_lower, ci_upper, event_times_all,
                 reference_period, group_time_att, cohorts,
                 overall_att, overall_se,
                 pd.T_obs, pd.n_groups, n_treated, n_control,
                 :callaway_santanna,
                 pd.varnames[outcome_col], pd.varnames[treat_col],
                 control_group, cluster, T(conf_level), att_vcov, base_period;
                 omitted=omitted_evt, depvar=pd.varnames[outcome_col])
end
