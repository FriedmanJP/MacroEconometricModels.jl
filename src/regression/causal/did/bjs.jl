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


# =============================================================================
# Matrix-free two-way FE normal-equation solver & bipartite connected components
# =============================================================================

"""
    _bjs_connected_components(u_code, t_code, U, P) -> (comp_u, comp_t, n_comp)

Compute connected components of the `(unit, time)` bipartite graph on `Ω₀` in `O(n_ctrl)`
via path-compressed union-find. A treated cell `(g, t)` is FE-identified (BJS Prop. 1)
iff both `g` and `t` appear in `Ω₀` and belong to the same component (`comp_u[u] == comp_t[p]`).
"""
function _bjs_connected_components(u_code::Vector{Int}, t_code::Vector{Int}, U::Int, P::Int)
    parent = collect(1:(U + P))
    @inbounds for o in eachindex(u_code)
        a = _hdfe_find(parent, u_code[o])
        b = _hdfe_find(parent, U + t_code[o])
        a != b && (parent[a] = b)
    end
    comp_u = Vector{Int}(undef, U)
    comp_t = Vector{Int}(undef, P)
    roots = Set{Int}()
    @inbounds for u in 1:U
        r = _hdfe_find(parent, u)
        comp_u[u] = r
        push!(roots, r)
    end
    @inbounds for p in 1:P
        r = _hdfe_find(parent, U + p)
        comp_t[p] = r
        push!(roots, r)
    end
    return comp_u, comp_t, length(roots)
end

"""
    _bjs_solve_fe_normal(u_code, t_code, u_sets, t_sets, w_u, w_p; tol=1e-13, max_iter=500)
        -> (alpha, gamma, fitted)

Solve the two-way fixed-effect normal equations `D₀' D₀ [α; γ] = [w_u; w_p]` on `Ω₀`
in `O(n_ctrl)` memory without ever forming a dense `(U + P) × (U + P)` matrix or dummy
design `X₀`. Eliminates the larger dimension (`max(U, P)`) analytically via Schur complement
and solves the reduced symmetric positive semidefinite graph Laplacian of size `min(U, P)`
by Jacobi-preconditioned Conjugate Gradient (exact in 1 iteration on balanced panels).
Returns `(alpha, gamma, fitted)` where `fitted[o] = alpha[u_code[o]] + gamma[t_code[o]]`.
"""
function _bjs_solve_fe_normal(u_code::Vector{Int}, t_code::Vector{Int},
                              u_sets::Vector{Vector{Int}}, t_sets::Vector{Vector{Int}},
                              w_u::Vector{T}, w_p::Vector{T};
                              tol::T=T(1e-13), max_iter::Int=500) where {T<:AbstractFloat}
    n = length(u_code)
    U = length(u_sets)
    P = length(t_sets)
    n_u = T[T(length(s)) for s in u_sets]
    n_p = T[T(length(s)) for s in t_sets]

    alpha = zeros(T, U)
    gamma = zeros(T, P)

    if U >= P
        # Eliminate α = N_U^{-1}(w_u - B γ), solve S_P γ = r_P of size P
        wu_scaled = Vector{T}(undef, U)
        @inbounds for u in 1:U
            wu_scaled[u] = n_u[u] > zero(T) ? w_u[u] / n_u[u] : zero(T)
        end
        rhs = Vector{T}(undef, P)
        @inbounds for p in 1:P
            s = zero(T)
            for o in t_sets[p]
                s += wu_scaled[u_code[o]]
            end
            rhs[p] = w_p[p] - s
        end

        rhs_norm = norm(rhs)
        if rhs_norm > tol * max(norm(w_p), norm(w_u), one(T))
            ubar = Vector{T}(undef, U)
            Ap = Vector{T}(undef, P)
            r = copy(rhs)
            z = Vector{T}(undef, P)
            @inbounds for p in 1:P
                z[p] = n_p[p] > zero(T) ? r[p] / n_p[p] : zero(T)
            end
            p_dir = copy(z)
            rz = dot(r, z)
            r_tol = tol * max(rhs_norm, one(T))
            for _ in 1:max_iter
                @inbounds for u in 1:U
                    s = zero(T)
                    for o in u_sets[u]
                        s += p_dir[t_code[o]]
                    end
                    ubar[u] = n_u[u] > zero(T) ? s / n_u[u] : zero(T)
                end
                @inbounds for p in 1:P
                    s = zero(T)
                    for o in t_sets[p]
                        s += ubar[u_code[o]]
                    end
                    Ap[p] = n_p[p] * p_dir[p] - s
                end
                pAp = dot(p_dir, Ap)
                p_sq = dot(p_dir, p_dir)
                (!isfinite(pAp) || pAp <= T(1e-30) * max(p_sq, eps(T)^2)) && break
                step = rz / pAp
                @inbounds for p in 1:P
                    gamma[p] += step * p_dir[p]
                    r[p] -= step * Ap[p]
                end
                norm(r) <= r_tol && break
                @inbounds for p in 1:P
                    z[p] = n_p[p] > zero(T) ? r[p] / n_p[p] : zero(T)
                end
                rz_new = dot(r, z)
                (!isfinite(rz_new) || rz_new <= zero(T)) && break
                beta_cg = rz_new / rz
                @inbounds for p in 1:P
                    p_dir[p] = z[p] + beta_cg * p_dir[p]
                end
                rz = rz_new
            end
        end

        @inbounds for u in 1:U
            s = zero(T)
            for o in u_sets[u]
                s += gamma[t_code[o]]
            end
            alpha[u] = n_u[u] > zero(T) ? (w_u[u] - s) / n_u[u] : zero(T)
        end
    else
        # Eliminate γ = N_P^{-1}(w_p - B' α), solve S_U α = r_U of size U
        wp_scaled = Vector{T}(undef, P)
        @inbounds for p in 1:P
            wp_scaled[p] = n_p[p] > zero(T) ? w_p[p] / n_p[p] : zero(T)
        end
        rhs = Vector{T}(undef, U)
        @inbounds for u in 1:U
            s = zero(T)
            for o in u_sets[u]
                s += wp_scaled[t_code[o]]
            end
            rhs[u] = w_u[u] - s
        end

        rhs_norm = norm(rhs)
        if rhs_norm > tol * max(norm(w_u), norm(w_p), one(T))
            pbar = Vector{T}(undef, P)
            Ap = Vector{T}(undef, U)
            r = copy(rhs)
            z = Vector{T}(undef, U)
            @inbounds for u in 1:U
                z[u] = n_u[u] > zero(T) ? r[u] / n_u[u] : zero(T)
            end
            p_dir = copy(z)
            rz = dot(r, z)
            r_tol = tol * max(rhs_norm, one(T))
            for _ in 1:max_iter
                @inbounds for p in 1:P
                    s = zero(T)
                    for o in t_sets[p]
                        s += p_dir[u_code[o]]
                    end
                    pbar[p] = n_p[p] > zero(T) ? s / n_p[p] : zero(T)
                end
                @inbounds for u in 1:U
                    s = zero(T)
                    for o in u_sets[u]
                        s += pbar[t_code[o]]
                    end
                    Ap[u] = n_u[u] * p_dir[u] - s
                end
                pAp = dot(p_dir, Ap)
                p_sq = dot(p_dir, p_dir)
                (!isfinite(pAp) || pAp <= T(1e-30) * max(p_sq, eps(T)^2)) && break
                step = rz / pAp
                @inbounds for u in 1:U
                    alpha[u] += step * p_dir[u]
                    r[u] -= step * Ap[u]
                end
                norm(r) <= r_tol && break
                @inbounds for u in 1:U
                    z[u] = n_u[u] > zero(T) ? r[u] / n_u[u] : zero(T)
                end
                rz_new = dot(r, z)
                (!isfinite(rz_new) || rz_new <= zero(T)) && break
                beta_cg = rz_new / rz
                @inbounds for u in 1:U
                    p_dir[u] = z[u] + beta_cg * p_dir[u]
                end
                rz = rz_new
            end
        end

        @inbounds for p in 1:P
            s = zero(T)
            for o in t_sets[p]
                s += alpha[u_code[o]]
            end
            gamma[p] = n_p[p] > zero(T) ? (w_p[p] - s) / n_p[p] : zero(T)
        end
    end

    fitted = Vector{T}(undef, n)
    @inbounds for o in 1:n
        fitted[o] = alpha[u_code[o]] + gamma[t_code[o]]
    end
    return alpha, gamma, fitted
end

"""Project vector `v` onto unit+time FE span on `Ω₀`: returns `(alpha, gamma, M_D v)`."""
function _bjs_demean_vec(v::AbstractVector{T}, u_code::Vector{Int}, t_code::Vector{Int},
                         u_sets::Vector{Vector{Int}}, t_sets::Vector{Vector{Int}}) where {T<:AbstractFloat}
    U = length(u_sets)
    P = length(t_sets)
    w_u = zeros(T, U)
    w_p = zeros(T, P)
    @inbounds for o in eachindex(v)
        vo = v[o]
        w_u[u_code[o]] += vo
        w_p[t_code[o]] += vo
    end
    alpha, gamma, fitted = _bjs_solve_fe_normal(u_code, t_code, u_sets, t_sets, w_u, w_p)
    return alpha, gamma, Vector{T}(v) .- fitted
end

"""
    _estimate_bjs(pd::PanelData{T}, outcome_col::Int, treat_col::Int;
                   leads::Int=0, horizon::Int=5,
                   covariate_cols::Vector{Int}=Int[],
                   control_group::Symbol=:never_treated,
                   cluster::Symbol=:unit,
                   conf_level::Real=DEFAULT_CI_MICRO) where {T<:AbstractFloat}

Internal Borusyak-Jaravel-Spiess (2024) imputation DiD estimator.

# Algorithm
1. Identify untreated observations (`Ω₀`: never-treated and not-yet-treated cells)
2. Sweep out unit FE (`α_i`) and time FE (`γ_t`) on `Ω₀` via matrix-free Schur-complement PCG
   on pre-indexed `O(n_ctrl)` unit/time buckets and solve only the `K × K` covariate system
3. Impute counterfactual `Y(0) = α̂_i + γ̂_t + Z_it'δ̂` for identified treated cells (Prop. 1)
4. Compute cell-level treatment effect `τ_{it} = Y_{it} - Ŷ(0)_{it}` and group-time ATTs
5. Aggregate to event-time ATTs and compute Theorem 2 / Eq. (7) cluster-robust variance
   with cohort-by-period residual centering, conservative singleton fallback, and `G/(G-1)` scaling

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

    timing = _extract_did_timing(pd, treat_col)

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
    elseif control_group == :not_yet_treated && n_control > 0
        @warn "Borusyak-Jaravel-Spiess imputation estimates fixed effects on all untreated " *
              "observations Ω₀ (both never-treated and not-yet-treated); control_group=:not_yet_treated " *
              "does not exclude never-treated units."
    end

    n_treated = length([g for (g, t) in timing if t != 0])
    n_cov = length(covariate_cols)

    # =========================================================================
    # Step 1: Partition untreated (Ω₀) vs treated (Ω₁) in one O(n) pass
    # =========================================================================
    control_y = T[]
    control_g = Int[]
    control_t = Int[]
    control_rows = Int[]

    treated_y = T[]
    treated_g = Int[]
    treated_t = Int[]
    treated_cohort = Int[]
    treated_rows = Int[]

    @inbounds for ridx in 1:pd.T_obs
        g = pd.group_id[ridx]
        t = pd.time_id[ridx]
        g_time = timing[g]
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

    n_ctrl = length(control_y)
    n_treat = length(treated_y)

    if n_ctrl == 0
        throw(ArgumentError("No untreated observations found for FE estimation"))
    end

    # =========================================================================
    # Step 2: Matrix-free two-way FE (+ covariates) solve on Ω₀ (I4)
    # Zero dense n_ctrl × (U+P+K) dummy matrices and zero (U+P)×(U+P) inversions!
    # =========================================================================
    ctrl_groups_unique = sort(unique(control_g))
    ctrl_times_unique = sort(unique(control_t))
    ctrl_U = length(ctrl_groups_unique)
    ctrl_P = length(ctrl_times_unique)
    unit_col = Dict{Int,Int}(g => i for (i, g) in enumerate(ctrl_groups_unique))
    time_col = Dict{Int,Int}(t => j for (j, t) in enumerate(ctrl_times_unique))

    u_code = Vector{Int}(undef, n_ctrl)
    t_code = Vector{Int}(undef, n_ctrl)
    @inbounds for o in 1:n_ctrl
        u_code[o] = unit_col[control_g[o]]
        t_code[o] = time_col[control_t[o]]
    end
    u_sets = _hdfe_index_sets(u_code, ctrl_U)
    t_sets = _hdfe_index_sets(t_code, ctrl_P)
    comp_u, comp_t, n_comp = _bjs_connected_components(u_code, t_code, ctrl_U, ctrl_P)

    alpha_y0, gamma_y0, y_tilde = _bjs_demean_vec(control_y, u_code, t_code, u_sets, t_sets)

    Z0 = n_cov > 0 ? Matrix{T}(undef, n_ctrl, n_cov) : Matrix{T}(undef, n_ctrl, 0)
    Z_tilde = n_cov > 0 ? Matrix{T}(undef, n_ctrl, n_cov) : Matrix{T}(undef, n_ctrl, 0)
    alpha_Z = Vector{Vector{T}}(undef, n_cov)
    gamma_Z = Vector{Vector{T}}(undef, n_cov)

    if n_cov > 0
        @inbounds for o in 1:n_ctrl
            ridx = control_rows[o]
            for c in 1:n_cov
                Z0[o, c] = pd.data[ridx, covariate_cols[c]]
            end
        end
        for c in 1:n_cov
            ac, gc, ztc = _bjs_demean_vec(@view(Z0[:, c]), u_code, t_code, u_sets, t_sets)
            alpha_Z[c] = ac
            gamma_Z[c] = gc
            Z_tilde[:, c] .= ztc
        end
        Gz = Matrix{T}(Z_tilde' * Z_tilde)
        Gz_sym = Symmetric((Gz .+ Gz') ./ 2)
        Gz_pinv = Matrix{T}(robust_inv(Hermitian(Matrix{T}(Gz_sym)); silent=true))
        delta_hat = Gz_pinv * (Z_tilde' * y_tilde)
        resid0 = y_tilde .- Z_tilde * delta_hat
        alpha_hat = copy(alpha_y0)
        gamma_hat = copy(gamma_y0)
        for c in 1:n_cov
            dc = delta_hat[c]
            @. alpha_hat -= dc * alpha_Z[c]
            @. gamma_hat -= dc * gamma_Z[c]
        end
        ev_z = eigvals(Gz_sym)
        tol_z = T(n_cov) * eps(T) * max(maximum(abs, ev_z; init=zero(T)), one(T))
        rank_Z = count(>(tol_z), ev_z)
    else
        Gz = zeros(T, 0, 0)
        Gz_pinv = zeros(T, 0, 0)
        delta_hat = T[]
        resid0 = y_tilde
        alpha_hat = alpha_y0
        gamma_hat = gamma_y0
        rank_Z = 0
    end

    n_fe_params = ctrl_U + ctrl_P - n_comp + rank_Z
    dof0 = max(n_ctrl - n_fe_params, 1)
    sigma2 = sum(abs2, resid0) / T(dof0)

    # =========================================================================
    # Step 3: Impute counterfactual ONLY for identified treated cells (BJS Prop. 1)
    # A cell (g, t) is identified iff g, t ∈ Ω₀ lie in the SAME connected component
    # (and when covariates are present, its FE-residualized covariate row lies in row(Z̃₀)).
    # =========================================================================
    tau = fill(T(NaN), n_treat)
    identified = falses(n_treat)
    zk = Vector{T}(undef, n_cov)
    zk_tilde = Vector{T}(undef, n_cov)
    @inbounds for k in 1:n_treat
        g = treated_g[k]
        t = treated_t[k]
        ui = get(unit_col, g, 0)
        ti = get(time_col, t, 0)
        (ui > 0 && ti > 0 && comp_u[ui] == comp_t[ti]) || continue
        if n_cov > 0
            ridx = treated_rows[k]
            for c in 1:n_cov
                val = pd.data[ridx, covariate_cols[c]]
                zk[c] = val
                zk_tilde[c] = val - (alpha_Z[c][ui] + gamma_Z[c][ti])
            end
            xnorm = sqrt(T(2) + sum(abs2, zk))
            proj_err = norm(zk_tilde .- Gz * (Gz_pinv * zk_tilde))
            proj_err <= T(1e-6) * max(one(T), xnorm) || continue
            tau[k] = treated_y[k] - (alpha_hat[ui] + gamma_hat[ti] + dot(zk, delta_hat))
        else
            tau[k] = treated_y[k] - (alpha_hat[ui] + gamma_hat[ti])
        end
        identified[k] = true
    end

    # =========================================================================
    # Step 4: Group-time ATT: average identified tau per (cohort, time) cell
    # =========================================================================
    group_time_att = fill(T(NaN), n_cohorts, n_times)
    cell_ng_mat = zeros(T, n_cohorts, n_times)
    treated_by_cell = Dict{Tuple{Int,Int}, Vector{Int}}()
    for k in 1:n_treat
        identified[k] || continue
        push!(get!(() -> Int[], treated_by_cell, (treated_cohort[k], treated_t[k])), k)
    end

    cell_mean = Dict{Tuple{Int,Int}, T}()
    cell_count = Dict{Tuple{Int,Int}, Int}()
    for (key, cell) in treated_by_cell
        cell_mean[key] = mean(@view tau[cell])
        cell_count[key] = length(cell)
    end

    for (ci, g_time) in enumerate(cohorts)
        for (ti, t) in enumerate(all_times)
            mval = get(cell_mean, (g_time, t), T(NaN))
            if !isnan(mval)
                group_time_att[ci, ti] = mval
                cell_ng_mat[ci, ti] = T(cell_count[(g_time, t)])
            end
        end
    end

    # Precompute cohort-level and overall period-mean references for time-cluster centering
    # on single-cohort / single-period horizons (prevents Σ s_k ≡ 0 zeroing macro time shocks, B1).
    cohort_period_means = Dict{Int, Vector{T}}()
    all_period_vals = Dict{Int, Vector{T}}()
    for ((coh, t), mval) in cell_mean
        push!(get!(() -> T[], cohort_period_means, coh), mval)
        push!(get!(() -> T[], all_period_vals, t), mval)
    end
    cohort_t_mean = Dict{Int, T}(coh => mean(vs) for (coh, vs) in cohort_period_means)
    cohort_n_periods = Dict{Int, Int}(coh => length(vs) for (coh, vs) in cohort_period_means)
    n_all_treated_periods = length(all_period_vals)
    overall_t_mean = n_all_treated_periods > 0 ?
        mean(mean(vs) for vs in values(all_period_vals)) : zero(T)

    # =========================================================================
    # Step 5: Aggregate to event-time ATTs + BJS (2024) Theorem 2 / Eq. (7) variance
    # Supports :unit, :time, :twoway (Cameron-Gelbach-Miller), and :none (homoskedastic).
    # =========================================================================
    # Event-time grid respecting panel cadence dt (matches twfe.jl / sun_abraham.jl / callaway_santanna.jl)
    grid_vals = sort(unique(vcat(all_times, cohorts)))
    dt = _panel_time_step(grid_vals)
    reference_period = -dt
    event_times_all = collect((-leads * dt):dt:(horizon * dt))
    E = length(event_times_all)
    att_agg = zeros(T, E)
    omitted_evt = fill(false, E)

    evt_of = [treated_t[k] - treated_cohort[k] for k in 1:n_treat]
    Proj = zeros(T, n_ctrl, E)
    Ne_vec = zeros(Int, E)

    need_unit = cluster === :unit || cluster === :twoway
    need_time = cluster === :time || cluster === :twoway
    need_obs = cluster === :twoway

    all_units = sort(unique(vcat(treated_g, control_g)))
    unit_idx = Dict{Int,Int}(g => i for (i, g) in enumerate(all_units))
    all_t_obs = sort(unique(vcat(treated_t, control_t)))
    time_idx = Dict{Int,Int}(t => i for (i, t) in enumerate(all_t_obs))

    Psi_unit = need_unit ? zeros(T, length(all_units), E) : Matrix{T}(undef, 0, 0)
    Psi_time = need_time ? zeros(T, length(all_t_obs), E) : Matrix{T}(undef, 0, 0)
    floor_unit = zeros(T, E)
    floor_time = zeros(T, E)
    floor_obs = zeros(T, E)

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

    w_u_buf = zeros(T, ctrl_U)
    w_p_buf = zeros(T, ctrl_P)
    w_z_buf = zeros(T, n_cov)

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

        # Matrix-free projection weight vector proj = X₀ (X₀'X₀)⁺ W_e (I4):
        # exact block Schur formula proj = v_D + Z̃₀ (Z̃₀'Z̃₀)⁺ (w_z - Z₀' v_D)
        fill!(w_u_buf, zero(T))
        fill!(w_p_buf, zero(T))
        fill!(w_z_buf, zero(T))
        inv_Ne = one(T) / T(Ne)
        @inbounds for k in Te
            w_u_buf[unit_col[treated_g[k]]] += inv_Ne
            w_p_buf[time_col[treated_t[k]]] += inv_Ne
            if n_cov > 0
                ridx = treated_rows[k]
                for c in 1:n_cov
                    w_z_buf[c] += pd.data[ridx, covariate_cols[c]] * inv_Ne
                end
            end
        end
        _, _, v_D = _bjs_solve_fe_normal(u_code, t_code, u_sets, t_sets, w_u_buf, w_p_buf)
        proj = if n_cov > 0
            delta_w = Gz_pinv * (w_z_buf .- Z0' * v_D)
            v_D .+ Z_tilde * delta_w
        else
            v_D
        end
        Proj[:, ei] .= proj

        if cluster !== :none
            t_set_e = need_time ? unique(Int[treated_t[k] for k in Te]) : Int[]
            n_te = length(t_set_e)
            # For two-way CGM variance, when all treated obs at horizon e share a single calendar
            # period (n_te == 1), Psi_time uses across-period differences where unit-level shocks
            # cancel rather than summing treated unit scores within that period. Omitting those
            # treated rows from Psi_obs prevents V_u - V_h from algebraically cancelling unit shocks.
            record_treated_obs = need_obs && (!need_time || n_te >= 2)

            # BJS (2024) Theorem 2 / Eq. (7): cohort-by-period residual centering for unit/obs
            # clustering with conservative fallback on singleton cells (Ne = 1 or n_{g,t} = 1).
            if need_unit || need_obs
                @inbounds for k in Te
                    key_gt = (treated_cohort[k], treated_t[k])
                    nc = cell_count[key_gt]
                    if nc >= 2
                        s_k = sqrt(T(nc) / T(nc - 1)) * (tau[k] - cell_mean[key_gt]) * inv_Ne
                        need_unit && (Psi_unit[unit_idx[treated_g[k]], ei] += s_k)
                        record_treated_obs && (Psi_obs[obs_idx[(treated_g[k], treated_t[k])], ei] += s_k)
                    elseif Ne >= 2
                        s_k = sqrt(T(Ne) / T(Ne - 1)) * (tau[k] - att_agg[ei]) * inv_Ne
                        need_unit && (Psi_unit[unit_idx[treated_g[k]], ei] += s_k)
                        record_treated_obs && (Psi_obs[obs_idx[(treated_g[k], treated_t[k])], ei] += s_k)
                    else
                        # Singleton horizon (Ne == 1): conservative untreated residual variance floor
                        # (applied to V_u only, never subtracted in V_h, so :twoway retains >= sigma2)
                        need_unit && (floor_unit[ei] += sigma2 * inv_Ne^2)
                    end
                end
            end

            # Time-cluster treated score: MUST center across distinct calendar time clusters so
            # single-cohort horizons never algebraically zero macro time shocks (Σ s_k ≡ 0, B1).
            if need_time
                if n_te >= 2
                    dof_t = sqrt(T(n_te) / T(n_te - 1))
                    @inbounds for k in Te
                        s_k_t = dof_t * (tau[k] - att_agg[ei]) * inv_Ne
                        Psi_time[time_idx[treated_t[k]], ei] += s_k_t
                    end
                else
                    t0 = t_set_e[1]
                    coh0 = treated_cohort[Te[1]]
                    if get(cohort_n_periods, coh0, 0) >= 2
                        H_c = cohort_n_periods[coh0]
                        dof_t = sqrt(T(H_c) / T(H_c - 1))
                        Psi_time[time_idx[t0], ei] += dof_t * (att_agg[ei] - cohort_t_mean[coh0])
                    elseif n_all_treated_periods >= 2
                        dof_t = sqrt(T(n_all_treated_periods) / T(n_all_treated_periods - 1))
                        Psi_time[time_idx[t0], ei] += dof_t * (att_agg[ei] - overall_t_mean)
                    else
                        v_within = Ne >= 2 ?
                            sum(abs2, tau[k] - att_agg[ei] for k in Te) / T(Ne * (Ne - 1)) : zero(T)
                        floor_time[ei] += max(v_within, sigma2 * inv_Ne)
                    end
                end
            end

            # Untreated influence contributions: -proj[o] * resid0[o]
            @inbounds for o in 1:n_ctrl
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
        n_pre = length(pre_eis)
        D_pre = zeros(T, n_ctrl, n_pre)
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
        # Matrix-free projection onto col([D₀, Z₀])^⊥
        D_tilde = Matrix{T}(undef, n_ctrl, n_pre)
        for j in 1:n_pre
            _, _, dtj = _bjs_demean_vec(@view(D_pre[:, j]), u_code, t_code, u_sets, t_sets)
            D_tilde[:, j] .= dtj
        end
        if n_cov > 0
            D_tilde .-= Z_tilde * (Gz_pinv * (Z_tilde' * D_tilde))
        end
        tol_col = T(100) * eps(T) * max(n_ctrl, 1)
        act_cols = [j for j in 1:n_pre if sum(abs2, @view D_tilde[:, j]) > tol_col]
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
                dof_pre = max(n_ctrl - n_fe_params - length(act_eis), 1)
                sigma2_pre = sum(abs2, e_pre) / T(dof_pre)
            end
        end
        for ei in pre_eis
            if !(ei in act_eis)
                att_agg[ei] = T(NaN)
                omitted_evt[ei] = true
            end
        end
    end

    # Assemble clustered covariance with finite-sample G/(G-1) cluster scaling (B1)
    G_u = length(all_units)
    G_t = length(all_t_obs)
    G_o = length(obs_idx)
    scale_u = G_u > 1 ? T(G_u) / T(G_u - 1) : one(T)
    scale_t = G_t > 1 ? T(G_t) / T(G_t - 1) : one(T)
    scale_o = G_o > 1 ? T(G_o) / T(G_o - 1) : one(T)

    if cluster === :unit
        att_vcov = scale_u .* (Psi_unit' * Psi_unit)
        @inbounds for ei in 1:E
            floor_unit[ei] > zero(T) && (att_vcov[ei, ei] += floor_unit[ei])
        end
    elseif cluster === :time
        att_vcov = scale_t .* (Psi_time' * Psi_time)
        @inbounds for ei in 1:E
            floor_time[ei] > zero(T) && (att_vcov[ei, ei] += floor_time[ei])
        end
    elseif cluster === :twoway
        V_u = scale_u .* (Psi_unit' * Psi_unit)
        V_t = scale_t .* (Psi_time' * Psi_time)
        V_h = scale_o .* (Psi_obs' * Psi_obs)
        @inbounds for ei in 1:E
            floor_unit[ei] > zero(T) && (V_u[ei, ei] += floor_unit[ei])
            floor_time[ei] > zero(T) && (V_t[ei, ei] += floor_time[ei])
            floor_obs[ei] > zero(T) && (V_h[ei, ei] += floor_obs[ei])
        end
        att_vcov = V_u .+ V_t .- V_h
        att_vcov = (att_vcov .+ att_vcov') ./ 2
        ev = eigvals(Symmetric(att_vcov))
        if any(ev .< zero(T))
            F = eigen(Symmetric(att_vcov))
            att_vcov = F.vectors * Diagonal(max.(F.values, zero(T))) * F.vectors'
        end
    else
        # Homoskedastic Prop.-6 (:none): W_e' (X₀'X₀)⁺ W_{e'} == proj_e' proj_{e'}
        att_vcov = sigma2 .* (Proj' * Proj)
        @inbounds for ei in 1:E
            Ne_vec[ei] > 0 && (att_vcov[ei, ei] += sigma2 / T(Ne_vec[ei]))
        end
        if !isempty(act_eis)
            att_vcov[act_eis, act_eis] .= sigma2_pre .* G_pre_inv
        end
    end
    att_vcov = Matrix{T}((att_vcov .+ att_vcov') ./ 2)
    se_agg = _safe_diag_se(att_vcov)
    for ei in 1:E
        omitted_evt[ei] && (se_agg[ei] = T(NaN))
    end

    # =========================================================================
    # Step 6: CIs and overall ATT
    # =========================================================================
    z = T(_conf_z(conf_level))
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
                 omitted=omitted_evt, depvar=pd.varnames[outcome_col],
                 band_type=:pointwise, crit_value=z,
                 group_time_axis=:calendar, all_times=all_times,
                 cell_ng=cell_ng_mat)
end
