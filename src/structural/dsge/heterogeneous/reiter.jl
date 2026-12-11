# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Rational-expectations Reiter (2009) / Bayer–Luetticke (2020) method for
linearizing heterogeneous agent models.

Jointly linearizes BOTH the backward-looking cross-sectional distribution
transition `D_{t+1} = Λ(a'_t) D_t` AND the forward-looking household Euler
equations `u'(c_t) = β E_t[R_{t+1} u'(c_{t+1}(a'_t, e'))]` (with exact
binding-constraint complementary slackness at `a' = a_min`) together with the
aggregate firm/market-clearing/shock equations. Compresses the distribution
histogram `D_t` onto a zero-sum observability + controllability SVD basis `U_d`
and the consumption policy `c_t` onto an Euler-Krylov SVD basis `U_p`, then
solves the reduced linear rational-expectations system via generalized Schur
(`_solve_qz_quadratic`).

# References
- Reiter, M. (2009). Solving heterogeneous-agent models by projection and
  perturbation. *Journal of Economic Dynamics and Control*, 33(3), 649–665.
- Ahn, S., Kaplan, G., Moll, B., Winberry, T., & Wolf, C. (2018). When
  inequality matters for macro and macro matters for inequality. *NBER
  Macroeconomics Annual*, 32(1), 1–75.
- Bayer, C., & Luetticke, R. (2020). Solving discrete time heterogeneous agent
  models with aggregate risk and many idiosyncratic states by perturbation.
  *Quantitative Economics*, 11(4), 1253–1288.
"""


# =============================================================================
# Shared GE-closure and diagnostics helpers
# =============================================================================

"""
    _aiyagari_foc_derivatives(r_ss, w_ss, K_ss, alpha, delta, Z_val)
        → (dr_dK, dw_dK, dr_dZ, dw_dZ)

Firm-FOC price sensitivities for the Aiyagari GE closure with predetermined capital
`K`: `r = α Z (K/L)^(α-1) − δ`, `w = (1−α) Z (K/L)^α`. In steady-state form,

    ∂r/∂K = (α−1)(r+δ)/K < 0,   ∂w/∂K = α w/K > 0,
    ∂r/∂Z = (r+δ)/Z,            ∂w/∂Z = w/Z.
"""
function _aiyagari_foc_derivatives(r_ss::T, w_ss::T, K_ss::T, alpha::T, delta::T,
                                   Z_val::T) where {T<:AbstractFloat}
    dr_dK = (alpha - one(T)) * (r_ss + delta) / K_ss
    dw_dK = alpha * w_ss / K_ss
    dr_dZ = (r_ss + delta) / Z_val
    dw_dZ = w_ss / Z_val
    return dr_dK, dw_dK, dr_dZ, dw_dZ
end

# Diagnose reduced-transition stability WITHOUT mutating G1 (#234).
function _reiter_warn_unstable(G1::AbstractMatrix{T}, label::AbstractString) where {T<:AbstractFloat}
    rho = maximum(abs, eigvals(G1))
    if rho >= one(T) + T(1e-8)
        @warn "Reiter ($label): reduced HA transition spectral radius ρ = " *
              "$(round(rho; digits=8)) ≥ 1 — the reduced system is indeterminate " *
              "or explosive (likely an incomplete GE block or a mis-scaled " *
              "Jacobian). No silent eigenvalue rescaling is applied (#234)."
    end
    return rho
end

# Exact or central-FD second derivative u''(c) of household utility.
@inline function _reiter_utility_second_deriv(ip::IndividualProblem{T}, c::T) where {T<:AbstractFloat}
    up = ip.utility_prime
    if up isa CRRAMarginalUtility{T}
        cf = max(c, T(1e-15))
        σ = up.sigma
        return -σ * cf^(-σ - one(T))
    end
    cf = max(c, T(1e-12))
    h = max(T(1e-6) * cf, T(1e-9))
    return (up(cf + h) - up(cf - h)) / (T(2) * h)
end

# Center a vector onto the zero-sum mass-preserving hyperplane 1'v = 0.
@inline function _reiter_center!(v::AbstractVector{T}) where {T<:AbstractFloat}
    m = mean(v)
    @inbounds for i in eachindex(v)
        v[i] -= m
    end
    return v
end

# =============================================================================
# Analytical 1-asset household linearization (Euler + budget + Young transition)
# =============================================================================

"""
    _reiter_linearize_household_1d(ss, ip, grid, income) → NamedTuple

Analytically linearize the 1-asset household block around its steady state:
1. Forward-looking Euler equation with binding-constraint slackness at `a' = a_min`:
       dx_t = P_lead E_t[dx_{t+1}] + P_rbud dr_t^{bud} + P_w dw_t + P_reul E_t[dr_{t+1}^{eul}]
2. Budget / savings relation (zero on borrowing-constrained nodes):
       da'_t = -C_diag .* dx_t + b_r dr_t^{bud} + b_w dw_t
3. Sparse Young (2010) histogram Jacobian `J_Lam_ap = ∂(Λ(a') D_ss) / ∂a'`
   (columns sum identically to 0 for exact mass conservation).
4. Optional endogenous-labor sensitivities `(l_D, l_w, l_c, c_w_ghh)`.
"""
function _reiter_linearize_household_1d(ss::HASteadyState{T},
                                        ip::IndividualProblem{T},
                                        grid::HAGrid{T},
                                        income::IncomeProcess{T}) where {T<:AbstractFloat}
    a_grid = grid.grids[1]
    n_a = length(a_grid)
    n_e = length(income.states)
    N = n_a * n_e
    a_min = ip.borrowing_constraint[1]
    a_max = a_grid[end]

    beta = ip.beta
    up = ip.utility_prime
    Pi = income.transition
    e_vals = income.states
    prices_ss = ss.prices
    w_ss = get(prices_ss, :w, one(T))

    c_ss = ss.policies[:consumption]
    a_ss = ss.policies[:savings]
    dist_ss = vec(copy(ss.distribution))
    sD = sum(dist_ss)
    sD > zero(T) && (dist_ss ./= sD)

    ls = ip.labor
    has_labor = ls !== nothing
    ghh = has_labor && ls.kind === :ghh
    sep = has_labor && ls.kind === :separable

    # Budget sensitivities w.r.t. :r and :w via central FD of ip.budget_fn
    gross_R = Vector{T}(undef, n_e)
    dR_dr = Vector{T}(undef, n_e)
    dnet_dr = Vector{T}(undef, n_e)
    dnet_dw_raw = Vector{T}(undef, n_e)
    h_r = T(1e-6)
    h_w = max(T(1e-6) * abs(w_ss), T(1e-7))
    p_rp = copy(prices_ss); p_rp[:r] = prices_ss[:r] + h_r
    p_rm = copy(prices_ss); p_rm[:r] = prices_ss[:r] - h_r
    p_wp = copy(prices_ss); haskey(prices_ss, :w) && (p_wp[:w] = w_ss + h_w)
    p_wm = copy(prices_ss); haskey(prices_ss, :w) && (p_wm[:w] = w_ss - h_w)

    @inbounds for j in 1:n_e
        ej = e_vals[j]
        b0 = ip.budget_fn(zero(T), ej, prices_ss)
        gross_R[j] = ip.budget_fn(one(T), ej, prices_ss) - b0
        b0_rp = ip.budget_fn(zero(T), ej, p_rp)
        b0_rm = ip.budget_fn(zero(T), ej, p_rm)
        R_rp = ip.budget_fn(one(T), ej, p_rp) - b0_rp
        R_rm = ip.budget_fn(one(T), ej, p_rm) - b0_rm
        dR_dr[j] = (R_rp - R_rm) / (T(2) * h_r)
        dnet_dr[j] = (b0_rp - b0_rm) / (T(2) * h_r)
        if haskey(prices_ss, :w)
            b0_wp = ip.budget_fn(zero(T), ej, p_wp)
            b0_wm = ip.budget_fn(zero(T), ej, p_wm)
            dnet_dw_raw[j] = (b0_wp - b0_wm) / (T(2) * h_w)
        else
            dnet_dw_raw[j] = zero(T)
        end
    end

    # Composite good x_ss (equals c_ss except under GHH where x = c - v(n))
    x_ss = Matrix{T}(undef, n_a, n_e)
    ghh_n = zeros(T, n_e)
    ghh_dis = zeros(T, n_e)
    if ghh
        @inbounds for j in 1:n_e
            _, nj, dj = _ghh_net_income(ls, w_ss * e_vals[j])
            ghh_n[j] = nj
            ghh_dis[j] = dj
            for i in 1:n_a
                x_ss[i, j] = max(c_ss[i, j] - dj, T(1e-12))
            end
        end
    else
        @inbounds for j in 1:n_e, i in 1:n_a
            x_ss[i, j] = max(c_ss[i, j], T(1e-12))
        end
    end

    # Per-node budget coefficients & labor derivatives
    c_coeff = ones(T, N)
    b_r = zeros(T, N)
    b_w = zeros(T, N)
    is_con = falses(N)
    l_D = zeros(T, N)
    l_c = zeros(T, N)
    l_w = zero(T)
    c_w_ghh = zero(T)

    @inbounds for j in 1:n_e
        ej = e_vals[j]
        for i in 1:n_a
            k = (j - 1) * n_a + i
            ap_k = a_ss[i, j]
            is_con[k] = (ap_k <= a_min + T(1e-8))
            b_r[k] = dR_dr[j] * a_grid[i] + dnet_dr[j]
            if !has_labor
                b_w[k] = dnet_dw_raw[j]
            elseif ghh
                nj = ghh_n[j]
                b_w[k] = (dnet_dw_raw[j] - ej) + ej * nj
                l_D[k] = ej * nj
                l_w += dist_ss[k] * ej * ls.frisch * nj / max(w_ss, T(1e-12))
                c_w_ghh += dist_ss[k] * ls.frisch * ej * nj
            else # separable
                ck = x_ss[i, j]
                upk = up(ck)
                uppk = _reiter_utility_second_deriv(ip, ck)
                nk = labor_supply(ls, w_ss * ej, upk)
                dn_dc = ls.frisch * nk * (uppk / max(upk, T(1e-15)))
                dn_dw = ls.frisch * nk / max(w_ss, T(1e-12))
                c_coeff[k] = one(T) - w_ss * ej * dn_dc
                b_w[k] = (dnet_dw_raw[j] - ej) + ej * nk + w_ss * ej * dn_dw
                l_D[k] = ej * nk
                l_c[k] = dist_ss[k] * ej * dn_dc
                l_w += dist_ss[k] * ej * dn_dw
            end
        end
    end

    # Sparse P_lead (N × N) and vectors (P_rbud, P_w, P_reul) from linearized Euler
    max_nnz_p = 2 * n_e * N
    p_rows = Vector{Int}(undef, max_nnz_p)
    p_cols = Vector{Int}(undef, max_nnz_p)
    p_vals = Vector{T}(undef, max_nnz_p)
    p_cnt = 0

    P_rbud = zeros(T, N)
    P_w    = zeros(T, N)
    P_reul = zeros(T, N)

    # Sparse Young transition derivative J_Lam_ap = ∂(Λ(a') D_ss) / ∂a' (N × N)
    j_rows = Vector{Int}(undef, max_nnz_p)
    j_cols = Vector{Int}(undef, max_nnz_p)
    j_vals = Vector{T}(undef, max_nnz_p)
    j_cnt = 0

    @inbounds for j in 1:n_e
        for i in 1:n_a
            k = (j - 1) * n_a + i
            if is_con[k]
                # Binding borrowing constraint: da'_k = 0, consumption absorbs budget
                P_rbud[k] = b_r[k] / c_coeff[k]
                P_w[k]    = b_w[k] / c_coeff[k]
                P_reul[k] = zero(T)
                continue
            end

            ap_k = a_ss[i, j]
            at_ceil = (ap_k >= a_max - T(1e-8))
            p_idx, w_lo, w_hi = _young_bracket(a_grid, ap_k)
            dp = a_grid[p_idx + 1] - a_grid[p_idx]

            # Euler equation coefficients at interior node k
            kappa_k = zero(T)
            E_r_k = zero(T)
            row_start = p_cnt + 1
            for jp in 1:n_e
                p_tr = Pi[j, jp]
                p_tr < T(1e-20) && continue
                xp = max(w_lo * x_ss[p_idx, jp] + w_hi * x_ss[p_idx + 1, jp], T(1e-12))
                s_jp = (at_ceil || dp <= T(1e-15)) ? zero(T) :
                       max((x_ss[p_idx + 1, jp] - x_ss[p_idx, jp]) / dp, zero(T))
                up_p = up(xp)
                upp_p = _reiter_utility_second_deriv(ip, xp)
                wgt_e = beta * p_tr * gross_R[jp] * upp_p
                kappa_k += wgt_e * s_jp
                E_r_k += beta * p_tr * dR_dr[jp] * up_p

                dst_base = (jp - 1) * n_a
                if w_lo > T(1e-20)
                    p_cnt += 1
                    p_rows[p_cnt] = k
                    p_cols[p_cnt] = dst_base + p_idx
                    p_vals[p_cnt] = wgt_e * w_lo
                end
                if w_hi > T(1e-20)
                    p_cnt += 1
                    p_rows[p_cnt] = k
                    p_cols[p_cnt] = dst_base + p_idx + 1
                    p_vals[p_cnt] = wgt_e * w_hi
                end
            end
            alpha_k = _reiter_utility_second_deriv(ip, x_ss[i, j]) + kappa_k * c_coeff[k]
            inv_alpha = inv(alpha_k)
            for idx_nz in row_start:p_cnt
                p_vals[idx_nz] *= inv_alpha
            end
            P_rbud[k] = (kappa_k * inv_alpha) * b_r[k]
            P_w[k]    = (kappa_k * inv_alpha) * b_w[k]
            P_reul[k] = E_r_k * inv_alpha

            # Distribution transition derivative column k (zero if clamped or zero mass)
            if !at_ceil && dp > T(1e-15) && dist_ss[k] > T(1e-30)
                slope = dist_ss[k] / dp
                for jp in 1:n_e
                    p_tr = Pi[j, jp]
                    p_tr < T(1e-20) && continue
                    dst_base = (jp - 1) * n_a
                    val = slope * p_tr
                    j_cnt += 1
                    j_rows[j_cnt] = dst_base + p_idx
                    j_cols[j_cnt] = k
                    j_vals[j_cnt] = -val
                    j_cnt += 1
                    j_rows[j_cnt] = dst_base + p_idx + 1
                    j_cols[j_cnt] = k
                    j_vals[j_cnt] = val
                end
            end
        end
    end

    resize!(p_rows, p_cnt); resize!(p_cols, p_cnt); resize!(p_vals, p_cnt)
    resize!(j_rows, j_cnt); resize!(j_cols, j_cnt); resize!(j_vals, j_cnt)
    P_lead = sparse(p_rows, p_cols, p_vals, N, N)
    J_Lam_ap = sparse(j_rows, j_cols, j_vals, N, N)

    # Zero savings coefficients on constrained nodes so projection error never
    # violates a'_t[k] = a_min.
    c_sav = copy(c_coeff)
    b_r_sav = copy(b_r)
    b_w_sav = copy(b_w)
    @inbounds for k in 1:N
        if is_con[k]
            c_sav[k] = zero(T)
            b_r_sav[k] = zero(T)
            b_w_sav[k] = zero(T)
        end
    end

    return (; P_lead, P_rbud, P_w, P_reul, J_Lam_ap, c_sav, b_r_sav, b_w_sav,
              dist_ss, has_labor, ghh, sep, l_D, l_c, l_w, c_w_ghh, is_con)
end

# Build orthonormal Euler-Krylov policy reduction basis U_p (N × n_p).
function _reiter_policy_basis(P_lead::SparseMatrixCSC{T},
                              P_rbud::Vector{T}, P_w::Vector{T}, P_reul::Vector{T},
                              n_max::Int) where {T<:AbstractFloat}
    N = length(P_rbud)
    n_k = 24
    cols = Vector{Vector{T}}()
    for seed in (P_rbud, P_w, P_reul)
        ns = norm(seed)
        ns <= T(1e-14) && continue
        v = seed ./ ns
        push!(cols, v)
        for _ in 1:(n_k - 1)
            v_next = P_lead * v
            nv = norm(v_next)
            nv <= T(1e-14) && break
            push!(cols, v_next)
            v = v_next
        end
    end
    if isempty(cols)
        return reshape(fill(one(T) / sqrt(T(N)), N), N, 1)
    end
    K_mat = Matrix{T}(undef, N, length(cols))
    for (j, col) in enumerate(cols)
        K_mat[:, j] .= col
    end
    F = svd(K_mat)
    n_avail = min(length(F.S), N)
    s_thresh = F.S[1] * T(1e-7)
    n_keep = count(s -> s > s_thresh, F.S[1:n_avail])
    n_p = clamp(n_keep, 1, min(n_max, n_avail))
    return Matrix{T}(F.U[:, 1:n_p])
end

# Build zero-sum orthonormal observability + controllability distribution basis U_d (N × n_red).
function _reiter_distribution_basis(Lambda_ss::SparseMatrixCSC{T},
                                    obs_seeds::Vector{Vector{T}},
                                    ctrl_seeds::Vector{Vector{T}},
                                    n_reduced::Int) where {T<:AbstractFloat}
    N = size(Lambda_ss, 1)
    max_red = min(n_reduced, N - 1)
    max_red <= 0 && return zeros(T, N, 0)

    Lambda_ssT = copy(transpose(Lambda_ss))
    # Anchor the top 2 observability directions of the primary aggregate (a_vec and Λ' a_vec)
    # projected onto the zero-sum hyperplane 1'v = 0 so aggregate capital K = a'd and
    # one-step capital evolution a'Λd are represented without projection loss.
    anch_cols = Vector{Vector{T}}()
    v0 = _reiter_center!(copy(obs_seeds[1]))
    nv0 = norm(v0)
    if nv0 > T(1e-14)
        push!(anch_cols, v0 ./ nv0)
        if max_red >= 2
            v1 = _reiter_center!(Lambda_ssT * obs_seeds[1])
            # Orthogonalize v1 against v0
            v1 .-= dot(v1, anch_cols[1]) .* anch_cols[1]
            _reiter_center!(v1)
            nv1 = norm(v1)
            nv1 > T(1e-12) && push!(anch_cols, v1 ./ nv1)
        end
    end

    n_anch = length(anch_cols)
    Q_anch = Matrix{T}(undef, N, n_anch)
    for j in 1:n_anch
        Q_anch[:, j] .= anch_cols[j]
    end
    if n_anch >= max_red
        return Q_anch[:, 1:max_red]
    end

    # Collect observability (Λ'^k v) + controllability (Λ^k b) directions (zero-sum)
    n_obs_steps = min(24, max(n_reduced * 2, 16))
    n_ctrl_steps = min(20, max(n_reduced * 2, 12))
    snap_cols = Vector{Vector{T}}()
    decay = T(0.92)

    for seed in obs_seeds
        v = copy(seed)
        w = one(T)
        for _ in 1:n_obs_steps
            vc = _reiter_center!(copy(v))
            nvc = norm(vc)
            nvc > T(1e-14) && push!(snap_cols, (w / nvc) .* vc)
            v = Lambda_ssT * v
            w *= decay
        end
    end

    for seed in ctrl_seeds
        u = _reiter_center!(copy(seed))
        nu0 = norm(u)
        nu0 <= T(1e-14) && continue
        u ./= nu0
        w = one(T)
        for _ in 1:n_ctrl_steps
            uc = _reiter_center!(copy(u))
            nuc = norm(uc)
            nuc <= T(1e-14) && break
            push!(snap_cols, (w / nuc) .* uc)
            u = Lambda_ss * u
            w *= decay
        end
    end

    if isempty(snap_cols)
        return Q_anch
    end

    M_snap = Matrix{T}(undef, N, length(snap_cols))
    for (j, col) in enumerate(snap_cols)
        M_snap[:, j] .= col
    end
    # Project orthogonal to anchored columns (and zero-sum)
    if n_anch > 0
        M_snap .-= Q_anch * (Q_anch' * M_snap)
    end
    F_perp = svd(M_snap)
    n_rem = max_red - n_anch
    n_avail = min(length(F_perp.S), n_rem)
    n_extra = if n_avail > 0 && F_perp.S[1] > T(1e-12)
        s_thresh = F_perp.S[1] * T(1e-9)
        count(s -> s > s_thresh, F_perp.S[1:n_avail])
    else
        0
    end

    U_raw = n_extra > 0 ? hcat(Q_anch, F_perp.U[:, 1:n_extra]) : Q_anch
    # Final zero-sum projection + thin QR re-orthogonalization
    for j in 1:size(U_raw, 2)
        _reiter_center!(view(U_raw, :, j))
    end
    U_orth = Matrix{T}(qr(U_raw).Q)
    return U_orth[:, 1:size(U_raw, 2)]
end

# Compute explained variance of one-step capital response under reduced basis U_d.
function _reiter_explained_variance(Lambda_ss::SparseMatrixCSC{T},
                                    U_d::AbstractMatrix{T},
                                    G1_dist::AbstractMatrix{T},
                                    a_vec::AbstractVector{T},
                                    K_loading::AbstractVector{T},
                                    dx_T::T, n_sim::Int,
                                    rng_actual::AbstractRNG) where {T<:AbstractFloat}
    N = length(a_vec)
    n_test = min(n_sim, 100)
    var_full = zero(T)
    var_resid = zero(T)
    for _ in 1:n_test
        noise = randn(rng_actual, T, N)
        noise .-= mean(noise)
        delta_test = dx_T .* noise
        dK_full = dot(a_vec, Lambda_ss * delta_test)
        d_tilde = U_d' * delta_test
        dK_red = dot(K_loading, G1_dist * d_tilde)
        var_full += dK_full^2
        var_resid += (dK_full - dK_red)^2
    end
    explained = var_full > zero(T) ? one(T) - var_resid / var_full : one(T)
    return clamp(explained, zero(T), one(T))
end

# =============================================================================
# _reiter_linearize — Genuine Rational-Expectations Reiter (2009) Linearization
# =============================================================================

"""
    _reiter_linearize(ss, ip, grid, income; n_reduced=50, dx=1e-6, n_sim=200,
                      model=:aiyagari, het_params=Dict(), rng=nothing,
                      hh_solver=:egm)
        → (G1, impact, n_red, explained, U_k, C_obs, D_obs, obs_names)

Linearize a heterogeneous agent model around its stationary equilibrium via
genuine rational-expectations Reiter (2009) / Bayer–Luetticke (2020) reduction.

Jointly linearizes:
1. The backward-looking Young (2010) distribution transition `D_{t+1} = Λ(a'_t) D_t`,
2. The forward-looking household Euler equation `u'(c_t) = β E_t[R_{t+1} u'(c_{t+1})]`
   (with exact binding-constraint slackness at `a' = a_min`), and
3. The aggregate equilibrium block (firm FOCs / endogenous labor for Aiyagari,
   zero-net-supply bond clearing for Huggett).

The minimal state vector is `x_t = [d̃_t; Z_{t-1}]` (or `[d̃_t; w_{t-1}]` for
Huggett) of length `n_red + 1` (eliminating the collinear redundant `K` state),
and predetermined aggregate capital `K_t = K_loading' d̃_t` has exact zero impact
jump (`D_obs[K, :] == 0`). Full aggregate observables (`K, r, w, Y, C[, L]` for
Aiyagari; `r, C` for Huggett; `K, B, r_a, r_b, w, Y, C` for two-asset) are
exposed in `(C_obs, D_obs, obs_names)`.

# Returns
- `G1::Matrix{T}` — `(n_red + 1) × (n_red + 1)` state transition matrix
- `impact::Matrix{T}` — `(n_red + 1) × 1` shock impact vector
- `n_red::Int` — actual number of retained distribution basis vectors
- `explained::T` — explained variance of one-step aggregate capital dynamics
- `U_k::Matrix{T}` — `N × n_red` zero-sum orthonormal reduction basis
- `C_obs::Matrix{T}` — `n_obs × (n_red + 1)` observation matrix
- `D_obs::Matrix{T}` — `n_obs × 1` impact feed-through matrix (`D_obs[1, 1] == 0` for `K`)
- `obs_names::Vector{String}` — aggregate observable names
"""
function _reiter_linearize(ss::HASteadyState{T}, ip::IndividualProblem{T},
                            grid::HAGrid{T}, income::IncomeProcess{T};
                            n_reduced::Int=50, dx::Real=T(1e-6),
                            n_sim::Int=200,
                            model::Symbol=:aiyagari,
                            het_params::Dict{Symbol,T}=Dict{Symbol,T}(),
                            rng::Union{Nothing,AbstractRNG}=nothing,
                            hh_solver::Symbol=:egm) where {T<:AbstractFloat}
    if grid.n_dims == 2
        return _reiter_linearize_two_asset(ss, ip, grid, income;
            n_reduced=n_reduced, dx=dx, n_sim=n_sim, het_params=het_params,
            rng=rng, hh_solver=hh_solver)
    end
    grid.n_dims == 1 || throw(ArgumentError(
        "solve (Reiter): one-asset Reiter linearization requires a 1-D or 2-D grid, got grid.n_dims = $(grid.n_dims) — pass a 1-D or 2-D HAGrid."))
    ip.n_asset_dims == 1 || throw(ArgumentError(
        "solve (Reiter): one-asset Reiter linearization requires n_asset_dims == 1, got $(ip.n_asset_dims) — pass a matching IndividualProblem."))

    # Validate required Aiyagari parameters up front (no magic-number defaults; #236)
    if model !== :huggett
        for k in (:alpha, :delta, :rho_z)
            haskey(het_params, k) || throw(SpecificationError(
                "solve (Reiter Aiyagari): model specification missing required parameter :$k (present keys: $(sort!(collect(keys(het_params))))) — declare :$k in model parameters.";
                context="reiter"))
        end
    end

    rng_actual = isnothing(rng) ? Random.Xoshiro(1234) : rng
    dx_T = T(dx)

    n_a = grid.n_points[1]
    n_e = grid.n_income
    N = n_a * n_e
    a_grid = grid.grids[1]
    a_pol_ss = ss.policies[:savings]
    c_pol_ss = ss.policies[:consumption]
    Lambda_ss = _build_transition_matrix(a_pol_ss, grid, income)

    # ── Step 1: Analytical household linearization (Euler + budget + Young) ─
    hh_lin = _reiter_linearize_household_1d(ss, ip, grid, income)
    P_lead   = hh_lin.P_lead
    P_rbud   = hh_lin.P_rbud
    P_w      = hh_lin.P_w
    P_reul   = hh_lin.P_reul
    J_Lam_ap = hh_lin.J_Lam_ap
    c_sav    = hh_lin.c_sav
    b_r_sav  = hh_lin.b_r_sav
    b_w_sav  = hh_lin.b_w_sav
    dist_ss  = hh_lin.dist_ss

    # ── Step 2: Policy reduction basis U_p (Euler-Krylov SVD) ───────────────
    n_pol_max = min(max(n_reduced, 24), 45, N)
    U_p = _reiter_policy_basis(P_lead, P_rbud, P_w, P_reul, n_pol_max)
    n_p = size(U_p, 2)

    P_lead_red = Matrix{T}(U_p' * (P_lead * U_p))
    p_rbud     = Vector{T}(U_p' * P_rbud)
    p_w        = Vector{T}(U_p' * P_w)
    p_reul     = Vector{T}(U_p' * P_reul)

    # ── Step 3: Distribution reduction basis U_d (Obs + Ctrl, zero-sum) ─────
    a_vec = Vector{T}(undef, N)
    @inbounds for j in 1:n_e
        offset = (j - 1) * n_a
        for i in 1:n_a
            a_vec[offset + i] = a_grid[i]
        end
    end
    c_vec = vec(c_pol_ss)
    a_sav_vec = vec(a_pol_ss)

    obs_seeds = model === :huggett ? Vector{T}[a_sav_vec, a_vec, c_vec] :
                (hh_lin.has_labor ? Vector{T}[a_vec, c_vec, hh_lin.l_D] : Vector{T}[a_vec, c_vec])
    ctrl_seeds = Vector{T}[
        J_Lam_ap * (.-c_sav .* P_rbud .+ b_r_sav),
        J_Lam_ap * (.-c_sav .* P_w .+ b_w_sav),
        J_Lam_ap * (.-c_sav .* P_reul),
    ]
    for jp in 1:min(4, n_p)
        push!(ctrl_seeds, J_Lam_ap * (.-c_sav .* view(U_p, :, jp)))
    end

    U_d = _reiter_distribution_basis(Lambda_ss, obs_seeds, ctrl_seeds, n_reduced)
    n_red = size(U_d, 2)
    G1_dist = Matrix{T}(U_d' * (Lambda_ss * U_d))
    K_loading = Vector{T}(U_d' * a_vec)
    c_D = Vector{T}(U_d' * c_vec)
    c_m = Vector{T}(U_p' * dist_ss)

    explained = _reiter_explained_variance(Lambda_ss, U_d, G1_dist, a_vec,
                                           K_loading, dx_T, n_sim, rng_actual)

    # Projected distribution sensitivities to policy m_t and prices (r, w)
    J_m = Matrix{T}(U_d' * (J_Lam_ap * (.-c_sav .* U_p)))   # n_red × n_p
    J_r = Vector{T}(U_d' * (J_Lam_ap * b_r_sav))             # n_red
    J_w = Vector{T}(U_d' * (J_Lam_ap * b_w_sav))             # n_red

    # ── Step 4A: Huggett Rational-Expectations QZ closure ───────────────────
    if model === :huggett
        rho_e = T(get(het_params, :rho_e, get(het_params, :rho_z, T(0.9))))
        sigma_e = T(get(het_params, :sigma_z, get(het_params, :sigma_e, one(T))))

        # Joint RE vector Y_t = [d̃_{t+1} (n_red); dw_t (1); m_t (n_p); dr_t (1)]
        idx_d = 1:n_red
        idx_w = n_red + 1
        idx_m = (n_red + 2):(n_red + 1 + n_p)
        idx_r = n_red + 2 + n_p
        n_qz = idx_r

        f_0    = zeros(T, n_qz, n_qz)
        f_1    = zeros(T, n_qz, n_qz)
        f_lead = zeros(T, n_qz, n_qz)
        f_eps  = zeros(T, n_qz, 1)

        # (1) Distribution: d̃_{t+1} - J_m m_t - J_r dr_t - J_w dw_t - G1_dist d̃_t = 0
        @inbounds for i in 1:n_red
            f_0[i, i] = one(T)
        end
        f_0[idx_d, idx_w] .= .-J_w
        f_0[idx_d, idx_m] .= .-J_m
        f_0[idx_d, idx_r] .= .-J_r
        f_1[idx_d, idx_d] .= .-G1_dist

        # (2) Endowment shock: dw_t - ρ_e dw_{t-1} - σ_e ε_t = 0
        f_0[idx_w, idx_w] = one(T)
        f_1[idx_w, idx_w] = -rho_e
        f_eps[idx_w, 1]   = -sigma_e

        # (3) Forward Euler (ex-ante r_t): m_t - P_lead E_t[m_{t+1}] - (p_rbud + p_reul) dr_t - p_w dw_t = 0
        @inbounds for i in 1:n_p
            f_0[n_red + 1 + i, n_red + 1 + i] = one(T)
        end
        f_lead[idx_m, idx_m] .= .-P_lead_red
        f_0[idx_m, idx_r]    .= .-(p_rbud .+ p_reul)
        f_0[idx_m, idx_w]    .= .-p_w

        # (4) Bond market clearing: a'_ss' dD_t + D_ss' da'_t = 0
        #     sav_load' d̃_t + (-D_ss' (c_sav .* U_p)) m_t + (D_ss' b_r_sav) dr_t + (D_ss' b_w_sav) dw_t = 0
        sav_load = Vector{T}(U_d' * a_sav_vec)
        A_m = Vector{T}(U_p' * (.-c_sav .* dist_ss))
        A_r_bud = dot(dist_ss, b_r_sav)
        A_w_bud = dot(dist_ss, b_w_sav)
        f_1[idx_r, idx_d] .= sav_load
        f_0[idx_r, idx_m] .= A_m
        f_0[idx_r, idx_r]  = A_r_bud
        f_0[idx_r, idx_w]  = A_w_bud

        qz = _solve_qz_quadratic(f_0, f_1, f_lead, f_eps; sparse=false)
        S_idx = 1:(n_red + 1)
        G1 = Matrix{T}(qz.G[S_idx, S_idx])
        impact_vec = Matrix{T}(qz.impact[S_idx, :])

        # Observables: ["r", "C"] with y_t = C_obs x_t + D_obs ε_t, x_t = [d̃_t; w_{t-1}]
        P_x = qz.G[idx_m, S_idx]
        P_e = qz.impact[idx_m, :]
        r_x = qz.G[idx_r:idx_r, S_idx]
        r_e = qz.impact[idx_r:idx_r, :]

        C_obs = zeros(T, 2, n_red + 1)
        D_obs = zeros(T, 2, 1)
        C_obs[1, :] .= vec(r_x)
        D_obs[1, 1]  = r_e[1, 1]
        C_obs[2, 1:n_red] .= c_D
        C_obs[2, :] .+= vec(c_m' * P_x)
        D_obs[2, 1]  = dot(c_m, vec(P_e))
        obs_names = String["r", "C"]

        _reiter_warn_unstable(G1, "Huggett")
        return G1, impact_vec, n_red, explained, U_d, C_obs, D_obs, obs_names
    end

    # ── Step 4B: Aiyagari / Production Rational-Expectations QZ closure ─────
    alpha_val = T(het_params[:alpha])
    delta_val = T(het_params[:delta])
    Z_val     = T(get(het_params, :Z, one(T)))
    rho_z     = T(het_params[:rho_z])
    sigma_z   = T(get(het_params, :sigma_z, one(T)))
    K_ss      = ss.aggregates[:K]
    L_ss      = T(get(ss.aggregates, :L, get(het_params, :L, one(T))))
    Y_ss      = T(get(ss.aggregates, :Y, Z_val * K_ss^alpha_val * L_ss^(one(T) - alpha_val)))
    r_ss      = ss.prices[:r]
    w_ss      = ss.prices[:w]

    dr_dK, dw_dK, dr_dZ, dw_dZ =
        _aiyagari_foc_derivatives(r_ss, w_ss, K_ss, alpha_val, delta_val, Z_val)
    dY_dK = alpha_val * Y_ss / K_ss
    dY_dZ = Y_ss / Z_val

    # Express date-t prices/aggregates linearly in (d̃_t, dZ_t, m_t):
    #   dr_t = r_d' d̃_t + r_Z dZ_t + r_m' m_t,  etc.
    r_d = dr_dK .* K_loading
    r_Z = dr_dZ
    r_m = zeros(T, n_p)

    w_d = dw_dK .* K_loading
    w_Z = dw_dZ
    w_m = zeros(T, n_p)

    y_d = dY_dK .* K_loading
    y_Z = dY_dZ
    y_m = zeros(T, n_p)

    L_d = zeros(T, n_red)
    L_Z = zero(T)
    L_m = zeros(T, n_p)

    if hh_lin.has_labor
        dr_dL = (one(T) - alpha_val) * (r_ss + delta_val) / L_ss
        dw_dL = -alpha_val * w_ss / L_ss
        dY_dL = (one(T) - alpha_val) * Y_ss / L_ss

        l_D_red = Vector{T}(U_d' * hh_lin.l_D)
        l_c_red = Vector{T}(U_p' * hh_lin.l_c)
        l_w = hh_lin.l_w
        denom_w = one(T) - dw_dL * l_w  # > 1 since dw_dL < 0 and l_w > 0

        w_d = (dw_dK .* K_loading .+ dw_dL .* l_D_red) ./ denom_w
        w_Z = dw_dZ / denom_w
        w_m = (dw_dL .* l_c_red) ./ denom_w

        L_d = l_D_red .+ l_w .* w_d
        L_Z = l_w * w_Z
        L_m = l_c_red .+ l_w .* w_m

        r_d = dr_dK .* K_loading .+ dr_dL .* L_d
        r_Z = dr_dZ + dr_dL * L_Z
        r_m = dr_dL .* L_m

        y_d = dY_dK .* K_loading .+ dY_dL .* L_d
        y_Z = dY_dZ + dY_dL * L_Z
        y_m = dY_dL .* L_m
    end

    # Joint RE vector Y_t = [d̃_{t+1} (n_red); dZ_t (1); m_t (n_p)]
    # Predetermined state entering period t is x_t = Y_{t-1}[1:(n_red+1)] = [d̃_t; dZ_{t-1}].
    idx_d = 1:n_red
    idx_Z = n_red + 1
    idx_m = (n_red + 2):(n_red + 1 + n_p)
    n_qz = n_red + 1 + n_p

    f_0    = zeros(T, n_qz, n_qz)
    f_1    = zeros(T, n_qz, n_qz)
    f_lead = zeros(T, n_qz, n_qz)
    f_eps  = zeros(T, n_qz, 1)

    # (1) Distribution: d̃_{t+1} - (J_m + J_r r_m' + J_w w_m') m_t
    #                  - (J_r r_Z + J_w w_Z) dZ_t - (G1_dist + J_r r_d' + J_w w_d') d̃_t = 0
    @inbounds for i in 1:n_red
        f_0[i, i] = one(T)
    end
    f_0[idx_d, idx_Z] .= .-(J_r .* r_Z .+ J_w .* w_Z)
    f_0[idx_d, idx_m] .= .-(J_m .+ J_r * r_m' .+ J_w * w_m')
    f_1[idx_d, idx_d] .= .-(G1_dist .+ J_r * r_d' .+ J_w * w_d')

    # (2) TFP AR(1): dZ_t - ρ_z dZ_{t-1} - σ_z ε_t = 0
    f_0[idx_Z, idx_Z] = one(T)
    f_1[idx_Z, idx_Z] = -rho_z
    f_eps[idx_Z, 1]   = -sigma_z

    # (3) Forward Euler (ex-post r_{t+1}):
    #     m_t - P_lead E_t[m_{t+1}] - p_rbud dr_t - p_w dw_t - p_reul E_t[dr_{t+1}] = 0
    #     Using E_t[dZ_{t+1}] = ρ_z dZ_t identically eliminates the spurious infinite
    #     generalized eigenvalue on dZ while keeping exact rational expectations:
    #     E_t[dr_{t+1}] = r_d' d̃_{t+1} + (r_Z ρ_z) dZ_t + r_m' E_t[m_{t+1}].
    @inbounds for i in 1:n_p
        f_0[n_red + 1 + i, n_red + 1 + i] = one(T)
    end
    f_0[idx_m, idx_d]    .= .-(p_reul * r_d')
    f_0[idx_m, idx_Z]    .= .-(p_rbud .* r_Z .+ p_w .* w_Z .+ p_reul .* (r_Z * rho_z))
    f_0[idx_m, idx_m]    .-= (p_rbud * r_m' .+ p_w * w_m')
    f_1[idx_m, idx_d]    .= .-(p_rbud * r_d' .+ p_w * w_d')
    f_lead[idx_m, idx_m] .= .-(P_lead_red .+ p_reul * r_m')

    # Solve reduced linear rational-expectations system via real QZ
    qz = _solve_qz_quadratic(f_0, f_1, f_lead, f_eps; sparse=false)
    S_idx = 1:(n_red + 1)
    G1 = Matrix{T}(qz.G[S_idx, S_idx])
    impact_vec = Matrix{T}(qz.impact[S_idx, :])

    # Extract jump policy rules m_t = P_x x_t + P_e ε_t
    P_x = qz.G[idx_m, S_idx]
    P_e = qz.impact[idx_m, :]

    # Full aggregate observables: y_t = C_obs x_t + D_obs ε_t with x_t = [d̃_t; dZ_{t-1}]
    # Predetermined capital K_t = K_loading' d̃_t has EXACT zero impact jump (D_obs[1,1] == 0).
    obs_names = hh_lin.has_labor ? String["K", "r", "w", "Y", "C", "L"] :
                                   String["K", "r", "w", "Y", "C"]
    n_obs_agg = length(obs_names)
    C_obs = zeros(T, n_obs_agg, n_red + 1)
    D_obs = zeros(T, n_obs_agg, 1)

    # Row 1: K (predetermined — zero impact jump!)
    C_obs[1, 1:n_red] .= K_loading
    D_obs[1, 1]        = zero(T)

    # Row 2: r
    C_obs[2, 1:n_red] .= r_d
    C_obs[2, n_red + 1] = r_Z * rho_z
    C_obs[2, :] .+= vec(r_m' * P_x)
    D_obs[2, 1]  = r_Z * sigma_z + dot(r_m, vec(P_e))

    # Row 3: w
    C_obs[3, 1:n_red] .= w_d
    C_obs[3, n_red + 1] = w_Z * rho_z
    C_obs[3, :] .+= vec(w_m' * P_x)
    D_obs[3, 1]  = w_Z * sigma_z + dot(w_m, vec(P_e))

    # Row 4: Y
    C_obs[4, 1:n_red] .= y_d
    C_obs[4, n_red + 1] = y_Z * rho_z
    C_obs[4, :] .+= vec(y_m' * P_x)
    D_obs[4, 1]  = y_Z * sigma_z + dot(y_m, vec(P_e))

    # Row 5: C (includes GHH labor-disutility shift c_w_ghh * dw_t when GHH)
    C_obs[5, 1:n_red] .= c_D
    C_obs[5, :] .+= vec(c_m' * P_x) .+ hh_lin.c_w_ghh .* view(C_obs, 3, :)
    D_obs[5, 1]  = dot(c_m, vec(P_e)) + hh_lin.c_w_ghh * D_obs[3, 1]

    # Row 6 (endogenous labor only): L
    if hh_lin.has_labor
        C_obs[6, 1:n_red] .= L_d
        C_obs[6, n_red + 1] = L_Z * rho_z
        C_obs[6, :] .+= vec(L_m' * P_x)
        D_obs[6, 1]  = L_Z * sigma_z + dot(L_m, vec(P_e))
    end

    # Diagnose stability without ever rescaling G1 (#234)
    _reiter_warn_unstable(G1, "Aiyagari")

    return G1, impact_vec, n_red, explained, U_d, C_obs, D_obs, obs_names
end

# =============================================================================
# _reiter_linearize_two_asset — Two-asset Reiter with wage channel & full obs
# =============================================================================

"""
    _reiter_linearize_two_asset(...) → (G1, impact, n_red, explained, U_k, C_obs, D_obs, obs_names)

Reduced Reiter linearization on a joint `(b, a, e)` histogram with:
- zero-sum observability + controllability SVD basis `U_k`,
- converged upper-envelope-filtered policy derivatives w.r.t. `(r_a, r_b, w)`,
- full wage channel `(g_w, dw_dK, dw_dZ)` and liquid bond-market clearing,
- minimal non-collinear state `[d̃_t; Z_{t-1}]` (zero impact jump on predetermined `K`),
- full aggregate observables `["K", "B", "r_a", "r_b", "w", "Y", "C"]`.
"""
function _reiter_linearize_two_asset(ss::HASteadyState{T}, ip::IndividualProblem{T},
                                     grid::HAGrid{T}, income::IncomeProcess{T};
                                     n_reduced::Int=50, dx::Real=T(1e-6),
                                     n_sim::Int=200,
                                     het_params::Dict{Symbol,T}=Dict{Symbol,T}(),
                                     rng::Union{Nothing,AbstractRNG}=nothing,
                                     hh_solver::Symbol=:egm) where {T<:AbstractFloat}
    n_b = grid.n_points[1]
    n_a = grid.n_points[2]
    n_e = grid.n_income
    N = n_b * n_a * n_e
    b_grid = grid.grids[1]
    a_grid = grid.grids[2]

    c_pol = ss.policies[:consumption]
    b_pol = ss.policies[:liquid_savings]
    a_pol = ss.policies[:illiquid_savings]
    dist_ss = vec(copy(ss.distribution))
    sD = sum(dist_ss)
    sD > zero(T) && (dist_ss ./= sD)
    K_ss = ss.aggregates[:K]
    Lambda_ss = _build_transition_matrix(b_pol, a_pol, grid, income)
    d_base = Lambda_ss * dist_ss

    a_vec = Vector{T}(undef, N)
    b_vec = Vector{T}(undef, N)
    @inbounds for je in 1:n_e, ia in 1:n_a, ib in 1:n_b
        idx = _ha_state_index(ib, ia, je, n_b, n_a)
        b_vec[idx] = b_grid[ib]
        a_vec[idx] = a_grid[ia]
    end
    c_vec = vec(c_pol)
    b_sav_vec = vec(b_pol)

    # Converged upper-envelope-filtered policy perturbations for (:r_a, :r_b, :w)
    # Uses direct _young_push! instead of constructing intermediate SparseMatrixCSCs.
    Pi = income.transition
    d_tmp = Vector{T}(undef, N)
    function fd_pol(key::Symbol, step::T)
        p = copy(ss.prices)
        p[key] = ss.prices[key] + step
        if key === :r_b && haskey(p, :tau) && haskey(ss.aggregates, :B_supply)
            p[:tau] = p[:r_b] * ss.aggregates[:B_supply]
        end
        c_p, b_p, a_p, _, _ = _two_asset_hh_solve(ip, grid, income, p;
            hh_solver=hh_solver, max_iter=150, tol=T(1e-7), howard_steps=10,
            stable_iters=10, init_value=ss.value_fn)
        _young_push!(d_tmp, dist_ss, b_p, a_p, grid, Pi)
        g_full = (d_tmp .- d_base) ./ step
        B_sens = dot(vec(b_p) .- b_sav_vec, dist_ss) / step
        C_sens = dot(vec(c_p) .- c_vec, dist_ss) / step
        return g_full, B_sens, C_sens
    end

    step_r = T(1e-4)
    step_w = max(T(1e-4) * abs(get(ss.prices, :w, one(T))), T(1e-4))
    in_ra = haskey(ss.prices, :r_a) ? :r_a : :r
    g_ra_full, B_ra, C_ra = fd_pol(in_ra, step_r)
    has_rb = haskey(ss.prices, :r_b)
    g_rb_full, B_rb, C_rb = has_rb ? fd_pol(:r_b, step_r) : (zeros(T, N), zero(T), zero(T))
    has_w = haskey(ss.prices, :w)
    g_w_full, B_w, C_w = has_w ? fd_pol(:w, step_w) : (zeros(T, N), zero(T), zero(T))

    # Zero-sum observability + controllability SVD basis U_k
    obs_seeds = Vector{T}[a_vec, b_vec, c_vec]
    ctrl_seeds = Vector{T}[g_ra_full, g_rb_full, g_w_full]
    U_k = _reiter_distribution_basis(Lambda_ss, obs_seeds, ctrl_seeds, n_reduced)
    n_red = size(U_k, 2)
    G1_dist = Matrix{T}(U_k' * (Lambda_ss * U_k))
    K_loading = Vector{T}(U_k' * a_vec)
    B_loading = Vector{T}(U_k' * b_vec)
    b_sav_load = Vector{T}(U_k' * b_sav_vec)
    C_loading = Vector{T}(U_k' * c_vec)

    g_ra = Vector{T}(U_k' * g_ra_full)
    g_rb = Vector{T}(U_k' * g_rb_full)
    g_w  = Vector{T}(U_k' * g_w_full)

    alpha_val = T(get(het_params, :alpha, T(0.36)))
    delta_val = T(get(het_params, :delta, T(0.025)))
    Z_val     = T(get(het_params, :Z, one(T)))
    L_val     = T(get(ss.aggregates, :L, get(het_params, :L, one(T))))
    rho_z     = T(get(het_params, :rho_z, T(0.95)))
    sigma_z   = T(get(het_params, :sigma_z, one(T)))
    r_ss      = ss.prices[in_ra]
    w_ss      = get(ss.prices, :w, (one(T) - alpha_val) * Z_val * (K_ss / L_val)^alpha_val)
    Y_ss      = T(get(ss.aggregates, :Y, Z_val * K_ss^alpha_val * L_val^(one(T) - alpha_val)))

    dr_dK, dw_dK, dr_dZ, dw_dZ =
        _aiyagari_foc_derivatives(r_ss, w_ss, max(K_ss, T(1e-8)), alpha_val, delta_val, Z_val)
    dY_dK = alpha_val * Y_ss / max(K_ss, T(1e-8))
    dY_dZ = Y_ss / Z_val

    # Liquid bond-market clearing pins dr_b(d̃_t, dZ_t):
    #   b_sav_load' d̃_t + B_ra dr_a + B_w dw + B_rb dr_b = 0
    rb_d = zeros(T, n_red)
    rb_Z = zero(T)
    if has_rb && abs(B_rb) > T(1e-10)
        inv_Brb = inv(B_rb)
        rb_d .= .-(b_sav_load .+ (B_ra * dr_dK + B_w * dw_dK) .* K_loading) .* inv_Brb
        rb_Z  = -(B_ra * dr_dZ + B_w * dw_dZ) * inv_Brb
    end

    # Full distribution dynamics including BOTH r_a, w, AND r_b channels (#1070)
    T_dd = G1_dist .+ (g_ra .* dr_dK .+ g_w .* dw_dK) * K_loading' .+ g_rb * rb_d'
    T_dZ = g_ra .* dr_dZ .+ g_w .* dw_dZ .+ g_rb .* rb_Z

    # Minimal non-collinear state x_t = [d̃_t; Z_{t-1}] (size n_red + 1)
    n_total = n_red + 1
    G1 = zeros(T, n_total, n_total)
    G1[1:n_red, 1:n_red] .= T_dd
    G1[1:n_red, n_red + 1] .= T_dZ .* rho_z
    G1[n_red + 1, n_red + 1] = rho_z

    impact_vec = zeros(T, n_total, 1)
    impact_vec[1:n_red, 1] .= T_dZ .* sigma_z
    impact_vec[n_red + 1, 1] = sigma_z

    rng_actual = isnothing(rng) ? Random.Xoshiro(1234) : rng
    explained = _reiter_explained_variance(Lambda_ss, U_k, G1_dist, a_vec,
                                           K_loading, T(dx), n_sim, rng_actual)

    # Full aggregate observables: ["K", "B", "r_a", "r_b", "w", "Y", "C"]
    # Predetermined K has exact zero impact jump (D_obs[1, 1] == 0).
    obs_names = String["K", "B", "r_a", "r_b", "w", "Y", "C"]
    C_obs = zeros(T, 7, n_total)
    D_obs = zeros(T, 7, 1)

    # 1: K (predetermined)
    C_obs[1, 1:n_red] .= K_loading
    D_obs[1, 1] = zero(T)

    # 2: B (predetermined liquid holdings)
    C_obs[2, 1:n_red] .= B_loading
    D_obs[2, 1] = zero(T)

    # 3: r_a
    C_obs[3, 1:n_red] .= dr_dK .* K_loading
    C_obs[3, n_red + 1] = dr_dZ * rho_z
    D_obs[3, 1] = dr_dZ * sigma_z

    # 4: r_b
    C_obs[4, 1:n_red] .= rb_d
    C_obs[4, n_red + 1] = rb_Z * rho_z
    D_obs[4, 1] = rb_Z * sigma_z

    # 5: w
    C_obs[5, 1:n_red] .= dw_dK .* K_loading
    C_obs[5, n_red + 1] = dw_dZ * rho_z
    D_obs[5, 1] = dw_dZ * sigma_z

    # 6: Y
    C_obs[6, 1:n_red] .= dY_dK .* K_loading
    C_obs[6, n_red + 1] = dY_dZ * rho_z
    D_obs[6, 1] = dY_dZ * sigma_z

    # 7: C
    C_obs[7, 1:n_red] .= C_loading .+ C_ra .* view(C_obs, 3, 1:n_red) .+
                         C_rb .* view(C_obs, 4, 1:n_red) .+ C_w .* view(C_obs, 5, 1:n_red)
    C_obs[7, n_red + 1] = (C_ra * dr_dZ + C_rb * rb_Z + C_w * dw_dZ) * rho_z
    D_obs[7, 1] = (C_ra * dr_dZ + C_rb * rb_Z + C_w * dw_dZ) * sigma_z

    _reiter_warn_unstable(G1, "two-asset")
    return G1, impact_vec, n_red, explained, U_k, C_obs, D_obs, obs_names
end
