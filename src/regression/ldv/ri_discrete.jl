# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Pillar 6 discrete-choice Rational Inattention (RI) solver, consideration-set
# KKT certificate, IIA breakdown diagnostic, and econometric RI logit estimator.

# =============================================================================
# Types
# =============================================================================

"""
    RIDiscreteChoiceSolution{T<:AbstractFloat}

Solution to the Matějka–McKay (2015) / Caplin–Dean–Leahy (2019) discrete-choice
Rational Inattention problem for a ``J \\times S`` payoff matrix `U` and prior
``\\mu \\in \\Delta^{S-1}``.

# Fields
- `payoffs::Matrix{T}`: ``J \\times S`` state-contingent payoff matrix.
- `prior::Vector{T}`: length-``S`` prior state probability vector.
- `cond_probs::Matrix{T}`: ``J \\times S`` optimal state-conditional choice probabilities ``P(a = j \\mid s)``.
- `uncond_probs::Vector{T}`: length-``J`` unconditional choice probabilities ``P(a = j)``.
- `consideration_set::Vector{Int}`: indices of actively chosen alternatives (positive unconditional probability).
- `kkt_multipliers::Vector{T}`: length-``J`` KKT optimality multipliers.
- `omega::T`: marginal attention shadow cost (in nats).
- `mutual_info_bits::T`: mutual information ``I(A; S)`` in bits.
- `mutual_info_nats::T`: mutual information ``I(A; S)`` in nats.
- `expected_utility::T`: gross expected payoff under the optimal choice rule.
- `net_welfare::T`: net expected welfare ``\\mathbb{E}[u] - \\omega I(A; S)``.
- `converged::Bool`: Blahut–Arimoto convergence flag.
- `iterations::Int`: number of solver iterations completed.
"""
struct RIDiscreteChoiceSolution{T<:AbstractFloat}
    payoffs::Matrix{T}
    prior::Vector{T}
    cond_probs::Matrix{T}
    uncond_probs::Vector{T}
    consideration_set::Vector{Int}
    kkt_multipliers::Vector{T}
    omega::T
    mutual_info_bits::T
    mutual_info_nats::T
    expected_utility::T
    net_welfare::T
    converged::Bool
    iterations::Int
end

"""
    RIIIADiagnostic{T<:AbstractFloat}

Diagnostic comparing base-menu and expanded-menu RI discrete-choice solutions
to quantify violations of Independence of Irrelevant Alternatives (IIA).

# Fields
- `base_solution::RIDiscreteChoiceSolution{T}`: optimal RI solution on the base ``J``-alternative menu.
- `expanded_solution::RIDiscreteChoiceSolution{T}`: optimal RI solution after adding the new alternative.
- `uncond_odds_ratio_shift::Matrix{T}`: ``J \\times J`` matrix of unconditional odds-ratio changes among base alternatives.
- `cond_odds_ratio_max_diff::T`: maximum absolute shift in state-conditional odds ratios across states and pairs.
- `max_iia_violation::T`: overall maximum IIA violation magnitude.
"""
struct RIIIADiagnostic{T<:AbstractFloat}
    base_solution::RIDiscreteChoiceSolution{T}
    expanded_solution::RIDiscreteChoiceSolution{T}
    uncond_odds_ratio_shift::Matrix{T}
    cond_odds_ratio_max_diff::T
    max_iia_violation::T
end

"""
    RILogitModel{T<:AbstractFloat} <: StatsAPI.RegressionModel

Econometric Rational Inattention discrete-choice model estimated by maximum
likelihood across `M` choice environments.

# Fields
- `choices::Vector{Int}`: observed alternative indices in `1:J`.
- `menu_attributes::Array{T,4}`: ``J \\times S \\times K \\times M`` array of state-contingent alternative attributes.
- `base_payoff::Union{Nothing,Array{T,3}}`: optional known ``J \\times S \\times M`` base payoff tensor.
- `normalize::Symbol`: scale normalization (`:none`, `:omega_one`, or `:first_coef`).
- `env_id::Vector{Int}`: environment index in `1:M` for each observation.
- `state_id::Union{Nothing,Vector{Int}}`: optional observed state index in `1:S` per observation.
- `priors::Matrix{T}`: ``S \\times M`` matrix of environment state priors.
- `beta::Vector{T}`: estimated preference parameter vector of length `K`.
- `omega::T`: estimated attention shadow cost (in nats).
- `vcov_mat::Matrix{T}`: asymptotic covariance matrix of free parameters.
- `solutions::Vector{RIDiscreteChoiceSolution{T}}`: environment-level RI choice solutions at the MLE.
- `loglik::T`: maximized RI logit log-likelihood.
- `loglik_mnl::T`: nested standard multinomial logit log-likelihood benchmark.
- `lr_vs_mnl::T`: likelihood-ratio statistic comparing RI logit against MNL.
- `lr_pval::T`: p-value of `lr_vs_mnl`.
- `aic::T`: Akaike Information Criterion.
- `bic::T`: Bayesian Information Criterion.
- `pseudo_r2::T`: McFadden pseudo-``R^2``.
- `cov_type::Symbol`: covariance estimator (`:hessian`, `:sandwich`, or `:robust`).
- `varnames::Vector{String}`: attribute names.
- `converged::Bool`: optimizer convergence flag.
- `iterations::Int`: optimizer iterations completed.
- `n_obs::Int`: total number of choice observations.
- `manifest::Union{ReproManifest,Nothing}`: reproducibility provenance manifest.
"""
struct RILogitModel{T<:AbstractFloat} <: StatsAPI.RegressionModel
    choices::Vector{Int}
    menu_attributes::Array{T,4}
    base_payoff::Union{Nothing,Array{T,3}}
    normalize::Symbol
    env_id::Vector{Int}
    state_id::Union{Nothing,Vector{Int}}
    priors::Matrix{T}
    beta::Vector{T}
    omega::T
    vcov_mat::Matrix{T}
    solutions::Vector{RIDiscreteChoiceSolution{T}}
    loglik::T
    loglik_mnl::T
    lr_vs_mnl::T
    lr_pval::T
    aic::T
    bic::T
    pseudo_r2::T
    cov_type::Symbol
    varnames::Vector{String}
    converged::Bool
    iterations::Int
    n_obs::Int
    manifest::Union{ReproManifest,Nothing}
end

RILogitModel{T}(choices, menu_attributes, base_payoff, normalize, env_id, state_id,
                priors, beta, omega, vcov_mat, solutions, loglik, loglik_mnl,
                lr_vs_mnl, lr_pval, aic, bic, pseudo_r2, cov_type, varnames,
                converged, iterations, n_obs) where {T<:AbstractFloat} =
    RILogitModel{T}(choices, menu_attributes, base_payoff, normalize, env_id, state_id,
                    priors, beta, omega, vcov_mat, solutions, loglik, loglik_mnl,
                    lr_vs_mnl, lr_pval, aic, bic, pseudo_r2, cov_type, varnames,
                    converged, iterations, n_obs, nothing)

# =============================================================================
# Internal Solver Helpers (Discrete Choice RI)
# =============================================================================

"""Euclidean projection onto the probability simplex Δ^{n-1} (permutation-equivariant)."""
function _ri_project_simplex(v::AbstractVector{T}) where {T<:AbstractFloat}
    n = length(v)
    u = sort(v; rev=true)
    cssv = zero(T)
    theta = zero(T)
    @inbounds for j in 1:n
        cssv += u[j]
        t = (cssv - one(T)) / T(j)
        if u[j] - t > zero(T)
            theta = t
        end
    end
    out = Vector{T}(undef, n)
    @inbounds for j in 1:n
        out[j] = max(v[j] - theta, zero(T))
    end
    s = sum(out)
    if s > zero(T)
        out ./= s
    else
        fill!(out, one(T) / T(n))
    end
    out
end

"""Evaluate convex potential Φ(P) only, with log-sum-exp fallback when D_s == 0."""
function _ri_eval_phi(P::AbstractVector{T}, W::Matrix{T}, logW::Matrix{T},
                      mu_norm::Vector{T}) where {T<:AbstractFloat}
    J, S = size(W)
    phi = zero(T)
    @inbounds for s in 1:S
        mu_s = mu_norm[s]
        mu_s > zero(T) || continue
        d_s = zero(T)
        for j in 1:J
            d_s += P[j] * W[j, s]
        end
        if d_s > zero(T)
            phi -= mu_s * log(d_s)
        else
            lmax = T(-Inf)
            for j in 1:J
                P[j] > zero(T) && (lmax = max(lmax, log(P[j]) + logW[j, s]))
            end
            isfinite(lmax) || return T(Inf)
            sumexp = zero(T)
            for j in 1:J
                P[j] > zero(T) && (sumexp += exp(log(P[j]) + logW[j, s] - lmax))
            end
            phi -= mu_s * (lmax + log(sumexp))
        end
    end
    phi
end

"""Evaluate Φ(P), denominator vector D, and KKT multipliers ζ(P)."""
function _ri_eval_phi_zeta!(zeta::Vector{T}, D::Vector{T}, P::AbstractVector{T},
                            W::Matrix{T}, logW::Matrix{T},
                            mu_norm::Vector{T}) where {T<:AbstractFloat}
    J, S = size(W)
    fill!(zeta, zero(T))
    phi = zero(T)
    @inbounds for s in 1:S
        mu_s = mu_norm[s]
        if mu_s == zero(T)
            D[s] = zero(T)
            continue
        end
        d_s = zero(T)
        for j in 1:J
            d_s += P[j] * W[j, s]
        end
        if d_s > zero(T)
            D[s] = d_s
            phi -= mu_s * log(d_s)
            w_s = mu_s / d_s
            for j in 1:J
                zeta[j] += w_s * W[j, s]
            end
        else
            lmax = T(-Inf)
            for j in 1:J
                P[j] > zero(T) && (lmax = max(lmax, log(P[j]) + logW[j, s]))
            end
            if !isfinite(lmax)
                D[s] = zero(T)
                return T(Inf)
            end
            sumexp = zero(T)
            for j in 1:J
                P[j] > zero(T) && (sumexp += exp(log(P[j]) + logW[j, s] - lmax))
            end
            logD_s = lmax + log(sumexp)
            D[s] = zero(T)
            phi -= mu_s * logD_s
            for j in 1:J
                zeta[j] += mu_s * exp(min(logW[j, s] - logD_s, T(700)))
            end
        end
    end
    phi
end

"""Boundary solver: zero attention (ω = Inf or κ = 0)."""
function _solve_ri_dc_zero_info(U_mat::Matrix{T}, mu_norm::Vector{T},
                                ω_out::T, tol::T) where {T<:AbstractFloat}
    J, S = size(U_mat)
    eu_j = U_mat * mu_norm
    max_eu = maximum(eu_j)
    tie_tol = max(tol, T(64) * eps(T)) * max(abs(max_eu), one(T))
    winners = findall(j -> eu_j[j] >= max_eu - tie_tol, 1:J)
    uncond = zeros(T, J)
    w = one(T) / T(length(winners))
    for j in winners
        uncond[j] = w
    end
    cond = repeat(uncond, 1, S)
    zeta = [j in winners ? one(T) : zero(T) for j in 1:J]
    return RIDiscreteChoiceSolution{T}(
        copy(U_mat), copy(mu_norm), cond, uncond,
        winners, zeta, ω_out, zero(T), zero(T), max_eu, max_eu, true, 0,
    )
end

"""Boundary solver: full information (ω = 0 or κ = Inf)."""
function _solve_ri_dc_full_info(U_mat::Matrix{T}, mu_norm::Vector{T},
                                tol::T) where {T<:AbstractFloat}
    J, S = size(U_mat)
    cond = zeros(T, J, S)
    @inbounds for s in 1:S
        ms = maximum(@view U_mat[:, s])
        tie_tol = max(tol, T(64) * eps(T)) * max(abs(ms), one(T))
        wins = findall(j -> U_mat[j, s] >= ms - tie_tol, 1:J)
        ws = one(T) / T(length(wins))
        for j in wins
            cond[j, s] = ws
        end
    end
    uncond = cond * mu_norm
    u_sum = sum(uncond)
    u_sum > zero(T) && (uncond ./= u_sum)
    cset = findall(>(tol), uncond)
    zeta = [j in cset ? one(T) : zero(T) for j in 1:J]

    eu = zero(T)
    mi_nats = zero(T)
    @inbounds for s in 1:S
        mu_s = mu_norm[s]
        mu_s > zero(T) || continue
        for j in 1:J
            p_js = cond[j, s]
            p_js > zero(T) || continue
            eu += mu_s * p_js * U_mat[j, s]
            p_j = uncond[j]
            if p_j > zero(T)
                mi_nats += mu_s * p_js * (log(p_js) - log(p_j))
            end
        end
    end
    mi_nats = max(mi_nats, zero(T))
    mi_bits = mi_nats / log(T(2))
    return RIDiscreteChoiceSolution{T}(
        copy(U_mat), copy(mu_norm), cond, uncond,
        cset, zeta, zero(T), mi_bits, mi_nats, eu, eu, true, 0,
    )
end

"""
    _solve_ri_discrete_kernel(U_mat, mu_norm, ω_nat; tol=1e-12, max_iter=5000) -> NamedTuple

Internal allocation-light Matějka–McKay / Caplin–Dean–Leahy kernel exposed for
downstream discrete-continuous structural solvers (`DCEGM-RI`).
Returns `(cond_probs, uncond_probs, consideration_set, kkt_multipliers,
expected_utility, mutual_info_nats, net_welfare, converged, iterations)`.
"""
function _solve_ri_discrete_kernel(
    U_mat::Matrix{T},
    mu_norm::Vector{T},
    ω_nat::T;
    tol::T=T(1e-12),
    max_iter::Int=5000,
) where {T<:AbstractFloat}
    sol = _solve_ri_omega(U_mat, mu_norm, ω_nat, tol, max_iter)
    return (
        cond_probs = sol.cond_probs,
        uncond_probs = sol.uncond_probs,
        consideration_set = sol.consideration_set,
        kkt_multipliers = sol.kkt_multipliers,
        expected_utility = sol.expected_utility,
        mutual_info_nats = sol.mutual_info_nats,
        net_welfare = sol.net_welfare,
        converged = sol.converged,
        iterations = sol.iterations,
    )
end

"""Solve the discrete-choice RI problem for a fixed marginal cost ω > 0 (per nat),
collapsing exact duplicate payoff rows so symmetry is preserved bit-for-bit."""
function _solve_ri_omega(U_mat::Matrix{T}, mu_norm::Vector{T}, ω::T,
                         tol::T, max_iter::Int) where {T<:AbstractFloat}
    J, S = size(U_mat)

    if ω == zero(T)
        return _solve_ri_dc_full_info(U_mat, mu_norm, tol)
    elseif isinf(ω)
        return _solve_ri_dc_zero_info(U_mat, mu_norm, T(Inf), tol)
    end

    if J == 1
        cond_probs = ones(T, 1, S)
        uncond_probs = T[one(T)]
        eu = dot(@view(U_mat[1, :]), mu_norm)
        return RIDiscreteChoiceSolution{T}(
            copy(U_mat), copy(mu_norm), cond_probs, uncond_probs,
            Int[1], T[one(T)], ω, zero(T), zero(T), eu, eu, true, 0
        )
    end

    group_id = zeros(Int, J)
    groups = Vector{Vector{Int}}()
    rep_rows = Int[]
    @inbounds for j in 1:J
        found = 0
        row_j = @view U_mat[j, :]
        for g in 1:length(rep_rows)
            if row_j == @view(U_mat[rep_rows[g], :])
                found = g
                break
            end
        end
        if found == 0
            push!(rep_rows, j)
            push!(groups, Int[j])
            group_id[j] = length(rep_rows)
        else
            push!(groups[found], j)
            group_id[j] = found
        end
    end

    G = length(rep_rows)
    if G < J
        U_uniq = U_mat[rep_rows, :]
        sol_u = _solve_ri_omega_unique(U_uniq, mu_norm, ω, tol, max_iter)
        cond_probs = Matrix{T}(undef, J, S)
        uncond_probs = Vector{T}(undef, J)
        kkt_multipliers = Vector{T}(undef, J)
        @inbounds for g in 1:G
            grp = groups[g]
            mg = T(length(grp))
            p_g = sol_u.uncond_probs[g] / mg
            z_g = sol_u.kkt_multipliers[g]
            for j in grp
                uncond_probs[j] = p_g
                kkt_multipliers[j] = z_g
                for s in 1:S
                    cond_probs[j, s] = sol_u.cond_probs[g, s] / mg
                end
            end
        end
        consideration_set = findall(>(tol), uncond_probs)
        return RIDiscreteChoiceSolution{T}(
            copy(U_mat), copy(mu_norm), cond_probs, uncond_probs,
            consideration_set, kkt_multipliers, ω,
            sol_u.mutual_info_bits, sol_u.mutual_info_nats,
            sol_u.expected_utility, sol_u.net_welfare,
            sol_u.converged, sol_u.iterations
        )
    end

    _solve_ri_omega_unique(U_mat, mu_norm, ω, tol, max_iter)
end

function _solve_ri_omega_unique(U_mat::Matrix{T}, mu_norm::Vector{T}, ω::T,
                                tol::T, max_iter::Int) where {T<:AbstractFloat}
    J, S = size(U_mat)

    if J == 1
        cond_probs = ones(T, 1, S)
        uncond_probs = T[one(T)]
        eu = dot(@view(U_mat[1, :]), mu_norm)
        return RIDiscreteChoiceSolution{T}(
            copy(U_mat), copy(mu_norm), cond_probs, uncond_probs,
            Int[1], T[one(T)], ω, zero(T), zero(T), eu, eu, true, 0
        )
    end

    logW = Matrix{T}(undef, J, S)
    W = Matrix{T}(undef, J, S)
    @inbounds for s in 1:S
        m_s = maximum(@view U_mat[:, s])
        for j in 1:J
            lw = (U_mat[j, s] - m_s) / ω
            logW[j, s] = lw
            W[j, s] = exp(lw)
        end
    end

    tol_eff = max(tol, T(64) * eps(T))
    kkt_tol = min(tol_eff, max(T(1e-12), T(64) * eps(T)))
    kkt_gate = max(tol_eff, T(1e-11))
    prune_thresh = max(T(1e-10), T(100) * eps(T))

    P = fill(one(T) / T(J), J)
    zeta0 = Vector{T}(undef, J)
    zeta1 = Vector{T}(undef, J)
    zeta_try = Vector{T}(undef, J)
    D = Vector{T}(undef, S)
    P1 = Vector{T}(undef, J)
    P2 = Vector{T}(undef, J)
    P_cand = Vector{T}(undef, J)
    P_next = Vector{T}(undef, J)
    r_vec = Vector{T}(undef, J)
    v_vec = Vector{T}(undef, J)

    total_iters = 0

    # ---- Phase 1: Safeguarded SQUAREM Blahut–Arimoto ----
    ba_max = min(max_iter, 400)
    prev_support = fill(true, J)
    stable_count = 0

    for it in 1:ba_max
        total_iters += 1
        _ri_eval_phi_zeta!(zeta0, D, P, W, logW, mu_norm)
        @inbounds for j in 1:J
            P1[j] = P[j] * zeta0[j]
        end
        s1 = sum(P1)
        s1 > zero(T) && (P1 ./= s1)

        _ri_eval_phi_zeta!(zeta1, D, P1, W, logW, mu_norm)
        @inbounds for j in 1:J
            P2[j] = P1[j] * zeta1[j]
        end
        s2 = sum(P2)
        s2 > zero(T) && (P2 ./= s2)

        ba_res = zero(T)
        @inbounds for j in 1:J
            ba_res = max(ba_res, abs(P2[j] - P1[j]))
        end

        cur_support = Bool[P2[j] > prune_thresh for j in 1:J]
        if cur_support == prev_support
            stable_count += 1
        else
            stable_count = 0
            prev_support = cur_support
        end

        if ba_res < T(1e-8) || (it >= 20 && stable_count >= 15 && ba_res < T(1e-3))
            P .= P2
            break
        end

        @inbounds for j in 1:J
            r_vec[j] = P1[j] - P[j]
            v_vec[j] = (P2[j] - P1[j]) - r_vec[j]
        end
        r2 = dot(r_vec, r_vec)
        v2 = dot(v_vec, v_vec)

        if v2 > T(1e-30) && r2 > T(1e-30)
            alpha = -max(one(T), min(sqrt(r2 / v2), T(64)))
            phi2 = _ri_eval_phi(P2, W, logW, mu_norm)
            accepted = false
            for _ in 1:6
                @inbounds for j in 1:J
                    P_cand[j] = P[j] - (T(2) * alpha) * r_vec[j] + (alpha * alpha) * v_vec[j]
                end
                P_proj = _ri_project_simplex(P_cand)
                phi_cand = _ri_eval_phi(P_proj, W, logW, mu_norm)
                if isfinite(phi_cand) && phi_cand <= phi2
                    _ri_eval_phi_zeta!(zeta_try, D, P_proj, W, logW, mu_norm)
                    @inbounds for j in 1:J
                        P_next[j] = P_proj[j] * zeta_try[j]
                    end
                    sn = sum(P_next)
                    if sn > zero(T)
                        P_next ./= sn
                        P .= P_next
                        accepted = true
                        break
                    end
                end
                alpha = (alpha - one(T)) / T(2)
            end
            accepted || (P .= P2)
        else
            P .= P2
        end
    end

    # ---- Phase 2: Active-Set Symmetric Simplex Newton + KKT Revival ----
    converged = false
    P_try = similar(P)
    P_rev = similar(P)

    for _ in 1:30
        C = findall(>(prune_thresh), P)
        isempty(C) && (C = Int[argmax(P)])
        @inbounds for j in 1:J
            (j in C) || (P[j] = zero(T))
        end
        sC = sum(@view P[C])
        if sC > zero(T)
            P[C] ./= sC
        else
            P[C] .= one(T) / T(length(C))
        end

        for _ in 1:30
            length(C) <= 1 && break
            total_iters >= max_iter && break
            total_iters += 1

            phi_cur = _ri_eval_phi_zeta!(zeta0, D, P, W, logW, mu_norm)
            m = length(C)
            kkt_act = maximum(i -> abs(zeta0[C[i]] - one(T)), 1:m)
            kkt_act < kkt_tol && break

            has_zero_D = any(s -> mu_norm[s] > zero(T) && D[s] <= zero(T), 1:S)
            if has_zero_D
                P[C] .*= @view zeta0[C]
                P[C] ./= sum(@view P[C])
                continue
            end

            W_C = @view W[C, :]
            weights_s = Vector{T}(undef, S)
            @inbounds for s in 1:S
                weights_s[s] = mu_norm[s] > zero(T) ? mu_norm[s] / (D[s] * D[s]) : zero(T)
            end
            H_C = W_C * Diagonal(weights_s) * W_C'
            ridge = max(T(1e-11), T(100) * eps(T)) * max(one(T), tr(H_C) / T(m))
            H_reg = Symmetric(H_C + ridge * I)
            L_chol = safe_cholesky(H_reg; silent=true)
            F_chol = Cholesky(L_chol, 'L', 0)

            zeta_C = zeta0[C]
            u_vec = F_chol \ zeta_C
            ones_m = ones(T, m)
            v_one = F_chol \ ones_m
            denom_v = sum(v_one)
            if !isfinite(denom_v) || abs(denom_v) <= T(1e-30)
                P[C] .*= zeta_C
                P[C] ./= sum(@view P[C])
                continue
            end
            nu = sum(u_vec) / denom_v
            d = u_vec .- nu .* v_one
            d .-= mean(d)

            if maximum(abs, d) < max(T(1e-14), T(10) * eps(T))
                break
            end

            dir_deriv = -dot(zeta_C, d)
            if dir_deriv >= zero(T)
                P[C] .*= zeta_C
                P[C] ./= sum(@view P[C])
                continue
            end

            alpha_max = one(T)
            @inbounds for i in 1:m
                if d[i] < zero(T)
                    alpha_max = min(alpha_max, -P[C[i]] / d[i])
                end
            end

            alpha = alpha_max
            step_accepted = false
            for _ in 1:35
                fill!(P_try, zero(T))
                @inbounds for i in 1:m
                    P_try[C[i]] = max(P[C[i]] + alpha * d[i], zero(T))
                end
                s_try = sum(@view P_try[C])
                if s_try > zero(T)
                    P_try[C] ./= s_try
                    phi_try = _ri_eval_phi(P_try, W, logW, mu_norm)
                    if isfinite(phi_try) && phi_try <= phi_cur + T(1e-4) * alpha * dir_deriv
                        P .= P_try
                        step_accepted = true
                        break
                    end
                end
                alpha *= T(0.5)
            end

            if !step_accepted
                P[C] .*= zeta_C
                P[C] ./= sum(@view P[C])
            else
                _ri_eval_phi_zeta!(zeta1, D, P, W, logW, mu_norm)
                drop_thresh = max(T(1e-12), T(100) * eps(T))
                keep = Int[C[i] for i in 1:m if !(P[C[i]] <= drop_thresh && zeta1[C[i]] < one(T) - T(1e-8))]
                if length(keep) < m && !isempty(keep)
                    for j in C
                        (j in keep) || (P[j] = zero(T))
                    end
                    C = keep
                    P[C] ./= sum(@view P[C])
                end
            end
        end

        for _ in 1:20
            _ri_eval_phi_zeta!(zeta0, D, P, W, logW, mu_norm)
            max_act_err = maximum(j -> abs(zeta0[j] - one(T)), C)
            max_act_err < kkt_tol && break
            total_iters >= max_iter && break
            total_iters += 1
            P[C] .*= @view zeta0[C]
            sC2 = sum(@view P[C])
            sC2 > zero(T) && (P[C] ./= sC2)
        end

        _ri_eval_phi_zeta!(zeta0, D, P, W, logW, mu_norm)
        drop_thresh = max(T(1e-12), T(100) * eps(T))
        C_pruned = Int[j for j in C if !(P[j] <= drop_thresh && zeta0[j] < one(T) - T(1e-8))]
        if length(C_pruned) < length(C) && !isempty(C_pruned)
            for j in C
                (j in C_pruned) || (P[j] = zero(T))
            end
            C = C_pruned
            P[C] ./= sum(@view P[C])
            _ri_eval_phi_zeta!(zeta0, D, P, W, logW, mu_norm)
        end

        max_act_err = maximum(j -> abs(zeta0[j] - one(T)), C)
        inactive = Int[j for j in 1:J if !(j in C)]
        if isempty(inactive)
            if max_act_err <= kkt_gate
                converged = true
                break
            end
        else
            z_inact_max = maximum(j -> zeta0[j], inactive)
            if z_inact_max <= one(T) + kkt_gate && max_act_err <= kkt_gate
                converged = true
                break
            end
            if z_inact_max > one(T) + kkt_gate
                revive = Int[j for j in inactive if zeta0[j] >= z_inact_max - T(1e-13)]
                phi_before = _ri_eval_phi(P, W, logW, mu_norm)
                delta = T(1e-4)
                for _ in 1:25
                    P_rev .= (one(T) - delta) .* P
                    w_rev = delta / T(length(revive))
                    for j in revive
                        P_rev[j] = w_rev
                    end
                    phi_rev = _ri_eval_phi(P_rev, W, logW, mu_norm)
                    if isfinite(phi_rev) && phi_rev < phi_before
                        break
                    end
                    delta *= T(0.5)
                end
                P .= P_rev
            end
        end
        total_iters >= max_iter && break
    end

    cond_probs = zeros(T, J, S)
    @inbounds for s in 1:S
        d_s = zero(T)
        for j in 1:J
            P[j] > zero(T) && (d_s += P[j] * W[j, s])
        end
        if d_s > zero(T)
            for j in 1:J
                P[j] > zero(T) && (cond_probs[j, s] = P[j] * W[j, s] / d_s)
            end
        else
            lmax = T(-Inf)
            for j in 1:J
                P[j] > zero(T) && (lmax = max(lmax, log(P[j]) + logW[j, s]))
            end
            sumexp = zero(T)
            for j in 1:J
                P[j] > zero(T) && (sumexp += exp(log(P[j]) + logW[j, s] - lmax))
            end
            logD_s = lmax + log(sumexp)
            for j in 1:J
                P[j] > zero(T) && (cond_probs[j, s] = exp(log(P[j]) + logW[j, s] - logD_s))
            end
        end
        col_sum = sum(@view cond_probs[:, s])
        col_sum > zero(T) && (cond_probs[:, s] ./= col_sum)
    end

    uncond_probs = cond_probs * mu_norm
    @inbounds for j in 1:J
        P[j] == zero(T) && (uncond_probs[j] = zero(T))
    end
    u_sum = sum(uncond_probs)
    u_sum > zero(T) && (uncond_probs ./= u_sum)

    consideration_set = findall(>(tol), uncond_probs)
    _ri_eval_phi_zeta!(zeta0, D, uncond_probs, W, logW, mu_norm)

    if !converged
        act = isempty(consideration_set) ? findall(>(zero(T)), uncond_probs) : consideration_set
        max_act = isempty(act) ? zero(T) : maximum(j -> abs(zeta0[j] - one(T)), act)
        max_all = maximum(zeta0)
        converged = (max_act <= kkt_gate) && (max_all <= one(T) + kkt_gate)
    end

    eu = zero(T)
    mi_nats = zero(T)
    @inbounds for s in 1:S
        mu_s = mu_norm[s]
        mu_s > zero(T) || continue
        for j in 1:J
            p_js = cond_probs[j, s]
            p_js > zero(T) || continue
            eu += mu_s * p_js * U_mat[j, s]
            p_j = uncond_probs[j]
            if p_j > zero(T)
                mi_nats += mu_s * p_js * (log(p_js) - log(p_j))
            end
        end
    end
    mi_nats = max(mi_nats, zero(T))
    mi_bits = mi_nats / log(T(2))
    net_welfare = eu - ω * mi_nats

    RIDiscreteChoiceSolution{T}(
        copy(U_mat), copy(mu_norm), cond_probs, uncond_probs,
        consideration_set, copy(zeta0), ω, mi_bits, mi_nats,
        eu, net_welfare, converged, total_iters
    )
end

function _cast_dc_solution(::Type{T}, sol::RIDiscreteChoiceSolution{TW}) where {T<:AbstractFloat, TW<:AbstractFloat}
    T === TW && return sol
    return RIDiscreteChoiceSolution{T}(
        Matrix{T}(sol.payoffs),
        Vector{T}(sol.prior),
        Matrix{T}(sol.cond_probs),
        Vector{T}(sol.uncond_probs),
        copy(sol.consideration_set),
        Vector{T}(sol.kkt_multipliers),
        T(sol.omega),
        T(sol.mutual_info_bits),
        T(sol.mutual_info_nats),
        T(sol.expected_utility),
        T(sol.net_welfare),
        sol.converged,
        sol.iterations,
    )
end

"""
    solve_ri_discrete(U::AbstractMatrix, mu::AbstractVector;
                      channel=nothing, omega=nothing, capacity=nothing,
                      units=nothing, tol::Real=1e-12, max_iter::Int=5000) -> RIDiscreteChoiceSolution{T}
    solve_ri_discrete(U::AbstractMatrix, mu::AbstractVector, ch::Shannon;
                      tol::Real=1e-12, max_iter::Int=5000) -> RIDiscreteChoiceSolution{T}

Solve the discrete-choice Rational Inattention problem (Matějka & McKay 2015;
Caplin, Dean & Leahy 2019) given `J × S` payoff matrix `U` and prior `mu`.

Accepts a [`Shannon`](@ref) channel directly or mutually exclusive `omega` / `capacity`
keywords (including boundary values `0.0` and `Inf`), with consistent `:bits`/`:nats`
unit conversion on both capacity and cost (``\\omega_{\\text{bit}} = \\omega_{\\text{nat}} \\ln 2``)
and internal `Float32 -> Float64` promotion.

# Keyword Arguments
- `channel::Union{Nothing,Shannon}=nothing`: optional [`Shannon`](@ref) channel specification (mutually exclusive with `omega` and `capacity`).
- `omega=nothing`: marginal information shadow cost (mutually exclusive with `channel` and `capacity`).
- `capacity=nothing`: Shannon mutual-information capacity constraint (mutually exclusive with `channel` and `omega`).
- `units::Union{Nothing,Symbol}=nothing`: information units (`:bits` or `:nats`; defaults to `channel.units`, `:nats` for `omega`, or `:bits` for `capacity`).
- `tol::Real=1e-12`: Blahut–Arimoto convergence tolerance.
- `max_iter::Int=5000`: maximum Blahut–Arimoto iterations.
"""
function solve_ri_discrete(U::AbstractMatrix, mu::AbstractVector;
                           channel::Union{Nothing,Shannon}=nothing,
                           omega=nothing, capacity=nothing,
                           units::Union{Nothing,Symbol}=nothing,
                           tol::Real=1e-12, max_iter::Int=5000)
    J, S = size(U)
    (J >= 1 && S >= 1) || throw(ArgumentError("Payoff matrix U must be non-empty, got size ($J, $S)"))
    length(mu) == S || throw(ArgumentError("Prior mu must have length $S (got $(length(mu)))"))
    tol > 0 || throw(ArgumentError("tol must be positive, got $tol"))
    max_iter >= 1 || throw(ArgumentError("max_iter must be >= 1, got $max_iter"))

    # Resolve Shannon channel vs omega / capacity keywords
    if channel !== nothing
        (omega === nothing && capacity === nothing) || throw(ArgumentError(
            "Specify either `channel::Shannon` or `omega`/`capacity`, not both."))
        eff_omega = channel.cost
        eff_cap = channel.capacity
        eff_units = units === nothing ? channel.units : units
    else
        (omega === nothing) == (capacity === nothing) &&
            throw(ArgumentError("Provide exactly one of `omega`, `capacity`, or `channel::Shannon`"))
        eff_omega = omega
        eff_cap = capacity
        eff_units = units === nothing ? (omega !== nothing ? :nats : :bits) : units
    end
    eff_units in (:bits, :nats) ||
        throw(ArgumentError("units must be :bits or :nats, got :$eff_units"))

    T = promote_type(float(eltype(U)), float(eltype(mu)))
    T <: AbstractFloat || (T = Float64)
    TW = T <: Union{Float16, Float32} ? Float64 : T

    U_mat = Matrix{TW}(U)
    mu_vec = Vector{TW}(mu)
    _validate_data(U_mat, "U")
    _validate_data(mu_vec, "mu")

    all(>=(zero(TW)), mu_vec) || throw(ArgumentError("Prior mu must be non-negative"))
    mu_sum = sum(mu_vec)
    mu_sum > zero(TW) || throw(ArgumentError("Prior mu must have positive sum"))
    mu_norm = mu_vec ./ mu_sum
    tol_w = max(TW(tol), TW(16) * eps(TW))

    if eff_omega !== nothing
        ω_raw = TW(eff_omega)
        (!isnan(ω_raw) && ω_raw >= zero(TW)) ||
            throw(ArgumentError("omega must be non-negative (0.0 and Inf allowed), got $eff_omega"))
        ω_nat = _info_cost_to_per_nat(ω_raw, eff_units)
        sol_w = _solve_ri_omega(U_mat, mu_norm, ω_nat, tol_w, max_iter)
        return _cast_dc_solution(T, sol_w)
    end

    cap_raw = TW(eff_cap)
    (!isnan(cap_raw) && cap_raw >= zero(TW)) ||
        throw(ArgumentError("capacity must be non-negative (0.0 and Inf allowed), got $eff_cap"))
    if cap_raw == zero(TW)
        return _cast_dc_solution(T, _solve_ri_dc_zero_info(U_mat, mu_norm, TW(Inf), tol_w))
    elseif isinf(cap_raw)
        return _cast_dc_solution(T, _solve_ri_dc_full_info(U_mat, mu_norm, tol_w))
    end

    κ_nats = _info_cap_to_nats(cap_raw, eff_units)
    J == 1 && throw(ArgumentError("Cannot achieve positive capacity κ_nats=$κ_nats with J=1 alternative (max entropy = 0)"))

    H_mu = zero(TW)
    best_opts = Int[]
    @inbounds for s in 1:S
        mu_s = mu_norm[s]
        if mu_s > zero(TW)
            H_mu -= mu_s * log(mu_s)
            push!(best_opts, argmax(@view U_mat[:, s]))
        end
    end
    n_distinct = length(unique!(best_opts))
    H_distinct = log(TW(n_distinct))
    max_H = min(H_mu, H_distinct)
    κ_nats < max_H || throw(ArgumentError(
        "Requested capacity κ_nats=$(κ_nats) must be strictly less than maximum achievable entropy $(max_H)"
    ))

    payoff_span = maximum(U_mat) - minimum(U_mat)
    payoff_span > zero(TW) || throw(ArgumentError(
        "All payoffs are identical; maximum achievable mutual information is 0"
    ))
    scale = max(one(TW), payoff_span)

    solve_tol = min(tol_w, max(TW(1e-12), TW(64) * eps(TW)))
    f_cap(ω_try) = _solve_ri_omega(U_mat, mu_norm, ω_try, solve_tol, max_iter).mutual_info_nats - κ_nats

    ω_lo, ω_hi, f_lo, f_hi = _bracket_decreasing_root(
        f_cap, TW(0.05) * scale;
        step_up=TW(2), step_down=TW(0.25),
        lo_min=TW(1e-12) * scale, max_steps=45,
        err_msg="Requested capacity κ_nats=$(κ_nats) exceeds maximum achievable mutual information for U and mu",
    )

    ω_star = if ω_lo == ω_hi
        ω_lo
    else
        r_om, _, _ = _brent_root(
            f_cap, ω_lo, ω_hi, f_lo, f_hi;
            tol=max(TW(1e-12), TW(16) * eps(TW)),
            ftol=max(TW(1e-11), TW(64) * eps(TW)),
            max_eval=80,
        )
        r_om
    end
    return _cast_dc_solution(T, _solve_ri_omega(U_mat, mu_norm, ω_star, tol_w, max_iter))
end

solve_ri_discrete(U::AbstractMatrix, mu::AbstractVector, ch::Shannon;
                  tol::Real=1e-12, max_iter::Int=5000) =
    solve_ri_discrete(U, mu; channel=ch, tol=tol, max_iter=max_iter)

# =============================================================================
# IIA Breakdown Diagnostic (Renamed: test_ri_iia)
# =============================================================================

"""
    test_ri_iia(U::AbstractMatrix, mu::AbstractVector,
                new_option_payoffs::AbstractVector;
                channel=nothing, omega=nothing, capacity=nothing,
                units=nothing, tol::Real=1e-12) -> RIIIADiagnostic{T}
    test_ri_iia(U::AbstractMatrix, mu::AbstractVector,
                new_option_payoffs::AbstractVector, ch::Shannon;
                tol::Real=1e-12) -> RIIIADiagnostic{T}

Diagnose violations of Independence of Irrelevant Alternatives (IIA) in
Rational Inattention discrete choice when adding a new alternative with
state-contingent payoffs `new_option_payoffs` (Matějka & McKay 2015, §II).

# Keyword Arguments
- `channel::Union{Nothing,Shannon}=nothing`: optional [`Shannon`](@ref) channel specification.
- `omega=nothing`: marginal attention shadow cost (mutually exclusive with `channel` and `capacity`).
- `capacity=nothing`: information capacity constraint (mutually exclusive with `channel` and `omega`).
- `units::Union{Nothing,Symbol}=nothing`: information units (`:bits` or `:nats`).
- `tol::Real=1e-12`: solver convergence tolerance passed to [`solve_ri_discrete`](@ref).
"""
function test_ri_iia(U::AbstractMatrix, mu::AbstractVector,
                     new_option_payoffs::AbstractVector;
                     channel::Union{Nothing,Shannon}=nothing,
                     omega=nothing, capacity=nothing,
                     units::Union{Nothing,Symbol}=nothing, tol::Real=1e-12)
    J, S = size(U)
    length(new_option_payoffs) == S || throw(ArgumentError(
        "new_option_payoffs must have length $S (got $(length(new_option_payoffs)))"
    ))

    base_sol = solve_ri_discrete(U, mu; channel=channel, omega=omega, capacity=capacity, units=units, tol=tol)
    T = eltype(base_sol.omega)
    new_row = Vector{T}(new_option_payoffs)
    _validate_data(new_row, "new_option_payoffs")

    U_exp = vcat(base_sol.payoffs, reshape(new_row, 1, S))
    exp_sol = solve_ri_discrete(U_exp, base_sol.prior; channel=channel, omega=omega, capacity=capacity, units=units, tol=tol)

    tol_T = T(tol)
    Pb = base_sol.uncond_probs
    Pe = exp_sol.uncond_probs
    Cb = base_sol.cond_probs
    Ce = exp_sol.cond_probs

    uncond_shift = zeros(T, J, J)
    cond_max_diff = zero(T)

    @inbounds for j in 1:J, k in 1:J
        j == k && continue
        if Pb[j] > tol_T && Pb[k] > tol_T
            if Pe[j] > tol_T && Pe[k] > tol_T
                r_base = Pb[j] / Pb[k]
                r_exp = Pe[j] / Pe[k]
                uncond_shift[j, k] = abs(r_exp / r_base - one(T))
            elseif Pe[j] <= tol_T && Pe[k] > tol_T
                uncond_shift[j, k] = one(T)
            elseif Pe[j] > tol_T && Pe[k] <= tol_T
                uncond_shift[j, k] = T(Inf)
            end
        end

        for s in 1:S
            base_sol.prior[s] > zero(T) || continue
            if Cb[j, s] > tol_T && Cb[k, s] > tol_T
                if Ce[j, s] > tol_T && Ce[k, s] > tol_T
                    cr_base = Cb[j, s] / Cb[k, s]
                    cr_exp = Ce[j, s] / Ce[k, s]
                    cond_max_diff = max(cond_max_diff, abs(cr_exp / cr_base - one(T)))
                elseif Ce[j, s] <= tol_T && Ce[k, s] > tol_T
                    cond_max_diff = max(cond_max_diff, one(T))
                elseif Ce[j, s] > tol_T && Ce[k, s] <= tol_T
                    cond_max_diff = max(cond_max_diff, T(Inf))
                end
            end
        end
    end

    max_uncond = isempty(uncond_shift) ? zero(T) : maximum(uncond_shift)
    max_violation = max(max_uncond, cond_max_diff)

    RIIIADiagnostic{T}(base_sol, exp_sol, uncond_shift, cond_max_diff, max_violation)
end

test_ri_iia(U::AbstractMatrix, mu::AbstractVector,
            new_option_payoffs::AbstractVector, ch::Shannon; tol::Real=1e-12) =
    test_ri_iia(U, mu, new_option_payoffs; channel=ch, tol=tol)

# =============================================================================
# Differentiable Implicit Solver for ForwardDiff (Generic Primal: Float64 & BigFloat Duals)
# =============================================================================

_ri_primal(x::Real) = x
_ri_primal(x::ForwardDiff.Dual) = _ri_primal(ForwardDiff.value(x))

"""
Differentiable per-market RI conditional & unconditional probabilities.
For `ForwardDiff.Dual` inputs (1st or 2nd order, over `Float64`, `Float32`, or
`BigFloat` primals), solves the primal fixed point in the generic primal float
type `Tp` (promoting `Float16`/`Float32` to `Float64` while keeping `BigFloat`
at full precision) and runs 6 symmetric KKT Newton steps in `Td` to propagate
exact implicit derivatives.
"""
function _ri_market_probs(U_m::AbstractMatrix{T}, mu_m::AbstractVector{Tm},
                          ω::T) where {T<:AbstractFloat,Tm<:AbstractFloat}
    sol = solve_ri_discrete(U_m, mu_m; omega=ω, tol=min(T(1e-12), T(100) * eps(T) + T(1e-13)))
    (sol.cond_probs, sol.uncond_probs)
end

function _ri_market_probs(U_m::AbstractMatrix{Td}, mu_m::AbstractVector{Tm},
                          ω::Td) where {Td<:ForwardDiff.Dual,Tm<:AbstractFloat}
    J, S = size(U_m)
    ω_p0 = _ri_primal(ω)
    Tp_raw = float(promote_type(typeof(ω_p0), Tm))
    Tp = Tp_raw <: Union{Float16, Float32} ? Float64 : Tp_raw

    U_val = Matrix{Tp}(undef, J, S)
    @inbounds for j in 1:J, s in 1:S
        U_val[j, s] = Tp(_ri_primal(U_m[j, s]))
    end
    ω_val = Tp(ω_p0)
    mu_val = Tp.(mu_m)

    tol_p = max(Tp(1e-13), Tp(64) * eps(Tp))
    sol_val = solve_ri_discrete(U_val, mu_val; omega=ω_val, tol=tol_p)
    C = sol_val.consideration_set
    isempty(C) && (C = Int[argmax(sol_val.uncond_probs)])
    m_act = length(C)

    if m_act == 1
        P_full = zeros(Td, J)
        P_full[C[1]] = one(Td)
        cond_probs = zeros(Td, J, S)
        @inbounds for s in 1:S
            cond_probs[C[1], s] = one(Td)
        end
        return (cond_probs, P_full)
    end

    P_C = Td.(sol_val.uncond_probs[C])
    P_C ./= sum(P_C)

    W_C = Matrix{Td}(undef, m_act, S)
    @inbounds for s in 1:S
        m_s = Td(maximum(@view U_val[:, s]))
        for i in 1:m_act
            W_C[i, s] = exp((U_m[C[i], s] - m_s) / ω)
        end
    end
    mu_td = Td.(mu_m)
    d_floor = max(floatmin(Tp) * Tp(1e8), Tp(1e-300))
    ridge_scale = max(Tp(1e-13), Tp(64) * eps(Tp))

    for _ in 1:6
        D = vec(P_C' * W_C)
        any(s -> mu_val[s] > zero(Tp) && Tp(_ri_primal(D[s])) <= d_floor, 1:S) && break
        inv_D = Vector{Td}(undef, S)
        inv_D2 = Vector{Td}(undef, S)
        @inbounds for s in 1:S
            if mu_val[s] > zero(Tp)
                inv_D[s] = mu_td[s] / D[s]
                inv_D2[s] = mu_td[s] / (D[s] * D[s])
            else
                inv_D[s] = zero(Td)
                inv_D2[s] = zero(Td)
            end
        end
        zeta_C = W_C * inv_D
        H_C = W_C * Diagonal(inv_D2) * W_C'
        tr_val = Tp(_ri_primal(tr(H_C)))
        ridge = Td(ridge_scale * max(one(Tp), tr_val / Tp(m_act)))
        H_reg = H_C + ridge * I
        ones_m = ones(Td, m_act)
        K_mat = vcat(hcat(H_reg, ones_m), hcat(ones_m', zero(Td)))
        rhs = vcat(zeta_C, zero(Td))
        sol_kkt = K_mat \ rhs
        P_C = P_C .+ @view(sol_kkt[1:m_act])
        P_C ./= sum(P_C)
    end

    P_full = zeros(Td, J)
    P_full[C] .= P_C

    D_fin = vec(P_C' * W_C)
    cond_probs = zeros(Td, J, S)
    @inbounds for s in 1:S
        if Tp(_ri_primal(D_fin[s])) > d_floor
            for i in 1:m_act
                cond_probs[C[i], s] = P_C[i] * W_C[i, s] / D_fin[s]
            end
        else
            for i in 1:m_act
                cond_probs[C[i], s] = P_C[i]
            end
        end
    end
    (cond_probs, P_full)
end

# =============================================================================
# McFadden Fixed-Intercept Conditional Logit Benchmark & Empirical Null
# =============================================================================

function _ri_null_loglik(choices::Vector{Int}, J::Int, ::Type{T}) where {T<:AbstractFloat}
    n = length(choices)
    ll = zero(T)
    for j in 1:J
        n_j = count(==(j), choices)
        n_j > 0 && (ll += T(n_j) * log(T(n_j) / T(n)))
    end
    ll
end

function _fit_ri_mnl_benchmark(choices::Vector{Int}, menu_attrs::Array{T,4},
                               env_vec::Vector{Int}, state_vec::Union{Nothing,Vector{Int}},
                               priors_mat::Matrix{T},
                               base_payoff::Union{Nothing,Array{T,3}}) where {T<:AbstractFloat}
    J, S, K, M = size(menu_attrs)
    N = length(choices)
    has_base = base_payoff !== nothing
    Jm1 = J - 1
    P_mnl = Jm1 + K + (has_base ? 1 : 0)

    K_eff = K + (has_base ? 1 : 0)
    X_obs = Array{T,3}(undef, N, J, K_eff)
    @inbounds for i in 1:N
        m = env_vec[i]
        if state_vec !== nothing
            s = state_vec[i]
            for j in 1:J
                for k in 1:K
                    X_obs[i, j, k] = menu_attrs[j, s, k, m]
                end
                if has_base
                    X_obs[i, j, K + 1] = base_payoff[j, s, m]
                end
            end
        else
            for j in 1:J
                for k in 1:K
                    acc = zero(T)
                    for s in 1:S
                        acc += priors_mat[s, m] * menu_attrs[j, s, k, m]
                    end
                    X_obs[i, j, k] = acc
                end
                if has_base
                    acc_b = zero(T)
                    for s in 1:S
                        acc_b += priors_mat[s, m] * base_payoff[j, s, m]
                    end
                    X_obs[i, j, K + 1] = acc_b
                end
            end
        end
    end

    function _mnl_negll(psi::AbstractVector{Tp}) where {Tp}
        alpha = @view psi[1:Jm1]
        gamma = @view psi[J:P_mnl]
        ll = zero(Tp)
        v = Vector{Tp}(undef, J)
        @inbounds for i in 1:N
            vmax = Tp(-Inf)
            for j in 1:J
                val = j == 1 ? zero(Tp) : alpha[j - 1]
                for k in 1:K_eff
                    val += X_obs[i, j, k] * gamma[k]
                end
                v[j] = val
                val > vmax && (vmax = val)
            end
            denom = zero(Tp)
            for j in 1:J
                denom += exp(v[j] - vmax)
            end
            ll += v[choices[i]] - vmax - log(denom)
        end
        -ll
    end

    psi0 = zeros(T, P_mnl)
    res = _minimize_unconstrained(_mnl_negll, psi0;
        method=:lbfgs, ad=:forward, iterations=500, g_tol=T(1e-9))
    psi_hat = res.minimizer
    loglik_mnl = -T(res.minimum)
    gamma_hat = K > 0 ? Vector{T}(psi_hat[J:(J + K - 1)]) : zeros(T, 0)
    eta_hat = has_base ? T(psi_hat[P_mnl]) : one(T)

    # Per-observation MNL log-likelihood contributions (needed for Vuong test when M > 1)
    ll_obs_mnl = Vector{T}(undef, N)
    alpha_h = @view psi_hat[1:Jm1]
    gamma_all = @view psi_hat[J:P_mnl]
    v_obs = Vector{T}(undef, J)
    @inbounds for i in 1:N
        vmax = T(-Inf)
        for j in 1:J
            val = j == 1 ? zero(T) : alpha_h[j - 1]
            for k in 1:K_eff
                val += X_obs[i, j, k] * gamma_all[k]
            end
            v_obs[j] = val
            val > vmax && (vmax = val)
        end
        denom = zero(T)
        for j in 1:J
            denom += exp(v_obs[j] - vmax)
        end
        ll_obs_mnl[i] = v_obs[choices[i]] - vmax - log(denom)
    end
    (loglik_mnl=loglik_mnl, ll_obs_mnl=ll_obs_mnl, gamma_mnl=gamma_hat,
     eta_mnl=eta_hat, n_params=P_mnl)
end

"""
Compare RI logit against the fixed-intercept McFadden MNL benchmark:
- `M == 1`: RI logit is nested inside fixed-intercept MNL (its alternative intercepts are
  constrained to `log(P(j)/P(1))`), so compute the nested Wilks LR test
  `2*(ll_mnl - ll_ri) >= 0 ~ χ²(npar_mnl - npar_ri)`.
- `M > 1`: RI intercepts vary endogenously across environments while MNL intercepts are fixed
  (strictly non-nested), so compute the Vuong (1989) likelihood-ratio Z-statistic
  `Z = (ll_ri - ll_mnl) / sqrt(N * var(ll_i_ri - ll_i_mnl)) ~ N(0, 1)` (Z > 0 favors RI).
"""
function _ri_mnl_comparison(ll_obs_ri::Vector{TW}, ll_obs_mnl::Vector{TW},
                            ll_ri::TW, ll_mnl::TW,
                            npar_ri::Int, npar_mnl::Int, M::Int) where {TW<:AbstractFloat}
    if M == 1
        lr_stat = max(TW(2) * (ll_mnl - ll_ri), zero(TW))
        df_lr = max(1, npar_mnl - npar_ri)
        lr_pval = lr_stat > zero(TW) ? TW(ccdf(Chisq(df_lr), lr_stat)) : one(TW)
        return (lr_stat, lr_pval)
    else
        N = length(ll_obs_ri)
        diffs = ll_obs_ri .- ll_obs_mnl
        mbar = sum(diffs) / TW(N)
        omega2 = sum(d -> (d - mbar)^2, diffs) / TW(N)
        if omega2 <= eps(TW)^2
            return (zero(TW), one(TW))
        end
        z_vuong = (ll_ri - ll_mnl) / sqrt(TW(N) * omega2)
        pval = TW(2) * TW(ccdf(Normal(), abs(z_vuong)))
        return (z_vuong, pval)
    end
end

# =============================================================================
# Core Optimization Driver for `estimate_ri_logit`
# =============================================================================

struct _RIContribs{T<:AbstractFloat,ST,BT}
    choices::Vector{Int}
    menu_flats::Vector{Matrix{T}}
    base_payoff::BT
    obs_by_env::Vector{Vector{Int}}
    state_vec::ST
    priors_mat::Matrix{T}
    J::Int
    S::Int
    K::Int
    M::Int
    mode::Symbol
end

function (c::_RIContribs{T})(theta::AbstractVector{Td}) where {T,Td}
    N = length(c.choices)
    contribs = Vector{Td}(undef, N)
    p_floor = Td(1e-15)
    J, S, K, M = c.J, c.S, c.K, c.M
    if c.mode === :case_a
        gamma = @view theta[1:K]
        inv_omega = exp(clamp(theta[K + 1], Td(-20), Td(20)))
        B = c.base_payoff
        @inbounds for m in 1:M
            U_eff = K > 0 ? reshape(c.menu_flats[m] * gamma, J, S) : zeros(Td, J, S)
            for j in 1:J, s in 1:S
                U_eff[j, s] += inv_omega * B[j, s, m]
            end
            cond_m, uncond_m = _ri_market_probs(U_eff, @view(c.priors_mat[:, m]), one(Td))
            for i in c.obs_by_env[m]
                p_i = c.state_vec === nothing ? uncond_m[c.choices[i]] : cond_m[c.choices[i], c.state_vec[i]]
                contribs[i] = log(max(p_i, p_floor))
            end
        end
    elseif c.mode === :omega_one
        beta = @view theta[1:K]
        @inbounds for m in 1:M
            U_m = reshape(c.menu_flats[m] * beta, J, S)
            cond_m, uncond_m = _ri_market_probs(U_m, @view(c.priors_mat[:, m]), one(Td))
            for i in c.obs_by_env[m]
                p_i = c.state_vec === nothing ? uncond_m[c.choices[i]] : cond_m[c.choices[i], c.state_vec[i]]
                contribs[i] = log(max(p_i, p_floor))
            end
        end
    else
        beta = @view theta[1:K]
        omega = exp(clamp(theta[K + 1], Td(-20), Td(20)))
        @inbounds for m in 1:M
            U_m = reshape(c.menu_flats[m] * beta, J, S)
            cond_m, uncond_m = _ri_market_probs(U_m, @view(c.priors_mat[:, m]), omega)
            for i in c.obs_by_env[m]
                p_i = c.state_vec === nothing ? uncond_m[c.choices[i]] : cond_m[c.choices[i], c.state_vec[i]]
                contribs[i] = log(max(p_i, p_floor))
            end
        end
    end
    contribs
end

struct _RINegLogLik{C}
    contribs::C
end
(f::_RINegLogLik)(theta) = -sum(f.contribs(theta))

struct _RINegLogLikGrad!{F}
    negll::F
end
(g::_RINegLogLikGrad!)(G, theta) = ForwardDiff.gradient!(G, g.negll, theta)

function _ri_diversified_starts(gamma_mnl::Vector{T}, mode::Symbol;
                                eta0::T=one(T)) where {T<:AbstractFloat}
    K = length(gamma_mnl)
    base_list = Vector{Vector{T}}()
    if K == 0
        # Only possible in :case_a (theta = [log(eta)])
        return Vector{T}[[log(eta0)], [zero(T)], [log(T(0.5))], [log(T(2))]]
    end
    g_norm = norm(gamma_mnl)
    v_plus = fill(T(0.25), K)
    v_alt = T[isodd(k) ? T(0.25) : T(-0.25) for k in 1:K]
    v_small = T[T(0.1) * (isodd(k) ? one(T) : -one(T)) for k in 1:K]
    cands_g = Vector{T}[
        copy(gamma_mnl),
        T(0.5) .* gamma_mnl,
        T(0.25) .* gamma_mnl,
        T(0.1) .* gamma_mnl,
        v_plus,
        v_alt,
        v_small,
    ]
    if g_norm > T(10)
        push!(cands_g, gamma_mnl .* (one(T) / g_norm))
    end
    if mode === :case_a
        push!(base_list, vcat(cands_g[1], log(eta0)))
        push!(base_list, vcat(cands_g[1], zero(T)))
        push!(base_list, vcat(cands_g[2], log(T(2))))
        push!(base_list, vcat(cands_g[3], log(T(0.5))))
        push!(base_list, vcat(cands_g[4], zero(T)))
        push!(base_list, vcat(v_plus, log(T(0.5))))
        push!(base_list, vcat(v_alt, zero(T)))
        push!(base_list, vcat(v_small, log(T(0.5))))
        if g_norm > T(10)
            push!(base_list, vcat(cands_g[end], zero(T)))
        end
    elseif mode === :omega_one
        append!(base_list, cands_g)
        push!(base_list, T(1.5) .* gamma_mnl)
    else
        push!(base_list, vcat(cands_g[1], zero(T)))
        push!(base_list, vcat(cands_g[2], log(T(0.5))))
        push!(base_list, vcat(cands_g[3], zero(T)))
        push!(base_list, vcat(cands_g[4], log(T(0.5))))
        push!(base_list, vcat(T(2) .* gamma_mnl, log(T(2))))
        push!(base_list, vcat(v_plus, zero(T)))
        push!(base_list, vcat(v_alt, log(T(0.5))))
        push!(base_list, vcat(v_small, zero(T)))
        if g_norm > T(10)
            push!(base_list, vcat(cands_g[end], zero(T)))
        end
    end
    base_list
end

function _ri_optimize_and_vcov(contribs_fn::_RIContribs{T}, starts::Vector{Vector{T}},
                               cov_type::Symbol, tol::T, max_iter::Int) where {T<:AbstractFloat}
    negll = _RINegLogLik(contribs_fn)
    g! = _RINegLogLikGrad!(negll)
    g_tol_eff = max(tol, T(1e-7))
    floor_log_thresh = log(T(1e-14))
    g_safe_cap = T(1e10)
    nll_null = T(length(contribs_fn.choices)) * log(T(contribs_fn.J))

    function _safe_grad_norm(theta::Vector{T})
        G = Vector{T}(undef, length(theta))
        try
            g!(G, theta)
            return all(isfinite, G) ? norm(G) : T(Inf)
        catch
            return T(Inf)
        end
    end

    function _safe_grad(theta::Vector{T})
        G = Vector{T}(undef, length(theta))
        try
            g!(G, theta)
            return all(isfinite, G) ? (G, norm(G)) : (G, T(Inf))
        catch
            fill!(G, T(NaN))
            return (G, T(Inf))
        end
    end

    function _eval_nll_and_floored(theta::Vector{T})
        try
            cv = contribs_fn(theta)
            nll = -sum(cv)
            isfinite(nll) || return (T(Inf), length(cv))
            return (T(nll), count(<=(floor_log_thresh), cv))
        catch
            return (T(Inf), length(contribs_fn.choices))
        end
    end

    best_theta = nothing
    best_nll = T(Inf)
    best_conv = false
    best_iters = 0
    best_floored = typemax(Int)
    best_gnorm = T(Inf)

    for th0 in starts
        val0, fl0 = _eval_nll_and_floored(th0)
        isfinite(val0) || continue

        g0, g0_norm = _safe_grad(th0)
        th_seed = copy(th0)
        val_seed = val0
        fl_seed = fl0
        gs_norm = g0_norm

        # When starting on the infeasible side of a consideration-set boundary (fl0 > 0),
        # probe damped unit-norm descent steps so L-BFGS does not overshoot by 100× onto
        # a saturated overflow plateau (zero gradient, floored observations).
        if fl0 > 0 && isfinite(g0_norm) && g0_norm > zero(T) && g0_norm <= g_safe_cap
            inv_gn = one(T) / g0_norm
            for step in (T(0.25), T(0.5), T(1.0), T(2.0), T(4.0))
                cand = th0 .- (step * inv_gn) .* g0
                c_nll, c_fl = _eval_nll_and_floored(cand)
                isfinite(c_nll) || continue
                if (c_fl < fl_seed) || (c_fl == fl_seed && c_nll < val_seed - T(1e-8))
                    th_seed = cand
                    val_seed = c_nll
                    fl_seed = c_fl
                end
            end
            if fl_seed < fl0 || val_seed < val0 - T(1e-8)
                gs_norm = _safe_grad_norm(th_seed)
            end
        end

        nm_budget = max_iter == 1 ? 1 : max(300, 100 * length(th0))

        cur_th = copy(th_seed)
        cur_nll = val_seed
        cur_conv = false
        cur_iters = 0

        if gs_norm <= g_safe_cap
            res = _minimize_unconstrained(negll, th_seed;
                method=:lbfgs, grad! = g!, iterations=max_iter, g_tol=g_tol_eff)
            cur_th = Vector{T}(res.minimizer)
            cur_nll = T(res.minimum)
            cur_conv = res.converged
            cur_iters = res.iterations

            if !cur_conv && isfinite(cur_nll) && _safe_grad_norm(cur_th) <= g_safe_cap
                res_bfgs = _minimize_unconstrained(negll, cur_th;
                    method=:bfgs, grad! = g!, iterations=max_iter, g_tol=g_tol_eff)
                cur_iters += res_bfgs.iterations
                if isfinite(res_bfgs.minimum) && res_bfgs.minimum <= cur_nll
                    cur_th = Vector{T}(res_bfgs.minimizer)
                    cur_nll = T(res_bfgs.minimum)
                    cur_conv = res_bfgs.converged
                end
            end

            cur_nll_chk, cur_fl_mid = isfinite(cur_nll) ? _eval_nll_and_floored(cur_th) : (T(Inf), typemax(Int))
            if isfinite(cur_nll_chk)
                cur_nll = cur_nll_chk
            end

            # Trigger derivative-free Nelder-Mead escape whenever non-converged OR still stuck
            # on floored observations (even if L-BFGS claimed converged on a saturated plateau).
            if (!cur_conv || cur_fl_mid > 0) && isfinite(cur_nll)
                nm_start = (cur_fl_mid > fl_seed && isfinite(val_seed)) ? th_seed : cur_th
                nm_ref_nll = (cur_fl_mid > fl_seed && isfinite(val_seed)) ? val_seed : cur_nll
                nm_ref_fl = min(cur_fl_mid, fl_seed)
                res_nm = _minimize_unconstrained(negll, nm_start;
                    method=:nelder_mead, iterations=nm_budget,
                    f_abstol=max(tol, T(1e-9)), x_abstol=max(tol, T(1e-7)))
                cur_iters += res_nm.iterations
                if isfinite(res_nm.minimum)
                    nm_th = Vector{T}(res_nm.minimizer)
                    nm_nll, nm_fl = _eval_nll_and_floored(nm_th)
                    if isfinite(nm_nll) && (nm_fl < cur_fl_mid || (nm_fl == cur_fl_mid && nm_nll <= nm_ref_nll + T(1e-12)))
                        if (nm_nll < cur_nll - T(1e-6) || nm_fl < cur_fl_mid || nm_fl < nm_ref_fl) &&
                           _safe_grad_norm(nm_th) <= g_safe_cap
                            res2 = _minimize_unconstrained(negll, nm_th;
                                method=:lbfgs, grad! = g!, iterations=max_iter, g_tol=g_tol_eff)
                            cur_iters += res2.iterations
                            if isfinite(res2.minimum) && res2.minimum <= nm_nll
                                cur_th = Vector{T}(res2.minimizer)
                                cur_nll = T(res2.minimum)
                                cur_conv = res2.converged || res_nm.converged
                            else
                                cur_th = nm_th
                                cur_nll = nm_nll
                                cur_conv = res_nm.converged
                            end
                        else
                            cur_th = nm_th
                            cur_nll = nm_nll
                            cur_conv = res_nm.converged
                        end
                    end
                end
            end
        else
            # Implicit-diff gradient singular/exploded at start (e.g., flat indifference boundary):
            # escape via derivative-free Nelder-Mead, then polish with L-BFGS once gradient is well-behaved.
            nm_budget_init = max_iter == 1 ? 1 : max(500, 150 * length(th0))
            res_nm = _minimize_unconstrained(negll, th_seed;
                method=:nelder_mead, iterations=nm_budget_init,
                f_abstol=max(tol, T(1e-9)), x_abstol=max(tol, T(1e-7)))
            cur_th = Vector{T}(res_nm.minimizer)
            cur_nll = T(res_nm.minimum)
            cur_conv = res_nm.converged
            cur_iters = res_nm.iterations
            if isfinite(cur_nll) && _safe_grad_norm(cur_th) <= g_safe_cap
                res2 = _minimize_unconstrained(negll, cur_th;
                    method=:lbfgs, grad! = g!, iterations=max_iter, g_tol=g_tol_eff)
                cur_iters += res2.iterations
                if isfinite(res2.minimum) && res2.minimum <= cur_nll
                    cur_th = Vector{T}(res2.minimizer)
                    cur_nll = T(res2.minimum)
                    cur_conv = res2.converged || res_nm.converged
                end
            end
        end

        isfinite(cur_nll) || continue
        cur_nll_chk, cur_floored = _eval_nll_and_floored(cur_th)
        isfinite(cur_nll_chk) || continue
        cur_nll = cur_nll_chk
        cur_gnorm = _safe_grad_norm(cur_th)

        # Reject saturated overflow plateaus (floored obs + zero gradient) and non-stationary
        # infeasible walls while allowing converged optima at piecewise-smooth consideration-set kinks.
        g_wall_tol = max(T(1e-2), g_tol_eff * T(1e4))
        if cur_conv && cur_floored > 0 &&
           (cur_gnorm <= T(1e-10) || !isfinite(cur_gnorm) || cur_gnorm > g_wall_tol)
            cur_conv = false
        end

        better = best_theta === nothing ||
                 (cur_nll < best_nll - T(1e-8)) ||
                 (abs(cur_nll - best_nll) <= T(1e-8) &&
                  (cur_floored < best_floored ||
                   (cur_floored == best_floored && cur_conv && !best_conv)))
        if better
            best_theta = cur_th
            best_nll = cur_nll
            best_conv = cur_conv
            best_iters = cur_iters
            best_floored = cur_floored
            best_gnorm = cur_gnorm
        end
    end

    best_theta === nothing && throw(ConvergenceError(
        "estimate_ri_logit: log-likelihood optimization failed from all starting points."))
    theta_hat = best_theta

    H_sym = _symmetrize(Matrix{T}(ForwardDiff.hessian(negll, theta_hat)))
    ev_h = all(isfinite, H_sym) ? eigvals(Symmetric(H_sym)) : T[T(NaN)]
    h_max = all(isfinite, ev_h) ? maximum(abs, ev_h) : T(NaN)
    h_min = all(isfinite, ev_h) ? minimum(ev_h) : T(NaN)
    h_degenerate = !all(isfinite, H_sym) || !isfinite(h_max) || h_max <= T(1e-10) ||
                   (contribs_fn.mode !== :unidentified && h_min < -T(1e-3) * max(one(T), h_max))
    wall_trapped = contribs_fn.K >= 1 && best_floored > 0 && best_nll >= nll_null + T(1e-6)
    if h_degenerate || wall_trapped
        best_conv = false
        _warn_nonconvergence("estimate_ri_logit", best_iters, max_iter; metric=best_gnorm)
    end
    H_inv = Matrix{T}(robust_inv(Symmetric(H_sym); silent=true))

    V_theta = if cov_type === :hessian
        _symmetrize(H_inv)
    else
        S_mat = ForwardDiff.jacobian(contribs_fn, theta_hat)
        J_OPG = S_mat' * S_mat
        _symmetrize(H_inv * J_OPG * H_inv)
    end

    (theta_hat=theta_hat, loglik=-best_nll, V_theta=V_theta,
     converged=best_conv, iterations=best_iters)
end

function _ri_build_contribs_fn(choices::Vector{Int},
                               menu_flats::Vector{Matrix{T}},
                               base_payoff::Union{Nothing,Array{T,3}},
                               obs_by_env::Vector{Vector{Int}},
                               state_vec::Union{Nothing,Vector{Int}},
                               priors_mat::Matrix{T},
                               J::Int, S::Int, K::Int, M::Int,
                               mode::Symbol) where {T<:AbstractFloat}
    _RIContribs{T,typeof(state_vec),typeof(base_payoff)}(
        choices, menu_flats, base_payoff, obs_by_env, state_vec, priors_mat,
        J, S, K, M, mode
    )
end

"""
    estimate_ri_logit(choices, menu_attributes, env_id;
                      state_id=nothing, priors=nothing,
                      base_payoff=nothing,
                      normalize=(base_payoff === nothing ? :omega_one : :none),
                      cov_type=:hessian, varnames=nothing,
                      tol=1e-10, max_iter=400) -> RILogitModel{T}

Estimate a Rational Inattention (RI) discrete-choice model (Matějka & McKay 2015)
across `M` environments by maximum likelihood using `src/math/optimize.jl` with
`ForwardDiff` implicit differentiation through [`solve_ri_discrete`](@ref) and
internal `Float32 -> Float64` promotion.

# Arguments
- `choices::AbstractVector{<:Integer}`: observed alternative indices in `1:J`.
- `menu_attributes::AbstractArray{<:Real,4}`: ``J \\times S \\times K \\times M`` attribute array.
- `env_id::AbstractVector{<:Integer}`: environment index in `1:M` for each observation.

# Keyword Arguments
- `state_id::Union{Nothing,AbstractVector{<:Integer}}=nothing`: optional observed state indices in `1:S` (enables conditional-choice likelihood).
- `priors::Union{Nothing,Symbol,AbstractMatrix}=nothing`: ``S \\times M`` prior matrix, `:uniform`, `:empirical`, or `nothing`.
- `base_payoff::Union{Nothing,AbstractArray{<:Real,3}}=nothing`: optional fixed ``J \\times S \\times M`` base payoff tensor (identifies `omega` directly).
- `normalize::Symbol=(base_payoff === nothing ? :omega_one : :none)`: scale normalization (`:none`, `:omega_one`, or `:first_coef`).
- `cov_type::Symbol=:hessian`: covariance estimator (`:hessian`, `:sandwich`, or `:robust`).
- `varnames::Union{Nothing,Vector{String}}=nothing`: display names for the `K` menu attributes.
- `tol::Real=1e-10`: optimizer convergence tolerance.
- `max_iter::Int=400`: maximum optimizer iterations.
"""
function estimate_ri_logit(choices::AbstractVector{<:Integer},
                           menu_attributes::AbstractArray{<:Real,4},
                           env_id::AbstractVector{<:Integer};
                           state_id::Union{Nothing,AbstractVector{<:Integer}}=nothing,
                           priors::Union{Nothing,Symbol,AbstractMatrix}=nothing,
                           base_payoff::Union{Nothing,AbstractArray{<:Real,3}}=nothing,
                           normalize::Symbol=(base_payoff === nothing ? :omega_one : :none),
                           cov_type::Symbol=:hessian,
                           varnames::Union{Nothing,Vector{String}}=nothing,
                           tol::Real=1e-10,
                           max_iter::Int=400)
    J, S, K, M = size(menu_attributes)
    J >= 2 || throw(ArgumentError("Need at least 2 alternatives (got J=$J)"))
    (S >= 1 && K >= 0 && M >= 1) ||
        throw(ArgumentError("Invalid dimensions (J=$J, S=$S, K=$K, M=$M)"))

    N = length(choices)
    N >= 1 || throw(ArgumentError("choices must be non-empty"))
    length(env_id) == N || throw(ArgumentError("env_id must have length $N (got $(length(env_id)))"))

    choices_vec = Vector{Int}(choices)
    env_vec = Vector{Int}(env_id)
    all(c -> 1 <= c <= J, choices_vec) || throw(ArgumentError("choices must be in 1:$J"))
    all(m -> 1 <= m <= M, env_vec) || throw(ArgumentError("env_id must be in 1:$M"))

    state_vec = state_id === nothing ? nothing : Vector{Int}(state_id)
    if state_vec !== nothing
        length(state_vec) == N || throw(ArgumentError("state_id must have length $N (got $(length(state_vec)))"))
        all(s -> 1 <= s <= S, state_vec) || throw(ArgumentError("state_id must be in 1:$S"))
    end

    normalize in (:none, :omega_one, :first_coef) ||
        throw(ArgumentError("normalize must be :none, :omega_one, or :first_coef; got :$normalize"))
    cov_type in (:hessian, :sandwich, :robust) ||
        throw(ArgumentError("cov_type must be :hessian, :sandwich, or :robust; got :$cov_type"))
    tol > 0 || throw(ArgumentError("tol must be positive, got $tol"))
    max_iter >= 1 || throw(ArgumentError("max_iter must be >= 1, got $max_iter"))

    if base_payoff !== nothing
        size(base_payoff) == (J, S, M) || throw(ArgumentError(
            "base_payoff must have size ($J, $S, $M), got $(size(base_payoff))"
        ))
        normalize === :none || throw(ArgumentError(
            "normalize must be :none when base_payoff is provided (got :$normalize)"
        ))
    else
        K >= 1 || throw(ArgumentError("Need K >= 1 menu attributes when base_payoff is nothing (got K=$K)"))
    end

    npar_req = (base_payoff !== nothing || normalize === :none) ? K + 1 : K
    N > npar_req || throw(ArgumentError(
        "Need more observations than free parameters in estimate_ri_logit (N=$N, n_params=$npar_req)"))

    vn = varnames === nothing ? ["x$k" for k in 1:K] : copy(varnames)
    length(vn) == K || throw(ArgumentError("varnames must have length $K (got $(length(vn)))"))

    T = float(eltype(menu_attributes))
    base_payoff !== nothing && (T = promote_type(T, float(eltype(base_payoff))))
    priors isa AbstractMatrix && (T = promote_type(T, float(eltype(priors))))
    T <: AbstractFloat || (T = Float64)
    TW = T <: Union{Float16, Float32} ? Float64 : T

    menu_attrs_w = Array{TW,4}(menu_attributes)
    K > 0 && _validate_data(reshape(menu_attrs_w, J * S * M, K), "menu_attributes")
    base_arr_w = base_payoff === nothing ? nothing : Array{TW,3}(base_payoff)
    if base_arr_w !== nothing
        _validate_data(reshape(base_arr_w, J * S, M), "base_payoff")
    end
    tol_w = TW(tol)

    obs_by_env = [Int[] for _ in 1:M]
    @inbounds for i in 1:N
        push!(obs_by_env[env_vec[i]], i)
    end

    priors_mat_w = Matrix{TW}(undef, S, M)
    if priors === nothing || priors === :uniform
        fill!(priors_mat_w, one(TW) / TW(S))
    elseif priors isa Symbol
        priors === :empirical || throw(ArgumentError("Symbol priors must be :uniform or :empirical, got :$priors"))
        state_vec === nothing && throw(ArgumentError("priors=:empirical requires state_id !== nothing"))
        for m in 1:M
            idx = obs_by_env[m]
            n_m = length(idx)
            for s in 1:S
                c_s = count(i -> state_vec[i] == s, idx)
                priors_mat_w[s, m] = (TW(c_s) + one(TW) / TW(S)) / (TW(n_m) + one(TW))
            end
            priors_mat_w[:, m] ./= sum(@view priors_mat_w[:, m])
        end
    else
        size(priors) == (S, M) || throw(ArgumentError("priors matrix must have size ($S, $M), got $(size(priors))"))
        pm = Matrix{TW}(priors)
        _validate_data(pm, "priors")
        all(>=(zero(TW)), pm) || throw(ArgumentError("priors entries must be non-negative"))
        for m in 1:M
            csum = sum(@view pm[:, m])
            csum > zero(TW) || throw(ArgumentError("Each column of priors must have positive sum"))
            pm[:, m] ./= csum
        end
        priors_mat_w .= pm
    end

    # ---- Case B delegation: normalize == :first_coef (fixes β[1] = 1) ----
    if base_arr_w === nothing && normalize === :first_coef
        base_sub = menu_attrs_w[:, :, 1, :]
        menu_sub = menu_attrs_w[:, :, 2:K, :]
        vn_sub = K > 1 ? vn[2:K] : String[]
        m_sub = estimate_ri_logit(
            choices_vec, menu_sub, env_vec;
            state_id=state_vec, priors=priors_mat_w,
            base_payoff=base_sub, normalize=:none,
            cov_type=cov_type, varnames=vn_sub,
            tol=tol, max_iter=max_iter
        )
        beta_full = vcat(one(TW), m_sub.beta)
        vcov_full = zeros(TW, K + 1, K + 1)
        vcov_full[2:(K + 1), 2:(K + 1)] .= m_sub.vcov_mat

        mnl = _fit_ri_mnl_benchmark(choices_vec, menu_attrs_w, env_vec, state_vec, priors_mat_w, nothing)
        ll_obs_sub = Vector{TW}(undef, N)
        @inbounds for i in 1:N
            sol_i = m_sub.solutions[env_vec[i]]
            p_i = state_vec === nothing ? sol_i.uncond_probs[choices_vec[i]] :
                                          sol_i.cond_probs[choices_vec[i], state_vec[i]]
            ll_obs_sub[i] = log(max(TW(p_i), TW(1e-15)))
        end
        ll_null = _ri_null_loglik(choices_vec, J, TW)
        pseudo_r2 = ll_null == zero(TW) ? zero(TW) : one(TW) - TW(m_sub.loglik) / ll_null
        npar = K
        aic_val = -TW(2) * TW(m_sub.loglik) + TW(2) * TW(npar)
        bic_val = -TW(2) * TW(m_sub.loglik) + log(TW(N)) * TW(npar)
        lr_stat, lr_pval = _ri_mnl_comparison(
            ll_obs_sub, mnl.ll_obs_mnl, TW(m_sub.loglik), mnl.loglik_mnl, npar, mnl.n_params, M)

        ri_man = capture_manifest(; settings=Dict{String,Any}(
            "tol" => Float64(tol), "max_iter" => max_iter,
            "normalize" => "first_coef", "cov_type" => String(cov_type)))
        return RILogitModel{T}(
            choices_vec, Array{T,4}(menu_attrs_w), nothing, :first_coef,
            env_vec, state_vec, Matrix{T}(priors_mat_w),
            Vector{T}(beta_full), T(m_sub.omega), Matrix{T}(vcov_full),
            [_cast_dc_solution(T, s) for s in m_sub.solutions],
            T(m_sub.loglik), T(mnl.loglik_mnl), T(lr_stat), T(lr_pval),
            T(aic_val), T(bic_val), T(pseudo_r2), cov_type, vn,
            m_sub.converged, m_sub.iterations, N, ri_man
        )
    end

    menu_flats = [reshape(menu_attrs_w[:, :, :, m], J * S, K) for m in 1:M]
    mnl = _fit_ri_mnl_benchmark(choices_vec, menu_attrs_w, env_vec, state_vec, priors_mat_w, base_arr_w)

    if base_arr_w !== nothing
        contribs_a = _ri_build_contribs_fn(choices_vec, menu_flats, base_arr_w, obs_by_env,
                                           state_vec, priors_mat_w, J, S, K, M, :case_a)
        eta0 = clamp(mnl.eta_mnl > TW(1e-3) ? mnl.eta_mnl : one(TW), TW(0.05), TW(20))
        starts_a = _ri_diversified_starts(mnl.gamma_mnl, :case_a; eta0=eta0)
        res_opt = _ri_optimize_and_vcov(contribs_a, starts_a, cov_type, tol_w, max_iter)
        th = res_opt.theta_hat
        gamma_hat = K > 0 ? Vector{TW}(th[1:K]) : zeros(TW, 0)
        inv_omega_hat = exp(clamp(th[K + 1], TW(-20), TW(20)))
        omega_hat = one(TW) / inv_omega_hat
        beta_hat = omega_hat .* gamma_hat

        J_trans = zeros(TW, K + 1, K + 1)
        @inbounds for k in 1:K
            J_trans[k, k] = omega_hat
            J_trans[k, K + 1] = -beta_hat[k]
        end
        J_trans[K + 1, K + 1] = -omega_hat
        vcov_mat = _symmetrize(J_trans * res_opt.V_theta * J_trans')
        npar = K + 1
    elseif normalize === :omega_one
        contribs_c = _ri_build_contribs_fn(choices_vec, menu_flats, nothing, obs_by_env,
                                           state_vec, priors_mat_w, J, S, K, M, :omega_one)
        starts_c = _ri_diversified_starts(mnl.gamma_mnl, :omega_one)
        res_opt = _ri_optimize_and_vcov(contribs_c, starts_c, cov_type, tol_w, max_iter)
        beta_hat = Vector{TW}(res_opt.theta_hat)
        omega_hat = one(TW)
        vcov_mat = zeros(TW, K + 1, K + 1)
        vcov_mat[1:K, 1:K] .= res_opt.V_theta
        npar = K
    else
        contribs_u = _ri_build_contribs_fn(choices_vec, menu_flats, nothing, obs_by_env,
                                           state_vec, priors_mat_w, J, S, K, M, :unidentified)
        starts_u = _ri_diversified_starts(mnl.gamma_mnl, :unidentified)
        res_opt = _ri_optimize_and_vcov(contribs_u, starts_u, cov_type, tol_w, max_iter)
        th = res_opt.theta_hat
        beta_hat = Vector{TW}(th[1:K])
        omega_hat = exp(clamp(th[K + 1], TW(-20), TW(20)))
        D_jac = Diagonal(vcat(ones(TW, K), omega_hat))
        vcov_mat = _symmetrize(D_jac * res_opt.V_theta * D_jac)
        npar = K + 1
    end

    solutions = Vector{RIDiscreteChoiceSolution{T}}(undef, M)
    ll_obs_ri = Vector{TW}(undef, N)
    ll_exact = zero(TW)
    for m in 1:M
        U_m = K > 0 ? reshape(menu_flats[m] * beta_hat, J, S) : zeros(TW, J, S)
        if base_arr_w !== nothing
            @inbounds for j in 1:J, s in 1:S
                U_m[j, s] += base_arr_w[j, s, m]
            end
        end
        sol_m = solve_ri_discrete(U_m, @view(priors_mat_w[:, m]); omega=omega_hat, tol=TW(1e-12))
        solutions[m] = _cast_dc_solution(T, sol_m)
        for i in obs_by_env[m]
            p_i = state_vec === nothing ? sol_m.uncond_probs[choices_vec[i]] :
                                          sol_m.cond_probs[choices_vec[i], state_vec[i]]
            lli = log(max(p_i, TW(1e-15)))
            ll_obs_ri[i] = lli
            ll_exact += lli
        end
    end

    ll_null = _ri_null_loglik(choices_vec, J, TW)
    pseudo_r2 = ll_null == zero(TW) ? zero(TW) : one(TW) - ll_exact / ll_null
    aic_val = -TW(2) * ll_exact + TW(2) * TW(npar)
    bic_val = -TW(2) * ll_exact + log(TW(N)) * TW(npar)
    lr_stat, lr_pval = _ri_mnl_comparison(
        ll_obs_ri, mnl.ll_obs_mnl, ll_exact, mnl.loglik_mnl, npar, mnl.n_params, M)

    ri_man = capture_manifest(; settings=Dict{String,Any}(
        "tol" => Float64(tol), "max_iter" => max_iter,
        "normalize" => String(normalize), "cov_type" => String(cov_type)))
    RILogitModel{T}(
        choices_vec, Array{T,4}(menu_attrs_w),
        base_arr_w === nothing ? nothing : Array{T,3}(base_arr_w),
        normalize, env_vec, state_vec, Matrix{T}(priors_mat_w),
        Vector{T}(beta_hat), T(omega_hat), Matrix{T}(vcov_mat), solutions,
        T(ll_exact), T(mnl.loglik_mnl), T(lr_stat), T(lr_pval),
        T(aic_val), T(bic_val), T(pseudo_r2), cov_type, vn,
        res_opt.converged, res_opt.iterations, N, ri_man
    )
end

# 3D base_payoff-only convenience methods (K = 0)
function estimate_ri_logit(choices::AbstractVector{<:Integer},
                           base_payoff::AbstractArray{<:Real,3},
                           env_id::AbstractVector{<:Integer};
                           kwargs...)
    J, S, M = size(base_payoff)
    Tf = float(eltype(base_payoff))
    Tf <: AbstractFloat || (Tf = Float64)
    menu_zero = zeros(Tf, J, S, 0, M)
    estimate_ri_logit(choices, menu_zero, env_id;
                      base_payoff=base_payoff, normalize=:none, kwargs...)
end

function estimate_ri_logit(choices::AbstractVector{<:Integer},
                           base_payoff::AbstractArray{<:Real,3};
                           kwargs...)
    M = size(base_payoff, 3)
    M == 1 || throw(ArgumentError("env_id must be provided when base_payoff has M=$M > 1 environments"))
    estimate_ri_logit(choices, base_payoff, ones(Int, length(choices)); kwargs...)
end

# =============================================================================
# StatsAPI Interface
# =============================================================================

StatsAPI.coef(m::RILogitModel) = vcat(m.beta, m.omega)
StatsAPI.coefnames(m::RILogitModel) = vcat(copy(m.varnames), ["omega"])
StatsAPI.vcov(m::RILogitModel) = copy(m.vcov_mat)
StatsAPI.stderror(m::RILogitModel{T}) where {T} = sqrt.(max.(diag(m.vcov_mat), zero(T)))
StatsAPI.loglikelihood(m::RILogitModel) = m.loglik
StatsAPI.nobs(m::RILogitModel) = m.n_obs
StatsAPI.dof(m::RILogitModel) = m.normalize === :none ? length(m.beta) + 1 : length(m.beta)
StatsAPI.dof_residual(m::RILogitModel) = m.n_obs - dof(m)
StatsAPI.aic(m::RILogitModel) = m.aic
StatsAPI.bic(m::RILogitModel) = m.bic
StatsAPI.r2(m::RILogitModel) = m.pseudo_r2
StatsAPI.islinear(::RILogitModel) = false

function StatsAPI.confint(m::RILogitModel{T}; level::Real=DEFAULT_CI_MICRO) where {T}
    lv = _validate_conf_level(level)
    se = stderror(m)
    theta = coef(m)
    crit = T(_conf_z(lv))
    hcat(theta .- crit .* se, theta .+ crit .* se)
end

"""
    StatsAPI.fitted(m::RILogitModel{T}) -> Matrix{T}

Return the `N × J` matrix of fitted choice probabilities (`P(j | s_i)` when
`state_id` was observed, or `P(j)` otherwise).
"""
function StatsAPI.fitted(m::RILogitModel{T}) where {T}
    N = m.n_obs
    J = size(m.menu_attributes, 1)
    P = Matrix{T}(undef, N, J)
    if m.state_id !== nothing
        @inbounds for i in 1:N
            sol = m.solutions[m.env_id[i]]
            s = m.state_id[i]
            for j in 1:J
                P[i, j] = sol.cond_probs[j, s]
            end
        end
    else
        @inbounds for i in 1:N
            sol = m.solutions[m.env_id[i]]
            for j in 1:J
                P[i, j] = sol.uncond_probs[j]
            end
        end
    end
    P
end

"""
    StatsAPI.residuals(m::RILogitModel{T}; kind::Symbol=:response) -> Matrix{T}

Return the `N × J` matrix of response residuals `1{choice == j} - P_ij` for
`RILogitModel` (with rows summing to zero).
"""
function StatsAPI.residuals(m::RILogitModel{T}; kind::Symbol=:response) where {T}
    kind === :response ||
        throw(ArgumentError("kind must be :response for RILogitModel; got :$kind"))
    P = StatsAPI.fitted(m)
    N, J = size(P)
    R = -copy(P)
    @inbounds for i in 1:N
        R[i, m.choices[i]] += one(T)
    end
    return R
end

"""
    StatsAPI.predict(m::RILogitModel{T}; kind=:auto) -> Matrix{T}

Return the `N × J` matrix of predicted choice probabilities.
"""
function StatsAPI.predict(m::RILogitModel{T}; kind::Symbol=:auto) where {T}
    kind in (:auto, :conditional, :unconditional) ||
        throw(ArgumentError("kind must be :auto, :conditional, or :unconditional; got :$kind"))
    if kind === :auto
        return fitted(m)
    elseif kind === :conditional
        m.state_id === nothing && throw(ArgumentError("Conditional prediction requires state_id !== nothing"))
        return fitted(m)
    else
        N = m.n_obs
        J = size(m.menu_attributes, 1)
        P = Matrix{T}(undef, N, J)
        @inbounds for i in 1:N
            sol = m.solutions[m.env_id[i]]
            for j in 1:J
                P[i, j] = sol.uncond_probs[j]
            end
        end
        return P
    end
end

"""
    StatsAPI.predict(m::RILogitModel{T}, menu_attrs_new::AbstractArray{<:Real,4},
                     env_id_new::AbstractVector{<:Integer};
                     state_id=nothing, priors=nothing, base_payoff=nothing) -> Matrix{T}

Predict `N_new × J` choice probabilities for out-of-sample environments.
"""
function StatsAPI.predict(m::RILogitModel{T},
                          menu_attrs_new::AbstractArray{<:Real,4},
                          env_id_new::AbstractVector{<:Integer};
                          state_id::Union{Nothing,AbstractVector{<:Integer}}=nothing,
                          priors::Union{Nothing,AbstractMatrix}=nothing,
                          base_payoff::Union{Nothing,AbstractArray{<:Real,3}}=nothing) where {T}
    J, S, K, M_new = size(menu_attrs_new)
    K == length(m.beta) || throw(ArgumentError("Expected K=$(length(m.beta)) attributes, got $K"))
    N_new = length(env_id_new)
    all(e -> 1 <= e <= M_new, env_id_new) || throw(ArgumentError("env_id_new must be in 1:$M_new"))
    if state_id !== nothing
        length(state_id) == N_new || throw(ArgumentError("state_id must have length $N_new"))
        all(s -> 1 <= s <= S, state_id) || throw(ArgumentError("state_id must be in 1:$S"))
    end
    priors_new = priors === nothing ? fill(one(T) / T(S), S, M_new) : Matrix{T}(priors)
    size(priors_new) == (S, M_new) || throw(ArgumentError("priors must have size ($S, $M_new)"))
    base_new = base_payoff === nothing ? nothing : Array{T,3}(base_payoff)
    if base_new !== nothing
        size(base_new) == (J, S, M_new) || throw(ArgumentError("base_payoff must have size ($J, $S, $M_new)"))
    end

    sols = Vector{RIDiscreteChoiceSolution{T}}(undef, M_new)
    attrs = Array{T,4}(menu_attrs_new)
    for m_idx in 1:M_new
        U_m = K > 0 ? reshape(reshape(attrs[:, :, :, m_idx], J * S, K) * m.beta, J, S) : zeros(T, J, S)
        if base_new !== nothing
            U_m .+= @view(base_new[:, :, m_idx])
        end
        sols[m_idx] = solve_ri_discrete(U_m, @view(priors_new[:, m_idx]); omega=m.omega)
    end

    P = Matrix{T}(undef, N_new, J)
    @inbounds for i in 1:N_new
        sol = sols[env_id_new[i]]
        if state_id !== nothing
            s = state_id[i]
            for j in 1:J
                P[i, j] = sol.cond_probs[j, s]
            end
        else
            for j in 1:J
                P[i, j] = sol.uncond_probs[j]
            end
        end
    end
    P
end

"""
    StatsAPI.predict(m::RILogitModel{T}, menu_attrs_new::AbstractArray{<:Real,3};
                     mu=nothing, base_payoff=nothing, kind=:conditional)

Predict choice probabilities for a single new `J × S × K` market.
"""
function StatsAPI.predict(m::RILogitModel{T},
                          menu_attrs_new::AbstractArray{<:Real,3};
                          mu::Union{Nothing,AbstractVector}=nothing,
                          base_payoff::Union{Nothing,AbstractMatrix}=nothing,
                          kind::Symbol=:conditional) where {T}
    J, S, K = size(menu_attrs_new)
    K == length(m.beta) || throw(ArgumentError("Expected K=$(length(m.beta)) attributes, got $K"))
    kind in (:conditional, :unconditional) ||
        throw(ArgumentError("kind must be :conditional or :unconditional; got :$kind"))
    mu_vec = mu === nothing ? fill(one(T) / T(S), S) : Vector{T}(mu)
    U_m = K > 0 ? reshape(reshape(Array{T,3}(menu_attrs_new), J * S, K) * m.beta, J, S) : zeros(T, J, S)
    if base_payoff !== nothing
        size(base_payoff) == (J, S) || throw(ArgumentError("base_payoff must have size ($J, $S)"))
        U_m .+= Matrix{T}(base_payoff)
    end
    sol = solve_ri_discrete(U_m, mu_vec; omega=m.omega)
    kind === :conditional ? sol.cond_probs : sol.uncond_probs
end

# =============================================================================
# Display & Report
# =============================================================================

function Base.show(io::IO, sol::RIDiscreteChoiceSolution{T}) where {T}
    J, S = size(sol.payoffs)
    cset_str = isempty(sol.consideration_set) ? "∅" : "{" * join(sol.consideration_set, ", ") * "}"
    spec = Any[
        "Alternatives (J)"   J;
        "States (S)"         S;
        "Shadow cost ω"      _fmt(sol.omega);
        "Consideration set"  cset_str;
        "Expected utility"   _fmt(sol.expected_utility);
        "Mutual info (bits)" _fmt(sol.mutual_info_bits);
        "Mutual info (nats)" _fmt(sol.mutual_info_nats);
        "Net welfare"        _fmt(sol.net_welfare);
        "Converged"          _yesno(sol.converged);
        "Iterations"         sol.iterations
    ]
    _pretty_table(io, spec;
        title="Rational Inattention Discrete-Choice Solution",
        column_labels=["Quantity", "Value"],
        alignment=[:l, :r],
    )

    alt_data = Matrix{Any}(undef, J, 4)
    cset = Set(sol.consideration_set)
    for j in 1:J
        alt_data[j, 1] = "Alt $j"
        alt_data[j, 2] = _fmt(sol.uncond_probs[j])
        alt_data[j, 3] = _fmt(sol.kkt_multipliers[j])
        alt_data[j, 4] = (j in cset) ? "Yes" : "No"
    end
    _pretty_table(io, alt_data;
        title="Choice Probabilities & KKT Certificate",
        column_labels=["Alternative", "Uncond. P(j)", "KKT ζ_j", "Active"],
        alignment=[:l, :r, :r, :c],
    )
end

report(sol::RIDiscreteChoiceSolution) = show(stdout, sol)
report(io::IO, sol::RIDiscreteChoiceSolution) = show(io, sol)

function Base.show(io::IO, d::RIIIADiagnostic{T}) where {T}
    J = size(d.base_solution.payoffs, 1)
    spec = Any[
        "Base alternatives"       J;
        "Base consideration set"  "{" * join(d.base_solution.consideration_set, ", ") * "}";
        "Exp. consideration set"  "{" * join(d.expanded_solution.consideration_set, ", ") * "}";
        "Max uncond. odds shift"  _fmt(maximum(d.uncond_odds_ratio_shift));
        "Max cond. odds shift"    _fmt(d.cond_odds_ratio_max_diff);
        "Max IIA violation"       _fmt(d.max_iia_violation)
    ]
    _pretty_table(io, spec;
        title="Rational Inattention IIA Breakdown Diagnostic",
        column_labels=["Diagnostic", "Value"],
        alignment=[:l, :r],
    )
    labels = ["Alt $j" for j in 1:J]
    _matrix_table(io, d.uncond_odds_ratio_shift, "Unconditional Odds-Ratio Relative Shift";
                  row_labels=labels, col_labels=labels)
end

report(d::RIIIADiagnostic) = show(stdout, d)
report(io::IO, d::RIIIADiagnostic) = show(io, d)

function Base.show(io::IO, m::RILogitModel{T}; conf_level::Real=default_ci_level(m)) where {T}
    lv = _validate_conf_level(conf_level)
    J, S, K, M = size(m.menu_attributes)
    spec = Any[
        "Model"              "Rational Inattention Logit";
        "Observations"       m.n_obs;
        "Environments (M)"   M;
        "Alternatives (J)"   J;
        "States (S)"         S;
        "State observed"     _yesno(m.state_id !== nothing);
        "Baseline payoff"    _yesno(m.base_payoff !== nothing);
        "Normalization"      string(m.normalize);
        "Covariates (K)"     K;
        "Free parameters"    dof(m);
        "Attention cost ω"   _fmt(m.omega);
        "Log-lik."           _fmt(m.loglik; digits=2);
        "MNL benchmark LL"   _fmt(m.loglik_mnl; digits=2);
        (M == 1 ? "LR vs MNL (nested)" : "Vuong Z vs MNL") _fmt(m.lr_vs_mnl; digits=2);
        (M == 1 ? "LR vs MNL p-val" : "Vuong p-val")       _format_pvalue(m.lr_pval);
        "Pseudo R-sq."       _fmt(m.pseudo_r2);
        "AIC"                _fmt(m.aic; digits=2);
        "BIC"                _fmt(m.bic; digits=2);
        "Cov. type"          _label(m.cov_type);
        "Converged"          _yesno(m.converged);
        "Iterations"         m.iterations
    ]
    _pretty_table(io, spec;
        title="Rational Inattention Discrete-Choice Logit",
        column_labels=["Specification", ""],
        alignment=[:l, :r],
    )

    pnames = StatsAPI.coefnames(m)
    _coef_table(io, "Parameters (Preferences & Attention Cost)",
                pnames, coef(m), stderror(m); dist=:z, level=lv)
    _degenerate_fit_banner(io, coef(m))
    _sig_legend(io)
    _manifest_footer(io, m.manifest)
end

report(m::RILogitModel; conf_level::Real=default_ci_level(m), repro::Bool=false) =
    report(stdout, m; conf_level=conf_level, repro=repro)
report(io::IO, m::RILogitModel; conf_level::Real=default_ci_level(m), repro::Bool=false) =
    (show(IOContext(io, :repro => repro), m; conf_level=conf_level); nothing)
