# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
VECM Granger causality tests: short-run, long-run, and strong (joint).
"""


"""
    test_granger(vecm::VECMModel, cause, effect) -> VECMGrangerResult

Test Granger causality from variable `cause` to variable `effect` in a VECM
(Toda & Phillips 1993; Lütkepohl 2005 §7.6.3).

Three tests are computed:
1. **Short-run**: Wald test on `Γᵢ[effect, cause] = 0` (`i = 1, …, p - 1`) in the `effect` equation
2. **Long-run**: Delta-method Wald test on `Π[effect, cause] = α[effect, :]' * β[cause, :] = 0`
   incorporating both `Var(α)` and Johansen `Var(β)` (so variables excluded from the cointegrating
   vector do not produce spurious long-run causality)
3. **Strong**: Joint Wald test of both short-run and long-run channels (`df = short_run_df + long_run_df`)

# Arguments
- `vecm`: Estimated `VECMModel`
- `cause`: Index of the causing variable
- `effect`: Index of the effect variable

# Returns
`VECMGrangerResult` with test statistics, p-values, and degrees of freedom.
"""
function test_granger(vecm::VECMModel{T}, cause::Int, effect::Int) where {T}
    n = nvars(vecm)
    r = vecm.rank
    p = vecm.p

    (1 <= cause <= n) || throw(ArgumentError("cause must be in 1:$n"))
    (1 <= effect <= n) || throw(ArgumentError("effect must be in 1:$n"))
    cause == effect && throw(ArgumentError("cause and effect must be different variables"))

    T_eff = effective_nobs(vecm)
    case, _ = _parse_deterministic(vecm.deterministic)
    # Match Johansen (1995) Cases 1-5: Case 2 restricts constant inside ECM, Case 4 restricts trend inside ECM.
    has_const = case ∈ (3, 4, 5)
    has_trend = case == 5
    n_gamma = p - 1

    # Reconstruct full per-equation RHS design matrix matching all 5 deterministic cases:
    # RHS layout: [ecm (r cols) | dY_lag1 (n cols) | ... | dY_lag_{p-1} | const? | trend?]
    dY = diff(vecm.Y; dims=1)
    Y_lag = vecm.Y[p:(end - 1), :]
    dY_lags = n_gamma > 0 ?
        hcat([dY[(p - j):(end - j), :] for j in 1:n_gamma]...) :
        Matrix{T}(undef, T_eff, 0)
    ecm = if r > 0
        ecm_raw = Y_lag * vecm.beta
        if case == 2
            rho = vecm.alpha \ vecm.mu
            ecm_raw = ecm_raw .+ transpose(rho)
        elseif case == 4
            tau_c = vecm.alpha \ vecm.trend
            ecm_raw = ecm_raw .+ T.(1:T_eff) * transpose(tau_c)
        end
        ecm_raw
    else
        Matrix{T}(undef, T_eff, 0)
    end

    RHS = ecm
    if size(dY_lags, 2) > 0
        RHS = size(RHS, 2) > 0 ? hcat(RHS, dY_lags) : dY_lags
    end
    if has_const
        RHS = size(RHS, 2) > 0 ? hcat(RHS, ones(T, T_eff)) : ones(T, T_eff, 1)
    end
    if has_trend
        RHS = size(RHS, 2) > 0 ? hcat(RHS, T.(1:T_eff)) : reshape(T.(1:T_eff), :, 1)
    end

    k_rhs = size(RHS, 2)
    dof_res = T_eff > k_rhs ? T_eff - k_rhs : T_eff
    u_e = @view vecm.U[:, effect]
    sigma_ee = dot(u_e, u_e) / T(dof_res)
    RtR_inv = k_rhs > 0 ? Matrix{T}(robust_inv(RHS' * RHS; silent=true)) : zeros(T, 0, 0)

    # === Short-run test: H₀: Γᵢ[effect, cause] = 0 for i = 1, ..., p - 1 ===
    gamma_indices = Int[r + (i - 1) * n + cause for i in 1:n_gamma]
    gamma_vals = T[vecm.Gamma[i][effect, cause] for i in 1:n_gamma]
    if n_gamma > 0
        V_gamma = sigma_ee * RtR_inv[gamma_indices, gamma_indices]
        short_run_stat = max(T(gamma_vals' * robust_inv(V_gamma; silent=true) * gamma_vals), zero(T))
        short_run_df = n_gamma
        short_run_pvalue = T(ccdf(Chisq(short_run_df), Float64(short_run_stat)))
    else
        short_run_stat = zero(T)
        short_run_pvalue = one(T)
        short_run_df = 0
    end

    # === Long-run test: H₀: Π[effect, cause] = α[effect, :]' * β[cause, :] = 0 ===
    alpha_indices = collect(1:r)
    beta_cause = r > 0 ? Vector{T}(vecm.beta[cause, :]) : T[]
    alpha_eff = r > 0 ? Vector{T}(vecm.alpha[effect, :]) : T[]
    pi_ec = r > 0 ? dot(alpha_eff, beta_cause) : zero(T)
    var_pi_beta = zero(T)

    if r > 0
        V_alpha = sigma_ee * RtR_inv[alpha_indices, alpha_indices]
        var_pi_alpha = max(T(beta_cause' * V_alpha * beta_cause), zero(T))

        # Johansen (1995, Thm. 13.7) / Lütkepohl (2005, Prop. 7.3) asymptotic variance of β_cause:
        # choose r linearly independent pivot rows excluding `cause` so row `cause` is free
        # (making the test invariant to variable ordering and exact when β[cause, :] = 0).
        if r < n
            other_rows = [k for k in 1:n if k != cause]
            B_other = Matrix{T}(vecm.beta[other_rows, :])
            F_qr = qr(Matrix{T}(B_other'), ColumnNorm())
            piv_local = sort(F_qr.p[1:r])
            piv_rows = other_rows[piv_local]
            B_piv = Matrix{T}(vecm.beta[piv_rows, :])
            sv_piv = svdvals(B_piv)
            if !isempty(sv_piv) && sv_piv[end] > T(1e-10) * max(sv_piv[1], one(T))
                mom = _johansen_moments(vecm)
                n_r1 = size(mom.R1, 2)
                free_rows = [k for k in 1:n_r1 if !(k in piv_rows)]
                pos_cause = findfirst(==(cause), free_rows)
                if pos_cause !== nothing
                    R1_free = @view mom.R1[:, free_rows]
                    G_free_inv = Matrix{T}(robust_inv(Matrix{T}(R1_free' * R1_free); silent=true))
                    v_cause_scale = max(G_free_inv[pos_cause, pos_cause], zero(T))
                    # α_eff' (α' Σ⁻¹ α)⁻¹ α_eff is invariant to any nonsingular normalization of (α, β)
                    Sigma_inv = Matrix{T}(robust_inv(vecm.Sigma; silent=true))
                    aSa = Matrix{T}(vecm.alpha' * Sigma_inv * vecm.alpha)
                    sv_a = svdvals(aSa)
                    if !isempty(sv_a) && sv_a[end] > T(1e-12) * max(sv_a[1], one(T))
                        aSa_inv = Matrix{T}(robust_inv(aSa; silent=true))
                        var_pi_beta = max(v_cause_scale * T(alpha_eff' * aSa_inv * alpha_eff), zero(T))
                    end
                end
            end
        end

        var_pi = var_pi_alpha + var_pi_beta
        long_run_df = 1
        if var_pi > eps(T)
            long_run_stat = max((pi_ec^2) / var_pi, zero(T))
            long_run_pvalue = T(ccdf(Chisq(long_run_df), Float64(long_run_stat)))
        else
            long_run_stat = zero(T)
            long_run_pvalue = one(T)
        end
    else
        long_run_stat = zero(T)
        long_run_pvalue = one(T)
        long_run_df = 0
    end

    # === Strong test: joint H₀: Π[effect, cause] = 0 and Γᵢ[effect, cause] = 0 ===
    strong_df = short_run_df + long_run_df
    if strong_df > 0
        if n_gamma > 0 && r > 0
            all_vals = vcat(T[pi_ec], gamma_vals)
            V_ag = sigma_ee * (beta_cause' * RtR_inv[alpha_indices, gamma_indices])  # 1 × n_gamma
            V_gg = sigma_ee * RtR_inv[gamma_indices, gamma_indices]
            V_strong = Matrix{T}(undef, strong_df, strong_df)
            V_strong[1, 1] = max(T(beta_cause' * (sigma_ee * RtR_inv[alpha_indices, alpha_indices]) * beta_cause), zero(T)) + var_pi_beta
            V_strong[1, 2:end] = vec(V_ag)
            V_strong[2:end, 1] = vec(V_ag)
            V_strong[2:end, 2:end] = V_gg
            V_strong = T(0.5) * (V_strong + V_strong')
            strong_stat = max(T(all_vals' * robust_inv(V_strong; silent=true) * all_vals), zero(T))
        else
            strong_stat = short_run_stat + long_run_stat
        end
        strong_pvalue = T(ccdf(Chisq(strong_df), Float64(strong_stat)))
    else
        strong_stat = zero(T)
        strong_pvalue = one(T)
    end

    VECMGrangerResult{T}(
        short_run_stat, short_run_pvalue, short_run_df,
        long_run_stat, long_run_pvalue, long_run_df,
        strong_stat, strong_pvalue, strong_df,
        cause, effect
    )
end
