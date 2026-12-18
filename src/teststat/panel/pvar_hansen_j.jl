# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Hansen (1982) J-test for overidentifying restrictions in Panel VAR.
"""

"""
    test_hansen_j(model::PVARModel{T}) -> PVARTestResult{T}

Hansen (1982) J-test for overidentifying restrictions.

Estimation is equation-by-equation GMM with a shared instrument matrix `Z`
(`n_instruments` columns). For each equation the Hansen statistic is

    J_eq = N · ḡ' W_opt ḡ,   ḡ = N⁻¹ Σ_i Z_i' e_{i,eq},   W_opt = (N⁻¹ Σ_i g_i g_i')⁻¹

Under the null and treating residual cross-equation correlation as negligible
(the equation-by-equation weighting already ignores it), the sum

    J = Σ_eq J_eq  ~  χ²(m · (n_instruments − K))

where `K` is the per-equation parameter count and `m` is the number of
equations. This matches the standard single-equation (`m = 1`) dynamic-panel
GMM J-test (`df = n_instruments − K`) and extends it to multi-equation PVAR under
equation-independence. The reported `n_instruments` and `n_params` fields are
both **system** counts (`m · q` and `m · K`), so `df == n_instruments − n_params`.

!!! warning "Multi-equation reference distribution"
    For `m > 1` the χ²(m(q − K)) reference treats the per-equation J statistics as
    independent. Residuals are correlated across equations in almost any PVAR, and
    that correlation makes `Σ_eq J_eq` more variable than a χ² with `m(q − K)` df:
    the test **over-rejects** instrument validity. Read a rejection with `m > 1` as
    suggestive, or test one equation at a time.

H0: All moment conditions are valid.
H1: Some moment conditions are invalid.

# Examples
```julia
j = test_hansen_j(model)
j.pvalue > 0.05  # fail to reject → instruments valid
```
"""
function test_hansen_j(model::PVARModel{T}) where {T}
    model.method == :fe_ols && throw(ArgumentError("Hansen J-test not applicable to FE-OLS"))
    if model.steps == :one_step
        @warn "test_hansen_j(::PVARModel): evaluating Hansen J on one-step GMM residuals is not asymptotically χ² under heteroskedasticity or autocorrelation; re-estimate with steps=:two_step or steps=:m_step."
    end

    N = model.n_groups
    m_dim = model.m
    K = size(model.Phi, 2)
    n_inst = model.n_instruments

    # Compute J-statistic per equation using stored per-equation two-step/iterated
    # centered first-step optimal weighting (or centered residual moment covariance
    # fallback for one-step / legacy models), avoiding the uncentered Sherman–Morrison
    # J <= N cap. When S_c is full-rank (n_inst < n_valid), apply exact finite-sample
    # Hotelling/Wishart degrees-of-freedom scaling ((N - d_eq) / (N - 1)) and F-reference
    # calibration so empirical null size matches nominal levels at moderate q / N while
    # remaining linear and unconstrained above N under H1.
    J_total = zero(T)
    n_eq_valid = 0
    d_eq = max(n_inst - K, 0)
    n_valid_min = typemax(Int)
    use_hotelling_f = d_eq > 0
    has_stored_W = model.steps != :one_step && length(model.weighting_matrices) >= m_dim

    for eq in 1:m_dim
        g_cols = Vector{Vector{T}}()
        for g in 1:N
            Z_g = model.instruments[g]
            E_g = model.residuals_transformed[g]
            if size(E_g, 2) >= eq && size(Z_g, 1) == size(E_g, 1) && size(Z_g, 2) == n_inst
                push!(g_cols, Z_g' * E_g[:, eq])
            end
        end
        n_valid = length(g_cols)
        n_valid == 0 && continue
        n_valid_min = min(n_valid_min, n_valid)

        g_mat = reduce(hcat, g_cols)
        g_bar = vec(mean(g_mat; dims=2))

        W_opt = if has_stored_W && size(model.weighting_matrices[eq]) == (n_inst, n_inst)
            model.weighting_matrices[eq]
        else
            G_c = g_mat .- g_bar
            D_e = (G_c * G_c') / T(max(n_valid - 1, 1))
            D_sym = (D_e + D_e') / 2
            if n_inst >= n_valid
                D_sym = D_sym + Diagonal(max.(diag(D_sym), eps(T)))
            end
            Matrix{T}(robust_inv(Hermitian(D_sym); silent=true))
        end

        J_raw = max(n_valid * (g_bar' * W_opt * g_bar), zero(T))
        if d_eq > 0 && n_inst < n_valid
            J_eq = T(n_valid - n_inst) / T(n_valid - 1) * J_raw
        else
            use_hotelling_f = false
            J_eq = J_raw
        end
        J_total += J_eq
        n_eq_valid += 1
    end

    # System overidentification: sum of equation J-statistics under independence.
    # df = m * (n_instruments − K_per_eq). Matches xtabond2 when m = 1. Both reported
    # counts are system-wide so that df == n_instruments − n_params (#552).
    n_eq = max(n_eq_valid, 1)
    n_inst_system = n_inst * n_eq
    n_params_system = K * n_eq
    df = max(n_eq_valid * (n_inst - K), 0)

    pval = if df > 0
        if use_hotelling_f && n_eq_valid > 0 && n_valid_min > n_inst
            # All m equations share the same N cross-sectional clusters, so the Wishart
            # denominator df is (N - n_inst) (exact Hotelling F for m = 1, cluster-df F
            # converging to χ²(df) as N -> ∞ for m >= 1).
            df_denom = n_valid_min - n_inst
            T(ccdf(FDist(df, df_denom), J_total / T(df)))
        else
            T(ccdf(Chisq(df), J_total))
        end
    else
        one(T)
    end

    PVARTestResult{T}("Hansen J-test", J_total, pval, df, n_inst_system, n_params_system)
end
