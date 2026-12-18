# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Wave 3 (#1110) 6-pillar audit tests: VAR, QVAR, VECM, PVAR/Hansen-J, and Local Projections.

using Test, MacroEconometricModels, Random, LinearAlgebra, Statistics, Distributions, DataFrames

@testset "AUD-W3 (#1110): VAR, QVAR, VECM, PVAR & LP Correctness" begin

    # =========================================================================
    # F1 & F5: Zero-draw ConvergenceError on stationary_only forecast & IRF
    # =========================================================================
    @testset "F1 & F5: explosive VAR stationary_only=true throws ConvergenceError" begin
        rng = Xoshiro(31101)
        # Mildly explosive 2-var VAR(1) with spectral radius 1.25 (all draws explosive)
        T_exp = 60
        Y_exp = zeros(T_exp, 2)
        A_exp = [1.25 0.0; 0.0 1.20]
        Y_exp[1, :] = [1.0, -1.0]
        for t in 2:T_exp
            Y_exp[t, :] = A_exp * Y_exp[t - 1, :] + 0.05 * randn(rng, 2)
        end
        m_exp = estimate_var(Y_exp, 1; check_stability=false)
        @test !is_stationary(m_exp)

        # forecast(::VARModel; stationary_only=true) must throw ConvergenceError, never read undef
        @test_throws ConvergenceError forecast(
            m_exp, 6; ci_method=:bootstrap, n_boot=8, stationary_only=true, rng=Xoshiro(31102))

        # irf(::VARModel; stationary_only=true) must throw ConvergenceError for both :bootstrap and :theoretical
        @test_throws ConvergenceError irf(
            m_exp, 6; ci_method=:bootstrap, n_boot=8, stationary_only=true, rng=Xoshiro(31103))
        @test_throws ConvergenceError irf(
            m_exp, 6; ci_method=:theoretical, n_boot=8, stationary_only=true, rng=Xoshiro(31104))
    end

    # =========================================================================
    # G1: Underdetermined VAR & lag selection
    # =========================================================================
    @testset "G1: underdetermined VAR rejected and select_lag_order caps feasible lags" begin
        rng = Xoshiro(31105)
        Y_short = randn(rng, 10, 3)
        # T_obs=10, n=3, p=5 => T_eff=5 <= 1 + 3*5 = 16 -> ArgumentError up front
        @test_throws ArgumentError estimate_var(Y_short, 5)
        # T_obs=10, n=3, p=2 => T_eff=8 > 1 + 3*2 = 7 -> succeeds and confint is finite
        m_ok = estimate_var(Y_short, 2; check_stability=false)
        @test m_ok isa VARModel{Float64}
        ci_ok = confint(m_ok)
        @test all(isfinite, ci_ok)

        # select_lag_order caps max_p at feasible fld(T_obs - 2, n + 1) instead of overfitting
        d = dgp_var(Xoshiro(31106); A=[0.5 0.1; 0.0 0.4], B0=Matrix{Float64}(I, 2, 2), T=25)
        p_sel = select_lag_order(d.Y, 15; criterion=:bic)
        @test 1 <= p_sel <= fld(25 - 2, 2 + 1)
        @test estimate_var(d.Y, p_sel; check_stability=false) isa VARModel{Float64}
    end

    # =========================================================================
    # G1, D3, A22 & H2: VECM underdetermined guard, exact dof/ICs, to_var trend, SVEC seed
    # =========================================================================
    @testset "G1 & D3: VECM underdetermined guard and exact Johansen Case 1..5 dof/ICs" begin
        rng = Xoshiro(31107)
        # Underdetermined VECM must throw ArgumentError
        Y_tiny = randn(rng, 10, 3)
        @test_throws ArgumentError estimate_vecm(Y_tiny, 4; rank=1)

        # Exact parameter counts across all 5 Johansen cases for r = 0, 1, 2
        d = dgp_vecm(Xoshiro(31108); T=200)
        n = size(d.Y, 2)
        p = 2
        T_eff = size(d.Y, 1) - p
        det_specs = (
            (:none,                  r -> 0),
            (:constant,              r -> r),
            (:unrestricted_constant, r -> n),
            (:trend,                 r -> n + r),
            (:unrestricted_trend,    r -> 2 * n),
        )
        for (det, kdet_fn) in det_specs
            for r in 0:2
                m = estimate_vecm(d.Y, p; rank=r, deterministic=det)
                k_expected = (2 * n * r - r^2) + n^2 * (p - 1) + kdet_fn(r)
                @test dof(m) == k_expected
                ld = logdet(m.Sigma)
                @test m.aic ≈ ld + 2 * k_expected / T_eff atol=1e-10
                @test m.bic ≈ ld + k_expected * log(T_eff) / T_eff atol=1e-10
                @test m.hqic ≈ ld + 2 * k_expected * log(log(T_eff)) / T_eff atol=1e-10
            end
        end

        # A22: to_var(vecm) warns when linear trend is non-zero
        m_trend = estimate_vecm(d.Y, 2; rank=1, deterministic=:unrestricted_trend)
        @test any(!iszero, m_trend.trend)
        v_trend = @test_logs (:warn, r"trend") to_var(m_trend)
        @test v_trend isa VARModel{Float64}

        # H2: irf(vecm; method=:svec, seed=...) is bit-for-bit reproducible
        m_c = estimate_vecm(d.Y, 2; rank=1, deterministic=:constant)
        n_v = nvars(m_c)
        B_pat = fill(NaN, n_v, n_v)
        B_pat[1, 2] = 0.0
        ir1 = irf(m_c, 8; method=:svec, short_run_zeros=B_pat, n_starts=2, seed=42)
        ir2 = irf(m_c, 8; method=:svec, short_run_zeros=B_pat, n_starts=2, seed=42)
        @test ir1.values == ir2.values
        @test_throws ArgumentError irf(m_c, 8; method=:svec, short_run_zeros=B_pat, bogus_kw=1)
    end

    # =========================================================================
    # A21, D4, G4 & I8: PVAR Hansen-J unconstrained above N, common-sample lags, guards
    # =========================================================================
    @testset "A21 & D4: PVAR Hansen-J (unconstrained above N + χ² null size) & common-sample lags" begin
        # 1. q >= N with invalid lag-1 Arellano-Bond moments must NOT be capped at J <= N
        rng = Xoshiro(31109)
        N_sm, T_sm = 12, 16
        d_bad = dgp_panel_var(rng; A1=reshape([0.6], 1, 1), N=N_sm, T=T_sm, mu_sd=0.3,
                              Sigma=reshape([1.0], 1, 1))
        df_bad = DataFrame(y1=d_bad.Y[:, 1], id=d_bad.id, time=d_bad.time)
        pd_bad = xtset(df_bad, :id, :time)
        # Uncollapsed GMM instruments with invalid min_lag_endo=1 give q > N_sm = 12 and E[y_{t-1} Δe_t] = -σ² != 0
        m_bad = estimate_pvar(pd_bad, 1; steps=:two_step, collapse=false, min_lag_endo=1, max_lag_endo=10)
        @test m_bad.n_instruments >= N_sm
        @test length(m_bad.weighting_matrices) == m_bad.m
        hj_bad = test_hansen_j(m_bad)
        @test isfinite(hj_bad.statistic) && hj_bad.statistic > N_sm

        # 2. Well-specified 1-equation PVAR under H_0: empirical size & mean near df
        n_mc = 40
        j_stats = Float64[]
        pvals = Float64[]
        df_ref = 0
        for rep in 1:n_mc
            rng = Xoshiro(32000 + rep)
            d_ok = dgp_panel_var(rng; A1=reshape([0.5], 1, 1), N=60, T=8, mu_sd=0.8,
                                 Sigma=reshape([0.5], 1, 1))
            df_ok = DataFrame(y1=d_ok.Y[:, 1], id=d_ok.id, time=d_ok.time)
            pd_ok = xtset(df_ok, :id, :time)
            m_ok = estimate_pvar(pd_ok, 1; steps=:two_step, collapse=true, max_lag_endo=4)
            hj = test_hansen_j(m_ok)
            df_ref = hj.df
            push!(j_stats, hj.statistic)
            push!(pvals, hj.pvalue)
        end
        @test df_ref > 0
        # Under H_0, rejection rate at 5% should be well-calibrated (no catastrophic over/under-rejection)
        rej05 = mean(pvals .< 0.05)
        @test rej05 <= 0.25
        @test 0.4 * df_ref <= mean(j_stats) <= 2.2 * df_ref

        # 3. D4: select_pvar_lags evaluates all candidates on identical common sample t >= max_p + 2
        rng = Xoshiro(31110)
        d_sel = dgp_panel_var(rng; A1=[0.5 0.1; 0.0 0.4], N=25, T=12, mu_sd=0.5,
                              Sigma=Matrix(0.2 * I, 2, 2))
        df_sel = DataFrame(d_sel.Y, ["y1", "y2"])
        df_sel.id = d_sel.id
        df_sel.time = d_sel.time
        pd_sel = xtset(df_sel, :id, :time)
        sel = select_pvar_lags(pd_sel, 3; steps=:two_step)
        n_obs_vec = [m.n_obs for m in sel.models]
        @test length(unique(n_obs_vec)) == 1
        @test n_obs_vec[1] == 25 * (12 - 3 - 1)
        @test length(unique([m.n_instruments for m in sel.models])) == 1

        # 4. G4: FE-OLS and GMM input guards
        df_one = DataFrame(y1=randn(rng, 10), y2=randn(rng, 10), id=fill(1, 10), time=collect(1:10))
        pd_one = xtset(df_one, :id, :time)
        @test_throws ArgumentError estimate_pvar_feols(pd_one, 1)

        df_nan = DataFrame(y1=vcat(NaN, randn(rng, 19)), y2=randn(rng, 20),
                           id=vcat(fill(1, 10), fill(2, 10)), time=vcat(1:10, 1:10))
        pd_nan = xtset(df_nan, :id, :time)
        @test_throws ArgumentError estimate_pvar(pd_nan, 1)
        @test_throws ArgumentError estimate_pvar_feols(pd_nan, 1)

        # 5. I8: _ab_h_matrix returns SymTridiagonal without dense O(r^2) materialization
        H_ab = MacroEconometricModels._ab_h_matrix(Float64, 6)
        @test H_ab isa SymTridiagonal{Float64}
        @test size(H_ab) == (6, 6)
    end

    # =========================================================================
    # G3 & D2: Underdetermined LP guards, Propensity LP single-arm check & LP-FEVD HQIC
    # =========================================================================
    @testset "G3 & D2: LP underdetermined guards, propensity single-arm, and LP-FEVD HQIC" begin
        rng = Xoshiro(31111)
        Y_lp = dgp_var(rng; A=[0.4 0.1; 0.0 0.3], B0=Matrix{Float64}(I, 2, 2), T=16).Y

        # Underdetermined LP (T=16, lags=4, horizon=6 => T_eff=6 <= k=10)
        @test_throws SpecificationError estimate_lp(Y_lp, 1, 6; lags=4)
        @test_throws SpecificationError estimate_lp_gmm(Y_lp, 1, 6; lags=4)

        Z_iv = randn(rng, 16, 1)
        @test_throws SpecificationError estimate_lp_iv(Y_lp, 1, Z_iv, 6; lags=4)

        s_var = randn(rng, 16)
        @test_throws SpecificationError estimate_state_lp(Y_lp, 1, s_var, 6; lags=3)

        # Propensity LP: underdetermined & single-arm treatment after horizon trimming
        Y_p = dgp_var(rng; A=[0.3 0.0; 0.0 0.3], B0=Matrix{Float64}(I, 2, 2), T=40).Y
        X_cov = randn(rng, 40, 2)
        D_ok = rand(rng, 40) .> 0.5
        @test_throws SpecificationError estimate_propensity_lp(Y_p, D_ok, X_cov, 20; lags=8)
        @test_throws SpecificationError estimate_doubly_robust_lp(Y_p, D_ok, X_cov, 20; lags=8)

        # Treated observations exist ONLY in the final 4 periods; horizon=5 trims them all out!
        D_tail = vcat(falses(36), trues(4))
        @test_throws ArgumentError estimate_propensity_lp(Y_p, D_tail, X_cov, 5; lags=1)
        @test_throws ArgumentError estimate_doubly_robust_lp(Y_p, D_tail, X_cov, 5; lags=1)

        # D2: fevd(::StructuralLP; bias_correct=true) selects VAR lag via HQIC (not swallowed error)
        Y_fevd = dgp_var(Xoshiro(31112); A=[0.5 0.0; 0.4 0.5], B0=Matrix{Float64}(I, 2, 2), T=250).Y
        slp = estimate_structural_lp(Y_fevd, 4; method=:cholesky, var_lags=1, lags=2)
        fv = fevd(slp, 4; method=:r2, bias_correct=true, n_boot=15, seed=7)
        @test fv isa LPFEVD{Float64}
        @test all(isfinite, fv.bias_corrected)
        @test all(0 .<= fv.proportions .<= 1)
    end
end
