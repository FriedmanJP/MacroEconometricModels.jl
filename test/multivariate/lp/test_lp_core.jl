# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using MacroEconometricModels
using Test
using LinearAlgebra
using Statistics
using Random
using Logging

@testset "Local Projections — Core, HAC Covariance & Cumulative IRF" begin
    M = MacroEconometricModels

    # ── Shared read-only fixtures (built once; never mutated) ────────────────
    A_asym = [0.6 0.1; 0.2 0.5]
    B0_asym = [0.5 0.0; 0.2 0.4]
    Y_long = let rng = Xoshiro(1101)
        dgp_var(rng; A=A_asym, B0=B0_asym, c=[4.0, -2.5], T=1200).Y
    end
    Y_med = let rng = Xoshiro(1102)
        dgp_var(rng; A=[0.6 0.1; 0.15 0.5], B0=[1.0 0.0; 0.3 0.8], c=[5.0, -3.0], T=260).Y
    end
    Y_pers = let rng = Xoshiro(1103)
        dgp_var(rng; A=[0.85 0.0; 0.30 0.85], B0=Matrix{Float64}(I, 2, 2), T=320).Y
    end
    Y_tiny = let rng = Xoshiro(1104)
        dgp_var(rng; A=[0.5 0.1; -0.1 0.4], B0=[1.0 0.0; 0.2 0.9], T=80).Y
    end
    Y_3v = let rng = Xoshiro(1105)
        dgp_var(rng; A=[0.5 0.1 0.0; 0.1 0.4 0.1; 0.0 0.1 0.3], T=200).Y
    end

    lp_med = estimate_lp(Y_med, 1, 8; lags=2, cov_type=:newey_west)

    # =========================================================================
    # Pillar 1: Analytical / Oracle Recovery & Structural Identities
    # =========================================================================
    @testset "1. VAR = LP equivalence, rank-1 downdate & Cholesky LP" begin
        # Plagborg-Møller & Wolf (2021): LP recovers true VAR IRF even with nonzero intercept c
        m_long = estimate_lp(Y_long, 1, 8; lags=4)
        r_long = irf(m_long; conf_level=0.95)
        truth = true_var_irf(A_asym, B0_asym, 8)[:, :, 1] / B0_asym[1, 1]
        @test size(r_long.values) == (9, 2)
        @test maximum(abs, r_long.values - truth) < 0.12
        @test maximum(abs, cumsum(r_long.values; dims=1) - cumsum(truth; dims=1)) < 0.30
        @test all(r_long.ci_lower .<= r_long.values .<= r_long.ci_upper)

        # compare_var_lp aligns horizons 0..H-1 (DGP-05 #794)
        cmp = compare_var_lp(Y_long, 8; lags=4)
        @test size(cmp.var_irf) == (8, 2, 2)
        @test size(cmp.lp_irf) == (8, 2, 2)
        @test size(cmp.difference) == (8, 2, 2)
        @test maximum(abs, cmp.difference[1:5, :, :]) < 0.12

        # Gram rank-1 downdate matches direct XtX_inv to rtol=1e-10 (#210 box E)
        for h in 0:8
            Y_h, X_h, _ = M.construct_lp_matrices(Y_med, 1, h, 2; response_vars=[1, 2])
            XtX_inv_d = M.robust_inv(X_h' * X_h)
            B_d = XtX_inv_d * (X_h' * Y_h)
            U_d = Y_h - X_h * B_d
            V_d = M._lp_robust_vcov(X_h, U_d, lp_med.cov_estimator, h)
            @test isapprox(lp_med.B[h + 1], B_d; rtol=1e-10)
            @test isapprox(lp_med.vcov[h + 1], V_d; rtol=1e-10)
        end

        # estimate_lp_cholesky uses clean Y-only controls (BONUS-SL-01) and recovers B0
        chol_models = @test_logs min_level=Logging.Warn estimate_lp_cholesky(Y_3v, 8; lags=2)
        @test chol_models isa Vector{LPModel{Float64}}
        @test length(chol_models) == 3
        for m_c in chol_models
            @test size(m_c.B[1], 1) == 2 + 3 * 2
            ir_c = irf(m_c)
            @test size(ir_c.values) == (9, 3)
            @test all(isfinite, ir_c.values)
        end

        # estimate_lp_multi matches single-shock estimate_lp identically
        models_m = estimate_lp_multi(Y_3v, [1, 2], 6; lags=2)
        @test length(models_m) == 2
        @test isapprox(irf(models_m[1]).values, irf(estimate_lp(Y_3v, 1, 6; lags=2)).values; atol=1e-12)
    end

    # =========================================================================
    # MV2-H12: Cumulative LP SE with cross-horizon covariance & block-wild helper
    # =========================================================================
    @testset "2. Cumulative LP SE (MV2-H12) & dependent block-wild resampling" begin
        H_p = 8
        lp_p = estimate_lp(Y_pers, 1, H_p; lags=2, cov_type=:newey_west)
        ir_p = irf(lp_p; conf_level=0.95)
        cir_m = cumulative_irf(lp_p; conf_level=0.95)

        @test cir_m isa LPImpulseResponse{Float64}
        @test isapprox(cir_m.values, cumsum(ir_p.values; dims=1); atol=1e-12)
        @test isapprox(cir_m.se[1, :], ir_p.se[1, :]; rtol=0.15)
        @test all(cir_m.ci_lower .<= cir_m.values .<= cir_m.ci_upper)

        # Cross-horizon covariance is strongly positive for persistent AR(1):
        # true cumulative SE at h=8 must substantially exceed naive sqrt(sum(se^2))
        naive_cum_se = sqrt.(cumsum(ir_p.se .^ 2; dims=1))
        @test cir_m.se[end, 2] > 1.4 * naive_cum_se[end, 2]

        # Independent oracle: direct cumulative LHS LP regression of Σ_{s=0}^{H_p} y_{t+s}
        T_p = size(Y_pers, 1)
        t0, t1 = M.compute_horizon_bounds(T_p, H_p, 2)
        T_eff_c = t1 - t0 + 1
        y_cum = [sum(Y_pers[t + s, 2] for s in 0:H_p) for t in t0:t1]
        _, X_c, _ = M.construct_lp_matrices(Y_pers, 1, H_p, 2; response_vars=[2])
        b_c = M.robust_inv(X_c' * X_c) * (X_c' * y_cum)
        u_c = y_cum - X_c * b_c
        bw_c = max(optimal_bandwidth_andrews(u_c), H_p + 1)
        se_direct = sqrt(newey_west(X_c, u_c; bandwidth=bw_c)[2, 2])
        @test isapprox(cir_m.se[end, 2], se_direct; rtol=0.25)

        # Dependent block-wild resampler preserves MA(h) serial correlation (unlike i.i.d. wild)
        U_ma = lp_p.residuals[H_p + 1]
        rho_orig = cor(U_ma[2:end, 2], U_ma[1:(end - 1), 2])
        @test rho_orig > 0.5
        rho_bw = let rng = Xoshiro(1201)
            mean(1:30) do _
                Us = M._lp_block_wild_resample(U_ma, H_p, 0, :rademacher, rng)
                cor(Us[2:end, 2], Us[1:(end - 1), 2])
            end
        end
        rho_iid_wild = let rng = Xoshiro(1202)
            mean(1:30) do _
                Us = M._resample_residuals(U_ma, :wild, rng; wild_dist=:rademacher)
                cor(Us[2:end, 2], Us[1:(end - 1), 2])
            end
        end
        @test rho_bw > 0.5 * rho_orig
        @test abs(rho_iid_wild) < 0.15

        # Mammen weights also supported and finite
        U_mam = let rng = Xoshiro(1203)
            M._lp_block_wild_resample(U_ma, H_p, 0, :mammen, rng)
        end
        @test size(U_mam) == size(U_ma)
        @test all(isfinite, U_mam)

        # cumulative_irf(::LPModel) preserves :driscoll_kraay label (L-01)
        lp_dk = estimate_lp(Y_tiny, 1, 4; lags=1, cov_type=:driscoll_kraay, bandwidth=3)
        @test cumulative_irf(lp_dk).cov_type == :driscoll_kraay
    end

    # =========================================================================
    # Pillar 2: Scale Equivariance, Cov-Type Sensitivity & HAC/White/DK Kernels
    # =========================================================================
    @testset "3. Scale equivariance & HAC/White/Driscoll-Kraay covariance" begin
        # Uniform scaling Y -> 100Y leaves shock-to-response LP IRF and SE invariant
        lp_100 = estimate_lp(100.0 .* Y_med, 1, 8; lags=2, cov_type=:newey_west)
        @test isapprox(irf(lp_100).values, irf(lp_med).values; rtol=1e-8)
        @test isapprox(irf(lp_100).se, irf(lp_med).se; rtol=1e-6)

        # Scaling ONLY response column 2 by 10x scales IRF[:,2] and SE[:,2] by exact 10x
        Y_col = copy(Y_med)
        Y_col[:, 2] .*= 10.0
        lp_col = estimate_lp(Y_col, 1, 8; lags=2, cov_type=:newey_west)
        @test isapprox(irf(lp_col).values[:, 2], 10.0 .* irf(lp_med).values[:, 2]; rtol=1e-8)
        @test isapprox(irf(lp_col).se[:, 2], 10.0 .* irf(lp_med).se[:, 2]; rtol=1e-6)

        # Option sensitivity: NW vs White SEs differ meaningfully on persistent data
        lp_p_nw = estimate_lp(Y_pers, 1, 10; lags=2, cov_type=:newey_west)
        lp_p_wh = estimate_lp(Y_pers, 1, 10; lags=2, cov_type=:white)
        @test irf(lp_p_nw).se[end, 2] > irf(lp_p_wh).se[end, 2]
        @test !isapprox(irf(lp_p_nw).se, irf(lp_p_wh).se; rtol=1e-2)

        # Confidence level monotonicity
        r68 = irf(lp_med; conf_level=0.68)
        r90 = irf(lp_med; conf_level=0.90)
        r95 = irf(lp_med; conf_level=0.95)
        @test mean(r95.ci_upper .- r95.ci_lower) > mean(r90.ci_upper .- r90.ci_lower)
        @test mean(r90.ci_upper .- r90.ci_lower) > mean(r68.ci_upper .- r68.ci_lower)

        # Newey-West vs White, Prewhitening, HC0-HC3, lrvar/lrcov, Kernel weights
        let rng = Xoshiro(58)
            hac = dgp_hac(rng; rho=0.5, T=1500, k=1)
            V_nw = newey_west(hac.X, hac.u; bandwidth=5, kernel=:bartlett)
            V_wh = white_vcov(hac.X, hac.u)
            @test issymmetric(V_nw) && issymmetric(V_wh)
            @test isapprox(V_nw[1, 1] / V_wh[1, 1], 2.3; rtol=0.30)
            @test isapprox(V_nw[2, 2] / V_wh[2, 2], 1.0; atol=0.25)

            bw = optimal_bandwidth_andrews(hac.u)
            @test 0 <= bw < 1500

            for kern in (:bartlett, :parzen, :quadratic_spectral, :tukey_hanning)
                @test M.kernel_weight(0, 10, kern) == 1.0
            end
            @test isapprox(M.kernel_weight(5, 5, :bartlett), 1 - 5 / 6)
            @test M.kernel_weight(10, 5, :bartlett) == 0.0
            @test M.kernel_weight(15, 10, :parzen) == 0.0
        end

        let rng = Xoshiro(84848)
            hac_pw = dgp_hac(rng; rho=0.7, T=1500, k=2, x_first=true)
            V_no = newey_west(hac_pw.X, hac_pw.u; bandwidth=5, prewhiten=false)
            V_pw = newey_west(hac_pw.X, hac_pw.u; bandwidth=5, prewhiten=true)
            @test issymmetric(V_pw) && all(diag(V_pw) .>= 0)
            @test V_pw[1, 1] > V_no[1, 1]
        end

        let rng = Xoshiro(85858)
            hac_hc = dgp_hac(rng; rho=0.0, T=100, k=2, x_first=true)
            Vs = [white_vcov(hac_hc.X, hac_hc.u; variant=v) for v in (:hc0, :hc1, :hc2, :hc3)]
            for V in Vs
                @test isapprox(V, V'; atol=1e-10)
                @test all(diag(V) .>= 0)
            end
            @test tr(Vs[2]) > tr(Vs[1])
        end

        let rng = Xoshiro(80808)
            wn = randn(rng, 1500)
            @test isapprox(M.lrvar(wn; bandwidth=:andrews), var(wn); rtol=0.12)
            pers = dgp_hac(rng; rho=0.8, T=1500, k=0).u
            @test isapprox(M.lrvar(pers; bandwidth=30), 25.0; rtol=0.35)
            for kern in (:bartlett, :parzen, :quadratic_spectral)
                @test isapprox(M.lrvar(wn; bandwidth=5, kernel=kern), var(wn); rtol=0.12)
            end
            lrc = M.lrcov(randn(rng, 200, 3); bandwidth=5)
            @test isapprox(lrc, lrc'; atol=1e-10)
            @test minimum(eigvals(Symmetric(lrc))) >= -1e-10
        end

        # Driscoll-Kraay panel common-shock detection vs independent units
        let rng = Xoshiro(5005)
            T_c = 250
            X_c = hcat(ones(T_c), randn(rng, T_c, 2))
            common = 2.0 .* randn(rng, T_c)
            U_com = hcat(common .+ randn(rng, T_c), common .+ randn(rng, T_c))
            U_ind = randn(rng, T_c, 2)
            V_com = driscoll_kraay(X_c, U_com; bandwidth=5)
            V_ind = driscoll_kraay(X_c, U_ind; bandwidth=5)
            @test V_com[1, 4] > 0.005
            @test abs(V_ind[1, 4]) < 0.005
            for kern in (:bartlett, :parzen, :quadratic_spectral)
                Vk = driscoll_kraay(X_c, U_ind[:, 1]; bandwidth=5, kernel=kern)
                @test isapprox(Vk, Vk'; atol=1e-10)
                @test minimum(eigvals(Symmetric(Vk))) >= -1e-8
            end
        end
    end

    # =========================================================================
    # Pillar 3 & 5: Adversarial Corners, StatsAPI, Predict & LP Bootstrap
    # =========================================================================
    @testset "4. Adversarial corners, StatsAPI, predict & LP bootstrap" begin
        # lags=0, horizon=1, response_vars subset, integer Y promotion, near-collinear Y
        m_l0 = estimate_lp(Y_tiny, 1, 3; lags=0)
        @test size(m_l0.B[1], 1) == 2
        m_h1 = estimate_lp(Y_tiny, 1, 1; lags=2)
        @test m_h1.horizon == 1 && length(m_h1.B) == 2 && size(irf(m_h1).values) == (2, 2)
        m_sub = estimate_lp(Y_tiny, 1, 4; lags=1, response_vars=[2])
        @test size(m_sub.B[1], 2) == 1
        Y_int = let rng = Xoshiro(1401); rand(rng, 1:10, 60, 2); end
        @test eltype(estimate_lp(Y_int, 1, 3; lags=1).Y) == Float64

        Y_nc = let rng = Xoshiro(1402)
            Z = randn(rng, 160, 3)
            Z[:, 3] .= Z[:, 1] .+ 0.01 .* randn(rng, 160)
            Z
        end
        m_nc = estimate_lp(Y_nc, 1, 4; lags=2)
        @test all(isfinite, irf(m_nc).values)

        # StatsAPI & accessors + exact predict + residuals == Y_h identity
        @test coef(lp_med) == lp_med.B
        @test coef(lp_med, 0) == lp_med.B[1]
        @test residuals(lp_med) == lp_med.residuals
        @test residuals(lp_med, 0) == lp_med.residuals[1]
        @test vcov(lp_med) == lp_med.vcov
        @test vcov(lp_med, 0) == lp_med.vcov[1]
        @test nobs(lp_med) == size(Y_med, 1)
        @test nobs(lp_med, 0) == lp_med.T_eff[1]
        @test dof(lp_med) == sum(length(b) for b in lp_med.B)
        @test islinear(lp_med) == true
        @test M.nvars(lp_med) == 2 && M.nlags(lp_med) == 2
        @test M.nhorizons(lp_med) == 9 && M.nresponse(lp_med) == 2

        preds = predict(lp_med)
        @test length(preds) == 9
        for h in 0:8
            t_end = size(Y_med, 1) - h
            t_start = t_end - lp_med.T_eff[h + 1] + 1
            Y_h = M.build_response_matrix(lp_med.Y, h, t_start, t_end, lp_med.response_vars)
            @test isapprox(predict(lp_med, h) + residuals(lp_med, h), Y_h; atol=1e-10)
        end

        # LP bootstrap IRF bands (#370, T271)
        a_irf = irf(lp_med)
        for sch in (:wild, :block, :iid)
            b_irf = irf(lp_med; ci_method=:bootstrap, bootstrap=sch, n_boot=80, seed=7)
            @test b_irf.values == a_irf.values
            @test all(isfinite, b_irf.ci_lower) && all(isfinite, b_irf.ci_upper)
            @test all(b_irf.ci_lower .<= b_irf.ci_upper)
            @test b_irf.ci_lower != a_irf.ci_lower
        end
        b_rep1 = irf(lp_med; ci_method=:bootstrap, n_boot=60, seed=19)
        b_rep2 = irf(lp_med; ci_method=:bootstrap, n_boot=60, seed=19)
        @test b_rep1.ci_lower == b_rep2.ci_lower
    end

    # =========================================================================
    # Pillar 6: Option-Matrix & Error-Path Sweep
    # =========================================================================
    @testset "5. Option-matrix, registry & validation sweep" begin
        for ct in (:newey_west, :white, :driscoll_kraay)
            m = estimate_lp(Y_tiny, 1, 4; lags=1, cov_type=ct)
            r = irf(m; conf_level=0.90)
            @test all(r.ci_lower .<= r.values .<= r.ci_upper)
        end
        @test M.create_cov_estimator(:newey_west, Float64; bandwidth=4).bandwidth == 4
        @test M.create_cov_estimator(:white, Float64) isa WhiteEstimator
        @test M.create_cov_estimator(:driscoll_kraay, Float64; bandwidth=3).bandwidth == 3

        register_cov_estimator!(:newey_west_tmp, NeweyWestEstimator)
        @test haskey(M._COV_REGISTRY, :newey_west_tmp)
        delete!(M._COV_REGISTRY, :newey_west_tmp)

        @test_throws ArgumentError M.create_cov_estimator(:unknown, Float64)
        @test_throws ArgumentError M.DriscollKraayEstimator(-1)
        @test_throws ArgumentError estimate_lp(Y_tiny, 1, 0; lags=2)
        @test_throws ArgumentError estimate_lp(Y_tiny, 0, 4; lags=1)
        @test_throws ArgumentError estimate_lp(Y_tiny, 5, 4; lags=1)
        @test_throws ArgumentError estimate_lp(Y_tiny, 1, 4; lags=-1)
        @test_throws ArgumentError estimate_lp(Y_tiny, 1, 4; response_vars=[9])
        @test_throws ArgumentError estimate_lp(Y_tiny, 1, 4; cov_type=:bogus)
        @test_throws ArgumentError estimate_lp(Y_tiny, 1, 4; conf_level=1.5)
        @test_throws SpecificationError estimate_lp(Y_tiny[1:6, :], 1, 5; lags=2)
        Y_nan = copy(Y_tiny); Y_nan[5, 1] = NaN
        @test_throws DataValidationError estimate_lp(Y_nan, 1, 3; lags=1)
        @test_throws ArgumentError irf(lp_med; ci_method=:bogus)
        @test_throws ArgumentError irf(lp_med; ci_method=:bootstrap, bootstrap=:bogus, n_boot=10)
    end
end
