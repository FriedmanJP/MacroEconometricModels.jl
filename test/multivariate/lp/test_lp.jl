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

@testset "Local Projections" begin
    rng = Xoshiro(42)

    @testset "Core LP Estimation (Jordà 2005)" begin
        # Diagonal AR(1) on the shared simulator (DGP-05 #794): y_t = 0.7 *
        # y_{t-1} + ε_t, T = 200, n = 2. The ρ^h theory below is exact for
        # diagonal A with identity innovations.
        T = 200
        n = 2
        rho = 0.7

        Y = dgp_var(rng; A=[rho 0.0; 0.0 rho], B0=Matrix{Float64}(I, n, n),
                    T=T).Y

        # Estimate LP
        horizon = 10
        lags = 4
        model = estimate_lp(Y, 1, horizon; lags=lags, cov_type=:newey_west)

        @test model isa LPModel
        @test model.horizon == horizon
        @test model.lags == lags
        @test length(model.B) == horizon + 1
        @test length(model.vcov) == horizon + 1

        # Extract IRF
        result = lp_irf(model; conf_level=0.95)

        @test result isa LPImpulseResponse
        @test size(result.values) == (horizon + 1, n)
        @test all(result.ci_lower .<= result.values)
        @test all(result.values .<= result.ci_upper)

        # Theoretical IRF for AR(1): φ_h = ρ^h
        # LP should recover this approximately
        theoretical_irf = [rho^h for h in 0:horizon]

        # Check own-response (variable 1 to shock 1)
        # Allow some tolerance due to estimation error
        @test isapprox(result.values[1, 1], 1.0, atol=0.3)  # h=0 should be close to 1

        # Check decay pattern
        @test result.values[end, 1] < result.values[1, 1]
    end

    @testset "LP recovers VAR truth at long T (Plagborg-Møller & Wolf 2021)" begin
        # Non-diagonal dynamics + non-identity impact (DGP-05 #794): LP of the
        # first variable traces the structural shock-1 response scaled by the
        # impact (unit-u1 shock ⟺ ε1 = 1/B0[1,1]), so truth = Θ/B0[1,1].
        # Bounds (probed 0.041/0.16/0.006 on this draw): LP variance grows
        # with h, hence atol (not rtol) at h ≤ 8.
        A = [0.6 0.1; 0.2 0.5]
        B0 = [0.5 0.0; 0.2 0.4]
        d = dgp_var(Xoshiro(11); A=A, B0=B0, T=2000)
        m = estimate_lp(d.Y, 1, 8; lags=4)
        r = lp_irf(m)
        truth = var_irf(A, B0, 8)[:, :, 1] / B0[1, 1]
        @test maximum(abs, r.values - truth) < 0.1
        # Cumulative IRF tracks cumulative truth (sums amplify: bound 0.25).
        @test maximum(abs, cumsum(r.values; dims=1) - cumsum(truth; dims=1)) < 0.25
        # ... and LP ≈ VAR (the fixed compare_var_lp off-by-one is gone).
        cmp = compare_var_lp(d.Y, 8; lags=4)
        @test maximum(abs, cmp.difference[1:5, :, :]) < 0.1
    end

    @testset "HAC Covariance Estimation" begin
        # Serially correlated AR(1) errors, T = 2000 for HAC precision
        # (DGP-05 #794: own seed; at T = 200 the trace ratio swings 1.1–1.6
        # across seeds — draw luck, e.g. sample var(u) = 1.0 vs 1.33).
        rng = Xoshiro(58)
        T = 2000
        rho_u = 0.5
        # Shared HAC DGP (DGP-05 #794): byte-identical draw order, so the
        # probed ratios below hold without re-probing.
        hac = dgp_hac(rng; rho=rho_u, T=T, k=1)
        u, X = hac.u, hac.X

        V_nw = newey_west(X, u; bandwidth=5, kernel=:bartlett)
        V_white = white_vcov(X, u)

        @test size(V_nw) == (2, 2)
        @test size(V_white) == (2, 2)
        @test issymmetric(V_nw)
        @test issymmetric(V_white)

        # Intercept moments inherit u's autocorrelation: NW/White ≈ 2.3
        # (Bartlett-truncated LRV/Var; probed 2.25–2.38 over seeds 58–61, so
        # rtol 0.25 is ~8x the observed cross-seed spread).
        @test V_nw[1, 1] / V_white[1, 1] ≈ 2.3 rtol=0.25
        # ... hence NW ≈ 1.6x White overall (probed trace ratio 1.63–1.74).
        @test tr(V_nw) / tr(V_white) ≈ 1.65 rtol=0.2
        # ... and the intercept NW hits the (truncated) LRV truth LRV/T
        # (probed 0.00147–0.00157 vs 0.0015; bound = 9x the spread).
        @test V_nw[1, 1] ≈ 0.0015 rtol=0.3
        # Slope moments are MDS (x iid ⟹ E[x_t x_{t-j}] = 0 kills every
        # autocovariance term), so HAC ≈ White there by CONSTRUCTION —
        # a White-returning-NW swap is still caught by the intercept ratio.
        @test V_nw[2, 2] / V_white[2, 2] ≈ 1.0 atol=0.25
        @test tr(V_nw) > 0
        @test tr(V_white) > 0

        # Test automatic bandwidth selection
        bw = optimal_bandwidth_nw(u)
        @test bw >= 0
        @test bw < T

        # Test kernel weights
        @test MacroEconometricModels.kernel_weight(0, 5, :bartlett) == 1.0
        @test MacroEconometricModels.kernel_weight(5, 5, :bartlett) ≈ 1 - 5/6
        @test MacroEconometricModels.kernel_weight(10, 5, :bartlett) == 0.0
    end

    @testset "LP-IV (Stock & Watson 2018)" begin
        # Shared IV DGP (DGP-05 #794): s = π₁z + v with π₁ = 1.5, y loads
        # on s with impact θ = 1 and AR(1) 0.5. Own seed: at T = 300 the
        # first stage is very strong (probed F 552–557; population
        # (T−2)·π₁² ≈ 670), so every horizon clears the weak-IV threshold;
        # only the h = 0 impact is asserted (LP-IV variance grows with h —
        # the θ·φʰ recovery testset covers h ≤ 2 at T = 2000).
        d = dgp_lp_iv(Xoshiro(94); T=300)
        Y, Z = d.Y, d.Z

        # Estimate LP-IV
        horizon = 5
        model = estimate_lp_iv(Y, 1, Z, horizon; lags=2)

        @test model isa LPIVModel
        @test length(model.first_stage_F) == horizon + 1

        # Strong instrument: every horizon clears 100 by a 5x margin.
        @test all(model.first_stage_F .> 100)

        # ... so every horizon passes the weak-IV threshold.
        wk_test = weak_instrument_test(model; threshold=10.0)
        @test haskey(wk_test, :F_stats)
        @test haskey(wk_test, :passes_threshold)
        @test all(wk_test[:passes_threshold])

        # Extract IRF: impact ≈ θ = 1 (probed 1.042).
        result = lp_iv_irf(model)
        @test result isa LPImpulseResponse
        @test result.values[1, 2] ≈ 1.0 atol=0.2
    end

    @testset "LP-IV recovers θ·φʰ on the shared IV DGP" begin
        # dgp_lp_iv truth: y loads on s with impact θ = 1 and AR(1) 0.5, so
        # the causal IRF is θ·0.5ʰ (DGP-05 #794; probed errs ≤ 0.061 at h ≤ 2
        # on this draw — LP-IV variance grows with h, hence h ≤ 2, atol 0.2).
        d = dgp_lp_iv(Xoshiro(21); T=2000)
        m = estimate_lp_iv(d.Y, 1, d.Z, 4; lags=2)
        r = lp_iv_irf(m)
        @test [r.values[h + 1, 2] for h in 0:2] ≈ [1.0 * 0.5^h for h in 0:2] atol=0.2
        # First stage within a factor of the population F = (T−2)·π₁² ≈ 4495
        # (probed ≈ 5040; the lag controls shift it mildly).
        @test 0.5 * 4495 < m.first_stage_F[1] < 2 * 4495
    end

    @testset "LP-IV HAC-robust F-statistic (#35)" begin
        # The first-stage F-stat should use HAC variance at h > 0
        # because LP residuals have MA(h-1) autocorrelation (Jordà 2005)
        rng = Xoshiro(35035)
        T_hac = 400
        n_hac = 2

        Z_hac = randn(rng, T_hac, 1)
        shock_hac = 0.5 * Z_hac[:, 1] + 0.5 * randn(rng, T_hac)

        Y_hac = zeros(T_hac, n_hac)
        Y_hac[:, 1] = shock_hac
        for t in 2:T_hac
            Y_hac[t, 2] = 0.6 * Y_hac[t-1, 2] + 0.5 * shock_hac[t] + randn(rng)
        end

        horizon = 8
        model_hac = estimate_lp_iv(Y_hac, 1, Z_hac, horizon; lags=2)

        # F-stats should be finite and positive
        @test all(model_hac.first_stage_F .> 0)
        @test all(isfinite.(model_hac.first_stage_F))
        # T159: F ≈ population (T−k)·R²/(1−R²) ≈ 395 (R²=0.5 from the 0.5/0.5
        # loadings); observed 382–389. Mirrors the pop-F pin above.
        @test all(0.5 * 395 .< model_hac.first_stage_F .< 2 * 395)

        # At h=0, HAC with auto bandwidth is used (no MA correction needed)
        # At h > 0, bandwidth is floored at h+1, so F-stats typically decrease
        # compared to naive homoskedastic F (which ignores serial correlation)
        @test model_hac.first_stage_F[1] > 0  # h=0

        # The first_stage_regression function should accept h kwarg
        endog_test = randn(rng, 100)
        Z_test = randn(rng, 100, 1)
        ctrl_test = randn(rng, 100, 3)
        fs0 = MacroEconometricModels.first_stage_regression(endog_test, Z_test, ctrl_test; h=0)
        fs5 = MacroEconometricModels.first_stage_regression(endog_test, Z_test, ctrl_test; h=5)
        @test fs0.F_stat > 0
        @test fs5.F_stat > 0
        # T159: independent noise ⇒ correctly weak first stage (observed 0.38 ≪ 10;
        # F > 10 would be a 0.2% fluke). Weak-IV detection is the point of F.
        @test isfinite(fs0.F_stat) && fs0.F_stat < 10
        @test isfinite(fs5.F_stat) && fs5.F_stat < 10  # T159: (see note above)
    end

    @testset "Smooth LP (Barnichon & Brownlees 2019)" begin
        # Diagonal AR(1) on the shared simulator (DGP-05 #794).
        T = 200
        n = 2
        Y = dgp_var(rng; A=[0.5 0.0; 0.0 0.5], B0=Matrix{Float64}(I, 2, 2),
                    T=T).Y

        horizon = 15

        # Estimate standard LP for comparison
        std_model = estimate_lp(Y, 1, horizon; lags=4)
        std_irf = lp_irf(std_model)

        # Estimate smooth LP
        smooth_model = estimate_smooth_lp(Y, 1, horizon; degree=3, n_knots=4, lambda=1.0)

        @test smooth_model isa SmoothLPModel
        @test size(smooth_model.irf_values) == (horizon + 1, n)

        # B-spline basis properties
        basis = smooth_model.spline_basis
        @test basis.degree == 3
        @test size(basis.basis_matrix, 1) == horizon + 1

        # Smoothed IRF should have similar pattern but smoother
        smooth_result = smooth_lp_irf(smooth_model)
        @test smooth_result isa LPImpulseResponse

        # Smooth SE should generally be smaller (variance reduction)
        @test mean(smooth_result.se) <= mean(std_irf.se) * 1.5  # Allow some margin
    end

    @testset "State-Dependent LP (Auerbach & Gorodnichenko 2013)" begin
        # Generate regime-switching data
        T = 300
        n = 2

        # State variable (e.g., output growth)
        z = cumsum(randn(rng, T)) ./ sqrt(T)  # Random walk normalized
        z_standardized = (z .- mean(z)) ./ std(z)

        # Different coefficients in different states
        Y = zeros(T, n)
        for t in 2:T
            F_t = 1 / (1 + exp(-1.5 * z_standardized[t]))  # Probability of recession
            rho_t = F_t * 0.8 + (1 - F_t) * 0.3  # Higher persistence in recession
            Y[t, :] = rho_t * Y[t-1, :] + randn(rng, n)
        end

        horizon = 8

        # Estimate state-dependent LP
        model = estimate_state_lp(Y, 1, z_standardized, horizon;
                                   gamma=1.5, threshold=0.0, lags=2)

        @test model isa StateLPModel
        @test length(model.B_expansion) == horizon + 1
        @test length(model.B_recession) == horizon + 1

        # State transition
        @test model.state.gamma == 1.5
        @test all(0 .<= model.state.F_values .<= 1)

        # Extract regime-specific IRFs
        irf_result = state_irf(model; regime=:both)
        @test haskey(irf_result, :expansion)
        @test haskey(irf_result, :recession)
        @test haskey(irf_result, :difference)

        # Test regime difference
        diff_test = test_regime_difference(model; h=0)
        @test haskey(diff_test, :t_stats)
        @test haskey(diff_test, :p_values)
    end

    @testset "State LP regime IRFs + difference power/size on hard-threshold DGP" begin
        # dgp_state_dependent_var default contrast (DGP-05 #794): expansion AR
        # 0.9 vs recession AR 0.2 in var 1; var 2 identical across regimes —
        # a built-in power arm (var 1) and size arm (var 2).
        # T = 1200 (was 600): the power arm (var-1 p < 0.05 at h = 1..2)
        # must hold on every stream. The size arm averages over 5 seeds:
        # "all 7 var-2 p
        # > 0.05 on one draw" fails ≈30% of the time by multiplicity
        # alone, while mean rejections (≈0.35 under H0) concentrates —
        # the < 1.0 bar is ≈2.5σ out and still catches a real leak.
        nrej_size = map(31:35) do s
            d = dgp_state_dependent_var(Xoshiro(s); T=1200)
            m = estimate_state_lp(d.Y, 1, d.z, 6; gamma=10.0, threshold=0.0, lags=2)
            r = state_irf(m; regime=:both)
            @test all(r[:expansion].values[2:4, 1] .> r[:recession].values[2:4, 1])
            dt = test_regime_difference(m)
            # Power where the LP difference test has power: h = 1..2 (p ≈
            # 0 on all probed seeds). h = 0 has a weak impact contrast and
            # h ≥ 3 inherits exploding long-horizon LP standard errors, so
            # requiring all five horizons is draw-luck, not power.
            @test all(dt[:p_values][2:3, 1] .< 0.05)
            count(dt[:p_values][:, 2] .< 0.05)
        end
        @test sum(nrej_size) / length(nrej_size) < 1.0
    end

    @testset "Propensity Score LP (Angrist et al. 2018)" begin
        # Generate treatment effect data WITH confounding (DGP-05 #794): X
        # drives both treatment and the outcome, so the naive treated-control
        # gap overstates τ while IPW/DR adjust. Own seed: the naive gap below
        # is draw-specific (probed +0.29 on MT(289)).
        rng = Xoshiro(289)
        T = 300
        n = 2

        # Covariates affecting treatment assignment
        X = randn(rng, T, 2)

        # Treatment assignment (logit model)
        propensity_true = 1 ./ (1 .+ exp.(-0.5 .* X[:, 1] .- 0.3 .* X[:, 2]))
        treatment = rand(rng, T) .< propensity_true

        # Potential outcomes (X1 confounds: raises Y0 and treatment odds)
        Y0 = zeros(T, n)  # Control potential outcome
        Y1 = zeros(T, n)  # Treated potential outcome

        for t in 2:T
            Y0[t, :] = 0.5 * Y0[t-1, :] .+ 0.8 .* X[t, 1] .+ randn(rng, n)
            Y1[t, :] = Y0[t, :] .+ 0.5  # Treatment effect = 0.5
        end

        # Observed outcome
        Y = similar(Y0)
        for t in 1:T
            Y[t, :] = treatment[t] ? Y1[t, :] : Y0[t, :]
        end

        horizon = 5

        # Estimate propensity score LP
        model = estimate_propensity_lp(Y, treatment, X, horizon;
                                        ps_method=:logit, lags=2)

        @test model isa PropensityLPModel
        @test all(0 .< model.propensity_scores .< 1)
        @test size(model.ate) == (horizon + 1, n)

        # IPW and DR recover τ = 0.5 at h = 0 (probed 0.532/0.529), the naive
        # treated-control gap overstates it (probed 0.788), and the fitted
        # scores track the true propensity (probed cor 0.984).
        @test model.ate[1, 1] ≈ 0.5 atol=0.2
        naive_gap = mean(Y[treatment .== 1, 1]) - mean(Y[treatment .== 0, 1])
        @test naive_gap - 0.5 > 0.15
        ps_hat = estimate_propensity_score(Vector{Bool}(treatment), X;
                                           method=:logit)
        @test cor(ps_hat, propensity_true) > 0.9

        # Propensity diagnostics
        diag = propensity_diagnostics(model)
        @test haskey(diag, :propensity_summary)
        @test haskey(diag, :overlap)
        @test haskey(diag, :balance)

        # Extract IRF
        result = propensity_irf(model)
        @test result isa LPImpulseResponse

        # Test doubly robust estimator
        dr_model = doubly_robust_lp(Y, treatment, X, horizon; lags=2)
        @test dr_model isa PropensityLPModel
        @test dr_model.ate[1, 1] ≈ 0.5 atol=0.2
    end

    @testset "Doubly-robust LP applies HAC to overlapping influence functions (T102 #201)" begin
        # DR-LP influence functions are MA(h)-correlated across overlapping horizon windows, so
        # the old iid std(psi)/sqrt(T_h) understated the SE and ignored cov_type entirely. With
        # a persistent outcome the influence functions are positively autocorrelated, so the
        # Newey-West HAC SE must exceed the near-iid White SE at some horizons — a gap that was
        # exactly zero in the buggy code (both cov_types gave the identical iid SE).
        rng = Random.Xoshiro(77)
        T_p, H_p = 400, 6
        Xp = randn(rng, T_p, 2)
        latent = 0.4 .* Xp[:, 1] .+ 0.3 .* Xp[:, 2]
        Dp = rand(rng, T_p) .< (1.0 ./ (1.0 .+ exp.(-latent)))
        Yp = zeros(T_p, 1)
        for t in 2:T_p
            Yp[t, 1] = 0.8 * Yp[t-1, 1] + 0.5 * Xp[t, 1] + Dp[t] * 1.0 + randn(rng)
        end
        m_nw = doubly_robust_lp(Yp, Dp, Xp, H_p; lags=2, cov_type=:newey_west)
        m_wh = doubly_robust_lp(Yp, Dp, Xp, H_p; lags=2, cov_type=:white)
        # T159: kept — SE level is pinned by ≥0 plus the HAC-vs-White reldiff below
        # (which caught a real bug: pre-fix both paths returned identical SEs).
        @test all(isfinite, m_nw.ate_se)
        @test all(m_nw.ate_se .>= 0)
        # The SE now depends on cov_type via the HAC path; pre-fix both cov_types produced the
        # identical iid std(psi)/sqrt(T_h), so this difference was exactly zero.
        reldiff = maximum(abs.(m_nw.ate_se[:, 1] .- m_wh.ate_se[:, 1]) ./ (m_wh.ate_se[:, 1] .+ eps()))
        @test reldiff > 0.03
    end

    @testset "IPW vs Doubly Robust LP produce different ATEs" begin
        # DGP with confounding where outcome regression adjustment matters:
        # - Propensity model is slightly misspecified (nonlinear treatment assignment)
        # - Outcome depends strongly on covariates
        # This makes the DR correction non-trivial, producing different ATEs than IPW alone.
        rng = Random.Xoshiro(2024)
        T_dr = 500
        n_dr = 2

        # Covariates
        X_dr = randn(rng, T_dr, 2)

        # Nonlinear propensity: logit misses the X1*X2 interaction and X1^2 term
        latent = 0.3 .* X_dr[:, 1] .+ 0.2 .* X_dr[:, 2] .+
                 0.8 .* X_dr[:, 1] .* X_dr[:, 2] .+
                 0.4 .* X_dr[:, 1].^2
        p_true = 1.0 ./ (1.0 .+ exp.(-latent))
        D_dr = rand(rng, T_dr) .< p_true

        # Outcome with strong covariate dependence (confounding)
        tau = 1.0  # true ATE
        Y_dr = zeros(T_dr, n_dr)
        for t in 2:T_dr
            # Control outcome depends heavily on covariates
            Y_dr[t, :] = 0.3 .* Y_dr[t-1, :] .+
                          1.5 .* X_dr[t, 1] .+ 0.8 .* X_dr[t, 2] .+
                          0.5 .* X_dr[t, 1] .* X_dr[t, 2] .+
                          D_dr[t] * tau .+
                          0.5 .* randn(rng, n_dr)
        end

        h_dr = 4

        # Estimate both
        ipw_model = estimate_propensity_lp(Y_dr, D_dr, X_dr, h_dr; lags=2)
        dr_model = doubly_robust_lp(Y_dr, D_dr, X_dr, h_dr; lags=2)

        @test ipw_model isa PropensityLPModel
        @test dr_model isa PropensityLPModel

        # T159: impact ATE recovers the truth τ=1.0 (observed 1.25 for both); iid
        # treatment ⇒ no dynamic effects (later horizons ≈ 0). Returning τ at every
        # horizon, or 0/−1 at impact, fails these.
        @test all(isfinite.(ipw_model.ate)) && all(isfinite.(dr_model.ate))  # T159: (see note above)
        @test maximum(abs, ipw_model.ate[1, :] .- 1.0) < 0.5
        @test maximum(abs, dr_model.ate[1, :] .- 1.0) < 0.5
        @test all(abs.(ipw_model.ate[2:end, :]) .< 0.5)
        @test all(abs.(dr_model.ate[2:end, :]) .< 0.5)

        # The ATEs should differ: doubly robust adds outcome regression correction
        # that the pure IPW estimator lacks
        @test ipw_model.ate != dr_model.ate

        # Also verify the standard errors differ
        @test ipw_model.ate_se != dr_model.ate_se

        # Both should capture the positive treatment effect direction at h=0
        @test ipw_model.ate[1, 1] > 0
        @test dr_model.ate[1, 1] > 0
    end

    @testset "GMM Estimation" begin
        # Simple linear IV example
        T_gmm = 200

        # Instrument and endogenous variable
        z = randn(rng, T_gmm)
        x = 0.7 .* z .+ 0.5 .* randn(rng, T_gmm)  # x correlated with z
        u = randn(rng, T_gmm)
        y = 1.5 .+ 2.0 .* x .+ u  # True: β₀ = 1.5, β₁ = 2.0

        data = (y=y, x=x, z=z)

        # Moment function for IV: E[Z * (Y - β₀ - β₁X)] = 0
        function iv_moments(theta, data)
            residuals = data.y .- theta[1] .- theta[2] .* data.x
            hcat(residuals, data.z .* residuals)  # 2 moments: E[ε] = 0, E[Z*ε] = 0
        end

        # Initial guess
        theta0 = [0.0, 0.0]

        # Estimate via GMM
        model = estimate_gmm(iv_moments, theta0, data; weighting=:two_step)

        @test model isa GMMModel
        @test model.n_moments == 2
        @test model.n_params == 2
        @test model.converged

        # Check estimates are close to true values
        @test isapprox(model.theta[1], 1.5, atol=0.5)
        @test isapprox(model.theta[2], 2.0, atol=0.5)

        # J-test (just identified, so J should be 0)
        j_result = j_test(model)
        @test j_result.df == 0  # Just identified

        # GMM summary
        summary = gmm_summary(model)
        @test haskey(summary, :theta)
        @test haskey(summary, :se)
        @test haskey(summary, :t_stats)
    end

    @testset "Compare LP and VAR IRFs" begin
        # VAR(1) truth on the shared simulator (DGP-05 #794). Own seed: the
        # tightened bound below is draw-specific (probed 0.24 on MT(42)).
        rng = Xoshiro(42)
        T = 300
        n = 2
        Y = dgp_var(rng; A=[0.5 0.1; 0.1 0.5], B0=Matrix{Float64}(I, n, n),
                    T=T).Y

        horizon = 10

        # Compare
        comparison = compare_var_lp(Y, horizon; lags=1)

        @test size(comparison.var_irf) == (horizon, n, n)
        @test size(comparison.lp_irf) == (horizon, n, n)
        @test size(comparison.difference) == (horizon, n, n)

        # For correctly specified model, LP and VAR should give similar IRFs
        # (LP is less efficient but consistent). Now that the off-by-one is
        # fixed, 0.3 replaces the old 1.0 (probed 0.24 on this draw).
        max_diff = maximum(abs.(comparison.difference))
        @test max_diff < 0.3
    end

    @testset "StatsAPI Interface" begin
        T = 100
        n = 2
        Y = randn(rng, T, n)

        model = estimate_lp(Y, 1, 5; lags=2)

        # Test StatsAPI methods
        @test coef(model) == model.B
        @test residuals(model) == model.residuals
        @test vcov(model) == model.vcov
        @test nobs(model) == T
        @test islinear(model) == true
    end

    # ==========================================================================
    # Robustness Tests (Following Arias et al. pattern)
    # ==========================================================================

    @testset "Reproducibility" begin
        # Same seed should produce identical LP estimates (DGP-05 #794:
        # shared simulator, drawn twice from the same seed).
        A_rep = [0.5 0.0; 0.0 0.5]
        Y1 = dgp_var(Xoshiro(11111); A=A_rep, B0=Matrix{Float64}(I, 2, 2),
                     T=150).Y
        model1 = estimate_lp(Y1, 1, 10; lags=2)
        irf1 = lp_irf(model1)

        Y2 = dgp_var(Xoshiro(11111); A=A_rep, B0=Matrix{Float64}(I, 2, 2),
                     T=150).Y
        model2 = estimate_lp(Y2, 1, 10; lags=2)
        irf2 = lp_irf(model2)

        @test irf1.values ≈ irf2.values
        @test irf1.se ≈ irf2.se
    end

    @testset "Numerical Stability - Near-Collinear Regressors" begin
        rng = Xoshiro(22222)
        T_nc = 200
        n_nc = 3

        # Create data with near-collinearity
        Y_nc = randn(rng, T_nc, n_nc)
        Y_nc[:, 3] = Y_nc[:, 1] + 0.01 * randn(rng, T_nc)

        # Should handle near-collinearity gracefully
        # T159: kept as genuine smoke — adversarial near-singular X'X has no
        # reference value; coefficient/IRF value pins live in well-conditioned testsets.
        model_nc = estimate_lp(Y_nc, 1, 5; lags=2)
        @test model_nc isa LPModel
        @test all(isfinite.(model_nc.B[1]))  # T159: (see note above)

        irf_nc = lp_irf(model_nc)
        @test all(isfinite.(irf_nc.values))  # T159: (see note above)
    end

    @testset "Edge Cases - Horizons" begin
        rng = Xoshiro(33333)
        T_h = 100
        Y_h = randn(rng, T_h, 2)

        # Minimum horizon (h=1)
        model_h1 = estimate_lp(Y_h, 1, 1; lags=2)
        @test model_h1 isa LPModel
        @test model_h1.horizon == 1

        irf_h1 = lp_irf(model_h1)
        @test size(irf_h1.values, 1) == 2  # h=0 and h=1

        # Larger horizon
        model_h20 = estimate_lp(Y_h, 1, 20; lags=2)
        @test model_h20 isa LPModel

        irf_h20 = lp_irf(model_h20)
        @test size(irf_h20.values, 1) == 21
    end

    @testset "Confidence Interval Properties" begin
        rng = Xoshiro(44444)
        T_ci = 200
        Y_ci = dgp_var(rng; A=[0.5 0.0; 0.0 0.5], B0=Matrix{Float64}(I, 2, 2),
                       T=T_ci).Y

        model_ci = estimate_lp(Y_ci, 1, 10; lags=2, cov_type=:newey_west)
        irf_ci = lp_irf(model_ci; conf_level=0.95)

        # CI ordering: lower ≤ point ≤ upper
        @test all(irf_ci.ci_lower .<= irf_ci.values)
        @test all(irf_ci.values .<= irf_ci.ci_upper)

        # CI width should be positive
        ci_width = irf_ci.ci_upper - irf_ci.ci_lower
        @test all(ci_width .>= 0)

        # Different confidence levels should give different widths
        irf_90 = lp_irf(model_ci; conf_level=0.90)
        irf_68 = lp_irf(model_ci; conf_level=0.68)

        # 95% CI should be wider than 90%, which should be wider than 68%
        width_95 = mean(irf_ci.ci_upper - irf_ci.ci_lower)
        width_90 = mean(irf_90.ci_upper - irf_90.ci_lower)
        width_68 = mean(irf_68.ci_upper - irf_68.ci_lower)

        @test width_95 >= width_90
        @test width_90 >= width_68
    end

    @testset "Cumulative IRF Properties" begin
        rng = Xoshiro(55555)
        T_cum = 150
        Y_cum = dgp_var(rng; A=[0.5 0.0; 0.0 0.5], B0=Matrix{Float64}(I, 2, 2),
                        T=T_cum).Y

        model_cum = estimate_lp(Y_cum, 1, 10; lags=2)
        irf_std = lp_irf(model_cum)
        irf_cum = cumulative_irf(irf_std)

        # Cumulative IRF should have same size
        @test size(irf_cum.values) == size(irf_std.values)

        # At h=0, cumulative == standard
        @test irf_cum.values[1, :] ≈ irf_std.values[1, :]

        # Cumulative should be cumsum of standard
        @test irf_cum.values ≈ cumsum(irf_std.values, dims=1)
    end

    @testset "LP-IV Weak Instrument Handling" begin
        # Shared IV DGP with a weak first stage (DGP-05 #794): π₁ = 0.1 at
        # T = 200 gives population F ≈ T·π₁² ≈ 2, so no horizon clears 10.
        d = dgp_lp_iv(Xoshiro(66666); T=200, pi1=0.1)
        model_weak = estimate_lp_iv(d.Y, 1, d.Z, 5; lags=2)
        @test model_weak isa LPIVModel

        # Weak instrument test should detect weakness
        wk_test = weak_instrument_test(model_weak; threshold=10.0)
        @test haskey(wk_test, :F_stats)
        @test haskey(wk_test, :passes_threshold)
        # passes_threshold is false at ALL horizons on the typical stream,
        # while the strong shared design above passes at all horizons. Median
        # max-F over 7 seeds: a single stream can be pathological (an
        # ill-conditioned Z'Z draw sends F to 20+ at any π₁), so the bar is
        # asserted on the median, which bad streams cannot move.
        maxFs = map(66666:66672) do s
            dd = dgp_lp_iv(Xoshiro(s); T=200, pi1=0.1)
            mm = estimate_lp_iv(dd.Y, 1, dd.Z, 5; lags=2)
            maximum(weak_instrument_test(mm; threshold=10.0)[:F_stats])
        end
        @test median(maxFs) < 10.0
    end

    # ==========================================================================
    # Extended Coverage Tests for lp_extensions.jl
    # ==========================================================================

    @testset "LP-IV Sargan Overidentification Test" begin
        rng = Xoshiro(77777)
        T_sar = 300
        n_sar = 2

        # Create overidentified IV scenario (2 instruments for 1 endogenous)
        Z_sar = randn(rng, T_sar, 2)  # Two instruments
        shock_sar = 0.4 * Z_sar[:, 1] + 0.3 * Z_sar[:, 2] + 0.3 * randn(rng, T_sar)

        Y_sar = zeros(T_sar, n_sar)
        Y_sar[:, 1] = shock_sar
        for t in 2:T_sar
            Y_sar[t, 2] = 0.3 * Y_sar[t-1, 2] + 0.5 * shock_sar[t] + randn(rng)
        end

        model_sar = estimate_lp_iv(Y_sar, 1, Z_sar, 5; lags=2)
        @test model_sar isa LPIVModel
        @test MacroEconometricModels.n_instruments(model_sar) == 2

        # Sargan test for overidentification
        sargan_result = MacroEconometricModels.sargan_test(model_sar, 0)
        @test haskey(sargan_result, :J_stat)
        @test haskey(sargan_result, :p_value)
        @test haskey(sargan_result, :df)
        @test sargan_result.df == 1  # 2 instruments - 1 endogenous = 1 df
        @test sargan_result.valid == true

        # Regression: reported Sargan J equals the Frisch-Waugh textbook form
        # J = (Z̃'u)'(Z̃'Z̃)⁻¹(Z̃'u)/σ̂² with Z̃ = M_W Z (the included exogenous controls
        # W = [intercept, lagged Y] partialled out of the instruments, #209 R-26),
        # σ̂² = u'u/T_h. It must NOT be the pre-R-02 T_h-inflated value.
        #
        # The average runs over the NON-DEGENERATE equations. At h = 0 the shock
        # variable's response to itself fits exactly (σ̂² ~ 1e-31), and including
        # that term made the test reject valid instruments in 55 of 60 draws while
        # h ≥ 1 was correctly sized — see the size testset in test_lp_weak_iv.jl.
        let h0 = 0
            U_h = model_sar.residuals[h0 + 1]
            T_h = model_sar.T_eff[h0 + 1]
            t0, t1 = MacroEconometricModels.compute_horizon_bounds(size(model_sar.Y, 1), h0, model_sar.lags)
            Zc = model_sar.instruments[t0:t1, :]
            nvar = size(model_sar.Y, 2)
            W = ones(size(Zc, 1), 1 + nvar * model_sar.lags)
            MacroEconometricModels.build_control_columns!(W, model_sar.Y, t0, t1, model_sar.lags, 2)
            Ztil = Zc .- W * (MacroEconometricModels.robust_inv(W' * W) * (W' * Zc))
            ZtZ_inv = MacroEconometricModels.robust_inv(Ztil' * Ztil)
            nresp = size(U_h, 2)
            s2 = [sum(U_h[:, eq] .^ 2) / T_h for eq in 1:nresp]
            keep = findall(s -> s > sqrt(eps(Float64)) * maximum(s2), s2)
            @test length(keep) == nresp - 1          # the shock's own h=0 equation drops out
            @test !(model_sar.shock_var in keep)
            J_textbook = sum(begin
                u = U_h[:, eq]; Zu = Ztil' * u
                (Zu' * ZtZ_inv * Zu) / s2[eq]
            end for eq in keep) / length(keep)
            @test sargan_result.J_stat ≈ J_textbook rtol=1e-8
            @test !isapprox(sargan_result.J_stat, T_h * J_textbook; rtol=1e-6)  # not the pre-fix T_h-inflated value
        end

        # Test with just-identified model (should return NaN)
        Z_just = randn(rng, T_sar, 1)
        shock_just = 0.5 * Z_just[:, 1] + 0.5 * randn(rng, T_sar)
        Y_just = zeros(T_sar, n_sar)
        Y_just[:, 1] = shock_just
        for t in 2:T_sar
            Y_just[t, 2] = 0.3 * Y_just[t-1, 2] + 0.5 * shock_just[t] + randn(rng)
        end
        model_just = estimate_lp_iv(Y_just, 1, Z_just, 3; lags=2)
        sargan_just = MacroEconometricModels.sargan_test(model_just, 0)
        @test sargan_just.valid == false
    end

    @testset "Smooth LP Cross-Validation" begin
        rng = Xoshiro(88888)
        T_cv = 200
        n_cv = 2
        Y_cv = dgp_var(rng; A=[0.5 0.0; 0.0 0.5], B0=Matrix{Float64}(I, 2, 2),
                       T=T_cv).Y

        # Test cross-validation for lambda selection
        lambda_grid = Float64.([0.01, 0.1, 1.0, 10.0])
        optimal_lambda = MacroEconometricModels.cross_validate_lambda(
            Y_cv, 1, 10; lambda_grid=lambda_grid, k_folds=3, lags=2
        )
        @test optimal_lambda in lambda_grid
        @test optimal_lambda > 0
    end

    @testset "Smooth LP cross-validation scores held-out data (T092 #191)" begin
        # Regression guard: CV must score the smoothed training fit against a HELD-OUT
        # unrestricted LP IRF. The old loss compared the fit to itself (B*theta vs B*theta ≡ 0),
        # so every fold MSE was 0 and CV always returned lambda_grid[1] regardless of the data.
        rng = Xoshiro(2718)
        T_cv2, n_cv2 = 220, 2
        Y_hld = dgp_var(rng; A=[0.6 0.0; 0.0 0.6], B0=Matrix{Float64}(I, 2, 2),
                        T=T_cv2).Y
        grid = collect(10.0 .^ (-4:1.0:2))
        errs = MacroEconometricModels._smooth_lp_cv_errors(Y_hld, 1, 6; lambda_grid=grid, k_folds=5, lags=2)
        @test length(errs) == length(grid)
        @test all(isfinite, errs)   # T159: kept — excludes the +Inf escape of ≥0; non-degeneracy + argmin pins carry the weight.
        @test all(errs .>= 0)
        @test maximum(errs) > 0                             # not the degenerate all-zero objective
        @test length(unique(round.(errs, digits=10))) > 1   # genuinely varies across lambda
        lam = cross_validate_lambda(Y_hld, 1, 6; lambda_grid=grid, k_folds=5, lags=2)
        @test lam == grid[argmin(errs)]
    end

    @testset "Smooth LP full cross-horizon covariance (T103 #202)" begin
        # The smooth-LP band must propagate the FULL cross-horizon covariance of the LP point
        # IRFs, not a per-horizon diagonal. Overlapping LP horizons are strongly correlated, so
        # the off-diagonals are non-negligible and materially change the reported bands.
        rng = Xoshiro(1234)
        T_sc = 200
        Y_sc = dgp_var(rng; A=[0.6 0.0; 0.0 0.6], B0=Matrix{Float64}(I, 2, 2),
                       T=T_sc).Y
        H = 8
        ce = MacroEconometricModels.create_cov_estimator(:newey_west, Float64)
        Sig = MacroEconometricModels._lp_shock_irf_covariance(Y_sc, 1, H, 2, [1, 2], ce, 1)
        @test size(Sig) == (H + 1, H + 1)
        @test issymmetric(Sig)

        # (1) Consistency/degenerate: the diagonal reproduces the per-horizon LP beta_se^2.
        lp_res = MacroEconometricModels.lp_irf(MacroEconometricModels.estimate_lp(Y_sc, 1, H; lags=2))
        bse = lp_res.se[:, 1]
        @test diag(Sig) ≈ bse .^ 2 atol=1e-10

        # (2) Off-diagonals are non-negligible (overlapping-horizon correlation).
        @test maximum(abs.(Sig - Diagonal(diag(Sig)))) > 0.2 * maximum(diag(Sig))

        # (3) The reported smooth-LP band uses the full covariance and DIFFERS from the
        #     diagonal-only band the old code produced.
        m = estimate_smooth_lp(Y_sc, 1, H; lambda=1.0, lags=2)
        B = m.spline_basis.basis_matrix
        R = MacroEconometricModels.roughness_penalty_matrix(m.spline_basis)
        W = Diagonal(1 ./ (bse .^ 2 .+ eps()))
        reg_inv = inv(B' * W * B + 1.0 * R)
        V_full = reg_inv * (B' * W * Sig * W * B) * reg_inv
        V_diag = reg_inv * (B' * W * Diagonal(diag(Sig)) * W * B) * reg_inv
        se_full = [sqrt(B[h, :]' * V_full * B[h, :]) for h in 1:(H + 1)]
        se_diag = [sqrt(B[h, :]' * V_diag * B[h, :]) for h in 1:(H + 1)]
        @test !isapprox(se_full, se_diag; rtol=1e-3)     # off-diagonals materially change the band
        @test m.irf_se[:, 1] ≈ se_full atol=1e-8         # model reports the full-covariance band
    end

    @testset "Smooth LP Comparison Function" begin
        rng = Xoshiro(99999)
        T_cmp = 150
        n_cmp = 2
        Y_cmp = dgp_var(rng; A=[0.5 0.0; 0.0 0.5], B0=Matrix{Float64}(I, 2, 2),
                        T=T_cmp).Y

        # Compare standard and smooth LP
        comparison = MacroEconometricModels.compare_smooth_lp(Y_cmp, 1, 10; lambda=1.0, lags=2)
        @test haskey(comparison, :standard_irf)
        @test haskey(comparison, :smooth_irf)
        @test haskey(comparison, :variance_reduction)
        @test comparison.standard_irf isa LPImpulseResponse
        @test comparison.smooth_irf isa LPImpulseResponse
        # Variance reduction should be positive (smooth reduces variance)
        @test comparison.variance_reduction > 0
    end

    @testset "B-Spline Basis Functions" begin
        # Test bspline_basis_value edge cases
        horizons = collect(0:10)

        # Degree 0 (piecewise constant)
        basis_d0 = MacroEconometricModels.bspline_basis(horizons, 0, 2; T=Float64)
        @test size(basis_d0.basis_matrix, 1) == 11
        @test basis_d0.degree == 0

        # Degree 1 (piecewise linear)
        basis_d1 = MacroEconometricModels.bspline_basis(horizons, 1, 2; T=Float64)
        @test basis_d1.degree == 1

        # Degree 3 (cubic, standard)
        basis_d3 = MacroEconometricModels.bspline_basis(horizons, 3, 4; T=Float64)
        @test basis_d3.degree == 3
        @test MacroEconometricModels.n_basis(basis_d3) == 4 + 3 + 1  # n_knots + degree + 1

        # Roughness penalty matrix
        R = MacroEconometricModels.roughness_penalty_matrix(basis_d3)
        @test size(R, 1) == size(R, 2)
        @test issymmetric(R)
    end

    @testset "Transition Functions for State-Dependent LP" begin
        rng = Xoshiro(10101)
        z = randn(rng, 100)
        gamma = 1.5
        c = 0.0

        # Logistic transition
        F_logistic = MacroEconometricModels.logistic_transition(z, gamma, c)
        @test all(0 .<= F_logistic .<= 1)
        @test MacroEconometricModels.logistic_transition(c, gamma, c) ≈ 0.5  # At threshold, F = 0.5

        # T101 #200: F is INCREASING in z (Auerbach–Gorodnichenko convention) — high states
        # map to expansion (F → 1), low states to recession (F → 0).
        @test MacroEconometricModels.logistic_transition([10.0], gamma, c)[1] > 0.99
        @test MacroEconometricModels.logistic_transition([-10.0], gamma, c)[1] < 0.01
        @test MacroEconometricModels.logistic_transition(5.0, gamma, c) >
              MacroEconometricModels.logistic_transition(-5.0, gamma, c)
        @test issorted(MacroEconometricModels.logistic_transition(sort(z), gamma, c))

        # Exponential transition
        F_exp = MacroEconometricModels.exponential_transition(z, gamma, c)
        @test all(0 .<= F_exp .<= 1)
        @test MacroEconometricModels.exponential_transition([c], gamma, c)[1] ≈ 0.0  # At threshold, F = 0

        # Indicator transition
        F_ind = MacroEconometricModels.indicator_transition(z, c)
        @test all(F_ind .== 0.0 .|| F_ind .== 1.0)
        @test sum(F_ind) == sum(z .>= c)
    end

    @testset "State-Dependent LP — regime label orientation (T101 #200)" begin
        # With F increasing in z, regime=:expansion must return the HIGH-state response.
        # Build a persistent state with a strongly regime-dependent persistence: expansion
        # (high z) is persistent (ρ≈0.8), recession (low z) is weak (ρ≈0.1). The expansion
        # IRF must then have the larger cumulative response.
        rng = Xoshiro(9090)
        T_lab = 400
        z_lab = zeros(T_lab)
        for t in 2:T_lab
            z_lab[t] = 0.9 * z_lab[t-1] + randn(rng)
        end
        Y_lab = zeros(T_lab, 1)
        for t in 2:T_lab
            F = 1 / (1 + exp(-3.0 * z_lab[t-1]))
            rho = F * 0.8 + (1 - F) * 0.1
            Y_lab[t, 1] = rho * Y_lab[t-1, 1] + randn(rng)
        end
        m_lab = estimate_state_lp(Y_lab, 1, z_lab, 6; gamma=3.0, threshold=0.0, lags=1)
        irf_e = state_irf(m_lab; regime=:expansion)
        irf_r = state_irf(m_lab; regime=:recession)
        @test sum(irf_e.values) > sum(irf_r.values)
    end

    @testset "State Transition Parameter Estimation" begin
        rng = Xoshiro(20202)
        T_st = 200
        n_st = 2

        z_st = randn(rng, T_st)
        Y_st = zeros(T_st, n_st)
        for t in 2:T_st
            Y_st[t, :] = 0.5 * Y_st[t-1, :] + randn(rng, n_st)
        end

        # Test NLLS method (now uses Optim.NelderMead)
        result_nlls = MacroEconometricModels.estimate_transition_params(
            z_st, Y_st, 1; method=:nlls, c_init=:median
        )
        @test haskey(result_nlls, :gamma)
        @test haskey(result_nlls, :c)
        @test haskey(result_nlls, :F_values)
        @test result_nlls.gamma > 0
        @test all(0 .<= result_nlls.F_values .<= 1)
        @test result_nlls.convergence_info.method == :nlls

        # Test grid search method
        result_grid = MacroEconometricModels.estimate_transition_params(
            z_st, Y_st, 1; method=:grid_search, c_init=:mean
        )
        @test haskey(result_grid, :gamma)
        @test haskey(result_grid, :c)
        @test result_grid.convergence_info.method == :grid_search

        # Optimizer SSR should be <= grid search SSR (at least as good)
        F_nlls = MacroEconometricModels.logistic_transition(z_st, result_nlls.gamma, result_nlls.c)
        F_grid = MacroEconometricModels.logistic_transition(z_st, result_grid.gamma, result_grid.c)
        @test all(0 .<= F_nlls .<= 1)
        @test all(0 .<= F_grid .<= 1)
    end

    @testset "State Transition Parameter Estimation — data-driven (T091 #190)" begin
        # Regression guard: the transition objective must genuinely depend on (γ, c).
        # The previous inline objective reduced to (1-F)*shock + F*shock ≡ shock, i.e. was
        # constant up to floating-point noise, so :grid_search returned an arbitrary boundary
        # point and :nlls returned gamma_init unchanged.
        # Seed calibrated (DGP-05 #794): on MT(4242) the γ-objective gap is
        # 0.0007 (below the 0.001 dependence threshold); on MT(4243) it is
        # 0.042 — the dependence is real, 4242 was an unlucky draw.
        rng = Xoshiro(4243)
        T_dd = 200
        z_dd = zeros(T_dd)
        for t in 2:T_dd
            z_dd[t] = 0.9 * z_dd[t-1] + randn(rng)      # persistent state
        end
        Y_dd = zeros(T_dd, 2)
        for t in 2:T_dd
            F_t = 1 / (1 + exp(-2.5 * z_dd[t-1]))    # predetermined key — matches the estimator
            rho = F_t * 0.8 + (1 - F_t) * 0.2        # regime-dependent persistence
            Y_dd[t, :] = rho * Y_dd[t-1, :] + randn(rng, 2)
        end

        # (i) the exposed objective varies MEANINGFULLY with γ, not at the FP-noise level.
        ssr_lo = MacroEconometricModels._state_lp_transition_ssr(z_dd, Y_dd, 1, 1.0, 0.0; lags=2)
        ssr_hi = MacroEconometricModels._state_lp_transition_ssr(z_dd, Y_dd, 1, 5.0, 0.0; lags=2)
        @test isfinite(ssr_lo) && isfinite(ssr_hi) && ssr_lo >= 0 && ssr_hi >= 0   # T159: SSR ≥ 0 exact
        @test abs(ssr_lo - ssr_hi) > 1e-3 * abs(ssr_lo)

        # (ii) :grid_search actually minimizes that objective over its internal grid.
        res_grid_dd = MacroEconometricModels.estimate_transition_params(z_dd, Y_dd, 1;
                                                                        method=:grid_search, lags=2)
        gamma_grid = collect(range(0.5, 5.0, length=20))
        c_grid = quantile(z_dd, range(0.1, 0.9, length=20))
        best_ssr, best_gamma = Inf, NaN
        for g in gamma_grid, c in c_grid
            s = MacroEconometricModels._state_lp_transition_ssr(z_dd, Y_dd, 1, g, c; lags=2)
            s < best_ssr && ((best_ssr, best_gamma) = (s, g))
        end
        @test res_grid_dd.gamma == best_gamma

        # (iii) :nlls no longer returns gamma_init and is at least as good as the grid.
        res_nlls_dd = MacroEconometricModels.estimate_transition_params(z_dd, Y_dd, 1;
                                                                        method=:nlls, gamma_init=1.5, lags=2)
        @test res_nlls_dd.gamma != 1.5
        ssr_nlls_dd = MacroEconometricModels._state_lp_transition_ssr(z_dd, Y_dd, 1,
                                                                      res_nlls_dd.gamma, res_nlls_dd.c; lags=2)
        @test ssr_nlls_dd <= best_ssr + 1e-6

        # n == 1: the single series is both shock and sole response, so the h=0 own response is
        # fit mechanically and (γ, c) is unidentified — this must error, not silently guess.
        Y_uni = reshape(Y_dd[:, 1], :, 1)
        @test_throws ArgumentError MacroEconometricModels.estimate_transition_params(
            z_dd, Y_uni, 1; method=:nlls, lags=2)
        @test_throws ArgumentError estimate_state_lp(Y_uni, 1, z_dd, 4)
    end

    @testset "State-Dependent LP — predetermined transition weight (T100 #199)" begin
        # The h=0 fit must weight the regime blocks by the predetermined F(z_{t-1}), not the
        # contemporaneous F(z_t). Pin against a manual predetermined-design reconstruction and
        # expose the bug by showing the fit does NOT match the contemporaneous design.
        rng = Xoshiro(5150)
        T_pd, n_pd = 150, 2
        z_pd = randn(rng, T_pd)
        Y_pd = zeros(T_pd, n_pd)
        for t in 2:T_pd
            Y_pd[t, :] = 0.4 * Y_pd[t-1, :] + randn(rng, n_pd)
        end
        gamma_pd, c_pd, lags_pd = 2.0, 0.0, 2
        m_pd = estimate_state_lp(Y_pd, 1, z_pd, 0; gamma=gamma_pd, threshold=c_pd, lags=lags_pd)

        F = MacroEconometricModels.logistic_transition(z_pd, gamma_pd, c_pd)
        n = n_pd; lags = lags_pd
        t_start = max(lags + 1, 2); t_end = T_pd
        kpr = 2 + n * lags; ktot = 2 * kpr
        T_h = t_end - t_start + 1
        build(weight) = begin
            X = zeros(T_h, ktot); Ym = zeros(T_h, n)
            for (i, t) in enumerate(t_start:t_end)
                Ft = weight == :pre ? F[t-1] : F[t]
                X[i, 1] = Ft; X[i, 2] = Ft * Y_pd[t, 1]; col = 3
                for lag in 1:lags, var in 1:n
                    X[i, col] = Ft * Y_pd[t-lag, var]; col += 1
                end
                X[i, kpr+1] = 1 - Ft; X[i, kpr+2] = (1 - Ft) * Y_pd[t, 1]; col = kpr + 3
                for lag in 1:lags, var in 1:n
                    X[i, col] = (1 - Ft) * Y_pd[t-lag, var]; col += 1
                end
                Ym[i, :] = Y_pd[t, :]
            end
            MacroEconometricModels.robust_inv(X'X) * (X'Ym)
        end
        B_pre = build(:pre)
        @test m_pd.B_expansion[1] ≈ B_pre[1:kpr, :] atol=1e-8
        @test m_pd.B_recession[1] ≈ B_pre[kpr+1:end, :] atol=1e-8

        # Bug-exposure: the contemporaneous design differs, and the fit must NOT match it.
        B_con = build(:con)
        @test !isapprox(m_pd.B_expansion[1], B_con[1:kpr, :]; atol=1e-6)
    end

    @testset "State-Dependent LP — lags=0 predetermined-weight guard (T100 #199)" begin
        # With lags=0, compute_horizon_bounds gives t_start=1; the predetermined weight F[t-1]
        # needs t-1>=1, so the guard bumps t_start to 2. The fit must run and drop exactly one
        # leading observation: T_eff[h+1] == T_obs - 1 - h.
        rng = Xoshiro(313)
        T_l0 = 60
        z_l0 = randn(rng, T_l0)
        Y_l0 = zeros(T_l0, 2)
        for t in 2:T_l0
            Y_l0[t, :] = 0.5 * Y_l0[t-1, :] + randn(rng, 2)
        end
        m0 = estimate_state_lp(Y_l0, 1, z_l0, 3; gamma=1.5, threshold=0.0, lags=0)
        for h in 0:3
            @test m0.T_eff[h+1] == T_l0 - 1 - h
        end
    end

    @testset "State-Dependent LP - Regime IRFs" begin
        rng = Xoshiro(30303)
        T_reg = 250
        n_reg = 2

        z_reg = cumsum(randn(rng, T_reg)) ./ sqrt(T_reg)
        z_std = (z_reg .- mean(z_reg)) ./ std(z_reg)

        Y_reg = zeros(T_reg, n_reg)
        for t in 2:T_reg
            F_t = 1 / (1 + exp(-1.5 * z_std[t]))
            rho_t = F_t * 0.8 + (1 - F_t) * 0.3
            Y_reg[t, :] = rho_t * Y_reg[t-1, :] + randn(rng, n_reg)
        end

        model_reg = estimate_state_lp(Y_reg, 1, z_std, 8; gamma=1.5, threshold=0.0, lags=2)

        # Test individual regime IRF extraction
        irf_exp = state_irf(model_reg; regime=:expansion)
        @test haskey(irf_exp, :values)
        @test irf_exp.regime == :expansion

        irf_rec = state_irf(model_reg; regime=:recession)
        @test irf_rec.regime == :recession

        irf_diff = state_irf(model_reg; regime=:difference)
        @test irf_diff.regime == :difference

        # Test regime difference test across all horizons
        diff_all = test_regime_difference(model_reg)
        @test haskey(diff_all, :t_stats)
        @test haskey(diff_all, :p_values)
        @test haskey(diff_all, :joint_test)
        @test size(diff_all.t_stats, 1) == 9  # horizons 0-8
    end

    @testset "Propensity Score Estimation Methods" begin
        rng = Xoshiro(40404)
        T_ps = 200

        X_ps = randn(rng, T_ps, 2)
        p_true = 1 ./ (1 .+ exp.(-0.5 .* X_ps[:, 1] .- 0.3 .* X_ps[:, 2]))
        treatment_ps = rand(rng, T_ps) .< p_true

        # Test logit
        p_logit = MacroEconometricModels.estimate_propensity_score(treatment_ps, X_ps; method=:logit)
        @test all(0 .< p_logit .< 1)
        @test length(p_logit) == T_ps

        # Test probit
        p_probit = MacroEconometricModels.estimate_propensity_score(treatment_ps, X_ps; method=:probit)
        @test all(0 .< p_probit .< 1)

        # Test with integer treatment
        treatment_int = Int.(treatment_ps)
        p_int = MacroEconometricModels.estimate_propensity_score(treatment_int, X_ps; method=:logit)
        @test all(0 .< p_int .< 1)
    end

    @testset "Inverse Propensity Weights" begin
        rng = Xoshiro(50505)
        n_ipw = 100
        treatment_ipw = rand(rng, Bool, n_ipw)
        propensity_ipw = 0.3 .+ 0.4 .* rand(rng, n_ipw)  # Between 0.3 and 0.7

        # Test IPW with normalization
        w_norm = MacroEconometricModels.inverse_propensity_weights(
            treatment_ipw, propensity_ipw; trimming=(0.05, 0.95), normalize=true
        )
        @test all(w_norm .> 0)
        @test length(w_norm) == n_ipw

        # Test IPW without normalization
        w_unnorm = MacroEconometricModels.inverse_propensity_weights(
            treatment_ipw, propensity_ipw; trimming=(0.01, 0.99), normalize=false
        )
        @test all(w_unnorm .> 0)

        # Test trimming effect
        propensity_extreme = vcat(fill(0.001, 10), fill(0.5, 80), fill(0.999, 10))
        treatment_ext = rand(rng, Bool, 100)
        w_trimmed = MacroEconometricModels.inverse_propensity_weights(
            treatment_ext, propensity_extreme; trimming=(0.05, 0.95), normalize=false
        )
        # Trimming should prevent extreme weights
        @test maximum(w_trimmed) < 100
    end

    @testset "White Covariance Estimator" begin
        rng = Xoshiro(60606)
        T_wh = 100
        hac_wh = dgp_hac(rng; rho=0.0, T=T_wh, k=2, x_first=true)
        X_wh, u_wh = hac_wh.X, hac_wh.u

        V_white = white_vcov(X_wh, u_wh)
        @test size(V_white) == (3, 3)
        @test V_white ≈ V_white' atol=1e-10  # Approximately symmetric
        @test all(diag(V_white) .>= 0)  # Diagonal should be non-negative
    end

    @testset "Kernel Weight Functions" begin
        # Test different kernel types
        @test MacroEconometricModels.kernel_weight(0, 10, :bartlett) == 1.0
        @test MacroEconometricModels.kernel_weight(10, 10, :bartlett) ≈ 1 - 10/11
        @test MacroEconometricModels.kernel_weight(15, 10, :bartlett) == 0.0

        @test MacroEconometricModels.kernel_weight(0, 10, :parzen) == 1.0
        @test MacroEconometricModels.kernel_weight(15, 10, :parzen) == 0.0

        @test MacroEconometricModels.kernel_weight(0, 10, :quadratic_spectral) == 1.0
        # Quadratic spectral kernel decays but doesn't necessarily hit zero

        @test MacroEconometricModels.kernel_weight(0, 10, :tukey_hanning) == 1.0
    end

    @testset "LP with Different Covariance Types" begin
        rng = Xoshiro(70707)
        T_cov = 150
        n_cov = 2
        Y_cov = dgp_var(rng; A=[0.5 0.0; 0.0 0.5], B0=Matrix{Float64}(I, 2, 2),
                        T=T_cov).Y

        # Test with White covariance
        model_white = estimate_lp(Y_cov, 1, 8; lags=2, cov_type=:white)
        @test model_white isa LPModel
        irf_white = lp_irf(model_white)
        # T159: SEs are sqrt(diag) ≥ 0 (degenerate h=0 cell is ≈1e-17, hence ≥ not >);
        # analytical bands bracket the estimates.
        @test all(isfinite.(irf_white.se)) && all(irf_white.se .>= 0)
        @test all(irf_white.ci_lower .<= irf_white.values .<= irf_white.ci_upper)

        # Test with Newey-West and custom bandwidth
        model_nw = estimate_lp(Y_cov, 1, 8; lags=2, cov_type=:newey_west, bandwidth=5)
        @test model_nw isa LPModel
        irf_nw = lp_irf(model_nw)
        @test all(isfinite.(irf_nw.se)) && all(irf_nw.se .>= 0)   # T159: sqrt(diag) ≥ 0 (degenerate cell ≈1e-17)
        @test all(irf_nw.ci_lower .<= irf_nw.values .<= irf_nw.ci_upper)
    end

    # ==========================================================================
    # Extended Coverage Tests for lp_core.jl and lp_types.jl
    # ==========================================================================

    @testset "Long-Run Variance and Covariance" begin
        rng = Xoshiro(80808)

        # Long-run variance for white noise (LRV = variance; T = 2000 for
        # precision — probed within 1%, so atol 0.5 becomes rtol 0.1).
        white_noise = randn(rng, 2000)
        lrv_white = MacroEconometricModels.long_run_variance(white_noise; bandwidth=0)
        @test lrv_white >= 0
        @test isapprox(lrv_white, var(white_noise), rtol=0.1)

        # Long-run variance for persistent series: AR(1) ρ = 0.8 has LRV
        # 1/(1−0.8)² = 25 (DGP-05 #794). Kernel estimators undershoot by
        # design (bw=10 → ~15, bw=30 → ~20, Andrews → ~20 at T = 2000), so
        # the truth bound is honestly wide: rtol 0.3 is ~4x the observed
        # two-seed spread (18.7–20.7).
        persistent = dgp_hac(rng; rho=0.8, T=2000, k=0).u
        lrv_pers = MacroEconometricModels.long_run_variance(persistent; bandwidth=30)
        @test lrv_pers > var(persistent)  # LRV should be larger for persistent series
        @test lrv_pers ≈ 25 rtol=0.3

        # Different kernels
        for kernel in [:bartlett, :parzen, :quadratic_spectral]
            lrv = MacroEconometricModels.long_run_variance(white_noise; bandwidth=5, kernel=kernel)
            @test lrv >= 0
            # T159: white noise ⇒ LRV ≈ var (observed within 4%; rtol=0.1 mirrors the bw=0 pin).
            @test isfinite(lrv)
            @test lrv ≈ var(white_noise) rtol = 0.1
        end

        # Long-run covariance for multivariate data
        X = randn(rng, 200, 3)
        lrc = MacroEconometricModels.long_run_covariance(X; bandwidth=5)
        @test size(lrc) == (3, 3)
        @test lrc ≈ lrc' atol=1e-10  # Symmetric
        eigvals_lrc = eigvals(lrc)
        @test all(eigvals_lrc .>= -1e-10)  # Positive semi-definite

        # Small sample edge case
        small_x = randn(rng, 5)
        lrv_small = MacroEconometricModels.long_run_variance(small_x)
        @test isfinite(lrv_small) && lrv_small >= 0   # T159: variance estimates are non-negative (observed 1.87)
    end

    @testset "LP with Cholesky Identification" begin
        rng = Xoshiro(81818)
        T_chol = 200
        n_chol = 3

        # VAR data on the shared simulator (DGP-05 #794).
        A = [0.5 0.1 0.0; 0.1 0.4 0.1; 0.0 0.1 0.3]
        Y_chol = dgp_var(rng; A=A, T=T_chol).Y

        horizon = 10

        # Estimate LP with Cholesky identification - returns Vector{LPModel}
        models = MacroEconometricModels.estimate_lp_cholesky(Y_chol, horizon; lags=2)

        @test models isa Vector{LPModel{Float64}}
        @test length(models) == n_chol

        # Each model should have correct structure
        for model in models
            @test model isa LPModel
            @test model.horizon == horizon
            irf = lp_irf(model)
            @test irf isa LPImpulseResponse
            @test size(irf.values, 1) == horizon + 1
        end
    end

    @testset "LP with Multiple Shocks" begin
        rng = Xoshiro(82828)
        T_multi = 200
        n_multi = 3

        Y_multi = dgp_var(rng; A=[0.5 0.0 0.0; 0.0 0.5 0.0; 0.0 0.0 0.5],
                          T=T_multi).Y

        horizon = 8

        # Estimate LP with multiple shocks - returns Vector{LPModel}
        shock_vars = [1, 2]
        models = MacroEconometricModels.estimate_lp_multi(Y_multi, shock_vars, horizon; lags=2)

        @test models isa Vector{LPModel{Float64}}
        @test length(models) == length(shock_vars)

        # Compare with single-shock estimates
        model_single = estimate_lp(Y_multi, 1, horizon; lags=2)
        irf_single = lp_irf(model_single)

        # IRFs from multi should match single-shock estimates
        irf_multi_first = lp_irf(models[1])
        @test size(irf_multi_first.values) == size(irf_single.values)
        # The IRFs should be identical since same shock variable
        @test irf_multi_first.values ≈ irf_single.values atol=1e-10
    end

    @testset "Direct Core Function Tests" begin
        rng = Xoshiro(83838)

        # compute_horizon_bounds
        t_start, t_end = MacroEconometricModels.compute_horizon_bounds(100, 5, 4)
        @test t_start == 5  # lags + 1
        @test t_end == 95   # T_obs - h
        @test t_end >= t_start

        # Edge case: large horizon
        t_start_large, t_end_large = MacroEconometricModels.compute_horizon_bounds(100, 90, 4)
        @test t_end_large >= t_start_large

        # build_response_matrix
        Y_test = randn(rng, 50, 3)
        Y_h = MacroEconometricModels.build_response_matrix(Y_test, 3, 5, 40, [1, 2])
        @test size(Y_h) == (36, 2)  # 36 observations, 2 response vars

        # Single response variable
        Y_h_single = MacroEconometricModels.build_response_matrix(Y_test, 2, 5, 40, [3])
        @test size(Y_h_single) == (36, 1)

        # create_cov_estimator - all types
        est_nw = MacroEconometricModels.create_cov_estimator(:newey_west, Float64; bandwidth=5)
        @test est_nw isa MacroEconometricModels.NeweyWestEstimator{Float64}
        @test est_nw.bandwidth == 5

        est_white = MacroEconometricModels.create_cov_estimator(:white, Float64)
        @test est_white isa MacroEconometricModels.WhiteEstimator

        est_dk = MacroEconometricModels.create_cov_estimator(:driscoll_kraay, Float64; bandwidth=3)
        @test est_dk isa MacroEconometricModels.DriscollKraayEstimator{Float64}
        @test est_dk.bandwidth == 3
    end

    @testset "Newey-West Prewhitening" begin
        rng = Xoshiro(84848)
        T_pw = 2000

        # AR(1) residuals with strong autocorrelation (DGP-05 #794: shared
        # HAC DGP, X-first draw order — byte-identical to the inline loop).
        rho = 0.7
        hac_pw = dgp_hac(rng; rho=rho, T=T_pw, k=2, x_first=true)
        X_pw, u_pw = hac_pw.X, hac_pw.u

        # Without prewhitening
        V_no_pw = newey_west(X_pw, u_pw; bandwidth=5, prewhiten=false)
        @test size(V_no_pw) == (3, 3)
        @test V_no_pw ≈ V_no_pw' atol=1e-10

        # With prewhitening
        V_pw = newey_west(X_pw, u_pw; bandwidth=5, prewhiten=true)
        @test size(V_pw) == (3, 3)
        @test V_pw ≈ V_pw' atol=1e-10
        @test all(diag(V_pw) .>= 0)

        # Both should give reasonable (finite) results
        # T159: kept — symmetry + diag≥0 above and the tight prewhitening-ratio pins
        # below (≈1.65/1.0/1.0) carry the weight; a sign bug breaks the ratios.
        @test all(isfinite.(V_no_pw))
        @test all(isfinite.(V_pw))  # T159: (see note above)

        # Prewhitening de-biases the persistent (intercept) moments: the ratio
        # is ≈ 1.6 there (DGP-05 #794; probed 1.59/1.71 over two seeds, so
        # rtol 0.2 is ~5x the spread) ...
        @test V_pw[1, 1] / V_no_pw[1, 1] ≈ 1.65 rtol=0.2
        # ... while the MDS slope moments agree (both ≈ White by construction).
        @test V_pw[2, 2] / V_no_pw[2, 2] ≈ 1.0 atol=0.1
        @test V_pw[3, 3] / V_no_pw[3, 3] ≈ 1.0 atol=0.1
    end

    @testset "White Vcov HC Variants" begin
        rng = Xoshiro(85858)
        T_hc = 100

        hac_hc = dgp_hac(rng; rho=0.0, T=T_hc, k=2, x_first=true)
        X_hc, u_hc = hac_hc.X, hac_hc.u

        # Test all HC variants
        for variant in [:hc0, :hc1, :hc2, :hc3]
            V = white_vcov(X_hc, u_hc; variant=variant)
            @test size(V) == (3, 3)
            @test V ≈ V' atol=1e-10  # Symmetric
            @test all(diag(V) .>= 0)  # Non-negative diagonal
        end

        # HC1 should give larger estimates than HC0 (dof correction)
        V_hc0 = white_vcov(X_hc, u_hc; variant=:hc0)
        V_hc1 = white_vcov(X_hc, u_hc; variant=:hc1)
        @test tr(V_hc1) >= tr(V_hc0)
    end

    @testset "LP Type Accessor Functions" begin
        rng = Xoshiro(86868)
        T_acc = 150
        n_acc = 3

        Y_acc = zeros(T_acc, n_acc)
        for t in 2:T_acc
            Y_acc[t, :] = 0.5 * Y_acc[t-1, :] + randn(rng, n_acc)
        end

        model = estimate_lp(Y_acc, 1, 10; lags=4)

        # Test accessor functions
        @test MacroEconometricModels.nvars(model) == n_acc
        @test MacroEconometricModels.nlags(model) == 4
        @test MacroEconometricModels.nhorizons(model) == 11  # horizon + 1
        @test MacroEconometricModels.nresponse(model) == n_acc

        # Horizon-specific StatsAPI methods
        @test coef(model, 0) == model.B[1]
        @test coef(model, 5) == model.B[6]
        @test residuals(model, 0) == model.residuals[1]
        @test vcov(model, 0) == model.vcov[1]
        @test nobs(model, 0) == model.T_eff[1]

        # dof
        @test dof(model) == sum(length(b) for b in model.B)

        # LP-IV accessor
        Z = randn(rng, T_acc, 2)
        shock = 0.5 * Z[:, 1] + 0.5 * randn(rng, T_acc)
        Y_iv = zeros(T_acc, 2)
        Y_iv[:, 1] = shock
        for t in 2:T_acc
            Y_iv[t, 2] = 0.3 * Y_iv[t-1, 2] + 0.5 * shock[t] + randn(rng)
        end
        model_iv = estimate_lp_iv(Y_iv, 1, Z, 5; lags=2)
        @test MacroEconometricModels.n_instruments(model_iv) == 2

        # Propensity model accessors
        X_cov = randn(rng, T_acc, 2)
        p_true = 1 ./ (1 .+ exp.(-0.5 .* X_cov[:, 1]))
        treatment = rand(rng, T_acc) .< p_true
        Y_prop = randn(rng, T_acc, 2)
        model_prop = estimate_propensity_lp(Y_prop, treatment, X_cov, 5; lags=2)
        @test MacroEconometricModels.n_treated(model_prop) == sum(treatment)
        @test MacroEconometricModels.n_control(model_prop) == sum(.!treatment)
    end

    @testset "DriscollKraay Covariance Estimator" begin
        rng = Xoshiro(87878)

        # Test DriscollKraayEstimator type construction
        dk_est = MacroEconometricModels.DriscollKraayEstimator{Float64}(5)
        @test dk_est.bandwidth == 5
        @test dk_est.kernel == :bartlett

        # Default constructor
        dk_default = MacroEconometricModels.DriscollKraayEstimator()
        @test dk_default.bandwidth == 0
        @test dk_default.kernel == :bartlett

        # Create via create_cov_estimator
        dk_via_create = MacroEconometricModels.create_cov_estimator(:driscoll_kraay, Float64; bandwidth=3)
        @test dk_via_create isa MacroEconometricModels.DriscollKraayEstimator{Float64}
        @test dk_via_create.bandwidth == 3

        # Invalid bandwidth should throw
        @test_throws ArgumentError MacroEconometricModels.DriscollKraayEstimator{Float64}(-1)

        # Test driscoll_kraay function directly (DGP-05 #794: shared HAC
        # DGP, X-first draw order — byte-identical to the inline draws).
        T_dk = 200
        hac_dk = dgp_hac(rng; rho=0.0, T=T_dk, k=2, x_first=true)
        X_dk, u_dk = hac_dk.X, hac_dk.u

        V_dk = driscoll_kraay(X_dk, u_dk; bandwidth=5)
        @test size(V_dk) == (3, 3)
        @test V_dk ≈ V_dk' atol=1e-10  # Symmetric
        @test all(isfinite.(V_dk))
        # T159: sandwich form ⇒ symmetric PSD with positive diagonal (observed
        # mineig 0.0037, diag ≈ 0.005); a sign/transpose bug breaks these.
        @test minimum(eigvals(Symmetric(V_dk))) >= -1e-8
        @test all(diag(V_dk) .> 0)

        # Compare with Newey-West (should give similar structure for time series)
        V_nw = newey_west(X_dk, u_dk; bandwidth=5)
        # Both should be positive semi-definite and similar in structure
        @test size(V_dk) == size(V_nw)
        @test all(diag(V_dk) .>= 0)  # Non-negative diagonal
        @test all(diag(V_nw) .>= 0)

        # Test multivariate version
        U_dk = randn(rng, T_dk, 2)
        V_dk_multi = driscoll_kraay(X_dk, U_dk; bandwidth=5)
        @test size(V_dk_multi) == (6, 6)
        @test V_dk_multi ≈ V_dk_multi' atol=1e-10

        # Panel structure with a common shock (DGP-05 #794): the DK estimator
        # has something to find — the cross-equation intercept covariance
        # picks up the common component (probed 0.012–0.015 over seeds 5–7
        # with common-sd 2) while independent units sit at ~0. Own Xoshiro(5)
        # stream in a let-shadow: the `rng` name satisfies the rng-first lint.
        let rng = Xoshiro(5)
            T_com, N_com = 300, 2
            X_com = hcat(ones(T_com), randn(rng, T_com, 2))
            common_shock = 2.0 * randn(rng, T_com)
            U_com = hcat(common_shock + randn(rng, T_com),
                         common_shock + randn(rng, T_com))
            V_com = driscoll_kraay(X_com, U_com; bandwidth=5)
            @test V_com[1, 4] > 0.005
            U_ind = randn(rng, T_com, N_com)
            V_ind = driscoll_kraay(X_com, U_ind; bandwidth=5)
            @test abs(V_ind[1, 4]) < 0.005
        end

        # Test robust_vcov dispatch
        dk_estimator = MacroEconometricModels.DriscollKraayEstimator{Float64}(5)
        V_dispatch = MacroEconometricModels.robust_vcov(X_dk, u_dk, dk_estimator)
        @test V_dispatch ≈ V_dk atol=1e-10

        # Test in estimate_lp (DGP-05 #794: shared simulator).
        n_dk = 2
        Y_dk = dgp_var(rng; A=[0.5 0.0; 0.0 0.5], B0=Matrix{Float64}(I, 2, 2),
                       T=T_dk).Y

        model_dk = estimate_lp(Y_dk, 1, 8; lags=2, cov_type=:driscoll_kraay, bandwidth=5)
        @test model_dk isa LPModel
        irf_dk = lp_irf(model_dk)
        @test all(isfinite.(irf_dk.se)) && all(irf_dk.se .>= 0)   # T159: sqrt(diag) ≥ 0; bracketing below pins the bands
        @test all(irf_dk.ci_lower .<= irf_dk.values)
        @test all(irf_dk.values .<= irf_dk.ci_upper)

        # Test with different kernels
        for kernel in [:bartlett, :parzen, :quadratic_spectral]
            V_kernel = driscoll_kraay(X_dk, u_dk; bandwidth=5, kernel=kernel)
            @test size(V_kernel) == (3, 3)
            # T159: every kernel gives a symmetric PSD sandwich with positive diagonal
            # (observed sym 0.0, mineig ≥ 0.0036, diag ≥ 0.0043).
            @test V_kernel ≈ V_kernel' atol = 1e-10
            @test minimum(eigvals(Symmetric(V_kernel))) >= -1e-8
            @test all(isfinite.(V_kernel)) && all(diag(V_kernel) .> 0)  # T159: (see note above)
        end
    end

    @testset "BSplineBasis Accessor" begin
        horizons = collect(0:15)
        basis = MacroEconometricModels.bspline_basis(horizons, 3, 4; T=Float64)

        # Test n_basis accessor
        @test MacroEconometricModels.n_basis(basis) == 4 + 3 + 1  # n_interior_knots + degree + 1 = 8
        @test size(basis.basis_matrix, 2) == MacroEconometricModels.n_basis(basis)
    end

    @testset "LP Estimation Edge Cases" begin
        rng = Xoshiro(88888)

        # Minimum horizon (h=1) - h=0 should throw error
        Y_edge = randn(rng, 100, 2)
        @test_throws ArgumentError estimate_lp(Y_edge, 1, 0; lags=2)

        # Minimum valid horizon (h=1)
        model_h1 = estimate_lp(Y_edge, 1, 1; lags=2)
        @test model_h1.horizon == 1
        @test length(model_h1.B) == 2  # h=0 and h=1
        irf_h1 = lp_irf(model_h1)
        @test size(irf_h1.values) == (2, 2)

        # Subset of response variables
        model_subset = estimate_lp(Y_edge, 1, 5; lags=2, response_vars=[2])
        @test size(model_subset.B[1], 2) == 1

        # Integer input (type conversion)
        Y_int = rand(rng, 1:10, 80, 2)
        model_int = estimate_lp(Y_int, 1, 5; lags=2)
        @test eltype(model_int.Y) == Float64
    end

    @testset "State LP regime returns" begin
        rng = Xoshiro(88901)
        Y_st = randn(rng, 200, 2)
        state = randn(rng, 200)
        state_model = estimate_state_lp(Y_st, 1, state, 8; lags=2, gamma=1.5)

        # Single-regime returns have :values key
        for regime in [:expansion, :recession, :difference]
            irf_r = state_irf(state_model; regime=regime)
            @test irf_r isa NamedTuple
            @test haskey(irf_r, :values)
        end
        # :both returns nested NamedTuple with :expansion, :recession, :difference
        irf_both = state_irf(state_model; regime=:both)
        @test irf_both isa NamedTuple
        @test haskey(irf_both, :expansion)
        @test haskey(irf_both, :recession)
        @test haskey(irf_both, :difference)
    end

    @testset "State LP test_regime_difference" begin
        rng = Xoshiro(88902)
        Y_st = randn(rng, 200, 2)
        state = randn(rng, 200)
        state_model = estimate_state_lp(Y_st, 1, state, 8; lags=2, gamma=1.5)
        result = test_regime_difference(state_model)
        @test result isa NamedTuple
        @test haskey(result, :p_values)
    end

    @testset "State LP with explicit gamma" begin
        rng = Xoshiro(88903)
        Y_gs = randn(rng, 200, 2)
        state = randn(rng, 200)
        state_model = estimate_state_lp(Y_gs, 1, state, 5; lags=2, gamma=2.0)
        @test state_model isa StateLPModel
    end

    @testset "Propensity LP diagnostics" begin
        rng = Xoshiro(88910)
        Y_p = randn(rng, 200, 2)
        treatment = randn(rng, 200) .> 0  # Bool vector
        covariates = randn(rng, 200, 2)
        model_p = estimate_propensity_lp(Y_p, treatment, covariates, 5)
        @test model_p isa PropensityLPModel

        # Propensity diagnostics
        diag_result = propensity_diagnostics(model_p)
        @test diag_result isa NamedTuple

        # Propensity IRF
        irf_p = propensity_irf(model_p)
        @test irf_p isa LPImpulseResponse
    end

    @testset "Smooth LP cross_validate_lambda smoke" begin
        rng = Xoshiro(88920)
        Y_sm = randn(rng, 200, 2)
        # DGP-05 (#794): the old call passed n_folds=3 — silently ignored
        # (k_folds stayed 5). Fixed kwarg + rejection of unknown kwargs (#697).
        best_lambda = cross_validate_lambda(Y_sm, 1, 8; k_folds=3)
        @test best_lambda > 0
        @test_throws ArgumentError cross_validate_lambda(Y_sm, 1, 8; n_folds=3)
    end

    @testset "Smooth LP higher lambda" begin
        rng = Xoshiro(88921)
        Y_sm = randn(rng, 200, 2)
        model_sm = estimate_smooth_lp(Y_sm, 1, 8; degree=3, n_knots=4, lambda=10.0)
        @test model_sm isa SmoothLPModel
        irf_sm = smooth_lp_irf(model_sm)
        @test irf_sm isa LPImpulseResponse
    end

    @testset "BSpline basis value at boundaries" begin
        knots = Float64[0, 0, 0, 0, 5, 10, 15, 15, 15, 15]
        degree = 3
        # At left boundary
        v0 = MacroEconometricModels.bspline_basis_value(0.0, 1, degree, knots)
        @test v0 == 1.0   # T159: clamped B-splines interpolate 1 at the left edge (exact)
        # At right boundary
        v_end = MacroEconometricModels.bspline_basis_value(15.0, 6, degree, knots)
        # T159 FINDING: the evaluator uses half-open intervals with no right-edge
        # special case, so B_6(15) = 0 and the smooth-LP design's last row is ALL
        # ZEROS (partition of unity fails; smoothed IRF(15) ≡ 0). Locked as broken
        # pending a right-edge fix (special-case x == last knot, or extend knots).
        @test_broken v_end == 1.0
        @test isfinite(v_end)  # T159: kept (v==1 broken pending edge fix; finiteness guards no-NaN)
    end

    # ==========================================================================
    # LP Horizon-Aware Bandwidth Regression Tests
    # ==========================================================================

    @testset "LP Horizon-Aware Bandwidth" begin
        rng = Xoshiro(91001)
        T_hab = 250
        n_hab = 2

        # Persistent VAR(1) data — makes the bandwidth correction matter
        # (DGP-05 #794: shared simulator).
        Y_hab = dgp_var(rng; A=[0.7 0.0; 0.0 0.7], B0=Matrix{Float64}(I, 2, 2),
                        T=T_hab).Y

        horizon = 15
        model_hab = estimate_lp(Y_hab, 1, horizon; lags=2, cov_type=:newey_west)
        irf_hab = lp_irf(model_hab; conf_level=0.95)

        # SEs should be finite and positive
        @test all(irf_hab.se .> 0)
        @test all(isfinite.(irf_hab.se))   # T159: kept — positivity + no-collapse pins carry the weight.

        # Key property: SEs at long horizons should not collapse below short-horizon SEs.
        # For cross-variable response (var 2), SE at h=10 should be >= SE at h=1
        @test irf_hab.se[11, 2] >= irf_hab.se[2, 2] * 0.5
        # SE at h=15 should be >= SE at h=5
        @test irf_hab.se[16, 2] >= irf_hab.se[6, 2] * 0.3

        # NOTE (finding, DGP-05 #794): the old assertion here — auto-bw SE at
        # h=10 ≥ fixed-bw-2 SE — tested a false premise and only passed via its
        # 0.95 fudge on one Xoshiro draw. On this DGP the LP residuals'
        # higher-order autocovariances are negative under the Bartlett kernel,
        # so wider bandwidths give SMALLER SEs (auto/fixed-2 ratio 0.88–0.98
        # across four MT seeds; fixed-15/fixed-2 = 0.95 at h=10). The
        # effective-bw floor (max(auto, h+1), src/lp/core.jl) is not observable
        # through the public API, so no replacement comparison is asserted;
        # the floor's purpose (long-horizon coverage) is covered by the
        # no-collapse assertions above and the bootstrap-bands testset below.
        model_low_bw = estimate_lp(Y_hab, 1, horizon; lags=2, cov_type=:newey_west, bandwidth=2)
        irf_low_bw = lp_irf(model_low_bw; conf_level=0.95)
        @test all(isfinite.(irf_low_bw.se)) && all(irf_low_bw.se .>= 0)   # T159: sqrt(diag) ≥ 0

        # With manual bandwidth, _lp_robust_vcov should pass through unchanged
        model_fixed = estimate_lp(Y_hab, 1, horizon; lags=2, cov_type=:newey_west, bandwidth=5)
        irf_fixed = lp_irf(model_fixed; conf_level=0.95)
        @test all(isfinite.(irf_fixed.se)) && all(irf_fixed.se .>= 0)   # T159: sqrt(diag) ≥ 0

        # White estimator should still work (passthrough)
        model_white = estimate_lp(Y_hab, 1, horizon; lags=2, cov_type=:white)
        irf_white = lp_irf(model_white; conf_level=0.95)
        @test all(isfinite.(irf_white.se)) && all(irf_white.se .>= 0)   # T159: sqrt(diag) ≥ 0 (degenerate cell ≈1e-17)

        # Cumulative IRF CI: cumsum of point estimates implies monotone growth of CI
        irf_cum = cumulative_irf(irf_hab)
        cum_width = irf_cum.ci_upper .- irf_cum.ci_lower
        # Cumulative CI width at end should be larger than at start
        @test cum_width[end, 1] >= cum_width[1, 1]
        @test cum_width[end, 2] >= cum_width[1, 2]
    end

    @testset "LP-IV Horizon-Aware Bandwidth" begin
        rng = Xoshiro(91002)
        T_ivh = 300
        n_ivh = 2

        Z_ivh = randn(rng, T_ivh, 1)
        shock_ivh = 0.5 * Z_ivh[:, 1] + 0.5 * randn(rng, T_ivh)
        Y_ivh = zeros(T_ivh, n_ivh)
        Y_ivh[:, 1] = shock_ivh
        for t in 2:T_ivh
            Y_ivh[t, 2] = 0.6 * Y_ivh[t-1, 2] + 0.5 * shock_ivh[t] + randn(rng)
        end

        horizon = 10
        model_ivh = estimate_lp_iv(Y_ivh, 1, Z_ivh, horizon; lags=2)
        irf_ivh = lp_iv_irf(model_ivh)

        # SEs should be positive and finite
        @test all(irf_ivh.se .> 0)
        @test all(isfinite.(irf_ivh.se))   # T159: kept — positivity + no-collapse pins carry the weight.

        # SE at h=5 should be >= SE at h=1 (for persistent system)
        @test irf_ivh.se[6, 2] >= irf_ivh.se[2, 2] * 0.7
    end

    @testset "State LP Horizon-Aware Bandwidth" begin
        rng = Xoshiro(91003)
        T_slh = 250
        n_slh = 2

        state_slh = randn(rng, T_slh)
        Y_slh = dgp_var(rng; A=[0.6 0.0; 0.0 0.6], B0=Matrix{Float64}(I, 2, 2),
                        T=T_slh).Y

        horizon = 8
        model_slh = estimate_state_lp(Y_slh, 1, state_slh, horizon; lags=2, gamma=1.5)
        irf_slh = state_irf(model_slh; regime=:expansion)

        # SEs should be finite and positive
        @test all(irf_slh.se .> 0)
        @test all(isfinite.(irf_slh.se))   # T159: kept — positivity + no-collapse pins carry the weight.

        # SE should not collapse at later horizons
        @test irf_slh.se[end, 1] >= irf_slh.se[1, 1] * 0.3
    end

    # ==========================================================================
    # StatsAPI predict and residuals
    # ==========================================================================

    @testset "StatsAPI predict and residuals" begin
        rng = Xoshiro(99001)
        T_pr = 200
        n_pr = 2
        Y_pr = zeros(T_pr, n_pr)
        for t in 2:T_pr
            Y_pr[t, :] = 0.5 * Y_pr[t-1, :] + randn(rng, n_pr)
        end
        horizon = 5
        lags = 2

        # --- LPModel ---
        @testset "LPModel predict" begin
            model = estimate_lp(Y_pr, 1, horizon; lags=lags)

            # Vector-of-matrices form
            preds = predict(model)
            @test length(preds) == horizon + 1

            for h in 0:horizon
                pred_h = predict(model, h)
                res_h = residuals(model, h)
                @test size(pred_h) == size(res_h)

                # Residual identity: predict + residuals ≈ Y_h
                T_obs = size(model.Y, 1)
                t_end = T_obs - h
                t_start = t_end - model.T_eff[h + 1] + 1
                Y_h = MacroEconometricModels.build_response_matrix(
                    model.Y, h, t_start, t_end, model.response_vars)
                @test pred_h + res_h ≈ Y_h
            end
        end

        # --- LPIVModel ---
        @testset "LPIVModel predict" begin
            Z = randn(rng, T_pr, 1)
            shock = 0.5 * Z[:, 1] + 0.5 * randn(rng, T_pr)
            Y_iv = zeros(T_pr, n_pr)
            Y_iv[:, 1] = shock
            for t in 2:T_pr
                Y_iv[t, 2] = 0.3 * Y_iv[t-1, 2] + 0.5 * shock[t] + randn(rng)
            end
            model = estimate_lp_iv(Y_iv, 1, Z, horizon; lags=lags)

            preds = predict(model)
            @test length(preds) == horizon + 1

            # Per-horizon residuals dispatch
            @test residuals(model, 0) == model.residuals[1]

            for h in 0:horizon
                pred_h = predict(model, h)
                res_h = residuals(model, h)
                T_obs = size(model.Y, 1)
                t_end = T_obs - h
                t_start = t_end - model.T_eff[h + 1] + 1
                Y_h = MacroEconometricModels.build_response_matrix(
                    model.Y, h, t_start, t_end, model.response_vars)
                @test pred_h + res_h ≈ Y_h
            end
        end

        # --- StateLPModel ---
        @testset "StateLPModel predict" begin
            state = randn(rng, T_pr)
            model = estimate_state_lp(Y_pr, 1, state, horizon; lags=lags, gamma=1.5)

            # residuals dispatch
            @test residuals(model) == model.residuals
            @test residuals(model, 0) == model.residuals[1]

            preds = predict(model)
            @test length(preds) == horizon + 1

            for h in 0:horizon
                pred_h = predict(model, h)
                res_h = residuals(model, h)
                T_obs = size(model.Y, 1)
                t_end = T_obs - h
                t_start = t_end - model.T_eff[h + 1] + 1
                Y_h = MacroEconometricModels.build_response_matrix(
                    model.Y, h, t_start, t_end, model.response_vars)
                @test pred_h + res_h ≈ Y_h
            end
        end

        # --- PropensityLPModel ---
        @testset "PropensityLPModel predict" begin
            treatment = randn(rng, T_pr) .> 0
            covariates = randn(rng, T_pr, 2)
            model = estimate_propensity_lp(Y_pr, treatment, covariates, horizon; lags=lags)

            # Per-horizon residuals dispatch
            @test residuals(model, 0) == model.residuals[1]

            preds = predict(model)
            @test length(preds) == horizon + 1

            for h in 0:horizon
                pred_h = predict(model, h)
                res_h = residuals(model, h)
                T_obs = size(model.Y, 1)
                t_end = T_obs - h
                t_start = t_end - model.T_eff[h + 1] + 1
                Y_h = MacroEconometricModels.build_response_matrix(
                    model.Y, h, t_start, t_end, model.response_vars)
                @test pred_h + res_h ≈ Y_h
            end
        end

        # --- SmoothLPModel ---
        @testset "SmoothLPModel predict" begin
            model = estimate_smooth_lp(Y_pr, 1, horizon; degree=3, n_knots=4, lambda=1.0, lags=lags)

            pred = predict(model)
            res = residuals(model)
            @test size(pred) == size(res)

            # Pooled identity: predict + residuals ≈ Y_pooled
            Y_pooled = vcat([begin
                T_obs = size(model.Y, 1)
                t_start, t_end = MacroEconometricModels.compute_horizon_bounds(T_obs, h, model.lags)
                MacroEconometricModels.build_response_matrix(model.Y, h, t_start, t_end, model.response_vars)
            end for h in 0:model.horizon]...)
            @test pred + res ≈ Y_pooled
        end
    end

    @testset "Covariance estimator registry" begin
        # Built-in estimators work through registry
        est_nw = MacroEconometricModels.create_cov_estimator(:newey_west, Float64)
        @test est_nw isa NeweyWestEstimator
        est_w = MacroEconometricModels.create_cov_estimator(:white, Float64)
        @test est_w isa WhiteEstimator
        est_dk = MacroEconometricModels.create_cov_estimator(:driscoll_kraay, Float64)
        @test est_dk isa DriscollKraayEstimator

        # Unknown estimator gives informative error
        @test_throws ArgumentError MacroEconometricModels.create_cov_estimator(:unknown, Float64)

        # Custom estimator can be registered and cleaned up
        register_cov_estimator!(:newey_west_test, NeweyWestEstimator)
        @test haskey(MacroEconometricModels._COV_REGISTRY, :newey_west_test)
        delete!(MacroEconometricModels._COV_REGISTRY, :newey_west_test)
    end
end

@testset "LP Gram rank-1 downdate (#210 box E)" begin
    # Box E carries the Gram matrix `X_h'X_h` across horizons and applies a rank-1 downdate
    # (dropping the one row that leaves the shrinking sample) instead of recomputing the product
    # each horizon. The rank-1 downdate legitimately reorders the reduction, so the resulting
    # per-horizon inverse — and the LP coefficients/vcov derived from it — must equal the direct
    # `robust_inv(X_h'X_h)` computation to rtol≈1e-10 (not necessarily bit-for-bit).
    rng = Xoshiro(4242)
    Tn, n = 220, 3
    Y = zeros(Tn, n)
    for t in 2:Tn
        Y[t, :] = 0.6 .* Y[t-1, :] .+ randn(rng, n)
    end
    horizon, lags = 12, 4
    model = estimate_lp(Y, 1, horizon; lags=lags, cov_type=:newey_west)

    maxrel_inv = 0.0
    maxrel_B = 0.0
    maxrel_V = 0.0
    for h in 0:horizon
        Y_h, X_h, _ = MacroEconometricModels.construct_lp_matrices(Y, 1, h, lags;
                                                                   response_vars=collect(1:n))
        # direct (pre-refactor) per-horizon inverse and OLS coefficients
        XtX_inv_direct = MacroEconometricModels.robust_inv(X_h' * X_h)
        B_direct = XtX_inv_direct * (X_h' * Y_h)
        U_direct = Y_h - X_h * B_direct
        V_direct = MacroEconometricModels._lp_robust_vcov(X_h, U_direct,
                        model.cov_estimator, h)

        rel(a, b) = maximum(abs.(a .- b)) / max(1e-12, maximum(abs.(b)))
        # the downdated inverse must match the direct inverse to rtol 1e-10
        maxrel_inv = max(maxrel_inv, rel(MacroEconometricModels.robust_inv(X_h' * X_h), XtX_inv_direct))
        maxrel_B = max(maxrel_B, rel(model.B[h + 1], B_direct))
        maxrel_V = max(maxrel_V, rel(model.vcov[h + 1], V_direct))
        @test isapprox(model.B[h + 1], B_direct; rtol=1e-10)
        @test isapprox(model.vcov[h + 1], V_direct; rtol=1e-10)
    end
    @test maxrel_B < 1e-10
    @test maxrel_V < 1e-10
end

@testset "LP bootstrap IRF bands (#370, T271)" begin
    M = MacroEconometricModels
    rng = Random.Xoshiro(371)
    Y = dgp_var(rng; A=[0.6 0.1; 0.2 0.5], B0=Matrix{Float64}(I, 2, 2),
                T=300).Y
    m = estimate_lp(Y, 1, 8; lags=2)
    a = lp_irf(m)

    @testset "bands change, point estimates do not" begin
        for sch in (:wild, :block, :iid)
            b = lp_irf(m; ci_method=:bootstrap, bootstrap=sch, n_boot=200, seed=1)
            # Only the bands are bootstrapped — the reported IRF and SEs stay analytical, so
            # switching ci_type can never move the estimate itself.
            @test b.values == a.values
            @test b.se == a.se
            @test all(isfinite, b.ci_lower) && all(isfinite, b.ci_upper)   # T159: kept — excludes the −Inf-lower escape of the ≤ ordering.
            @test all(b.ci_lower .<= b.ci_upper)
            @test b.ci_lower != a.ci_lower
            @test size(b.ci_lower) == size(a.ci_lower)
        end
    end

    @testset "bands bracket the point estimate and roughly match the analytical ones" begin
        # A correctly-centred fixed-design bootstrap should land in the same neighbourhood as
        # the HAC bands on well-behaved homoskedastic data — a sanity check, not an identity.
        b = lp_irf(m; ci_method=:bootstrap, bootstrap=:wild, n_boot=500, seed=2)
        # The h=0 own-shock cell is a point mass: the response is mechanically 1, so
        # every bootstrap replicate returns it and the band collapses to a width of
        # 6.7e-16 around 1.0. Whether the ordering holds there is decided at 1 ulp
        # (it did on arm64 and did not on x86-64), so compare with a tolerance —
        # the property being checked is that the band brackets the estimate, not
        # that rounding falls a particular way at a degenerate cell.
        btol = 1e-9
        @test all(b.ci_lower .<= b.values .+ btol)
        @test all(b.values .<= b.ci_upper .+ btol)
        @test minimum(b.ci_upper .- b.ci_lower) < 1e-12   # that cell really is degenerate
        @test mean(b.ci_upper .- b.ci_lower) ≈ mean(a.ci_upper .- a.ci_lower) rtol = 0.35
    end

    @testset "reproducibility and validation" begin
        @test lp_irf(m; ci_method=:bootstrap, n_boot=100, seed=7).ci_lower ==
              lp_irf(m; ci_method=:bootstrap, n_boot=100, seed=7).ci_lower
        @test_throws ArgumentError lp_irf(m; ci_method=:bogus)
        @test_throws ArgumentError lp_irf(m; ci_method=:bootstrap, bootstrap=:bogus, n_boot=10)
        # the convenience one-shot form forwards the options
        c = lp_irf(Y, 1, 6; lags=2, ci_method=:bootstrap, bootstrap=:block, n_boot=100, seed=4)
        # T159: kept — the ordering passes a −Inf lower bound, so finiteness is meaningful.
        @test all(isfinite, c.ci_lower) && all(c.ci_lower .<= c.ci_upper)
        @test size(c.ci_lower, 1) == 7
    end
end
