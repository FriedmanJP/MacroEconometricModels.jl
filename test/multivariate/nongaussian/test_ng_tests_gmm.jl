# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using Random
using LinearAlgebra
using Distributions
using StatsAPI

const MEM = MacroEconometricModels
const _suppress_warnings = MacroEconometricModels._suppress_warnings
if !@isdefined(simulate_two_regime)
    include(joinpath(TEST_ROOT, "multivariate", "svar", "id_dgps.jl"))
end

@testset "Non-Gaussian GMM Moments, Shock Labeling & SID-22 Tests" begin

    @testset "SID-21 GMM moments" begin
        _suppress_warnings() do
            rng = Xoshiro(750)
            Y2 = randn(rng, 250, 2)
            model2 = estimate_var(Y2, 1)
            n2 = 2
            n_angles = n2 * (n2 - 1) ÷ 2

            @testset "API and result fields" begin
                result = identify_gmm_moments(model2; moments=:cokurtosis, weighting=:two_step)
                @test result isa NonGaussianGMMResult{Float64}
                @test result isa AbstractNonGaussianSVAR
                @test size(result.B0) == (n2, n2)
                @test size(result.Q) == (n2, n2)
                @test length(result.theta) == n_angles
                @test size(result.vcov) == (n2 * n2, n2 * n2)
                @test size(result.se) == (n2, n2)
                @test all(s -> isnan(s) || s >= 0, result.se)
                @test size(result.shocks) == (size(model2.U, 1), n2)
                @test result.moments == :cokurtosis
                @test result.weighting == :two_step
                @test result.J >= 0
                @test isnan(result.J_pvalue) || (0 <= result.J_pvalue <= 1)
                @test length(result.varnames) == n2
                @test length(result.shock_names) == n2
                @test norm(result.Q' * result.Q - I) < 1e-8
                @test norm(result.B0 * result.B0' - model2.Sigma) / norm(model2.Sigma) < 1e-6
            end

            @testset "moment and weighting variants" begin
                for mom in (:coskewness, :cokurtosis, :both)
                    r = identify_gmm_moments(model2; moments=mom)
                    @test r.moments == mom
                    @test r isa NonGaussianGMMResult
                end
                r_cue = identify_gmm_moments(model2; moments=:cokurtosis, weighting=:cue)
                @test r_cue.weighting == :cue
                @test r_cue isa NonGaussianGMMResult
            end

            @testset "invalid kwargs" begin
                @test_throws ArgumentError identify_gmm_moments(model2; moments=:skewness)
                @test_throws ArgumentError identify_gmm_moments(model2; weighting=:identity)
                @test_throws ArgumentError identify_gmm_moments(model2; cov_type=:bootstrap)
            end

            @testset "show / report prints J and SEs" begin
                result = identify_gmm_moments(model2; moments=:both, weighting=:two_step)
                buf = IOBuffer()
                show(buf, result)
                txt = String(take!(buf))
                @test occursin("GMM", txt)
                @test occursin("J", txt)
                @test occursin("both", txt)
                @test occursin("two_step", txt)
                @test occursin("Std.Err.", txt)
            end

            @testset "registry and compute_Q" begin
                @test haskey(MEM.IDENTIFICATION_REGISTRY, :gmm_moments)
                @test MEM._needs_residuals(:gmm_moments)
                @test !MEM._is_set_identified(:gmm_moments)
                @test !MEM._is_partial(:gmm_moments)
                @test MEM._should_match_columns(:gmm_moments)
                Q = MEM.compute_Q(model2, :gmm_moments)
                @test size(Q) == (n2, n2)
                @test norm(Q' * Q - I) < 1e-6
                ir = irf(model2, 8; method=:gmm_moments)
                @test size(ir.values) == (8, n2, n2)
            end

            @testset "plot_result mixing heatmap" begin
                result = identify_gmm_moments(model2; moments=:cokurtosis)
                p = plot_result(result)
                @test occursin("Mixing Matrix", p.html)
                @test_throws ArgumentError plot_result(result; view=:shocks)
            end

            @testset "test_gaussian_shock_count" begin
                Tobs = 2000
                rng = Xoshiro(75021)
                n_s = 3
                shocks_two = randn(rng, Tobs, n_s)
                ν = 5.0
                shocks_two[:, 3] = rand(rng, TDist(ν), Tobs) .* sqrt((ν - 2) / ν)
                dummy_two = NonGaussianGMMResult{Float64}(
                    Matrix{Float64}(I, n_s, n_s), Matrix{Float64}(I, n_s, n_s),
                    zeros(3), Matrix{Float64}(I, 3, 3), zeros(n_s, n_s),
                    0.0, 1.0, :both, :two_step, shocks_two,
                    ["y$i" for i in 1:n_s], ["Shock $j" for j in 1:n_s])
                cnt_two = test_gaussian_shock_count(dummy_two)
                @test cnt_two isa IdentifiabilityTestResult{Float64}
                @test cnt_two.test_name == :gaussian_shock_count
                @test cnt_two.identified == false
                @test cnt_two.details[:n_gaussian] >= 2

                shocks_t = rand(rng, TDist(ν), Tobs, n_s) .* sqrt((ν - 2) / ν)
                dummy_t = NonGaussianGMMResult{Float64}(
                    Matrix{Float64}(I, n_s, n_s), Matrix{Float64}(I, n_s, n_s),
                    zeros(3), Matrix{Float64}(I, 3, 3), zeros(n_s, n_s),
                    0.0, 1.0, :cokurtosis, :two_step, shocks_t,
                    ["y$i" for i in 1:n_s], ["Shock $j" for j in 1:n_s])
                cnt_t = test_gaussian_shock_count(dummy_t)
                @test cnt_t.identified == true
                @test cnt_t.details[:n_gaussian] <= 1
            end
        end
    end

    @testset "SID-20 shock labels and structural_shocks" begin
        rng = Xoshiro(920)
        B_true = [1.2 0.35 -0.25; 0.20 1.05 0.40; -0.30 0.25 1.10]
        n3 = 3
        perm0 = [2, 3, 1]
        signs0 = [1, -1, 1]
        B_shuf = B_true[:, perm0] .* signs0'
        Q_shuf = Matrix{Float64}(I, n3, n3)[:, perm0] .* signs0'
        W_shuf = Matrix{Float64}(I, n3, n3)
        shocks_shuf = randn(rng, 20, n3)
        ica_shuf = ICASVARResult{Float64}(B_shuf, W_shuf, Q_shuf, shocks_shuf,
                                          :fastica, true, 1, 0.0)
        @test length(ica_shuf.shock_names) == n3
        @test ica_shuf.shock_names == ["Shock $j" for j in 1:n3]

        S = Int.(sign.(B_true))
        lab = label_shocks(ica_shuf; by=:restrictions, restrictions=S)
        @test lab isa ICASVARResult{Float64}
        @test lab.B0 ≈ B_true atol = 1e-12
        @test lab.Q ≈ Matrix{Float64}(I, n3, n3) atol = 1e-12

        lab_imp = label_shocks(ica_shuf; by=:max_impact)
        @test lab_imp.B0 ≈ B_true atol = 1e-12

        lab_ref = label_shocks(ica_shuf; by=:reference, B_ref=B_true)
        @test lab_ref.B0 ≈ B_true atol = 1e-12

        B_neg = copy(B_true)
        B_neg[:, 2] .*= -1
        @test B_neg[2, 2] < 0
        B_shuf_neg = B_neg[:, perm0] .* signs0'
        ica_neg = ICASVARResult{Float64}(B_shuf_neg, W_shuf, Q_shuf, shocks_shuf,
                                         :fastica, true, 1, 0.0)
        lab_neg = label_shocks(ica_neg; by=:reference, B_ref=B_neg)
        @test lab_neg.B0[2, 2] < 0
        @test lab_neg.B0 ≈ B_neg atol = 1e-12

        named = label_shocks(ica_shuf; by=:max_impact,
                             shock_names=["Demand", "Supply", "MP"])
        @test named.shock_names == ["Demand", "Supply", "MP"]
        buf = IOBuffer()
        show(buf, MIME("text/plain"), named)
        @test occursin("Demand", String(take!(buf)))
        p = plot_result(named)
        @test occursin("Demand", p.html)

        rs = SVARRestrictions(n3; signs=[
            sign_restriction(1, 1, :positive), sign_restriction(1, 2, :positive),
            sign_restriction(1, 3, :negative), sign_restriction(2, 1, :positive),
            sign_restriction(2, 2, :positive), sign_restriction(2, 3, :positive),
            sign_restriction(3, 1, :negative), sign_restriction(3, 2, :positive),
            sign_restriction(3, 3, :positive),
        ])
        lab_sv = label_shocks(ica_shuf; by=:restrictions, restrictions=rs)
        @test lab_sv.B0 ≈ B_true atol = 1e-12
        @test structural_shocks(named) == named.shocks

        n2 = 2
        L2 = [1.2 0.0; 0.4 1.1]
        Q2 = Matrix{Float64}(I, n2, n2)
        B2 = L2 * Q2
        theta0 = zeros(1)
        gmm0 = NonGaussianGMMResult{Float64}(
            B2, Q2, copy(theta0), Matrix{Float64}(I, 1, 1), zeros(n2, n2),
            0.0, 1.0, :cokurtosis, :two_step, randn(rng, 12, n2),
            ["y1", "y2"], ["Shock 1", "Shock 2"])
        B_swap = B2[:, [2, 1]]
        lab_g = @test_logs (:warn, r"det\(Q\)") match_mode = :any begin
            label_shocks(gmm0; by=:reference, B_ref=B_swap)
        end
        @test det(lab_g.Q) < 0
        @test lab_g.Q ≈ L2 \ lab_g.B0 atol = 1e-12
        @test lab_g.B0 ≈ B_swap atol = 1e-12
        @test all(isnan, lab_g.theta)

        ml_old = NonGaussianMLResult{Float64}(
            B_true, Matrix{Float64}(I, n3, n3), randn(rng, 12, n3), :student_t,
            -1.0, -2.0, Dict{Symbol,Any}(), zeros(n3, n3), zeros(n3, n3),
            true, 1, 1.0, 2.0)
        @test length(ml_old.shock_names) == n3
        @test structural_shocks(ml_old) == ml_old.shocks

        # DGP recovery: FastICA + sign-pattern labelling restores column order
        B_dgp = [1.0 0.35; -0.40 1.15]
        A = [0.4 * Matrix{Float64}(I, 2, 2)]
        Yd, _ = simulate_svar(B_dgp, A; Tobs=2000, shocks=:t, rng=Xoshiro(74920))
        md = estimate_var(Yd, 1)
        ica_d = identify_fastica(md; rng=Xoshiro(74921))
        Sd = Int.(sign.(B_dgp))
        lab_d = label_shocks(ica_d; by=:restrictions, restrictions=Sd)
        @test MEM._procrustes_distance(lab_d.B0, B_dgp) < 0.35
        lab_m = label_shocks(ica_d; by=:max_impact)
        @test MEM._procrustes_distance(lab_m.B0, B_dgp) < 0.35
    end

    @testset "SID-22 principled identification and overidentification tests" begin
        _suppress_warnings() do
            @testset "label-stability reports match fraction and no p-value" begin
                Y2 = randn(Xoshiro(75110), 180, 2)
                m2 = estimate_var(Y2, 1)
                stab = test_label_stability(m2; method=:fastica, n_boot=15,
                                            rng=Xoshiro(75111))
                @test stab isa IdentifiabilityTestResult{Float64}
                @test stab.test_name == :label_stability
                @test 0 <= stab.statistic <= 1
                @test isnan(stab.pvalue)
                @test stab.details[:match_fraction] == stab.statistic
                @test stab.details[:n_boot] > 0
                @test 0 <= stab.details[:n_identity] <= stab.details[:n_boot]
                buf = IOBuffer()
                show(buf, stab)
                txt = String(take!(buf))
                @test occursin("label_stability", txt)
                @test occursin("Match fraction", txt)
                @test !occursin("***", txt)
            end

            @testset "identity permutation is the match criterion" begin
                B = [1.2 0.3; 0.4 1.1]
                perm_id, _ = MEM._match_columns(B, B)
                @test perm_id == [1, 2]
                Bswap = B[:, [2, 1]]
                perm_sw, _ = MEM._match_columns(B, Bswap)
                @test perm_sw == [2, 1]
            end

            @testset "canonical identifiability diagnostics: ICA / hetero / non-Gaussian" begin
                Y2 = randn(Xoshiro(75120), 160, 2)
                m2 = estimate_var(Y2, 1)
                r = test_label_stability(m2; method=:fastica, n_boot=5,
                                         rng=Xoshiro(75121))
                @test r.test_name == :label_stability
                @test isnan(r.pvalue)

                Yh, rh = simulate_two_regime([1.0 0.0; 0.4 1.0],
                                             [0.4 * Matrix{Float64}(I, 2, 2)],
                                             [0.5, 3.0]; Tobs=400, split=0.5,
                                             rng=Xoshiro(75130))
                mh = estimate_var(Yh, 1)
                ev = identify_external_volatility(mh, rh[2:end]; regimes=2)
                r_ld = test_lambda_distinct(ev)
                @test r_ld isa NamedTuple
                @test !isempty(r_ld.pvalue_bonferroni) && all(isfinite, r_ld.pvalue_bonferroni)

                shocks_t = rand(Xoshiro(75140), TDist(5.0), 800, 3) .* sqrt(3 / 5)
                dummy = NonGaussianGMMResult{Float64}(
                    Matrix{Float64}(I, 3, 3), Matrix{Float64}(I, 3, 3),
                    zeros(3), Matrix{Float64}(I, 3, 3), zeros(3, 3),
                    0.0, 1.0, :cokurtosis, :two_step, shocks_t,
                    ["y$i" for i in 1:3], ["Shock $j" for j in 1:3])
                r_gsc = test_gaussian_shock_count(dummy)
                @test r_gsc.test_name == :gaussian_shock_count
                @test r_gsc.identified == true
                @test haskey(r_gsc.details, :jb_pvals_holm)
                @test haskey(r_gsc.details, :kurt_pvals)
                @test r_gsc.details[:n_gaussian] <= 1
            end

            @testset "shock independence/gaussianity dispatch including MS" begin
                Ym = randn(Xoshiro(75150), 220, 2)
                mm = estimate_var(Ym, 1)
                ms = identify_markov_switching(mm; n_regimes=2, n_starts=1,
                                               rng=Xoshiro(75151), max_iter=40)
                @test size(ms.shocks, 2) == 2
                @test size(ms.shocks, 1) == size(mm.U, 1)
                indep_ms = test_shock_independence(ms; max_lag=3, rng=Xoshiro(75152))
                @test indep_ms isa IdentifiabilityTestResult{Float64}
                @test indep_ms.test_name == :shock_independence
                @test 0 <= indep_ms.pvalue <= 1
                @test test_shock_gaussianity(ms).test_name == :shock_gaussianity

                garch = identify_garch(mm; max_iter=20)
                @test test_shock_independence(garch; max_lag=2,
                                              rng=Xoshiro(75153)).test_name == :shock_independence
                @test test_shock_gaussianity(garch).test_name == :shock_gaussianity

                st = identify_smooth_transition(mm, mm.U[:, 1])
                @test test_shock_gaussianity(st).test_name == :shock_gaussianity

                ev = identify_external_volatility(mm, vcat(fill(1, 110), fill(2, size(mm.U, 1) - 110)))
                @test size(ev.shocks, 1) == size(mm.U, 1)
                @test test_shock_independence(ev; max_lag=2,
                                              rng=Xoshiro(75154)).test_name == :shock_independence
            end

            @testset "overidentification: ML just-identified, AB LR, hetero LR + Wald & ICA fallback" begin
                Y2 = randn(Xoshiro(75160), 200, 2)
                m2 = estimate_var(Y2, 1)
                ml = identify_student_t(m2)
                oid_ml = test_overidentification(m2, ml)
                @test oid_ml.test_name == :overidentification
                @test get(oid_ml.details, :just_identified, false) == true
                @test oid_ml.pvalue == 1.0

                svar = estimate_svar(m2, recursive_pattern(2); rng=Xoshiro(75161))
                oid_ab = test_overidentification(m2, svar)
                @test oid_ab.test_name == :overidentification
                @test get(oid_ab.details, :method, nothing) == :lr
                @test oid_ab.details[:df] == svar.lr_df
                @test oid_ab.statistic ≈ svar.lr_stat
                @test oid_ab.pvalue ≈ svar.lr_pvalue
                @test get(oid_ab.details, :pattern, nothing) == :stored

                mask_b = [NaN 0.0; NaN NaN]
                oid_ab_mask = test_overidentification(m2, svar; restrictions=mask_b,
                                                      rng=Xoshiro(75162))
                @test get(oid_ab_mask.details, :pattern, nothing) == :reestimated
                @test oid_ab_mask.test_name == :overidentification
                @test_throws ArgumentError test_overidentification(svar; restrictions=mask_b)

                Yh, rh = simulate_two_regime([1.0 0.0; 0.45 1.0],
                                             [0.4 * Matrix{Float64}(I, 2, 2)],
                                             [0.4, 3.0]; Tobs=500, split=0.5,
                                             rng=Xoshiro(75170))
                mh = estimate_var(Yh, 1)
                ev = identify_external_volatility(mh, rh[2:end]; regimes=2)
                oid_ev = test_overidentification(mh, ev; restrictions=[NaN 0.0; NaN NaN])
                @test oid_ev.test_name == :overidentification
                @test get(oid_ev.details, :method, nothing) == :lr
                @test haskey(oid_ev.details, :wald_statistic)
                @test oid_ev.pvalue > 0.01

                Y2_ica = randn(Xoshiro(75180), 150, 2)
                m2_ica = estimate_var(Y2_ica, 1)
                ica2 = identify_fastica(m2_ica; rng=Xoshiro(75181))
                oid_ica = test_overidentification(m2_ica, ica2; n_boot=5, rng=Xoshiro(75182))
                @test oid_ica.details[:fallback] == :label_stability
                @test isnan(oid_ica.pvalue)
                # MV3-H8: ICA test_overidentification supports :cvm AND enforces restrictions via Wald
                ica_cvm = identify_cvm(m2_ica; seed=75183)
                oid_cvm = test_overidentification(m2_ica, ica_cvm; n_boot=5, rng=Xoshiro(75184))
                @test oid_cvm.details[:fallback] == :label_stability
                oid_ica_r = test_overidentification(m2_ica, ica2; restrictions=[NaN 0.0; NaN NaN])
                @test oid_ica_r.details[:method] === :wald
                @test isfinite(oid_ica_r.statistic) && oid_ica_r.statistic >= 0
                @test 0 <= oid_ica_r.pvalue <= 1
                buf = IOBuffer()
                show(buf, oid_ica)
                txt = String(take!(buf))
                @test occursin("label-stability", txt) || occursin("label_stability", txt)
            end
        end
    end

    @testset "v1.1.0 Non-Gaussian Dispatch, LMS/LL-GMM, QVAR & Diagnostics" begin
        _suppress_warnings() do
            sim_sv_t = dgp_ssvarma(Xoshiro(1107); T=90, Phi=[0.35 0.0; 0.0 0.30],
                                   Theta=zeros(2, 2, 0), C=[1.0 0.2; -0.15 0.9],
                                   dist=:student_t, nu=5.0)
            var_m = estimate_var(sim_sv_t.Y, 1)
            @test size(compute_Q(var_m, :cvm; max_iter=30, seed=11)) == (2, 2)
            @test size(compute_Q(var_m, :mixture_normal_asym; max_iter=30, seed=11)) == (2, 2)
            @test size(compute_Q(var_m, :lms; n_starts=1, max_iter=30, seed=11)) == (2, 2)

            lms1 = estimate_lms_svar(var_m; method=:full_ml, n_starts=1, max_iter=40, seed=11)
            lms3 = estimate_lms_svar(var_m; method=:three_step, n_starts=1, max_iter=40, seed=11)
            @test lms1 isa LMSSVARResult && lms3 isa LMSSVARResult
            @test test_svar_hypothesis(lms3, impact_linear_hypothesis([1.0 0.0]); method=:wald) isa SVARHypothesisTest
            @test test_svar_hypothesis(lms3, horizon_irf_hypothesis(2, [(0, 1, 2)]); method=:wald) isa SVARHypothesisTest
            h_mix = mixed_svar_hypothesis(short_run=impact_zero_hypothesis(2, [(1, 2)]))
            h_nl = nonlinear_svar_hypothesis(theta -> theta[3], 1)
            @test test_svar_hypothesis(lms3, h_mix; method=:lr) isa SVARHypothesisTest
            @test test_svar_hypothesis(lms3, h_nl; method=:lm) isa SVARHypothesisTest
            @test test_svar_hypothesis(lms3, recursiveness_hypothesis(2); bootstrap=:wild, n_boot=9, seed=11) isa SVARHypothesisTest
            @test diagnose_nongaussian_svar(lms3; lags=2) isa NonGaussianDiagnostics

            ll_it = estimate_lanne_luoto_gmm(var_m; weighting=:iterated, moment_selection=:rmsc_seq,
                                             n_starts=1, max_iter=30, seed=11)
            ll_cue = estimate_lanne_luoto_gmm(var_m; weighting=:cue, moment_selection=:none,
                                              n_starts=1, max_iter=30, seed=11)
            @test ll_it isa LanneLuotoGMMResult && ll_cue isa LanneLuotoGMMResult
            @test MEM._llgmm_covers_all_pairs([(1, 2)], 2)

            qv_bt = estimate_qvar(sim_sv_t.Y, 1, [0.25, 0.75]; cov_type=:bootstrap, n_boot=6, seed=11)
            @test length(vcov(qv_bt)) == 2 && size(confint(qv_bt)) == (6, 2, 2)
            qi_sim = irf(qv_bt, 4; method=:simulation, ci_method=:bootstrap, n_boot=6, seed=11)
            @test qi_sim isa QuantileImpulseResponse
        end
    end

end
