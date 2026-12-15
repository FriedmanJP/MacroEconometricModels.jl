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

const _suppress_warnings = MacroEconometricModels._suppress_warnings
if !@isdefined(simulate_two_regime)
    include(joinpath(TEST_ROOT, "multivariate", "svar", "id_dgps.jl"))
end

@testset "Non-Gaussian SVAR Identification" begin
    rng = Xoshiro(54321)

    n_obs = 300
    Y = randn(rng, n_obs, 3)
    model = estimate_var(Y, 2)
    n = 3

    # Shared base identification fixtures on `model` (reused across sub-testsets)
    res_fastica_shared = _suppress_warnings() do
        identify_fastica(model; approach=:deflation)
    end
    res_t_shared = _suppress_warnings() do
        identify_student_t(model; n_starts=2, seed=42)
    end
    res_mix_shared = _suppress_warnings() do
        identify_mixture_normal(model; n_starts=2, seed=42)
    end
    res_pml_shared = _suppress_warnings() do
        identify_pml(model; n_starts=2, seed=42)
    end
    res_sn_shared = _suppress_warnings() do
        identify_skew_normal(model; n_starts=2, seed=42)
    end
    res_ms_shared = _suppress_warnings() do
        identify_markov_switching(model; n_regimes=2, n_starts=2, rng=Xoshiro(101))
    end
    res_garch_shared = _suppress_warnings() do
        identify_garch(model; max_iter=100)
    end
    s_shared = randn(Xoshiro(99), n_obs)
    res_st_shared = _suppress_warnings() do
        identify_smooth_transition(model, s_shared)
    end
    regime_shared = vcat(fill(1, 150), fill(2, 150))
    res_ev_shared = _suppress_warnings() do
        identify_external_volatility(model, regime_shared)
    end

    @testset "ICA-based Identification" begin
        _suppress_warnings() do
            @testset "FastICA deflation" begin
                result = res_fastica_shared
                @test result isa ICASVARResult{Float64}
                @test result.method == :fastica
                @test size(result.B0) == (n, n)
                @test size(result.W) == (n, n)
                @test size(result.Q) == (n, n)
                @test size(result.shocks) == (n_obs - 2, n)
                @test norm(result.Q' * result.Q - I) < 1e-6
                @test norm(result.B0 * result.B0' - model.Sigma) / norm(model.Sigma) < 0.5

                buf = IOBuffer()
                show(buf, result)
                @test occursin("ICA-SVAR", String(take!(buf)))
            end

            @testset "FastICA symmetric" begin
                result = identify_fastica(model; approach=:symmetric)
                @test result isa ICASVARResult{Float64}
                @test norm(result.Q' * result.Q - I) < 1e-6
            end

            @testset "FastICA contrasts" begin
                for contrast in [:logcosh, :exp, :kurtosis]
                    result = identify_fastica(model; contrast=contrast)
                    @test result isa ICASVARResult{Float64}
                    @test norm(result.Q' * result.Q - I) < 1e-6
                end
            end

            @testset "JADE" begin
                result = identify_jade(model)
                @test result isa ICASVARResult{Float64}
                @test result.method == :jade
                @test size(result.B0) == (n, n)
                @test norm(result.Q' * result.Q - I) < 1e-6
            end

            @testset "SOBI" begin
                result = identify_sobi(model; lags=1:5)
                @test result isa ICASVARResult{Float64}
                @test result.method == :sobi
                @test size(result.B0) == (n, n)
                @test norm(result.Q' * result.Q - I) < 1e-6
            end

            @testset "dCov" begin
                result = identify_dcov(model)
                @test result isa ICASVARResult{Float64}
                @test result.method == :dcov
                @test size(result.B0) == (n, n)
                @test norm(result.Q' * result.Q - I) < 1e-6
                @test result.objective >= 0
            end

            @testset "HSIC" begin
                result = identify_hsic(model)
                @test result isa ICASVARResult{Float64}
                @test result.method == :hsic
                @test size(result.B0) == (n, n)
                @test norm(result.Q' * result.Q - I) < 1e-6
            end
        end
    end

    @testset "Non-Gaussian ML Identification" begin
        _suppress_warnings() do
            @testset "Student-t" begin
                result = res_t_shared
                @test result isa NonGaussianMLResult{Float64}
                @test result.distribution == :student_t
                @test size(result.B0) == (n, n)
                @test size(result.Q) == (n, n)
                @test norm(result.Q' * result.Q - I) < 1e-6
                @test haskey(result.dist_params, :nu)
                @test length(result.dist_params[:nu]) == n
                @test all(result.dist_params[:nu] .> 2)
                @test result.loglik > -Inf
                @test size(result.se) == (n, n)
                @test result.aic > -Inf
                @test result.bic > -Inf

                buf = IOBuffer()
                show(buf, result)
                @test occursin("Non-Gaussian ML", String(take!(buf)))
            end

            @testset "Mixture normal" begin
                result = res_mix_shared
                @test result isa NonGaussianMLResult{Float64}
                @test result.distribution == :mixture_normal
                @test norm(result.Q' * result.Q - I) < 1e-6

                p_mix = result.dist_params[:p_mix]
                sigma1 = result.dist_params[:sigma1]
                for j in 1:n
                    sigma2_sq = (1.0 - p_mix[j] * sigma1[j]^2) / (1.0 - p_mix[j])
                    @test sigma2_sq > 0
                end
            end

            @testset "Mixture normal (asymmetric)" begin
                r_asym = identify_mixture_normal(model; asymmetric=true, n_starts=2, seed=42)
                @test r_asym isa NonGaussianMLResult{Float64}
                @test r_asym.distribution == :mixture_normal_asym
                @test norm(r_asym.Q' * r_asym.Q - I) < 1e-6
                @test r_asym.dist_params[:vcov_type] == :sandwich
                @test length(r_asym.dist_params[:all_params]) == 3 * n

                p_m = r_asym.dist_params[:p_mix]
                mu1 = r_asym.dist_params[:mu1]
                mu2 = r_asym.dist_params[:mu2]
                s1 = r_asym.dist_params[:sigma1]
                s2 = r_asym.dist_params[:sigma2]
                for j in 1:n
                    @test 0.0 < p_m[j] < 1.0
                    @test s1[j] > 0.0 && s2[j] > 0.0
                    @test p_m[j] * mu1[j] + (1.0 - p_m[j]) * mu2[j] ≈ 0.0 atol = 1e-12
                    @test p_m[j] * (mu1[j]^2 + s1[j]^2) + (1.0 - p_m[j]) * (mu2[j]^2 + s2[j]^2) ≈ 1.0 atol = 1e-12
                end

                r_asym2 = identify_mixture_normal(model; asymmetric=true, n_starts=2, seed=42)
                @test r_asym.B0 ≈ r_asym2.B0
                @test r_asym.loglik ≈ r_asym2.loglik

                B_flip = copy(r_asym.B0)
                B_flip[:, 1] .*= -1.0
                r_lab = label_shocks(r_asym; by=:reference, B_ref=B_flip)
                @test r_lab.dist_params[:mu1][1] ≈ -r_asym.dist_params[:mu1][1]
                @test r_lab.dist_params[:mu2][1] ≈ -r_asym.dist_params[:mu2][1]
                @test r_lab.dist_params[:mu1][2] ≈ r_asym.dist_params[:mu1][2]

                lr_asym = test_gaussian_vs_nongaussian(model; distribution=:mixture_normal_asym)
                @test lr_asym.details[:df] == 3 * n
            end

            @testset "PML" begin
                result = res_pml_shared
                @test result isa NonGaussianMLResult{Float64}
                @test result.distribution == :pml
                @test haskey(result.dist_params, :kappa)
                @test haskey(result.dist_params, :nu)
            end

            @testset "Skew normal" begin
                result = res_sn_shared
                @test result isa NonGaussianMLResult{Float64}
                @test result.distribution == :skew_normal
                @test haskey(result.dist_params, :alpha)
                @test norm(result.Q' * result.Q - I) < 1e-6
            end

            @testset "Unified dispatcher" begin
                for dist in [:student_t, :mixture_normal, :mixture_normal_asym, :pml, :skew_normal]
                    result = identify_nongaussian_ml(model; distribution=dist, n_starts=1, max_iter=80, seed=42)
                    @test result isa NonGaussianMLResult{Float64}
                    @test result.distribution == dist
                end
                r_disp = identify_nongaussian_ml(model; distribution=:mixture_normal,
                                                 asymmetric=true, n_starts=1, max_iter=80, seed=42)
                @test r_disp.distribution == :mixture_normal_asym

                for vt in (:auto, :hessian, :sandwich, :opg)
                    rv = identify_pml(model; cov_type=vt, n_starts=1, max_iter=80, seed=42)
                    @test all(isfinite, rv.se)
                    expected_vt = vt === :auto ? :sandwich : vt
                    @test rv.dist_params[:vcov_type] == expected_vt
                end
                @test res_t_shared.dist_params[:vcov_type] == :hessian
                @test res_sn_shared.dist_params[:vcov_type] == :hessian
                @test res_mix_shared.dist_params[:vcov_type] == :sandwich
                @test_throws ArgumentError identify_student_t(model; cov_type=:bogus)
                @test_throws ArgumentError identify_student_t(model; n_starts=0)
            end
        end
    end

    @testset "Heteroskedasticity Identification" begin
        _suppress_warnings() do
            @testset "Markov-switching" begin
                result = res_ms_shared
                @test result isa MarkovSwitchingSVARResult{Float64}
                @test size(result.B0) == (n, n)
                @test size(result.Q) == (n, n)
                @test length(result.Sigma_regimes) == 2
                @test all(size(S) == (n, n) for S in result.Sigma_regimes)
                @test size(result.regime_probs) == (n_obs - 2, 2)
                @test size(result.transition_matrix) == (2, 2)
                @test result.n_regimes == 2
                @test result.loglik > -Inf
                @test all(sum(result.regime_probs, dims=2) .≈ 1.0)
                @test all(isapprox.(sum(result.transition_matrix, dims=2), 1.0, atol=1e-6))
                @test size(result.se) == (n, n)
                @test all(s -> isnan(s) || s >= 0, result.se)
                @test 0 < result.classification_quality <= 1

                buf = IOBuffer()
                show(buf, result)
                txt = String(take!(buf))
                @test occursin("Markov-Switching", txt)
                @test occursin("Std.Err.", txt)
            end

            @testset "GARCH" begin
                result = res_garch_shared
                @test result isa GARCHSVARResult{Float64}
                @test size(result.B0) == (n, n)
                @test size(result.garch_params) == (n, 3)
                @test size(result.cond_var) == (n_obs - 2, n)
                @test size(result.shocks) == (n_obs - 2, n)
                @test all(result.cond_var .> 0)
                @test all(result.garch_params[:, 1] .> 0)
                @test all(result.garch_params[:, 2] .>= 0)
                @test all(result.garch_params[:, 3] .>= 0)

                L = MacroEconometricModels.safe_cholesky(model.Sigma)
                @test Matrix(L) * result.Q ≈ result.B0 atol=1e-10
                @test norm(result.Q' * result.Q - I) < 1e-10
                @test size(result.se) == (n, n)
                @test all(s -> isnan(s) || s >= 0, result.se)

                buf = IOBuffer()
                show(buf, result)
                txt = String(take!(buf))
                @test occursin("GARCH-SVAR", txt)
                @test occursin("Std.Err.", txt)
            end

            @testset "Smooth transition" begin
                result = res_st_shared
                @test result isa SmoothTransitionSVARResult{Float64}
                @test size(result.B0) == (n, n)
                @test length(result.Sigma_regimes) == 2
                @test result.gamma > 0
                @test length(result.G_values) == n_obs - 2
                @test all(0 .<= result.G_values .<= 1)
                @test size(result.se) == (n, n)
                @test size(result.vcov, 1) == size(result.vcov, 2)
                @test all(s -> isnan(s) || s >= 0, result.se)

                buf = IOBuffer()
                show(buf, result)
                txt = String(take!(buf))
                @test occursin("Smooth-Transition", txt)
                @test occursin("Std.Err.", txt)
            end

            @testset "External volatility" begin
                result = res_ev_shared
                @test result isa ExternalVolatilitySVARResult{Float64}
                @test size(result.B0) == (n, n)
                @test length(result.Sigma_regimes) == 2
                @test length(result.Lambda) == 2
                @test length(result.regime_indices) == 2
                @test result.loglik > -Inf
                @test size(result.se) == (n, n)
                @test all(s -> isnan(s) || s >= 0, result.se)

                buf = IOBuffer()
                show(buf, result)
                txt = String(take!(buf))
                @test occursin("External Volatility", txt)
                @test occursin("Std.Err.", txt)
            end
        end
    end

    @testset "compute_Q Integration" begin
        _suppress_warnings() do
            for method in [:fastica, :jade, :sobi, :dcov, :hsic, :cvm]
                Q = MacroEconometricModels.compute_Q(model, method; horizon=10)
                @test size(Q) == (n, n)
                @test norm(Q' * Q - I) < 1e-4
            end

            for method in [:student_t, :mixture_normal, :pml, :skew_normal]
                Q = MacroEconometricModels.compute_Q(model, method; horizon=10)
                @test size(Q) == (n, n)
                @test norm(Q' * Q - I) < 1e-4
            end

            for method in [:markov_switching, :garch]
                Q = MacroEconometricModels.compute_Q(model, method; horizon=10)
                @test size(Q) == (n, n)
            end

            irf_result = irf(model, 10; method=:fastica)
            @test size(irf_result.values) == (10, n, n)
        end
    end

    @testset "Type Hierarchy" begin
        _suppress_warnings() do
            @test AbstractNormalityTest <: StatsAPI.HypothesisTest
            @test AbstractNonGaussianSVAR isa DataType

            @test res_fastica_shared isa AbstractNonGaussianSVAR
            @test res_t_shared isa AbstractNonGaussianSVAR
            @test res_ms_shared isa AbstractNonGaussianSVAR
            @test res_garch_shared isa AbstractNonGaussianSVAR
            @test res_st_shared isa AbstractNonGaussianSVAR
            @test res_ev_shared isa AbstractNonGaussianSVAR
        end
    end

    @testset "Bivariate model" begin
        _suppress_warnings() do
            Y2 = randn(rng, 200, 2)
            model2 = estimate_var(Y2, 1)

            ica2 = identify_fastica(model2)
            @test size(ica2.B0) == (2, 2)
            @test norm(ica2.Q' * ica2.Q - I) < 1e-6

            ml2 = identify_student_t(model2)
            @test size(ml2.B0) == (2, 2)

            ms2 = identify_markov_switching(model2)
            @test size(ms2.B0) == (2, 2)
        end
    end

    @testset "FastICA symmetric + contrasts" begin
        _suppress_warnings() do
            for contrast in [:exp, :kurtosis]
                result = identify_fastica(model; approach=:symmetric, contrast=contrast)
                @test result isa ICASVARResult{Float64}
                @test norm(result.Q' * result.Q - I) < 1e-6
            end
        end
    end

    @testset "SOBI with different lag ranges" begin
        _suppress_warnings() do
            result_short = identify_sobi(model; lags=1:3)
            @test result_short isa ICASVARResult{Float64}
            @test result_short.method == :sobi

            result_long = identify_sobi(model; lags=1:20)
            @test result_long isa ICASVARResult{Float64}
        end
    end

    @testset "HSIC with explicit sigma" begin
        _suppress_warnings() do
            result = identify_hsic(model; sigma=2.0)
            @test result isa ICASVARResult{Float64}
            @test result.method == :hsic
        end
    end

    @testset "Markov-switching with 3 regimes" begin
        _suppress_warnings() do
            result = identify_markov_switching(model; n_regimes=3, max_iter=50)
            @test result isa MarkovSwitchingSVARResult{Float64}
            @test result.n_regimes == 3
            @test length(result.Sigma_regimes) == 3
            @test size(result.transition_matrix) == (3, 3)
        end
    end

    @testset "External volatility with 3 regimes and small regime validation" begin
        _suppress_warnings() do
            regime3 = vcat(fill(1, 100), fill(2, 100), fill(3, 100))
            result = identify_external_volatility(model, regime3; regimes=3)
            @test result isa ExternalVolatilitySVARResult{Float64}
            @test length(result.Sigma_regimes) == 3
            @test length(result.Lambda) == 3

            regime_small = vcat(fill(1, 149), fill(2, 149), fill(3, 2))
            @test_throws ArgumentError identify_external_volatility(model, regime_small; regimes=3)
            # M-6: invalid regime label outside 1:K throws ArgumentError
            regime_bad = vcat(fill(1, 150), fill(2, 149), [9])
            @test_throws ArgumentError identify_external_volatility(model, regime_bad; regimes=2)
        end
    end

    @testset "SID-09 smooth-transition joint ML" begin
        rng = Xoshiro(738)
        m = estimate_var(randn(rng, 80, 2), 1)
        @test_throws ArgumentError identify_external_volatility(m, vcat(fill(1, 78), fill(2, 2)))
        m3 = estimate_var(randn(rng, 120, 2), 1)
        ri3 = vcat(fill(1, 40), fill(2, 40), fill(3, 40))
        ev3 = identify_external_volatility(m3, ri3; regimes=3)
        @test length(ev3.Lambda) == 3
        @test size(ev3.se) == (2, 2)
        st = identify_smooth_transition(m, randn(rng, size(m.U, 1)))
        @test size(st.se) == (2, 2)
        @test st.vcov isa AbstractMatrix
        B0_reid, _, _ = MacroEconometricModels._eigendecomposition_id(
            Matrix(st.Sigma_regimes[1]), Matrix(st.Sigma_regimes[2]))
        @test norm(st.B0 - B0_reid) < 1e-6
    end

    @testset "Smooth transition edge cases, GARCH max_iter=1, 4-variable scalability" begin
        _suppress_warnings() do
            rng = Xoshiro(99999)
            s_edge = abs.(randn(rng, n_obs)) .+ 5.0
            result_st = identify_smooth_transition(model, s_edge)
            @test result_st isa SmoothTransitionSVARResult{Float64}
            @test result_st.gamma > 0

            result_g = identify_garch(model; max_iter=1)
            @test result_g isa GARCHSVARResult{Float64}
            @test result_g.iterations == 1

            rng = Xoshiro(55555)
            Y4 = randn(rng, 200, 4)
            model4 = estimate_var(Y4, 1)
            ica4 = identify_fastica(model4)
            @test size(ica4.B0) == (4, 4)
            @test norm(ica4.Q' * ica4.Q - I) < 1e-4

            ml4 = identify_student_t(model4; max_iter=100)
            @test size(ml4.B0) == (4, 4)
        end
    end

    # =========================================================================
    # Integration Tests: Non-Gaussian through FEVD / HD / BVAR / LP
    # =========================================================================

    @testset "Non-Gaussian FEVD & HD Integration" begin
        _suppress_warnings() do
            for method in [:fastica, :student_t, :markov_switching]
                f = fevd(model, 10; method=method)
                @test f isa MacroEconometricModels.FEVD
                @test size(f.proportions) == (n, n, 10)
                for h in 1:10, i in 1:n
                    @test sum(f.proportions[i, :, h]) ≈ 1.0 atol=1e-10
                end
            end

            T_eff = n_obs - 2
            for method in [:fastica, :student_t]
                hd_r = historical_decomposition(model, T_eff; method=method)
                @test hd_r isa MacroEconometricModels.HistoricalDecomposition
                @test verify_decomposition(hd_r)
                @test hd_r.method == method
            end
        end
    end

    @testset "compute_Q new methods & Hetero-ID through irf/fevd/hd" begin
        _suppress_warnings() do
            Q_ngml = MacroEconometricModels.compute_Q(model, :nongaussian_ml; horizon=10)
            @test size(Q_ngml) == (n, n)
            @test norm(Q_ngml' * Q_ngml - I) < 1e-4

            tv = randn(rng, n_obs)
            Q_st = MacroEconometricModels.compute_Q(model, :smooth_transition; horizon=10,
                                                     transition_var=tv)
            @test size(Q_st) == (n, n)

            ri = vcat(fill(1, 150), fill(2, 150))
            Q_ev = MacroEconometricModels.compute_Q(model, :external_volatility; horizon=10,
                                                     regime_indicator=ri)
            @test size(Q_ev) == (n, n)

            @test_throws ArgumentError MacroEconometricModels.compute_Q(model, :smooth_transition; horizon=10)
            @test_throws ArgumentError MacroEconometricModels.compute_Q(model, :external_volatility; horizon=10)

            T_eff = n_obs - 2
            irf_st = irf(model, 10; method=:smooth_transition, transition_var=tv)
            @test irf_st isa MacroEconometricModels.ImpulseResponse
            @test size(irf_st.values) == (10, n, n)
            fevd_st = fevd(model, 10; method=:smooth_transition, transition_var=tv)
            @test fevd_st isa MacroEconometricModels.FEVD
            hd_st = historical_decomposition(model, T_eff; method=:smooth_transition, transition_var=tv)
            @test hd_st isa MacroEconometricModels.HistoricalDecomposition
            @test verify_decomposition(hd_st)

            irf_ev = irf(model, 10; method=:external_volatility, regime_indicator=ri)
            @test irf_ev isa MacroEconometricModels.ImpulseResponse
            fevd_ev = fevd(model, 10; method=:external_volatility, regime_indicator=ri)
            @test fevd_ev isa MacroEconometricModels.FEVD
            hd_ev = historical_decomposition(model, T_eff; method=:external_volatility, regime_indicator=ri)
            @test hd_ev isa MacroEconometricModels.HistoricalDecomposition
            @test verify_decomposition(hd_ev)
        end
    end

    @testset "BVAR & Structural LP Non-Gaussian Integration" begin
        _suppress_warnings() do
            post = estimate_bvar(Y, 2; n_draws=30, rng=Xoshiro(77777))
            for method in [:fastica, :student_t]
                irf_r = irf(post, 10; method=method)
                @test irf_r isa MacroEconometricModels.BayesianImpulseResponse
                f = fevd(post, 10; method=method)
                @test f isa MacroEconometricModels.BayesianFEVD
                hd_r = historical_decomposition(post, n_obs - 2; data=Y, method=method)
                @test hd_r isa MacroEconometricModels.BayesianHistoricalDecomposition
            end

            rng = Xoshiro(88888)
            Y_lp = randn(rng, 200, 3)
            for method in [:fastica, :student_t]
                slp = estimate_structural_lp(Y_lp, 8; method=method, lags=2)
                @test slp isa MacroEconometricModels.StructuralLP
                @test slp.method == method
                f = fevd(slp, 8)
                @test f isa MacroEconometricModels.LPFEVD
                T_eff_lp = size(Y_lp, 1) - 2
                hd_r = historical_decomposition(slp, T_eff_lp)
                @test hd_r isa MacroEconometricModels.HistoricalDecomposition
            end
        end
    end

    @testset "Cramér-von Mises ICA (identify_cvm) & ICA Asymptotic SEs" begin
        _suppress_warnings() do
            @test !(:manifest in fieldnames(ICASVARResult{Float64}))

            B_bc = [1.0 0.2; 0.0 1.0]
            W_bc = inv(B_bc)
            Q_bc = Matrix{Float64}(I, 2, 2)
            S_bc = randn(Xoshiro(907801), 20, 2)
            r8 = ICASVARResult(B_bc, W_bc, Q_bc, S_bc, :fastica, true, 5, 0.1)
            r9 = ICASVARResult{Float64}(B_bc, W_bc, Q_bc, S_bc, :jade, true, 4, 0.2, ["S1", "S2"])
            @test r8 isa ICASVARResult{Float64} && size(r8.vcov) == (0, 0) && all(isnan, r8.se)
            @test r9 isa ICASVARResult{Float64} && size(r9.vcov) == (0, 0) && all(isnan, r9.se)

            B_true2 = [1.0 0.35; -0.45 1.1]
            A_true2 = [[0.45 0.08; -0.05 0.40]]
            Yt, _ = simulate_svar(B_true2, A_true2; Tobs=500, shocks=:t, rng=Xoshiro(907802))
            mt = estimate_var(Yt, 1)
            rt = identify_cvm(mt; seed=907803)
            @test rt isa ICASVARResult{Float64}
            @test rt.method === :cvm
            @test size(rt.B0) == (2, 2)
            @test norm(rt.Q' * rt.Q - I) < 1e-6
            @test MacroEconometricModels._procrustes_distance(rt.B0, B_true2) < 0.12

            rt2 = identify_cvm(mt; seed=907803)
            @test rt.B0 == rt2.B0 && rt.vcov == rt2.vcov

            Ysk, _ = simulate_svar(B_true2, A_true2; Tobs=500, shocks=:skewnormal, rng=Xoshiro(907804))
            msk = estimate_var(Ysk, 1)
            rsk = identify_cvm(msk; seed=907805)
            @test MacroEconometricModels._procrustes_distance(rsk.B0, B_true2) < 0.12

            B_true3 = [1.0 0.2 -0.15; 0.3 0.9 0.25; -0.2 0.15 1.1]
            A_true3 = [0.4 * Matrix{Float64}(I, 3, 3)]
            Y3, _ = simulate_svar(B_true3, A_true3; Tobs=500, shocks=:t, rng=Xoshiro(907806))
            m3 = estimate_var(Y3, 1)
            r3_cvm = identify_cvm(m3; max_iter=200, n_starts=3, seed=907807)
            @test size(r3_cvm.vcov) == (9, 9) && size(r3_cvm.se) == (3, 3)
            @test MacroEconometricModels._procrustes_distance(r3_cvm.B0, B_true3) < 0.35

            Y3_sk, _ = simulate_svar(B_true3, A_true3; Tobs=800, shocks=:skewnormal, rng=Xoshiro(907810))
            r3_sk = identify_cvm(estimate_var(Y3_sk, 1); max_iter=200, n_starts=3, seed=907811)
            @test MacroEconometricModels._procrustes_distance(r3_sk.B0, B_true3) < 0.12

            for fn in (identify_fastica, identify_jade, identify_sobi,
                       identify_dcov, identify_hsic, identify_cvm)
                ri = fn === identify_cvm ? fn(mt; seed=907808) :
                     (fn === identify_fastica || fn === identify_hsic) ? fn(mt; seed=907808) : fn(mt)
                @test size(ri.vcov) == (4, 4)
                @test size(ri.se) == (2, 2)
                @test all(isfinite, ri.vcov)
                @test isposdef(Symmetric(ri.vcov))
                @test all(isfinite, ri.se) && all(>=(0.0), ri.se)
                # MV3-H2: W * B0 == I to machine precision for all 6 ICA methods
                @test norm(ri.W * ri.B0 - I(2)) < 1e-12
                @test StatsAPI.vcov(ri) === ri.vcov
                @test isapprox(StatsAPI.stderror(ri), vec(ri.se); atol=1e-12)

                buf_s = IOBuffer()
                show(buf_s, ri)
                txt_s = String(take!(buf_s))
                @test occursin("Structural Impact Matrix", txt_s) || occursin("B0", txt_s) || occursin("ICA-SVAR", txt_s)
                @test !occursin("NaN", txt_s)

                rl = label_shocks(ri; by=:reference, B_ref=[0.0 1.0; -1.0 0.0], shock_names=["A", "B"])
                @test size(rl.vcov) == (4, 4) && size(rl.se) == (2, 2)
                @test norm(rl.W * rl.B0 - I(2)) < 1e-12
                @test isapprox(sqrt.(diag(rl.vcov)), vec(rl.se); atol=1e-10)
            end

            # MV3-H1: ICA SEs are strictly 1-homogeneous under Y -> 100Y
            mt_100 = estimate_var(100.0 .* mt.Y, 1)
            r_j1 = identify_jade(mt)
            r_j100 = identify_jade(mt_100)
            @test isapprox(r_j100.B0, 100.0 .* r_j1.B0; rtol=1e-6)
            @test isapprox(r_j100.se, 100.0 .* r_j1.se; rtol=1e-5)

            # M-1, M-2, M-3: enum & lag validation
            @test_throws ArgumentError identify_fastica(mt; approach=:bogus)
            @test_throws ArgumentError identify_fastica(mt; max_iter=0)
            @test_throws ArgumentError identify_hsic(mt; kernel=:bogus)
            @test_throws ArgumentError identify_hsic(mt; sigma=-1.0)
            r_lap = identify_hsic(mt; kernel=:laplace, max_iter=40, seed=907812)
            @test r_lap isa ICASVARResult{Float64}
            @test norm(r_lap.W * r_lap.B0 - I(2)) < 1e-12
            @test_throws ArgumentError identify_sobi(mt; lags=Int[])
            @test_throws ArgumentError identify_sobi(mt; lags=[0, 1])

            # MV3-C1: standardized skew-normal ML recovers nonzero α and B0 on Exponential(1) - 1 shocks
            let rng = Xoshiro(907813)
                B_sk = [1.0 0.4; -0.3 1.0]
                E_exp = rand(rng, Exponential(1.0), 800, 2) .- 1.0
                Y_exp = zeros(800, 2)
                u_exp = E_exp * B_sk'
                for t in 2:800
                    Y_exp[t, :] = 0.3 .* Y_exp[t - 1, :] .+ u_exp[t, :]
                end
                m_exp = estimate_var(Y_exp, 1)
                r_sn = identify_skew_normal(m_exp; n_starts=3, seed=907814)
                @test all(abs.(r_sn.dist_params[:alpha]) .> 1.0)
                @test MacroEconometricModels._procrustes_distance(r_sn.B0, B_sk) < 0.25
            end

            m_f32 = VARModel(Float32.(mt.Y), mt.p, Float32.(mt.B), Float32.(mt.U),
                             Float32.(mt.Sigma), Float32(mt.aic), Float32(mt.bic),
                             Float32(mt.hqic), mt.varnames)
            r_f32 = identify_cvm(m_f32; seed=907809)
            @test r_f32 isa ICASVARResult{Float32}
            @test all(isfinite, r_f32.se)
        end
    end

end
