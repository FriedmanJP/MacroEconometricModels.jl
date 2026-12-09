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

@testset "Non-Gaussian Identifiability Tests & SID-10 K-Regime ML" begin
    rng = Xoshiro(54321)
    n_obs = 300
    Y = randn(rng, n_obs, 3)
    model = estimate_var(Y, 2)

    @testset "Identifiability Tests" begin
        _suppress_warnings() do
            ica = identify_fastica(model)
            ml = identify_student_t(model)
            ml_mix = identify_mixture_normal(model)
            ml_sn = identify_skew_normal(model)

            @testset "Shock gaussianity - ICA & display" begin
                result = test_shock_gaussianity(ica)
                @test result isa IdentifiabilityTestResult{Float64}
                @test result.test_name == :shock_gaussianity
                @test result.statistic >= 0
                @test 0 <= result.pvalue <= 1
                @test haskey(result.details, :jb_stats)
                @test haskey(result.details, :jb_pvals)
                @test haskey(result.details, :n_gaussian)

                buf = IOBuffer()
                show(buf, result)
                s = String(take!(buf))
                @test occursin("Identifiability Test", s)
                @test occursin("shock_gaussianity", s)
                @test occursin("P-value", s)
            end

            @testset "Shock gaussianity - ML variants" begin
                r_t = test_shock_gaussianity(ml)
                @test r_t isa IdentifiabilityTestResult{Float64}
                @test r_t.test_name == :shock_gaussianity
                @test r_t.statistic >= 0 && 0 <= r_t.pvalue <= 1
                @test haskey(r_t.details, :jb_stats) && haskey(r_t.details, :jb_pvals)
                @test haskey(r_t.details, :n_gaussian)
                @test r_t.details[:method] == :student_t

                r_mix = test_shock_gaussianity(ml_mix)
                @test r_mix isa IdentifiabilityTestResult{Float64}
                @test r_mix.test_name == :shock_gaussianity
                @test r_mix.details[:method] == :mixture_normal

                r_sn = test_shock_gaussianity(ml_sn)
                @test r_sn isa IdentifiabilityTestResult{Float64}
            end

            @testset "Gaussian vs non-Gaussian LR" begin
                for dist in [:student_t, :mixture_normal, :pml, :skew_normal]
                    result = test_gaussian_vs_nongaussian(model; distribution=dist)
                    @test result isa IdentifiabilityTestResult{Float64}
                    @test result.test_name == :gaussian_vs_nongaussian
                    @test result.statistic >= 0
                    @test 0 <= result.pvalue <= 1
                    @test haskey(result.details, :df)
                end
            end

            @testset "Shock independence - ICA & ML variants" begin
                r_ica = test_shock_independence(ica; max_lag=5)
                @test r_ica isa IdentifiabilityTestResult{Float64}
                @test r_ica.test_name == :shock_independence
                @test r_ica.statistic >= 0 && 0 <= r_ica.pvalue <= 1
                @test haskey(r_ica.details, :cc_statistic)
                @test haskey(r_ica.details, :dcov_statistic)

                r_t = test_shock_independence(ml; max_lag=5, rng=Xoshiro(9100))
                @test r_t isa IdentifiabilityTestResult{Float64}
                @test r_t.test_name == :shock_independence
                @test r_t.statistic >= 0 && 0 <= r_t.pvalue <= 1
                @test haskey(r_t.details, :cc_statistic)
                @test haskey(r_t.details, :dcov_statistic)
                @test haskey(r_t.details, :max_lag)

                r_mix = test_shock_independence(ml_mix; max_lag=3)
                @test r_mix isa IdentifiabilityTestResult{Float64}
                @test r_mix.test_name == :shock_independence
            end

            @testset "Overidentification (ICA, ML, JADE)" begin
                r_ica = test_overidentification(model, ica; n_boot=19, rng=Xoshiro(75101))
                @test r_ica isa IdentifiabilityTestResult{Float64}
                @test r_ica.test_name == :overidentification
                @test r_ica.statistic >= 0
                @test isnan(r_ica.pvalue)
                @test get(r_ica.details, :fallback, nothing) == :label_stability
                @test haskey(r_ica.details, :match_fraction)
                @test haskey(r_ica.details, :n_boot)

                r_ml = test_overidentification(model, ml; n_boot=19, rng=Xoshiro(9111))
                @test r_ml isa IdentifiabilityTestResult{Float64}
                @test r_ml.test_name == :overidentification
                @test r_ml.statistic >= 0

                jade_res = identify_jade(model)
                r_jade = test_overidentification(model, jade_res; n_boot=15, rng=Xoshiro(9112))
                @test r_jade isa IdentifiabilityTestResult{Float64}
            end

            @testset "Label stability (fastica, jade, sobi)" begin
                r_fi = test_label_stability(model; method=:fastica, n_boot=19, rng=Xoshiro(75102))
                @test r_fi isa IdentifiabilityTestResult{Float64}
                @test r_fi.test_name == :label_stability
                @test 0 <= r_fi.statistic <= 1
                @test isnan(r_fi.pvalue)
                @test haskey(r_fi.details, :n_boot)
                @test haskey(r_fi.details, :match_fraction)

                for method in [:jade, :sobi]
                    result = test_label_stability(model; method=method, n_boot=15,
                                                  rng=Xoshiro(75103))
                    @test result isa IdentifiabilityTestResult{Float64}
                    @test result.test_name == :label_stability
                    @test 0 <= result.statistic <= 1
                    @test isnan(result.pvalue)
                    @test result.details[:method] == method
                    @test result.details[:n_boot] > 0
                end
            end
        end
    end

    @testset "SID-10 K-regime ML, SEs, and tests" begin
        n_sid = 2
        B_rec = [1.0 0.0; 0.5 1.0]
        Λ = [0.4, 3.0]
        A = [0.4 * Matrix{Float64}(I, n_sid, n_sid)]
        Ysid, regime = simulate_two_regime(B_rec, A, Λ; Tobs=800, split=0.5,
                                           rng=Xoshiro(739))
        modelsid = estimate_var(Ysid, 1)
        ri = regime[2:end]
        ev = identify_external_volatility(modelsid, ri; regimes=2)
        @test size(ev.se) == (n_sid, n_sid)
        @test all(isfinite, ev.se)
        @test all(ev.se .>= 0)

        w = test_lambda_distinct(ev; pairs=:all)
        @test w isa NamedTuple
        @test haskey(w, :statistic) && haskey(w, :pvalue_bonferroni)
        @test all(w.pvalue_bonferroni .>= 0)
        @test all(w.pvalue_bonferroni .<= 1)

        mask_true = [NaN 0.0; NaN NaN]
        mask_false = [NaN NaN; 0.0 NaN]
        lr_true = test_restrictions(ev, mask_true)
        lr_false = test_restrictions(ev, mask_false)
        @test lr_true.pvalue > 0.05
        @test lr_false.pvalue < 0.05

        ms = identify_markov_switching(modelsid; n_regimes=2, n_starts=2,
                                       rng=Xoshiro(739), max_iter=80)
        @test ms.classification_quality > 0
        ms2 = identify_markov_switching(modelsid; n_regimes=2, n_starts=2,
                                        rng=Xoshiro(739), max_iter=80)
        @test ms.B0 ≈ ms2.B0 atol=1e-8

        st = identify_smooth_transition(modelsid, modelsid.U[:, 1])
        garch = identify_garch(modelsid; max_iter=30)
        for r in (ev, ms, st, garch)
            buf = IOBuffer()
            show(buf, r)
            @test occursin("Std.Err.", String(take!(buf)))
        end

        nB2 = n_sid * n_sid
        pdim2 = nB2 + n_sid
        ev_empty = ExternalVolatilitySVARResult{Float64}(
            ev.B0, ev.Q, ev.Sigma_regimes, ev.Lambda, ev.regime_indices,
            ev.loglik, fill(NaN, n_sid, n_sid), zeros(Float64, 0, 0))
        ev_zero = ExternalVolatilitySVARResult{Float64}(
            ev.B0, ev.Q, ev.Sigma_regimes, ev.Lambda, ev.regime_indices,
            ev.loglik, fill(NaN, n_sid, n_sid), zeros(Float64, pdim2, pdim2))
        for rbad in (ev_empty, ev_zero)
            try
                wbad = test_lambda_distinct(rbad; pairs=:all)
                @test all(isnan, wbad.statistic)
                @test all(p -> isnan(p) || ismissing(p), wbad.pvalue)
            catch e
                @test e isa ArgumentError
            end
        end

        B_k3 = [1.0 0.0; 0.3 1.0]
        Λ_k3 = [[1.0, 1.0], [2.0, 2.0], [0.5, 4.0]]
        Σ_k3 = [B_k3 * Diagonal(λ) * B_k3' for λ in Λ_k3]
        pdim3 = n_sid * n_sid + n_sid * (length(Λ_k3) - 1)
        V_k3 = Matrix{Float64}(I, pdim3, pdim3) * 0.01
        ev_k3 = ExternalVolatilitySVARResult{Float64}(
            B_k3, Matrix{Float64}(I, n_sid, n_sid), Σ_k3, Λ_k3,
            [collect(1:3) for _ in 1:3], -10.0, fill(NaN, n_sid, n_sid), V_k3)
        w_k3 = test_lambda_distinct(ev_k3; pairs=[(1, 2)])
        @test isfinite(w_k3.pvalue[1])
        @test w_k3.pvalue[1] < 0.05

        n_g = size(garch.B0, 1)
        perm_g = collect(n_g:-1:1)
        g_perm = GARCHSVARResult{Float64}(
            garch.B0[:, perm_g], garch.Q[:, perm_g],
            garch.garch_params[perm_g, :], garch.cond_var[:, perm_g],
            garch.shocks[:, perm_g], garch.loglik, garch.converged,
            garch.iterations)
        mask_g = fill(NaN, n_g, n_g)
        mask_g[1, n_g] = 0.0
        lr_g0 = test_restrictions(garch, mask_g)
        lr_gp = test_restrictions(g_perm, mask_g)
        @test lr_g0.statistic ≈ lr_gp.statistic rtol=1e-6 atol=1e-8
    end

end
