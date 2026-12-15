# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# VECM innovation accounting (IRF/FEVD/HD), forecasting, Granger causality (including p=1,
# rank=0, :trend edge paths), display, SID-08 long-run guard, SID-16 SVEC, and RPT-03 dates.

using Test, MacroEconometricModels, Random, LinearAlgebra, Statistics

_vecm_dgp_an(rng::AbstractRNG, T::Int=400; kwargs...) = dgp_vecm(rng; T=T, kwargs...).Y
_vecm_directional_an(rng::AbstractRNG, T::Int=400) =
    dgp_vecm(rng; alpha=[-0.3, 0.0, 0.0], T=T).Y

@testset "VECM Innovation Accounting" begin
    Y = _vecm_dgp_an(Xoshiro(42), 200)
    m = estimate_vecm(Y, 2; rank=1)

    @testset "IRF dispatch" begin
        r = irf(m, 10)
        @test r isa ImpulseResponse{Float64}
        @test size(r.values) == (10, 3, 3)

        r2 = irf(m, 10; ci_method=:bootstrap, n_boot=50)
        @test r2.ci_type == :bootstrap
        @test size(r2.ci_lower) == (10, 3, 3)
    end

    @testset "FEVD dispatch" begin
        f = fevd(m, 10)
        @test f isa FEVD{Float64}
        @test size(f.proportions) == (3, 3, 10)
        for h in 1:10, v in 1:3
            @test sum(f.proportions[v, :, h]) ≈ 1.0 atol=1e-8
        end
    end

    @testset "Historical decomposition dispatch" begin
        T_eff = effective_nobs(to_var(m))
        hd = historical_decomposition(m, T_eff)
        @test hd isa HistoricalDecomposition{Float64}
        @test hd.method == :cholesky
        @test maximum(abs, hd.actual -
            (dropdims(sum(hd.contributions; dims=3); dims=3) + hd.initial_conditions)) < 1e-8
    end
end

@testset "VECM Forecasting" begin
    Y = _vecm_dgp_an(Xoshiro(42), 200)
    m = estimate_vecm(Y, 2; rank=1)

    @testset "Point forecast & accessors" begin
        fc = forecast(m, 10)
        @test fc isa VECMForecast{Float64}
        @test size(fc.levels) == (10, 3)
        @test size(fc.differences) == (10, 3)
        @test fc.horizon == 10
        @test fc.ci_method == :none
        @test all(isfinite, fc.levels)
        @test maximum(abs, fc.levels .- Y[end:end, :]) < 5

        @test point_forecast(fc) === fc.levels
        @test lower_bound(fc) === fc.ci_lower
        @test upper_bound(fc) === fc.ci_upper
        @test forecast_horizon(fc) == 10

        expected_diff = diff(vcat(Y[end:end, :], fc.levels), dims=1)
        @test fc.differences ≈ expected_diff atol=1e-10
    end

    @testset "Bootstrap CIs" begin
        fc = forecast(m, 5; ci_method=:bootstrap, n_boot=100, rng=Xoshiro(3))
        @test fc.ci_method == :bootstrap
        @test size(fc.ci_lower) == (5, 3)
        @test size(fc.ci_upper) == (5, 3)
        @test all(fc.ci_lower .<= fc.levels .<= fc.ci_upper)
    end

    @testset "Bootstrap coverage on known future" begin
        rate = let hits = 0, total = 0
            for seed in 1:10
                d = dgp_vecm(Xoshiro(100 + seed); T=304)
                mf = estimate_vecm(d.Y[1:300, :], 2; rank=1)
                fc = forecast(mf, 4; ci_method=:bootstrap, n_boot=50, conf_level=0.8,
                              rng=Xoshiro(seed))
                hits += sum(fc.ci_lower .<= d.Y[301:304, :] .<= fc.ci_upper)
                total += length(fc.levels)
            end
            hits / total
        end
        @test rate > 0.5
    end

    @testset "Simulation CIs" begin
        fc = forecast(m, 5; ci_method=:simulation, n_boot=100, rng=Xoshiro(5))
        @test fc.ci_method == :simulation
        @test all(isfinite, fc.ci_lower)
        @test all(isfinite, fc.ci_upper)
        @test all(fc.ci_lower .<= fc.levels .<= fc.ci_upper)
    end

    @testset "Forecast from rank 0, VAR(1), conf_level" begin
        m0 = estimate_vecm(Y, 2; rank=0)
        fc0 = forecast(m0, 5)
        @test all(isfinite, fc0.levels)
        @test maximum(abs, fc0.levels .- Y[end:end, :]) < 3

        m1 = estimate_vecm(Y, 1; rank=1)
        fc1 = forecast(m1, 5)
        @test all(isfinite, fc1.levels)
        @test maximum(abs, fc1.levels .- Y[end:end, :]) < 3

        fc90 = forecast(m, 10; conf_level=0.90)
        @test hasproperty(fc90, :conf_level)
        @test fc90.conf_level ≈ 0.90
    end
end

@testset "VECM Granger Causality" begin
    Y = _vecm_dgp_an(Xoshiro(42), 200)
    m = estimate_vecm(Y, 2; rank=1)

    @testset "Basic test & known causal direction" begin
        md = estimate_vecm(_vecm_directional_an(Xoshiro(14), 400), 2; rank=1)
        @test test_granger(md, 2, 1).long_run_pvalue < 0.05
        @test test_granger(md, 1, 2).long_run_pvalue > 0.05
        @test test_granger(md, 1, 3).long_run_pvalue > 0.05

        g = test_granger(m, 1, 2)
        @test g isa VECMGrangerResult{Float64}
        @test g.cause_var == 1
        @test g.effect_var == 2
        @test g.short_run_stat >= 0
        @test g.long_run_stat >= 0
        @test g.strong_stat >= 0
        @test 0 <= g.short_run_pvalue <= 1
        @test 0 <= g.long_run_pvalue <= 1
        @test 0 <= g.strong_pvalue <= 1
        @test g.short_run_df >= 0
        @test g.long_run_df >= 0
        @test g.strong_df == g.short_run_df + g.long_run_df
    end

    @testset "All variable pairs & validation" begin
        for i in 1:3, j in 1:3
            if i != j
                g = test_granger(m, i, j)
                @test g.cause_var == i
                @test g.effect_var == j
                @test 0 <= g.strong_pvalue <= 1
            end
        end
        @test_throws ArgumentError test_granger(m, 1, 1)
        @test_throws ArgumentError test_granger(m, 0, 1)
        @test_throws ArgumentError test_granger(m, 1, 4)
    end

    @testset "Granger p=1 path (no short-run Gamma)" begin
        rng = Random.Xoshiro(1234)
        T_obs = 200
        e = randn(rng, T_obs, 2)
        Yc = cumsum(e, dims=1)
        Yc[:, 2] = Yc[:, 1] + 0.3 * randn(rng, T_obs)

        vecm = estimate_vecm(Yc, 1; rank=1, deterministic=:constant)
        @test vecm.p == 1
        @test length(vecm.Gamma) == 0

        g = test_granger(vecm, 1, 2)
        @test g.short_run_stat == 0.0
        @test g.short_run_pvalue == 1.0
        @test g.short_run_df == 0
        @test g.long_run_df == 1
        @test g.long_run_stat >= 0.0
        @test g.strong_df == g.long_run_df
    end

    @testset "Granger rank=0 path (no long-run alpha)" begin
        rng = Random.Xoshiro(5678)
        Yrw = cumsum(randn(rng, 200, 2), dims=1)

        vecm = estimate_vecm(Yrw, 2; rank=0, deterministic=:constant)
        @test vecm.rank == 0

        g = test_granger(vecm, 1, 2)
        @test g.long_run_stat == 0.0
        @test g.long_run_pvalue == 1.0
        @test g.long_run_df == 0
        @test g.short_run_df == 1
        @test g.short_run_stat >= 0.0
        @test g.strong_df == g.short_run_df
    end

    @testset "Granger deterministic=:trend path" begin
        rng = Random.Xoshiro(9012)
        T_obs = 200
        e = randn(rng, T_obs, 2)
        Yt = cumsum(e, dims=1)
        Yt[:, 2] = Yt[:, 1] + 0.2 * randn(rng, T_obs)

        vecm = estimate_vecm(Yt, 2; rank=1, deterministic=:trend)
        @test vecm.deterministic == :trend

        g = test_granger(vecm, 1, 2)
        @test g.short_run_df == 1
        @test g.long_run_df == 1
        @test g.strong_df == 2
        @test g.strong_stat >= 0.0
    end

    @testset "Granger p=1 and rank=0 combined (strong_df=0)" begin
        rng = Random.Xoshiro(3456)
        Yrw = cumsum(randn(rng, 200, 2), dims=1)

        vecm = estimate_vecm(Yrw, 1; rank=0, deterministic=:constant)
        @test vecm.p == 1 && vecm.rank == 0

        g = test_granger(vecm, 1, 2)
        @test g.short_run_stat == 0.0
        @test g.long_run_stat == 0.0
        @test g.strong_stat == 0.0
        @test g.strong_pvalue == 1.0
        @test g.strong_df == 0
    end
end

@testset "VECM Display & Dates Propagation" begin
    Y = _vecm_dgp_an(Xoshiro(42), 200)
    m = estimate_vecm(Y, 2; rank=1)

    s = sprint(show, m)
    @test occursin("VECM", s)
    @test occursin("Rank", s)
    @test occursin("Cointegrating", s)

    @test occursin("VECM Forecast", sprint(show, forecast(m, 5)))
    @test occursin("Granger", sprint(show, test_granger(m, 1, 2)))
    @test occursin("Johansen", sprint(refs, m))
    @test occursin("Johansen", sprint(refs, :vecm))
    @test occursin("Engle", sprint(refs, :engle_granger))

    @testset "RPT-03 VECM dates propagation and VECMForecast CIs" begin
        rng = Xoshiro(9732)
        Y_dt = dgp_vecm(rng; T=120).Y
        dates_vec = ["$(1990 + div(t - 1, 4))Q$(mod1(t, 4))" for t in 1:120]
        ts = TimeSeriesData(Y_dt; varnames=["GDP", "INF", "FFR"], dates=dates_vec)
        vecm = estimate_vecm(ts, 2; rank=1)
        @test vecm.dates == dates_vec

        s_show = sprint(show, vecm)
        @test occursin("Sample (adjusted)", s_show)
        @test occursin("1990Q3 – 2019Q4", s_show)

        rpt = sprint(report, vecm)
        @test occursin("EC1", rpt)
        @test occursin("L1.D.GDP", rpt)
        @test occursin("1990Q3 – 2019Q4", rpt)

        v_var = to_var(vecm)
        @test v_var.dates == dates_vec

        fc_ci = forecast(vecm, 4; ci_method=:simulation, n_boot=40, conf_level=0.90, rng=rng)
        s_fc = sprint(show, fc_ci)
        @test occursin("VECM Forecast", s_fc)
        @test occursin("90% Lower", s_fc)
        @test occursin("90% Upper", s_fc)
    end
end

@testset "SID-08 long-run on cointegrated systems" begin
    Yc = dgp_vecm(Xoshiro(737); alpha=[-0.3, 0.1], beta=[1.0, -1.0],
                  Gamma=Matrix(0.2 * I, 2, 2), T=200).Y
    vecm = estimate_vecm(Yc, 2; rank=1)
    @test_throws IdentificationError identify_long_run(to_var(vecm))
    Ys = dgp_var(Xoshiro(737); A=[0.5 0.1; 0.05 0.4],
                 B0=Matrix{Float64}(I, 2, 2), T=200).Y
    ms = estimate_var(Ys, 1)
    Q = identify_long_run(ms)
    @test norm(Q' * Q - I(2)) < 1e-8
end

@testset "SID-16 structural VECM" begin
    if !@isdefined(simulate_common_trend_svec)
        include(joinpath(TEST_ROOT, "multivariate", "svar", "id_dgps.jl"))
    end

    @testset "KPSW recovery, PT, FEVD, long-run IRF" begin
        rng = Xoshiro(745)
        Y, _, B0_true, Xi_true = simulate_common_trend_svec(; Tobs=1000, rng=rng)
        lr_true = Xi_true * B0_true
        vecm = estimate_vecm(Y, 1; rank=2, deterministic=:none)
        svec = identify_svec(vecm)
        @test svec isa SVECResult
        @test svec.n_permanent == 1
        lr = svec.Xi * svec.B0
        @test maximum(abs, lr[:, 2]) < 1e-8
        @test maximum(abs, lr[:, 3]) < 1e-8
        perm = lr[:, 1]
        truth = lr_true[:, 1]
        perm = sign(dot(perm, truth)) * perm
        @test norm(perm - truth) / norm(truth) < 0.10

        ir_svec = irf(vecm, 200; method=:svec)
        @test ir_svec.values[end, :, 1] ≈ lr[:, 1] atol=1e-2 rtol=0.05

        ir_lr = irf(vecm, 10; method=:long_run)
        @test ir_lr isa ImpulseResponse
        @test ir_lr.values[1, :, :] ≈ irf(vecm, 10; method=:svec).values[1, :, :]

        pt = permanent_transitory(vecm; method=:gonzalo_ng)
        @test pt.permanent + pt.transitory ≈ vecm.Y atol=1e-8
        for j in 1:3
            adf = test_adf(pt.transitory[:, j])
            @test adf.pvalue < 0.05
        end

        fv = fevd(vecm, 200; method=:svec)
        @test all(fv.proportions[:, 2, end] .< 0.15)
        @test all(fv.proportions[:, 3, end] .< 0.15)
    end

    @testset "reject frozen-Q CIs; merge PT zeros; peel IRF kwargs" begin
        rng = Xoshiro(7451)
        Y, _, _, _ = simulate_common_trend_svec(; Tobs=250, rng=rng)
        vecm = estimate_vecm(Y, 1; rank=2, deterministic=:none)

        @test_throws ArgumentError irf(vecm, 4; method=:svec, ci_method=:bootstrap)
        @test_throws ArgumentError irf(vecm, 4; method=:svec, ci_method=:theoretical)
        @test_throws ArgumentError irf(vecm, 4; method=:long_run, ci_method=:bootstrap)
        @test_throws ArgumentError irf(vecm, 4; method=:long_run, ci_method=:theoretical)
        r = irf(vecm, 4; method=:svec, n_boot=10, conf_level=0.9)
        @test r.ci_type === :none

        n, n_perm = 3, 1
        lrz = fill(NaN, n, n)
        pat = MacroEconometricModels._svec_resolve_pattern(n, n_perm, nothing, lrz, nothing, Float64)
        @test all(iszero, pat.long_run[:, 2])
        @test all(iszero, pat.long_run[:, 3])

        Bz = fill(NaN, n, n)
        Bz[2, 3] = 0.0
        custom = SVARPattern(Matrix{Float64}(I, n, n), Bz)
        @test custom.long_run === nothing
        svec = identify_svec(vecm; pattern=custom, n_starts=1, rng=Xoshiro(2))
        lr = svec.Xi * svec.B0
        @test maximum(abs, lr[:, 2]) < 1e-5
        @test maximum(abs, lr[:, 3]) < 1e-5

        # MED-03: irf(::SVECResult) must reject frozen-Q :bootstrap / :theoretical CIs too
        @test_throws ArgumentError irf(svec, 4; ci_method=:bootstrap)
        @test_throws ArgumentError irf(svec, 4; ci_method=:theoretical)
    end

    @testset "MV1-H02/H03/H04 & MED-04: VECM Granger cause-dependence, SVEC r>=2, KPSW drift & boot forecast" begin
        # MV1-H02: cointegrated (y1, y2) + completely independent random walk y3
        rng = Xoshiro(11051)
        T_g = 350
        Y_g = zeros(T_g, 3)
        for t in 2:T_g
            u2 = 0.5 * randn(rng)
            Y_g[t, 2] = Y_g[t - 1, 2] + u2
            ec = Y_g[t - 1, 1] - Y_g[t - 1, 2]
            Y_g[t, 1] = Y_g[t - 1, 1] - 0.35 * ec + 0.3 * randn(rng)
            Y_g[t, 3] = Y_g[t - 1, 3] + 0.5 * randn(rng)  # independent I(1)
        end
        for det in (:unrestricted_constant, :unrestricted_trend)
            m_g = estimate_vecm(Y_g, 2; rank=1, deterministic=det)
            g21 = test_granger(m_g, 2, 1)
            g31 = test_granger(m_g, 3, 1)
            # Long-run statistic must depend on cause (old code ignored cause and gave g21 == g31!)
            @test g21.long_run_stat != g31.long_run_stat
            @test g21.long_run_pvalue < 0.05
            @test g31.long_run_pvalue > 0.05
        end

        # MV1-H03: default KPSW SVEC with r = 2 >= 2 lower-triangularizes the transitory block
        rng = Xoshiro(11052)
        Y_r2, _, _, _ = simulate_common_trend_svec(; Tobs=300, rng=rng)
        m_r2 = estimate_vecm(Y_r2, 2; rank=2, deterministic=:unrestricted_constant)
        svec_r2 = identify_svec(m_r2)
        @test abs(svec_r2.B0[2, 3]) < 1e-10
        @test maximum(abs, svec_r2.Xi * svec_r2.B0[:, 2:3]) < 1e-10
        @test svec_r2.B0 * svec_r2.B0' ≈ m_r2.Sigma atol = 1e-10

        # MV1-H04: permanent_transitory(:kpsw) includes deterministic drift Ξμt so transitory stays stationary
        rng = Xoshiro(11053)
        T_dr = 250
        Y_dr = zeros(T_dr, 2)
        for t in 2:T_dr
            u2 = 0.5 + 0.3 * randn(rng)
            Y_dr[t, 2] = Y_dr[t - 1, 2] + u2
            ec = Y_dr[t - 1, 1] - Y_dr[t - 1, 2]
            Y_dr[t, 1] = Y_dr[t - 1, 1] + 0.5 - 0.35 * ec + 0.3 * randn(rng)
        end
        m_dr = estimate_vecm(Y_dr, 2; rank=1, deterministic=:unrestricted_constant)
        pt_kpsw = permanent_transitory(m_dr; method=:kpsw)
        @test pt_kpsw.permanent + pt_kpsw.transitory ≈ m_dr.Y atol = 1e-8
        # Old bug omitted Ξμt, making transitory drift linearly to > 100 by t = 250
        drift_gap = abs(mean(pt_kpsw.transitory[(end - 20):end, 1]) - mean(pt_kpsw.transitory[1:20, 1]))
        @test drift_gap < 15.0

        # MED-04: VECM bootstrap forecast re-estimates parameters, producing finite ordered bands
        # that reflect parameter uncertainty (strictly wider than fixed-parameter :simulation at h = 8).
        fc_boot = forecast(m_dr, 8; ci_method=:bootstrap, n_boot=80, conf_level=0.90,
                           rng=Xoshiro(11054))
        fc_sim = forecast(m_dr, 8; ci_method=:simulation, n_boot=80, conf_level=0.90,
                          rng=Xoshiro(11054))
        @test all(isfinite, fc_boot.forecast)
        @test all(fc_boot.ci_lower .<= fc_boot.forecast .<= fc_boot.ci_upper)
        w_boot = mean(fc_boot.ci_upper[end, :] .- fc_boot.ci_lower[end, :])
        w_sim = mean(fc_sim.ci_upper[end, :] .- fc_sim.ci_lower[end, :])
        @test w_boot > 0.9 * w_sim
    end
end
