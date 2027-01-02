# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using Random
using Statistics
using StatsAPI

@testset "Unit Root Tests — Zivot-Andrews, Ng-Perron, Summary & Guards" begin

    rng = Random.Xoshiro(12345)

    function _gen_stationary(n::Int; rho::Float64=0.5, rng::AbstractRNG=rng)
        y = zeros(n)
        y[1] = randn(rng)
        for t in 2:n
            y[t] = rho * y[t-1] + randn(rng)
        end
        y
    end

    _gen_random_walk(n::Int; rng::AbstractRNG=rng) = cumsum(randn(rng, n))

    # ==========================================================================
    # Zivot-Andrews Test
    # ==========================================================================

    @testset "Zivot-Andrews Test" begin
        rng = Random.Xoshiro(15001)
        y_break = vcat(randn(rng, 75), randn(rng, 75) .+ 3.0)

        result = test_za(y_break; trend=:constant)
        @test result isa ZAResult
        @test hasfield(ZAResult, :statistic)
        @test hasfield(ZAResult, :break_index)
        @test hasfield(ZAResult, :break_fraction)
        @test result.regression == :constant
        @test 0 < result.break_fraction < 1
        @test result.break_index > 0

        @test test_za(y_break; trend=:trend).regression == :trend
        @test test_za(y_break; trend=:both).regression == :both
        @test test_za(y_break; trim=0.10) isa ZAResult

        @test_throws ArgumentError test_za(randn(Random.Xoshiro(75), 30))
        @test_throws ArgumentError test_za(randn(Random.Xoshiro(76), 100); trim=0.6)

        result_aic = test_za(y_break; trend=:constant, lags=:aic)
        @test result_aic isa ZAResult && result_aic.lags >= 0

        result_ao = test_za(y_break; trend=:constant, outlier=:ao)
        @test result_ao isa ZAResult && result_ao.break_index > 0
        result_io = test_za(y_break; trend=:constant, outlier=:io)
        @test result_io.statistic != result_ao.statistic || result_io.break_index != result_ao.break_index
        @test_throws ArgumentError test_za(y_break; outlier=:invalid)

        # ZA with :both on random walk
        y_both = cumsum(randn(Random.Xoshiro(15006), 100))
        r_both = test_za(y_both; trend=:both)
        @test r_both isa ZAResult && r_both.regression == :both && 1 <= r_both.break_index <= 100

        # W4 (C1, C7): ZA 1% :trend CV erratum fix & continuous za_pvalue
        @test MacroEconometricModels.ZA_CRITICAL_VALUES[:trend][1] == -4.93
        za_cv = MacroEconometricModels.ZA_CRITICAL_VALUES[:constant]
        @test 0.0 <= MacroEconometricModels.za_pvalue(-10.0, :constant) < 0.01
        @test 0.0 < MacroEconometricModels.za_pvalue(za_cv[1] - 0.5, :constant) < 0.01
        @test MacroEconometricModels.za_pvalue(za_cv[1], :constant) ≈ 0.01 atol=1e-12
        @test MacroEconometricModels.za_pvalue(za_cv[5], :constant) ≈ 0.05 atol=1e-12
        @test MacroEconometricModels.za_pvalue(za_cv[10], :constant) ≈ 0.10 atol=1e-12
        @test 0.01 < MacroEconometricModels.za_pvalue((za_cv[1] + za_cv[5]) / 2, :constant) < 0.05
        @test 0.05 < MacroEconometricModels.za_pvalue((za_cv[5] + za_cv[10]) / 2, :constant) < 0.10
        @test MacroEconometricModels.za_pvalue(0.0, :constant) > 0.50
        za_ps = [MacroEconometricModels.za_pvalue(s, :trend) for s in -7.0:0.25:0.0]
        @test all(diff(za_ps) .> 0)

        # ZA StatsAPI
        y_ur = cumsum(randn(Xoshiro(7010), 200))
        r_z = test_za(y_ur)
        @test StatsAPI.nobs(r_z) > 0 && StatsAPI.pvalue(r_z) == r_z.pvalue
        r_zc = test_za(y_ur; trend=:constant)
        @test StatsAPI.dof(r_zc) == r_zc.lags + 4
        r_zt = test_za(y_ur; trend=:trend)
        @test StatsAPI.dof(r_zt) == r_zt.lags + 4
        r_zb = test_za(y_ur; trend=:both)
        @test StatsAPI.dof(r_zb) == r_zb.lags + 5

        # ZA show on unit-root series
        s_za = sprint(show, test_za(cumsum(randn(Random.Xoshiro(444), 200)); trend=:constant))
        @test occursin("Zivot-Andrews", s_za)
        @test occursin("Fail to reject", s_za) || occursin("Reject", s_za)
        @test occursin("Break", s_za) && occursin("Critical Values", s_za)

        # M-02 / M-05 / EMP-140: ZA scale invariance (1e-12..1e12, IO & AO, all break models)
        y_sc = vcat(randn(Random.Xoshiro(15099), 50), randn(Random.Xoshiro(15100), 50) .+ 4.0)
        for out in (:io, :ao), lopt in (:aic, :bic, :hqic)
            r_lo = test_za(0.01 .* y_sc; trend=:constant, outlier=out, lags=lopt)
            r_hi = test_za(100.0 .* y_sc; trend=:constant, outlier=out, lags=lopt)
            @test r_lo.lags == r_hi.lags
            @test r_lo.break_index == r_hi.break_index
            @test r_lo.statistic ≈ r_hi.statistic atol=1e-8
        end
        for tr in (:constant, :trend, :both), out in (:io, :ao)
            r_base = test_za(y_sc; trend=tr, outlier=out, lags=:aic)
            for sc in (1e-12, 1e12)
                r_ext = test_za(sc .* y_sc; trend=tr, outlier=out, lags=:aic)
                @test r_ext.lags == r_base.lags
                @test r_ext.break_index == r_base.break_index
                @test r_ext.statistic ≈ r_base.statistic atol=1e-8
                @test r_ext.pvalue ≈ r_base.pvalue atol=1e-8
            end
        end
        # Mixed-scale column equilibration in _equilibrated_qr_ols
        X_mix_1 = hcat(ones(60), y_sc[1:60])
        X_mix_big = hcat(ones(60), 1e12 .* y_sc[1:60])
        y_mix = y_sc[2:61]
        b1, V1 = MacroEconometricModels._equilibrated_qr_ols(X_mix_1, y_mix, "test")
        bb, Vb = MacroEconometricModels._equilibrated_qr_ols(X_mix_big, y_mix, "test")
        @test bb[1] ≈ b1[1] atol=1e-10
        @test bb[2] ≈ b1[2] * 1e-12 rtol=1e-10
        @test Vb[1, 1] ≈ V1[1, 1] rtol=1e-10
        @test Vb[2, 2] ≈ V1[2, 2] * 1e-24 rtol=1e-10
        # AO Model B (:trend) omits crash pulse dummy and runs cleanly
        r_ao_tr = test_za(y_sc; trend=:trend, outlier=:ao, lags=:aic)
        @test r_ao_tr isa ZAResult && isfinite(r_ao_tr.statistic)
        # Short sample where tb <= max_lags + 1 stays well-conditioned
        r_short = test_za(randn(Random.Xoshiro(15101), 50); trend=:both, lags=:aic, max_lags=10)
        @test r_short isa ZAResult && isfinite(r_short.statistic)
        @test_throws ArgumentError test_za(y_sc; lags=:bogus)
        @test_throws ArgumentError test_za(y_sc; max_lags=-1)
    end

    # ==========================================================================
    # Ng-Perron Test
    # ==========================================================================

    @testset "Ng-Perron Test" begin
        y_stationary = _gen_stationary(150; rho=0.5)
        result = test_ng_perron(y_stationary; trend=:constant)

        @test result isa NgPerronResult
        @test hasfield(NgPerronResult, :MZa)
        @test hasfield(NgPerronResult, :MZt)
        @test hasfield(NgPerronResult, :MSB)
        @test hasfield(NgPerronResult, :MPT)
        @test result.regression == :constant
        @test !isnan(result.MZa) && !isnan(result.MZt) && !isnan(result.MSB) && !isnan(result.MPT)
        @test haskey(result.critical_values, :MZa) && haskey(result.critical_values, :MZt)
        @test haskey(result.critical_values, :MSB) && haskey(result.critical_values, :MPT)

        @test test_ng_perron(y_stationary; trend=:trend).regression == :trend

        y_rw = _gen_random_walk(150)
        result_rw = test_ng_perron(y_rw)
        @test result_rw isa NgPerronResult
        @test result_rw.MZa > result_rw.critical_values[:MZa][1]
        @test result_rw.MSB > zero(result_rw.MSB)
        @test result_rw.MPT > zero(result_rw.MPT)

        # GLS detrending regression test: stationary AR(1) MZt < RW MZt
        rng = Random.Xoshiro(99887)
        y_ar_np = zeros(200); y_ar_np[1] = randn(rng)
        for t in 2:200; y_ar_np[t] = 0.3 * y_ar_np[t-1] + randn(rng); end
        y_rw_np = cumsum(randn(rng, 200))
        @test test_ng_perron(y_ar_np; trend=:trend).MZt < test_ng_perron(y_rw_np; trend=:trend).MZt

        # Ng-Perron with trend on white noise
        r_nt = test_ng_perron(randn(Random.Xoshiro(15005), 100); trend=:trend)
        @test isfinite(r_nt.MZa) && r_nt.MZa < 0
        @test isfinite(r_nt.MZt) && r_nt.MZt < 0
        @test isfinite(r_nt.MSB) && r_nt.MSB > 0
        @test isfinite(r_nt.MPT) && r_nt.MPT > 0

        # _ngperron_pvalue: continuous strictly-monotone over (0, 1) (W4 C7)
        for test_sym in (:MZa, :MZt)
            ng_cv = MacroEconometricModels.NGPERRON_CRITICAL_VALUES[:constant][test_sym]
            @test 0.0 <= MacroEconometricModels._ngperron_pvalue(-999.0, :constant, test_sym) < 0.01
            @test 0.0 < MacroEconometricModels._ngperron_pvalue(ng_cv[1] - 0.5 * (ng_cv[5] - ng_cv[1]), :constant, test_sym) < 0.01
            @test MacroEconometricModels._ngperron_pvalue(ng_cv[1], :constant, test_sym) ≈ 0.01 atol=1e-12
            @test MacroEconometricModels._ngperron_pvalue(ng_cv[5], :constant, test_sym) ≈ 0.05 atol=1e-12
            @test MacroEconometricModels._ngperron_pvalue(ng_cv[10], :constant, test_sym) ≈ 0.10 atol=1e-12
            @test 0.01 < MacroEconometricModels._ngperron_pvalue((ng_cv[1] + ng_cv[5]) / 2, :constant, test_sym) < 0.05
            @test 0.05 < MacroEconometricModels._ngperron_pvalue((ng_cv[5] + ng_cv[10]) / 2, :constant, test_sym) < 0.10
            @test MacroEconometricModels._ngperron_pvalue(0.0, :constant, test_sym) > 0.50
        end
        for test_sym in (:MSB, :MPT)
            ng_cv = MacroEconometricModels.NGPERRON_CRITICAL_VALUES[:constant][test_sym]
            @test 0.0 <= MacroEconometricModels._ngperron_pvalue(-999.0, :constant, test_sym) < 0.01
            @test 0.0 < MacroEconometricModels._ngperron_pvalue(ng_cv[1] - 0.5 * (ng_cv[5] - ng_cv[1]), :constant, test_sym) < 0.01
            @test MacroEconometricModels._ngperron_pvalue(ng_cv[1], :constant, test_sym) ≈ 0.01 atol=1e-12
            @test 0.01 < MacroEconometricModels._ngperron_pvalue((ng_cv[1] + ng_cv[5]) / 2, :constant, test_sym) < 0.05
            @test 0.05 < MacroEconometricModels._ngperron_pvalue((ng_cv[5] + ng_cv[10]) / 2, :constant, test_sym) < 0.10
            @test MacroEconometricModels._ngperron_pvalue(999.0, :constant, test_sym) > 0.50
        end
        @test 0.0 <= MacroEconometricModels._ngperron_pvalue(-999.0, :trend, :MZa) < 0.01

        # NgPerron StatsAPI
        y_s = randn(Xoshiro(7010), 200)
        r_np = test_ng_perron(y_s)
        @test StatsAPI.nobs(r_np) > 0
        @test 0.0 <= StatsAPI.pvalue(r_np) <= 1.0
        @test StatsAPI.dof(test_ng_perron(y_s; trend=:constant)) == 1
        @test StatsAPI.dof(test_ng_perron(y_s; trend=:trend)) == 2

        # NgPerron show on unit-root series
        s_np = sprint(show, test_ng_perron(cumsum(randn(Random.Xoshiro(888), 200)); trend=:constant))
        @test occursin("Ng-Perron", s_np) && occursin("MZ", s_np)
        @test occursin("Fail to reject", s_np) || occursin("non-stationary", s_np) || occursin("Weak", s_np)

        # TC-C03 / M-03 / W4 (A18): Exact Ng & Perron (2001) Eq. (6)–(7) s²_AR (including y_d[t-1])
        # & MPT hand-recomputation + MAIC/lags/criterion kwargs + scale invariance
        y_np = cumsum(randn(Random.Xoshiro(16003), 140))
        for reg in (:constant, :trend)
            k_fix = 2
            r_np_k = test_ng_perron(y_np; trend=reg, lags=k_fix)
            n = length(y_np)
            c_bar = reg == :constant ? -7.0 : -13.5
            alpha = 1.0 + c_bar / n
            y_qd = copy(y_np); y_qd[2:end] .= y_np[2:end] .- alpha .* y_np[1:end-1]
            if reg == :constant
                Z_qd = ones(n, 1); Z_qd[2:end, 1] .= 1.0 - alpha
                Z_orig = ones(n, 1)
            else
                z1 = ones(n); z1[2:end] .= 1.0 - alpha
                z2 = collect(Float64, 1:n); z2[2:end] .= z2[2:end] .- alpha .* z2[1:end-1]
                Z_qd = hcat(z1, z2); Z_orig = hcat(ones(n), collect(Float64, 1:n))
            end
            y_d = y_np - Z_orig * (Z_qd \ y_qd)
            dy_d = diff(y_d)
            Y_ar = dy_d[(k_fix+1):end]
            X_ar = hcat(y_d[(k_fix+1):(end-1)], [dy_d[(k_fix+1-j):(end-j)] for j in 1:k_fix]...)
            b_ar = X_ar \ Y_ar
            resid_ar = Y_ar - X_ar * b_ar
            s2_ar = (sum(abs2, resid_ar) / (length(Y_ar) - (k_fix + 1))) / (1.0 - sum(b_ar[2:end]))^2
            sum_yd2 = sum(abs2, y_d[1:end-1]) / n^2
            T_term = y_d[end]^2 / n
            mpt_expected = reg == :constant ?
                (c_bar^2 * sum_yd2 - c_bar * T_term) / s2_ar :
                (c_bar^2 * sum_yd2 + (1.0 - c_bar) * T_term) / s2_ar
            @test r_np_k.MPT ≈ mpt_expected atol=1e-10
            if reg == :constant
                mpt_buggy = (c_bar^2 * sum_yd2) / s2_ar
                @test r_np_k.MPT > mpt_buggy + 0.1
            end
            # Default lags=:maic, criterion=:aic, and explicit lags all work & are scale invariant
            r_maic = test_ng_perron(y_np; trend=reg)
            r_aic = test_ng_perron(y_np; trend=reg, criterion=:aic)
            @test isfinite(r_maic.MZa) && isfinite(r_aic.MZa)
            r_lo = test_ng_perron(0.01 .* y_np; trend=reg)
            r_hi = test_ng_perron(100.0 .* y_np; trend=reg)
            @test r_lo.MZa ≈ r_hi.MZa atol=1e-9
            @test r_lo.MZt ≈ r_hi.MZt atol=1e-9
            @test r_lo.MSB ≈ r_hi.MSB atol=1e-9
            @test r_lo.MPT ≈ r_hi.MPT atol=1e-9
        end
        # A18 Pillar 4: Stationary AR(1) power without s²_AR collapse under H₁
        rng_np = Xoshiro(16018)
        np_pow = 0
        for _ in 1:40
            y_h1 = _gen_stationary(150; rho=0.5, rng=rng_np)
            r_h1 = test_ng_perron(y_h1; trend=:constant)
            r_h1.MZt < r_h1.critical_values[:MZt][5] && (np_pow += 1)
        end
        @test np_pow / 40 >= 0.80
        @test_throws ArgumentError test_ng_perron(y_np; lags=:bogus)
        @test_throws ArgumentError test_ng_perron(y_np; lags=-1)

        # #1182: _ng_perron_pvalues tuple anchoring, left-tail parity & strict monotonicity
        M = MacroEconometricModels
        for reg in (:constant, :trend)
            cvs = Dict(k => Dict(lv => Float64(v) for (lv, v) in d)
                       for (k, d) in M.NGPERRON_CRITICAL_VALUES[reg])
            for (lvl, alpha) in ((1, 0.01), (5, 0.05), (10, 0.10))
                r_at = NgPerronResult(cvs[:MZa][lvl], cvs[:MZt][lvl], cvs[:MSB][lvl], cvs[:MPT][lvl], reg, cvs, 150)
                ps_at = M._ng_perron_pvalues(r_at)
                @test ps_at isa NTuple{4,Float64}
                for p in ps_at
                    @test isapprox(p, alpha; atol=1e-12)
                end
                eps_step = (1e-3, 1e-3, 1e-4, 1e-3)
                r_lo = NgPerronResult(cvs[:MZa][lvl] - eps_step[1], cvs[:MZt][lvl] - eps_step[2],
                                      cvs[:MSB][lvl] - eps_step[3], cvs[:MPT][lvl] - eps_step[4], reg, cvs, 150)
                r_hi = NgPerronResult(cvs[:MZa][lvl] + eps_step[1], cvs[:MZt][lvl] + eps_step[2],
                                      cvs[:MSB][lvl] + eps_step[3], cvs[:MPT][lvl] + eps_step[4], reg, cvs, 150)
                ps_lo = M._ng_perron_pvalues(r_lo)
                ps_hi = M._ng_perron_pvalues(r_hi)
                for j in 1:4
                    @test ps_lo[j] < alpha < ps_hi[j]
                end
            end
            # Monotone increasing across grid for all 4 left-tailed stats (including MSB, MPT)
            grid_mza = collect(-30.0:3.0:-1.0)
            grid_mzt = collect(-5.0:0.5:-0.5)
            grid_msb = collect(0.05:0.05:0.50)
            grid_mpt = collect(0.5:1.0:9.5)
            pmat = [collect(M._ng_perron_pvalues(
                        NgPerronResult(grid_mza[i], grid_mzt[i], grid_msb[i], grid_mpt[i], reg, cvs, 150)))
                    for i in eachindex(grid_mza)]
            for j in 1:4
                col = [pmat[i][j] for i in eachindex(pmat)]
                @test all(x -> 0.0 < x < 1.0, col)
                @test all(diff(col) .> 0.0)
            end
        end
    end

    # ==========================================================================
    # VAR Stationarity & Convenience Summaries
    # ==========================================================================

    @testset "VAR Stationarity & Stability Check" begin
        rng = Random.Xoshiro(123)
        T, n = 200, 2
        Y = zeros(T, n)
        A = [0.5 0.1; 0.1 0.5]
        for t in 2:T
            Y[t, :] = A * Y[t-1, :] + randn(rng, n)
        end

        model_stat = estimate_var(Y, 1; check_stability=false)
        result = stationarity_summary(model_stat)
        @test result isa VARStationarityResult
        @test is_stationary(model_stat) isa Bool
        @test is_stationary(model_stat) == result.is_stationary
        @test length(result.eigenvalues) == n * model_stat.p
        @test result.max_modulus >= 0
        @test size(result.companion_matrix) == (n * model_stat.p, n * model_stat.p)

        Y_rw = cumsum(randn(rng, T, n), dims=1)
        model_rw = estimate_var(Y_rw, 1; check_stability=false)
        result_rw = stationarity_summary(model_rw)
        @test result_rw isa VARStationarityResult && result_rw.max_modulus > 0.5

        # Stability warning toggle
        Y_rw2 = cumsum(randn(Random.Xoshiro(456), 100, 2), dims=1)
        @test_logs (:warn, r"non-stationary") estimate_var(Y_rw2, 1; check_stability=true)
        @test estimate_var(Y_rw2, 1; check_stability=false) isa VARModel

        # VARStationarity show: >10 eigenvalues truncation & complex eigenvalues
        sr12 = stationarity_summary(estimate_var(randn(Random.Xoshiro(999), 200, 4), 3))
        @test length(sr12.eigenvalues) == 12
        s12 = sprint(show, sr12)
        @test occursin("VAR Model Stationarity", s12) && occursin("more)", s12)

        sr_c = stationarity_summary(estimate_var(randn(Random.Xoshiro(1010), 200, 3), 2))
        s_c = sprint(show, sr_c)
        @test occursin("Eigenvalue", s_c) && occursin("Modulus", s_c)
        if any(!isreal, sr_c.eigenvalues)
            @test occursin("i", s_c)
        end

        # L-01: near-unit-root eigenvalue (1 - 1e-15) must NOT be declared stationary
        m_unit = deepcopy(model_stat)
        m_unit.B[1, :] .= 0.0
        m_unit.B[2:3, :] .= [1.0 - 1e-15 0.0; 0.0 0.5]
        @test !is_stationary(m_unit)
        m_unit.B[2, 1] = 1.0 - 1e-6
        @test is_stationary(m_unit)
    end

    @testset "unit_root_summary & test_all_variables & Show" begin
        y = _gen_stationary(200; rho=0.5)
        s = unit_root_summary(y; tests=[:adf, :kpss, :pp])
        @test haskey(s, :results) && haskey(s, :conclusion)
        @test haskey(s.results, :adf) && haskey(s.results, :kpss) && haskey(s.results, :pp)
        @test s.conclusion isa String && !isempty(s.conclusion)

        s2 = unit_root_summary(y; tests=[:adf])
        @test haskey(s2.results, :adf) && !haskey(s2.results, :kpss)

        y_sub = randn(Random.Xoshiro(15007), 100)
        s_sub = unit_root_summary(y_sub; tests=[:adf, :pp])
        @test length(s_sub.results) >= 2 && haskey(s_sub.results, :adf) && haskey(s_sub.results, :pp)

        # :za and :ngperron branches + trend=:none remapping
        y_ur = cumsum(randn(Random.Xoshiro(42), 200))
        r_za = unit_root_summary(y_ur; tests=[:adf, :kpss, :za])
        @test r_za.results[:za] isa ZAResult
        r_ng = unit_root_summary(y_ur; tests=[:adf, :kpss, :ngperron])
        @test r_ng.results[:ngperron] isa NgPerronResult

        r_none = unit_root_summary(cumsum(randn(Random.Xoshiro(99), 200));
                                   tests=[:adf, :kpss, :za, :ng_perron], trend=:none)
        @test r_none.results[:za].regression == :constant
        @test r_none.results[:ng_perron].regression == :constant

        # test_all_variables
        Y = hcat(_gen_stationary(150), _gen_random_walk(150))
        @test all(r -> r isa ADFResult, test_all_variables(Y; test=:adf))
        @test all(r -> r isa KPSSResult, test_all_variables(Y; test=:kpss))
        @test all(r -> r isa PPResult, test_all_variables(Y; test=:pp))
        @test_throws ArgumentError test_all_variables(Y; test=:invalid)

        Y3 = randn(Random.Xoshiro(8801), 100, 3)
        @test length(test_all_variables(Y3; test=:pp)) == 3
        @test length(test_all_variables(Y3; test=:za)) == 3

        # Show methods smoke
        y_sh = _gen_stationary(100)
        @test sprint(show, test_adf(y_sh)) isa String
        @test sprint(show, test_kpss(y_sh)) isa String
        @test sprint(show, test_pp(y_sh)) isa String
        @test sprint(show, test_za(_gen_stationary(150))) isa String
        @test sprint(show, test_ng_perron(y_sh)) isa String
        @test sprint(show, test_johansen(randn(Random.Xoshiro(15002), 150, 3), 2)) isa String
        @test sprint(show, stationarity_summary(estimate_var(randn(Random.Xoshiro(15002), 100, 2), 1; check_stability=false))) isa String
    end
end

# =============================================================================
# DIAG-04 (#981) Constant-series & singular-system guards
# =============================================================================

@testset "DIAG-04 (#981) Constant-series & singular-system guards" begin
    rng = Random.Xoshiro(981)

    @testset "Constant series (ones(100)) throws DataValidationError across all tests" begin
        c100 = ones(100)
        @test_throws DataValidationError test_adf(c100)
        @test_throws DataValidationError test_pp(c100)
        @test_throws DataValidationError test_dfgls(c100)
        @test_throws DataValidationError test_za(c100)
        @test_throws DataValidationError test_kpss(c100)
        @test_throws DataValidationError test_adf_2break(c100)
        @test_throws DataValidationError test_fourier_adf(c100)
        @test_throws DataValidationError test_fourier_kpss(c100)
        @test_throws DataValidationError test_gregory_hansen(ones(100, 2))
        @test_throws DataValidationError test_hegy(c100)
        @test_throws DataValidationError test_lm_unitroot(c100)
        @test_throws DataValidationError test_ers(c100)
        @test_throws DataValidationError test_ng_perron(c100)
    end

    @testset "NaN/Inf validation throws DataValidationError" begin
        y_nan = randn(rng, 100); y_nan[10] = NaN
        @test_throws DataValidationError test_adf(y_nan)
        @test_throws DataValidationError test_pp(y_nan)
        @test_throws DataValidationError test_kpss(y_nan)
        @test_throws DataValidationError test_ng_perron(y_nan)
        Y_inf = randn(rng, 100, 3); Y_inf[5, 2] = Inf
        @test_throws DataValidationError test_johansen(Y_inf, 2)
    end

    @testset "Johansen exact column identity throws SingularSystemError with cond" begin
        Y_id = randn(rng, 100, 3)
        Y_id[:, 3] = Y_id[:, 1] + Y_id[:, 2]
        for (p, det) in ((2, :constant), (1, :none), (2, :unrestricted_trend))
            err = try; test_johansen(Y_id, p; trend=det); nothing; catch e; e; end
            @test err isa SingularSystemError && err.cond !== nothing
        end

        Y_const_col = randn(rng, 100, 3); Y_const_col[:, 3] .= 4.0
        err_c = try; test_johansen(Y_const_col, 2; trend=:none); nothing; catch e; e; end
        @test err_c isa SingularSystemError && err_c.cond !== nothing
    end

    @testset "Singular OLS/QR fallback in teststat helpers throws SingularSystemError" begin
        y_step = vcat(ones(49), 2.0)
        y_zero_step = vcat(zeros(49), 1.0)
        y_per2 = repeat([1.0, -1.0], 30)
        y_per4 = repeat([1.0, 0.0, 0.0, 0.0], 25)

        for fn in (
            () -> test_adf(y_zero_step; trend=:none, lags=0),
            () -> test_adf(y_step; trend=:constant, lags=0),
            () -> test_adf(y_per2; lags=2),
            () -> test_pp(y_step; trend=:constant),
            () -> test_pp(y_zero_step; trend=:none),
            () -> test_fourier_adf(y_step; lags=0),
            () -> test_hegy(y_per4; lags=0),
            () -> MacroEconometricModels._guarded_qr_ols(hcat(ones(25), ones(25)), randn(rng, 25), "test"),
            () -> MacroEconometricModels._guarded_qr_ols(zeros(25, 2), randn(rng, 25), "test"),
            () -> MacroEconometricModels._singular_guard(() -> [1.0 1.0; 1.0 1.0] \ [1.0, 2.0], [1.0 1.0; 1.0 1.0], "adf_select_lags", "singular"),
        )
            err = try; fn(); nothing; catch e; e; end
            @test err isa SingularSystemError && err.cond !== nothing
        end
    end
end

# =============================================================================
# RPT-04 unified test display invariants (#974)
# =============================================================================

@testset "RPT-04 unified test display invariants (#974)" begin
    repo_root = dirname(TEST_ROOT)
    for rel in (
        "src/teststat/show.jl",
        "src/teststat/specification/normality.jl",
        "src/teststat/specification/model_comparison.jl",
        "src/timeseries/spectral/show.jl",
    )
        txt = read(joinpath(repo_root, rel), String)
        @test !occursin(r"\bround\s*\(", txt)
        @test !occursin(r"\"H0\"|\"H1\"|\"H0\(", txt)
        @test !occursin(r"Reject H0|Reject H₀ at 5%\s*(?:level\s*)?:", txt)
    end

    rng = Random.Xoshiro(97401)
    y_stat = let y = zeros(140)
        y[1] = randn(rng)
        for t in 2:140; y[t] = 0.5 * y[t - 1] + randn(rng); end
        y
    end
    y_rw = cumsum(randn(rng, 140))
    Y_mv = randn(rng, 120, 3)
    X_panel = randn(rng, 60, 8)
    y_c1 = cumsum(randn(rng, 120))
    y_c2 = 1.5 .* y_c1 .+ 0.3 .* randn(rng, 120)
    cm = estimate_cointreg(y_c2, y_c1; method=:fmols, trend=:const)

    N_pc, T_pc = 8, 40
    n_pc = N_pc * T_pc
    gid_pc = repeat(1:N_pc, inner=T_pc)
    tid_pc = repeat(1:T_pc, N_pc)
    x_pc = vcat([cumsum(randn(rng, T_pc)) for _ in 1:N_pc]...)
    y_pc = 1.2 .* x_pc .+ 0.2 .* randn(rng, n_pc)
    pd_pc = PanelData{Float64}(
        hcat(y_pc, x_pc), ["y", "x"], Quarterly, [1, 1],
        gid_pc, tid_pc, nothing, ["u$i" for i in 1:N_pc],
        N_pc, 2, n_pc, true, ["RPT-04 panel"],
        Dict{String,String}(), Symbol[],
    )

    objs = Any[
        test_adf(y_stat), test_kpss(y_rw), test_pp(y_stat), test_za(y_stat),
        test_ng_perron(y_stat), test_johansen(Y_mv, 2), test_fourier_adf(y_stat),
        test_fourier_kpss(y_rw), test_dfgls(y_stat), test_lm_unitroot(y_stat; breaks=1),
        test_adf_2break(y_stat), test_gregory_hansen(hcat(y_c2, y_c1)),
        test_llc(X_panel), test_ips(X_panel), test_breitung(X_panel),
        test_fisher_panel(X_panel), test_hadri(X_panel),
        test_pedroni(pd_pc, :y, :x), test_kao(pd_pc, :y, :x),
        test_westerlund(pd_pc, :y, :x), test_fisher_johansen(pd_pc, :y, :x; lags=1),
        test_engle_granger(y_c2, y_c1), test_phillips_ouliaris(y_c2, y_c1),
        test_hansen_instability(cm), test_park_added(cm; q_add=2),
        test_edf(randn(rng, 80); dist=:normal, test=:ad, params=:estimate),
        test_t(randn(rng, 40), randn(rng, 40)), test_cor(randn(rng, 40), randn(rng, 40)),
        test_variance_ratio(y_rw; q=[2, 4]), test_bds(randn(rng, 100)), test_ers(y_stat),
    ]

    for obj in objs
        s = sprint(show, obj)
        @test occursin("H₀", s) && occursin("Conclusion", s)
        @test !occursin("\"H0\"", s) && !occursin(" H0 ", s) && !occursin(" H1 ", s)
        @test !occursin(r"-0\.0+(?![0-9])", s)
        @test !occursin(r"\b(?:true|false)\b", s)
    end

    # Johansen 1% | 5% | 10% CV columns exposed on both tables
    sj = sprint(show, test_johansen(Y_mv, 2))
    @test occursin("1% CV", sj) && occursin("5% CV", sj) && occursin("10% CV", sj)
    for line in filter(l -> occursin("1% CV", l), split(sj, '\n'))
        @test first(findfirst("1% CV", line)) < first(findfirst("5% CV", line)) < first(findfirst("10% CV", line))
    end

    # Graded 1% / 5% / 10% conclusions matching significance stars
    cv_adf = Dict(1 => -3.50, 5 => -2.89, 10 => -2.58)
    for (stat, pval, star_pat, lvl_pat) in (
        (-4.20, 0.001, "***", "1% significance level"),
        (-3.10, 0.025, "**",  "5% significance level"),
        (-2.70, 0.075, "*",   "10% significance level"),
        (-1.20, 0.650, "",    "Fail to reject H₀ at 10% significance level"),
    )
        sr = sprint(show, MacroEconometricModels.ADFResult(stat, pval, 1, :constant, cv_adf, 100))
        @test occursin(lvl_pat, sr)
        if !isempty(star_pat)
            @test occursin(star_pat, sr)
        else
            @test !occursin("*", replace(sr, "*** p<0.01, ** p<0.05, * p<0.10" => ""))
        end
    end

    # Bounded CV-interpolated displays (<0.01 / >0.10)
    cv_kpss = Dict(1 => 0.739, 5 => 0.463, 10 => 0.347)
    s_kpss_hi = sprint(show, MacroEconometricModels.KPSSResult(0.90, 0.01, :constant, cv_kpss, 3, 100))
    @test occursin("<0.01", s_kpss_hi) && occursin("***", s_kpss_hi) && occursin("1% significance level", s_kpss_hi)
    s_kpss_lo = sprint(show, MacroEconometricModels.KPSSResult(0.15, 0.30, :constant, cv_kpss, 3, 100))
    @test occursin(">0.10", s_kpss_lo) && occursin("Fail to reject H₀ at 10% significance level", s_kpss_lo)

    # Backend parity (:text, :latex, :html)
    for obj in (test_adf(y_stat), test_kpss(y_rw), test_johansen(Y_mv, 2), test_llc(X_panel), test_hadri(X_panel))
        for be in (:text, :latex, :html)
            out = with_display_backend(be) do
                sprint(show, obj)
            end
            @test !isempty(strip(out))
        end
    end
end
