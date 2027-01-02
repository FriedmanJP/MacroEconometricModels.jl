# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, Random, StatsAPI

@testset "DF-GLS Unit Root Test" begin
    rng = Random.Xoshiro(66778)

    y_stat = zeros(200)
    y_stat[1] = randn(rng)
    for t in 2:200; y_stat[t] = 0.5 * y_stat[t-1] + randn(rng); end
    y_rw = cumsum(randn(rng, 200))

    @testset "Basic functionality" begin
        result = test_dfgls(y_stat; trend=:constant)
        @test result isa DFGLSResult
        @test result.lags >= 0
        @test result.regression == :constant
        # T159: tau/MZt are (ρ̂−1)-forms, negative on both DGPs here (fixed seeds;
        # a sign flip gives positives). Pt is a variance ratio > 0.
        @test isfinite(result.statistic) && result.statistic < 0
        @test isfinite(result.pt_statistic) && result.pt_statistic > 0  # T159: (see note above)
        @test isfinite(result.MZt) && result.MZt < 0  # T159: (see note above)
        @test haskey(result.critical_values, 5)

        result_t = test_dfgls(y_rw; trend=:trend)
        @test result_t isa DFGLSResult
        @test result_t.regression == :trend
    end

    @testset "Power comparison" begin
        result_stat = test_dfgls(y_stat; trend=:constant)
        @test result_stat.pvalue < 0.50

        result_rw = test_dfgls(y_rw; trend=:constant)
        @test result_rw.pvalue > 0.01

        # T159: designed stationary-vs-RW orderings — stationary data looks more
        # stationary on every small-reject (Pt/MPT/MSB) and left-tailed (MZt/MZa)
        # margin. (No tau ordering: MAIC lags leave the stationary tau (−0.62)
        # above the RW tau (−1.05) on this seed.)
        @test result_stat.pt_statistic < result_rw.pt_statistic
        @test result_stat.MZt < result_rw.MZt
        @test result_stat.MZa < result_rw.MZa
        @test result_stat.MSB < result_rw.MSB
        @test result_stat.MPT < result_rw.MPT
    end

    @testset "Fixed lags" begin
        result = test_dfgls(y_stat; lags=4)
        @test result.lags == 4
    end

    @testset "BIC lag selection" begin
        result = test_dfgls(y_stat; lags=:bic)
        @test result isa DFGLSResult
        @test result.lags >= 0
    end

    @testset "ERS Pt statistic" begin
        result = test_dfgls(y_stat; trend=:constant)
        # T159: Pt is a variance ratio (> 0); pt_pvalue is a probability (already strong).
        @test isfinite(result.pt_statistic) && result.pt_statistic > 0
        @test isfinite(result.pt_pvalue) && 0 <= result.pt_pvalue <= 1
        @test haskey(result.pt_critical_values, 5)

        result_t = test_dfgls(y_stat; trend=:trend)
        @test isfinite(result_t.pt_statistic) && result_t.pt_statistic > 0  # T159: variance ratio (see above)
    end

    @testset "MGLS statistics" begin
        result = test_dfgls(y_stat; trend=:constant)
        # T159: MZa/MZt are (ρ̂−1)-forms (negative here); MSB/MPT are ratios (> 0).
        # Cross-DGP orderings live in "Power comparison" above.
        @test isfinite(result.MZa) && result.MZa < 0
        @test isfinite(result.MZt) && result.MZt < 0  # T159: (see note above)
        @test isfinite(result.MSB) && result.MSB > 0  # T159: (see note above)
        @test isfinite(result.MPT) && result.MPT > 0  # T159: (see note above)
        @test result.MSB >= 0
        @test haskey(result.mgls_critical_values, :MZa)
        @test haskey(result.mgls_critical_values, :MZt)
        @test haskey(result.mgls_critical_values, :MSB)
        @test haskey(result.mgls_critical_values, :MPT)
    end

    @testset "StatsAPI interface" begin
        result = test_dfgls(y_stat; trend=:constant)
        @test StatsAPI.nobs(result) == result.nobs
        @test StatsAPI.pvalue(result) == result.pvalue
        @test StatsAPI.dof(result) == result.lags + 2
        res_tr = test_dfgls(y_stat; trend=:trend)
        @test StatsAPI.dof(res_tr) == res_tr.lags + 3
    end

    @testset "Integer input" begin
        result = test_dfgls(round.(Int, y_stat * 10))
        @test result isa DFGLSResult
    end

    @testset "Error handling" begin
        @test_throws ArgumentError test_dfgls(randn(rng, 10))
        @test_throws ArgumentError test_dfgls(y_stat; trend=:none)
        @test_throws ArgumentError test_dfgls(y_stat; lags=:bogus)
        @test_throws ArgumentError test_dfgls(y_stat; lags=-1)
        @test_throws ArgumentError test_dfgls(y_stat; max_lags=-1)
        @test_throws DataValidationError test_dfgls(ones(100))
        @test_throws DataValidationError test_ers(ones(100))
    end

    @testset "TC-H02 & TC-C03: ERS Table 1 CVs, exact MPT, scale invariance & MC" begin
        M = MacroEconometricModels
        # Pillar 1 (TC-H02): ERS (1996) Table 1 constant CVs (-1.944 at 5%, T=100, NOT -2.127)
        cv100_0 = M._dfgls_critical_values(:constant, 100, 0, Float64)
        @test isapprox(cv100_0[5], -1.944; atol=0.01)
        @test isapprox(cv100_0[1], -2.598; atol=0.03)
        @test isapprox(cv100_0[10], -1.617; atol=0.02)
        @test cv100_0[1] < cv100_0[5] < cv100_0[10]
        # Adding lags shifts CVs toward zero (positive p/T slope)
        cv100_8 = M._dfgls_critical_values(:constant, 100, 8, Float64)
        @test cv100_8[5] > cv100_0[5]

        # Pillar 1 (TC-C03 / W4 A18): exact Ng & Perron (2001) eq. (6)-(7) s²_AR & MPT parity
        # across test_dfgls, test_ng_perron, and test_ers for both explicit lags=0 and default :maic
        r_df = test_dfgls(y_rw; trend=:constant, lags=0)
        r_np = test_ng_perron(y_rw; trend=:constant, lags=0)
        ers = M._ers_pt_statistic(y_rw, :constant; k=0)
        n = length(y_rw)
        sum_yd2 = sum(ers.y_d[1:end-1] .^ 2) / n^2
        T_term = ers.y_d[end]^2 / n
        mpt_exact = (49.0 * sum_yd2 + 7.0 * T_term) / ers.f00
        @test r_df.MPT ≈ mpt_exact atol=1e-10
        @test r_np.MPT ≈ mpt_exact atol=1e-10
        @test r_df.MZa ≈ r_np.MZa atol=1e-10
        @test r_df.MZt ≈ r_np.MZt atol=1e-10
        for reg in (:constant, :trend)
            r_df_m = test_dfgls(y_rw; trend=reg)
            r_np_m = test_ng_perron(y_rw; trend=reg)
            r_ers_m = test_ers(y_rw; trend=reg)
            @test r_df_m.MPT ≈ r_np_m.MPT atol=1e-10
            @test r_df_m.MZa ≈ r_np_m.MZa atol=1e-10
            @test r_df_m.MZt ≈ r_np_m.MZt atol=1e-10
            @test r_df_m.pt_statistic ≈ r_ers_m.P_T atol=1e-10
        end

        # W4 (C3): Small-T monotonicity guard for DFGLS_RSF_COEFS[:trend]
        for T_s in (10, 20, 30, 50, 100, 200), l_s in (0, 2, 4)
            cv_t = M._dfgls_critical_values(:trend, T_s, l_s, Float64)
            @test cv_t[1] < cv_t[5] < cv_t[10]
        end

        # W4 (C7): Continuous strictly-monotone ERS Pt / DF-GLS p-values over (0, 1)
        pt_cv = M._ers_pt_critical_values(:constant, 200, Float64)
        @test 0.0 < M._ers_pt_pvalue(pt_cv[1] - 0.5, pt_cv) < 0.01
        @test M._ers_pt_pvalue(pt_cv[1], pt_cv) ≈ 0.01 atol=1e-12
        @test M._ers_pt_pvalue(pt_cv[5], pt_cv) ≈ 0.05 atol=1e-12
        @test M._ers_pt_pvalue(pt_cv[10], pt_cv) ≈ 0.10 atol=1e-12
        @test M._ers_pt_pvalue(20.0, pt_cv) > 0.50
        # Negative CV tables (e.g., HEGY t_zero) stay strictly monotone and reach > 0.50 at 0
        neg_cv = Dict(1 => -3.5, 5 => -2.9, 10 => -2.6)
        @test 0.0 < M._ers_pt_pvalue(-4.5, neg_cv) < 0.01
        @test M._ers_pt_pvalue(0.0, neg_cv) > 0.50

        # Pillar 2 (M-02): scale invariance under IC lag selection + :hqic / :maic support
        for crit in (:aic, :bic, :hqic, :maic)
            r_lo = test_dfgls(0.01 .* y_rw; trend=:constant, lags=crit)
            r_hi = test_dfgls(100.0 .* y_rw; trend=:constant, lags=crit)
            @test r_lo.lags == r_hi.lags
            @test r_lo.statistic ≈ r_hi.statistic atol=1e-8
            @test r_lo.MPT ≈ r_hi.MPT atol=1e-8
        end

        # Pillar 4: Compact deterministic MC size & power (T=150)
        rng = Random.Xoshiro(202602)
        rej_h0 = 0
        for _ in 1:100
            y0 = cumsum(randn(rng, 150))
            r0 = test_dfgls(y0; trend=:constant, lags=0)
            r0.statistic < r0.critical_values[5] && (rej_h0 += 1)
        end
        @test 0.01 <= rej_h0 / 100 <= 0.15
        rej_h1 = 0
        for _ in 1:50
            y1 = zeros(150); y1[1] = randn(rng)
            for t in 2:150; y1[t] = 0.5 * y1[t-1] + randn(rng); end
            r1 = test_dfgls(y1; trend=:constant, lags=0)
            r1.statistic < r1.critical_values[5] && (rej_h1 += 1)
        end
        @test rej_h1 / 50 >= 0.80

        # #1182: _dfgls_m_pvalues anchoring, strict monotonicity & parity with _ng_perron_pvalues
        for reg in (:constant, :trend)
            r_ref = test_dfgls(y_rw; trend=reg)
            ps_df = M._dfgls_m_pvalues(r_ref)
            @test ps_df isa NTuple{4,Float64}
            @test all(p -> isfinite(p) && 0.0 < p < 1.0, ps_df)
            r_np_eq = NgPerronResult(r_ref.MZa, r_ref.MZt, r_ref.MSB, r_ref.MPT,
                                     reg, r_ref.mgls_critical_values, r_ref.nobs)
            @test ps_df == M._ng_perron_pvalues(r_np_eq)

            mcvs = r_ref.mgls_critical_values
            for (lvl, alpha) in ((1, 0.01), (5, 0.05), (10, 0.10))
                r_at = DFGLSResult(r_ref.statistic, r_ref.pvalue, r_ref.pt_statistic, r_ref.pt_pvalue,
                                   mcvs[:MZa][lvl], mcvs[:MZt][lvl], mcvs[:MSB][lvl], mcvs[:MPT][lvl],
                                   r_ref.lags, reg, r_ref.critical_values, r_ref.pt_critical_values,
                                   mcvs, r_ref.nobs)
                ps_at = M._dfgls_m_pvalues(r_at)
                for p in ps_at
                    @test isapprox(p, alpha; atol=1e-12)
                end
                r_lo = DFGLSResult(r_ref.statistic, r_ref.pvalue, r_ref.pt_statistic, r_ref.pt_pvalue,
                                   mcvs[:MZa][lvl] - 1e-3, mcvs[:MZt][lvl] - 1e-3,
                                   mcvs[:MSB][lvl] - 1e-4, mcvs[:MPT][lvl] - 1e-3,
                                   r_ref.lags, reg, r_ref.critical_values, r_ref.pt_critical_values,
                                   mcvs, r_ref.nobs)
                r_hi = DFGLSResult(r_ref.statistic, r_ref.pvalue, r_ref.pt_statistic, r_ref.pt_pvalue,
                                   mcvs[:MZa][lvl] + 1e-3, mcvs[:MZt][lvl] + 1e-3,
                                   mcvs[:MSB][lvl] + 1e-4, mcvs[:MPT][lvl] + 1e-3,
                                   r_ref.lags, reg, r_ref.critical_values, r_ref.pt_critical_values,
                                   mcvs, r_ref.nobs)
                ps_lo = M._dfgls_m_pvalues(r_lo)
                ps_hi = M._dfgls_m_pvalues(r_hi)
                for j in 1:4
                    @test ps_lo[j] < alpha < ps_hi[j]
                end
            end
        end
    end
end
