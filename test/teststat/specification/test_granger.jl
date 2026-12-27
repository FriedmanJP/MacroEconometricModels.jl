# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Random

rng = Random.Xoshiro(54321)

# Shared test data
Y_gc = randn(rng, 200, 3)
m2 = estimate_var(Y_gc, 2)

# =============================================================================
# Pairwise Granger Test
# =============================================================================

@testset "Pairwise Granger Test" begin
    g = test_granger(m2, 1, 2)
    @test g isa GrangerCausalityResult
    @test g.statistic >= 0
    @test 0 <= g.pvalue <= 1
    @test g.df == 2  # p = 2 lags
    @test g.cause == [1]
    @test g.effect == 2
    @test g.n == 3
    @test g.p == 2
    @test g.nobs == 198  # 200 - 2
    @test g.test_type == :pairwise

    # StatsAPI interface
    @test nobs(g) == 198
    @test dof(g) == 2

    # Different variable pair
    g2 = test_granger(m2, 3, 1)
    @test g2 isa GrangerCausalityResult
    @test g2.cause == [3]
    @test g2.effect == 1
    @test g2.statistic >= 0

    # Test all pairs produce valid results
    for i in 1:3, j in 1:3
        i == j && continue
        r = test_granger(m2, i, j)
        @test r.statistic >= 0
        @test 0 <= r.pvalue <= 1
        @test r.df == 2
    end
end

# =============================================================================
# Block (Multivariate) Granger Test
# =============================================================================

@testset "Block Granger Test" begin
    g = test_granger(m2, [1, 2], 3)
    @test g isa GrangerCausalityResult
    @test g.statistic >= 0
    @test 0 <= g.pvalue <= 1
    @test g.df == 2 * 2  # p * |cause| = 2 * 2 = 4
    @test g.cause == [1, 2]
    @test g.effect == 3
    @test g.test_type == :block

    # Single-element vector is pairwise
    g_single = test_granger(m2, [1], 2)
    @test g_single.test_type == :pairwise
    @test g_single.df == 2
    @test g_single.cause == [1]

    # Cause ordering is sorted
    g_unordered = test_granger(m2, [3, 1], 2)
    @test g_unordered.cause == [1, 3]
    @test g_unordered.df == 4
end

# =============================================================================
# test_granger_all
# =============================================================================

@testset "test_granger_all" begin
    results = test_granger_all(m2)
    @test size(results) == (3, 3)

    # Diagonal is nothing
    for i in 1:3
        @test results[i, i] === nothing
    end

    # Off-diagonal entries are valid
    for i in 1:3, j in 1:3
        i == j && continue
        r = results[i, j]
        @test r isa GrangerCausalityResult
        @test r.cause == [j]
        @test r.effect == i
        @test r.statistic >= 0
        @test 0 <= r.pvalue <= 1
        @test r.df == 2
        @test r.test_type == :pairwise
    end

    # Results should match individual pairwise tests
    for i in 1:3, j in 1:3
        i == j && continue
        individual = test_granger(m2, j, i)
        @test results[i, j].statistic ≈ individual.statistic atol=1e-10
        @test results[i, j].pvalue ≈ individual.pvalue atol=1e-10
    end
end

# =============================================================================
# Error Handling
# =============================================================================

@testset "Granger Test Error Handling" begin
    # cause == effect
    @test_throws ArgumentError test_granger(m2, 1, 1)
    @test_throws ArgumentError test_granger(m2, [1, 2], 1)

    # Out of range
    @test_throws ArgumentError test_granger(m2, 0, 1)
    @test_throws ArgumentError test_granger(m2, 4, 1)
    @test_throws ArgumentError test_granger(m2, 1, 0)
    @test_throws ArgumentError test_granger(m2, 1, 4)
    @test_throws ArgumentError test_granger(m2, [0, 1], 2)
    @test_throws ArgumentError test_granger(m2, [4], 2)

    # Empty cause
    @test_throws ArgumentError test_granger(m2, Int[], 1)

    # Duplicate cause indices
    @test_throws ArgumentError test_granger(m2, [1, 1], 2)

    # Effect in cause set
    @test_throws ArgumentError test_granger(m2, [1, 2], 2)
end

# =============================================================================
# Edge Cases
# =============================================================================

@testset "Granger Test Edge Cases" begin
    # VAR(1) — single lag
    rng = Random.Xoshiro(999)
    Y1 = randn(rng, 100, 2)
    m1 = estimate_var(Y1, 1)
    g1 = test_granger(m1, 1, 2)
    @test g1.df == 1  # p = 1
    @test g1.statistic >= 0
    @test 0 <= g1.pvalue <= 1

    # 2-variable system
    results_2var = test_granger_all(m1)
    @test size(results_2var) == (2, 2)
    @test results_2var[1, 1] === nothing
    @test results_2var[2, 2] === nothing
    @test results_2var[1, 2] isa GrangerCausalityResult
    @test results_2var[2, 1] isa GrangerCausalityResult

    # VAR with more lags
    rng = Random.Xoshiro(888)
    Y4 = randn(rng, 200, 3)
    m4 = estimate_var(Y4, 4)
    g4 = test_granger(m4, 1, 2)
    @test g4.df == 4
    @test g4.p == 4

    # Block test with all but effect
    g_block = test_granger(m4, [1, 2], 3)
    @test g_block.df == 8  # 4 lags * 2 cause variables
end

# =============================================================================
# Show Methods
# =============================================================================

@testset "Granger Test Display" begin
    g = test_granger(m2, 1, 2)
    io = IOBuffer()
    show(io, g)
    output = String(take!(io))
    @test contains(output, "Granger Causality Test")
    @test contains(output, "Wald statistic")
    @test contains(output, "P-value")
    @test contains(output, "Variable 1")
    @test contains(output, "Variable 2")

    # Block test display
    g_block = test_granger(m2, [1, 2], 3)
    io2 = IOBuffer()
    show(io2, g_block)
    output2 = String(take!(io2))
    @test contains(output2, "Block")
    @test contains(output2, "Variables [1, 2]")

    # All-pairs display
    results = test_granger_all(m2)
    io3 = IOBuffer()
    show(io3, MIME"text/plain"(), results)
    output3 = String(take!(io3))
    @test contains(output3, "Granger Causality P-values")
    @test contains(output3, "Var 1")
end

# =============================================================================
# refs() Integration
# =============================================================================

@testset "Granger Test References" begin
    g = test_granger(m2, 1, 2)
    io = IOBuffer()
    refs(io, g)
    output = String(take!(io))
    @test contains(output, "Granger")
    @test contains(output, "1969")

    # Symbol dispatch
    io2 = IOBuffer()
    refs(io2, :granger)
    output2 = String(take!(io2))
    @test contains(output2, "Granger")
    @test contains(output2, "1969")
end

# =============================================================================
# TC-H16: DoF-Adjusted Variance in VAR Granger Wald + MC Size/Power
# =============================================================================

@testset "TC-H16: DoF-adjusted Granger Wald identity, MC size & causal power" begin
    # (1) Small-T / high-k VAR(5, p=4, T=60): T_eff = 56, k_reg = 21, dof = 35.
    #     Before TC-H16 fix, ML model.Sigma inflated Wald by 56/35 = 1.60x!
    rng = Random.Xoshiro(16060)
    Y_small = randn(rng, 60, 5)
    m_small = estimate_var(Y_small, 4; check_stability=false)
    g_pair = test_granger(m_small, 1, 2)
    g_all = test_granger_all(m_small)
    @test g_all[2, 1].statistic ≈ g_pair.statistic atol=1e-10

    Y_eff, X_mat = MacroEconometricModels.construct_var_matrices(Y_small, 4)
    T_eff, k_reg = size(X_mat)
    @test T_eff == 56 && k_reg == 21
    XtX_inv = inv(X_mat' * X_mat)
    u2 = m_small.U[:, 2]
    s2_dof = sum(abs2, u2) / (T_eff - k_reg)
    s2_ml = sum(abs2, u2) / T_eff
    idx = [1 + (l - 1) * 5 + 1 for l in 1:4]
    theta = m_small.B[idx, 2]
    W_dof = theta' * inv(s2_dof * XtX_inv[idx, idx]) * theta
    W_ml = theta' * inv(s2_ml * XtX_inv[idx, idx]) * theta
    @test g_pair.statistic ≈ W_dof atol=1e-10
    @test W_ml / g_pair.statistic ≈ T_eff / (T_eff - k_reg) atol=1e-10

    # (2) Compact MC null size calibration on VAR(4, p=3, T=80)
    rng = Random.Xoshiro(16080)
    rej_null = 0
    for _ in 1:100
        Yn = randn(rng, 80, 4)
        mn = estimate_var(Yn, 3; check_stability=false)
        test_granger(mn, 1, 2).pvalue < 0.05 && (rej_null += 1)
    end
    @test 1 <= rej_null <= 15

    # (3) Power on causal VAR(2): var 1 Granger-causes var 2, but not vice versa
    rng = Random.Xoshiro(16090)
    pow_12 = 0
    size_21 = 0
    for _ in 1:30
        Yc = zeros(120, 2)
        for t in 2:120
            Yc[t, 1] = 0.4 * Yc[t-1, 1] + randn(rng)
            Yc[t, 2] = 0.45 * Yc[t-1, 1] + 0.3 * Yc[t-1, 2] + randn(rng)
        end
        mc = estimate_var(Yc, 2)
        test_granger(mc, 1, 2).pvalue < 0.05 && (pow_12 += 1)
        test_granger(mc, 2, 1).pvalue < 0.05 && (size_21 += 1)
    end
    @test pow_12 >= 25
    @test size_21 <= 8
end

@testset "L-08 & L-09: ARCH-LM & portmanteau edge/input guards" begin
    rng = Random.Xoshiro(18009)
    y_v = randn(rng, 80)
    am = estimate_arch(y_v, 1)
    @test_throws ArgumentError test_arch_lm(am, 0)
    @test_throws ArgumentError test_arch_lm(am, 79)

    lb_sq_const = test_ljung_box_squared(ones(30); lags=5)
    @test lb_sq_const.statistic == 0.0 && lb_sq_const.pvalue == 1.0

    @test_throws ArgumentError test_ljung_box(y_v; lags=-1)
    @test_throws ArgumentError test_ljung_box(y_v; lags=5, fitdf=-1)
    @test_throws ArgumentError test_ljung_box(y_v; lags=5, fitdf=5)
    @test_throws ArgumentError test_box_pierce(y_v; lags=-1)
    @test_throws ArgumentError test_box_pierce(y_v; lags=5, fitdf=-1)
    @test_throws ArgumentError test_box_pierce(y_v; lags=5, fitdf=5)
    y_nan = copy(y_v); y_nan[4] = NaN
    @test_throws DataValidationError test_ljung_box(y_nan; lags=5)
    @test_throws DataValidationError test_box_pierce(y_nan; lags=5)

    # W4 (G6, H3): ARCH-LM n_eff > q + 1 (n >= 2q + 2) & NaN guards on ARCH-LM / Ljung-Box² / DW
    @test_throws ArgumentError test_arch_lm(randn(Xoshiro(18010), 10), 5)    # n = 2q (n_eff = q)
    @test_throws ArgumentError test_arch_lm(randn(Xoshiro(18011), 11), 5)    # n = 2q + 1 (n_eff = q + 1, exact fit)
    r_arch_ok = test_arch_lm(randn(Xoshiro(18012), 12), 5)                   # n = 2q + 2 (n_eff = q + 2 > q + 1)
    @test isfinite(r_arch_ok.statistic) && 0.0 <= r_arch_ok.pvalue <= 1.0
    @test_throws ArgumentError test_arch_lm(am, 40)                          # n=80, 2*40+2 = 82 > 80
    @test_throws DataValidationError test_arch_lm(y_nan, 5)
    @test_throws DataValidationError test_ljung_box_squared(y_nan; lags=5)
    @test_throws DataValidationError test_durbin_watson(y_nan)

    # EMP-141 & sibling audit: scale-invariant ARCH-LM, Ljung-Box², LB, BP & DW
    let rng = Xoshiro(1202)
        r_arch_u = [randn(rng) * (mod(t, 40) < 20 ? 0.5 : 2.5) for t in 1:400]
        lb_sq_u = test_ljung_box_squared(r_arch_u; lags=10)
        arch_u = test_arch_lm(r_arch_u, 5)
        lb_u = test_ljung_box(r_arch_u; lags=10)
        bp_u = test_box_pierce(r_arch_u; lags=10)
        dw_u = test_durbin_watson(r_arch_u)
        @test lb_sq_u.pvalue < 1e-3
        for target_sd in (5e-5, 1e-12, 1e12)
            r_arch_s = r_arch_u .* (target_sd / std(r_arch_u))
            lb_sq_s = test_ljung_box_squared(r_arch_s; lags=10)
            arch_s = test_arch_lm(r_arch_s, 5)
            lb_s = test_ljung_box(r_arch_s; lags=10)
            bp_s = test_box_pierce(r_arch_s; lags=10)
            dw_s = test_durbin_watson(r_arch_s)
            @test lb_sq_s.statistic ≈ lb_sq_u.statistic rtol=1e-10
            @test lb_sq_s.pvalue ≈ lb_sq_u.pvalue atol=1e-12
            @test arch_s.statistic ≈ arch_u.statistic rtol=1e-10
            @test arch_s.pvalue ≈ arch_u.pvalue atol=1e-12
            @test lb_s.statistic ≈ lb_u.statistic rtol=1e-10
            @test bp_s.statistic ≈ bp_u.statistic rtol=1e-10
            @test dw_s.statistic ≈ dw_u.statistic rtol=1e-10
        end
    end
    @test test_ljung_box_squared(fill(5e-5, 30); lags=5).statistic == 0.0
    @test test_ljung_box_squared(zeros(30); lags=5).pvalue == 1.0
    @test test_arch_lm(fill(5e-5, 30), 5).statistic == 0.0
    @test test_ljung_box(fill(5e-5, 30); lags=5).statistic == 0.0
    @test test_box_pierce(fill(5e-5, 30); lags=5).statistic == 0.0
    @test test_durbin_watson(zeros(30)).statistic == 2.0
end
