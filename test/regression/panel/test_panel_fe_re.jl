# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, DataFrames, Distributions, Random, Statistics
using StatsAPI: coef, vcov, residuals, predict, nobs, stderror, confint, r2
using LinearAlgebra

@testset "Panel Covariance" begin
    # Setup: small panel N=10, T=20
    rng = Random.Xoshiro(42)
    N_g = 10; T_p = 20; n = N_g * T_p
    ids = repeat(1:N_g, inner=T_p)
    ts = repeat(1:T_p, N_g)
    x1 = randn(rng, n)
    x2 = randn(rng, n)
    alpha = repeat(randn(rng, N_g), inner=T_p)
    y = alpha .+ 1.5 .* x1 .- 0.8 .* x2 .+ 0.3 .* randn(rng, n)

    df = DataFrame(id=ids, t=ts, x1=x1, x2=x2, y=y)
    pd = xtset(df, :id, :t)
    m = estimate_panel_reg(pd, :y, [:x1, :x2])

    # Extract internals for covariance testing
    X_dm = m.X  # stored X is original, but we can test via the model
    k = length(coef(m))

    @testset "Entity cluster SEs" begin
        se = stderror(m)
        @test length(se) == 2
        @test all(se .> 0)
    end

    @testset "Two-way cluster SEs" begin
        m2 = estimate_panel_reg(pd, :y, [:x1, :x2]; cov_type=:twoway)
        se2 = stderror(m2)
        @test length(se2) == 2
        @test all(se2 .> 0)
        # Two-way SEs should generally differ from entity-only
        @test se2 != stderror(m)
    end

    @testset "Driscoll-Kraay SEs" begin
        m3 = estimate_panel_reg(pd, :y, [:x1, :x2]; cov_type=:driscoll_kraay)
        se3 = stderror(m3)
        @test length(se3) == 2
        @test all(se3 .> 0)
    end

    @testset "OLS SEs" begin
        m4 = estimate_panel_reg(pd, :y, [:x1, :x2]; cov_type=:ols)
        se4 = stderror(m4)
        @test length(se4) == 2
        @test all(se4 .> 0)
    end

    @testset "Cluster vs classical SEs differ" begin
        m_ols = estimate_panel_reg(pd, :y, [:x1, :x2]; cov_type=:ols)
        m_clust = estimate_panel_reg(pd, :y, [:x1, :x2]; cov_type=:cluster)
        se_ols = stderror(m_ols)
        se_clust = stderror(m_clust)
        # Clustered SEs should generally be larger with group effects
        @test se_clust != se_ols
    end
end

@testset "estimate_panel_reg - Fixed Effects" begin
    @testset "Coefficient recovery with entity FE" begin
        rng = Random.Xoshiro(123)
        N_g = 50; T_p = 20; n = N_g * T_p
        beta_true = [1.5, -0.8]

        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        x1 = randn(rng, n)
        x2 = randn(rng, n)
        alpha = repeat(randn(rng, N_g) .* 2.0, inner=T_p)
        y = alpha .+ beta_true[1] .* x1 .+ beta_true[2] .* x2 .+ 0.5 .* randn(rng, n)

        df = DataFrame(id=ids, t=ts, x1=x1, x2=x2, y=y)
        pd = xtset(df, :id, :t)
        m = estimate_panel_reg(pd, :y, [:x1, :x2])

        # Coefficients should be close to true values
        @test abs(coef(m)[1] - 1.5) < 0.1
        @test abs(coef(m)[2] - (-0.8)) < 0.1

        # R-squared
        @test m.r2_within > 0.8
        @test m.r2_between >= 0.0
        @test m.r2_overall >= 0.0

        # Dimensions
        @test m.n_groups == 50
        @test nobs(m) == 1000
        @test m.method == :fe
        @test m.twoway == false
        @test length(m.group_effects) == 50
    end

    @testset "between-R² not degenerate to 1.0 (B3/T172)" begin
        rng = Random.Xoshiro(271)
        N_g = 20; T_p = 8; n = N_g * T_p
        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        x = repeat(randn(rng, N_g), inner=T_p) .+ 0.5 .* randn(rng, n)  # between + within
        alpha = repeat(randn(rng, N_g), inner=T_p)                     # entity fixed effect
        y = 1.0 .* x .+ alpha .+ 0.3 .* randn(rng, n)
        df = DataFrame(id=ids, t=ts, x=x, y=y)
        pd = xtset(df, :id, :t)
        m = estimate_panel_reg(pd, :y, [:x])
        # between/overall R² must NOT be trivially 1.0 (the α_i-absorption bug set it =1)
        @test 0 < m.r2_between < 1 - 1e-6
        @test 0 < m.r2_overall < 1 - 1e-6
        @test m.r2_within > 0
        # independent between-R² pin: between = cor(ȳ_i, x̄_i)² (scale-invariant in β̂)
        y_g = [mean(y[ids .== i]) for i in 1:N_g]
        x_g = [mean(x[ids .== i]) for i in 1:N_g]
        @test isapprox(m.r2_between, cor(y_g, x_g)^2; atol=1e-6)
    end

    @testset "Two-way FE" begin
        rng = Random.Xoshiro(456)
        N_g = 30; T_p = 15; n = N_g * T_p
        beta_true = [2.0, -1.0]

        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        x1 = randn(rng, n)
        x2 = randn(rng, n)
        alpha_i = repeat(randn(rng, N_g) .* 1.5, inner=T_p)
        gamma_t = repeat(randn(rng, T_p) .* 0.5, N_g)
        y = alpha_i .+ gamma_t .+ beta_true[1] .* x1 .+ beta_true[2] .* x2 .+ 0.3 .* randn(rng, n)

        df = DataFrame(id=ids, t=ts, x1=x1, x2=x2, y=y)
        pd = xtset(df, :id, :t)
        m = estimate_panel_reg(pd, :y, [:x1, :x2]; twoway=true)

        # Coefficients should be close to true values
        @test abs(coef(m)[1] - 2.0) < 0.15
        @test abs(coef(m)[2] - (-1.0)) < 0.15
        @test m.twoway == true
        @test m.r2_within > 0.8
    end

    @testset "StatsAPI interface" begin
        rng = Random.Xoshiro(789)
        N_g = 20; T_p = 10; n = N_g * T_p
        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        x1 = randn(rng, n)
        alpha = repeat(randn(rng, N_g), inner=T_p)
        y = alpha .+ 1.0 .* x1 .+ 0.5 .* randn(rng, n)

        df = DataFrame(id=ids, t=ts, x1=x1, y=y)
        pd = xtset(df, :id, :t)
        m = estimate_panel_reg(pd, :y, [:x1])

        @test length(coef(m)) == 1
        @test size(vcov(m)) == (1, 1)
        @test length(residuals(m)) == n
        @test length(predict(m)) == n
        @test nobs(m) == n
        @test length(stderror(m)) == 1
        @test stderror(m)[1] > 0

        ci = confint(m)
        @test size(ci) == (1, 2)
        @test ci[1, 1] < coef(m)[1] < ci[1, 2]

        @test r2(m) == m.r2_within
    end

    @testset "Display output" begin
        rng = Random.Xoshiro(101)
        N_g = 10; T_p = 10; n = N_g * T_p
        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        x1 = randn(rng, n)
        alpha = repeat(randn(rng, N_g), inner=T_p)
        y = alpha .+ 1.0 .* x1 .+ randn(rng, n)

        df = DataFrame(id=ids, t=ts, x1=x1, y=y)
        pd = xtset(df, :id, :t)
        m = estimate_panel_reg(pd, :y, [:x1])

        io = IOBuffer()
        show(io, m)
        output = String(take!(io))
        @test occursin("Fixed Effects", output)
        @test occursin("Within", output)
        @test occursin("Number of groups", output)
        @test occursin("x1", output)
    end

    @testset "Variance components" begin
        rng = Random.Xoshiro(202)
        N_g = 40; T_p = 25; n = N_g * T_p

        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        x1 = randn(rng, n)
        alpha = repeat(randn(rng, N_g) .* 3.0, inner=T_p)
        y = alpha .+ 1.0 .* x1 .+ 0.5 .* randn(rng, n)

        df = DataFrame(id=ids, t=ts, x1=x1, y=y)
        pd = xtset(df, :id, :t)
        m = estimate_panel_reg(pd, :y, [:x1])

        @test m.sigma_e > 0
        @test m.sigma_u > 0
        @test 0 <= m.rho <= 1
        # With large entity effects (sigma_u=3) and small noise (sigma_e=0.5),
        # rho should be large
        @test m.rho > 0.5
    end

    @testset "Input validation" begin
        rng = Random.Xoshiro(303)
        N_g = 5; T_p = 10; n = N_g * T_p
        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        x1 = randn(rng, n)
        y = randn(rng, n)

        df = DataFrame(id=ids, t=ts, x1=x1, y=y)
        pd = xtset(df, :id, :t)

        @test_throws ArgumentError estimate_panel_reg(pd, :y, [:x1]; model=:pooled)
        @test_throws ArgumentError estimate_panel_reg(pd, :y, [:x1]; cov_type=:invalid)
        @test_throws ArgumentError estimate_panel_reg(pd, :nonexistent, [:x1])
        @test_throws ArgumentError estimate_panel_reg(pd, :y, [:nonexistent])
    end
end

@testset "estimate_panel_reg — Random Effects" begin
    @testset "Coefficient recovery" begin
        # N=50, T=20, uncorrelated alpha_i with X
        rng = Random.Xoshiro(5001)
        N_g = 50; T_p = 20; n = N_g * T_p
        beta_true = [1.5, -0.8]

        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        x1 = randn(rng, n)
        x2 = randn(rng, n)
        # Random effects uncorrelated with regressors
        alpha = repeat(randn(rng, N_g) .* 2.0, inner=T_p)
        y = alpha .+ beta_true[1] .* x1 .+ beta_true[2] .* x2 .+ 0.5 .* randn(rng, n)

        df = DataFrame(id=ids, t=ts, x1=x1, x2=x2, y=y)
        pd = xtset(df, :id, :t)
        m = estimate_panel_reg(pd, :y, [:x1, :x2]; model=:re)

        @test m.method == :re
        @test abs(coef(m)[1] - 1.5) < 0.15
        @test abs(coef(m)[2] - (-0.8)) < 0.15
        @test length(coef(m)) == 2
        @test nobs(m) == n
        @test m.n_groups == N_g
    end

    @testset "Variance components" begin
        rng = Random.Xoshiro(5002)
        N_g = 50; T_p = 20; n = N_g * T_p

        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        x1 = randn(rng, n)
        alpha = repeat(randn(rng, N_g) .* 3.0, inner=T_p)
        y = alpha .+ 1.0 .* x1 .+ 0.5 .* randn(rng, n)

        df = DataFrame(id=ids, t=ts, x1=x1, y=y)
        pd = xtset(df, :id, :t)
        m = estimate_panel_reg(pd, :y, [:x1]; model=:re)

        @test m.sigma_u > 0
        @test m.sigma_e > 0
        @test m.theta !== nothing
        @test m.theta > 0
        @test 0 <= m.rho <= 1
        @test m.rho > 0.5  # large entity effects
    end

    @testset "R-squared variants" begin
        rng = Random.Xoshiro(5003)
        N_g = 40; T_p = 15; n = N_g * T_p

        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        x1 = randn(rng, n)
        alpha = repeat(randn(rng, N_g) .* 1.5, inner=T_p)
        y = alpha .+ 2.0 .* x1 .+ 0.3 .* randn(rng, n)

        df = DataFrame(id=ids, t=ts, x1=x1, y=y)
        pd = xtset(df, :id, :t)
        m = estimate_panel_reg(pd, :y, [:x1]; model=:re)

        @test 0 <= m.r2_within <= 1
        @test 0 <= m.r2_between <= 1
        @test 0 <= m.r2_overall <= 1
    end

    @testset "Display output" begin
        rng = Random.Xoshiro(5004)
        N_g = 10; T_p = 10; n = N_g * T_p
        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        x1 = randn(rng, n)
        alpha = repeat(randn(rng, N_g), inner=T_p)
        y = alpha .+ 1.0 .* x1 .+ randn(rng, n)

        df = DataFrame(id=ids, t=ts, x1=x1, y=y)
        pd = xtset(df, :id, :t)
        m = estimate_panel_reg(pd, :y, [:x1]; model=:re)

        io = IOBuffer()
        show(io, m)
        output = String(take!(io))
        @test occursin("Random Effects", output)
        @test occursin("theta", output)
    end
end

@testset "estimate_panel_reg — First Differences" begin
    @testset "Coefficient recovery" begin
        rng = Random.Xoshiro(6001)
        N_g = 50; T_p = 20; n = N_g * T_p
        beta_true = [1.5, -0.8]

        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        # Persistent X (random walk component) to ensure FD works well
        x1 = randn(rng, n)
        x2 = randn(rng, n)
        alpha = repeat(randn(rng, N_g) .* 2.0, inner=T_p)
        y = alpha .+ beta_true[1] .* x1 .+ beta_true[2] .* x2 .+ 0.5 .* randn(rng, n)

        df = DataFrame(id=ids, t=ts, x1=x1, x2=x2, y=y)
        pd = xtset(df, :id, :t)
        m = estimate_panel_reg(pd, :y, [:x1, :x2]; model=:fd)

        @test m.method == :fd
        @test abs(coef(m)[1] - 1.5) < 0.2
        @test abs(coef(m)[2] - (-0.8)) < 0.2
        @test length(coef(m)) == 2
        # n_obs should be NT - N (one obs dropped per group)
        @test nobs(m) == N_g * (T_p - 1)
    end

    @testset "Handles time gaps" begin
        # Panel with a gap in time
        rng = Random.Xoshiro(6002)
        N_g = 10; n_obs = N_g * 5
        ids = repeat(1:N_g, inner=5)
        # Time periods with a gap: 1,2,3,5,6 (skip 4)
        ts = repeat([1,2,3,5,6], N_g)
        x1 = randn(rng, n_obs)
        alpha = repeat(randn(rng, N_g), inner=5)
        y = alpha .+ 1.0 .* x1 .+ 0.3 .* randn(rng, n_obs)

        df = DataFrame(id=ids, t=ts, x1=x1, y=y)
        pd = xtset(df, :id, :t)
        m = estimate_panel_reg(pd, :y, [:x1]; model=:fd)

        # Should have N_g * 3 obs (only consecutive: 1->2, 2->3, 5->6)
        @test nobs(m) == N_g * 3
        @test m.method == :fd
    end

    @testset "Display output" begin
        rng = Random.Xoshiro(6003)
        N_g = 10; T_p = 10; n = N_g * T_p
        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        x1 = randn(rng, n)
        alpha = repeat(randn(rng, N_g), inner=T_p)
        y = alpha .+ 1.0 .* x1 .+ randn(rng, n)

        df = DataFrame(id=ids, t=ts, x1=x1, y=y)
        pd = xtset(df, :id, :t)
        m = estimate_panel_reg(pd, :y, [:x1]; model=:fd)

        io = IOBuffer()
        show(io, m)
        output = String(take!(io))
        @test occursin("First-Difference", output)
    end
end

@testset "estimate_panel_reg — Between" begin
    @testset "Coefficient recovery" begin
        # Between variation: time-invariant component drives identification
        rng = Random.Xoshiro(7001)
        N_g = 100; T_p = 10; n = N_g * T_p
        beta_true = [2.0, -1.0]

        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        # X with large between variation (group-level component)
        x1_between = repeat(randn(rng, N_g) .* 3.0, inner=T_p)
        x1_within = randn(rng, n) .* 0.5
        x1 = x1_between .+ x1_within
        x2_between = repeat(randn(rng, N_g) .* 3.0, inner=T_p)
        x2_within = randn(rng, n) .* 0.5
        x2 = x2_between .+ x2_within
        y = beta_true[1] .* x1 .+ beta_true[2] .* x2 .+ 0.5 .* randn(rng, n)

        df = DataFrame(id=ids, t=ts, x1=x1, x2=x2, y=y)
        pd = xtset(df, :id, :t)
        m = estimate_panel_reg(pd, :y, [:x1, :x2]; model=:between)

        @test m.method == :between
        @test abs(coef(m)[1] - 2.0) < 0.3
        @test abs(coef(m)[2] - (-1.0)) < 0.3
        @test length(coef(m)) == 2
        # n_obs = N (number of groups)
        @test nobs(m) == N_g
        @test m.n_groups == N_g
    end

    @testset "R-squared" begin
        rng = Random.Xoshiro(7002)
        N_g = 80; T_p = 10; n = N_g * T_p

        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        x1 = repeat(randn(rng, N_g) .* 2.0, inner=T_p) .+ randn(rng, n) .* 0.3
        y = 1.5 .* x1 .+ 0.3 .* randn(rng, n)

        df = DataFrame(id=ids, t=ts, x1=x1, y=y)
        pd = xtset(df, :id, :t)
        m = estimate_panel_reg(pd, :y, [:x1]; model=:between)

        @test m.r2_between > 0.5
    end

    @testset "Display output" begin
        rng = Random.Xoshiro(7003)
        N_g = 20; T_p = 5; n = N_g * T_p
        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        x1 = randn(rng, n)
        y = 1.0 .* x1 .+ randn(rng, n)

        df = DataFrame(id=ids, t=ts, x1=x1, y=y)
        pd = xtset(df, :id, :t)
        m = estimate_panel_reg(pd, :y, [:x1]; model=:between)

        io = IOBuffer()
        show(io, m)
        output = String(take!(io))
        @test occursin("Between", output)
    end
end

@testset "estimate_panel_reg — CRE (Mundlak)" begin
    @testset "CRE slopes approximate FE slopes" begin
        rng = Random.Xoshiro(8001)
        N_g = 50; T_p = 20; n = N_g * T_p
        beta_true = [1.5, -0.8]

        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        x1 = randn(rng, n)
        x2 = randn(rng, n)
        # Correlated effects (alpha depends on mean X)
        x1_means = repeat([mean(x1[((i-1)*T_p+1):(i*T_p)]) for i in 1:N_g], inner=T_p)
        alpha = repeat(randn(rng, N_g) .* 1.0, inner=T_p) .+ 0.5 .* x1_means
        y = alpha .+ beta_true[1] .* x1 .+ beta_true[2] .* x2 .+ 0.5 .* randn(rng, n)

        df = DataFrame(id=ids, t=ts, x1=x1, x2=x2, y=y)
        pd = xtset(df, :id, :t)

        m_fe = estimate_panel_reg(pd, :y, [:x1, :x2]; model=:fe)
        m_cre = estimate_panel_reg(pd, :y, [:x1, :x2]; model=:cre)

        @test m_cre.method == :cre
        # CRE original slopes should approximate FE slopes
        @test abs(coef(m_cre)[1] - coef(m_fe)[1]) < 0.3
        @test abs(coef(m_cre)[2] - coef(m_fe)[2]) < 0.3
    end

    @testset "Variable names include mean variables" begin
        rng = Random.Xoshiro(8002)
        N_g = 20; T_p = 10; n = N_g * T_p
        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        x1 = randn(rng, n)
        x2 = randn(rng, n)
        alpha = repeat(randn(rng, N_g), inner=T_p)
        y = alpha .+ 1.0 .* x1 .- 0.5 .* x2 .+ randn(rng, n)

        df = DataFrame(id=ids, t=ts, x1=x1, x2=x2, y=y)
        pd = xtset(df, :id, :t)
        m = estimate_panel_reg(pd, :y, [:x1, :x2]; model=:cre)

        @test length(m.varnames) == 4
        @test m.varnames == ["x1", "x2", "x1_mean", "x2_mean"]
        @test length(coef(m)) == 4
    end

    @testset "Theta and variance components" begin
        rng = Random.Xoshiro(8003)
        N_g = 40; T_p = 15; n = N_g * T_p
        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        x1 = randn(rng, n)
        alpha = repeat(randn(rng, N_g) .* 2.0, inner=T_p)
        y = alpha .+ 1.5 .* x1 .+ 0.5 .* randn(rng, n)

        df = DataFrame(id=ids, t=ts, x1=x1, y=y)
        pd = xtset(df, :id, :t)
        m = estimate_panel_reg(pd, :y, [:x1]; model=:cre)

        @test m.theta !== nothing
        @test m.theta > 0
        @test m.sigma_u > 0
        @test m.sigma_e > 0
        @test 0 <= m.rho <= 1
    end

    @testset "Display output" begin
        rng = Random.Xoshiro(8004)
        N_g = 10; T_p = 10; n = N_g * T_p
        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        x1 = randn(rng, n)
        alpha = repeat(randn(rng, N_g), inner=T_p)
        y = alpha .+ 1.0 .* x1 .+ randn(rng, n)

        df = DataFrame(id=ids, t=ts, x1=x1, y=y)
        pd = xtset(df, :id, :t)
        m = estimate_panel_reg(pd, :y, [:x1]; model=:cre)

        io = IOBuffer()
        show(io, m)
        output = String(take!(io))
        @test occursin("Correlated RE", output)
        @test occursin("x1_mean", output)
    end
end

@testset "estimate_panel_reg -- Arellano-Bond" begin
    rng = Random.Xoshiro(9001)
    N_g = 100; T_p = 20; n = N_g * T_p

    ids = repeat(1:N_g, inner=T_p)
    ts = repeat(1:T_p, N_g)

    # Dynamic panel DGP: y_t = 0.3*y_{t-1} + 0.5*x_t + alpha_i + error
    alpha = repeat(randn(rng, N_g) .* 0.5, inner=T_p)
    x = randn(rng, n)
    y = zeros(n)
    for g in 1:N_g
        base = (g - 1) * T_p
        y[base + 1] = alpha[base + 1] + 0.5 * x[base + 1] + 0.3 * randn(rng)
        for t in 2:T_p
            y[base + t] = 0.3 * y[base + t - 1] + 0.5 * x[base + t] + alpha[base + t] + 0.3 * randn(rng)
        end
    end

    df = DataFrame(id=ids, t=ts, x=x, y=y)
    pd = xtset(df, :id, :t)

    m = estimate_panel_reg(pd, :y, [:x]; model=:ab)
    @test m isa PanelRegModel{Float64}
    @test m.method == :ab
    @test length(coef(m)) >= 2  # L.y + x
    @test length(m.varnames) >= 2
    @test m.varnames[1] == "L.y"
    @test m.varnames[2] == "x"
    # Coefficients should be near DGP (0.3, 0.5)
    @test abs(coef(m)[1] - 0.3) < 0.15
    @test abs(coef(m)[2] - 0.5) < 0.15

    # (T083) Full GMM coefficient covariance (was diagonal-only)
    V = vcov(m)
    @test size(V) == (length(coef(m)), length(coef(m)))
    @test isapprox(V, V')                                  # symmetric
    @test isapprox(diag(V), stderror(m) .^ 2)              # SEs unchanged (diagonal)
    @test any(abs.(V - Diagonal(diag(V))) .> 0)            # off-diagonals nonzero — the fix
    # joint Wald now uses the off-diagonals ⇒ differs from the diagonal-only version
    W_full = coef(m)' * inv(V) * coef(m)
    W_diag = sum(coef(m) .^ 2 ./ diag(V))
    @test !isapprox(W_full, W_diag; rtol=1e-6)

    # (T083) Arellano-Bond serial-correlation diagnostics: reject AR(1), not AR(2)
    d = m.dynamic_diagnostics
    @test d !== nothing
    @test d.ar1_p < 0.05          # FD of iid error is MA(1) ⇒ negative AR(1) ⇒ reject
    @test abs(d.ar1) > 2
    @test d.ar2_p > 0.05          # zero lag-2 autocovariance ⇒ do NOT reject
    @test abs(d.ar2) < 2.5
    ar2 = test_arellano_bond_ar(m; order=2)
    @test ar2.statistic == d.ar2 && ar2.pvalue == d.ar2_p
    @test test_arellano_bond_ar(m; order=1).statistic == d.ar1

    # (T083) Hansen J overidentification
    @test d.hansen_df == d.n_instruments - length(coef(m))
    @test d.hansen_df > 0
    @test 0 <= d.hansen_p <= 1
    @test d.hansen_p > 0.01       # valid instruments in this correctly-specified DGP

    # (T083) report surfaces the diagnostics
    io = IOBuffer(); show(io, m); s = String(take!(io))
    @test occursin("AR(2)", s)
    @test occursin("Hansen", s)
end

@testset "estimate_panel_reg -- Blundell-Bond" begin
    rng = Random.Xoshiro(9002)
    N_g = 100; T_p = 20; n = N_g * T_p

    ids = repeat(1:N_g, inner=T_p)
    ts = repeat(1:T_p, N_g)

    alpha = repeat(randn(rng, N_g) .* 0.5, inner=T_p)
    x = randn(rng, n)
    y = zeros(n)
    for g in 1:N_g
        base = (g - 1) * T_p
        y[base + 1] = alpha[base + 1] + 0.5 * x[base + 1] + 0.3 * randn(rng)
        for t in 2:T_p
            y[base + t] = 0.3 * y[base + t - 1] + 0.5 * x[base + t] + alpha[base + t] + 0.3 * randn(rng)
        end
    end

    df = DataFrame(id=ids, t=ts, x=x, y=y)
    pd = xtset(df, :id, :t)

    m = estimate_panel_reg(pd, :y, [:x]; model=:bb)
    @test m isa PanelRegModel{Float64}
    @test m.method == :bb
    @test length(coef(m)) >= 2
    @test m.varnames[1] == "L.y"
    @test m.varnames[2] == "x"
    # Coefficients should be near DGP (0.3, 0.5)
    @test abs(coef(m)[1] - 0.3) < 0.15
    @test abs(coef(m)[2] - 0.5) < 0.15

    # (T083) full vcov + diagnostics also populated for Blundell-Bond
    V = vcov(m)
    @test size(V) == (length(coef(m)), length(coef(m)))
    @test any(abs.(V - Diagonal(diag(V))) .> 0)
    d = m.dynamic_diagnostics
    @test d !== nothing
    @test d.ar1_p < 0.05
    @test d.ar2_p > 0.05
    @test d.hansen_df == d.n_instruments - length(coef(m))
end

# =============================================================================
# T089 (#188): M-33 absorbed-FE cluster dof, M-35 between cov_type warning
# =============================================================================

@testset "T089: panel cluster dof + between cov_type warning" begin

    @testset "M-33: n_absorbed scales the cluster correction" begin
        rng = Random.Xoshiro(18933)
        N_g = 8; T_p = 12; n = N_g * T_p; k = 2
        X = randn(rng, n, k)
        resid = randn(rng, n)
        groups = repeat(1:N_g, inner=T_p)
        time_ids = repeat(1:T_p, N_g)
        XtXinv = Matrix(MacroEconometricModels.robust_inv(X' * X))

        V0 = MacroEconometricModels._panel_cluster_vcov(X, resid, XtXinv, groups)
        n_abs = 5
        V1 = MacroEconometricModels._panel_cluster_vcov(X, resid, XtXinv, groups; n_absorbed=n_abs)

        # The correction rescales the whole matrix by (n-k)/(n-k-n_absorbed)
        ratio = (n - k) / (n - k - n_abs)
        @test V1 ≈ V0 .* ratio atol = 1e-12
        # Every clustered SE strictly increases by sqrt(ratio)
        @test all(sqrt.(diag(V1)) .≈ sqrt.(diag(V0)) .* sqrt(ratio))

        # Threaded through _panel_vcov (:cluster branch)
        V2 = MacroEconometricModels._panel_vcov(X, resid, XtXinv, groups, time_ids, :cluster;
                                                n_absorbed=n_abs)
        @test V2 ≈ V1 atol = 1e-12

        # Default is inert
        V3 = MacroEconometricModels._panel_vcov(X, resid, XtXinv, groups, time_ids, :cluster)
        @test V3 ≈ V0 atol = 1e-12

        # Time-cluster variant takes the same kwarg
        Vt0 = MacroEconometricModels._panel_time_cluster_vcov(X, resid, XtXinv, time_ids)
        Vt1 = MacroEconometricModels._panel_time_cluster_vcov(X, resid, XtXinv, time_ids; n_absorbed=n_abs)
        @test Vt1 ≈ Vt0 .* ratio atol = 1e-12
    end

    @testset "M-35: between estimator warns when cov_type is ignored" begin
        rng = Random.Xoshiro(18935)
        N_g = 12; T_p = 6; n = N_g * T_p
        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        x1 = repeat(randn(rng, N_g), inner=T_p) .+ 0.5 .* randn(rng, n)
        y = 2.0 .* x1 .+ repeat(randn(rng, N_g), inner=T_p) .+ 0.3 .* randn(rng, n)
        df = DataFrame(id=ids, t=ts, x1=x1, y=y)
        pd = xtset(df, :id, :t)

        # Default cov_type=:cluster is silently classical -> now warns
        m_warn = @test_logs (:warn, r"between estimator uses classical") estimate_panel_reg(
            pd, :y, [:x1]; model=:between)
        # Explicit :ols does not warn
        m_ols = @test_logs estimate_panel_reg(pd, :y, [:x1]; model=:between, cov_type=:ols)
        # Both return the same (classical) covariance
        @test vcov(m_warn) ≈ vcov(m_ols) atol = 1e-12
    end

end

# =============================================================================
# T090 (#189) SUB-1: group-index map equivalence (perf refactor, exact)
# =============================================================================

@testset "T090 SUB-1: _group_index_map == findall" begin
    rng = Random.Xoshiro(19001)
    ids = rand(rng, [3, 7, 1, 12, 5], 500)  # unsorted, repeated group labels
    gmap = MacroEconometricModels._group_index_map(ids)
    @test sort(collect(keys(gmap))) == sort(unique(ids))
    for g in unique(ids)
        @test gmap[g] == findall(==(g), ids)  # exact: ascending order preserved
    end

    # End-to-end: FE via estimate_panel_reg equals a manual findall-based within-demean OLS
    N_g = 15; T_p = 8; n = N_g * T_p
    groups = repeat(1:N_g, inner=T_p)
    ts = repeat(1:T_p, N_g)
    x1 = randn(rng, n)
    y = repeat(randn(rng, N_g), inner=T_p) .+ 1.3 .* x1 .+ 0.4 .* randn(rng, n)
    df = DataFrame(id=groups, t=ts, x1=x1, y=y)
    pd = xtset(df, :id, :t)
    m_fe = estimate_panel_reg(pd, :y, [:x1]; model=:fe, cov_type=:ols)

    # manual pre-change algorithm (findall per group)
    y_dm = similar(y); x_dm = similar(x1)
    for g in 1:N_g
        idx = findall(==(g), groups)
        y_dm[idx] = y[idx] .- mean(y[idx])
        x_dm[idx] = x1[idx] .- mean(x1[idx])
    end
    beta_manual = (x_dm' * x_dm) \ (x_dm' * y_dm)
    @test coef(m_fe)[1] ≈ beta_manual atol = 1e-12
end
