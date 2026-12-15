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

    @testset "OLS SEs exact match to dummy OLS (RP-H1)" begin
        m4 = estimate_panel_reg(pd, :y, [:x1, :x2]; cov_type=:ols)
        se4 = stderror(m4)
        @test length(se4) == 2
        @test all(se4 .> 0)

        # Short-T balanced FE (N=100, T=2): FE :ols SE must match explicit dummy OLS SE exactly!
        rng = Random.Xoshiro(7101)
        Ns, Ts = 100, 2; ns = Ns * Ts
        ids_s = repeat(1:Ns, inner=Ts); ts_s = repeat(1:Ts, Ns)
        xs = randn(rng, ns)
        ys = repeat(randn(rng, Ns), inner=Ts) .+ 1.5 .* xs .+ 0.5 .* randn(rng, ns)
        pd_s = xtset(DataFrame(id=ids_s, t=ts_s, x=xs, y=ys), :id, :t)
        m_fe_ols = estimate_panel_reg(pd_s, :y, [:x]; model=:fe, cov_type=:ols)
        D_s = [Float64(ids_s[i] == g) for i in 1:ns, g in 1:Ns]
        X_dum = hcat(xs, D_s)
        b_dum = X_dum \ ys
        r_dum = ys .- X_dum * b_dum
        s2_dum = dot(r_dum, r_dum) / (ns - Ns - 1)
        se_dum = sqrt(s2_dum * inv(X_dum' * X_dum)[1, 1])
        @test coef(m_fe_ols)[1] ≈ b_dum[1] atol=1e-10
        @test stderror(m_fe_ols)[1] ≈ se_dum rtol=1e-10
        # M-9: classical OLS F-test p-value uses dof_residual(m), not N - 1
        @test m_fe_ols.f_pval ≈ ccdf(FDist(1, dof_residual(m_fe_ols)), m_fe_ols.f_stat) rtol=1e-10
    end

    @testset "Two-way cluster collision-free on time_ids <= 0 & PSD (M-2)" begin
        rng = Random.Xoshiro(7102)
        N2, T2 = 15, 10; n2 = N2 * T2
        ids2 = repeat(1:N2, inner=T2)
        x1_2 = randn(rng, n2); x2_2 = randn(rng, n2)
        y_2 = repeat(randn(rng, N2), inner=T2) .+ 1.2 .* x1_2 .- 0.7 .* x2_2 .+ 0.5 .* randn(rng, n2)
        pd_pos = xtset(DataFrame(id=ids2, t=repeat(1:T2, N2), x1=x1_2, x2=x2_2, y=y_2), :id, :t)
        pd_z   = xtset(DataFrame(id=ids2, t=repeat(0:(T2 - 1), N2), x1=x1_2, x2=x2_2, y=y_2), :id, :t)
        pd_neg = xtset(DataFrame(id=ids2, t=repeat(-5:(T2 - 6), N2), x1=x1_2, x2=x2_2, y=y_2), :id, :t)
        m_pos = estimate_panel_reg(pd_pos, :y, [:x1, :x2]; cov_type=:twoway)
        m_z   = estimate_panel_reg(pd_z,   :y, [:x1, :x2]; cov_type=:twoway)
        m_neg = estimate_panel_reg(pd_neg, :y, [:x1, :x2]; cov_type=:twoway)
        @test vcov(m_z) ≈ vcov(m_pos) atol=1e-12
        @test vcov(m_neg) ≈ vcov(m_pos) atol=1e-12
        @test minimum(eigvals(Symmetric((vcov(m_pos) .+ vcov(m_pos)') ./ 2))) >= -1e-12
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

        # RP-H2: TWFE stored residuals exclude large common time effects gamma_t (no spurious Pesaran CD!)
        rng = Random.Xoshiro(7103)
        N_tw, T_tw = 40, 20; n_tw = N_tw * T_tw
        ids_tw = repeat(1:N_tw, inner=T_tw); ts_tw = repeat(1:T_tw, N_tw)
        x_tw = randn(rng, n_tw)
        alpha_tw = repeat(randn(rng, N_tw), inner=T_tw)
        gamma_tw = repeat(5.0 .* randn(rng, T_tw), N_tw)
        e_tw = 0.5 .* randn(rng, n_tw)
        y_tw = alpha_tw .+ gamma_tw .+ 1.5 .* x_tw .+ e_tw
        pd_tw = xtset(DataFrame(id=ids_tw, t=ts_tw, x=x_tw, y=y_tw), :id, :t)
        m_tw2 = estimate_panel_reg(pd_tw, :y, [:x]; model=:fe, twoway=true)
        # Residual norm is O(sqrt(n_tw)*0.5) ≈ 14, NOT inflated by ||gamma_tw|| ≈ 140
        @test norm(residuals(m_tw2)) < 25.0
        # Exact match against explicit two-way entity+time dummy OLS residuals (RP-H2)
        D_ent = [Float64(ids_tw[i] == g) for i in 1:n_tw, g in 1:N_tw]
        D_tim = [Float64(ts_tw[i] == t) for i in 1:n_tw, t in 2:T_tw]
        X_tw_dum = hcat(x_tw, D_ent, D_tim)
        r_tw_dum = y_tw .- X_tw_dum * (X_tw_dum \ y_tw)
        @test residuals(m_tw2) ≈ r_tw_dum atol=1e-9
        # TWFE imposes Σ_i e_it = 0 (mild negative CD ≈ -3 per Pesaran 2015), vs old +92 blowup
        @test abs(test_pesaran_cd(m_tw2).statistic) < 5.0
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
        # M-8: twoway=true rejected cleanly for non-:fe estimators
        for mdl in (:re, :fd, :between, :cre)
            @test_throws ArgumentError estimate_panel_reg(pd, :y, [:x1]; model=mdl, twoway=true)
        end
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
        @test r2(m) == m.r2_overall
    end

    @testset "Unbalanced RE & CRE quasi-demeaned constant (1 - theta_i) (RP-C1)" begin
        # Exact RP-C1 reproduction: unbalanced panel (half T=2, half T=20), alpha=100, E[x]=5
        rng = Random.Xoshiro(7104)
        ids_u = Int[]; ts_u = Int[]; xu = Float64[]; yu = Float64[]
        for i in 1:200
            Ti = i <= 100 ? 2 : 20
            ai = 100.0 + 2.0 * randn(rng)
            for t in 1:Ti
                xi = 5.0 + randn(rng)
                push!(ids_u, i); push!(ts_u, t); push!(xu, xi)
                push!(yu, ai + 1.0 * xi + randn(rng))
            end
        end
        pd_u = xtset(DataFrame(id=ids_u, t=ts_u, x=xu, y=yu), :id, :t)
        m_fe_u = estimate_panel_reg(pd_u, :y, [:x]; model=:fe)
        m_re_u = estimate_panel_reg(pd_u, :y, [:x]; model=:re)
        m_cre_u = estimate_panel_reg(pd_u, :y, [:x]; model=:cre)
        # Old untransformed `1` biased RE to ~1.328; exact (1 - θ_i) recovers 1.0 accurately!
        @test abs(coef(m_fe_u)[1] - 1.0) < 0.08
        @test abs(coef(m_re_u)[1] - 1.0) < 0.08
        @test abs(coef(m_cre_u)[1] - coef(m_fe_u)[1]) < 0.05

        # Balanced RE with large intercept alpha=10: residuals must have mean ≈ 0 (NOT ~9.83!)
        Nb, Tb = 50, 10; nb = Nb * Tb
        xb = randn(rng, nb)
        yb = 10.0 .+ repeat(2.0 .* randn(rng, Nb), inner=Tb) .+ 1.5 .* xb .+ randn(rng, nb)
        pd_b = xtset(DataFrame(id=repeat(1:Nb, inner=Tb), t=repeat(1:Tb, Nb), x=xb, y=yb), :id, :t)
        m_re_b = estimate_panel_reg(pd_b, :y, [:x]; model=:re)
        @test abs(mean(residuals(m_re_b))) < 0.8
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
        m = estimate_panel_reg(pd, :y, [:x1]; model=:between, cov_type=:ols)

        @test m.r2_between > 0.5
        # M-9: r2(m_between) must return r2_between (NOT 0.0 from r2_within!)
        @test r2(m) == m.r2_between
        @test r2(m) > 0.5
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
        @test r2(m) == m.r2_overall
    end
end

# (Dynamic Panel GMM tests for :ab / :bb live in test_panel_dynamic_gmm.jl)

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
