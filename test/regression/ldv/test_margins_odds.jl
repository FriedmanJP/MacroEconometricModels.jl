# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using LinearAlgebra, Statistics, Random, Distributions

@testset "Marginal Effects and Odds Ratios" begin

    @testset "MarginalEffects type construction" begin
        k = 3
        me = MarginalEffects{Float64}(
            [0.1, 0.2, -0.05],
            [0.01, 0.02, 0.01],
            [10.0, 10.0, -5.0],
            [0.0, 0.0, 0.0],
            [0.08, 0.16, -0.07],
            [0.12, 0.24, -0.03],
            ["x1", "x2", "x3"],
            :ame, 0.95
        )

        @test me.effects == [0.1, 0.2, -0.05]
        @test me.type == :ame
        @test me.conf_level == 0.95
        @test length(me.varnames) == k

        io = IOBuffer()
        show(io, me)
        output = String(take!(io))
        @test occursin("Average Marginal Effects", output)
    end

    # ---- Shared data for logit ----
    rng = Xoshiro(8001)
    n_logit = 1000
    beta_true_logit = [0.0, 1.5, -1.0]
    X_logit = hcat(ones(n_logit), randn(rng, n_logit, 2))
    p_logit = 1.0 ./ (1.0 .+ exp.(-X_logit * beta_true_logit))
    y_logit = Float64.(rand(rng, n_logit) .< p_logit)
    m_logit = estimate_logit(y_logit, X_logit; varnames=["const", "x1", "x2"])

    # ---- Shared data for probit ----
    rng = Xoshiro(8002)
    n_probit = 1000
    beta_true_probit = [0.0, 1.0, -0.8]
    X_probit = hcat(ones(n_probit), randn(rng, n_probit, 2))
    d_norm = Distributions.Normal()
    p_probit = Distributions.cdf.(d_norm, X_probit * beta_true_probit)
    y_probit = Float64.(rand(rng, n_probit) .< p_probit)
    m_probit = estimate_probit(y_probit, X_probit; varnames=["const", "x1", "x2"])

    @testset "Logit AME — basic properties" begin
        me = marginal_effects(m_logit)

        @test me.type == :ame
        @test length(me.effects) == 3
        @test length(me.se) == 3
        @test length(me.z_stat) == 3
        @test length(me.p_values) == 3
        @test me.conf_level == 0.90
        @test me.varnames == ["const", "x1", "x2"]

        # Intercept has no marginal effect (NaN); slopes have positive SEs
        @test isnan(me.effects[1]) && isnan(me.se[1])
        @test all(me.se[2:end] .> 0)

        # CIs should bracket effects (non-intercept)
        @test all(me.ci_lower[2:end] .< me.effects[2:end])
        @test all(me.ci_upper[2:end] .> me.effects[2:end])

        # AME_j ≈ mean(p*(1-p)) * beta_j
        @test me.effects[2] > 0
        @test me.effects[3] < 0
    end

    @testset "Logit MEM — basic properties" begin
        me = marginal_effects(m_logit; type=:mem)

        @test me.type == :mem
        @test length(me.effects) == 3
        @test all(me.se[2:end] .> 0)
        @test all(me.ci_lower[2:end] .< me.effects[2:end])
        @test all(me.ci_upper[2:end] .> me.effects[2:end])

        me_ame = marginal_effects(m_logit; type=:ame)
        for j in 2:3
            @test sign(me.effects[j]) == sign(me_ame.effects[j])
        end
    end

    @testset "Logit MER — basic properties & validation" begin
        me = marginal_effects(m_logit; type=:mer, at=Dict(2 => 0.0, 3 => 0.0))
        @test me.type == :mer
        @test length(me.effects) == 3
        @test all(me.se[2:end] .> 0)

        @test_throws ArgumentError marginal_effects(m_logit; type=:mer)
        @test_throws ArgumentError marginal_effects(m_logit; type=:mer, at=Dict(99 => 0.0))
        @test_throws ArgumentError marginal_effects(m_logit; type=:invalid)
    end

    @testset "Probit AME, MEM, MER & logit comparison" begin
        me = marginal_effects(m_probit)

        @test me.type == :ame
        @test length(me.effects) == 3
        @test isnan(me.effects[1]) && isnan(me.se[1])
        @test all(me.se[2:end] .> 0)
        @test all(me.ci_lower[2:end] .< me.effects[2:end])
        @test all(me.ci_upper[2:end] .> me.effects[2:end])
        @test me.effects[2] > 0
        @test me.effects[3] < 0

        me_mem = marginal_effects(m_probit; type=:mem)
        @test me_mem.type == :mem
        @test length(me_mem.effects) == 3

        me_mer = marginal_effects(m_probit; type=:mer, at=Dict(2 => 0.5))
        @test me_mer.type == :mer
        @test length(me_mer.effects) == 3

        me_l = marginal_effects(m_logit)
        @test sign(me_l.effects[2]) == sign(me.effects[2])
        @test sign(me_l.effects[3]) == sign(me.effects[3])
    end

    @testset "Confidence level affects CI width & show method" begin
        me_90 = marginal_effects(m_logit; conf_level=0.90)
        me_95 = marginal_effects(m_logit; conf_level=0.95)
        me_99 = marginal_effects(m_logit; conf_level=0.99)

        for j in 2:3
            w90 = me_90.ci_upper[j] - me_90.ci_lower[j]
            w95 = me_95.ci_upper[j] - me_95.ci_lower[j]
            w99 = me_99.ci_upper[j] - me_99.ci_lower[j]
            @test w99 > w95 > w90
        end

        @test occursin("Average Marginal Effects", sprint(show, me_90))
        @test occursin("Marginal Effects", sprint(show, me_90))
        @test occursin("Marginal Effects at Mean", sprint(show, marginal_effects(m_logit; type=:mem)))
    end

    @testset "M-28: discrete-change AME/MEM for binary regressors" begin
        rng = Xoshiro(18802)
        n = 800
        x1 = randn(rng, n)
        d = Float64.(rand(rng, n) .< 0.4)
        X = hcat(ones(n), x1, d)
        beta_dgp = [-0.2, 1.0, 0.7]
        p = 1.0 ./ (1.0 .+ exp.(-X * beta_dgp))
        y = Float64.(rand(rng, n) .< p)

        dist = Normal()
        for (est, F, f) in ((estimate_logit,
                             eta -> 1 / (1 + exp(-eta)),
                             eta -> (q = 1 / (1 + exp(-eta)); q * (1 - q))),
                            (estimate_probit,
                             eta -> cdf(dist, eta),
                             eta -> pdf(dist, eta)))
            m = est(y, X)
            b = coef(m)
            me = marginal_effects(m)

            eta = m.X * b
            eta1 = eta .+ (1.0 .- X[:, 3]) .* b[3]
            eta0 = eta .- X[:, 3] .* b[3]

            # Oracle: discrete change == mean_i [F(eta | d=1) - F(eta | d=0)]
            ame_d = mean(F.(eta1) .- F.(eta0))
            @test me.effects[3] ≈ ame_d atol = 1e-10
            @test abs(me.effects[3] - mean(f.(eta)) * b[3]) > 1e-6

            # Continuous column keeps the derivative formula
            @test me.effects[2] ≈ mean(f.(eta)) * b[2] atol = 1e-10

            # Intercept has no ME
            @test isnan(me.effects[1]) && isnan(me.se[1]) && isnan(me.p_values[1])
            @test isnan(me.ci_lower[1]) && isnan(me.ci_upper[1])

            # Delta-method SE for the binary column
            f1 = f.(eta1)
            f0 = f.(eta0)
            G_row = [mean(f1 .- f0), mean((f1 .- f0) .* X[:, 2]), mean(f1)]
            se_d = sqrt(dot(G_row, m.vcov_mat * G_row))
            @test me.se[3] ≈ se_d atol = 1e-10
            @test me.se[3] > 0

            # MEM discrete change at the mean
            me_mem = marginal_effects(m; type = :mem)
            xbar = vec(mean(X, dims = 1))
            eta_bar = dot(xbar, b)
            mem_d = F(eta_bar + (1 - xbar[3]) * b[3]) - F(eta_bar - xbar[3] * b[3])
            @test me_mem.effects[3] ≈ mem_d atol = 1e-10
            @test isnan(me_mem.effects[1])
        end
    end

    @testset "Odds ratios — basic properties, CI, delta-method SE & RPT-02 display" begin
        result = odds_ratio(m_logit)

        @test length(result.or) == 3
        @test length(result.se) == 3
        @test length(result.ci_lower) == 3
        @test length(result.ci_upper) == 3
        @test result.varnames == ["const", "x1", "x2"]
        @test all(result.or .> 0)
        @test result.or ≈ exp.(coef(m_logit))
        @test all(result.se .> 0)
        @test all(result.ci_lower .< result.or)
        @test all(result.ci_upper .> result.or)
        @test result.or[2] > 1.0
        @test result.or[3] < 1.0

        # Confidence level ordering
        or_90 = odds_ratio(m_logit; conf_level=0.90)
        or_95 = odds_ratio(m_logit; conf_level=0.95)
        or_99 = odds_ratio(m_logit; conf_level=0.99)
        @test or_90.or ≈ or_95.or
        @test or_95.or ≈ or_99.or
        for j in 1:3
            w90 = or_90.ci_upper[j] - or_90.ci_lower[j]
            w95 = or_95.ci_upper[j] - or_95.ci_lower[j]
            w99 = or_99.ci_upper[j] - or_99.ci_lower[j]
            @test w99 > w95 > w90
        end

        # Delta method: SE(OR_j) = OR_j * SE(beta_j)
        se_beta = sqrt.(diag(m_logit.vcov_mat))
        @test result.se ≈ result.or .* se_beta

        # RPT-02 (#972): OddsRatio intact headers, z, P>|z|, stars & backends
        s_or = sprint(show, result)
        @test occursin("Odds Ratio", s_or)
        @test occursin("Std.Err.", s_or)
        @test occursin("P>|z|", s_or)
        @test occursin("90% CI Low", s_or) && occursin("90% CI High", s_or)
        @test !occursin("[90%", s_or) && !occursin("CI]", s_or)
        @test occursin("Significance:", s_or)
        @test occursin("95% CI Low", sprint(io -> show(io, result; conf_level=0.95)))

        for be in (:text, :latex, :html)
            with_display_backend(be) do
                @test !isempty(strip(sprint(show, result)))
            end
        end

        # EMP-129: String/Symbol/Int keys in marginal_effects(...; type=:mer, at=...)
        me_int = marginal_effects(m_logit; type=:mer, at=Dict(2 => 0.0))
        me_str = marginal_effects(m_logit; type=:mer, at=Dict(m_logit.varnames[2] => 0.0))
        me_sym = marginal_effects(m_logit; type=:mer, at=Dict(Symbol(m_logit.varnames[2]) => 0.0))
        @test isapprox(me_str.effects, me_int.effects; atol=1e-12, nans=true)
        @test isapprox(me_sym.effects, me_int.effects; atol=1e-12, nans=true)
        @test_throws ArgumentError marginal_effects(m_logit; type=:mer, at=Dict("no_such_var" => 0.0))
        m_prob_at = estimate_probit(m_logit.y, m_logit.X; varnames=m_logit.varnames)
        mp_int = marginal_effects(m_prob_at; type=:mer, at=Dict(2 => 0.0))
        mp_str = marginal_effects(m_prob_at; type=:mer, at=Dict(m_prob_at.varnames[2] => 0.0))
        @test isapprox(mp_str.effects, mp_int.effects; atol=1e-12, nans=true)
    end

end
