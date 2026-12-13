# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Optional Distributed multi-process extension tests (`MacroEconometricModelsDistributedExt`, #1088).
# Verifies zero-overhead activation via `using Distributed`, bit-identical `1T == NT == NW`
# posterior draws across RWMH, HMC, NUTS, SMC, SMC2, and `determinacy_region`, and clean
# worker session teardown with zero leaked caches.

using Test
using Random
using LinearAlgebra
using Distributed
using MacroEconometricModels

@testset "MacroEconometricModelsDistributedExt Multi-Process Parity (#1088)" begin
    @test Base.get_extension(MacroEconometricModels, :MacroEconometricModelsDistributedExt) !== nothing
    @test MacroEconometricModels._distributed_available()

    proj = Base.active_project()
    added = addprocs(2; exeflags=["--startup-file=no", "--threads=1", "--project=$(proj)",
                                  "--check-bounds=yes"])
    try
        @everywhere using MacroEconometricModels
        @test MacroEconometricModels._distributed_nworkers() == 2

        nk = @model DistNK1088 begin
            @parameters begin
                β = 0.99
                κ = 0.15
                φ_π = 1.5
                φ_y = 0.25
                ρ_a = 0.80
                σ_a = 0.015
            end
            @variables y, pi, r, a
            @shocks eps_a ~ Normal(0, σ_a)
            @equations begin
                y[t] = 𝔼[y[t + 1]] - (r[t] - 𝔼[pi[t + 1]]) + a[t]
                pi[t] = β * 𝔼[pi[t + 1]] + κ * y[t]
                r[t] = φ_π * pi[t] + φ_y * y[t]
                a[t] = ρ_a * a[t - 1] + eps_a[t]
            end
            @steady_state begin
                y = 0.0
                pi = 0.0
                r = 0.0
                a = 0.0
            end
        end

        sol0 = solve(nk, Perturbation(; order=1))
        rng = Xoshiro(10881)
        sim = simulate(sol0, 40; rng=rng)
        obs = @observe DistObs1088 begin
            @parameters sigma_me = 0.01
            y[t] ~ y[t] + Normal(0, sigma_me)
            pi[t] ~ pi[t] + Normal(0, sigma_me)
        end
        pr = @priors begin
            ρ_a ~ BetaMS(0.75, 0.10)
            σ_a ~ InvGamma1MS(0.015, 0.01)
        end
        prob = EstimationProblem(nk, obs, TimeSeriesData(sim[:, 1:2]; varnames=["y", "pi"]);
                                 priors=pr)

        @testset "RWMH (n_chains=4): bit-identical 1T == NT == W=2 == :auto" begin
            r_nt = estimate(prob, RWMH(; n_draws=60, burnin=20, n_chains=4);
                            seed=10882, parallel=:threads)
            r_1t = withenv("MEM_QZ_MAX_THREADS" => "1") do
                estimate(prob, RWMH(; n_draws=60, burnin=20, n_chains=4);
                         seed=10882, parallel=:threads)
            end
            r_d2 = estimate(prob, RWMH(; n_draws=60, burnin=20, n_chains=4);
                            seed=10882, parallel=:distributed)
            r_auto = estimate(prob, RWMH(; n_draws=60, burnin=20, n_chains=4);
                              seed=10882, parallel=:auto)
            @test r_nt.theta_draws == r_1t.theta_draws
            @test r_d2.theta_draws == r_nt.theta_draws
            @test r_auto.theta_draws == r_nt.theta_draws
            @test r_d2.log_posterior == r_nt.log_posterior
            @test r_d2.acceptance_rate == r_nt.acceptance_rate
            @test r_d2.n_lik_evals == r_nt.n_lik_evals
        end

        @testset "SMC (blocked & unblocked): bit-identical 1T == NT == W=2" begin
            for nb in (1, 2)
                s_nt = estimate(prob, SMC(; n_smc=32, n_mh_steps=1, n_blocks=nb);
                                seed=10883 + nb, parallel=:threads)
                s_1t = withenv("MEM_QZ_MAX_THREADS" => "1") do
                    estimate(prob, SMC(; n_smc=32, n_mh_steps=1, n_blocks=nb);
                             seed=10883 + nb, parallel=:threads)
                end
                s_d2 = estimate(prob, SMC(; n_smc=32, n_mh_steps=1, n_blocks=nb);
                                seed=10883 + nb, parallel=:distributed)
                @test s_nt.theta_draws == s_1t.theta_draws
                @test s_d2.theta_draws == s_nt.theta_draws
                @test s_d2.log_marginal_likelihood == s_nt.log_marginal_likelihood
                @test s_d2.n_lik_evals == s_nt.n_lik_evals
            end
        end

        @testset "SMC2 (with delayed acceptance): bit-identical :threads == :distributed" begin
            s2_t = estimate(prob, SMC2(; n_smc=16, n_particles=20, n_mh_steps=1,
                                       delayed_acceptance=true);
                            seed=10886, parallel=:threads)
            s2_d = estimate(prob, SMC2(; n_smc=16, n_particles=20, n_mh_steps=1,
                                       delayed_acceptance=true);
                            seed=10886, parallel=:distributed)
            @test s2_d.theta_draws == s2_t.theta_draws
            @test s2_d.log_marginal_likelihood == s2_t.log_marginal_likelihood
        end

        @testset "HMC & NUTS (n_chains=2): bit-identical :threads == :distributed" begin
            h_t = estimate(prob, HMC(; n_draws=12, burnin=4, n_chains=2, n_leapfrog=3);
                           seed=10887, parallel=:threads)
            h_d = estimate(prob, HMC(; n_draws=12, burnin=4, n_chains=2, n_leapfrog=3);
                           seed=10887, parallel=:distributed)
            @test h_d.theta_draws == h_t.theta_draws

            n_t = estimate(prob, NUTS(; n_draws=12, burnin=4, n_chains=2, max_tree_depth=4);
                           seed=10888, parallel=:threads)
            n_d = estimate(prob, NUTS(; n_draws=12, burnin=4, n_chains=2, max_tree_depth=4);
                           seed=10888, parallel=:distributed)
            @test n_d.theta_draws == n_t.theta_draws
        end

        @testset "determinacy_region: bit-identical :threads == :distributed & explicit workers" begin
            g1 = range(0.2, 2.2; length=11)
            g2 = range(0.0, 1.5; length=7)
            dm_t = determinacy_region(nk; params=(:φ_π, :φ_y), grids=(g1, g2), parallel=:threads)
            dm_d = determinacy_region(nk; params=(:φ_π, :φ_y), grids=(g1, g2), parallel=:distributed)
            dm_w1 = determinacy_region(nk; params=(:φ_π, :φ_y), grids=(g1, g2),
                                       parallel=:distributed, workers=[added[1]])
            @test dm_d.verdict == dm_t.verdict
            @test dm_d.eu == dm_t.eu
            @test dm_w1.verdict == dm_t.verdict
            @test dm_w1.eu == dm_t.eu
        end

        @testset "_parallel_map_backend, worker validation & zero leaked worker sessions" begin
            vals = MacroEconometricModels._parallel_map_backend(
                abs2, [1, 2, 3, 4]; parallel=:distributed)
            @test vals == [1, 4, 9, 16]
            @test_throws ArgumentError MacroEconometricModels._parallel_map_backend(
                identity, [1, 2]; parallel=:distributed, workers=[99999])

            for pid in added
                n_leaked = remotecall_fetch(MacroEconometricModels._dist_session_count, pid)
                @test n_leaked == 0
            end
        end
    finally
        rmprocs(added)
    end
end
