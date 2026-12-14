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

    if MacroEconometricModels._distributed_nworkers() == 0
        @testset "_resolve_parallel_backend with 0 workers (#1093)" begin
            @test MacroEconometricModels._resolve_parallel_backend(:auto, nothing) === :threads
            @test MacroEconometricModels._resolve_parallel_backend(:auto, nothing; auto_distributed=true) === :threads
            @test MacroEconometricModels._resolve_parallel_backend(:auto, nothing; auto_distributed=false) === :threads
            @test MacroEconometricModels._resolve_parallel_backend(:auto, [1]; auto_distributed=false) === :distributed
            @test MacroEconometricModels._resolve_parallel_backend(:distributed, nothing; auto_distributed=false) === :distributed
            @test MacroEconometricModels._resolve_parallel_backend(:threads, nothing; auto_distributed=true) === :threads
        end
    end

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
            c0 = MacroEconometricModels._DIST_SESSION_COUNTER[]
            dm_d = determinacy_region(nk; params=(:φ_π, :φ_y), grids=(g1, g2), parallel=:distributed)
            c1 = MacroEconometricModels._DIST_SESSION_COUNTER[]
            dm_w1 = determinacy_region(nk; params=(:φ_π, :φ_y), grids=(g1, g2),
                                       parallel=:distributed, workers=[added[1]])
            c2 = MacroEconometricModels._DIST_SESSION_COUNTER[]
            @test c1 == c0 + 1
            @test c2 == c1 + 1
            @test dm_d.verdict == dm_t.verdict
            @test dm_d.eu == dm_t.eu
            @test dm_w1.verdict == dm_t.verdict
            @test dm_w1.eu == dm_t.eu
        end

        @testset "_resolve_parallel_backend & determinacy work-size guard (#1093)" begin
            @test MacroEconometricModels._resolve_parallel_backend(:threads, nothing) === :threads
            @test MacroEconometricModels._resolve_parallel_backend(:threads, nothing; auto_distributed=true) === :threads
            @test MacroEconometricModels._resolve_parallel_backend(:threads, nothing; auto_distributed=false) === :threads
            @test MacroEconometricModels._resolve_parallel_backend(:threads, added; auto_distributed=true) === :threads

            @test MacroEconometricModels._resolve_parallel_backend(:distributed, nothing) === :distributed
            @test MacroEconometricModels._resolve_parallel_backend(:distributed, nothing; auto_distributed=false) === :distributed
            @test MacroEconometricModels._resolve_parallel_backend(:distributed, [added[1]]; auto_distributed=false) === :distributed

            @test MacroEconometricModels._resolve_parallel_backend(:auto, nothing) === :distributed
            @test MacroEconometricModels._resolve_parallel_backend(:auto, nothing; auto_distributed=true) === :distributed
            @test MacroEconometricModels._resolve_parallel_backend(:auto, nothing; auto_distributed=false) === :threads
            @test MacroEconometricModels._resolve_parallel_backend(:auto, [added[1]]; auto_distributed=false) === :distributed
            @test MacroEconometricModels._resolve_parallel_backend(:auto, added; auto_distributed=true) === :distributed

            @test_throws ArgumentError MacroEconometricModels._resolve_parallel_backend(:bogus, nothing; auto_distributed=false)
            @test_throws ArgumentError MacroEconometricModels._resolve_parallel_backend(:auto, Int[]; auto_distributed=false)
            @test_throws ArgumentError MacroEconometricModels._resolve_parallel_backend(:auto, [0]; auto_distributed=true)
            @test_throws ArgumentError MacroEconometricModels._resolve_parallel_backend(:distributed, [-1]; auto_distributed=false)

            # QZ work threshold (n1 * n2 * n_endog^3 >= 1.2e7) & overflow safety
            @test !MacroEconometricModels._determinacy_auto_distributed(24, 24, 23)
            @test MacroEconometricModels._determinacy_auto_distributed(16, 16, 40)
            @test !MacroEconometricModels._determinacy_auto_distributed(11_999, 1, 10)
            @test MacroEconometricModels._determinacy_auto_distributed(12_000, 1, 10)
            @test MacroEconometricModels._determinacy_auto_distributed(1000, 1000, 2000)

            # Chunking: 1 chunk/worker on use_kernel_fast, 2 chunks/worker on standard path
            @test MacroEconometricModels._determinacy_n_chunks(4, 256, true) == 4
            @test MacroEconometricModels._determinacy_n_chunks(4, 256, false) == 8
            @test MacroEconometricModels._determinacy_n_chunks(4, 2, true) == 2
            @test MacroEconometricModels._determinacy_n_chunks(4, 2, false) == 2
            @test MacroEconometricModels._determinacy_n_chunks(1, 10, true) == 1
            @test MacroEconometricModels._determinacy_n_chunks(1, 10, false) == 2
        end

        @testset "determinacy_region (#1093): auto routing, pre_coloring & fast/standard parity" begin
            g1 = range(0.2, 2.2; length=11)
            g2 = range(0.0, 1.5; length=7)
            spec_nk = MacroEconometricModels._economy_to_compiled_spec(nk)
            ukf, ce_nk, _, _ = MacroEconometricModels._determinacy_kernel_fast_info(
                spec_nk, spec_nk.param_values, [:φ_π, :φ_y])
            @test ukf
            sp_nk = ce_nk.sparsity
            expected_col = MacroEconometricModels._greedy_column_coloring(
                hcat(sp_nk.S_lag, sp_nk.S_cur, sp_nk.S_lead, sp_nk.S_shock))
            gaxes_nk = [collect(Float64, g1), collect(Float64, g2)]
            st_fwd = MacroEconometricModels._determinacy_prep_state(
                spec_nk, spec_nk.param_values, [:φ_π, :φ_y], gaxes_nk,
                1.0 + 1e-8, 1e-12; pre_coloring=expected_col)
            @test st_fwd.pre_coloring === expected_col
            @test st_fwd.pre_coloring[1] === expected_col[1]
            payload_ir = MacroEconometricModels._dist_determinacy_init_ir(
                spec_nk.ir, ce_nk, copy(spec_nk.steady_state), spec_nk.linear,
                spec_nk.varnames, spec_nk.param_values, [:φ_π, :φ_y], gaxes_nk,
                1.0 + 1e-8, 1e-12, false, expected_col)
            @test payload_ir.st.pre_coloring === expected_col
            @test payload_ir.st.pre_coloring[1] === expected_col[1]

            # Small fast-kernel grid (11×7, n_endog=4 -> 4_928 < 1.2e7): :auto -> :threads
            dm_t = determinacy_region(nk; params=(:φ_π, :φ_y), grids=(g1, g2), parallel=:threads)
            c0 = MacroEconometricModels._DIST_SESSION_COUNTER[]
            dm_auto_small = determinacy_region(nk; params=(:φ_π, :φ_y), grids=(g1, g2), parallel=:auto)
            c1 = MacroEconometricModels._DIST_SESSION_COUNTER[]
            @test c1 == c0
            @test dm_auto_small.verdict == dm_t.verdict
            @test dm_auto_small.eu == dm_t.eu

            # Explicit workers with parallel=:auto always uses Distributed workers
            dm_auto_w = determinacy_region(nk; params=(:φ_π, :φ_y), grids=(g1, g2),
                                           parallel=:auto, workers=[added[1]])
            c2 = MacroEconometricModels._DIST_SESSION_COUNTER[]
            @test c2 == c1 + 1
            @test dm_auto_w.verdict == dm_t.verdict
            @test dm_auto_w.eu == dm_t.eu

            # Standard (!use_kernel_fast) path parity across :threads, :auto, :distributed
            spec_std = MacroEconometricModels._copy_compiled_spec(spec_nk; compiled=nothing)
            @test !MacroEconometricModels._determinacy_kernel_fast_info(
                spec_std, spec_std.param_values, [:φ_π, :φ_y])[1]
            g1_s = range(0.2, 2.2; length=5)
            g2_s = range(0.0, 1.5; length=4)
            dm_fast_ref = determinacy_region(nk; params=(:φ_π, :φ_y), grids=(g1_s, g2_s),
                                             parallel=:threads)
            dm_std_t = determinacy_region(spec_std; params=(:φ_π, :φ_y), grids=(g1_s, g2_s),
                                          parallel=:threads)
            cs0 = MacroEconometricModels._DIST_SESSION_COUNTER[]
            dm_std_auto = determinacy_region(spec_std; params=(:φ_π, :φ_y), grids=(g1_s, g2_s),
                                             parallel=:auto)
            cs1 = MacroEconometricModels._DIST_SESSION_COUNTER[]
            @test cs1 == cs0
            dm_std_d = determinacy_region(spec_std; params=(:φ_π, :φ_y), grids=(g1_s, g2_s),
                                          parallel=:distributed)
            cs2 = MacroEconometricModels._DIST_SESSION_COUNTER[]
            @test cs2 == cs1 + 1
            @test dm_std_t.verdict == dm_fast_ref.verdict
            @test dm_std_t.eu == dm_fast_ref.eu
            @test dm_std_auto.verdict == dm_std_t.verdict
            @test dm_std_auto.eu == dm_std_t.eu
            @test dm_std_d.verdict == dm_std_t.verdict
            @test dm_std_d.eu == dm_std_t.eu

            # Large-work sweep on Presets.smets_wouters_2007 (n_endog=40):
            # 3×2 -> 3.84e5 < 1.2e7 (:threads); 16×12 -> 1.2288e7 >= 1.2e7 (:distributed)
            sw = Presets.smets_wouters_2007()
            ss_sw = steady_state(sw)
            csw0 = MacroEconometricModels._DIST_SESSION_COUNTER[]
            dm_sw_small = determinacy_region(sw; ss=ss_sw, params=(:crpi, :cry),
                                             grids=([0.6, 1.5, 2.2], [0.0, 0.25]),
                                             parallel=:auto)
            csw1 = MacroEconometricModels._DIST_SESSION_COUNTER[]
            @test csw1 == csw0
            @test dm_sw_small.verdict[1, 1] == DETERMINACY_CODES.indeterminate
            @test dm_sw_small.verdict[3, 2] == DETERMINACY_CODES.determinate

            g_crpi = range(0.6, 2.2; length=16)
            g_cry = range(0.0, 0.4; length=12)
            dm_sw_large_auto = determinacy_region(sw; ss=ss_sw, params=(:crpi, :cry),
                                                  grids=(g_crpi, g_cry), parallel=:auto)
            csw2 = MacroEconometricModels._DIST_SESSION_COUNTER[]
            @test csw2 == csw1 + 1
            dm_sw_large_t = determinacy_region(sw; ss=ss_sw, params=(:crpi, :cry),
                                               grids=(g_crpi, g_cry), parallel=:threads)
            @test dm_sw_large_auto.verdict == dm_sw_large_t.verdict
            @test dm_sw_large_auto.eu == dm_sw_large_t.eu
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
