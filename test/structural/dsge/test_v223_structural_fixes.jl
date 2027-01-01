# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using LinearAlgebra
using Random
using Statistics
using Distributions
using MacroEconometricModels

const _v223_suppress_warnings = MacroEconometricModels._suppress_warnings

struct _V223MockStructSol <: MacroEconometricModels.AbstractStructuralSolution end

@testset "V2.2.3 structural fixes (#1178)" begin
    @testset "marginal_likelihood(:bridge) boundary-draw alignment" begin
        rng = Xoshiro(11781)

        spec = @model V223BridgeAR1 begin
            @parameters ρ = 0.5 σ = 0.5
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t - 1] + σ * ε[t]
            end
            @steady_state begin
                y = 0.0
            end
        end
        spec = compute_steady_state(spec)

        true_spec = @model V223BridgeAR1True begin
            @parameters ρ = 0.75 σ = 0.5
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t - 1] + σ * ε[t]
            end
            @steady_state begin
                y = 0.0
            end
        end
        true_spec = compute_steady_state(true_spec)
        data = simulate(solve(true_spec; method=:gensys), 180; rng=rng)'
        priors = Dict(:ρ => Beta(5, 5))

        fit = _v223_suppress_warnings() do
            estimate_dsge_bayes(spec, data, [0.5];
                priors=priors, method=:smc, n_draws=160,
                observables=[:y], rng=Xoshiro(11782))
        end

        N = size(fit.theta_draws, 1)
        @test N == 160

        mk_bayes = (td, lp) -> BayesianDSGE{Float64, typeof(fit.spec), typeof(fit.solution)}(
            td, lp, fit.param_names, fit.priors, fit.log_marginal_likelihood,
            fit.method, fit.acceptance_rate, fit.ess_history, fit.phi_schedule,
            fit.spec, fit.solution, fit.state_space, fit.n_failed_draws, fit.n_lik_evals,
            fit.solved_at, fit.data, fit.observables, fit.measurement_error,
            fit.solver, fit.solver_kwargs, fit.prefilter, fit.trends;
            n_chains=fit.n_chains, manifest=fit.manifest)

        # Inject leading and interior exact-boundary rows with poisoned log_posterior.
        # Pre-fix code compacted `phi` without compacting `log_posterior`, shifting rows.
        bad_lead = 1:20
        bad_mid = 61:70
        bad_idx = vcat(collect(bad_lead), collect(bad_mid))
        keep_idx = setdiff(1:N, bad_idx)

        td_bdry = copy(fit.theta_draws)
        lp_bdry = copy(fit.log_posterior)
        td_bdry[bad_lead, 1] .= 0.0
        lp_bdry[bad_lead] .= -1.0e5
        td_bdry[bad_mid, 1] .= 1.0
        lp_bdry[bad_mid] .= 1.0e5

        fit_bdry = mk_bayes(td_bdry, lp_bdry)
        fit_clean = mk_bayes(fit.theta_draws[keep_idx, :], fit.log_posterior[keep_idx])

        ml_bdry = _v223_suppress_warnings() do
            marginal_likelihood(fit_bdry; method=:bridge, n_proposal=80,
                                threaded=false, rng=Xoshiro(11783))
        end
        ml_clean = _v223_suppress_warnings() do
            marginal_likelihood(fit_clean; method=:bridge, n_proposal=80,
                                threaded=false, rng=Xoshiro(11783))
        end
        @test isfinite(ml_clean)
        @test isfinite(ml_bdry)
        @test isapprox(ml_bdry, ml_clean; atol=1e-12)

        # Parallel vs sequential agreement on the boundary-contaminated object
        ml_bdry_thr = _v223_suppress_warnings() do
            marginal_likelihood(fit_bdry; method=:bridge, n_proposal=80,
                                threaded=true, rng=Xoshiro(11783))
        end
        @test isapprox(ml_bdry_thr, ml_clean; atol=1e-12)

        # Fewer than max(20, 4*d) interior rows returns NaN cleanly
        td_few = copy(fit.theta_draws[1:30, :])
        lp_few = copy(fit.log_posterior[1:30])
        td_few[1:18, 1] .= 0.0
        fit_few = mk_bayes(td_few, lp_few)
        ml_few = _v223_suppress_warnings() do
            marginal_likelihood(fit_few; method=:bridge, n_proposal=40,
                                threaded=false, rng=Xoshiro(11784))
        end
        @test isnan(ml_few)

        # implied_cg_slope with NoisyChannel (reuse solved DSGESolution + abstract fallback)
        sol_dsge = fit.solution
        sol_abs = _V223MockStructSol()
        for sol in (sol_dsge, sol_abs)
            # Pillar 1: Exact 1D and multivariate analytical slopes
            @test isapprox(implied_cg_slope(sol; info=NoisyChannel(; precision=2.0)), 0.5; atol=1e-12)
            @test isapprox(implied_cg_slope(sol; info=NoisyChannel(; precision=5.0)), 0.2; atol=1e-12)
            @test isapprox(implied_cg_slope(sol; info=NoisyChannel(Matrix{Float64}(I, 2, 2),
                                                                   0.5 .* Matrix{Float64}(I, 2, 2))),
                           0.5; atol=1e-12)
            @test isapprox(implied_cg_slope(sol; info=NoisyChannel([1.0 0.0; 0.0 1.0],
                                                                   [1.0 0.0; 0.0 0.25])),
                           0.4; atol=1e-12)
            @test isapprox(implied_cg_slope(sol; info=NoisyChannel([1.0 0.0], fill(0.5, 1, 1))),
                           1.0; atol=1e-12)

            # Pillar 2: Scale equivariance & precision monotonicity
            @test isapprox(implied_cg_slope(sol; info=NoisyChannel(fill(2.0, 1, 1), fill(1.0, 1, 1))),
                           0.25; atol=1e-12)
            @test isapprox(implied_cg_slope(sol; info=NoisyChannel(fill(3.0, 1, 1), fill(9.0, 1, 1))),
                           implied_cg_slope(sol; info=NoisyChannel(; precision=1.0)); atol=1e-12)
            @test implied_cg_slope(sol; info=NoisyChannel(; precision=5.0)) <
                  implied_cg_slope(sol; info=NoisyChannel(; precision=2.0)) <
                  implied_cg_slope(sol; info=NoisyChannel(; precision=0.5))

            # Pillar 3: Zero-noise (FIRE), zero-signal (precision floor), and Float32 boundaries
            @test implied_cg_slope(sol; info=NoisyChannel(ones(1, 1), zeros(1, 1))) == 0.0
            @test isapprox(implied_cg_slope(sol; info=NoisyChannel(zeros(1, 1), ones(1, 1))),
                           1.0e12; rtol=1e-12)
            @test isapprox(implied_cg_slope(sol; info=NoisyChannel(Float32[1.0;;], Float32[0.5;;])),
                           0.5; atol=1e-6)

            # Existing information-structure parity
            @test implied_cg_slope(sol; info=FullInformation()) == 0.0
            @test isapprox(implied_cg_slope(sol; info=CognitiveDiscounting(0.8)), 0.25; atol=1e-12)
            @test isapprox(implied_cg_slope(sol; info=StickyInformation(0.25)), 3.0; atol=1e-12)
        end
    end

    @testset "_instantiate_info_decl with NoisyChannel (#1178)" begin
        inst = MacroEconometricModels._instantiate_info_decl
        IDecl = MacroEconometricModels.InformationDecl
        SE = MacroEconometricModels.SymExpr
        empty_b = Pair{Symbol,SE}[]
        empty_p = Dict{Symbol,Float64}()

        # Default fallback for both canonical :noisy and legacy :noisy_channel tags
        for tag in (:noisy, :noisy_channel)
            d_def = IDecl(:ch, tag, nothing, empty_b, :common, nothing, empty_b)
            nc_def = inst(d_def, empty_p)
            @test nc_def isa NoisyChannel{Float64}
            @test nc_def.H == ones(1, 1)
            @test nc_def.Sigma_v == ones(1, 1)
            @test nc_def.noise === :common
        end

        # Bound :precision overrides stored NoisyChannel without FieldError/MethodError
        for tag in (:noisy, :noisy_channel)
            d_prec = IDecl(:ch, tag, NoisyChannel(; precision=4.0, noise=:common),
                           Pair{Symbol,SE}[:precision => SE(:param, :tau, SE[])],
                           :common, nothing, empty_b)
            nc_prec = inst(d_prec, Dict(:tau => 2.5))
            @test nc_prec.H == ones(1, 1)
            @test isapprox(nc_prec.Sigma_v, fill(0.4, 1, 1); atol=1e-12)
            @test nc_prec.noise === :common
            @test_throws ArgumentError inst(d_prec, Dict(:tau => 0.0))
        end

        # Bound :sigma_v and :noise_std preserve H and form diagonal Sigma_v = sigma_v^2 * I
        H2 = [1.0 0.5; 0.0 1.0]
        Sv2 = [0.25 0.0; 0.0 0.5]
        nc_mv = NoisyChannel(H2, Sv2; noise=:idiosyncratic)
        d_sv = IDecl(:ch, :noisy, nc_mv,
                     Pair{Symbol,SE}[:sigma_v => SE(:param, :sv, SE[])],
                     :idiosyncratic, nothing, empty_b)
        nc_sv = inst(d_sv, Dict(:sv => 0.3))
        @test nc_sv.H == H2
        @test isapprox(nc_sv.Sigma_v, Matrix{Float64}(0.09 * I, 2, 2); atol=1e-12)
        @test nc_sv.noise === :idiosyncratic
        @test_throws ArgumentError inst(d_sv, Dict(:sv => -0.1))

        d_ns = IDecl(:ch, :noisy, nothing,
                     Pair{Symbol,SE}[:noise_std => SE(:param, :s, SE[])],
                     :common, nothing, empty_b)
        nc_ns = inst(d_ns, Dict(:s => 0.5))
        @test nc_ns.H == ones(1, 1)
        @test isapprox(nc_ns.Sigma_v, fill(0.25, 1, 1); atol=1e-12)
        @test nc_ns.noise === :common

        # Non-precision binding (e.g. :__signal) preserves custom multivariate NoisyChannel
        d_mv = IDecl(:ch, :noisy, nc_mv,
                     Pair{Symbol,SE}[:__signal => SE(:ident, :y, SE[])],
                     :idiosyncratic, nothing, empty_b)
        nc_kept = inst(d_mv, empty_p)
        @test nc_kept == nc_mv
        @test nc_kept.H == H2
        @test nc_kept.Sigma_v == Sv2
        @test nc_kept.noise === :idiosyncratic
    end
end
