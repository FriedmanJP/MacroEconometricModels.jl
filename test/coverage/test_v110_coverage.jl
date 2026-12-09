# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Structural (RI / ABCD / DSGE-VAR) remainder of v1.1.0 coverage harness.
# Pillar 1-7 sections were folded into owning pillar test files in TEST-03 (#1020);
# this structural remainder will be folded into test/structural/ in TEST-04 (#1021).

using Test
using MacroEconometricModels
using Random
using LinearAlgebra
using DataFrames
using Tables

const _COV_M = MacroEconometricModels
const _cov_suppress = _COV_M._suppress_warnings

@testset "v1.1.0 Structural Coverage Remainder (RI, ABCD, DSGE-VAR)" begin
    rng = Xoshiro(11001)

    _cov_suppress() do
        # RI & DSGE-VAR TimeSeriesData wrappers
        prob_ri = RationalInattentionProblem(0.85, 1.0, 1.0; capacity=0.8)
        sol_ri = solve_ri_kalman(prob_ri)
        sim_ri = simulate(sol_ri, 50; burn=20, seed=11)
        ts_ri = TimeSeriesData(hcat(sim_ri.states, sim_ri.actions); varnames=["x", "a"])
        rie_ts = estimate_ri(prob_ri, ts_ri; method=:mle, estimate_param=:capacity)
        @test rie_ts isa RIEstimationResult

        A_ab = [0.7 0.0; 0.0 0.5]; B_ab = [1.0 0.0; 0.0 1.0]
        C_ab = [1.0 0.3; 0.0 0.8]; D_ab = [1.0 0.1; 0.0 1.0]
        sys_ab = ABCDSystem(A_ab, B_ab, C_ab, D_ab)
        ts_dv = TimeSeriesData(randn(rng, 50, 2); varnames=["y1", "y2"])
        @test isfinite(marginal_likelihood(dsge_var_prior(sys_ab, 1, 1.0, 49), ts_dv))
        @test isfinite(marginal_likelihood(sys_ab, ts_dv, 1, 1.0))
        dv_prof_ts = select_dsge_var_lambda(sys_ab, ts_dv, 1; lambda_grid=[0.5, 2.0, Inf])
        dv_post_ts = estimate_dsge_var(sys_ab, ts_dv, 1; lambda=1.0, n_draws=15, seed=11)
        @test dv_prof_ts isa DSGEVARLambdaProfile
        @test dv_post_ts isa DSGEVARPosterior

        # RI state-space conversion, ABCD, IRF, FEVD & behavioral RI Jacobians
        prob_ri2 = RationalInattentionProblem([0.85 0.05; 0.0 0.70], [1.0 0.0; 0.0 1.0],
                                              [1.0, 0.5]; capacity=1.0)
        sol_ri2 = solve_ri_kalman(prob_ri2)
        ss_ri = to_state_space(sol_ri2; observables=:all)
        abcd_ri = to_abcd(sol_ri2; observables=:actions_and_states)
        @test ss_ri isa StateSpaceModel
        @test abcd_ri isa ABCDSystem
        @test irf(sol_ri2, 6) isa ImpulseResponse
        @test fevd(sol_ri2, 6) isa FEVD

        J_ssj = Matrix{Float64}(I, 6, 6)
        J_gain = rational_inattention_jacobian(J_ssj, 0.4; mode=:gain)
        J_kal = rational_inattention_jacobian(J_ssj, 0.8; mode=:capacity, rho_news=0.8)
        @test size(J_gain) == (6, 6) && size(J_kal) == (6, 6)

        # ABCD-VAR & structural RI consumer checks
        sys_sq = ABCDSystem([0.5;;], [1.0;;], [2.0;;], [1.0;;])
        Y_dv = randn(rng, 45, 1)
        dv_rw = estimate_dsge_var(sys_sq, Y_dv, 1; lambda=1.5, n_draws=20, seed=11)
        @test irf(dv_rw, 4) isa BayesianImpulseResponse
        @test fevd(dv_rw, 4) isa BayesianFEVD
        @test forecast(dv_rw, 3) isa BVARForecast
        @test check_invertibility(sys_sq) isa InvertibilityResult
        @test innovations_representation(sys_sq) isa InnovationsRepresentation
        @test shock_recoverability(sys_sq) isa ShockRecoverabilityResult
        @test compare_dsge_svar_irf(sys_sq, 1, 4) isa DSGEVARIRFAudit
        @test search_invertible_observables(
            ABCDSystem([0.5 0.0; 0.0 0.4], [1.0 0.0; 0.0 1.0],
                       [1.0 0.0; 1.5 0.5; 0.0 1.0], [1.0 0.0; 0.0 1.0; 0.5 0.5]), 2
        ) isa ObservableSearchResult

        mw_ri = solve_mw_attention((; rho=0.85, sigma=0.01, units=:nats),
                                   (; rho=0.75, sigma=0.10, process=:growth, units=:nats);
                                   capacity=2.0, strategic_complementarity=0.5, horizon=12)
        dc_ri = solve_ri_discrete([1.0 0.0; 0.0 1.0; 0.2 0.2], [0.4, 0.6]; capacity=0.5)
        iia_ri = test_ri_iia([1.0 0.0; 0.0 1.0], [0.5, 0.5], [1.0, 0.0]; omega=0.8)
        m_ril = estimate_ri_logit([1, 2, 1, 2], randn(rng, 2, 2, 2), [1, 1, 2, 2])
        d_ri = solve_ri_transition(RationalInattentionProblem(0.8, 1.0, 1.0; capacity=1.0), [2.0;;]; n_periods=4)
        cg_s = test_coibion_gorodnichenko(randn(rng, 30), randn(rng, 30), randn(rng, 30))

        for repro_obj in (m_ril, rie_ts)
            @test reproduce(repro_obj) isa ReproReport
        end

        for obj in (sys_sq, dv_rw, mw_ri, dc_ri, iia_ri, m_ril, d_ri, cg_s, prob_ri, sol_ri, rie_ts)
            @test Tables.istable(typeof(obj))
            @test DataFrame(obj) isa DataFrame
            applicable(long_table, obj) && @test long_table(obj) isa DataFrame
            txt = applicable(report, IOBuffer(), obj) ? sprint(report, obj) : sprint(show, obj)
            @test !isempty(txt)
            applicable(refs, IOBuffer(), obj) && @test !isempty(sprint(io -> refs(io, obj; format=:bibtex)))
            applicable(plot_result, obj) && @test plot_result(obj) isa PlotOutput
        end
    end
end
