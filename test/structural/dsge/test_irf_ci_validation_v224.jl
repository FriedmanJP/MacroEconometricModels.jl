# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using LinearAlgebra
using Random
using MacroEconometricModels

@testset "#1180 & #1181: Structural IRF ci_method fail-closed and DSGEEstimation stderror" begin
    # 1. ABCDSystem and InnovationsRepresentation
    sys = ABCDSystem([0.7;;], [1.0;;], [1.1;;], [1.0;;])
    innov = innovations_representation(sys)
    @test irf(sys, 4; ci_method=:none).ci_type === :none
    @test irf(innov, 4; ci_method=:none).ci_type === :none
    for bad in (:banana, :bootstrap, :analytical, :theoretical)
        @test_throws ArgumentError irf(sys, 4; ci_method=bad)
        @test_throws ArgumentError irf(innov, 4; ci_method=bad)
    end

    # 2. SimsKalmanSolution and MultiBlockRISolution
    ri_prob = RationalInattentionProblem(0.8, 1.0, 1.0; capacity=1.0, units=:bits)
    ri_sol = solve(ri_prob)
    mb_prob = MultiBlockRIProblem(
        [
            :agg  => RationalInattentionProblem(0.85, 0.5, 1.0; capacity=1.0, units=:bits),
            :idio => RationalInattentionProblem(0.7, 1.0, 1.0; capacity=1.0, units=:bits),
        ];
        capacity=1.5, strategic_complementarity=0.5, units=:bits, horizon=20,
    )
    mb_sol = solve(mb_prob)
    @test irf(ri_sol, 4; ci_method=:none).ci_type === :none
    @test irf(mb_sol, 4; ci_method=:none).ci_type === :none
    for bad in (:banana, :bootstrap, :analytical, :theoretical)
        @test_throws ArgumentError irf(ri_sol, 4; ci_method=bad)
        @test_throws ArgumentError irf(mb_sol, 4; ci_method=bad)
    end

    # 3. _GEInfoSolution (GERISolution)
    ay_fi = Presets.afrouzi_yang_2021(; omega=0.0)
    ge_sol = solve(ay_fi, RationalInattention())
    @test irf(ge_sol, 4; ci_method=:none).ci_type === :none
    for bad in (:banana, :bootstrap, :analytical, :theoretical)
        @test_throws ArgumentError irf(ge_sol, 4; ci_method=bad)
    end

    # 4. DSGESolution, PerturbationSolution (:analytical, :girf, :stochastic_ss), ProjectionSolution
    spec = @model IrfValAR1 begin
        @parameters rho = 0.7 sig = 0.02
        @variables y
        @shocks eps
        @equations begin
            y[t] = rho * y[t - 1] + sig * eps[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec = compute_steady_state(spec)
    sol_lin = solve(spec; method=:gensys)
    sol_pert = solve(spec; method=:perturbation, order=2)
    sol_proj = solve(spec; method=:projection, degree=3, scale=5.0)
    @test irf(sol_lin, 4; ci_method=:none).ci_type === :none
    @test irf(sol_pert, 4; ci_method=:none).ci_type === :none
    @test irf(sol_proj, 4; ci_method=:none, n_sim=10, seed=11806).ci_type === :none
    for bad in (:banana, :bootstrap, :analytical, :theoretical)
        @test_throws ArgumentError irf(sol_lin, 4; ci_method=bad)
        @test_throws ArgumentError irf(sol_pert, 4; irf_type=:analytical, ci_method=bad)
        @test_throws ArgumentError irf(sol_pert, 4; irf_type=:girf, n_draws=5, ci_method=bad)
        @test_throws ArgumentError irf(sol_pert, 4; irf_type=:stochastic_ss, ci_method=bad)
        @test_throws ArgumentError irf(sol_proj, 4; ci_method=bad, n_sim=5, seed=11806)
    end
    # Direct _sss_irf guard
    @test_throws ArgumentError MacroEconometricModels._sss_irf(sol_pert, 4; ci_method=:bootstrap)

    # 5. StickyInfoSolution
    mr_fi = Presets.mankiw_reis_2002(; lambda=1.0, alpha=0.1, rho_m=0.5, sigma_m=0.01)
    si_sol = solve(mr_fi, StickyInfo())
    @test irf(si_sol, 4; ci_method=:none).ci_type === :none
    for bad in (:banana, :bootstrap, :analytical, :theoretical)
        @test_throws ArgumentError irf(si_sol, 4; ci_method=bad)
    end

    # 6. HADSGESolution
    ha_spec = load_ha_example(:krusell_smith)
    ha_ss = compute_steady_state(ha_spec; max_iter=100, tol=1e-4)
    ha_sol = solve(ha_spec; method=:ssj, ss=ha_ss, T_horizon=50, n_reduced=10)
    @test irf(ha_sol, 4; ci_method=:none).ci_type === :none
    for bad in (:banana, :bootstrap, :analytical, :theoretical)
        @test_throws ArgumentError irf(ha_sol, 4; ci_method=bad)
    end

    # 7. SSJEconomySolution
    blk = EquationBlock(:irfval_blk; inputs=[:x], outputs=[:y], variables=[:x, :y],
                        equations=[:y => :(y[t] = x[t])])
    econ = Economy(blk; name=:irfval_econ)
    mbss = MultiBlockSteadyState{Float64,typeof(econ)}(
        Dict(:x => 0.0, :y => 0.0), Dict{Symbol,Float64}(),
        Dict{Symbol,Any}(), Dict{Symbol,Float64}(), 0.0, true, econ)
    ssj_sol = SSJEconomySolution{Float64,typeof(econ)}(
        econ, mbss, [:x], [:y], [:eps], 4,
        zeros(4, 4), zeros(4, 4), zeros(4, 4),
        Dict{Tuple{Symbol,Symbol},Matrix{Float64}}(),
        [0.5;;], [1.0;;], [1.0;;], [0.5;;],
        ["y"], ["eps"], ComplexF64[0.5], [1, 1], 1.0,
        Dict{Symbol,Dict{Symbol,Vector{Float64}}}(),
    )
    @test irf(ssj_sol, 4; ci_method=:none).ci_type === :none
    for bad in (:banana, :bootstrap, :analytical, :theoretical)
        @test_throws ArgumentError irf(ssj_sol, 4; ci_method=bad)
    end

    # 8. #1181: DSGEEstimation stderror uses _safe_diag_se (NaN for genuine negative, 0.0 for roundoff)
    V_dsge = Diagonal([4.0, -1e-16, -0.05]) |> Matrix{Float64}
    est_bad = DSGEEstimation{Float64}(
        [1.0, 2.0, 3.0], V_dsge, [:a, :b, :c], :irf_matching, 0.1, 0.9, sol_lin, true, sol_lin.spec, 100)
    @test isequal(stderror(est_bad), [2.0, 0.0, NaN])
end
