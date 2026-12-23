# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Contract catalog for :structural_dsl_ra pillar (102 serializable types:
# 39 DSL/IR/protocol/agent-block + 22 RA DSGE/ABCD/DSGE-VAR + 15 Bayesian DSGE
# + 10 RI + 16 Counterfactual/OPP). Included inside `module TestFixtures`.

# Named module-level callback for FunctionConstraint (serializes via TestFixtures).
_cat_fcon_g(δ, paths) = [1.0]

const _CAT_RBC = Base.OncePerProcess{Any}() do
    @model CatRBC begin
        @parameters β=0.99 α=0.36 δ=0.025 ρ=0.9 σ=0.03
        @variables k, c, z
        @shocks ε ~ Normal(0, 1)
        @equations begin
            :tfp   => z[t] = ρ * z[t - 1] + σ * ε[t]
            :res   => k[t] = exp(z[t]) * k[t - 1]^α + (1 - δ) * k[t - 1] - c[t]
            :euler => 1 / c[t] = β * 𝔼[(1 / c[t + 1]) * (α * exp(z[t + 1]) * k[t]^(α - 1) + 1 - δ)]
        end
    end
end

const _CAT_AR1 = Base.OncePerProcess{Any}() do
    @model CatAR1 begin
        @parameters ρ=0.9 σ=0.01
        @variables y
        @shocks ε ~ Normal(0, 1)
        @equations begin
            :ar1 => y[t] = ρ * y[t - 1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
end

const _CAT_BELLMAN = Base.OncePerProcess{Any}() do
    @model CatBellman begin
        @parameters β=0.99 α=0.36 δ=0.025 ρ=0.95 σ=0.007
        @variables c, k, a
        @shocks ε ~ Normal(0, 1)
        @equations begin
            :tfp => a[t] = ρ * a[t - 1] + σ * ε[t]
        end
        @optimize begin
            @objective discount=β flow=log(c[t])
            @choose c, k
            @subject_to begin
                :resource => c[t] + k[t] = exp(a[t]) * k[t - 1]^α + (1 - δ) * k[t - 1]
            end
        end
    end
end

const _CAT_OCC_SPEC = Base.OncePerProcess{Any}() do
    @model CatOccBin linear=true begin
        @parameters rho=0.9 phi=1.5
        @variables y, i
        @shocks e ~ Normal(0, 1)
        @equations begin
            :y_eq => y[t] = rho * y[t - 1] + e[t]
            :i_eq => i[t] = phi * y[t]
        end
    end
end

const _CAT_NK_W5 = Base.OncePerProcess{Any}() do
    @model CatNKW5 linear=true begin
        @parameters beta=0.99 kappa=0.15 psi1=1.5 psi2=0.125 rho_r=0.75 rho_d=0.80 rho_pi=0.50 sigma_r=0.01 sigma_d=0.02 sigma_pi=0.01
        @variables y, pi, r, xd, xpi
        @shocks begin
            e_r ~ Normal(0, 1)
            e_d ~ Normal(0, 1)
            e_pi ~ Normal(0, 1)
        end
        @equations begin
            :is   => y[t] = 𝔼[y[t + 1]] - (r[t] - 𝔼[pi[t + 1]]) + xd[t]
            :nkpc => pi[t] = beta * 𝔼[pi[t + 1]] + kappa * y[t] + xpi[t]
            :tr   => r[t] = rho_r * r[t - 1] + (1 - rho_r) * (psi1 * pi[t] + psi2 * y[t]) + sigma_r * e_r[t]
            :xd   => xd[t] = rho_d * xd[t - 1] + sigma_d * e_d[t]
            :xpi  => xpi[t] = rho_pi * xpi[t - 1] + sigma_pi * e_pi[t]
        end
    end
end

const _CAT_OBS = Base.OncePerProcess{Any}() do
    @observe CatObs begin
        @parameters begin
            mu_y = 0.1
            sigma_me = 0.02
        end
        y_obs[t] ~ y[t] + mu_y + Normal(0, sigma_me)
    end
end

const _CAT_PRIOR = Base.OncePerProcess{Any}() do
    @priors begin
        ρ ~ BetaMS(0.8, 0.1) in (0.05, 0.99)
        (σ, sigma_me) ~ MvNormal([0.02, 0.02], [0.04 0.01; 0.01 0.04]) in (1e-4, 1.0)
    end
end

const _CAT_AR1_SOL = Base.OncePerProcess{Any}(() -> solve(_CAT_AR1()))
const _CAT_RBC_SOL = Base.OncePerProcess{Any}(() -> solve(_CAT_RBC()))
const _CAT_RBC_PERT2 = Base.OncePerProcess{Any}(() -> perturbation_solver(_CAT_RBC(); order=2))
const _CAT_AR1_PROJ = Base.OncePerProcess{Any}(() -> collocation_solver(_CAT_AR1(); grid=:tensor, degree=3, verbose=false))
const _CAT_NK_W5_SOL = Base.OncePerProcess{Any}(() -> solve(_CAT_NK_W5()))
const _CAT_NK_W5_Y = Base.OncePerProcess{Any}(() -> simulate(_CAT_NK_W5_SOL(), 100; seed=914)[:, 1:3])
const _CAT_HUG_ECON = Base.OncePerProcess{Any}(() -> Presets.huggett(; n_a=25, a_max=6.0))
const _CAT_HUG_MBSS = Base.OncePerProcess{Any}(() -> _MEM._suppress_warnings(() -> steady_state(_CAT_HUG_ECON(); tol=1e-3, max_iter=30)))
const _CAT_OCC_CON = Base.OncePerProcess{Any}(() -> parse_constraint(:(i[t] >= 0), _CAT_OCC_SPEC()))
const _CAT_ABCD_NF = Base.OncePerProcess{Any}(() -> ABCDSystem([0.5;;], [1.0;;], [2.0;;], [1.0;;]))
const _CAT_AR1_ZDH = Base.OncePerProcess{Any}(() -> _MEM._build_observation_equation(_CAT_AR1_SOL().spec, [:y], [0.01]))
const _CAT_RI_PROB = Base.OncePerProcess{Any}(() -> RationalInattentionProblem(0.8, 1.0, 1.0; capacity=0.75))
const _CAT_RI_SOL = Base.OncePerProcess{Any}(() -> solve_ri_kalman(_CAT_RI_PROB()))
const _CAT_RI_MB_PROB = Base.OncePerProcess{Any}() do
    MultiBlockRIProblem([:agg => (; rho=0.85, sigma=0.01, weight=1.0, beta=0.99),
                         :idio => (; rho=0.80, sigma=0.10, weight=1.0, beta=0.99)];
                        capacity=2.0, horizon=15)
end
const _CAT_BAYES_DSGE = Base.OncePerProcess{Any}() do
    _MEM._suppress_warnings() do
        sim = simulate(_CAT_AR1_SOL(), 30; rng=Xoshiro(763))
        estimate_dsge_bayes(_CAT_AR1(), sim, [0.5];
            priors=Dict(:ρ => Beta(2, 2)), method=:smc, observables=[:y],
            n_draws=24, n_mh_steps=1, ess_target=0.5, measurement_error=[0.01],
            rng=Xoshiro(7631))
    end
end

# ── DSL / IR / Protocols / AgentBlocks (39) ──────────────────────────────────
register_contract!(:structural_dsl_ra, "Economy", _CAT_RBC; serial_mode=:full)
register_contract!(:structural_dsl_ra, "EconomyIR", () -> _CAT_RBC().ir)
register_contract!(:structural_dsl_ra, "BlockIR", () -> _CAT_RBC().ir.blocks[1])
register_contract!(:structural_dsl_ra, "AgentBlockIR", () -> AgentBlockIR(:hh;
    inputs=[:r, :w], outputs=[:A], states=[AgentStateDecl(:a; bounds=(0.0, 10.0), n_points=10)]))
register_contract!(:structural_dsl_ra, "EquationBlock", () -> EquationBlock(_CAT_RBC().ir.blocks[1]))
register_contract!(:structural_dsl_ra, "AgentBlock", () -> AgentBlock(AgentBlockIR(:hh)))
register_contract!(:structural_dsl_ra, "EquationIR", () -> _CAT_RBC().ir.blocks[1].equations[1])
register_contract!(:structural_dsl_ra, "ParameterDecl", () -> _CAT_RBC().ir.blocks[1].parameters[1])
register_contract!(:structural_dsl_ra, "VariableDecl", () -> _CAT_RBC().ir.blocks[1].variables[1])
register_contract!(:structural_dsl_ra, "ShockDecl", () -> _CAT_RBC().ir.blocks[1].shocks[1])
register_contract!(:structural_dsl_ra, "ConstraintIR", () -> _CAT_BELLMAN().ir.blocks[1].optimize.constraints[1])
register_contract!(:structural_dsl_ra, "CalibrationTargetIR", () -> CalibrationTargetIR(SymExpr(:var, (:k, 0), SymExpr[]), :β))
register_contract!(:structural_dsl_ra, "OptimizeIR", () -> _CAT_BELLMAN().ir.blocks[1].optimize)
register_contract!(:structural_dsl_ra, "EpsteinZin", () -> EpsteinZin(0.99, 10.0, 1.5))
register_contract!(:structural_dsl_ra, "EpsteinZinIR", () -> EpsteinZinIR(
    SymExpr(:param, :beta, SymExpr[]), SymExpr(:param, :gamma, SymExpr[]), SymExpr(:param, :psi, SymExpr[])))
register_contract!(:structural_dsl_ra, "StochasticSteadyState", () -> stochastic_steady_state(_CAT_RBC_PERT2()))
register_contract!(:structural_dsl_ra, "AssetPricingMoments", () -> begin
    sol_by = solve(Presets.bansal_yaron_2004(); order=2)
    asset_pricing_moments(sol_by; n_periods=300, burnin=100, rng=Xoshiro(1003))
end)
register_contract!(:structural_dsl_ra, "StickyInfoSolution", () -> solve(
    Presets.mankiw_reis_2002(; lambda=0.35), StickyInfo(; max_lag=60, state_trunc=15)))
register_contract!(:structural_dsl_ra, "GERISolution", () -> solve(
    Presets.afrouzi_yang_2021(; omega=1e-6), RationalInattention(; ma_trunc=16, tol=1e-6)))
register_contract!(:structural_dsl_ra, "DispersedInfoSolution", () -> solve(
    Presets.woodford_2003(; precision=50.0), DispersedInfo(; ma_trunc=18, tol=1e-7)))
register_contract!(:structural_dsl_ra, "InformationDecl", () -> InformationDecl(
    :firms, :sticky, StickyInformation(0.25), Pair{Symbol,SymExpr}[], :common, nothing, Pair{Symbol,SymExpr}[]))
register_contract!(:structural_dsl_ra, "SymExpr", () -> _CAT_RBC().ir.blocks[1].equations[1].lhs)
register_contract!(:structural_dsl_ra, "ExpectationNode", () -> ExpectationNode(:full, 0, :default))
register_contract!(:structural_dsl_ra, "AgentStateDecl", () -> AgentStateDecl(:a; bounds=(0.0, 10.0), n_points=10))
register_contract!(:structural_dsl_ra, "ObsEquationIR", () -> _CAT_OBS().equations[1])
register_contract!(:structural_dsl_ra, "ObservationModel", _CAT_OBS)
register_contract!(:structural_dsl_ra, "PriorSpec", _CAT_PRIOR)
register_contract!(:structural_dsl_ra, "JointPrior", () -> _CAT_PRIOR().joints[1])
register_contract!(:structural_dsl_ra, "EstimationProblem", () -> EstimationProblem(
    _CAT_AR1(), _CAT_OBS(), simulate(_CAT_AR1_SOL(), 25; rng=Xoshiro(1001)); priors=_CAT_PRIOR()))
register_contract!(:structural_dsl_ra, "EconomySteadyState", () -> steady_state(_CAT_AR1()))
register_contract!(:structural_dsl_ra, "MultiBlockSteadyState", _CAT_HUG_MBSS)
register_contract!(:structural_dsl_ra, "SSJEconomySolution", () -> solve(
    _CAT_HUG_ECON(); ss=_CAT_HUG_MBSS(), T_horizon=10, n_reduced=4))
register_contract!(:structural_dsl_ra, "EconomyTransition", () -> transition(
    _CAT_HUG_ECON(), [1.0 + 0.01 * 0.5^(t - 1) for t in 1:6]; ss=_CAT_HUG_MBSS()))
register_contract!(:structural_dsl_ra, "FullInformation", () -> FullInformation())
register_contract!(:structural_dsl_ra, "Shannon", () -> Shannon(; capacity=1.5, units=:bits))
register_contract!(:structural_dsl_ra, "StickyInformation", () -> StickyInformation(0.25))
register_contract!(:structural_dsl_ra, "CognitiveDiscounting", () -> CognitiveDiscounting(0.85))
register_contract!(:structural_dsl_ra, "NoisyChannel", () -> NoisyChannel(; precision=4.0))
register_contract!(:structural_dsl_ra, "DiscreteHAAgentBlock", () -> _CAT_HUG_ECON().blocks[1])
register_contract!(:structural_dsl_ra, "ContinuousTimeAgentBlock", () -> Presets.continuous_aiyagari(; I=20, a_max=10.0).blocks[2])
register_contract!(:structural_dsl_ra, "LifeCycleAgentBlock", () -> Presets.lifecycle_olg(; J=8, J_retire=6, n_a=15, a_max=20.0).blocks[2])
register_contract!(:structural_dsl_ra, "DCEGMAgentBlock", () -> Presets.dcegm_retirement(; n_a=15, n_periods=4).blocks[2])
register_contract!(:structural_dsl_ra, "LumpyFirmAgentBlock", () -> Presets.khan_thomas(; n_k=8, n_eps=2).blocks[1])
register_contract!(:structural_dsl_ra, "IntermediaryAgentBlock", () -> Presets.bewley_banks(; n_n=9, n_xi=2).blocks[1])
register_contract!(:structural_dsl_ra, "InformationDecoratedBlock", () -> InformationDecoratedBlock(
    EquationBlock(_CAT_RBC().ir.blocks[1]), StickyInformation(0.25)))
register_contract!(:structural_dsl_ra, "AgentInformationBlock", () -> AgentInformationBlock(
    _CAT_HUG_ECON().blocks[1], StickyInformation(0.25)))

# ── RA DSGE / ABCD / DSGE-VAR (22) ───────────────────────────────────────────
register_contract!(:structural_dsl_ra, "LinearDSGE", () -> linearize(_CAT_RBC()))
register_contract!(:structural_dsl_ra, "DSGESolution", _CAT_RBC_SOL; serial_mode=:full)
register_contract!(:structural_dsl_ra, "ABCDSystem", () -> to_abcd(_CAT_RBC_SOL()))
register_contract!(:structural_dsl_ra, "InvertibilityResult", () -> check_invertibility(
    ABCDSystem([0.5;;], [1.0;;], [0.2;;], [1.0;;])))
register_contract!(:structural_dsl_ra, "InnovationsRepresentation", () -> innovations_representation(_CAT_ABCD_NF()))
register_contract!(:structural_dsl_ra, "ShockRecoverabilityResult", () -> shock_recoverability(_CAT_ABCD_NF()))
register_contract!(:structural_dsl_ra, "DSGEVARIRFAudit", () -> compare_dsge_svar_irf(_CAT_ABCD_NF(), 2, 8))
register_contract!(:structural_dsl_ra, "ObservableSearchResult", () -> begin
    sys = ABCDSystem([0.5 0.0; 0.0 0.3], [1.0 0.0; 0.0 1.0],
                     [1.0 0.0; 2.0 0.5; 0.0 1.0], [1.0 0.0; 0.0 1.0; 0.5 0.5];
                     obs_names=["y1", "y2", "y3"], shock_names=["e1", "e2"])
    search_invertible_observables(sys, 2)
end)
register_contract!(:structural_dsl_ra, "DSGEVARPrior", () -> dsge_var_prior(
    _CAT_NK_W5_SOL(), 1, 1.5, 99; observables=[:y, :pi, :r]))
register_contract!(:structural_dsl_ra, "DSGEVARLambdaProfile", () -> select_dsge_var_lambda(
    _CAT_NK_W5_SOL(), _CAT_NK_W5_Y(), 1; observables=[:y, :pi, :r],
    lambda_grid=[0.5, 1.5, 5.0, Inf], refine=false))
register_contract!(:structural_dsl_ra, "DSGEVARPosterior", () -> estimate_dsge_var(
    _CAT_NK_W5_SOL(), _CAT_NK_W5_Y(), 1; lambda=1.5, observables=[:y, :pi, :r], n_draws=24, seed=914))
register_contract!(:structural_dsl_ra, "PerturbationSolution", _CAT_RBC_PERT2)
register_contract!(:structural_dsl_ra, "ProjectionSolution", _CAT_AR1_PROJ)
register_contract!(:structural_dsl_ra, "PerfectForesightPath", () -> begin
    sh = zeros(20, 1); sh[1, 1] = 1.0
    solve(_CAT_AR1(); method=:perfect_foresight, n_periods=20, shock_path=sh)
end)
register_contract!(:structural_dsl_ra, "PrunedStateSpace", () -> pruned_state_space(_CAT_RBC_PERT2()))
register_contract!(:structural_dsl_ra, "DeterminacyMap", () -> determinacy_region(
    fixture_nk_econ(); params=:phi_pi, grids=range(0.5, 2.0; length=5)))
register_contract!(:structural_dsl_ra, "KalmanSmootherResult", () -> begin
    sol = _CAT_AR1_SOL()
    sim = simulate(sol, 30; rng=Xoshiro(762))
    Z, d, H = _MEM._build_observation_equation(sol.spec, [:y], nothing)
    ss = _MEM._build_state_space(sol, Z, d, H)
    smoother(ss, Matrix(Matrix{Float64}(sim' .- sol.spec.steady_state)'))
end; plot_kwargs=(var_labels=["y"],))
register_contract!(:structural_dsl_ra, "DSGEEstimation", () -> DSGEEstimation{Float64}(
    [0.9], [0.01;;], [:ρ], :irf_matching, 0.0, 1.0, _CAT_AR1_SOL(), true, _CAT_AR1_SOL().spec, 100))
register_contract!(:structural_dsl_ra, "OccBinConstraint", _CAT_OCC_CON)
register_contract!(:structural_dsl_ra, "OccBinRegime", () -> OccBinRegime{Float64}(
    [1.0 0.0; 0.0 1.0], [0.5 0.1; 0.2 0.6], [0.3 0.0; 0.0 0.4], [1.0 0.0; 0.0 1.0]))
register_contract!(:structural_dsl_ra, "OccBinSolution", () -> begin
    sh = zeros(16, 1); sh[1, 1] = -2.0
    occbin_solve(_CAT_OCC_SPEC(), _CAT_OCC_CON(); shock_path=sh, n_periods=16)
end)
register_contract!(:structural_dsl_ra, "OccBinIRF", () -> occbin_irf(
    _CAT_OCC_SPEC(), _CAT_OCC_CON(), 1, 16; shock_size=-2.0))

# ── Bayesian DSGE (15) ───────────────────────────────────────────────────────
register_contract!(:structural_dsl_ra, "DSGEPrior", () -> _MEM.DSGEPrior(Dict(
    :ρ => BetaMS(0.7, 0.1), :σ => InvGamma1MS(0.02, 0.05),
    :α => NormalMS(0.3, 0.05), :ψ => truncated(Normal(0.5, 0.2), 0.0, 1.0))))
register_contract!(:structural_dsl_ra, "DSGEStateSpace", () -> begin
    Z, d, H = _CAT_AR1_ZDH()
    _MEM._build_state_space(_CAT_AR1_SOL(), Z, d, H)
end)
register_contract!(:structural_dsl_ra, "NonlinearStateSpace", () -> begin
    Z, d, H = _CAT_AR1_ZDH()
    _MEM._build_nonlinear_state_space(perturbation_solver(_CAT_AR1(); order=2), Z, d, H)
end)
register_contract!(:structural_dsl_ra, "ProjectionStateSpace", () -> begin
    Z, d, H = _CAT_AR1_ZDH()
    _MEM._build_projection_state_space(_CAT_AR1_PROJ(), Z, d, H)
end)
register_contract!(:structural_dsl_ra, "BayesianDSGE", _CAT_BAYES_DSGE;
                   serial_mode=:full, skip_fields=[:state_space])
register_contract!(:structural_dsl_ra, "PosteriorMode", () -> PosteriorMode{Float64}(
    [0.5], [0.01;;], [100.0;;], -1.2, -0.8, -3.0, [:ρ], true, 12))
register_contract!(:structural_dsl_ra, "BayesianDSGESimulation", () -> BayesianDSGESimulation{Float64}(
    zeros(5, 1, 4), zeros(5, 1), 5, ["y"], [0.05, 0.16, 0.84, 0.95], zeros(3, 5, 1)))
register_contract!(:structural_dsl_ra, "MCMCDiagnostics", () -> MCMCDiagnostics{Float64}(
    [:ρ], [1.01], [50.0], [40.0], [0.1], [0.9], [0.5], [0.1], 30, :smc))
register_contract!(:structural_dsl_ra, "IdentificationDiagnostics", () -> IdentificationDiagnostics{Float64}(
    [:ρ], [0.5], 1, 1, 3, 2, [1.0], 1e-8, zeros(1, 0), true))
register_contract!(:structural_dsl_ra, "LearningRateCheck", () -> LearningRateCheck{Float64}(
    [:ρ], [50, 100], [0.1 0.05], [0.9], [false], 0.2))
register_contract!(:structural_dsl_ra, "PriorPosteriorOverlap", () -> PriorPosteriorOverlap{Float64}(
    [:ρ], [0.3], [false], 0.8))
register_contract!(:structural_dsl_ra, "PriorPredictiveResult", () -> PriorPredictiveResult{Float64}(
    ["mean_y"], reshape([0.05, 0.1, 0.15, 0.2, 0.25], 5, 1), 10, 8, 50))
register_contract!(:structural_dsl_ra, "PosteriorPredictiveCheck", () -> PosteriorPredictiveCheck{Float64}(
    ["mean_y"], [0.15], reshape([0.05, 0.1, 0.15, 0.2, 0.25], 5, 1), [0.5], 10, 8))
register_contract!(:structural_dsl_ra, "PrefilterSpec", () -> apply_prefilter(
    randn(Xoshiro(763), 1, 20), :demean; observables=[:y])[2])
register_contract!(:structural_dsl_ra, "ObservationTrends", () -> observation_trends(
    Dict(:y => (constant=1.0, linear=:g, quadratic=0.0)), [:y]))

# ── Rational Inattention (10) ────────────────────────────────────────────────
register_contract!(:structural_dsl_ra, "RationalInattentionProblem", _CAT_RI_PROB)
register_contract!(:structural_dsl_ra, "SimsKalmanSolution", _CAT_RI_SOL)
register_contract!(:structural_dsl_ra, "DynamicRISolution", () -> solve_ri_transition(
    _CAT_RI_PROB(), [0.4;;]; n_periods=8))
register_contract!(:structural_dsl_ra, "RIEstimationResult", () -> begin
    sim = simulate(_CAT_RI_SOL(), 35; burn=10, seed=920)
    estimate_ri(_CAT_RI_PROB(), hcat(sim.states, sim.actions); method=:bayes,
                n_draws=20, burnin=10, seed=921)
end)
register_contract!(:structural_dsl_ra, "CGTestResult", () -> test_coibion_gorodnichenko(
    randn(Xoshiro(9201), 40), randn(Xoshiro(9202), 40), randn(Xoshiro(9203), 40)))
register_contract!(:structural_dsl_ra, "MultiBlockRIProblem", _CAT_RI_MB_PROB)
register_contract!(:structural_dsl_ra, "MultiBlockRISolution", () -> solve(_CAT_RI_MB_PROB()))
register_contract!(:structural_dsl_ra, "RIDiscreteChoiceSolution", () -> solve_ri_discrete(
    [1.0 0.0; 0.0 1.0], [0.5, 0.5]; omega=0.4))
register_contract!(:structural_dsl_ra, "RIIIADiagnostic", () -> test_ri_iia(
    [1.0 0.0; 0.0 1.0], [0.5, 0.5], [0.99, 0.01]; omega=0.4))
register_contract!(:structural_dsl_ra, "RILogitModel", () -> estimate_ri_logit(
    rand(Xoshiro(923), 1:3, 40), randn(Xoshiro(922), 3, 2, 2, 4),
    repeat(1:4, inner=10); state_id=repeat(1:2, outer=20), max_iter=25))

# ── Counterfactual / OPP (16) ────────────────────────────────────────────────
const _CAT_CF = Base.OncePerProcess{Any}() do
    rng = Xoshiro(783); H = 6
    Tx = [randn(rng, H, 2), 0.5 .* randn(rng, H, 2)]
    Tz = [randn(rng, H, 2)]
    ce = PolicyCausalEffects(outcomes=[:u, :infl], instruments=[:rate], Theta_x=Tx, Theta_z=Tz,
        source=:var,
        Theta_x_draws=[cat((Tx[1] for _ in 1:3)...; dims=3), cat((Tx[2] for _ in 1:3)...; dims=3)],
        Theta_z_draws=[cat((Tz[1] for _ in 1:3)...; dims=3)])
    rule = PolicyRule(outcomes=[:u, :infl], instruments=[:rate],
                      A_x=[Matrix{Float64}(I, H, H), zeros(H, H)],
                      A_z=[Matrix{Float64}(I, H, H)], name="taylor")
    loss = policy_loss([:u, :infl], H; lambda=[2.0, 1.0], beta=0.97,
                       instruments=[:rate], W_z=[Matrix{Float64}(I, H, H)])
    base = BaselinePath{Float64}([:u, :infl], [:rate], [randn(rng, H), randn(rng, H)],
                                 [zeros(H)], nothing, nothing, H, "demand")
    fc = PolicyForecast{Float64}([:u, :infl], [randn(rng, H), randn(rng, H)],
                                 [randn(rng, H, 3), randn(rng, H, 3)], H, "2021Q2")
    wold = wold_representation(estimate_var(randn(Xoshiro(7832), 60, 2), 1); H=H)
    pc = _MEM._suppress_warnings() do
        ce_sq = PolicyCausalEffects(outcomes=[:infl], instruments=[:rate],
                                    Theta_x=[randn(rng, H, H)], Theta_z=[randn(rng, H, H)])
        b = BaselinePath{Float64}([:infl], [:rate], [[0.9^t for t in 1:H]], [zeros(H)],
                                  nothing, nothing, H, "d")
        counterfactual_rule(b, ce_sq, inflation_target_rule(H; outcomes=[:infl], instruments=[:rate]))
    end
    cm = _MEM._suppress_warnings() do
        Th = zeros(H, 3, 3)
        for j in 1:3, v in 1:2, h in 1:H
            Th[h, v, j] = (v == j ? 1.0 : 0.2) * 0.6^(h - 1)
        end
        w = WoldRepresentation{Float64}(Th, Matrix{Float64}(I, 3, 3), ["x1", "x2", "z"], nothing)
        ce_m = PolicyCausalEffects(outcomes=[:x1, :x2], instruments=[:z],
                                   Theta_x=[randn(rng, H, 2), randn(rng, H, 2)],
                                   Theta_z=[randn(rng, H, 2)])
        counterfactual_moments(w, ce_m, rate_peg_rule(H; outcomes=[:x1, :x2], instruments=[:z]);
                               outcomes=[:x1 => 1, :x2 => 2], instruments=[:z => 3],
                               warn_invertibility=false)
    end
    ce_pt = PolicyCausalEffects(outcomes=[:u, :infl], instruments=[:rate], Theta_x=Tx, Theta_z=Tz, source=:var)
    fc_pt = PolicyForecast{Float64}([:u, :infl], [randn(rng, H), randn(rng, H)], nothing, H, "2021Q2")
    opp_r = opp(fc_pt, ce_pt, policy_loss([:u, :infl], H; lambda=[2.0, 1.0], beta=0.97))
    copp_r = constrained_opp(fc_pt, ce_pt, policy_loss([:u, :infl], H; lambda=[2.0, 1.0], beta=0.97),
                             [zlb_constraint(; floor=-5.0, instrument=:rate, horizons=1:4)];
                             instrument_path=[:rate => fill(0.02, H)], seed=42)
    mod_r = test_modesty(pc, ones(H, 1))
    lwd_r = lucas_wedge_decomposition(base, PolicyCausalEffects(outcomes=[:u, :infl], instruments=[:rate],
                                      Theta_x=[randn(rng, H, H), randn(rng, H, H)],
                                      Theta_z=[Matrix{Float64}(I, H, H) .+ 0.1 .* randn(rng, H, H)],
                                      source=:dsge), rule)
    fcs = [PolicyForecast{Float64}([:u], [randn(rng, H)], nothing, H, "d$q") for q in 1:3]
    sq = opp_sequence(fcs, PolicyCausalEffects(outcomes=[:u], Theta_x=[Tx[1]]),
                      policy_loss([:u], H; lambda=[1.0]))
    menus = [PolicyCausalEffects(outcomes=[:pi], Theta_x=[ones(4, 4)], source=:dsge)]
    mb = ModelBankMember{Float64}("RE", [:kappa], reshape([0.10], 1, 1), [-1.0], -10.0, menus, 0.35, 3)
    ch = CounterfactualHistory{Float64}(["t1", "t2"], [:pi, :y, :rate],
        randn(rng, 2, 3), randn(rng, 2, 3), nothing, randn(rng, 2, 2),
        [0.01, 0.02], "taylor", 8, [0.16, 0.5, 0.84], 0, 0)
    sd = _MEM._suppress_warnings() do
        Tx2 = randn(rng, H, H); Tz2 = randn(rng, H, H)
        ce_f = PolicyCausalEffects(outcomes=[:x], instruments=[:z], Theta_x=[Tx2], Theta_z=[Tz2])
        ce_e = PolicyCausalEffects(outcomes=[:x], instruments=[:z], Theta_x=[Tx2[:, 1:2]], Theta_z=[Tz2[:, 1:2]])
        b = BaselinePath{Float64}([:x], [:z], [randn(rng, H)], [zeros(H)], nothing, nothing, H, "eng")
        spanning_diagnostic(b, ce_e, ce_f, inflation_target_rule(H; pi_var=:x, outcomes=[:x], instruments=[:z]))
    end
    Dict{String,Any}(
        "PolicyCausalEffects" => ce,
        "PolicyRule" => rule,
        "PolicyLoss" => loss,
        "BaselinePath" => base,
        "PolicyForecast" => fc,
        "WoldRepresentation" => wold,
        "PolicyCounterfactual" => pc,
        "CounterfactualMoments" => cm,
        "OPPResult" => opp_r,
        "ConstrainedOPPResult" => copp_r,
        "OPPSequence" => sq,
        "ModelBankMember" => mb,
        "CounterfactualHistory" => ch,
        "SpanningDiagnostic" => sd,
        "ForecastSufficiency" => forecast_sufficiency(_CAT_AR1_SOL(), [:y]; H=10),
        "ModestyDiagnostic" => mod_r,
        "LucasWedgeDecomposition" => lwd_r,
        "PathFloorConstraint" => zlb_constraint(; floor=0.0, instrument=:rate, horizons=1:4),
        "FunctionConstraint" => FunctionConstraint(_cat_fcon_g, 1, "pledge"),
    )
end

for _nm in ("PolicyCausalEffects", "PolicyRule", "PolicyLoss", "BaselinePath", "PolicyForecast",
            "WoldRepresentation", "PolicyCounterfactual", "CounterfactualMoments", "OPPResult",
            "ConstrainedOPPResult", "OPPSequence", "ModelBankMember", "CounterfactualHistory",
            "SpanningDiagnostic", "ForecastSufficiency", "ModestyDiagnostic",
            "LucasWedgeDecomposition", "PathFloorConstraint", "FunctionConstraint")
    let nm = _nm, sm = (_nm in ("OPPResult", "ConstrainedOPPResult") ? :full : :standard)
        register_contract!(:structural_dsl_ra, nm, () -> _CAT_CF()[nm]; serial_mode=sm)
    end
end
