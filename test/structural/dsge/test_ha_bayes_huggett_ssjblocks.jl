# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
const _hh = MacroEconometricModels._hh
using LinearAlgebra
using Random
using Distributions

# Shared Huggett (1993) credit-limit -2 steady state (T209/#308): reused by the
# Table-1 SS loop, SSJ, Reiter, Den Haan, and SSJ-block tests.
# Solve it ONCE here at n_a=200, max_iter=200, tol=5e-4 and reuse everywhere.
const _HUG_SPEC_M2 = MacroEconometricModels._huggett_example(; credit_limit=-2.0, a_max=8.0, n_a=200)
const _HUG_SS_M2 = compute_steady_state(_HUG_SPEC_M2; max_iter=200, tol=5e-4)

@testset "HA Bayesian Estimation, Huggett & SSJ Blocks" begin

# ─────────────────────────────────────────────────────────────────────────────
# Section 22: HA Bayesian estimation
# ─────────────────────────────────────────────────────────────────────────────

@testset "HA Bayesian estimation" begin
    spec = load_ha_example(:krusell_smith)
    # Keep the full-size KS spec (n_a=200) and hoist a shared :ssj solve below.

    @testset "_update_ha_params" begin
        param_names = [:alpha]
        theta = [0.30]
        new_spec = MacroEconometricModels._update_ha_params(spec, param_names, theta)
        @test new_spec isa MacroEconometricModels._CompiledSpec
        @test new_spec.param_values[:alpha] ≈ 0.30
        @test _hh(new_spec).het_params[:alpha] ≈ 0.30  # synced across agg & het_params (#1000)
        @test _hh(new_spec).individual.beta ≈ 0.99  # unchanged

        # Update beta
        param_names2 = [:beta]
        theta2 = [0.98]
        new_spec2 = MacroEconometricModels._update_ha_params(spec, param_names2, theta2)
        @test _hh(new_spec2).individual.beta ≈ 0.98
    end

    # Compute steady state for generating fake data
    ss = compute_steady_state(spec; K_init=10.0, r_bounds=(-0.02, 0.04), max_iter=50, tol=1e-3)
    K_ss = ss.aggregates[:K]
    T_data = 16
    rng = Random.Xoshiro(42)
    data_K = K_ss .+ 0.1 .* randn(rng, T_data)  # K with noise

    # [T206] hoist one shared :ssj solve to avoid re-solving in the two helper testsets below.
    sol_shared = solve(spec; method=:ssj, ss=ss, T_horizon=30, n_reduced=10)

    @testset "_build_ha_likelihood_fn" begin
        # Solve model first to have a valid solution for observation equation
        @test sol_shared isa HADSGESolution{Float64}

        param_names = [:alpha]
        ll_fn = MacroEconometricModels._build_ha_likelihood_fn(
            spec, param_names, reshape(data_K, 1, :),
            [:K], nothing, :ssj, (T_horizon=30, n_reduced=10)
        )

        ll_val = ll_fn([0.36])
        # `_ssj_realize` stabilizes `G1` (max|eig| ≤ 0.999), scales `impact` by the model's
        # `sigma_z` (#999), and sets `eu = [1, 1]`, so the continuous Gaussian Kalman
        # log-likelihood is finite (and may be positive when σ < 1/√(2π)).
        @test isfinite(ll_val)
        ll_fn_far = MacroEconometricModels._build_ha_likelihood_fn(
            spec, param_names, reshape(K_ss .+ 10.0 .* ones(T_data), 1, :),
            [:K], nothing, :ssj, (T_horizon=30, n_reduced=10)
        )
        @test ll_fn_far([0.36]) < ll_val

        # Likelihood should handle bad parameter values gracefully
        ll_bad = ll_fn([0.001])  # extreme parameter
        @test ll_bad == -Inf || ll_bad < ll_val + 100  # either fails or worse
    end

    @testset "_build_ha_observation_equation" begin
        sol = sol_shared

        Z, d, H = MacroEconometricModels._build_ha_observation_equation(
            sol, [:K], nothing
        )
        n_states = size(sol.linear_solution.G1, 1)
        @test size(Z) == (1, n_states)
        @test length(d) == 1
        @test size(H) == (1, 1)
        @test d[1] ≈ K_ss atol=1.0  # steady state K
        @test H[1, 1] == 0  # zero default measurement error (T042)
        @test all(iszero, H)

        # #228/T129: Z is the C_obs row for the matched aggregate (:K), NOT a silent
        # unit-loading at an arbitrary reduced-state index.
        @test Z ≈ reshape(sol.C_obs[1, :], 1, :)

        # Custom measurement error
        Z2, d2, H2 = MacroEconometricModels._build_ha_observation_equation(
            sol, [:K], [0.5]
        )
        @test H2[1, 1] ≈ 0.25  # 0.5^2

        # #999: multi-variable Ho-Kalman now exposes all production DAG observables (:K, :r, :w, :Y);
        # requesting 2 observables with zero measurement error triggers StochasticSingularityError,
        # while supplying measurement error builds the exact multi-row Z matching sol.C_obs.
        @test "Y" in sol.variables
        @test_throws MacroEconometricModels.StochasticSingularityError MacroEconometricModels._build_ha_observation_equation(
            sol, [:K, :Y], nothing)
        Z_ky, d_ky, H_ky = MacroEconometricModels._build_ha_observation_equation(
            sol, [:K, :Y], [0.1, 0.1])
        @test size(Z_ky) == (2, n_states)
        y_row = findfirst(==("Y"), sol.variables)
        @test Z_ky[2, :] ≈ sol.C_obs[y_row, :]
        # Unknown observables still raise an informative ArgumentError naming the missing variable.
        err = try
            MacroEconometricModels._build_ha_observation_equation(sol, [:nonexistent], nothing)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("nonexistent", err.msg)
    end

    @testset "estimate_dsge_bayes dispatch" begin
        # Very small run to verify the method dispatches correctly
        priors = Dict(:alpha => Distributions.Normal(0.36, 0.05))

        result = estimate_dsge_bayes(
            spec, reshape(data_K, T_data, 1), [0.36];
            priors=priors,
            observables=[:K],
            n_draws=6,
            burnin=2,
            ha_method=:ssj,
            ha_kwargs=(T_horizon=30, n_reduced=10),
            proposal_scale=0.001,
            adapt_interval=50,  # no adaptation in 6 draws
            rng=Random.Xoshiro(123)
        )

        @test result isa BayesianDSGE{Float64}
        @test result.solved_at === :posterior_mean  # normal path (#149/T050)
        @test size(result.theta_draws, 2) == 1  # one parameter
        @test size(result.theta_draws, 1) == 4  # n_draws - burnin = 6 - 2
        @test length(result.log_posterior) == 4
        @test result.method === :rwmh
        @test result.acceptance_rate >= 0.0
        @test result.acceptance_rate <= 1.0
        @test length(result.param_names) == 1
        @test result.param_names[1] === :alpha
        # #701 / MSR-25: HA results store estimation provenance (data / observables / solver)
        @test !isempty(result.data)
        @test !isempty(result.observables)
        @test result.observables == [:K]
        @test size(result.data, 1) == 1
        @test size(result.data, 2) == T_data
        @test result.solver === :ssj
        @test result.solver_kwargs == (T_horizon=30, n_reduced=10)

        # Posterior summary should work
        ps = posterior_summary(result)
        @test haskey(ps, :alpha)
        # T159: kept — 6-draw dispatch smoke under a -Inf likelihood (chain stuck); finiteness is the stable contract.
        @test isfinite(ps[:alpha][:mean])

        # #136: theta0 as a Dict (order-independent) is accepted through the HA method;
        # a wrong-length positional vector errors informatively before any solve.
        result_dict = estimate_dsge_bayes(
            spec, reshape(data_K, T_data, 1), Dict(:alpha => 0.36);
            priors=priors, observables=[:K], n_draws=6, burnin=2,
            ha_method=:ssj, ha_kwargs=(T_horizon=30, n_reduced=10),
            proposal_scale=0.001, adapt_interval=50, rng=Random.Xoshiro(7))
        @test result_dict isa BayesianDSGE{Float64}
        @test_throws ArgumentError estimate_dsge_bayes(
            spec, reshape(data_K, T_data, 1), [0.36, 0.9];   # length 2, but 1 prior
            priors=priors, observables=[:K], n_draws=10,
            ha_method=:ssj, ha_kwargs=(T_horizon=30, n_reduced=10))

        # #142: n×T data (1×T_data) resolves identically to T×n (same internal matrix →
        # identical draws under the same rng); a shape matching neither dim to n_obs errors.
        result_nt = estimate_dsge_bayes(
            spec, reshape(data_K, 1, T_data), Dict(:alpha => 0.36);
            priors=priors, observables=[:K], n_draws=6, burnin=2,
            ha_method=:ssj, ha_kwargs=(T_horizon=30, n_reduced=10),
            proposal_scale=0.001, adapt_interval=50, rng=Random.Xoshiro(7))
        @test result_nt.theta_draws ≈ result_dict.theta_draws
        local rng = Random.Xoshiro(1401)
        @test_throws ArgumentError estimate_dsge_bayes(
            spec, randn(rng, 3, T_data), [0.36];  # neither dim == n_obs (1)
            priors=priors, observables=[:K], n_draws=10,
            ha_method=:ssj, ha_kwargs=(T_horizon=30, n_reduced=10))
    end

    @testset "T049: default T_horizon >= 300 (truncation)" begin
        # (A) Pin the signature default cheaply (no horizon-300 solve — those cost minutes):
        #     the signature's ha_kwargs default uses this const.
        @test MacroEconometricModels._HA_DEFAULT_T_HORIZON >= 300

        # (B) Truncation is non-negligible: the likelihood depends on the horizon (compared
        #     at cheap horizons; KS ρ_z=0.95 ⇒ 0.95^30≈0.21 vs 0.95^60≈0.046 tail alive).
        ll30 = MacroEconometricModels._build_ha_likelihood_fn(
            spec, [:alpha], reshape(data_K, 1, :), [:K], nothing, :ssj,
            (T_horizon=30, n_reduced=15))([0.36])
        ll60 = MacroEconometricModels._build_ha_likelihood_fn(
            spec, [:alpha], reshape(data_K, 1, :), [:K], nothing, :ssj,
            (T_horizon=60, n_reduced=15))([0.36])
        # `_ssj_realize` stabilizes `G1` (max|eig| ≤ 0.999) with consistent `eu = [1, 1]`,
        # so both horizon likelihoods are finite and depend measurably on `T_horizon`.
        @test isfinite(ll30) && isfinite(ll60)
        @test abs(ll30 - ll60) > 1e-6
    end

    @testset "posterior-mean solution built at the mean, marked (#149/T050)" begin
        # KS always yields a determinate, finite reduced solution for ANY θ (even NaN/Inf),
        # so the mean-solve-fails → highest-posterior-draw branch — which mirrors the
        # unit-tested aggregate [T044]/#143 path — is not reachable with this fast example.
        # We verify the reachable guarantees of the fix: (a) the container is built at the
        # POSTERIOR MEAN θ and marked, NOT silently at the original pre-estimation spec (the
        # removed E-25 bug); (b) when no candidate yields a supported HADSGESolution the
        # helper errors LOUDLY rather than silently substituting.
        post_draws = reshape([0.4, 0.5, 0.6], 3, 1)   # mean = 0.5 (≠ spec's alpha=0.36)
        post_lp    = [-3.0, -1.0, -2.0]
        ha_sol, ss_result, solved_at, theta_used =
            MacroEconometricModels._build_ha_result_solution(
                spec, [:alpha], post_draws, post_lp, [:K], nothing,
                :ssj, (T_horizon=30, n_reduced=10))
        @test solved_at === :posterior_mean
        @test theta_used ≈ [0.5]                    # built at the mean, not spec's 0.36
        # T159: kept — provenance marking above is the test's pin; G1 smoke only.
        @test ha_sol isa HADSGESolution{Float64}
        @test all(isfinite, ha_sol.linear_solution.G1)

        # No candidate solves (unsupported method ⇒ no HADSGESolution) ⇒ loud error, never a
        # silent original-spec substitution.
        @test_throws ConvergenceError MacroEconometricModels._build_ha_result_solution(
            spec, [:alpha], reshape([0.36], 1, 1), [0.0], [:K], nothing,
            :badmethod, NamedTuple())
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 23: Clearing closure (Aiyagari regression — refactor must not change behavior)
# ─────────────────────────────────────────────────────────────────────────────

@testset "Clearing closure (Aiyagari regression)" begin
    spec = load_ha_example(:krusell_smith)
    @test _hh(spec).model == :aiyagari                       # new field defaults correctly

    ss = compute_steady_state(spec; r_bounds=(-0.02, 0.04), max_iter=100, tol=1e-3)
    @test ss.aggregates[:K] > 0
    # T159: kept — the clearing + r*-bracket pins below guard the SS price.
    @test isfinite(ss.prices[:r])
    @test haskey(ss.prices, :w)                         # Cobb-Douglas wage still produced
    @test abs(ss.excess_demand) < 5e-3                  # market essentially clears
    @test -0.01 < ss.prices[:r] < 1 / _hh(spec).individual.beta - 1  # r* below time-pref rate
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 24: Huggett (1993) — pure-exchange risk-free bond, zero net supply
# ─────────────────────────────────────────────────────────────────────────────

@testset "Huggett (1993) steady state" begin
    # Six model periods per year (Huggett 1993): annualize the per-period rate.
    annualize(rp) = (1 + rp)^6 - 1
    # Table 1 (σ = 1.5): credit limit => equilibrium annual risk-free rate.
    targets = [(-2.0, -0.071), (-4.0, 0.023), (-6.0, 0.034), (-8.0, 0.040)]

    r_annuals = Float64[]
    for (cl, r_target) in targets
        a_max = cl <= -6 ? 18.0 : 8.0
        if cl == -2.0                       # reuse the shared cl=−2 SS (a_max=8.0, n_a=200)
            spec = _HUG_SPEC_M2
            ss = _HUG_SS_M2
        else
            spec = MacroEconometricModels._huggett_example(; credit_limit=cl, a_max=a_max, n_a=200)
            ss = compute_steady_state(spec; max_iter=200, tol=5e-4)
        end
        @test _hh(spec).model == :huggett
        @test ss.converged
        @test abs(ss.excess_demand) < 3e-3                 # bond market clears (∫a' ≈ 0)
        r_ann = annualize(ss.prices[:r])
        push!(r_annuals, r_ann)
        # Reproduces Huggett (1993) Table 1 within method/grid tolerance (~1.5pp)
        @test isapprox(r_ann, r_target; atol=0.015)
        # Precautionary saving keeps r* below the time-preference rate (1/β − 1)
        @test r_ann < annualize((1 - _hh(spec).individual.beta) / _hh(spec).individual.beta)
    end

    # Huggett's comparative static: r* rises as the credit limit loosens.
    @test issorted(r_annuals)

    # load_ha_example(:huggett) is the default (credit limit −2) economy.
    spec0 = load_ha_example(:huggett)
    @test _hh(spec0).model == :huggett
    @test _hh(spec0).individual.borrowing_constraint[1] == -2.0
    @test _hh(spec0).income.states == [1.0, 0.1]
end

@testset "Huggett SSJ" begin
    spec = _HUG_SPEC_M2; ss = _HUG_SS_M2      # reuse shared cl=−2 SS (T209/#308)
    Th = 20
    sol = solve(spec; method=:ssj, ss=ss, T_horizon=Th, n_reduced=10)
    @test sol isa HADSGESolution
    @test sol.method === :ssj
    @test maximum(abs.(eigvals(sol.linear_solution.G1))) <= 1 + 1e-6  # stable
    @test haskey(sol.jacobians, :H_U)                                  # clearing Jacobian
    @test haskey(sol.jacobians, :H_Z)                                  # shock Jacobian
    # A positive aggregate endowment shock lowers the clearing risk-free rate on impact.
    H_U = sol.jacobians[:H_U]; H_Z = sol.jacobians[:H_Z]
    dr = -(H_U \ (H_Z * [0.9^(t - 1) for t in 1:Th]))
    @test dr[1] < 0
end

@testset "Huggett Reiter" begin
    spec = _HUG_SPEC_M2; ss = _HUG_SS_M2      # reuse shared cl=−2 SS (T209/#308)
    sol = solve(spec; method=:reiter, ss=ss, n_reduced=15)
    @test sol isa HADSGESolution
    @test sol.method === :reiter
    @test maximum(abs.(eigvals(sol.linear_solution.G1))) <= 1 + 1e-6   # stable
    # #234: eu is now derived from the true spectral radius, so a genuinely stable
    # reduced system reports determinate (not a hardcoded [1,1] on a rescaled G1).
    @test MacroEconometricModels.is_determined(sol.linear_solution)
    @test MacroEconometricModels.is_stable(sol.linear_solution)
    @test sol.explained_variance > 0.5
    @test size(sol.linear_solution.G1, 1) == sol.n_reduced + 1         # state [d̃; w]
end

@testset "Huggett Krusell-Smith" begin
    spec = MacroEconometricModels._huggett_example(; credit_limit=-2.0, a_max=8.0,
                                                    n_a=60)
    ss = compute_steady_state(spec; max_iter=50, tol=1e-3)
    sol = solve(spec; method=:krusell_smith, ss=ss,
                T_sim=120, T_burn=30, max_outer=2)
    @test sol isa KrusellSmithSolution
    @test haskey(sol.plm_coefficients, :r)        # PLM forecasts the clearing rate, not K
    @test sol.r_squared[:r] > 0.7                 # rate is near-linear in the endowment shock
    b = sol.plm_coefficients[:r]
    @test abs(b[1] - ss.prices[:r]) < 0.01        # PLM intercept ≈ steady-state rate
    @test b[2] < 0                                # positive endowment shock lowers r
end

@testset "Den Haan (2010) accuracy" begin
    # --- Aiyagari capital model (z-augmented PLM makes the test meaningful) ---
    ks_spec = load_ha_example(:krusell_smith)
    ss_a = compute_steady_state(ks_spec; r_bounds=(-0.02, 0.04), max_iter=80, tol=1e-3)
    ks = solve(ks_spec; method=:krusell_smith, ss=ss_a, T_sim=200, T_burn=100, max_outer=3)
    @test length(ks.plm_coefficients[:K]) == 3          # z-augmented PLM

    dh = test_den_haan(ks; T_sim=150, burnin=100)
    @test dh isa DenHaanAccuracy
    @test dh.aggregate === :K
    # T159: kept — the ordering is the pin here; dh_max < 1.0 below guards accuracy.
    @test isfinite(dh.dh_max) && dh.dh_max >= dh.dh_mean >= 0
    @test dh.sigma_ref > 0 && dh.sigma_plm > 0
    @test length(dh.ref_path) == 150 && length(dh.plm_path) == 150
    @test dh.sigma_plm > 0.2 * dh.sigma_ref             # PLM reproduces the fluctuations
    @test dh.dh_max < 1.0                               # accurate: well under 1% (Den Haan)
    report(dh)                                          # display smoke test

    # --- Huggett: rate accuracy test is intentionally unsupported (errors clearly) ---
    # Reuse the shared cl=−2 SS — no extra solve (the guard fires on _hh(spec).model).
    ks_h = KrusellSmithSolution{Float64}(
        _HUG_SS_M2, Dict(:r => [_HUG_SS_M2.prices[:r], 0.0]), Dict(:r => 1.0),
        _HUG_SPEC_M2, false, 0)
    @test_throws ArgumentError test_den_haan(ks_h)
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 26 (#352/T253): sequence-space block composition (DAG) + 2nd-order SSJ
# ─────────────────────────────────────────────────────────────────────────────

# A pure-SimpleBlock DAG is exactly solvable by hand, so it pins down every piece
# of the composition machinery (shift matrices, topological sort, forward
# accumulation, the GE solve, and the second-order contraction) against closed
# forms rather than against snapshots.
@testset "SSJ blocks — SimpleBlock algebra" begin
    Th = 12

    # y_t = 2·u_t + 3·z_t ;  q_t = y_t − 0.5·u_{t-1} + 0.25·y_{t+1}
    blk1 = SimpleBlock(x -> [2 * x[1] + 3 * x[2]];
                       inputs=[:u, :z], outputs=[:y],
                       ss_inputs=Dict(:u => 0.0, :z => 0.0), name=:one)
    blk2 = SimpleBlock(x -> [x[3] - 0.5 * x[1] + 0.25 * x[2]];
                       inputs=[:u, :y], outputs=[:q],
                       lags=Dict(:u => [1], :y => [-1, 0]),
                       ss_inputs=Dict(:u => 0.0, :y => 0.0), name=:two)

    # Argument order: inputs in declaration order, lags ascending within an input.
    @test ssj_arg_order(blk1) == [(:u, 0), (:z, 0)]
    @test ssj_arg_order(blk2) == [(:u, 1), (:y, -1), (:y, 0)]
    @test blk1.ss_outputs[:y] == 0.0

    J1 = block_jacobian(blk1, Th)
    @test J1[(:y, :u)] ≈ 2 * Matrix(I, Th, Th)
    @test J1[(:y, :z)] ≈ 3 * Matrix(I, Th, Th)

    # Shift matrices: lag l ⇒ ones on M[t, t-l]; out-of-window entries dropped.
    S_lag = zeros(Th, Th); for t in 2:Th; S_lag[t, t-1] = 1.0; end
    S_lead = zeros(Th, Th); for t in 1:(Th-1); S_lead[t, t+1] = 1.0; end
    J2 = block_jacobian(blk2, Th)
    @test J2[(:q, :u)] ≈ -0.5 .* S_lag
    @test J2[(:q, :y)] ≈ Matrix(I, Th, Th) .+ 0.25 .* S_lead

    model = combine_blocks(blk1, blk2; name=:toy)
    @test [b.name for b in model.blocks] == [:one, :two]      # topological order
    @test model.exogenous == [:u, :z]
    @test model.endogenous == [:y, :q]
    @test model.ss_values[:q] == 0.0

    # Supplying the blocks out of order must not change the sorted DAG.
    @test [b.name for b in combine_blocks(blk2, blk1).blocks] == [:one, :two]

    gej = ssj_jacobian(model; unknowns=[:u], targets=[:q], shocks=[:z], T_horizon=Th)
    # Chain rule by hand: dq/du = ∂q/∂u + (∂q/∂y)(∂y/∂u); dq/dz = (∂q/∂y)(∂y/∂z).
    H_U_hand = J2[(:q, :u)] .+ J2[(:q, :y)] * J1[(:y, :u)]
    H_Z_hand = J2[(:q, :y)] * J1[(:y, :z)]
    @test gej.H_U ≈ H_U_hand
    @test gej.H_Z ≈ H_Z_hand
    @test size(gej.H_U) == (Th, Th) && size(gej.H_Z) == (Th, Th)

    dz = [0.5^(t - 1) for t in 1:Th]
    r1 = ssj_irf(gej, Dict(:z => dz))
    du_hand = -(H_U_hand \ (H_Z_hand * dz))
    @test r1.paths[:u] ≈ du_hand
    @test r1.paths[:y] ≈ J1[(:y, :u)] * du_hand .+ J1[(:y, :z)] * dz
    @test r1.paths[:z] ≈ dz
    @test r1.order == 1 && isempty(r1.correction)
    # A linear DAG clears exactly at first order.
    @test r1.target_residual[:q] < 1e-12
    @test maximum(abs, r1.paths[:q]) < 1e-12

    # Second order on a LINEAR DAG must vanish identically.
    r2 = ssj_irf(gej, Dict(:z => dz); order=2)
    @test r2.order == 2
    @test maximum(abs, r2.correction[:u]) < 1e-9
    @test r2.paths[:u] ≈ du_hand atol=1e-9

    # Convenience single-shock method.
    @test ssj_irf(gej, :z, dz).paths[:u] ≈ du_hand
end

@testset "SSJ blocks — second-order closed form" begin
    Th = 8
    # y_t = u_t + u_t² ;  q_t = y_t − z_t.  Equilibrium: u + u² = z.
    b1 = SimpleBlock(x -> [x[1] + x[1]^2];
                     inputs=[:u], outputs=[:y],
                     ss_inputs=Dict(:u => 0.0), name=:quad)
    b2 = SimpleBlock(x -> [x[1] - x[2]];
                     inputs=[:y, :z], outputs=[:q],
                     ss_inputs=Dict(:y => 0.0, :z => 0.0), name=:clear)
    gej = ssj_jacobian(combine_blocks(b1, b2; name=:quadtoy);
                       unknowns=[:u], targets=[:q], shocks=[:z], T_horizon=Th)
    @test gej.H_U ≈ Matrix(I, Th, Th)           # ∂(u+u²)/∂u = 1 at u=0

    dz = fill(0.05, Th)
    r1 = ssj_irf(gej, Dict(:z => dz))
    @test r1.paths[:u] ≈ dz                     # first order: du = dz

    r2 = ssj_irf(gej, Dict(:z => dz); order=2)
    # Second order: u + u² = z with u = z + u₂ ⇒ u₂ = −z².
    @test r2.correction[:u] ≈ -dz .^ 2 rtol=1e-8
    @test r2.paths[:u] ≈ dz .- dz .^ 2 rtol=1e-8
    # D²y[v,v] = 2·(du¹)² ⇒ the second-order y path is J·u₂ + ½·2z² = −z² + z² = 0.
    @test maximum(abs, r2.correction[:y]) < 1e-8
    # Exact root of u + u² = z:  u* = (√(1+4z) − 1)/2.  Second order beats first.
    u_exact = (sqrt.(1 .+ 4 .* dz) .- 1) ./ 2
    @test maximum(abs, r2.paths[:u] .- u_exact) < maximum(abs, r1.paths[:u] .- u_exact)
    @test r2.target_residual[:q] < r1.target_residual[:q]
end

@testset "SSJ blocks — HetBlock and DAG composition" begin
    spec = load_ha_example(:krusell_smith)
    # Converged (default) tolerance, not the loose tol=1e-4 used elsewhere: the
    # firm SimpleBlock below is built at K_ss = ∫a dμ while `ss.prices` are
    # evaluated at the firm's K_demand, so the two price sets differ by exactly
    # |dp/dK|·|excess_demand|. Testing the block's Cobb-Douglas algebra against
    # the price function therefore needs a steady state where those coincide.
    ss = compute_steady_state(spec; r_bounds=(-0.01, 0.04), max_iter=80)
    Th = 20

    hh = HetBlock(spec, ss; inputs=[:r, :w], outputs=[:A, :C], name=:household)
    @test hh isa HetBlock{Float64}
    @test hh.ss_inputs[:r] == ss.prices[:r]
    @test hh.ss_outputs[:A] ≈ dot(vec(ss.policies[:savings]),
                                  MacroEconometricModels._normalized_distribution(ss))

    # The block Jacobian IS the fake-news Jacobian — no reimplementation drift.
    Jb = block_jacobian(hh, Th)
    @test Set(keys(Jb)) == Set([(:A, :r), (:A, :w), (:C, :r), (:C, :w)])
    @test Jb[(:A, :r)] == MacroEconometricModels._ssj_jacobian(
        ss, _hh(spec).individual, _hh(spec).grid, _hh(spec).income, :r, :A; T_horizon=Th, dx=hh.dx)

    # Nonlinear path evaluation reproduces the steady state on a flat input path.
    flat = Dict(:r => fill(ss.prices[:r], Th), :w => fill(ss.prices[:w], Th))
    base = MacroEconometricModels._block_evaluate(hh, flat, Th)
    @test maximum(abs, base[:A] .- hh.ss_outputs[:A]) < 1e-6
    @test maximum(abs, base[:C] .- hh.ss_outputs[:C]) < 1e-6

    # INDEPENDENT ORACLE: the fake-news Jacobian must equal a central finite
    # difference of the *nonlinear* transition path (backward EGM + forward Young
    # histogram) — two implementations sharing no code beyond the EGM step. The
    # anticipation columns (t < s) are the ones the pre-#226 brute force got wrong.
    hh_fine = HetBlock(spec, ss; inputs=[:r, :w], outputs=[:A], dx=1e-5)
    J_fine = block_jacobian(hh_fine, Th)[(:A, :r)]
    fd_step = 1e-6
    for s in (1, 4, 9)
        pp = deepcopy(flat); pp[:r][s] += fd_step
        pm = deepcopy(flat); pm[:r][s] -= fd_step
        col = (MacroEconometricModels._block_evaluate(hh_fine, pp, Th)[:A] .-
               MacroEconometricModels._block_evaluate(hh_fine, pm, Th)[:A]) ./ (2fd_step)
        @test maximum(abs, col .- J_fine[:, s]) < 1e-5 * maximum(abs, J_fine[:, s])
    end
    @test any(abs(J_fine[t, s]) > 1e-8 for t in 1:Th for s in (t+1):Th)   # anticipation

    # ── Three-block DAG: firm (lagged capital) → household → asset market ────
    alpha = spec.param_values[:alpha]
    delta = spec.param_values[:delta]
    K_ss = ss.aggregates[:K]
    firm = SimpleBlock(
        x -> [alpha * x[2] * x[1]^(alpha - 1) - delta,
              (1 - alpha) * x[2] * x[1]^alpha,
              x[2] * x[1]^alpha];
        inputs=[:K, :Z], outputs=[:r, :w, :Y],
        lags=Dict(:K => [1]),
        ss_inputs=Dict(:K => K_ss, :Z => 1.0), name=:firm)
    @test firm.ss_outputs[:r] ≈ ss.prices[:r] atol=1e-6
    @test firm.ss_outputs[:w] ≈ ss.prices[:w] atol=1e-6

    hh1 = HetBlock(spec, ss; inputs=[:r, :w], outputs=[:A], name=:household)
    mkt = SimpleBlock(x -> [x[1] - x[2]];
                      inputs=[:A, :K], outputs=[:asset_mkt],
                      ss_inputs=Dict(:A => hh1.ss_outputs[:A], :K => K_ss),
                      name=:asset_market)
    dag = combine_blocks(firm, hh1, mkt; name=:ks_dag)
    @test [b.name for b in dag.blocks] == [:firm, :household, :asset_market]
    @test dag.exogenous == [:K, :Z]
    @test dag.endogenous == [:r, :w, :Y, :A, :asset_mkt]

    # HISTORICAL NOTE: the Krusell-Smith example used to truncate its asset grid
    # (~5.6% of mass pinned at a_max = 200, so ∫a'dμ exceeded ∫a dμ by ~1.7%) and
    # the asset market did NOT clear at the linearization point — this assertion
    # read `dag.ss_values[:asset_mkt] > 1e-3` and the GE assembler's target_tol
    # guard fired. The example now clears; the household block's ∫a'dμ and the
    # steady state's ∫a dμ agree to floating-point. The guard itself is still
    # covered independently on the toy DAG below.
    @test abs(dag.ss_values[:asset_mkt]) < 1e-9

    gej = ssj_jacobian(dag; unknowns=[:K], targets=[:asset_mkt], shocks=[:Z],
                       T_horizon=Th, target_tol=Inf)
    # Forward accumulation vs the chain rule computed by hand from block Jacobians.
    Jf = block_jacobian(firm, Th)
    Jh = block_jacobian(hh1, Th)
    dA_dK = Jh[(:A, :r)] * Jf[(:r, :K)] .+ Jh[(:A, :w)] * Jf[(:w, :K)]
    @test gej.curlyJ[:A][:K] ≈ dA_dK
    @test gej.H_U ≈ dA_dK .- Matrix(I, Th, Th)
    @test gej.curlyJ[:Y][:Z] ≈ Jf[(:Y, :Z)]

    dZ = Dict(:Z => [0.01 * 0.9^(t - 1) for t in 1:Th])
    r1 = ssj_irf(gej, dZ; residual=false)
    # The linearized clearing condition holds exactly whatever the steady-state wedge.
    @test maximum(abs, gej.H_U * r1.paths[:K] .+ gej.H_Z * dZ[:Z]) < 1e-8
    @test r1.paths[:K][1] > 0                    # positive TFP shock raises capital
    @test r1.paths[:r][1] ≈ alpha * 0.01 * K_ss^(alpha - 1) atol=1e-10  # K lagged ⇒ r_1 ← Z_1
    report(dag)                                   # display smoke tests
    report(gej)
    @test occursin("SSJModel", sprint(show, dag))
    @test occursin("SSJGEJacobian", sprint(show, gej))
    @test occursin("HetBlock", sprint(show, hh1))
    @test occursin("SimpleBlock", sprint(show, firm))
end

@testset "SSJ blocks — Huggett GE and second order" begin
    spec = _HUG_SPEC_M2; ss = _HUG_SS_M2       # reuse the shared cl=−2 SS
    Th = 40

    hh = HetBlock(spec, ss; inputs=[:r, :w], outputs=[:A], name=:household)
    bond = SimpleBlock(x -> [x[1]];
                       inputs=[:A], outputs=[:bond_mkt],
                       ss_inputs=Dict(:A => hh.ss_outputs[:A]), name=:bond_market)
    dag = combine_blocks(hh, bond; name=:huggett_dag)
    # Zero net supply: the Huggett steady state genuinely clears, so no warning.
    @test abs(dag.ss_values[:bond_mkt]) < 1e-3
    gej = ssj_jacobian(dag; unknowns=[:r], targets=[:bond_mkt], shocks=[:w],
                       T_horizon=Th, target_tol=1e-2)

    # The two-block DAG reproduces the hard-wired GE close of `_ssj_solve` exactly.
    J_ref_U = MacroEconometricModels._ssj_jacobian(ss, _hh(spec).individual, _hh(spec).grid,
                                                   _hh(spec).income, :r, :A; T_horizon=Th)
    J_ref_Z = MacroEconometricModels._ssj_jacobian(ss, _hh(spec).individual, _hh(spec).grid,
                                                   _hh(spec).income, :w, :A; T_horizon=Th)
    @test gej.H_U == J_ref_U
    @test gej.H_Z == J_ref_Z
    dw = [0.9^(t - 1) for t in 1:Th]
    @test ssj_irf(gej, Dict(:w => dw); residual=false).paths[:r] ≈ -(J_ref_U \ (J_ref_Z * dw))

    # Routing `solve(:ssj)` through the DAG must not start emitting the target guard:
    # for the zero-net-supply close the target level IS ss.excess_demand, already
    # reported by report(ss), so warning again on every solve is pure noise.
    logs, _ = Test.collect_test_logs() do
        solve(spec; method=:ssj, ss=ss, T_horizon=30, n_reduced=12)
    end
    @test !any(occursin("does not vanish in steady state", string(r.message)) for r in logs)

    # ── Second order ────────────────────────────────────────────────────────
    sigma = 0.02
    dZ = Dict(:w => [sigma * 0.9^(t - 1) for t in 1:Th])
    o1 = ssj_irf(gej, dZ)
    o2 = ssj_irf(gej, dZ; order=2)
    @test o2.order == 2
    @test haskey(o2.correction, :r) && haskey(o2.correction, :A)
    # Precautionary saving makes the block genuinely nonlinear: nonzero correction.
    @test maximum(abs, o2.correction[:r]) > 1e-10
    # By construction the target is zero to second order: 𝒥·dU² + ½D²H = 0. Scale
    # against one of the two cancelling terms — NOT against the first-order :A path,
    # which the GE solve itself drives to ~1e-17 (bond_mkt IS A here).
    cancel_scale = maximum(abs, gej.H_U * o2.correction[:r])
    @test cancel_scale > 1e-12
    @test maximum(abs, o2.correction[:bond_mkt]) < 1e-8 * cancel_scale
    # The honest accuracy measure: the nonlinear clearing residual must improve.
    @test o2.target_residual[:bond_mkt] < o1.target_residual[:bond_mkt]

    # dU² is O(σ²) while dU¹ is O(σ), so halving the shock halves the relative
    # correction — this is what "collapses onto the first order" means.
    ratios = Float64[]
    for s in (0.02, 0.01, 0.005)
        rr = ssj_irf(gej, Dict(:w => [s * 0.9^(t - 1) for t in 1:Th]);
                     order=2, residual=false)
        push!(ratios, maximum(abs, rr.correction[:r]) / maximum(abs, rr.first_order[:r]))
    end
    @test issorted(ratios; rev=true)
    @test 1.6 < ratios[1] / ratios[2] < 2.4
    @test 1.6 < ratios[2] / ratios[3] < 2.4

    report(o2)                                    # display smoke test
    @test occursin("SSJImpulseResponse", sprint(show, o2))
end

@testset "SSJ blocks — validation and errors" begin
    ok = SimpleBlock(x -> [x[1]]; inputs=[:a], outputs=[:b],
                     ss_inputs=Dict(:a => 1.0), name=:ok)

    # Construction-time validation
    @test_throws ArgumentError SimpleBlock(x -> [x[1]]; inputs=Symbol[], outputs=[:b],
                                           ss_inputs=Dict{Symbol,Float64}())
    @test_throws ArgumentError SimpleBlock(x -> [x[1]]; inputs=[:a], outputs=Symbol[],
                                           ss_inputs=Dict(:a => 1.0))
    @test_throws ArgumentError SimpleBlock(x -> [x[1]]; inputs=[:a, :a], outputs=[:b],
                                           ss_inputs=Dict(:a => 1.0))
    @test_throws ArgumentError SimpleBlock(x -> [x[1]]; inputs=[:a], outputs=[:b],
                                           ss_inputs=Dict{Symbol,Float64}())    # missing SS
    @test_throws ArgumentError SimpleBlock(x -> [x[1]]; inputs=[:a], outputs=[:b],
                                           ss_inputs=Dict(:a => 1.0),
                                           lags=Dict(:q => [1]))                # unknown lag key
    @test_throws ArgumentError SimpleBlock(x -> [x[1]]; inputs=[:a], outputs=[:b, :c],
                                           ss_inputs=Dict(:a => 1.0))           # arity mismatch

    # DAG assembly
    @test_throws ArgumentError combine_blocks()
    dup = SimpleBlock(x -> [2 * x[1]]; inputs=[:a], outputs=[:b],
                      ss_inputs=Dict(:a => 1.0), name=:dup)
    @test_throws ArgumentError combine_blocks(ok, dup)                # duplicate output
    self = SimpleBlock(x -> [x[1]]; inputs=[:b], outputs=[:b],
                       ss_inputs=Dict(:b => 1.0), name=:self)
    @test_throws ArgumentError combine_blocks(self)                   # self loop
    back = SimpleBlock(x -> [x[1]]; inputs=[:b], outputs=[:a],
                       ss_inputs=Dict(:b => 1.0), name=:back)
    @test_throws ArgumentError combine_blocks(ok, back)               # cycle

    # Inconsistent steady state between producer and consumer is warned about.
    consumer = SimpleBlock(x -> [x[1]]; inputs=[:b], outputs=[:c],
                           ss_inputs=Dict(:b => 5.0), name=:consumer)
    @test_logs (:warn, r"inconsistent steady state") match_mode=:any begin
        combine_blocks(ok, consumer)
    end

    model = combine_blocks(ok; name=:tiny)
    @test_throws ArgumentError ssj_jacobian(model; unknowns=[:a], targets=[:b],
                                            shocks=[:a], T_horizon=4, target_tol=Inf)
    @test_throws ArgumentError ssj_jacobian(model; unknowns=[:b], targets=[:b],
                                            shocks=Symbol[], T_horizon=4, target_tol=Inf)
    @test_throws ArgumentError ssj_jacobian(model; unknowns=[:a], targets=[:a],
                                            shocks=Symbol[], T_horizon=4, target_tol=Inf)
    @test_throws ArgumentError ssj_jacobian(model; unknowns=Symbol[], targets=Symbol[],
                                            shocks=Symbol[], T_horizon=4, target_tol=Inf)
    @test_throws ArgumentError ssj_jacobian(model; unknowns=[:a], targets=[:b],
                                            shocks=Symbol[], T_horizon=1, target_tol=Inf)
    # A non-vanishing target level is warned about (ok's steady-state :b is 1.0).
    @test_logs (:warn, r"does not vanish in steady state") match_mode=:any begin
        ssj_jacobian(model; unknowns=[:a], targets=[:b], shocks=Symbol[], T_horizon=4)
    end

    # A model with no shocks must still assemble and solve (typed empty H_Z path).
    gej = ssj_jacobian(model; unknowns=[:a], targets=[:b], shocks=Symbol[],
                       T_horizon=4, target_tol=Inf)
    @test size(gej.H_Z) == (4, 0)
    @test all(iszero, ssj_irf(gej, Dict{Symbol,Vector{Float64}}()).paths[:a])
    @test_throws ArgumentError ssj_irf(gej, Dict(:zz => zeros(4)))          # undeclared shock
    @test_throws ArgumentError ssj_irf(gej, Dict{Symbol,Vector{Float64}}(); order=3)
    @test_throws ArgumentError ssj_irf(gej, Dict{Symbol,Vector{Float64}}();
                                       order=2, fd_step=0.0)

    # A singular clearing Jacobian is reported, not silently inverted.
    dead = SimpleBlock(x -> [0.0 * x[1]]; inputs=[:a], outputs=[:b],
                       ss_inputs=Dict(:a => 1.0), name=:dead)
    @test_throws SingularSystemError ssj_jacobian(combine_blocks(dead);
                                             unknowns=[:a], targets=[:b],
                                             shocks=Symbol[], T_horizon=4,
                                             target_tol=Inf)

    # HetBlock validation
    spec = _HUG_SPEC_M2; ss = _HUG_SS_M2
    @test_throws ArgumentError HetBlock(spec, ss; inputs=[:not_a_price], outputs=[:A])
    @test_throws ArgumentError HetBlock(spec, ss; inputs=[:r], outputs=[:nonsense])
    @test_throws ArgumentError HetBlock(spec, ss; inputs=Symbol[], outputs=[:A])
    @test_throws ArgumentError HetBlock(spec, ss; inputs=[:r], outputs=Symbol[])
end

end # @testset "HA Bayesian Estimation, Huggett & SSJ Blocks"
