# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using LinearAlgebra
using Statistics
using Random
using Distributions
using MacroEconometricModels

@testset "V2X-02 (#1004): Sticky Information Exact MA(∞), CSE Truncation & Estimation" begin
    # =========================================================================
    # 1. Exact FIRE Collapse at λ = 1 (Gensys & Klein < 1e-12)
    # =========================================================================
    @testset "Full-information limit λ = 1 matches gensys and klein (< 1e-12)" begin
        # (a) Mankiw & Reis (2002) at λ = 1.0 collapses to classical dichotomy (y = 0, pi = dm)
        mr_fi = Presets.mankiw_reis_2002(; lambda=1.0, alpha=0.1, rho_m=0.5, sigma_m=0.01)
        sol_si = solve(mr_fi, StickyInfo())
        @test sol_si isa StickyInfoSolution
        @test is_determined(sol_si)

        # Solve directly via FIRE gensys / klein on the same compiled spec
        ss_fi = steady_state(mr_fi)
        spec_fi = MacroEconometricModels._economy_to_compiled_spec(mr_fi, ss_fi)
        sol_g = solve(spec_fi; method=:gensys)
        sol_k = solve(spec_fi; method=:klein)

        irf_si = irf(sol_si, 20)
        irf_g = irf(sol_g, 20)
        irf_k = irf(sol_k, 20)

        for v in ("pi", "y", "dm")
            i_si = findfirst(==(v), irf_si.variables)
            i_g = findfirst(==(v), irf_g.variables)
            i_k = findfirst(==(v), irf_k.variables)
            @test maximum(abs, irf_si.values[:, i_si, 1] .- irf_g.values[:, i_g, 1]) < 1e-12
            @test maximum(abs, irf_si.values[:, i_si, 1] .- irf_k.values[:, i_k, 1]) < 1e-12
        end
        # Classical dichotomy check: output gap strictly zero, inflation equals dm = 0.01 * 0.5^(h-1)
        y_i = findfirst(==("y"), irf_si.variables)
        pi_i = findfirst(==("pi"), irf_si.variables)
        @test maximum(abs, irf_si.values[:, y_i, 1]) < 1e-12
        @test irf_si.values[1, pi_i, 1] ≈ 0.01 atol=1e-12
        @test irf_si.values[2, pi_i, 1] ≈ 0.005 atol=1e-12

        # (b) Multi-cohort Mankiw & Reis (2007) at λ_p = λ_w = λ_c = 1.0 matches FIRE (< 1e-12)
        mr07_fi = Presets.mankiw_reis_2007(; lambda_p=1.0, lambda_w=1.0, lambda_c=1.0)
        sol_07_si = solve(mr07_fi, StickyInfo())
        sol_07_g = solve(MacroEconometricModels._economy_to_compiled_spec(mr07_fi, steady_state(mr07_fi)); method=:gensys)
        irf_07_si = irf(sol_07_si, 20)
        irf_07_g = irf(sol_07_g, 20)
        for v in ("y", "c", "pi", "w", "r_nom")
            i1 = findfirst(==(v), irf_07_si.variables)
            i2 = findfirst(==(v), irf_07_g.variables)
            @test maximum(abs, irf_07_si.values[:, i1, :] .- irf_07_g.values[:, i2, :]) < 1e-12
        end
    end

    # =========================================================================
    # 2. Hump-Shaped Delayed Responses: Mankiw-Reis (2002, 2007) & Trabandt (2007)
    # =========================================================================
    @testset "Presets.mankiw_reis_2002, mankiw_reis_2007 & trabandt_2007 hump-shaped IRFs" begin
        # (a) Mankiw & Reis (2002): delayed hump-shaped inflation & real output response to monetary shock
        mr02 = Presets.mankiw_reis_2002(; lambda=0.25, alpha=0.1, rho_m=0.5, sigma_m=0.01)
        sol02 = solve(mr02)
        @test sol02 isa StickyInfoSolution
        @test is_determined(sol02)

        irf02 = irf(sol02, 30)
        pi_idx = findfirst(==("pi"), irf02.variables)
        y_idx = findfirst(==("y"), irf02.variables)
        pi_path = irf02.values[:, pi_idx, 1]
        y_path = irf02.values[:, y_idx, 1]

        # Classic Mankiw-Reis (2002) signature: inflation peaks strictly after impact (quarters 3-10),
        # not immediately on impact; output rises persistently and peaks after impact too.
        peak_pi = argmax(pi_path)
        peak_y = argmax(y_path)
        @test peak_pi >= 3 && peak_pi <= 12
        @test pi_path[peak_pi] > pi_path[1]
        @test y_path[1] > 0.0
        @test peak_y >= 2 && peak_y <= 10
        # Long-run neutrality: output returns toward 0
        @test abs(y_path[end]) < 0.05 * y_path[peak_y]

        # FEVD, autocovariance, simulate, to_abcd, to_state_space, report
        fv02 = fevd(sol02, 20)
        @test size(fv02.proportions) == (3, 1, 20)
        @test all(isapprox.(fv02.proportions[:, 1, 20], 1.0; atol=1e-12))

        acov = autocovariance(sol02; max_lag=10)
        @test size(acov) == (3, 3, 11)
        @test all(isfinite, acov)
        @test acov[pi_idx, pi_idx, 1] > 0.0
        @test acov[y_idx, y_idx, 1] > 0.0
        # Positive lag-1 inflation persistence under sticky information
        @test acov[pi_idx, pi_idx, 2] / acov[pi_idx, pi_idx, 1] > 0.5

        rng = Random.Xoshiro(1004)
        sim02 = simulate(sol02, 400; burnin=100, rng=rng)
        @test size(sim02) == (400, 3)
        @test all(isfinite, sim02)

        abcd02 = to_abcd(sol02)
        @test abcd02 isa ABCDSystem
        ssm02 = to_state_space(sol02)
        @test ssm02 isa StateSpaceModel

        io = IOBuffer()
        report(io, sol02)
        srep = String(take!(io))
        @test occursin("Sticky-Information Exact MA", srep)
        @test occursin("firms", srep)

        # (b) Mankiw & Reis (2007) 3-sector pervasive sticky info
        mr07 = Presets.mankiw_reis_2007(; lambda_p=0.25, lambda_w=0.25, lambda_c=0.25)
        sol07 = solve(mr07)
        @test sol07 isa StickyInfoSolution
        @test is_determined(sol07)
        @test length(sol07.lambdas) == 3
        irf07 = irf(sol07, 25)
        mp_sh = findfirst(==("eps_m"), irf07.shocks)
        pi07_idx = findfirst(==("pi"), irf07.variables)
        y07_idx = findfirst(==("y"), irf07.variables)
        # Contractionary monetary tightening lowers output & inflation with delayed trough
        pi07_path = irf07.values[:, pi07_idx, mp_sh]
        y07_path = irf07.values[:, y07_idx, mp_sh]
        @test minimum(y07_path) < 0.0
        @test minimum(pi07_path) < 0.0
        @test argmin(pi07_path) >= 2

        # (c) Trabandt (2007) NK sticky-information DSGE
        tr07 = Presets.trabandt_2007(; lambda_p=0.25)
        sol_tr = solve(tr07)
        @test sol_tr isa StickyInfoSolution
        @test is_determined(sol_tr)
        irf_tr = irf(sol_tr, 25)
        mp_tr = findfirst(==("eps_m"), irf_tr.shocks)
        pi_tr = irf_tr.values[:, findfirst(==("pi"), irf_tr.variables), mp_tr]
        y_tr = irf_tr.values[:, findfirst(==("y"), irf_tr.variables), mp_tr]
        @test minimum(y_tr) < 0.0
        @test minimum(pi_tr) < 0.0
        @test argmin(pi_tr) >= 2
    end

    # =========================================================================
    # 3. CSE-Deduplicated O(J) Truncation Convergence & Nonlinear Perturbation
    # =========================================================================
    @testset "CSE O(J) finite truncation matches exact MA(∞) monotonically (< 1e-8 at J=60)" begin
        mr02 = Presets.mankiw_reis_2002(; lambda=0.25, alpha=0.1, rho_m=0.5, sigma_m=0.01)
        sol_exact = solve(mr02, StickyInfo(; max_lag=300))
        irf_exact = irf(sol_exact, 25)

        errs = Float64[]
        aux_counts = Int[]
        for J in (10, 20, 40, 60)
            econ_tr = MacroEconometricModels.lower_sticky_truncation(mr02; trunc=J)
            ce_tr = compile(econ_tr)
            # Verify O(J) scaling (strictly linear in J, zero deep lags!)
            @test ce_tr.max_lag <= 1
            @test ce_tr.max_lead <= 1
            push!(aux_counts, length(ce_tr.endog))

            sol_tr = solve(econ_tr; method=:gensys)
            @test is_determined(sol_tr)
            irf_tr = irf(sol_tr, 25)

            max_err = 0.0
            for v in ("pi", "y", "dm")
                i1 = findfirst(==(v), irf_exact.variables)
                i2 = findfirst(==(v), irf_tr.variables)
                max_err = max(max_err, maximum(abs, irf_exact.values[:, i1, 1] .- irf_tr.values[:, i2, 1]))
            end
            push!(errs, max_err)
        end

        # Strictly monotone convergence & < 1e-8 by J = 60
        @test errs[2] < errs[1]
        @test errs[3] < errs[2]
        @test errs[4] < errs[3]
        @test errs[4] < 1e-8

        # Verify O(J) auxiliary scaling (Δn / ΔJ == 2, not O(J^2))
        @test (aux_counts[3] - aux_counts[2]) == 2 * (40 - 20)

        # Verify CSE sharing across two cohorts referencing the identical expression X
        m_cse = @model DualCohortCSE begin
            @parameters begin
                lam1 = 0.25
                lam2 = 0.50
                rho_x = 0.8
                sig_x = 0.01
            end
            @variables x, y1, y2
            @shocks begin
                eps_x ~ Normal(0, sig_x)
            end
            @information begin
                :c1 => StickyInformation(lam1)
                :c2 => StickyInformation(lam2)
            end
            @equations begin
                :x_law => x[t] = rho_x * x[t - 1] + eps_x[t]
                :y1_eq => y1[t] = 𝔼[x[t] | :c1]
                :y2_eq => y2[t] = 𝔼[x[t] | :c2]
            end
            @steady_state begin
                x = 0.0; y1 = 0.0; y2 = 0.0
            end
        end
        J_cse = 12
        m_cse_tr = MacroEconometricModels.lower_sticky_truncation(m_cse; trunc=J_cse)
        ce_cse = compile(m_cse_tr)
        # 3 original + 1 shared forward chain (J_cse) + 2 accumulators (2*J_cse) = 3 + 3*J_cse (NOT 3 + 4*J_cse!)
        @test length(ce_cse.endog) == 3 + 3 * J_cse
        # Order-2 nonlinear perturbation & perfect foresight work directly on truncated economy
        sol_o2 = solve(m_cse_tr; order=2)
        @test is_determined(sol_o2)
        pf_tr = transition(m_cse_tr, vcat([0.01], zeros(19)))
        @test pf_tr.converged
    end

    # =========================================================================
    # 4. EstimationProblem: Time-Domain MA Kalman & Frequency-Domain Whittle
    # =========================================================================
    @testset "EstimationProblem recovers λ under Kalman and Whittle (skipping SS solves)" begin
        true_lam = 0.30
        mr_true = Presets.mankiw_reis_2002(; lambda=true_lam, alpha=0.1, rho_m=0.5, sigma_m=0.01)
        sol_true = solve(mr_true, StickyInfo())

        rng = Random.Xoshiro(2026)
        T_obs = 240
        sim = simulate(sol_true, T_obs; burnin=150, rng=rng)
        # Observed 2×T_obs matrix for (:pi, :y) with small measurement noise
        Y_obs = Matrix{Float64}(sim[:, [1, 2]]') .+ 0.0005 .* randn(rng, 2, T_obs)

        obs_m = ObservationModel(
            [:pi, :y];
            measurement_error=[0.0005, 0.0005],
        )
        prior_lam = PriorSpec([:lambda => Beta(3.0, 7.0)])

        # (a) Time-domain MA state-space Kalman estimation
        ep_kalman = EstimationProblem(
            mr_true, obs_m, Y_obs;
            priors=prior_lam,
            solver=StickyInfo(; max_lag=120, state_trunc=35, likelihood=:kalman),
            theta0=[0.45],
            param_names=[:lambda],
        )
        @test isempty(ep_kalman.partition.ss_idx)
        @test ep_kalman.partition.dyn_idx == [1]

        pl_k = PartitionedLikelihood(ep_kalman)
        ll_true_k = pl_k([0.30])
        ll_wrong_k = pl_k([0.85])
        @test isfinite(ll_true_k) && isfinite(ll_wrong_k)
        @test ll_true_k > ll_wrong_k
        # Steady state solved at most once across multiple λ evaluations!
        @test pl_k.ss_solves[] <= 1

        res_k = estimate(ep_kalman, MLE(; optimizer=:nelder_mead, max_iter=80))
        @test abs(res_k.mode[1] - true_lam) < 0.12

        # (b) Frequency-domain Whittle likelihood estimation
        ep_whittle = EstimationProblem(
            mr_true, obs_m, Y_obs;
            priors=prior_lam,
            solver=StickyInfo(; max_lag=120, state_trunc=35, likelihood=:whittle),
            theta0=[0.45],
            param_names=[:lambda],
        )
        pl_w = PartitionedLikelihood(ep_whittle)
        ll_true_w = pl_w([0.30])
        ll_wrong_w = pl_w([0.85])
        @test isfinite(ll_true_w) && isfinite(ll_wrong_w)
        @test ll_true_w > ll_wrong_w
        @test pl_w.ss_solves[] <= 1

        res_w = estimate(ep_whittle, MLE(; optimizer=:nelder_mead, max_iter=80))
        @test abs(res_w.mode[1] - true_lam) < 0.12
    end
end
