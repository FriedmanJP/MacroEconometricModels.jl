# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# AUD-W2 (B7, G5) & AUD-W1 (A16): GMM :optimal 2-step updating, :iterated identity start
# & final W(theta_hat), rank-guarded sandwich/J on collinear moments, ParameterTransform
# strict interior guard, and SMM boundary theta0 nudging & zero-Jacobian NaN SEs.

using Test
using MacroEconometricModels
using LinearAlgebra
using Statistics
using Random
using Distributions

const _M = MacroEconometricModels

@testset "AUD-W2 GMM, SMM & ParameterTransform Fixes" begin

    @testset "B7: estimate_gmm(:optimal) is theta0-invariant & :iterated updates final W" begin
        rng = Xoshiro(1109401)
        n = 400
        z1 = randn(rng, n); z2 = randn(rng, n); z3 = randn(rng, n)
        v = randn(rng, n)
        # Heteroskedastic disturbance so W(theta) strongly depends on theta
        u = (0.5 .+ 1.8 .* z1 .^ 2) .* (0.5 .* v .+ sqrt(0.75) .* randn(rng, n))
        x = 0.8 .* z1 .+ 0.6 .* z2 .+ 0.4 .* z3 .+ v
        y = 1.2 .+ 1.7 .* x .+ u
        dat = hcat(y, ones(n), x, ones(n), z1, z2, z3)
        mom_iv(th, d) = d[:, 4:7] .* (d[:, 1] .- d[:, 2:3] * th)

        # :optimal must be invariant to arbitrary theta0 (runs consistent Step 1 first)
        r_opt_0 = estimate_gmm(mom_iv, [0.0, 0.0], dat; weighting=:optimal, hac=false, tol=1e-12)
        r_opt_far = estimate_gmm(mom_iv, [8.0, -7.0], dat; weighting=:optimal, hac=false, tol=1e-12)
        r_2s = estimate_gmm(mom_iv, [0.0, 0.0], dat; weighting=:two_step, hac=false, tol=1e-12)
        @test r_opt_0.weighting.method === :optimal
        @test r_opt_0.theta ≈ r_opt_far.theta atol=1e-5
        @test r_opt_0.vcov ≈ r_opt_far.vcov rtol=1e-4
        @test r_opt_0.theta ≈ r_2s.theta atol=1e-5
        @test r_opt_0.J_stat ≈ r_2s.J_stat rtol=1e-4

        # :iterated starts from consistent Step-1 identity GMM and evaluates final W at theta_hat
        r_it_0 = estimate_gmm(mom_iv, [0.0, 0.0], dat; weighting=:iterated, hac=false, tol=1e-10)
        r_it_far = estimate_gmm(mom_iv, [8.0, -7.0], dat; weighting=:iterated, hac=false, tol=1e-10)
        @test r_it_0.theta ≈ r_it_far.theta atol=1e-5
        W_at_hat = optimal_weighting_matrix(mom_iv, r_it_0.theta, dat; hac=false)
        @test r_it_0.W ≈ W_at_hat rtol=1e-6
    end

    @testset "B7 & G5: rank-deficient GMM uses sandwich SEs, rank-guarded J & n > k guard" begin
        rng = Xoshiro(1109402)
        n = 300
        X = hcat(ones(n), randn(rng, n))
        Z = hcat(X, randn(rng, n))
        y = X * [1.0, -0.5] .+ 0.5 .* randn(rng, n)
        dat = hcat(y, X, Z)
        mom_full(th, d) = d[:, 4:6] .* (d[:, 1] .- d[:, 2:3] * th)
        # Append an exact duplicate collinear moment (rank 3 out of 4 moments)
        mom_dup(th, d) = (M = mom_full(th, d); hcat(M, M[:, 1]))

        r_full = estimate_gmm(mom_full, [0.0, 0.0], dat; weighting=:two_step, hac=false, tol=1e-12)
        r_dup  = estimate_gmm(mom_dup, [0.0, 0.0], dat; weighting=:two_step, hac=false, tol=1e-12)

        # Full sandwich cancels the regularization ridge -> matches 3-moment variance & J(df_eff=1)
        # (Small O(1/n) gap in :two_step arises solely from Stage-1 I_4 double-weighting moment 1.)
        @test r_dup.theta ≈ r_full.theta atol=1e-4
        @test r_dup.vcov ≈ r_full.vcov rtol=1e-2
        @test r_dup.J_stat ≈ r_full.J_stat rtol=1e-2
        @test r_dup.J_pvalue ≈ r_full.J_pvalue atol=1e-2

        # Under :iterated, Stage-1 weighting disappears at the fixed point -> tight agreement
        r_full_it = estimate_gmm(mom_full, [0.0, 0.0], dat; weighting=:iterated, hac=false, tol=1e-12)
        r_dup_it  = estimate_gmm(mom_dup, [0.0, 0.0], dat; weighting=:iterated, hac=false, tol=1e-12)
        @test r_dup_it.theta ≈ r_full_it.theta atol=1e-5
        @test r_dup_it.vcov ≈ r_full_it.vcov rtol=1e-4
        @test r_dup_it.J_stat ≈ r_full_it.J_stat rtol=1e-4

        # Duplicate moment when only 2 independent moments exist for 2 params (eff_rank == n_params)
        mom_just_dup(th, d) = (M = d[:, 2:3] .* (d[:, 1] .- d[:, 2:3] * th); hcat(M, M[:, 1]))
        r_jd = estimate_gmm(mom_just_dup, [0.0, 0.0], dat; weighting=:two_step, hac=false, tol=1e-12)
        @test isnan(r_jd.J_pvalue)
        jt_jd = test_hansen_j(r_jd)
        @test isnan(jt_jd.pvalue) && !jt_jd.reject_05

        # Sample size guard: n_obs <= n_params (for n_obs > 1) throws ArgumentError
        @test_throws ArgumentError estimate_gmm(mom_full, [0.0, 0.0], dat[1:2, :]; weighting=:two_step)
        # Single-observation deterministic DSGE mode (n_obs == 1) remains supported
        # Under W = I_3, min (θ₁ - 2)² + (θ₂ + 1)² + (θ₁ - 1.9)² has exact minimizer [1.95, -1.0]
        mom_1obs(th, _) = reshape([th[1] - 2.0, th[2] + 1.0, (th[1] - 2.0) + 0.1], 1, 3)
        r_1obs = estimate_gmm(mom_1obs, [0.0, 0.0], zeros(1, 1); weighting=:two_step)
        @test r_1obs.theta ≈ [1.95, -1.0] atol=1e-6
        @test isnan(r_1obs.J_pvalue)
    end

    @testset "A16: ParameterTransform strict interior guard & SMM boundary theta0 nudging" begin
        pt_unit = ParameterTransform([0.0], [1.0])
        pt_pos  = ParameterTransform([0.0], [Inf])
        pt_neg  = ParameterTransform([-Inf], [0.0])

        # to_unconstrained enforces strict interior lo < theta < hi and matching length
        @test_throws ArgumentError to_unconstrained(pt_unit, [0.0])
        @test_throws ArgumentError to_unconstrained(pt_unit, [1.0])
        @test_throws ArgumentError to_unconstrained(pt_unit, [-0.1])
        @test_throws ArgumentError to_unconstrained(pt_pos, [0.0])
        @test_throws ArgumentError to_unconstrained(pt_neg, [0.0])
        @test_throws ArgumentError to_unconstrained(pt_unit, [NaN])
        @test_throws DimensionMismatch to_unconstrained(pt_unit, [0.3, 0.4])

        # estimate_smm nudges exact boundary theta0 cleanly into interior and recovers truth
        rng = Xoshiro(1109403)
        dat = reshape(0.65 .+ 0.25 .* randn(rng, 250), :, 1)
        sim_mean(th, T_p, burn; rng=Random.default_rng()) = reshape(th[1] .+ 0.25 .* randn(rng, T_p), :, 1)
        mfn_1(d) = [mean(d[:, 1])]
        cfn_1(d) = d[:, 1:1]

        res_lo = estimate_smm(sim_mean, mfn_1, [0.0], dat;
                              sim_ratio=5, burn=0, weighting=:two_step,
                              contributions_fn=cfn_1, bounds=pt_unit, hac=false, rng=Xoshiro(404))
        @test res_lo.converged
        @test 0.0 < res_lo.theta[1] < 1.0
        @test abs(res_lo.theta[1] - 0.65) < 0.08

        res_hi = estimate_smm(sim_mean, mfn_1, [1.0], dat;
                              sim_ratio=5, burn=0, weighting=:two_step,
                              contributions_fn=cfn_1, bounds=pt_unit, hac=false, rng=Xoshiro(404))
        @test abs(res_hi.theta[1] - res_lo.theta[1]) < 1e-3

        # Strictly out-of-bounds theta0 throws ArgumentError
        @test_throws ArgumentError estimate_smm(sim_mean, mfn_1, [-0.2], dat;
                                                sim_ratio=2, burn=0, bounds=pt_unit, rng=Xoshiro(404))
        @test_throws ArgumentError estimate_gmm((th, d) -> d .- th[1], [-0.2], dat; bounds=pt_unit)
    end

    @testset "A16: estimate_smm zero-Jacobian parameters report NaN SEs (never ridge-fabricated)" begin
        rng = Xoshiro(1109405)
        n = 300
        dat = reshape(1.2 .+ 0.5 .* randn(rng, n), :, 1)
        mfn2(d) = [mean(d[:, 1]), var(d[:, 1]; corrected=false)]
        cfn2(d) = begin
            xc = d[:, 1] .- mean(d[:, 1])
            hcat(d[:, 1], xc .^ 2)
        end

        # Parameter 1 (mu) is identified; parameter 2 does NOT enter the simulator (zero Jacobian column)
        sim_partial(th, T_p, burn; rng=Random.default_rng()) =
            reshape(th[1] .+ 0.5 .* randn(rng, T_p), :, 1)

        # Unbounded case
        res_u = _M._suppress_warnings(() -> estimate_smm(
            sim_partial, mfn2, [0.8, 0.5], dat;
            sim_ratio=5, burn=0, weighting=:two_step, contributions_fn=cfn2,
            hac=false, rng=Xoshiro(406)))
        se_u = stderror(res_u)
        se_mu_true = sqrt((1.0 + 1.0 / 5.0) * var(dat[:, 1]; corrected=false) / n)
        @test isfinite(se_u[1]) && isapprox(se_u[1], se_mu_true; rtol=0.25)
        @test isnan(se_u[2])
        @test isnan(res_u.vcov[2, 2]) && isnan(res_u.vcov[1, 2]) && isnan(res_u.vcov[2, 1])

        # Bounded case: diagonal transform must NOT pollute identified se[1] via 0.0 * NaN
        bounds2 = ParameterTransform([-5.0, 0.0], [5.0, 1.0])
        res_b = _M._suppress_warnings(() -> estimate_smm(
            sim_partial, mfn2, [0.8, 0.5], dat;
            sim_ratio=5, burn=0, weighting=:two_step, contributions_fn=cfn2,
            bounds=bounds2, hac=false, rng=Xoshiro(406)))
        se_b = stderror(res_b)
        @test isfinite(se_b[1]) && isapprox(se_b[1], se_mu_true; rtol=0.25)
        @test isnan(se_b[2])

        # Completely unidentified (all-zero Jacobian): every SE must be NaN
        sim_flat(th, T_p, burn; rng=Random.default_rng()) =
            reshape(1.2 .+ 0.5 .* randn(rng, T_p), :, 1)
        res_zero = _M._suppress_warnings(() -> estimate_smm(
            sim_flat, mfn2, [0.5, 0.5], dat;
            sim_ratio=3, burn=0, weighting=:identity, hac=false, rng=Xoshiro(407)))
        @test all(isnan, stderror(res_zero))
        @test all(isnan, res_zero.vcov)
    end
end
