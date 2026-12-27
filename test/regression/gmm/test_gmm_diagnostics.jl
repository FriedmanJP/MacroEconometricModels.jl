# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using Statistics
using LinearAlgebra
using Random
using Distributions
import StatsAPI

@testset "GMM Diagnostics & Overidentification" begin
    @testset "test_hansen_j" begin
        rng = Random.Xoshiro(500)
        n = 500

        # Overidentified IV
        Z = randn(rng, n, 3)
        eps = randn(rng, n)
        X = Z * [0.5, 0.3, 0.2] + 0.5 * eps
        beta_true = [2.0]
        y = X .* beta_true[1] + eps

        data = hcat(y, X, Z)
        moment_fn(theta, d) = begin
            y_d = d[:, 1]
            X_d = d[:, 2:2]
            Z_d = d[:, 3:5]
            resid = y_d - X_d * theta
            Z_d .* resid
        end

        result = estimate_gmm(moment_fn, [0.0], data; weighting=:two_step)
        jt = MacroEconometricModels.test_hansen_j(result)

        @test jt isa HansenJTestResult
        @test jt.df == 2
        @test jt.statistic >= 0
        @test 0 <= jt.pvalue <= 1
        @test jt.reject_05 isa Bool

        # Just-identified case: J-test not applicable
        moment_fn_ji(theta, d) = begin
            y_d = d[:, 1]
            X_d = d[:, 2:2]
            resid = y_d - X_d * theta
            X_d .* resid
        end
        data_ji = hcat(y, X)
        result_ji = estimate_gmm(moment_fn_ji, [0.0], data_ji; weighting=:identity)
        jt_ji = MacroEconometricModels.test_hansen_j(result_ji)

        @test jt_ji.df == 0
        @test jt_ji.statistic == 0.0
        @test jt_ji.pvalue == 1.0
        @test jt_ji.reject_05 == false
        @test hasproperty(jt_ji, :message)
    end

    @testset "gmm_summary" begin
        rng = Random.Xoshiro(600)
        n = 300

        X = randn(rng, n, 2)
        beta_true = [1.0, -0.5]
        y = X * beta_true + randn(rng, n)
        data = hcat(y, X)

        moment_fn(theta, d) = begin
            y_d = d[:, 1]
            X_d = d[:, 2:3]
            resid = y_d - X_d * theta
            X_d .* resid
        end

        result = estimate_gmm(moment_fn, [0.0, 0.0], data; weighting=:two_step)
        s = MacroEconometricModels.gmm_summary(result)

        @test length(s.theta) == 2
        @test length(s.se) == 2
        @test all(s.se .> 0)
        @test length(s.t_stats) == 2
        @test length(s.p_values) == 2
        @test all(0 .<= s.p_values .<= 1)
        @test s.n_moments == 2
        @test s.n_params == 2
        @test s.n_obs == n
        @test s.weighting == :two_step
        @test s.converged isa Bool
        @test s.j_test isa HansenJTestResult
        @test isnan(s.first_stage_F)
    end

    @testset "is_overidentified and overid_df" begin
        rng = Random.Xoshiro(800)
        n = 200

        X = randn(rng, n, 2)
        y = X * [1.0, 2.0] + randn(rng, n)
        data = hcat(y, X)

        # Just-identified
        moment_fn(theta, d) = begin
            y_d = d[:, 1]
            X_d = d[:, 2:3]
            resid = y_d - X_d * theta
            X_d .* resid
        end

        result = estimate_gmm(moment_fn, [0.0, 0.0], data; weighting=:identity)
        @test !MacroEconometricModels.is_overidentified(result)
        @test MacroEconometricModels.overid_df(result) == 0

        # Overidentified (add extra instrument)
        Z = hcat(X, randn(rng, n))
        data_ov = hcat(y, X, Z)
        moment_fn_ov(theta, d) = begin
            y_d = d[:, 1]
            X_d = d[:, 2:3]
            Z_d = d[:, 4:6]
            resid = y_d - X_d * theta
            Z_d .* resid
        end

        result_ov = estimate_gmm(moment_fn_ov, [0.0, 0.0], data_ov; weighting=:identity)
        @test MacroEconometricModels.is_overidentified(result_ov)
        @test MacroEconometricModels.overid_df(result_ov) == 1
    end

    @testset "J-test direct" begin
        rng = Random.Xoshiro(3203)
        n = 200
        X = hcat(ones(n), randn(rng, n, 3))  # 4 instruments for 3 parameters = overid
        beta_true = [1.0, -0.5, 0.3]
        y = X[:, 1:3] * beta_true + randn(rng, n)
        data = hcat(y, X)

        moment_fn(theta, d) = begin
            y_d = d[:, 1]
            X_d = d[:, 2:5]
            resid = y_d - d[:, 2:4] * theta
            X_d .* resid
        end

        result = estimate_gmm(moment_fn, zeros(3), data; weighting=:two_step)
        j = test_hansen_j(result)
        @test j isa HansenJTestResult
        @test hasproperty(j, :statistic)
        @test hasproperty(j, :pvalue)
        @test j.statistic >= 0
        @test 0 <= j.pvalue <= 1
    end

end

# =============================================================================
# T089 (#188): M-29 identity-weighting J p-value, M-31 numerical_gradient step
# =============================================================================

@testset "T089: GMM identity J p-value + numerical_gradient step kwarg" begin

    @testset "M-29: J p-value invalid under identity weighting" begin
        rng = Random.Xoshiro(18901)
        n = 300
        X = randn(rng, n, 2)
        y = X * [1.0, -0.5] + randn(rng, n)
        Z = hcat(X, randn(rng, n))  # extra instrument -> overidentified
        data = hcat(y, X, Z)

        moment_fn(theta, d) = begin
            y_d = d[:, 1]
            X_d = d[:, 2:3]
            Z_d = d[:, 4:6]
            resid = y_d - X_d * theta
            Z_d .* resid
        end

        r_id = estimate_gmm(moment_fn, zeros(2), data; weighting=:identity)
        @test MacroEconometricModels.is_overidentified(r_id)
        # T159: kept — nonnegativity is the pin (already strong); NaN-pvalue contract below completes it.
        @test r_id.J_stat >= 0 && isfinite(r_id.J_stat)
        @test isnan(r_id.J_pvalue)

        jt = MacroEconometricModels.test_hansen_j(r_id)
        @test isnan(jt.pvalue)
        @test jt.reject_05 == false
        @test hasproperty(jt, :message) && occursin("identity", jt.message)

        io = IOBuffer()
        show(io, r_id)
        out = String(take!(io))
        @test occursin("n/a", out)
        @test occursin("identity weighting", out)

        # Efficient weighting keeps a valid chi-squared p-value
        r_ts = estimate_gmm(moment_fn, zeros(2), data; weighting=:two_step)
        @test 0.0 <= r_ts.J_pvalue <= 1.0
        io2 = IOBuffer()
        show(io2, r_ts)
        @test !occursin("n/a", String(take!(io2)))
    end

    @testset "M-31: numerical_gradient step kwarg" begin
        f(x) = [x[1]^2 + 2x[2], 3x[1] * x[2]]
        x0 = [1.0, 2.0]
        analytic = [2.0 2.0; 6.0 3.0]

        J_default = MacroEconometricModels.numerical_gradient(f, x0)
        @test J_default ≈ analytic atol = 1e-6

        J_step = MacroEconometricModels.numerical_gradient(f, x0; step=1e-5)
        @test J_step ≈ analytic atol = 1e-6
    end

end

# =============================================================================
# DGP-08 (#797): truth arms on the shared dgp_gmm / dgp_var simulators
# =============================================================================

@testset "DGP-08 weighting values on hetero overidentified IV" begin
    # dgp_gmm with heteroskedastic errors: one-step and efficient weights must
    # genuinely differ; iterated must agree with two-step; the optimal matrix
    # must equal the hand-computed Ω⁻¹. Realized: W diff 0.49, iterated≈2step
    # to 1e-6, optimal==hand exactly.
    # Deliberately NO "two-step SE smaller" assertion: the reported SEs estimate
    # different probability limits (sandwich vs efficient-form), and an R=25 MC
    # gives dispersion ratio 1.006 — the efficiency gap is below MC resolution
    # on this design. Comparing their magnitudes would test noise, not theory.
    rng = Random.Xoshiro(42)
    d = dgp_gmm(rng; kind=:iv, beta=[1.0, 0.5], N=1000, hetero=true, overid_k=2)
    data = hcat(d.y, d.X, d.Z)
    moment_fn(theta, dd) = dd[:, 4:6] .* (dd[:, 1] - dd[:, 2:3] * theta)

    r_id = estimate_gmm(moment_fn, [0.0, 0.0], data; weighting=:identity)
    r_ts = estimate_gmm(moment_fn, [0.0, 0.0], data; weighting=:two_step, hac=false)
    r_it = estimate_gmm(moment_fn, [0.0, 0.0], data; weighting=:iterated, hac=false)

    @test r_id.theta ≈ d.beta atol=0.15
    @test r_ts.theta ≈ d.beta atol=0.15
    @test maximum(abs, r_ts.W - Matrix{Float64}(I, 3, 3)) > 0.3
    @test r_it.theta ≈ r_ts.theta atol=1e-3

    G = moment_fn(d.beta, data)
    Gc = G .- mean(G, dims=1)
    W_hand = inv(Symmetric((Gc' * Gc) / size(G, 1)))
    W_opt = MacroEconometricModels.optimal_weighting_matrix(moment_fn, d.beta, data;
                                                            hac=false)
    @test W_opt ≈ W_hand rtol=1e-8
end

@testset "DGP-08 J-test size and power" begin
    # Size: valid design over 40 seeds, rejection rate ≤ 0.15
    # (expected 0.05, se ≈ 0.034 — ~3σ headroom). Power: invalid_k=1 puts the
    # violation on the overidentifying instrument (see dgp_gmm docstring) and
    # must reject at 1% (realized J ≈ 217).
    moment_fn(theta, dd) = dd[:, 4:6] .* (dd[:, 1] - dd[:, 2:3] * theta)
    nreps = 40
    rej = 0
    for s in 1:nreps
        dd = dgp_gmm(Random.Xoshiro(2000 + s); kind=:iv, beta=[1.0, 0.5],
                     N=1000, hetero=true, overid_k=2)
        res = estimate_gmm(moment_fn, [0.0, 0.0], hcat(dd.y, dd.X, dd.Z);
                           weighting=:two_step, hac=false)
        jt = MacroEconometricModels.test_hansen_j(res)
        @test jt.df == 1
        rej += jt.pvalue < 0.05
    end
    @test rej / nreps <= 0.15

    dd_bad = dgp_gmm(Random.Xoshiro(7); kind=:iv, beta=[1.0, 0.5],
                     N=1000, hetero=true, overid_k=2, invalid_k=1)
    jt_bad = MacroEconometricModels.test_hansen_j(estimate_gmm(moment_fn, [0.0, 0.0],
        hcat(dd_bad.y, dd_bad.X, dd_bad.Z); weighting=:two_step, hac=false))
    @test jt_bad.pvalue < 0.01

    # df tracks the instrument count: overid_k=4 → 5 moments − 2 params = 3.
    dd4 = dgp_gmm(Random.Xoshiro(7); kind=:iv, beta=[1.0, 0.5],
                  N=1000, hetero=true, overid_k=4)
    moment_fn5(theta, dd) = dd[:, 4:8] .* (dd[:, 1] - dd[:, 2:3] * theta)
    jt4 = MacroEconometricModels.test_hansen_j(estimate_gmm(moment_fn5, [0.0, 0.0],
        hcat(dd4.y, dd4.X, dd4.Z); weighting=:two_step, hac=false))
    @test jt4.df == 3
end

@testset "DGP-08 LP-GMM IRF recovery on dgp_var" begin
    # The stale Hermitian comment is retired: estimate_lp_gmm works under
    # :two_step (verified — optimal_weighting_matrix returns Matrix). LP-GMM is
    # just-identified (Z = X), so both weightings must agree AND recover the
    # closed-form IRF (realized max dev 0.04 at T=2000; bound 0.1).
    rng = Random.Xoshiro(3)
    A = [0.5 0.1; 0.2 0.4]
    B0 = [1.0 0.0; 0.3 1.0]
    Y = dgp_var(rng; A=A, B0=B0, T=2000).Y
    models = MacroEconometricModels.estimate_lp_gmm(Y, 1, 4; lags=1, weighting=:two_step)
    models_id = MacroEconometricModels.estimate_lp_gmm(Y, 1, 4; lags=1, weighting=:identity)
    IRF = true_var_irf(A, B0, 5)
    @test length(models) == 5
    for h in 0:4
        @test models[h + 1].theta[2] ≈ IRF[h + 1, 1, 1] atol=0.1
        @test models[h + 1].theta[2] ≈ models_id[h + 1].theta[2] atol=1e-3
    end

    # lp_gmm_moments at non-zero θ against a hand-stacked row (k = 2 + 2·1).
    th = [0.1, 0.5, -0.2, 0.3]
    M = MacroEconometricModels.lp_gmm_moments(Y, 1, 2, th, 1)
    @test size(M) == (2000 - 2 - 1, 4)
    x = [1.0, Y[2, 1], Y[1, 1], Y[1, 2]]
    @test vec(M[1, :]) ≈ x .* (Y[4, 1] - dot(x, th))
end

@testset "DGP-08 weak identification design" begin
    # pi1 = 0.07 delivers first-stage F ≈ 3.8 (asserted 2–6). The estimators run
    # without complaint — no first-stage diagnostic is reported anywhere, which
    # is filed as a separate feature (#815).
    # Mean F over 10 seeds: a single weak-IV F is volatile, so the band
    # is asserted on the mean, which concentrates on the design value.
    Fstats = map(9:18) do s
        d = dgp_gmm(Random.Xoshiro(s); kind=:iv, beta=[1.0, 0.5],
                    N=1000, hetero=false, overid_k=2, pi1=0.07)
        x = d.X[:, 2]
        Z = d.Z
        k = size(Z, 2)
        Pz = Z * inv(Symmetric(Z' * Z)) * Z'
        ((dot(x, Pz * x) - dot(x, ones(length(x)))^2 / length(x)) / (k - 1)) /
        ((dot(x, x) - dot(x, Pz * x)) / (length(x) - k))
    end
    @test 2.0 < sum(Fstats) / length(Fstats) < 6.0

    rng = Random.Xoshiro(9)
    dw = dgp_gmm(rng; kind=:iv, beta=[1.0, 0.5], N=1000, hetero=false,
                 overid_k=2, pi1=0.07)
    moment_fn(theta, dd) = dd[:, 4:6] .* (dd[:, 1] - dd[:, 2:3] * theta)
    res = estimate_gmm(moment_fn, [0.0, 0.0], hcat(dw.y, dw.X, dw.Z);
                       weighting=:two_step, hac=false,
                       X=dw.X, Z=dw.Z, endogenous=[2])
    @test res isa MacroEconometricModels.GMMModel
    # T159: kept — the 2SLS-projection ≈ pins below guard theta.
    @test all(isfinite, res.theta)
    x = dw.X[:, 2]
    Z = dw.Z
    k = size(Z, 2)
    Pz = Z * inv(Symmetric(Z' * Z)) * Z'
    hand_F = ((dot(x, Pz * x) - dot(x, ones(length(x)))^2 / length(x)) / (k - 1)) /
             ((dot(x, x) - dot(x, Pz * x)) / (length(x) - k))
    @test res.first_stage_F ≈ hand_F rtol=1e-8
    @test res.first_stage_F < 10          # weak-IV arm is below the Stock–Yogo rule of thumb
    s = gmm_summary(res)
    @test s.first_stage_F == res.first_stage_F
    io = IOBuffer()
    show(io, res)
    shown = String(take!(io))
    @test occursin("1st-stage F", shown)
    @test occursin("Weak instruments", shown)
end

@testset "RPT-02 (#972) GMMModel display header, banner & conf_level" begin
    rng = Random.Xoshiro(97203)
    n = 150
    X = randn(rng, n, 2)
    Z = hcat(X, randn(rng, n))
    y = X * [1.0, -0.5] .+ 0.5 .* randn(rng, n)
    dat = hcat(y, X, Z)
    mom(th, dd) = dd[:, 4:6] .* (dd[:, 1] .- dd[:, 2:3] * th)

    res = estimate_gmm(mom, [0.0, 0.0], dat; weighting=:two_step, hac=false)
    s90 = sprint(show, res)
    @test occursin("Converged", s90) && occursin("Yes", s90)
    @test occursin("Prob > J", s90) && occursin("90% CI Low", s90)
    s95 = sprint(io -> show(io, res; conf_level=0.95))
    @test occursin("95% CI Low", s95) && occursin("95% CI High", s95)

    res_nc = GMMModel{Float64}(
        res.theta, res.vcov, res.n_moments, res.n_params, res.n_obs,
        res.weighting, res.W, res.g_bar, res.J_stat, res.J_pvalue,
        false, 100, NaN,
    )
    s_nc = @test_logs min_level=Test.Logging.Warn sprint(show, res_nc)
    @test occursin("Warning: Convergence not achieved", s_nc)
    @test occursin("No", s_nc)

    for be in (:text, :latex, :html)
        with_display_backend(be) do
            @test !isempty(strip(sprint(show, res)))
        end
    end
end

@testset "Pillar 1: gmm_objective FD gradient & Hessian optimality check" begin
    rng = Xoshiro(8810)
    n = 200
    X = hcat(ones(n), randn(rng, n))
    Z = hcat(X, randn(rng, n))
    y = X * [1.0, -0.5] .+ 0.4 .* randn(rng, n)
    dat = hcat(y, X, Z)
    mom(th, dd) = dd[:, 4:6] .* (dd[:, 1] .- dd[:, 2:3] * th)
    res = estimate_gmm(mom, [0.0, 0.0], dat; weighting=:two_step, hac=false)
    W = res.W
    qfn(th) = gmm_objective(mom, th, dat, W)

    # Central FD gradient vs exact analytical 2 * G' * W * g_bar at interior test point
    th_t = [0.6, -0.1]
    eps_fd = 1e-6
    g_fd = [(qfn(th_t .+ eps_fd .* (1:2 .== j)) - qfn(th_t .- eps_fd .* (1:2 .== j))) / (2 * eps_fd) for j in 1:2]
    M_t = mom(th_t, dat)
    gb_t = vec(mean(M_t; dims=1))
    G_t = -(Z' * X) / n
    g_exact = 2.0 .* (G_t' * W * gb_t)
    @test isapprox(g_fd, g_exact; rtol=1e-7)

    # First-order optimality & PD Hessian at converged solution
    g_opt = [(qfn(res.theta .+ eps_fd .* (1:2 .== j)) - qfn(res.theta .- eps_fd .* (1:2 .== j))) / (2 * eps_fd) for j in 1:2]
    @test maximum(abs, g_opt) < 1e-6
    H_exact = 2.0 .* (G_t' * W * G_t)
    @test minimum(eigvals(Symmetric(H_exact))) > 0.0
end

@testset "EMP-127 & EMP-128: Rank-deficient Hansen J effective df & Int theta0" begin
    rng = Xoshiro(1270)
    n = 200
    z1 = randn(rng, n)
    z2 = randn(rng, n)
    x = 0.7 .* z1 .+ 0.5 .* z2 .+ 0.4 .* randn(rng, n)
    y = 1.5 .* x .+ 0.5 .* randn(rng, n)
    dat = hcat(y, x, z1, z2)
    # 3 moments with rank 2 (m3 == 2 * m1) and 1 parameter => nominal df = 2, effective df = 1
    mom_rd(th, d) = begin
        e = d[:, 1] .- d[:, 2] .* th[1]
        hcat(d[:, 3] .* e, d[:, 4] .* e, 2.0 .* d[:, 3] .* e)
    end
    res_rd = estimate_gmm(mom_rd, [0], dat; weighting=:two_step, hac=false)  # Vector{Int} theta0 (EMP-128)
    @test res_rd.n_moments == 3
    @test res_rd.n_params == 1
    jt = test_hansen_j(res_rd)
    @test jt.df == 1
    @test jt.pvalue ≈ ccdf(Chisq(jt.df), jt.statistic) rtol=1e-10
    @test occursin("Hansen J(1)", sprint(show, res_rd))
end
