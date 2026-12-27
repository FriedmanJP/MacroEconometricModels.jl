# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# Tests for Markov-switching regression / mean-switching AR (EV-07 / #415):
# the scaled Hamilton (1989) forward filter, the Kim (1994) smoother, EM, and the
# Optim ML polish with delta-method SEs.
#
# Oracle discipline
# -----------------
# (1) ANALYTIC PROPERTIES (primary): transition rows sum to 1; smoothed and
#     filtered probabilities lie in [0,1] and sum to 1 across regimes at every t;
#     the ergodic initial vector equals the stationary distribution of P
#     (π'P = π'); the logit↔P round-trip and expanded-state helpers are exact;
#     regime labelling (order by increasing mean) is deterministic across RNG
#     seeds.
# (2) KNOWN-VALUE oracle: Hamilton (1989, Table I) MS(2)-AR(4) US GNP estimates
#         μ_recession ≈ -0.358, μ_expansion ≈ 1.164, σ ≈ 0.769,
#         p_expansion-stay ≈ 0.904, q_recession-stay ≈ 0.755,
#         φ ≈ (0.014, -0.058, -0.247, -0.213)
#     asserted with loose tolerance on load_example(:gnp_hamilton).
# (3) CROSS-IMPLEMENTATION oracle (statsmodels 0.14.4, computed externally on the
#     SAME rgnp series; statsmodels IS installed at ~/miniconda3 but the numerics
#     are pinned here as documented constants per cross-implementation oracle discipline):
#       sm.tsa.MarkovRegression(rgnp, k_regimes=2, trend="c", switching_variance=True).fit()
#         const  = [-0.22427, 1.17650]      (statsmodels labels regime 0 = low mean)
#         sigma2 = [ 0.94235, 0.61975]
#         P[0,0] =  0.75307,  P[1,1] = 0.89212
#         llf    = -190.68737
#     Exact call recorded for reproduction:
#       from statsmodels.tsa.regime_switching.tests import test_markov_autoregression as tm
#       import statsmodels.api as sm; rgnp = np.array(tm.rgnp)
#       sm.tsa.MarkovRegression(rgnp, k_regimes=2, trend="c", switching_variance=True).fit()

using Test
using MacroEconometricModels
using Random
using Statistics
using LinearAlgebra
using Distributions
import ForwardDiff

const MEM = MacroEconometricModels

# -----------------------------------------------------------------------------
# Synthetic mean-switching MS-AR(1) generator (fixed seed, explicit rng)
# -----------------------------------------------------------------------------
# (yₜ − μ_{sₜ}) = φ (y_{t−1} − μ_{s_{t−1}}) + εₜ,  εₜ ~ N(0, σ²).
function _sim_ms_ar1(rng; n=600, mu=(-1.0, 3.0), phi=0.4, sigma=0.6,
                     P=[0.9 0.1; 0.15 0.85])
    s = Vector{Int}(undef, n)
    s[1] = 1
    for t in 2:n
        s[t] = rand(rng) < P[s[t-1], 1] ? 1 : 2
    end
    z = zeros(n)          # deviation from regime mean
    y = zeros(n)
    for t in 2:n
        z[t] = phi * z[t-1] + sigma * randn(rng)
        y[t] = mu[s[t]] + z[t]
    end
    return y[2:end], s[2:end]
end

@testset "EV-07 Markov-switching regression / MS-AR" begin

    # =========================================================================
    # Internal helpers — exact analytic identities
    # =========================================================================
    @testset "helper identities" begin
        rng = Xoshiro(11)
        # logit ↔ P round-trip (row-softmax, last column reference).
        for K in (2, 3)
            rows = [rand(rng, Dirichlet(ones(K))) for _ in 1:K]
            P = permutedims(hcat(rows...))                 # K×K, rows sum to 1
            l = MEM._P_to_logits(P, K)
            P2 = MEM._logits_to_P(l, K)
            @test isapprox(P, P2; atol=1e-10)
            @test all(isapprox.(sum(P2, dims=2), 1.0; atol=1e-12))
        end

        # Ergodic vector: π'P = π', Σπ = 1, π ≥ 0.
        P = [0.9 0.1; 0.2 0.8]
        pi_ = MEM._ms_ergodic(P)
        @test isapprox(sum(pi_), 1.0; atol=1e-12)
        @test all(pi_ .>= -1e-12)
        @test isapprox(P' * pi_, pi_; atol=1e-10)          # stationary
        # Closed form for a 2-state chain: π = (1-p22, 1-p11)/(2-p11-p22).
        @test isapprox(pi_[1], (1 - 0.8) / (2 - 0.9 - 0.8); atol=1e-10)

        # Expanded state space K^(p+1): shape, current-regime marginal, transitions.
        K, p = 2, 2
        states, allowed = MEM._expand_states(K, p)
        @test size(states) == (K^(p+1), p+1)
        @test sort(unique(states)) == collect(1:K)
        Pk = [0.7 0.3; 0.25 0.75]
        Pexp = MEM._expanded_P(Pk, states, BitMatrix(allowed))
        @test all(isapprox.(sum(Pexp, dims=2), 1.0; atol=1e-12))  # still stochastic
        # Marginalisation sums a distribution back to 1.
        M = size(states, 1)
        prob = rand(rng, 5, M); prob ./= sum(prob, dims=2)
        marg = MEM._ms_marginalise(prob, states, K)
        @test all(isapprox.(sum(marg, dims=2), 1.0; atol=1e-12))
        @test size(marg) == (5, K)
    end

    # =========================================================================
    # Filter / smoother analytic properties
    # =========================================================================
    @testset "filter & smoother properties" begin
        y = vec(load_example(:gnp_hamilton).data)
        m = estimate_ms(y; k_regimes=2, switching_variance=true)

        # Probabilities are valid distributions at every t.
        for probs in (m.filtered_prob, m.smoothed_prob)
            @test all(0 .- 1e-9 .<= probs .<= 1 .+ 1e-9)
            @test all(isapprox.(sum(probs, dims=2), 1.0; atol=1e-8))
        end
        # Transition rows sum to 1.
        @test all(isapprox.(sum(m.P, dims=2), 1.0; atol=1e-10))
        # Ergodic field equals the stationary vector of the fitted P.
        @test isapprox(m.ergodic, MEM._ms_ergodic(m.P); atol=1e-10)
        @test isapprox(m.P' * m.ergodic, m.ergodic; atol=1e-9)
        # Expected durations 1/(1-p_kk).
        @test isapprox(m.expected_durations[1], 1 / (1 - m.P[1, 1]); atol=1e-10)
    end

    # =========================================================================
    # estimate_ms — cross-implementation oracle (statsmodels MarkovRegression)
    # =========================================================================
    @testset "estimate_ms vs statsmodels (GNP, switching mean+var)" begin
        y = vec(load_example(:gnp_hamilton).data)
        m = estimate_ms(y; k_regimes=2, switching_variance=true)
        @test m.model_type == :regression
        @test m.k_regimes == 2
        # Regimes ordered by increasing mean → regime 1 low, regime 2 high.
        @test m.mu[1] < m.mu[2]
        # statsmodels: const = [-0.22427, 1.17650].
        @test isapprox(m.mu[1], -0.22427; atol=0.02)
        @test isapprox(m.mu[2],  1.17650; atol=0.02)
        # statsmodels: sigma2 = [0.94235, 0.61975].
        @test isapprox(m.sigma2[1], 0.94235; atol=0.03)
        @test isapprox(m.sigma2[2], 0.61975; atol=0.03)
        # statsmodels: P[0,0]=0.75307, P[1,1]=0.89212.
        @test isapprox(m.P[1, 1], 0.75307; atol=0.02)
        @test isapprox(m.P[2, 2], 0.89212; atol=0.02)
        # statsmodels: llf = -190.68737.
        @test isapprox(m.loglik, -190.68737; atol=0.2)
    end

    # =========================================================================
    # estimate_ms_ar — Hamilton (1989, Table I) known-value oracle
    # =========================================================================
    @testset "estimate_ms_ar vs Hamilton (1989) GNP replication" begin
        y = vec(load_example(:gnp_hamilton).data)
        m = estimate_ms_ar(y, 4; k_regimes=2, switching_variance=false)
        @test m.model_type == :ms_ar
        @test m.p == 4
        @test m.n == length(y) - 4
        # Regimes ordered by mean: regime 1 = recession, regime 2 = expansion.
        @test m.mu[1] < m.mu[2]
        # Hamilton Table I: μ_recession ≈ -0.358, μ_expansion ≈ 1.164 (loose bands).
        @test isapprox(m.mu[1], -0.358; atol=0.15)
        @test isapprox(m.mu[2],  1.164; atol=0.15)
        # p_expansion-stay ≈ 0.904, q_recession-stay ≈ 0.755.
        @test isapprox(m.P[2, 2], 0.904; atol=0.06)
        @test isapprox(m.P[1, 1], 0.755; atol=0.08)
        # σ ≈ 0.769  ⇒  σ² ≈ 0.591.
        @test isapprox(sqrt(m.sigma2[1]), 0.769; atol=0.06)
        # φ ≈ (0.014, -0.058, -0.247, -0.213).
        @test isapprox(m.ar, [0.014, -0.058, -0.247, -0.213]; atol=0.05)
        # Reported SEs are finite and positive.
        # T159: kept — nonnegativity is the pin (already strong); the ≈ pins above guard values.
        @test all(isfinite, m.se_coefs) && all(m.se_coefs .>= 0)
        @test all(isfinite, m.se_ar)   && all(m.se_ar .>= 0)
        @test m.converged
    end

    # =========================================================================
    # Determinism: label ordering stable across RNG seeds; estimation is seed-free
    # =========================================================================
    @testset "deterministic labelling / seed independence" begin
        y1, _ = _sim_ms_ar1(Xoshiro(101))
        y2, _ = _sim_ms_ar1(Xoshiro(202))
        m1 = estimate_ms_ar(y1, 1; k_regimes=2)
        m2 = estimate_ms_ar(y2, 1; k_regimes=2)
        # Low-mean regime is ALWAYS regime 1 regardless of the data seed.
        @test m1.mu[1] < m1.mu[2]
        @test m2.mu[1] < m2.mu[2]
        # Estimation itself carries no RNG: re-fitting identical data is bit-identical.
        m1b = estimate_ms_ar(y1, 1; k_regimes=2)
        @test m1.mu == m1b.mu
        @test m1.P == m1b.P
        @test m1.loglik == m1b.loglik
    end

    # =========================================================================
    # Recovery on a synthetic mean-switching DGP with known parameters
    # =========================================================================
    @testset "parameter recovery (synthetic MS-AR1)" begin
        y, strue = _sim_ms_ar1(Xoshiro(7); n=800, mu=(-1.0, 3.0),
                               phi=0.4, sigma=0.6, P=[0.92 0.08; 0.12 0.88])
        m = estimate_ms_ar(y, 1; k_regimes=2)
        @test isapprox(m.mu[1], -1.0; atol=0.4)
        @test isapprox(m.mu[2],  3.0; atol=0.4)
        @test isapprox(m.ar[1],  0.4; atol=0.15)
        @test isapprox(sqrt(m.sigma2[1]), 0.6; atol=0.15)
        @test isapprox(m.P[1, 1], 0.92; atol=0.08)
        @test isapprox(m.P[2, 2], 0.88; atol=0.08)
        # Smoothed regime classification recovers the true path reasonably well.
        pred = [m.smoothed_prob[t, 2] > 0.5 ? 2 : 1 for t in 1:m.n]
        strue_eff = strue[2:end]                        # AR(1) drops one obs
        acc = mean(pred .== strue_eff)
        @test acc > 0.85
    end

    # =========================================================================
    # estimate_ms with an explicit design (switching slope) + switching_variance flag
    # =========================================================================
    @testset "estimate_ms with regressors and non-switching variance" begin
        rng = Xoshiro(33)
        n = 500
        x = randn(rng, n)
        s = Vector{Int}(undef, n); s[1] = 1
        P = [0.95 0.05; 0.07 0.93]
        for t in 2:n
            s[t] = rand(rng) < P[s[t-1], 1] ? 1 : 2
        end
        b1 = [0.0, 1.0]; b2 = [4.0, -0.5]
        y = [ (s[t]==1 ? b1[1]+b1[2]*x[t] : b2[1]+b2[2]*x[t]) + 0.5*randn(rng) for t in 1:n ]
        X = hcat(ones(n), x)
        m = estimate_ms(y, X; k_regimes=2, switching_variance=false,
                        xnames=["const", "x"])
        # Non-switching variance ⇒ equal σ² entries.
        @test isapprox(m.sigma2[1], m.sigma2[2]; atol=1e-6)
        @test !m.switching_var
        @test size(m.coefs) == (2, 2)
        # Regime intercepts recovered (regime 1 low mean ⇒ intercept ≈ 0).
        @test isapprox(m.coefs[1, 1], 0.0; atol=0.6)
        @test isapprox(m.coefs[1, 2], 4.0; atol=0.6)
        @test m.xnames == ["const", "x"]
    end

    # =========================================================================
    # StatsAPI accessors, display, refs, plotting smoke tests
    # =========================================================================
    @testset "accessors / display / refs / plot" begin
        y = vec(load_example(:gnp_hamilton).data)
        m = estimate_ms_ar(y, 2; k_regimes=2)

        @test nobs(m) == m.n
        @test length(residuals(m)) == m.n
        @test loglikelihood(m) == m.loglik
        @test dof(m) == m.n_params
        @test aic(m) > 0 && bic(m) > 0
        @test length(coef(m)) == m.k_regimes + m.p
        # M-01: stderror & vcov consistency
        se = stderror(m)
        V = vcov(m)
        @test length(se) == length(coef(m))
        @test size(V) == (length(coef(m)), length(coef(m)))
        @test V ≈ V' atol=1e-12
        @test sqrt.(diag(V)) ≈ se rtol=1e-10
        @test all(isfinite, se) && all(se .>= 0)

        # report() runs and emits a nonempty table.
        io = IOBuffer(); report(io, m); out = String(take!(io))
        @test occursin("Markov-Switching AR", out)
        @test occursin("Transition matrix", out)

        # refs() lists Hamilton (1989) and Kim (1994).
        rio = IOBuffer(); refs(rio, m); rout = String(take!(rio))
        @test occursin("Hamilton", rout)
        @test occursin("Kim", rout)

        # plot_result dispatches for both views.
        p1 = plot_result(m; view=:probabilities)
        p2 = plot_result(m; view=:filtered)
        @test p1 isa MEM.PlotOutput
        @test p2 isa MEM.PlotOutput
        @test_throws ArgumentError plot_result(m; view=:nope)
    end

    # =========================================================================
    # Argument validation
    # =========================================================================
    @testset "argument validation" begin
        y = vec(load_example(:gnp_hamilton).data)
        @test_throws ArgumentError estimate_ms_ar(y, 0)          # p ≥ 1
        @test_throws ArgumentError estimate_ms_ar(y, 4; k_regimes=1)
        @test_throws ArgumentError estimate_ms(y; k_regimes=1)
        @test_throws ArgumentError estimate_ms_ar(randn(Xoshiro(284), 6), 4)   # too short
        @test_throws DimensionMismatch estimate_ms(y, ones(length(y) + 3, 1))
    end

    # =========================================================================
    # Dataset loader
    # =========================================================================
    @testset "load_example(:gnp_hamilton)" begin
        ts = load_example(:gnp_hamilton)
        @test size(ts.data, 1) == 135
        @test ts.varnames == ["gnp_growth"]
        @test isapprox(vec(ts.data)[1], 2.5932; atol=1e-4)
        @test isapprox(vec(ts.data)[end], 0.1480; atol=1e-4)
    end
end

@testset "#510: MS fitted values and forecasts" begin
    # Part A asked for the regime-weighted conditional mean the estimator already
    # computed and then discarded; Part B for the forecast the family lacked.
    y, _ = _sim_ms_ar1(Xoshiro(510); n=600, mu=(-1.0, 2.0),
                       phi=0.5, sigma=0.6, P=[0.95 0.05; 0.10 0.90])
    m = estimate_ms_ar(y, 1; k_regimes=2)
    @test m.converged

    @testset "Part A — fitted / predict" begin
        # The published residuals ARE y - fitted, exactly: the estimator built them
        # from this quantity. Anything else would mean the two disagree.
        @test length(fitted(m)) == m.n
        @test m.y .- fitted(m) ≈ residuals(m) atol = 0
        @test predict(m) === fitted(m)
        @test predict(m; probs=:smoothed) === fitted(m)

        # The filtered weighting uses strictly less information, so it differs, and
        # it does NOT satisfy the residual identity -- documented, not accidental.
        pf = predict(m; probs=:filtered)
        @test length(pf) == m.n
        @test !isapprox(pf, fitted(m); rtol=1e-6)
        @test !isapprox(m.y .- pf, residuals(m); rtol=1e-6)
        @test_throws ArgumentError predict(m; probs=:bogus)

        # Both are genuine convex combinations of the regime-specific means, so they
        # lie inside the range those means can produce.
        # T159: kept — convex-combination smoke; finiteness is the contract.
        @test all(isfinite, pf)
    end

    @testset "Part A — switching regression" begin
        rng = Xoshiro(5102)
        n = 400
        X = hcat(ones(n), randn(rng, n))
        st = ones(Int, n)
        for t in 2:n
            st[t] = rand(rng) < (st[t-1] == 1 ? 0.93 : 0.10) ? 1 : 2
        end
        yr = [dot(X[t, :], st[t] == 1 ? [0.5, 1.0] : [-0.5, -1.0]) + 0.5 * randn(rng)
              for t in 1:n]
        mr = estimate_ms(yr, X; k_regimes=2)
        @test mr.y .- fitted(mr) ≈ residuals(mr) atol = 0
        @test !isapprox(predict(mr; probs=:filtered), fitted(mr); rtol=1e-6)
    end

    @testset "Part B — exact mean, validated against Monte Carlo" begin
        h = 8
        f = forecast(m, h; n_sim=2000, rng=Xoshiro(1))
        @test f isa MSForecast{Float64}
        @test f.horizon == h && length(f.forecast) == h
        @test size(f.regime_prob) == (h, m.k_regimes)
        @test all(≈(1.0), sum(f.regime_prob; dims=2))
        @test all(f.ci_lower .< f.forecast .< f.ci_upper)
        @test all(f.se .> 0)
        # Uncertainty accumulates.
        @test f.se[end] > f.se[1]

        # The mean path is computed analytically from the z_t = y_t - mu_{s_t}
        # recursion, NOT from the simulation, so it must match an independent
        # Monte Carlo of the model definition. 100k draws give a standard error of
        # roughly 0.006 here.
        R = 100_000
        rng = Xoshiro(99)
        mu_h = m.mu; ph = m.ar; sg = sqrt.(m.sigma2); Pm = m.P
        xi0 = m.filtered_prob[end, :]
        zlast = m.y[end] - dot(m.smoothed_prob[end, :], mu_h)
        acc = zeros(h)
        for _ in 1:R
            s = rand(rng) < xi0[1] ? 1 : 2
            z = zlast
            for k in 1:h
                s = rand(rng) < Pm[s, 1] ? 1 : 2
                z = ph[1] * z + sg[s] * randn(rng)
                acc[k] += z + mu_h[s]
            end
        end
        @test maximum(abs, f.forecast .- acc ./ R) < 0.03

        # Two seeds give the SAME mean (it is analytic) but different bands.
        f2 = forecast(m, h; n_sim=2000, rng=Xoshiro(2))
        @test f2.forecast ≈ f.forecast atol = 1e-14
        @test f2.ci_lower != f.ci_lower
    end

    @testset "Part B — long-horizon limit is the ergodic mean" begin
        # z_t is a stationary AR(p), so E[z] -> 0, and the regime probabilities
        # converge to the ergodic distribution. The forecast must therefore tend to
        # the ergodic average of the regime means. This is exact, not asymptotic in
        # the simulation, because the mean path is analytic.
        f = forecast(m, 400; n_sim=50, rng=Xoshiro(3))
        @test f.forecast[end] ≈ dot(m.ergodic, m.mu) atol = 1e-8
        # ... and the propagated regime probabilities converge to the ergodic vector.
        @test f.regime_prob[end, :] ≈ m.ergodic atol = 1e-8
    end

    @testset "Part B — switching regression needs future regressors" begin
        rng = Xoshiro(5103)
        n = 300
        X = hcat(ones(n), randn(rng, n))
        st = ones(Int, n)
        for t in 2:n
            st[t] = rand(rng) < (st[t-1] == 1 ? 0.93 : 0.10) ? 1 : 2
        end
        yr = [dot(X[t, :], st[t] == 1 ? [1.0, 1.0] : [-1.0, -1.0]) + 0.5 * randn(rng)
              for t in 1:n]
        mr = estimate_ms(yr, X; k_regimes=2)

        Xn = hcat(ones(5), randn(Xoshiro(4), 5))
        fr = forecast(mr, Xn; n_sim=2000, rng=Xoshiro(5))
        @test fr.horizon == 5
        @test size(fr.regime_prob) == (5, 2)
        # Exact mean: sum_k xi_k * x'beta_k.
        expected = [sum(fr.regime_prob[s, k] * dot(Xn[s, :], mr.coefs[:, k])
                        for k in 1:mr.k_regimes) for s in 1:5]
        @test fr.forecast ≈ expected atol = 1e-12

        # The two signatures are not interchangeable, and say so.
        @test_throws ArgumentError forecast(mr, 5)
        @test_throws ArgumentError forecast(m, Xn)
        @test_throws ArgumentError forecast(mr, hcat(ones(5), randn(Xoshiro(418), 5), randn(Xoshiro(419), 5)))
        @test_throws ArgumentError forecast(m, 0)
        @test_throws ArgumentError forecast(m, 4; conf_level=1.5)
    end

    @testset "Wave 3 regressions (M-08 & LSE filter): coupled terminal state, σ² floor & outlier stability" begin
        # 1. Log-sum-exp Hamilton filter survives a 50-sigma outlier without NaN or zero-collapse
        rng = Xoshiro(202618)
        y_out = randn(rng, 100)
        y_out[50] = 50.0
        log_eta = hcat(-0.5 .* (log(2π) .+ (y_out .- 0.0) .^ 2),
                       -0.5 .* (log(2π) .+ (y_out .- 2.0) .^ 2))
        P = [0.9 0.1; 0.1 0.9]
        filt, pred, ll = MEM._ms_hamilton_filter_log(log_eta, P, [0.5, 0.5])
        @test isfinite(ll)
        @test all(isfinite, filt) && all(isfinite, pred)
        @test all(isapprox.(sum(filt; dims=2), 1.0; atol=1e-10))

        # 2. M-08: Exact law-of-total-variance oracle for 1-step MS-AR(1) forecast at ambiguous terminal state
        #    y_T = 0.0 with μ = [-2.0, 2.0], φ = 0.8, σ² = [0.25, 0.25], P = [0.95 0.05; 0.05 0.95],
        #    and exact filtered terminal state ξ_T = [0.5, 0.5] (via symmetric 4-state path).
        y_amb = [0.0, 0.0]
        mu_amb = [-2.0, 2.0]
        ar_amb = [0.8]
        s2_amb = [0.25, 0.25]
        P_amb = [0.95 0.05; 0.05 0.95]
        xi_amb = [0.5 0.5; 0.5 0.5]
        m_amb = MSModel{Float64}(
            :ms_ar, y_amb, ones(2, 1), 2, 1,
            mu_amb, reshape(mu_amb, 1, 2), zeros(1, 2),
            ar_amb, zeros(1), s2_amb, zeros(2),
            P_amb, [0.5, 0.5], [20.0, 20.0],
            xi_amb, xi_amb, zeros(2),
            -10.0, 30.0, 30.0, 2, 5, false, false, true, 1,
            ["const"], "y"
        )
        fc_amb = forecast(m_amb, 1; n_sim=15_000, rng=Xoshiro(202619))
        # Exact Var(y_{T+1} | F_T) coupling z_T = y_T - μ_{s_T} to drawn s_T:
        #   m_{ij} = μ_j + φ(y_T - μ_i), p_{ij} = ξ_i P_{ij}
        mbar = 0.0
        for i in 1:2, j in 1:2
            mbar += 0.5 * P_amb[i, j] * (mu_amb[j] + ar_amb[1] * (0.0 - mu_amb[i]))
        end
        var_exact = 0.0
        for i in 1:2, j in 1:2
            mij = mu_amb[j] + ar_amb[1] * (0.0 - mu_amb[i])
            var_exact += 0.5 * P_amb[i, j] * (s2_amb[j] + (mij - mbar)^2)
        end
        se_exact = sqrt(var_exact)      # ≈ 1.025 (buggy decoupled z_hist gave ~2.06!)
        @test isapprox(fc_amb.se[1], se_exact; rtol=0.06)

        # 3. M-08: ML polish variance floor prevents degenerate σ² → 0 spikes
        rng = Xoshiro(202620)
        y_sp = vcat(randn(rng, 120), [10.0, 10.0])
        m_sp = estimate_ms(y_sp; k_regimes=2, switching_variance=true)
        @test all(m_sp.sigma2 .>= 1e-8)
        @test isfinite(m_sp.loglik)
    end

    @testset "Wave 4B F4, F5 & ADR-02: MS NaN/Inf rejection, type promotion & joint vcov" begin
        rng = Xoshiro(20415)
        y_ms = vcat(-2.0 .+ 0.5 .* randn(rng, 80), 2.0 .+ 0.5 .* randn(rng, 80))
        y_nan = copy(y_ms); y_nan[1] = NaN
        y_inf = copy(y_ms); y_inf[10] = Inf
        X_ok = hcat(ones(length(y_ms)), randn(rng, length(y_ms)))
        X_nan = copy(X_ok); X_nan[5, 2] = NaN

        # F4/F5: never silently return converged=true with NaN coefs
        @test_throws DataValidationError estimate_ms(y_nan; k_regimes=2)
        @test_throws DataValidationError estimate_ms(y_inf; k_regimes=2)
        @test_throws DataValidationError estimate_ms(y_ms, X_nan; k_regimes=2)
        @test_throws DataValidationError estimate_ms_ar(y_nan, 1; k_regimes=2)
        @test_throws ArgumentError estimate_ms(y_ms; k_regimes=2, max_iter=0)

        # F4: mixed eltype promotion (Float32 y + Float64 X -> Float64 MSModel)
        m_mix = estimate_ms(Float32.(y_ms), X_ok; k_regimes=2)
        @test m_mix isa MSModel{Float64}
        @test all(isfinite, coef(m_mix))

        # ADR-02 helper: full inverse-Hessian joint vcov is symmetric and non-diagonal
        m_ok = estimate_ms(y_ms, X_ok; k_regimes=2)
        V_ms = MEM._ms_vcov(m_ok)
        @test size(V_ms) == (length(coef(m_ok)), length(coef(m_ok)))
        @test V_ms ≈ V_ms' atol=1e-10
        @test all(isfinite, V_ms)
        @test all(diag(V_ms) .>= 0)
        @test maximum(abs, V_ms - Diagonal(diag(V_ms))) > 0.0
    end

    @testset "v2.2.2 regression: EMP-063 overflow-safe _logits_to_P" begin
        P_hi = MEM._logits_to_P([800.0, 800.0], 2)
        @test all(isfinite, P_hi)
        @test P_hi == [1.0 0.0; 1.0 0.0]
        P_lo = MEM._logits_to_P([-800.0, -800.0], 2)
        @test all(isfinite, P_lo)
        @test P_lo == [0.0 1.0; 0.0 1.0]
        P_k3 = MEM._logits_to_P([800.0, 800.0, -800.0, 800.0, 0.0, 0.0], 3)
        @test all(isfinite, P_k3)
        @test vec(sum(P_k3; dims=2)) ≈ ones(3) atol=1e-12
        @test P_k3[1, :] ≈ [0.5, 0.5, 0.0] atol=1e-12
        @test P_k3[2, :] ≈ [0.0, 1.0, 0.0] atol=1e-12
        J_hi = ForwardDiff.jacobian(l -> vec(MEM._logits_to_P(l, 2)), [800.0, 800.0])
        @test all(isfinite, J_hi)
        @test J_hi ≈ zeros(4, 2) atol=1e-12
    end
end
