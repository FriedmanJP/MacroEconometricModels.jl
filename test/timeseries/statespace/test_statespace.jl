# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# Tests for the public state-space module (EV-37, #445).
#
# Oracle layers:
#   (1) PUBLISHED known-value — Durbin & Koopman (2012), Time Series Analysis by State
#       Space Methods, 2nd ed., §2: the Nile local-level MLE recovers
#       σ̂²_ε ≈ 15099 and σ̂²_η ≈ 1469.1. Asserted at ~2% relative tolerance.
#   (2) LIVE cross-implementation — statsmodels UnobservedComponents(nile,'local level')
#       run in this environment (miniconda python3, statsmodels installed). Exact call:
#         mod = sm.tsa.UnobservedComponents(nile, 'local level'); res = mod.fit(disp=False)
#       gave params (sigma2.irregular, sigma2.level) = (15078.01, 1478.81),
#       filtered_state[0:3] = [1103.363, 1132.813, 1067.949],
#       filtered_state[-1] = 798.085. Both statsmodels and this module use large-κ
#       approximate-diffuse initialization (κ≈1e6), so the filtered path matches;
#       the log-likelihood is NOT compared (statsmodels drops the diffuse obs from
#       the likelihood, whereas the κI prior keeps a -½log κ offset here).
#   (3) ANALYTIC — P_smooth ≤ P_filt elementwise on the diagonal; standardized
#       one-step residuals pass a Ljung–Box check on well-specified data;
#       estimate_tvp_reg recovers a known time-varying slope on a fixed-seed
#       random-walk-coefficient DGP.

using Test, MacroEconometricModels, Random, LinearAlgebra, Statistics, Distributions

@testset "State-Space Module (EV-37)" begin

    # ------------------------------------------------------------------
    # Nile local level — published + live cross-impl oracles
    # ------------------------------------------------------------------
    @testset "Nile local level (Durbin–Koopman 2012 + statsmodels)" begin
        nile = load_example(:nile)
        m = estimate_local_level(nile)

        @test m isa StateSpaceModel
        @test MacroEconometricModels.isfitted(m)
        @test m.method === :mle
        @test m.T_obs == 100
        @test m.n_state == 1
        @test length(m.theta) == 2

        σ2_ε, σ2_η = m.theta
        # (1) Published Durbin–Koopman (2012, §2) MLE variances, ~2% rel-tol.
        @test isapprox(σ2_ε, 15099.0; rtol=0.02)
        @test isapprox(σ2_η, 1469.1;  rtol=0.02)

        # (2) Live statsmodels filtered-state path (a_{t|t}), κ≈1e6 approx-diffuse.
        @test isapprox(m.filtered_state[1, 1], 1103.363; rtol=1e-3)
        @test isapprox(m.filtered_state[2, 1], 1132.813; rtol=1e-3)
        @test isapprox(m.filtered_state[3, 1], 1067.949; rtol=2e-3)
        @test isapprox(m.filtered_state[end, 1], 798.085; rtol=1e-3)

        # (3) Analytic: smoothed variance ≤ filtered variance on the diagonal.
        @test all(m.smoothed_cov[1, 1, t] <= m.filtered_cov[1, 1, t] + 1e-6
                  for t in 1:m.T_obs)

        # Standardized one-step residuals ~ white noise (well-specified model).
        r = vec(m.std_residuals); r = r[.!isnan.(r)]
        lb = test_ljung_box(r; lags=10)
        @test lb.pvalue > 0.05
        # Standardized residuals have ~unit variance (drop the diffuse first obs).
        @test isapprox(std(r[2:end]), 1.0; atol=0.15)
    end

    # ------------------------------------------------------------------
    # Vector input + estimate_local_linear_trend
    # ------------------------------------------------------------------
    @testset "estimate_local_linear_trend + vector input" begin
        nile = load_example(:nile)
        y = vec(nile.data)
        m = estimate_local_linear_trend(y)
        @test m isa StateSpaceModel
        @test m.n_state == 2
        @test length(m.theta) == 3
        @test all(m.theta .>= 0)                     # variances non-negative
        @test all(m.smoothed_cov[1, 1, t] <= m.filtered_cov[1, 1, t] + 1e-6
                  for t in 1:m.T_obs)
        @test m.loglik < 0  # T159: Gaussian state-space ll (seed-fixed; verified by green run)
    end

    # ------------------------------------------------------------------
    # TVP regression — recover a known random-walk slope (analytic oracle)
    # ------------------------------------------------------------------
    @testset "estimate_tvp_reg random-walk-slope recovery" begin
        rng = Xoshiro(20240717)
        T = 300
        x = randn(rng, T)
        beta = zeros(T); beta[1] = 1.0
        for t in 2:T
            beta[t] = beta[t-1] + 0.03 * randn(rng)
        end
        alpha = 0.5
        y = alpha .+ beta .* x .+ 0.2 .* randn(rng, T)

        m = estimate_tvp_reg(y, reshape(x, :, 1))
        @test m isa StateSpaceModel
        @test m.n_state == 2                          # intercept + slope
        @test size(m.smoothed_state) == (T, 2)

        bhat = m.smoothed_state[:, 2]                 # slope path (col 2)
        ahat = m.smoothed_state[:, 1]                 # intercept path (col 1)
        @test cor(bhat, beta) > 0.9                   # recovers the time-varying slope
        @test sqrt(mean((bhat .- beta) .^ 2)) < 0.15
        @test isapprox(mean(ahat), alpha; atol=0.1)   # fixed intercept recovered

        # σ̂²_ε near the true irregular variance (0.2² = 0.04).
        @test isapprox(m.theta[1], 0.04; rtol=0.5)

        # Well-specified: standardized residuals pass Ljung–Box.
        r = vec(m.std_residuals); r = r[.!isnan.(r)]
        @test test_ljung_box(r; lags=10).pvalue > 0.05
    end

    # ------------------------------------------------------------------
    # Fixed-matrix constructor + filter path == parametric fit at same θ
    # ------------------------------------------------------------------
    @testset "fixed-matrix spec + estimate_statespace(y, ss)" begin
        nile = load_example(:nile)
        y = vec(nile.data)
        ll = estimate_local_level(y)                            # get MLE variances

        spec = StateSpaceModel(reshape([1.0], 1, 1), reshape([ll.theta[1]], 1, 1),
                               reshape([1.0], 1, 1), reshape([ll.theta[2]], 1, 1))
        @test spec isa StateSpaceModel
        @test spec.method === :spec
        @test !MacroEconometricModels.isfitted(spec)

        f = estimate_statespace(y, spec)
        @test f.method === :filter
        @test MacroEconometricModels.isfitted(f)
        # Same system + data ⇒ identical log-likelihood and filtered states as the fit.
        @test isapprox(f.loglik, ll.loglik; rtol=1e-10)
        @test isapprox(f.filtered_state, ll.filtered_state; rtol=1e-8)
    end

    # ------------------------------------------------------------------
    # Generic parametric estimate_statespace with a user builder (AR(1) obs)
    # ------------------------------------------------------------------
    @testset "generic estimate_statespace user builder" begin
        # Stationary AR(1) in the state, observed with noise:
        #   αₜ = φ αₜ₋₁ + ηₜ,  yₜ = αₜ + εₜ.  θ = [φ, log σ²_η, log σ²_ε].
        rng = Xoshiro(7)
        T = 400
        φ = 0.7; ση = 1.0; σε = 0.5
        α = zeros(T)
        for t in 2:T
            α[t] = φ * α[t-1] + ση * randn(rng)
        end
        y = α .+ σε .* randn(rng, T)
        # tanh maps ℝ → (-1,1) smoothly, keeping the AR(1) state stationary with a
        # well-behaved gradient (a raw clamp would flatten the objective at ±0.99).
        build = θ -> (Z=reshape([1.0], 1, 1), H=reshape([exp(θ[3])], 1, 1),
                      T=reshape([tanh(θ[1])], 1, 1),
                      Q=reshape([exp(θ[2])], 1, 1))
        m = estimate_statespace(y, build, [0.3, 0.0, 0.0];
                                param_names=["atanh(φ)", "logσ²_η", "logσ²_ε"])
        @test m isa StateSpaceModel
        @test isapprox(tanh(m.theta[1]), φ; atol=0.15)   # φ recovered
        @test m.loglik < 0  # T159: Gaussian ll (seed-fixed; verified by green run)
    end

    # ------------------------------------------------------------------
    # Forecast — state recursion + variance accumulation
    # ------------------------------------------------------------------
    @testset "forecast" begin
        nile = load_example(:nile)
        m = estimate_local_level(nile)
        h = 6
        fc = forecast(m, h)
        @test fc isa StateSpaceForecast{Float64}
        @test fc isa AbstractForecastResult{Float64}
        @test size(fc.mean) == (h, 1)
        @test size(fc.se) == (h, 1)
        @test size(fc.ci_lower) == (h, 1) && size(fc.ci_upper) == (h, 1)
        @test all(fc.ci_lower .< fc.mean .< fc.ci_upper)
        @test point_forecast(fc) === fc.mean
        @test has_uncertainty(fc)
        @test !isempty(sprint(show, fc))
        # Local level: flat point forecast at the last filtered level.
        @test all(isapprox.(fc.mean[:, 1], m.filtered_state[end, 1]; rtol=1e-6))
        # Predictive SE strictly increasing with horizon (variance accumulates).
        @test issorted(fc.se[:, 1])
        @test fc.se[end, 1] > fc.se[1, 1]
        @test_throws ArgumentError forecast(m, 0)
    end

    # ------------------------------------------------------------------
    # Display: report / refs / show run without error
    # ------------------------------------------------------------------
    @testset "report / refs / show" begin
        nile = load_example(:nile)
        m = estimate_local_level(nile)
        io = IOBuffer()
        report(io, m)
        s = String(take!(io))
        @test occursin("State-Space Model", s)
        @test occursin("σ²_ε", s)
        @test occursin("Log-likelihood", s)

        io2 = IOBuffer(); refs(io2, m)
        @test occursin("Durbin", String(take!(io2)))

        io3 = IOBuffer(); show(io3, m)
        @test occursin("StateSpaceModel", String(take!(io3)))

        # Unfitted spec renders too.
        spec = StateSpaceModel(reshape([1.0], 1, 1), reshape([1.0], 1, 1),
                               reshape([1.0], 1, 1), reshape([1.0], 1, 1))
        io4 = IOBuffer(); report(io4, spec)
        @test occursin("unfitted", String(take!(io4)))

        # plot_result renders a PlotOutput.
        p = plot_result(m)
        @test p isa MacroEconometricModels.PlotOutput
        @test_throws ArgumentError plot_result(spec)   # unfitted → error
    end

    # ------------------------------------------------------------------
    # Constructor validation
    # ------------------------------------------------------------------
    @testset "constructor argument checks" begin
        Z = reshape([1.0], 1, 1); H = reshape([1.0], 1, 1)
        Tt = reshape([1.0], 1, 1); Q = reshape([1.0], 1, 1)
        @test_throws ArgumentError StateSpaceModel(Z, reshape([1.0,1.0], 2, 1), Tt, Q)  # bad H
        @test_throws ArgumentError StateSpaceModel(Z, H, Tt, Q; d=[0.0, 0.0])           # bad d length
        # Builder missing a required field.
        @test_throws ArgumentError StateSpaceModel(θ -> (Z=Z, H=H, T=Tt), [0.0])
    end

    @testset "#512: a1/P1 must be supplied together" begin
        Z = reshape([1.0], 1, 1); H = reshape([1.0], 1, 1)
        Tt = reshape([1.0], 1, 1); Q = reshape([0.5], 1, 1)

        # Half-specified initialization used to be SILENTLY discarded, returning a
        # different model from the one written -- and the quieter one, so nothing
        # signalled the loss. It is now an error on both halves.
        @test_throws ArgumentError StateSpaceModel(Z, H, Tt, Q; a1=[999.0])
        @test_throws ArgumentError StateSpaceModel(Z, H, Tt, Q; P1=reshape([1.0], 1, 1))
        err = try
            StateSpaceModel(Z, H, Tt, Q; a1=[999.0]); nothing
        catch e
            sprint(showerror, e)
        end
        @test occursin("must be supplied together", err)
        @test occursin("a1 without P1", err)

        # Both, or neither, still work.
        m_both = StateSpaceModel(Z, H, Tt, Q; a1=[999.0], P1=reshape([1.0], 1, 1))
        @test m_both.a1 == [999.0]
        @test m_both.init_mode === :explicit
        m_none = StateSpaceModel(Z, H, Tt, Q)
        @test m_none.a1 == [0.0]
        @test m_none.init_mode === :kappa

        # ... and the two really are different models. The issue measured three
        # orders of magnitude between them, which is why silently dropping a1
        # mattered: the user who omitted P1 got the more plausible-looking number.
        y = reshape(cumsum(randn(Xoshiro(512), 150)), :, 1)
        ll_none = estimate_statespace(y, m_none).loglik
        ll_both = estimate_statespace(y, m_both).loglik
        @test ll_none > ll_both + 1000

        # Dimension guards on the explicit path.
        @test_throws ArgumentError StateSpaceModel(Z, H, Tt, Q; a1=[1.0, 2.0],
                                                   P1=reshape([1.0], 1, 1))
        @test_throws ArgumentError StateSpaceModel(Z, H, Tt, Q; a1=[1.0], P1=ones(2, 2))

        # The NamedTuple entry point routes through the same constructor.
        @test_throws ArgumentError StateSpaceModel(θ -> (Z=Z, H=H, T=Tt, Q=Q,
                                                         a1=[1.0]), [0.0])
    end

    # ------------------------------------------------------------------
    # Diffuse-prior MLE recovers stationary state dynamics (DGP-06 #795)
    # ------------------------------------------------------------------
    @testset "diffuse init MLE recovers AR(1) state dynamics" begin
        # Same DGP shape as the :kappa recovery testset above, fit under the
        # exact-diffuse prior instead. Both priors must recover φ; they need
        # not agree exactly (different P1 ⇒ slightly different surfaces).
        rng = Xoshiro(71)
        T = 400
        φ = 0.7; ση = 1.0; σε = 0.5
        α = zeros(T)
        for t in 2:T
            α[t] = φ * α[t-1] + ση * randn(rng)
        end
        y = α .+ σε .* randn(rng, T)
        build = θ -> (Z=reshape([1.0], 1, 1), H=reshape([exp(θ[3])], 1, 1),
                      T=reshape([tanh(θ[1])], 1, 1),
                      Q=reshape([exp(θ[2])], 1, 1))
        m = estimate_statespace(y, build, [0.3, 0.0, 0.0];
                                param_names=["atanh(φ)", "logσ²_η", "logσ²_ε"],
                                init_mode=:diffuse)
        @test m isa StateSpaceModel
        @test m.init_mode === :diffuse
        @test isapprox(tanh(m.theta[1]), φ; atol=0.15)   # φ recovered
        @test m.loglik < 0  # T159: Gaussian ll under diffuse init (seed-fixed; verified by green run)
    end

    # ------------------------------------------------------------------
    # local_linear_trend recovers a known drift (DGP-06 #795)
    # ------------------------------------------------------------------
    @testset "local_linear_trend drift recovery" begin
        # Random-walk slope around a constant drift δ, RW level, noisy obs.
        # The MLE may reallocate variance across states (representation is not
        # unique), so assert on the smoothed drift and level path, not θ.
        # The drift target is the REALIZED path mean(ν), not δ: a RW slope
        # with sd 0.01/step wanders O(0.1) from δ over T=300 (seed 72 realizes
        # mean(ν) = 0.326), and the smoother correctly tracks the path.
        rng = Xoshiro(72)
        T = 300
        δ = 0.1
        ν = fill(δ, T)
        μ = zeros(T)
        for t in 2:T
            ν[t] = ν[t-1] + 0.01 * randn(rng)
            μ[t] = μ[t-1] + ν[t-1] + 0.1 * randn(rng)
        end
        y = μ .+ 0.5 .* randn(rng, T)
        m = estimate_local_linear_trend(y)
        @test m isa StateSpaceModel
        @test isapprox(mean(m.smoothed_state[:, 2]), mean(ν); atol=0.05)
        @test sqrt(mean((m.smoothed_state[:, 1] .- μ) .^ 2)) < 0.8
    end

    @testset "#512: init_mode docstrings match the signatures" begin
        # Six public signatures documented `init_mode=:diffuse` while defaulting to
        # `:kappa`. Lock the actual default so the docstrings cannot drift back.
        Z = reshape([1.0], 1, 1); H = reshape([1.0], 1, 1)
        Tt = reshape([1.0], 1, 1); Q = reshape([0.5], 1, 1)
        y = cumsum(randn(Xoshiro(5122), 80))
        @test StateSpaceModel(Z, H, Tt, Q).init_mode === :kappa
        @test estimate_local_level(y).init_mode === :kappa
        @test estimate_local_linear_trend(y).init_mode === :kappa
        X_tvp = randn(Xoshiro(3), 80, 1)
        @test estimate_tvp_reg(y, X_tvp).init_mode === :kappa
        # :diffuse remains reachable and is a genuinely different initialization on a
        # model with a stationary direction (it warns about the nonstationary one).
        @test StateSpaceModel(Z, H, Tt, Q; init_mode=:diffuse).init_mode === :diffuse
        Ts = reshape([0.5], 1, 1)
        @test StateSpaceModel(Z, H, Ts, Q; init_mode=:diffuse).P1 !=
              StateSpaceModel(Z, H, Ts, Q; init_mode=:kappa).P1
    end

    # ------------------------------------------------------------------
    # Correlated state-measurement noise G & steady_state_kalman (#916)
    # ------------------------------------------------------------------
    @testset "correlated noise G & steady_state_kalman" begin
        rng = Xoshiro(9160)
        # System with R != I (n_state=2, r=1, n_obs=1)
        Z = [1.0 0.3]
        Tt = [0.7 0.1; 0.0 0.5]
        R = reshape([1.0, 0.4], 2, 1)
        Q = reshape([0.8], 1, 1)
        H = reshape([0.5], 1, 1)
        G_good = reshape([0.45], 1, 1)   # r × n_obs; joint [Q G; G' H] is PD

        @test StateSpaceModel(Z, H, Tt, Q; R=R).G === nothing
        @test_throws ArgumentError StateSpaceModel(Z, H, Tt, Q; R=R, G=ones(2, 1))
        @test_throws ArgumentError StateSpaceModel(Z, H, Tt, Q; R=R, G=ones(1, 2))

        ss_spec = StateSpaceModel(Z, H, Tt, Q; R=R, G=G_good, init_mode=:stationary)
        @test ss_spec.G == G_good

        ssk = steady_state_kalman(ss_spec)
        @test ssk isa SteadyStateKalman{Float64}
        @test all(abs.(ssk.closed_loop_eigs) .< 1.0)

        # Simulate T=500 from the exact correlated DGP and verify filter convergence
        L_j = cholesky(Symmetric([Q G_good; G_good' H])).L
        T_obs = 500
        y = zeros(T_obs, 1)
        α = zeros(2)
        for t in 1:T_obs
            w = L_j * randn(rng, 2)
            y[t, 1] = (Z * α)[1] + w[2]
            α = Tt * α + R * w[1:1]
        end
        fit_corr = estimate_statespace(y, ss_spec)
        @test fit_corr.G == G_good
        @test norm(fit_corr.filtered_cov[:, :, end] - ssk.P_filt) < 1e-10

        # Parametric MLE with G in NamedTuple improves log-likelihood over G=0
        build_corr = θ -> (
            Z = Z, H = reshape([exp(θ[1])], 1, 1),
            T = Tt, Q = reshape([exp(θ[2])], 1, 1),
            R = R,
            G = reshape([0.9 * sqrt(exp(θ[1]) * exp(θ[2])) * tanh(θ[3])], 1, 1)
        )
        m_mle = estimate_statespace(y, build_corr, [log(0.5), log(0.8), 0.5];
                                    init_mode=:stationary,
                                    param_names=["logσ²_ε", "logσ²_η", "atanh(ρ)"])
        @test m_mle isa StateSpaceModel
        @test m_mle.G !== nothing
        @test m_mle.G[1, 1] > 0.1
        ss_uncorr = StateSpaceModel(Z, H, Tt, Q; R=R, init_mode=:stationary)
        @test m_mle.loglik > estimate_statespace(y, ss_uncorr).loglik

        # Exact stacked-Gaussian GLS oracle for forecast(ss, h) with G !== nothing & R != I
        rng = Xoshiro(9162)
        ns_f, no_f, r_f, T_f, h_f = 3, 2, 2, 12, 4
        Z_f = [1.0 0.2 0.0; 0.0 1.0 -0.3]
        Tt_f = [0.65 0.1 0.0; 0.0 0.55 0.1; -0.05 0.0 0.45]
        R_f = [1.0 0.0; 0.4 1.0; 0.0 0.6]
        B_f = randn(rng, r_f + no_f, r_f + no_f)
        Sig_f = B_f * B_f' / 4 + 0.1 * I
        Q_f = Sig_f[1:r_f, 1:r_f]; G_f = Sig_f[1:r_f, (r_f+1):end]; H_f = Sig_f[(r_f+1):end, (r_f+1):end]
        d_f = [0.05, -0.03]; c_f = [0.1, -0.05, 0.02]
        a1_f = [0.2, -0.1, 0.05]; P1_f = [0.8 0.1 0.0; 0.1 0.6 0.05; 0.0 0.05 0.5]
        y_f = randn(rng, T_f, no_f)
        ss_f = StateSpaceModel(Z_f, H_f, Tt_f, Q_f; d=d_f, c=c_f, R=R_f, G=G_f, a1=a1_f, P1=P1_f)
        fit_f = estimate_statespace(y_f, ss_f)
        fc_f = forecast(fit_f, h_f)

        # Durbin–Koopman convention: α₁ ~ N(a1, P1), yₜ = d + Z αₜ + εₜ,
        # αₜ₊₁ = c + T αₜ + R ηₜ, Cov(R ηₜ, εₜ) = R G (TS1-H10)
        T_tot = T_f + h_f
        RQR_f = R_f * Q_f * R_f'; Gk_f = R_f * G_f
        Na_tot = ns_f * T_tot; Ny_tot = no_f * T_tot
        mu_a = zeros(Na_tot); mu_y = zeros(Ny_tot)
        mc = copy(a1_f)
        for t in 1:T_tot
            mu_a[(t-1)*ns_f+1:t*ns_f] = mc
            mu_y[(t-1)*no_f+1:t*no_f] = d_f + Z_f * mc
            mc = c_f + Tt_f * mc
        end
        nu_f = ns_f + (T_tot - 1) * (ns_f + no_f) + no_f
        Su_f = zeros(nu_f, nu_f)
        Su_f[1:ns_f, 1:ns_f] = P1_f
        for t in 1:(T_tot-1)
            idx = ns_f + (t - 1) * (ns_f + no_f)
            Su_f[(idx+1):(idx+ns_f+no_f), (idx+1):(idx+ns_f+no_f)] = [RQR_f Gk_f; Gk_f' H_f]
        end
        idxT = nu_f - no_f
        Su_f[(idxT+1):nu_f, (idxT+1):nu_f] = H_f
        Ma_f = zeros(Na_tot, nu_f); My_f = zeros(Ny_tot, nu_f)
        Ma_f[1:ns_f, 1:ns_f] = I(ns_f)
        for t in 1:(T_tot-1)
            idx = ns_f + (t - 1) * (ns_f + no_f)
            My_f[(t-1)*no_f+1:t*no_f, :] = Z_f * Ma_f[(t-1)*ns_f+1:t*ns_f, :]
            My_f[(t-1)*no_f+1:t*no_f, (idx+ns_f+1):(idx+ns_f+no_f)] = I(no_f)
            Ma_f[t*ns_f+1:(t+1)*ns_f, :] = Tt_f * Ma_f[(t-1)*ns_f+1:t*ns_f, :]
            Ma_f[t*ns_f+1:(t+1)*ns_f, (idx+1):(idx+ns_f)] = I(ns_f)
        end
        My_f[(T_tot-1)*no_f+1:T_tot*no_f, :] = Z_f * Ma_f[(T_tot-1)*ns_f+1:T_tot*ns_f, :]
        My_f[(T_tot-1)*no_f+1:T_tot*no_f, (idxT+1):nu_f] = I(no_f)
        Mz_f = vcat(Ma_f, My_f)
        Sz_f = Mz_f * Su_f * Mz_f'
        y_obs_vec = vec(permutedims(y_f))
        obs_i = 1:(no_f * T_f)
        fut_a = (ns_f * T_f + 1):Na_tot
        fut_y = (Na_tot + no_f * T_f + 1):(Na_tot + Ny_tot)
        S_obs = Sz_f[Na_tot .+ obs_i, Na_tot .+ obs_i]
        S_ao = Sz_f[fut_a, Na_tot .+ obs_i]
        S_yo = Sz_f[fut_y, Na_tot .+ obs_i]
        mu_a_fut = mu_a[fut_a] + S_ao * (S_obs \ (y_obs_vec - mu_y[obs_i]))
        P_a_fut = Sz_f[fut_a, fut_a] - S_ao * (S_obs \ S_ao')
        mu_y_fut = mu_y[(no_f * T_f + 1):Ny_tot] + S_yo * (S_obs \ (y_obs_vec - mu_y[obs_i]))
        P_y_fut = Sz_f[fut_y, fut_y] - S_yo * (S_obs \ S_yo')

        for i in 1:h_f
            @test fc_f.state[i, :] ≈ mu_a_fut[(i-1)*ns_f+1:i*ns_f] atol = 1e-12
            @test fc_f.mean[i, :] ≈ mu_y_fut[(i-1)*no_f+1:i*no_f] atol = 1e-12
            @test fc_f.state_cov[:, :, i] ≈ P_a_fut[(i-1)*ns_f+1:i*ns_f, (i-1)*ns_f+1:i*ns_f] atol = 1e-12
            P_yi = P_y_fut[(i-1)*no_f+1:i*no_f, (i-1)*no_f+1:i*no_f]
            @test fc_f.obs_cov[:, :, i] ≈ P_yi atol = 1e-12
            @test fc_f.se[i, :] ≈ sqrt.(diag(P_yi)) atol = 1e-12
        end

        # Also test scalar n_obs = 1 correlated forecast
        fc_corr1 = forecast(fit_corr, 3)
        @test size(fc_corr1.mean) == (3, 1)
        @test all(isfinite, fc_corr1.mean)
        @test all(fc_corr1.se .> 0)
    end

    # ------------------------------------------------------------------
    # Wave 2 Econometric Rigor: TS1-H10 & TS1-L3
    # ------------------------------------------------------------------
    @testset "Wave 2 Rigor: Durbin–Koopman (a1, P1), TVP NaN/init_mode & Partial Missing" begin
        @testset "TS1-H10: Exact α₁ ~ N(a1, P1) likelihood & first-step innovation" begin
            # With c = [10.0], a1 = [0.0], P1 = [1.0;;], H = [1.0;;], Q = [1.0;;], y = [0.0, 0.0]:
            # Under Durbin–Koopman α₁ ~ N(a1, P1), y₁ ~ N(0, P1 + H = 2) so v₁ = 0.0 (NOT -10.0!)
            Z = [1.0;;]; H = [1.0;;]; Tt = [1.0;;]; Q = [1.0;;]
            ss = StateSpaceModel(Z, H, Tt, Q; c=[10.0], a1=[0.0], P1=[1.0;;])
            fit = estimate_statespace([0.0, 0.0], ss)
            @test fit.innovations[1, 1] ≈ 0.0 atol=1e-12
            # Exact closed-form 2-step loglik:
            # t=1: F1 = 1+1 = 2, v1 = 0 => a_{1|1} = 0, P_{1|1} = 0.5
            # t=2: a_{2|1} = 10, P_{2|1} = 1.5, F2 = 2.5, v2 = -10
            ll_exact = -0.5 * (log(2π) + log(2.0) + 0.0) - 0.5 * (log(2π) + log(2.5) + 100.0 / 2.5)
            @test fit.loglik ≈ ll_exact atol=1e-12

            # Direct 5-step stacked multivariate normal logpdf oracle
            rng = Xoshiro(20340)
            y5 = randn(rng, 5)
            phi = 0.6; c_v = 2.5; d_v = -0.4; a1_v = 1.2; p1_v = 0.9; q_v = 0.7; h_v = 0.5
            ss5 = StateSpaceModel([1.0;;], [h_v;;], [phi;;], [q_v;;];
                                  d=[d_v], c=[c_v], a1=[a1_v], P1=[p1_v;;])
            fit5 = estimate_statespace(y5, ss5)
            # Closed-form mean and covariance of y_{1:5}
            mu_a5 = zeros(5); var_a5 = zeros(5)
            mu_a5[1] = a1_v; var_a5[1] = p1_v
            for t in 2:5
                mu_a5[t] = c_v + phi * mu_a5[t-1]
                var_a5[t] = phi^2 * var_a5[t-1] + q_v
            end
            mu_y5 = d_v .+ mu_a5
            Sigma_y5 = zeros(5, 5)
            for i in 1:5, j in 1:5
                Sigma_y5[i, j] = phi^abs(i - j) * var_a5[min(i, j)] + (i == j ? h_v : 0.0)
            end
            ll_mvn = logpdf(MvNormal(mu_y5, Symmetric(Sigma_y5)), y5)
            @test fit5.loglik ≈ ll_mvn atol=1e-10
        end

        @testset "TS1-H10: estimate_tvp_reg handles NaN observations, init_mode & latest Z" begin
            rng = Xoshiro(20341)
            Tn = 120
            x = randn(rng, Tn)
            y = 1.0 .+ 2.0 .* x .+ 0.3 .* randn(rng, Tn)
            y_miss = copy(y)
            y_miss[10] = NaN
            y_miss[60] = NaN

            m_miss = estimate_tvp_reg(y_miss, reshape(x, :, 1))
            @test m_miss isa StateSpaceModel
            @test all(isfinite, m_miss.theta) && all(m_miss.theta .> 0)
            @test isfinite(m_miss.loglik)
            @test isnan(m_miss.innovations[10, 1]) && isnan(m_miss.innovations[60, 1])
            @test isfinite(m_miss.innovations[11, 1])
            # Stored Z must be latest covariate row [1.0, x[end]]
            @test m_miss.Z ≈ [1.0 x[end]] atol=1e-12
            # Invalid init_mode=:stationary for random-walk T = I must throw ArgumentError
            @test_throws ArgumentError estimate_tvp_reg(y, reshape(x, :, 1); init_mode=:stationary)
            # All-NaN y throws DataValidationError
            @test_throws DataValidationError estimate_tvp_reg(fill(NaN, 20), randn(rng, 20, 1))
        end

        @testset "TS1-L3: Partial missingness preserves observed innovations & std_residuals" begin
            rng = Xoshiro(20342)
            Z2 = [1.0 0.0; 0.0 1.0]
            H2 = [0.5 0.0; 0.0 0.8]
            T2 = [0.6 0.0; 0.0 0.5]
            Q2 = [0.4 0.0; 0.0 0.3]
            ss2 = StateSpaceModel(Z2, H2, T2, Q2; a1=[0.0, 0.0], P1=[1.0 0.0; 0.0 1.0])
            Y2 = randn(rng, 15, 2)
            Y2[5, 2] = NaN   # partial missing: col 1 observed, col 2 missing
            Y2[9, 1] = NaN   # partial missing: col 2 observed, col 1 missing
            Y2[12, :] .= NaN # completely missing row

            f2 = estimate_statespace(Y2, ss2)
            @test isfinite(f2.innovations[5, 1]) && isnan(f2.innovations[5, 2])
            @test isfinite(f2.std_residuals[5, 1]) && isnan(f2.std_residuals[5, 2])
            @test isnan(f2.innovations[9, 1]) && isfinite(f2.innovations[9, 2])
            @test isnan(f2.std_residuals[9, 1]) && isfinite(f2.std_residuals[9, 2])
            @test all(isnan, f2.innovations[12, :]) && all(isnan, f2.std_residuals[12, :])
        end

        @testset "Wave 4B F5: local_level & local_linear_trend univariate, Inf & >=2 non-NaN guards" begin
            rng = Xoshiro(20420)
            y_ok = cumsum(randn(rng, 40))
            Y_2col = randn(rng, 40, 2)
            y_inf = copy(y_ok); y_inf[5] = Inf
            y_1obs = fill(NaN, 20); y_1obs[10] = 1.5

            for fn in (estimate_local_level, estimate_local_linear_trend)
                @test_throws ArgumentError fn(Y_2col)
                @test_throws DataValidationError fn(y_inf)
                @test_throws DataValidationError fn(y_1obs)
                @test_throws DataValidationError fn(fill(NaN, 20))
            end

            # Interior NaN (missing obs) remains supported on valid univariate series
            y_miss = copy(y_ok); y_miss[10] = NaN; y_miss[25] = NaN
            m_ll = estimate_local_level(y_miss)
            @test m_ll isa StateSpaceModel && isfinite(m_ll.loglik)
        end
    end

    @testset "v2.2.2 Regressions (EMP-036, EMP-040, EMP-044)" begin
        # EMP-036: estimate_local_level(init_mode=:diffuse) forwards to exact diffuse kernel
        nile = load_example(:nile).data[:, 1]
        m_d1 = estimate_local_level(nile; init_mode=:diffuse, kappa=1e6)
        m_d2 = estimate_local_level(nile; init_mode=:diffuse, kappa=1e9)
        @test m_d1.filtered_state[1, 1] ≈ 1120.0 atol=1e-8
        @test m_d1.loglik ≈ m_d2.loglik atol=1e-6
        @test m_d1.theta ≈ m_d2.theta rtol=1e-4
        ll_exact = MacroEconometricModels._kalman_filter!(
            nothing, reshape(nile, 1, :), m_d1.Z, m_d1.Tt, m_d1.Q, m_d1.H;
            a0=[0.0], P0=[0.0;;], predict_first=false, init_mode=:diffuse)
        @test m_d1.loglik ≈ ll_exact atol=1e-10

        # EMP-040: m.builder(m.theta) reconstructs fitted matrices accurately (never exp(15099)=Inf)
        m_ll = estimate_local_level(nile)
        nt_ll = m_ll.builder(m_ll.theta)
        @test nt_ll.H ≈ m_ll.H rtol=1e-10
        @test nt_ll.Q ≈ m_ll.Q rtol=1e-10
        m_llt = estimate_local_linear_trend(nile)
        nt_llt = m_llt.builder(m_llt.theta)
        @test nt_llt.H ≈ m_llt.H rtol=1e-10
        @test nt_llt.Q ≈ m_llt.Q rtol=1e-10
        # Custom theta_transform without theta_inverse sets builder = nothing rather than lying
        build_c = θ -> (Z=[1.0;;], H=[exp(θ[1]);;], T=[1.0;;], Q=[exp(θ[2]);;])
        m_notinv = estimate_statespace(nile, build_c, [log(15000.0), log(1500.0)];
                                       theta_transform=(θ -> exp.(θ)))
        @test m_notinv.builder === nothing

        # EMP-044: estimate_tvp_reg preserves full time-varying Z_tv for kalman_simulation_smoother
        rng = Xoshiro(4401)
        T_tvp = 100
        X_tvp = randn(rng, T_tvp, 1)
        b_true = cumsum(0.05 .* randn(rng, T_tvp))
        y_tvp = 1.0 .+ b_true .* X_tvp[:, 1] .+ 0.2 .* randn(rng, T_tvp)
        tvp = estimate_tvp_reg(y_tvp, X_tvp)
        @test tvp.Z_tv !== nothing
        @test size(tvp.Z_tv) == (1, 2, T_tvp)
        @test tvp.Z_tv[1, :, end] ≈ vec(tvp.Z) atol=1e-12
        sim_tvp = kalman_simulation_smoother(tvp; n_draws=200, antithetic=true, seed=4402)
        mean_tvp = dropdims(mean(sim_tvp; dims=3); dims=3)
        @test maximum(abs, mean_tvp .- tvp.smoothed_state) < 1e-10
        tvp_refilt = estimate_statespace(tvp.y, tvp)
        @test tvp_refilt.loglik ≈ tvp.loglik atol=1e-10
        @test tvp_refilt.smoothed_state ≈ tvp.smoothed_state atol=1e-10
    end
end
