# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using LinearAlgebra
using Random
using Statistics

const _suppress_warnings = MacroEconometricModels._suppress_warnings

@testset "DSGE Frequentist Estimation (IRF Matching, Euler GMM, SMM & Analytical GMM)" begin

@testset "IRF matching: recover AR(1) parameter" begin
    _suppress_warnings() do
    # True model: y_t = 0.8 * y_{t-1} + ε_t
    rng = Random.Xoshiro(42)
    T_obs = 500
    y_true = zeros(T_obs)
    for t in 2:T_obs
        y_true[t] = 0.8 * y_true[t-1] + randn(rng)
    end
    Y = reshape(y_true, :, 1)

    spec = @model DSGEMod69 begin
        @parameters begin
            ρ = 0.5  # starting guess
        end
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + ε[t]
        end
    end

    est = estimate_dsge(spec, Y, [:ρ]; method=:irf_matching, irf_horizon=10,
                        n_boot = 40)
    @test est isa DSGEEstimation{Float64}
    @test est.converged
    @test est.theta[1] ≈ 0.8 atol=0.15
    @test est.method == :irf_matching
    @test is_determined(est.solution)
    end
end

@testset "Euler GMM: basic" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(123)
    T_obs = 300
    y_true = zeros(T_obs)
    for t in 2:T_obs
        y_true[t] = 0.7 * y_true[t-1] + randn(rng)
    end
    Y = reshape(y_true, :, 1)

    spec = @model DSGEMod70 begin
        @parameters ρ = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + ε[t]
        end
    end

    est = estimate_dsge(spec, Y, [:ρ]; method=:euler_gmm, n_lags_instruments=4)
    @test est isa DSGEEstimation{Float64}
    @test est.method == :euler_gmm
    @test est.theta[1] ≈ 0.7 atol=0.2
    end
end

@testset "estimate_dsge: invalid method" begin
    spec = @model DSGEMod71 begin
        @parameters ρ = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + ε[t]
        end
    end
    Y = randn(Random.Xoshiro(1405), 100, 1)
    @test_throws ArgumentError estimate_dsge(spec, Y, [:ρ]; method=:invalid)
end

@testset "IRF matching: pre-computed target IRFs" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(99)
    T_obs = 400
    y_true = zeros(T_obs)
    for t in 2:T_obs
        y_true[t] = 0.85 * y_true[t-1] + randn(rng)
    end
    Y = reshape(y_true, :, 1)

    # Pre-compute target IRFs from VAR
    var_model = estimate_var(Y, 2)
    target = irf(var_model, 10; method=:cholesky)

    spec = @model DSGEMod72 begin
        @parameters ρ = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + ε[t]
        end
    end

    est = estimate_dsge(spec, Y, [:ρ]; method=:irf_matching,
                         target_irfs=target, irf_horizon=10)
    @test est isa DSGEEstimation{Float64}
    @test est.converged
    end
end

@testset "IRF matching: SEs respond to target IRF covariance Ω (T039)" begin
    _suppress_warnings() do
        rng = Random.Xoshiro(2039)
        T_obs = 300; y = zeros(T_obs)
        for t in 2:T_obs; y[t] = 0.8*y[t-1] + randn(rng); end
        Y = reshape(y, :, 1)
        spec = @model DSGEMod73 begin
            @parameters ρ = 0.5
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + ε[t]
            end
        end
        H = 10
        vm = estimate_var(Y, 4)
        base = irf(vm, H; method=:cholesky, ci_method=:bootstrap, n_boot=200, seed=7)
        vals = base.values; d = base._draws
        dev  = d .- reshape(vals, 1, size(vals)...)
        # Two targets with IDENTICAL point IRFs but bootstrap draws scaled by 0.5 vs 2.0.
        function mk(scale)
            return MacroEconometricModels.ImpulseResponse{Float64}(
                vals, base.ci_lower, base.ci_upper, H,
                base.variables, base.shocks, base.ci_type,
                reshape(vals, 1, size(vals)...) .+ scale .* dev, base._conf_level,
            )
        end
        est_t = estimate_dsge(spec, Y, [:ρ]; method=:irf_matching,
                              target_irfs=mk(0.5), irf_horizon=H, weighting=:efficient)
        est_w = estimate_dsge(spec, Y, [:ρ]; method=:irf_matching,
                              target_irfs=mk(2.0), irf_horizon=H, weighting=:efficient)
        # Identical point IRFs ⇒ identical θ̂ and G; only Ω differs.
        @test est_t.theta[1] ≈ est_w.theta[1] atol=1e-6
        se_t = stderror(est_t)[1]; se_w = stderror(est_w)[1]
        @test se_w > se_t
        @test se_w/se_t ≈ 4.0 rtol=0.05   # Ω scales by (2/0.5)²=16 ⇒ SE by 4
    end
end

@testset "IRF matching: J is Ω-weighted χ² with correct dof (T039)" begin
    _suppress_warnings() do
        rng = Random.Xoshiro(4039)
        T_obs = 400; y = zeros(T_obs)
        for t in 2:T_obs; y[t] = 0.8*y[t-1] + randn(rng); end
        Y = reshape(y, :, 1)
        spec = @model DSGEMod74 begin
            @parameters ρ = 0.5
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + ε[t]
            end
        end
        H = 10
        rng = Xoshiro(11)
        est = estimate_dsge(spec, Y, [:ρ]; method=:irf_matching,
                            irf_horizon=H, weighting=:efficient, n_boot=300, rng=rng)
        dof = H - 1
        # T159: kept — nonnegativity + χ²-scaled bound below guard J.
        @test isfinite(est.J_stat)
        @test est.J_stat >= 0
        @test 0.0 <= est.J_pvalue <= 1.0
        @test est.J_stat < 5*dof   # χ²(9)-scaled J is O(dof); P(χ²(9)>45)≈9e-7
    end
end

@testset "DSGEEstimation show and report" begin
    rng = Random.Xoshiro(42)
    y_true = zeros(200)
    for t in 2:200
        y_true[t] = 0.8 * y_true[t-1] + randn(rng)
    end
    Y = reshape(y_true, :, 1)

    spec = @model DSGEMod75 begin
        @parameters ρ = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + ε[t]
        end
    end

    est = estimate_dsge(spec, Y, [:ρ]; method=:irf_matching, irf_horizon=10)
    io = IOBuffer()
    show(io, est)
    s = String(take!(io))
    @test occursin("DSGE Estimation", s)
    @test occursin("Estimated Parameters", s)
    @test occursin("irf_matching", s)
end


@testset "DSGE SMM Estimation" begin
    _suppress_warnings() do
    # Simple AR(1): y_t = rho * y_{t-1} + sigma * e_t
    rng = Random.Xoshiro(42)
    spec = @model DSGEMod78 begin
        @parameters rho = 0.7 sigma = 1.0
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + sigma * e[t]
        end
    end
    spec = compute_steady_state(spec)

    # Simulate data from the model
    sol = solve(spec; method=:gensys)
    sim_data = simulate(sol, 500; rng=rng)

    # Estimate via SMM (only rho, hold sigma fixed)
    # Use bounds to keep rho in stationary region (-1, 1)
    bounds = ParameterTransform([-0.99], [0.99])
    est = estimate_dsge(spec, sim_data, [:rho];
                        method=:smm, sim_ratio=5, burn=100,
                        bounds=bounds,
                        rng=Random.Xoshiro(123))

    @test est isa DSGEEstimation{Float64}
    @test est.method == :smm
    @test est.converged
    @test abs(est.theta[1] - 0.7) < 0.25  # reasonable recovery
    @test is_determined(est.solution)
    # Corrected two-step weighting (#172): valid Ω⁻¹ ⇒ finite, positive-variance vcov
    # T159: kept — positive-variance pin below guards vcov.
    @test all(isfinite, est.vcov)
    @test all(diag(est.vcov) .> 0)
    end
end

@testset "DSGE SMM: invalid method still errors" begin
    spec = @model DSGEMod79 begin
        @parameters rho = 0.5
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    Y = randn(Random.Xoshiro(1406), 100, 1)
    @test_throws ArgumentError estimate_dsge(spec, Y, [:rho]; method=:invalid)
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 13: Analytical Moments
# ─────────────────────────────────────────────────────────────────────────────

@testset "solve_lyapunov: 1D AR(1)" begin
    # y_t = rho * y_{t-1} + sigma * e_t => Sigma = sigma^2 / (1 - rho^2)
    rho = 0.9
    sigma = 1.0
    G1 = fill(rho, 1, 1)
    impact = fill(sigma, 1, 1)
    Sigma = solve_lyapunov(G1, impact)
    @test size(Sigma) == (1, 1)
    @test Sigma[1, 1] ≈ sigma^2 / (1 - rho^2) atol=1e-10
end

@testset "solve_lyapunov: 2D VAR(1)" begin
    G1 = [0.8 0.1; 0.0 0.5]
    impact = [1.0 0.0; 0.0 1.0]
    Sigma = solve_lyapunov(G1, impact)
    @test size(Sigma) == (2, 2)
    @test issymmetric(Sigma)
    @test all(eigvals(Sigma) .> 0)
    # Verify Sigma = G1 * Sigma * G1' + impact * impact'
    residual = Sigma - G1 * Sigma * G1' - impact * impact'
    @test norm(residual) < 1e-10
end

@testset "solve_lyapunov: unstable system errors" begin
    G1 = fill(1.5, 1, 1)
    impact = fill(1.0, 1, 1)
    @test_throws ArgumentError solve_lyapunov(G1, impact)
end

@testset "analytical_moments: AR(1) matches theory" begin
    spec = @model DSGEMod80 begin
        @parameters rho = 0.9 sigma = 1.0
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + sigma * e[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:gensys)

    m = analytical_moments(sol; lags=1)
    expected_var = 1.0 / (1 - 0.81)
    expected_autocov = 0.9 * expected_var
    @test length(m) == 2
    @test m[1] ≈ expected_var atol=1e-10
    @test m[2] ≈ expected_autocov atol=1e-10
end

@testset "analytical_moments: 2D matches simulation" begin
    spec = @model DSGEMod81 begin
        @parameters rho = 0.8 sigma = 1.0
        @variables y, x
        @shocks e_y, e_x
        @equations begin
            y[t] = rho * y[t-1] + sigma * e_y[t]
            x[t] = 0.5 * y[t-1] + 0.5 * x[t-1] + e_x[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:gensys)

    m_analytical = analytical_moments(sol; lags=2)
    # k=2, lags=2: k*(k+1)/2 + k*lags = 3 + 4 = 7 moments
    @test length(m_analytical) == 7

    # Cross-check with long simulation
    rng = Random.Xoshiro(42)
    sim_data = simulate(sol, 30_000; rng=rng)
    m_simulated = autocovariance_moments(sim_data; lags=2)
    for i in eachindex(m_analytical)
        @test m_analytical[i] ≈ m_simulated[i] rtol=0.10
    end
end

@testset "analytical_moments: order-1 control moments are contemporaneous (#607)" begin
    # y is an exact scaling of an AR(1) state, so every moment is known in closed
    # form: corr(z,y) = 1 and autocorr(y,k) = ρᵏ. The order-1 branch used to lag
    # the state↔control covariance one period (corr = ρ) and double-apply hx in
    # the autocovariance transition (autocorr(y,k) = ρ^(k+2)).
    rho, sig, alp = 0.7, 0.02, 0.4
    spec = @model DSGEMod82 begin
        @parameters rho_z = 0.7 sigma_z = 0.02 alpha = 0.4
        @variables z, y
        @shocks eps_z
        @equations begin
            z[t] = rho_z * z[t-1] + sigma_z * eps_z[t]
            y[t] = alpha * z[t]
        end
    end
    spec = compute_steady_state(spec)
    sol1 = perturbation_solver(spec; order=1)
    vz = sig^2 / (1 - rho^2)

    # :covariance layout — upper triangle (zz, zy, yy), then diag autocovariances
    mc = analytical_moments(sol1; lags=2)
    @test mc[1] ≈ vz rtol = 1e-10
    @test mc[2] ≈ alp * vz rtol = 1e-10          # contemporaneous, NOT alp*rho*vz
    @test mc[3] ≈ alp^2 * vz rtol = 1e-10
    @test mc[5] / mc[3] ≈ rho rtol = 1e-10       # autocorr(y,1), NOT rho^3
    @test mc[7] / mc[3] ≈ rho^2 rtol = 1e-10     # autocorr(y,2), NOT rho^4

    # :gmm layout agrees, and order 2 (exact for a linear model) matches order 1
    mg = analytical_moments(sol1; lags=2, format=:gmm)
    @test mg ≈ analytical_moments(perturbation_solver(spec; order=2);
                                  lags=2, format=:gmm) atol = 1e-9

    # A control reading the LAGGED state stays correct: y[t] = κ·x[t-1]
    lin = @model DSGEMod83 begin
        @parameters ρ = 0.8 κ = 0.5 σ = 1.0
        @variables x, y
        @shocks ε
        @equations begin
            x[t] = ρ * x[t-1] + σ * ε[t]
            y[t] = κ * x[t-1]
        end
    end
    lin = compute_steady_state(lin)
    vx = 1 / (1 - 0.8^2)
    ml = analytical_moments(perturbation_solver(lin; order=1); lags=2)
    @test ml ≈ [vx, 0.5 * 0.8 * vx, 0.25 * vx,
                0.8 * vx, 0.25 * 0.8 * vx,
                0.64 * vx, 0.25 * 0.64 * vx] rtol = 1e-10
end

@testset "analytical_moments: lags=0" begin
    spec = @model DSGEMod84 begin
        @parameters rho = 0.5
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:gensys)
    m = analytical_moments(sol; lags=0)
    @test length(m) == 1
    @test m[1] ≈ 1.0 / (1 - 0.25) atol=1e-10
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 14: Analytical GMM Estimation
# ─────────────────────────────────────────────────────────────────────────────

@testset "DSGE Analytical GMM Estimation" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)
    spec = @model DSGEMod85 begin
        @parameters rho = 0.7 sigma = 1.0
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + sigma * e[t]
        end
    end
    spec = compute_steady_state(spec)

    # Simulate data
    sol = solve(spec; method=:gensys)
    sim_data = simulate(sol, 500; rng=rng)

    # Estimate rho via analytical GMM
    bounds = ParameterTransform([-0.99], [0.99])
    est = estimate_dsge(spec, sim_data, [:rho];
                        method=:analytical_gmm,
                        bounds=bounds)

    @test est isa DSGEEstimation{Float64}
    @test est.method == :analytical_gmm
    @test est.converged
    @test abs(est.theta[1] - 0.7) < 0.2  # reasonable recovery
    @test is_determined(est.solution)
    end
end

@testset "DSGE Analytical GMM: lags kwarg" begin
    _suppress_warnings() do
    spec = @model DSGEMod86 begin
        @parameters rho = 0.8
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:gensys)
    sim_data = simulate(sol, 300; rng=Random.Xoshiro(99))

    est = estimate_dsge(spec, sim_data, [:rho];
                        method=:analytical_gmm, lags=2)
    @test est isa DSGEEstimation{Float64}
    @test est.method == :analytical_gmm
    end
end

@testset "DSGE estimate_dsge: invalid method error includes analytical_gmm" begin
    spec = @model DSGEMod87 begin
        @parameters rho = 0.5
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    Y = randn(Random.Xoshiro(1407), 100, 1)
    @test_throws ArgumentError estimate_dsge(spec, Y, [:rho]; method=:invalid)
end
end
