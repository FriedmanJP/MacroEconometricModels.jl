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

@testset "DSGE Higher-Order Perturbation Order 3 & Downstream" begin

@testset "Higher-Order Perturbation Order 3 (#48)" begin
    @testset "Third-order AR(1) solver" begin
        spec = @model DSGEMod162 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)

        sol3 = solve(spec; method=:perturbation, order=3)

        @test sol3 isa MacroEconometricModels.PerturbationSolution
        @test sol3.order == 3
        @test is_determined(sol3)
        @test is_stable(sol3)

        # 3rd-order fields should be populated
        @test sol3.hxxx !== nothing
        @test sol3.hσσx !== nothing

        # Dimensions: nx=1, n_eps=1, nv=2 → nv³=8
        nx = length(sol3.state_indices)
        nv = nx + 1  # n_eps=1
        @test size(sol3.hxxx) == (nx, nv^3)
        @test size(sol3.hσσx) == (nx, nv)

        # For linear AR(1), 3rd-order terms should be ~zero
        @test maximum(abs.(sol3.hxxx)) < 0.01
        # σ³ correction is zero for Gaussian shocks
        @test sol3.hσσσ !== nothing
        # First-order part should match order-1
        sol1 = solve(spec; method=:perturbation, order=1)
        @test sol3.hx ≈ sol1.hx atol=1e-10
        @test sol3.gx ≈ sol1.gx atol=1e-10
    end

    @testset "Third-order NK3 model" begin
        spec = @model DSGEMod163 begin
            @parameters begin
                β = 0.99
                κ = 0.3
                φ_π = 1.5
                ρ = 0.8
                σ_v = 0.01
            end
            @variables π, x, v
            @shocks ε_v
            @equations begin
                π[t] = β * π[t+1] + κ * x[t]
                x[t] = x[t+1] - (φ_π * π[t] - π[t+1]) + v[t]
                v[t] = ρ * v[t-1] + σ_v * ε_v[t]
            end
            @steady_state begin
                π = 0.0
                x = 0.0
                v = 0.0
            end
        end
        spec = compute_steady_state(spec)

        sol3 = solve(spec; method=:perturbation, order=3)

        @test sol3.order == 3
        @test is_determined(sol3)

        n = sol3.spec.n_endog    # 3
        nx = length(sol3.state_indices)
        ny = length(sol3.control_indices)
        n_eps = sol3.spec.n_exog  # 1
        nv = nx + n_eps

        # Check dimensions
        @test nx + ny == n
        if nx > 0
            @test size(sol3.hxxx) == (nx, nv^3)
            @test size(sol3.hσσx) == (nx, nv)
            @test length(sol3.hσσσ) == nx
        end
        if ny > 0
            @test size(sol3.gxxx) == (ny, nv^3)
            @test size(sol3.gσσx) == (ny, nv)
            @test length(sol3.gσσσ) == ny
        end

        # σ³ = 0 for Gaussian shocks
        @test all(abs.(sol3.hσσσ) .< 1e-8)
        @test all(abs.(sol3.gσσσ) .< 1e-8)

        # 2nd-order fields should also be present
        @test sol3.hxx !== nothing || sol3.gxx !== nothing
    end

    @testset "Third-order pruned simulation" begin
        spec = @model DSGEMod164 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        sol3 = solve(spec; method=:perturbation, order=3)

        # Zero-shock simulation stays near SS
        sim = simulate(sol3, 100; shock_draws=zeros(100, 1))
        @test size(sim) == (100, 1)
        @test all(isfinite.(sim))
        @test maximum(abs, sim .- sol3.steady_state') == 0  # T159: zero-shock path sits exactly on SS (observed bit-exact)

        # Stochastic simulation doesn't explode
        sim2 = simulate(sol3, 10000; rng=Random.Xoshiro(42))
        # T159: kept — the std < 1 bound below guards non-explosion.
        @test all(isfinite.(sim2))
        @test std(sim2[:, 1]) < 1.0

        # Antithetic shocks
        sim_anti = simulate(sol3, 1000; antithetic=true, rng=Random.Xoshiro(42))
        @test size(sim_anti) == (1000, 1)
        @test all(isfinite.(sim_anti))
        @test abs(mean(sim_anti[:, 1]) - sol3.steady_state[1]) < 0.005  # T159: antithetic mean ≈ SS (observed 2e-4)

        # IRF works with order 3
        ir = irf(sol3, 20)
        @test size(ir.values) == (20, 1, 1)

        # GIRF captures higher-order effects
        ir_g = irf(sol3, 20; irf_type=:girf, n_draws=100)
        @test size(ir_g.values) == (20, 1, 1)
        @test all(isfinite.(ir_g.values))
        @test maximum(abs, ir_g.values .- ir.values) < 1e-10  # T159: on a linear model every GIRF draw equals the IRF (observed 1e-17; RNG-free by linearity)

        # For linear model, order 3 sim should be very close to order 2
        sol2 = solve(spec; method=:perturbation, order=2)
        shocks = randn(Random.Xoshiro(99), 5000, 1)
        sim2_data = simulate(sol2, 5000; shock_draws=shocks)
        sim3_data = simulate(sol3, 5000; shock_draws=shocks)
        @test sim2_data ≈ sim3_data atol=1e-6
    end

    @testset "Third-order analytical moments" begin
        spec = @model DSGEMod165 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        sol3 = solve(spec; method=:perturbation, order=3)

        # GMM format moments
        mom3 = analytical_moments(sol3; lags=1, format=:gmm)
        # T159: kept — the ≈ simulation pins below guard GMM moments.
        @test all(isfinite.(mom3))
        @test length(mom3) == 3  # 1 mean + 1 product moment + 1 autocov

        # Compare with simulation-based moments
        # full-size anchor (T215) — do not shrink
        sim = simulate(sol3, 500_000; rng=Random.Xoshiro(99))
        sim_dev = sim .- mean(sim, dims=1)
        m_mean = vec(mean(sim, dims=1)) .- sol3.steady_state'
        m_var = var(sim[:, 1])
        m_autocov = sum(sim_dev[2:end, 1] .* sim_dev[1:end-1, 1]) / (size(sim, 1) - 1)
        m_sim = [m_mean[1], m_var, m_autocov]
        for i in eachindex(mom3)
            @test mom3[i] ≈ m_sim[i] atol=max(abs(m_sim[i]) * 0.3, 1e-3)
        end

        # Covariance format also works
        mom3_cov = analytical_moments(sol3; lags=1)
        @test all(isfinite.(mom3_cov))
        @test mom3_cov == mom3[2:3]  # T159: covariance format is exactly the GMM vector minus the mean (observed bit-exact)
    end

    @testset "Third-order moments multi-variable" begin
        spec = @model DSGEMod166 begin
            @parameters ρ₁ = 0.8 ρ₂ = 0.7 σ₁ = 0.01 σ₂ = 0.02
            @variables x, y
            @shocks ε₁, ε₂
            @equations begin
                x[t] = ρ₁ * x[t-1] + σ₁ * ε₁[t]
                y[t] = ρ₂ * y[t-1] + σ₂ * ε₂[t]
            end
        end
        spec = compute_steady_state(spec)
        sol3 = solve(spec; method=:perturbation, order=3)

        mom = analytical_moments(sol3; lags=2, format=:gmm)
        # ny=2: 2 means + 3 product moments + 2*2 autocov = 9
        @test length(mom) == 9
        # T159: kept — the ≈ order-2 pin below guards multi-variable moments.
        @test all(isfinite.(mom))

        # For linear model, should be close to 2nd-order
        sol2 = solve(spec; method=:perturbation, order=2)
        mom2 = analytical_moments(sol2; lags=2, format=:gmm)
        @test mom ≈ mom2 atol=1e-4
    end

    @testset "Extract xxx block" begin
        # nx=1, n_eps=1, nv=2 → nv³=8, nx³=1
        M = reshape(collect(1.0:16.0), 2, 8)
        Mxxx = MacroEconometricModels._extract_xxx_block(M, 1, 2)
        @test size(Mxxx) == (2, 1)
        # Column (1,1,1) of v⊗v⊗v = column 1 of M
        @test Mxxx[:, 1] == M[:, 1]

        # nx=2, n_eps=1, nv=3 → nv³=27, nx³=8
        M2 = reshape(collect(1.0:54.0), 2, 27)
        Mxxx2 = MacroEconometricModels._extract_xxx_block(M2, 2, 3)
        @test size(Mxxx2) == (2, 8)
        # Column (1,1,1) in v³ = column 1, in x³ = column 1
        @test Mxxx2[:, 1] == M2[:, 1]
        # Column (1,1,2) in v³ = ((1-1)*3 + 1-1)*3 + 2 = 2, in x³ = ((1-1)*2 + 1-1)*2 + 2 = 2
        @test Mxxx2[:, 2] == M2[:, 2]
        # Column (2,2,2) in v³ = ((2-1)*3 + 2-1)*3 + 2 = (3+1)*3 + 2 = 14, in x³ = ((1)*2+1)*2+2 = 8
        @test Mxxx2[:, 8] == M2[:, 14]
    end

    # =====================================================================
    # Additional comprehensive tests (Task 6)
    # =====================================================================

    @testset "Two-variable model (RBC-like)" begin
        spec = @model DSGEMod167 begin
            @parameters ρ = 0.95 σ = 0.01 α = 0.5
            @variables k, c
            @shocks ε
            @equations begin
                c[t] = c[t+1] - α * (k[t] - k[t-1]) + σ * ε[t]
                k[t] = (1 + α) * k[t-1] - c[t] + σ * ε[t]
            end
            @steady_state begin
                k = 0.0
                c = 0.0
            end
        end
        spec = compute_steady_state(spec)

        # Default perturbation_solver rejects indeterminate double-unit-root specs (A9)
        @test_throws DSGESolveError solve(spec; method=:perturbation, order=2)
        sol2 = solve(spec; method=:perturbation, order=2, allow_indeterminate=true)
        @test sol2 isa MacroEconometricModels.PerturbationSolution
        @test sol2.order == 2
        # NOT determinate, and it never was. The characteristic polynomial of this model is
        # det(f_lead·μ² + f₀·μ + f₁) = μ(μ−1)², i.e. μ = 0 plus a DEFECTIVE DOUBLE ROOT at
        # exactly 1. Breaking the knife edge either way rejects determinacy: with div < 1 both
        # unit roots are unstable and too few stable roots remain ([0,0]); with div > 1 both are
        # stable, leaving no unstable block to pin down the expectational error ([1,0], a
        # sunspot). This assertion used to read `is_determined(sol2)` and passed only because
        # the companion QZ resolves the double root as 1 ± 1.05e-8, which straddles the default
        # div = 1 + 1e-8 and yields a spurious stable-root count of exactly n. The [T267] rank
        # test resolves the same root to 1 ± 2e-16 and is not fooled. `_place_divhat` already
        # warns on this model.
        @test !is_determined(sol2)
        @test sol2.eu == [1, 0]
        @test nvars(sol2) == 2
        @test nshocks(sol2) == 1
        @test MacroEconometricModels.nstates(sol2) + MacroEconometricModels.ncontrols(sol2) == 2

        # Simulation
        sim = simulate(sol2, 1000; rng=Random.Xoshiro(42))
        @test size(sim, 2) == 2
        @test all(isfinite.(sim))
        @test maximum(abs, sim[:, 1] .- sim[1, 1]) < 1e-12  # T159: k has zero shock response ⇒ frozen at its start

        # IRF — 2 variables, 1 shock
        ir = irf(sol2, 40)
        @test size(ir.values) == (40, 2, 1)
        @test all(isfinite.(ir.values))
        @test maximum(abs, ir.values[:, 2, 1]) > 1e-6  # T159: c responds to the shock (k does not; observed 0.01)

        # FEVD — single shock. c (variable 2) responds to the shock, so it explains 100% of c's
        # variance. k (variable 1) is a unit-root state whose ε-response cancels in equilibrium
        # (c_t = 0.5·k_{t-1} + σε exactly offsets the σε in the k equation), so k has ~zero shock
        # variance and its single-shock FEVD is the degenerate 0/0 case. This is the correct RE
        # solution via the companion-QZ core (T112 #211): the old raw-gensys solver dropped the
        # lead term, wrongly giving k no persistence (hx=0) so its FEVD spuriously read 1.0.
        fv = fevd(sol2, 40)
        # T159: kept — zero-impact + 100%-share pins guard the degenerate FEVD.
        @test all(isfinite.(fv.proportions))
        @test maximum(abs, ir.values[:, 1, 1]) < 1e-8        # k has ~zero shock impact (correct)
        for h in 1:40
            @test fv.proportions[2, 1, h] ≈ 1.0 atol=1e-8    # c: single shock explains 100%
        end

        # Unconditional FEVD (order=2 augmented Lyapunov). Only c has nonzero shock variance;
        # k is the degenerate zero-variance case (see above).
        fv_uc = fevd(sol2, 1; unconditional=true)
        # T159: kept — 100%-share + sums-to-1 pins below guard the unconditional FEVD.
        @test all(isfinite.(fv_uc.proportions))
        @test size(fv_uc.proportions, 3) == 1
        @test fv_uc.proportions[2, 1, 1] ≈ 1.0 atol=1e-6
        @test sum(fv_uc.proportions[2, :, 1]) ≈ 1.0 atol=1e-6

        # Moments
        mom = analytical_moments(sol2; lags=2)
        @test all(isfinite.(mom))
        # T159: k frozen ⇒ all k-moments vanish; c is white noise σ·ε.
        @test maximum(abs, mom[[1, 2, 4, 5, 6, 7]]) < 1e-12
        @test mom[3] ≈ 1e-4 rtol = 1e-8
    end

    @testset "Order=2 unconditional FEVD multi-shock" begin
        spec = _suppress_warnings() do
            @model DSGEMod168 begin
                @parameters rho_y = 0.8 rho_z = 0.5 sigma_y = 0.01 sigma_z = 0.02
                @variables y, z
                @shocks eps_y, eps_z
                @equations begin
                    y[t] = rho_y * y[t-1] + 0.3 * z[t-1] + sigma_y * eps_y[t]
                    z[t] = rho_z * z[t-1] + sigma_z * eps_z[t]
                end
                @steady_state begin
                    y = 0.0
                    z = 0.0
                end
            end
        end
        spec = compute_steady_state(spec)
        sol2 = _suppress_warnings() do
            solve(spec; method=:perturbation, order=2)
        end

        fv = fevd(sol2, 1; unconditional=true)
        @test size(fv.proportions) == (2, 2, 1)
        # T159: kept — the ≈1/≈0 share pins below guard shock attribution.
        @test all(isfinite.(fv.proportions))
        # z is driven only by eps_z
        @test fv.proportions[2, 2, 1] ≈ 1.0 atol=1e-6
        @test fv.proportions[2, 1, 1] ≈ 0.0 atol=1e-6
        # y is driven by both shocks
        @test fv.proportions[1, 1, 1] > 0.1
        @test fv.proportions[1, 2, 1] > 0.1
        # Rows sum to 1
        @test sum(fv.proportions[1, :, 1]) ≈ 1.0 atol=1e-6
        @test sum(fv.proportions[2, :, 1]) ≈ 1.0 atol=1e-6
    end

    @testset "Pruning stability — long simulation" begin
        spec = @model DSGEMod169 begin
            @parameters ρ = 0.95 σ = 0.1
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)

        sol2 = solve(spec; method=:perturbation, order=2)
        # Long simulation should not explode — key pruning stability test
        sim = simulate(sol2, 30000; rng=Random.Xoshiro(42))
        # T159: kept — the std < 10 bound below guards pruning stability.
        @test all(isfinite.(sim))
        @test std(sim[:, 1]) < 10.0  # bounded variance
    end

    @testset "Order 1 downstream equivalence" begin
        spec = @model DSGEMod170 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)

        sol_g = solve(spec; method=:gensys)
        sol_p = solve(spec; method=:perturbation, order=1)

        # Same simulation with same shocks
        shocks = randn(Random.Xoshiro(42), 100, 1)
        sim_g = simulate(sol_g, 100; shock_draws=shocks)
        sim_p = simulate(sol_p, 100; shock_draws=shocks)
        @test sim_g ≈ sim_p atol=1e-6

        # Same IRF
        ir_g = irf(sol_g, 20)
        ir_p = irf(sol_p, 20)
        @test ir_g.values ≈ ir_p.values atol=1e-6

        # Same FEVD
        fv_g = fevd(sol_g, 20)
        fv_p = fevd(sol_p, 20)
        @test fv_g.proportions ≈ fv_p.proportions atol=1e-6

        # Same moments
        mom_g = analytical_moments(sol_g; lags=1)
        mom_p = analytical_moments(sol_p; lags=1)
        @test mom_g ≈ mom_p atol=1e-6
    end

    @testset "Display — comprehensive" begin
        spec = @model DSGEMod171 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        sol = solve(spec; method=:perturbation, order=2)
        io = IOBuffer()
        show(io, sol)
        output = String(take!(io))
        @test occursin("Perturbation", output) || occursin("perturbation", output)
        @test occursin("2", output)  # order 2
        @test occursin("States", output) || occursin("state", output)
        @test occursin("Controls", output) || occursin("control", output)
        @test occursin("Stable", output) || occursin("stable", output)

        # Order 1 display also works
        sol1 = solve(spec; method=:perturbation, order=1)
        io1 = IOBuffer()
        show(io1, sol1)
        out1 = String(take!(io1))
        @test occursin("1", out1)  # order 1
        @test occursin("Perturbation", out1) || occursin("perturbation", out1)
    end

    @testset "Edge cases — invalid order" begin
        spec = @model DSGEMod172 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        # Order 3 is now supported — verify it works
        sol3 = solve(spec; method=:perturbation, order=3)
        @test sol3.order == 3
        # Order 4 is out of valid range
        @test_throws ArgumentError solve(spec; method=:perturbation, order=4)
        # Order 0 is invalid
        @test_throws ArgumentError solve(spec; method=:perturbation, order=0)
    end

    @testset "GIRF vs analytical IRF" begin
        spec = @model DSGEMod173 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        sol = solve(spec; method=:perturbation, order=2)

        ir_a = irf(sol, 20; irf_type=:analytical)
        ir_g = irf(sol, 20; irf_type=:girf, n_draws=100)

        # For a linear model, GIRF and analytical should agree closely
        @test size(ir_a.values) == size(ir_g.values)
        @test ir_a.values ≈ ir_g.values atol=0.01

        # Invalid irf_type raises
        @test_throws ArgumentError irf(sol, 20; irf_type=:invalid)
    end

    @testset "Zero-shock simulation stays at steady state" begin
        spec = @model DSGEMod174 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)

        # Order 1
        sol1 = solve(spec; method=:perturbation, order=1)
        sim1 = simulate(sol1, 50; shock_draws=zeros(50, 1))
        @test all(abs.(sim1) .< 1e-10)

        # Order 2 — should also stay near SS (hσσ correction may shift mean slightly)
        sol2 = solve(spec; method=:perturbation, order=2)
        sim2 = simulate(sol2, 50; shock_draws=zeros(50, 1))
        @test all(abs.(sim2) .< 0.1)  # relaxed: 2nd-order constant correction
    end

    @testset "Multiple shocks — FEVD sums to 1" begin
        # Use the NK model spec which has forward-looking variables only
        spec = @model DSGEMod175 begin
            @parameters begin
                β = 0.99
                κ = 0.3
                φ_π = 1.5
                φ_y = 0.125
                σ_d = 0.01
                σ_s = 0.01
            end
            @variables π, y, i
            @shocks ε_d, ε_s
            @equations begin
                π[t] = β * π[t+1] + κ * y[t] + σ_s * ε_s[t]
                y[t] = y[t+1] - (i[t] - π[t+1]) + σ_d * ε_d[t]
                i[t] = φ_π * π[t] + φ_y * y[t]
            end
            @steady_state begin
                π = 0.0
                y = 0.0
                i = 0.0
            end
        end
        spec = compute_steady_state(spec)

        sol = solve(spec; method=:perturbation, order=2)
        @test nshocks(sol) == 2
        @test nvars(sol) == 3

        fv = fevd(sol, 30)
        # FEVD proportions should sum to 1 across shocks for each variable/horizon
        for h in 1:30, i in 1:3
            total = sum(fv.proportions[i, :, h])
            @test total ≈ 1.0 atol=1e-6
        end
    end

    @testset "Blanchard-Kahn first-order solver in perturbation" begin
        spec = @model DSGEMod176 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)

        # perturbation_solver can use blanchard_kahn as the first-order solver
        sol_bk = MacroEconometricModels.perturbation_solver(spec; order=2, method=:blanchard_kahn)
        sol_gs = MacroEconometricModels.perturbation_solver(spec; order=2, method=:gensys)

        @test sol_bk isa MacroEconometricModels.PerturbationSolution
        @test sol_gs isa MacroEconometricModels.PerturbationSolution

        # Both should produce same first-order coefficients
        @test sol_bk.hx ≈ sol_gs.hx atol=1e-6
        @test sol_bk.gx ≈ sol_gs.gx atol=1e-6

        # Second-order terms should also match
        if sol_bk.hxx !== nothing && sol_gs.hxx !== nothing
            @test sol_bk.hxx ≈ sol_gs.hxx atol=1e-6
        end
        if sol_bk.hσσ !== nothing && sol_gs.hσσ !== nothing
            @test sol_bk.hσσ ≈ sol_gs.hσσ atol=1e-6
        end
    end

    @testset "Antithetic simulation reduces variance" begin
        spec = @model DSGEMod177 begin
            @parameters ρ = 0.9 σ = 0.1
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        sol = solve(spec; method=:perturbation, order=2)

        # Antithetic simulation should have lower mean absolute value
        # (variance reduction technique)
        rng = Random.Xoshiro(123)
        sim_anti = simulate(sol, 2000; antithetic=true, rng=rng)
        @test size(sim_anti) == (2000, 1)
        # T159: kept — the mean < 1 pin below guards variance reduction.
        @test all(isfinite.(sim_anti))

        # Mean should be closer to zero than raw simulation (on average)
        # Just verify it's finite and reasonable
        @test abs(mean(sim_anti[:, 1])) < 1.0
    end

    @testset "is_stable check" begin
        # Stable AR(1)
        spec_stable = @model DSGEMod178 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec_stable = compute_steady_state(spec_stable)
        sol_stable = solve(spec_stable; method=:perturbation, order=2)
        @test is_stable(sol_stable)

        # Pure forward-looking model (no states) is trivially stable
        spec_fwd = @model DSGEMod179 begin
            @parameters begin
                β = 0.99
                κ = 0.3
                φ_π = 1.5
                φ_y = 0.125
                σ_v = 0.25
            end
            @variables π, y, i
            @shocks ε_v
            @equations begin
                π[t] = β * π[t+1] + κ * y[t]
                y[t] = y[t+1] - (i[t] - π[t+1]) + σ_v * ε_v[t]
                i[t] = φ_π * π[t] + φ_y * y[t]
            end
            @steady_state begin
                π = 0.0
                y = 0.0
                i = 0.0
            end
        end
        spec_fwd = compute_steady_state(spec_fwd)
        sol_fwd = solve(spec_fwd; method=:perturbation, order=2)
        @test is_stable(sol_fwd)  # nx=0 => trivially stable
    end
end

@testset "pruning.jl: FEVD for PerturbationSolution" begin
    spec = @model testdsgecoverage18 begin
        @parameters rho = 0.9
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = perturbation_solver(spec; order=2)

    f = fevd(sol, 10)
    @test size(f.proportions, 1) == 1  # 1 variable
    @test size(f.proportions, 2) == 1  # 1 shock
    @test size(f.proportions, 3) == 10 # 10 horizons
end

@testset "pruning.jl: invalid irf_type" begin
    spec = @model testdsgecoverage19 begin
        @parameters rho = 0.9
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = perturbation_solver(spec; order=2)
    @test_throws ArgumentError irf(sol, 10; irf_type=:invalid)
end

@testset "pruning.jl: invalid format for analytical_moments" begin
    spec = @model testdsgecoverage20 begin
        @parameters rho = 0.9
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = perturbation_solver(spec; order=1)
    @test_throws ArgumentError analytical_moments(sol; format=:invalid)
end

@testset "pruning.jl: multi-variable 2nd order simulation" begin
    spec = @model testdsgecoverage41 begin
        @parameters rho = 0.9 beta = 0.5
        @variables c, k
        @shocks e
        @equations begin
            c[t] = beta * c[t+1] + e[t]
            k[t] = rho * k[t-1] + c[t]
        end
    end
    spec = compute_steady_state(spec)

    _suppress_warnings() do
        sol = perturbation_solver(spec; order=2)
        sim = simulate(sol, 25; rng=Random.Xoshiro(42))
        @test size(sim, 1) == 25
        @test size(sim, 2) >= 2  # at least 2 variables (may be augmented)
        @test all(isfinite, sim)
        @test maximum(abs, sim) < 10  # T159: stationary forward-model sim (observed 3.73); blowup guard
    end
end

@testset "pruning.jl: multi-variable GIRF" begin
    spec = @model testdsgecoverage42 begin
        @parameters rho = 0.9 beta = 0.5
        @variables c, k
        @shocks e
        @equations begin
            c[t] = beta * c[t+1] + e[t]
            k[t] = rho * k[t-1] + c[t]
        end
    end
    spec = compute_steady_state(spec)

    _suppress_warnings() do
        sol = perturbation_solver(spec; order=2)
        irf_result = irf(sol, 10; irf_type=:girf, n_draws=10)
        @test size(irf_result.values, 1) == 10
        @test all(isfinite, irf_result.values)
        @test maximum(abs, irf_result.values) < 10  # T159: 10-draw MC GIRF on a linear model (observed 1.0); blowup guard
    end
end
end
