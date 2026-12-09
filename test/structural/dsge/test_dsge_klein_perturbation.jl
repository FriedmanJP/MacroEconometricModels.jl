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

@testset "DSGE Klein (2000) & Perturbation Orders 1-2" begin

@testset "Klein (2000) Solver (#49)" begin
    @testset "Predetermined variable detection" begin
        # AR(1): y[t] = ρ*y[t-1] + σ*ε[t] — 1 predetermined
        spec = @model DSGEMod143 begin
            @parameters ρ = 0.9 σ = 1.0
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        ld = linearize(spec)
        @test MacroEconometricModels._count_predetermined(ld) == 1

        # Purely forward-looking: x[t] = β*x[t+1] + ε[t] — 0 predetermined
        spec2 = @model DSGEMod144 begin
            @parameters β = 0.5 σ = 1.0
            @variables x
            @shocks ε
            @equations begin
                x[t] = β * x[t+1] + σ * ε[t]
            end
        end
        spec2 = compute_steady_state(spec2)
        ld2 = linearize(spec2)
        @test MacroEconometricModels._count_predetermined(ld2) == 0

        # NK model: 2 equations, 1 predetermined (y[t-1])
        spec3 = @model DSGEMod145 begin
            @parameters begin
                β = 0.99
                κ = 0.5
                φ_π = 1.5
                ρ = 0.8
                σ = 0.01
            end
            @variables π, y
            @shocks ε
            @equations begin
                π[t] = β * π[t+1] + κ * y[t] + σ * ε[t]
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec3 = compute_steady_state(spec3)
        ld3 = linearize(spec3)
        @test MacroEconometricModels._count_predetermined(ld3) == 1
    end

    @testset "Equivalence with gensys — AR(1)" begin
        spec = @model DSGEMod146 begin
            @parameters ρ = 0.9 σ = 1.0
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)

        sol_g = solve(spec; method=:gensys)
        sol_k = solve(spec; method=:klein)

        @test sol_k.method == :klein
        @test is_determined(sol_k)
        @test sol_k.G1 ≈ sol_g.G1 atol=1e-8
        @test sol_k.impact ≈ sol_g.impact atol=1e-8
        @test sol_k.C_sol ≈ sol_g.C_sol atol=1e-8
    end

    @testset "Equivalence with gensys — forward-looking" begin
        spec = @model DSGEMod147 begin
            @parameters β = 0.5 σ = 1.0
            @variables x
            @shocks ε
            @equations begin
                x[t] = β * x[t+1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)

        sol_g = solve(spec; method=:gensys)
        sol_k = solve(spec; method=:klein)

        # Companion-QZ Klein is determinate here (unique bounded solution), agreeing
        # with gensys; the stable solvent is G = 0 (no state persistence).
        @test is_determined(sol_k)
        @test is_determined(sol_g)
        @test sol_k.eu == sol_g.eu
        @test sol_k.G1 ≈ sol_g.G1 atol=1e-8
        @test sol_k.impact ≈ sol_g.impact atol=1e-8
    end

    @testset "Equivalence with gensys — NK 3-equation" begin
        spec = @model DSGEMod148 begin
            @parameters begin
                β = 0.99
                κ = 0.3
                φ_π = 1.5
                φ_y = 0.125
                ρ_v = 0.5
                σ_v = 0.25
            end
            @variables π, y, i
            @shocks ε_v
            @equations begin
                π[t] = β * π[t+1] + κ * y[t]
                y[t] = y[t+1] - (i[t] - π[t+1]) + σ_v * ε_v[t]
                i[t] = φ_π * π[t] + φ_y * y[t] + ρ_v * ε_v[t]
            end
            @steady_state begin
                π = 0.0
                y = 0.0
                i = 0.0
            end
        end
        spec = compute_steady_state(spec)

        sol_g = solve(spec; method=:gensys)
        sol_k = solve(spec; method=:klein)

        # Determinate NK model: Klein and gensys agree on solution and determinacy.
        @test is_determined(sol_k)
        @test sol_k.eu == sol_g.eu
        @test sol_k.G1 ≈ sol_g.G1 atol=1e-6
        @test sol_k.impact ≈ sol_g.impact atol=1e-6
    end

    @testset "BK condition — eu flags" begin
        # Determined model
        spec = @model DSGEMod149 begin
            @parameters ρ = 0.9 σ = 1.0
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        sol = solve(spec; method=:klein)
        @test sol.eu == [1, 1]

        # Explosive model: ρ > 1 with no forward-looking vars
        spec2 = @model DSGEMod150 begin
            @parameters ρ = 1.5 σ = 1.0
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec2 = compute_steady_state(spec2)
        sol2 = solve(spec2; method=:klein)
        @test sol2.eu[1] == 0  # no stable solution
    end

    @testset "Downstream: simulate, irf, fevd" begin
        spec = @model DSGEMod151 begin
            @parameters ρ = 0.9 σ = 1.0
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        sol = solve(spec; method=:klein)

        # Simulate
        sim = simulate(sol, 100; shock_draws=zeros(100, 1))
        @test size(sim) == (100, 1)
        @test all(abs.(sim) .< 1e-10)  # zero shocks → stays at SS (≈ 0)

        # IRF
        ir = irf(sol, 20)
        @test length(ir.variables) == 1
        @test ir.variables == ["y"]
        @test ir.values[1, 1, 1] ≈ 1.0 atol=0.01  # σ=1 impact

        # FEVD
        fv = fevd(sol, 20)
        @test length(fv.variables) == 1
        @test all(fv.proportions[:, 1, :] .≈ 1.0)  # single shock = 100%
    end

    @testset "Augmented model compatibility (#54)" begin
        econ = @model DSGEMod152 begin
            @parameters a1 = 0.5 a2 = 0.3 σ = 1.0
            @variables y
            @shocks ε
            @equations begin
                y[t] = a1 * y[t-1] + a2 * y[t-2] + σ * ε[t]
            end
            @steady_state begin
                y = 0.0
            end
        end
        spec = compute_steady_state(econ)
        @test MacroEconometricModels._economy_to_compiled_spec(econ, spec).augmented

        sol_g = solve(spec; method=:gensys)
        sol_k = solve(spec; method=:klein)

        @test is_determined(sol_k)
        @test sol_k.G1 ≈ sol_g.G1 atol=1e-8
        @test sol_k.impact ≈ sol_g.impact atol=1e-8

        # IRF should show only original variable
        ir = irf(sol_k, 20)
        @test length(ir.variables) == 1
        @test ir.variables == ["y"]
    end

    @testset "Display shows :klein method" begin
        spec = @model DSGEMod153 begin
            @parameters ρ = 0.9 σ = 1.0
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        sol = solve(spec; method=:klein)

        io = IOBuffer()
        show(io, sol)
        output = String(take!(io))
        @test occursin("klein", output)
    end
end

@testset "Higher-Order Perturbation (#48)" begin
    @testset "Order 1 equivalence with gensys" begin
        spec = @model DSGEMod154 begin
            @parameters ρ = 0.9 σ = 1.0
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)

        sol_g = solve(spec; method=:gensys)
        sol_p = solve(spec; method=:perturbation, order=1)

        @test sol_p isa MacroEconometricModels.PerturbationSolution
        @test sol_p.order == 1
        @test sol_p.method == :perturbation
        @test is_determined(sol_p)
        # First-order coefficients should match gensys
        # gensys G1[1,1] should equal hx[1,1] (state transition)
        @test sol_p.hx[1,1] ≈ sol_g.G1[1,1] atol=1e-6
    end

    @testset "Second-order AR(1)" begin
        spec = @model DSGEMod155 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)

        sol2 = solve(spec; method=:perturbation, order=2)

        @test sol2.order == 2
        @test is_determined(sol2)
        @test sol2.gxx !== nothing || sol2.hxx !== nothing
        @test sol2.hσσ !== nothing
        # For linear AR(1), second-order terms should be ~zero
        if sol2.hxx !== nothing
            @test maximum(abs.(sol2.hxx)) < 0.01
        end
    end

    @testset "State/control partition" begin
        spec = @model DSGEMod156 begin
            @parameters begin
                β = 0.99
                κ = 0.3
                φ_π = 1.5
                φ_y = 0.125
                ρ_v = 0.5
                σ_v = 0.25
            end
            @variables π, y, i
            @shocks ε_v
            @equations begin
                π[t] = β * π[t+1] + κ * y[t]
                y[t] = y[t+1] - (i[t] - π[t+1]) + σ_v * ε_v[t]
                i[t] = φ_π * π[t] + φ_y * y[t] + ρ_v * ε_v[t]
            end
            @steady_state begin
                π = 0.0
                y = 0.0
                i = 0.0
            end
        end
        spec = compute_steady_state(spec)
        ld = linearize(spec)
        s_idx, c_idx = MacroEconometricModels._state_control_indices(ld)
        # NK model: no predetermined variables (all forward-looking)
        @test length(s_idx) == 0
        @test length(c_idx) == 3
    end

    @testset "Display" begin
        spec = @model DSGEMod157 begin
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
    end

    @testset "Pruned simulation" begin
        spec = @model DSGEMod158 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        sol = solve(spec; method=:perturbation, order=2)

        # Zero-shock simulation stays near SS
        sim = simulate(sol, 100; shock_draws=zeros(100, 1))
        @test size(sim) == (100, 1)

        # Stochastic simulation doesn't explode
        sim2 = simulate(sol, 10000; rng=Random.Xoshiro(42))
        # T159: kept — the std < 1 bound below guards non-explosion.
        @test all(isfinite.(sim2))
        @test std(sim2[:, 1]) < 1.0

        # Antithetic shocks
        sim_anti = simulate(sol, 1000; antithetic=true, rng=Random.Xoshiro(42))
        @test size(sim_anti) == (1000, 1)
        @test all(isfinite.(sim_anti))
        @test abs(mean(sim_anti[:, 1]) - sol.steady_state[1]) < 0.005  # T159: antithetic mean ≈ SS (observed 2e-4)

        # IRF works
        ir = irf(sol, 20)
        @test length(ir.variables) == 1
        @test size(ir.values) == (20, 1, 1)

        # GIRF
        ir_g = irf(sol, 20; irf_type=:girf, n_draws=100)
        @test size(ir_g.values) == (20, 1, 1)

        # FEVD works
        fv = fevd(sol, 20)
        @test all(fv.proportions[:, 1, :] .≈ 1.0)  # single shock = 100%
    end

    @testset "Perturbation control IRF matches gensys at order 1 (S-01 / #119)" begin
        # Model WITH a control: a_t = ρ·a_{t-1} + σ·ε_t (state), c_t = α·a_t (control).
        # gx_state = G1[c,a] loads the LAGGED state, so the control impact must be α·σ,
        # not α·σ·(1+ρ) (double-counting the state channel).
        rho, sigma, alpha = 0.8, 0.5, 2.0
        spec = @model DSGEMod159 begin
            @parameters rho = 0.8 sigma = 0.5 alpha = 2.0
            @variables a, c
            @shocks eps
            @equations begin
                a[t] = rho * a[t-1] + sigma * eps[t]
                c[t] = alpha * a[t]
            end
            @steady_state begin
                a = 0.0
                c = 0.0
            end
        end
        spec = compute_steady_state(spec)
        psol = MacroEconometricModels.perturbation_solver(spec; order=1)
        gsol = solve(spec; method=:gensys)
        ir_p = irf(psol, 12)
        ir_g = irf(gsol, 12)
        c_idx = findfirst(==(:c), spec.economy.compiled.endog)
        @test ir_p.values[1, c_idx, 1] ≈ alpha * sigma atol=1e-10
        @test !isapprox(ir_p.values[1, c_idx, 1], alpha * sigma * (1 + rho); atol=1e-6)
        @test ir_p.values ≈ ir_g.values atol=1e-10   # full agreement, all vars & horizons
    end

    @testset "Collocation integrates next-period shocks, matching PFI (S-02 / #120)" begin
        # Nonlinear control policy c(y)=exp(y); w_t = β·E_t[c_{t+1}]. The precautionary effect
        # (E[c'] > c(E[y'])) enters only if the solver integrates over next-period shocks.
        # Pre-fix the collocation ignored its quadrature nodes and returned the certainty-
        # equivalent w = β, disagreeing with PFI (which the audit confirmed correct).
        rho, beta, sigma = 0.5, 0.95, 0.3
        spec = @model DSGEMod160 begin
            @parameters rho = 0.5 beta = 0.95 sigma = 0.3
            @variables y, c, w
            @shocks e
            @equations begin
                y[t] = rho * y[t-1] + sigma * e[t]
                c[t] = exp(y[t])
                w[t] = beta * c[t+1]
            end
            @steady_state begin
                y = 0.0
                c = 1.0
                w = beta
            end
        end
        spec = compute_steady_state(spec)
        wi = findfirst(==(:w), spec.economy.compiled.endog)
        solc = collocation_solver(spec; degree=6, grid=:tensor, quadrature=:gauss_hermite,
                                  n_quad=9, scale=4, max_iter=100, tol=1e-11)
        solp = pfi_solver(spec; degree=6, quadrature=:gauss_hermite, n_quad=9, scale=4,
                          max_iter=100, tol=1e-11)
        wc = MacroEconometricModels.evaluate_policy(solc, [0.0])[wi]
        wp = MacroEconometricModels.evaluate_policy(solp, [0.0])[wi]
        @test wc ≈ wp rtol=1e-3          # fixed collocation now agrees with the correct PFI
        @test wp > beta + 5e-3           # PFI reference has a genuine precautionary component
        @test wc > beta + 5e-3           # collocation captures it (pre-fix returned exactly β)
    end

    @testset "Closed-form moments" begin
        spec = @model DSGEMod161 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)

        # Compare first-order perturbation moments with existing analytical_moments
        sol1 = solve(spec; method=:gensys)
        sol_p1 = solve(spec; method=:perturbation, order=1)

        mom1 = analytical_moments(sol1; lags=1)
        mom_p1 = analytical_moments(sol_p1; lags=1)

        # Both should have same length: k*(k+1)/2 + k*lags = 1 + 1 = 2
        @test length(mom_p1) == length(mom1)

        # Variance should match: σ²/(1-ρ²) = 0.01²/(1-0.81) ≈ 5.2632e-4
        theoretical_var = 0.01^2 / (1 - 0.9^2)
        @test mom_p1[1] ≈ theoretical_var atol=1e-8
        @test mom_p1[1] ≈ mom1[1] atol=1e-8

        # Autocovariance at lag 1: ρ * variance
        theoretical_autocov = 0.9 * theoretical_var
        @test mom_p1[2] ≈ theoretical_autocov atol=1e-8
        @test mom_p1[2] ≈ mom1[2] atol=1e-8

        # Multiple lags
        mom_p1_3 = analytical_moments(sol_p1; lags=3)
        @test length(mom_p1_3) == 1 + 3  # k*(k+1)/2 + k*lags = 1 + 3

        # Second-order moments (simulation-based for order >= 2)
        sol2 = solve(spec; method=:perturbation, order=2)
        mom2 = analytical_moments(sol2; lags=1)
        # T159: kept — the ≈ 1st-order pin below guards 2nd-order moments on linear models.
        @test all(isfinite.(mom2))
        @test length(mom2) == length(mom1)
        # For a linear model, 2nd-order moments should be close to 1st-order
        @test mom2[1] ≈ mom1[1] atol=1e-3  # relaxed tolerance for simulation-based

        # Test _dlyap_doubling directly
        A = [0.9;;]  # 1x1 matrix
        B = [0.01^2;;]
        Sigma = MacroEconometricModels._dlyap_doubling(A, B)
        @test Sigma[1,1] ≈ theoretical_var atol=1e-10

        # Test _dlyap_doubling matches solve_lyapunov for multivariate case
        G1_test = [0.8 0.1; 0.05 0.7]
        impact_test = [0.01 0.0; 0.0 0.02]
        Sigma_kron = solve_lyapunov(G1_test, impact_test)
        Sigma_doub = MacroEconometricModels._dlyap_doubling(G1_test, impact_test * impact_test')
        @test Sigma_doub ≈ Sigma_kron atol=1e-10
    end

end

# =========================================================================
# 5. perturbation.jl -- order=1 path
# =========================================================================
@testset "perturbation.jl: order=1" begin
    spec = @model testdsgecoverage9 begin
        @parameters rho = 0.9
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = perturbation_solver(spec; order=1)
    @test sol isa PerturbationSolution{Float64}
    @test sol.order == 1
    @test sol.gxx === nothing
    @test sol.hxx === nothing
    @test sol.gσσ === nothing
    @test sol.hσσ === nothing

    # First-order IRF should work
    irf_result = irf(sol, 10)
    @test size(irf_result.values) == (10, 1, 1)
end

@testset "perturbation.jl: order=2" begin
    spec = @model testdsgecoverage10 begin
        @parameters rho = 0.9
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = perturbation_solver(spec; order=2)
    @test sol.order == 2
    @test sol.gxx !== nothing || sol.hxx !== nothing
end

@testset "perturbation.jl: order=3 works" begin
    spec = @model testdsgecoverage11 begin
        @parameters rho = 0.9
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = perturbation_solver(spec; order=3)
    @test sol.order == 3
end

@testset "perturbation.jl: multi-variable 2nd order" begin
    spec = @model testdsgecoverage12 begin
        @parameters rho = 0.9 beta = 0.99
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
        @test sol.order == 2
        @test size(sol.hx, 1) > 0  # has state rows
    end
end

# =========================================================================
# 6. pruning.jl -- simulate with GIRF and analytical_moments
# =========================================================================
@testset "pruning.jl: simulate order=1 perturbation" begin
    spec = @model testdsgecoverage13 begin
        @parameters rho = 0.9
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = perturbation_solver(spec; order=1)

    sim = simulate(sol, 100; rng=Random.Xoshiro(42))
    @test size(sim) == (100, 1)
    @test all(isfinite, sim)
    @test maximum(abs, sim) < 20  # T159: stationary AR(1) sim, sd ≈ 2.3 (observed 6.49); blowup guard
end

@testset "pruning.jl: simulate order=2 pruned" begin
    spec = @model testdsgecoverage14 begin
        @parameters rho = 0.9
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = perturbation_solver(spec; order=2)

    sim = simulate(sol, 100; rng=Random.Xoshiro(42))
    @test size(sim) == (100, 1)
    @test all(isfinite, sim)
    @test maximum(abs, sim) < 20  # T159: order-2 = order-1 on a linear model (observed 6.49); blowup guard

    # With custom shock draws
    shocks = randn(Random.Xoshiro(9005), 50, 1)
    sim2 = simulate(sol, 50; shock_draws=shocks)
    @test size(sim2) == (50, 1)

    # Antithetic variates
    sim3 = simulate(sol, 100; antithetic=true, rng=Random.Xoshiro(42))
    @test size(sim3) == (100, 1)
end

@testset "pruning.jl: GIRF path" begin
    spec = @model testdsgecoverage15 begin
        @parameters rho = 0.9
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = perturbation_solver(spec; order=2)

    # GIRF via irf function
    irf_girf = irf(sol, 10; irf_type=:girf, n_draws=20)
    @test size(irf_girf.values) == (10, 1, 1)
    @test all(isfinite, irf_girf.values)
    @test maximum(abs, irf_girf.values) < 2  # T159: AR(1) GIRF ≈ analytical ρ^h ≤ 1 (observed 1.0); MC-safe bound
end
end
