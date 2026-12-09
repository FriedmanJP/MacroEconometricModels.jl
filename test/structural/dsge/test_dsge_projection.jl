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

@testset "DSGE Chebyshev Projection & Collocation" begin

@testset "Projection Methods" begin

@testset "ProjectionSolution type" begin
    @test isdefined(MacroEconometricModels, :ProjectionSolution)
    @test ProjectionSolution <: Any
end

@testset "Quadrature" begin
    @testset "Gauss-Hermite nodes and weights" begin
        for n in [3, 5, 7]
            nodes, weights = MacroEconometricModels._gauss_hermite_nodes_weights(n)
            @test length(nodes) == n
            @test length(weights) == n
            # Weights sum to √π
            @test sum(weights) ≈ sqrt(π) atol=1e-12
            # Nodes are symmetric around 0
            @test sort(nodes) ≈ sort(-reverse(nodes)) atol=1e-12
        end
        # Error for n < 1
        @test_throws ArgumentError MacroEconometricModels._gauss_hermite_nodes_weights(0)
    end

    @testset "Gauss-Hermite polynomial exactness" begin
        nodes5, w5 = MacroEconometricModels._gauss_hermite_nodes_weights(5)
        # ∫ exp(-x²) dx = √π
        @test dot(w5, ones(5)) ≈ sqrt(π) atol=1e-12
        # ∫ x² exp(-x²) dx = √π/2
        @test dot(w5, nodes5.^2) ≈ sqrt(π) / 2 atol=1e-12
        # ∫ x⁴ exp(-x²) dx = 3√π/4
        @test dot(w5, nodes5.^4) ≈ 3 * sqrt(π) / 4 atol=1e-12
        # ∫ x⁸ exp(-x²) dx = 105√π/16 (degree 8 ≤ 2*5-1=9)
        @test dot(w5, nodes5.^8) ≈ 105 * sqrt(π) / 16 atol=1e-10
    end

    @testset "Gauss-Hermite scaled" begin
        Σ = [1.0 0.0; 0.0 1.0]
        nodes, weights = MacroEconometricModels._gauss_hermite_scaled(3, Σ)
        @test size(nodes) == (9, 2)
        @test length(weights) == 9
        # Weights sum to 1 (probability measure)
        @test sum(weights) ≈ 1.0 atol=1e-12
        # E[x_i] = 0
        for j in 1:2
            @test abs(dot(weights, nodes[:, j])) < 1e-12
        end
        # E[x_i²] = 1 (unit variance)
        for j in 1:2
            @test dot(weights, nodes[:, j].^2) ≈ 1.0 atol=1e-10
        end

        # Non-identity covariance
        Σ2 = [2.0 0.5; 0.5 1.0]
        nodes2, w2 = MacroEconometricModels._gauss_hermite_scaled(3, Σ2)
        @test sum(w2) ≈ 1.0 atol=1e-12
        # E[x₁²] = Σ₁₁ = 2
        @test dot(w2, nodes2[:, 1].^2) ≈ 2.0 atol=1e-10
        # E[x₂²] = Σ₂₂ = 1
        @test dot(w2, nodes2[:, 2].^2) ≈ 1.0 atol=1e-10
        # E[x₁ x₂] = Σ₁₂ = 0.5
        @test dot(w2, nodes2[:, 1] .* nodes2[:, 2]) ≈ 0.5 atol=1e-10
    end

    @testset "Monomial rule" begin
        for n_eps in [1, 2, 3, 5]
            nodes, weights = MacroEconometricModels._monomial_nodes_weights(n_eps)
            @test size(nodes, 1) == 2 * n_eps + 1
            @test size(nodes, 2) == n_eps
            @test length(weights) == 2 * n_eps + 1
            # Weights sum to 1
            @test sum(weights) ≈ 1.0 atol=1e-12
            # E[x_j] = 0
            for j in 1:n_eps
                @test dot(weights, nodes[:, j]) ≈ 0.0 atol=1e-12
            end
            # E[x_j²] = 1
            for j in 1:n_eps
                @test dot(weights, nodes[:, j].^2) ≈ 1.0 atol=1e-12
            end
        end
        # Error for n_eps < 1
        @test_throws ArgumentError MacroEconometricModels._monomial_nodes_weights(0)
    end
end

@testset "Chebyshev basis" begin
    @testset "Chebyshev nodes" begin
        nodes = MacroEconometricModels._chebyshev_nodes(5)
        @test length(nodes) == 5
        @test nodes[1] ≈ 1.0 atol=1e-14
        @test nodes[5] ≈ -1.0 atol=1e-14
        @test nodes[3] ≈ 0.0 atol=1e-14
        @test all(-1 .<= nodes .<= 1)
        # Error for n < 2
        @test_throws ArgumentError MacroEconometricModels._chebyshev_nodes(1)
    end

    @testset "Chebyshev polynomial evaluation" begin
        x = 0.5
        vals = MacroEconometricModels._chebyshev_eval(x, 4)
        @test vals[1] ≈ 1.0 atol=1e-14       # T_0
        @test vals[2] ≈ 0.5 atol=1e-14       # T_1
        @test vals[3] ≈ 2*0.25 - 1 atol=1e-14 # T_2 = -0.5
        @test vals[4] ≈ 4*0.125 - 3*0.5 atol=1e-14  # T_3 = 4x^3-3x
        @test length(vals) == 5  # T_0 through T_4

        # Boundary values: T_n(1) = 1 for all n
        vals1 = MacroEconometricModels._chebyshev_eval(1.0, 5)
        @test all(v -> v ≈ 1.0, vals1)

        # Boundary values: T_n(-1) = (-1)^n
        valsm1 = MacroEconometricModels._chebyshev_eval(-1.0, 5)
        for k in 0:5
            @test valsm1[k + 1] ≈ (-1.0)^k atol=1e-14
        end
    end

    @testset "Scale/unscale round-trip" begin
        bounds = [1.0 5.0; -2.0 3.0]
        x_phys = [3.0, 0.5]
        z = MacroEconometricModels._scale_to_unit(x_phys, bounds)
        @test all(-1 .<= z .<= 1)
        x_back = MacroEconometricModels._scale_from_unit(z, bounds)
        @test x_back ≈ x_phys atol=1e-14

        # Boundary checks
        x_lo = [1.0, -2.0]
        @test MacroEconometricModels._scale_to_unit(x_lo, bounds) ≈ [-1.0, -1.0] atol=1e-14
        x_hi = [5.0, 3.0]
        @test MacroEconometricModels._scale_to_unit(x_hi, bounds) ≈ [1.0, 1.0] atol=1e-14

        # Matrix versions
        X_phys = [3.0 0.5; 1.0 -2.0; 5.0 3.0]
        Z = MacroEconometricModels._scale_to_unit(X_phys, bounds)
        @test size(Z) == (3, 2)
        X_back = MacroEconometricModels._scale_from_unit(Z, bounds)
        @test X_back ≈ X_phys atol=1e-14
    end

    @testset "Tensor-product basis matrix" begin
        nodes1d = MacroEconometricModels._chebyshev_nodes(3)
        X = reshape(nodes1d, 3, 1)
        mi = reshape([0; 1; 2], 3, 1)
        B = MacroEconometricModels._chebyshev_basis_multi(X, mi)
        @test size(B) == (3, 3)
        @test cond(B) < 100

        # 2D test
        nodes2d, mi2d = MacroEconometricModels._tensor_grid(2, 2)
        B2d = MacroEconometricModels._chebyshev_basis_multi(nodes2d, mi2d)
        @test size(B2d) == (9, 9)
        @test cond(B2d) < 1e6  # should be reasonably conditioned
    end
end

@testset "Grid construction" begin
    @testset "Tensor grid" begin
        for nx in [1, 2, 3]
            degree = 3
            nodes, mi = MacroEconometricModels._tensor_grid(nx, degree)
            expected_nodes = (degree + 1)^nx
            @test size(nodes, 1) == expected_nodes
            @test size(nodes, 2) == nx
            @test size(mi, 1) == expected_nodes
            @test size(mi, 2) == nx
            @test all(-1 .<= nodes .<= 1)
            @test all(0 .<= mi .<= degree)
        end
    end

    @testset "Smolyak grid" begin
        for (nx, mu) in [(2, 2), (2, 3), (3, 2)]
            nodes, mi = MacroEconometricModels._smolyak_grid(nx, mu)
            tensor_nodes, _ = MacroEconometricModels._tensor_grid(nx, mu + nx)
            # Smolyak grid should have fewer points than the full tensor grid
            @test size(nodes, 1) < size(tensor_nodes, 1)
            @test size(nodes, 2) == nx
            @test all(-1 .<= nodes .<= 1)
        end

        # 2D mu=1: known node count
        nodes_21, mi_21 = MacroEconometricModels._smolyak_grid(2, 1)
        @test size(nodes_21, 2) == 2
        @test size(nodes_21, 1) >= 5  # at least the cross pattern
    end
end

@testset "Linear AR(1) projection" begin
    spec = @model DSGEMod191 begin
        @parameters ρ = 0.9 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec = compute_steady_state(spec)

    sol = solve(spec; method=:projection, degree=5, verbose=false)

    @test sol isa MacroEconometricModels.ProjectionSolution
    @test sol.converged
    @test sol.residual_norm < 1e-8
    @test sol.method == :projection
    @test sol.iterations <= 10

    # evaluate_policy at steady state should return steady state
    y_ss = evaluate_policy(sol, [0.0])
    @test length(y_ss) == 1
    @test abs(y_ss[1]) < 1e-6

    # Linear model: projection should recover linear policy
    pert_sol = solve(spec; method=:gensys)
    for x_val in [-0.02, -0.01, 0.0, 0.01, 0.02]
        y_proj = evaluate_policy(sol, [x_val])
        y_pert = pert_sol.G1[1, 1] * x_val  # linear: y = G1 * x (deviation)
        @test abs(y_proj[1] - y_pert) < 1e-4
    end

    # max_euler_error should be small
    euler_err = max_euler_error(sol; n_test=100, rng=Random.Xoshiro(42))
    @test euler_err < 1e-6
end

@testset "Projection simulate and irf" begin
    spec = @model DSGEMod192 begin
        @parameters ρ = 0.9 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:projection, degree=5, verbose=false)

    # simulate returns T × n matrix (one shared rng ⇒ same stream as the old seed!(42))
    rng = Random.Xoshiro(42)
    Y_sim = simulate(sol, 100; rng=rng)
    @test size(Y_sim) == (100, 1)
    @test all(abs.(Y_sim) .< 1.0)

    # simulate with explicit shock_draws
    shocks = zeros(50, 1)
    shocks[1, 1] = 1.0
    Y_det = simulate(sol, 50; shock_draws=shocks)
    @test size(Y_det) == (50, 1)

    # irf returns ImpulseResponse
    irfs = irf(sol, 20; n_sim=200, rng=rng)
    @test irfs isa ImpulseResponse
    @test size(irfs.values) == (20, 1, 1)
    # First period: should be close to σ = 0.01 (impact of unit shock)
    @test abs(irfs.values[1, 1, 1] - 0.01) < 0.005
    # IRF should decay
    @test abs(irfs.values[20, 1, 1]) < abs(irfs.values[1, 1, 1])
end

@testset "Projection GIRF reproducibility (#217)" begin
    spec = @model DSGEMod193 begin
        @parameters ρ = 0.9 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:projection, degree=5, verbose=false)
    # GIRF is reproducible for a fixed rng (per-rep Xoshiro seeds derive from it)
    ir1 = irf(sol, 15; n_sim=100, rng=Random.Xoshiro(217))
    ir2 = irf(sol, 15; n_sim=100, rng=Random.Xoshiro(217))
    @test ir1.values == ir2.values
    # h=0 (t=1) response is deterministic — independent of n_sim / rng (no future shock yet)
    ir3 = irf(sol, 15; n_sim=300, rng=Random.Xoshiro(999))
    @test ir1.values[1, 1, 1] ≈ ir3.values[1, 1, 1] atol = 1e-12
end

@testset "ProjectionSolution.impact cached (#225)" begin
    M = MacroEconometricModels
    spec = @model DSGEMod194 begin
        @parameters ρ = 0.9 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:projection, degree=5, verbose=false)
    # the cached field equals a fresh companion-QZ solve (what irf/simulate used to recompute)
    @test sol.impact ≈ M._gensys_qz(sol.spec, sol.linear).impact
    @test size(sol.impact) == (nvars(sol), nshocks(sol))
    # simulate/irf now read sol.impact; zero shocks ⇒ stay at steady state
    @test all(abs.(simulate(sol, 30; shock_draws=zeros(30, 1))) .< 1e-8)
end

@testset "Collocation QR step == normal equations (#225 part 2)" begin
    M = MacroEconometricModels
    rng = Random.Xoshiro(2252)
    # For the same well-conditioned Jacobian and residual, the column-pivoted QR least-squares
    # step equals the former J'J normal-equations step to tight tolerance (the collocation
    # Newton solver now uses the QR form to avoid squaring cond(J)).
    m = 20
    J = Matrix{Float64}(2.0I, m, m) .+ 0.3 .* randn(rng, m, m)   # well-conditioned, square
    R = randn(rng, m)
    delta_qr = -(qr(J, ColumnNorm()) \ R)
    delta_ne = -(M.robust_inv(J' * J) * (J' * R))
    @test delta_qr ≈ delta_ne rtol = 1e-8

    # End-to-end: the reused-Jacobian + QR solver still converges to a small residual.
    spec = @model DSGEMod195 begin
        @parameters ρ = 0.9 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:projection, degree=5, verbose=false)
    @test sol.converged
    @test sol.residual_norm < 1e-8
end

@testset "API integration" begin
    spec = @model DSGEMod196 begin
        @parameters ρ = 0.9 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec = compute_steady_state(spec)

    @testset "show() works" begin
        sol = solve(spec; method=:projection, degree=3, verbose=false)
        io = IOBuffer()
        show(io, sol)
        output = String(take!(io))
        @test occursin("Projection", output)
        @test occursin("Chebyshev", output) || occursin("projection", lowercase(output))
        @test occursin("Converged", output)
    end

    @testset "Grid auto-selection" begin
        sol = solve(spec; method=:projection, degree=3, grid=:auto, verbose=false)
        @test sol.grid_type == :tensor  # 1 state → tensor
    end

    @testset "Quadrature auto-selection" begin
        sol = solve(spec; method=:projection, degree=3, quadrature=:auto, verbose=false)
        @test sol.quadrature == :gauss_hermite  # 1 shock → GH
    end

    @testset "Accessors" begin
        sol = solve(spec; method=:projection, degree=3, verbose=false)
        @test nvars(sol) == 1
        @test nshocks(sol) == 1
        @test MacroEconometricModels.nstates(sol) >= 1
        @test MacroEconometricModels.ncontrols(sol) >= 0
        @test is_determined(sol) == sol.converged
        @test is_stable(sol) == sol.converged
    end

    @testset "evaluate_policy matrix input" begin
        sol = solve(spec; method=:projection, degree=3, verbose=false)
        X_mat = reshape([-0.02, -0.01, 0.0, 0.01, 0.02], 5, 1)
        Y = evaluate_policy(sol, X_mat)
        @test size(Y) == (5, 1)
        # Each row should match single-point evaluation
        for i in 1:5
            y_single = evaluate_policy(sol, [X_mat[i, 1]])
            @test Y[i, 1] ≈ y_single[1] atol=1e-14
        end
    end

    @testset "Backward compatibility" begin
        sol_gensys = solve(spec; method=:gensys)
        @test sol_gensys isa DSGESolution
        sol_bk = solve(spec; method=:blanchard_kahn)
        @test sol_bk isa DSGESolution
        sol_pert = solve(spec; method=:perturbation, order=2)
        @test sol_pert isa PerturbationSolution
    end

    @testset "Projection threaded matches sequential" begin
        sol_seq = solve(spec; method=:projection, degree=3, threaded=false, verbose=false)
        sol_par = solve(spec; method=:projection, degree=3, threaded=true, verbose=false)

        @test sol_seq.converged
        @test sol_par.converged

        for x_val in [-0.02, 0.0, 0.02]
            y_seq = evaluate_policy(sol_seq, [x_val])
            y_par = evaluate_policy(sol_par, [x_val])
            @test abs(y_seq[1] - y_par[1]) < 1e-6
        end
    end
end

@testset "Nonlinear growth model" begin
    # Neoclassical growth model (standard timing: k[t-1] is beginning-of-period capital)
    # Euler: c[t]^(-γ) = β * c[t+1]^(-γ) * (α * k[t]^(α-1) + 1 - δ)
    # Resource: k[t] = k[t-1]^α + (1-δ)*k[t-1] - c[t] + σ_e*ε[t]
    spec = @model DSGEMod197 begin
        @parameters begin
            α = 0.36
            β = 0.99
            δ = 0.025
            γ = 2.0
            σ_e = 0.01
        end
        @variables k, c
        @shocks ε
        @equations begin
            c[t]^(-γ) - β * c[t+1]^(-γ) * (α * k[t]^(α - 1) + 1 - δ) = 0
            k[t] - k[t-1]^α - (1 - δ) * k[t-1] + c[t] - σ_e * ε[t] = 0
        end
        @steady_state begin
            local k_ss = (α / (1/β - 1 + δ))^(1 / (1 - α))
            local c_ss = k_ss^α - δ * k_ss
            k = k_ss
            c = c_ss
        end
    end
    spec = compute_steady_state(spec)
    k_ss = spec.values[1]
    c_ss = spec.values[2]

    sol = solve(spec; method=:projection, degree=5, scale=3.0, verbose=false, tol=1e-3)

    @test sol isa ProjectionSolution
    @test sol.converged
    @test sol.residual_norm < 1e-3

    # Policy at SS should return approximately SS
    y_at_ss = evaluate_policy(sol, [k_ss])
    @test abs(y_at_ss[1] - k_ss) / k_ss < 0.01  # within 1%
    @test abs(y_at_ss[2] - c_ss) / c_ss < 0.01

    # Euler error check
    euler_err = max_euler_error(sol; n_test=200, rng=Random.Xoshiro(123))
    @test euler_err < 1e-2
end

@testset "Projection vs perturbation accuracy" begin
    spec = @model DSGEMod198 begin
        @parameters begin
            α = 0.36
            β = 0.99
            δ = 0.025
            γ = 2.0
            σ_e = 0.05
        end
        @variables k, c
        @shocks ε
        @equations begin
            c[t]^(-γ) - β * c[t+1]^(-γ) * (α * k[t]^(α - 1) + 1 - δ) = 0
            k[t] - k[t-1]^α - (1 - δ) * k[t-1] + c[t] - σ_e * ε[t] = 0
        end
        @steady_state begin
            local k_ss = (α / (1/β - 1 + δ))^(1 / (1 - α))
            local c_ss = k_ss^α - δ * k_ss
            k = k_ss
            c = c_ss
        end
    end
    spec = compute_steady_state(spec)

    sol_proj = solve(spec; method=:projection, degree=5, scale=3.0, verbose=false, tol=1e-3)
    sol_pert = solve(spec; method=:gensys)

    k_ss = spec.values[1]
    c_ss = spec.values[2]

    # Both agree near steady state
    y_proj_ss = evaluate_policy(sol_proj, [k_ss])
    @test abs(y_proj_ss[1] - k_ss) / k_ss < 0.01
    @test abs(y_proj_ss[2] - c_ss) / c_ss < 0.01

    # At state bounds, projection and perturbation should both produce valid values
    k_low = sol_proj.state_bounds[1, 1]
    y_proj_low = evaluate_policy(sol_proj, [k_low])

    # Perturbation: G1 maps full y_{t-1} deviations to y_t deviations
    state_idx = sol_proj.state_indices
    y_lag_dev = zeros(length(spec.values))
    y_lag_dev[state_idx[1]] = k_low - k_ss
    y_pert_low = sol_pert.G1 * y_lag_dev .+ [k_ss, c_ss]

    # Both should produce valid (finite) values
    # T159: kept — state-bounds smoke (approximations diverge off-SS by design); near-SS agreement pinned above at 1%.
    @test all(isfinite.(y_proj_low))
    @test all(isfinite.(y_pert_low))
    @test length(y_proj_low) == 2
    @test length(y_pert_low) == 2
end

end # Projection Methods


@testset "projection.jl: tensor grid collocation" begin
    _suppress_warnings() do
        spec = @model testdsgecoverage21 begin
            @parameters rho = 0.9
            @variables y
            @shocks e
            @equations begin
                y[t] = rho * y[t-1] + e[t]
            end
        end
        spec = compute_steady_state(spec)

        sol = MacroEconometricModels.collocation_solver(spec; degree=3, grid=:tensor,
                                  quadrature=:gauss_hermite, n_quad=3,
                                  max_iter=5, tol=1e-4)
        @test sol isa ProjectionSolution{Float64}
        @test sol.grid_type == :tensor
        @test sol.quadrature == :gauss_hermite
        @test sol.method == :projection
    end
end

@testset "projection.jl: monomial quadrature" begin
    _suppress_warnings() do
        spec = @model testdsgecoverage22 begin
            @parameters rho = 0.9
            @variables y
            @shocks e
            @equations begin
                y[t] = rho * y[t-1] + e[t]
            end
        end
        spec = compute_steady_state(spec)

        sol = MacroEconometricModels.collocation_solver(spec; degree=3, grid=:tensor,
                                  quadrature=:monomial,
                                  max_iter=5, tol=1e-4)
        @test sol.quadrature == :monomial
    end
end

@testset "projection.jl: evaluate_policy" begin
    local sol_eval  # declared outside _suppress so it's accessible later

    _suppress_warnings() do
        spec = @model testdsgecoverage23 begin
            @parameters rho = 0.9
            @variables y
            @shocks e
            @equations begin
                y[t] = rho * y[t-1] + e[t]
            end
        end
        spec = compute_steady_state(spec)

        sol_eval = MacroEconometricModels.collocation_solver(spec; degree=3, max_iter=5, tol=1e-4)

        # Single point evaluation
        y_val = evaluate_policy(sol_eval, [0.0])
        @test length(y_val) == 1
        @test all(isfinite, y_val)
        @test y_val ≈ [0.0] atol = 1e-8  # T159: AR(1) policy y = ρx ⇒ y(0) = 0 (observed -1.1e-12, converged)

        # Multi-point evaluation
        X = reshape([0.0, 0.1, -0.1], 3, 1)
        Y = evaluate_policy(sol_eval, X)
        @test size(Y) == (3, 1)
    end

    # Out-of-bounds extrapolation (test outside _suppress so the warning is
    # visible; @test_logs, not @test_warn: the warning carries maxlog=1 on the
    # shared global logger, so any earlier extrapolation warning anywhere in
    # the threaded suite would exhaust it and fd-capture would see nothing)
    big_state = [sol_eval.state_bounds[1, 2] * 2.0]
    @test_logs (:warn, r"extrapolating") evaluate_policy(sol_eval, big_state)
end

@testset "projection.jl: max_euler_error" begin
    _suppress_warnings() do
        spec = @model testdsgecoverage24 begin
            @parameters rho = 0.9
            @variables y
            @shocks e
            @equations begin
                y[t] = rho * y[t-1] + e[t]
            end
        end
        spec = compute_steady_state(spec)

        sol = MacroEconometricModels.collocation_solver(spec; degree=3, max_iter=5, tol=1e-4)
        err = max_euler_error(sol; n_test=20, rng=Random.Xoshiro(42))
        # T159: kept — nonnegativity below is the pin for an error norm.
        @test isfinite(err)
        @test err >= 0
    end
end

@testset "projection.jl: invalid grid/quadrature" begin
    spec = @model testdsgecoverage25 begin
        @parameters rho = 0.9
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec = compute_steady_state(spec)
    @test_throws ArgumentError MacroEconometricModels.collocation_solver(spec; grid=:bad_grid)
    @test_throws ArgumentError MacroEconometricModels.collocation_solver(spec; quadrature=:bad_quad)
end
end
