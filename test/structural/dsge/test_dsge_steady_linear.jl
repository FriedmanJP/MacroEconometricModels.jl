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

const AR1_SPEC_SIGMA_LOW = @model DSGEMod2 begin
    @parameters ρ = 0.9 σ = 0.01
    @variables y
    @shocks ε
    @equations begin
        y[t] = ρ * y[t-1] + σ * ε[t]
    end
end

@testset "DSGE Steady State, Linearization, Gensys & BK" begin

@testset "Steady state: AR(1)" begin
    spec = AR1_SPEC_SIGMA_LOW
    ss2 = steady_state(spec)
    @test ss2 isa EconomySteadyState
    @test length(ss2.values) == 1
    @test ss2.values[1] ≈ 0.0 atol=1e-6  # AR(1) SS = 0
end

@testset "Steady state: simple production" begin
    econ = @model DSGEMod18 begin
        @parameters α = 0.33 s = 0.3
        @variables y, k
        @shocks ε
        @equations begin
            y[t] = k[t - 1]^α + ε[t]
            k[t] = s * y[t]
        end
    end
    ss2 = steady_state(econ; initial_guess=[1.0, 0.3])
    @test length(ss2.values) == 2
    y_ss, k_ss = ss2.values
    @test y_ss ≈ k_ss^0.33 atol=1e-4
    @test k_ss ≈ 0.3 * y_ss atol=1e-4
end

@testset "Steady state: analytical" begin
    econ = @model DSGEMod19 begin
        @parameters ρ = 0.9
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t - 1] + ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    ss2 = steady_state(econ)
    @test ss2.values[1] ≈ 0.0
end

@testset "Steady state: ss_fn field on _CompiledSpec" begin
    spec = MacroEconometricModels._CompiledSpec{Float64}(
        [:y], [:ε], [:ρ],
        Dict(:ρ => 0.9),
        [:(y[t])], [identity],
        0, Int[], Float64[]
    )
    @test spec.ss_fn === nothing

    my_ss = (θ) -> [0.0]
    spec2 = MacroEconometricModels._CompiledSpec{Float64}(
        [:y], [:ε], [:ρ],
        Dict(:ρ => 0.9),
        [:(y[t])], [identity],
        0, Int[], Float64[], my_ss
    )
    @test spec2.ss_fn === my_ss
    @test spec2.ss_fn(spec2.param_values) == [0.0]
end

@testset "Steady state: auto-detect ss_fn on _CompiledSpec" begin
    spec = MacroEconometricModels._CompiledSpec{Float64}(
        [:y], [:ε], [:ρ],
        Dict(:ρ => 0.9),
        [:(y[t])], [identity],
        0, Int[], Float64[], (θ) -> [0.0]
    )
    spec2 = compute_steady_state(spec)
    @test spec2.steady_state[1] ≈ 0.0
    @test spec2.ss_fn !== nothing
end

@testset "Steady state: native Dogleg-TR solver (#987)" begin
    econ = AR1_SPEC_SIGMA_LOW
    ss2 = steady_state(econ)
    @test ss2.values[1] ≈ 0.0 atol=1e-6

    ss3 = steady_state(econ; solver=:native)
    @test ss3.values[1] ≈ 0.0 atol=1e-6

    # Hard nonlinear DSGE stress tests (CRRA γ=5, singular NK, domain boundary, infeasible)
    econ_crra = @model DSGEMod20 begin
        @parameters α = 0.36 β = 0.99 δ = 0.025 γ = 5.0
        @variables y, c, k
        @shocks ε
        @equations begin
            y[t] = k[t - 1]^α
            c[t] + k[t] - (1 - δ) * k[t - 1] = y[t]
            c[t]^(-γ) = β * c[t + 1]^(-γ) * (α * k[t]^(α - 1) + 1 - δ)
        end
    end
    ss_crra = steady_state(econ_crra; initial_guess=[1.0, 1.0, 1.0])
    k_true = (0.36 / (1 / 0.99 - 1 + 0.025))^(1 / (1 - 0.36))
    y_true = k_true^0.36
    c_true = y_true - 0.025 * k_true
    @test ss_crra.values ≈ [y_true, c_true, k_true] rtol=1e-7

    ss_bndry = steady_state(econ_crra; initial_guess=[0.5, 0.4, 0.05])
    @test ss_bndry.values ≈ [y_true, c_true, k_true] rtol=1e-6

    # Singular Jacobian (NK determinacy boundary φ_π = 1, φ_y = 0)
    econ_sing = @model DSGEMod21 begin
        @parameters begin
            β = 0.99
            κ = 0.1
            φ_π = 1.0
            φ_y = 0.0
            σ = 1.0
        end
        @variables y, π, i
        @shocks ε
        @equations begin
            y[t] = y[t + 1] - (1 / σ) * (i[t] - π[t + 1])
            π[t] = β * π[t + 1] + κ * y[t]
            i[t] = φ_π * π[t] + φ_y * y[t] + ε[t]
        end
    end
    ss_sing = steady_state(econ_sing; initial_guess=[0.2, 0.1, 0.1])
    @test all(isfinite, ss_sing.values)
    @test ss_sing.residual_norm < 1e-10
    @test ss_sing.values[3] ≈ ss_sing.values[2] atol=1e-10
    @test ss_sing.values[1] ≈ (0.01 / 0.1) * ss_sing.values[2] atol=1e-10

    # Infeasible system throws DSGESolveError cleanly
    econ_inf = @model DSGEMod22 begin
        @parameters c0 = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = y[t - 1] + c0 + ε[t]
        end
    end
    _suppress_warnings() do
        @test_throws DSGESolveError steady_state(econ_inf)
    end

    if !MacroEconometricModels._nonlinearsolve_available()
        @test_throws ArgumentError steady_state(econ; solver=:nonlinearsolve)
    end
end

@testset "Steady state: box-constrained" begin
    econ = @model DSGEMod23 begin
        @parameters ρ = 0.9 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t - 1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    ss_bound = steady_state(econ; constraints=[variable_bound(:y, lower=0.5)])
    @test ss_bound.values[1] ≈ 0.5 atol=0.05
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 4: Linearization
# ─────────────────────────────────────────────────────────────────────────────

@testset "Linearize: AR(1)" begin
    spec = @model DSGEMod24 begin
        @parameters ρ = 0.9 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
    end
    spec = compute_steady_state(spec)
    ld = linearize(spec)
    @test ld isa LinearDSGE{Float64}
    # For y_t = ρ*y_{t-1} + σ*ε_t → Γ₀ = [1], Γ₁ = [ρ], Ψ = [σ], Π = empty
    @test ld.Gamma0[1,1] ≈ 1.0 atol=1e-4
    @test ld.Gamma1[1,1] ≈ 0.9 atol=1e-4
    @test ld.Psi[1,1] ≈ 1.0 atol=1e-4
    @test size(ld.Pi, 2) == 0  # no forward-looking variables
end

@testset "Linearize: forward-looking" begin
    # x_t = 0.5 * E_t[x_{t+1}] + ε_t
    # Sims canonical augmented form: state = [x_t, ξ_t] with ξ_t = E_t[x_{t+1}],
    # Γ₀ = [1 -0.5; 1 0], Γ₁ = [0 0; 0 1], Ψ = [1; 0], Π = [0; 1].
    spec = @model DSGEMod25 begin
        @parameters β = 0.5
        @variables x
        @shocks ε
        @equations begin
            x[t] = β * x[t+1] + ε[t]
        end
    end
    spec = compute_steady_state(spec)
    ld = linearize(spec)
    @test size(ld.Gamma0) == (2, 2)
    @test size(ld.Pi) == (2, 1)  # 1 expectation error on auxiliary identity row
    @test ld.Pi[2, 1] ≈ 1.0 atol=1e-12
    @test ld.Gamma0[1, 2] ≈ -0.5 atol=1e-12
    res = gensys(ld.Gamma0, ld.Gamma1, ld.C, ld.Psi, ld.Pi)
    sol = solve(spec; method=:gensys)
    @test res.eu == sol.eu == [1, 1]
    @test res.G1[1:1, 1:1] ≈ sol.G1 atol=1e-12
    @test res.impact[1:1, :] ≈ sol.impact atol=1e-12
end

@testset "LinearDSGE show from linearize" begin
    spec = @model DSGEMod26 begin
        @parameters ρ = 0.9
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + ε[t]
        end
    end
    spec = compute_steady_state(spec)
    ld = linearize(spec)
    io = IOBuffer()
    show(io, ld)
    s = String(take!(io))
    @test occursin("Linearized DSGE", s)
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 5: Gensys Solver
# ─────────────────────────────────────────────────────────────────────────────

@testset "Gensys: AR(1) model" begin
    spec = @model DSGEMod27 begin
        @parameters ρ = 0.9 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:gensys)
    @test sol isa DSGESolution{Float64}
    @test is_determined(sol)
    @test sol.G1[1,1] ≈ 0.9 atol=1e-4
    @test sol.impact[1,1] ≈ 1.0 atol=1e-4
end

@testset "Gensys: forward-looking model" begin
    # x_t = 0.5 * E_t[x_{t+1}] + ε_t
    # Forward iteration (iid shock): x_t = Σ_{j=0}^∞ 0.5^j E_t[ε_{t+j}] = ε_t
    # So G1 = 0 (no state persistence), impact = 1.0
    spec = @model DSGEMod28 begin
        @parameters β = 0.5
        @variables x
        @shocks ε
        @equations begin
            x[t] = β * x[t+1] + ε[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:gensys)
    @test is_determined(sol)
    # G1 should be 0 (no state persistence), impact should be 1.0
    @test abs(sol.G1[1,1]) < 0.1
    @test sol.impact[1,1] ≈ 1.0 atol=0.1
end

@testset "Gensys: existence/uniqueness flags" begin
    spec = @model DSGEMod29 begin
        @parameters ρ = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + ε[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:gensys)
    @test sol.eu[1] == 1  # exists
    @test sol.eu[2] == 1  # unique
end

@testset "Exposed div/cluster_tol + UC stability gate (#222/#213)" begin
    M = MacroEconometricModels
    d = 1.0 + 1e-8
    # --- _place_divhat: nominal div preserved (Sims convention); warn only on clustering (#222) ---
    @test M._place_divhat([0.5, 1.5], d, 1e-6) == d          # well-separated → nominal
    @test M._place_divhat([0.3, 0.9], d, 1e-6) == d          # all stable → nominal
    @test M._place_divhat(Float64[], d, 1e-6) == d           # empty → nominal
    @test M._place_divhat([0.5, 1.0, 2.0], d, 1e-6) == d     # a lone unit root is left to div
    for m in (1.0, 1.0 - 1e-12, 1.0 + 1e-12)                 # isolated near-unit root: no warn, nominal
        @test M._place_divhat([0.5, m], d, 1e-6) == d
    end
    @test_logs (:warn,) match_mode = :any M._place_divhat([1.0, 1.0 - 5e-7, 0.5], d, 1e-6)  # cluster → warn

    # --- div forwarding flips the stable-root count (#222) ---
    # scalar quadratic G² - 1.5G + 0.5 = (G-0.5)(G-1.0): companion roots {0.5, 1.0}
    args = (reshape([-1.5], 1, 1), reshape([0.5], 1, 1), reshape([1.0], 1, 1), reshape([1.0], 1, 1))
    @test M._solve_qz_quadratic(args...; div=1.5).n_stable == 2   # both roots below 1.5
    @test M._solve_qz_quadratic(args...; div=0.9).n_stable == 1   # only 0.5 below 0.9

    # --- solve() forwards div; klein and gensys agree ---
    spec = @model DSGEMod30 begin
        @parameters ρ = 0.9 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
    end
    spec = compute_steady_state(spec)
    @test solve(spec; method=:gensys).eu == solve(spec; method=:klein).eu == [1, 1]
    @test solve(spec; method=:gensys, div=0.5).eu == [0, 0]  # custom div excludes the 0.9 root

    # --- #213: any accepted first-order G1 is stable (max|eigvals| < div) ---
    sol = solve(spec; method=:gensys)
    @test maximum(abs.(eigvals(sol.G1))) < d
    @test is_determined(sol)
end

@testset "Lyapunov doubling (#220)" begin
    M = MacroEconometricModels
    # scalar AR(1): Σ = s²/(1-a²)
    @test M.solve_lyapunov(reshape([0.9], 1, 1), reshape([1.0], 1, 1))[1, 1] ≈ 1 / (1 - 0.81) rtol = 1e-10
    # near-unit-root does NOT throw (a=0.999 → ≈500.25)
    @test M.solve_lyapunov(reshape([0.999], 1, 1), reshape([1.0], 1, 1))[1, 1] ≈ 1 / (1 - 0.999^2) rtol = 1e-8
    # matrix case: doubling matches the dense kron solution
    rng = Random.Xoshiro(220)
    n = 6
    G = randn(rng, n, n)
    G ./= (2 * opnorm(G))                       # spectral radius ≤ 0.5 < 1
    Bm = randn(rng, n, 2)
    Sig = M.solve_lyapunov(G, Bm)
    Q = Bm * Bm'
    Sig_ref = reshape((Matrix{Float64}(I, n * n, n * n) - kron(G, G)) \ vec(Q), n, n)
    @test Sig ≈ (Sig_ref + Sig_ref') / 2 rtol = 1e-8
    @test issymmetric(Sig)
    # genuine unit root → throw (no unconditional covariance)
    @test_throws ArgumentError M.solve_lyapunov(reshape([1.0], 1, 1), reshape([1.0], 1, 1))
end

@testset "Steady-state residual guard + cached eigenvalues (#214/#224)" begin
    M = MacroEconometricModels
    # #214: a nonlinear model with NO real steady state (y = y² + 1) must be rejected, not
    # returned as a silently-wrong SS.
    spec_bad = @model DSGEMod49 begin
        @parameters c = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = y[t-1]^2 + c + ε[t]
        end
    end
    @test_throws M.DSGESolveError compute_steady_state(spec_bad)

    # #816: infeasible SS must be DSGESolveError, not LinearSolve world-age MethodError
    spec_816 = @model DSGEMod50 begin
        @parameters sigma = 0.01
        @variables Y
        @shocks e
        @equations begin
            Y[t] = Y[t-1]^2 + 2 + sigma * e[t]
        end
    end
    err816 = try
        compute_steady_state(spec_816)
        nothing
    catch e
        e
    end
    @test err816 isa M.DSGESolveError
    @test occursin("did not converge", sprint(showerror, err816)) ||
          occursin("equilibrium conditions", sprint(showerror, err816))
    @test !(err816 isa MethodError)

    # S-17 (#224): is_stable / show read the cached eigenvalues, equal to recomputing eigvals(G1)
    spec = @model DSGEMod51 begin
        @parameters ρ = 0.9 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:gensys)
    @test maximum(abs.(sol.eigenvalues)) ≈ maximum(abs.(eigvals(sol.G1)))
    @test M.is_stable(sol) == (maximum(abs.(eigvals(sol.G1))) < 1.0)
    @test M.is_stable(sol)
end

@testset "Solvers route through companion-QZ core (T112 #211)" begin
    # For a forward-looking model the raw gensys pencil drops the lead Jacobian and mis-counts
    # determinacy; the perturbation/projection solvers now route through _solve_qz_quadratic, so
    # their determinacy flag matches solve(:gensys).
    spec = @model DSGEMod52 begin
        @parameters β = 0.5
        @variables x
        @shocks ε
        @equations begin
            x[t] = β * x[t+1] + ε[t]
        end
    end
    spec = compute_steady_state(spec)
    sg = solve(spec; method=:gensys)
    sp = solve(spec; method=:perturbation)
    @test sp.eu == sg.eu
    @test sp.eu == [1, 1]

    # a persistent forward+backward model exercises a nonzero routed solution
    spec2 = @model DSGEMod53 begin
        @parameters ρ = 0.7 β = 0.3
        @variables y
        @shocks e
        @equations begin
            y[t] = ρ * y[t-1] + β * y[t+1] + e[t]
        end
    end
    spec2 = compute_steady_state(spec2)
    @test solve(spec2; method=:perturbation).eu == solve(spec2; method=:gensys).eu == [1, 1]
end

@testset "Gensys: default method" begin
    spec = @model DSGEMod54 begin
        @parameters ρ = 0.9
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + ε[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec)  # should default to :gensys
    @test sol.method == :gensys
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 6: Blanchard-Kahn
# ─────────────────────────────────────────────────────────────────────────────

@testset "BK: AR(1) model" begin
    spec = @model DSGEMod55 begin
        @parameters ρ = 0.9 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:blanchard_kahn)
    @test sol isa DSGESolution{Float64}
    @test is_determined(sol)
    @test sol.G1[1,1] ≈ 0.9 atol=1e-4
    @test sol.method == :blanchard_kahn
end

@testset "BK: agrees with gensys" begin
    spec = @model DSGEMod56 begin
        @parameters ρ = 0.9 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
    end
    spec = compute_steady_state(spec)
    sol_g = solve(spec; method=:gensys)
    sol_bk = solve(spec; method=:blanchard_kahn)
    @test sol_g.G1 ≈ sol_bk.G1 atol=1e-4
    @test sol_g.impact ≈ sol_bk.impact atol=1e-4
end


# =========================================================================
# 3. gensys.jl -- sunspot / non-existence paths
# =========================================================================
@testset "gensys.jl: no forward-looking variables" begin
    # AR(1): all stable eigenvalues, no Pi columns -> eu=[1,1]
    spec = @model testdsgecoverage6 begin
        @parameters rho = 0.5
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:gensys)
    @test sol.eu == [1, 1]
end

@testset "gensys.jl: indeterminate equilibrium (sunspot)" begin
    # Model with more unstable eigenvalues than forward-looking variables
    # can produce eu[2] != 1
    # Use a model: x_t = 0.5 * E_t[x_{t+1}] + e_t
    # This has 1 forward-looking, 1 eigenvalue with |lambda| > 1 => unique
    # But with 2 forward-looking vars and 1 unstable eigenvalue => indeterminate
    _suppress_warnings() do
        # Manually construct a gensys call with mismatched dimensions
        n = 2
        Gamma0 = Matrix{Float64}(I, n, n)
        Gamma1 = 0.5 * Matrix{Float64}(I, n, n)
        C_vec = zeros(n)
        Psi = Matrix{Float64}(I, n, 1)
        Pi = Matrix{Float64}(I, n, 2)  # 2 forward-looking but only 0 unstable eigenvalues
        result = gensys(Gamma0, Gamma1, C_vec, Psi, Pi)
        # With all stable eigenvalues but 2 expectation errors: should be [1,1]
        # (over-determined forward block)
        @test length(result.eu) == 2
        @test length(result.eigenvalues) == n
    end
end

@testset "gensys.jl: explosive model (no stable solution)" begin
    _suppress_warnings() do
        # All eigenvalues unstable, with forward-looking variables
        n = 2
        # Gamma0 * y_t = Gamma1 * y_{t-1} + ...
        # eigenvalues = |T/S| -> if Gamma1 has large entries relative to Gamma0
        Gamma0 = [1.0 0.0; 0.0 1.0]
        Gamma1 = [3.0 0.0; 0.0 3.0]  # eigenvalues |lambda| = 3 > 1
        C_vec = zeros(2)
        Psi = [1.0; 0.0][:, :]
        Pi = zeros(2, 0)  # no forward-looking
        result = gensys(Gamma0, Gamma1, C_vec, Psi, Pi)
        # All unstable, no forward-looking: may still produce a solution
        @test length(result.eigenvalues) == 2
        # nstab should be 0
        @test result.eu[1] == 1 || result.eu[1] == 0  # depends on rank condition
    end
end

# =========================================================================
# 4. blanchard_kahn.jl -- error paths
# =========================================================================
@testset "blanchard_kahn.jl: determined equilibrium" begin
    spec = @model testdsgecoverage7 begin
        @parameters rho = 0.9
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:blanchard_kahn)
    @test sol.eu == [1, 1]
    @test sol.method == :blanchard_kahn
end

@testset "blanchard_kahn.jl: indeterminate (more unstable than forward)" begin
    _suppress_warnings() do
        # Construct a case where n_unstable > n_forward => eu = [0,0]
        spec = MacroEconometricModels._CompiledSpec{Float64}(
            [:y1, :y2], [:e], [:rho],
            Dict(:rho => 0.5),
            [:(y1[t]), :(y2[t])],
            [(y, yl, yle, eps, th) -> y[1] - 2.0 * yl[1] - eps[1],
             (y, yl, yle, eps, th) -> y[2] - 3.0 * yl[2]],
            0, Int[], Float64[]
        )
        spec = compute_steady_state(spec)
        ld = linearize(spec)
        # Manually fix linearized system to have specific eigenvalue structure
        # ld has Gamma0=I, Gamma1=diag(2,3), Pi=empty
        # eigenvalues |lambda| = 2, 3 => both unstable
        # n_forward = size(Pi,2) = 0 => n_unstable(2) > n_fwd(0) => eu=[0,0]
        sol = blanchard_kahn(ld, spec)
        @test sol.eu[1] == 0  # explosive -- no stable solution
    end
end

@testset "blanchard_kahn.jl: forward + backward determinate" begin
    _suppress_warnings() do
        # Use a model with forward-looking terms so Pi has columns
        spec_fwd = @model testdsgecoverage8 begin
            @parameters rho = 0.5
            @variables y1, y2
            @shocks e
            @equations begin
                y1[t] = rho * y1[t-1] + 0.01 * y1[t+1] + 0.01 * y2[t+1] + e[t]
                y2[t] = rho * y2[t-1] + 0.01 * y1[t+1] + 0.01 * y2[t+1]
            end
        end
        spec_fwd_ss = compute_steady_state(spec_fwd)
        spec_fwd = MacroEconometricModels._economy_to_compiled_spec(spec_fwd, spec_fwd_ss)
        ld = linearize(spec_fwd)
        # Corrected companion-QZ BK: forward roots are now counted, model is determinate.
        sol = blanchard_kahn(ld, spec_fwd)
        @test sol.eu == [1, 1]
    end
end

# =========================================================================
# 11. solve() dispatcher method coverage
# =========================================================================
@testset "solve() dispatcher: various methods" begin
    spec = @model testdsgecoverage37 begin
        @parameters rho = 0.9
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec = compute_steady_state(spec)

    # :klein method
    sol_k = solve(spec; method=:klein)
    @test sol_k isa DSGESolution{Float64}
    @test sol_k.method == :klein

    # :perturbation method via solve()
    sol_p = solve(spec; method=:perturbation, order=1)
    @test sol_p isa PerturbationSolution{Float64}

    # :projection method via solve()
    _suppress_warnings() do
        sol_c = solve(spec; method=:projection, degree=3, max_iter=5, tol=1e-4)
        @test sol_c isa ProjectionSolution{Float64}
    end

    # :pfi method via solve()
    _suppress_warnings() do
        sol_pfi = solve(spec; method=:pfi, degree=3, max_iter=5, tol=1e-4)
        @test sol_pfi isa ProjectionSolution{Float64}
    end

    # Invalid method
    @test_throws ArgumentError solve(spec; method=:invalid)
end

@testset "solve() dispatcher: auto steady state" begin
    spec = @model testdsgecoverage38 begin
        @parameters rho = 0.9
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    # Do NOT compute steady state -- solve() should do it automatically
    sol = solve(spec; method=:gensys)
    @test sol isa DSGESolution{Float64}
end
end
