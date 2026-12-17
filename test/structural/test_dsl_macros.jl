# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using LinearAlgebra
using Statistics
using Random
using ForwardDiff
using MacroEconometricModels

@testset "DSL-02: @block/@model, @optimize Auto-FOCs, @calibrate, @constraints & AD Linearize (#998)" begin

    # =========================================================================
    # 1. @model / @block Grammar: RBC, NK, Derived :=, scale=:log, 𝔼[.|t-2], @calibrate
    # =========================================================================
    @testset "@model grammar, := derived params, scale=:log, 𝔼[.|t-2], @steady_state & @calibrate" begin
        # 1a. Canonical RBC with := derived ratios, scale=:log, and analytical @steady_state
        rbc = @model CanonicalRBC begin
            @parameters begin
                α = 0.36 ∈ (0, 1)
                β = 0.99 ∈ (0, 1)
                δ = 0.025
                ρ = 0.95
                σ_a = 0.01
                r_ss := 1 / β - 1 + δ
                ky_ss := α / r_ss
            end
            @variables begin
                @var Y > 0 scale=:log
                @var C > 0 scale=:log
                @var K > 0 scale=:log
                @var A > 0 scale=:log
            end
            @shocks ε_a ~ Normal(0, σ_a)
            @equations begin
                :prod  => Y[t] = A[t] * K[t-1]^α
                :res   => C[t] + K[t] = Y[t] + (1 - δ) * K[t-1]
                :euler => 1 / C[t] = β * 𝔼[(1 / C[t+1]) * (α * A[t+1] * K[t]^(α - 1) + 1 - δ)]
                :tfp   => log(A[t]) = ρ * log(A[t-1]) + ε_a[t]
            end
            @steady_state begin
                A = 1.0
                K = ky_ss^(1 / (1 - α))
                Y = K^α
                C = Y - δ * K
            end
        end

        @test rbc isa Economy
        ss_rbc = steady_state(rbc)
        @test ss_rbc.converged
        @test ss_rbc.residual_norm < 1e-12
        r_ref = 1 / 0.99 - 1 + 0.025
        K_ref = (0.36 / r_ref)^(1 / 0.64)
        @test ss_rbc.original[3] ≈ K_ref atol=1e-10
        @test ss_rbc.original[1] ≈ K_ref^0.36 atol=1e-10
        @test ss_rbc.values[3] ≈ log(K_ref) atol=1e-10

        sol_rbc = solve(rbc; ss=ss_rbc)
        @test sol_rbc.eu == [1, 1]
        irf_rbc = irf(sol_rbc, 20)
        @test irf_rbc.values[1, 4, 1] ≈ 0.01 atol=1e-10  # 1-sd shock σ_a = 0.01 on log A

        # 1b. Invalid analytical @steady_state MUST be rejected (fixes silent unvalidated ss_fn bug)
        bad_ss = @model BadSS begin
            @parameters α=0.36 β=0.99 δ=0.025
            @variables Y, C, K
            @equations begin
                :prod => Y[t] = K[t-1]^α
                :res  => C[t] + K[t] = Y[t] + (1 - δ) * K[t-1]
                :eul  => 1 / C[t] = β * (1 / C[t+1]) * (α * K[t]^(α - 1) + 1 - δ)
            end
            @steady_state begin
                K = 999.0
                Y = 1.0
                C = 1.0
            end
        end
        @test_throws DSGESolveError steady_state(bad_ss)

        # 1c. Canonical New Keynesian (Gali 2015) + lagged-expectation model 𝔼[p[t] | t - 2]
        nk = @model GaliNK begin
            @parameters begin
                β = 0.99
                κ = 0.15
                φ_π = 1.5
                φ_y = 0.125
                ρ_a = 0.8
                σ_a = 0.01
            end
            @variables y, π_inf, i_nom, a
            @shocks ε_a ~ Normal(0, σ_a)
            @equations begin
                :is => y[t] = 𝔼[y[t+1]] - (i_nom[t] - 𝔼[π_inf[t+1]]) + a[t]
                :pc => π_inf[t] = β * 𝔼[π_inf[t+1]] + κ * y[t]
                :tr => i_nom[t] = φ_π * π_inf[t] + φ_y * y[t]
                :ar => a[t] = ρ_a * a[t-1] + ε_a[t]
            end
        end
        sol_nk = solve(nk)
        @test sol_nk.eu == [1, 1]
        @test irf(sol_nk, 10).values[1, 4, 1] ≈ 0.01 atol=1e-10

        lag_mod = @model LaggedExp begin
            @parameters ρ=0.8 σ=1.0
            @variables p, w
            @shocks ε ~ Normal(0, σ)
            @equations begin
                :price => p[t] = ρ * p[t-1] + ε[t]
                :wage  => w[t] = 𝔼[p[t] | t - 2]
            end
        end
        sol_lag = solve(lag_mod)
        @test sol_lag.eu == [1, 1]
        irf_lag = irf(sol_lag, 6)
        @test abs(irf_lag.values[1, 2, 1]) < 1e-12
        @test abs(irf_lag.values[2, 2, 1]) < 1e-12
        @test irf_lag.values[3, 2, 1] ≈ 0.8^2 atol=1e-10
        @test irf_lag.values[4, 2, 1] ≈ 0.8^3 atol=1e-10

        # 1d. @calibrate steady-state targeting: K / Y = 10.0 => β and L = 1/3 => χ
        cal_rbc = @model CalibratedRBC begin
            @parameters begin
                α = 0.36
                β = 0.98
                δ = 0.025
                χ = 1.0
                φ = 1.0
                ρ = 0.9
            end
            @variables Y, C, K, L, A
            @shocks ε
            @equations begin
                :prod => Y[t] = A[t] * K[t-1]^α * L[t]^(1 - α)
                :res  => C[t] + K[t] = Y[t] + (1 - δ) * K[t-1]
                :eul  => 1 / C[t] = β * (1 / C[t+1]) * (α * A[t+1] * K[t]^(α - 1) * L[t+1]^(1 - α) + 1 - δ)
                :lab  => χ * L[t]^φ = (1 / C[t]) * (1 - α) * Y[t] / L[t]
                :tfp  => log(A[t]) = ρ * log(A[t-1]) + 0.01 * ε[t]
            end
            @calibrate begin
                K / Y = 10.0 => β
                L = 1 / 3 => χ
            end
        end
        ss_cal = steady_state(cal_rbc)
        @test ss_cal.converged
        @test ss_cal.original[3] / ss_cal.original[1] ≈ 10.0 atol=1e-8
        @test ss_cal.original[4] ≈ 1 / 3 atol=1e-8
        # Analytical target β: α/(K/Y) = 1/β - 1 + δ => β = 1 / (1 - δ + α/10)
        β_exact = 1.0 / (1.0 - 0.025 + 0.36 / 10.0)
        @test ss_cal.params[2] ≈ β_exact atol=1e-8

        # 1e. Reusable @block composition
        prod_blk = @block FirmBlock begin
            @inputs K, A
            @outputs Y
            @parameters α = 0.36
            @variables Y, K, A
            @equations begin
                :prod => Y[t] = A[t] * K[t-1]^α
            end
        end
        @test prod_blk isa EquationBlock
        @test block_name(prod_blk) === :FirmBlock
        @test block_ports(prod_blk) == (inputs=[:K, :A], outputs=[:Y])
    end

    # =========================================================================
    # 2. Pure-Julia sym_diff & @optimize Auto-FOC Parity (SS, gensys, pert-2, PF, VFI)
    # =========================================================================
    @testset "@optimize auto-FOCs reproduce hand-derived RBC & labor supply" begin
        # 2a. Symbolic differentiation unit checks (CRRA, habit, adjustment cost)
        c0 = MacroEconometricModels.sym_var(:C, 0)
        σp = MacroEconometricModels.sym_param(:σ)
        u_crra = (c0^(1.0 - σp)) / (1.0 - σp)
        du = MacroEconometricModels.sym_diff(u_crra, c0)
        # Evaluate du at C=2.0, σ=2.0 -> 2^(-2) = 0.25
        k_du = MacroEconometricModels.compile_tape(
            [du], Dict(:C => 1), Dict{Symbol,Int}(), Dict(:σ => 1);
            n_endog=1, n_exog=0, n_params=1)
        @test residual(k_du, [2.0], [2.0], [2.0], Float64[], [2.0])[1] ≈ 0.25 atol=1e-13

        # 2b. @optimize RBC with labor supply vs hand-derived Euler equations
        opt_rbc = @model OptRBCLabor begin
            @parameters begin
                α = 0.36
                β = 0.99
                δ = 0.025
                σ = 2.0
                χ = 1.5
                φ = 1.0
                ρ = 0.9
                σ_a = 0.01
            end
            @variables C, L, K, A
            @shocks ε ~ Normal(0, σ_a)
            @equations begin
                :tfp => log(A[t]) = ρ * log(A[t-1]) + ε[t]
            end
            @optimize begin
                @objective discount=β flow=(C[t]^(1 - σ) / (1 - σ) - χ * L[t]^(1 + φ) / (1 + φ))
                @choose C, L, K
                @subject_to begin
                    :budget    => C[t] + K[t] = A[t] * K[t-1]^α * L[t]^(1 - α) + (1 - δ) * K[t-1]
                    :borrowing => K[t] >= 0
                end
            end
        end

        hand_rbc = @model HandRBCLabor begin
            @parameters begin
                α = 0.36
                β = 0.99
                δ = 0.025
                σ = 2.0
                χ = 1.5
                φ = 1.0
                ρ = 0.9
                σ_a = 0.01
            end
            @variables C, L, K, A
            @shocks ε ~ Normal(0, σ_a)
            @equations begin
                :tfp   => log(A[t]) = ρ * log(A[t-1]) + ε[t]
                :res   => C[t] + K[t] = A[t] * K[t-1]^α * L[t]^(1 - α) + (1 - δ) * K[t-1]
                :euler => C[t]^(-σ) = β * 𝔼[C[t+1]^(-σ) * (α * A[t+1] * K[t]^(α - 1) * L[t+1]^(1 - α) + 1 - δ)]
                :labor => χ * L[t]^φ = C[t]^(-σ) * (1 - α) * A[t] * K[t-1]^α * L[t]^(-α)
            end
        end

        ss_opt = steady_state(opt_rbc)
        ss_hand = steady_state(hand_rbc)
        @test maximum(abs, ss_opt.original .- ss_hand.original) < 1e-10

        # gensys first-order IRFs match to machine precision
        sol_opt1 = solve(opt_rbc; method=:gensys, ss=ss_opt)
        sol_hand1 = solve(hand_rbc; method=:gensys, ss=ss_hand)
        @test sol_opt1.eu == [1, 1]
        @test maximum(abs, irf(sol_opt1, 20).values .- irf(sol_hand1, 20).values) < 1e-9

        # Order-2 perturbation risk adjustments (hσσ / gσσ) match!
        sol_opt2 = solve(opt_rbc; method=:perturbation, order=2, ss=ss_opt)
        sol_hand2 = solve(hand_rbc; method=:perturbation, order=2, ss=ss_hand)
        @test maximum(abs, sol_opt2.hσσ .- sol_hand2.hσσ) < 1e-7
        @test maximum(abs, sol_opt2.gσσ[1:2] .- sol_hand2.gσσ[1:2]) < 1e-7

        # Perfect-foresight transition matches!
        sh_path = zeros(30, 1); sh_path[1, 1] = 1.0
        pf_opt = transition(opt_rbc, sh_path; ss=ss_opt)
        pf_hand = transition(hand_rbc, sh_path; ss=ss_hand)
        @test pf_opt.converged && pf_hand.converged
        @test maximum(abs, pf_opt.path[:, 1:4] .- pf_hand.path[:, 1:4]) < 1e-6

        # 2c. Direct Bellman VFI on @optimize 1-control RBC (zero Core.eval!)
        opt_rbc1 = @model OptRBC1 begin
            @parameters α=0.36 β=0.96 δ=0.1 ρ=0.9 σ_a=0.01
            @variables C, K, A
            @shocks ε ~ Normal(0, σ_a)
            @equations begin
                :tfp => log(A[t]) = ρ * log(A[t-1]) + ε[t]
            end
            @optimize begin
                @objective discount=β flow=log(C[t])
                @choose C, K
                @subject_to begin
                    :budget => C[t] + K[t] = A[t] * K[t-1]^α + (1 - δ) * K[t-1]
                end
            end
        end
        ss_v1 = steady_state(opt_rbc1)
        vfi_sol = vfi_solver(opt_rbc1; ss=ss_v1, n_grid=7, n_quad=3, max_iter=25, tol=1e-4)
        @test vfi_sol isa ProjectionSolution
        # Policy at steady state matches steady-state consumption
        K_ss1 = ss_v1.original[2]
        C_ss1 = ss_v1.original[1]
        c_pol_ss = evaluate_policy(vfi_sol, [K_ss1, 1.0])[1]
        @test isapprox(c_pol_ss, C_ss1; rtol=0.05)
    end

    # =========================================================================
    # 3. Unified @constraints Across SS, Transition, OccBin, VFI & MadNLPCore
    # =========================================================================
    @testset "Unified @constraints: ⟂ complementarity, parameter bounds & nonlinear inequalities" begin
        # 3a. ZLB complementarity `:zlb => (i[t] >= i_min) ⟂ :taylor` in occbin_solve(econ, shock_path)
        nk_zlb = @model NKZLB begin
            @parameters begin
                β = 0.99
                κ = 0.15
                φ_π = 1.5
                φ_y = 0.125
                ρ_d = 0.8
                i_min = -0.01
            end
            @variables y, π_inf, i_nom, d
            @shocks ε_d ~ Normal(0, 0.01)
            @equations begin
                :is     => y[t] = 𝔼[y[t+1]] - (i_nom[t] - 𝔼[π_inf[t+1]]) + d[t]
                :pc     => π_inf[t] = β * 𝔼[π_inf[t+1]] + κ * y[t]
                :taylor => i_nom[t] = φ_π * π_inf[t] + φ_y * y[t]
                :demand => d[t] = ρ_d * d[t-1] + ε_d[t]
            end
            @constraints begin
                :zlb => (i_nom[t] >= i_min) ⟂ :taylor
            end
        end

        sh_zlb = zeros(30, 1)
        sh_zlb[1, 1] = -3.0  # large negative demand shock hitting i_min = -0.01
        ob = occbin_solve(nk_zlb, sh_zlb)
        @test ob.converged
        @test any(ob.regime_history[:, 1] .== 1)
        @test minimum(ob.piecewise_path[:, 3]) >= -0.01 - 1e-7

        # Same @constraints model in deterministic perfect-foresight transition (projected-Newton complementarity)
        pf_zlb = transition(nk_zlb, sh_zlb)
        @test pf_zlb.converged
        @test minimum(pf_zlb.path[:, 3]) >= -0.01 - 1e-5

        # 3b. Nonlinear inequality constraint in steady_state via built-in MadNLPCore
        con_mod = @model ConstrainedSS begin
            @parameters m=0.5 D_max=2.0
            @variables x, b
            @equations begin
                :e1 => x[t] = 1.0
                :e2 => b[t] = 0.4 * x[t]
            end
            @constraints begin
                :box_b      => b[t] <= D_max
                :collateral => b[t] <= m * x[t]
            end
        end
        ss_con = steady_state(con_mod; solver=:madnlp)
        @test ss_con.converged
        @test ss_con.original[1] ≈ 1.0 atol=1e-6
        @test ss_con.original[2] ≈ 0.4 atol=1e-6
        @test ss_con.original[2] <= 0.5 * ss_con.original[1] + 1e-6
    end

    # =========================================================================
    # 4. Exact AD linearize, IFT steady_state_sensitivity & Non-Unit/Correlated @shocks Σ_ε
    # =========================================================================
    @testset "AD linearize, IFT sensitivity & correlated @shocks Σ_ε propagation" begin
        corr_mod = @model CorrelatedAR begin
            @parameters begin
                ρ1 = 0.8
                ρ2 = 0.6
                σ1 = 0.02
                σ2 = 0.03
                ρ12 = 0.5
            end
            @variables x1, x2
            @shocks begin
                ε1 ~ Normal(0, σ1)
                ε2 ~ Normal(0, σ2)
                corr(ε1, ε2) = ρ12
            end
            @equations begin
                :eq1 => x1[t] = ρ1 * x1[t-1] + ε1[t]
                :eq2 => x2[t] = ρ2 * x2[t-1] + ε2[t]
            end
        end

        Σ, L = shock_covariance(corr_mod)
        @test Σ ≈ [0.0004 0.0003; 0.0003 0.0009] atol=1e-14
        @test L * L' ≈ Σ atol=1e-14

        ld = linearize(corr_mod)
        @test ld.Psi ≈ L atol=1e-12

        sol = solve(corr_mod)
        @test sol.impact * sol.impact' ≈ Σ atol=1e-12

        # Analytical unconditional covariance satisfies Σ_y = G1 Σ_y G1' + Σ_ε
        Σ_lyap = solve_lyapunov(sol.G1, sol.impact)
        moms = analytical_moments(sol)
        Σ_exact_11 = 0.0004 / (1 - 0.8^2)
        Σ_exact_22 = 0.0009 / (1 - 0.6^2)
        Σ_exact_12 = 0.0003 / (1 - 0.8 * 0.6)
        @test Σ_lyap[1, 1] ≈ Σ_exact_11 atol=1e-10
        @test Σ_lyap[2, 2] ≈ Σ_exact_22 atol=1e-10
        @test Σ_lyap[1, 2] ≈ Σ_exact_12 atol=1e-10
        @test moms[1] ≈ Σ_exact_11 atol=1e-10
        @test moms[2] ≈ Σ_exact_12 atol=1e-10
        @test moms[3] ≈ Σ_exact_22 atol=1e-10

        # Simulation sample covariance matches analytical covariance
        rng = Xoshiro(99801)
        sim = simulate(sol, 20_000; rng=rng)
        @test isapprox(cov(sim[:, 1], sim[:, 2]), Σ_exact_12; rtol=0.15)

        # Perturbation order-2 risk adjustment scales quadratically with σ_a!
        rbc_low = @model RBCLow begin
            @parameters α=0.36 β=0.99 δ=0.025 ρ=0.9 σ_a=0.01
            @variables Y, C, K, A
            @shocks ε ~ Normal(0, σ_a)
            @equations begin
                :prod => Y[t] = A[t] * K[t-1]^α
                :res  => C[t] + K[t] = Y[t] + (1 - δ) * K[t-1]
                :eul  => 1 / C[t] = β * (1 / C[t+1]) * (α * A[t+1] * K[t]^(α - 1) + 1 - δ)
                :tfp  => log(A[t]) = ρ * log(A[t-1]) + ε[t]
            end
        end
        rbc_hi = @model RBCHi begin
            @parameters α=0.36 β=0.99 δ=0.025 ρ=0.9 σ_a=0.02
            @variables Y, C, K, A
            @shocks ε ~ Normal(0, σ_a)
            @equations begin
                :prod => Y[t] = A[t] * K[t-1]^α
                :res  => C[t] + K[t] = Y[t] + (1 - δ) * K[t-1]
                :eul  => 1 / C[t] = β * (1 / C[t+1]) * (α * A[t+1] * K[t]^(α - 1) + 1 - δ)
                :tfp  => log(A[t]) = ρ * log(A[t-1]) + ε[t]
            end
        end
        p_low = solve(rbc_low; method=:perturbation, order=2)
        p_hi  = solve(rbc_hi;  method=:perturbation, order=2)
        @test maximum(abs, p_hi.hσσ .- 4.0 .* p_low.hσσ) < 1e-10
        @test maximum(abs, p_hi.gσσ .- 4.0 .* p_low.gσσ) < 1e-10

        # IFT steady-state parameter sensitivity ∂y_ss/∂θ vs central FD
        ss_l = steady_state(rbc_low)
        S_ift = steady_state_sensitivity(rbc_low, ss_l)
        # Check ∂K_ss/∂β analytically: K_ss = (α / (1/β - 1 + δ))^(1/(1-α))
        αv, βv, δv = 0.36, 0.99, 0.025
        dK_dβ_exact = ForwardDiff.derivative(b -> (αv / (1 / b - 1 + δv))^(1 / (1 - αv)), βv)
        @test S_ift[3, 2] ≈ dK_dβ_exact atol=1e-9
    end

    # =========================================================================
    # 5. @model + @optimize + @information Shannon(...) -> RI Engine
    # =========================================================================
    @testset "@model + @optimize + @information Shannon: Luo (2008), MWY B_u ≠ 0 & MW multi-block" begin
        # 5a. Luo (2008) / Sims (2003) scalar AR(1) tracking: exact gain K = 1 - 2^(-2κ)
        κ_val = 0.5
        luo = @model Luo2008 begin
            @parameters ρ=0.9 σ=1.0 β=0.95 κ=κ_val
            @variables x, u
            @shocks ε ~ Normal(0, σ)
            @equations begin
                :state => x[t] = ρ * x[t-1] + ε[t]
            end
            @optimize begin
                @information Shannon(capacity=κ, units=:bits)
                @objective discount=β flow=(-(u[t] - x[t])^2)
                @choose u
            end
        end

        ri_ext = extract_lqg_ri(luo)
        @test ri_ext.kind === :single_lqg
        @test ri_ext.A ≈ [0.9;;]
        @test ri_ext.B ≈ [1.0;;]
        @test ri_ext.H ≈ [1.0;;]
        @test ri_ext.M ≈ [1.0;;]
        @test ri_ext.B_u === nothing

        sol_luo = solve(luo)
        @test sol_luo isa SimsKalmanSolution
        K_exact = 1.0 - 2.0^(-2.0 * κ_val)
        @test sol_luo.K_gain[1, 1] ≈ K_exact atol=1e-8

        # 5b. Miao-Wu-Young (2022) LQG Separation Principle with B_u ≠ 0 state feedback
        mwy = @model MWYFeedback begin
            @parameters ρ=0.95 b_u=0.3 σ=1.0 β=0.95 q=1.0 r=0.5 κ=0.75
            @variables x, u
            @shocks ε ~ Normal(0, σ)
            @equations begin
                :state => x[t] = ρ * x[t-1] + b_u * u[t-1] + ε[t]
            end
            @optimize begin
                @information Shannon(capacity=κ, units=:bits)
                @objective discount=β flow=(-(q * x[t]^2 + r * u[t]^2))
                @choose u
            end
        end

        ri_mwy = extract_lqg_ri(mwy)
        @test ri_mwy.B_u ≈ [0.3;;]
        # Verify exact scalar DARE residual:
        # P = q + β ρ² P - (β ρ b_u P)² / (r + β b_u² P)
        P_v = ri_mwy.P[1, 1]
        F_v = ri_mwy.F_LQR[1, 1]
        S_v = 0.5 + 0.95 * 0.3^2 * P_v
        @test P_v ≈ 1.0 + 0.95 * 0.95^2 * P_v - (0.95 * 0.95 * 0.3 * P_v)^2 / S_v atol=1e-10
        @test F_v ≈ -(0.95 * 0.95 * 0.3 * P_v) / S_v atol=1e-10
        @test abs(0.95 + 0.3 * F_v) < 1.0
        @test ri_mwy.M[1, 1] ≈ S_v atol=1e-10
        @test ri_mwy.H[1, 1] ≈ F_v atol=1e-10
        sol_mwy = solve(mwy)
        @test sol_mwy isa SimsKalmanSolution

        # 5c. Multi-block @information :firms begin ... end -> Maćkowiak-Wiederholt (2009)
        mw = @model MW2009 begin
            @parameters ρ_a=0.9 σ_a=0.01 ρ_i=0.5 σ_i=0.05 β=0.99 κ=1.0
            @variables x_a, x_i
            @shocks begin
                ε_a ~ Normal(0, σ_a)
                ε_i ~ Normal(0, σ_i)
            end
            @equations begin
                :agg_law  => x_a[t] = ρ_a * x_a[t-1] + ε_a[t]
                :idio_law => x_i[t] = ρ_i * x_i[t-1] + ε_i[t]
            end
            @information :firms begin
                channel = Shannon(capacity=κ, units=:bits)
                noise = :idiosyncratic
                discount = β
                :agg  => track(x_a[t], weight=1.0)
                :idio => track(x_i[t], weight=1.0)
            end
        end

        mw_sol = solve(mw; strategic_complementarity=0.85, horizon=20)
        @test mw_sol isa MultiBlockRISolution
        @test mw_sol isa MWAttentionResult
        @test mw_sol.kappa_agg + mw_sol.kappa_idio ≈ 1.0 atol=1e-4
        # Higher idiosyncratic volatility gets larger share of attention (MW 2009 Theorem)
        @test mw_sol.kappa_idio > mw_sol.kappa_agg

        # K = 3 multi-block @information model via DSL-07
        mw3 = @model mw_3block begin
            @parameters begin
                ρ_a = 0.85
                ρ_s = 0.78
                ρ_i = 0.75
                σ_a = 0.01
                σ_s = 0.04
                σ_i = 0.10
                κ   = 2.0
                β   = 0.99
            end
            @variables x_a x_s x_i
            @shocks ε_a ε_s ε_i
            @equations begin
                x_a[t] = ρ_a * x_a[t-1] + σ_a * ε_a[t]
                x_s[t] = ρ_s * x_s[t-1] + σ_s * ε_s[t]
                x_i[t] = ρ_i * x_i[t-1] + σ_i * ε_i[t]
            end
            @information :firms begin
                channel = Shannon(capacity=κ, units=:bits)
                noise = :idiosyncratic
                discount = β
                :agg    => track(x_a[t], weight=1.0)
                :sector => track(x_s[t], weight=1.0)
                :idio   => track(x_i[t], weight=1.0)
            end
        end
        mw3_sol = solve(mw3; strategic_complementarity=0.5, horizon=15)
        @test mw3_sol isa MultiBlockRISolution
        @test length(mw3_sol.block_names) == 3
        @test isapprox(sum(mw3_sol.block_capacities), 2.0; atol=1e-4)
        @test mw3_sol.block_capacities[3] > mw3_sol.block_capacities[2] > mw3_sol.block_capacities[1]
    end

end
