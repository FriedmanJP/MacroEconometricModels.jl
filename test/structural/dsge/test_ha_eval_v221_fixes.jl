# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# 6-pillar econometric verification for v2.2.1 HA-DSGE fixes:
#   #1129: Exact Riesz-Schur causal realization in SSJ (no eigenvalue rescaling)
#   #1133: High-frequency discrete-time HA convergence (β -> 1) & strict user bounds
#   #1137: Reiter vs SSJ vs MIT transition end-of-period K timing parity on Economy
#   #1145: Continuous-time Aiyagari non-uniform wealth grids (GeometricGrid / PowerGrid)

using Test
using MacroEconometricModels
using LinearAlgebra
using Statistics
using Random

const _MEM = MacroEconometricModels

@testset "HA-DSGE v2.2.1 Fixes (#1129, #1133, #1137, #1145)" begin

    # ── Shared Aiyagari Economy DAG for #1129 and #1137 ──
    hh_aiy = @agent EvalAiyHH begin
        @time discrete infinite
        @inputs r, w
        @outputs A, C
        @parameters begin
            β = 0.96
            γ = 2.0
        end
        @states begin
            @state a ∈ [0.0, 40.0] grid=DoubleExpGrid(60)
        end
        @shocks begin
            e ~ Rouwenhorst(0.9, 0.2, 3)
        end
        @controls c
        @objective discount=β flow=(c^(1.0 - γ) / (1.0 - γ))
        @transition begin
            a' = (1.0 + r) * a + w * e - c
        end
        @aggregate begin
            A := ∫(a)
            C := ∫(c)
        end
    end
    firms_aiy = @block EvalAiyFirms begin
        @inputs K, Z
        @outputs r, w, Y
        @parameters begin
            α = 0.36
            δ = 0.08
            L_bar = 1.0
        end
        @equations begin
            :r => r[t] = α * Z[t] * (K[t - 1] / L_bar)^(α - 1.0) - δ
            :w => w[t] = (1.0 - α) * Z[t] * (K[t - 1] / L_bar)^α
            :Y => Y[t] = Z[t] * K[t - 1]^α * L_bar^(1.0 - α)
        end
    end
    clear_aiy = @block EvalAiyClear begin
        @inputs A, K
        @outputs K_mkt
        @equations begin
            :K_mkt => K_mkt[t] = A[t] - K[t]
        end
    end
    econ_aiy = Economy(firms_aiy, hh_aiy, clear_aiy;
                       name=:EvalAiy221,
                       unknowns=[:K], targets=[:K_mkt], ge_shocks=[:Z],
                       exogenous=(Z=1.0,),
                       shock_rho=0.95, shock_sigma=0.01)
    ss_aiy = steady_state(econ_aiy; tol=1e-7)

    # =========================================================================
    # #1129: SSJ Ho-Kalman exact causal realization & T_horizon convergence
    # =========================================================================
    @testset "#1129: SSJ IRFs match raw irf_paths, converge in T_horizon, and match MIT transition" begin
        @test ss_aiy.converged
        K_ss = ss_aiy.aggregates[:K]
        @test K_ss > 1.0

        sol_100 = solve(econ_aiy, SSJ(; T_horizon=100, n_reduced=8); ss=ss_aiy)
        sol_200 = solve(econ_aiy, SSJ(; T_horizon=200, n_reduced=30); ss=ss_aiy)
        sol_300 = solve(econ_aiy, SSJ(; T_horizon=300, n_reduced=30); ss=ss_aiy)

        for sol in (sol_100, sol_200, sol_300)
            @test is_determined(sol)
            @test is_stable(sol)
            @test maximum(abs, sol.eigenvalues) < 1.0 + 1e-6
            # Dominant physical persistence eigenvalue must not be rescaled below ρ = 0.95
            @test maximum(abs, sol.eigenvalues) > 0.945
        end

        H = 31
        ir_100 = irf(sol_100, H)
        ir_200 = irf(sol_200, H)
        ir_300 = irf(sol_300, H)

        k_idx = findfirst(==("K"), sol_200.variables)
        y_idx = findfirst(==("Y"), sol_200.variables)
        @test k_idx !== nothing && y_idx !== nothing

        # Pillar 1: Realized state-space IRF matches raw sequence-space irf_paths across h = 0..30
        k_raw_200 = sol_200.irf_paths[:Z][:K][1:H]
        k_irf_200 = ir_200.values[1:H, k_idx, 1]
        @test maximum(abs, k_irf_200 .- k_raw_200) < 1e-4

        y_raw_200 = sol_200.irf_paths[:Z][:Y][1:H]
        y_irf_200 = ir_200.values[1:H, y_idx, 1]
        @test maximum(abs, y_irf_200 .- y_raw_200) < 1e-4

        # Pillar 2: Convergence in T_horizon (T=200 vs T=300 agree closely, no 3-10x decay drift)
        k_irf_100 = ir_100.values[1:H, k_idx, 1]
        k_irf_300 = ir_300.values[1:H, k_idx, 1]
        @test maximum(abs, k_irf_200 .- k_irf_300) < 5e-4
        @test maximum(abs, k_irf_100 .- k_irf_300) < 2e-3
        # Capital response is hump-shaped: peak occurs well after h = 1 (not collapsing at h = 2)
        @test k_irf_200[11] > k_irf_200[2] > k_irf_200[1] > 0.0

        # Pillar 1: Small-shock nonlinear MIT transition matches SSJ IRF
        T_tr = 120
        eps_s = 1e-3
        Z_path = [1.0 + eps_s * 0.95^(t - 1) for t in 1:T_tr]
        tr = transition(econ_aiy, Dict(:Z => Z_path); ss=ss_aiy, tol=1e-7)
        @test tr.converged
        dK_mit_scaled = (tr.paths[:K][1:H] .- K_ss) .* (0.01 / eps_s)
        @test maximum(abs, k_irf_200 .- dK_mit_scaled) / maximum(abs, dK_mit_scaled) < 0.02
    end

    # =========================================================================
    # #1137: Reiter vs SSJ vs MIT transition end-of-period K timing on Economy
    # =========================================================================
    @testset "#1137: solve(econ, Reiter()) aligns K timing with SSJ and transition" begin
        sol_ssj = solve(econ_aiy, SSJ(; T_horizon=200, n_reduced=20); ss=ss_aiy)
        sol_r_auto = solve(econ_aiy, Reiter(; n_reduced=20); ss=ss_aiy)
        sol_r_pre = solve(econ_aiy, Reiter(; n_reduced=20); ss=ss_aiy, capital_timing=:predetermined)

        @test is_determined(sol_r_auto)
        @test is_stable(sol_r_auto)
        @test_throws ArgumentError solve(econ_aiy, Reiter(; n_reduced=10); ss=ss_aiy, capital_timing=:bogus)

        H = 25
        ir_s = irf(sol_ssj, H)
        ir_r = irf(sol_r_auto, H)
        ir_r_pre = irf(sol_r_pre, H)

        k_s = findfirst(==("K"), sol_ssj.variables)
        k_r = findfirst(==("K"), sol_r_auto.variables)
        y_s = findfirst(==("Y"), sol_ssj.variables)
        y_r = findfirst(==("Y"), sol_r_auto.variables)
        @test k_s !== nothing && k_r !== nothing

        # End-of-period K jumps immediately at h = 0 (index 1) matching SSJ
        @test ir_r.values[1, k_r, 1] > 0.0
        @test ir_r.values[1, k_r, 1] ≈ ir_s.values[1, k_s, 1] rtol=0.05
        # Predetermined opt-out retains exact zero impact and matches end-of-period shifted by 1
        @test ir_r_pre.values[1, k_r, 1] == 0.0
        @test ir_r_pre.values[2:H, k_r, 1] ≈ ir_r.values[1:(H - 1), k_r, 1] atol=1e-12

        # Full horizon K and Y parity between Reiter and SSJ
        @test cor(ir_r.values[:, k_r, 1], ir_s.values[:, k_s, 1]) > 0.995
        k_scale = maximum(abs, ir_s.values[:, k_s, 1])
        @test maximum(abs, ir_r.values[:, k_r, 1] .- ir_s.values[:, k_s, 1]) / k_scale < 0.08
        y_scale = maximum(abs, ir_s.values[:, y_s, 1])
        @test maximum(abs, ir_r.values[:, y_r, 1] .- ir_s.values[:, y_s, 1]) / y_scale < 0.05
    end

    # =========================================================================
    # #1133: High-frequency discrete-time HA convergence (β -> 1) & strict bounds
    # =========================================================================
    @testset "#1133: Discrete-time HA converges cleanly at Δ -> 0 and strictly enforces bounds" begin
        # Continuous-time reference (ρ = 0.05, α = 0.36, δ = 0.05, σ = 2, z = [0.8, 1.2], λ = 0.5)
        m_ct_ref = CTAiyagari(; alpha=0.36, rho=0.05, sigma=2.0, delta=0.05, Z=1.0,
                              z=[0.8, 1.2], lambda=[0.5, 0.5],
                              a_grid=build_grid(GeometricGrid(160), 0.0, 30.0))
        ss_ct_ref = ct_steady_state(m_ct_ref; tol=1e-7)
        @test ss_ct_ref.converged
        @test 0.0 < ss_ct_ref.r < 0.05

        function _make_dt_aiy(Δ::Float64)
            β_val = exp(-0.05 * Δ)
            δ_val = 0.05 * Δ
            p_stay = 0.5 + 0.5 * exp(-1.0 * Δ)
            Pi = [p_stay (1 - p_stay); (1 - p_stay) p_stay]
            hh_d = @agent EvalDTHH begin
                @time discrete infinite
                @inputs r, w
                @outputs A, C
                @parameters begin
                    β = β_val
                    γ = 2.0
                    dt = Δ
                end
                @states begin
                    @state a ∈ [0.0, 30.0] grid=GeometricGrid(80)
                end
                @shocks begin
                    e ~ DiscreteMarkov([0.8, 1.2], Pi)
                end
                @controls c
                @objective discount=β flow=(c^(1.0 - γ) / (1.0 - γ))
                @transition begin
                    a' = (1.0 + r) * a + w * e * dt - c * dt
                end
                @aggregate begin
                    A := ∫(a)
                    C := ∫(c)
                end
            end
            firms_d = @block EvalDTFirms begin
                @inputs K, Z
                @outputs r, w, Y
                @parameters begin
                    α = 0.36
                    δ = δ_val
                    dt = Δ
                    L_bar = 1.0
                end
                @equations begin
                    :r => r[t] = (α * Z[t] * (K[t - 1] / L_bar)^(α - 1.0)) * dt - δ
                    :w => w[t] = (1.0 - α) * Z[t] * (K[t - 1] / L_bar)^α
                    :Y => Y[t] = Z[t] * K[t - 1]^α * L_bar^(1.0 - α)
                end
            end
            clear_d = @block EvalDTClear begin
                @inputs A, K
                @outputs K_mkt
                @equations begin
                    :K_mkt => K_mkt[t] = A[t] - K[t]
                end
            end
            return Economy(firms_d, hh_d, clear_d;
                           name=:EvalDT221,
                           unknowns=[:K], targets=[:K_mkt], ge_shocks=[:Z],
                           exogenous=(Z=1.0,))
        end

        # Verify Δ = 0.25 and high-frequency Δ = 0.025 (β = 0.99875) both satisfy r_ann < ρ = 0.05
        # and converge toward the continuous-time Aiyagari steady state!
        # (With L = 1.0, α = 0.36, δ = 0.05, ρ = 0.05: K_cm ≈ 7.36–7.40)
        ss_dt_25 = steady_state(_make_dt_aiy(0.25); bounds=(7.0, 12.0), tol=1e-6)
        @test ss_dt_25.converged
        r_ann_25 = ss_dt_25.aggregates[:r] / 0.25
        @test 0.0 < r_ann_25 < 0.05
        @test 7.0 <= ss_dt_25.aggregates[:K] <= 12.0

        econ_025 = _make_dt_aiy(0.025)
        ss_dt_025 = steady_state(econ_025; bounds=(7.0, 12.0), tol=1e-6)
        @test ss_dt_025.converged
        r_ann_025 = ss_dt_025.aggregates[:r] / 0.025
        @test 0.0 < r_ann_025 < 0.05
        @test 7.0 <= ss_dt_025.aggregates[:K] <= 12.0
        # High-frequency Δ = 0.025 approaches the continuous-time limit within 3%
        @test abs(ss_dt_025.aggregates[:K] - ss_ct_ref.K) / ss_ct_ref.K < 0.03
        @test abs(r_ann_025 - ss_ct_ref.r) < 2e-3

        # Pillar 3 / 5: Strict explicit bounds enforcement (never returns out-of-bounds root!)
        # (a) Bounds entirely above K* (no root inside [11.0, 14.0])
        ss_hi = steady_state(econ_025; bounds=(11.0, 14.0), tol=1e-6)
        @test !ss_hi.converged
        @test 11.0 <= ss_hi.aggregates[:K] <= 14.0

        # (b) Bounds entirely inside impatient r >= ρ region ([1.5, 6.0], where r(6.0) = 0.0644 > 0.05)
        ss_imp = steady_state(econ_025; bounds=(1.5, 6.0), tol=1e-6)
        @test !ss_imp.converged
        @test 1.5 <= ss_imp.aggregates[:K] <= 6.0

        # (c) Inverted bounds rejected immediately
        @test_throws ArgumentError steady_state(econ_025; bounds=(12.0, 7.5))
    end

    # =========================================================================
    # #1145: Continuous-time Aiyagari non-uniform grids & exact Walras's law
    # =========================================================================
    @testset "#1145: Continuous-time Aiyagari non-uniform wealth grids (CTAiyagari & @agent)" begin
        # High-resolution reference
        m_ref = CTAiyagari(; alpha=0.36, rho=0.05, sigma=2.0, delta=0.05, Z=1.0,
                           z=[0.1, 0.2], lambda=[0.5, 0.5],
                           a_grid=build_grid(GeometricGrid(400), 0.0, 30.0))
        ss_ref = ct_steady_state(m_ref; tol=1e-8)
        @test ss_ref.converged

        # Compare UniformGrid(100) vs GeometricGrid(100) and PowerGrid(100)
        m_unif = CTAiyagari(; alpha=0.36, rho=0.05, sigma=2.0, delta=0.05, Z=1.0,
                            z=[0.1, 0.2], lambda=[0.5, 0.5], a_min=0.0, a_max=30.0, I=100)
        ss_unif = ct_steady_state(m_unif; tol=1e-7)
        m_geom = CTAiyagari(; alpha=0.36, rho=0.05, sigma=2.0, delta=0.05, Z=1.0,
                            z=[0.1, 0.2], lambda=[0.5, 0.5],
                            a_grid=build_grid(GeometricGrid(100), 0.0, 30.0))
        ss_geom = ct_steady_state(m_geom; tol=1e-7)
        m_pow = CTAiyagari(; alpha=0.36, rho=0.05, sigma=2.0, delta=0.05, Z=1.0,
                           z=[0.1, 0.2], lambda=[0.5, 0.5],
                           a_grid=build_grid(PowerGrid(100, 2.0), 0.0, 30.0))
        ss_pow = ct_steady_state(m_pow; tol=1e-7)

        @test ss_unif.converged && ss_geom.converged && ss_pow.converged
        err_unif = abs(ss_unif.K - ss_ref.K) / ss_ref.K
        err_geom = abs(ss_geom.K - ss_ref.K) / ss_ref.K
        err_pow  = abs(ss_pow.K - ss_ref.K) / ss_ref.K
        # Non-uniform grids dramatically beat uniform grid at the same node count I = 100
        @test err_geom < 0.01
        @test err_pow < 0.02
        @test err_geom < err_unif / 3.0

        # Pillar 1: Exact probability normalization and exact finite-volume Walras's law C + δK = Y
        w_g = _MEM._ct_grid_weights(ss_geom.a)
        total_mass = sum(ss_geom.g[i, j] * w_g[i] for j in 1:size(ss_geom.g, 2), i in 1:length(w_g))
        @test total_mass ≈ 1.0 atol=1e-12
        C_geom = sum(ss_geom.c[i, j] * ss_geom.g[i, j] * w_g[i] for j in 1:size(ss_geom.g, 2), i in 1:length(w_g))
        Y_geom = m_geom.Z * ss_geom.K^m_geom.alpha * ss_geom.L^(1 - m_geom.alpha)
        @test abs(C_geom + m_geom.delta * ss_geom.K - Y_geom) < 1e-6

        # Pillar 2: Non-uniform grid wired through `@time continuous` `@agent` Economy DSL
        hh_ct_g = @agent EvalCTHHGeom begin
            @time continuous infinite
            @inputs r, w
            @outputs A, C
            @parameters begin
                ρ = 0.05
                σ = 2.0
            end
            @states begin
                @state a ∈ [0.0, 30.0] grid=GeometricGrid(100)
            end
            @shocks begin
                z ~ PoissonJump([0.1, 0.2], [0.5, 0.5])
            end
            @controls c
            @objective discount=ρ flow=(c^(1.0 - σ) / (1.0 - σ))
            @drift begin
                ∂(a) = w * z + r * a - c
            end
            @aggregate begin
                A := ∫(a)
                C := ∫(c)
            end
        end
        firms_ct = @block EvalCTFirms begin
            @inputs K, Z
            @outputs r, w, Y
            @parameters begin
                α = 0.36
                δ = 0.05
                L_bar = 0.15
            end
            @equations begin
                :r => r[t] = α * Z[t] * (K[t - 1] / L_bar)^(α - 1.0) - δ
                :w => w[t] = (1.0 - α) * Z[t] * (K[t - 1] / L_bar)^α
                :Y => Y[t] = Z[t] * K[t - 1]^α * L_bar^(1.0 - α)
            end
        end
        clear_ct = @block EvalCTClear begin
            @inputs A, K
            @outputs K_mkt
            @equations begin
                :K_mkt => K_mkt[t] = A[t] - K[t]
            end
        end
        econ_ct = Economy(firms_ct, hh_ct_g, clear_ct;
                          name=:EvalCT221,
                          unknowns=[:K], targets=[:K_mkt], ge_shocks=[:Z],
                          exogenous=(Z=1.0,))
        ss_econ_ct = steady_state(econ_ct; tol=1e-7)
        @test ss_econ_ct.converged
        @test ss_econ_ct.aggregates[:K] ≈ ss_geom.K rtol=1e-5
        @test ss_econ_ct.aggregates[:r] ≈ ss_geom.r rtol=1e-5
        ct_blk_ss = ss_econ_ct.block_states[:EvalCTHHGeom]
        @test ct_blk_ss isa CTSteadyState
        # Verify grid spacing is genuinely non-uniform (not silently UniformGrid!)
        diffs_a = diff(ct_blk_ss.a)
        @test diffs_a[end] > 5.0 * diffs_a[1]

        # Non-uniform fake-news Jacobian matches finite differences of `_ct_pe_path`
        mb_geom = MitBlock(m_geom, ss_geom; inputs=[:r], outputs=[:A, :C], dt=0.25, dx=1e-4)
        J_fn = block_jacobian(mb_geom, 10)
        r_base = fill(ss_geom.r, 10)
        w_base = fill(ss_geom.w, 10)
        A0, C0 = _MEM._ct_pe_path(m_geom, ss_geom, r_base, w_base; dt=0.25)
        r_pert = copy(r_base); r_pert[3] += 1e-4
        A1, C1 = _MEM._ct_pe_path(m_geom, ss_geom, r_pert, w_base; dt=0.25)
        @test maximum(abs, J_fn[(:A, :r)][:, 3] .- (A1 .- A0) ./ 1e-4) < 1e-2
        @test maximum(abs, J_fn[(:C, :r)][:, 3] .- (C1 .- C0) ./ 1e-4) < 1e-2

        # Validation: non-increasing a_grid rejected
        @test_throws ArgumentError CTAiyagari(; a_grid=[0.0, 2.0, 1.5])
    end

end
