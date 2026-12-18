# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using LinearAlgebra
using Random
using MacroEconometricModels

const _M = MacroEconometricModels
const _suppress_warnings = _M._suppress_warnings

@testset "AUD-W1 Part A (#1108): OccBin & DSGE Linear/Perturbation/Global Solvers" begin

    # --- A1 & A2: Multi-period OccBin (unanticipated vs anticipated & shadow rate) ---
    @testset "A1 & A2: OccBin unanticipated vs anticipated, post-binding shocks & shadow rate" begin
        nk_zlb = @model W1ANKZlb begin
            @parameters begin
                β = 0.99
                σ = 1.0
                κ = 0.15
                φ_π = 1.5
                φ_y = 0.125
                r_ss = 0.01
                ρ_d = 0.8
            end
            @variables y, π, R, d
            @shocks ε_d
            @equations begin
                :is     => y[t] = y[t+1] - (1 / σ) * (R[t] - r_ss - π[t+1]) + d[t]
                :pc     => π[t] = β * π[t+1] + κ * y[t]
                :taylor => R[t] = r_ss + φ_π * π[t] + φ_y * y[t]
                :demand => d[t] = ρ_d * d[t-1] + ε_d[t]
            end
            @steady_state begin
                y = 0.0
                π = 0.0
                R = r_ss
                d = 0.0
            end
        end
        nk_ss = steady_state(nk_zlb)
        nk_spec = _M._economy_to_compiled_spec(nk_zlb, nk_ss)
        lin_sol = solve(nk_spec; method=:gensys)
        @test is_determined(lin_sol)

        zlb_c = parse_constraint(:(R[t] >= 0.0), nk_spec)
        sh_1 = zeros(40, 1)
        sh_1[1, 1] = -0.04

        sh_2 = copy(sh_1)
        sh_2[20, 1] = -0.04

        sol_1 = occbin_solve(nk_spec, zlb_c; shock_path=sh_1, n_periods=40)
        sol_unant = occbin_solve(nk_spec, zlb_c; shock_path=sh_2, n_periods=40)
        sol_ant = occbin_solve(nk_spec, zlb_c; shock_path=sh_2, n_periods=40, anticipated=true)

        @test sol_1.converged && sol_unant.converged && sol_ant.converged
        @test any(sol_1.regime_history[:, 1] .== 1)
        @test !any(sol_1.regime_history[18:40, 1] .== 1)

        # A1a: default anticipated=false is strictly causal on 1:19 (no foresight of t=20 shock)
        @test sol_unant.piecewise_path[1:19, :] ≈ sol_1.piecewise_path[1:19, :] atol = 1e-12
        @test sol_unant.regime_history[1:19, :] == sol_1.regime_history[1:19, :]
        # And responds / binds at t >= 20
        @test any(sol_unant.regime_history[20:40, 1] .== 1)
        @test maximum(abs, sol_unant.piecewise_path[20:40, :] .- sol_1.piecewise_path[20:40, :]) > 1e-2

        # A1b: anticipated=true incorporates foresight of t=20 shock into periods 1:19
        @test maximum(abs, sol_ant.piecewise_path[1:19, :] .- sol_unant.piecewise_path[1:19, :]) > 1e-4

        # A1c: anticipated=true includes + Q * shock_path[t, :] for non-binding shocks after T_max
        sh_post = copy(sh_1)
        sh_post[30, 1] = 0.002   # positive non-binding shock well after ZLB exit
        sol_ant_post = occbin_solve(nk_spec, zlb_c; shock_path=sh_post, n_periods=40, anticipated=true)
        @test sol_ant_post.converged
        @test sol_ant_post.regime_history == sol_1.regime_history
        diff_30 = sol_ant_post.piecewise_path[30, :] .- sol_1.piecewise_path[30, :]
        @test diff_30 ≈ vec(lin_sol.impact) * 0.002 atol = 1e-10

        # A2: Exact structural equations & complementarity along the piecewise path of sol_1
        β = 0.99; κ = 0.15; φ_π = 1.5; φ_y = 0.125; r_ss = 0.01; ρ_d = 0.8
        P_lin = lin_sol.G1
        for t in 1:40
            yt, pit, Rt_dev, dt = sol_1.piecewise_path[t, :]
            Rt = Rt_dev + r_ss
            y_next_vec = t < 40 ? sol_1.piecewise_path[t + 1, :] : (P_lin * sol_1.piecewise_path[t, :])
            y_next, pi_next = y_next_vec[1], y_next_vec[2]
            d_lag = t == 1 ? 0.0 : sol_1.piecewise_path[t - 1, 4]
            @test abs(yt - (y_next - (Rt - r_ss - pi_next) + dt)) < 1e-10
            @test abs(pit - (β * pi_next + κ * yt)) < 1e-10
            @test abs(dt - (ρ_d * d_lag + sh_1[t, 1])) < 1e-10
            r_shadow = r_ss + φ_π * pit + φ_y * yt
            if sol_1.regime_history[t, 1] == 1
                @test abs(Rt) < 1e-10
                @test r_shadow < 1e-9
            else
                @test Rt >= -1e-10
                @test abs(Rt - r_shadow) < 1e-10
            end
        end
    end

    # --- A3: Custom alt_spec & alt_specs linearized around reference SS ---
    @testset "A3: Custom alt_spec & alt_specs steady-state shift preservation" begin
        nk_ref = @model W1ANKAltRef begin
            @parameters β = 0.99 σ = 1.0 κ = 0.15 φ_π = 1.5 φ_y = 0.125 r_ss = 0.02 ρ_d = 0.75
            @variables y, π, R, d
            @shocks ε_d
            @equations begin
                :is     => y[t] = y[t+1] - (1 / σ) * (R[t] - r_ss - π[t+1]) + d[t]
                :pc     => π[t] = β * π[t+1] + κ * y[t]
                :taylor => R[t] = r_ss + φ_π * π[t] + φ_y * y[t]
                :demand => d[t] = ρ_d * d[t-1] + ε_d[t]
            end
            @steady_state begin y = 0.0; π = 0.0; R = r_ss; d = 0.0 end
        end
        nk_alt = @model W1ANKAltPeg begin
            @parameters β = 0.99 σ = 1.0 κ = 0.15 φ_π = 1.5 φ_y = 0.125 r_ss = 0.02 ρ_d = 0.75
            @variables y, π, R, d
            @shocks ε_d
            @equations begin
                :is     => y[t] = y[t+1] - (1 / σ) * (R[t] - r_ss - π[t+1]) + d[t]
                :pc     => π[t] = β * π[t+1] + κ * y[t]
                :taylor => R[t] = 0.0
                :demand => d[t] = ρ_d * d[t-1] + ε_d[t]
            end
            # Intentionally different steady state on alt_spec (R = 0.0 != 0.02, π = -r_ss)
            @steady_state begin
                y = (1 - β) * (-r_ss) / κ
                π = -r_ss
                R = 0.0
                d = 0.0
            end
        end
        ref_cs = _M._economy_to_compiled_spec(nk_ref, steady_state(nk_ref))
        alt_cs = _M._economy_to_compiled_spec(nk_alt, steady_state(nk_alt))
        alt_cs_noss = _M._economy_to_compiled_spec(nk_alt; include_steady_state=false)
        @test ref_cs.steady_state[3] ≈ 0.02
        @test alt_cs.steady_state[3] ≈ 0.0

        c_zlb = parse_constraint(:(R[t] >= 0.0), ref_cs)
        sh = zeros(30, 1)
        sh[1, 1] = -0.06
        sol_auto = occbin_solve(ref_cs, c_zlb; shock_path=sh, n_periods=30)
        sol_alt = occbin_solve(ref_cs, c_zlb, alt_cs; shock_path=sh, n_periods=30)
        sol_alt_noss = occbin_solve(ref_cs, c_zlb, alt_cs_noss; shock_path=sh, n_periods=30)
        @test sol_auto.converged && sol_alt.converged && sol_alt_noss.converged
        @test any(sol_alt.regime_history[:, 1] .== 1)
        @test sol_alt.piecewise_path ≈ sol_auto.piecewise_path atol = 1e-10
        @test sol_alt_noss.piecewise_path ≈ sol_auto.piecewise_path atol = 1e-10
        @test sol_alt.regime_history == sol_auto.regime_history
        R_pw = sol_alt.piecewise_path[:, 3] .+ sol_alt.steady_state[3]
        @test all(abs.(R_pw[sol_alt.regime_history[:, 1] .== 1]) .< 1e-10)

        # Two-constraint custom alt_specs with non-zero steady states
        m2_ref = @model W1A2ConRef begin
            @parameters ρ = 0.8 φ = 1.5 i_ss = 0.02 c_ss = 1.0
            @variables y, i, c
            @shocks e
            @equations begin
                y[t] = ρ * y[t-1] + e[t]
                i[t] = i_ss + φ * y[t]
                c[t] = c_ss + 0.5 * y[t]
            end
            @steady_state begin y = 0.0; i = i_ss; c = c_ss end
        end
        m2_a1 = @model W1A2ConA1 begin
            @parameters ρ = 0.8 φ = 1.5 i_ss = 0.02 c_ss = 1.0
            @variables y, i, c
            @shocks e
            @equations begin
                y[t] = ρ * y[t-1] + e[t]
                i[t] = 0.0
                c[t] = c_ss + 0.5 * y[t]
            end
            @steady_state begin y = 0.0; i = 0.0; c = c_ss end
        end
        m2_a2 = @model W1A2ConA2 begin
            @parameters ρ = 0.8 φ = 1.5 i_ss = 0.02 c_ss = 1.0
            @variables y, i, c
            @shocks e
            @equations begin
                y[t] = ρ * y[t-1] + e[t]
                i[t] = i_ss + φ * y[t]
                c[t] = 0.5
            end
            @steady_state begin y = 0.0; i = i_ss; c = 0.5 end
        end
        m2_a12 = @model W1A2ConA12 begin
            @parameters ρ = 0.8 φ = 1.5 i_ss = 0.02 c_ss = 1.0
            @variables y, i, c
            @shocks e
            @equations begin
                y[t] = ρ * y[t-1] + e[t]
                i[t] = 0.0
                c[t] = 0.5
            end
            @steady_state begin y = 0.0; i = 0.0; c = 0.5 end
        end
        sp2 = _M._economy_to_compiled_spec(m2_ref, steady_state(m2_ref))
        c1 = parse_constraint(:(i[t] >= 0.0), sp2)
        c2 = parse_constraint(:(c[t] >= 0.5), sp2)
        alt_dict = Dict(
            (1, 0) => _M._economy_to_compiled_spec(m2_a1, steady_state(m2_a1)),
            (0, 1) => _M._economy_to_compiled_spec(m2_a2, steady_state(m2_a2)),
            (1, 1) => _M._economy_to_compiled_spec(m2_a12, steady_state(m2_a12)),
        )
        sh2 = zeros(25, 1)
        sh2[1, 1] = -2.0
        sol2_auto = occbin_solve(sp2, c1, c2; shock_path=sh2, n_periods=25)
        sol2_dict = occbin_solve(sp2, c1, c2, alt_dict; shock_path=sh2, n_periods=25)
        @test sol2_auto.converged && sol2_dict.converged
        @test sol2_dict.piecewise_path ≈ sol2_auto.piecewise_path atol = 1e-10
        @test sol2_dict.regime_history == sol2_auto.regime_history
    end

    # --- A4: :log-scaled OccBin bounds & non-positive level guard ---
    @testset "A4: :log-scaled OccBin bounds & non-positive ArgumentError" begin
        log_econ = @model W1ALogZlb begin
            @parameters ρ = 0.8 R_ss = 1.01 φ = 1.5
            @variables begin
                y
                @var R > 0 scale=:log
            end
            @shocks e
            @equations begin
                y[t] = ρ * y[t-1] + e[t]
                R[t] = R_ss * exp(φ * y[t])
            end
            @steady_state begin
                y = 0.0
                R = R_ss
            end
        end
        ss_log = steady_state(log_econ)
        sp_log = _M._economy_to_compiled_spec(log_econ, ss_log)
        @test sp_log.steady_state[2] ≈ log(1.01) atol = 1e-12

        c_log = parse_constraint(:(R[t] >= 1.0), sp_log)
        @test c_log.bound ≈ log(1.0) atol = 1e-12

        # Zero shock must NOT bind (R_ss = 1.01 > 1.0 -> log(1.01) > 0.0)
        sol_zero = occbin_solve(sp_log, c_log; shock_path=zeros(15, 1), n_periods=15)
        @test sol_zero.converged
        @test sum(sol_zero.regime_history) == 0

        # Negative shock pushes gross R below 1.0 -> binds at log(R) = 0.0 (level R = 1.0)
        sh_neg = zeros(20, 1)
        sh_neg[1, 1] = -0.05
        sol_bind = occbin_solve(sp_log, c_log; shock_path=sh_neg, n_periods=20)
        @test sol_bind.converged
        @test any(sol_bind.regime_history[:, 1] .== 1)
        R_lvl = exp.(sol_bind.piecewise_path[:, 2] .+ sol_bind.steady_state[2])
        @test minimum(R_lvl) >= 1.0 - 1e-9
        @test all(abs.(R_lvl[sol_bind.regime_history[:, 1] .== 1] .- 1.0) .< 1e-9)

        # Non-positive level bounds on :log-scaled variable throw ArgumentError
        @test_throws ArgumentError parse_constraint(:(R[t] >= 0.0), sp_log)
        @test_throws ArgumentError parse_constraint(:(R[t] >= -0.25), sp_log)

        bad_log_econ = @model W1ABadLogZlb begin
            @parameters ρ = 0.8 R_ss = 1.01 φ = 1.5
            @variables begin
                y
                @var R > 0 scale=:log
            end
            @shocks e
            @equations begin
                y[t] = ρ * y[t-1] + e[t]
                :taylor => R[t] = R_ss * exp(φ * y[t])
            end
            @constraints begin
                :zlb => (R[t] >= 0.0) ⟂ :taylor
            end
            @steady_state begin y = 0.0; R = R_ss end
        end
        @test_throws ArgumentError occbin_solve(bad_log_econ, sh_neg; n_periods=20)
    end

    # --- A5: Runtime bound override & alt_econ alignment ---
    @testset "A5: Runtime bound override & alt_econ alignment" begin
        econ_comp = @model W1ARuntimeBound begin
            @parameters ρ = 0.8 φ = 1.5 i_ss = 0.02
            @variables y, i
            @shocks e
            @equations begin
                y[t] = ρ * y[t-1] + e[t]
                :taylor => i[t] = i_ss + φ * y[t]
            end
            @constraints begin
                :zlb => (i[t] >= 0.0) ⟂ :taylor
            end
            @steady_state begin y = 0.0; i = i_ss end
        end
        sh = zeros(25, 1)
        sh[1, 1] = -0.05
        # Runtime bound 0.005 must override compile-time 0.0 in regimes[:binding]
        sol_ov = occbin_solve(econ_comp, :(i[t] >= 0.005); shock_path=sh, n_periods=25)
        @test sol_ov.converged
        @test any(sol_ov.regime_history[:, 1] .== 1)
        i_lvl = sol_ov.piecewise_path[:, 2] .+ sol_ov.steady_state[2]
        @test minimum(i_lvl) >= 0.005 - 1e-9
        @test all(abs.(i_lvl[sol_ov.regime_history[:, 1] .== 1] .- 0.005) .< 1e-9)

        # Permuted alt_econ that drops lag-2 auxiliary of i
        econ_lag2 = @model W1ALag2Ref begin
            @parameters ρ = 0.7 φ = 1.2 ρ_i1 = 0.3 ρ_i2 = 0.1 i_ss = 0.02
            @variables y, i
            @shocks e
            @equations begin
                y[t] = ρ * y[t-1] + e[t]
                :taylor => i[t] = (1 - ρ_i1 - ρ_i2) * i_ss + ρ_i1 * i[t-1] + ρ_i2 * i[t-2] + φ * y[t]
            end
            @steady_state begin y = 0.0; i = i_ss end
        end
        econ_lag2_alt = @model W1ALag2Alt begin
            @parameters ρ = 0.7
            @variables i, y   # intentionally permuted order & no i[t-2] auxiliary!
            @shocks e
            @equations begin
                i[t] = 0.0
                y[t] = ρ * y[t-1] + e[t]
            end
            @steady_state begin i = 0.0; y = 0.0 end
        end
        sol_ref_l2 = occbin_solve(econ_lag2, :(i[t] >= 0.0); shock_path=sh, n_periods=25)
        sol_alt_l2 = occbin_solve(econ_lag2, :(i[t] >= 0.0), econ_lag2_alt; shock_path=sh, n_periods=25)
        @test sol_ref_l2.converged && sol_alt_l2.converged
        @test sol_alt_l2.piecewise_path ≈ sol_ref_l2.piecewise_path atol = 1e-10
        @test sol_alt_l2.regime_history == sol_ref_l2.regime_history
    end

    # --- A6: HA multi-block negative/expression bounds & irf(::OccBinSolution) ---
    @testset "A6: Multi-block HA OccBin negative bounds & non-zero irf(sol, H)" begin
        blk_supply = @block W1ASupplyBlk begin
            @inputs i, Y
            @outputs r, A
            @equations begin
                :r => r[t] = i[t]
                :A => A[t] = 4.0 + 0.5 * (Y[t] - 1.0) - 2.0 * (i[t] - 0.02)
            end
        end
        blk_clear = @block W1AClearBlk begin
            @inputs A, Y, i, eps_d
            @outputs goods_mkt, taylor_res
            @parameters begin
                i_bar = 0.02
                i_floor = 0.01
                phi_y = 0.6
                Y_ss = 1.0
            end
            @equations begin
                :goods_mkt  => goods_mkt[t] = 0.1 * (A[t] - 4.0) + (Y[t] - Y_ss) - eps_d[t]
                :taylor_res => taylor_res[t] = i[t] - i_bar - phi_y * (Y[t] - Y_ss)
            end
        end
        # Unary minus literal bound: i >= -0.01
        ha_neg = Economy(
            blk_supply, blk_clear;
            name=:w1a_ha_neg,
            constraints=[_M.ConstraintIR(:zlb, :complementarity,
                                         _M.sym_var(:i, 0), :>=,
                                         _M.sym_call(:-, _M.sym_const(0.01));
                                         target_eq=:taylor_res)],
            metadata=Pair{Symbol,Any}[
                :ge_unknowns => [:Y, :i],
                :ge_targets => [:goods_mkt, :taylor_res],
                :ge_shocks => [:eps_d],
                :ge_exogenous => Dict(:eps_d => 0.0),
                :ge_guess => [1.0, 0.02],
            ],
        )
        sh_ha = zeros(10, 1)
        sh_ha[1, 1] = -0.25
        ha_sol = occbin_solve(ha_neg, sh_ha; n_periods=10)
        @test ha_sol.converged
        @test ha_sol.constraints[1].bound ≈ -0.01 atol = 1e-12
        i_col = findfirst(==("i"), ha_sol.varnames)
        i_lin = ha_sol.linear_path[:, i_col] .+ ha_sol.steady_state[i_col]
        i_pw = ha_sol.piecewise_path[:, i_col] .+ ha_sol.steady_state[i_col]
        @test minimum(i_lin) < -0.02
        @test minimum(i_pw) ≈ -0.01 atol = 1e-8
        @test any(ha_sol.regime_history[:, 1] .== 1)

        # Parameter-expression bound: i >= -i_floor (= -0.01)
        ha_pexpr = Economy(
            blk_supply, blk_clear;
            name=:w1a_ha_pexpr,
            constraints=[_M.ConstraintIR(:zlb, :complementarity,
                                         _M.sym_var(:i, 0), :>=,
                                         _M.sym_call(:-, _M.sym_param(:i_floor));
                                         target_eq=:taylor_res)],
            metadata=Pair{Symbol,Any}[
                :ge_unknowns => [:Y, :i],
                :ge_targets => [:goods_mkt, :taylor_res],
                :ge_shocks => [:eps_d],
                :ge_exogenous => Dict(:eps_d => 0.0),
                :ge_guess => [1.0, 0.02],
            ],
        )
        ha_sol_p = occbin_solve(ha_pexpr, sh_ha; n_periods=10)
        @test ha_sol_p.constraints[1].bound ≈ -0.01 atol = 1e-12
        @test ha_sol_p.piecewise_path ≈ ha_sol.piecewise_path atol = 1e-10

        # irf(ha_sol, H) reproduces exact non-zero HA OccBin IRF
        ha_irf = irf(ha_sol, 10; shock=1, shock_size=-0.25)
        @test ha_irf isa OccBinIRF{Float64}
        @test maximum(abs, ha_irf.piecewise) > 1e-3
        @test ha_irf.piecewise ≈ ha_sol.piecewise_path atol = 1e-10
        @test ha_irf.linear ≈ ha_sol.linear_path atol = 1e-10

        # RA irf(::OccBinSolution) retains custom alt_spec
        ra_ref = @model W1ARAIrfRef begin
            @parameters ρ = 0.8 φ = 1.5 i_ss = 0.02
            @variables y, i
            @shocks e
            @equations begin
                y[t] = ρ * y[t-1] + e[t]
                i[t] = i_ss + φ * y[t]
            end
            @steady_state begin y = 0.0; i = i_ss end
        end
        ra_alt = @model W1ARAIrfAlt begin
            @parameters ρ = 0.8
            @variables y, i
            @shocks e
            @equations begin
                y[t] = ρ * y[t-1] + e[t]
                i[t] = 0.005   # custom peg above 0.0 to detect retention
            end
            @steady_state begin y = 0.0; i = 0.005 end
        end
        ra_sh = zeros(15, 1); ra_sh[1, 1] = -0.05
        ra_sol = occbin_solve(ra_ref, :(i[t] >= 0.0), ra_alt; shock_path=ra_sh, n_periods=15)
        ra_irf = irf(ra_sol, 15; shock=1, shock_size=-0.05)
        @test ra_irf.piecewise ≈ ra_sol.piecewise_path atol = 1e-10
        @test (ra_irf.piecewise[1, 2] + ra_sol.steady_state[2]) ≈ 0.005 atol = 1e-10
    end

    # --- A7: OccBin polish (curb_retrench, backward exit, param bound, auto-extend) ---
    @testset "A7: OccBin curb_retrench, parameter bound & auto-extend sizing" begin
        # Backward scan relaxes ONLY the spell exit (index 4), never interior index 1
        old_v = BitVector([true, true, true, true, false])
        new_v = BitVector([false, false, false, false, false])
        _M._apply_curb_retrench!(new_v, old_v)
        @test new_v == BitVector([true, true, true, false, false])

        m_p = @model W1AParamBound begin
            @parameters ρ = 0.85 φ = 1.5 i_ss = 0.02 i_min = 0.004
            @variables y, i
            @shocks e
            @equations begin
                y[t] = ρ * y[t-1] + e[t]
                i[t] = i_ss + φ * y[t]
            end
            @steady_state begin y = 0.0; i = i_ss end
        end
        sp_p = _M._economy_to_compiled_spec(m_p, steady_state(m_p))
        c_p = parse_constraint(:(i[t] >= i_min), sp_p)
        @test c_p.bound ≈ 0.004 atol = 1e-12

        # 1-constraint curb_retrench on occbin_solve and occbin_irf
        sh_p = zeros(25, 1); sh_p[1, 1] = -0.05
        sol_cr = occbin_solve(sp_p, c_p; shock_path=sh_p, n_periods=25, curb_retrench=true)
        @test sol_cr.converged
        irf_cr = occbin_irf(sp_p, c_p, 1, 25; shock_size=-0.05, curb_retrench=true)
        @test irf_cr.piecewise ≈ sol_cr.piecewise_path atol = 1e-10

        # Auto-extend sizing when shock_in has more rows than initial nperiods
        ref_r = _M._extract_regime(sp_p)
        alt_sp = _M._derive_alternative_regime(sp_p, c_p)
        alt_r = _M._extract_regime(alt_sp)
        d_r = _M._regime_constant(sp_p)
        d_a = _M._regime_constant(alt_sp)
        sol_lin = solve(sp_p; method=:gensys)
        sh_long = zeros(50, 1); sh_long[1, 1] = -0.05
        pw_ext, rh_ext, conv_ext, _ = _M._solve_one_with_extend(
            ref_r, alt_r, d_r, d_a, sol_lin.G1, sol_lin.impact,
            sp_p, c_p, sh_long, 8, zeros(2); max_iter=100, warn_terminal=false)
        @test conv_ext
        @test size(pw_ext) == (8, 2)
        @test size(rh_ext) == (8, 1)
    end

    # --- A8: Exported linearize + gensys pipeline (< 1e-11 parity on NK & RBC) ---
    @testset "A8: linearize + gensys matches solve(:gensys) (< 1e-11) on NK & RBC" begin
        nk_c = @model W1ANKGensys begin
            @parameters β = 0.99 σ = 1.0 κ = 0.15 φ_π = 1.5 φ_y = 0.125 r_ss = 0.01 ρ_d = 0.8
            @variables y, π, R, d
            @shocks ε_d
            @equations begin
                y[t] = y[t+1] - (1 / σ) * (R[t] - r_ss - π[t+1]) + d[t]
                π[t] = β * π[t+1] + κ * y[t]
                R[t] = r_ss + φ_π * π[t] + φ_y * y[t]
                d[t] = ρ_d * d[t-1] + ε_d[t]
            end
            @steady_state begin y = 0.0; π = 0.0; R = r_ss; d = 0.0 end
        end
        rbc_nl = @model W1ARBCGensys begin
            @parameters α = 0.36 β = 0.99 δ = 0.025 γ = 2.0 ρ = 0.95 σ_a = 0.01
            @variables y, c, k, a
            @shocks ε
            @equations begin
                y[t] = exp(a[t]) * k[t-1]^α
                c[t] + k[t] - (1 - δ) * k[t-1] = y[t]
                c[t]^(-γ) = β * c[t+1]^(-γ) * (α * exp(a[t+1]) * k[t]^(α - 1) + 1 - δ)
                a[t] = ρ * a[t-1] + σ_a * ε[t]
            end
        end
        for econ in (nk_c, rbc_nl)
            ss_e = steady_state(econ)
            ld = linearize(econ; ss=ss_e)
            sol = solve(econ; ss=ss_e, method=:gensys)
            ld_spec = linearize(sol.spec)
            @test ld.Gamma0 == ld_spec.Gamma0 && ld.Gamma1 == ld_spec.Gamma1 && ld.Psi == ld_spec.Psi
            n = sol.spec.n_endog
            k = size(ld.Pi, 2)
            @test k > 0
            @test size(ld.Gamma0) == (n + k, n + k)
            @test size(ld.Pi) == (n + k, k)
            res = gensys(ld.Gamma0, ld.Gamma1, ld.C, ld.Psi, ld.Pi)
            res_conv = gensys(ld)
            @test res.eu == sol.eu == [1, 1]
            # κ(Γ₀) * eps(Float64) ≈ 1.3e-12 Frobenius across 5x5 Sims vs 8x8 quadratic QZ Schur pencils on x64 OpenBLAS
            @test res.G1[1:n, 1:n] ≈ sol.G1 atol = 1e-11
            @test maximum(abs, res.G1[:, (n+1):(n+k)]) < 1e-11
            @test res.impact[1:n, :] ≈ sol.impact atol = 1e-11
            @test res.C_sol[1:n] ≈ sol.C_sol atol = 1e-11
            @test res_conv.G1 ≈ sol.G1 atol = 1e-11
            @test res_conv.impact ≈ sol.impact atol = 1e-11
        end
    end

    # --- A9: Higher-order & global determinacy guards & is_determined(::ProjectionSolution) ---
    @testset "A9: Determinacy guards on perturbation, projection, PFI & VFI" begin
        nk_ind = @model W1ANKIndet begin
            @parameters β = 0.99 σ = 1.0 κ = 0.3 φ_π = 0.5 φ_y = 0.0 ρ_d = 0.8 σ_d = 0.01
            @variables y, π, R, d
            @shocks ε_d
            @equations begin
                y[t] = y[t+1] - (1 / σ) * (R[t] - π[t+1]) + d[t]
                π[t] = β * π[t+1] + κ * y[t]
                R[t] = φ_π * π[t] + φ_y * y[t]
                d[t] = ρ_d * d[t-1] + σ_d * ε_d[t]
            end
            @steady_state begin y = 0.0; π = 0.0; R = 0.0; d = 0.0 end
        end
        ar_exp = @model W1AARExp begin
            @parameters ρ = 1.5 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
            @steady_state begin y = 0.0 end
        end
        @test_throws DSGESolveError perturbation_solver(nk_ind; order=2)
        @test_throws DSGESolveError collocation_solver(nk_ind; degree=2)
        @test_throws DSGESolveError pfi_solver(nk_ind; degree=2)
        @test_throws DSGESolveError perturbation_solver(ar_exp; order=2)
        @test_throws DSGESolveError vfi_solver(
            ar_exp; utility=(y, yl, e, th) -> -y[1]^2, beta=0.95, degree=2)

        # Opt-in allow_indeterminate=true succeeds and reports honest is_determined == false
        _suppress_warnings() do
            p_ind = perturbation_solver(nk_ind; order=2, allow_indeterminate=true)
            @test !is_determined(p_ind)
            c_ind = collocation_solver(nk_ind; degree=2, max_iter=20, allow_indeterminate=true)
            @test c_ind isa ProjectionSolution
            @test !is_determined(c_ind)
        end
    end

    # --- A10: Structural lag incidence in _state_control_indices ---
    @testset "A10: Structural lag incidence preserves zero-1st-order quadratic states" begin
        quad_lag = @model W1AQuadLag begin
            @parameters β = 0.5 σ = 0.05
            @variables k, y
            @shocks ε
            @equations begin
                k[t] = 0.5 * k[t-1]^2 + σ * ε[t]
                y[t] = β * y[t+1] + k[t] + 0.3 * k[t-1]^2
            end
            @steady_state begin k = 0.0; y = 0.0 end
        end
        ss_q = steady_state(quad_lag)
        ld_q = linearize(quad_lag; ss=ss_q)
        # First-order lag Jacobian is identically zero at k_ss = 0!
        @test maximum(abs, ld_q.Gamma1[1:2, 1:2]) < 1e-14
        st_idx, ct_idx = _M._state_control_indices(ld_q)
        @test st_idx == [1]
        @test ct_idx == [2]
        pert_q = perturbation_solver(quad_lag; ss=ss_q, order=2)
        @test pert_q.state_indices == [1]
        # Second derivative of k_t = 0.5 * k_{t-1}^2 is ∂²k_t/∂k_{t-1}² = 1.0 -> hxx[1,1] ≈ 1.0
        @test pert_q.hxx[1, 1] ≈ 1.0 atol = 1e-6
    end

    # --- A11 & H4: Augmented GIRF/FEVD/Projection slicing & GIRF RNG ---
    @testset "A11 & H4: Augmented GIRF/FEVD/Projection slicing & GIRF rng/seed" begin
        ar2_nl = @model W1AAR2Aug begin
            @parameters a1 = 0.5 a2 = 0.2 c2 = 0.05 σ = 0.02
            @variables y
            @shocks ε
            @equations begin
                y[t] = a1 * y[t-1] + a2 * y[t-2] + c2 * y[t-1]^2 + σ * ε[t]
            end
            @steady_state begin y = 0.0 end
        end
        pert2 = perturbation_solver(ar2_nl; order=2)
        @test pert2.spec.augmented
        @test pert2.spec.n_original_endog == 1

        g_s1 = irf(pert2, 10; irf_type=:girf, n_draws=30, seed=4242)
        g_s2 = irf(pert2, 10; irf_type=:girf, n_draws=30, seed=4242)
        g_s3 = irf(pert2, 10; irf_type=:girf, n_draws=30, seed=9999)
        g_rng = irf(pert2, 10; irf_type=:girf, n_draws=30, rng=Xoshiro(4242))
        @test size(g_s1.values) == (10, 1, 1)
        @test g_s1.variables == ["y"]
        @test g_s1.values == g_s2.values
        @test g_s1.values == g_rng.values
        @test maximum(abs, g_s1.values .- g_s3.values) > 0.0

        fv_u = fevd(pert2, 10; unconditional=true)
        @test fv_u.variables == ["y"]
        @test size(fv_u.proportions) == (1, 1, 1)
        fv_h = fevd(pert2, 10)
        @test fv_h.variables == ["y"] && size(fv_h.proportions) == (1, 1, 10)

        proj_aug = collocation_solver(ar2_nl; degree=3, tol=1e-7)
        @test proj_aug.converged
        rng = Xoshiro(7711)
        sim_p = simulate(proj_aug, 20; rng=rng)
        @test size(sim_p) == (20, 1)
        @test all(isfinite, sim_p)
        ir_p = irf(proj_aug, 10)
        @test size(ir_p.values) == (10, 1, 1)
        @test ir_p.variables == ["y"]
    end

    # --- A12: pfi_solver & vfi_solver pre-damping convergence & nonlinear leads ---
    @testset "A12: PFI & VFI pre-damping convergence & nonlinear leads" begin
        rbc_g = @model W1ARBCGlobal begin
            @parameters α = 0.36 β = 0.99 δ = 0.025 γ = 2.0 ρ = 0.9 σ_a = 0.01
            @variables c, k, a
            @shocks ε
            @equations begin
                c[t]^(-γ) = β * c[t+1]^(-γ) * (α * exp(a[t+1]) * k[t]^(α - 1) + 1 - δ)
                k[t] = (1 - δ) * k[t-1] + exp(a[t]) * k[t-1]^α - c[t]
                a[t] = ρ * a[t-1] + σ_a * ε[t]
            end
        end
        ss_g = steady_state(rbc_g)

        # Invalid damping rejected
        for bad_d in (0.0, -0.1, 1.5)
            @test_throws ArgumentError pfi_solver(rbc_g; ss=ss_g, degree=3, damping=bad_d)
            @test_throws ArgumentError vfi_solver(
                rbc_g; ss=ss_g, utility=(y, yl, e, th) -> (y[1]^(1 - 2.0)) / (1 - 2.0),
                beta=0.99, degree=2, damping=bad_d)
        end

        # Small damping must NOT falsely declare convergence in 1 step with loose damped change
        _suppress_warnings() do
            sol_tiny_d = pfi_solver(rbc_g; ss=ss_g, degree=3, damping=0.01,
                                    tol=1e-4, max_iter=1, verbose=false)
            @test !sol_tiny_d.converged
        end

        # PFI with next_state=:nonlinear matches collocation_solver tightly
        sol_col = collocation_solver(rbc_g; ss=ss_g, degree=3, next_state=:nonlinear, tol=1e-8)
        sol_pfi = pfi_solver(rbc_g; ss=ss_g, degree=3, next_state=:nonlinear,
                             damping=0.8, tol=1e-7, max_iter=300, verbose=false)
        @test sol_col.converged && sol_pfi.converged
        @test sol_pfi.residual_norm < 1e-7
        ee_col = max_euler_error(sol_col; n_test=200, next_state=:nonlinear, seed=1012)
        ee_pfi = max_euler_error(sol_pfi; n_test=200, next_state=:nonlinear, seed=1012)
        @test ee_pfi < 1e-2
        @test abs(ee_pfi - ee_col) <= max(1e-4, 0.25 * ee_col)
        @test maximum(abs, sol_pfi.coefficients .- sol_col.coefficients) < 1e-3
    end

    # --- H4 & H6: Solver option parity, GE RI damping warn & constraints.jl catch ---
    @testset "H4 & H6: Option parity, PF kwargs/homotopy, RI warn & catch narrowing" begin
        ar_s = @model W1AOptParity begin
            @parameters ρ = 0.85 σ = 0.02
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
            @steady_state begin y = 0.0 end
        end
        ss_s = steady_state(ar_s)
        sp_s = _M._economy_to_compiled_spec(ar_s, ss_s)

        # rank_rtol forwarded in :klein and :blanchard_kahn; warn_cluster=false suppresses warning
        sol_k = solve(ar_s; ss=ss_s, method=:klein, rank_rtol=1e-10)
        sol_bk = solve(ar_s; ss=ss_s, method=:blanchard_kahn, rank_rtol=1e-10)
        @test sol_k.eu == sol_bk.eu == [1, 1]
        @test sol_k.G1 ≈ sol_bk.G1 atol = 1e-12
        @test_nowarn _M._place_divhat([1.0, 1.0 - 5e-7, 0.5], 1.0 + 1e-8, 1e-6; warn_cluster=false)

        # DimensionMismatch on mismatched initial_coeffs
        bad_coeffs = zeros(99, 99)
        @test_throws DimensionMismatch collocation_solver(ar_s; ss=ss_s, degree=3, initial_coeffs=bad_coeffs)
        @test_throws DimensionMismatch pfi_solver(ar_s; ss=ss_s, degree=3, initial_coeffs=bad_coeffs)
        rbc_vfi_ic = @model W1AVFIInitC begin
            @parameters α = 0.36 β = 0.99 δ = 0.025 ρ = 0.9 σ_a = 0.01
            @variables c, k, a
            @shocks ε
            @equations begin
                1 / c[t] = β * (1 / c[t+1]) * (α * exp(a[t+1]) * k[t]^(α - 1) + 1 - δ)
                k[t] = (1 - δ) * k[t-1] + exp(a[t]) * k[t-1]^α - c[t]
                a[t] = ρ * a[t-1] + σ_a * ε[t]
            end
        end
        ss_vfi_ic = steady_state(rbc_vfi_ic)
        @test_throws DimensionMismatch vfi_solver(
            rbc_vfi_ic; ss=ss_vfi_ic, utility=log, consumption=:c, beta=0.99,
            transition=(x, a, e, th) -> x, control_bounds=(x, th) -> ([0.1], [2.0]),
            degree=2, n_grid=5, initial_coeffs=bad_coeffs)

        # Adaptive collocation forwards next_state=:nonlinear cleanly
        sol_adapt = collocation_solver(ar_s; ss=ss_s, degree=2, adaptive=true,
                                       max_refinements=1, euler_tol=1e-6,
                                       next_state=:nonlinear, tol=1e-7)
        @test sol_adapt.converged

        # perfect_foresight forwards max_iter, abstol & homotopy to :madnlp and :nlopt
        rbc_pf = @model W1APFOpt begin
            @parameters α = 0.36 β = 0.99 δ = 0.025 γ = 2.0 σ_e = 0.02
            @variables k, c
            @shocks ε
            @equations begin
                c[t]^(-γ) = β * c[t+1]^(-γ) * (α * k[t]^(α - 1) + 1 - δ)
                k[t] = (1 - δ) * k[t-1] + k[t-1]^α - c[t] + σ_e * ε[t]
            end
        end
        ss_pf = steady_state(rbc_pf)
        sp_pf = _M._economy_to_compiled_spec(rbc_pf, ss_pf)
        nlc_pf = nonlinear_constraint((y, yl, yld, e, th) -> y[2] / y[1] - 0.5; label="ck_cap")
        cons_pf = [variable_bound(:k; lower=0.1), variable_bound(:c; lower=0.1), nlc_pf]
        sh_pf = zeros(6, 1); sh_pf[1, 1] = 1.0

        _suppress_warnings() do
            pf_m1 = perfect_foresight(sp_pf; n_periods=6, shock_path=sh_pf,
                                      constraints=cons_pf, solver=:madnlp, max_iter=1, abstol=1e-12)
            @test !pf_m1.converged
            @test pf_m1.iterations <= 1

            pf_mh = perfect_foresight(sp_pf; n_periods=6, shock_path=sh_pf,
                                      constraints=cons_pf, solver=:madnlp, homotopy=true, tol=1e-8)
            @test pf_mh.converged

            pf_n1 = perfect_foresight(sp_pf; n_periods=6, shock_path=sh_pf,
                                      constraints=cons_pf, solver=:nlopt, max_iter=1, abstol=1e-12)
            @test !pf_n1.converged
            @test pf_n1.iterations == 1

            pf_nh = perfect_foresight(sp_pf; n_periods=6, shock_path=sh_pf,
                                      constraints=cons_pf, solver=:nlopt,
                                      max_iter=500, homotopy=true, tol=1e-6)
            @test pf_nh.converged
            @test pf_nh.path ≈ pf_mh.path atol = 1e-4
        end

        # GE RI minimal realization warns when damping near-unit-root eigenvalues
        irfs_unit = [reshape([0.9999^(k - 1)], 1, 1) for k in 1:20]
        res_ri = @test_logs (:warn, r"near-unit-root") _M._ge_ri_realize_ma(irfs_unit)
        @test maximum(abs, eigvals(res_ri.A)) <= 0.999 + 1e-9

        # H6: constraints.jl _resolve_mcp_pairing rethrows BoundsError (no bare catch swallowing)
        bad_fn = (yt, yl, yld, e, th) -> yt[99]
        bad_eq = _M._NamedEquation(:eq1, :y, :(y[t]), bad_fn)
        bad_spec = _M._CompiledSpec{Float64}(
            [:y], [:e], Symbol[], Dict{Symbol,Float64}(),
            [bad_eq], Function[bad_fn], 0, Int[], [0.0])
        @test_throws BoundsError _M._resolve_mcp_pairing(
            bad_spec, [variable_bound(:y; lower=0.0)], [0.0], [Inf])
    end
end
