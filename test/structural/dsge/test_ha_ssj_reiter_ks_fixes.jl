# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using LinearAlgebra
using SparseArrays
using Statistics
using Random
using MacroEconometricModels

const M = MacroEconometricModels

function _compact_aiyagari_setup(; n_a::Int=60, n_e::Int=3, a_max::Float64=150.0)
    grid = HAGrid(; assets=(0.0, a_max, n_a), income_states=n_e, grid_type=:geometric)
    ir = rouwenhorst(0.966, 0.5, n_e; sigma_is=:unconditional)
    e_norm = exp.(ir.states)
    e_norm ./= dot(ir.stationary_dist, e_norm)
    income = IncomeProcess{Float64}(ir.transition, e_norm, ir.stationary_dist, :income)
    u, up, upi = M._crra_utility(1.0)
    ip = IndividualProblem{Float64}(u, up, upi, 0.99, M._ks_budget, [0.0], nothing, 1)
    agg = Pair{Symbol,Function}[:K => M._agg_var1]
    hp = Dict{Symbol,Float64}(
        :alpha => 0.36, :delta => 0.025, :Z => 1.0, :L => 1.0,
        :rho_z => 0.95, :sigma_z => 0.007,
    )
    hh = HouseholdSystem{Float64}(ip, income, grid, agg, hp)
    spec = M._wrap_ha_spec(hh;
        params=[:alpha, :delta, :rho_z, :sigma_z],
        param_values=Dict{Symbol,Float64}(:alpha => 0.36, :delta => 0.025,
                                          :rho_z => 0.95, :sigma_z => 0.007))
    return spec, ip, grid, income, hp
end

@testset "HA Core Perf, SSJ, Reiter & Krusell-Smith Fixes (#1068-#1071)" begin

    # Shared compact Aiyagari steady state used across sections
    spec_a, ip_a, grid_a, inc_a, hp_a = _compact_aiyagari_setup(; n_a=60, n_e=3)
    ss_a = compute_steady_state(spec_a; r_bounds=(-0.02, 0.04), max_iter=50, tol=1e-6)

    # =========================================================================
    # #1068: HA Core Performance & Exact Parity
    # =========================================================================
    @testset "#1068: _stationary_dist_young pinned sparse LU & _young_push!" begin
        a_pol = ss_a.policies[:savings]
        Lambda = M._build_transition_matrix(a_pol, grid_a, inc_a)
        N = size(Lambda, 1)

        # Pinned sparse system must NOT densify row p (O(nnz + N) nonzeros)
        A_pin = M._build_pinned_transition_system(Lambda, 1)
        @test nnz(A_pin) <= nnz(Lambda) + 2 * N

        # Stationary distribution via sparse pinned LU matches power iteration
        d_lu, ok_lu = M._stationary_dist_young(Lambda; tol=1e-12)
        @test ok_lu
        @test sum(d_lu) ≈ 1.0 atol=1e-12
        @test all(d_lu .>= 0.0)
        @test maximum(abs, Lambda * d_lu .- d_lu) < 1e-10

        d_pow = fill(1.0 / N, N)
        for _ in 1:5000
            d_next = Lambda * d_pow
            if maximum(abs, d_next .- d_pow) < 1e-13
                d_pow = d_next
                break
            end
            d_pow = d_next
        end
        d_pow ./= sum(d_pow)
        @test maximum(abs, d_lu .- d_pow) < 1e-9

        # Reducible transition matrix (identity on assets) falls back cleanly
        grid_r = HAGrid(; assets=(0.0, 10.0, 6), income_states=2)
        inc_r = IncomeProcess{Float64}([0.8 0.2; 0.2 0.8], [0.5, 1.5], [0.5, 0.5], :income)
        a_id = repeat(grid_r.grids[1], 1, 2)
        Lambda_id = M._build_transition_matrix(a_id, grid_r, inc_r)
        d_red, ok_red = M._stationary_dist_young(Lambda_id; tol=1e-10)
        @test ok_red
        @test sum(d_red) ≈ 1.0 atol=1e-10
        @test all(d_red .>= 0.0)

        # 1-asset zero-alloc _young_push! exact parity with Lambda * d
        rng = Random.Xoshiro(1068)
        d_rand = rand(rng, N)
        d_rand ./= sum(d_rand)
        d_push = zeros(Float64, N)
        M._young_push!(d_push, d_rand, a_pol, grid_a, inc_a.transition)
        @test d_push ≈ Lambda * d_rand atol=1e-13
        @test sum(d_push) ≈ 1.0 atol=1e-13

        # 2-asset zero-alloc _young_push! exact parity with 2-asset Lambda * d
        spec2 = M._two_asset_hank_example(; n_liquid=6, n_illiquid=5, n_e=2, B_supply=1.0)
        hh2 = M._hh(spec2)
        p2 = Dict{Symbol,Float64}(:r => 0.015, :r_a => 0.015, :r_b => 0.005, :w => 1.0, :tau => 0.005)
        _, b_pol2, a_pol2, _, _, _ = M._two_asset_hh_solve(
            hh2.individual, hh2.grid, hh2.income, p2;
            max_iter=30, tol=1e-6, howard_steps=5, return_conv=true)
        Lambda2 = M._build_transition_matrix(b_pol2, a_pol2, hh2.grid, hh2.income)
        N2 = size(Lambda2, 1)
        d2_rand = rand(rng, N2)
        d2_rand ./= sum(d2_rand)
        d2_push = zeros(Float64, N2)
        M._young_push!(d2_push, d2_rand, b_pol2, a_pol2, hh2.grid, hh2.income.transition)
        @test d2_push ≈ Lambda2 * d2_rand atol=1e-13
        @test sum(d2_push) ≈ 1.0 atol=1e-13
    end

    @testset "#1068: Safeguarded Brent steady state converges in <= 15 iterations" begin
        @test ss_a.converged
        @test abs(ss_a.excess_demand) < 1e-5
        @test ss_a.iterations <= 15
    end

    @testset "#1068 + #1067: Deduplicated HetBlock Jacobian & cached_block_jacs" begin
        Th = 15
        hb = HetBlock(spec_a, ss_a; inputs=[:r, :w], outputs=[:A, :C], name=:household)
        J_hb = block_jacobian(hb, Th)

        # Deduplicated multi-output pass matches single-output _ssj_jacobian bit-for-bit
        for inp in (:r, :w), out in (:A, :C)
            J_ref = M._ssj_jacobian(ss_a, ip_a, grid_a, inc_a, inp, out; T_horizon=Th)
            @test J_hb[(out, inp)] == J_ref
        end

        # cached_block_jacs caches ONLY HetBlock (never SimpleBlock), and aggregate
        # parameter changes recompute SimpleBlocks accurately while reusing HetBlock
        cache = Dict{Symbol,Any}()
        sol_1 = solve(spec_a; method=:ssj, ss=ss_a, T_horizon=Th, n_reduced=6,
                      cached_block_jacs=cache)
        @test haskey(cache, :household)
        @test !haskey(cache, :firm)
        @test !haskey(cache, :asset_market)

        sol_2 = solve(spec_a; method=:ssj, ss=ss_a, T_horizon=Th, n_reduced=6,
                      cached_block_jacs=cache)
        @test irf(sol_1, 10).values ≈ irf(sol_2, 10).values atol=1e-14

        # Perturb rho_z on spec (aggregate parameter only) while reusing cache
        hp_alt = copy(hp_a); hp_alt[:rho_z] = 0.80
        spec_alt = M._replace_household(spec_a; het_params=hp_alt)
        spec_alt = M._copy_compiled_spec(spec_alt;
            param_values=merge(spec_a.param_values, Dict(:rho_z => 0.80)))
        sol_alt_cached = solve(spec_alt; method=:ssj, ss=ss_a, T_horizon=Th, n_reduced=6,
                               cached_block_jacs=cache)
        sol_alt_fresh = solve(spec_alt; method=:ssj, ss=ss_a, T_horizon=Th, n_reduced=6)
        @test irf(sol_alt_cached, 10).values ≈ irf(sol_alt_fresh, 10).values atol=1e-13
        @test !(irf(sol_alt_cached, 10).values ≈ irf(sol_1, 10).values)
    end

    # =========================================================================
    # #1069: SSJ Timing, No Eigenvalue Rescaling, Two-Asset GE
    # =========================================================================
    @testset "#1069: Euler r_{t+1} & after-tax gross_R timing in EGM & SSJ" begin
        tau_k = 0.30
        taxed_budget(a, e, p) = (1.0 + (1.0 - tau_k) * p[:r]) * a + p[:w] * e
        u, up, upi = M._crra_utility(1.0)
        ip_tax = IndividualProblem{Float64}(u, up, upi, 0.99, taxed_budget, [0.0], nothing, 1)
        p_ss = Dict{Symbol,Float64}(:r => 0.01, :w => 1.0)
        c_ss, a_ss, conv = M._egm_solve(ip_tax, grid_a, inc_a, p_ss; max_iter=2000, tol=1e-11)
        @test conv

        # _egm_backward_step fixed point under taxed budget
        c_fp, a_fp = M._egm_backward_step(ip_tax, grid_a, inc_a, p_ss, c_ss)
        @test maximum(abs, c_fp .- c_ss) < 1e-9
        @test maximum(abs, a_fp .- a_ss) < 1e-9

        # Perturbing ONLY prices_next[:r] moves consumption down and savings up via Euler
        p_next = Dict{Symbol,Float64}(:r => 0.01 + 1e-3, :w => 1.0)
        c_rnext, a_rnext = M._egm_backward_step(ip_tax, grid_a, inc_a, p_ss, c_ss;
                                                prices_next=p_next)
        @test maximum(abs, c_rnext .- c_ss) > 1e-5
        @test mean(c_rnext .- c_ss) < 0.0
        @test mean(a_rnext .- a_ss) > 0.0

        # Fake-news Jacobian matches direct nonlinear _block_evaluate FD for BOTH
        # :ex_post (production Aiyagari) and :ex_ante (Huggett)
        Th = 12
        eps_fd = 1e-5
        hb_a = HetBlock(spec_a, ss_a; inputs=[:r, :w], outputs=[:A], name=:hh_a)
        J_a = block_jacobian(hb_a, Th)[(:A, :r)]
        base_a = M._block_evaluate(hb_a, Dict(:r => fill(ss_a.prices[:r], Th),
                                              :w => fill(ss_a.prices[:w], Th)), Th)[:A]
        for s in (1, 2, 4)
            r_path = fill(ss_a.prices[:r], Th)
            r_path[s] += eps_fd
            out_p = M._block_evaluate(hb_a, Dict(:r => r_path,
                                                 :w => fill(ss_a.prices[:w], Th)), Th)[:A]
            fd_col = (out_p .- base_a) ./ eps_fd
            @test maximum(abs, J_a[:, s] .- fd_col) / max(1.0, maximum(abs, fd_col)) < 1e-3
        end

        spec_h = M._huggett_example(; credit_limit=-2.0, a_max=6.0, n_a=50)
        ss_h = compute_steady_state(spec_h; max_iter=50, tol=1e-6)
        hb_h = HetBlock(spec_h, ss_h; inputs=[:r, :w], outputs=[:A], name=:hh_h)
        J_h = block_jacobian(hb_h, Th)[(:A, :r)]
        base_h = M._block_evaluate(hb_h, Dict(:r => fill(ss_h.prices[:r], Th),
                                              :w => fill(ss_h.prices[:w], Th)), Th)[:A]
        for s in (1, 2, 4)
            r_path = fill(ss_h.prices[:r], Th)
            r_path[s] += eps_fd
            out_p = M._block_evaluate(hb_h, Dict(:r => r_path,
                                                 :w => fill(ss_h.prices[:w], Th)), Th)[:A]
            fd_col = (out_p .- base_h) ./ eps_fd
            @test maximum(abs, J_h[:, s] .- fd_col) / max(1.0, maximum(abs, fd_col)) < 1e-3
        end
    end

    @testset "#1069: _ssj_realize never silently rescales explosive IRFs" begin
        Th = 30
        irf_explosive = reshape([1.08^(t - 1) for t in 1:Th], 1, Th)
        sol_exp = @test_logs (:warn, r"spectral radius"i) M._ssj_realize(
            spec_a, ss_a, irf_explosive, ["K"], Dict{Symbol,Matrix{Float64}}(), Th, 4)
        @test sol_exp.linear_solution.eu == [0, 0]
        @test maximum(abs, eigvals(sol_exp.linear_solution.G1)) > 1.05
    end

    @testset "#1069: Two-asset SSJ genuine (K, r_b) GE solve" begin
        spec2 = M._two_asset_hank_example(; n_liquid=8, n_illiquid=7, n_e=2, B_supply=1.0)
        ss2 = compute_steady_state(spec2; max_iter=12, tol=5e-2, grid_check=:none)
        Th2 = 16
        sol2 = solve(spec2; method=:ssj, ss=ss2, T_horizon=Th2, n_reduced=6)
        @test sol2 isa HADSGESolution
        @test haskey(sol2.jacobians, :H_U)
        @test haskey(sol2.jacobians, :H_Z)
        @test haskey(sol2.jacobians, :J_r_A)
        @test size(sol2.jacobians[:H_U], 1) in (Th2, 2 * Th2)
        @test "K" in sol2.variables
        @test "r_a" in sol2.variables
        @test "w" in sol2.variables
        @test "Y" in sol2.variables
        @test "C" in sol2.variables
        ir2 = irf(sol2, 10)
        @test all(isfinite, ir2.values)
        @test maximum(abs, ir2.values) > 0.0
    end

    # =========================================================================
    # #1070: Genuine Rational-Expectations Reiter Linearization
    # =========================================================================
    @testset "#1070: RE Reiter structure, zero impact K jump, and SSJ IRF parity" begin
        sol_r = solve(spec_a; method=:reiter, ss=ss_a, n_reduced=20)
        sol_s = solve(spec_a; method=:ssj, ss=ss_a, T_horizon=150, n_reduced=20)

        # Minimal state [d̃; Z_{t-1}]: no collinear redundant K state
        @test size(sol_r.linear_solution.G1, 1) == sol_r.n_reduced + 1
        @test is_determined(sol_r)
        @test is_stable(sol_r)
        @test maximum(abs, eigvals(sol_r.linear_solution.G1)) < 1.0

        # Orthonormal zero-sum distribution basis U_k
        U = sol_r.reduction_basis
        @test size(U) == (grid_a.total_individual_states, sol_r.n_reduced)
        @test U' * U ≈ Matrix{Float64}(I, sol_r.n_reduced, sol_r.n_reduced) atol=1e-8
        @test maximum(abs, vec(sum(U; dims=1))) < 1e-10

        # Full aggregate observables & EXACT zero impact jump on predetermined K
        @test sol_r.variables == ["K", "r", "w", "Y", "C"]
        @test sol_r.D_obs[1, 1] == 0.0

        H = 20
        ir_r = irf(sol_r, H)
        ir_s = irf(sol_s, H)
        @test ir_r.values[1, 1, 1] == 0.0     # K does not jump on impact
        @test ir_r.values[2, 1, 1] > 0.0      # K rises in period after positive TFP shock
        @test ir_r.values[1, 2, 1] > 0.0      # r rises on impact
        @test ir_r.values[1, 3, 1] > 0.0      # w rises on impact
        @test ir_r.values[1, 4, 1] > 0.0      # Y rises on impact
        @test ir_r.values[1, 5, 1] > 0.0      # C rises on impact

        # Close IRF parity between RE Reiter and SSJ on r, w, Y, and aligned K
        # (Reiter K[h+1] = end-of-period-h capital = SSJ K[h])
        @test ir_r.values[1, 2, 1] ≈ ir_s.values[1, 2, 1] rtol=0.05
        @test ir_r.values[1, 3, 1] ≈ ir_s.values[1, 3, 1] rtol=0.05
        @test ir_r.values[1, 4, 1] ≈ ir_s.values[1, 4, 1] rtol=0.05
        @test cor(ir_r.values[2:H, 1, 1], ir_s.values[1:(H - 1), 1, 1]) > 0.99
        @test cor(ir_r.values[:, 2, 1], ir_s.values[:, 2, 1]) > 0.98
        @test cor(ir_r.values[:, 4, 1], ir_s.values[:, 4, 1]) > 0.99
        K_scale = maximum(abs, ir_s.values[1:(H - 1), 1, 1])
        @test maximum(abs, ir_r.values[2:H, 1, 1] .- ir_s.values[1:(H - 1), 1, 1]) / K_scale < 0.12
    end

    @testset "#1070: RE Reiter on Huggett, endogenous labor, and two-asset" begin
        # Huggett RE Reiter
        spec_h = M._huggett_example(; credit_limit=-2.0, a_max=6.0, n_a=50)
        ss_h = compute_steady_state(spec_h; max_iter=50, tol=1e-6)
        sol_rh = solve(spec_h; method=:reiter, ss=ss_h, n_reduced=12)
        @test size(sol_rh.linear_solution.G1, 1) == sol_rh.n_reduced + 1
        @test sol_rh.variables == ["r", "C"]
        @test is_determined(sol_rh) && is_stable(sol_rh)
        ir_rh = irf(sol_rh, 12)
        @test ir_rh.values[1, 1, 1] < 0.0     # positive endowment shock lowers r

        # Endogenous labor (GHH) RE Reiter exposes "L"
        ls_ghh = LaborSupply(; kind=:ghh, psi=1.0, frisch=0.5)
        ip_lab = IndividualProblem{Float64}(
            ip_a.utility, ip_a.utility_prime, ip_a.utility_prime_inv,
            ip_a.beta, ip_a.budget_fn, [0.0], nothing, 1; labor=ls_ghh)
        spec_lab = M._replace_household(spec_a; individual=ip_lab)
        ss_lab = compute_steady_state(spec_lab; r_bounds=(-0.02, 0.04), max_iter=50, tol=1e-5)
        sol_rlab = solve(spec_lab; method=:reiter, ss=ss_lab, n_reduced=12)
        @test "L" in sol_rlab.variables
        @test sol_rlab.D_obs[1, 1] == 0.0
        @test is_determined(sol_rlab) && is_stable(sol_rlab)

        # Two-asset Reiter wires wage channel + zero impact jump on K
        spec2 = M._two_asset_hank_example(; n_liquid=8, n_illiquid=7, n_e=2, B_supply=1.0)
        ss2 = compute_steady_state(spec2; max_iter=12, tol=5e-2, grid_check=:none)
        sol_r2 = solve(spec2; method=:reiter, ss=ss2, n_reduced=4)
        @test size(sol_r2.linear_solution.G1, 1) == sol_r2.n_reduced + 1
        @test sol_r2.variables == ["K", "B", "r_a", "r_b", "w", "Y", "C"]
        @test sol_r2.D_obs[1, 1] == 0.0       # predetermined K has zero impact jump
        ir_r2 = irf(sol_r2, 10)
        @test ir_r2.values[1, 1, 1] == 0.0
        @test ir_r2.values[1, 5, 1] > 0.0     # wage rises on impact
        @test ir_r2.values[1, 6, 1] > 0.0     # output rises on impact
    end

    # =========================================================================
    # #1071: Krusell-Smith TFP/PLM & Two-Asset EGM Upper Envelope
    # =========================================================================
    @testset "#1071: Non-uniform Lagrange derivative & Fella/Iskhakov upper envelope" begin
        # 3-point non-uniform Lagrange derivative is exact on arbitrary quadratics
        x_nonunif = M._make_asset_grid(0.0, 40.0, 25, :double_exp)
        f_quad(x) = 3.0 * x^2 - 2.5 * x + 7.0
        df_exact(x) = 6.0 * x - 2.5
        y_q = f_quad.(x_nonunif)
        w_l, w_m, w_r = M._lagrange3_deriv_weights(x_nonunif)
        n_q = length(x_nonunif)
        df_num = zeros(n_q)
        df_num[1] = w_l[1] * y_q[1] + w_m[1] * y_q[2] + w_r[1] * y_q[3]
        for i in 2:(n_q - 1)
            df_num[i] = w_l[i] * y_q[i - 1] + w_m[i] * y_q[i] + w_r[i] * y_q[i + 1]
        end
        df_num[n_q] = w_l[n_q] * y_q[n_q - 2] + w_m[n_q] * y_q[n_q - 1] + w_r[n_q] * y_q[n_q]
        @test maximum(abs, df_num .- df_exact.(x_nonunif)) < 1e-10

        # Upper-envelope filter eliminates folded non-concave branch and sorts strictly
        x_fold = [1.0, 2.0, 3.0, 4.0, 2.5, 3.5, 5.0, 6.0]
        c_fold = [0.5, 0.9, 1.2, 1.4, 1.5, 1.9, 2.4, 2.8]
        v_fold = [1.0, 2.0, 2.7, 3.1, 2.9, 3.6, 4.5, 5.2]  # upper branch dominates at x >= 2.5
        x_env, c_env, v_env = M._upper_envelope_egm(x_fold, c_fold, v_fold)
        @test issorted(x_env; lt=<)
        @test length(x_env) >= 4
        # Point at x=3.0 (v=2.7) lies below upper branch [2.5, 3.5] (v≈3.25) and is pruned
        @test !(3.0 in x_env)
        # Upper branch knot at x=3.5 (v=3.6) survives
        @test 3.5 in x_env

        # Two-asset EGM with Howard steps converges cleanly
        spec2 = M._two_asset_hank_example(; n_liquid=12, n_illiquid=10, n_e=2, B_supply=1.0)
        hh2 = M._hh(spec2)
        p2 = Dict{Symbol,Float64}(:r => 0.015, :r_a => 0.015, :r_b => 0.005, :w => 1.0, :tau => 0.005)
        res2 = M._two_asset_egm_solve(
            hh2.individual, hh2.grid, hh2.income, p2;
            max_iter=200, tol=1e-6, howard_steps=10)
        @test res2[:converged][1] == 1.0
        @test all(isfinite, res2[:consumption]) && all(res2[:consumption] .> 0)
        @test all(isfinite, res2[:value])
    end

    @testset "#1071: Krusell-Smith :tfp default, adaptive K_grid, budget_fn & PLM" begin
        # Default z_channel is :tfp (positive z raises r); :effective_capital opt-in lowers r
        p_0 = M._ks_prices(M._default_cobb_douglas_price_fn, 40.0, 0.0, hp_a)
        p_tfp = M._ks_prices(M._default_cobb_douglas_price_fn, 40.0, 0.02, hp_a)
        p_eff = M._ks_prices(M._default_cobb_douglas_price_fn, 40.0, 0.02, hp_a, :effective_capital)
        @test p_tfp[:r] > p_0[:r]
        @test p_eff[:r] < p_0[:r]

        # Adaptive K_grid sizes to sigma_z / sqrt(1 - rho_z^2) with n_K >= 7
        Kg_std = M._ks_build_K_grid(40.0, 0.95, 0.007, 7)
        Kg_big = M._ks_build_K_grid(40.0, 0.95, 0.020, 7)
        @test length(Kg_std) == 7
        @test log(Kg_std[end] / 40.0) < 0.20      # much tighter than legacy ±0.40
        @test log(Kg_big[end] / 40.0) > log(Kg_std[end] / 40.0)

        # _ks_egm_solve honors custom budget_fn offsets (e.g. :div) and ip.labor
        zg, zt = M._ks_build_z_grid(0.95, 0.007, 3)
        b_id = [0.0, 1.0, 0.0]
        div_budget(a, e, p) = (1.0 + p[:r]) * a + p[:w] * e + get(p, :div, 0.0)
        ip_div = IndividualProblem{Float64}(
            ip_a.utility, ip_a.utility_prime, ip_a.utility_prime_inv,
            ip_a.beta, div_budget, [0.0], nothing, 1)
        p_nodiv(K, prm) = M._default_cobb_douglas_price_fn(K, prm)
        p_withdiv(K, prm) = merge(M._default_cobb_douglas_price_fn(K, prm), Dict(:div => 0.25))
        c_nodiv, _ = M._ks_egm_solve(ip_div, grid_a, inc_a, b_id, zg, zt, Kg_std,
                                     p_nodiv, hp_a; max_iter=120, tol=1e-5)
        c_withdiv, _ = M._ks_egm_solve(ip_div, grid_a, inc_a, b_id, zg, zt, Kg_std,
                                       p_withdiv, hp_a; max_iter=120, tol=1e-5)
        @test maximum(abs, c_withdiv .- c_nodiv) > 0.05

        # Endogenous GHH labor in _ks_egm_solve
        ip_ghh = IndividualProblem{Float64}(
            ip_a.utility, ip_a.utility_prime, ip_a.utility_prime_inv,
            ip_a.beta, ip_a.budget_fn, [0.0], nothing, 1;
            labor=LaborSupply(; kind=:ghh, psi=1.0, frisch=0.5))
        c_ghh, conv_ghh = M._ks_egm_solve(ip_ghh, grid_a, inc_a, b_id, zg, zt, Kg_std,
                                          M._default_cobb_douglas_price_fn, hp_a;
                                          max_iter=200, tol=1e-5)
        @test all(isfinite, c_ghh) && all(c_ghh .> 0)

        # KS solve defaults to :tfp; explicit :effective_capital opt-in produces distinct PLM
        ks_tfp = solve(spec_a; method=:krusell_smith, ss=ss_a,
                       T_sim=120, T_burn=25, max_outer=2, seed=42)
        ks_eff = solve(spec_a; method=:krusell_smith, ss=ss_a,
                       T_sim=120, T_burn=25, max_outer=2,
                       z_channel=:effective_capital, seed=42)
        @test ks_tfp.manifest.settings["z_channel"] == "tfp"
        @test ks_eff.manifest.settings["z_channel"] == "effective_capital"
        @test ks_tfp.r_squared[:K] > 0.9
        @test ks_tfp.plm_coefficients[:K] != ks_eff.plm_coefficients[:K]

        # Huggett KS is genuinely PLM-conditioned (not myopic): changing b[2] changes
        # both c_plm and the simulated clearing-rate path
        spec_h = M._huggett_example(; credit_limit=-2.0, a_max=6.0, n_a=50)
        ss_h = compute_steady_state(spec_h; max_iter=50, tol=1e-6)
        hh_h = M._hh(spec_h)
        rng = Random.Xoshiro(1071)
        z_path = zeros(60)
        for t in 2:60
            z_path[t] = 0.9 * z_path[t - 1] + 0.015 * randn(rng)
        end
        r_ss_h = ss_h.prices[:r]
        r_path_A = M._simulate_explicit_r(ss_h, hh_h.individual, hh_h.grid, hh_h.income,
                                          z_path, [r_ss_h, 0.0])
        r_path_B = M._simulate_explicit_r(ss_h, hh_h.individual, hh_h.grid, hh_h.income,
                                          z_path, [r_ss_h, -0.25])
        @test maximum(abs, r_path_A .- r_path_B) > 1e-5

        # Two-asset KS exposes PLM for both :K and :r_b with liquid clearing
        spec2 = M._two_asset_hank_example(; n_liquid=6, n_illiquid=5, n_e=2, B_supply=1.0)
        ss2 = compute_steady_state(spec2; max_iter=8, tol=5e-2, grid_check=:none)
        ks2 = solve(spec2; method=:krusell_smith, ss=ss2, T_sim=25, T_burn=5, max_outer=2, seed=7)
        @test haskey(ks2.plm_coefficients, :K)
        @test haskey(ks2.plm_coefficients, :r_b)
        @test isfinite(ks2.r_squared[:K])

        # Den Haan test works cleanly across :krusell_smith (:tfp), :ssj, and :reiter
        dh_ks = test_den_haan(ks_tfp; T_sim=100, burnin=40, seed=11)
        @test isfinite(dh_ks.dh_max) && dh_ks.sigma_ref > 0 && dh_ks.sigma_plm > 0
        @test dh_ks.dh_max < 2.0

        sol_r = solve(spec_a; method=:reiter, ss=ss_a, n_reduced=15)
        sol_s = solve(spec_a; method=:ssj, ss=ss_a, T_horizon=120, n_reduced=15)
        dh_r = test_den_haan(sol_r; T_sim=100, burnin=40, T_fit=400, seed=11)
        dh_s = test_den_haan(sol_s; T_sim=100, burnin=40, T_fit=400, seed=11)
        @test dh_r.source === :linear && dh_s.source === :linear
        @test isfinite(dh_r.dh_max) && isfinite(dh_s.dh_max)
        @test dh_r.sigma_ref > 0 && dh_r.sigma_plm > 0
        @test dh_s.sigma_ref > 0 && dh_s.sigma_plm > 0
        # Reiter and SSJ now agree closely on recovered PLM dynamics (no double-scaled
        # sigma_z or lag shift!)
        @test abs(dh_r.sigma_plm - dh_s.sigma_plm) / max(dh_r.sigma_plm, dh_s.sigma_plm) < 0.25
    end
end
