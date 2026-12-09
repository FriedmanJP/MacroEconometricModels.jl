# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
const _hh = MacroEconometricModels._hh
using LinearAlgebra
using Statistics

# Shared coarse Huggett VFI SS — reused by the hh_solver=:vfi / Reiter / SSJ smokes.
const _VFI_HUG_SPEC = MacroEconometricModels._huggett_example(; n_a=40)
const _VFI_HUG_SS = compute_steady_state(_VFI_HUG_SPEC; hh_solver=:vfi, max_iter=50,
                                         tol=5e-3, grid_check=:none)

@testset "HA EGM, VFI & Two-Asset" begin

# ─────────────────────────────────────────────────────────────────────────────
# Section 1: HAGrid — one-asset construction
# ─────────────────────────────────────────────────────────────────────────────

@testset "HAGrid one-asset construction" begin
    g = HAGrid(; assets=(0.0, 100.0, 200), income_states=5)

    # Dimensions
    @test g.n_dims == 1
    @test g.n_income == 5
    @test g.n_points == [200]
    @test length(g.grids) == 1
    @test length(g.grids[1]) == 200
    @test g.labels == [:assets]

    # Bounds
    @test g.bounds[1] == (0.0, 100.0)
    @test g.grids[1][1] ≈ 0.0
    @test g.grids[1][end] ≈ 100.0

    # Sorted
    @test issorted(g.grids[1])

    # Total individual states = n_asset_points × n_income
    @test g.total_individual_states == 200 * 5

    # Double exponential default: denser near zero
    # First 10% of points should cover less than 10% of the range
    idx_10pct = div(200, 10)
    range_10pct = g.grids[1][idx_10pct] - g.grids[1][1]
    total_range = g.grids[1][end] - g.grids[1][1]
    @test range_10pct / total_range < 0.10

    # Linear grid should be uniformly spaced
    g_lin = HAGrid(; assets=(0.0, 100.0, 101), income_states=3, grid_type=:linear)
    @test g_lin.grids[1] ≈ collect(range(0.0, 100.0; length=101))

    # Log grid should also be sorted and denser near zero (less concentrated than double_exp)
    g_log = HAGrid(; assets=(0.0, 100.0, 200), income_states=3, grid_type=:log)
    @test issorted(g_log.grids[1])
    @test g_log.grids[1][1] ≈ 0.0
    @test g_log.grids[1][end] ≈ 100.0
    range_10pct_log = g_log.grids[1][idx_10pct] - g_log.grids[1][1]
    @test range_10pct_log / total_range < 0.15
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 2: HAGrid — two-asset construction
# ─────────────────────────────────────────────────────────────────────────────

@testset "HAGrid two-asset construction" begin
    g2 = HAGrid(; liquid=(0.0, 50.0, 100), illiquid=(0.0, 200.0, 150), income_states=7)

    @test g2.n_dims == 2
    @test g2.n_income == 7
    @test g2.n_points == [100, 150]
    @test length(g2.grids) == 2
    @test length(g2.grids[1]) == 100   # liquid
    @test length(g2.grids[2]) == 150   # illiquid
    @test g2.labels == [:liquid, :illiquid]
    @test g2.bounds[1] == (0.0, 50.0)
    @test g2.bounds[2] == (0.0, 200.0)
    @test g2.total_individual_states == 100 * 150 * 7

    # Both grids sorted
    @test issorted(g2.grids[1])
    @test issorted(g2.grids[2])
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 3: Rouwenhorst discretization
# ─────────────────────────────────────────────────────────────────────────────

@testset "Rouwenhorst discretization" begin
    inc = rouwenhorst(0.9, 0.2, 7)

    @test inc isa IncomeProcess{Float64}
    @test length(inc.states) == 7
    @test size(inc.transition) == (7, 7)
    @test length(inc.stationary_dist) == 7
    @test inc.labels == :income

    # Transition rows sum to 1
    for i in 1:7
        @test sum(inc.transition[i, :]) ≈ 1.0 atol=1e-12
    end

    # All probabilities non-negative
    @test all(inc.transition .>= 0.0)

    # Stationary distribution sums to 1
    @test sum(inc.stationary_dist) ≈ 1.0 atol=1e-10

    # Stationary distribution is eigenvector: π'P = π'
    pi_check = inc.transition' * inc.stationary_dist
    @test pi_check ≈ inc.stationary_dist atol=1e-10

    # States should be symmetric around zero
    @test inc.states[1] ≈ -inc.states[end] atol=1e-12

    # High persistence: test with rho close to 1
    inc_hp = rouwenhorst(0.99, 0.1, 5)
    for i in 1:5
        @test sum(inc_hp.transition[i, :]) ≈ 1.0 atol=1e-12
    end
    @test sum(inc_hp.stationary_dist) ≈ 1.0 atol=1e-10

    # Minimum case: n=2
    inc2 = rouwenhorst(0.5, 0.3, 2)
    @test size(inc2.transition) == (2, 2)
    @test sum(inc2.transition[1, :]) ≈ 1.0 atol=1e-12
    @test sum(inc2.transition[2, :]) ≈ 1.0 atol=1e-12
    @test sum(inc2.stationary_dist) ≈ 1.0 atol=1e-10
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 4: Tauchen discretization
# ─────────────────────────────────────────────────────────────────────────────

@testset "Tauchen discretization" begin
    inc = tauchen(0.9, 0.2, 7)

    @test inc isa IncomeProcess{Float64}
    @test length(inc.states) == 7
    @test size(inc.transition) == (7, 7)
    @test length(inc.stationary_dist) == 7
    @test inc.labels == :income

    # Transition rows sum to 1
    for i in 1:7
        @test sum(inc.transition[i, :]) ≈ 1.0 atol=1e-12
    end

    # All probabilities non-negative
    @test all(inc.transition .>= 0.0)

    # Stationary distribution sums to 1
    @test sum(inc.stationary_dist) ≈ 1.0 atol=1e-10

    # Stationary distribution is eigenvector: π'P = π'
    pi_check = inc.transition' * inc.stationary_dist
    @test pi_check ≈ inc.stationary_dist atol=1e-10

    # States should be symmetric around zero
    @test inc.states[1] ≈ -inc.states[end] atol=1e-12

    # Custom m parameter
    inc_wide = tauchen(0.9, 0.2, 7; m=4)
    @test abs(inc_wide.states[end]) > abs(inc.states[end])
    for i in 1:7
        @test sum(inc_wide.transition[i, :]) ≈ 1.0 atol=1e-12
    end

    # Minimum case: n=2
    inc2 = tauchen(0.5, 0.3, 2)
    @test size(inc2.transition) == (2, 2)
    @test sum(inc2.stationary_dist) ≈ 1.0 atol=1e-10
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 5: Interpolation utilities
# ─────────────────────────────────────────────────────────────────────────────

@testset "Interpolation" begin
    x = [1.0, 2.0, 3.0, 4.0]
    y = [10.0, 20.0, 30.0, 40.0]
    @test MacroEconometricModels._linear_interp(x, y, 2.5) ≈ 25.0
    @test MacroEconometricModels._linear_interp(x, y, 1.0) ≈ 10.0
    @test MacroEconometricModels._linear_interp(x, y, 4.0) ≈ 40.0
    @test MacroEconometricModels._linear_interp(x, y, 0.5) ≈ 10.0  # flat extrapolation
    @test MacroEconometricModels._linear_interp(x, y, 5.0) ≈ 40.0  # flat extrapolation

    # Non-linear function
    x2 = [0.0, 1.0, 2.0, 3.0, 4.0]
    y2 = [0.0, 1.0, 4.0, 9.0, 16.0]
    @test MacroEconometricModels._linear_interp(x2, y2, 1.5) ≈ 2.5  # linear interp between 1 and 4
    @test MacroEconometricModels._linear_interp(x2, y2, 0.0) ≈ 0.0
    @test MacroEconometricModels._linear_interp(x2, y2, 4.0) ≈ 16.0

    # Bilinear interpolation
    x1_grid = [0.0, 1.0, 2.0]
    x2_grid = [0.0, 1.0, 2.0]
    z_mat = [1.0 2.0 3.0; 4.0 5.0 6.0; 7.0 8.0 9.0]
    @test MacroEconometricModels._bilinear_interp(x1_grid, x2_grid, z_mat, 0.0, 0.0) ≈ 1.0
    @test MacroEconometricModels._bilinear_interp(x1_grid, x2_grid, z_mat, 1.0, 1.0) ≈ 5.0
    @test MacroEconometricModels._bilinear_interp(x1_grid, x2_grid, z_mat, 0.5, 0.5) ≈ 3.0
    @test MacroEconometricModels._bilinear_interp(x1_grid, x2_grid, z_mat, 2.0, 2.0) ≈ 9.0
    # Flat extrapolation (clamped)
    @test MacroEconometricModels._bilinear_interp(x1_grid, x2_grid, z_mat, -1.0, 0.0) ≈ 1.0
    @test MacroEconometricModels._bilinear_interp(x1_grid, x2_grid, z_mat, 0.0, 3.0) ≈ 3.0
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 6: EGM one-asset
# ─────────────────────────────────────────────────────────────────────────────

@testset "EGM one-asset" begin
    n_a = 120
    grid = HAGrid(assets=(0.0, 200.0, n_a), income_states=3, grid_type=:linear)
    # Rouwenhorst discretizes log-income; exponentiate for level income
    inc_raw = rouwenhorst(0.966, 0.5, 3)
    e_levels = exp.(inc_raw.states)
    inc = IncomeProcess{Float64}(inc_raw.transition, e_levels, inc_raw.stationary_dist, :income)
    ip = IndividualProblem{Float64}(
        c -> log(c), c -> 1.0/c, m -> 1.0/m, 0.99,
        (a, e, prices) -> (1 + prices[:r]) * a + prices[:w] * e,
        [0.0], nothing, 1
    )
    prices = Dict(:r => 0.01, :w => 1.0)
    c_pol, a_pol = MacroEconometricModels._egm_solve(ip, grid, inc, prices; max_iter=1000, tol=1e-10)

    @test size(c_pol) == (n_a, 3)
    @test size(a_pol) == (n_a, 3)
    @test all(c_pol .> 0)
    @test all(a_pol .>= -1e-10)
    # Higher income → higher consumption at same asset level
    mid = div(n_a, 2)
    @test c_pol[mid, 3] > c_pol[mid, 1]
    # Euler equation error at interior (unconstrained) points
    r = prices[:r]
    euler_checked = 0
    for j in 1:3
        for i in 10:(n_a - 10)
            if a_pol[i, j] > 0.5
                Eu_prime = sum(inc.transition[j, jp] * (1.0 / MacroEconometricModels._linear_interp(
                    grid.grids[1], c_pol[:, jp], a_pol[i, j])) for jp in 1:3)
                euler_resid = abs(1.0 - 0.99 * (1 + r) * Eu_prime / (1.0 / c_pol[i, j]))
                @test euler_resid < 1e-3
                euler_checked += 1
            end
        end
    end
    @test euler_checked > 20  # enough interior points tested

    # Savings should be non-decreasing in assets (for a given income state)
    for j in 1:3
        for i in 2:n_a
            @test a_pol[i, j] >= a_pol[i-1, j] - 1e-10
        end
    end
end

@testset "EGM Euler inversion through budget_fn (#235/T136)" begin
    # The interior endogenous-grid mapping must read the non-asset ("net") income
    # from ip.budget_fn, not a hardcoded `w*e`. Otherwise a nonzero `div` in
    # _hank1_budget is silently dropped and the interior consumption policy is
    # inconsistent (Euler residual ~ div/(1+r)). div=0 must be a no-op.
    grid = HAGrid(assets=(0.0, 50.0, 300), income_states=3)
    ir = rouwenhorst(0.9, 0.2, 3)
    el = exp.(ir.states); el ./= dot(ir.stationary_dist, el)
    inc = IncomeProcess{Float64}(ir.transition, el, ir.stationary_dist, :income)
    ip = IndividualProblem{Float64}(c -> log(c), c -> 1.0/c, m -> 1.0/m, 0.96,
                                    MacroEconometricModels._hank1_budget, [0.0], nothing, 1)

    function _max_euler(ip, grid, inc, prices)
        c_pol, a_pol = MacroEconometricModels._egm_solve(ip, grid, inc, prices;
                                                          max_iter=2000, tol=1e-12)
        ag = grid.grids[1]; n_a = length(ag)
        r = prices[:r]; beta = ip.beta; mx = 0.0
        for j in 1:3, i in 20:(n_a-20)
            a_pol[i, j] <= 0.5 && continue
            emu = sum(inc.transition[j, jp] /
                      MacroEconometricModels._linear_interp(ag, view(c_pol, :, jp), a_pol[i, j])
                      for jp in 1:3)
            mx = max(mx, abs(1 - beta * (1 + r) * emu * c_pol[i, j]))
        end
        return mx, c_pol
    end

    m0, c0 = _max_euler(ip, grid, inc, Dict(:r => 0.02, :w => 1.0, :div => 0.0))
    md, cd = _max_euler(ip, grid, inc, Dict(:r => 0.02, :w => 1.0, :div => 0.5))
    @test m0 < 1e-4              # div = 0: unchanged, tight Euler
    @test md < 1e-4              # div = 0.5: still tight (old code gave ~0.17)
    @test mean(cd) > mean(c0)    # the dividend is real income
end

@testset "EGM warm-start + convergence flag (#238/T139)" begin
    # _egm_solve gains an optional init_policy warm start and returns a trailing
    # convergence flag (Julia drops trailing tuple elements, so 2-tuple call sites
    # are unaffected).
    grid = HAGrid(assets=(0.0, 100.0, 200), income_states=3)
    ir = rouwenhorst(0.9, 0.2, 3); el = exp.(ir.states); el ./= dot(ir.stationary_dist, el)
    inc = IncomeProcess{Float64}(ir.transition, el, ir.stationary_dist, :income)
    ip = IndividualProblem{Float64}(c -> log(c), c -> 1.0/c, m -> 1.0/m, 0.95,
            (a, e, pr) -> (1 + pr[:r]) * a + pr[:w] * e, [0.0], nothing, 1)
    prices = Dict(:r => 0.02, :w => 1.0)

    # Convergence flag reflects convergence
    _, _, conv1 = MacroEconometricModels._egm_solve(ip, grid, inc, prices; max_iter=1, tol=1e-10)
    @test conv1 == false
    cN, _, convN = MacroEconometricModels._egm_solve(ip, grid, inc, prices; max_iter=2000, tol=1e-12)
    @test convN == true

    # 2-tuple destructuring still works (flag dropped)
    c2, a2 = MacroEconometricModels._egm_solve(ip, grid, inc, prices; max_iter=2000, tol=1e-12)
    @test size(c2) == (200, 3) && size(a2) == (200, 3)

    # Cold vs warm converge to the SAME policy; a seeded solve converges at once
    cw, _, convw = MacroEconometricModels._egm_solve(ip, grid, inc, prices;
                        max_iter=2000, tol=1e-12, init_policy=cN)
    @test convw == true
    @test maximum(abs.(cw .- cN)) < 1e-9
    _, _, conv_seed = MacroEconometricModels._egm_solve(ip, grid, inc, prices;
                        max_iter=3, tol=1e-8, init_policy=cN)
    @test conv_seed == true
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 7: Two-asset nested EGM
# ─────────────────────────────────────────────────────────────────────────────

@testset "Two-asset nested EGM" begin
    nl, ni = 16, 12
    grid2 = HAGrid(; liquid=(0.0, 20.0, nl), illiquid=(0.0, 50.0, ni), income_states=3)
    inc = rouwenhorst(0.966, 0.5, 3)
    ip2 = IndividualProblem{Float64}(
        c -> log(c), c -> 1.0/c, m -> 1.0/m, 0.99,
        (b, a, e, prices) -> (1 + prices[:r]) * b + prices[:w] * e,
        [0.0, 0.0], nothing, 2
    )
    prices2 = Dict(:r => 0.01, :r_b => 0.01, :r_a => 0.02, :w => 1.0)
    result = MacroEconometricModels._two_asset_egm_solve(ip2, grid2, inc, prices2;
        max_iter=80, tol=1e-6, n_deposit=6)

    @test haskey(result, :consumption)
    @test haskey(result, :liquid_savings)
    @test haskey(result, :deposit)
    @test size(result[:consumption]) == (nl, ni, 3)
    @test size(result[:liquid_savings]) == (nl, ni, 3)
    @test size(result[:deposit]) == (nl, ni, 3)
    # Consumption should be positive and finite
    @test all(result[:consumption] .> 0)
    # T159: kept — positivity above is the real pin.
    @test all(isfinite, result[:consumption])
    @test all(isfinite, result[:deposit])
    # T159: deposits keep a' on the [0, 50] illiquid grid ⇒ |d| ≤ 50 (observed [-13.8, 21.7]).
    @test all(-50 .< result[:deposit] .< 50)
end

@testset "Two-asset nested EGM: state-dependent deposit (#232/T133)" begin
    # The rewritten solver must (a) yield a genuinely state-dependent deposit
    # d(b,a,e) that varies across the liquid index b (the old code stored a single
    # scalar deposit per (a,e)); and (b) return policies whose *liquid* Euler
    # residual is small (the old code returned near-seed policies with O(1)
    # residuals). Use a well-posed calibration β(1+r_a) < 1 (the r_a=0.02/β=0.99
    # standard case above is explosive for the illiquid asset).
    beta = 0.95
    grid2 = HAGrid(; liquid=(0.0, 20.0, 30), illiquid=(0.0, 50.0, 20), income_states=3)
    inc = rouwenhorst(0.966, 0.5, 3)
    ip2 = IndividualProblem{Float64}(
        c -> log(c), c -> 1.0/c, m -> 1.0/m, beta,
        (b, a, e, prices) -> (1 + prices[:r_b]) * b + prices[:w] * e,
        [0.0, 0.0], MacroEconometricModels._hank2_adjustment_cost, 2
    )
    prices2 = Dict(:r => 0.01, :r_b => 0.01, :r_a => 0.015, :w => 1.0)
    res = MacroEconometricModels._two_asset_egm_solve(ip2, grid2, inc, prices2;
        max_iter=120, tol=1e-6, n_deposit=6)
    c = res[:consumption]; b = res[:liquid_savings]; d = res[:deposit]
    b_grid = grid2.grids[1]; a_grid = grid2.grids[2]; e_vals = inc.states
    n_b, n_a, n_e = size(c)
    r_b = prices2[:r_b]; r_a = prices2[:r_a]

    @test res[:converged][1] == 1.0
    @test all(c .> 0)
    # Interior consumption (not the degenerate deposit-everything corner)
    @test count(>(0.1), c) / length(c) > 0.5

    # (1) deposit is NON-constant across the liquid index b for some (a,e)
    nonconst = false
    for je in 1:n_e, ia in 1:n_a
        col = @view d[:, ia, je]
        if maximum(col) - minimum(col) > 1e-6
            nonconst = true; break
        end
    end
    @test nonconst

    # (2) liquid Euler residual is small at genuinely-interior states
    resids = Float64[]
    for je in 1:n_e, ia in 3:(n_a-2), ib in 1:n_b
        bprime = b[ib, ia, je]
        bprime <= b_grid[1] + 1e-6 && continue
        bprime >= b_grid[end] - 1e-6 && continue
        c[ib, ia, je] < 1e-2 && continue
        aprime = (1 + r_a) * a_grid[ia] + d[ib, ia, je]
        cps = [MacroEconometricModels._bilinear_interp(b_grid, a_grid,
                   view(c, :, :, jep), bprime, aprime) for jep in 1:n_e]
        minimum(cps) < 1e-2 && continue
        emu = sum(inc.transition[je, jep] / cps[jep] for jep in 1:n_e)
        push!(resids, abs(1 - beta * (1 + r_b) * emu * c[ib, ia, je]))
    end
    sort!(resids)
    @test length(resids) > 100
    @test resids[cld(length(resids), 2)] < 1e-2          # median
    @test resids[cld(9 * length(resids), 10)] < 1.2e-1   # p90 (illiquid grid limited)
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 8: VFI one-asset with Howard improvement
# ─────────────────────────────────────────────────────────────────────────────

@testset "VFI one-asset" begin
    na = 40
    grid = HAGrid(assets=(0.0, 200.0, na), income_states=3)
    inc = rouwenhorst(0.966, 0.5, 3)
    ip = IndividualProblem{Float64}(
        c -> log(c), c -> 1.0/c, m -> 1.0/m, 0.99,
        (a, e, prices) -> (1 + prices[:r]) * a + prices[:w] * e,
        [0.0], nothing, 1
    )
    prices = Dict(:r => 0.01, :w => 1.0)
    V, c_pol, a_pol = MacroEconometricModels._vfi_solve(ip, grid, inc, prices;
                                                         max_iter=80, tol=1e-6,
                                                         howard_steps=8)
    @test size(V) == (na, 3)
    @test size(c_pol) == (na, 3)
    @test size(a_pol) == (na, 3)
    @test all(c_pol .> 0)
    @test all(a_pol .>= -1e-10)
    # Higher income → higher consumption
    mid = na ÷ 2
    @test c_pol[mid, 3] > c_pol[mid, 1]
    # Value function increasing in assets
    @test V[div(7 * na, 8), 2] > V[max(1, div(na, 8)), 2]
    # Converged flag is last; warm start is accepted
    V2, _, _, conv = MacroEconometricModels._vfi_solve(ip, grid, inc, prices;
                                                       max_iter=80, tol=1e-6,
                                                       howard_steps=8,
                                                       init_value=V)
    @test conv isa Bool
    @test size(V2) == size(V)
end

@testset "hh_solver=:vfi fills value_fn and agrees with EGM SS" begin
    ss_v = _VFI_HUG_SS
    ss_e = compute_steady_state(_VFI_HUG_SPEC; hh_solver=:egm, max_iter=50,
                                tol=5e-3, grid_check=:none)
    # T159: kept — the VFI/EGM rate agreement below guards the SS price.
    @test isfinite(ss_v.prices[:r])
    @test !all(iszero, ss_v.value_fn)
    @test !all(iszero, ss_e.value_fn)   # EGM recovers V by policy evaluation
    na = size(ss_v.value_fn, 1)
    @test ss_v.value_fn[div(7 * na, 8), 1] > ss_v.value_fn[max(1, div(na, 8)), 1]
    @test ss_e.value_fn[div(7 * na, 8), 1] > ss_e.value_fn[max(1, div(na, 8)), 1]
    @test abs(ss_v.prices[:r] - ss_e.prices[:r]) < 5e-3
    # Default remains EGM; EGM-fills-V is already asserted on ss_e
end

@testset "hh_solver=:vfi error paths" begin
    spec = load_ha_example(:huggett)
    @test_throws ArgumentError compute_steady_state(spec; hh_solver=:bogus)
    @test_throws ArgumentError solve(spec; method=:krusell_smith, hh_solver=:vfi,
                                     T_sim=20, T_burn=5, max_outer=1)
    @test_throws ArgumentError compute_steady_state(
        load_ha_example(:two_asset_hank); distribution=:winberry)
end

@testset "VFI with endogenous labor (GHH)" begin
    spec = MacroEconometricModels._endogenous_labor_example(; kind=:ghh, psi=3.0)
    # Coarse grid: rebuild a small one-asset labor problem
    na = 30
    grid = HAGrid(assets=(0.0, 80.0, na), income_states=3)
    inc = MacroEconometricModels._unit_mean_lognormal_income(0.9, 0.2, 3)
    ip = _hh(spec).individual
    prices = Dict(:r => 0.01, :w => 1.0)
    V, c_v, a_v, conv = MacroEconometricModels._vfi_solve(ip, grid, inc, prices;
                                                          max_iter=60,
                                                          tol=1e-6, howard_steps=8)
    c_e, a_e = MacroEconometricModels._egm_solve(ip, grid, inc, prices; max_iter=200, tol=1e-8)
    @test conv isa Bool
    @test all(c_v .> 0)
    mid = na ÷ 2
    @test c_e[mid, 2] > 0.05
    @test abs(c_v[mid, 2] - c_e[mid, 2]) / c_e[mid, 2] < 0.2
    n_v = labor_policy(ip, grid, inc, prices, c_v)
    @test all(n_v .> 0)
end

@testset "VFI with endogenous labor (separable)" begin
    spec = MacroEconometricModels._endogenous_labor_example(; kind=:separable, psi=3.0)
    na = 30
    grid = HAGrid(assets=(0.0, 80.0, na), income_states=3)
    inc = MacroEconometricModels._unit_mean_lognormal_income(0.9, 0.2, 3)
    ip = _hh(spec).individual
    prices = Dict(:r => 0.01, :w => 1.0)
    V, c_v, a_v, conv = MacroEconometricModels._vfi_solve(ip, grid, inc, prices;
                                                          max_iter=60,
                                                          tol=1e-6, howard_steps=8)
    @test conv isa Bool
    @test all(c_v .> 0)
    # T159: kept — value smoke; the c > 0 / a ≥ 0 / n ≥ 0 policy pins guard the solve.
    @test all(isfinite, V)
    @test all(a_v .>= -1e-10)
    n_v = labor_policy(ip, grid, inc, prices, c_v)
    @test all(n_v .>= 0)
    @test any(n_v .> 0)
end

@testset "Two-asset VFI agrees with nested EGM on a convex problem" begin
    nl, ni = 10, 8
    grid2 = HAGrid(; liquid=(0.0, 20.0, nl), illiquid=(0.0, 50.0, ni), income_states=2)
    inc = MacroEconometricModels._unit_mean_lognormal_income(0.9, 0.2, 2)
    ip2 = IndividualProblem{Float64}(
        c -> log(c), c -> 1.0/c, m -> 1.0/m, 0.95,
        (b, a, e, prices) -> (1 + prices[:r_b]) * b + prices[:w] * e,
        [0.0, 0.0], nothing, 2
    )
    prices2 = Dict(:r => 0.01, :r_b => 0.01, :r_a => 0.015, :w => 1.0)
    vfi = MacroEconometricModels._two_asset_vfi_solve(ip2, grid2, inc, prices2;
        max_iter=40, tol=1e-5, howard_steps=6)
    egm = MacroEconometricModels._two_asset_egm_solve(ip2, grid2, inc, prices2;
        max_iter=40, tol=1e-5)
    @test all(vfi[:consumption] .> 0)
    # T159: kept — the 35% VFI/EGM agreement below guards solver consistency.
    @test all(isfinite, vfi[:value])
    # Mid liquid, low illiquid, first income: consumption in the same ballpark
    ib, ia, je = max(nl ÷ 2, 1), 1, 1
    @test abs(vfi[:consumption][ib, ia, je] - egm[:consumption][ib, ia, je]) /
          max(egm[:consumption][ib, ia, je], 1e-8) < 0.35
end

@testset "Two-asset compute_steady_state smoke (coarse, may not clear)" begin
    spec = MacroEconometricModels._two_asset_hank_example(;
        n_liquid=8, n_illiquid=6, n_e=2, B_supply=2.0)
    ss = compute_steady_state(spec; max_iter=15, tol=5e-2,
                              grid_check=:none)
    @test ss isa HASteadyState
    @test haskey(ss.prices, :r_a)
    @test haskey(ss.prices, :r_b)
    @test haskey(ss.aggregates, :A)
    @test haskey(ss.aggregates, :B)
    @test size(ss.distribution) == (_hh(spec).grid.n_points[1], _hh(spec).grid.n_points[2], 2)
    @test all(ss.policies[:consumption] .> 0)
    @test isfinite(ss.euler_error)
    @test ss.euler_error < 0  # T159: log10 units — sub-unity Euler error even on the coarse grid (observed -1.10)
    @test ss.aggregates[:B_supply] == 2.0
    # Residuals finite; coarse smoke grid may not fully clear (observed -4.0 / 58.9 — unconverged by design, so no bound).
    # T159: kept — finiteness is the contract for this coarse smoke.
    @test isfinite(ss.aggregates[:resid_liquid])
    @test isfinite(ss.aggregates[:resid_illiquid])
    gd = ha_grid_diagnostics(ss)
    @test gd isa MacroEconometricModels.HAGridDiagnostics
end

@testset "Two-asset SSJ / Reiter / KS on a coarse SS" begin
    spec = MacroEconometricModels._two_asset_hank_example(;
        n_liquid=6, n_illiquid=5, n_e=2, B_supply=1.0)
    ss = compute_steady_state(spec; max_iter=8, tol=5e-2,
                              grid_check=:none)
    err_s = try
        solve(spec; method=:ssj, ss=ss, T_horizon=8, n_reduced=3)
        nothing
    catch e
        e
    end
    # Coarse SS: J_r_A[:,1] is zero on some platforms (refuse fabricated
    # dynamics, MSR-05) and usable on others (return a real solution).
    if err_s !== nothing
        @test err_s isa ArgumentError
        @test occursin("J_r_A", sprint(showerror, err_s))
    end
    J = MacroEconometricModels._ssj_jacobian(ss, _hh(spec).individual, _hh(spec).grid,
                                             _hh(spec).income, :r_b, :B; T_horizon=6)
    @test size(J) == (6, 6)
    # T159: kept — J's zero pattern is platform-dependent (MSR-05 note above); finiteness is the portable contract.
    @test all(isfinite, J)
    sol_r = solve(spec; method=:reiter, ss=ss, n_reduced=3)
    @test sol_r.method === :reiter
    @test size(sol_r.reduction_basis, 1) == length(vec(ss.distribution))
    sol_k = solve(spec; method=:krusell_smith, ss=ss,
                  T_sim=25, T_burn=5, max_outer=1)
    @test sol_k isa KrusellSmithSolution
    @test haskey(sol_k.plm_coefficients, :K)
    @test isfinite(sol_k.r_squared[:K])
    @test sol_k.r_squared[:K] <= 1  # T159: R² = 1 − SSres/SStot ≤ 1 by construction (exact)
    @test 0 <= sol_r.explained_variance <= 1
end

@testset "DSER-11 KS seed= records a manifest and is bit-for-bit" begin
    spec = _VFI_HUG_SPEC
    ss = _VFI_HUG_SS
    ks1 = solve(spec; method=:krusell_smith, ss=ss, T_sim=40, T_burn=8, max_outer=1, seed=1)
    ks2 = solve(spec; method=:krusell_smith, ss=ss, T_sim=40, T_burn=8, max_outer=1, seed=1)
    @test ks1 isa KrusellSmithSolution
    @test ks1.manifest isa ReproManifest
    @test ks1.manifest.seed == 1
    @test ks1.plm_coefficients == ks2.plm_coefficients
    @test ks1.r_squared == ks2.r_squared
end

@testset "two-asset KS PLM is live (MSR-03)" begin
    spec = MacroEconometricModels._two_asset_hank_example(;
        n_liquid=6, n_illiquid=5, n_e=2, B_supply=1.0)
    ss = compute_steady_state(spec; max_iter=8, tol=5e-2, grid_check=:none)
    sol1 = solve(spec; method=:krusell_smith, ss=ss, T_sim=20, T_burn=4, max_outer=1)
    sol2 = solve(spec; method=:krusell_smith, ss=ss, T_sim=20, T_burn=4, max_outer=2)
    @test sol2.plm_coefficients[:K] != sol1.plm_coefficients[:K]
end

@testset "two-asset SSJ refuses a zero Jacobian (MSR-05)" begin
    J = zeros(8, 8)
    err = try
        MacroEconometricModels._ssj_require_jrA_column(J)
        error("no throw")
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("J_r_A", sprint(showerror, err))
end

@testset "Reiter honors hh_solver=:vfi" begin
    sol = solve(_VFI_HUG_SPEC; method=:reiter, ss=_VFI_HUG_SS, hh_solver=:vfi, n_reduced=4)
    @test sol.method === :reiter
    @test !all(iszero, sol.steady_state.value_fn)
end

@testset "solve forwards hh_solver into the stationary problem" begin
    sol = solve(_VFI_HUG_SPEC; method=:ssj, ss=_VFI_HUG_SS, T_horizon=12, n_reduced=4)
    @test sol.steady_state === _VFI_HUG_SS
    @test !all(iszero, sol.steady_state.value_fn)
end

end # @testset "HA EGM, VFI & Two-Asset"
