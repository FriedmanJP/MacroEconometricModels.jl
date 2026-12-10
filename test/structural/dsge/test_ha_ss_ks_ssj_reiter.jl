# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
const _hh = MacroEconometricModels._hh
using LinearAlgebra
using SparseArrays
using Random

@testset "HA Steady State, KS, SSJ & Reiter" begin

# ─────────────────────────────────────────────────────────────────────────────
# Section 9: Young (2010) distribution tracking
# ─────────────────────────────────────────────────────────────────────────────

@testset "Young (2010) distribution" begin
    grid = HAGrid(assets=(0.0, 200.0, 100), income_states=3)
    inc = rouwenhorst(0.966, 0.5, 3)
    ip = IndividualProblem{Float64}(
        c -> log(c), c -> 1.0/c, m -> 1.0/m, 0.99,
        (a, e, prices) -> (1 + prices[:r]) * a + prices[:w] * e,
        [0.0], nothing, 1
    )
    prices = Dict(:r => 0.01, :w => 1.0)
    c_pol, a_pol = MacroEconometricModels._egm_solve(ip, grid, inc, prices; max_iter=300, tol=1e-8)

    Lambda = MacroEconometricModels._build_transition_matrix(a_pol, grid, inc)
    @test size(Lambda) == (300, 300)
    @test Lambda isa SparseArrays.SparseMatrixCSC
    # Columns sum to 1
    for col in 1:300
        @test sum(Lambda[:, col]) ≈ 1.0 atol=1e-10
    end

    dist, dist_conv = MacroEconometricModels._stationary_dist_young(Lambda)
    @test length(dist) == 300
    @test sum(dist) ≈ 1.0 atol=1e-10
    @test all(dist .>= 0)
    @test dist_conv == true                                              # #240/H-17, #242

    # Forward iteration preserves mass
    dist2 = MacroEconometricModels._forward_iterate(Lambda, dist)
    @test sum(dist2) ≈ 1.0 atol=1e-10
    # Stationary: forward iteration ≈ identity
    @test maximum(abs.(dist2 .- dist)) < 1e-10

    # Aggregate capital
    K = MacroEconometricModels._aggregate(dist, grid; var_index=1)
    @test K > 0
    # T159: kept — K > 0 above is the pin; aggregation over a unit-mass finite grid is finite by construction.
    @test isfinite(K)
end

@testset "Young (2010) two-asset product lottery" begin
    nl, ni, ne = 6, 5, 2
    grid = HAGrid(; liquid=(0.0, 10.0, nl), illiquid=(0.0, 20.0, ni), income_states=ne)
    inc = MacroEconometricModels._unit_mean_lognormal_income(0.9, 0.2, ne)
    b_pol = zeros(nl, ni, ne)
    a_pol = zeros(nl, ni, ne)
    bg, ag = grid.grids[1], grid.grids[2]
    # On-grid: every household stays put
    for je in 1:ne, ia in 1:ni, ib in 1:nl
        b_pol[ib, ia, je] = bg[ib]
        a_pol[ib, ia, je] = ag[ia]
    end
    Λ = MacroEconometricModels._build_transition_matrix(b_pol, a_pol, grid, inc)
    N = nl * ni * ne
    @test size(Λ) == (N, N)
    for col in 1:N
        @test sum(Λ[:, col]) ≈ 1.0 atol=1e-12
    end
    # Mid-grid continuous b' splits liquid mass; a' on-grid stays Dirac
    ib, ia, je = 3, 2, 1
    b_pol[ib, ia, je] = (bg[ib] + bg[ib + 1]) / 2
    Λ2 = MacroEconometricModels._build_transition_matrix(b_pol, a_pol, grid, inc)
    col = MacroEconometricModels._ha_state_index(ib, ia, je, nl, ni)
    @test sum(Λ2[:, col]) ≈ 1.0 atol=1e-12
    dest_lo = MacroEconometricModels._ha_state_index(ib, ia, 1, nl, ni)
    dest_hi = MacroEconometricModels._ha_state_index(ib + 1, ia, 1, nl, ni)
    @test Λ2[dest_lo, col] > 0
    @test Λ2[dest_hi, col] > 0
    d, ok = MacroEconometricModels._stationary_dist_young(Λ)
    @test ok
    @test sum(d) ≈ 1.0 atol=1e-10
    @test length(d) == N
    @test isfinite(MacroEconometricModels._aggregate(d, grid; var_index=1))
    @test isfinite(MacroEconometricModels._aggregate(d, grid; var_index=2))
    # T159: unit-mass averages over the grid ⇒ inside the grid boxes (exact, by construction).
    @test 0 <= MacroEconometricModels._aggregate(d, grid; var_index=1) <= 10
    @test 0 <= MacroEconometricModels._aggregate(d, grid; var_index=2) <= 20
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 10: HA steady state — bisection on interest rate
# ─────────────────────────────────────────────────────────────────────────────

@testset "HA steady state" begin
    na, ne = 150, 5
    grid = HAGrid(assets=(0.0, 200.0, na), income_states=ne)
    inc = rouwenhorst(0.966, 0.5, ne)
    ip = IndividualProblem{Float64}(
        c -> log(c), c -> 1.0/c, m -> 1.0/m, 0.99,
        (a, e, prices) -> (1 + prices[:r]) * a + prices[:w] * e,
        [0.0], nothing, 1
    )
    function price_fn(K, params)
        alpha = params[:alpha]; delta = params[:delta]
        Z = params[:Z]; L = params[:L]
        r = alpha * Z * K^(alpha-1) * L^(1-alpha) - delta
        w = (1-alpha) * Z * K^alpha * L^(-alpha)
        Dict(:r => r, :w => w)
    end
    params = Dict(:alpha => 0.36, :delta => 0.025, :Z => 1.0, :L => 1.0)

    ss = MacroEconometricModels._ha_steady_state(
        ip, grid, inc, price_fn, params;
        K_init=10.0, r_bounds=(-0.01, 0.04), max_iter=100, tol=1e-4
    )

    @test ss isa HASteadyState{Float64}
    @test ss.converged || abs(ss.excess_demand) < 1e-3
    @test ss.prices[:r] > -0.01   # above lower bisection bound
    @test ss.prices[:r] < 0.04    # below upper bisection bound
    @test ss.prices[:w] > 0
    @test sum(ss.distribution) ≈ 1.0 atol=1e-10
    @test all(ss.distribution .>= 0)
    @test ss.aggregates[:K] > 0
    @test ss.euler_error < 1e-2
    @test haskey(ss.policies, :savings)
    @test haskey(ss.policies, :consumption)

    # EGM recovers V by Howard policy evaluation of the equilibrium policy
    @test !all(iszero, ss.value_fn)
    @test ss.value_fn[div(7 * na, 8), 1] > ss.value_fn[max(1, div(na, 8)), 1]

    # Aggregate output should be positive
    @test ss.aggregates[:Y] > 0

    # Distribution shape
    @test size(ss.distribution) == (na, ne)

    # Policy shapes
    @test size(ss.policies[:savings]) == (na, ne)
    @test size(ss.policies[:consumption]) == (na, ne)

    # Consumption should be positive everywhere
    @test all(ss.policies[:consumption] .> 0)
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 11: Euler error computation
# ─────────────────────────────────────────────────────────────────────────────

@testset "Euler error computation" begin
    grid = HAGrid(assets=(0.0, 200.0, 100), income_states=3)
    inc = rouwenhorst(0.966, 0.5, 3)
    ip = IndividualProblem{Float64}(
        c -> log(c), c -> 1.0/c, m -> 1.0/m, 0.99,
        (a, e, prices) -> (1 + prices[:r]) * a + prices[:w] * e,
        [0.0], nothing, 1
    )
    prices = Dict(:r => 0.01, :w => 1.0)
    c_pol, a_pol = MacroEconometricModels._egm_solve(ip, grid, inc, prices; max_iter=1000, tol=1e-10)

    euler_err = MacroEconometricModels._compute_euler_error(c_pol, a_pol, ip, grid, inc, prices)

    # Euler error should be finite and in log10 units (negative = small error)
    # T159: kept — the < -1.0 pin below guards EGM accuracy.
    @test isfinite(euler_err)
    # Well-converged EGM should yield small Euler errors (< ~1e-1 → log10 < -1)
    @test euler_err < -1.0
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 12: Krusell-Smith simulation
# ─────────────────────────────────────────────────────────────────────────────

@testset "Krusell-Smith simulation" begin
    grid = HAGrid(assets=(0.0, 200.0, 40), income_states=3)
    # Normalized income (#231): positive states, E[e]=1. The raw log grid has
    # negative states → negative labor income → the household policy collapses to
    # the borrowing constraint and the KS dynamics are degenerate.
    ir = rouwenhorst(0.966, 0.5, 3)
    e_norm = exp.(ir.states); e_norm ./= dot(ir.stationary_dist, e_norm)
    inc = IncomeProcess{Float64}(ir.transition, e_norm, ir.stationary_dist, :income)
    ip = IndividualProblem{Float64}(
        c -> log(c), c -> 1.0/c, m -> 1.0/m, 0.99,
        (a, e, prices) -> (1 + prices[:r]) * a + prices[:w] * e,
        [0.0], nothing, 1
    )
    function price_fn(K, params)
        alpha = params[:alpha]; delta = params[:delta]
        r = alpha * K^(alpha-1) - delta
        w = (1-alpha) * K^alpha
        Dict(:r => r, :w => w)
    end
    params = Dict(:alpha => 0.36, :delta => 0.025, :Z => 1.0, :L => 1.0)
    ss = MacroEconometricModels._ha_steady_state(ip, grid, inc, price_fn, params;
        K_init=10.0, r_bounds=(-0.02, 0.04), max_iter=30, tol=1e-3)

    result = MacroEconometricModels._krusell_smith_solve(
        ss, ip, grid, inc, price_fn, params;
        T_sim=120, T_burn=25, max_outer=2,
        rho_z=0.95, sigma_z=0.007
    )

    @test haskey(result.plm_coefficients, :K)
    @test length(result.plm_coefficients[:K]) == 3  # z-augmented PLM: [b1, b2, b3]
    @test haskey(result.r_squared, :K)
    @test result.r_squared[:K] > 0.9  # KS typically gets R² > 0.999
    @test result.iterations <= 2

    # #229/T130: the household policy — and hence the realized capital path — is a
    # genuine function of the PLM b. Perturbing b, re-solving the (a,e,K,z) policy and
    # re-simulating the cross-section must MOVE {K_t}. The old myopic solver re-solved a
    # stationary EGM at realized prices, so its path was independent of the PLM (the
    # outer loop was vacuous). This assertion fails on that old solver.
    n_z = 3; n_K = 5
    zg, zt = MacroEconometricModels._ks_build_z_grid(0.95, 0.02, n_z)
    Kss = ss.aggregates[:K]
    Kg = Kss .* exp.(collect(range(-0.4, 0.4; length=n_K)))
    css = ss.policies[:consumption]
    c0 = Array{Float64,4}(undef, size(css, 1), size(css, 2), n_K, n_z)
    for lz in 1:n_z, kK in 1:n_K
        @views c0[:, :, kK, lz] .= css
    end
    rng = Random.Xoshiro(11)
    T_s = 60; zidx = zeros(Int, T_s); zidx[1] = 2; zc = cumsum(zt; dims=2)
    for t in 2:T_s
        u = rand(rng)
        zidx[t] = clamp(searchsortedfirst(view(zc, zidx[t-1], :), u), 1, n_z)
    end
    ks_egm_iter = 200
    cA, _ = MacroEconometricModels._ks_egm_solve(ip, grid, inc, [0.0, 1.0, 0.0],
        zg, zt, Kg, price_fn, params; max_iter=ks_egm_iter, tol=1e-6, init_policy=c0)
    KA = MacroEconometricModels._ks_simulate(cA, ss, grid, inc, zidx, zg, Kg, price_fn, params)
    cB, _ = MacroEconometricModels._ks_egm_solve(ip, grid, inc, [0.3, 0.85, 0.05],
        zg, zt, Kg, price_fn, params; max_iter=ks_egm_iter, tol=1e-6, init_policy=c0)
    KB = MacroEconometricModels._ks_simulate(cB, ss, grid, inc, zidx, zg, Kg, price_fn, params)
    @test maximum(abs.(cA .- cB)) > 1e-4    # different PLM → materially different policy
    @test maximum(abs.(KA .- KB)) > 1e-3    # different PLM → different realized path
    # T159: kept — positivity is the real pin; the PLM-sensitivity pins above guard simulation.
    @test all(isfinite, KA) && all(KA .> 0)
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 13: SSJ Jacobian
# ─────────────────────────────────────────────────────────────────────────────

@testset "_egm_backward_step is the _egm_solve fixed point" begin
    # ORACLE: the kernel's own docstring — "iterating it to a fixed point
    # reproduces `_egm_solve`". So ONE step applied to the CONVERGED `_egm_solve`
    # policy must not move it. It used to, whenever the budget carried an offset:
    # the kernel hardcoded `w*e` for non-asset income while `_egm_solve` routes it
    # through `budget_fn` (#235/H-09), so `:div` was silently dropped and every SSJ
    # Jacobian for such a model was differenced around a non-steady-state point.
    spec = load_ha_example(:one_asset_hank)
    for prices in (Dict(:r => 0.01, :w => 1.0, :div => 0.30),   # was |Δc| ≈ 2.6e-1
                   Dict(:r => 0.01, :w => 1.0))                 # plain-budget control
        c, a, _ = MacroEconometricModels._egm_solve(_hh(spec).individual, _hh(spec).grid,
                                                    _hh(spec).income, prices;
                                                    max_iter=2000, tol=1e-12)
        c1, a1 = MacroEconometricModels._egm_backward_step(_hh(spec).individual, _hh(spec).grid,
                                                           _hh(spec).income, prices, c)
        @test maximum(abs, c1 .- c) < 1e-9
        @test maximum(abs, a1 .- a) < 1e-9
    end
end

@testset "SSJ Jacobian" begin
    grid = HAGrid(assets=(0.0, 200.0, 40), income_states=3)
    inc = rouwenhorst(0.966, 0.5, 3)
    ip = IndividualProblem{Float64}(
        c -> log(c), c -> 1.0/c, m -> 1.0/m, 0.99,
        (a, e, prices) -> (1 + prices[:r]) * a + prices[:w] * e,
        [0.0], nothing, 1
    )
    function price_fn_ssj(K, params)
        alpha = params[:alpha]; delta = params[:delta]
        r = alpha * K^(alpha-1) - delta
        w = (1-alpha) * K^alpha
        Dict(:r => r, :w => w)
    end
    params = Dict(:alpha => 0.36, :delta => 0.025, :Z => 1.0, :L => 1.0)
    ss = MacroEconometricModels._ha_steady_state(ip, grid, inc, price_fn_ssj, params;
        K_init=10.0, r_bounds=(-0.02, 0.04), max_iter=30, tol=1e-3)

    T_h = 12
    J = MacroEconometricModels._ssj_jacobian(ss, ip, grid, inc, :r, :K; T_horizon=T_h, dx=1e-4)
    @test size(J) == (T_h, T_h)
    # T159: kept — the nonzero-impact / decay / density pins below guard the Jacobian.
    @test all(isfinite.(J))
    # Contemporaneous effect should be nonzero
    @test abs(J[1,1]) > 1e-8
    # Effects should decay
    @test abs(J[T_h, 1]) < abs(J[1, 1]) + 1.0  # loose: just not exploding

    # #226/T127: the fake-news Jacobian is DENSE with anticipation — households
    # respond BEFORE an announced future price change — so J[t,s] != 0 for some
    # t < s. The old brute force zeroed the t<s block (lower-triangular Toeplitz).
    @test any(abs(J[t, s]) > 1e-10 for t in 1:T_h for s in (t+1):T_h)
    # Default isapprox rtol swallows the ~1e-7 anticipation block on this
    # short horizon; the any(...) check above is the one that pins density.
    # Mass conservation of the one-step forward push (column-stochastic Λ, no renorm).
    prices_p = copy(ss.prices); prices_p[:r] += 1e-4
    _, a_pol_p = MacroEconometricModels._egm_solve(ip, grid, inc, prices_p;
                                                   max_iter=200, tol=1e-10)
    Lam_p = MacroEconometricModels._build_transition_matrix(a_pol_p, grid, inc)
    d_ss = vec(ss.distribution); d_ss ./= sum(d_ss)
    @test sum(Lam_p * d_ss) ≈ 1.0 atol=1e-10
    # output_var threading (#240/H-16): a consumption aggregate differs from the
    # asset aggregate (the old code ignored output_var, hardcoding asset aggregation).
    Jc = MacroEconometricModels._ssj_jacobian(ss, ip, grid, inc, :r, :C;
                                              T_horizon=T_h, dx=1e-4)
    @test size(Jc) == (T_h, T_h)
    # T159: kept — the !isapprox(Jc, J) below pins output_var threading.
    @test all(isfinite.(Jc))
    @test !isapprox(Jc, J)
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 14: Ho-Kalman realization
# ─────────────────────────────────────────────────────────────────────────────

@testset "Ho-Kalman realization" begin
    # Create a known state-space system and verify recovery
    # True system: x_{t+1} = 0.9 x_t + ε_t, y_t = x_t
    T_len = 50
    irf_seq = [reshape([0.9^t], 1, 1) for t in 0:T_len-1]

    G1, impact, C_sol, eu, eigenvalues, C_mat, D =
        MacroEconometricModels._ho_kalman(irf_seq, 1, 1, 5)

    @test size(G1, 1) == size(G1, 2)  # square
    @test size(impact, 2) == 1         # one shock
    @test length(C_sol) == size(G1, 1)
    @test eu == [1, 1]
    # T159: kept — the eigenvalue ≈ 0.9 pin below guards realization (basis is similarity-arbitrary).
    @test all(isfinite.(G1))
    @test all(isfinite.(impact))

    # The dominant eigenvalue should be close to 0.9
    max_eig = maximum(abs.(eigenvalues))
    @test abs(max_eig - 0.9) < 0.1

    # #227/T128: _ho_kalman now also returns the output map C (n_vars × k) and the
    # direct feed-through D = h[0]. The realization reproduces the geometric IRF:
    # h[0] = D = 0.9^0, h[k] = C·A^(k-1)·B = 0.9^k.
    @test size(C_mat) == (1, size(G1, 1))
    @test size(D) == (1, 1)
    @test D[1, 1] ≈ 1.0 atol=1e-8
    Ah = Matrix{Float64}(I, size(G1)...)   # at horizon h>=2, Ah = G1^(h-2)
    for h in 1:8
        y_h = h == 1 ? D[1, 1] : (C_mat * (Ah * impact))[1, 1]
        @test isapprox(y_h, 0.9^(h-1); atol=1e-3)
        h >= 2 && (Ah = Ah * G1)
    end
end

@testset "No silent G1 rescale; truthful determinacy (#234/T135)" begin
    # _ho_kalman derives eu from the realization's spectral radius (not a hardcoded
    # [1,1]): a decaying IRF is stable/determinate, a growing IRF is explosive.
    stable = [reshape([0.9^t], 1, 1) for t in 0:49]
    _, _, _, eu_s, eig_s, _, _ = MacroEconometricModels._ho_kalman(stable, 1, 1, 5)
    @test eu_s == [1, 1]
    @test maximum(abs.(eig_s)) < 1
    explosive = [reshape([1.3^t], 1, 1) for t in 0:20]
    _, _, _, eu_x, eig_x, _, _ = MacroEconometricModels._ho_kalman(explosive, 1, 1, 5)
    @test maximum(abs.(eig_x)) > 1
    @test eu_x == [0, 0]              # OLD code hardcoded [1,1] even when explosive

    # _reiter_warn_unstable diagnoses instead of rescaling: warns iff ρ ≥ 1, and
    # returns the TRUE spectral radius (no 0.999/ρ mutation).
    @test_logs MacroEconometricModels._reiter_warn_unstable(
        [0.8 0.0; 0.0 0.5], "stable")                                     # no logs
    rho = @test_logs (:warn,) MacroEconometricModels._reiter_warn_unstable(
        [2.0 0.0; 0.0 0.5], "explosive")
    @test rho ≈ 2.0
end

@testset "HA low-severity batch (#240/T141)" begin
    # H-16: the SSJ Jacobian threads output_var via _ssj_outcome_vector (the old
    # code hardcoded asset aggregation; the bug was latent). Consumption vs
    # savings outputs route to the right policy.
    cpol = Float64[1 4; 2 5; 3 6]; apol = Float64[11 14; 12 15; 13 16]
    @test MacroEconometricModels._ssj_outcome_vector(:C, cpol, apol) == vec(cpol)
    @test MacroEconometricModels._ssj_outcome_vector(:K, cpol, apol) == vec(apol)
    @test MacroEconometricModels._ssj_outcome_vector(:A, cpol, apol) == vec(apol)

    # H-18: _ha_steady_state verifies the r-interval brackets a clearing rate
    # (excess demand K_s − K_d must change sign) instead of returning a spurious
    # midpoint.
    grid = HAGrid(assets=(0.0, 200.0, 40), income_states=3)
    inc = rouwenhorst(0.966, 0.5, 3)
    ip = IndividualProblem{Float64}(c -> log(c), c -> 1.0/c, m -> 1.0/m, 0.99,
            (a, e, pr) -> (1 + pr[:r]) * a + pr[:w] * e, [0.0], nothing, 1)
    pf(K, p) = Dict(:r => p[:alpha]*K^(p[:alpha]-1) - p[:delta],
                    :w => (1-p[:alpha])*K^p[:alpha])
    params = Dict(:alpha => 0.36, :delta => 0.025, :Z => 1.0, :L => 1.0)
    _hass = MacroEconometricModels._ha_steady_state
    # valid bracket → converges
    ss_valid = _hass(ip, grid, inc, pf, params; K_init=10.0, r_bounds=(-0.02, 0.04),
                     max_iter=80, tol=1e-4)
    @test ss_valid isa MacroEconometricModels.HASteadyState
    @test abs(ss_valid.excess_demand) < 1e-3
    # offset interval (both rates above the equilibrium ⇒ excess > 0 at both):
    # the solver WIDENS down to the TRUE clearing rate rather than returning a
    # spurious midpoint of (0.03, 0.05).
    ss_off = _hass(ip, grid, inc, pf, params; K_init=10.0, r_bounds=(0.03, 0.05),
                   max_iter=80, tol=1e-4)
    @test abs(ss_off.excess_demand) < 1e-3
    @test isapprox(ss_off.prices[:r], ss_valid.prices[:r]; atol=1e-3)   # same root, not 0.04
    # non-finite K_d at r_lo (r + δ < 0) is guarded, not thrown
    @test _hass(ip, grid, inc, pf, params; K_init=10.0, r_bounds=(-0.03, 0.04),
                max_iter=80, tol=1e-4) isa MacroEconometricModels.HASteadyState
end

@testset "Stationary distribution single-solve (#242/T143)" begin
    # `_stationary_dist_young` now solves the RIGHT eigenvector of the
    # column-stochastic Λ in ONE sparse LU solve instead of power iteration. It
    # must equal the power-iteration output (the wrong (I−Λ')g=0 transpose would
    # instead give the LEFT eigenvector = uniform, which power iteration rejects).
    grid = HAGrid(assets=(0.0, 200.0, 120), income_states=5)
    inc = rouwenhorst(0.966, 0.5, 5)
    ip = IndividualProblem{Float64}(c -> log(c), c -> 1.0/c, m -> 1.0/m, 0.99,
            (a, e, pr) -> (1 + pr[:r]) * a + pr[:w] * e, [0.0], nothing, 1)
    _, a_pol, _ = MacroEconometricModels._egm_solve(ip, grid, inc,
            Dict(:r => 0.01, :w => 1.0); max_iter=1000, tol=1e-12)
    Lambda = MacroEconometricModels._build_transition_matrix(a_pol, grid, inc)

    g, conv = MacroEconometricModels._stationary_dist_young(Lambda)
    @test conv == true
    @test sum(g) ≈ 1.0 atol=1e-12
    @test all(g .>= 0)
    @test maximum(abs.(Lambda * g .- g)) < 1e-10        # stationary: Λg = g

    # matches an independent power-iteration reference (not the uniform vector)
    d = fill(1.0 / length(g), length(g))
    for _ in 1:200_000
        dn = Lambda * d; dn ./= sum(dn)
        maximum(abs.(dn .- d)) < 1e-14 && (d = dn; break)
        d = dn
    end
    @test maximum(abs.(g .- d)) < 1e-8
    @test maximum(abs.(g .- fill(1.0/length(g), length(g)))) > 1e-3   # NOT uniform
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 14b: HA observation map (#227)
# ─────────────────────────────────────────────────────────────────────────────

@testset "HA observation map irf/fevd/simulate (#227)" begin
    # An SSJ solution carries the Ho-Kalman observation map C_obs/D_obs, so
    # irf/fevd/simulate report the AGGREGATE output (rate r for Huggett), not the
    # abstract reduced state x_1..x_n the old delegating code returned.
    spec = MacroEconometricModels._huggett_example(; credit_limit=-2.0, a_max=8.0, n_a=60)
    ss = compute_steady_state(spec; max_iter=100, tol=1e-3)
    sol = solve(spec; method=:ssj, ss=ss, T_horizon=24, n_reduced=8)

    n_red = size(sol.linear_solution.G1, 1)
    @test size(sol.C_obs) == (1, n_red)
    @test size(sol.D_obs) == (1, 1)
    @test n_red > 1                                  # abstract state is multi-dimensional

    ir = irf(sol, 20)
    @test size(ir.values) == (20, 1, 1)              # ONE aggregate (r), NOT n_red states
    @test ir.variables == ["r"]

    B = sol.linear_solution.impact; G1 = sol.linear_solution.G1; C = sol.C_obs
    # Reproduces the realized rate IRF: impact = D_obs = h[0]; h>=2 = C·A^(h-2)·B.
    @test ir.values[1, 1, 1] ≈ sol.D_obs[1, 1] atol=1e-10
    @test ir.values[2, 1, 1] ≈ (C * B)[1, 1] atol=1e-10
    @test ir.values[3, 1, 1] ≈ (C * G1 * B)[1, 1] atol=1e-10

    fv = fevd(sol, 20)
    @test length(fv.variables) == 1
    @test all(isfinite.(fv.decomposition))
    @test all(fv.decomposition .>= 0)  # T159: sums of squared IRF contributions (exact, by construction)
    @test all(==(1), fv.proportions)  # T159: one variable + one shock ⇒ every share is exactly 1 (observed bit-exact)

    # simulate reports the aggregate deviation path; a unit impulse gives D_obs.
    sim = simulate(sol, 30; shock_draws=reshape([1.0; zeros(29)], 30, 1))
    @test size(sim) == (30, 1)
    @test sim[1, 1] ≈ sol.D_obs[1, 1] atol=1e-10
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 15: Reiter linearization
# ─────────────────────────────────────────────────────────────────────────────

@testset "Reiter linearization" begin
    nred = 10
    grid = HAGrid(assets=(0.0, 200.0, 30), income_states=3)
    inc = rouwenhorst(0.966, 0.5, 3)
    ip = IndividualProblem{Float64}(
        c -> log(c), c -> 1.0/c, m -> 1.0/m, 0.99,
        (a, e, prices) -> (1 + prices[:r]) * a + prices[:w] * e,
        [0.0], nothing, 1
    )
    function price_fn_reiter(K, params)
        alpha = params[:alpha]; delta = params[:delta]
        r = alpha * K^(alpha-1) - delta
        w = (1-alpha) * K^alpha
        Dict(:r => r, :w => w)
    end
    params = Dict(:alpha => 0.36, :delta => 0.025, :Z => 1.0, :L => 1.0, :rho_z => 0.95)
    ss = MacroEconometricModels._ha_steady_state(ip, grid, inc, price_fn_reiter, params;
        K_init=10.0, r_bounds=(-0.02, 0.04), max_iter=60, tol=1e-3)

    G1, impact, n_red, explained = MacroEconometricModels._reiter_linearize(
        ss, ip, grid, inc; n_reduced=nred, model=:aiyagari, het_params=params
    )
    @test size(G1, 1) == size(G1, 2)  # square
    @test size(G1, 1) <= nred + 5  # reduced dim + aggregates
    @test n_red <= nred
    @test explained > 0.95
    @test maximum(abs.(eigvals(G1))) < 1.0 + 0.01  # approximately stable
    @test size(impact, 1) == size(G1, 1)

    # #230/T131: Aiyagari GE price feedback. The K state column (n_red+1) must be
    # populated — capital feeds back into the distribution via the firm-FOC price
    # channel. The old code left G1[:, n_red+1] identically zero (r never responded).
    @test any(!iszero, G1[1:n_red, n_red + 1])

    # Firm-FOC signs: a higher predetermined K lowers r and raises w.
    dr_dK, dw_dK, dr_dZ, dw_dZ = MacroEconometricModels._aiyagari_foc_derivatives(
        ss.prices[:r], ss.prices[:w], ss.aggregates[:K],
        params[:alpha], params[:delta], params[:Z])
    @test dr_dK < 0
    @test dw_dK > 0
    @test dr_dZ > 0
    @test dw_dZ > 0

    # #236/T137: alpha/delta/rho_z are read from the spec, not hardcoded literals.
    # Varying rho_z changes G1 (the TFP AR(1) diagonal), proving it is read.
    params_lo = merge(params, Dict(:rho_z => 0.80))
    G1b, _, _, _ = MacroEconometricModels._reiter_linearize(
        ss, ip, grid, inc; n_reduced=nred, model=:aiyagari, het_params=params_lo)
    @test !(G1 ≈ G1b)
    # A missing required parameter errors informatively (no magic-number default).
    @test_throws SpecificationError MacroEconometricModels._reiter_linearize(
        ss, ip, grid, inc; n_reduced=nred, model=:aiyagari,
        het_params=Dict(:alpha => 0.36, :delta => 0.025, :Z => 1.0))   # no :rho_z
    @test_throws SpecificationError MacroEconometricModels._reiter_linearize(
        ss, ip, grid, inc; n_reduced=nred, model=:aiyagari,
        het_params=Dict(:delta => 0.025, :rho_z => 0.95, :Z => 1.0))   # no :alpha
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 16: Display
# ─────────────────────────────────────────────────────────────────────────────

@testset "Display" begin
    grid = HAGrid(assets=(0.0, 200.0, 100), income_states=3)
    inc = rouwenhorst(0.966, 0.5, 3)
    ip = IndividualProblem{Float64}(
        c -> log(c), c -> 1.0/c, m -> 1.0/m, 0.99,
        (a, e, prices) -> (1 + prices[:r]) * a + prices[:w] * e,
        [0.0], nothing, 1
    )
    function price_fn(K, params)
        r = 0.36 * K^(0.36-1) - 0.025; w = 0.64 * K^0.36
        Dict(:r => r, :w => w)
    end
    params = Dict(:alpha => 0.36, :delta => 0.025, :Z => 1.0, :L => 1.0)
    ss = MacroEconometricModels._ha_steady_state(ip, grid, inc, price_fn, params;
        K_init=10.0, r_bounds=(-0.02, 0.04), max_iter=60, tol=1e-3)

    # show doesn't error
    io = IOBuffer()
    show(io, ss)
    s = String(take!(io))
    @test contains(s, "HASteadyState")

    # report doesn't error
    report(ss)

    # Gini coefficient
    gini = MacroEconometricModels._gini_coefficient(vec(ss.distribution), ss.grid)
    @test 0.0 <= gini <= 1.0
    # T159: kept — the [0, 1] bracket above implies finiteness and is the real pin.
    @test isfinite(gini)

    # Wealth percentiles
    p50 = MacroEconometricModels._wealth_percentile(vec(ss.distribution), ss.grid, 0.5)
    p90 = MacroEconometricModels._wealth_percentile(vec(ss.distribution), ss.grid, 0.9)
    @test p90 >= p50  # 90th percentile >= median
    @test isfinite(p50)
    @test 0 <= p50 <= 200  # T159: percentile of a grid-supported distribution ⇒ inside the [0, 200] box (exact)
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 17: Analysis functions
# ─────────────────────────────────────────────────────────────────────────────

@testset "Analysis functions" begin
    grid = HAGrid(assets=(0.0, 200.0, 80), income_states=3)
    inc = rouwenhorst(0.966, 0.5, 3)
    ip = IndividualProblem{Float64}(
        c -> log(c), c -> 1.0/c, m -> 1.0/m, 0.99,
        (a, e, prices) -> (1 + prices[:r]) * a + prices[:w] * e,
        [0.0], nothing, 1
    )
    function price_fn_analysis(K, params)
        r = 0.36 * K^(0.36-1) - 0.025; w = 0.64 * K^0.36
        Dict(:r => r, :w => w)
    end
    params = Dict(:alpha => 0.36, :delta => 0.025, :Z => 1.0, :L => 1.0)
    ss = MacroEconometricModels._ha_steady_state(ip, grid, inc, price_fn_analysis, params;
        K_init=10.0, r_bounds=(-0.02, 0.04), max_iter=60, tol=1e-3)

    # simulate_panel
    panel = MacroEconometricModels.simulate_panel(ss; N_agents=100, n_periods=50,
        rng=Random.Xoshiro(42))
    @test size(panel) == (100, 50)
    @test all(panel .>= 0)
    @test all(isfinite.(panel))
    @test maximum(panel) < 400  # T159: policy extrapolates slightly past the 200 grid top (observed 207.9); blowup guard only
    # Mean asset holdings should be in a reasonable range
    mean_assets = sum(panel[:, end]) / 100
    @test mean_assets > 0

    # inequality_irf (using steady state directly — simplified)
    ineq = MacroEconometricModels.inequality_irf(ss; n_periods=20)
    @test haskey(ineq, :gini)
    @test haskey(ineq, :p50)
    @test haskey(ineq, :p90)
    @test length(ineq[:gini]) == 20
    @test all(0 .<= ineq[:gini] .<= 1)
    # At steady state, all periods should be identical
    @test all(ineq[:gini] .≈ ineq[:gini][1])
    @test all(ineq[:p50] .≈ ineq[:p50][1])
    @test all(ineq[:p90] .≈ ineq[:p90][1])
    # Percentile ordering
    @test ineq[:p90][1] >= ineq[:p50][1]
    @test ineq[:p50][1] >= ineq[:p10][1]
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 17b: distribution/inequality IRF reduction basis (#233)
# ─────────────────────────────────────────────────────────────────────────────

@testset "distribution IRF reduction basis (#233)" begin
    spec = load_ha_example(:krusell_smith)
    ss = compute_steady_state(spec; r_bounds=(-0.02, 0.04), max_iter=60, tol=1e-3)
    n_a = _hh(spec).grid.n_points[1]; n_e = _hh(spec).grid.n_income
    reiter_sol = solve(spec; method=:reiter, ss=ss, n_reduced=12)

    # (c) reduction_basis is the REAL U_k: N × n_red with orthonormal columns
    # (was Matrix{T}(I, n_red, n_red), whose row count never equalled n_a·n_e).
    U = reiter_sol.reduction_basis
    @test size(U, 1) == n_a * n_e
    @test size(U, 2) == reiter_sol.n_reduced
    @test U' * U ≈ Matrix{Float64}(I, reiter_sol.n_reduced, reiter_sol.n_reduced) atol=1e-8

    # (a) distribution IRF has nonzero entries after a shock (was identically zero
    # because the projection guard n_full == n_a·n_e always failed on the identity).
    dirf = distribution_irf(reiter_sol, 10)
    @test size(dirf) == (n_a, n_e, 10)
    @test any(!iszero, dirf)

    # (e) inequality IRF: finite Gini in [0,1], p90 >= p50
    ineq = inequality_irf(reiter_sol, 10)
    @test all(0 .<= ineq[:gini] .<= 1)
    # T159: kept — the [0, 1] bracket above implies finiteness and is the real pin.
    @test all(isfinite, ineq[:gini])
    @test all(ineq[:p90] .>= ineq[:p50])

    # (d) SSJ/Ho-Kalman has no distribution basis → both throw informatively.
    ssj_sol = solve(spec; method=:ssj, ss=ss, T_horizon=16, n_reduced=12)
    @test_throws ArgumentError distribution_irf(ssj_sol, 10)
    @test_throws ArgumentError inequality_irf(ssj_sol, 10)
end

end # @testset "HA Steady State, KS, SSJ & Reiter"
