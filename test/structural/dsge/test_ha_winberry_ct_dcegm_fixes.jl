# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using LinearAlgebra
using Random
using SparseArrays
using Statistics

const _MEM = MacroEconometricModels

function _fix_winberry_spec(; distribution::Symbol=:winberry, n_a::Int=60, n_e::Int=3,
                             labor=nothing)
    u, up, upi = _MEM._crra_utility(1.5)
    income = _MEM._unit_mean_lognormal_income(0.90, 0.25, n_e)
    grid = HAGrid(; assets=(0.0, 150.0, n_a), income_states=n_e, grid_type=:geometric)
    ip = IndividualProblem{Float64}(u, up, upi, 0.985, _MEM._ks_budget, [0.0],
                                    nothing, 1; labor=labor)
    aggregation = Pair{Symbol,Function}[:K => _MEM._agg_var1]
    het = Dict{Symbol,Float64}(:alpha => 0.36, :delta => 0.025, :Z => 1.0, :L => 1.0,
                               :rho_z => 0.95, :sigma_z => 0.007)
    hh = HouseholdSystem{Float64}(ip, income, grid, aggregation, het;
                                  distribution=distribution)
    return _MEM._wrap_ha_spec(hh;
        params=[:alpha, :delta, :rho_z, :sigma_z],
        param_values=Dict{Symbol,Float64}(:alpha => 0.36, :delta => 0.025,
                                          :rho_z => 0.95, :sigma_z => 0.007))
end

@testset "HA Winberry (#1075), CT Two-Asset & Aiyagari (#1076), and DCEGM (#1077) fixes" begin

    # =========================================================================
    # #1075: Winberry RE QZ linearization, point-mass atom, analytic Fisher J_M
    # =========================================================================
    @testset "#1075: Winberry analytic Fisher derivatives" begin
        spec = _fix_winberry_spec()
        ss = compute_steady_state(spec; grid_check=:none)
        hh = _MEM._hh(spec)
        a_pol = ss.policies[:savings]
        nodes, weights = winberry_quadrature(ss.grid; n_quad=4)

        st = _MEM._winberry_stationary(a_pol, ss.grid, ss.income; n_moments=3, n_quad=4)
        @test st.converged
        @test st.jacobian !== nothing
        M_ss, mass, lam_ss = st.moments, st.mass, st.lambdas
        s_scale = _MEM._winberry_scales(M_ss)
        n_e, n_m = size(M_ss)
        n_dist = n_e * n_m

        # Cross-check exact analytic J_M against central finite differences
        J_ana = st.jacobian
        J_fd = zeros(Float64, n_dist, n_dist)
        h = 1e-4
        Mp = similar(M_ss)
        for i in 1:n_m, j in 1:n_e
            step = h * s_scale[j]^i
            copyto!(Mp, M_ss); Mp[j, i] += step
            M_up, _, _ = _MEM._winberry_forward(Mp, mass, a_pol, ss.grid, ss.income,
                                                nodes, weights; lambda_warm=lam_ss)
            copyto!(Mp, M_ss); Mp[j, i] -= step
            M_dn, _, _ = _MEM._winberry_forward(Mp, mass, a_pol, ss.grid, ss.income,
                                                nodes, weights; lambda_warm=lam_ss)
            col = _MEM._win_index(j, i, n_e)
            J_fd[:, col] .= _MEM._winberry_to_state(
                (M_up .- M_dn) .* (s_scale[j]^i / (2 * step)), s_scale)
        end
        @test maximum(abs, J_ana .- J_fd) < 1e-5

        # Cross-check exact analytic histogram basis against central FD & zero column sums
        B_ana = _MEM._winberry_basis_matrix(M_ss, mass, ss.grid, nodes, weights, s_scale;
                                            lambda_warm=lam_ss, n_quad=4)
        @test maximum(abs, vec(sum(B_ana; dims=1))) < 1e-12
        B_fd = zeros(Float64, size(B_ana))
        for i in 1:n_m, j in 1:n_e
            step = h * s_scale[j]^i
            copyto!(Mp, M_ss); Mp[j, i] += step
            h_up = winberry_histogram(_MEM._build_family(Mp, mass, nodes, weights, ss.grid;
                                                         lambda_warm=lam_ss), ss.grid)
            copyto!(Mp, M_ss); Mp[j, i] -= step
            h_dn = winberry_histogram(_MEM._build_family(Mp, mass, nodes, weights, ss.grid;
                                                         lambda_warm=lam_ss), ss.grid)
            B_fd[:, _MEM._win_index(j, i, n_e)] .= (h_up .- h_dn) ./ (2 * h)
        end
        @test maximum(abs, B_ana .- B_fd) < 1e-5
    end

    @testset "#1075: Winberry explicit borrowing-constraint point-mass atom" begin
        spec = _fix_winberry_spec()
        ss = compute_steady_state(spec; grid_check=:none)
        hh = _MEM._hh(spec)
        a_pol = ss.policies[:savings]
        nodes, weights = winberry_quadrature(ss.grid; n_quad=4)

        M_int0, mass0, atom0 = _MEM.winberry_moments_with_atom(ss.distribution, ss.grid; n_moments=3)
        @test length(atom0) == hh.grid.n_income
        @test all(0.0 .<= atom0 .<= 1.0)
        a_min = ss.grid.grids[1][1]
        K_decomp = sum(mass0[j] * (atom0[j] * a_min + (1 - atom0[j]) * M_int0[j, 1]) for j in eachindex(mass0))
        @test K_decomp ≈ ss.aggregates[:K] rtol=1e-10

        st_a = _MEM._winberry_stationary(a_pol, ss.grid, ss.income;
                                         n_moments=3, n_quad=4, point_mass=true)
        @test st_a.converged
        @test length(st_a.atom) == hh.grid.n_income
        @test all(0.0 .<= st_a.atom .< 1.0)

        # Verify mixed atom + interior stationary capital tracks Young capital closely
        K_atom = sum(st_a.mass[j] * (st_a.atom[j] * a_min + (1 - st_a.atom[j]) * st_a.moments[j, 1])
                     for j in eachindex(st_a.mass))
        @test abs(K_atom - ss.aggregates[:K]) / ss.aggregates[:K] < 0.08

        # Histogram rendering with explicit atom preserves mass and boundary share
        fam_int = _MEM._build_family(st_a.moments, st_a.mass, nodes, weights, ss.grid;
                                     lambda_warm=st_a.lambdas)
        h_atom = winberry_histogram(fam_int, ss.grid; atom=st_a.atom)
        @test sum(h_atom) ≈ 1.0 atol=1e-12
        n_a = ss.grid.n_points[1]
        for j in 1:hh.grid.n_income
            @test sum(h_atom[((j - 1) * n_a + 1):(j * n_a)]) ≈ st_a.mass[j] rtol=1e-10
            @test h_atom[(j - 1) * n_a + 1] >= st_a.mass[j] * st_a.atom[j] - 1e-12
        end

        # Analytic atom Jacobian matches central finite differences
        s_a = _MEM._winberry_scales(st_a.moments)
        n_e, n_m = size(st_a.moments)
        n_mom = n_e * n_m
        n_dist = n_e * (n_m + 1)
        J_fd = zeros(Float64, n_dist, n_dist)
        h = 1e-4
        Mp = similar(st_a.moments)
        ap = similar(st_a.atom)
        for i in 1:n_m, j in 1:n_e
            step = h * s_a[j]^i
            copyto!(Mp, st_a.moments); Mp[j, i] += step
            Mu, au, _, _, _ = _MEM._winberry_forward_atom(Mp, st_a.atom, st_a.mass, a_pol,
                                                          ss.grid, ss.income, nodes, weights;
                                                          lambda_warm=st_a.lambdas)
            copyto!(Mp, st_a.moments); Mp[j, i] -= step
            Md, ad, _, _, _ = _MEM._winberry_forward_atom(Mp, st_a.atom, st_a.mass, a_pol,
                                                          ss.grid, ss.income, nodes, weights;
                                                          lambda_warm=st_a.lambdas)
            col = _MEM._win_index(j, i, n_e)
            J_fd[1:n_mom, col] .= _MEM._winberry_to_state((Mu .- Md) .* (s_a[j]^i / (2 * step)), s_a)
            J_fd[(n_mom + 1):n_dist, col] .= (au .- ad) .* (s_a[j]^i / (2 * step))
        end
        ha = 1e-5
        for j in 1:n_e
            step_a = min(ha, max(st_a.atom[j] * 0.5, 1e-7), (1.0 - st_a.atom[j]) * 0.5)
            copyto!(ap, st_a.atom); ap[j] = clamp(st_a.atom[j] + step_a, 0.0, 1.0 - 1e-7)
            hi_a = ap[j]
            Mu, au, _, _, _ = _MEM._winberry_forward_atom(st_a.moments, ap, st_a.mass, a_pol,
                                                          ss.grid, ss.income, nodes, weights;
                                                          lambda_warm=st_a.lambdas)
            copyto!(ap, st_a.atom); ap[j] = clamp(st_a.atom[j] - step_a, 0.0, 1.0 - 1e-7)
            lo_a = ap[j]
            Md, ad, _, _, _ = _MEM._winberry_forward_atom(st_a.moments, ap, st_a.mass, a_pol,
                                                          ss.grid, ss.income, nodes, weights;
                                                          lambda_warm=st_a.lambdas)
            da = hi_a - lo_a
            col = n_mom + j
            J_fd[1:n_mom, col] .= _MEM._winberry_to_state((Mu .- Md) ./ da, s_a)
            J_fd[(n_mom + 1):n_dist, col] .= (au .- ad) ./ da
        end
        @test maximum(abs, st_a.jacobian .- J_fd) < 1e-4

        # Rational-expectations linearization with point_mass=true
        rng = Random.Xoshiro(1075)
        res_a = _MEM._winberry_linearize(ss, hh.individual, hh.grid, hh.income;
                                         n_moments=3, n_quad=4, model=:aiyagari,
                                         het_params=hh.het_params, point_mass=true, rng=rng)
        G1_a, B_a, nd_a, ev_a, basis_a, C_a, D_a, obs_a = res_a
        @test nd_a == n_e * 4
        @test size(G1_a) == (nd_a + 1, nd_a + 1)
        @test maximum(abs, eigvals(G1_a)) < 1.0
        @test maximum(abs, vec(sum(basis_a; dims=1))) < 1e-12
        @test D_a[1, 1] == 0.0
        @test obs_a == ["K", "r", "w", "Y", "C"]
    end

    @testset "#1075: Winberry rational-expectations QZ linearization (Aiyagari, Labor, Huggett)" begin
        # 1. Aiyagari with exogenous labor
        spec = _fix_winberry_spec()
        ss = compute_steady_state(spec; grid_check=:none)
        hh = _MEM._hh(spec)
        rng = Random.Xoshiro(10751)
        G1, B, n_dist, ev, basis, C_obs, D_obs, obs_names = _MEM._winberry_linearize(
            ss, hh.individual, hh.grid, hh.income;
            n_moments=3, n_quad=4, model=:aiyagari, het_params=hh.het_params, rng=rng)
        @test n_dist == hh.grid.n_income * 3
        @test size(G1) == (n_dist + 1, n_dist + 1)            # no collinear redundant K state
        @test maximum(abs, eigvals(G1)) < 1.0
        @test 0.5 < ev <= 1.0
        @test maximum(abs, vec(sum(basis; dims=1))) < 1e-12
        @test obs_names == ["K", "r", "w", "Y", "C"]
        @test size(C_obs) == (5, n_dist + 1)
        @test size(D_obs) == (5, 1)
        @test D_obs[1, 1] == 0.0                              # predetermined K zero impact jump
        @test D_obs[2, 1] > 0.0                               # r rises on positive TFP shock
        @test D_obs[3, 1] > 0.0                               # w rises on positive TFP shock
        @test D_obs[4, 1] > 0.0                               # Y rises on positive TFP shock
        @test D_obs[5, 1] > 0.0                               # C rises on positive TFP shock

        # Capital accumulates in a hump after impact
        H = 30
        K_irf = zeros(Float64, H)
        st_vec = copy(B[:, 1])
        K_irf[1] = D_obs[1, 1]
        for h in 2:H
            K_irf[h] = dot(C_obs[1, :], st_vec)
            st_vec = G1 * st_vec
        end
        @test K_irf[1] == 0.0
        @test K_irf[2] > 0.0
        @test maximum(K_irf) > K_irf[2]

        # 2. Aiyagari with endogenous GHH labor
        spec_l = _fix_winberry_spec(; labor=LaborSupply(; kind=:ghh, psi=1.0, frisch=0.5))
        ss_l = compute_steady_state(spec_l; grid_check=:none)
        hh_l = _MEM._hh(spec_l)
        rng = Random.Xoshiro(10752)
        G1_l, B_l, nd_l, _, _, C_l, D_l, obs_l = _MEM._winberry_linearize(
            ss_l, hh_l.individual, hh_l.grid, hh_l.income;
            n_moments=3, n_quad=4, model=:aiyagari, het_params=hh_l.het_params, rng=rng)
        @test size(G1_l) == (nd_l + 1, nd_l + 1)
        @test maximum(abs, eigvals(G1_l)) < 1.0
        @test obs_l == ["K", "r", "w", "Y", "C", "L"]
        @test D_l[1, 1] == 0.0
        @test D_l[4, 1] > 0.0 && D_l[6, 1] > 0.0             # Y and L rise on TFP boom

        # 3. Huggett rational-expectations QZ closure (compact n_a=60 grid)
        spec_h = _MEM._huggett_example(; credit_limit=-2.0, a_max=6.0, n_a=60)
        ss_h = compute_steady_state(spec_h; max_iter=50, tol=1e-5, grid_check=:none)
        hh_h = _MEM._hh(spec_h)
        rng = Random.Xoshiro(10753)
        G1_h, B_h, nd_h, _, basis_h, C_h, D_h, obs_h = _MEM._winberry_linearize(
            ss_h, hh_h.individual, hh_h.grid, hh_h.income;
            n_moments=3, n_quad=4, model=:huggett, het_params=hh_h.het_params, rng=rng)
        @test size(G1_h) == (nd_h + 1, nd_h + 1)
        @test maximum(abs, eigvals(G1_h)) < 1.0
        @test obs_h == ["r", "C"]
        @test D_h[1, 1] < 0.0                                 # positive endowment shock lowers r
        @test D_h[2, 1] > 0.0                                 # positive endowment shock raises C
        @test maximum(abs, vec(sum(basis_h; dims=1))) < 1e-12
    end

    # =========================================================================
    # #1076: CT Two-Asset mass-vs-density, Broyden/Brent GE, CT Aiyagari, n_y >= 3
    # =========================================================================
    @testset "#1076: Two-asset KFE mass-vs-density on power and uniform grids" begin
        # Steep non-uniform KMV power grid (a_power=0.15, b_power=0.35)
        m_pow = CTTwoAsset(; Ib=20, Ia=20, r_a=0.05, r_b=0.02, chi=2.0, rho=0.10,
                           a_max=6.0, b_max=5.0, a_power=0.15, b_power=0.35,
                           z=[0.6, 1.4], lambda=[0.4, 0.4])
        s_pow = ct_two_asset_solve(m_pow; tol=1e-6, max_iter=600, Delta=0.2)
        @test s_pow.hjb_converged
        m_cell = [s_pow.g[i, j, k] * s_pow.bdelta[i] * s_pow.adelta[j]
                  for i in eachindex(s_pow.b), j in eachindex(s_pow.a), k in 1:2]
        @test sum(m_cell) ≈ 1.0 atol=1e-10
        # True discrete KFE stationarity residual Aᵀ m ≈ 0 on cell masses (NOT double-weighted!)
        @test maximum(abs, transpose(s_pow.gen) * vec(m_cell)) < 1e-7
        @test s_pow.kfe_residual < 1e-7
        @test s_pow.A ≈ sum(s_pow.a[j] * m_cell[i, j, k]
                            for i in eachindex(s_pow.b), j in eachindex(s_pow.a), k in 1:2) rtol=1e-12
        @test s_pow.B ≈ sum(s_pow.b[i] * m_cell[i, j, k]
                            for i in eachindex(s_pow.b), j in eachindex(s_pow.a), k in 1:2) rtol=1e-12

        # Uniform grid: boundary hand-to-mouth mass equals exact discrete KFE mass at b[1]
        m_uni = CTTwoAsset(; Ib=16, Ia=16, r_a=0.05, r_b=0.01, chi=2.0, rho=0.10,
                           a_max=5.0, b_max=4.0, a_power=1.0, b_power=1.0,
                           z=[0.6, 1.4], lambda=[0.4, 0.4])
        s_uni = ct_two_asset_solve(m_uni; tol=1e-6, max_iter=250)
        @test s_uni.hjb_converged
        m_u = [s_uni.g[i, j, k] * s_uni.bdelta[i] * s_uni.adelta[j]
               for i in eachindex(s_uni.b), j in eachindex(s_uni.a), k in 1:2]
        @test maximum(abs, transpose(s_uni.gen) * vec(m_u)) < 1e-7
        htm_exact = hand_to_mouth(s_uni; b_threshold=1e-12)
        @test htm_exact.total ≈ sum(m_u[1, :, :]) rtol=1e-10
    end

    @testset "#1076: Two-asset Broyden/nested-Brent GE and consistent MIT" begin
        m = CTTwoAsset(; Ib=20, Ia=20, a_max=6.0, b_max=5.0, rho=0.06, sigma=2.0,
                       z=[0.6, 1.4], lambda=[0.4, 0.4], alpha=0.36, delta=0.05, Z=1.0,
                       B_supply=0.69, chi=2.0, a_power=0.5, b_power=0.5)
        ge = ct_two_asset_ge(m; max_iter=80, tol=1e-3)
        @test ge.markets_cleared
        @test abs(ge.resid_illiquid) < 1e-3
        @test abs(ge.resid_liquid) < 1e-3
        @test -m.rho <= ge.r_b < ge.r_a

        N = 24
        Z = [1.0 + 0.02 * 0.6^(n - 1) for n in 1:(N + 1)]; Z[1] = 1.0
        tr = ct_two_asset_mit(m, ge, Z; dt=0.5, max_iter=60, tol=1e-4)
        @test tr.K[1] ≈ ge.K rtol=1e-12
        @test tr.r_a[2] > ge.r_a
        @test tr.w[2] > ge.w
        @test all(tr.r_b .>= -m.rho - 1e-12)
        @test all(tr.r_b .< tr.r_a)
        @test all(isfinite, tr.C) && all(tr.C .> 0)

        # Flat zero-shock invariance
        tr0 = ct_two_asset_mit(m, ge, fill(m.Z, 12); dt=0.5, max_iter=40, tol=1e-5)
        @test maximum(abs.(tr0.K .- ge.K)) < 1e-2
    end

    @testset "#1076: CTAiyagari warm-start, Brent widening, KFE pivot, O(T) fake-news" begin
        m = CTAiyagari(; I=60, a_max=20.0)
        ss = ct_steady_state(m; tol=1e-7)
        @test ss.converged

        # v_init warm-start converges cleanly and matches cold start
        v_w, c_w, s_w, A_w, _, ok_w = ct_hjb(m, ss.r, ss.w; tol=1e-8, v_init=ss.v)
        @test ok_w
        @test maximum(abs, v_w .- ss.v) < 1e-6
        @test maximum(abs, c_w .- ss.c) < 1e-6

        # Off-center r_bounds auto-widens and converges to the same steady state
        ss_w = ct_steady_state(m; r_bounds=(ss.r + 0.002, ss.r + 0.006), tol=1e-6)
        @test ss_w.converged
        @test ss_w.r ≈ ss.r atol=1e-5
        @test ss_w.K ≈ ss.K rtol=1e-4

        # ct_kfe succeeds when node 1 has tiny mass and throws SingularSystemError on zero A
        @test_throws _MEM.SingularSystemError ct_kfe(spzeros(Float64, 16, 16), 8, 1.0)
        r_hi = m.rho - 1e-3
        _, _, _, A_hi, a_hi, _ = ct_hjb(m, r_hi, 1.0; tol=1e-7)
        g_hi = ct_kfe(A_hi, m.I, a_hi[2] - a_hi[1])
        @test all(isfinite, g_hi) && all(g_hi .>= 0)
        @test sum(g_hi) * (a_hi[2] - a_hi[1]) ≈ 1.0 atol=1e-10

        # O(T) continuous-time fake-news MitBlock Jacobian matches brute-force FD of _ct_pe_path
        T_h = 12
        dt_j = 0.5
        blk = MitBlock(m, ss; outputs=[:A, :C], dt=dt_j)
        J_fn = block_jacobian(blk, T_h)
        h_fd = 1e-5
        r_ss_path = fill(ss.r, T_h)
        w_ss_path = fill(ss.w, T_h)
        A0, C0 = _MEM._ct_pe_path(m, ss, r_ss_path, w_ss_path; dt=dt_j)
        for s_col in (1, 4, 8)
            rp = copy(r_ss_path); rp[s_col] += h_fd
            Ap, Cp = _MEM._ct_pe_path(m, ss, rp, w_ss_path; dt=dt_j)
            @test J_fn[(:A, :r)][:, s_col] ≈ (Ap .- A0) ./ h_fd rtol=2e-2 atol=1e-3
            @test J_fn[(:C, :r)][:, s_col] ≈ (Cp .- C0) ./ h_fd rtol=2e-2 atol=1e-3

            wp = copy(w_ss_path); wp[s_col] += h_fd
            Apw, Cpw = _MEM._ct_pe_path(m, ss, r_ss_path, wp; dt=dt_j)
            @test J_fn[(:A, :w)][:, s_col] ≈ (Apw .- A0) ./ h_fd rtol=2e-2 atol=1e-3
            @test J_fn[(:C, :w)][:, s_col] ≈ (Cpw .- C0) ./ h_fd rtol=2e-2 atol=1e-3
        end
    end

    @testset "#1076: Multi-state income n_y >= 3 for CTAiyagari and CTTwoAsset" begin
        # 3-state Poisson with explicit generator matrix Q
        Q3 = [-0.6  0.5  0.1;
               0.3 -0.6  0.3;
               0.1  0.5 -0.6]
        z3 = [0.5, 1.0, 1.5]
        inc3 = CTPoissonIncome(z3, Q3)
        @test length(inc3.z) == 3 && size(inc3.Q) == (3, 3)
        pi3 = _MEM._ct_income_stationary(inc3)
        @test sum(pi3) ≈ 1.0 atol=1e-12
        @test maximum(abs, transpose(Q3) * pi3) < 1e-10

        m3 = CTAiyagari(; I=50, a_max=20.0, z=z3, lambda=Q3)
        ss3 = ct_steady_state(m3; tol=1e-6)
        @test ss3.converged
        @test size(ss3.g) == (50, 3)
        @test ss3.L ≈ dot(pi3, z3) rtol=1e-10
        Z3 = [1.0 + 0.02 * 0.6^(n - 1) for n in 1:10]
        tr3 = ct_mit_shock(m3, ss3, Z3; dt=0.5, max_iter=50, tol=1e-5)
        @test tr3.K[1] ≈ ss3.K rtol=1e-10
        @test tr3.r[1] > ss3.r

        # 3-state two-asset CT model with vector lambda
        m2_3 = CTTwoAsset(; Ib=14, Ia=14, a_max=5.0, b_max=4.0, rho=0.07, sigma=2.0,
                          r_a=0.05, r_b=0.01, chi=2.0, z=[0.5, 1.0, 1.5], lambda=[0.4, 0.5, 0.4])
        s2_3 = ct_two_asset_solve(m2_3; tol=1e-5, max_iter=250, Delta=1.0)
        @test s2_3.hjb_converged
        @test size(s2_3.g) == (14, 14, 3)
        m3_cell = [s2_3.g[i, j, k] * s2_3.bdelta[i] * s2_3.adelta[j]
                   for i in 1:14, j in 1:14, k in 1:3]
        @test sum(m3_cell) ≈ 1.0 atol=1e-8
        @test maximum(abs, transpose(s2_3.gen) * vec(m3_cell)) < 1e-6
    end

    # =========================================================================
    # #1077: DCEGM stationary assets, measured labor, finite-horizon RI, MIT, UE
    # =========================================================================
    @testset "#1077: DCEGM stationary assets integrates choice probabilities" begin
        # Reversible 2-option infinite-horizon problem where option 1 vs option 2 have
        # very different policies, exposing the lagged-od vs current-choice-probability bug.
        ip1 = IncomeProcess{Float64}(ones(1, 1), [1.0], [1.0], :trivial)
        u = DCEGMUtility(CRRAUtility{Float64}(2.0), [0.0, 0.35])
        inc = DCEGMIncome(1.8, 0.5, [1.0], 2)
        prob = DCEGMProblem(; beta=0.95, R=1.03,
                            utility=u, utility_prime=(c, d) -> c^(-2.0),
                            utility_prime_inv=(m, d) -> m^(-0.5),
                            income=inc, income_process=ip1, options=[:low, :high],
                            absorbing=[false, false],
                            asset_grid=collect(range(0.0, 15.0; length=40)),
                            n_periods=0, taste_shock_scale=0.15)
        sol = dcegm_solve(prob; max_iter=300, tol=1e-7)
        @test sol.converged

        grid_m = collect(range(0.5, 16.0; length=60))
        A_stat, ok_s = _MEM._dcegm_stationary_assets(sol, grid_m)
        @test ok_s

        # Compare against one forward step from stationary distribution
        agg = _MEM._dcegm_stationary_aggregates(sol, grid_m)
        @test agg.A ≈ A_stat rtol=1e-12
        D_cur = copy(agg.dist.dist[1, :, :, :])
        D_next = zeros(Float64, length(grid_m), 1, 2)
        vals_buf = zeros(Float64, 2)
        p_buf = zeros(Float64, 2)
        A_step, _ = _MEM._dcegm_step_dist!(D_next, sol, 1, D_cur, grid_m,
                                           prob.income_process.transition, vals_buf, p_buf)
        @test A_step ≈ A_stat rtol=1e-5
        @test maximum(abs, D_next .- D_cur) < 1e-5
    end

    @testset "#1077: Selection-adjusted labor=:measured in dcegm_steady_state" begin
        # Infinite-horizon heterogeneous-income DCEGM with non-degenerate selection
        ip_e = _MEM._unit_mean_lognormal_income(0.85, 0.25, 3)
        u = DCEGMUtility(CRRAUtility{Float64}(1.5), [0.0, 0.25])
        inc = DCEGMIncome(1.0, 0.1, ip_e.states, 2)
        prob_inf = DCEGMProblem(; beta=0.95, R=1.03,
                                utility=u, utility_prime=(c, d) -> c^(-1.5),
                                utility_prime_inv=(m, d) -> m^(-1 / 1.5),
                                income=inc, income_process=ip_e,
                                options=[:retire, :work],
                                absorbing=[false, false],
                                asset_grid=collect(range(0.0, 20.0; length=35)),
                                n_periods=0, taste_shock_scale=0.10)
        firm = DCEGMFirm(; alpha=0.36, delta=0.06, Z=1.0, L=1.0)
        eq_inf = dcegm_steady_state(prob_inf, firm; r_bounds=(-0.02, 0.05),
                                    labor=:measured, tol=1e-4, max_iter=40)
        @test eq_inf.converged
        # Verify eq_inf.L equals exact Σ μ[i, j, od] * e_j * P(work | m_i, j, od)
        L_manual = 0.0
        g_eq = eq_inf.distribution.grid
        for od in 1:2, j in 1:3, i in eachindex(g_eq)
            mass = eq_inf.distribution.dist[1, i, j, od]
            mass <= 0 && continue
            p = dcegm_choice_probabilities(eq_inf.solution, 1, od, j, g_eq[i])
            L_manual += mass * ip_e.states[j] * p[2]
        end
        @test eq_inf.L ≈ L_manual rtol=1e-10
        @test eq_inf.L > 0 && eq_inf.L < sum(ip_e.stationary_dist .* ip_e.states) + 1e-6

        # Finite-horizon selection-adjusted measured labor
        prob_fin = dcegm_retirement_model(; n_periods=5, n_a=25, sigma=0.25, n_shocks=3,
                                          taste_shock_scale=0.10, pension=0.5, wage=1.0)
        eq_fin = dcegm_steady_state(prob_fin, firm; r_bounds=(-0.02, 0.12),
                                    labor=:measured, tol=1e-4, max_iter=40)
        @test eq_fin.converged
        L_fin_manual = _MEM._dcegm_measured_labor(eq_fin.solution, eq_fin.distribution, 2, false)
        @test eq_fin.L ≈ L_fin_manual rtol=1e-12
    end

    @testset "#1077: Finite-horizon DCEGM-RI solves without crash" begin
        prob_base = dcegm_retirement_model(; n_periods=5, n_a=25, a_max=20.0,
                                           wage=2.0, pension=0.5, disutility=0.3,
                                           taste_shock_scale=0.0)
        prob_ri = DCEGMProblem(; beta=prob_base.beta, R=prob_base.R,
                               utility=prob_base.utility,
                               utility_prime=prob_base.utility_prime,
                               utility_prime_inv=prob_base.utility_prime_inv,
                               income=prob_base.income,
                               income_process=prob_base.income_process,
                               options=prob_base.options,
                               absorbing=prob_base.absorbing,
                               asset_grid=prob_base.asset_grid,
                               n_periods=5,
                               taste_shock_scale=0.0,
                               information=Shannon(; cost=0.25, units=:nats))
        sol_ri = dcegm_solve(prob_ri; max_iter=100, tol=1e-6)
        @test sol_ri.converged
        @test sol_ri.n_periods == 5
        @test size(sol_ri.uncond_probs) == (5, 2)
        for t in 1:5
            @test sum(sol_ri.uncond_probs[t, :]) ≈ 1.0 atol=1e-10
            p = dcegm_choice_probabilities(sol_ri, t, 2, 1, 5.0)
            @test sum(p) ≈ 1.0 atol=1e-10
            @test all(0.0 .<= p .<= 1.0)
        end
    end

    @testset "#1077: Genuine forward-distribution dcegm_mit (infinite & finite horizon)" begin
        # 1. Infinite-horizon DCEGM MIT transition (precautionary saving with income risk clears K^d)
        ip_e = _MEM._unit_mean_lognormal_income(0.85, 0.25, 3)
        u = DCEGMUtility(CRRAUtility{Float64}(1.5), [0.0, 0.25])
        inc = DCEGMIncome(1.0, 0.1, ip_e.states, 2)
        prob_inf = DCEGMProblem(; beta=0.95, R=1.03,
                                utility=u, utility_prime=(c, d) -> c^(-1.5),
                                utility_prime_inv=(m, d) -> m^(-1 / 1.5),
                                income=inc, income_process=ip_e, options=[:retire, :work],
                                absorbing=[false, false],
                                asset_grid=collect(range(0.0, 20.0; length=35)),
                                n_periods=0, taste_shock_scale=0.10)
        firm = DCEGMFirm(; alpha=0.36, delta=0.06, Z=1.0, L=1.0)
        eq_inf = dcegm_steady_state(prob_inf, firm; r_bounds=(-0.02, 0.05),
                                    labor=:exogenous, tol=1e-4, max_iter=50)
        @test eq_inf.converged

        # Zero-shock invariance
        Z0 = fill(firm.Z, 12)
        tr0 = dcegm_mit(eq_inf, Z0; tol=1e-5, max_iter=40)
        @test tr0.K[1] ≈ eq_inf.K rtol=1e-10
        @test maximum(abs.(tr0.K .- eq_inf.K)) < 1e-3

        # Positive TFP shock: K[1] predetermined, r[1] rises, K[t+1] tracks A[t]
        Z_sh = [firm.Z * (1.0 + 0.03 * 0.7^(t - 1)) for t in 1:15]
        tr = dcegm_mit(eq_inf, Z_sh; tol=1e-4, max_iter=60)
        @test tr.K[1] ≈ eq_inf.K rtol=1e-10
        @test tr.r[1] > eq_inf.r
        @test tr.w[1] > eq_inf.w
        @test tr.K[2] > eq_inf.K
        @test maximum(abs.(tr.K[2:end] .- tr.A[1:(end - 1)])) < 1e-3

        # 2. Finite-horizon OLG DCEGM MIT transition
        prob_olg = dcegm_retirement_model(; n_periods=6, n_a=30, a_max=40.0, beta=0.96,
                                          wage=20.0, pension=2.0, disutility=0.5,
                                          taste_shock_scale=0.10)
        firm_olg = DCEGMFirm(; alpha=0.36, delta=0.08, Z=1.0, L=1.0)
        eq_olg = dcegm_steady_state(prob_olg, firm_olg; r_bounds=(0.04, 0.16),
                                    labor=:exogenous, tol=1e-3, max_iter=40)
        @test eq_olg.converged
        tr_olg0 = dcegm_mit(eq_olg, fill(firm_olg.Z, 10); tol=1e-4, max_iter=40)
        @test tr_olg0.K[1] ≈ eq_olg.K rtol=1e-10
        @test maximum(abs.(tr_olg0.K .- eq_olg.K)) < 5e-3

        tr_olg = dcegm_mit(eq_olg, [firm_olg.Z * (1.0 + 0.03 * 0.6^(t - 1)) for t in 1:10];
                           tol=1e-4, max_iter=50)
        @test tr_olg.K[1] ≈ eq_olg.K rtol=1e-10
        @test tr_olg.r[1] > eq_olg.r
        @test maximum(abs.(tr_olg.K[2:end] .- tr_olg.A[1:(end - 1)])) < 5e-3
    end

    @testset "#1077: Upper envelope discontinuities/1-pt peaks, upper extrapolation, Anderson & sparse Λ" begin
        # 1. Endpoint discontinuity: segment 1 ends at M=2.0 with v=5.0, segment 2 spans [0,4] with v=1+0.5M
        # At M=2.0+eps, value must jump down to segment 2 (~2.0), NOT ramp linearly to M=3.0!
        M_in = [0.0, 1.0, 2.0, 0.5, 2.5, 4.0]
        c_in = [0.5, 1.0, 1.5, 0.4, 1.2, 2.0]
        v_in = [4.0, 4.5, 5.0, 1.25, 2.25, 3.0]
        Me, ce, ve, _ = _MEM._upper_envelope(M_in, c_in, v_in)
        idx_after = findfirst(m -> m > 2.0 && m < 2.1, Me)
        @test idx_after !== nothing
        @test ve[idx_after] < 2.2

        # 2. Isolated 1-point peak dominating a surrounding segment is retained
        @test _MEM._monotone_segments([1.0, 2.0, 1.5]) == [1:2]
        M_pk = [0.0, 2.0, 4.0, 2.0]
        c_pk = [0.5, 1.0, 1.5, 1.2]
        v_pk = [1.0, 2.0, 3.0, 5.0]
        Mpe, cpe, vpe, _ = _MEM._upper_envelope(M_pk, c_pk, v_pk)
        @test maximum(vpe) ≈ 5.0 atol=1e-10

        # 3. Linear/asymptotic extrapolation above Mv[end] matches finite-horizon log cake-eating MPC
        beta_ce = 0.95
        ip1 = IncomeProcess{Float64}(ones(1, 1), [1.0], [1.0], :trivial)
        prob_ce = DCEGMProblem(; beta=beta_ce, R=1.0,
                               utility=(c, d) -> c > 0 ? log(c) : -Inf,
                               utility_prime=(c, d) -> 1.0 / max(c, 1e-15),
                               utility_prime_inv=(m, d) -> 1.0 / max(m, 1e-15),
                               income=(d, j) -> 0.0, income_process=ip1,
                               options=[:only], absorbing=[false],
                               asset_grid=vcat(0.0, collect(range(0.05, 10.0; length=40))),
                               n_periods=3)
        sol_ce = dcegm_solve(prob_ce)
        @test sol_ce.converged
        m_top = sol_ce.M[1, 1, 1][end]
        c_a, v_a = dcegm_policy(sol_ce, 1, 1, 1, m_top + 2.0)
        c_b, v_b = dcegm_policy(sol_ce, 1, 1, 1, m_top + 6.0)
        mpc_exact = (1.0 - beta_ce) / (1.0 - beta_ce^3)
        @test c_b > c_a                                      # NOT flat clamped
        @test (c_b - c_a) / 4.0 ≈ mpc_exact rtol=1e-2        # exact analytical cake-eating MPC
        @test v_b > v_a                                      # value strictly increasing above top

        # 4. Infinite-horizon Anderson acceleration parity + warm-start + _dcegm_transition stochasticity
        prob_inf = dcegm_retirement_model(; n_periods=0, beta=0.95, R=1.01, wage=5.0,
                                          disutility=0.5, a_max=30.0, n_a=50, pension=1.0)
        sol_aa = dcegm_solve(prob_inf; max_iter=500, tol=1e-8, anderson_m=4)
        sol_no_aa = dcegm_solve(prob_inf; max_iter=500, tol=1e-8, anderson_m=0)
        @test sol_aa.converged && sol_no_aa.converged
        c1, v1 = dcegm_policy(sol_aa, 1, 2, 1, 8.0)
        c2, v2 = dcegm_policy(sol_no_aa, 1, 2, 1, 8.0)
        @test c1 ≈ c2 atol=1e-5
        @test v1 ≈ v2 atol=1e-5

        sol_warm = dcegm_solve(prob_inf; max_iter=50, tol=1e-7, init_sol=sol_aa)
        @test sol_warm.converged
        @test sol_warm.iterations <= 2

        Λ_inf = _MEM._dcegm_transition(sol_aa, collect(range(0.1, 30.0; length=40)))
        @test maximum(abs, vec(sum(Λ_inf; dims=1)) .- 1.0) < 1e-12
    end
end
