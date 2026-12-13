# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using LinearAlgebra
using Random
using SparseArrays
using MacroEconometricModels

const _M = MacroEconometricModels

# Reference 2n × 2n complex companion QZ (used only for parity verification in tests)
function _ref_companion_qz(f0::Matrix{Float64}, f1::Matrix{Float64},
                           fl::Matrix{Float64}, fe::Matrix{Float64};
                           div::Float64=1.0 + 1e-8)
    n = size(f0, 1)
    Z0 = zeros(n, n)
    In = Matrix{Float64}(I, n, n)
    L = [Z0 In; -f1 -f0]
    M = [In Z0; Z0 fl]
    F = schur(complex(L), complex(M))
    stable = BitVector(abs.(F.values) .< div)
    nstab = count(stable)
    G = zeros(n, n)
    if nstab >= n
        Fo = ordschur(F, stable)
        Zt = Fo.Z[1:n, 1:n]
        Zb = Fo.Z[(n + 1):(2n), 1:n]
        if rank(Zt) == n
            G = real((Zt' \ Zb')')
        end
    end
    impact = -((f0 + fl * G) \ fe)
    return (G=G, impact=impact, n_stable=nstab)
end

@testset "DSGE Solver Performance & Dulmage-Mendelsohn Steady State (#1051-#1055)" begin

    # =========================================================================
    # #1055 — sparse_klein preconditioning & fast-fail anti-hang
    # =========================================================================
    @testset "Issue #1055: sparse_klein preconditioning & fast-fail anti-hang" begin
        # 1. Synthetic large sparse system with unit roots, deep lags, leads, and static rows
        n = 420
        f0 = Matrix{Float64}(I, n, n)
        f1 = zeros(Float64, n, n)
        fl = zeros(Float64, n, n)
        fe = zeros(Float64, n, 3)
        for i in 1:4
            f1[i, i] = -1.0                  # unit roots
            fe[i, mod1(i, 3)] = -0.1
        end
        for i in 5:100
            f1[i, i] = -0.70
            f1[i, max(1, i - 10)] = -0.02
            fl[i, min(n, i + 6)] = -0.15
            f0[i, mod1(i + 1, n)] = 0.05
        end
        for i in 101:280
            f1[i, i - 1] = -0.5              # deep auxiliary lag chain
        end
        for i in 281:n
            f0[i, i - 100] = -0.4            # static identities
            f0[i, mod1(i - 200, n)] = 0.25
        end

        # Post-elimination dynamic pencil size is n_d + n_fwd = 280 + 96 = 376 < 600,
        # so sparse=:auto routes straight to the fast reduced real QZ core (#1083).
        @test !_M._should_use_sparse_klein(f0, f1, fl)

        t0 = time()
        G_sp, sp_info = _M._newton_solvent(f0, f1, fl; div=1.0 + 1e-8)
        elapsed_sp = time() - t0
        @test elapsed_sp < 5.0               # must never hang (>300s regression)

        # Both :auto and sparse=true must match sparse=false cleanly
        t1 = time()
        r_auto = _M._solve_qz_quadratic(f0, f1, fl, fe; sparse=:auto, cluster_tol=1e-12)
        elapsed_auto = time() - t1
        @test elapsed_auto < 10.0
        @test r_auto.sparse === nothing

        r_dense = _M._solve_qz_quadratic(f0, f1, fl, fe; sparse=false, cluster_tol=1e-12)
        @test r_auto.eu == r_dense.eu
        @test r_auto.G ≈ r_dense.G atol = 1e-8
        @test r_auto.impact ≈ r_dense.impact atol = 1e-8
        @test r_auto.residual < 1e-8

        # Medium sparse model forced onto sparse=true (112 vars, unit roots + lags + leads)
        nq = 112
        q0 = Matrix{Float64}(I, nq, nq)
        q1 = zeros(Float64, nq, nq)
        ql = zeros(Float64, nq, nq)
        qe = zeros(Float64, nq, 2)
        q1[1, 1] = -1.0; qe[1, 1] = -0.05
        q1[2, 2] = -1.0; qe[2, 2] = -0.05
        for i in 3:40
            q1[i, i] = -0.92
            ql[i, min(nq, i + 4)] = -0.45
            q0[i, mod1(i + 2, nq)] = 0.2
        end
        for i in 41:80
            q1[i, i - 1] = -1.0
        end
        for i in 81:nq
            q0[i, i - 40] = -0.5
        end
        tq = time()
        rq_sp = _M._solve_qz_quadratic(q0, q1, ql, qe; sparse=true, cluster_tol=1e-12)
        @test (time() - tq) < 5.0
        rq_dn = _M._solve_qz_quadratic(q0, q1, ql, qe; sparse=false, cluster_tol=1e-12)
        @test rq_sp.eu == rq_dn.eu
        @test rq_sp.G ≈ rq_dn.G atol = 1e-8
        @test rq_sp.impact ≈ rq_dn.impact atol = 1e-8

        # Purely backward (1 direct solve) & purely forward (0 iterations) fast paths
        nb = 25
        b0 = Matrix{Float64}(I, nb, nb)
        b1 = -0.8 * Matrix{Float64}(I, nb, nb)
        bl = zeros(nb, nb)
        Gb, infob = _M._newton_solvent(b0, b1, bl)
        @test infob.ok && infob.reason == :converged && infob.iterations == 1
        @test Gb ≈ 0.8 * Matrix{Float64}(I, nb, nb) atol = 1e-12

        Gf, infof = _M._newton_solvent(b0, zeros(nb, nb), -0.5 * Matrix{Float64}(I, nb, nb))
        @test infof.ok && infof.reason == :converged && infof.iterations == 0
        @test iszero(Gf)
    end

    # =========================================================================
    # #1054 — QZ certification skips unconditional UC loop
    # =========================================================================
    @testset "Issue #1054: QZ certification skips unconditional UC loop" begin
        # Determinate NK model with persistent shocks
        econ_nk = @model DMPerfNK1054 begin
            @parameters β = 0.99 κ = 0.15 σ = 1.0 ϕ_π = 1.5 ϕ_y = 0.125 ρ_a = 0.99 ρ_v = 0.5
            @variables y π i a v
            @shocks ε_a ε_v
            @equations begin
                y[t] = y[t+1] - (1 / σ) * (i[t] - π[t+1]) + a[t]
                π[t] = β * π[t+1] + κ * y[t]
                i[t] = ϕ_π * π[t] + ϕ_y * y[t] + v[t]
                a[t] = ρ_a * a[t-1] + ε_a[t]
                v[t] = ρ_v * v[t-1] + ε_v[t]
            end
        end
        sol_g = solve(econ_nk; method=:gensys)
        sol_k = solve(econ_nk; method=:klein)
        sol_b = solve(econ_nk; method=:blanchard_kahn)
        @test is_determined(sol_g)
        @test sol_g.G1 ≈ sol_k.G1 atol = 1e-11
        @test sol_g.G1 ≈ sol_b.G1 atol = 1e-11
        @test sol_g.impact ≈ sol_k.impact atol = 1e-11
        @test sol_g.eu == sol_k.eu == sol_b.eu == [1, 1]

        # Indeterminate model (ϕ_π = 0.8 < 1): must not stall in 10,000-iter UC loop
        econ_indet = @model DMPerfNKIndet1054 begin
            @parameters β = 0.99 κ = 0.15 σ = 1.0 ϕ_π = 0.8 ϕ_y = 0.0 ρ_a = 0.95
            @variables y π i a
            @shocks ε_a
            @equations begin
                y[t] = y[t+1] - (1 / σ) * (i[t] - π[t+1]) + a[t]
                π[t] = β * π[t+1] + κ * y[t]
                i[t] = ϕ_π * π[t] + ϕ_y * y[t]
                a[t] = ρ_a * a[t-1] + ε_a[t]
            end
        end
        t_ind = time()
        sol_ind = solve(econ_indet; method=:gensys)
        @test (time() - t_ind) < 2.0
        @test sol_ind.eu == [1, 0]
        @test !is_determined(sol_ind)

        # Perturbation solver: :gensys and :blanchard_kahn first-order paths agree identically
        econ_rbc = @model DMPerfRBC1054 begin
            @parameters β = 0.99 α = 0.36 δ = 0.025 ρ = 0.95 σ_z = 0.01
            @variables c k y z
            @shocks ε ~ Normal(0, σ_z)
            @equations begin
                c[t]^(-1) = β * c[t+1]^(-1) * (α * exp(z[t+1]) * k[t]^(α - 1) + 1 - δ)
                y[t] = exp(z[t]) * k[t-1]^α
                k[t] = (1 - δ) * k[t-1] + y[t] - c[t]
                z[t] = ρ * z[t-1] + ε[t]
            end
        end
        spec_rbc = _M._economy_to_compiled_spec(econ_rbc)
        p_g = _M.perturbation_solver(spec_rbc; order=2, method=:gensys)
        p_b = _M.perturbation_solver(spec_rbc; order=2, method=:blanchard_kahn)
        @test p_g.hx ≈ p_b.hx atol = 1e-11
        @test p_g.gx ≈ p_b.gx atol = 1e-11
        @test p_g.hxx ≈ p_b.hxx atol = 1e-11
        @test p_g.gxx ≈ p_b.gxx atol = 1e-11
    end

    # =========================================================================
    # #1052 — Compiled sparse-colored linearization & PartitionedLikelihood
    # =========================================================================
    @testset "Issue #1052: compiled sparse-colored linearization & PartitionedLikelihood" begin
        # Correlated shocks + derived parameter + nonlinear equations
        econ_corr = @model DMPerfCorr1052 begin
            @parameters begin
                β = 0.99
                α = 0.36
                δ = 0.025
                ρ_a = 0.90
                ρ_g = 0.80
                σ_a = 0.01
                σ_g = 0.02
                r_ss := 1 / β - 1 + δ
            end
            @variables c k y a g
            @shocks begin
                ε_a ~ Normal(0, σ_a)
                ε_g ~ Normal(0, σ_g)
                corr(ε_a, ε_g) = 0.35
            end
            @equations begin
                c[t]^(-1) = β * c[t+1]^(-1) * (α * exp(a[t+1]) * k[t]^(α - 1) + 1 - δ)
                y[t] = exp(a[t]) * k[t-1]^α
                k[t] = (1 - δ) * k[t-1] + y[t] - c[t] - g[t]
                a[t] = ρ_a * a[t-1] + ε_a[t]
                g[t] = 0.1 + ρ_g * (g[t-1] - 0.1) + ε_g[t]
            end
        end
        spec_fast = _M._economy_to_compiled_spec(econ_corr)
        @test spec_fast.compiled !== nothing
        spec_slow = _M._copy_compiled_spec(spec_fast; compiled=nothing)
        @test spec_slow.compiled === nothing

        ld_fast, fl_fast = _M._linearize_with_lead(spec_fast)
        ld_slow, fl_slow = _M._linearize_with_lead(spec_slow)
        @test ld_fast.Gamma0 ≈ ld_slow.Gamma0 atol = 1e-12
        @test ld_fast.Gamma1 ≈ ld_slow.Gamma1 atol = 1e-12
        @test ld_fast.Psi ≈ ld_slow.Psi atol = 1e-12
        @test ld_fast.Pi ≈ ld_slow.Pi atol = 1e-12
        @test ld_fast.C ≈ ld_slow.C atol = 1e-12
        @test fl_fast ≈ fl_slow atol = 1e-12

        # Standalone _dsge_jacobian and _dsge_jacobian_shocks parity
        y_ss = spec_fast.steady_state
        for w in (:current, :lag, :lead)
            @test _M._dsge_jacobian(spec_fast, y_ss, w) ≈ _M._dsge_jacobian(spec_slow, y_ss, w) atol = 1e-12
        end
        @test _M._dsge_jacobian_shocks(spec_fast, y_ss) ≈ _M._dsge_jacobian_shocks(spec_slow, y_ss) atol = 1e-12

        # Linear model with nonzero constant intercept C
        econ_lin_c = @model DMPerfLinC1052 linear=true begin
            @parameters ρ = 0.8 c0 = 0.25 σ = 0.02
            @variables y
            @shocks ε ~ Normal(0, σ)
            @equations begin
                y[t] = c0 + ρ * y[t-1] + ε[t]
            end
        end
        sp_lc = _M._economy_to_compiled_spec(econ_lin_c)
        sp_lc_slow = _M._copy_compiled_spec(sp_lc; compiled=nothing)
        ld_lc1, _ = _M._linearize_with_lead(sp_lc)
        ld_lc2, _ = _M._linearize_with_lead(sp_lc_slow)
        @test ld_lc1.C ≈ ld_lc2.C atol = 1e-12
        @test ld_lc1.C[1] ≈ 0.25 atol = 1e-12

        # _copy_compiled_spec invalidates `compiled` whenever equations/residual_fns change
        sp_mod = _M._copy_compiled_spec(spec_fast; residual_fns=copy(spec_fast.residual_fns))
        @test sp_mod.compiled === nothing

        # PartitionedLikelihood shock-only cache-hit parity (unit_imp = sol.impact / L_eps)
        econ_est = @model DMPerfEst1052 begin
            @parameters ρ = 0.80 σ_e = 0.02
            @variables y
            @shocks ε ~ Normal(0, σ_e)
            @equations begin
                y[t] = ρ * y[t-1] + ε[t]
            end
        end
        obs_est = @observe DMPerfObs1052 begin
            @parameters sigma_me = 0.005
            y_obs[t] ~ y[t] + Normal(0, sigma_me)
        end
        rng = Random.Xoshiro(1052)
        T_obs = 40
        y_sim = zeros(T_obs)
        for t in 2:T_obs
            y_sim[t] = 0.8 * y_sim[t - 1] + 0.02 * randn(rng)
        end
        tsd_est = TimeSeriesData(reshape(y_sim, T_obs, 1); varnames=["y_obs"])
        pr_est = @priors begin
            ρ ~ BetaMS(0.75, 0.1)
            σ_e ~ InvGamma1MS(0.02, 0.02)
            sigma_me ~ InvGamma1MS(0.005, 0.005)
        end
        prob = EstimationProblem(econ_est, obs_est, tsd_est; priors=pr_est)
        pl = PartitionedLikelihood(prob)

        # Draw 1: full solve
        ll1 = pl([0.75, 0.02, 0.005])
        @test isfinite(ll1)
        @test pl.dyn_solves[] == 1

        # Draw 2: change ONLY σ_e -> zero extra RE or SS solves, exact match vs fresh PL
        ll2 = pl([0.75, 0.035, 0.005])
        @test pl.dyn_solves[] == 1
        @test pl.ss_solves[] == 1
        pl_fresh = PartitionedLikelihood(prob)
        ll2_ref = pl_fresh([0.75, 0.035, 0.005])
        @test ll2 ≈ ll2_ref atol = 1e-10
    end

    # =========================================================================
    # #1053 — Static elimination, single real QZ, and compressed perturbation
    # =========================================================================
    @testset "Issue #1053: static elimination, single real QZ, and compressed perturbation" begin
        # 1. Mixed system with 60% static variables (n=60 -> 36 static, 24 dynamic)
        rng = Random.Xoshiro(1053)
        n_d = 24
        n_s = 36
        n = n_d + n_s
        f0 = zeros(n, n); f1 = zeros(n, n); fl = zeros(n, n); fe = zeros(n, 3)
        # Dynamic block: 12 backward states + 12 forward-looking controls
        for i in 1:12
            ki, pi = i, 12 + i
            f0[ki, ki] = 1.0; f1[ki, ki] = -0.85; f0[ki, pi] = 0.12
            f0[pi, pi] = 1.0; fl[pi, pi] = -0.92; f1[pi, ki] = -0.25
            nb = mod1(i + 1, 12)
            f1[ki, nb] = -0.04
            fl[pi, 12 + nb] = -0.02
            fe[ki, mod1(i, 3)] = -0.2
        end
        # Static block: 36 contemporaneous identities depending on dynamic + other static vars
        for s in 1:n_s
            idx = n_d + s
            f0[idx, idx] = 1.0
            f0[idx, mod1(s, n_d)] = -0.6
            f0[idx, mod1(s + 5, n_d)] = 0.3
            if s > 1
                f0[idx, idx - 1] = -0.15
            end
            fe[idx, mod1(s, 3)] = 0.05
        end
        # Couple static variables back into dynamic equations to test full Schur complement
        for i in 1:12
            f0[i, n_d + i] = 0.08
            f0[12 + i, n_d + 12 + i] = -0.05
        end
        # Randomly permute variable and equation order so static vars are interleaved
        perm_v = randperm(rng, n)
        perm_e = randperm(rng, n)
        f0p = f0[perm_e, perm_v]
        f1p = f1[perm_e, perm_v]
        flp = fl[perm_e, perm_v]
        fep = fe[perm_e, :]

        r_new = _M._solve_qz_quadratic(f0p, f1p, flp, fep; sparse=false)
        r_ref = _ref_companion_qz(f0p, f1p, flp, fep)
        @test r_new.eu == [1, 1]
        @test r_new.n_stable == n
        @test r_new.residual < 1e-11
        @test r_new.G ≈ r_ref.G atol = 1e-10
        @test r_new.impact ≈ r_ref.impact atol = 1e-10

        # 2. Purely static model (n_d == 0)
        fs0 = [2.0 -0.5 0.0; 0.3 1.5 -0.2; 0.0 0.4 1.2]
        fse = [1.0 0.0; 0.0 1.0; 0.5 -0.5]
        r_stat = _M._solve_qz_quadratic(fs0, zeros(3, 3), zeros(3, 3), fse; sparse=false)
        @test r_stat.eu == [1, 1]
        @test r_stat.n_stable == 3
        @test iszero(r_stat.G)
        @test r_stat.impact ≈ -(fs0 \ fse) atol = 1e-13

        # 3. Rank-deficient static column block gracefully bypasses static elimination
        fs_sing = [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.0]
        f1_sing = [0.0 0.0 -0.8; 0.0 0.0 0.0; 0.0 0.0 1.0]
        fl_sing = zeros(3, 3)
        fe_sing = reshape([0.0, 0.0, -1.0], 3, 1)
        r_sing = _M._solve_qz_quadratic(fs_sing, f1_sing, fl_sing, fe_sing; sparse=false)
        @test isfinite(r_sing.residual)

        # 4. Symmetric _kamenik_sylvester parity vs non-symmetric for d=2 and d=3 + factor reuse
        A_s = [1.0 0.2 -0.1; -0.15 1.2 0.3; 0.05 -0.2 0.9]
        B_s = [0.0 -0.4 0.1; 0.0 0.0 -0.5; 0.0 0.1 0.0]
        C_s = [0.7 0.15 0.0; -0.1 0.6 0.1; 0.05 0.0 0.5]  # complex conjugate pair + real root
        fac_s = _M._kamenik_factors(A_s, B_s, C_s)
        @test fac_s !== nothing

        # Build symmetric D2 (3 × 9) and D3 (3 × 27)
        D2 = zeros(3, 9)
        for p in 1:3, q in p:3
            v = randn(rng, 3)
            D2[:, (p - 1) * 3 + q] = v
            D2[:, (q - 1) * 3 + p] = v
        end
        X2_full, i2_full = _M._kamenik_sylvester(A_s, B_s, C_s, D2, 2; symmetric=false)
        X2_sym, i2_sym = _M._kamenik_sylvester(A_s, B_s, C_s, D2, 2; factors=fac_s, symmetric=true)
        @test i2_full.ok && i2_sym.ok
        @test X2_sym ≈ X2_full atol = 1e-12

        D3 = zeros(3, 27)
        c3(a, b, c) = ((a - 1) * 3 + (b - 1)) * 3 + c
        for p in 1:3, q in p:3, r in q:3
            v = randn(rng, 3)
            for (a, b, c) in ((p, q, r), (p, r, q), (q, p, r), (q, r, p), (r, p, q), (r, q, p))
                D3[:, c3(a, b, c)] = v
            end
        end
        X3_full, i3_full = _M._kamenik_sylvester(A_s, B_s, C_s, D3, 3; symmetric=false)
        X3_sym, i3_sym = _M._kamenik_sylvester(A_s, B_s, C_s, D3, 3; factors=fac_s, symmetric=true)
        @test i3_full.ok && i3_sym.ok
        @test X3_sym ≈ X3_full atol = 1e-12

        # 5. Multi-shock nonlinear Order-2 and Order-3 perturbation parity vs :dense
        econ_p3 = @model DMPerfPert1053 begin
            @parameters β = 0.99 α = 0.36 δ = 0.025 ρ_a = 0.92 ρ_g = 0.85 σ_a = 0.01 σ_g = 0.01
            @variables c k y a g
            @shocks begin
                ε_a ~ Normal(0, σ_a)
                ε_g ~ Normal(0, σ_g)
            end
            @equations begin
                c[t]^(-2) = β * c[t+1]^(-2) * (α * exp(a[t+1]) * k[t]^(α - 1) + 1 - δ)
                y[t] = exp(a[t]) * k[t-1]^α
                k[t] = (1 - δ) * k[t-1] + y[t] - c[t] - 0.1 * exp(g[t])
                a[t] = ρ_a * a[t-1] + ε_a[t]
                g[t] = ρ_g * g[t-1] + ε_g[t]
            end
        end
        sp_p3 = _M._economy_to_compiled_spec(econ_p3)
        p3_auto = _M.perturbation_solver(sp_p3; order=3, sylvester_method=:auto)
        p3_dense = _M.perturbation_solver(sp_p3; order=3, sylvester_method=:dense)
        @test p3_auto.gxx ≈ p3_dense.gxx atol = 1e-11
        @test p3_auto.hxx ≈ p3_dense.hxx atol = 1e-11
        @test p3_auto.gσσ ≈ p3_dense.gσσ atol = 1e-11
        @test p3_auto.hσσ ≈ p3_dense.hσσ atol = 1e-11
        @test p3_auto.gxxx ≈ p3_dense.gxxx atol = 1e-10
        @test p3_auto.hxxx ≈ p3_dense.hxxx atol = 1e-10
        @test p3_auto.gσσx ≈ p3_dense.gσσx atol = 1e-10
        @test p3_auto.hσσx ≈ p3_dense.hσσx atol = 1e-10
        @test p3_auto.gσσσ ≈ p3_dense.gσσσ atol = 1e-10
        @test p3_auto.hσσσ ≈ p3_dense.hσσσ atol = 1e-10
    end

    # =========================================================================
    # #1051 — Dulmage-Mendelsohn block-triangular steady_state
    # =========================================================================
    @testset "Issue #1051: Dulmage-Mendelsohn block-triangular steady_state" begin
        # 1. Nonlinear NK-RBC with Euler ratio cancellation, investment adjustment cost
        #    cancellation, (1 - L)^(-η) labor supply, NO @steady_state and NO initial_guess!
        econ_dm = @model DMPerfNKRBC1051 begin
            @parameters begin
                β = 0.99
                α = 0.36
                δ = 0.025
                σ_c = 1.5
                η = 2.0
                χ = 2.5
                ϕ_I = 4.0
                ε_p = 6.0
                π_bar = 1.005
                ρ_a = 0.95
            end
            @variables C K I_inv L Y W R_k R Π q mc A
            @shocks ε_a ~ Normal(0, 0.01)
            @equations begin
                # Euler equation with C[t+1]/C[t] cancellation -> solves R directly in 1×1!
                1 = β * (C[t+1] / C[t])^(-σ_c) * R[t] / Π[t+1]
                # Taylor-like inflation anchor in steady state
                Π[t] = π_bar * (R[t] / (π_bar / β))^0.0
                # Tobin's q with adjustment cost cancellation -> q = 1, R_k = 1/β - 1 + δ
                q[t] = 1 + ϕ_I * (I_inv[t] / I_inv[t-1] - 1) * (I_inv[t] / I_inv[t-1]) -
                       β * (C[t+1] / C[t])^(-σ_c) * ϕ_I * (I_inv[t+1] / I_inv[t] - 1) * (I_inv[t+1] / I_inv[t])^2
                q[t] = β * (C[t+1] / C[t])^(-σ_c) * (R_k[t+1] + (1 - δ) * q[t+1])
                # Marginal cost from price markup
                mc[t] = (ε_p - 1) / ε_p
                # Factor prices
                R_k[t] = mc[t] * α * Y[t] / K[t-1]
                W[t] = mc[t] * (1 - α) * Y[t] / L[t]
                # Production & resource constraint
                Y[t] = A[t] * K[t-1]^α * L[t]^(1 - α)
                K[t] = (1 - δ) * K[t-1] + I_inv[t]
                Y[t] = C[t] + I_inv[t]
                # Labor supply with (1 - L)^(-η) domain boundary L ∈ (0, 1)
                χ * (1 - L[t])^(-η) = W[t] * C[t]^(-σ_c)
                # TFP AR(1)
                log(A[t]) = ρ_a * log(A[t-1]) + ε_a[t]
            end
        end

        ce_dm = _M._ensure_compiled(econ_dm)
        S_eff = _M._ss_effective_incidence(ce_dm, zeros(1), Float64.(ce_dm.param_values))
        pairs = _M._dm_scc_pairs(S_eff)
        # Cancellation pruning decomposes the 12-var model into 6 scalar SCCs + 1 coupled 6-var core
        @test length(pairs) >= 6
        @test maximum(p -> length(p[1]), pairs) <= 6

        ss_dm = steady_state(econ_dm)
        @test ss_dm.converged
        @test ss_dm.residual_norm < 1e-10

        # Verify against exact analytical steady state
        β = 0.99; α = 0.36; δ = 0.025; σ_c = 1.5; η = 2.0; χ = 2.5; ε_p = 6.0; π_bar = 1.005
        mc_a = (ε_p - 1) / ε_p
        R_k_a = 1 / β - 1 + δ
        R_a = π_bar / β
        KL_a = (mc_a * α / R_k_a)^(1 / (1 - α))
        W_a = mc_a * (1 - α) * KL_a^α
        CY_ratio = 1 - δ * KL_a^(1 - α)
        CL_a = CY_ratio * KL_a^α

        idx = ce_dm.endog_index
        @test ss_dm.values[idx[:Π]] ≈ π_bar atol = 1e-10
        @test ss_dm.values[idx[:R]] ≈ R_a atol = 1e-10
        @test ss_dm.values[idx[:q]] ≈ 1.0 atol = 1e-10
        @test ss_dm.values[idx[:R_k]] ≈ R_k_a atol = 1e-10
        @test ss_dm.values[idx[:mc]] ≈ mc_a atol = 1e-10
        @test ss_dm.values[idx[:A]] ≈ 1.0 atol = 1e-10
        @test 0.0 < ss_dm.values[idx[:L]] < 1.0
        @test ss_dm.values[idx[:K]] / ss_dm.values[idx[:L]] ≈ KL_a atol = 1e-9
        @test ss_dm.values[idx[:W]] ≈ W_a atol = 1e-9
        @test ss_dm.values[idx[:C]] / ss_dm.values[idx[:L]] ≈ CL_a atol = 1e-9
        @test χ * (1 - ss_dm.values[idx[:L]])^(-η) ≈ W_a * ss_dm.values[idx[:C]]^(-σ_c) atol = 1e-10

        # 2. Mixed positive + zero/negative steady-state variables (no @steady_state)
        econ_mixed = @model DMPerfMixedSign1051 begin
            @parameters β = 0.99 α = 0.33 δ = 0.025 ρ_b = 0.5 b_bar = -0.2
            @variables C K Y B gap
            @shocks ε
            @equations begin
                C[t]^(-1) = β * C[t+1]^(-1) * (α * K[t]^(α - 1) + 1 - δ)
                Y[t] = K[t-1]^α
                K[t] = (1 - δ) * K[t-1] + Y[t] - C[t]
                B[t] = (1 - ρ_b) * b_bar + ρ_b * B[t-1] + ε[t]
                gap[t] = 0.5 * gap[t-1] + (B[t] - b_bar)
            end
        end
        ss_mix = steady_state(econ_mixed)
        @test ss_mix.converged
        @test ss_mix.residual_norm < 1e-10
        idx_m = _M._ensure_compiled(econ_mixed).endog_index
        @test ss_mix.values[idx_m[:B]] ≈ -0.2 atol = 1e-10
        @test ss_mix.values[idx_m[:gap]] ≈ 0.0 atol = 1e-10
        @test ss_mix.values[idx_m[:K]] > 0.0 && ss_mix.values[idx_m[:C]] > 0.0

        # 3. Large 200-variable affine model WITHOUT linear=true, NO @steady_state, NO initial_guess
        N_aff = 200
        vsyms = [Symbol("x_", i) for i in 1:N_aff]
        vars_ir = [_M.VariableDecl(v; scale=:level) for v in vsyms]
        params_ir = [_M.ParameterDecl(:ρ, 0.85)]
        shocks_ir = [_M.ShockDecl(:ε; std=0.01)]
        eqs_ir = _M.EquationIR[]
        p_rho = _M.sym_param(:ρ)
        for i in 1:N_aff
            vi_t = _M.sym_var(vsyms[i], 0)
            vi_l = _M.sym_var(vsyms[i], -1)
            rhs = _M.sym_call(:+, _M.sym_call(:*, p_rho, vi_l), _M.sym_const(0.15 * i))
            if i > 1
                rhs = _M.sym_call(:+, rhs, _M.sym_call(:*, _M.sym_const(0.05), _M.sym_var(vsyms[i - 1], 0)))
            end
            if i == 1
                rhs = _M.sym_call(:+, rhs, _M.sym_shock(:ε, 0))
            end
            push!(eqs_ir, _M.EquationIR(Symbol("eq_", i), vi_t, rhs; defines=vsyms[i]))
        end
        blk_ir = _M.BlockIR(:DMPerfAff200;
                            parameters=params_ir,
                            variables=vars_ir,
                            shocks=shocks_ir,
                            equations=eqs_ir)
        ir_aff = _M.EconomyIR(:DMPerfAff200;
                              blocks=_M.BlockIR[blk_ir],
                              parameters=params_ir,
                              variables=vars_ir,
                              shocks=shocks_ir)   # deliberately NOT linear=true!
        econ_aff = _M.Economy(:DMPerfAff200, (_M.EquationBlock(blk_ir),), ir_aff, nothing)

        t_aff = time()
        ss_aff = steady_state(econ_aff)
        elapsed_aff = time() - t_aff
        @test ss_aff.converged
        @test ss_aff.residual_norm < 1e-10
        @test elapsed_aff < 2.0              # 1-step sparse LU solve, not dense 200×200 Dogleg!

        # Verify exact recurrence: 0.15 * x_i - 0.05 * x_{i-1} = 0.15 * i
        x_expected = zeros(N_aff)
        x_expected[1] = 1.0
        for i in 2:N_aff
            x_expected[i] = i + (0.05 / 0.15) * x_expected[i - 1]
        end
        @test ss_aff.values ≈ x_expected rtol = 1e-10
    end

    # =========================================================================
    # #1083 — post-elimination sparse=:auto pencil gating
    # =========================================================================
    @testset "Issue #1083: sparse=:auto gates on post-elimination dynamic pencil size" begin
        # FRB/US-like dimensions (n = 428, 316 lagged dynamic, 20 leads, 112 static)
        # have n_d + n_fwd = 336 < 600 and must skip _newton_solvent under sparse=:auto.
        n_frb = 428
        f0_f = Matrix{Float64}(I, n_frb, n_frb)
        f1_f = zeros(Float64, n_frb, n_frb)
        fl_f = zeros(Float64, n_frb, n_frb)
        fe_f = zeros(Float64, n_frb, 2)
        for i in 1:316
            f1_f[i, i] = -0.75
        end
        for i in 1:20
            fl_f[i, i] = -0.15
            fe_f[i, mod1(i, 2)] = -0.1
        end
        for i in 317:n_frb
            f0_f[i, i - 200] = -0.5
        end
        n_d_f, n_fwd_f = _M._dynamic_pencil_dim(f1_f, fl_f)
        @test n_d_f == 316
        @test n_fwd_f == 20
        @test !_M._should_use_sparse_klein(f0_f, f1_f, fl_f)
        res_auto = _M._solve_qz_quadratic(f0_f, f1_f, fl_f, fe_f; sparse=:auto)
        res_dense = _M._solve_qz_quadratic(f0_f, f1_f, fl_f, fe_f; sparse=false)
        @test res_auto.sparse === nothing
        @test res_auto.eu == [1, 1]
        @test res_auto.G == res_dense.G

        # Truly large sparse dynamic pencil (n_d = 420, n_fwd = 200 -> 620 >= 600) activates :auto.
        n_big = 420
        f0_b = Matrix{Float64}(I, n_big, n_big)
        f1_b = zeros(Float64, n_big, n_big)
        fl_b = zeros(Float64, n_big, n_big)
        for i in 1:n_big
            f1_b[i, i] = -0.7
        end
        for i in 1:200
            fl_b[i, i] = -0.1
        end
        @test _M._dynamic_pencil_dim(f1_b, fl_b) == (420, 200)
        @test _M._should_use_sparse_klein(f0_b, f1_b, fl_b)
    end

    # =========================================================================
    # #1084 — scale-relative QZ residual certification in gensys & perturbation
    # =========================================================================
    @testset "Issue #1084: scale-relative QZ residual avoids spurious UC fallback on large Jacobians" begin
        # Multiply structural equations by 1e9 so ‖f_0‖∞ ≈ 1e9 and absolute QZ residual
        # exceeds unscaled 1e-8 (while relative residual stays ~1e-15). Both solve(:gensys)
        # and perturbation_solver(order=2) must certify QZ directly with zero UC fallback.
        big_nk = @model ScaledNK1084 begin
            @parameters begin
                S = 1.0e9
                β = 0.99
                κ = 0.15
                φ_π = 1.5
                φ_y = 0.25
                ρ_a = 0.8
                σ_a = 0.01
            end
            @variables y, pi, r, a
            @shocks eps_a ~ Normal(0, σ_a)
            @equations begin
                S * (y[t] - (𝔼[y[t + 1]] - (r[t] - 𝔼[pi[t + 1]]) + a[t])) = 0.0
                S * (pi[t] - (β * 𝔼[pi[t + 1]] + κ * y[t])) = 0.0
                S * (r[t] - (φ_π * pi[t] + φ_y * y[t])) = 0.0
                S * (a[t] - (ρ_a * a[t - 1] + eps_a[t])) = 0.0
            end
            @steady_state begin
                y = 0.0; pi = 0.0; r = 0.0; a = 0.0
            end
        end
        ss_bnk = steady_state(big_nk)
        sol_g = solve(big_nk; ss=ss_bnk, method=:gensys)
        sol_k = solve(big_nk; ss=ss_bnk, method=:klein)
        @test sol_g.eu == [1, 1]
        @test sol_g.G1 ≈ sol_k.G1 atol=1e-10
        @test sol_g.impact ≈ sol_k.impact atol=1e-10

        # Verify zero UC fallback allocations (< 2 MB hot)
        t_g = @timed solve(big_nk; ss=ss_bnk, method=:gensys)
        @test t_g.bytes < 2_000_000

        # Also verify perturbation_solver(order=2) certifies QZ directly
        p2 = solve(big_nk, Perturbation(; order=2); ss=ss_bnk)
        @test p2.eu == [1, 1]
        @test all(isfinite, p2.hx) && all(isfinite, p2.gx)
    end

    # =========================================================================
    # #1085 — skip 10,000-iter UC on indeterminate equilibria & eu-only determinacy_region
    # =========================================================================
    @testset "Issue #1085: indeterminate gensys UC skip & determinacy_region fast path" begin
        nk85 = @model NKIndet1085 begin
            @parameters begin
                β = 0.99; σ_c = 1.0; κ = 0.3; φ_π = 0.5; φ_y = 0.0; ρ_d = 0.8; σ_d = 0.01
            end
            @variables y, π, R, d
            @shocks ε_d ~ Normal(0, σ_d)
            @equations begin
                y[t] = 𝔼[y[t + 1]] - (1 / σ_c) * (R[t] - 𝔼[π[t + 1]]) + d[t]
                R[t] = φ_π * π[t] + φ_y * y[t]
                π[t] = β * 𝔼[π[t + 1]] + κ * y[t]
                d[t] = ρ_d * d[t - 1] + ε_d[t]
            end
            @steady_state begin y = 0.0; π = 0.0; R = 0.0; d = 0.0 end
        end
        ss_ind = steady_state(nk85)
        sol_w = solve(nk85; ss=ss_ind, method=:gensys)
        @test sol_w.eu == [1, 0]
        @test !is_determined(sol_w)
        t_ind = @timed solve(nk85; ss=ss_ind, method=:gensys)
        @test t_ind.value.eu == [1, 0]
        @test t_ind.bytes < 2_000_000

        g1 = range(0.4, 2.0; length=7)
        g2 = range(0.0, 1.0; length=5)
        dm_g = determinacy_region(nk85; ss=ss_ind, params=(:φ_π, :φ_y), grids=(g1, g2), method=:gensys)
        dm_k = determinacy_region(nk85; ss=ss_ind, params=(:φ_π, :φ_y), grids=(g1, g2), method=:klein)
        dm_b = determinacy_region(nk85; ss=ss_ind, params=(:φ_π, :φ_y), grids=(g1, g2), method=:blanchard_kahn)
        @test dm_g.verdict == dm_k.verdict == dm_b.verdict
        @test dm_g.eu == dm_k.eu == dm_b.eu
        for (i, pp) in enumerate(g1), (j, py) in enumerate(g2)
            sol_pt = solve(update_params(nk85, :φ_π => pp, :φ_y => py); method=:gensys)
            @test dm_g.eu[i, j, :] == sol_pt.eu
        end

        sw = Presets.smets_wouters_2007()
        ss_sw = steady_state(sw)
        dm_sw_g = determinacy_region(sw; ss=ss_sw, params=(:crpi, :cry),
                                     grids=([0.6, 1.5, 2.2], [0.0, 0.25]),
                                     method=:gensys, threaded=false)
        dm_sw_k = determinacy_region(sw; ss=ss_sw, params=(:crpi, :cry),
                                     grids=([0.6, 1.5, 2.2], [0.0, 0.25]),
                                     method=:klein, threaded=false)
        @test dm_sw_g.verdict == dm_sw_k.verdict
        @test dm_sw_g.eu == dm_sw_k.eu
        @test dm_sw_g.verdict[1, 1] == DETERMINACY_CODES.indeterminate
        @test dm_sw_g.verdict[3, 2] == DETERMINACY_CODES.determinate

        @test_throws ArgumentError determinacy_region(nk85; params=:φ_π, grids=[1.5], parallel=:bogus)
        if !_M._distributed_available()
            @test_throws ArgumentError determinacy_region(nk85; params=:φ_π, grids=[1.5], parallel=:distributed)
        else
            dm_d = determinacy_region(nk85; params=:φ_π, grids=[0.5, 1.5], parallel=:distributed)
            @test vec(dm_d.verdict) == [0, 1]
        end
        dm_auto = determinacy_region(nk85; params=:φ_π, grids=[0.5, 1.5], parallel=:auto)
        @test vec(dm_auto.verdict) == [0, 1]
    end

end
