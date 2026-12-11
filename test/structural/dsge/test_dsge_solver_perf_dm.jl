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

@testset "DSGE Solver Performance & Dulmage-Mendelsohn Steady State (#1051-#1058)" begin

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

        @test _M._should_use_sparse_klein(f0, f1, fl)

        t0 = time()
        G_sp, sp_info = _M._newton_solvent(f0, f1, fl; div=1.0 + 1e-8)
        elapsed_sp = time() - t0
        @test elapsed_sp < 5.0               # must never hang (>300s regression)

        # Both :auto and sparse=true must match sparse=false cleanly
        t1 = time()
        r_auto = _M._solve_qz_quadratic(f0, f1, fl, fe; sparse=:auto, cluster_tol=1e-12)
        elapsed_auto = time() - t1
        @test elapsed_auto < 10.0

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
    # #1056 — Explicit complementarity pairing, sign orientation & DomainError guard
    # =========================================================================
    @testset "Issue #1056: MCP complementarity pairing, sign orientation & DomainError guard" begin
        # 1. Misaligned variable/equation order: R is variable #3, :taylor is equation #1!
        econ_zlb_fwd = @model DMPerfZLBFwd1056 begin
            @parameters β = 0.99 κ = 0.15 σ = 1.0 ϕ_π = 1.5 ϕ_y = 0.125 r_ss = 0.01 ρ_d = 0.8
            @variables y π R d
            @shocks ε_d
            @equations begin
                :taylor => R[t] = r_ss + ϕ_π * π[t] + ϕ_y * y[t]
                :is     => y[t] = y[t+1] - (1 / σ) * (R[t] - r_ss - π[t+1]) + d[t]
                :pc     => π[t] = β * π[t+1] + κ * y[t]
                :demand => d[t] = ρ_d * d[t-1] + ε_d[t]
            end
            @constraints begin
                :zlb => (R[t] >= 0.0) ⟂ :taylor
            end
        end

        # 2. Exact same economic model with REVERSED Taylor-rule sign (∂F_taylor/∂R = -1)
        econ_zlb_rev = @model DMPerfZLBRev1056 begin
            @parameters β = 0.99 κ = 0.15 σ = 1.0 ϕ_π = 1.5 ϕ_y = 0.125 r_ss = 0.01 ρ_d = 0.8
            @variables y π R d
            @shocks ε_d
            @equations begin
                :taylor => r_ss + ϕ_π * π[t] + ϕ_y * y[t] = R[t]
                :is     => y[t] = y[t+1] - (1 / σ) * (R[t] - r_ss - π[t+1]) + d[t]
                :pc     => π[t] = β * π[t+1] + κ * y[t]
                :demand => d[t] = ρ_d * d[t-1] + ε_d[t]
            end
            @constraints begin
                :zlb => (R[t] >= 0.0) ⟂ :taylor
            end
        end

        T_zlb = 40
        sh_zlb = zeros(T_zlb, 1)
        sh_zlb[1, 1] = -0.05   # large negative demand shock pushing nominal rate into ZLB

        pf_fwd = transition(econ_zlb_fwd, sh_zlb)
        pf_rev = transition(econ_zlb_rev, sh_zlb)
        @test pf_fwd.converged
        @test pf_rev.converged
        # ZLB genuinely binds (R hits 0) and reversed orientation gives the identical path!
        @test minimum(pf_fwd.path[:, 3]) <= 1e-6
        @test all(pf_fwd.path[:, 3] .>= -1e-9)
        @test pf_fwd.path ≈ pf_rev.path atol = 1e-8

        # Verify IS, Phillips curve, and demand equations hold with ZERO residual at ALL periods
        # (proving ZLB dropped :taylor eq #1, NOT eq #3 :pc!)
        β = 0.99; κ = 0.15; ϕ_π = 1.5; ϕ_y = 0.125; r_ss = 0.01; ρ_d = 0.8
        for t in 1:T_zlb
            yt, pit, Rt, dt = pf_fwd.path[t, :]
            y_next = t == T_zlb ? 0.0 : pf_fwd.path[t + 1, 1]
            pi_next = t == T_zlb ? 0.0 : pf_fwd.path[t + 1, 2]
            d_lag = t == 1 ? 0.0 : pf_fwd.path[t - 1, 4]
            @test abs(yt - (y_next - (Rt - r_ss - pi_next) + dt)) < 1e-7
            @test abs(pit - (β * pi_next + κ * yt)) < 1e-7
            @test abs(dt - (ρ_d * d_lag + sh_zlb[t, 1])) < 1e-7
            r_notional = r_ss + ϕ_π * pit + ϕ_y * yt
            if Rt > 1e-6
                @test abs(Rt - r_notional) < 1e-7
            else
                @test Rt >= r_notional - 1e-7
            end
        end

        # 3. Explicit target_eq on variable_bound, automatic `defines` pairing & error on ambiguous pairing
        vb_explicit = variable_bound(:R; lower=0.0, target_eq=:taylor)
        @test vb_explicit.target_eq === :taylor
        sp_fwd = _M._economy_to_compiled_spec(econ_zlb_fwd)
        pf_autodef = perfect_foresight(sp_fwd; n_periods=T_zlb, shock_path=sh_zlb,
                                       constraints=[variable_bound(:R; lower=0.0)])
        @test pf_autodef.converged
        @test pf_autodef.path ≈ pf_fwd.path atol = 1e-8
        sp_rev = _M._economy_to_compiled_spec(econ_zlb_rev)
        pf_exp = perfect_foresight(sp_rev; n_periods=T_zlb, shock_path=sh_zlb,
                                   constraints=[vb_explicit])
        @test pf_exp.converged
        @test pf_exp.path ≈ pf_fwd.path atol = 1e-8

        # Ambiguous pairing: variable x appears in 2 equations, neither defines :x -> ArgumentError
        econ_amb = @model DMPerfAmb1056 begin
            @parameters a = 0.5
            @variables x z
            @shocks ε
            @equations begin
                :eq1 => x[t] + z[t] = a * x[t-1] + ε[t]
                :eq2 => x[t] - z[t] = 0.0
            end
        end
        sp_amb = _M._economy_to_compiled_spec(econ_amb)
        @test_throws ArgumentError _M._resolve_mcp_pairing(
            sp_amb, [variable_bound(:x; lower=0.0)], [0.0, -Inf], [Inf, Inf])

        # 4. Domain-guarded backtracking on log(c[t]) under projected Newton + unified contract
        econ_log_zlb = @model DMPerfLogZLB1056 begin
            @parameters β = 0.99 α = 0.36 δ = 0.025 ρ = 0.8
            @variables c k a
            @shocks ε
            @equations begin
                :euler => log(c[t]) = log(c[t+1]) - log(β * (α * exp(a[t+1]) * k[t]^(α - 1) + 1 - δ))
                :cap   => k[t] = (1 - δ) * k[t-1] + exp(a[t]) * k[t-1]^α - c[t]
                :tfp   => a[t] = ρ * a[t-1] + ε[t]
            end
        end
        ss_lz = steady_state(econ_log_zlb)
        sp_lz = _M._economy_to_compiled_spec(econ_log_zlb, ss_lz)
        sh_lz = zeros(20, 1)
        sh_lz[1, 1] = -0.25
        # Binding lower bound on capital near SS exercises domain-safe projected Newton backtracking
        pf_lz = perfect_foresight(sp_lz; n_periods=20, shock_path=sh_lz,
                                  constraints=[variable_bound(:k; lower=ss_lz.values[2] * 0.99, target_eq=:cap)])
        @test pf_lz isa PerfectForesightPath
        @test pf_lz.converged
        @test all(pf_lz.path[:, 2] .>= ss_lz.values[2] * 0.99 - 1e-6)

        # Unified non-convergence contract (warn + converged=false, not ConvergenceError)
        pf_nc = @test_logs (:warn,) match_mode = :any perfect_foresight(
            sp_rev; n_periods=T_zlb, shock_path=sh_zlb,
            constraints=[vb_explicit], max_iter=1, abstol=1e-14)
        @test pf_nc isa PerfectForesightPath
        @test !pf_nc.converged

        # Binding ZLB transition via homotopy=true matches direct projected Newton
        pf_zlb_hom = transition(econ_zlb_rev, sh_zlb; homotopy=true)
        @test pf_zlb_hom.converged
        @test pf_zlb_hom.path ≈ pf_fwd.path atol = 1e-8
    end

    # =========================================================================
    # #1057 — PF compiled sparsity, TapeKernel AD, sparse-LU mode & MadNLP cache
    # =========================================================================
    @testset "Issue #1057: PF compiled sparsity, TapeKernel AD, sparse-LU mode & MadNLP cache" begin
        # 1. Large sparse compiled Economy (n = 48 >= 40) routes to direct sparse-LU with 0 dense blocks
        N_pf = 48
        vsyms = [Symbol("z_", i) for i in 1:N_pf]
        vars_ir = [_M.VariableDecl(v; scale=:level) for v in vsyms]
        params_ir = [_M.ParameterDecl(:ρ, 0.7), _M.ParameterDecl(:γ, 0.15), _M.ParameterDecl(:α, 0.05)]
        shocks_ir = [_M.ShockDecl(:ε; std=0.02)]
        eqs_ir = _M.EquationIR[]
        p_rho = _M.sym_param(:ρ); p_gam = _M.sym_param(:γ); p_alp = _M.sym_param(:α)
        for i in 1:N_pf
            vt = _M.sym_var(vsyms[i], 0)
            vl = _M.sym_var(vsyms[i], -1)
            vf = _M.sym_var(vsyms[i], 1)
            # Mildly nonlinear cubic term so Newton genuinely iterates
            rhs = _M.sym_call(:+,
                _M.sym_call(:*, p_rho, vl),
                _M.sym_call(:*, p_gam, vf))
            if i > 1
                rhs = _M.sym_call(:+, rhs, _M.sym_call(:*, p_alp, _M.sym_var(vsyms[i - 1], 0)))
            end
            if i < N_pf
                rhs = _M.sym_call(:+, rhs, _M.sym_call(:*, p_alp, _M.sym_var(vsyms[i + 1], 0)))
            end
            if i == 1
                rhs = _M.sym_call(:+, rhs, _M.sym_shock(:ε, 0))
            end
            lhs = _M.sym_call(:+, vt, _M.sym_call(:*, _M.sym_const(0.02), _M.sym_call(:^, vt, _M.sym_const(3.0))))
            push!(eqs_ir, _M.EquationIR(Symbol("eq_", i), lhs, rhs; defines=vsyms[i]))
        end
        blk_ir = _M.BlockIR(:DMPerfPF48; parameters=params_ir, variables=vars_ir,
                            shocks=shocks_ir, equations=eqs_ir)
        ir_pf = _M.EconomyIR(:DMPerfPF48; blocks=_M.BlockIR[blk_ir],
                             parameters=params_ir, variables=vars_ir, shocks=shocks_ir)
        econ_pf48 = _M.Economy(:DMPerfPF48, (_M.EquationBlock(blk_ir),), ir_pf, nothing)

        ss_48 = steady_state(econ_pf48)
        @test ss_48.converged
        sp_48 = _M._economy_to_compiled_spec(econ_pf48, ss_48)
        Tp_48 = 30
        cache_48 = _M._pf_make_cache(sp_48, Tp_48; sparsity=:auto)
        @test cache_48.use_sparse_lu
        @test cache_48.use_kernel_ad
        @test isempty(cache_48.A_blocks)    # zero 4*T dense n×n blocks allocated!
        @test isempty(cache_48.Y_blocks)

        sh_48 = zeros(Tp_48, 1)
        sh_48[1, 1] = 1.0
        pf_sp = perfect_foresight(sp_48; n_periods=Tp_48, shock_path=sh_48, sparsity=:auto)
        pf_dn = perfect_foresight(sp_48; n_periods=Tp_48, shock_path=sh_48, sparsity=:dense)
        @test pf_sp.converged && pf_dn.converged
        @test pf_sp.path ≈ pf_dn.path atol = 1e-10

        # 2. Block-Thomas lazy CSC scatter check on small model (n < 40)
        econ_sm = @model DMPerfPFSmall1057 begin
            @parameters ρ = 0.85 σ = 0.01
            @variables y k
            @shocks ε ~ Normal(0, σ)
            @equations begin
                y[t] = ρ * y[t-1] + ε[t]
                k[t] = 0.5 * y[t] + 0.3 * k[t-1]
            end
        end
        sp_sm = _M._economy_to_compiled_spec(econ_sm)
        cache_sm = _M._pf_make_cache(sp_sm, 15; sparsity=:auto)
        @test !cache_sm.use_sparse_lu
        @test cache_sm.use_kernel_ad
        J_wrap = _M._PFStackedJac{Float64}(cache_sm.J, cache_sm)
        _M._pf_assemble_jacobian!(J_wrap, repeat(sp_sm.steady_state, 15), sp_sm, zeros(15, 1), 15, cache_sm)
        @test !cache_sm.csc_valid[]         # skipped redundant CSC scatter on Block-Thomas path!

        # 3. MadNLP PF sparse Jacobian + jtprod! cache reuse parity
        NLPModels = _M.NLPModels
        nlc_sm = nonlinear_constraint((y, yl, yld, e, th) -> y[1] - 5.0; label="cap")
        nlp = _M._DSGEPFNLPModel(sp_sm, 10, zeros(10, 1), [nlc_sm])
        @test nlp.ce !== nothing
        # Intra-period sparse nnz is strictly smaller than dense block-tridiagonal
        dense_eq_nnz = (2 * 2 + 8 * 3) * 2 * 2
        @test count(r -> r <= 20, nlp.jac_rows) < dense_eq_nnz
        x_test = collect(range(0.01, 0.2; length=20))
        vals_j = zeros(nlp.meta.nnzj)
        NLPModels.jac_coord!(nlp, x_test, vals_j)
        @test nlp.jac_cache_valid[]
        v_test = collect(range(-1.0, 1.0; length=nlp.meta.ncon))
        jtv_cached = zeros(20)
        NLPModels.jtprod!(nlp, x_test, v_test, jtv_cached)
        J_explicit = sparse(nlp.jac_rows, nlp.jac_cols, vals_j, nlp.meta.ncon, nlp.meta.nvar)
        @test jtv_cached ≈ J_explicit' * v_test atol = 1e-11
    end

    # =========================================================================
    # #1058 — Boundary conditions (permanent shifts), warm-start & homotopy
    # =========================================================================
    @testset "Issue #1058: permanent shifts, warm-start, and homotopy continuation" begin
        # 1. Permanent TFP shift (A_bar = 1.0 → 1.25) on nonlinear RBC economy
        econ_rbc_old = @model DMPerfRBCOld1058 begin
            @parameters β = 0.99 α = 0.36 δ = 0.025 γ = 2.0 A_bar = 1.0
            @variables c k y
            @shocks ε
            @equations begin
                c[t]^(-γ) = β * c[t+1]^(-γ) * (α * A_bar * k[t]^(α - 1) + 1 - δ)
                y[t] = A_bar * k[t-1]^α + ε[t]
                k[t] = (1 - δ) * k[t-1] + y[t] - c[t]
            end
        end
        econ_rbc_new = update_params(econ_rbc_old, :A_bar => 1.25)
        ss_old = steady_state(econ_rbc_old)
        ss_new = steady_state(econ_rbc_new)
        @test ss_new.values[2] > ss_old.values[2]   # higher terminal capital steady state

        Tp_sh = 250
        pf_perm = transition(econ_rbc_new, zeros(Tp_sh, 1);
                             initial_state=ss_old, terminal_state=ss_new, tol=1e-11)
        @test pf_perm.converged
        # Transition starts near old capital and converges smoothly to new capital SS
        @test ss_old.values[2] < pf_perm.path[1, 2] < ss_new.values[2]
        @test pf_perm.path[end, :] ≈ ss_new.values atol = 0.2
        # Verify stacked nonlinear residuals with y_0 = ss_old, y_{T+1} = ss_new
        sp_new = _M._economy_to_compiled_spec(econ_rbc_new, ss_new)
        F_perm = zeros(Tp_sh * 3)
        _M._pf_residual_packed!(F_perm, vec(Matrix(pf_perm.path')), sp_new, zeros(Tp_sh, 1), Tp_sh;
                                y_init=ss_old.values, y_term=ss_new.values)
        @test maximum(abs, F_perm) < 1e-10

        # 2. warm_start=:linear and initial_path (exact start converges in 0 iterations!)
        pf_lin = transition(econ_rbc_new, zeros(Tp_sh, 1);
                            initial_state=ss_old, terminal_state=ss_new,
                            warm_start=:linear, tol=1e-11)
        @test pf_lin.converged
        @test pf_lin.path ≈ pf_perm.path atol = 1e-8

        pf_warm = transition(econ_rbc_new, zeros(Tp_sh, 1);
                             initial_state=ss_old, terminal_state=ss_new,
                             initial_path=pf_perm.path)
        @test pf_warm.converged
        @test pf_warm.iterations == 0
        @test pf_warm.path ≈ pf_perm.path atol = 1e-12

        # 3. Homotopy continuation on high-curvature large permanent capital drop (γ = 6, k_0 = 0.25*k_ss)
        econ_hc = @model DMPerfHighCurv1058 begin
            @parameters β = 0.99 α = 0.36 δ = 0.025 γ = 6.0
            @variables c k y
            @shocks ε
            @equations begin
                c[t]^(-γ) = β * c[t+1]^(-γ) * (α * k[t]^(α - 1) + 1 - δ)
                y[t] = k[t-1]^α + ε[t]
                k[t] = (1 - δ) * k[t-1] + y[t] - c[t]
            end
        end
        ss_hc = steady_state(econ_hc)
        y_init_hc = copy(ss_hc.values)
        y_init_hc[2] = 0.25 * ss_hc.values[2]  # 75% capital destruction!
        Tp_hc = 120
        pf_hom = transition(econ_hc, zeros(Tp_hc, 1);
                            initial_state=y_init_hc, terminal_state=ss_hc, homotopy=true)
        @test pf_hom.converged
        @test all(pf_hom.path[:, 1] .> 0.0) && all(pf_hom.path[:, 2] .> 0.0)
        sp_hc = _M._economy_to_compiled_spec(econ_hc, ss_hc)
        F_hc = zeros(Tp_hc * 3)
        _M._pf_residual_packed!(F_hc, vec(Matrix(pf_hom.path')), sp_hc, zeros(Tp_hc, 1), Tp_hc;
                                y_init=y_init_hc, y_term=ss_hc.values)
        @test maximum(abs, F_hc) < 1e-7

        # homotopy=:auto also succeeds cleanly
        pf_auto_h = transition(econ_hc, zeros(Tp_hc, 1);
                               initial_state=y_init_hc, terminal_state=ss_hc, homotopy=:auto)
        @test pf_auto_h.converged
        @test pf_auto_h.path ≈ pf_hom.path atol = 1e-7

        # Invalid kwargs throw ArgumentError
        @test_throws ArgumentError perfect_foresight(sp_hc; n_periods=10, warm_start=:bogus)
        @test_throws ArgumentError perfect_foresight(sp_hc; n_periods=10, homotopy=:bogus)
        @test_throws DimensionMismatch perfect_foresight(sp_hc; n_periods=10, initial_state=[1.0])
    end
end
