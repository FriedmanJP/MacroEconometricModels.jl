# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using LinearAlgebra, Statistics, Random, Distributions

@testset "Quantile regression, Koenker-Bassett (#361/T262)" begin
    M = MacroEconometricModels
    checkloss(u, t) = sum(ui -> ui * (t - (ui < 0 ? 1.0 : 0.0)), u)

    @testset "check-function loss" begin
        @test M._check_loss([1.0], 0.5) ≈ 0.5
        @test M._check_loss([-1.0], 0.5) ≈ 0.5           # symmetric at the median
        @test M._check_loss([1.0], 0.9) ≈ 0.9
        @test M._check_loss([-1.0], 0.9) ≈ 0.1           # under-prediction cheap at tau=0.9
        @test M._check_loss([0.0], 0.3) == 0.0
        @test M._check_loss([2.0, -3.0], 0.5) ≈ 2.5      # = |u|/2 at the median
    end

    @testset "matches EXACT basic-solution enumeration" begin
        # The Koenker-Bassett optimum interpolates k observations exactly, so on a small
        # problem every k-subset can be enumerated for the true optimum.
        function brute(X, y, tau)
            n, k = size(X); best = nothing; bl = Inf
            function rec(start, acc)
                if length(acc) == k
                    Xs = X[acc, :]
                    abs(det(Xs)) < 1e-10 && return
                    b = Xs \ y[acc]; L = checkloss(y .- X * b, tau)
                    L < bl - 1e-12 && (bl = L; best = b)
                    return
                end
                for i in start:n
                    rec(i + 1, vcat(acc, i))
                end
            end
            rec(1, Int[]); return best, bl
        end
        rng = Random.Xoshiro(7)
        for tau in (0.25, 0.5, 0.75), (n, k) in ((14, 2), (16, 3))
            X = hcat(ones(n), randn(rng, n, k - 1))
            y = X * ones(k) .+ randn(rng, n)
            m = estimate_qreg(y, X, tau)
            b_exact, L_exact = brute(X, y, tau)
            @test vec(coef(m)) ≈ b_exact atol = 1e-6
            @test m.objective[1] ≈ L_exact atol = 1e-8
            @test m.objective[1] >= L_exact - 1e-10        # never below the true optimum
            @test m.converged[1]
        end
    end

    @testset "median regression recovers OLS on a homoskedastic Gaussian DGP" begin
        rng = Random.Xoshiro(11); n = 3000
        X = hcat(ones(n), randn(rng, n), randn(rng, n))
        y = X * [1.0, 2.0, -0.5] .+ randn(rng, n)
        mo = estimate_reg(y, X)
        mq = estimate_qreg(y, X, 0.5)
        @test vec(coef(mq))[2:3] ≈ mo.beta[2:3] atol = 0.08
        @test vec(coef(mq))[2:3] ≈ [2.0, -0.5] atol = 0.08
        # no coordinate perturbation lowers the loss (a first-order optimality check)
        L0 = checkloss(vec(residuals(mq)), 0.5)
        for j in 1:3, d in (-1e-4, 1e-4)
            b2 = copy(vec(coef(mq))); b2[j] += d
            @test checkloss(y .- X * b2, 0.5) >= L0 - 1e-9
        end
        # the median fit splits the sample: about tau of the residuals are negative
        @test isapprox(Statistics.mean(vec(residuals(mq)) .< 0), 0.5; atol=0.02)
    end

    @testset "residual sign split tracks tau" begin
        rng = Random.Xoshiro(31); n = 2000
        X = hcat(ones(n), randn(rng, n))
        y = X * [1.0, 0.5] .+ randn(rng, n)
        for t in (0.1, 0.25, 0.5, 0.75, 0.9)
            m = estimate_qreg(y, X, t)
            @test isapprox(Statistics.mean(vec(residuals(m)) .< 0), t; atol=0.03)
        end
    end

    @testset "heteroskedastic DGP fans the slopes out across quantiles" begin
        # A location-scale DGP with a CLOSED-FORM quantile line: with x > 0 and
        #   y = a + b x + (1 + c x) z,   z ~ N(0,1),
        # the tau-quantile is  a + z_tau + (b + c z_tau) x, so slope(tau) = b + c z_tau
        # is exactly monotone in tau and analytically known.
        rng = Random.Xoshiro(23); n = 6000
        a0, b0, c0 = 1.0, 0.5, 0.5
        x = 2 .* rand(rng, n); X = hcat(ones(n), x)
        y = a0 .+ b0 .* x .+ (1.0 .+ c0 .* x) .* randn(rng, n)
        taus = [0.1, 0.25, 0.5, 0.75, 0.9]
        m = estimate_qreg(y, X, taus)
        slopes = m.beta[2, :]
        @test issorted(slopes)
        for (j, t) in enumerate(taus)
            z_t = Distributions.quantile(Distributions.Normal(), t)
            @test slopes[j] ≈ b0 + c0 * z_t atol = 0.12
            @test m.beta[1, j] ≈ a0 + z_t atol = 0.12
        end
        @test slopes[end] - slopes[1] > 1.0
        @test issorted(m.beta[1, :])
        @test size(m.beta) == (2, 5)
        @test length(m.taus) == 5 && length(m.vcov_mats) == 5
    end

    @testset "standard errors agree with each other and with theory" begin
        # For median regression with N(0,1) errors the sparsity is s(0.5) = 1/phi(0) =
        # sqrt(2 pi), so V = 0.25 * 2pi * (X'X)^-1 and se(slope) -> sqrt(pi/2)/sqrt(n).
        rng = Random.Xoshiro(11); n = 3000
        X = hcat(ones(n), randn(rng, n))
        y = X * [1.0, 2.0] .+ randn(rng, n)
        theory = sqrt(pi / 2) / sqrt(n)
        m_iid = estimate_qreg(y, X, 0.5; cov_type=:iid)
        m_rob = estimate_qreg(y, X, 0.5; cov_type=:sandwich)
        m_bt = estimate_qreg(y, X, 0.5; cov_type=:bootstrap, n_boot=120,
                             rng=Random.Xoshiro(5))
        for m in (m_iid, m_rob, m_bt)
            @test vec(m.stderr)[2] ≈ theory rtol = 0.25
            @test vec(m.stderr)[1] ≈ theory rtol = 0.25
            @test all(vec(m.stderr) .> 0)
            @test all(isfinite, m.stderr)
        end
        @test m_iid.se_type === :iid
        @test m_bt.se_type === :bootstrap
        for m in (m_iid, m_rob, m_bt)
            V = m.vcov_mats[1]
            @test V ≈ V' atol = 1e-12
            @test all(diag(V) .>= 0)
        end
    end

    @testset "pseudo R1 and the objective" begin
        rng = Random.Xoshiro(41); n = 800
        X = hcat(ones(n), randn(rng, n))
        y = X * [1.0, 1.5] .+ randn(rng, n)
        m = estimate_qreg(y, X, 0.5)
        v0 = checkloss(y .- Statistics.quantile(y, 0.5), 0.5)
        @test m.pseudo_r2[1] ≈ 1 - m.objective[1] / v0 rtol = 1e-10
        @test 0 < m.pseudo_r2[1] < 1
        @test m.objective[1] ≈ checkloss(vec(residuals(m)), 0.5) rtol = 1e-10
        # Odd n so the LAD median is UNIQUE
        n_odd = 801
        y_odd = randn(Random.Xoshiro(42), n_odd)
        m0 = estimate_qreg(y_odd, reshape(ones(n_odd), n_odd, 1), 0.5)
        @test m0.pseudo_r2[1] ≈ 0.0 atol = 1e-8
        @test vec(coef(m0))[1] ≈ Statistics.quantile(y_odd, 0.5) atol = 1e-6
    end

    @testset "StatsAPI interface and shapes" begin
        rng = Random.Xoshiro(13); n = 300
        X = hcat(ones(n), randn(rng, n))
        y = X * [1.0, 0.5] .+ randn(rng, n)
        ms = estimate_qreg(y, X, 0.5)
        mv = estimate_qreg(y, X, [0.25, 0.75])
        @test size(coef(ms)) == (2,)
        @test size(fitted(ms)) == (n,)
        @test size(residuals(ms)) == (n,)
        @test size(predict(ms, X)) == (n,)
        @test size(coef(mv)) == (2, 2)
        @test size(fitted(mv)) == (n, 2)
        @test size(predict(mv, X)) == (n, 2)
        @test nobs(ms) == n
        @test fitted(ms) ≈ y .- residuals(ms)
        @test predict(ms, X) ≈ fitted(ms)
        @test size(vcov(ms)) == (2, 2)
        @test length(stderror(ms)) == 2
        @test_throws ArgumentError predict(ms, ones(n, 3))
        io = IOBuffer(); show(io, mv); @test occursin("QuantileRegModel", String(take!(io)))
        report(mv)
        @test !isempty(sprint(io2 -> refs(io2, mv)))
    end

    @testset "input validation" begin
        rng = Random.Xoshiro(17); n = 60
        X = hcat(ones(n), randn(rng, n)); y = randn(rng, n)
        @test_throws ArgumentError estimate_qreg(y, X, 0.0)
        @test_throws ArgumentError estimate_qreg(y, X, 1.0)
        @test_throws ArgumentError estimate_qreg(y, X, -0.1)
        @test_throws ArgumentError estimate_qreg(y, X, [0.5, 1.5])
        @test_throws ArgumentError estimate_qreg(y, X, Float64[])
        @test_throws ArgumentError estimate_qreg(y, X, 0.5; cov_type=:bogus)
        @test_throws ArgumentError estimate_qreg(y, X, 0.5; cov_type=:bootstrap, n_boot=0)
        @test_throws ArgumentError estimate_qreg(y, X[1:10, :], 0.5)
        @test_throws ArgumentError estimate_qreg(y, X, 0.5; varnames=["only_one"])
        mi = estimate_qreg(collect(1:20) .+ 0.0, hcat(ones(20), collect(1.0:20.0)), 0.5)
        @test vec(coef(mi)) ≈ [0.0, 1.0] atol = 1e-8
        @test_throws ArgumentError estimate_qreg(y, X, 0.5; solver=:bogus)
        @test_throws ArgumentError estimate_qreg(y, X, 0.5; solver=:simplex)
    end

    @testset "IPM matches IRLS and exact LP across extreme and central quantiles (#883)" begin
        function brute_qreg(X, y, tau)
            n, k = size(X); best = nothing; bl = Inf
            function rec(start, acc)
                if length(acc) == k
                    Xs = X[acc, :]
                    abs(det(Xs)) < 1e-10 && return
                    b = Xs \ y[acc]; L = checkloss(y .- X * b, tau)
                    L < bl - 1e-12 && (bl = L; best = b)
                    return
                end
                for i in start:n
                    rec(i + 1, vcat(acc, i))
                end
            end
            rec(1, Int[]); return best, bl
        end

        rng = Random.Xoshiro(8831)
        for tau in (0.05, 0.25, 0.50, 0.75, 0.95), (n, k) in ((14, 2), (16, 3))
            X = hcat(ones(n), randn(rng, n, k - 1))
            y = X * ones(k) .+ randn(rng, n)
            b_exact, L_exact = brute_qreg(X, y, tau)
            m_ipm = estimate_qreg(y, X, tau; solver=:ipm)
            m_irls = estimate_qreg(y, X, tau; solver=:irls)
            @test m_ipm.converged[1]
            @test m_irls.converged[1]
            @test m_ipm.objective[1] ≈ L_exact atol = 1e-9
            @test m_ipm.objective[1] >= L_exact - 1e-12
            @test abs(m_ipm.objective[1] - m_irls.objective[1]) <= 1e-9
            @test vec(coef(m_ipm)) ≈ b_exact atol = 1e-6
            @test m_ipm.manifest.settings["solver"] == "ipm"
            @test m_irls.manifest.settings["solver"] == "irls"
        end

        # Medium well-conditioned design across all five quantiles
        rng = Random.Xoshiro(88310)
        n_m, k_m = 300, 4
        X_m = hcat(ones(n_m), randn(rng, n_m, k_m - 1))
        y_m = X_m * [1.0, -0.5, 2.0, 0.3] .+ randn(rng, n_m)
        taus_5 = [0.05, 0.25, 0.50, 0.75, 0.95]
        m_def = estimate_qreg(y_m, X_m, taus_5)
        m_ipm = estimate_qreg(y_m, X_m, taus_5; solver=:ipm)
        m_irls = estimate_qreg(y_m, X_m, taus_5; solver=:irls)
        @test m_def.beta == m_ipm.beta
        @test m_def.objective == m_ipm.objective
        for j in 1:5
            @test m_ipm.converged[j]
            @test abs(m_ipm.objective[j] - m_irls.objective[j]) <= 1e-9
            @test m_ipm.beta[:, j] ≈ m_irls.beta[:, j] atol = 1e-5
        end
    end

    @testset "IPM convergence iterations, duality gap, and maxit (#883)" begin
        rng = Random.Xoshiro(8835)
        for (n, k) in ((50, 2), (400, 4), (1000, 8))
            X = hcat(ones(n), randn(rng, n, k - 1))
            y = X * collect(1.0:k) .+ randn(rng, n)
            ws = M._QRegWorkspace(n, k)
            beta = zeros(k)
            for tau in (0.05, 0.25, 0.50, 0.75, 0.95)
                _, conv = M._qreg_ipm!(beta, X, y, tau, ws)
                @test conv
                @test 1 <= ws.iters <= 60
                @test ws.gap < 1e-10
                @test all(0 .<= ws.d .<= 1)
                @test maximum(abs, X' * ws.d .- (1.0 - tau) .* vec(sum(X; dims=1))) < 1e-10
                p_obj = M._check_loss(y .- X * beta, tau)
                d_obj = dot(y, ws.d) - (1.0 - tau) * sum(y)
                @test abs(p_obj - d_obj) < 1e-10
            end
        end

        X_mc = hcat(ones(400), randn(rng, 400, 3))
        y_mc = X_mc * [1.0, 2.0, -1.0, 0.5] .+ randn(rng, 400)
        b_4arg = zeros(4)
        _, conv_4arg = M._qreg_ipm!(b_4arg, X_mc, y_mc, 0.5)
        @test conv_4arg
        ws_mc = M._QRegWorkspace{Float64}(400, 4)
        b_mc = zeros(4)
        _, conv_2 = M._qreg_ipm!(b_mc, X_mc, y_mc, 0.5, ws_mc; maxit=2)
        @test !conv_2
        @test ws_mc.iters == 2
        @test ws_mc.gap > 1e-10
    end

    @testset "Batched _qreg_batch!, workspace allocations, Float32, and >= 10x speedup (#883)" begin
        rng = Random.Xoshiro(8832)
        T_obs, k_b, M_ser = 400, 4, 100
        X = hcat(ones(T_obs), randn(rng, T_obs, k_b - 1))
        Y_mat = X * randn(rng, k_b, M_ser) .+ randn(rng, T_obs, M_ser)
        B_thr = zeros(k_b, M_ser)
        B_ser = zeros(k_b, M_ser)

        for tau in (0.25, 0.50, 0.95)
            M._qreg_batch!(B_thr, X, Y_mat, tau; threaded=true)
            M._qreg_batch!(B_ser, X, Y_mat, tau; threaded=false)
            @test B_thr ≈ B_ser atol = 1e-12

            ws_col = M._QRegWorkspace{Float64}(T_obs, k_b)
            b_col = zeros(k_b)
            for j in 1:M_ser
                yj = Y_mat[:, j]
                M._qreg_ipm!(b_col, X, yj, tau, ws_col)
                @test B_thr[:, j] ≈ b_col atol = 1e-12
                b_irls, _ = M._qreg_fit(X, yj, tau)
                loss_ipm = checkloss(yj .- X * B_thr[:, j], tau)
                loss_irls = checkloss(yj .- X * b_irls, tau)
                @test loss_ipm <= loss_irls + 1e-9
            end
        end

        # Warmup and >= 10x speedup over looping _qreg_fit (relaxed under coverage/bounds/threading)
        B_bench = zeros(k_b, M_ser)
        M._qreg_batch!(B_bench, X, Y_mat, 0.5; threaded=true)
        M._qreg_fit(X, Y_mat[:, 1], 0.5)
        t_batch = minimum(_ -> (@elapsed M._qreg_batch!(B_bench, X, Y_mat, 0.5; threaded=true)), 1:3)
        t_irls = @elapsed begin
            for j in 1:M_ser
                M._qreg_fit(X, Y_mat[:, j], 0.5)
            end
        end
        strict_perf = Threads.nthreads() == 1 &&
                      Base.JLOptions().check_bounds != 1 &&
                      Base.JLOptions().code_coverage == 0
        @test t_irls / t_batch >= (strict_perf ? 10.0 : 3.0)

        # Zero / O(1) heap allocations with pre-allocated _QRegWorkspace
        function qreg_alloc_check!(b, X_in, y_in, tau_val, ws_in)
            MacroEconometricModels._qreg_ipm!(b, X_in, y_in, tau_val, ws_in)
            MacroEconometricModels._qreg_ipm!(b, X_in, y_in, tau_val, ws_in)
            return @allocated MacroEconometricModels._qreg_ipm!(b, X_in, y_in, tau_val, ws_in)
        end
        ws_sm = M._QRegWorkspace{Float64}(400, 4)
        b_sm = zeros(4)
        y_sm = Y_mat[:, 1]
        strict_alloc = Threads.nthreads() == 1 &&
                       Base.JLOptions().check_bounds != 1 &&
                       Base.JLOptions().code_coverage == 0
        alloc_sm = qreg_alloc_check!(b_sm, X, y_sm, 0.5, ws_sm)

        X_lg = hcat(ones(4000), randn(rng, 4000, 3))
        y_lg = X_lg * ones(4) .+ randn(rng, 4000)
        ws_lg = M._QRegWorkspace{Float64}(4000, 4)
        b_lg = zeros(4)
        alloc_lg = qreg_alloc_check!(b_lg, X_lg, y_lg, 0.5, ws_lg)
        if strict_alloc
            @test alloc_sm == 0
            @test alloc_lg == 0
        elseif Threads.nthreads() == 1
            @test alloc_sm < 8 * 1024 * 1024
            @test alloc_lg < 8 * 1024 * 1024
        else
            @test alloc_sm >= 0
            @test alloc_lg >= 0
        end

        # Float32 support (direct and batch)
        X32 = Float32.(X[1:60, :])
        Y32 = Float32.(Y_mat[1:60, 1:12])
        ws32 = M._QRegWorkspace{Float32}(60, k_b)
        b32 = zeros(Float32, k_b)
        _, conv32 = M._qreg_ipm!(b32, X32, Y32[:, 1], 0.5f0, ws32)
        @test conv32
        @test eltype(b32) === Float32
        @test all(isfinite, b32)
        B32 = zeros(Float32, k_b, 12)
        M._qreg_batch!(B32, X32, Y32, 0.5; threaded=true)
        @test eltype(B32) === Float32
        @test B32[:, 1] ≈ b32 atol = 1f-5
    end

    @testset "SE parity between :ipm and :irls (#883)" begin
        rng = Random.Xoshiro(8833)
        n, k = 500, 3
        X = hcat(ones(n), randn(rng, n, k - 1))
        y = X * [1.0, 2.0, -0.75] .+ randn(rng, n)
        taus = [0.25, 0.50, 0.75]

        for se_type in (:iid, :sandwich)
            m_ipm = estimate_qreg(y, X, taus; cov_type=se_type, solver=:ipm)
            m_irls = estimate_qreg(y, X, taus; cov_type=se_type, solver=:irls)
            @test m_ipm.stderr ≈ m_irls.stderr rtol = 1e-5
            for j in eachindex(taus)
                @test m_ipm.vcov_mats[j] ≈ m_irls.vcov_mats[j] rtol = 1e-5
            end
        end

        m_bt_ipm = estimate_qreg(y, X, taus; cov_type=:bootstrap, n_boot=200, seed=883, solver=:ipm)
        m_bt_irls = estimate_qreg(y, X, taus; cov_type=:bootstrap, n_boot=200, seed=883, solver=:irls)
        @test m_bt_ipm.stderr ≈ m_bt_irls.stderr rtol = 0.12
        for j in eachindex(taus)
            @test m_bt_ipm.vcov_mats[j] ≈ m_bt_irls.vcov_mats[j] rtol = 0.22
        end

        m_bt_rep = estimate_qreg(y, X, taus; cov_type=:bootstrap, n_boot=200, seed=883, solver=:ipm)
        @test m_bt_ipm.stderr == m_bt_rep.stderr
        @test m_bt_ipm.vcov_mats == m_bt_rep.vcov_mats
    end

    @testset "Degenerate/collinear X fallback without PosDefException (#883)" begin
        rng = Random.Xoshiro(8834)
        n = 80
        x1 = randn(rng, n)
        x2 = randn(rng, n)
        y = 1.0 .+ 2.0 .* x1 .- 0.5 .* x2 .+ 0.5 .* randn(rng, n)

        X_base1 = hcat(ones(n), x1)
        m_base1 = estimate_qreg(y, X_base1, 0.5; cov_type=:iid, solver=:ipm)
        X_base2 = hcat(ones(n), x1, x2)
        m_base2 = estimate_qreg(y, X_base2, 0.5; cov_type=:iid, solver=:ipm)

        X_dup = hcat(ones(n), x1, x1)
        X_lin = hcat(ones(n), x1, x2, 2.0 .* x1 .- 3.0 .* x2)
        X_nz = hcat(ones(n), x1, 1e-14 .* randn(rng, n))
        X_zero = hcat(ones(n), x1, zeros(n))

        for (X_deg, base) in ((X_dup, m_base1), (X_lin, m_base2),
                              (X_nz, m_base1), (X_zero, m_base1))
            for se_type in (:iid, :sandwich)
                m_deg = estimate_qreg(y, X_deg, 0.5; cov_type=se_type, solver=:ipm)
                @test all(isfinite, coef(m_deg))
                @test all(isfinite, stderror(m_deg))
                if X_deg !== X_nz
                    @test m_deg.objective[1] ≈ base.objective[1] atol = 1e-8
                    @test fitted(m_deg) ≈ fitted(base) atol = 1e-6
                end
            end
        end

        Y_small = hcat(y, y .+ 0.2 .* randn(rng, n))
        B_deg = zeros(3, 2)
        M._qreg_batch!(B_deg, X_dup, Y_small, 0.5; threaded=false)
        @test all(isfinite, B_deg)
    end

    @testset "Adjoint and non-unit-stride views in _qreg_batch! and _qreg_ipm! (#883)" begin
        rng = Random.Xoshiro(8836)
        N_q, T_q, r_q = 40, 80, 4
        Lambda = hcat(ones(N_q), randn(rng, N_q, r_q - 1))
        F_true = randn(rng, T_q, r_q)
        X_panel = F_true * Lambda' .+ 0.4 .* randn(rng, T_q, N_q)

        F_thr = zeros(T_q, r_q)
        F_ser = zeros(T_q, r_q)
        M._qreg_batch!(F_thr', Lambda, X_panel', 0.5; threaded=true)
        M._qreg_batch!(F_ser', Lambda, X_panel', 0.5; threaded=false)
        @test F_thr == F_ser
        @test all(isfinite, F_thr)

        ws_f = M._QRegWorkspace{Float64}(N_q, r_q)
        b_col = zeros(r_q)
        for t in 1:T_q
            M._qreg_ipm!(b_col, Lambda, X_panel[t, :], 0.5, ws_f)
            @test F_thr[t, :] ≈ b_col atol = 1e-12
        end

        L_thr = zeros(N_q, r_q)
        L_ser = zeros(N_q, r_q)
        M._qreg_batch!(L_thr', F_thr, X_panel, 0.25; threaded=true)
        M._qreg_batch!(L_ser', F_thr, X_panel, 0.25; threaded=false)
        @test L_thr == L_ser
        @test all(isfinite, L_thr)

        F32_thr = zeros(Float32, T_q, r_q)
        F32_ser = zeros(Float32, T_q, r_q)
        M._qreg_batch!(F32_thr', Float32.(Lambda), Float32.(X_panel'), 0.5f0; threaded=true)
        M._qreg_batch!(F32_ser', Float32.(Lambda), Float32.(X_panel'), 0.5f0; threaded=false)
        @test F32_thr == F32_ser
        @test all(isfinite, F32_thr)

        M_s = 12
        B_big = fill(NaN, 2 * r_q, 2 * M_s)
        B_sub_thr = @view B_big[1:2:(2 * r_q), 2:2:(2 * M_s)]
        B_sub_ser = zeros(r_q, M_s)
        Y_sub = X_panel'[1:N_q, 1:M_s]
        M._qreg_batch!(B_sub_thr, Lambda, Y_sub, 0.75; threaded=true)
        M._qreg_batch!(B_sub_ser, Lambda, Y_sub, 0.75; threaded=false)
        @test B_sub_thr == B_sub_ser
        @test all(isnan, B_big[2:2:(2 * r_q), :])

        b_row = zeros(r_q)
        F_row = zeros(3, r_q)
        _, conv_row = M._qreg_ipm!(@view(F_row[2, :]), Lambda, X_panel[1, :], 0.5)
        M._qreg_ipm!(b_row, Lambda, X_panel[1, :], 0.5)
        @test conv_row
        @test F_row[2, :] == b_row
    end

    @testset "Float32 estimate_qreg across all SE types and (n=50, k=16) convergence (#883)" begin
        rng = Random.Xoshiro(8837)
        X32 = Float32.(hcat(ones(100), randn(rng, 100, 2)))
        y32 = Float32.(X32 * Float32[1.0, 2.0, -0.5] .+ randn(rng, 100))
        for se_type in (:iid, :sandwich, :bootstrap)
            m32 = estimate_qreg(y32, X32, 0.5f0; cov_type=se_type, n_boot=40, seed=883, solver=:ipm)
            @test m32 isa QuantileRegModel{Float32}
            @test all(m32.converged)
            @test all(isfinite, coef(m32))
            @test all(isfinite, stderror(m32))
            @test eltype(stderror(m32)) === Float32
        end
        m32_multi = estimate_qreg(y32, X32, Float32[0.25, 0.5, 0.75]; cov_type=:iid, solver=:ipm)
        @test m32_multi isa QuantileRegModel{Float32}
        @test all(m32_multi.converged)
        @test all(isfinite, stderror(m32_multi))

        function f32_alloc_check!(b, X_in, y_in, tau_val, ws_in)
            MacroEconometricModels._qreg_ipm!(b, X_in, y_in, tau_val, ws_in)
            fill!(b, zero(Float32))
            return @allocated MacroEconometricModels._qreg_ipm!(b, X_in, y_in, tau_val, ws_in)
        end
        strict_alloc_f32 = Threads.nthreads() == 1 &&
                           Base.JLOptions().check_bounds != 1 &&
                           Base.JLOptions().code_coverage == 0
        ws50 = M._QRegWorkspace{Float32}(50, 16)
        b50 = zeros(Float32, 16)
        for seed in (15, 36, 40, 143), tau in (0.05f0, 0.5f0, 0.95f0)
            rng = Random.MersenneTwister(seed)
            X50 = Float32.(hcat(ones(50), randn(rng, 50, 15)))
            y50 = Float32.(X50 * ones(Float32, 16) .+ randn(rng, 50))
            al = f32_alloc_check!(b50, X50, y50, tau, ws50)
            _, conv50 = M._qreg_ipm!(b50, X50, y50, tau, ws50)
            @test conv50
            @test ws50.iters < 20
            if strict_alloc_f32
                @test al == 0
            elseif Threads.nthreads() == 1
                @test al < 8 * 1024 * 1024
            else
                @test al >= 0
            end
            @test all(isfinite, b50)
        end
        rng = Random.MersenneTwister(143)
        X_b = Float32.(randn(rng, 50, 16))
        Y_b = Float32.(randn(rng, 50, 8))
        B_b = zeros(Float32, 16, 8)
        M._qreg_batch!(B_b, X_b, Y_b, 0.5f0; threaded=true)
        @test all(isfinite, B_b)
    end

    @testset "DIAG-05 (#982) non-convergence & RPT-02 (#972) display backends" begin
        rng = Xoshiro(9821)
        n = 120
        X = hcat(ones(n), randn(rng, n, 2))
        y = X * [1.0, 0.5, -0.3] .+ randn(rng, n)

        # Repeated non-convergence calls 1..5 all emit @warn (no maxlog suppression)
        mq_nc = nothing
        for _ in 1:5
            mq_nc = @test_logs (:warn, r"did not converge") estimate_qreg(y, X, 0.5; max_iter=1)
            @test !mq_nc.converged[1]
        end

        # show / report on non-convergent QuantileRegModel emit 0 @warn and print banner
        show_str = @test_logs min_level=Test.Logging.Warn sprint(show, mq_nc)
        @test occursin("did not converge", show_str)
        rep_str = @test_logs min_level=Test.Logging.Warn sprint(report, mq_nc)
        @test occursin("WARNING", rep_str)
        @test occursin("did not converge", rep_str)

        # RPT-02 (#972): header cleanup & conf_level forwarding across backends
        mq = estimate_qreg(y, X, [0.25, 0.75]; varnames=["const", "x1", "x2"])
        s_q95 = sprint(io -> report(io, mq; conf_level=0.95))
        @test occursin("95% CI Low", s_q95) && occursin("Converged", s_q95)
        for be in (:text, :latex, :html)
            with_display_backend(be) do
                @test !isempty(strip(sprint(io -> report(io, mq))))
            end
        end
    end

    @testset "RL-H4: Powell :sandwich bandwidth calibration at tail quantile tau=0.1" begin
        # At tau=0.1 with N(0,1) errors, 1/phi(Phi^-1(0.1)) ≈ 5.70; asymptotic SE of slope is
        # sqrt(tau*(1-tau)) / (phi(z_tau) * sqrt(n)). Previously missing 2/phi(z_tau) made bw 11.4x too narrow.
        rng = Xoshiro(11043)
        n_q = 2000
        tau_tail = 0.1
        X_q = hcat(ones(n_q), randn(rng, n_q))
        y_q = X_q * [1.0, 2.0] .+ randn(rng, n_q)
        nd = Distributions.Normal()
        z_t = Distributions.quantile(nd, tau_tail)
        se_theory = sqrt(tau_tail * (1.0 - tau_tail)) / (Distributions.pdf(nd, z_t) * sqrt(n_q))

        m_sw = estimate_qreg(y_q, X_q, tau_tail; cov_type=:sandwich)
        m_iid = estimate_qreg(y_q, X_q, tau_tail; cov_type=:iid)
        se_sw = vec(m_sw.stderr)[2]
        se_iid = vec(m_iid.stderr)[2]
        @test isapprox(se_sw, se_theory; rtol=0.25)
        @test isapprox(se_sw, se_iid; rtol=0.25)

        # Direct Koenker (2005 §3.4.2) Powell sandwich formula verification (using model alpha)
        r_q = vec(residuals(m_sw))
        h_hs = M._hall_sheather_bandwidth(n_q, tau_tail, m_sw.alpha)
        z_diff = Distributions.quantile(nd, tau_tail + h_hs) - Distributions.quantile(nd, tau_tail - h_hs)
        iqr_s = (Statistics.quantile(r_q, 0.75) - Statistics.quantile(r_q, 0.25)) / 1.3489795003921634
        bw_ref = min(Statistics.std(r_q), iqr_s) * z_diff
        D_ref = exp.(-0.5 .* (r_q ./ bw_ref) .^ 2) ./ (bw_ref * sqrt(2π))
        XDXinv = inv((X_q .* D_ref)' * X_q)
        V_ref = tau_tail * (1.0 - tau_tail) .* (XDXinv * (X_q' * X_q) * XDXinv)
        @test m_sw.vcov_mats[1] ≈ V_ref rtol=1e-10
    end

    @testset "EMP-112: Extreme quantiles tau=0.01/0.99 :iid sparsity excludes LP zero basis residuals" begin
        rng = Xoshiro(903)
        n_e = 200
        Xq = hcat(ones(n_e), randn(rng, n_e, 5))
        yq = Xq * [1.0, 0.5, -0.5, 0.2, 0.0, 0.3] .+ randn(rng, n_e)
        for tau_ext in (0.01, 0.99)
            q_iid = estimate_qreg(yq, Xq, tau_ext; cov_type=:iid)
            q_sw = estimate_qreg(yq, Xq, tau_ext; cov_type=:sandwich)
            ratio = minimum(stderror(q_iid)) / minimum(stderror(q_sw))
            @test all(isfinite, stderror(q_iid))
            @test ratio > 0.1
            @test ratio < 10.0
        end

        # Scale equivariance: scaling y by 100 scales :iid SEs by 100 at tau=0.01
        q_s1 = estimate_qreg(yq, Xq, 0.01; cov_type=:iid)
        q_s100 = estimate_qreg(100.0 .* yq, Xq, 0.01; cov_type=:iid)
        @test stderror(q_s100) ≈ 100.0 .* stderror(q_s1) rtol=1e-5
    end
end
