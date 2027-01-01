# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using MacroEconometricModels
using Test
using LinearAlgebra
using Statistics
using Random

@testset "Identification Helpers & SignIdentifiedSet" begin
    @testset "generate_Q properties" begin
        for n in [2, 3, 5]
            Q = MacroEconometricModels.generate_Q(n)
            @test size(Q) == (n, n)
            @test isapprox(Q' * Q, Matrix{Float64}(I, n, n), atol=1e-10)
            @test isapprox(Q * Q', Matrix{Float64}(I, n, n), atol=1e-10)
            @test isapprox(abs(det(Q)), 1.0, atol=1e-10)
            for j in 1:n
                @test isapprox(norm(Q[:, j]), 1.0, atol=1e-10)
            end
        end

        Q1 = MacroEconometricModels.generate_Q(3)
        Q2 = MacroEconometricModels.generate_Q(3)
        @test !isapprox(Q1, Q2, atol=1e-5)
    end

    @testset "compute_structural_shocks" begin
        rng = Xoshiro(61000)  # DGP-02: explicit rng
        Y = randn(rng, 200, 3)
        model = estimate_var(Y, 2)
        n = 3

        Q = Matrix{Float64}(I, n, n)
        shocks = MacroEconometricModels.structural_shocks(model, Q)

        T_eff = size(model.U, 1)
        @test size(shocks) == (T_eff, n)
        @test !any(isnan, shocks)

        for j in 1:n
            @test isapprox(var(shocks[:, j]), 1.0, rtol=0.3)
        end

        Q_rand = MacroEconometricModels.generate_Q(n)
        shocks_rand = MacroEconometricModels.structural_shocks(model, Q_rand)
        @test size(shocks_rand) == (T_eff, n)

        for j in 1:n
            @test isapprox(var(shocks_rand[:, j]), 1.0, rtol=0.3)
        end
    end

    @testset "compute_irf" begin
        rng = Xoshiro(62000)  # DGP-02: explicit rng
        Y = randn(rng, 200, 2)
        model = estimate_var(Y, 1)
        n = 2
        horizon = 10

        Q = Matrix{Float64}(I, n, n)
        irf_array = MacroEconometricModels.compute_irf(model, Q, horizon)

        @test size(irf_array) == (horizon, n, n)
        @test !any(isnan, irf_array)
        @test any(irf_array[1, :, :] .!= 0)

        for i in 1:n, j in 1:n
            @test abs(irf_array[horizon, i, j]) < abs(irf_array[1, i, j]) + 1.0
        end
    end

    @testset "compute_Q dispatcher" begin
        rng = Xoshiro(63000)  # DGP-02: explicit rng
        Y = randn(rng, 200, 2)
        model = estimate_var(Y, 1)
        n = 2

        Q_chol = MacroEconometricModels.compute_Q(model, :cholesky; horizon=10)
        @test Q_chol == Matrix{Float64}(I, n, n)

        Q_lr = MacroEconometricModels.compute_Q(model, :long_run; horizon=10)
        @test size(Q_lr) == (n, n)

        check_func = irf -> irf[1, 1, 1] > 0
        Q_sign = MacroEconometricModels.compute_Q(model, :sign; horizon=10, check_func=check_func)
        @test size(Q_sign) == (n, n)
        irf_check = MacroEconometricModels.compute_irf(model, Q_sign, 10)
        @test irf_check[1, 1, 1] > 0

        @test_throws ArgumentError MacroEconometricModels.compute_Q(model, :invalid; horizon=10)
        @test_throws ArgumentError MacroEconometricModels.compute_Q(model, :sign; horizon=10)
    end

    @testset "identify_cholesky" begin
        rng = Xoshiro(64000)  # DGP-02: explicit rng
        Y = randn(rng, 200, 3)
        model = estimate_var(Y, 1)

        Q = identify_cholesky(model)
        @test Q ≈ I(3)
        L = cholesky_factor(model)
        @test size(L) == (3, 3)
        @test istriu(L')
        @test isapprox(L * L', model.Sigma, atol=1e-8)
    end

    @testset "identify_sign multiple draws" begin
        rng = Xoshiro(65000)  # DGP-02: explicit rng
        Y = randn(rng, 200, 2)
        model = estimate_var(Y, 1)

        check_func = irf -> irf[1, 1, 1] > 0 && irf[1, 2, 1] > 0
        Q, irf_result = identify_sign(model, check_func, 10; max_draws=5000)

        @test irf_result[1, 1, 1] > 0
        @test irf_result[1, 2, 1] > 0
        @test isapprox(Q' * Q, I(2), atol=1e-10)
    end

    @testset "identify_long_run" begin
        rng = Xoshiro(66000)  # DGP-02: explicit rng
        Y = randn(rng, 200, 2)
        model = estimate_var(Y, 1)

        Q = identify_long_run(model)
        @test size(Q) == (2, 2)

        n, p = 2, 1
        A = MacroEconometricModels.extract_ar_coefficients(model.B, n, p)
        A_sum = sum(A)
        inv_lag = inv(I(n) - A_sum)
        L = MacroEconometricModels.safe_cholesky(model.Sigma)
        C1 = inv_lag * L * Q
        @test abs(C1[1, 2]) < 0.5
    end

    @testset "irf_percentiles and irf_mean" begin
        rng = Xoshiro(67000)  # DGP-02: explicit rng
        Y = randn(rng, 200, 2)
        model = estimate_var(Y, 1)
        n = 2
        horizon = 8

        restrictions = SVARRestrictions(n;
            signs=[sign_restriction(1, 1, :positive; horizon=0)]
        )

        result = MacroEconometricModels.identify_arias(model, restrictions, horizon;
            n_draws=50, n_rotations=500)

        pct = MacroEconometricModels.irf_percentiles(result; quantiles=[0.16, 0.5, 0.84])
        @test size(pct) == (horizon, n, n, 3)

        for h in 1:horizon, i in 1:n, j in 1:n
            @test pct[h, i, j, 1] <= pct[h, i, j, 2]
            @test pct[h, i, j, 2] <= pct[h, i, j, 3]
        end

        mean_irf = MacroEconometricModels.irf_mean(result)
        @test size(mean_irf) == (horizon, n, n)
        @test !any(isnan, mean_irf)
    end

    @testset "SID-17 SignIdentifiedSet fields and irf_percentiles" begin
        rng = Xoshiro(7462)  # DGP-02: explicit rng
        model = estimate_var(randn(rng, 80, 2), 1)
        s = identify_sign(model, ir -> ir[1, 1, 1] > 0, 4; store_all=true,
                          max_draws=40, rng=Xoshiro(7462))
        @test length(s.weights) == s.n_accepted
        @test s.ess_fraction == 1
        pct = irf_percentiles(s; quantiles=[0.16, 0.5, 0.84])
        @test size(pct) == (4, 2, 2, 3)
        @test pct[:, :, :, 2] ≈ irf_median(s)
        lo, hi = irf_bounds(s)
        @test lo ≈ pct[:, :, :, 1]
        @test hi ≈ pct[:, :, :, 3]
        w = collect(Float64, 1:s.n_accepted)
        w ./= sum(w)
        ess = MacroEconometricModels._effective_sample_size(w)
        sw = SignIdentifiedSet{Float64}(s.Q_draws, s.irf_draws, s.n_accepted, s.n_total,
                                        s.acceptance_rate, s.variables, s.shocks,
                                        w, ess, ess / s.n_accepted, nothing)
        med_w = irf_median(sw)
        med_u = irf_median(s)
        @test any(abs.(med_w .- med_u) .> 1e-12)
        @test med_w[1, 1, 1] ≈ MacroEconometricModels._weighted_quantile(
            view(s.irf_draws, :, 1, 1, 1), w, 0.5)
    end
end

@testset "Generalized FEVD, Pesaran-Shin (#364/T265)" begin
    M = MacroEconometricModels

    # A stationary 3-variable VAR with CORRELATED reduced-form errors
    rng = Random.Xoshiro(11); nobs = 600
    A = [0.4 0.15 0.05; 0.10 0.35 0.10; 0.05 0.10 0.30]
    L = [1.0 0.0 0.0; 0.5 1.0 0.0; 0.3 0.4 1.0]
    Y = zeros(nobs, 3)
    for t in 2:nobs
        Y[t, :] = A * Y[t-1, :] + L * randn(rng, 3)
    end
    m = estimate_var(Y, 2)
    H = 12

    @testset "reduced-form MA recursion" begin
        Phi = M.ma_coefficients(m.B, 3, 2, 5)
        @test length(Phi) == 5
        @test Phi[1] ≈ I(3)
        Acoef = M.extract_ar_coefficients(m.B, 3, 2)
        @test Phi[2] ≈ Acoef[1]
        @test Phi[3] ≈ Acoef[1] * Phi[2] + Acoef[2] * Phi[1]
        P = M.safe_cholesky(m.Sigma)
        irf_chol = M.compute_irf(m, Matrix{Float64}(I, 3, 3), 5)
        for h in 1:5
            @test irf_chol[h, :, :] ≈ Phi[h] * P atol = 1e-10
        end
    end

    @testset "ORDER INVARIANCE — the reason to use it" begin
        g = generalized_fevd(m, H)
        c = fevd(m, H)
        perm = [3, 1, 2]; ip = invperm(perm)
        mp = estimate_var(Y[:, perm], 2)
        gp = generalized_fevd(mp, H)
        cp = fevd(mp, H)
        @test maximum(abs.(g.proportions .- gp.proportions[ip, ip, :])) < 1e-10
        @test maximum(abs.(c.proportions .- cp.proportions[ip, ip, :])) > 0.01
    end

    @testset "impact horizon has a closed form: gFEVD_ij(1) = corr(u_i,u_j)^2" begin
        g = generalized_fevd(m, H)
        D = sqrt.(diag(m.Sigma))
        R = m.Sigma ./ (D * D')
        @test g.proportions[:, :, 1] ≈ R .^ 2 atol = 1e-12
        for i in 1:3
            @test g.proportions[i, i, 1] ≈ 1.0 atol = 1e-12
        end
    end

    @testset "raw shares do not sum to one; normalized ones do" begin
        g = generalized_fevd(m, H)
        gn = generalized_fevd(m, H; normalize=true)
        @test all(g.proportions .>= -1e-14)
        rows = vec(sum(g.proportions[:, :, H]; dims=2))
        @test all(rows .> 1.0)
        @test !all(isapprox.(rows, 1.0; atol=1e-6))
        nrows = vec(sum(gn.proportions[:, :, H]; dims=2))
        @test all(isapprox.(nrows, 1.0; atol=1e-10))
        for i in 1:3, h in 1:H
            s = sum(g.proportions[i, :, h])
            s > 0 && @test gn.proportions[i, :, h] ≈ g.proportions[i, :, h] ./ s atol = 1e-12
        end
        @test size(g.proportions) == (3, 3, H)
        @test g.variables == m.varnames
        @test g.shocks == m.varnames
    end

    @testset "diagonal Sigma ⇒ gFEVD coincides with Cholesky" begin
        rng = Random.Xoshiro(3); n2 = 4000
        Y2 = zeros(n2, 2); A2 = [0.5 0.0; 0.0 0.4]
        for t in 2:n2
            Y2[t, :] = A2 * Y2[t-1, :] + randn(rng, 2)
        end
        m2 = estimate_var(Y2, 1)
        @test abs(m2.Sigma[1, 2] / sqrt(m2.Sigma[1, 1] * m2.Sigma[2, 2])) < 0.05
        g2 = generalized_fevd(m2, 10)
        c2 = fevd(m2, 10)
        @test maximum(abs.(g2.proportions .- c2.proportions)) < 5e-3
        @test all(isapprox.(vec(sum(g2.proportions[:, :, 10]; dims=2)), 1.0; atol=5e-3))
    end

    @testset "Bayesian generalized FEVD" begin
        rng = Random.Xoshiro(5); n3 = 300
        A3 = [0.4 0.1; 0.1 0.35]; Y3 = zeros(n3, 2)
        for t in 2:n3
            Y3[t, :] = A3 * Y3[t-1, :] + [1.0 0.0; 0.5 1.0] * randn(rng, 2)
        end
        post = estimate_bvar(Y3, 2; n_draws=150)
        g = generalized_fevd(post, 8)
        gn = generalized_fevd(post, 8; normalize=true)
        @test size(g.quantiles) == (2, 2, 8, 3)
        @test size(g.point_estimate) == (2, 2, 8)
        @test all(g.quantiles .<= 1 + 1e-12)
        @test all(g.quantiles .>= -1e-12)
        @test all(g.quantiles[:, :, :, 1] .<= g.quantiles[:, :, :, 2] .+ 1e-12)
        @test all(g.quantiles[:, :, :, 2] .<= g.quantiles[:, :, :, 3] .+ 1e-12)
        @test all(isapprox.(vec(sum(gn.point_estimate[:, :, 8]; dims=2)), 1.0; atol=1e-8))
        @test g.n_effective == 150 && g.n_failed == 0
        gv = generalized_fevd(estimate_var(Y3, 2), 8)
        @test maximum(abs.(g.point_estimate[:, :, 8] .- gv.proportions[:, :, 8])) < 0.1
    end

    @testset "validation and display" begin
        @test_throws ArgumentError generalized_fevd(m, 0)
        @test_throws ArgumentError generalized_fevd(m, -1)
        g = generalized_fevd(m, 4; shock_names=["a", "b", "c"])
        @test g.shocks == ["a", "b", "c"]
        io = IOBuffer(); show(io, g)
        @test occursin("Forecast Error Variance Decomposition", String(take!(io)))
        report(g)
    end
end

@testset "Wild/block bootstrap + Kilian bias correction (#370, T271)" begin
    M = MacroEconometricModels

    @testset "resampling schemes preserve what they claim to" begin
        rng = Random.Xoshiro(3)
        U = randn(rng, 200, 3)
        for sch in (:iid, :wild, :block)
            A = M._resample_residuals(U, sch, Random.Xoshiro(5); center=false, dof_adjust=false)
            @test size(A) == size(U)
            @test A == M._resample_residuals(U, sch, Random.Xoshiro(5); center=false, dof_adjust=false)
            if sch == :wild
                @test abs.(A) == abs.(U)
            elseif sch == :iid
                @test all(any(all(A[i, :] .== U[j, :]) for j in axes(U, 1)) for i in axes(A, 1))
            else
                # TC-M11: BJT (2016) position-wise centering subtracts position shift `shifts[mod1(i, ell), :]`
                ell = M._default_block_length(size(U, 1))
                shifts = M._mbb_position_shifts(U, ell)
                @test all(any(isapprox(A[i, :], U[j, :] .- shifts[mod1(i, ell), :]; atol=1e-12)
                              for j in axes(U, 1)) for i in axes(A, 1))
                # Exact BJT position-wise expectation equals mean(U; dims=1) at every within-block offset
                last_s = size(U, 1) - ell + 1
                col_mu = vec(mean(U; dims=1))
                for r in 1:ell
                    pos_mu = vec(mean(@view(U[r:(r + last_s - 1), :]); dims=1)) .- shifts[r, :]
                    @test pos_mu ≈ col_mu atol = 1e-12
                end
            end
        end
        # Default center=true removes column means before resampling (#1169)
        U_sh = U .+ [5.0 -3.0 2.0]
        A_def = M._resample_residuals(U_sh, :wild, Random.Xoshiro(5))
        @test abs.(A_def) ≈ abs.(U_sh .- mean(U_sh; dims=1)) atol = 1e-12
        @test_throws ArgumentError M._resample_residuals(U, :bogus, rng)

        Uc = randn(Random.Xoshiro(9), 4000, 2) * [1.0 0.8; 0.0 0.6]
        w = M._resample_residuals(Uc, :wild, Random.Xoshiro(11); center=false, dof_adjust=false)
        @test cor(w[:, 1], w[:, 2]) ≈ cor(Uc[:, 1], Uc[:, 2]) atol = 0.03
        @test abs.(w) ≈ abs.(Uc) atol = 1e-12

        ar = zeros(600)
        let rng = Random.Xoshiro(21)
            for t in 2:600
                ar[t] = 0.9 * ar[t-1] + randn(rng)
            end
        end
        Ua = reshape(ar, :, 1)
        ac(x) = cor(x[2:end], x[1:end-1])
        @test ac(vec(M._resample_residuals(Ua, :block, Random.Xoshiro(2);
                                           block_length=30))) > 0.6
        @test abs(ac(vec(M._resample_residuals(Ua, :iid, Random.Xoshiro(2))))) < 0.15
        @test M._default_block_length(1000) == 10
        @test M._default_block_length(1) == 1
    end

    @testset "wild weights match their moments" begin
        r = M._wild_weights(Random.Xoshiro(4), 200_000, :rademacher, Float64)
        @test all(x -> x == 1.0 || x == -1.0, r)
        @test mean(r) ≈ 0 atol = 0.01
        @test mean(r .^ 2) ≈ 1 atol = 1e-12
        mm = M._wild_weights(Random.Xoshiro(4), 400_000, :mammen, Float64)
        @test mean(mm) ≈ 0 atol = 0.01
        @test mean(mm .^ 2) ≈ 1 atol = 0.02
        @test mean(mm .^ 3) ≈ 1 atol = 0.05
        @test abs(mean(r .^ 3)) < 0.01
        @test_throws ArgumentError M._wild_weights(Random.Xoshiro(1), 5, :nope, Float64)
    end

    @testset "Kilian bias correction reduces the OLS bias" begin
        rho_true, Tn, nsim = 0.95, 60, 250
        bias_ols = Float64[]
        bias_bc = Float64[]
        for s in 1:nsim
            rng = Random.Xoshiro(1000 + s)
            y = zeros(Tn, 1)
            for t in 2:Tn
                y[t, 1] = rho_true * y[t-1, 1] + randn(rng)
            end
            m = estimate_var(y, 1; check_stability=false)
            push!(bias_ols, M.extract_ar_coefficients(m.B, 1, 1)[1][1, 1] - rho_true)
            Psi = M._estimate_var_bias(m, 60, :iid, Random.Xoshiro(7000 + s))
            Bc, _ = M._kilian_bias_correction(m.B, Psi, 1, 1)
            push!(bias_bc, M.extract_ar_coefficients(Bc, 1, 1)[1][1, 1] - rho_true)
        end
        @test mean(bias_ols) < -0.03
        @test abs(mean(bias_bc)) < abs(mean(bias_ols)) / 2
        @test sqrt(mean(bias_bc .^ 2)) < sqrt(mean(bias_ols .^ 2))
    end

    @testset "the stationarity shrinkage keeps the corrected companion stable" begin
        B = reshape([0.0, 0.9], 2, 1)
        Psi_big = reshape([0.0, -0.5], 2, 1)
        Bc, delta = M._kilian_bias_correction(B, Psi_big, 1, 1)
        @test delta < 1.0
        @test maximum(abs.(eigvals(M.companion_matrix(Bc, 1, 1)))) < 1.0
        Bc2, d2 = M._kilian_bias_correction(B, reshape([0.0, 0.01], 2, 1), 1, 1)
        @test d2 == 1.0
        @test M.extract_ar_coefficients(Bc2, 1, 1)[1][1, 1] ≈ 0.89 rtol = 1e-12
        Bexp = reshape([0.0, 1.2], 2, 1)
        Bc3, d3 = M._kilian_bias_correction(Bexp, Psi_big, 1, 1)
        @test d3 == 0.0 && Bc3 == Bexp
    end

    @testset "IRF bands: default unchanged, all schemes valid and reproducible" begin
        rng = Random.Xoshiro(42)
        Y = randn(rng, 200, 2)
        for t in 2:200
            Y[t, :] = [0.5 0.1; 0.2 0.4] * Y[t-1, :] + 0.5 * randn(rng, 2)
        end
        mv = estimate_var(Y, 2)
        base = irf(mv, 12; ci_method=:bootstrap, n_boot=80, seed=1)
        iid = irf(mv, 12; ci_method=:bootstrap, n_boot=80, seed=1, bootstrap=:iid)
        @test iid.ci_lower == base.ci_lower && iid.ci_upper == base.ci_upper
        for sch in (:wild, :block)
            r = irf(mv, 12; ci_method=:bootstrap, n_boot=80, seed=1, bootstrap=sch)
            @test all(isfinite, r.ci_lower) && all(isfinite, r.ci_upper)
            @test mean(r.ci_lower .<= r.values .<= r.ci_upper) > 0.8
            @test all(r.ci_lower .<= r.ci_upper)
            @test r.values == base.values
            @test r.ci_lower != base.ci_lower
        end
        bc = irf(mv, 12; ci_method=:bootstrap, n_boot=80, seed=1, bias_correct=true, bias_reps=40)
        @test maximum(bc.ci_upper .- bc.ci_lower) > 0.05
        @test all(bc.ci_lower .<= bc.ci_upper)
        @test all(isfinite, bc.values)
        @test bc.values[1, 1, 2] == 0.0
        @test maximum(abs, bc.values[1, :, :] .- 0.5 * I(2)) < 0.1
        @test bc.values[1, :, :] == base.values[1, :, :]
        @test size(bc.values) == size(base.values)
        @test maximum(abs, bc.values .- base.values) > 1e-10
        @test_throws ArgumentError irf(mv, 12; ci_method=:none, bias_correct=true)
        @test irf(mv, 12; ci_method=:bootstrap, n_boot=40, seed=99, bootstrap=:wild).ci_lower ==
              irf(mv, 12; ci_method=:bootstrap, n_boot=40, seed=99, bootstrap=:wild).ci_lower
        @test_throws ArgumentError irf(mv, 6; ci_method=:bootstrap, n_boot=10, bootstrap=:bogus)
        @test irf(mv, 6; ci_method=:bootstrap, n_boot=10, seed=3,
                  bootstrap=:wild).manifest.settings["bootstrap"] == "wild"
    end
end
