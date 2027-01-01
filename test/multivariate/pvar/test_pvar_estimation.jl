# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Panel VAR estimation: GMM extensions, panel transforms, instruments, FD/FOD/System/:m_step GMM,
# FE-OLS, short T_i, predetermined/exogenous variables, and PCA instrument reduction.

using Test, MacroEconometricModels, Random, DataFrames, LinearAlgebra, Statistics, Distributions

const _PVAR_A1_EST = Dict{Int,Matrix{Float64}}(
    1 => reshape([0.8], 1, 1),
    2 => [0.8 0.15; 0.05 0.7],
    3 => [0.8 0.1 0.0; 0.05 0.7 0.1; 0.0 0.05 0.6])

function _make_panel_dgp(; N=30, T_total=25, m=3, p=1, rng=Xoshiro(123), A1=nothing)
    A = A1 === nothing ? _PVAR_A1_EST[m] : Matrix{Float64}(A1)
    d = dgp_panel_var(rng; A1=A, N=N, T=T_total, mu_sd=1.0,
                      Sigma=Matrix(0.01 * I, m, m))
    df = DataFrame(d.Y, ["y$i" for i in 1:m])
    df.id = d.id
    df.time = d.time
    pd = xtset(df, :id, :time)
    (pd=pd, A1=d.A1, N=N, T_total=T_total, m=m)
end

function _make_panel_with_extras(; N=20, T_total=20, rng=Xoshiro(9004))
    m = 2
    A1 = 0.3 * I(m) + 0.05 * randn(rng, m, m)
    F = eigvals(A1)
    while maximum(abs.(F)) >= 0.95
        A1 *= 0.8
        F = eigvals(A1)
    end
    data_mat = zeros(N * T_total, m + 2)
    for i in 1:N
        mu_i = randn(rng, m)
        offset = (i - 1) * T_total
        data_mat[offset + 1, 1:m] = mu_i + 0.1 * randn(rng, m)
        for t in 2:T_total
            data_mat[offset + t, 1:m] = mu_i + A1 * data_mat[offset + t - 1, 1:m] + 0.1 * randn(rng, m)
        end
        for t in 1:T_total
            data_mat[offset + t, m+1] = 0.5 * (t > 1 ? data_mat[offset + max(t-1,1), 1] : 0.0) + randn(rng)
            data_mat[offset + t, m+2] = 2.0 + 0.3 * randn(rng)
        end
    end
    df = DataFrame(data_mat, ["y1", "y2", "predet1", "exog1"])
    df.id = repeat(1:N, inner=T_total)
    df.time = repeat(1:T_total, outer=N)
    xtset(df, :id, :time)
end

function _make_short_panel(; N=40, T_total=8, m=2, rng=Xoshiro(9005))
    A1 = 0.25 * I(m)
    data_mat = zeros(N * T_total, m)
    for i in 1:N
        mu_i = randn(rng, m)
        offset = (i - 1) * T_total
        data_mat[offset + 1, :] = mu_i + 0.1 * randn(rng, m)
        for t in 2:T_total
            data_mat[offset + t, :] = mu_i + A1 * data_mat[offset + t - 1, :] + 0.2 * randn(rng, m)
        end
    end
    df = DataFrame(data_mat, ["y$i" for i in 1:m])
    df.id = repeat(1:N, inner=T_total)
    df.time = repeat(1:T_total, outer=N)
    xtset(df, :id, :time)
end

@testset "GMM Extensions" begin
    rng = Xoshiro(42)

    @testset "linear_gmm_solve known system" begin
        k, q = 3, 5
        X = randn(rng, 100, k)
        beta_true = [1.0, -2.0, 0.5]
        y = X * beta_true + 0.01 * randn(rng, 100)
        Z = hcat(X, randn(rng, 100, q - k))
        beta_hat = MacroEconometricModels.linear_gmm_solve(Z' * X, Z' * y, inv(Z' * Z / 100))
        @test length(beta_hat) == k
        @test isapprox(beta_hat, beta_true, atol=0.1)
    end

    @testset "linear_gmm_solve vector vs matrix S_Zy" begin
        rng = Xoshiro(99)
        S_ZX = randn(rng, 4, 2)
        S_Zy_vec = randn(rng, 4)
        S_Zy_mat = reshape(S_Zy_vec, :, 1)
        W = Matrix(1.0I, 4, 4)
        @test isapprox(MacroEconometricModels.linear_gmm_solve(S_ZX, S_Zy_vec, W),
                       MacroEconometricModels.linear_gmm_solve(S_ZX, S_Zy_mat, W), atol=1e-12)
    end

    @testset "gmm_sandwich_vcov dimensions" begin
        rng = Xoshiro(77)
        q, k = 5, 3
        S_ZX = randn(rng, q, k)
        W = Matrix(1.0I, q, q)
        D_e = randn(rng, q, q)
        D_e = D_e' * D_e
        V = MacroEconometricModels.gmm_sandwich_vcov(S_ZX, W, D_e)
        @test size(V) == (k, k)
        @test all(diag(V) .>= 0)
    end

    @testset "andrews_lu_mmsc" begin
        mmsc = andrews_lu_mmsc(10.0, 20, 5, 1000)
        @test haskey(mmsc, :bic) && haskey(mmsc, :aic) && haskey(mmsc, :hqic)
        @test mmsc.aic == 10.0 - 15 * 2
        @test mmsc.bic < mmsc.aic
        @test andrews_lu_mmsc(Float32(10), 20, 5, 1000).bic isa Float32
    end
end

@testset "Panel Transforms" begin
    rng = Xoshiro(55)

    @testset "first difference" begin
        Y = [1.0 2.0; 3.0 5.0; 6.0 9.0]
        fd = MacroEconometricModels._panel_first_difference(Y)
        @test size(fd) == (2, 2)
        @test fd[1, :] == [2.0, 3.0]
        @test fd[2, :] == [3.0, 4.0]

        Yr = randn(rng, 20, 3)
        @test MacroEconometricModels._panel_first_difference(Yr) ≈ Yr[2:end, :] - Yr[1:end-1, :]
    end

    @testset "FOD" begin
        @test size(MacroEconometricModels._panel_fod(randn(rng, 10, 2))) == (9, 2)
        fod = MacroEconometricModels._panel_fod([1.0; 2.0; 3.0;;])
        @test size(fod) == (2, 1)
        @test fod[1, 1] ≈ sqrt(2/3) * (1.0 - 2.5)
        @test fod[2, 1] ≈ sqrt(1/2) * (2.0 - 3.0)

        fod_eps = MacroEconometricModels._panel_fod(randn(Xoshiro(88), 100, 1))
        @test abs(cor(fod_eps[1:end-1, 1], fod_eps[2:end, 1])) < 0.3
    end

    @testset "demean & panel lag" begin
        dm = MacroEconometricModels._panel_demean([1.0 4.0; 2.0 5.0; 3.0 6.0])
        @test all(abs.(mean(dm, dims=1)) .< 1e-12)
        @test dm ≈ [-1.0 -1.0; 0.0 0.0; 1.0 1.0]

        X = MacroEconometricModels._panel_lag(Float64[1 2; 3 4; 5 6; 7 8; 9 10], 2)
        @test size(X) == (3, 4)
        @test X[1, 1:2] == [3.0, 4.0]
        @test X[1, 3:4] == [1.0, 2.0]
        @test_throws ArgumentError MacroEconometricModels._panel_lag(randn(rng, 2, 3), 3)
    end
end

@testset "Instruments" begin
    rng = Xoshiro(66)

    Y = randn(rng, 15, 2)
    Z_p2 = MacroEconometricModels._build_instruments_fd(Y, 2, 2)
    @test size(Z_p2, 1) == 12 && size(Z_p2, 2) > 0

    Z_full = MacroEconometricModels._build_instruments_fd(Y, 1, 2)
    Z_coll = MacroEconometricModels._build_instruments_fd(Y, 1, 2; collapse=true)
    @test size(Z_full, 1) == size(Z_coll, 1) && size(Z_coll, 2) <= size(Z_full, 2)

    Y20 = randn(rng, 20, 2)
    Z_all = MacroEconometricModels._build_instruments_fd(Y20, 1, 2; min_lag=2, max_lag=99)
    Z_trunc = MacroEconometricModels._build_instruments_fd(Y20, 1, 2; min_lag=2, max_lag=3)
    @test size(Z_trunc, 2) <= size(Z_all, 2)

    Z_sys = MacroEconometricModels._build_instruments_system(Y, 1, 2)
    @test size(Z_sys, 1) == 2 * 13

    Z_pca = MacroEconometricModels._pca_reduce_instruments(randn(Xoshiro(111), 50, 100); max_components=10)
    @test size(Z_pca) == (50, 10)
end

@testset "GMM Estimation" begin
    dgp = _make_panel_dgp(N=30, T_total=25, m=3, p=1)
    pd = dgp.pd

    @testset "FD-GMM onestep, twostep, FOD, System GMM, multi-lag, collapse, subset" begin
        m1 = estimate_pvar(pd, 1; steps=:one_step)
        @test m1 isa PVARModel
        @test m1.m == 3 && m1.p == 1 && m1.method == :fd_gmm
        @test m1.transformation == :fd && m1.steps == :one_step && m1.n_groups == 30
        @test size(m1.Phi) == (3, 3) && size(m1.se) == (3, 3) && all(m1.se .>= 0)

        m2 = estimate_pvar(pd, 1; steps=:two_step)
        @test m2.steps == :two_step && m2.n_instruments > 0 && size(m2.Phi) == (3, 3)

        mfod = estimate_pvar(pd, 1; transformation=:fod, steps=:one_step)
        @test mfod.transformation == :fod && mfod.m == 3

        msys = estimate_pvar(pd, 1; system_instruments=true, steps=:two_step)
        @test msys.method == :system_gmm && msys.n_instruments > 0

        mp2 = estimate_pvar(pd, 2; steps=:one_step)
        @test mp2.p == 2 && size(mp2.Phi) == (3, 6)

        @test estimate_pvar(pd, 1; steps=:one_step, collapse=true) isa PVARModel

        msub = estimate_pvar(pd, 1; dependent_vars=["y1", "y2"], steps=:one_step)
        @test msub.m == 2 && msub.varnames == ["y1", "y2"]

        @test_throws ArgumentError estimate_pvar(pd, 0)
        @test_throws ArgumentError estimate_pvar(pd, 1; transformation=:bad)
        @test_throws ArgumentError estimate_pvar(pd, 1; steps=:bad)
    end

    @testset "DGP coefficient recovery & Nickell bias" begin
        dgp_large = _make_panel_dgp(N=50, T_total=100, m=2, p=1, rng=Xoshiro(200))
        model = estimate_pvar_feols(dgp_large.pd, 1)
        @test norm(model.Phi[:, 1:2] - dgp_large.A1) / norm(dgp_large.A1) < 0.3

        d = _make_panel_dgp(N=200, T_total=25, m=2, p=1, rng=Xoshiro(1))
        md = estimate_pvar(d.pd, 1; steps=:two_step)
        @test maximum(abs, (md.Phi - d.A1) ./ md.se) < 2

        d_short = _make_panel_dgp(N=200, T_total=15, m=2, p=1, rng=Xoshiro(3),
                                  A1=[0.5 0.15; 0.05 0.4])
        fe = estimate_pvar_feols(d_short.pd, 1)
        @test (d_short.A1 - fe.Phi)[1, 1] > 0.04
        md_s = estimate_pvar(d_short.pd, 1; steps=:two_step, collapse=true)
        @test maximum(abs, (md_s.Phi - d_short.A1) ./ md_s.se) < 2
    end
end

@testset "FE-OLS" begin
    dgp = _make_panel_dgp(N=30, T_total=25, m=3, p=1)
    pd = dgp.pd

    m1 = estimate_pvar_feols(pd, 1)
    @test m1 isa PVARModel && m1.method == :fe_ols && m1.transformation == :demean
    @test m1.m == 3 && m1.p == 1 && size(m1.Phi) == (3, 3)
    @test all(m1.se .>= 0) && all(isfinite.(m1.se))

    m2 = estimate_pvar_feols(pd, 2)
    @test m2.p == 2 && size(m2.Phi) == (3, 6)

    msub = estimate_pvar_feols(pd, 1; dependent_vars=["y1", "y3"])
    @test msub.m == 2 && msub.varnames == ["y1", "y3"]

    @test_throws ArgumentError estimate_pvar_feols(pd, 0)
end

@testset "PVAR :m_step iterated GMM" begin
    dgp = _make_panel_dgp(N=25, T_total=20, m=2, p=1, rng=Xoshiro(9010))
    pd = dgp.pd

    m1 = estimate_pvar(pd, 1; steps=:m_step, max_iter=25)
    @test m1 isa PVARModel && m1.steps == :m_step && m1.method == :fd_gmm
    @test size(m1.Phi) == (2, 2) && all(isfinite.(m1.se)) && all(m1.se .>= 0)

    mfod = estimate_pvar(pd, 1; steps=:m_step, transformation=:fod, max_iter=15)
    @test mfod.steps == :m_step && mfod.transformation == :fod && size(mfod.Phi) == (2, 2)

    m_early = estimate_pvar(pd, 1; steps=:m_step, max_iter=1)
    @test m_early isa PVARModel && m_early.steps == :m_step

    mp2 = estimate_pvar(pd, 2; steps=:m_step, max_iter=10)
    @test mp2.p == 2 && size(mp2.Phi) == (2, 4)
end

@testset "PVAR System GMM Variants" begin
    dgp = _make_panel_dgp(N=25, T_total=20, m=2, p=1, rng=Xoshiro(9020),
                          A1=[0.35 0.05; 0.05 0.30])
    pd = dgp.pd

    m2 = estimate_pvar(pd, 1; system_instruments=true, steps=:two_step)
    @test m2 isa PVARModel && m2.method == :system_gmm && m2.steps == :two_step
    @test m2.system_constant == true && m2.n_instruments > 0 && size(m2.Phi) == (2, 3)
    @test all(isfinite.(m2.Phi)) && maximum(abs, eigvals(m2.Phi[:, 1:2])) < 1

    m1 = estimate_pvar(pd, 1; system_instruments=true, steps=:one_step)
    @test m1.method == :system_gmm && m1.steps == :one_step && size(m1.Phi) == (2, 3)

    mm = estimate_pvar(pd, 1; system_instruments=true, steps=:m_step, max_iter=10)
    @test mm.method == :system_gmm && mm.steps == :m_step && size(mm.Phi) == (2, 3)

    mnc = estimate_pvar(pd, 1; system_instruments=true, system_constant=false, steps=:one_step)
    @test mnc.method == :system_gmm && mnc.system_constant == false && size(mnc.Phi) == (2, 2)

    mc = estimate_pvar(pd, 1; system_instruments=true, collapse=true, steps=:two_step)
    @test mc isa PVARModel && mc.method == :system_gmm && size(mc.Phi) == (2, 3)

    j = test_hansen_j(m2)
    @test j isa PVARTestResult && j.statistic >= 0 && 0 <= j.pvalue <= 1

    @testset "System GMM nonzero-mean recovery (RP-C9 / MV1-C09)" begin
        rng = Xoshiro(9201)
        N, Tt = 160, 8
        A_true = [0.45 0.10; 0.05 0.40]
        c_true = [5.0, -3.0]
        y_eq = (I - A_true) \ c_true
        rows = zeros(N * Tt, 2)
        for i in 1:N
            mu_i = 0.5 .* randn(rng, 2)
            off = (i - 1) * Tt
            y_cur = (I - A_true) \ (c_true .+ mu_i) .+ 0.5 .* randn(rng, 2)
            for _ in 1:15
                y_cur = c_true .+ mu_i .+ A_true * y_cur .+ 0.5 .* randn(rng, 2)
            end
            rows[off + 1, :] = y_cur
            for t in 2:Tt
                rows[off + t, :] = c_true .+ mu_i .+ A_true * rows[off + t - 1, :] .+ 0.5 .* randn(rng, 2)
            end
        end
        df = DataFrame(id=repeat(1:N, inner=Tt), time=repeat(1:Tt, outer=N),
                       y1=rows[:, 1], y2=rows[:, 2])
        pd_c = xtset(df, :id, :time)
        ms = estimate_pvar(pd_c, 1; system_instruments=true, system_constant=true,
                           collapse=true, steps=:two_step)
        @test size(ms.Phi) == (2, 3)
        @test maximum(abs, ms.Phi[:, 1:2] - A_true) < 0.12
        @test maximum(abs, ms.Phi[:, 3] - c_true) < 1.2
        @test test_hansen_j(ms).pvalue > 0.05
    end

    @testset "Unbalanced System GMM preserves Z_lev & block-diag H (MV1-H07)" begin
        rng = Xoshiro(9202)
        N = 100
        A_true = [0.45 0.08; 0.04 0.35]
        ids = Int[]; ts = Int[]; y1s = Float64[]; y2s = Float64[]
        for i in 1:N
            Ti = i <= 40 ? 6 : (i <= 75 ? 8 : 10)
            mu_i = 0.4 .* randn(rng, 2)
            y_cur = (I - A_true) \ mu_i .+ 0.5 .* randn(rng, 2)
            for _ in 1:10
                y_cur = mu_i .+ A_true * y_cur .+ 0.5 .* randn(rng, 2)
            end
            for t in 1:Ti
                if t > 1
                    y_cur = mu_i .+ A_true * y_cur .+ 0.5 .* randn(rng, 2)
                end
                push!(ids, i); push!(ts, t); push!(y1s, y_cur[1]); push!(y2s, y_cur[2])
            end
        end
        pd_u = xtset(DataFrame(id=ids, time=ts, y1=y1s, y2=y2s), :id, :time)
        mu = estimate_pvar(pd_u, 1; system_instruments=true, collapse=false,
                           max_lag_endo=3, steps=:two_step)
        @test size(mu.Phi) == (2, 3)
        # Level-equation constant column at the rightmost position must be active for EVERY unit
        @test all(Z -> any(!iszero, Z[:, end]), mu.instruments)
        @test maximum(abs, mu.Phi[:, 1:2] - A_true) < 0.15
    end
end

@testset "PVAR Short Ti, Predetermined/Exogenous Vars & PCA Instruments" begin
    @testset "Short Ti" begin
        pd_short = _make_short_panel(N=40, T_total=8, m=2, rng=Xoshiro(9050))
        m1 = estimate_pvar(pd_short, 1; steps=:one_step)
        @test m1 isa PVARModel && m1.m == 2 && m1.p == 1 && m1.obs_per_group.min > 0

        m2 = estimate_pvar(pd_short, 1; steps=:two_step)
        @test m2 isa PVARModel && all(isfinite.(m2.se)) && all(m2.se .>= 0)

        ms = estimate_pvar(pd_short, 1; system_instruments=true, steps=:one_step)
        @test ms.method == :system_gmm && ms.n_instruments > 0

        mf = estimate_pvar_feols(pd_short, 1)
        @test mf isa PVARModel && mf.method == :fe_ols
    end

    @testset "Predetermined & Exogenous Variables" begin
        pd = _make_panel_with_extras(N=20, T_total=20, rng=Xoshiro(9060))

        mp = estimate_pvar(pd, 1; dependent_vars=["y1", "y2"], predet_vars=["predet1"], steps=:one_step)
        @test mp.m == 2 && mp.n_predet == 1 && mp.predet_names == ["predet1"] && size(mp.Phi, 2) == 3

        me = estimate_pvar(pd, 1; dependent_vars=["y1", "y2"], exog_vars=["exog1"], steps=:one_step)
        @test me.n_exog == 1 && me.exog_names == ["exog1"] && size(me.Phi, 2) == 3

        mb = estimate_pvar(pd, 1; dependent_vars=["y1", "y2"], predet_vars=["predet1"],
                           exog_vars=["exog1"], steps=:two_step)
        @test mb.n_predet == 1 && mb.n_exog == 1 && size(mb.Phi, 2) == 4

        mfp = estimate_pvar_feols(pd, 1; dependent_vars=["y1", "y2"], predet_vars=["predet1"])
        @test mfp.n_predet == 1 && size(mfp.Phi, 2) == 3

        mfe = estimate_pvar_feols(pd, 1; dependent_vars=["y1", "y2"], exog_vars=["exog1"])
        @test mfe.n_exog == 1

        @test_throws ArgumentError estimate_pvar(pd, 1; dependent_vars=["y1", "y2"], predet_vars=["nonexistent"])
        @test_throws ArgumentError estimate_pvar(pd, 1; dependent_vars=["y1", "y2"], exog_vars=["nonexistent"])
        @test_throws ArgumentError estimate_pvar_feols(pd, 1; dependent_vars=["y1", "y2"], exog_vars=["nonexistent"])
        @test_throws ArgumentError estimate_pvar_feols(pd, 1; dependent_vars=["y1", "y2"], predet_vars=["nonexistent"])
    end

    @testset "PCA Instrument Reduction & Stacked Cross-Entity SVD (MV1-C10)" begin
        rng = Xoshiro(9131)
        A1_pca = [0.55 0.10; 0.05 0.45]
        d_pca = dgp_panel_var(rng; A1=A1_pca, N=120, T=12, mu_sd=0.5,
                              Sigma=Matrix(0.25 * I, 2, 2))
        df_pca = DataFrame(d_pca.Y, ["y1", "y2"])
        df_pca.id = d_pca.id; df_pca.time = d_pca.time
        pd_pca = xtset(df_pca, :id, :time)
        m_auto = estimate_pvar(pd_pca, 1; pca_instruments=true, pca_max_components=0, steps=:two_step)
        @test m_auto isa PVARModel && m_auto.n_instruments > 0
        @test maximum(abs, m_auto.Phi - A1_pca) < 0.15
        m_fix = estimate_pvar(pd_pca, 1; pca_instruments=true, pca_max_components=6, steps=:two_step)
        @test m_fix isa PVARModel && m_fix.n_instruments == 6
        @test maximum(abs, m_fix.Phi - A1_pca) < 0.15
        @test all(m_fix.se .< 0.15)
    end

    @testset "Exogenous instruments identification (RP-C2 / MV1-C09)" begin
        rng = Xoshiro(9132)
        N, Tt = 150, 8
        A_true = [0.45 0.05; 0.05 0.40]
        B_true = [0.8 -0.4; -0.3 0.7]
        n = N * Tt
        x1 = randn(rng, n); x2 = randn(rng, n)
        Y = zeros(n, 2)
        for i in 1:N
            mu_i = 0.5 .* randn(rng, 2)
            off = (i - 1) * Tt
            Y[off + 1, :] = mu_i .+ B_true * [x1[off + 1], x2[off + 1]] .+ 0.5 .* randn(rng, 2)
            for t in 2:Tt
                Y[off + t, :] = mu_i .+ A_true * Y[off + t - 1, :] .+
                                B_true * [x1[off + t], x2[off + t]] .+ 0.5 .* randn(rng, 2)
            end
        end
        df = DataFrame(id=repeat(1:N, inner=Tt), time=repeat(1:Tt, outer=N),
                       y1=Y[:, 1], y2=Y[:, 2], x1=x1, x2=x2)
        pd_ex = xtset(df, :id, :time)
        m_base = estimate_pvar(pd_ex, 1; dependent_vars=["y1", "y2"],
                               collapse=true, max_lag_endo=4, steps=:two_step)
        m_ex = estimate_pvar(pd_ex, 1; dependent_vars=["y1", "y2"],
                             exog_vars=["x1", "x2"], collapse=true, max_lag_endo=4, steps=:two_step)
        @test m_ex.n_instruments == m_base.n_instruments + 2
        @test maximum(abs, m_ex.Phi[:, 1:2] - A_true) < 0.12
        @test maximum(abs, m_ex.Phi[:, 3:4] - B_true) < 0.12
        @test all(m_ex.se .< 0.15)
    end

    @testset "FOD min_lag_endo=1 alignment & FE-OLS Sigma DoF (MV1-H06, MED-06)" begin
        rng = Xoshiro(9133)
        # Direct instrument check: FOD row 1 (t=2) with min_lag=1 uses y_1 (strictly lagged), not y_2
        Y_toy = reshape(Float64[10.0, 20.0, 30.0, 40.0, 50.0], 5, 1)
        Z_fod = MacroEconometricModels._build_instruments_fd(Y_toy, 1, 1;
                    min_lag=1, max_lag=1, collapse=true, transformation=:fod)
        @test size(Z_fod) == (3, 1)
        @test Z_fod[:, 1] == [10.0, 20.0, 30.0]

        # End-to-end recovery under FOD with min_lag_endo=1 (valid Arellano-Bover instrument)
        dgp_f = _make_panel_dgp(N=150, T_total=10, m=2, p=1, rng=rng,
                                A1=[0.50 0.10; 0.05 0.40])
        m_fod1 = estimate_pvar(dgp_f.pd, 1; transformation=:fod, min_lag_endo=1,
                               collapse=true, steps=:two_step)
        @test maximum(abs, m_fod1.Phi - dgp_f.A1) < 0.12
        @test test_hansen_j(m_fod1).pvalue > 0.05

        # MED-06: FE-OLS Sigma uses residual DoF (total_obs - N - K)
        m_fe = estimate_pvar_feols(dgp_f.pd, 1)
        E_stack = vcat(m_fe.residuals_transformed...)
        dof_fe = m_fe.n_obs - m_fe.n_groups - size(m_fe.Phi, 2)
        @test m_fe.Sigma ≈ (E_stack' * E_stack) ./ dof_fe rtol=1e-10
    end

    @testset "#1171 FOD default min_lag_endo=1 vs FD default min_lag_endo=2" begin
        rng = Xoshiro(11710)
        dgp_p = _make_panel_dgp(N=200, T_total=8, m=2, p=1, rng=rng,
                                A1=[0.50 0.10; 0.05 0.40])
        m_fod_def = estimate_pvar(dgp_p.pd, 1; transformation=:fod, steps=:two_step)
        m_fod_1 = estimate_pvar(dgp_p.pd, 1; transformation=:fod, steps=:two_step, min_lag_endo=1)
        m_fod_2 = estimate_pvar(dgp_p.pd, 1; transformation=:fod, steps=:two_step, min_lag_endo=2)
        m_fd_def = estimate_pvar(dgp_p.pd, 1; transformation=:fd, steps=:two_step)
        m_fd_2 = estimate_pvar(dgp_p.pd, 1; transformation=:fd, steps=:two_step, min_lag_endo=2)

        @test m_fod_def.min_lag_endo == 1
        @test m_fod_def.Phi == m_fod_1.Phi
        @test m_fod_def.Sigma == m_fod_1.Sigma
        @test m_fod_def.se == m_fod_1.se
        @test m_fod_def.n_instruments == m_fod_1.n_instruments

        @test m_fd_def.min_lag_endo == 2
        @test m_fd_def.Phi == m_fd_2.Phi
        @test m_fd_def.se == m_fd_2.se
        @test m_fd_def.n_instruments == m_fd_2.n_instruments

        # Explicit min_lag_endo=2 with :fod is honored (strictly fewer instruments than default 1)
        @test m_fod_2.min_lag_endo == 2
        @test m_fod_2.n_instruments < m_fod_def.n_instruments
        @test_throws ArgumentError estimate_pvar(dgp_p.pd, 1; transformation=:fod, min_lag_endo=0)

        # Balanced stationary panel: default :fod matches :fd efficiency
        @test maximum(abs, m_fod_def.Phi - m_fd_def.Phi) < 0.05
        @test maximum(abs, m_fod_def.se - m_fd_def.se) < 0.02
        @test maximum(abs, m_fod_def.Phi - dgp_p.A1) < 0.12
    end
end
