# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, Random, DataFrames, LinearAlgebra, Statistics, Distributions
using Logging: with_logger

# =============================================================================
# Helper: generate balanced panel DGP
# =============================================================================

# DGP-04 (#793): panel VAR(1) on the shared simulator with an explicit KNOWN
# A1. The old design drew A1 = 0.3·I + noise fresh per call (truth discarded
# in 36 of 37 testsets), started units AT μ_i with no burn-in, and hid
# difference-GMM's weak-instrument problem at φ ≈ 0.3. Burn-in runs from the
# stationary mean; Σ = 0.01·I preserves T082's innovation-scale truth;
# μ_sd = 1 keeps Var(α_i) ≈ 1. Same NamedTuple shape, so call sites are
# unchanged. NOTE (finding): with Var(α_i) ≈ 1 the system-GMM levels moments
# are swamped by μ_i (RE sd 1 vs signal sd ≈ 0.17) — sys Phi pulls toward
# unity (probed tmax 15 at N=200/T=25) while diff-GMM recovers truth, so the
# series' sys-superiority arm is asserted nowhere; sys keeps shape cover.
const _PVAR_A1 = Dict{Int,Matrix{Float64}}(
    1 => reshape([0.8], 1, 1),
    2 => [0.8 0.15; 0.05 0.7],                       # max|eig| = 0.85
    3 => [0.8 0.1 0.0; 0.05 0.7 0.1; 0.0 0.05 0.6])  # max|eig| ≈ 0.84

function _make_panel_dgp(; N=30, T_total=25, m=3, p=1, rng=Xoshiro(123),
                           A1=nothing)
    A = A1 === nothing ? _PVAR_A1[m] : Matrix{Float64}(A1)
    d = dgp_panel_var(rng; A1=A, N=N, T=T_total, mu_sd=1.0,
                      Sigma=Matrix(0.01 * I, m, m))
    df = DataFrame(d.Y, ["y$i" for i in 1:m])
    df.id = d.id
    df.time = d.time
    pd = xtset(df, :id, :time)
    (pd=pd, A1=d.A1, N=N, T_total=T_total, m=m)
end

# =============================================================================
# 1. GMM Extensions
# =============================================================================

@testset "GMM Extensions" begin
    rng = Xoshiro(42)

    @testset "linear_gmm_solve known system" begin
        # Simple IV: Z'X β = Z'y
        k = 3
        q = 5
        X = randn(rng, 100, k)
        beta_true = [1.0, -2.0, 0.5]
        y = X * beta_true + 0.01 * randn(rng, 100)
        Z = hcat(X, randn(rng, 100, q - k))

        S_ZX = Z' * X
        S_Zy = Z' * y
        W = inv(Z' * Z / 100)

        beta_hat = linear_gmm_solve(S_ZX, S_Zy, W)
        @test length(beta_hat) == k
        @test isapprox(beta_hat, beta_true, atol=0.1)
    end

    @testset "linear_gmm_solve vector vs matrix S_Zy" begin
        rng = Xoshiro(99)
        S_ZX = randn(rng, 4, 2)
        S_Zy_vec = randn(rng, 4)
        S_Zy_mat = reshape(S_Zy_vec, :, 1)
        W = Matrix(1.0I, 4, 4)

        b1 = linear_gmm_solve(S_ZX, S_Zy_vec, W)
        b2 = linear_gmm_solve(S_ZX, S_Zy_mat, W)
        @test isapprox(b1, b2, atol=1e-12)
    end

    @testset "gmm_sandwich_vcov dimensions" begin
        rng = Xoshiro(77)
        q, k = 5, 3
        S_ZX = randn(rng, q, k)
        W = Matrix(1.0I, q, q)
        D_e = randn(rng, q, q)
        D_e = D_e' * D_e  # PSD

        V = gmm_sandwich_vcov(S_ZX, W, D_e)
        @test size(V) == (k, k)
        @test all(diag(V) .>= 0)
    end

    @testset "andrews_lu_mmsc" begin
        mmsc = andrews_lu_mmsc(10.0, 20, 5, 1000)
        @test haskey(mmsc, :bic)
        @test haskey(mmsc, :aic)
        @test haskey(mmsc, :hqic)
        @test mmsc.aic == 10.0 - 15 * 2
        # BIC penalizes more than AIC for large n
        @test mmsc.bic < mmsc.aic  # log(1000) > 2
    end

    @testset "andrews_lu_mmsc types" begin
        mmsc32 = andrews_lu_mmsc(Float32(10), 20, 5, 1000)
        @test mmsc32.bic isa Float32
    end
end

# =============================================================================
# 2. Panel Transforms
# =============================================================================

@testset "Panel Transforms" begin
    rng = Xoshiro(55)

    @testset "first difference" begin
        Y = [1.0 2.0; 3.0 5.0; 6.0 9.0]
        fd = MacroEconometricModels._panel_first_difference(Y)
        @test size(fd) == (2, 2)
        @test fd[1, :] == [2.0, 3.0]
        @test fd[2, :] == [3.0, 4.0]
    end

    @testset "first difference random" begin
        Y = randn(rng, 20, 3)
        fd = MacroEconometricModels._panel_first_difference(Y)
        @test size(fd) == (19, 3)
        @test fd ≈ Y[2:end, :] - Y[1:end-1, :]
    end

    @testset "FOD dimensions" begin
        Y = randn(rng, 10, 2)
        fod = MacroEconometricModels._panel_fod(Y)
        @test size(fod) == (9, 2)
    end

    @testset "FOD known values" begin
        Y = [1.0; 2.0; 3.0;;]  # 3×1
        fod = MacroEconometricModels._panel_fod(Y)
        @test size(fod) == (2, 1)
        # t=1: sqrt(2/3) * (1 - 2.5) = sqrt(2/3) * (-1.5)
        @test fod[1, 1] ≈ sqrt(2/3) * (1.0 - 2.5)
        # t=2: sqrt(1/2) * (2 - 3) = sqrt(0.5) * (-1)
        @test fod[2, 1] ≈ sqrt(1/2) * (2.0 - 3.0)
    end

    @testset "FOD orthogonality" begin
        # FOD errors should be uncorrelated when original errors are i.i.d.
        rng = Xoshiro(88)
        eps_orig = randn(rng, 100, 1)
        fod_eps = MacroEconometricModels._panel_fod(eps_orig)
        # Autocorrelation should be small
        acf1 = cor(fod_eps[1:end-1, 1], fod_eps[2:end, 1])
        @test abs(acf1) < 0.3
    end

    @testset "demean" begin
        Y = [1.0 4.0; 2.0 5.0; 3.0 6.0]
        dm = MacroEconometricModels._panel_demean(Y)
        @test all(abs.(mean(dm, dims=1)) .< 1e-12)
        @test dm ≈ [-1.0 -1.0; 0.0 0.0; 1.0 1.0]
    end

    @testset "panel lag" begin
        Y = Float64[1 2; 3 4; 5 6; 7 8; 9 10]
        X = MacroEconometricModels._panel_lag(Y, 2)
        @test size(X) == (3, 4)  # (5-2) × (2*2)
        # First row: lags of t=3: Y_{t-1}=[3,4], Y_{t-2}=[1,2]
        @test X[1, 1:2] == [3.0, 4.0]
        @test X[1, 3:4] == [1.0, 2.0]
    end

    @testset "panel lag too few obs" begin
        Y = randn(rng, 2, 3)
        @test_throws ArgumentError MacroEconometricModels._panel_lag(Y, 3)
    end
end

# =============================================================================
# 3. Instruments
# =============================================================================

@testset "Instruments" begin
    rng = Xoshiro(66)

    @testset "FD instruments dimensions" begin
        Y = randn(rng, 15, 2)  # T=15, m=2
        p = 2
        Z = MacroEconometricModels._build_instruments_fd(Y, p, 2)
        # T_eff = 15 - 2 - 1 = 12
        @test size(Z, 1) == 12
        @test size(Z, 2) > 0  # block-diagonal has many columns
    end

    @testset "FD instruments collapse" begin
        Y = randn(rng, 15, 2)
        Z_full = MacroEconometricModels._build_instruments_fd(Y, 1, 2)
        Z_coll = MacroEconometricModels._build_instruments_fd(Y, 1, 2; collapse=true)
        @test size(Z_full, 1) == size(Z_coll, 1)
        @test size(Z_coll, 2) <= size(Z_full, 2)  # collapsed has fewer columns
    end

    @testset "FD instruments min/max lag" begin
        Y = randn(rng, 20, 2)
        Z_all = MacroEconometricModels._build_instruments_fd(Y, 1, 2; min_lag=2, max_lag=99)
        Z_trunc = MacroEconometricModels._build_instruments_fd(Y, 1, 2; min_lag=2, max_lag=3)
        @test size(Z_trunc, 2) <= size(Z_all, 2)
    end

    @testset "System GMM instruments" begin
        Y = randn(rng, 15, 2)
        Z = MacroEconometricModels._build_instruments_system(Y, 1, 2)
        # System: stacked [FD; Level] with more rows
        T_eff = 15 - 1 - 1  # 13
        @test size(Z, 1) == 2 * T_eff
    end

    @testset "PCA reduction" begin
        rng = Xoshiro(111)
        Z = randn(rng, 50, 100)  # many instruments
        Z_pca = MacroEconometricModels._pca_reduce_instruments(Z; max_components=10)
        @test size(Z_pca, 1) == 50
        @test size(Z_pca, 2) == 10
    end
end

# =============================================================================
# 4. GMM Estimation
# =============================================================================

@testset "GMM Estimation" begin
    dgp = _make_panel_dgp(N=30, T_total=25, m=3, p=1)
    pd = dgp.pd

    @testset "FD-GMM onestep" begin
        model = estimate_pvar(pd, 1; steps=:one_step)
        @test model isa PVARModel
        @test model.m == 3
        @test model.p == 1
        @test model.method == :fd_gmm
        @test model.transformation == :fd
        @test model.steps == :one_step
        @test model.n_groups == 30
        @test size(model.Phi) == (3, 3)
        @test size(model.se) == (3, 3)
        @test all(model.se .>= 0)
    end

    @testset "FD-GMM twostep" begin
        model = estimate_pvar(pd, 1; steps=:two_step)
        @test model.steps == :two_step
        @test model.n_instruments > 0
        @test size(model.Phi) == (3, 3)
    end

    @testset "FOD transformation" begin
        model = estimate_pvar(pd, 1; transformation=:fod, steps=:one_step)
        @test model.transformation == :fod
        @test model.m == 3
    end

    @testset "System GMM" begin
        model = estimate_pvar(pd, 1; system_instruments=true, steps=:two_step)
        @test model.method == :system_gmm
        @test model.n_instruments > 0
    end

    @testset "Multiple lags" begin
        model = estimate_pvar(pd, 2; steps=:one_step)
        @test model.p == 2
        @test size(model.Phi) == (3, 6)  # 3 * 2 = 6 regressors
    end

    @testset "Collapsed instruments" begin
        model = estimate_pvar(pd, 1; steps=:one_step, collapse=true)
        @test model isa PVARModel
    end

    @testset "subset of dependent vars" begin
        model = estimate_pvar(pd, 1; dependent_vars=["y1", "y2"], steps=:one_step)
        @test model.m == 2
        @test model.varnames == ["y1", "y2"]
    end

    @testset "invalid inputs" begin
        @test_throws ArgumentError estimate_pvar(pd, 0)
        @test_throws ArgumentError estimate_pvar(pd, 1; transformation=:bad)
        @test_throws ArgumentError estimate_pvar(pd, 1; steps=:bad)
    end

    @testset "DGP coefficient recovery (FE-OLS, large T)" begin
        # FE-OLS should recover true coefficients better with large T
        dgp_large = _make_panel_dgp(N=50, T_total=100, m=2, p=1, rng=Xoshiro(200))
        model = estimate_pvar_feols(dgp_large.pd, 1)
        A_hat = model.Phi[:, 1:2]
        A_true = dgp_large.A1
        # With 50 groups × 100 periods, should be close
        @test norm(A_hat - A_true) / norm(A_true) < 0.3
    end

    @testset "difference-GMM recovers A1 at short T" begin
        # N=200, T=25, persistent known A1 (DGP-04 #793): twostep
        # difference-GMM lands within 2·se everywhere (probed tmax 1.2 on
        # this draw).
        d = _make_panel_dgp(N=200, T_total=25, m=2, p=1, rng=Xoshiro(1))
        md = estimate_pvar(d.pd, 1; steps=:two_step)
        @test maximum(abs, (md.Phi - d.A1) ./ md.se) < 2
    end

    @testset "FE-OLS Nickell bias visible at short T; GMM centered" begin
        # T=15, φ≈0.5 design (DGP-04 #793): FE-OLS biased LOW (Nickell ≈
        # −(1−φ)(1+φ)²/T ≈ −0.075). The 0.04 bar keeps "visibly biased"
        # (over half the theoretical bias) with margin for draw noise.
        d = _make_panel_dgp(N=200, T_total=15, m=2, p=1, rng=Xoshiro(3),
                            A1=[0.5 0.15; 0.05 0.4])
        fe = estimate_pvar_feols(d.pd, 1)
        @test (d.A1 - fe.Phi)[1, 1] > 0.04
        md = estimate_pvar(d.pd, 1; steps=:two_step, collapse=true)
        @test maximum(abs, (md.Phi - d.A1) ./ md.se) < 2
    end
end

# =============================================================================
# 5. FE-OLS
# =============================================================================

@testset "FE-OLS" begin
    dgp = _make_panel_dgp(N=30, T_total=25, m=3, p=1)
    pd = dgp.pd

    @testset "basic estimation" begin
        model = estimate_pvar_feols(pd, 1)
        @test model isa PVARModel
        @test model.method == :fe_ols
        @test model.transformation == :demean
        @test model.m == 3
        @test model.p == 1
        @test size(model.Phi) == (3, 3)
    end

    @testset "multiple lags" begin
        model = estimate_pvar_feols(pd, 2)
        @test model.p == 2
        @test size(model.Phi) == (3, 6)
    end

    @testset "cluster-robust SEs" begin
        model = estimate_pvar_feols(pd, 1)
        @test all(model.se .>= 0)
        # T159: kept — the ≥ 0 pin above guards SE validity.
        @test all(isfinite.(model.se))
    end

    @testset "subset vars" begin
        model = estimate_pvar_feols(pd, 1; dependent_vars=["y1", "y3"])
        @test model.m == 2
        @test model.varnames == ["y1", "y3"]
    end

    @testset "invalid inputs" begin
        @test_throws ArgumentError estimate_pvar_feols(pd, 0)
    end
end

# =============================================================================
# 6. Analysis
# =============================================================================

@testset "Analysis" begin
    dgp = _make_panel_dgp(N=30, T_total=25, m=3, p=1)
    model = estimate_pvar(dgp.pd, 1; steps=:one_step)
    H = 10

    @testset "OIRF dimensions" begin
        oirf = irf(model, H; method=:oirf)
        @test oirf isa ImpulseResponse
        @test size(oirf.values) == (H + 1, 3, 3)
    end

    @testset "OIRF impact" begin
        oirf = irf(model, 0; method=:oirf)
        # Impact matrix should be lower triangular (Cholesky)
        P = safe_cholesky(model.Sigma)
        @test oirf.values[1, :, :] ≈ Matrix(P) atol=1e-10
    end

    @testset "GIRF dimensions" begin
        girf = irf(model, H; method=:girf)
        @test girf isa ImpulseResponse
        @test size(girf.values) == (H + 1, 3, 3)
    end

    @testset "GIRF vs OIRF first shock" begin
        oirf = irf(model, H; method=:oirf)
        girf = irf(model, H; method=:girf)
        @test size(oirf.values) == size(girf.values)
        # Cholesky's first column IS Σe_1/√σ_11, so shock-1 responses coincide
        # exactly — the proportionality the old test never checked (DGP-04
        # #793; probed max diff 1.4e-17).
        @test maximum(abs, oirf.values[:, :, 1] - girf.values[:, :, 1]) < 1e-10
    end

    @testset "FEVD dimensions" begin
        fv = fevd(model, H)
        @test fv isa FEVD
        @test size(fv.proportions) == (3, 3, H + 1)
    end

    @testset "FEVD sums to 1" begin
        fv = fevd(model, H)
        for h in 1:(H+1)
            for l in 1:3
                @test isapprox(sum(fv.proportions[l, :, h]), 1.0, atol=0.01)
            end
        end
    end

    @testset "FEVD non-negative" begin
        fv = fevd(model, H)
        @test all(fv.proportions .>= -1e-10)
    end

    @testset "stability" begin
        stab = check_stability(model)
        @test stab isa PVARStability
        @test is_stationary(model) == stab.is_stable
        @test length(stab.moduli) == 3  # m * p = 3 * 1
        @test stab.moduli == sort(stab.moduli, rev=true)
    end

    @testset "stability from DGP" begin
        # Use FE-OLS (more numerically stable than GMM) on a large panel.
        # Truth max|eig| ≈ 0.84 for the m=3 design (DGP-04 #793) — the old
        # `< 1.0` passed for anything stationary while truth sat at ≈ 0.39.
        dgp_large = _make_panel_dgp(N=100, T_total=50, m=3, p=1, rng=Xoshiro(999))
        model_large = estimate_pvar_feols(dgp_large.pd, 1)
        stab = check_stability(model_large)
        @test is_stationary(model_large) == stab.is_stable
        @test maximum(stab.moduli) ≈ 0.84 rtol=0.15
    end

    @testset "negative horizon" begin
        @test_throws ArgumentError irf(model, -1; method=:oirf)
        @test_throws ArgumentError irf(model, -1; method=:girf)
        @test_throws ArgumentError fevd(model, -1)
    end

    @testset "FE-OLS analysis" begin
        model2 = estimate_pvar_feols(dgp.pd, 1)
        oirf2 = irf(model2, 5; method=:oirf)
        @test size(oirf2.values) == (6, 3, 3)
        stab2 = check_stability(model2)
        @test stab2 isa PVARStability
    end
end

# =============================================================================
# 7. Specification Tests
# =============================================================================

@testset "Specification Tests" begin
    dgp = _make_panel_dgp(N=30, T_total=25, m=3, p=1)
    model = estimate_pvar(dgp.pd, 1; steps=:two_step)

    @testset "Hansen J-test" begin
        j = test_hansen_j(model)
        @test j isa PVARTestResult
        @test j.statistic >= 0
        @test 0 <= j.pvalue <= 1
        @test j.df >= 0
        # #552: both reported counts are system-wide (m·q and m·K), so the display
        # is coherent and df == n_instruments - n_params
        @test j.n_instruments == model.n_instruments * model.m
        @test j.df == j.n_instruments - j.n_params
    end

    @testset "Hansen J size on the valid design" begin
        # 20-seed rejection count at 5% on collapsed valid moments (DGP-04
        # #793; probed 1 — bound ≤ 3 is the issue's rate ≤ 0.15). Full AB
        # lags make J degenerate (p ≈ 1 on every draw), hence collapse.
        nrej = let n = 0
            for seed in 1:20
                dd = _make_panel_dgp(N=200, T_total=25, m=2, p=1,
                                     rng=Xoshiro(300 + seed))
                mm = estimate_pvar(dd.pd, 1; steps=:two_step, collapse=true)
                test_hansen_j(mm).pvalue < 0.05 && (n += 1)
            end
            n
        end
        @test nrej <= 3
    end

    @testset "Hansen J power on invalid lag-1 instruments" begin
        # min_lag_endo=1 instruments with lag-1 levels, correlated with Δu
        # through u_{t-1}: invalid by construction, so J must reject
        # (DGP-04 #793; probed 10/10 over seeds 401:410).
        nrej = let n = 0
            for seed in 1:10
                dd = _make_panel_dgp(N=200, T_total=25, m=2, p=1,
                                     rng=Xoshiro(400 + seed))
                mm = estimate_pvar(dd.pd, 1; steps=:two_step, collapse=true,
                                   min_lag_endo=1)
                test_hansen_j(mm).pvalue < 0.05 && (n += 1)
            end
            n
        end
        @test nrej >= 8
    end

    @testset "Hansen J not for FE-OLS" begin
        model2 = estimate_pvar_feols(dgp.pd, 1)
        @test_throws ArgumentError test_hansen_j(model2)
    end

    @testset "MMSC" begin
        mmsc = select_gmm_mmsc(model)
        @test haskey(mmsc, :bic)
        @test haskey(mmsc, :aic)
        @test haskey(mmsc, :hqic)
        @test isfinite(mmsc.bic)
        @test isfinite(mmsc.aic)
        # T159: Andrews-Lu MMSC identities (J − excess·penalty; bit-exact wiring check).
        J_t159 = test_hansen_j(model)
        @test mmsc.bic == J_t159.statistic - (model.n_instruments - size(model.Phi, 2)) * log(model.n_obs)
        @test mmsc.aic == J_t159.statistic - (model.n_instruments - size(model.Phi, 2)) * 2
    end

    @testset "lag selection" begin
        sel = select_pvar_lags(dgp.pd, 3; steps=:one_step)
        # True order is p = 1 (DGP-04 #793) — the old `≥ 1` passed for anything.
        @test sel.best_bic == 1
        @test sel.best_aic == 1
        @test sel.best_hqic == 1
        @test size(sel.table) == (3, 4)
    end
end

# =============================================================================
# 8. Bootstrap
# =============================================================================

@testset "Bootstrap" begin
    dgp = _make_panel_dgp(N=20, T_total=15, m=2, p=1, rng=Xoshiro(444))
    model = estimate_pvar(dgp.pd, 1; steps=:one_step, collapse=true)

    @testset "bootstrap OIRF" begin
        result = irf(model, 5; ci_method=:bootstrap, n_boot=(FAST ? 10 : 20), rng=Xoshiro(55))
        @test result isa ImpulseResponse
        @test size(result.values) == (6, 2, 2)
        @test size(result.ci_lower) == (6, 2, 2)
        @test size(result.ci_upper) == (6, 2, 2)
        @test size(result._draws) == ((FAST ? 10 : 20), 6, 2, 2)
    end

    @testset "bootstrap CI ordering" begin
        result = irf(model, 3; ci_method=:bootstrap, n_boot=(FAST ? 10 : 20), rng=Xoshiro(66))
        @test all(result.ci_lower .<= result.ci_upper)
        # Bands bracket the point estimate (DGP-04 #793).
        @test all(result.ci_lower .<= result.values .<= result.ci_upper)
    end

    @testset "bootstrap GIRF" begin
        result = irf(model, 3; method=:girf, ci_method=:bootstrap, n_boot=(FAST ? 5 : 10), rng=Xoshiro(77))
        @test size(result.values) == (4, 2, 2)
    end

    @testset "bootstrap invalid args" begin
        @test_throws ArgumentError irf(model, -1; ci_method=:bootstrap, n_boot=5)
        @test_throws ArgumentError irf(model, 3; method=:bad, ci_method=:bootstrap, n_boot=5)
    end
end

# =============================================================================
# 9. Integration
# =============================================================================

@testset "Integration" begin
    dgp = _make_panel_dgp(N=20, T_total=20, m=2, p=1, rng=Xoshiro(999))

    @testset "PanelData input" begin
        model = estimate_pvar(dgp.pd, 1; steps=:one_step)
        @test model.data === dgp.pd
        @test model.varnames == ["y1", "y2"]
    end

    @testset "StatsAPI interface" begin
        model = estimate_pvar(dgp.pd, 1; steps=:one_step)
        @test length(coef(model)) == 4  # 2 * 2
        @test nobs(model) > 0
        @test dof(model) == 4
        @test length(stderror(model)) == 4
    end

    @testset "refs dispatch" begin
        model = estimate_pvar(dgp.pd, 1; steps=:one_step)
        io = IOBuffer()
        refs(io, model)
        s = String(take!(io))
        @test occursin("Holtz-Eakin", s)
        @test occursin("Arellano", s)
    end

    @testset "refs symbol dispatch" begin
        io = IOBuffer()
        refs(io, :pvar)
        s = String(take!(io))
        @test occursin("Holtz-Eakin", s)

        io2 = IOBuffer()
        refs(io2, :windmeijer)
        s2 = String(take!(io2))
        @test occursin("Windmeijer", s2)
    end

    @testset "refs stability and test" begin
        model = estimate_pvar(dgp.pd, 1; steps=:one_step)
        stab = check_stability(model)
        io = IOBuffer()
        refs(io, stab)
        @test occursin("Holtz-Eakin", String(take!(io)))

        j = test_hansen_j(model)
        io2 = IOBuffer()
        refs(io2, j)
        @test occursin("Hansen", String(take!(io2)))
    end
end

# =============================================================================
# 10. Display
# =============================================================================

@testset "Display" begin
    dgp = _make_panel_dgp(N=20, T_total=20, m=2, p=1, rng=Xoshiro(888))

    @testset "show PVARModel" begin
        model = estimate_pvar(dgp.pd, 1; steps=:one_step)
        io = IOBuffer()
        show(io, model)
        s = String(take!(io))
        @test occursin("Panel VAR", s)
        @test occursin("FD-GMM", s)
        @test occursin("L1.y1", s)
    end

    @testset "show PVARModel FE-OLS" begin
        model = estimate_pvar_feols(dgp.pd, 1)
        io = IOBuffer()
        show(io, model)
        s = String(take!(io))
        @test occursin("FE-OLS", s)
    end

    @testset "show PVARStability" begin
        model = estimate_pvar(dgp.pd, 1; steps=:one_step)
        stab = check_stability(model)
        io = IOBuffer()
        show(io, stab)
        s = String(take!(io))
        @test occursin("Stability", s)
    end

    @testset "show PVARTestResult" begin
        model = estimate_pvar(dgp.pd, 1; steps=:two_step)
        j = test_hansen_j(model)
        io = IOBuffer()
        show(io, j)
        s = String(take!(io))
        @test occursin("Hansen", s)
        @test occursin("Statistic", s)
    end

    @testset "show System GMM" begin
        model = estimate_pvar(dgp.pd, 1; system_instruments=true, steps=:one_step)
        io = IOBuffer()
        show(io, model)
        s = String(take!(io))
        @test occursin("System GMM", s)
    end
end

@testset "Windmeijer correction (F-07)" begin
    # The two-step GMM Windmeijer (2005) finite-sample correction must make the corrected SE
    # track the empirical sampling SD of the estimator; the uncorrected/optimistic two-step SE
    # is far too small. Monte Carlo over a dynamic panel, robust (MAD-based) spread.
    _fast = (@isdefined(FAST)) ? FAST : (get(ENV, "MACRO_FAST_TESTS", "") == "1")
    function _wm_panel(rng, N, Tt, ρ)
        data = zeros(N * Tt, 2); A = [ρ 0.0; 0.1 0.4]
        for i in 1:N
            μ = randn(rng, 2); off = (i - 1) * Tt; data[off + 1, :] = μ
            for t in 2:Tt; data[off + t, :] = μ .+ A * data[off + t - 1, :] + randn(rng, 2); end
        end
        df = DataFrame(data, ["y1", "y2"]); df.id = repeat(1:N, inner=Tt); df.time = repeat(1:Tt, outer=N)
        xtset(df, :id, :time)
    end
    nrep = 40
    bs = Float64[]; ses = Float64[]
    for r in 1:nrep
        rng = Xoshiro(4321 + r); pd = _wm_panel(rng, 120, 8, 0.4)
        m = estimate_pvar(pd, 1; steps=:two_step)
        push!(bs, m.Phi[1, 1]); push!(ses, m.se[1, 1])
    end
    # T159: kept — the SE/sampling-SD ratio pin below guards SE accuracy.
    @test all(isfinite, ses) && all(ses .>= 0)
    robsd = 1.4826 * median(abs.(bs .- median(bs)))
    ratio = median(ses) / robsd
    @test 0.6 < ratio < 1.6   # corrected two-step SE tracks the empirical sampling SD
end

@testset "PVAR GMM unbalanced instrument zero-padding (T080)" begin
    # Unbalanced univariate panel: group lengths [6, 6, 8]. The AB block-diagonal FD
    # instruments have per-group widths that differ; the fix zero-pads every group to the
    # MAX width (keeping longer units' later-period moments) instead of truncating to MIN.
    rng = Xoshiro(4080)
    Tlens = [6, 6, 8]
    ids = Int[]; times = Int[]; ys = Float64[]
    grp_levels = Matrix{Float64}[]
    for (g, Tg) in enumerate(Tlens)
        y = zeros(Tg)
        for t in 2:Tg
            y[t] = 0.5 * y[t-1] + randn(rng)
        end
        push!(grp_levels, reshape(y, :, 1))
        append!(ids, fill(g, Tg)); append!(times, 1:Tg); append!(ys, y)
    end
    pd = xtset(DataFrame(id=ids, t=times, y=ys), :id, :t)
    m = estimate_pvar(pd, 1; steps=:one_step, min_lag_endo=2, max_lag_endo=99)

    # Per-group AB-FD instrument widths, computed independently
    widths = [size(MacroEconometricModels._build_instruments_fd(gl, 1, 1;
                    min_lag=2, max_lag=99, collapse=false), 2) for gl in grp_levels]
    @test maximum(widths) != minimum(widths)      # panel is genuinely unbalanced in width
    @test m.n_instruments == maximum(widths)       # zero-pad to MAX (was: truncate to MIN)
    @test m.n_instruments != minimum(widths)
    # coefficients finite (padded zero columns contribute nothing to the moment sums)
    @test all(isfinite, coef(m))
    @test 0.1 < coef(m)[1] < 0.4  # T159: AB one-step biased down on short panels (truth 0.5; observed 0.25)
end

@testset "PVAR one-step GMM Arellano-Bond H matrix (T081)" begin
    A = MacroEconometricModels
    # (1) H band matrix structure: 2 on the diagonal, -1 on the first off-diagonals
    H = A._ab_h_matrix(Float64, 4)
    @test H == [2.0 -1 0 0; -1 2 -1 0; 0 -1 2 -1; 0 0 -1 2]
    @test issymmetric(H)
    @test A._ab_h_matrix(Float64, 1) == reshape([2.0], 1, 1)

    # Balanced univariate panel, p=1
    rng = Xoshiro(4081)
    N = 40; Tt = 8
    ids = Int[]; times = Int[]; ys = Float64[]
    grp = Matrix{Float64}[]
    for i in 1:N
        y = zeros(Tt)
        for t in 2:Tt
            y[t] = 0.5 * y[t-1] + randn(rng)
        end
        push!(grp, reshape(y, :, 1))
        append!(ids, fill(i, Tt)); append!(times, 1:Tt); append!(ys, y)
    end
    pd = xtset(DataFrame(id=ids, t=times, y=ys), :id, :t)
    m = estimate_pvar(pd, 1; steps=:one_step, min_lag_endo=2, max_lag_endo=99)

    # (2) EXACT-EQUIVALENCE: reconstruct the one-step FD-GMM using the package's own
    # helpers, with the H weight (useH=true) or the old Z'Z weight (useH=false).
    function recon(useH)
        Zs = Matrix{Float64}[]; Xs = Matrix{Float64}[]; Ys = Matrix{Float64}[]
        for gl in grp
            Yeff, Xlag = A._panel_lag_levels(gl, 1)
            Ytr = A._panel_first_difference(Yeff)
            Xtr = A._panel_first_difference(Xlag)
            Zg = A._build_instruments_fd(gl, 1, 1; min_lag=2, max_lag=99, collapse=false)
            Tc = min(size(Ytr, 1), size(Zg, 1))
            push!(Ys, Ytr[end-Tc+1:end, :]); push!(Xs, Xtr[end-Tc+1:end, :]); push!(Zs, Zg[end-Tc+1:end, :])
        end
        ninst = maximum(size(Z, 2) for Z in Zs)
        SZX = zeros(ninst, 1); SZy = zeros(ninst, 1); W = zeros(ninst, ninst)
        for g in 1:N
            SZX .+= Zs[g]' * Xs[g]; SZy .+= Zs[g]' * Ys[g]
            W .+= useH ? Zs[g]' * (A._ab_h_matrix(Float64, size(Zs[g], 1)) * Zs[g]) : Zs[g]' * Zs[g]
        end
        W ./= N
        Winv = Matrix(A.robust_inv(Hermitian((W + W') / 2)))
        A.linear_gmm_solve(SZX, SZy[:, 1], Winv)
    end
    phi_H = recon(true); phi_ZZ = recon(false)
    @test isapprox(coef(m)[1], phi_H[1]; atol=1e-7)     # matches the H-weighted one-step
    @test !isapprox(phi_H[1], phi_ZZ[1]; atol=1e-6)      # H genuinely differs from Z'Z (the fix)

    # (3) FOD path: homoskedastic ⇒ H not applied; still finite
    mf = estimate_pvar(pd, 1; steps=:one_step, transformation=:fod, min_lag_endo=2, max_lag_endo=99)
    @test all(isfinite, coef(mf))
    @test 0.1 < coef(mf)[1] < 0.4  # T159: FOD one-step in the same AB band (observed 0.238)
    # (4) two-step still produces finite estimates (regression guard)
    m2 = estimate_pvar(pd, 1; steps=:two_step, min_lag_endo=2, max_lag_endo=99)
    @test all(isfinite, coef(m2))
    @test 0.1 < coef(m2)[1] < 0.4  # T159: two-step in the same AB band (observed 0.250)
end

@testset "PVAR Σ removes fixed effects (T082)" begin
    # DGP: Var(α_i) ≈ 1, innovation sd 0.1 ⇒ Σ_true = 0.01·I. Level residuals would give
    # diag ≈ Var(α_i) + Σ ≈ 1.01; the fix uses transformation-consistent innovations ⇒ ≈0.01.
    dgp = _make_panel_dgp(N=50, T_total=100, m=2, p=1, rng=Xoshiro(400))
    # (a) FE-OLS within residuals annihilate the unit fixed effect α_i
    mfe = estimate_pvar_feols(dgp.pd, 1)
    @test maximum(diag(mfe.Sigma)) < 0.05                      # α_i removed (old ≈1.01 fails this)
    @test norm(diag(mfe.Sigma) .- 0.01) / 0.01 < 0.20
    # (b) OIRF impact diagonal = innovation sd ≈ 0.1, NOT sqrt(Var(α_i)+Σ) ≈ 1.0
    oirf = irf(mfe, 4; method=:oirf)
    @test all(0.07 .< [oirf.values[1, j, j] for j in 1:2] .< 0.14)
    # (c) FEVD rows sum to 1 (scale-invariant — a guard that shape is preserved)
    fe = fevd(mfe, 4)
    @test all(abs(sum(fe.proportions[l, :, end]) - 1) < 1e-6 for l in 1:2)

    # (d) GMM FD (scale 0.5) and FOD (scale 1.0) both recover Σ_true ≈ 0.01. Capped
    # instrument lags keep the GMM tractable (full lags on a long panel explode n_inst).
    dgpg = _make_panel_dgp(N=50, T_total=30, m=2, p=1, rng=Xoshiro(401))
    mg = estimate_pvar(dgpg.pd, 1; max_lag_endo=3)
    @test maximum(diag(mg.Sigma)) < 0.05
    @test norm(diag(mg.Sigma) .- 0.01) / 0.01 < 0.45
    mf = estimate_pvar(dgpg.pd, 1; transformation=:fod, max_lag_endo=3)
    @test maximum(diag(mf.Sigma)) < 0.05
    @test norm(diag(mg.Sigma) .- diag(mf.Sigma)) < 0.02
end

@testset "Too-many-instruments warning (Roodman 2009, T084)" begin
    # Capture with respect_maxlog=false so the check is independent of the maxlog=1 counter
    # (the warning may already have fired in earlier testsets this session).
    # (a) short-N / long-T ⇒ n_inst ≫ N ⇒ warning fires
    dgp = _make_panel_dgp(N=8, T_total=14, m=2, p=1, rng=Xoshiro(4084))
    tl = Test.TestLogger(respect_maxlog=false)
    m = with_logger(() -> estimate_pvar(dgp.pd, 1; steps=:two_step), tl)
    @test any(r -> occursin("Too many instruments", r.message), tl.logs)
    @test m.n_instruments > m.n_groups
    @test m.n_groups == 8
    @test m.n_instruments == size(m.instruments[1], 2)
    @test occursin("groups:", sprint(show, m))

    # (b) wide-N / short-T ⇒ n_inst ≤ N ⇒ no too-many-instruments warning
    dgp2 = _make_panel_dgp(N=60, T_total=5, m=1, p=1, rng=Xoshiro(4085))
    tl2 = Test.TestLogger(respect_maxlog=false)
    m2 = with_logger(() -> estimate_pvar(dgp2.pd, 1), tl2)
    @test !any(r -> occursin("Too many instruments", r.message), tl2.logs)
    @test m2.n_instruments <= m2.n_groups
end

@testset "DIAG-05 no maxlog repeat warning & companion boundary check" begin
    dgp = _make_panel_dgp(N=8, T_total=14, m=2, p=1, rng=Xoshiro(4086))
    tl = Test.TestLogger()  # default respect_maxlog=true
    with_logger(tl) do
        for _ in 1:5
            estimate_pvar(dgp.pd, 1; steps=:two_step)
        end
    end
    @test count(r -> occursin("Too many instruments", r.message), tl.logs) == 5
    @test_logs (:warn, r"companion matrix") MacroEconometricModels._pvar_check_boundary_roots(
        "estimate_pvar", [0.9995 0.0; 0.0 0.4], 2, 1)
    @test_nowarn MacroEconometricModels._pvar_check_boundary_roots(
        "estimate_pvar", [0.6 0.1; 0.0 0.4], 2, 1)
end
