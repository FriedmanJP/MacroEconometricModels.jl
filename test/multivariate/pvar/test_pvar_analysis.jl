# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Panel VAR structural analysis (OIRF/GIRF/FEVD/stability), Hansen J & MMSC specification tests,
# bootstrap CIs, display/StatsAPI, Windmeijer correction, Arellano-Bond H matrix, and diagnostics.

using Test, MacroEconometricModels, Random, DataFrames, LinearAlgebra, Statistics, Distributions
using Logging: with_logger

const _PVAR_A1_AN = Dict{Int,Matrix{Float64}}(
    1 => reshape([0.8], 1, 1),
    2 => [0.8 0.15; 0.05 0.7],
    3 => [0.8 0.1 0.0; 0.05 0.7 0.1; 0.0 0.05 0.6])

function _make_panel_dgp_an(; N=30, T_total=25, m=3, p=1, rng=Xoshiro(123), A1=nothing)
    A = A1 === nothing ? _PVAR_A1_AN[m] : Matrix{Float64}(A1)
    d = dgp_panel_var(rng; A1=A, N=N, T=T_total, mu_sd=1.0,
                      Sigma=Matrix(0.01 * I, m, m))
    df = DataFrame(d.Y, ["y$i" for i in 1:m])
    df.id = d.id
    df.time = d.time
    pd = xtset(df, :id, :time)
    (pd=pd, A1=d.A1, N=N, T_total=T_total, m=m)
end

@testset "PVAR Analysis" begin
    dgp = _make_panel_dgp_an(N=30, T_total=25, m=3, p=1)
    model = estimate_pvar(dgp.pd, 1; steps=:one_step)
    H = 10

    @testset "OIRF, GIRF, FEVD, stability" begin
        oirf = irf(model, H; method=:oirf)
        @test oirf isa ImpulseResponse
        @test size(oirf.values) == (H, 3, 3)

        oirf1 = irf(model, 1; method=:oirf)
        P = MacroEconometricModels.safe_cholesky(model.Sigma)
        @test size(oirf1.values) == (1, 3, 3)
        @test oirf1.values[1, :, :] ≈ Matrix(P) atol=1e-10

        girf = irf(model, H; method=:girf)
        @test girf isa ImpulseResponse
        @test size(girf.values) == (H, 3, 3)
        @test maximum(abs, oirf.values[:, :, 1] - girf.values[:, :, 1]) < 1e-10

        fv = fevd(model, H)
        @test fv isa FEVD
        @test size(fv.proportions) == (3, 3, H)
        for h in 1:H, l in 1:3
            @test isapprox(sum(fv.proportions[l, :, h]), 1.0, atol=0.01)
        end
        @test all(fv.proportions .>= -1e-10)

        stab = check_stability(model)
        @test stab isa PVARStability
        @test is_stationary(model) == stab.is_stable
        @test length(stab.moduli) == 3
        @test stab.moduli == sort(stab.moduli, rev=true)

        dgp_large = _make_panel_dgp_an(N=100, T_total=50, m=3, p=1, rng=Xoshiro(999))
        model_large = estimate_pvar_feols(dgp_large.pd, 1)
        stab_lg = check_stability(model_large)
        @test is_stationary(model_large) == stab_lg.is_stable
        @test maximum(stab_lg.moduli) ≈ 0.84 rtol=0.15

        @test_throws ArgumentError irf(model, 0; method=:oirf)
        @test_throws ArgumentError irf(model, -1; method=:oirf)
        @test_throws ArgumentError irf(model, -1; method=:girf)
        @test_throws ArgumentError fevd(model, 0)
        @test_throws ArgumentError fevd(model, -1)

        model2 = estimate_pvar_feols(dgp.pd, 1)
        @test size(irf(model2, 5; method=:oirf).values) == (5, 3, 3)
        @test check_stability(model2) isa PVARStability
    end

    @testset "System GMM structural analysis pipeline" begin
        dgp_s = _make_panel_dgp_an(N=25, T_total=20, m=2, p=1, rng=Xoshiro(9140),
                                   A1=[0.35 0.05; 0.05 0.30])
        msys = estimate_pvar(dgp_s.pd, 1; system_instruments=true, steps=:two_step)
        @test size(irf(msys, 5; method=:oirf).values) == (5, 2, 2)
        @test size(irf(msys, 5; method=:girf).values) == (5, 2, 2)
        fv = fevd(msys, 5)
        @test size(fv.proportions) == (2, 2, 5)
        for h in 1:5, v in 1:2
            @test isapprox(sum(fv.proportions[v, :, h]), 1.0, atol=0.01)
        end
        stab = check_stability(msys)
        @test stab isa PVARStability && length(stab.moduli) == 2
        @test is_stationary(msys) == stab.is_stable
    end
end

@testset "Specification Tests" begin
    dgp = _make_panel_dgp_an(N=30, T_total=25, m=3, p=1)
    model = estimate_pvar(dgp.pd, 1; steps=:two_step)

    @testset "Hansen J-test" begin
        j = test_hansen_j(model)
        @test j isa PVARTestResult
        @test j.statistic >= 0 && 0 <= j.pvalue <= 1 && j.df >= 0
        @test j.n_instruments == model.n_instruments * model.m
        @test j.df == j.n_instruments - j.n_params
    end

    @testset "Hansen J size on the valid design" begin
        nrej = let n = 0
            for seed in 1:20
                dd = _make_panel_dgp_an(N=200, T_total=25, m=2, p=1,
                                        rng=Xoshiro(300 + seed))
                mm = estimate_pvar(dd.pd, 1; steps=:two_step, collapse=true)
                test_hansen_j(mm).pvalue < 0.05 && (n += 1)
            end
            n
        end
        @test nrej <= 3
    end

    @testset "Hansen J power on invalid lag-1 instruments" begin
        nrej = let n = 0
            for seed in 1:10
                dd = _make_panel_dgp_an(N=200, T_total=25, m=2, p=1,
                                        rng=Xoshiro(400 + seed))
                mm = estimate_pvar(dd.pd, 1; steps=:two_step, collapse=true,
                                   min_lag_endo=1)
                test_hansen_j(mm).pvalue < 0.05 && (n += 1)
            end
            n
        end
        @test nrej >= 8
    end

    @testset "Hansen J not for FE-OLS, MMSC & lag selection" begin
        model2 = estimate_pvar_feols(dgp.pd, 1)
        @test_throws ArgumentError test_hansen_j(model2)

        # M-13: test_hansen_j warns on non-optimal :one_step GMM and stays silent on :two_step
        m_1s = estimate_pvar(dgp.pd, 1; steps=:one_step)
        @test_logs (:warn, r"one[-_]step"i) match_mode=:any test_hansen_j(m_1s)
        @test_nowarn test_hansen_j(model)

        # MV1-C11: MMSC df scales by system dimension m (matches system-wide Hansen J df)
        mmsc = select_gmm_mmsc(model)
        @test haskey(mmsc, :bic) && haskey(mmsc, :aic) && haskey(mmsc, :hqic)
        @test isfinite(mmsc.bic) && isfinite(mmsc.aic)
        J_t159 = test_hansen_j(model)
        @test J_t159.df == model.m * (model.n_instruments - size(model.Phi, 2))
        @test mmsc.bic ≈ J_t159.statistic - J_t159.df * log(model.n_obs) rtol=1e-12
        @test mmsc.aic ≈ J_t159.statistic - J_t159.df * 2 rtol=1e-12
        @test mmsc.hqic ≈ J_t159.statistic - J_t159.df * 2.1 * log(log(model.n_obs)) rtol=1e-12

        sel = select_pvar_lags(dgp.pd, 3; steps=:two_step)
        @test sel.best_bic == 1 && sel.best_aic == 1 && sel.best_hqic == 1
        @test size(sel.table) == (3, 4)
    end
end

@testset "PVAR Bootstrap" begin
    dgp = _make_panel_dgp_an(N=20, T_total=15, m=2, p=1, rng=Xoshiro(444))
    model = estimate_pvar(dgp.pd, 1; steps=:one_step, collapse=true)

    r_oirf = irf(model, 5; ci_method=:bootstrap, n_boot=20, rng=Xoshiro(55))
    @test r_oirf isa ImpulseResponse
    @test size(r_oirf.values) == (5, 2, 2)
    @test size(r_oirf.ci_lower) == (5, 2, 2)
    @test size(r_oirf.ci_upper) == (5, 2, 2)
    @test size(r_oirf._draws, 1) == 20
    @test all(isfinite, r_oirf._draws)
    # MED-05: draws vary genuinely across bootstrap replications (not silently substituted with point estimate)
    @test std(r_oirf._draws[:, 2, 1, 1]) > 0

    r_ord = irf(model, 3; ci_method=:bootstrap, n_boot=20, rng=Xoshiro(66))
    @test all(r_ord.ci_lower .<= r_ord.values .<= r_ord.ci_upper)

    r_girf = irf(model, 3; method=:girf, ci_method=:bootstrap, n_boot=10, rng=Xoshiro(77))
    @test size(r_girf.values) == (3, 2, 2)

    @test_throws ArgumentError irf(model, 0; ci_method=:bootstrap, n_boot=5)
    @test_throws ArgumentError irf(model, -1; ci_method=:bootstrap, n_boot=5)
    @test_throws ArgumentError irf(model, 3; method=:bad, ci_method=:bootstrap, n_boot=5)
end

@testset "PVAR Integration, StatsAPI & Display" begin
    dgp = _make_panel_dgp_an(N=20, T_total=20, m=2, p=1, rng=Xoshiro(999))
    model = estimate_pvar(dgp.pd, 1; steps=:one_step)
    @test model.data === dgp.pd
    @test model.varnames == ["y1", "y2"]
    @test length(coef(model)) == 4
    @test nobs(model) > 0
    @test dof(model) == 4
    @test length(stderror(model)) == 4

    @test occursin("Holtz-Eakin", sprint(refs, model))
    @test occursin("Arellano", sprint(refs, model))
    @test occursin("Holtz-Eakin", sprint(refs, :pvar))
    @test occursin("Windmeijer", sprint(refs, :windmeijer))
    @test occursin("Holtz-Eakin", sprint(refs, check_stability(model)))
    @test occursin("Hansen", sprint(refs, test_hansen_j(model)))

    s_fd = sprint(show, model)
    @test occursin("Panel VAR", s_fd) && occursin("FD-GMM", s_fd) && occursin("L1.y1", s_fd)
    @test occursin("FE-OLS", sprint(show, estimate_pvar_feols(dgp.pd, 1)))
    @test occursin("Stability", sprint(show, check_stability(model)))

    m2 = estimate_pvar(dgp.pd, 1; steps=:two_step)
    sj = sprint(show, test_hansen_j(m2))
    @test occursin("Hansen", sj) && occursin("Statistic", sj)

    msys = estimate_pvar(dgp.pd, 1; system_instruments=true, system_constant=true, steps=:two_step)
    ssys = sprint(show, msys)
    @test occursin("System GMM", ssys) && occursin("Panel VAR", ssys)
    @test occursin("Instruments", ssys) && occursin("L1.", ssys)

    mm = estimate_pvar(dgp.pd, 1; steps=:m_step, max_iter=10)
    sm = sprint(show, mm)
    @test occursin("FD-GMM", sm) && occursin("m_step", sm)
end

@testset "Windmeijer correction (F-07)" begin
    function _wm_panel(rng, N, Tt, ρ)
        data = zeros(N * Tt, 2); A = [ρ 0.0; 0.1 0.4]
        for i in 1:N
            μ = randn(rng, 2); off = (i - 1) * Tt; data[off + 1, :] = μ
            for t in 2:Tt
                data[off + t, :] = μ .+ A * data[off + t - 1, :] + randn(rng, 2)
            end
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
    @test all(isfinite, ses) && all(ses .>= 0)
    robsd = 1.4826 * median(abs.(bs .- median(bs)))
    ratio = median(ses) / robsd
    @test 0.6 < ratio < 1.6

    dgp_w = _make_panel_dgp_an(N=30, T_total=20, m=2, p=1, rng=Xoshiro(9040))
    m1 = estimate_pvar(dgp_w.pd, 1; steps=:one_step)
    m2 = estimate_pvar(dgp_w.pd, 1; steps=:two_step)
    @test !isapprox(m1.se, m2.se, atol=1e-10)
    m3 = estimate_pvar(dgp_w.pd, 1; steps=:m_step, max_iter=25)
    @test all(isfinite.(m3.se)) && all(m3.se .>= 0)

    # MV1-H08: iterated :m_step Windmeijer SE calibration at fixed point
    bs_m = Float64[]; ses_m = Float64[]
    for r in 1:30
        rng = Xoshiro(5321 + r); pd_m = _wm_panel(rng, 100, 8, 0.4)
        mm = estimate_pvar(pd_m, 1; steps=:m_step, max_iter=20, collapse=true)
        push!(bs_m, mm.Phi[1, 1]); push!(ses_m, mm.se[1, 1])
    end
    @test all(isfinite, ses_m) && all(ses_m .> 0)
    robsd_m = 1.4826 * median(abs.(bs_m .- median(bs_m)))
    ratio_m = median(ses_m) / robsd_m
    @test 0.5 < ratio_m < 1.8
end

@testset "PVAR GMM unbalanced instrument zero-padding (T080)" begin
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

    widths = [size(MacroEconometricModels._build_instruments_fd(gl, 1, 1;
                    min_lag=2, max_lag=99, collapse=false), 2) for gl in grp_levels]
    @test maximum(widths) != minimum(widths)
    @test m.n_instruments == maximum(widths)
    @test m.n_instruments != minimum(widths)
    @test all(isfinite, coef(m))
    @test 0.1 < coef(m)[1] < 0.4
end

@testset "PVAR one-step GMM Arellano-Bond H matrix (T081)" begin
    A = MacroEconometricModels
    H = A._ab_h_matrix(Float64, 4)
    @test H == [2.0 -1 0 0; -1 2 -1 0; 0 -1 2 -1; 0 0 -1 2]
    @test issymmetric(H)
    @test A._ab_h_matrix(Float64, 1) == reshape([2.0], 1, 1)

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
    @test isapprox(coef(m)[1], phi_H[1]; atol=1e-7)
    @test !isapprox(phi_H[1], phi_ZZ[1]; atol=1e-6)

    mf = estimate_pvar(pd, 1; steps=:one_step, transformation=:fod, min_lag_endo=2, max_lag_endo=99)
    @test all(isfinite, coef(mf)) && 0.0 < coef(mf)[1] < 0.85
    m2 = estimate_pvar(pd, 1; steps=:two_step, min_lag_endo=2, max_lag_endo=99)
    @test all(isfinite, coef(m2)) && 0.0 < coef(m2)[1] < 0.85
end

@testset "PVAR Σ removes fixed effects (T082)" begin
    dgp = _make_panel_dgp_an(N=50, T_total=100, m=2, p=1, rng=Xoshiro(400))
    mfe = estimate_pvar_feols(dgp.pd, 1)
    @test maximum(diag(mfe.Sigma)) < 0.05
    @test norm(diag(mfe.Sigma) .- 0.01) / 0.01 < 0.20
    oirf = irf(mfe, 4; method=:oirf)
    @test all(0.07 .< [oirf.values[1, j, j] for j in 1:2] .< 0.14)
    fe = fevd(mfe, 4)
    @test all(abs(sum(fe.proportions[l, :, end]) - 1) < 1e-6 for l in 1:2)

    dgpg = _make_panel_dgp_an(N=50, T_total=30, m=2, p=1, rng=Xoshiro(401))
    mg = estimate_pvar(dgpg.pd, 1; max_lag_endo=3)
    @test maximum(diag(mg.Sigma)) < 0.05
    @test norm(diag(mg.Sigma) .- 0.01) / 0.01 < 0.45
    mf = estimate_pvar(dgpg.pd, 1; transformation=:fod, max_lag_endo=3)
    @test maximum(diag(mf.Sigma)) < 0.05
    @test norm(diag(mg.Sigma) .- diag(mf.Sigma)) < 0.02
end

@testset "Too-many-instruments & DIAG-05 checks (T084)" begin
    dgp = _make_panel_dgp_an(N=8, T_total=14, m=2, p=1, rng=Xoshiro(4084))
    tl = Test.TestLogger(respect_maxlog=false)
    m = with_logger(() -> estimate_pvar(dgp.pd, 1; steps=:two_step), tl)
    @test any(r -> occursin("Too many instruments", r.message), tl.logs)
    @test m.n_instruments > m.n_groups && m.n_groups == 8
    @test m.n_instruments == size(m.instruments[1], 2)
    @test occursin("groups:", sprint(show, m))

    dgp2 = _make_panel_dgp_an(N=60, T_total=5, m=1, p=1, rng=Xoshiro(4085))
    tl2 = Test.TestLogger(respect_maxlog=false)
    m2 = with_logger(() -> estimate_pvar(dgp2.pd, 1), tl2)
    @test !any(r -> occursin("Too many instruments", r.message), tl2.logs)
    @test m2.n_instruments <= m2.n_groups

    dgp3 = _make_panel_dgp_an(N=8, T_total=14, m=2, p=1, rng=Xoshiro(4086))
    tl3 = Test.TestLogger()
    with_logger(tl3) do
        for _ in 1:5
            estimate_pvar(dgp3.pd, 1; steps=:two_step)
        end
    end
    @test count(r -> occursin("Too many instruments", r.message), tl3.logs) == 5
    @test_logs (:warn, r"companion matrix") MacroEconometricModels._pvar_check_boundary_roots(
        "estimate_pvar", [0.9995 0.0; 0.0 0.4], 2, 1)
    @test_nowarn MacroEconometricModels._pvar_check_boundary_roots(
        "estimate_pvar", [0.6 0.1; 0.0 0.4], 2, 1)
end
