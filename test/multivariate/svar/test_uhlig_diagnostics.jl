# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Mountford & Uhlig (2009) diagnostics: SID-02/03/14/19/23, #814 sign stability,
# LowerTriangular backing store, and #870 penalty scale options.

using LinearAlgebra
using MacroEconometricModels
using Random
using Statistics
using Test

@testset "SID-02 restriction horizon >= IRF horizon" begin
    rng = Xoshiro(731)
    m = estimate_var(randn(rng, 150, 3), 2)
    r5 = SVARRestrictions(3; signs=[sign_restriction(1, 1, :positive; horizon=5)])
    u = identify_uhlig(m, r5, 3; n_starts=10, n_refine=2,
                       max_iter_coarse=100, max_iter_fine=300, rng=Xoshiro(731))
    @test size(u.irf, 1) == 3
    irf6 = compute_irf(m, u.Q, 6)
    @test irf6[6, 1, 1] > 0
    r0 = SVARRestrictions(3; zeros=[zero_restriction(2, 1; horizon=4)],
                          signs=[sign_restriction(1, 1, :positive)])
    u0 = identify_uhlig(m, r0, 2; n_starts=10, n_refine=2,
                        max_iter_coarse=100, max_iter_fine=300, rng=Xoshiro(7311))
    @test abs(compute_irf(m, u0.Q, 5)[5, 2, 1]) < 1e-8
    @test_throws ArgumentError SVARRestrictions(3; signs=[SignRestriction(4, 1, 0, 1)])
    @test_throws ArgumentError sign_restriction(1, 1, :positive; horizon=-1)
end

@testset "SID-03 Uhlig penalty weights" begin
    rng = Xoshiro(732)
    n = 2
    Y = randn(rng, 200, n)
    m = estimate_var(Y, 1)
    r = SVARRestrictions(n; signs=[
        sign_restriction(1, 1, :positive),
        sign_restriction(2, 1, :positive),
    ])
    f(x; w=100) = x <= 0 ? x : w * x
    penA = f(-1.00) + f(-0.01)
    penB = f(-1.05) + f(0.05)
    @test penA < penB
    @test penA ≈ -1.01
    @test penB ≈ 3.95

    ρ = -0.5
    Sigma = [1.0 ρ; ρ 1.0]
    B = zeros(1 + n * 1, n)
    U = randn(rng, 199, n)
    m_corr = VARModel(Y, 1, B, U, Sigma, 0.0, 0.0, 0.0)
    horizon = 1
    Phi = MacroEconometricModels._compute_ma_coefficients(m_corr, horizon)
    L = MacroEconometricModels.safe_cholesky(m_corr.Sigma)
    θA = [π / 6 + 0.05]
    θB = [0.0]
    sig_corr = MacroEconometricModels._uhlig_scale(m_corr, :residual)
    penA_fn = MacroEconometricModels._uhlig_penalty(
        θA, r, Phi, L, m_corr, horizon, n; sigma=sig_corr)
    penB_fn = MacroEconometricModels._uhlig_penalty(
        θB, r, Phi, L, m_corr, horizon, n; sigma=sig_corr)
    QA = MacroEconometricModels._uhlig_build_Q(θA, r, Phi, L, n)
    QB = MacroEconometricModels._uhlig_build_Q(θB, r, Phi, L, n)
    L_corr = MacroEconometricModels.safe_cholesky(m_corr.Sigma)
    @test QA[1, 1] > 0 && (L_corr * QA)[2, 1] > 0
    @test QB[1, 1] > 0 && (L_corr * QB)[2, 1] < 0
    @test penA_fn < penB_fn
    penB_heavy = MacroEconometricModels._uhlig_penalty(θB, r, Phi, L, m_corr, horizon, n;
                                                      penalty_weight=1000, sigma=sig_corr)
    @test penB_heavy > penB_fn
    spA = MacroEconometricModels._uhlig_shock_penalties(
        QA, r, Phi, L, m_corr, horizon; sigma=sig_corr)
    spB = MacroEconometricModels._uhlig_shock_penalties(
        QB, r, Phi, L, m_corr, horizon; sigma=sig_corr)
    @test spA[1] < spB[1]

    r_uniq = SVARRestrictions(n;
        zeros=[zero_restriction(2, 1)],
        signs=[sign_restriction(1, 1, :positive)])
    u = identify_uhlig(m, r_uniq, 5; n_starts=10, n_refine=2,
                       max_iter_coarse=100, max_iter_fine=300, rng=rng)
    @test u.converged == true
    @test u.irf[1, 1, 1] > 0
    @test abs(u.irf[1, 2, 1]) < 1e-8
    @test all(sr -> sr.sign * u.irf[sr.horizon + 1, sr.variable, sr.shock] > 0,
              r_uniq.signs)
    @test u.penalty < 0

    io = IOBuffer()
    show(io, u)
    @test occursin("lower", lowercase(String(take!(io))))
end

@testset "#814 uniquely-determined Uhlig sign is stable across streams" begin
    n = 2
    r_uniq = SVARRestrictions(n;
        zeros=[zero_restriction(2, 1)],
        signs=[sign_restriction(1, 1, :positive)])
    uhlig_kw = (n_starts=10, n_refine=2, max_iter_coarse=100, max_iter_fine=300)
    for seed in 1:6
        rng = Xoshiro(seed)
        m = estimate_var(randn(rng, 200, n), 1)
        u = identify_uhlig(m, r_uniq, 5; rng=Xoshiro(seed + 100), uhlig_kw...)
        @test u.converged
        @test u.irf[1, 1, 1] > 0
        @test abs(u.irf[1, 2, 1]) < 1e-8
        @test u.penalty < 0
    end
    for seed in 7:10
        d = dgp_var(Xoshiro(seed); A=[0.5 0.1; 0.2 0.4],
                    B0=[1.0 0.0; 0.5 1.0], T=200, burn=50)
        m = estimate_var(d.Y, 1)
        u = identify_uhlig(m, r_uniq, 5; rng=Xoshiro(seed + 200), uhlig_kw...)
        @test u.converged
        @test u.irf[1, 1, 1] > 0
        @test abs(u.irf[1, 2, 1]) < 1e-8
        @test u.penalty < 0
    end
    rng = Xoshiro(11)
    m = estimate_var(randn(rng, 200, n), 1)
    Phi = MacroEconometricModels._compute_ma_coefficients(m, 1)
    L = MacroEconometricModels.safe_cholesky(m.Sigma)
    Q0 = MacroEconometricModels._uhlig_build_Q(Float64[], r_uniq, Phi, L, n)
    impact = L * Q0
    Qviol = copy(Q0)
    Qviol[:, 1] .*= -1
    Qsat = copy(Q0)
    if impact[1, 1] < 0
        Qsat, Qviol = Qviol, Qsat
    end
    sig_uniq = MacroEconometricModels._uhlig_scale(m, :residual)
    pen_sat = MacroEconometricModels._uhlig_penalty_from_Q(
        Qsat, r_uniq, Phi, L, m, 1; sigma=sig_uniq)
    pen_viol = MacroEconometricModels._uhlig_penalty_from_Q(
        Qviol, r_uniq, Phi, L, m, 1; sigma=sig_uniq)
    @test pen_sat < 0
    @test pen_viol > 1
    @test pen_sat < pen_viol
end

@testset "SID-14 Uhlig rejects non-sign rejection types" begin
    rng = Xoshiro(743)
    m = estimate_var(randn(rng, 80, 2), 1)
    s1 = sign_restriction(1, 1, :positive)
    fevd_r = fevd_share_restriction(1, 1; horizon=0, lower=0.2, upper=1.0)
    cum_r = cumulative_restriction(1, 1, :positive; horizons=0:2)
    mixed = [
        SVARRestrictions(2; signs=[s1, elasticity_bound(1, 2, 1; lower=0.0, upper=1.0)]),
        SVARRestrictions(2; signs=[s1, magnitude_bound(1, 1; lower=-1.0, upper=1.0)]),
        SVARRestrictions(2; signs=[s1, fevd_r]),
        SVARRestrictions(2; signs=[s1, cum_r]),
        SVARRestrictions(2; signs=[s1, a0_sign_restriction(1, 1, :positive)]),
    ]
    for r in mixed
        err = try
            identify_uhlig(m, r, 4; n_starts=1, n_refine=1, rng=rng)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("SignRestriction", sprint(showerror, err))
    end
    r_a0z = SVARRestrictions(2;
        zeros=[a0_zero_restriction(2, 1)],
        signs=[sign_restriction(1, 1, :positive)])
    u = identify_uhlig(m, r_a0z, 4; n_starts=8, n_refine=1,
                       max_iter_coarse=100, max_iter_fine=200,
                       rng=Xoshiro(743))
    L = MacroEconometricModels.safe_cholesky(m.Sigma)
    A0, _ = MacroEconometricModels._rf_to_struct(m.B, L, u.Q)
    @test abs(A0[2, 1]) < 1e-8
    @test A0 ≈ Matrix(L') \ u.Q atol=1e-10
end

@testset "SID-19 irf method=:uhlig" begin
    rng = Xoshiro(748)
    m = estimate_var(randn(rng, 80, 2), 1)
    r = SVARRestrictions(2; signs=[sign_restriction(1, 1, :positive)])
    rng = Xoshiro(748)
    uhlig_kw = (n_starts=8, n_refine=1, max_iter_coarse=80, max_iter_fine=200)
    u = identify_uhlig(m, r, 5; rng=copy(rng), uhlig_kw...)
    ru = irf(m, 5; method=:uhlig, restrictions=r, rng=copy(rng), uhlig_kw...)
    @test ru.values ≈ u.irf
end

@testset "SID-23 Uhlig RWZ checker" begin
    rng = Xoshiro(752)
    n = 3
    m = estimate_var(randn(rng, 120, n), 1)

    @testset "sign-only is :set and report notes the set" begin
        r = SVARRestrictions(n; signs=[sign_restriction(1, 1, :positive)])
        @test check_identification(n, r).status === :set
        u = identify_uhlig(m, r, 4; n_starts=6, n_refine=1,
                           max_iter_coarse=80, max_iter_fine=160,
                           rng=Xoshiro(7527))
        shown = sprint(show, u)
        @test occursin("set", lowercase(shown))
        @test occursin("point", lowercase(shown))
    end

    @testset "zeros all on shock 1 → IdentificationError" begin
        r = SVARRestrictions(n;
            zeros=[zero_restriction(i, 1) for i in 1:n],
            signs=[sign_restriction(1, 2, :positive)])
        @test check_identification(n, r).status === :under
        @test_throws IdentificationError identify_uhlig(m, r, 4; n_starts=1, n_refine=1)
    end

    @testset "extra independent zeros → :over IdentificationError" begin
        m2 = estimate_var(randn(rng, 80, 2), 1)
        r = SVARRestrictions(2;
            zeros=[zero_restriction(1, 1), zero_restriction(2, 1)],
            signs=[sign_restriction(1, 2, :positive)])
        @test check_identification(2, r).status === :over
        @test_throws IdentificationError identify_uhlig(m2, r, 4; n_starts=1, n_refine=1)
    end

    @testset "report uses stored rank status, not order-only checker" begin
        r = SVARRestrictions(n; zeros=[
            zero_restriction(2, 1),
            zero_restriction(2, 1),
            zero_restriction(3, 2),
        ], signs=[sign_restriction(1, 1, :positive)])
        @test check_identification(n, r).status === :exact
        st = check_identification(m, r; n_points=8, rng=Xoshiro(7531))
        @test st.status === :set
        uh = UhligSVARResult{Float64}(Matrix{Float64}(I, n, n), randn(rng, 4, n, n), -1.0,
                                      zeros(n), r, true, ["v$i" for i in 1:n],
                                      ["Shock $i" for i in 1:n], st)
        @test uh.id_status.status === :set
        shown = sprint(show, uh)
        @test occursin("set", lowercase(shown))
        @test occursin("point", lowercase(shown))
    end
end

@testset "LowerTriangular backing store (Julia 1.13)" begin
    rng = Xoshiro(113114)
    n = 2
    Y = randn(rng, 100, n)
    B = zeros(1 + n, n)
    U = randn(rng, 99, n)
    Sigma = Matrix{Float64}(I, n, n)
    m = VARModel(Y, 1, B, U, Sigma, 0.0, 0.0, 0.0)
    r = SVARRestrictions(n; signs=[sign_restriction(1, 1, :positive)])
    Phi = MacroEconometricModels._compute_ma_coefficients(m, 1)
    Lm = MacroEconometricModels.safe_cholesky(m.Sigma)
    La = LowerTriangular(Matrix(Matrix(Lm)')')
    Q = Matrix{Float64}(I, n, n)
    sig_chol = MacroEconometricModels._uhlig_scale(m, :residual)
    sp_a = MacroEconometricModels._uhlig_shock_penalties(
        Q, r, Phi, La, m, 1; sigma=sig_chol)
    sp_m = MacroEconometricModels._uhlig_shock_penalties(
        Q, r, Phi, Lm, m, 1; sigma=sig_chol)
    @test sp_a ≈ sp_m
end

@testset "Penalty scale option (#870)" begin
    MEM = MacroEconometricModels
    rng = Xoshiro(870)
    T_obs, n, p = 150, 2, 1
    Y = hcat(cumsum(randn(rng, T_obs)), randn(rng, T_obs))
    model = estimate_var(Y, p)

    @testset "scale vector values" begin
        s_diff = MEM._uhlig_scale(model, :diff)
        s_fd = MEM._uhlig_scale(model, :first_difference)
        @test s_diff == s_fd
        d = Y[2:end, :] .- Y[1:end-1, :]
        @test s_diff ≈ [std(d[:, 1]), std(d[:, 2])]
        s_res = MEM._uhlig_scale(model, :residual)
        @test s_res == MEM._uhlig_scale(model, :sigma)
        @test s_res ≈ sqrt.(diag(model.Sigma))
        @test MEM._uhlig_scale(model, :none) == ones(2)
        @test MEM._uhlig_scale(model, :unit) == ones(2)
        @test s_diff != s_res
        @test_throws ArgumentError MEM._uhlig_scale(model, :bogus)
        @test_throws ArgumentError MEM._uhlig_scale(model, [1.0])
        @test_throws ArgumentError MEM._uhlig_scale(model, [1.0, 0.0])
        @test_throws ArgumentError MEM._uhlig_scale(model, [1.0, NaN])
    end

    @testset "default is :diff; :residual reproduces legacy" begin
        signs = [sign_restriction(1, 1, :positive), sign_restriction(2, 2, :positive)]
        r = SVARRestrictions(n; signs=signs)
        kw = (n_starts=4, n_refine=1, max_iter_coarse=50, max_iter_fine=100, seed=870)
        res_default = identify_uhlig(model, r, 4; kw...)
        res_diff = identify_uhlig(model, r, 4; kw..., scale=:diff)
        @test res_default.Q ≈ res_diff.Q
        @test res_default.penalty ≈ res_diff.penalty
        res_resid = identify_uhlig(model, r, 4; kw..., scale=:residual)
        res_none = identify_uhlig(model, r, 4; kw..., scale=:none)
        @test !(res_diff.penalty ≈ res_resid.penalty) || !(res_diff.Q ≈ res_resid.Q)
        @test res_none.penalty isa Float64
        res_vec = identify_uhlig(model, r, 4; kw..., scale=MEM._uhlig_scale(model, :diff))
        @test res_vec.Q ≈ res_diff.Q
        @test res_vec.penalty ≈ res_diff.penalty
        @test_throws ArgumentError identify_uhlig(model, r, 4; kw..., scale=:bogus)
    end
end
