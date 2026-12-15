# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# SVAR identification API & shock naming (#878, #879), Giacomini–Kitagawa (2021) robust Bayes
# set-identified SVARs (SID-18), and reference-fixture identification verification.

using DelimitedFiles
using LinearAlgebra
using MacroEconometricModels
using Random
using Statistics
using Test

if !@isdefined(simulate_proxy_svar)
    include(joinpath(TEST_ROOT, "multivariate", "svar", "id_dgps.jl"))
end

const MEM = MacroEconometricModels

@testset "Milestone 4: SVAR Identification API & Shock Naming (#878, #879)" begin

    @testset "D1: Exact Algebraic Identities & Structural Invariants" begin
        rng = Xoshiro(87801)
        Y = dgp_var(rng; T=300).Y
        model = estimate_var(Y, 1)
        n = nvars(model)
        @test n == 3

        pat = recursive_pattern(n)
        svar = estimate_svar(model, pat; rng=Xoshiro(87802))
        @test svar.model === model
        B0 = svar.A \ svar.B
        @test norm(B0 * B0' - model.Sigma) < 1e-8
        @test norm(svar.Q * svar.Q' - I(n)) < 1e-8

        ir_svar = irf(svar, 8)
        @test ir_svar isa ImpulseResponse
        @test ir_svar.shocks == ["Shock 1", "Shock 2", "Shock 3"]
        @test size(ir_svar.values) == (8, 3, 3)

        fv_svar = fevd(svar, 8)
        @test fv_svar isa FEVD
        @test fv_svar.shocks == ["Shock 1", "Shock 2", "Shock 3"]

        hd_svar = historical_decomposition(svar)
        @test hd_svar isa HistoricalDecomposition
        @test hd_svar.shock_names == ["Shock 1", "Shock 2", "Shock 3"]

        Y_vecm = dgp_vecm(Xoshiro(87803); T=300).Y
        vm = estimate_vecm(Y_vecm, 2; rank=1)
        svec = identify_svec(vm)
        @test svec.shock_names == ["P1", "P2", "T1"]
        @test norm(svec.Xi * svec.B0[:, 3]) < 1e-10

        ir_svec = irf(svec, 8)
        @test ir_svec isa ImpulseResponse
        @test ir_svec.shocks == ["P1", "P2", "T1"]
        fv_svec = fevd(svec, 8)
        @test fv_svec isa FEVD
        @test fv_svec.shocks == ["P1", "P2", "T1"]

        hd = historical_decomposition(model; method=:cholesky)
        @test hd.shock_names == ["y1", "y2", "y3"]
        @test norm(sum(hd.contributions; dims=3)[:, :, 1] +
                   hd.initial_conditions - hd.actual) < 1e-8

        B_true = [1.0 0.0 0.0; 0.3 1.0 0.0; 0.2 0.4 1.0]
        A_lag = [0.4 * Matrix{Float64}(I, 3, 3)]
        Y_px, _, z_px = simulate_proxy_svar(
            B_true, A_lag; Tobs=300, ρ=0.85, rng=Xoshiro(87804),
        )
        m_px = estimate_var(Y_px, 1)
        pr = identify_proxy(m_px, reshape(z_px, :, 1))
        @test pr.first_stage_F > 10
        @test pr.shock_names == ["Proxy", "Unidentified 1", "Unidentified 2"]
    end

    @testset "D2: DGP Ground-Truth Parameter Recovery" begin
        m = estimate_var(dgp_var(Xoshiro(87805); T=200).Y, 1)
        svar = estimate_svar(m, recursive_pattern(3); rng=Xoshiro(87806))
        @test svar.shock_names == ["Shock 1", "Shock 2", "Shock 3"]

        Y_v = dgp_vecm(Xoshiro(87807); T=250).Y
        vm = estimate_vecm(Y_v, 2; rank=1)
        svec = identify_svec(vm)
        @test svec.shock_names == ["P1", "P2", "T1"]

        vm2 = estimate_vecm(Y_v, 2; rank=2)
        svec2 = identify_svec(vm2)
        @test svec2.shock_names == ["P1", "T1", "T2"]

        check_fn = irf_vals -> irf_vals[1, 1, 1] > 0 && irf_vals[1, 2, 2] > 0
        s_sign = identify_sign(
            m, check_fn, 6; max_draws=100, store_all=true, rng=Xoshiro(87808),
        )
        @test s_sign.shocks == ["Shock 1", "Shock 2", "Shock 3"]

        n_check = shocks -> true
        s_narr = identify_narrative(
            m, check_fn, n_check, 6; max_draws=100, store_all=true,
            rng=Xoshiro(87809),
        )
        @test s_narr.shocks == ["Shock 1", "Shock 2", "Shock 3"]
    end

    @testset "D3: Type Stability & Canonical Dispatch" begin
        m = estimate_var(dgp_var(Xoshiro(87810); T=200).Y, 1)
        pat = recursive_pattern(3)

        st1 = check_identification(m, pat)
        st3 = check_identification(3, pat)
        @test st1 isa IdentificationStatus
        @test st1 == st3
        @test Bool(st1)

        restr = SVARRestrictions(
            3;
            zeros=[zero_restriction(2, 1)],
            signs=[sign_restriction(1, 1, :positive)],
        )
        sr1 = check_identification(m, restr)
        sr3 = check_identification(3, restr)
        @test sr1 isa IdentificationStatus
        @test sr1 == sr3

        sv1 = estimate_svar(m, pat; rng=Xoshiro(87811))
        @test sv1 isa SVARModel{Float64}

        z = randn(Xoshiro(87812), size(m.Y, 1))
        pr_single = identify_proxy(m; instrument=z)
        @test pr_single isa ProxySVARResult
        @test pr_single.k == 1
        @test pr_single.shock_names == ["Proxy", "Unidentified 1", "Unidentified 2"]

        pr_plural = identify_proxy(m; instruments=reshape(z, :, 1))
        @test pr_plural isa ProxySVARResult
        @test pr_plural.k == 1

        @test fieldtype(AriasSVARResult, :shock_names) == Vector{String}
        @test fieldtype(UhligSVARResult, :shock_names) == Vector{String}
        @test fieldtype(RobustBayesResult, :varnames) == Vector{String}
        @test fieldtype(RobustBayesResult, :shock_names) == Vector{String}
        @test fieldtype(SVARModel, :shock_names) == Vector{String}
        @test fieldtype(SVARModel{Float64}, :model) == Union{Nothing,VARModel{Float64}}
        @test fieldtype(SVECResult, :shock_names) == Vector{String}
        @test fieldtype(SVSVARResult, :varnames) == Vector{String}
        @test fieldtype(SVSVARResult, :shock_names) == Vector{String}

        @test recursive_pattern(3) isa SVARPattern
        restr_mut = SVARRestrictions(3)
        add_zero!(restr_mut, :A0, 2, 1)
        @test length(restr_mut.zeros) == 1
    end

    @testset "D4: Concrete @test_throws Negative Paths" begin
        m = estimate_var(dgp_var(Xoshiro(87813); T=200).Y, 1)
        pat = recursive_pattern(3)

        @test_throws ArgumentError estimate_svar(m, pat; shock_names=["S1"])
        vm = estimate_vecm(m.Y, 1; rank=1)
        @test_throws ArgumentError identify_svec(vm; shock_names=["P1"])
        @test_throws ArgumentError identify_sign(m, _ -> true, 6; shock_names=["A", "B", "C", "D"])
        restr = SVARRestrictions(3; signs=[sign_restriction(1, 1, :positive)])
        @test_throws ArgumentError identify_arias(m, restr, 6; shock_names=["A"])
        @test_throws ArgumentError identify_proxy(m)
        @test_throws ArgumentError identify_proxy(m; instruments=zeros(size(m.Y, 1), 4))
        @test_throws ArgumentError irf(m, 6; shock_names=["S1"])
        @test_throws ArgumentError fevd(m, 6; shock_names=["S1"])
        @test_throws ArgumentError historical_decomposition(m; shock_names=["S1"])
        @test_throws ArgumentError check_identification(4, pat)
    end

    @testset "D5: Canonical Struct Constructors & Plotting Propagation" begin
        I3 = Matrix{Float64}(I, 3, 3)
        restr = SVARRestrictions(3)
        id_st = IdentificationStatus(:exact, [0, 0, 0], [0, 0, 0], 0)
        vn = ["y1", "y2", "y3"]
        sn = ["Shock 1", "Shock 2", "Shock 3"]

        a_full = AriasSVARResult{Float64}([I3], zeros(1, 4, 3, 3), [1.0], 1.0, restr,
                                          1.0, 1.0, vn, sn, 0, 0, 0.0, 0.0)
        @test a_full.shock_names == sn
        @test a_full.varnames == vn
        @test_throws MethodError AriasSVARResult{Float64}([I3], zeros(1, 4, 3, 3), [1.0], 1.0, restr)

        u_full = UhligSVARResult{Float64}(I3, zeros(4, 3, 3), 0.1, [0.0, 0.0, 0.0], restr, true,
                                          vn, sn, id_st)
        @test u_full.shock_names == sn
        @test u_full.varnames == vn
        @test_throws MethodError UhligSVARResult{Float64}(I3, zeros(4, 3, 3), 0.1, [0.0, 0.0, 0.0], restr, true)

        arr3 = zeros(4, 3, 3)
        rb_full = RobustBayesResult{Float64}(
            arr3, arr3 .+ 1, arr3 .- 0.1, arr3 .+ 1.1,
            arr3, arr3 .+ 0.5, 0.2, 0.0, 0.68, vn, sn,
        )
        @test rb_full.varnames == vn
        @test rb_full.shock_names == sn

        pat = recursive_pattern(3)
        svar_full = SVARModel{Float64}(
            I3, I3, I3, zeros(6, 6), zeros(3, 3), 0.0, 0.0, 0, 1.0,
            pat, id_st, vn, sn, nothing,
        )
        @test svar_full.shock_names == sn
        @test svar_full.model === nothing

        vm = estimate_vecm(dgp_vecm(Xoshiro(87814); T=200).Y, 1; rank=1)
        svec_full = SVECResult{Float64}(I3, I3, I3, 2, vm, id_st, ["P1", "P2", "T1"])
        @test svec_full.shock_names == ["P1", "P2", "T1"]

        sv_full = SVSVARResult{Float64}(
            I3, [I3], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.9, 0.9, 0.9],
            [0.1, 0.1, 0.1], trues(3), zeros(10, 3), [0.0], true, 1, "conv",
            vn, sn,
        )
        @test sv_full.varnames == vn
        @test sv_full.shock_names == sn

        m = estimate_var(dgp_var(Xoshiro(87815); T=200).Y, 1)
        p_irf = plot_result(irf(m, 6))
        @test occursin("y1 ← y1", p_irf.html)
        @test !occursin("y1 ← Shock 1", p_irf.html)

        custom_shocks = ["Demand", "Supply", "Monetary"]
        p_cust = plot_result(irf(m, 6; shock_names=custom_shocks))
        @test occursin("y1 ← Demand", p_cust.html)
        @test occursin("y1 ← Supply", p_cust.html)

        restr_a = SVARRestrictions(3; signs=[sign_restriction(1, 1, :positive)])
        a_res = identify_arias(m, restr_a, 6; n_draws=50, rng=Xoshiro(87816))
        p_arias = plot_result(a_res)
        @test occursin("y1 ← Shock 1", p_arias.html)
        @test !occursin("Var 1 ← Shock 1", p_arias.html)

        u_res = identify_uhlig(
            m, restr_a, 6; n_starts=2, max_iter_coarse=10, max_iter_fine=10,
            rng=Xoshiro(87817),
        )
        p_uhlig = plot_result(u_res)
        @test occursin("y1 ← Shock 1", p_uhlig.html)

        svar_mod = estimate_svar(m, pat; shock_names=custom_shocks, rng=Xoshiro(87818))
        p_svar = plot_result(svar_mod)
        @test occursin("Demand", p_svar.html)
        @test occursin("Supply", p_svar.html)

        svec_mod = identify_svec(vm)
        p_svec = plot_result(svec_mod)
        @test occursin("P1", p_svec.html)
        @test occursin("T1", p_svec.html)

        hd_cust = historical_decomposition(m; shock_names=custom_shocks)
        p_hd = plot_result(hd_cust)
        @test occursin("Demand", p_hd.html)
        @test occursin("Supply", p_hd.html)

        hostile = ["<script>alert(1)</script>", "&\"foo\"", "Safe"]
        p_hostile = plot_result(irf(m, 4; shock_names=hostile))
        @test !occursin("<script>alert(1)</script>", p_hostile.html)

        unicode_shocks = ["ε_MP", "ε_AD", "ε_AS"]
        p_uni = plot_result(irf(m, 4; shock_names=unicode_shocks))
        @test occursin("ε_MP", p_uni.html)
        @test occursin("ε_AD", p_uni.html)
    end
end

# =============================================================================
# SID-18 Giacomini–Kitagawa (2021) robust Bayes set-identified SVARs
# =============================================================================

function _gk_n2_model(; Sigma=[1.0 0.4; 0.4 1.0], B=nothing)
    n, p = 2, 1
    Bmat = B === nothing ? [0.0 0.0; 0.3 0.1; 0.05 0.4] : B
    Y = zeros(20, n)
    U = zeros(19, n)
    VARModel(Y, p, Bmat, U, Matrix{Float64}(Sigma), 0.0, 0.0, 0.0, ["y1", "y2"])
end

function _gmmo_n2_shock1_impact(Sigma)
    L = cholesky(Hermitian(Sigma)).L
    l11, l21, l22 = L[1, 1], L[2, 1], L[2, 2]
    y2_max = l21 > 0 ? hypot(l21, l22) : l22
    y1_max = l11
    return (L=L, y1_min=0.0, y1_max=y1_max, y2_min=0.0, y2_max=y2_max)
end

@testset "SID-18 Giacomini–Kitagawa robust Bayes" begin

    @testset "n=2 analytical impact bounds (solver=:optimize)" begin
        Sigma = [1.0 0.4; 0.4 1.0]
        m = _gk_n2_model(; Sigma=Sigma)
        r = SVARRestrictions(2; signs=[
            sign_restriction(1, 1, :positive),
            sign_restriction(2, 1, :positive),
        ])
        tru = _gmmo_n2_shock1_impact(m.Sigma)
        lo, hi = identified_set_bounds(m, r, 1; solver=:optimize)
        @test size(lo) == (1, 2, 2)
        @test size(hi) == (1, 2, 2)
        @test lo[1, 2, 1] ≈ tru.y2_min atol=1e-6
        @test hi[1, 2, 1] ≈ tru.y2_max atol=1e-6
        @test lo[1, 1, 1] ≈ tru.y1_min atol=1e-6
        @test hi[1, 1, 1] ≈ tru.y1_max atol=1e-6
        @test all(lo .<= hi)
    end

    @testset "draw envelope converges to analytical bounds" begin
        Sigma = [1.0 0.4; 0.4 1.0]
        m = _gk_n2_model(; Sigma=Sigma)
        r = SVARRestrictions(2; signs=[
            sign_restriction(1, 1, :positive),
            sign_restriction(2, 1, :positive),
        ])
        lo_opt, hi_opt = identified_set_bounds(m, r, 1; solver=:optimize)
        lo50, hi50 = identified_set_bounds(m, r, 1; solver=:draws, n_draws=50,
                                          rng=Xoshiro(747))
        lo_big, hi_big = identified_set_bounds(m, r, 1; solver=:draws, n_draws=800,
                                              rng=Xoshiro(747))
        @test lo50[1, 2, 1] >= lo_opt[1, 2, 1] - 1e-6
        @test hi50[1, 2, 1] <= hi_opt[1, 2, 1] + 1e-6
        @test lo_big[1, 2, 1] >= lo_opt[1, 2, 1] - 1e-6
        @test hi_big[1, 2, 1] <= hi_opt[1, 2, 1] + 1e-6
        @test lo_big[1, 2, 1] <= lo50[1, 2, 1] + 0.05
        @test hi_big[1, 2, 1] >= hi50[1, 2, 1] - 0.05
        @test hi_big[1, 2, 1] > hi_opt[1, 2, 1] - 0.15
        @test lo_big[1, 2, 1] < lo_opt[1, 2, 1] + 0.15
    end

    @testset "empty identified set" begin
        m = _gk_n2_model()
        r_imp = SVARRestrictions(2; signs=[
            sign_restriction(1, 1, :positive),
            sign_restriction(1, 1, :negative),
        ])
        @test_throws IdentificationError identified_set_bounds(m, r_imp, 1; solver=:optimize)
        @test_throws IdentificationError identified_set_bounds(m, r_imp, 1; solver=:draws,
                                                              n_draws=20, rng=Xoshiro(1))
    end

    @testset "identify_robust_bayes" begin
        rng = Xoshiro(747)
        Y = randn(rng, 70, 2)
        post = estimate_bvar(Y, 1; n_draws=14, burnin=4, seed=747)
        r = SVARRestrictions(2; signs=[
            sign_restriction(1, 1, :positive),
            sign_restriction(2, 1, :positive),
        ])
        nrot = 30
        rng = Xoshiro(747)
        res = identify_robust_bayes(post, r, 3; conf_level=0.68, solver=:optimize,
                                    n_rotations=nrot, rng=copy(rng))
        @test res isa RobustBayesResult
        @test res isa AbstractAnalysisResult
        @test size(res.lower) == (3, 2, 2)
        @test size(res.upper) == (3, 2, 2)
        @test size(res.robust_lower) == (3, 2, 2)
        @test size(res.robust_upper) == (3, 2, 2)
        @test size(res.single_prior_lower) == (3, 2, 2)
        @test size(res.single_prior_upper) == (3, 2, 2)
        @test res.level == 0.68
        @test res.empty_set_prob == 0
        @test 0 <= res.informativeness <= 1
        @test all(res.lower .<= res.upper)
        @test all(res.robust_lower .<= res.robust_upper)
        @test all(res.single_prior_lower .<= res.single_prior_upper)

        rand(rng, UInt64, post.n_draws)
        q_lo = (1 - 0.68) / 2
        arias = identify_arias_bayesian(post, r, 3; n_rotations=nrot,
                                        quantiles=[q_lo, 0.5, 1 - q_lo],
                                        compute_weights=true, rng=rng)
        @test res.single_prior_lower ≈ arias.irf_quantiles[:, :, :, 1]
        @test res.single_prior_upper ≈ arias.irf_quantiles[:, :, :, end]
        # Giacomini–Kitagawa (2021) Theorem 1: for EVERY conditional prior π(Q | φ) ∈ P_GK
        # (including conditional Haar, which assigns marginal weight 1/n_nonempty to each
        # non-empty reduced-form draw φ_s rather than tilting φ by acceptance rate α_s),
        # the robust credible region [cl, cu] covers at least `res.level` posterior mass.
        w_raw = arias.weights
        n_acc = size(arias.irf_draws, 1)
        counts_s = [round(Int, a * nrot) for a in arias.acceptance_rates]
        @test sum(counts_s) == n_acc
        n_ok_s = count(>(0), counts_s)
        w_gk = zeros(eltype(w_raw), n_acc)
        pos = 1
        for c in counts_s
            c == 0 && continue
            rng_s = pos:(pos + c - 1)
            sw = sum(@view w_raw[rng_s])
            w_gk[rng_s] .= (@view w_raw[rng_s]) ./ (sw * n_ok_s)
            pos += c
        end
        @test sum(w_gk) ≈ 1.0 atol = 1e-12
        H, n, _ = size(res.robust_lower)
        for h in 1:H, i in 1:n, j in 1:n
            cl = res.robust_lower[h, i, j]
            cu = res.robust_upper[h, i, j]
            (isfinite(cl) && isfinite(cu)) || continue
            mass = zero(eltype(w_gk))
            for s in 1:n_acc
                η = arias.irf_draws[s, h, i, j]
                if cl - 1e-10 <= η <= cu + 1e-10
                    mass += w_gk[s]
                end
            end
            @test mass >= res.level - 1e-12
        end
        @test has_uncertainty(res)
        @test point_estimate(res) ≈ (res.lower .+ res.upper) ./ 2
        rb = uncertainty_bounds(res)
        @test rb[1] === res.robust_lower
        @test rb[2] === res.robust_upper
    end

    @testset "empty-set probability" begin
        rng = Xoshiro(748)
        Y = randn(rng, 60, 2)
        post = estimate_bvar(Y, 1; n_draws=10, burnin=3, seed=748)
        r_ok = SVARRestrictions(2; signs=[
            sign_restriction(1, 1, :positive),
            sign_restriction(2, 1, :positive),
        ])
        ok = identify_robust_bayes(post, r_ok, 2; solver=:optimize, n_rotations=10,
                                   rng=Xoshiro(748))
        @test ok.empty_set_prob == 0
        r_bad = SVARRestrictions(2; signs=[
            sign_restriction(1, 1, :positive),
            sign_restriction(1, 1, :negative),
        ])
        bad = identify_robust_bayes(post, r_bad, 2; solver=:optimize, n_rotations=5,
                                    rng=Xoshiro(748))
        @test bad.empty_set_prob == 1
    end

    @testset "report / refs / plot_result" begin
        rng = Xoshiro(749)
        Y = randn(rng, 50, 2)
        post = estimate_bvar(Y, 1; n_draws=10, burnin=3, seed=749)
        r = SVARRestrictions(2; signs=[sign_restriction(1, 1, :positive)])
        res = identify_robust_bayes(post, r, 2; solver=:optimize, n_rotations=10,
                                    rng=Xoshiro(749))
        sh = sprint(show, res)
        @test occursin("Giacomini", sh) || occursin("Robust Bayes", sh)
        @test occursin("Informativeness", sh) || occursin("informativeness", sh)
        report(res)
        rs = sprint(refs, res)
        @test occursin("Giacomini", rs)
        @test occursin("Kitagawa", rs)
        @test occursin("Gafarov", rs)
        @test occursin("Baumeister", rs)
        @test plot_result(res) isa PlotOutput
        @test plot_result(res; var=1, shock=1) isa PlotOutput
    end

    @testset "argument checks and smallest covering interval" begin
        m = _gk_n2_model()
        r = SVARRestrictions(2; signs=[sign_restriction(1, 1, :positive)])
        @test_throws ArgumentError identified_set_bounds(m, r, 1; solver=:bogus)
        @test_throws ArgumentError identified_set_bounds(m, r, 0; solver=:optimize)
        rng = Xoshiro(1)
        Y = randn(rng, 40, 2)
        post = estimate_bvar(Y, 1; n_draws=4, burnin=1, seed=1)
        @test_throws ArgumentError identify_robust_bayes(post, r, 2; conf_level=1.5)
        @test_throws ArgumentError identify_robust_bayes(post, r, 2; conf_level=0)

        lows = [0.0, 0.1, 0.0, 5.0, 0.2]
        highs = [1.0, 1.1, 1.2, 20.0, 0.9]
        cl, cu = MacroEconometricModels._smallest_covering_interval(lows, highs, 0.68)
        @test cl ≈ 0.0
        @test cu ≈ 1.2
        @test cl <= 0.5 <= cu
    end

    @testset "n>2 optimize vs draws envelope" begin
        n, p = 3, 1
        Sigma = [1.0 0.3 0.1; 0.3 1.0 0.2; 0.1 0.2 1.0]
        B = zeros(1 + n * p, n)
        B[2, 1] = 0.25
        B[3, 2] = 0.15
        B[4, 3] = 0.30
        Y = zeros(15, n)
        U = zeros(14, n)
        m = VARModel(Y, p, B, U, Matrix{Float64}(Sigma), 0.0, 0.0, 0.0, ["y1", "y2", "y3"])
        r = SVARRestrictions(3; signs=[
            sign_restriction(1, 1, :positive),
            sign_restriction(2, 1, :positive),
        ])
        n_env = 32
        seed = 747
        lo_d, hi_d = identified_set_bounds(m, r, 1; solver=:draws, n_draws=n_env,
                                           rng=Xoshiro(seed), threaded=false)
        lo_o, hi_o = identified_set_bounds(m, r, 1; solver=:optimize, n_rotations=n_env,
                                           n_starts=2, rng=Xoshiro(seed))
        @test all(lo_o .<= hi_o)
        @test all(lo_d .<= hi_d)
        @test all(lo_o .<= lo_d .+ 0.15)
        @test all(hi_o .>= hi_d .- 0.15)
    end

    @testset "MV2-C04 narrative restrictions enforced under solver=:optimize" begin
        rng = Xoshiro(7479)
        T_obs = 120
        B0_n = [1.0 0.0; 0.4 1.0]
        E_n = randn(rng, T_obs, 2)
        E_n[30, :] = [4.0, 0.05]
        E_n[60, :] = [3.5, -0.05]
        Y_n = zeros(T_obs, 2)
        for t in 2:T_obs
            Y_n[t, :] = 0.35 .* Y_n[t - 1, :] .+ B0_n * E_n[t, :]
        end
        m_n = estimate_var(Y_n, 1)
        dates = [29, 59]

        r_sign = SVARRestrictions(2; signs=[sign_restriction(1, 1, :positive)])
        r_shock = SVARRestrictions(2; signs=[
            sign_restriction(1, 1, :positive),
            narrative_shock_restriction(1, dates, :positive),
        ])
        r_contrib = SVARRestrictions(2; signs=[
            sign_restriction(1, 1, :positive),
            narrative_contribution_restriction(1, 1, dates[1]:dates[1]),
        ])

        lo_s, hi_s = identified_set_bounds(m_n, r_sign, 2; solver=:optimize)
        lo_sh, hi_sh = identified_set_bounds(m_n, r_shock, 2; solver=:optimize)
        lo_c, hi_c = identified_set_bounds(m_n, r_contrib, 2; solver=:optimize,
                                           n_rotations=40, n_starts=4, rng=Xoshiro(7480))

        # Narrative shock restriction strictly shrinks identified set under :optimize
        @test all((hi_sh .- lo_sh) .<= (hi_s .- lo_s) .+ 1e-6)
        @test any((hi_sh .- lo_sh) .< (hi_s .- lo_s) .- 1e-3)
        # Narrative contribution restriction also strictly shrinks set under :optimize
        @test all(lo_c .<= hi_c .+ 1e-8)
        @test all((hi_c .- lo_c) .<= (hi_s .- lo_s) .+ 1e-3)
        @test any((hi_c .- lo_c) .< (hi_s .- lo_s) .- 1e-3)

        # Contradictory narrative shock restriction throws IdentificationError under :optimize
        r_contra = SVARRestrictions(2; signs=[
            sign_restriction(1, 1, :positive),
            narrative_shock_restriction(1, [29], :positive),
            narrative_shock_restriction(1, [29], :negative),
        ])
        @test_throws IdentificationError identified_set_bounds(m_n, r_contra, 1; solver=:optimize)

        # M-07: scale-invariant informativeness
        sl1 = zeros(2, 2, 2); su1 = fill(0.5, 2, 2, 2)
        rl1 = zeros(2, 2, 2); ru1 = fill(1.0, 2, 2, 2)
        inf1 = MEM._gk_informativeness(sl1, su1, rl1, ru1)
        inf10 = MEM._gk_informativeness(10 .* sl1, 10 .* su1, 10 .* rl1, 10 .* ru1)
        @test isapprox(inf1, 0.5; atol=1e-12)
        @test isapprox(inf1, inf10; atol=1e-12)
    end
end

# =============================================================================
# Reference-fixture identification verification (committed identification_ref CSVs)
# =============================================================================

@testset "Identification Reference Fixtures" begin
    ref_dir = joinpath(TEST_ROOT, "fixtures_data", "identification_ref")
    _read_ref(name) = readdlm(joinpath(ref_dir, name * ".csv"), ',', Float64)
    function _align_sign!(a::AbstractVector, b::AbstractVector)
        dot(a, b) < 0 && (a .*= -1)
        a
    end

    Y = _read_ref("Y")
    z = vec(_read_ref("z"))
    m = estimate_var(Y, 1)

    @testset "proxy_b1 reference" begin
        r = identify_proxy(m, reshape(z, :, 1); normalize=:unit_variance)
        b1 = Vector{Float64}(r.B0[:, 1])
        b1_ref = vec(_read_ref("proxy_b1"))
        _align_sign!(b1, b1_ref)
        @test isapprox(b1, b1_ref; rtol=1e-6, atol=1e-8)
    end

    @testset "long_run_Q impact reference" begin
        Q = identify_long_run(m)
        B0_lr = Matrix{Float64}(cholesky_factor(m)) * Q
        B0_ref = _read_ref("long_run_Q")
        for j in 1:size(B0_lr, 2)
            _align_sign!(view(B0_lr, :, j), view(B0_ref, :, j))
        end
        @test isapprox(B0_lr, B0_ref; rtol=1e-6, atol=1e-8)
    end

    @testset "long_run_irf reference" begin
        ir_lr = irf(m, 8; method=:long_run).values
        ir_ref = permutedims(reshape(vec(_read_ref("long_run_irf")), 3, 8, 3), (2, 1, 3))
        for j in 1:3
            col_est = copy(ir_lr[:, :, j])
            col_ref = ir_ref[:, :, j]
            if dot(vec(col_est), vec(col_ref)) < 0
                col_est .*= -1
            end
            @test isapprox(col_est, col_ref; rtol=1e-6, atol=1e-8)
        end
    end

    @testset "sign_impact p16/p84 reference bounds" begin
        chk = irf_vals -> irf_vals[1, 1, 1] > 0 && irf_vals[1, 2, 1] > 0
        s = identify_sign(m, chk, 8; max_draws=2000, store_all=true, rng=Xoshiro(75503))
        imps = reduce(hcat, (s.irf_draws[i, 1, :, 1] for i in 1:s.n_accepted))
        lo = [quantile(@view(imps[j, :]), 0.16) for j in 1:size(imps, 1)]
        hi = [quantile(@view(imps[j, :]), 0.84) for j in 1:size(imps, 1)]
        lo_ref = vec(_read_ref("sign_impact_p16"))
        hi_ref = vec(_read_ref("sign_impact_p84"))
        @test isapprox(lo, lo_ref; rtol=0.25, atol=0.20)
        @test isapprox(hi, hi_ref; rtol=0.25, atol=0.20)
    end
end
