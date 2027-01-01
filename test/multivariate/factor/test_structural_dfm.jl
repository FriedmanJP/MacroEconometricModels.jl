# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using LinearAlgebra
using Statistics
using Random
using MacroEconometricModels

@testset "Structural DFM — Core, Identification, IRF, FEVD & HD" begin

    function make_sdfm_data(; T_obs=200, N=20, q=3, seed=42)
        rng = Random.Xoshiro(seed)
        d = dgp_dynamic_factors(rng; A=0.5 * Matrix{Float64}(I, q, q), N=N,
                                T=T_obs, idio_sd=0.3)
        return d.X, q
    end

    sdfm_fglr(args...; kwargs...) = estimate_structural_dfm(args...; method=:fglr, kwargs...)

    # =========================================================================
    # Construction, One-Step / Two-Step, Identification & Basic Properties
    # =========================================================================

    @testset "Construction, One-Step & Two-Step Estimation" begin
        X, q = make_sdfm_data()
        T_obs, N = size(X)

        sdfm = sdfm_fglr(X, q; p=1, H=20)
        @test sdfm isa StructuralDFM{Float64}
        @test sdfm.gdfm isa GeneralizedDynamicFactorModel{Float64}
        @test sdfm.factor_var isa VARModel{Float64}
        @test sdfm.identification == :cholesky
        @test sdfm.p_var == 1 && length(sdfm.shock_names) == q

        # One-step from raw data
        sdfm_1 = sdfm_fglr(X, q; identification=:cholesky, p=2, H=30)
        @test sdfm_1.p_var == 2 && sdfm_1.factor_var.p == 2
        @test size(sdfm_1.structural_irf) == (30, N, q)
        @test size(sdfm_1.B0) == (q, q) && size(sdfm_1.Q) == (q, q)
        @test size(sdfm_1.loadings_td) == (N, q) && nvars(sdfm_1.factor_var) == q

        # Two-step from existing GDFM
        gdfm = estimate_gdfm(X, q)
        @test gdfm isa GeneralizedDynamicFactorModel{Float64}
        sdfm_2 = sdfm_fglr(gdfm; identification=:cholesky, p=1, H=25)
        @test sdfm_2.gdfm === gdfm
        @test size(sdfm_2.structural_irf) == (25, N, q)

        # Dimensions consistency & lag orders
        X_dim, _ = make_sdfm_data(; T_obs=150, N=15, q=2)
        sdfm_d = sdfm_fglr(X_dim, 2; p=1, H=25)
        @test size(sdfm_d.structural_irf) == (25, 15, 2)
        @test size(sdfm_d.B0) == (2, 2) && size(sdfm_d.Q) == (2, 2)
        @test size(sdfm_d.loadings_td) == (15, 2)
        @test nvars(sdfm_d.factor_var) == 2 && size(sdfm_d.gdfm.factors) == (150, 2)

        for p in (1, 2, 4)
            mp = sdfm_fglr(X, q; p=p, H=20)
            @test mp.p_var == p && mp.factor_var.p == p
        end
    end

    @testset "Cholesky & Factor-Space Sign Identification" begin
        X, q = make_sdfm_data()
        sdfm = sdfm_fglr(X, q; identification=:cholesky, p=1, H=20)

        # Ordered q×q panel impact (Λ K H)[order, :] is lower triangular
        P0 = sdfm.structural_irf[1, sdfm.id_order, :]
        for i in 1:q, j in (i+1):q
            @test abs(P0[i, j]) < 1e-10
        end
        @test sdfm.Q' * sdfm.Q ≈ Matrix{Float64}(I, q, q) atol=1e-10

        # Non-trivial IRFs
        @test sum(abs.(sdfm.structural_irf)) > 0
        @test maximum(abs.(sdfm.structural_irf[1, :, :])) > 1e-10
        @test mean(abs.(sdfm.structural_irf[16:20, :, :])) < 10 * mean(abs.(sdfm.structural_irf[1:5, :, :]))

        # Factor-space sign restrictions
        X2, _ = make_sdfm_data(; q=2)
        sign_check = irf_result -> irf_result[1, 1, 1] > 0
        sdfm_s = sdfm_fglr(X2, 2; identification=:sign, p=1, H=20,
                           restriction_space=:factor, sign_check=sign_check, max_draws=5000)
        @test sdfm_s.identification == :sign
        @test MacroEconometricModels._sdfm_factor_structural_irf(sdfm_s, 20)[1, 1, 1] > 0
        @test sdfm_s.Q * sdfm_s.Q' ≈ Matrix{Float64}(I, 2, 2) atol=1e-10
    end

    # =========================================================================
    # irf & sdfm_panel_irf Dispatches
    # =========================================================================

    @testset "irf & panel IRF dispatches and validation" begin
        X, q = make_sdfm_data()
        T_obs, N = size(X)
        sdfm = sdfm_fglr(X, q; p=1, H=30)

        irf_result = irf(sdfm, 20)
        @test irf_result isa ImpulseResponse{Float64}
        @test irf_result.horizon == 20 && size(irf_result.values) == (20, N, q)
        @test length(irf_result.variables) == N && length(irf_result.shocks) == q
        @test irf_result.ci_type == :none
        @test irf_result.values ≈ sdfm.structural_irf[1:20, :, :] atol=1e-10
        @test irf(sdfm, 20).values ≈ irf_result.values atol=1e-12

        # Horizons beyond estimation-time cache computed on demand
        irf_long = irf(sdfm, 50)
        @test irf_long.horizon == 50 && size(irf_long.values) == (50, N, q)
        @test all(isfinite, irf_long.values)
        @test irf_long.values[1:30, :, :] ≈ sdfm.structural_irf atol=1e-10

        # Project factor-space ImpulseResponse to panel space
        sdfm20 = sdfm_fglr(X, q; p=1, H=20)
        factor_irf_result = irf(sdfm20.factor_var, 20)
        panel_irf = irf(sdfm20, factor_irf_result)
        @test panel_irf isa ImpulseResponse{Float64} && size(panel_irf.values) == (20, N, q)
        scale = max.(vec(std(sdfm20.gdfm.X; dims=1)), 1e-10)
        for h in 1:20, j in 1:q
            @test panel_irf.values[h, :, j] ≈ scale .* (sdfm20.loadings_static * factor_irf_result.values[h, :, j]) atol=1e-10
        end
        f_stored = MacroEconometricModels._sdfm_factor_structural_irf(sdfm20, 20)
        f_ir = ImpulseResponse{Float64}(f_stored, zeros(20, q, q), zeros(20, q, q), 20,
                                        sdfm20.factor_var.varnames, sdfm20.shock_names, :none)
        @test irf(sdfm20, f_ir).values ≈ sdfm20.structural_irf atol=1e-10

        # Validation
        @test_throws ArgumentError irf(sdfm, 10; method=:cholesky)
        @test_throws ArgumentError irf(sdfm, 0)
        @test_throws ArgumentError irf(sdfm, -1)
        bad_irf1 = ImpulseResponse{Float64}(
            zeros(20, 2, 3), zeros(20, 2, 3), zeros(20, 2, 3),
            20, ["a", "b"], ["s1", "s2", "s3"], :none, nothing, 0.0)
        bad_irf2 = ImpulseResponse{Float64}(
            zeros(20, 3, 2), zeros(20, 3, 2), zeros(20, 3, 2),
            20, ["a", "b", "c"], ["s1", "s2"], :none, nothing, 0.0)
        @test_throws ArgumentError irf(sdfm20, bad_irf1)
        @test_throws ArgumentError irf(sdfm20, bad_irf2)
    end

    # =========================================================================
    # fevd Dispatches (Factor-Space & Panel-Space)
    # =========================================================================

    @testset "fevd dispatch, stored rotation & panel FEVD (SDFM-06)" begin
        X, q = make_sdfm_data()
        sdfm = sdfm_fglr(X, q; p=1, H=20)
        fevd_result = fevd(sdfm, 15)
        @test fevd_result isa FEVD{Float64}
        @test length(fevd_result.variables) == q && length(fevd_result.shocks) == q
        for h in 1:15, i in 1:q
            @test sum(fevd_result.proportions[i, :, h]) ≈ 1.0 atol=1e-10
        end

        # Stored sign rotation & shock names
        X2, _ = make_sdfm_data(; q=2)
        rng = Random.Xoshiro(42)
        sign_check = irf_result -> irf_result[1, 1, 1] > 0 && irf_result[1, 1, 2] < 0
        sdfm_s = sdfm_fglr(X2, 2; identification=:sign, p=1, H=20,
                           restriction_space=:factor, sign_check=sign_check,
                           max_draws=5000, rng=rng, shock_names=["demand", "supply"])
        H = 15
        fr = fevd(sdfm_s, H)
        @test fr.shocks == sdfm_s.shock_names == ["demand", "supply"]
        irf_vals = MacroEconometricModels._sdfm_factor_structural_irf(sdfm_s, H)
        _, props = MacroEconometricModels._compute_fevd(irf_vals, 2, H)
        @test fr.proportions ≈ props atol=1e-10
        signed_perm = all(count(x -> abs(x) > 1e-8, sdfm_s.Q[i, :]) == 1 &&
                          any(x -> isapprox(abs(x), 1; atol=1e-8), sdfm_s.Q[i, :]) for i in 1:2) &&
                      all(count(x -> abs(x) > 1e-8, sdfm_s.Q[:, j]) == 1 &&
                          any(x -> isapprox(abs(x), 1; atol=1e-8), sdfm_s.Q[:, j]) for j in 1:2)
        @test !signed_perm
        @test maximum(abs.(fr.proportions .- fevd(sdfm_s.factor_var, H).proportions)) > 1e-8
        @test_throws ArgumentError fevd(sdfm_s, H; method=:cholesky)
        @test_throws ArgumentError fevd(sdfm_s, H; check_func=sign_check)
        @test_throws ArgumentError fevd(sdfm_s, H; narrative_check=sign_check)

        # Panel FEVD shares sum to 1 and idiosyncratic column
        rng = Random.Xoshiro(715)
        T_p, N_p, q_p = 180, 10, 2
        Λ = 0.5 .* randn(rng, N_p, q_p)
        Λ[1, :] .= [1.2, 0.05]
        Xp = dgp_dynamic_factors(rng; A=0.4 * Matrix{Float64}(I, q_p, q_p), Lambda=Λ,
                                 N=N_p, T=T_p, idio_sd=0.15).X
        names = ["x$i" for i in 1:N_p]
        sdfm_p = estimate_structural_dfm(Xp, q_p; r=2, identification=:cholesky, order=[1, 2],
            p=1, H=20, standardize=false, varnames=names)
        d = fevd(sdfm_p, 12; space=:panel, include_idiosyncratic=false)
        @test d.variables == names && length(d.shocks) == q_p
        for h in 1:12, i in 1:N_p
            @test sum(d.proportions[i, :, h]) ≈ 1 atol=1e-10
        end
        dξ = fevd(sdfm_p, 12; space=:panel, include_idiosyncratic=true)
        @test dξ.shocks[end] == "Idiosyncratic" && length(dξ.shocks) == q_p + 1
        for h in 1:12, i in 1:N_p
            @test sum(dξ.proportions[i, :, h]) ≈ 1 atol=1e-10
        end
        ir0 = irf(sdfm_p, 1).values
        vξ = var(residuals(sdfm_p)[:, 1])
        common1 = sum(abs2, ir0[1, 1, :])
        @test dξ.proportions[1, end, 1] ≈ vξ / (vξ + common1) atol=1e-8
        @test occursin("x1", sprint(show, fevd(sdfm_p, 8; space=:panel)))
        @test fevd(sdfm_p, 20; space=:panel, include_idiosyncratic=false).proportions[1, 1, 20] > 0.8
        @test fevd(sdfm_p, 8; space=:factor).variables == sdfm_p.factor_var.varnames

        # MV4-H5 & M9: standardized-vs-raw unit alignment in panel FEVD & HD, and
        # AR(1) idiosyncratic FEV bounded by unconditional stationary variance var(xi)
        let rng = Xoshiro(71505)
            d_u = dgp_dynamic_factors(rng; A=[0.6 0.0; 0.0 0.5], N=12, T=220, idio_sd=0.4)
            # Persistent AR(1) idiosyncratic errors (rho = 0.85)
            E_ar = zeros(220, 12)
            for t in 2:220
                E_ar[t, :] = 0.85 .* E_ar[t - 1, :] .+ sqrt(1.0 - 0.85^2) * 0.4 .* randn(rng, 12)
            end
            X_base = d_u.F * d_u.Lambda' .+ E_ar
            X_big = 100.0 .+ 50.0 .* X_base

            s_std1 = estimate_structural_dfm(X_base, 2; method=:fglr, units=:standardized, identification=:cholesky)
            s_std50 = estimate_structural_dfm(X_big, 2; method=:fglr, units=:standardized, identification=:cholesky)
            fv1 = fevd(s_std1, 12; space=:panel, include_idiosyncratic=true)
            fv50 = fevd(s_std50, 12; space=:panel, include_idiosyncratic=true)
            @test fv50.proportions ≈ fv1.proportions atol=1e-6

            # idio_model=:ar1 FEV never exceeds unconditional stationary variance var(residuals)
            s_raw = estimate_structural_dfm(X_base, 2; method=:fglr, units=:raw, identification=:cholesky)
            fv_ar1 = fevd(s_raw, 20; space=:panel, include_idiosyncratic=true, idio_model=:ar1)
            xi_vars = vec(var(residuals(s_raw); dims=1))
            @test all(fv_ar1.decomposition[i, end, 20] <= xi_vars[i] * 1.05 for i in 1:12)

            # MV4-M9: HD under :fglr + units=:standardized standardizes actual (no raw +100 mean dump)
            hd_std = historical_decomposition(s_std50)
            @test verify_decomposition(hd_std; tol=1e-8)
            @test mean(abs, hd_std.actual) < 2.0
            @test abs(mean(hd_std.contributions[:, 1, end])) < 1.0
        end
    end

    # =========================================================================
    # StatsAPI, Display, TimeSeriesData, Validation, Refs & Report
    # =========================================================================

    @testset "StatsAPI, Display, TimeSeriesData, Validation & Refs" begin
        X, q = make_sdfm_data()
        sdfm = sdfm_fglr(X, q; p=1, H=20)

        @test nobs(sdfm) == size(X, 1) && dof(sdfm) > 0
        @test length(r2(sdfm)) == size(X, 2) && all(x -> 0 <= x <= 1, r2(sdfm))
        pred = predict(sdfm)
        @test size(pred) == size(X)
        @test residuals(sdfm) ≈ X - pred atol=1e-10
        @test coef(sdfm) == coef(sdfm.factor_var)
        @test MacroEconometricModels.loadings(sdfm) == sdfm.loadings_td
        @test MacroEconometricModels.factors(sdfm) == sdfm.static_factors

        io = IOBuffer()
        show(io, sdfm)
        output = String(take!(io))
        @test occursin("Structural DFM", output) && occursin("Cholesky", output)
        @test occursin("Dynamic factors", output) && occursin("Impact Matrix B0", output)
        @test occursin("Variance Explained", output)

        # Validation errors
        @test_throws ArgumentError sdfm_fglr(X, q; identification=:invalid)
        @test_throws ArgumentError sdfm_fglr(X, q; identification=:sign)
        @test_throws ArgumentError sdfm_fglr(X, q; p=0)
        @test_throws ArgumentError sdfm_fglr(X, q; H=0)

        # NaN / Inf panel data throw DataValidationError
        for badval in (NaN, Inf)
            Xbad = copy(X); Xbad[1, 1] = badval
            err = try; sdfm_fglr(Xbad, q; p=1, H=10); error("expected"); catch e; e; end
            @test err isa DataValidationError && (occursin("NaN", err.msg) || occursin("Inf", err.msg))
        end

        # TimeSeriesData dispatch preserves names + shock_names propagation
        X8, _ = make_sdfm_data(; q=2, N=8)
        names8 = ["v$i" for i in 1:8]
        ts = TimeSeriesData(X8; varnames=names8)
        s_ts = sdfm_fglr(ts, 2; p=1, H=10)
        @test s_ts.varnames == names8 && irf(s_ts, 5).variables == names8
        g_ts = estimate_gdfm(ts, 2)
        s_ts2 = sdfm_fglr(g_ts; p=1, H=10)
        @test g_ts.varnames == names8 && s_ts2.varnames == names8 && irf(s_ts2, 5).variables == names8
        s_rt = MacroEconometricModels._reconstruct_from_container(MacroEconometricModels._build_container(s_ts))
        @test s_rt.varnames == names8 && s_rt.shock_names == s_ts.shock_names

        s_sn = sdfm_fglr(X8, 2; p=1, H=10, shock_names=["demand", "supply"])
        @test s_sn.shock_names == ["demand", "supply"]
        @test irf(s_sn, 5).shocks == ["demand", "supply"] && fevd(s_sn, 5).shocks == ["demand", "supply"]
        shown_sn = sprint(show, s_sn)
        @test occursin("demand", shown_sn) && occursin("supply", shown_sn)
        @test_throws ArgumentError sdfm_fglr(X8, 2; p=1, H=10, shock_names=["only_one"])

        # refs / report & bibliography keys
        apa_g = sprint(io -> refs(io, g_ts; format=:text))
        @test occursin("Forni", apa_g) && occursin("2000", apa_g)
        apa_s = sprint(io -> refs(io, s_ts2; format=:text))
        @test occursin("Forni", apa_s) && occursin("2009", apa_s) && occursin("2005", apa_s)
        rpt = sprint(report, s_ts2)
        @test occursin("Factor VAR", rpt) && occursin("Identification", rpt)
        for k in (:forni_hallin_lippi_reichlin2000, :forni_hallin_lippi_reichlin2005,
                  :hallin_liska2007, :forni_gambetti2010, :stock_watson2005,
                  :stock_watson2016, :bai_ng2007, :amengual_watson2007)
            @test !isempty(strip(sprint(io -> refs(io, [k]; format=:text))))
        end
    end

    # =========================================================================
    # SDFM-04: compute_Q Routing, Long-Run & Manifests
    # =========================================================================

    function _panel_lr(sdfm)
        fv = sdfm.factor_var
        n, p = nvars(fv), fv.p
        A_sum = sum(MacroEconometricModels.extract_ar_coefficients(fv.B, n, p))
        sdfm.loadings_static * inv(I - A_sum) * sdfm.B0
    end

    @testset "Panel long-run & compute_Q identification routing (SDFM-04)" begin
        rng = Random.Xoshiro(713)
        T_obs, N, q = 220, 10, 2
        Φ = [0.5 0.0; 0.1 0.4]
        Λ = 0.4 .* randn(rng, N, q)
        Λ[1:2, :] .= [1.0 0.0; 0.5 1.0]
        X = dgp_dynamic_factors(rng; A=Φ, Lambda=Λ, N=N, T=T_obs, idio_sd=0.15).X
        names = ["prod", "hours", ["x$i" for i in 3:N]...]
        sdfm = estimate_structural_dfm(X, q; r=2, identification=:long_run,
            target_vars=["prod", "hours"], varnames=names, p=1, H=24, standardize=false)
        @test abs(_panel_lr(sdfm)[1, 2]) < 1e-8
        @test_throws ArgumentError irf(sdfm, 8; method=:cholesky)
        @test_throws ArgumentError fevd(sdfm, 8; method=:cholesky)
        d = fevd(sdfm, 8)
        irf_f = MacroEconometricModels._sdfm_factor_structural_irf(sdfm, 8)
        _, props = MacroEconometricModels._compute_fevd_rect(irf_f, 2, 2, 8)
        @test d.proportions ≈ props atol=1e-10

        # compute_Q methods yield orthogonal Q consumed by irf/fevd
        rng = Random.Xoshiro(7131)
        Xq = dgp_dynamic_factors(rng; A=0.5 * Matrix{Float64}(I, 2, 2), N=8, T=260, idio_sd=0.25).X
        sign_fn = irf -> irf[1, 1, 1] > 0
        narr = shocks -> true
        methods = (
            (:narrative, (sign_check=sign_fn, narrative_check=narr, max_draws=2000, rng=Random.Xoshiro(3))),
            (:fastica, (rng=Random.Xoshiro(4),)),
            (:student_t, NamedTuple()),
            (:garch, NamedTuple()),
        )
        for (id, kw) in methods
            m = estimate_structural_dfm(Xq, 2; r=2, identification=id, p=1, H=10, standardize=false, kw...)
            @test m.identification === id
            @test m.Q' * m.Q ≈ I(2) atol=1e-8
            @test irf(m, 6).horizon == 6
            @test_throws ArgumentError fevd(m, 6; method=:cholesky)
        end

        rest = SVARRestrictions(2; signs=[SignRestriction(1, 1, 0, 1)])
        sdfm_a = estimate_structural_dfm(Xq, 2; r=2, identification=:arias,
            restrictions=rest, p=1, H=8, max_draws=2000, rng=Random.Xoshiro(5), standardize=false)
        @test sdfm_a.Q' * sdfm_a.Q ≈ I(2) atol=1e-8

        @test_throws ArgumentError estimate_structural_dfm(Xq, 2; identification=:not_a_method)
        msg = try; estimate_structural_dfm(Xq, 2; identification=:not_a_method); ""; catch e; sprint(showerror, e); end
        @test (occursin("long_run", msg) || occursin("fastica", msg)) &&
              occursin("lewis_tvv", msg) && occursin("sv_em", msg)
        @test :lewis_tvv in MacroEconometricModels._SDFM_ID_METHODS
        @test :sv_em in MacroEconometricModels._SDFM_ID_METHODS
        @test :gmm_moments in MacroEconometricModels._SDFM_ID_METHODS
        @test :lewis_tvv in MacroEconometricModels._SDFM_COMPUTE_Q_METHODS
        @test :sv_em in MacroEconometricModels._SDFM_COMPUTE_Q_METHODS

        sdfm_tvv = estimate_structural_dfm(Xq, 2; r=2, identification=:lewis_tvv, p=1, H=8,
            standardize=false, rng=Random.Xoshiro(830), id_kwargs=(n_starts=2, max_iter=20, K=2))
        @test sdfm_tvv.identification === :lewis_tvv
        @test sdfm_tvv.Q' * sdfm_tvv.Q ≈ I(2) atol=1e-8
        sdfm_sv = estimate_structural_dfm(Xq, 2; r=2, identification=:sv_em, p=1, H=8,
            standardize=false, rng=Random.Xoshiro(831),
            id_kwargs=(max_iter=5, gibbs_draws=10, gibbs_burn=1, b_iter=1))
        @test sdfm_sv.identification === :sv_em
        @test sdfm_sv.Q' * sdfm_sv.Q ≈ I(2) atol=1e-8

        # Stochastic identification seed-identical & manifest recording
        rng = Random.Xoshiro(88)
        Xs = dgp_dynamic_factors(rng; A=0.5 * Matrix{Float64}(I, 2, 2), N=8, T=200, idio_sd=0.3).X
        for id in (:fastica, :narrative)
            kw = id === :narrative ?
                (sign_check=(irf -> irf[1, 1, 1] > 0), narrative_check=(shocks -> true), max_draws=2000) : NamedTuple()
            a = estimate_structural_dfm(Xs, 2; r=2, identification=id, p=1, H=8,
                standardize=false, rng=Random.Xoshiro(99), kw...)
            b = estimate_structural_dfm(Xs, 2; r=2, identification=id, p=1, H=8,
                standardize=false, rng=Random.Xoshiro(99), kw...)
            @test a.Q ≈ b.Q
        end

        Xm = randn(Random.Xoshiro(26), 80, 8)
        sm1 = estimate_structural_dfm(Xm, 2; r=2, p=1, H=4, seed=1)
        @test sm1.manifest isa ReproManifest && sm1.manifest.seed == 1
        sm2 = estimate_structural_dfm(Xm, 2; r=2, p=1, H=4, method=:fhlz, n_perm=5, seed=7)
        @test sm2.manifest isa ReproManifest && sm2.manifest.seed == 7
    end

    # =========================================================================
    # SDFM-19: Stored-Q Panel HD & Auto q via Bai-Ng
    # =========================================================================

    @testset "SDFM panel HD & auto q via Bai-Ng (SDFM-19)" begin
        rng = Random.Xoshiro(729)
        T_obs, N, q = 160, 8, 2
        X = dgp_dynamic_factors(rng; A=0.45 * Matrix{Float64}(I, q, q), N=N, T=T_obs, idio_sd=0.2).X
        names = ["x$i" for i in 1:N]
        sdfm = estimate_structural_dfm(X, q; r=2, identification=:sign,
            sign_restrictions=[("x1", 1, 1:1, :positive)],
            varnames=names, p=1, H=12, max_draws=3000, rng=Random.Xoshiro(729), standardize=false)
        hd = historical_decomposition(sdfm)
        @test verify_decomposition(hd; tol=1e-8)
        @test size(hd.contributions) == (effective_nobs(sdfm.factor_var), N, q + 1)
        @test hd.variables == names && hd.shock_names == vcat(sdfm.shock_names, ["Idiosyncratic"])
        @test_throws ArgumentError historical_decomposition(sdfm; method=:cholesky)
        hd_chol = historical_decomposition(estimate_structural_dfm(
            X, q; r=2, identification=:cholesky, p=1, H=12, standardize=false, varnames=names))
        @test maximum(abs.(hd.contributions[:, :, 1:q] .- hd_chol.contributions[:, :, 1:q])) > 1e-8

        # HD recovers shock-1 path on loading-heavy series
        rng = Random.Xoshiro(7292)
        T2, N2 = 400, 20
        Φ = [0.5 0.0; 0.0 0.3]
        Λ = 0.3 .* randn(rng, N2, 2)
        Λ[1, :] .= [1.5, 0.05]
        d = dgp_dynamic_factors(rng; A=Φ, Lambda=Λ, N=N2, T=T2, idio_sd=0.1)
        sdfm2 = estimate_structural_dfm(d.X, 2; r=2, identification=:cholesky, order=[1, 2],
            p=1, H=40, standardize=false)
        hd2 = historical_decomposition(sdfm2)
        F1 = zeros(T2, 2); F1[1, 1] = d.eps[1, 1]
        for t in 2:T2
            F1[t, :] = Φ * F1[t-1, :]
            F1[t, 1] += d.eps[t, 1]
        end
        true_c = (F1 * Λ')[:, 1]
        est = hd2.contributions[:, 1, 1]
        tgt = true_c[(sdfm2.p_var + 1):end]
        ρ = abs(cor(est, tgt))
        @test ρ > 0.9
        @test plot_result(hd2) isa MacroEconometricModels.PlotOutput

        # Auto q via Bai-Ng 2007
        rng = Random.Xoshiro(71910)
        u = randn(rng, 120, 2)
        Xbn = u * randn(rng, 16, 2)'
        Xbn[2:end, :] .+= u[1:end-1, :] * randn(rng, 16, 2)'
        Xbn .+= 0.3 .* randn(rng, 120, 16)
        sdfm_bn = estimate_structural_dfm(Xbn, :auto; q_method=:bai_ng, q_max=4, r=4, p=1,
            H=8, identification=:cholesky, standardize=false)
        @test sdfm_bn.gdfm.q >= 1
        bn = bai_ng_q(sdfm_bn)
        @test bn isa BaiNgQResult && 0 <= bn.q_D1 <= bn.r
    end

    @testset "#1173 StructuralDFM proxy first_stage_F & :fhlz bootstrap; #1169 :fglr Stine scaling" begin
        # 1. #1173 #1: Under pure noise z ⊥ u with q = 3 and q = 5, mean(first_stage_F) ≈ 1.0 (NOT ≈ q)
        for q_px in (3, 5)
            F_null = Vector{Float64}(undef, 40)
            let rng = Xoshiro(117300 + q_px)
                A_px = 0.4 * Matrix{Float64}(I, q_px, q_px)
                for rep in 1:40
                    X_px = dgp_dynamic_factors(rng; A=A_px, N=16, T=120, idio_sd=0.25).X
                    z_noise = randn(rng, 120)
                    m_px = MacroEconometricModels._suppress_warnings(() -> estimate_structural_dfm(
                        X_px, q_px; r=q_px, identification=:proxy,
                        instrument=z_noise, normalize=(1, 1.0), p=1, H=6, standardize=false))
                    F_null[rep] = m_px.first_stage_F
                end
            end
            @test 0.5 <= mean(F_null) <= 1.8
            @test count(>(10.0), F_null) <= 1
        end

        # Relevant instrument still yields strong first-stage F (> 20)
        let rng = Xoshiro(117311)
            # Make observable 1 load strongly on shock 1
            Lambda_rel = 0.3 .* randn(rng, 16, 3)
            Lambda_rel[1, :] .= [1.5, 0.0, 0.0]
            X_rel = dgp_dynamic_factors(rng; A=0.4 * Matrix{Float64}(I, 3, 3), Lambda=Lambda_rel, N=16, T=160, idio_sd=0.2)
            z_rel = X_rel.eps[:, 1] .+ 0.25 .* randn(rng, 160)
            m_rel = estimate_structural_dfm(X_rel.X, 3; r=3, identification=:proxy,
                instrument=z_rel, normalize=(1, 1.0), p=1, H=6, standardize=false)
            @test m_rel.first_stage_F > 20.0
        end

        # Singular dynamic-factor case r = 4 > q = 2 must not throw DimensionMismatch in _sdfm_proxy_H
        let rng = Xoshiro(117312)
            T_rq, N_rq, q_rq, r_rq = 160, 18, 2, 4
            u_rq = randn(rng, T_rq, q_rq)
            L0_rq = 0.3 .* randn(rng, N_rq, q_rq)
            L1_rq = 0.3 .* randn(rng, N_rq, q_rq)
            L0_rq[1, :] .= [1.5, 0.0]
            X_rq = u_rq * L0_rq'
            X_rq[2:end, :] .+= u_rq[1:(end - 1), :] * L1_rq'
            X_rq .+= 0.2 .* randn(rng, T_rq, N_rq)
            z_rq = u_rq[:, 1] .+ 0.25 .* randn(rng, T_rq)
            m_rq = estimate_structural_dfm(X_rq, q_rq; r=r_rq, identification=:proxy,
                instrument=z_rq, normalize=(1, 1.0), p=1, H=6, standardize=false)
            @test m_rq.first_stage_F > 20.0
            @test isapprox(irf(m_rq, 1).values[1, 1, 1], 1.0; atol=1e-10)
        end

        # 2. #1169: :fglr bootstrap uses Stine k = 1 + r * p on factor VAR residuals
        let rng = Xoshiro(116906)
            X_fg = dgp_dynamic_factors(rng; A=[0.4 0.1; 0.0 0.35], N=12, T=45, idio_sd=0.25).X
            sdfm_fg = estimate_structural_dfm(X_fg, 2; r=2, p=2, H=6, identification=:cholesky, standardize=false)
            ir_fg_b = irf(sdfm_fg, 6; ci_method=:bootstrap, n_boot=160, bootstrap=:iid, seed=42)
            pt_fg = irf(sdfm_fg, 6).values
            @test all(ir_fg_b.ci_lower[1, :, :] .<= ir_fg_b.ci_upper[1, :, :])
            # Verify normalized bootstrap residual pool matches k = 1 + r * p = 5
            k_fg = ncoefs(sdfm_fg.factor_var)
            T_fg = size(sdfm_fg.factor_var.U, 1)
            @test k_fg == 5
            U_raw_c = sdfm_fg.factor_var.U .- mean(sdfm_fg.factor_var.U; dims=1)
            U_pool = MacroEconometricModels._bootstrap_residual_pool(sdfm_fg.factor_var.U, k_fg; center=true, dof_adjust=true)
            @test isapprox(sum(abs2, U_pool) / sum(abs2, U_raw_c), T_fg / (T_fg - k_fg); rtol=1e-12)
            # Impact diagonals sit cleanly inside 68% bootstrap bands (not systematically shrunk below point)
            mid_11 = 0.5 * (ir_fg_b.ci_lower[1, 1, 1] + ir_fg_b.ci_upper[1, 1, 1])
            @test abs(mid_11 - pt_fg[1, 1, 1]) / max(abs(pt_fg[1, 1, 1]), 1e-6) < 0.12
        end

        # 3. #1173 #3: :fhlz bootstrap skips spurious VAR(1) on whitened innovations & :proxy works
        let rng = Xoshiro(117313)
            d_fz = dgp_infinite_gdfm(rng; T=60, N=12, q=2, n_permanent=0, a_coef=0.4, signal_share=0.8)
            sdfm_fz = estimate_structural_dfm(d_fz.X, 2; method=:fhlz, identification=:cholesky,
                p_max=2, n_perm=8, H=8, seed=1173)
            ir_fz_pt = irf(sdfm_fz, 8).values
            ir_fz_b = irf(sdfm_fz, 8; ci_method=:bootstrap, n_boot=250, bootstrap=:iid, seed=1173)
            # Without spurious VAR(1) (T_eff-q-2)/(T_eff-1) shrinkage, h=0 midpoint matches point cleanly
            mid_fz = 0.5 * (ir_fz_b.ci_lower[1, 1, 1] + ir_fz_b.ci_upper[1, 1, 1])
            @test isapprox(mid_fz / ir_fz_pt[1, 1, 1], 1.0; atol=0.04)

            # :fhlz :proxy bootstrap routes through minimal VARModel without error
            z_fz = d_fz.innovations[:, 1] .+ 0.3 .* randn(rng, 60)
            sdfm_fz_px = estimate_structural_dfm(d_fz.X, 2; method=:fhlz, identification=:proxy,
                instrument=z_fz, normalize=(1, 1.0), p_max=2, n_perm=8, H=6, seed=1174)
            ir_fz_px = irf(sdfm_fz_px, 6; ci_method=:bootstrap, n_boot=40, bootstrap=:iid, seed=1174)
            @test isapprox(ir_fz_px.ci_lower[1, 1, 1], 1.0; atol=1e-10)
            @test isapprox(ir_fz_px.ci_upper[1, 1, 1], 1.0; atol=1e-10)

            # Unclamped _forecast_sdfm_fhlz: construct skewed zero-mean shocks with tight conf_level=0.01
            # so sample quantiles (0.495/0.505) can genuinely lie strictly on one side of F_fc = 0
            T_eff_fz = size(sdfm_fz.factor_var.U, 1)
            n_hi = max(1, div(T_eff_fz, 10))
            u_sk = vcat(fill(3.0, n_hi), fill(-3.0 * n_hi / (T_eff_fz - n_hi), T_eff_fz - n_hi))
            sh_sk = hcat(u_sk, -u_sk)
            p_sk = sdfm_fz.p_var
            Y_sk = vcat(zeros(p_sk, 2), sh_sk)
            fv_sk = MacroEconometricModels.VARModel(Y_sk, p_sk, zeros(1 + 2 * p_sk, 2), sh_sk,
                Matrix{Float64}(I, 2, 2), 0.0, 0.0, 0.0, sdfm_fz.factor_var.varnames, nothing)
            sdfm_sk = MacroEconometricModels.StructuralDFM{Float64}(
                sdfm_fz.gdfm, fv_sk, sdfm_fz.B0, sdfm_fz.Q, sdfm_fz.identification,
                sdfm_fz.structural_irf, sdfm_fz.loadings_td, sdfm_fz.p_var,
                sdfm_fz.shock_names, sdfm_fz.varnames, sdfm_fz.K, sdfm_fz.r,
                sdfm_fz.method, sdfm_fz.static_factors, sdfm_fz.loadings_static,
                sdfm_fz.shock_variance_share, sdfm_fz.units, sdfm_fz.identified_set,
                sdfm_fz.acceptance_rate, sdfm_fz.id_order, sdfm_fz.lag_criterion,
                sdfm_fz.max_eigenvalue_modulus, sdfm_fz.instrument, sdfm_fz.first_stage_F,
                sdfm_fz.dates, sdfm_fz.manifest)
            fc_sk = forecast(sdfm_sk, 2; ci_method=:bootstrap, n_boot=400, conf_level=0.01, seed=1175)
            # Without clamping, skewed zero-mean shocks yield median < 0, so factors_upper < factors (= 0)
            @test any(fc_sk.factors_upper .< fc_sk.factors)
        end
    end
end
