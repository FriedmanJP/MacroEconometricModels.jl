# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using DataFrames
using LinearAlgebra
using MacroEconometricModels
using Random
using Statistics
using StatsAPI
using Test

const _MEM = MacroEconometricModels

@testset "Wave 2 Protocol Remediation (v2.2.2)" begin
    rng = Xoshiro(222001)

    # ── Shared compact fixtures ──────────────────────────────────────────────
    n = 120
    X = hcat(ones(n), randn(rng, n, 2))
    y_lin = X * [1.0, 0.7, -0.4] .+ 0.4 .* randn(rng, n)
    p_bin = 1.0 ./ (1.0 .+ exp.(-(X * [0.1, 0.9, -0.6])))
    yb = Float64.(rand(rng, n) .< p_bin)
    y_ord = [v < -0.4 ? 1 : (v < 0.5 ? 2 : 3) for v in (X[:, 2:3] * [0.8, -0.5] .+ randn(rng, n))]
    y_ml = map(1:n) do i
        e = -log.(-log.(rand(rng, 3)))
        argmax([e[1], X[i, 2] + e[2], -X[i, 3] + e[3]])
    end

    df_p = DataFrame(
        id=repeat(1:10; inner=12),
        t=repeat(1:12, 10),
        y=y_lin,
        yb=yb,
        x1=X[:, 2],
        x2=X[:, 3],
        z1=randn(rng, n),
        z2=randn(rng, n),
    )
    pd = xtset(df_p, :id, :t)

    # Non-zero-mean heteroskedastic series for all univariate volatility models
    n_vol = 200
    y_vol = Vector{Float64}(undef, n_vol)
    h_vol = 0.4
    for t in 1:n_vol
        e = sqrt(h_vol) * randn(rng)
        y_vol[t] = 0.75 + e
        h_vol = 0.1 + 0.18 * e^2 + 0.65 * h_vol
    end

    # ── 1. default_ci_level instance parity (EMP-123 + full sweep) ───────────
    @testset "default_ci_level honors stored confidence/alpha levels" begin
        m_ml = estimate_mlogit(y_ml, X; varnames=["const", "x1", "x2"])
        me95 = marginal_effects(m_ml; conf_level=0.95)
        me80 = marginal_effects(m_ml; conf_level=0.80)
        @test default_ci_level(me95) == 0.95
        @test default_ci_level(me80) == 0.80

        ct95 = coeftable(m_ml; level=0.95)
        @test default_ci_level(ct95) == 0.95

        ar_ci = AndersonRubinCI{Float64}(
            [(0.1, 0.9)], false, false, true, 0.95, 3.84, -2.0, 2.0, 0.2, 0.8, 0.5, 1, :chi2, "x1")
        @test default_ci_level(ar_ci) == 0.95

        wb = WildClusterBootstrap{Float64}(
            "x1", 2, 0.5, 0.0, 2.1, 0.04, 0.04, 0.036, 0.05, 0.95, 0.92,
            randn(rng, 20), 20, 6, :rademacher, true, false, nothing)
        @test default_ci_level(wb) == 0.92

        iv_band = LPIVARBand{Float64}(
            zeros(2, 1), ones(2, 1), fill([(0.0, 1.0)], 2, 1), fill(true, 2, 1),
            fill(false, 2, 1), zeros(2, 1), ones(2, 1), fill(0.5, 2, 1),
            fill(0, 2, 1), 1, 0.90, 2.71, 1, ["y1"], "shock")
        @test default_ci_level(iv_band) == 0.90

        nm = NARDLMultipliers{Float64}(
            [0, 1], [1], ["x1"], zeros(2, 1), zeros(2, 1), zeros(2, 1),
            -ones(2, 1), ones(2, 1), -ones(2, 1), ones(2, 1), -ones(2, 1), ones(2, 1),
            [0.1], [-0.1], 10, 0.85, nothing)
        @test default_ci_level(nm) == 0.85

        rb = RobustBayesResult(
            zeros(2, 1, 1), ones(2, 1, 1), zeros(2, 1, 1), ones(2, 1, 1),
            zeros(2, 1, 1), ones(2, 1, 1), 0.5, 0.0, 0.68, ["y1"], ["s1"])
        @test default_ci_level(rb) == 0.68

        lp_irf = LPImpulseResponse{Float64}(
            zeros(2, 1), -ones(2, 1), ones(2, 1), ones(2, 1),
            1, ["y1"], "s1", :newey_west, 0.95, nothing)
        @test default_ci_level(lp_irf) == 0.95

        lp_fevd = LPFEVD{Float64}(
            zeros(1, 1, 2), zeros(1, 1, 2), ones(1, 1, 2), zeros(1, 1, 2), ones(1, 1, 2),
            :r2, 1, 10, 0.80, false, ["y1"], ["s1"], 10, 10, 0)
        @test default_ci_level(lp_fevd) == 0.80

        lp_fc = LPForecast{Float64}(
            zeros(2, 1), -ones(2, 1), ones(2, 1), ones(2, 1),
            2, [1], 1, zeros(2), 0.75, :analytical, ["y1"], nothing)
        @test default_ci_level(lp_fc) == 0.75

        qirf = QuantileImpulseResponse{Float64}(
            zeros(2, 1, 1), -ones(2, 1, 1), ones(2, 1, 1),
            1, [0.5], 0.5, 1.0, :qvar, :bootstrap, 0.85, ["y1"], ["s1"])
        @test default_ci_level(qirf) == 0.85

        @test default_ci_level(ARIMAForecast{Float64}([1.0], [0.5], [1.5], [0.25], 1, 0.95, nothing)) == 0.95
        @test default_ci_level(BVARForecast{Float64}([1.0;;], [0.5;;], [1.5;;], 1, 0.80, :mean, ["y1"], nothing, nothing)) == 0.80
        @test default_ci_level(ConditionalForecast{Float64}([1.0;;], [0.5;;], [1.5;;], 1, 0.70, ["y1"],
            ForecastCondition{Float64}[], [0.0;;], [0.0;;], :cholesky, 10, Int[], 0.0, 1.0, nothing)) == 0.70
        @test default_ci_level(FactorForecast{Float64}([1.0;;], [1.0;;], [0.5;;], [1.5;;],
            [0.5;;], [1.5;;], [0.25;;], [0.25;;], 1, 0.90, :theoretical, nothing)) == 0.90
        @test default_ci_level(MIDASForecast{Float64}([1.0], [0.5], [1.5], [0.25], 1, 0.88, nothing)) == 0.88
        @test default_ci_level(MSForecast{Float64}([1.0], [0.5], [1.5], [0.25], [0.5 0.5], 1, 0.92, 10, nothing, nothing)) == 0.92
        @test default_ci_level(STARForecast{Float64}([1.0], [0.5], [1.5], [0.25], 1, 0.85, 10, nothing, nothing)) == 0.85
        @test default_ci_level(ThresholdForecast{Float64}([1.0], [0.5], [1.5], [0.25], 1, 0.75, 10, nothing, nothing)) == 0.75
        @test default_ci_level(VARForecast{Float64}([1.0;;], [0.5;;], [1.5;;], 1, :analytical, 0.95, ["y1"], nothing, nothing)) == 0.95
        @test default_ci_level(VECMForecast{Float64}([1.0;;], [0.1;;], [0.5;;], [1.5;;], 1, :analytical, 0.80, ["y1"], nothing)) == 0.80
        @test default_ci_level(VolatilityForecast{Float64}([1.0], [0.5], [1.5], [0.25], 1, 0.90, :garch, nothing)) == 0.90

        # Significance alpha structs return 1 - alpha
        cv = Dict(1 => -4.0, 5 => -3.5, 10 => -3.1)
        bt = ARDLBoundsTest{Float64}(5.0, -3.6, 1, 3, :pss, [0.01, 0.05, 0.10],
            [3.0, 2.5, 2.0], [4.0, 3.5, 3.0], [-4.0, -3.5, -3.0], [-3.0, -2.5, -2.0],
            0.05, :cointegrated, :cointegrated, 80)
        @test default_ci_level(bt) ≈ 0.95 atol=1e-12
        sr = StabilityResult{Float64}(:cusum, [1, 2], [0.1, 0.2], [1.0, 1.0], [-1.0, -1.0],
            false, nothing, 0.05, [0.1, 0.2], 50, 2)
        @test default_ci_level(sr) ≈ 0.95 atol=1e-12
    end

    # ── 2. Volatility StatsAPI.fitted returns conditional mean (EMP-057) ─────
    @testset "Volatility fitted(m) returns conditional mean, not variance" begin
        vol_models = (
            estimate_arch(y_vol, 1),
            estimate_garch(y_vol, 1, 1),
            estimate_egarch(y_vol, 1, 1),
            estimate_gjr_garch(y_vol, 1, 1),
            estimate_igarch(y_vol, 1, 1),
            estimate_aparch(y_vol, 1, 1),
            estimate_figarch(y_vol, 1, 1; trunc_lag=50),
            estimate_fiegarch(y_vol, 1, 1; trunc_lag=50),
            estimate_cgarch(y_vol),
        )
        for m in vol_models
            f = fitted(m)
            @test f == m.fitted
            @test isapprox(f .+ residuals(m), response(m); atol=1e-10)
            @test !isapprox(f, predict(m); atol=1e-4)
        end

        gm = estimate_garch_midas(y_vol; K=4, m=10, rv=:realized)
        @test fitted(gm) == fill(gm.mu, length(gm.ret_idx))
        @test length(fitted(gm)) == nobs(gm)
        @test isapprox(fitted(gm) .+ residuals(gm), gm.y[gm.ret_idx]; atol=1e-10)
        @test !isapprox(fitted(gm), predict(gm); atol=1e-4)

        sv = estimate_sv(y_vol; n_draws=20, burnin=10, seed=42)
        @test fitted(sv) == predict(sv)
    end

    # ── 3. MIDASModel coefnames preserves varnames (EMP-060) ─────────────────
    @testset "MIDASModel coefnames preserves parameter labels" begin
        y_lf = randn(rng, 40)
        x_hf = randn(rng, 120)
        m_exp = estimate_midas(y_lf, x_hf; m=3, K=6, weights=:expalmon)
        @test coefnames(m_exp) == m_exp.varnames
        @test length(coefnames(m_exp)) == length(coef(m_exp))
        @test any(nm -> occursin("HF", nm), coefnames(m_exp))
        @test !("x_1" in coefnames(m_exp))

        m_um = estimate_midas(y_lf, x_hf; m=3, K=3, weights=:umidas)
        @test coefnames(m_um) == m_um.varnames
        @test length(coefnames(m_um)) == length(coef(m_um))

        # Fallback when varnames only spans the linear beta block
        m_short = MIDASModel{Float64}(
            m_exp.y, m_exp.Xlags, m_exp.Wlin, m_exp.theta, m_exp.beta, m_exp.vcov_mat,
            m_exp.weights_kind, m_exp.m, m_exp.K, m_exp.p_ar, m_exp.poly_degree, m_exp.h,
            m_exp.w, m_exp.fitted, m_exp.residuals, m_exp.ssr, m_exp.sigma2, m_exp.r2,
            m_exp.adj_r2, m_exp.loglik, m_exp.aic, m_exp.bic,
            m_exp.varnames[1:length(m_exp.beta)], m_exp.converged, m_exp.dates)
        @test coefnames(m_short) == vcat(m_exp.varnames[1:length(m_exp.beta)],
                                         ["theta_$i" for i in eachindex(m_exp.theta)])
    end

    # ── 4. PenalizedRegModel adjr2 uses effective df_star (EMP-117) ──────────
    @testset "PenalizedRegModel adjr2 uses df_star" begin
        nhd, phd = 40, 50
        Xhd = randn(rng, nhd, phd)
        yhd = Xhd[:, 1] .* 0.8 .+ 0.7 .* randn(rng, nhd)
        mr = estimate_ridge(yhd, Xhd; lambda=10.0)
        @test length(mr.active_set) == phd
        @test mr.df_star < nhd - 1
        expected = 1.0 - (1.0 - r2(mr)) * (nhd - 1) / (nhd - 1 - mr.df_star)
        @test adjr2(mr) ≈ expected atol=1e-12
        @test adjr2(mr) > -1.0
        @test adjr2(mr) < r2(mr)

        # OLS limit consistency at tiny penalty with p < n
        Xlo = randn(rng, 60, 3)
        ylo = 1.0 .+ Xlo * [0.8, -0.5, 0.3] .+ 0.4 .* randn(rng, 60)
        mr_ols = estimate_ridge(ylo, Xlo; lambda=1e-10)
        m_ols = estimate_reg(ylo, hcat(ones(60), Xlo))
        @test adjr2(mr_ols) ≈ adjr2(m_ols) atol=1e-6
    end

    # ── 5. LDV r2 (EMP-128) & Panel modelmatrix/response (EMP-134) ───────────
    @testset "LDV r2 and Panel modelmatrix/response" begin
        m_log = estimate_logit(yb, X)
        m_prb = estimate_probit(yb, X)
        m_ol = estimate_ologit(y_ord, X[:, 2:3])
        m_op = estimate_oprobit(y_ord, X[:, 2:3])
        m_ml = estimate_mlogit(y_ml, X)
        for m in (m_log, m_prb, m_ol, m_op, m_ml)
            @test r2(m) === m.pseudo_r2
            @test r2(m) ≈ 1.0 - m.loglik / m.loglik_null atol=1e-10
        end

        m_pfe = estimate_panel_reg(pd, :y, [:x1, :x2]; model=:fe)
        m_piv = estimate_panel_iv(pd, :y, [:x1], [:x2], [:z1, :z2]; model=:fe)
        m_plg = estimate_panel_logit(pd, :yb, [:x1, :x2])
        m_ppr = estimate_panel_probit(pd, :yb, [:x1, :x2])
        for m in (m_pfe, m_piv, m_plg, m_ppr)
            @test modelmatrix(m) === m.X
            @test response(m) === m.y
            @test size(modelmatrix(m), 1) == length(response(m))
        end
    end

    # ── 6. HypothesisTest pvalue / nobs / dof completeness (EMP-146) ─────────
    @testset "HypothesisTest StatsAPI pvalue / nobs / dof parity" begin
        gr = GrangerCausalityResult{Float64}(6.2, 0.045, 2, [1], 2, 2, 2, 100, :wald)
        lr = LRTestResult{Float64}(4.8, 0.028, 1, -100.0, -97.6, 2, 3, 80, 80)
        lm = LMTestResult{Float64}(3.9, 0.048, 1, 80, 0.2)
        jb = NormalityTestResult{Float64}(:jarque_bera, 2.5, 0.286, 4, 2, 90, nothing, nothing)
        pt = PanelTestResult{Float64}("Hausman", 5.1, 0.078, 2, "FE vs RE")
        pvt = PVARTestResult{Float64}("Hansen J", 2.4, 0.301, 2, 6, 4)
        rd = RegDiagnosticResult{Float64}("White", "Homoskedasticity", 3.2, 0.20, 2, 1.6, 0.21, (2, 77), 0.04, 80)
        id_t = IdentifiabilityTestResult{Float64}(:rank, 9.1, 0.011, true, Dict{Symbol,Any}())
        wb = WildClusterBootstrap{Float64}(
            "x1", 2, 0.5, 0.0, 2.1, 0.042, 0.044, 0.036, 0.05, 0.95, 0.90,
            randn(rng, 20), 20, 6, :rademacher, true, false, nothing)
        cw = ClarkWestResult{Float64}(2.0, 0.023, 0.1, 0.05, 1, :greater, 75)
        dm = DMTestResult{Float64}(1.8, 0.072, 0.1, 0.05, 1, :mse, true, :two_sided, 75)
        fe = ForecastEncompassingResult{Float64}(0.7, 0.3, 0.12, 2.5, 0.012, 1, :bartlett, 75)
        mz = MincerZarnowitzResult{Float64}(0.0, 1.0, [0.1, 0.1], 0.5, 0.779, 0.25, 0.780, 1, :bartlett, 75)
        mc = MCARTestResult{Float64}(4.1, 3, 0.251, 2, [50, 10], [0.0], [1.0;;], true, 5, 60, 1)
        dp = DispersionTest{Float64}((alpha=0.1, se=0.05, t_stat=2.0, p_value=0.045),
                                     (alpha=0.2, se=0.10, t_stat=2.0, p_value=0.045), 90)
        br = BrantTestResult{Float64}(2.1, 0.35, 2, [0.35], ones(1, 2))
        hi = HausmanIIAResult{Float64}(0.8, 0.67, 2, 3)
        hj = HansenJTestResult{Float64}(1.2, 0.55, 2, false, "")
        pr = PretrendTestResult{Float64}(1.4, 0.50, 2, [0.1, -0.1], [0.2, 0.2], :wald)
        ar = AndersonRubinTest{Float64}([0.0], 2.5, 0.114, 1, 90, :f, :ols, ["x1"])
        ns = NARDLSymmetryTest{Float64}([1], ["x1"], [3.1], [0.08], [0.09], [1.2], [0.27], [0.28], [0.5], [0.2], 1, 50)
        ct = CorTestResult{Float64}(:pearson, 0.4, 2.2, 0.034, 40, 38.0, 0.1, 0.6, false, "z", 0.95)
        eg = EngleGrangerResult{Float64}(-3.2, 0.08, 1, :constant, 2, 3, 90)
        po = PhillipsOuliarisResult{Float64}(-3.1, 0.09, -14.0, 0.11, :constant, :bartlett, 3.0, 2, 3, 90)
        pa = ParkAddedResult{Float64}(2.3, 0.13, 1, 0, :constant, :const, 2, 90)
        hsi = HansenInstabilityResult{Float64}(0.35, 0.15, :constant, :const, 3, 2, 90)
        bt = ARDLBoundsTest{Float64}(5.0, -3.6, 1, 3, :pss, [0.01, 0.05, 0.10],
            [3.0, 2.5, 2.0], [4.0, 3.5, 3.0], [-4.0, -3.5, -3.0], [-3.0, -2.5, -2.0],
            0.05, :cointegrated, :cointegrated, 80)
        sr = StabilityResult{Float64}(:cusum, [1, 2], [0.1, 0.2], [1.0, 1.0], [-1.0, -1.0],
            false, nothing, 0.05, [0.1, 0.2], 50, 2)

        for (r, pv) in ((gr, 0.045), (lr, 0.028), (lm, 0.048), (pt, 0.078),
                        (pvt, 0.301), (rd, 0.20), (id_t, 0.011), (wb, 0.042))
            @test pvalue(r) === pv
        end
        for (r, nb) in ((jb, 90), (rd, 80), (cw, 75), (dm, 75), (fe, 75), (mz, 75),
                        (mc, 60), (dp, 90), (bt, 80), (sr, 50))
            @test nobs(r) === nb
        end
        for (r, df) in ((jb, 4), (pt, 2), (pvt, 2), (rd, 2), (mc, 3), (br, 2), (hi, 2),
                        (hj, 2), (pr, 2), (ar, 1), (ns, 1), (sr, 2), (ct, 38.0),
                        (eg, 2), (po, 2), (pa, 1), (hsi, 3))
            @test dof(r) === df
        end

        Y_c = cumsum(randn(rng, 80, 2); dims=1)
        vecm = estimate_vecm(Y_c, 1; rank=1)
        vrt = test_weak_exogeneity(vecm, 1)
        @test pvalue(vrt) === vrt.pvalue
        @test dof(vrt) === vrt.df
    end

    # ── 7. Serialization v2 for LeontiefModel & GhoshModel (EMP-148) ─────────
    @testset "LeontiefModel and GhoshModel round-trip via save_model/load_model" begin
        @test haskey(_MEM._SERIALIZABLE_TYPES, "LeontiefModel")
        @test haskey(_MEM._SERIALIZABLE_TYPES, "GhoshModel")
        @test !haskey(_MEM._SERIALIZATION_EXCLUDED, "LeontiefModel")
        @test !haskey(_MEM._SERIALIZATION_EXCLUDED, "GhoshModel")

        bea = load_example(:bea_io)
        leo = leontief(bea)
        gho = ghosh(bea)
        mktempdir() do dir
            p_leo = joinpath(dir, "leo.jld2")
            p_gho = joinpath(dir, "gho.jld2")
            save_model(leo, p_leo)
            save_model(gho, p_gho)
            leo2 = load_model(p_leo)
            gho2 = load_model(p_gho)
            @test leo2 isa LeontiefModel
            @test gho2 isa GhoshModel
            @test leo2.A == leo.A
            @test leo2.L == leo.L
            @test leo2.x == leo.x
            @test gho2.B == gho.B
            @test gho2.G == gho.G
            @test gho2.x == gho.x
        end
    end

    # ── 8. refs() & references.toml empirical coverage (EMP-121 + sweep) ─────
    @testset "refs() resolves across empirical tests, IO, and MI types" begin
        for (tname, keys) in _MEM._TYPE_REFS
            for k in keys
                @test haskey(_MEM._REFERENCES, k)
            end
        end

        cv = Dict(1 => -4.0, 5 => -3.5, 10 => -3.1)
        wb = WildClusterBootstrap{Float64}(
            "x1", 2, 0.5, 0.0, 2.1, 0.04, 0.04, 0.036, 0.05, 0.95, 0.95,
            randn(rng, 20), 20, 6, :rademacher, true, false, nothing)
        ar_t = AndersonRubinTest{Float64}([0.0], 2.5, 0.114, 1, 90, :f, :ols, ["x1"])
        ar_ci = AndersonRubinCI{Float64}(
            [(0.1, 0.9)], false, false, true, 0.95, 3.84, -2.0, 2.0, 0.2, 0.8, 0.5, 1, :chi2, "x1")
        mop = MontielOleaPfluegerF{Float64}(25.0, 23.1, 0.10, false, 1, 0, 25.0)
        ivb = LPIVARBand{Float64}(
            zeros(2, 1), ones(2, 1), fill([(0.0, 1.0)], 2, 1), fill(true, 2, 1),
            fill(false, 2, 1), zeros(2, 1), ones(2, 1), fill(0.5, 2, 1),
            fill(0, 2, 1), 1, 0.90, 2.71, 1, ["y1"], "shock")
        m_ml = estimate_mlogit(y_ml, X; varnames=["const", "x1", "x2"])
        m_lg = estimate_logit(yb, X; varnames=["const", "x1", "x2"])
        rdd = estimate_rdd(y_lin, X[:, 2]; cutoff=0.0, kernel=:uniform, p=1, h=0.8, b=0.8)
        bea = load_example(:bea_io)

        checks = [
            (wb, "Cameron"),
            (ar_t, "Anderson"),
            (ar_ci, "Anderson"),
            (ArellanoBondARTestResult{Float64}(-0.5, 0.617, 2), "Arellano"),
            (BrantTestResult{Float64}(2.1, 0.35, 2, [0.35], ones(1, 2)), "Brant"),
            (HausmanIIAResult{Float64}(0.8, 0.67, 2, 3), "Hausman"),
            (HansenJTestResult{Float64}(1.2, 0.55, 2, false, ""), "Hansen"),
            (mop, "Montiel"),
            (ivb, "Anderson"),
            (rdd, "Calonico"),
            (marginal_effects(m_ml), "McFadden"),
            (odds_ratio(m_lg), "Wooldridge"),
            (leontief(bea), "Leontief"),
            (ghosh(bea), "Ghosh"),
            (DFGLSResult{Float64}(-2.1, 0.15, 3.2, 0.20, -8.0, -1.9, 0.24, 3.5, 1, :constant, cv, cv, Dict(:MZa => cv), 58), "Elliott"),
            (LMUnitRootResult{Float64}(-2.8, 0.12, 0, Int[], Float64[], 0, :level, cv, 50, nothing), "Lee"),
            (ADF2BreakResult{Float64}(-4.2, 0.08, 20, 35, 0.4, 0.7, 0, :level, cv, 50, nothing), "Lumsdaine"),
            (FourierADFResult{Float64}(-3.0, 0.10, 1, 5.0, 0.08, 0, :constant, cv, cv, 50), "Enders"),
            (FourierKPSSResult{Float64}(0.08, 0.12, 1, 4.5, 0.09, :constant, cv, cv, 2, 50), "Becker"),
            (GregoryHansenResult{Float64}(-4.5, 0.08, -4.4, 0.09, -28.0, 0.10, 20, 22, 21, :const, 1, cv, cv, 50, nothing), "Gregory"),
            (STARLinearityTest{Float64}(5.2, 0.07, 1.7, 0.08, 3), "Ter"),
            (NyblomTestResult{Float64}([0.2], 0.2, 1, 0.47, 0.47, ["omega"]), "Nyblom"),
            (SignBiasTestResult{Float64}(0.1, 0.5, 0.6, 0.2, 0.8, 0.3, 0.7, 1.1, 0.77, 3), "Engle"),
            (BartlettWhiteNoiseResult{Float64}(0.1, 0.8, 80), "Bartlett"),
            (FisherTestResult{Float64}(0.2, 0.4, 0.5, 80), "Fisher"),
            (LjungBoxResult{Float64}(8.0, 0.09, 4, 4, 80), "Ljung"),
            (BoxPierceResult{Float64}(7.5, 0.11, 4, 4, 80), "Box"),
            (DurbinWatsonResult{Float64}(1.95, 0.40, 80), "Durbin"),
            (MCARTestResult{Float64}(4.1, 3, 0.251, 2, [50, 10], [0.0], [1.0;;], true, 5, 60, 1), "Little"),
            (RaggedEdgeSummary{Float64}(["x1"], [1], [10], ["1"], ["10"], [0], [0], [0], [1.0], 1, 10, 10, Quarterly), "B"),
            (OutlierDiagnostic{Float64}(["x1"], :iqr, 3.0, [0], [0.0], [-1.0], [1.0], falses(10, 1), 10), "McCracken"),
            (MissingDiagnostic{Float64}(["x1"], 10, 1, [0], [0], [0], [0], [0], [0.0], [:none], :none, zeros(Int, 1, 1), falses(10, 1), ["e1"], zeros(1, 1), String[]), "Little"),
            (MIWaldTestResult{Float64}(2.0, 1, 50.0, 0.16, 0.1, [1.0;;], [0.0], 5), "Li"),
        ]
        for (obj, author) in checks
            txt = sprint(io -> refs(io, obj; format=:text))
            @test occursin(author, txt)
            bib = sprint(io -> refs(io, obj; format=:bibtex))
            @test occursin("@article", bib) || occursin("@book", bib)
        end
    end
end
