# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using DataFrames
using LinearAlgebra
using Random
using StatsAPI

@testset "Test Metadata Trait (#1182) & _safe_diag_se (#1181)" begin
    M = MacroEconometricModels
    expected_keys = (:h0, :h1, :cv_source, :pvalue_method, :tail,
                     :nobs, :lags, :bandwidth, :kernel, :deterministic, :reference)

    rng = Xoshiro(11820)
    y_rw = cumsum(randn(rng, 120))
    y_st = let y = zeros(120)
        y[1] = randn(rng)
        for t in 2:120; y[t] = 0.5 * y[t - 1] + randn(rng); end
        y
    end
    Y_mv = randn(rng, 90, 3)
    X_pan = randn(rng, 50, 6)
    cv_std = Dict(1 => -3.5, 5 => -2.9, 10 => -2.6)
    cv_pos = Dict(1 => 0.74, 5 => 0.46, 10 => 0.35)
    cv_m = Dict(
        :MZa => Dict(1 => -13.8, 5 => -8.1, 10 => -5.7),
        :MZt => Dict(1 => -2.58, 5 => -1.98, 10 => -1.62),
        :MSB => Dict(1 => 0.174, 5 => 0.233, 10 => 0.275),
        :MPT => Dict(1 => 1.78, 5 => 3.17, 10 => 4.45),
    )

    # Live results covering key unit-root, cointegration, break, panel & diagnostic types
    r_adf_cl = test_adf(y_st; trend=:constant, lags=1)
    r_adf_mk = test_adf(y_st; trend=:constant, lags=1, cv_method=:mackinnon2010)
    r_pp_cl = test_pp(y_st; trend=:constant)
    r_pp_mk = test_pp(y_st; trend=:constant, cv_method=:mackinnon2010)
    r_kpss = test_kpss(y_rw; trend=:constant)

    @test metadata(r_adf_cl).cv_source == :cheung_lai
    @test metadata(r_adf_mk).cv_source == :mackinnon2010
    @test metadata(r_pp_cl).cv_source == :cheung_lai
    @test metadata(r_pp_mk).cv_source == :mackinnon2010
    @test metadata(r_adf_cl).tail == :left
    @test metadata(r_adf_cl).bandwidth === nothing
    @test metadata(r_adf_cl).kernel === nothing
    @test metadata(r_kpss).tail == :right
    @test metadata(r_kpss).lags === nothing
    @test metadata(r_kpss).kernel == :bartlett
    @test metadata(r_kpss).bandwidth == r_kpss.bandwidth

    # DataAPI style=true, Symbol & String key lookup, 3-arg default & metadatasupport contract
    @test DataFrames.DataAPI.metadatasupport(typeof(r_adf_cl)) == (read=true, write=false)
    @test metadatakeys(r_adf_cl) == string.(expected_keys)
    @test metadata(r_adf_cl, :cv_source) == :cheung_lai
    @test metadata(r_adf_cl, "cv_source") == :cheung_lai
    @test metadata(r_adf_cl, :cv_source; style=true) == (:cheung_lai, :note)
    @test metadata(r_adf_cl, "cv_source"; style=true) == (:cheung_lai, :note)
    @test metadata(r_adf_cl, :nonexistent_key, :missing_val) == :missing_val
    @test metadata(r_adf_cl, "nonexistent_key", :missing_val) == :missing_val
    @test metadata(r_adf_cl, "nonexistent_key", :missing_val; style=true) == (:missing_val, :note)
    @test_throws KeyError metadata(r_adf_cl, :nonexistent_key)
    @test_throws KeyError metadata(r_adf_cl, "nonexistent_key")
    # DataFrame(r) copies all 11 metadata entries cleanly via String metadatakeys
    df_adf = DataFrame(r_adf_cl)
    @test metadata(df_adf, "cv_source") == :cheung_lai
    @test metadata(df_adf, "tail") == :left
    md_styled = metadata(r_adf_cl; style=true)
    @test keys(md_styled) == expected_keys
    @test all(v -> v isa Tuple && length(v) == 2 && v[2] === :note, values(md_styled))

    # FisherPanel / FisherJohansen tail orientation follows combine rule (:choi/:logit => :left, :mw/:pm => :right)
    r_fp_choi = test_fisher_panel(X_pan; combine=:choi)
    r_fp_logit = test_fisher_panel(X_pan; combine=:logit)
    r_fp_pm = test_fisher_panel(X_pan; combine=:pm)
    r_fp_mw = test_fisher_panel(X_pan; combine=:mw)
    @test metadata(r_fp_choi).tail == :left
    @test metadata(r_fp_logit).tail == :left
    @test metadata(r_fp_pm).tail == :right
    @test metadata(r_fp_mw).tail == :right
    r_fj_choi = FisherJohansenResult([0, 1], [10.0, 4.0], [0.2, 0.6], [8.0, 4.0], [0.3, 0.6],
                                     fill(0.5, 6, 2), fill(0.5, 6, 2), :choi, :constant, 1, 0, 6, 2)
    r_fj_mw = FisherJohansenResult([0, 1], [10.0, 4.0], [0.2, 0.6], [8.0, 4.0], [0.3, 0.6],
                                   fill(0.5, 6, 2), fill(0.5, 6, 2), :mw, :constant, 1, 0, 6, 2)
    @test metadata(r_fj_choi).tail == :left
    @test metadata(r_fj_mw).tail == :right

    # Full sweep across all 52 result structs in src/teststat/ (including PanelUnitRootSummary & NormalityTestSuite)
    all_objs = Any[
        r_adf_cl, r_adf_mk, r_pp_cl, r_pp_mk, r_kpss,
        test_za(y_st; trend=:constant, lags=1),
        test_ng_perron(y_st; trend=:constant, lags=1),
        test_dfgls(y_st; trend=:constant, lags=1),
        test_ers(y_st; trend=:constant, lags=1),
        FourierADFResult(-3.0, 0.05, 1, 5.0, 0.05, 1, :constant, cv_std, cv_pos, 100),
        FourierKPSSResult(0.2, 0.2, 1, 5.0, 0.05, :constant, cv_pos, cv_pos, 4, 100),
        LMUnitRootResult(-3.2, 0.08, 1, [50], [0.5], 1, :level, cv_std, 100),
        ADF2BreakResult(-4.0, 0.04, 30, 70, 0.3, 0.7, 1, :level, cv_std, 100),
        test_hegy(y_st; frequency=4, lags=0),
        BubbleResult(:sadf, 1.5, 0.05, cv_pos, [1.0, 1.5], [1.2, 1.2], [20, 21],
                     Tuple{Int,Int}[], 0.2, 1, :asymptotic, 50, 100),
        VarianceRatioResult([2], [1.0], [0.0], [0.0], [1.0], [1.0], 0.0, 1.0, 0.0, 1.0,
                            :lomackinlay, true, false, Float64[], Float64[], Float64[],
                            Float64[], Float64[], Float64[], 0, :rademacher, 1, Float64[], NaN, 100),
        BDSResult([2], [0.5], [0.5], 1.0, fill(0.1, 1, 1), fill(0.9, 1, 1), fill(NaN, 1, 1),
                  fill(0.2, 1, 1), 100, true, 0, 1),
        test_johansen(Y_mv, 1),
        EngleGrangerResult(-3.5, 0.04, 1, :constant, 1, 2, 100),
        PhillipsOuliarisResult(-3.5, 0.04, -20.0, 0.05, :constant, :bartlett, 4.0, 1, 2, 100),
        HansenInstabilityResult(0.4, 0.15, :constant, :const, 2, 1, 100),
        ParkAddedResult(2.0, 0.36, 2, 0, :constant, :const, 1, 100),
        GregoryHansenResult(-4.5, 0.05, -4.5, 0.05, -35.0, 0.05, 50, 50, 50, :C, 1,
                            cv_std, cv_std, 100),
        AndrewsResult(9.0, 0.04, 50, 0.5, :supwald, cv_pos, fill(1.0, 10), 0.15, 100, 2),
        BaiPerronResult(1, [50], [(45, 55)], [zeros(2), ones(2)], [ones(2), ones(2)],
                        [12.0], [0.02], [2.0], [0.5], [1.0, 0.8], [1.0, 0.9], 0.15, 100, 0.68, nothing),
        FactorBreakResult(5.0, 0.1, 50, :breitung_eickmeier, 2, 100, 10),
        test_llc(X_pan),
        test_ips(X_pan),
        test_breitung(X_pan),
        test_fisher_panel(X_pan),
        test_hadri(X_pan),
        PANICResult([-2.0], [0.2], -1.5, 0.07, zeros(6), fill(0.5, 6), 1, :pooled, 50, 6),
        PesaranCIPSResult(-2.1, 0.1, zeros(6), cv_std, 1, :constant, 50, 6),
        MoonPerronResult(-1.2, -1.1, 0.11, 0.13, 1, 50, 6),
        PedroniResult(["v", "rho", "pp", "adf", "grho", "gpp", "gadf"], zeros(7), zeros(7),
                      fill(0.5, 7), zeros(7), ones(7), :constant, 1, 3, 1, 50, 6),
        KaoResult(["DFrho", "DFt", "DFrho_star", "DFt_star", "ADF"], zeros(5), fill(0.5, 5),
                  0.9, -1.0, -1.0, 1.0, 1.0, 1, 3, 1, 50, 6),
        WesterlundResult(["Gt", "Ga", "Pt", "Pa"], zeros(4), zeros(4), fill(0.5, 4),
                         fill(NaN, 4), :constant, 1, 1, 1, 3, 0, 1, 50, 6),
        FisherJohansenResult([0, 1], [10.0, 4.0], [0.2, 0.6], [8.0, 4.0], [0.3, 0.6],
                             fill(0.5, 6, 2), fill(0.5, 6, 2), :mw, :constant, 1, 0, 6, 2),
        DumitrescuHurlinResult(1.5, 0.5, 0.3, 0.4, 0.34, fill(1.5, 6), 1, 6, 40, 0, 0, 1, NaN, :x, :y),
        test_edf(randn(rng, 60); dist=:normal, test=:ad, params=:estimate),
        test_t(randn(rng, 30), randn(rng, 30)),
        test_cor(randn(rng, 30), randn(rng, 30)),
        NormalityTestResult(:jarque_bera, 1.2, 0.55, 2, 2, 60, nothing, nothing),
        GrangerCausalityResult(3.5, 0.17, 2, [1], 2, 3, 2, 88, :pairwise),
        LjungBoxResult(5.0, 0.4, 5, 5, 100),
        BoxPierceResult(4.5, 0.48, 5, 5, 100),
        DurbinWatsonResult(2.0, 0.9, 100),
        LRTestResult(2.5, 0.11, 1, -100.0, -98.75, 2, 3, 100, 100),
        LMTestResult(2.1, 0.15, 1, 100, 0.01),
        ArellanoBondARTestResult(-1.8, 0.07, 1),
        stationarity_summary(estimate_var(Y_mv, 1; check_stability=false)),
        NgPerronResult(-10.0, -2.0, 0.2, 3.0, :constant, cv_m, 100),
        PanelUnitRootSummary(nothing, nothing, nothing, test_llc(X_pan), nothing, nothing, nothing, nothing, String[]),
        NormalityTestSuite([NormalityTestResult(:jarque_bera, 1.2, 0.55, 2, 2, 60, nothing, nothing)],
                           randn(rng, 60, 2), 2, 60),
    ]

    for obj in all_objs
        md = metadata(obj)
        @test md isa NamedTuple
        @test keys(md) == expected_keys
        @test md.h0 isa String && !isempty(md.h0)
        @test md.h1 isa String && !isempty(md.h1)
        @test md.cv_source isa Symbol
        @test md.pvalue_method isa Symbol
        @test md.tail in (:left, :right, :two_sided, :mixed)
        @test md.reference isa String && !isempty(md.reference)
        @test md.nobs === nothing || md.nobs isa Int
        @test md.lags === nothing || md.lags isa Int
        @test md.bandwidth === nothing || md.bandwidth isa Real
        @test md.kernel === nothing || md.kernel isa Symbol
        @test md.deterministic === nothing || md.deterministic isa Symbol
    end

    # #1181: _safe_diag_se handles roundoff vs genuine negative diagonal variance honestly
    V_mixed = Diagonal([4.0, -1e-16, -0.05, NaN])
    se_m = M._safe_diag_se(Matrix(V_mixed))
    @test se_m[1] ≈ 2.0 atol=1e-12
    @test se_m[2] == 0.0
    @test isnan(se_m[3])
    @test isnan(se_m[4])
    @test_logs (:warn, r"negative"i) M._safe_diag_se(Matrix(V_mixed); warn_caller="test_metadata")
    # Bai-Perron _segment_se uses _safe_diag_se on well-conditioned segment
    X_seg = hcat(ones(40), randn(rng, 40))
    y_seg = X_seg * [1.0, 2.0] .+ 0.2 .* randn(rng, 40)
    se_bp = M._segment_se(y_seg, X_seg, 1, 40)
    @test length(se_bp) == 2
    @test all(x -> isfinite(x) && x > 0.0, se_bp)
end
