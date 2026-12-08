# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

if !@isdefined(_assert_roundtrip)
    include(joinpath((isdefined(Main, :TEST_ROOT) ? Main.TEST_ROOT : let d = @__DIR__; while !isfile(joinpath(d, "runtests.jl")) && dirname(d) != d; d = dirname(d); end; d; end), "serialization_helpers.jl"))
end

@testset "RSER-02 nonlinear serialization" begin
    @testset "HansenLinearityTest" begin
        n = 80
        y = randn(Xoshiro(5), n)
        X = hcat(ones(n - 1), y[1:n-1])
        ht = test_hansen_linearity(y[2:end], X, y[1:n-1]; n_boot=20,
                                   rng=Xoshiro(6))
        ht2 = _assert_roundtrip(ht)
        _assert_report_equal(ht, ht2)
        @test sprint(io -> refs(io, ht)) == sprint(io -> refs(io, ht2))
    end

    @testset "STARLinearityTest" begin
        @test _from_serializable_is_generic(STARLinearityTest)
        y = randn(Xoshiro(413), 120)
        lt = test_star_linearity(y, 1; d=1)
        @test lt isa STARLinearityTest{Float64}
        lt2 = _assert_roundtrip(lt)
        _assert_consumers(lt, lt2)
        @test lt2.stat == lt.stat && lt2.pvalue == lt.pvalue
    end

    @testset "STARModel" begin
        y = randn(Xoshiro(414), 120)
        m = estimate_star(y, 1; d=1, type=:auto, n_gamma=6, n_c=6)
        @test m.sel_pvalues isa NTuple{3,Float64}
        m2 = _assert_roundtrip(m)
        _assert_report_equal(m, m2)
        _assert_plot_equal(m, m2)
        @test m2.sel_pvalues isa NTuple{3,Float64}
        @test coef(m2) == coef(m)
        f1 = forecast(m, 4; n_sim=30, rng=Xoshiro(9))
        f2 = forecast(m2, 4; n_sim=30, rng=Xoshiro(9))
        @test f1.forecast == f2.forecast
        @test sprint(io -> refs(io, m)) == sprint(io -> refs(io, m2))
        @test _from_serializable_is_generic(STARForecast)
        f1b = _assert_roundtrip(f1)
        _assert_consumers(f1, f1b)
        @test f1b.reps == f1.reps
    end

    @testset "MSModel" begin
        @test _from_serializable_is_generic(MSModel)
        y = randn(Xoshiro(415), 90)
        m = estimate_ms_ar(y, 1; k_regimes=2)
        m2 = _assert_roundtrip(m)
        _assert_report_equal(m, m2)
        _assert_plot_equal(m, m2)
        @test coef(m2) == coef(m)
        @test fitted(m2) == fitted(m)
        f1 = forecast(m, 4; n_sim=30, rng=Xoshiro(10))
        f2 = forecast(m2, 4; n_sim=30, rng=Xoshiro(10))
        @test f1.forecast == f2.forecast
        @test sprint(io -> refs(io, m)) == sprint(io -> refs(io, m2))
        let path = joinpath(mktempdir(), "msreg.jld2")
            save_model(m, path)
            m3 = load_model(path)
            @test m3 isa MSModel{Float64}
            @test sprint(show, m3) == sprint(show, m)
            @test forecast(m3, 4; n_sim=30, rng=Xoshiro(10)).forecast == f1.forecast
        end
        @test _from_serializable_is_generic(MSForecast)
        f1b = _assert_roundtrip(f1)
        _assert_consumers(f1, f1b)
        @test f1b.regime_prob == f1.regime_prob
    end
end

@testset "RSER-04 ThresholdForecast serialization (#777)" begin
    rng = Xoshiro(5)
    y = zeros(120)
    for t in 2:120
        y[t] = (y[t-1] <= 0 ? 0.3 : 0.7) * y[t-1] + 0.4 * randn(rng)
    end
    m = estimate_setar(y, 1; d=1, linearity=false)
    fc = forecast(m, 4; n_sim=20, rng=Xoshiro(6))
    @test _from_serializable_is_generic(ThresholdForecast)
    fc2 = _assert_roundtrip(fc)
    _assert_consumers(fc, fc2)
    @test fc2.reps == fc.reps
    @test long_table(fc2) isa DataFrame
end

@testset "API-02 diagnostic & summary structs (SignBiasTestResult, NyblomTestResult, PanelSummary)" begin
    rng = Xoshiro(416)
    g = estimate_garch(randn(rng, 200), 1, 1)
    sb = test_sign_bias(g)
    @test sb isa SignBiasTestResult{Float64}
    sb2 = _assert_roundtrip(sb)
    _assert_consumers(sb, sb2)

    ny = test_nyblom(g)
    @test ny isa NyblomTestResult{Float64}
    ny2 = _assert_roundtrip(ny)
    _assert_consumers(ny, ny2)

    df = DataFrame(id=repeat(1:2; inner=10), t=repeat(1:10, 2), x=randn(rng, 20))
    ps = panel_summary(PanelData(df, :id, :t))
    @test ps isa PanelSummary
    ps2 = _assert_roundtrip(ps)
    _assert_consumers(ps, ps2)
end
