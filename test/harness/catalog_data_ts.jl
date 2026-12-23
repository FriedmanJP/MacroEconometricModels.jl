# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Contract catalog for :data, :math, and :timeseries pillars (84 serializable types).
# Included inside `module TestFixtures`; lazy closures only (zero cost at include time).

const _CAT_TS_Y = Base.OncePerProcess{Any}() do
    rng = Xoshiro(781)
    t = collect(1:80)
    0.02 .* t .+ 1.5 .* sin.(2π .* t ./ 16) .+ 0.3 .* randn(rng, 80)
end

const _CAT_TS_SEASONAL = Base.OncePerProcess{Any}() do
    rng = Xoshiro(7812)
    t = collect(1:96)
    100.0 .+ 0.05 .* t .+ 8.0 .* sin.(2π .* t ./ 12) .+ 0.4 .* randn(rng, 96)
end

const _CAT_TS_AR = Base.OncePerProcess{Any}(() -> estimate_ar(randn(Xoshiro(11), 160), 2))
const _CAT_TS_ARDL = Base.OncePerProcess{Any}() do
    estimate_ardl(randn(Xoshiro(11), 160), reshape(cumsum(randn(Xoshiro(41), 160)), :, 1); p=1, q=1, case=3)
end
const _CAT_TS_NARDL = Base.OncePerProcess{Any}() do
    estimate_nardl(randn(Xoshiro(11), 160), reshape(cumsum(randn(Xoshiro(41), 160)), :, 1); p=1, q=1)
end
const _CAT_TS_GARCH = Base.OncePerProcess{Any}(() -> estimate_garch(randn(Xoshiro(7), 250), 1, 1))
const _CAT_TS_GMIDAS = Base.OncePerProcess{Any}() do
    estimate_garch_midas(randn(Xoshiro(38), 400), randn(Xoshiro(39), 400); K=12, m=22)
end
const _CAT_TS_MGARCH = Base.OncePerProcess{Any}(() -> estimate_dcc(randn(Xoshiro(40), 220, 2)))
const _CAT_TS_STAR = Base.OncePerProcess{Any}() do
    estimate_star(randn(Xoshiro(414), 120), 1; d=1, type=:auto, n_gamma=6, n_c=6)
end
const _CAT_TS_MS = Base.OncePerProcess{Any}() do
    rng = Xoshiro(415)
    n = 160
    y = zeros(n)
    s = 1
    P = [0.9 0.1; 0.15 0.85]
    mu = (-1.2, 1.5)
    for t in 1:n
        s = rand(rng) < P[s, 1] ? 1 : 2
        y[t] = mu[s] + 0.45 * (t == 1 ? 0.0 : y[t - 1]) + 0.4 * randn(rng)
    end
    estimate_ms_ar(y, 1; k_regimes=2)
end
const _CAT_TS_THR = Base.OncePerProcess{Any}() do
    rng = Xoshiro(5)
    y = zeros(120)
    for t in 2:120
        y[t] = (y[t - 1] <= 0 ? 0.3 : 0.7) * y[t - 1] + 0.4 * randn(rng)
    end
    estimate_setar(y, 1; d=1, linearity=false)
end
const _CAT_TS_MIDAS = Base.OncePerProcess{Any}() do
    rng = Xoshiro(409)
    estimate_midas(randn(rng, 40), randn(rng, 120); m=3, K=4, weights=:umidas, p_ar=0)
end
const _CAT_TS_SSM = Base.OncePerProcess{Any}() do
    estimate_local_level(cumsum(randn(Xoshiro(23), 70)))
end
const _CAT_TS_TSD = Base.OncePerProcess{Any}() do
    TimeSeriesData(hcat(_CAT_TS_Y(), randn(Xoshiro(7815), 80));
                   varnames=["y", "x"], frequency=Quarterly,
                   vardesc=Dict("y" => "target"))
end
const _CAT_TS_PANEL = Base.OncePerProcess{Any}() do
    rng = Xoshiro(416)
    df = DataFrame(id=repeat(1:6; inner=10), t=repeat(1:10, 6),
                   y=randn(rng, 60), x=randn(rng, 60))
    xtset(df, :id, :t; frequency=Quarterly)
end
const _CAT_TS_FCEVAL = Base.OncePerProcess{Any}() do
    t = collect(1.0:40.0)
    actual = 2.0 .+ 0.5 .* sin.(0.2 .* t)
    e1 = sin.(0.3 .* t)
    e2 = 0.8 .* sin.(0.3 .* t .+ 0.5)
    (; actual, e1, e2, f1=actual .+ e1, f2=actual .+ e2)
end

const _CAT_TS_TSD_MISS = Base.OncePerProcess{Any}() do
    rng = Xoshiro(1119)
    M = hcat(10.0 .+ cumsum(0.2 .+ 0.3 .* randn(rng, 40)),
             5.0 .+ randn(rng, 40),
             2.0 .+ randn(rng, 40))
    M[1:3, 1] .= NaN
    M[15:16, 1] .= NaN
    M[10, 2] = NaN
    M[38:40, 2] .= NaN
    M[20, 3] = 25.0  # deterministic outlier for OutlierDiagnostic
    dts = ["$(1990 + fld(i - 1, 4))Q$(mod(i - 1, 4) + 1)" for i in 1:40]
    TimeSeriesData(M; varnames=["gdp", "cpi", "rate"], frequency=Quarterly,
                   tcode=[5, 2, 1], dates=dts)
end

const _CAT_TS_CS_MISS = Base.OncePerProcess{Any}() do
    rng = Xoshiro(1125)
    x1 = randn(rng, 60)
    x2 = 0.6 .* x1 .+ randn(rng, 60)
    y = 1.0 .+ 1.5 .* x1 .- 0.8 .* x2 .+ 0.5 .* randn(rng, 60)
    M = hcat(y, x1, x2)
    M[1:6, 1] .= NaN
    M[7:10, 3] .= NaN
    CrossSectionData(M; varnames=["y", "x1", "x2"])
end

const _CAT_TS_MI = Base.OncePerProcess{Any}() do
    impute_multiple(_CAT_TS_CS_MISS(); M=3, method=:pmm, seed=1125)
end

const _CAT_TS_MI_POOLED = Base.OncePerProcess{Any}() do
    pool_mi(d -> estimate_reg(d.data[:, 1], hcat(ones(nobs(d)), d.data[:, 2:3])), _CAT_TS_MI())
end

# ── :data (15) ───────────────────────────────────────────────────────────────
register_contract!(:data, "TimeSeriesData", _CAT_TS_TSD; serial_mode=:full)
register_contract!(:data, "PanelData", _CAT_TS_PANEL; serial_mode=:full)
register_contract!(:data, "CrossSectionData", () -> CrossSectionData(
    randn(Xoshiro(4), 60, 2); varnames=["y", "x1"]))
register_contract!(:data, "DataSummary", () -> describe_data(_CAT_TS_TSD()))
register_contract!(:data, "DataDiagnostic", () -> diagnose(_CAT_TS_TSD()))
register_contract!(:data, "PanelSummary", () -> panel_summary(_CAT_TS_PANEL()))
register_contract!(:data, "DataTransform", () -> begin
    d_dt, tr1 = detrend_data(_CAT_TS_TSD(); degree=1)
    _, tr2 = scale_data(d_dt; method=:zscore)
    compose_transforms(tr1, tr2)
end; serial_mode=:full)
register_contract!(:data, "RaggedEdgeSummary", () -> inspect_ragged_edge(_CAT_TS_TSD_MISS());
                   serial_mode=:full)
register_contract!(:data, "OutlierDiagnostic", () -> detect_outliers(
    _CAT_TS_TSD_MISS(); method=:iqr, threshold=2.0); serial_mode=:full)
register_contract!(:data, "MissingDiagnostic", () -> diagnose_missing(_CAT_TS_TSD_MISS());
                   serial_mode=:full, plotting=true)
register_contract!(:data, "MCARTestResult", () -> test_mcar(_CAT_TS_CS_MISS());
                   serial_mode=:full)
register_contract!(:data, "ImputationResult", () -> impute_data(
    _CAT_TS_TSD_MISS(); method=:linear, fill_edges=false, return_result=true);
    serial_mode=:full, plotting=true)
register_contract!(:data, "MultipleImputationData", _CAT_TS_MI;
                   serial_mode=:full, repro_sources=() -> (_CAT_TS_CS_MISS(),))
register_contract!(:data, "MIPooledModel", _CAT_TS_MI_POOLED;
                   serial_mode=:full)
register_contract!(:data, "MIWaldTestResult", () -> test_wald_mi(
    _CAT_TS_MI_POOLED(), [0.0 1.0 0.0; 0.0 0.0 1.0]); serial_mode=:full)

# ── :timeseries — volatility (16) ────────────────────────────────────────────
register_contract!(:timeseries, "ARCHModel", () -> estimate_arch(randn(Xoshiro(7), 250), 1))
register_contract!(:timeseries, "GARCHModel", _CAT_TS_GARCH;
                   serial_mode=:full, reporting=true, reporting_table=true)
register_contract!(:timeseries, "EGARCHModel", () -> estimate_egarch(randn(Xoshiro(7), 250), 1, 1))
register_contract!(:timeseries, "GJRGARCHModel", () -> estimate_gjr_garch(randn(Xoshiro(7), 250), 1, 1))
register_contract!(:timeseries, "APARCHModel", () -> estimate_aparch(
    randn(Xoshiro(7), 250), 1, 1; fix_delta=2.0, fix_gamma=0.0))
register_contract!(:timeseries, "CGARCHModel", () -> estimate_cgarch(randn(Xoshiro(7), 250)))
register_contract!(:timeseries, "FIGARCHModel", () -> estimate_figarch(randn(Xoshiro(38), 260); trunc_lag=40))
register_contract!(:timeseries, "FIEGARCHModel", () -> estimate_fiegarch(randn(Xoshiro(38), 260); trunc_lag=40))
register_contract!(:timeseries, "IGARCHModel", () -> estimate_igarch(randn(Xoshiro(423), 250), 1, 1))
register_contract!(:timeseries, "GARCHMIDASModel", _CAT_TS_GMIDAS)
register_contract!(:timeseries, "GARCHMIDASForecast", () -> forecast(_CAT_TS_GMIDAS(), 5))
register_contract!(:timeseries, "SVModel", () -> estimate_sv(
    randn(Xoshiro(7), 120); n_draws=20, burnin=10, seed=701))
register_contract!(:timeseries, "MGARCHModel", _CAT_TS_MGARCH)
register_contract!(:timeseries, "MGARCHForecast", () -> forecast(_CAT_TS_MGARCH(), 4))
register_contract!(:timeseries, "SignBiasTestResult", () -> test_sign_bias(_CAT_TS_GARCH()))
register_contract!(:timeseries, "NyblomTestResult", () -> test_nyblom(_CAT_TS_GARCH()))

# ── :timeseries — ARIMA / ARDL / nonlinear / MIDAS / state space (25) ───────
register_contract!(:timeseries, "ARModel", _CAT_TS_AR;
                   serial_mode=:full, reporting=true, reporting_table=true)
register_contract!(:timeseries, "MAModel", () -> estimate_ma(randn(Xoshiro(11), 160), 1))
register_contract!(:timeseries, "ARMAModel", () -> estimate_arma(randn(Xoshiro(11), 160), 1, 1))
register_contract!(:timeseries, "ARIMAModel", () -> estimate_arima(randn(Xoshiro(11), 160), 1, 0, 1))
register_contract!(:timeseries, "SARIMAModel", () -> begin
    rng = Xoshiro(1104)
    n = 160
    eps = randn(rng, n + 4)
    y = zeros(n)
    for t in 1:n
        y[t] = (t > 1 ? 0.6 * y[t - 1] : 0.0) + eps[t + 4] + 0.5 * eps[t]
    end
    estimate_sarima(y, 1, 0, 0, 0, 0, 1, 4; method=:css)
end)
register_contract!(:timeseries, "ARFIMAModel", () -> estimate_arfima(randn(Xoshiro(11), 160), 1, 0; method=:css))
register_contract!(:timeseries, "ARIMAOrderSelection", () -> select_arima_order(
    randn(Xoshiro(11), 160), 1, 1; d=0, method=:css))
register_contract!(:timeseries, "GPHResult", () -> test_gph(randn(Xoshiro(11), 160)))
register_contract!(:timeseries, "LocalWhittleResult", () -> test_local_whittle(randn(Xoshiro(11), 160)))
register_contract!(:timeseries, "ARDLModel", _CAT_TS_ARDL)
register_contract!(:timeseries, "ARDLLongRun", () -> long_run(_CAT_TS_ARDL()))
register_contract!(:timeseries, "ARDLBoundsTest", () -> test_bounds(_CAT_TS_ARDL()))
register_contract!(:timeseries, "NARDLModel", _CAT_TS_NARDL)
register_contract!(:timeseries, "NARDLMultipliers", () -> dynamic_multipliers(_CAT_TS_NARDL(), 6; bootstrap=false))
register_contract!(:timeseries, "NARDLSymmetryTest", () -> test_symmetry(_CAT_TS_NARDL()))
register_contract!(:timeseries, "PMGModel", () -> begin
    NGp, TTp = 10, 22
    idv = repeat(1:NGp, inner=TTp); tmv = repeat(1:TTp, outer=NGp)
    xv = Float64[]; yv = Float64[]
    for gg in 1:NGp
        xx = cumsum(randn(Xoshiro(300 + gg), TTp))
        append!(xv, xx); append!(yv, 0.8 .* xx .+ randn(Xoshiro(400 + gg), TTp))
    end
    estimate_pmg(yv, reshape(xv, :, 1), idv, tmv; p=1, q=1, method=:pmg, xnames=["x"])
end)
register_contract!(:timeseries, "ThresholdModel", _CAT_TS_THR)
register_contract!(:timeseries, "STARModel", _CAT_TS_STAR)
register_contract!(:timeseries, "STARLinearityTest", () -> test_star_linearity(randn(Xoshiro(413), 120), 1; d=1))
register_contract!(:timeseries, "MSModel", _CAT_TS_MS)
register_contract!(:timeseries, "HansenLinearityTest", () -> begin
    y = randn(Xoshiro(5), 80)
    test_hansen_linearity(y[2:end], hcat(ones(79), y[1:79]), y[1:79]; n_boot=20, rng=Xoshiro(6))
end)
register_contract!(:timeseries, "MIDASModel", _CAT_TS_MIDAS)
register_contract!(:timeseries, "StateSpaceModel", _CAT_TS_SSM; skip_fields=[:builder])
register_contract!(:math, "SteadyStateKalman", () -> steady_state_kalman(
    reshape([1.0], 1, 1), reshape([0.5], 1, 1),
    reshape([0.7], 1, 1), reshape([0.8], 1, 1); G=reshape([0.3], 1, 1)); serial_mode=:full)
register_contract!(:timeseries, "ARIMAForecast", () -> forecast(_CAT_TS_AR(), 6))

# ── :timeseries — forecasts & forecast evaluation (12) ───────────────────────
register_contract!(:timeseries, "MIDASForecast", () -> forecast(_CAT_TS_MIDAS(), randn(Xoshiro(410), 4)))
register_contract!(:timeseries, "VolatilityForecast", () -> forecast(_CAT_TS_GARCH(), 5; n_sim=30, rng=Xoshiro(3)))
register_contract!(:timeseries, "ThresholdForecast", () -> forecast(_CAT_TS_THR(), 4; n_sim=20, rng=Xoshiro(6)))
register_contract!(:timeseries, "STARForecast", () -> forecast(_CAT_TS_STAR(), 4; n_sim=20, rng=Xoshiro(9)))
register_contract!(:timeseries, "MSForecast", () -> forecast(_CAT_TS_MS(), 4; n_sim=20, rng=Xoshiro(10)))
register_contract!(:timeseries, "StateSpaceForecast", () -> forecast(
    estimate_local_level(cumsum(randn(Xoshiro(77723), 50))), 4))
register_contract!(:timeseries, "ForecastEvaluation", () -> begin
    d = _CAT_TS_FCEVAL()
    forecast_evaluate(d.actual, hcat(d.f1, d.f2); model_names=["m1", "m2"])
end)
register_contract!(:timeseries, "DMTestResult", () -> begin
    d = _CAT_TS_FCEVAL()
    test_diebold_mariano(d.e1, d.e2; h=1, loss=:se)
end)
register_contract!(:timeseries, "ClarkWestResult", () -> begin
    d = _CAT_TS_FCEVAL()
    test_clark_west(d.e1, d.e2; h=1)
end)
register_contract!(:timeseries, "MincerZarnowitzResult", () -> begin
    d = _CAT_TS_FCEVAL()
    test_mincer_zarnowitz(d.actual, d.f1; lags=2, kernel=:bartlett)
end)
register_contract!(:timeseries, "ForecastEncompassingResult", () -> begin
    d = _CAT_TS_FCEVAL()
    test_encompassing(d.actual, d.f1, d.f2; lags=2, kernel=:bartlett)
end)
register_contract!(:timeseries, "ForecastCombination", () -> begin
    d = _CAT_TS_FCEVAL()
    combine_forecasts(d.actual, hcat(d.f1, d.f2); method=:equal)
end)

# ── :timeseries — filters / spectral / nonparametric (16) ────────────────────
register_contract!(:timeseries, "HPFilterResult", () -> filter_hp(_CAT_TS_Y(); lambda=1600.0))
register_contract!(:timeseries, "HamiltonFilterResult", () -> filter_hamilton(_CAT_TS_Y(); h=8, p=4))
register_contract!(:timeseries, "BeveridgeNelsonFilterResult", () -> filter_beveridge_nelson(_CAT_TS_Y(); p=1, q=0))
register_contract!(:timeseries, "BaxterKingFilterResult", () -> filter_baxter_king(_CAT_TS_Y(); pl=6, pu=32, K=8))
register_contract!(:timeseries, "BoostedHPFilterResult", () -> filter_boosted_hp(
    _CAT_TS_Y(); stopping=:fixed, max_iter=2))
register_contract!(:timeseries, "BandpassFilterResult", () -> filter_bandpass(_CAT_TS_Y(), 0.2, 1.0))
register_contract!(:timeseries, "X13FilterResult", () -> filter_x13(
    _CAT_TS_SEASONAL(); frequency=12, method=:x11); serial_mode=:full)
register_contract!(:timeseries, "ACFResult", () -> acf_pacf(_CAT_TS_Y(); lags=12))
register_contract!(:timeseries, "SpectralDensityResult", () -> periodogram(_CAT_TS_Y()))
register_contract!(:timeseries, "CrossSpectrumResult", () -> cross_spectrum(
    randn(Xoshiro(7814), 80), _CAT_TS_Y()))
register_contract!(:timeseries, "TransferFunctionResult", () -> transfer_function(:hp; lambda=1600))
register_contract!(:timeseries, "FisherTestResult", () -> test_fisher(_CAT_TS_Y()))
register_contract!(:timeseries, "BartlettWhiteNoiseResult", () -> test_bartlett_white_noise(_CAT_TS_Y()))
register_contract!(:math, "KernelDensity", () -> estimate_kde(
    sin.(0.3 .* (1:60)) .+ 0.5 .* cos.(0.7 .* (1:60)); bw=:silverman))
register_contract!(:math, "KernelRegression", () -> begin
    xr = collect(1:50) ./ 10
    estimate_kernel_reg(sin.(xr) .+ 0.2 .* sin.(11 .* (1:50)), xr; method=:ll, bw=:rot)
end)
register_contract!(:math, "LowessFit", () -> begin
    xr = collect(1:50) ./ 10
    estimate_lowess(sin.(xr) .+ 0.2 .* sin.(11 .* (1:50)), xr; f=2 / 3, iter=3)
end)
