# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Contract catalog for :multivariate pillar (102 serializable types).
# Included inside `module TestFixtures`; lazy closures only.

const _CAT_MV_Y2 = Base.OncePerProcess{Any}() do
    dgp_var(Xoshiro(776); A=[0.5 0.1; 0.2 0.4], B0=Matrix{Float64}(I, 2, 2), T=80).Y
end
const _CAT_MV_VAR2 = Base.OncePerProcess{Any}(() -> estimate_var(_CAT_MV_Y2(), 2))
const _CAT_MV_BVAR = Base.OncePerProcess{Any}(() -> estimate_bvar(_CAT_MV_Y2(), 2; n_draws=24, seed=776))
const _CAT_MV_VECM = Base.OncePerProcess{Any}() do
    Y = dgp_vecm(Xoshiro(777); alpha=[-0.3, 0.1], beta=[1.0, -1.0],
                 Gamma=Matrix(0.2 * I, 2, 2), T=80).Y
    estimate_vecm(Y, 2; rank=1)
end
const _CAT_MV_PVAR = Base.OncePerProcess{Any}() do
    rng = Xoshiro(7763)
    N, Tp = 20, 10
    df = DataFrame(randn(rng, N * Tp, 2), ["y1", "y2"])
    df.id = repeat(1:N, inner=Tp)
    df.time = repeat(1:Tp, outer=N)
    estimate_pvar(xtset(df, :id, :time), 1; steps=:two_step, collapse=true)
end
const _CAT_MV_QVAR = Base.OncePerProcess{Any}() do
    estimate_qvar(randn(Xoshiro(890), 80, 2), 1, [0.10, 0.50, 0.90]; cov_type=:none, seed=2)
end
const _CAT_MV_LP = Base.OncePerProcess{Any}(() -> estimate_lp(_CAT_MV_Y2(), 1, 5; lags=1))
const _CAT_MV_SLP = Base.OncePerProcess{Any}() do
    estimate_structural_lp(_CAT_MV_Y2(), 5; method=:cholesky, lags=1, var_lags=2)
end
const _CAT_MV_LPIV = Base.OncePerProcess{Any}() do
    rng = Xoshiro(784)
    T_obs = 140
    z = randn(rng, T_obs); v = randn(rng, T_obs)
    s = 1.5 .* z .+ v
    y = zeros(T_obs); x2 = zeros(T_obs)
    for t in 2:T_obs
        y[t] = 0.5 * y[t - 1] + s[t] + 0.6 * v[t] + randn(rng)
        x2[t] = 0.3 * x2[t - 1] + 0.4 * s[t] + randn(rng)
    end
    estimate_lp_iv(hcat(s, y, x2), 1, reshape(z, :, 1), 3; lags=1, varnames=["s", "y", "x2"])
end
const _CAT_MV_SMOOTH_LP = Base.OncePerProcess{Any}() do
    estimate_smooth_lp(_CAT_MV_Y2(), 1, 6; degree=3, n_knots=4, lambda=1.0, lags=1)
end
const _CAT_MV_XFAC = Base.OncePerProcess{Any}(() -> dgp_dynamic_factors(Xoshiro(77701); N=10, T=80).X)
const _CAT_MV_FAC = Base.OncePerProcess{Any}(() -> estimate_factors(_CAT_MV_XFAC(), 2))
const _CAT_MV_GDFM = Base.OncePerProcess{Any}(() -> estimate_gdfm(_CAT_MV_XFAC(), 2; r=3, spectral=:lag_window, bandwidth=6))
const _CAT_MV_SDFM = Base.OncePerProcess{Any}(() -> estimate_structural_dfm(_CAT_MV_GDFM(); method=:fglr, r=3, p=2, H=10))
const _CAT_MV_QFM_GRID = Base.OncePerProcess{Any}() do
    estimate_qfm(randn(Xoshiro(887), 60, 12), 2, [0.25, 0.75]; max_iter=15, seed=1)
end
const _CAT_MV_NC_Y = Base.OncePerProcess{Any}() do
    dgp_mixed_frequency_panel(Xoshiro(778); A=reshape([0.7], 1, 1), nM=4, nQ=1, T=60).Y
end
const _CAT_MV_NC_DFM = Base.OncePerProcess{Any}() do
    estimate_nowcast_dfm(_CAT_MV_NC_Y(), 4, 1; r=1, p=1, max_iter=10, tol=1e-2)
end
const _CAT_MV_NG_VAR = Base.OncePerProcess{Any}() do
    sim = dgp_ssvarma(Xoshiro(904); Phi=[0.4 0.1; -0.1 0.3], Theta=zeros(2, 2, 0),
                      dist=:mixture_normal_asym, T=120)
    estimate_var(sim.Y, 1)
end
const _CAT_MV_LMS = Base.OncePerProcess{Any}() do
    estimate_lms_svar(randn(Xoshiro(902), 80, 2), 1;
                      distributions=:student_t, method=:three_step, n_starts=2, seed=1)
end

const _CAT_MV_SID = Base.OncePerProcess{Any}() do
    T = Float64; n = 2
    B0 = T[1.2 0.3; 0.1 0.9]; Q = Matrix{T}(I, n, n)
    shocks = randn(Xoshiro(7531), 12, n)
    se = fill(T(0.05), n, n); vc = Matrix{T}(I, 3, 3)
    snames = ["Shock 1", "Shock 2"]; vnames = ["y1", "y2"]
    restr = SVARRestrictions(n; zeros=[ZeroRestriction(2, 1, 0)], signs=[SignRestriction(1, 1, 0, 1)])
    I2 = Matrix{T}(I, n, n)
    irf4 = randn(Xoshiro(7532), 2, 3, n, n)
    irf3 = randn(Xoshiro(7533), 3, n, n)
    Dict{String,Any}(
        "ICASVARResult" => ICASVARResult{T}(B0, inv(B0), Q, shocks, :fastica, true, 10, T(0.1), snames),
        "NonGaussianMLResult" => NonGaussianMLResult{T}(B0, Q, shocks, :student_t, T(-10), T(-12),
            Dict{Symbol,Any}(:nu => T[5.0, 6.0]), Matrix{T}(I, 4, 4), se, true, 20, T(22), T(24), snames),
        "NonGaussianGMMResult" => NonGaussianGMMResult{T}(B0, Q, T[0.1], Matrix{T}(I, 1, 1), se,
            T(1.2), T(0.3), :coskewness, :two_step, shocks, vnames, snames),
        "LewisTVVResult" => LewisTVVResult{T}(B0, Q, T[0.1], Matrix{T}(I, 1, 1), se,
            T(7.0), T(0.5), 5, [1, 2, 3, 4, 5], :two_step, true, 10, false, T(3.0), "converged",
            shocks, vnames, snames),
        "MarkovSwitchingSVARResult" => MarkovSwitchingSVARResult{T}(B0, Q, [I2, 2 .* I2],
            [T[1.0, 1.0], T[2.0, 0.5]], fill(T(0.5), 12, 2), T[0.9 0.1; 0.1 0.9],
            T(-10), true, 5, 2, se, vc, T(0.8), shocks, snames),
        "GARCHSVARResult" => GARCHSVARResult{T}(B0, Q, T[0.1 0.1 0.8; 0.1 0.1 0.8],
            ones(T, 12, n), shocks, T(-10), true, 8, se, vc, snames),
        "SmoothTransitionSVARResult" => SmoothTransitionSVARResult{T}(B0, Q, [I2, 2 .* I2],
            [T[1.0, 1.0], T[2.0, 0.5]], T(1.5), T(0.0), randn(Xoshiro(7534), 12),
            fill(T(0.5), 12), T(-10), true, 6, se, vc, shocks, snames),
        "ExternalVolatilitySVARResult" => ExternalVolatilitySVARResult{T}(B0, Q, [I2, 2 .* I2],
            [T[1.0, 1.0], T[2.0, 0.5]], [[1, 2, 3], [4, 5, 6]], T(-10), se, vc, shocks, snames),
        "SVSVARResult" => SVSVARResult{T}(B0, [I2], T[0.1, 0.2], T[-0.5, -0.1],
            T[0.97, 0.85], T[0.25, 0.2], trues(n), ones(T, 12, n), T[1.0, 2.0],
            true, 5, "converged", vnames, snames),
        "ProxySVARResult" => ProxySVARResult{T}(Q, B0, 1, T(15), T(0.5), ["z1"], vnames,
            ["Proxy", "Unidentified 1"], true),
        "MaxShareResult" => MaxShareResult{T}(Q, Q[:, 1], 1, 0:20, nothing, T(0.4), T[0.8, 0.2],
            vnames, ["Max share", "Complement"], true),
        "AriasSVARResult" => AriasSVARResult{T}([Q, Q], irf4, T[0.5, 0.5], T(0.4), restr,
            T(2), T(1), vnames, snames, 0, 0, zero(T), zero(T)),
        "UhligSVARResult" => UhligSVARResult{T}(Q, irf3, T(0.1), T[0.1, 0.0], restr, true,
            vnames, snames, IdentificationStatus(:set, [0, 0], [0, 0], 0)),
        "BayesianSetIdentifiedSVAR" => BayesianSetIdentifiedSVAR{T}([Q, Q], irf4, T[0.5, 0.5],
            T(2), restr, vnames, 0, 0, irf4, irf3, T[0.5, 0.5], T(1), 0),
        "SignIdentifiedSet" => SignIdentifiedSet{T}([Q], irf4[1:1, :, :, :], 1, 10, T(0.1),
            vnames, snames, T[1.0], T(1), T(1), restr),
        "RobustBayesResult" => RobustBayesResult{T}(irf3, irf3 .+ 1, irf3 .- T(0.1),
            irf3 .+ T(1.1), irf3, irf3 .+ T(0.5), T(0.2), T(0.0), T(0.68), vnames, snames),
    )
end

# ── VAR / QVAR / BVAR / PVAR / VECM (13) ─────────────────────────────────────
register_contract!(:multivariate, "VARModel", fixture_var;
                   serial_mode=:full, reporting=true, reporting_table=true)
register_contract!(:multivariate, "QuantileVARModel", _CAT_MV_QVAR)
register_contract!(:multivariate, "QuantileImpulseResponse", () -> irf(
    _CAT_MV_QVAR(), 6; tau_profile=0.10, baseline_tau=0.50))
register_contract!(:multivariate, "BVARPosterior", _CAT_MV_BVAR;
                   serial_mode=:full, repro=true)
register_contract!(:multivariate, "MFVARPosterior", () -> begin
    T_hf = 48
    Z = dgp_var(Xoshiro(350); A=[0.6 0.1; 0.15 0.5], Sigma=Matrix(0.09 * I, 2, 2), T=T_hf).Y
    data = copy(Z)
    for t in 1:T_hf
        data[t, 2] = t % 3 == 0 ? sum(Z[max(t - 2, 1):t, 2]) : NaN
    end
    estimate_mfvar(data, 1; low_freq=[2], aggregation=:flow, freq_ratio=3,
                   n_draws=12, burnin=12, rng=Xoshiro(4))
end)
register_contract!(:multivariate, "TVPVARPosterior", () -> begin
    Y = dgp_var(Xoshiro(349); A=[0.5 0.1; 0.0 0.4], B0=Matrix{Float64}(I, 2, 2), T=65).Y
    estimate_tvpvar(Y, 1; tvp=true, sv=true, n_draws=12, burnin=12, rng=Xoshiro(21))
end)
register_contract!(:multivariate, "MinnesotaHyperparameters", () -> MinnesotaHyperparameters(
    ; tau=0.3, decay=1.0, lambda=1.2, mu=0.8, omega=2.0))
register_contract!(:multivariate, "GLPHyperparameters", () -> begin
    Yg = dgp_var(Xoshiro(351); A=[0.5 0.1; 0.0 0.4], B0=Matrix{Float64}(I, 2, 2), T=70).Y
    optimize_hyperparameters_glp(Yg, 1; starts=1, max_iter=30, verbose=false)
end)
register_contract!(:multivariate, "VECMModel", _CAT_MV_VECM; reporting=true, reporting_table=true)
register_contract!(:multivariate, "PVARModel", _CAT_MV_PVAR)
register_contract!(:multivariate, "VARForecast", () -> forecast(
    _CAT_MV_VAR2(), 5; ci_method=:bootstrap, n_boot=16, rng=Xoshiro(1)))
register_contract!(:multivariate, "BVARForecast", () -> forecast(
    _CAT_MV_BVAR(), 4; store_draws=true, rng=Xoshiro(1)))
register_contract!(:multivariate, "VECMForecast", () -> forecast(_CAT_MV_VECM(), 5))

# ── Innovation accounting & conditional forecast (17) ────────────────────────
register_contract!(:multivariate, "ImpulseResponse",
    () -> irf(_CAT_MV_VAR2(), 6; ci_method=:bootstrap, seed=101, n_boot=16);
    serial_mode=:full, repro=true, repro_sources=() -> (_CAT_MV_VAR2(),),
    parallel_fn=() -> irf(_CAT_MV_VAR2(), 6; ci_method=:bootstrap, seed=101, n_boot=16))
register_contract!(:multivariate, "BayesianImpulseResponse", () -> irf(_CAT_MV_BVAR(), 6))
register_contract!(:multivariate, "FEVD", () -> fevd(_CAT_MV_VAR2(), 6))
register_contract!(:multivariate, "BayesianFEVD", () -> fevd(_CAT_MV_BVAR(), 6))
register_contract!(:multivariate, "HistoricalDecomposition", () -> historical_decomposition(_CAT_MV_VAR2()))
register_contract!(:multivariate, "BayesianHistoricalDecomposition", () -> historical_decomposition(_CAT_MV_BVAR()))
register_contract!(:multivariate, "LPImpulseResponse", () -> irf(_CAT_MV_LP()))
register_contract!(:multivariate, "LPFEVD", () -> fevd(_CAT_MV_SLP(), 5; method=:r2, n_boot=0))
register_contract!(:multivariate, "StructuralLP", _CAT_MV_SLP)
register_contract!(:multivariate, "GrangerCausalityResult", () -> test_granger(_CAT_MV_VAR2(), 1, 2))
register_contract!(:multivariate, "VARStationarityResult", () -> stationarity_summary(_CAT_MV_VAR2()))
register_contract!(:multivariate, "PVARStability", () -> check_stability(_CAT_MV_PVAR()))
register_contract!(:multivariate, "PVARTestResult", () -> test_hansen_j(_CAT_MV_PVAR()))
register_contract!(:multivariate, "VECMGrangerResult", () -> test_granger(_CAT_MV_VECM(), 1, 2))
register_contract!(:multivariate, "VECMRestrictionTest", () -> test_beta_restriction(
    _CAT_MV_VECM(), reshape([1.0, 0.0], 2, 1)))
register_contract!(:multivariate, "ForecastCondition", () -> forecast_condition(1, 1, 0.5))
register_contract!(:multivariate, "ConditionalForecast", () -> conditional_forecast(
    _CAT_MV_VAR2(), [forecast_condition(1, 1, 0.5)], 4; n_sim=16, rng=Xoshiro(2)))

# ── Local projections (10) ───────────────────────────────────────────────────
register_contract!(:multivariate, "LPModel", _CAT_MV_LP)
register_contract!(:multivariate, "LPIVModel", _CAT_MV_LPIV)
register_contract!(:multivariate, "SmoothLPModel", _CAT_MV_SMOOTH_LP)
register_contract!(:multivariate, "StateLPModel", () -> estimate_state_lp(
    _CAT_MV_Y2(), 1, randn(Xoshiro(19), 80), 5; gamma=1.5, threshold=0.0, lags=1))
register_contract!(:multivariate, "PropensityLPModel", () -> begin
    rng = Xoshiro(7842)
    estimate_propensity_lp(randn(rng, 70, 2), rand(rng, 70) .< 0.4, randn(rng, 70, 2), 3;
                           ps_method=:logit, lags=1)
end)
register_contract!(:multivariate, "LPForecast", () -> forecast(_CAT_MV_LP(), ones(5); ci_method=:analytical))
register_contract!(:multivariate, "MontielOleaPfluegerF", () -> montiel_olea_pflueger_f(_CAT_MV_LPIV()))
register_contract!(:multivariate, "LPIVARBand", () -> lp_iv_ar_band(_CAT_MV_LPIV(); responses=[2], n_grid=21))
register_contract!(:multivariate, "BSplineBasis", () -> _CAT_MV_SMOOTH_LP().spline_basis)
register_contract!(:multivariate, "PropensityScoreConfig", () -> PropensityScoreConfig(
    method=:probit, trimming=(0.05, 0.95), normalize=false))

# ── Factor / GDFM / QFM / FAVAR (30) ─────────────────────────────────────────
register_contract!(:multivariate, "FactorModel", _CAT_MV_FAC; serial_mode=:full)
register_contract!(:multivariate, "DynamicFactorModel", () -> estimate_dynamic_factors(_CAT_MV_XFAC(), 2, 1))
register_contract!(:multivariate, "GeneralizedDynamicFactorModel", _CAT_MV_GDFM)
register_contract!(:multivariate, "QuantileFactorModel", () -> estimate_qfm(
    _CAT_MV_XFAC(), 2, 0.5; max_iter=10, n_starts=1, seed=1))
register_contract!(:multivariate, "QFMICResult", () -> select_qfm_factors(
    _CAT_MV_XFAC(), 2, 0.5; max_iter=5, n_starts=1, seed=1))
register_contract!(:multivariate, "QuantileFactorGrid", _CAT_MV_QFM_GRID)
register_contract!(:multivariate, "QFMSpanningResult", () -> test_qfm_spanning(
    _CAT_MV_QFM_GRID(), randn(Xoshiro(887), 60, 12)))
register_contract!(:multivariate, "QFMLoadingConstancyTest", () -> test_qfm_loading_constancy(
    _CAT_MV_QFM_GRID(), 0.25, 0.75; n_boot=15, max_iter=15, seed=2))
register_contract!(:multivariate, "QuantileFactorPanelModel", () -> estimate_panel_qfm(
    randn(Xoshiro(888), 15, 25), randn(Xoshiro(8881), 15, 25, 2), 1, 0.5; max_iter=15, seed=3))
register_contract!(:multivariate, "CointegratedGDFM", () -> estimate_gdfm_i1(
    cumsum(randn(Xoshiro(896), 70, 10); dims=1), 2; n_perm=5, max_draws=15, p_max=2, seed=4))
register_contract!(:multivariate, "BandPassGDFMResult", () -> bandpass_gdfm(
    _CAT_MV_GDFM(), (0.0, Float64(pi / 4))))
register_contract!(:multivariate, "EurocoinResult", () -> eurocoin_indicator(
    _CAT_MV_XFAC(), randn(Xoshiro(8971), 80), 2; r=3))
register_contract!(:multivariate, "SpectralFEVDResult", () -> fevd(_CAT_MV_SDFM(); view=:spectral))
register_contract!(:multivariate, "GrowthAtRiskResult", () -> growth_at_risk(
    randn(Xoshiro(889), 60, 8), 1, 1; r=2, taus=[0.05, 0.25, 0.50, 0.75, 0.95],
    density=:skewed_t, oos_split=40, seed=1))
register_contract!(:multivariate, "QuantileFAVAR", () -> estimate_qfavar(
    randn(Xoshiro(8901), 70, 10), [10], 1, 1, [0.10, 0.50, 0.90]; method=:two_step, seed=3))
register_contract!(:multivariate, "VBQuantileFAVARPosterior", () -> estimate_qfavar(
    randn(Xoshiro(8901), 70, 10), [10], 1, 1, [0.10, 0.50, 0.90];
    method=:vb, vb_maxiter=20, n_draws=25, seed=4))
register_contract!(:multivariate, "TimeVaryingGDFM", () -> estimate_tv_gdfm(
    randn(Xoshiro(898), 70, 10), 2; n_grid=6))
register_contract!(:multivariate, "GDFMNowcastResult", () -> begin
    X_rag = copy(_CAT_MV_XFAC())
    X_rag[end, 1:3] .= NaN
    nowcast(_CAT_MV_GDFM(), X_rag, 0; n_lags=2)
end)
register_contract!(:multivariate, "FHLZModel", () -> estimate_gdfm_fhlz(
    randn(Xoshiro(902), 70, 10), 2; n_perm=5, p_max=2, seed=1))
register_contract!(:multivariate, "FAVARModel", () -> estimate_favar(_CAT_MV_XFAC(), [1, 2], 2, 1))
register_contract!(:multivariate, "BayesianFAVARPosterior", () -> estimate_favar(
    _CAT_MV_XFAC(), [1, 2], 1, 1; method=:bayesian, n_draws=12, burnin=5))
register_contract!(:multivariate, "StructuralDFM", _CAT_MV_SDFM)
register_contract!(:multivariate, "FactorForecast", () -> forecast(_CAT_MV_FAC(), 4))
register_contract!(:multivariate, "HallinLiskaResult", () -> HallinLiskaResult(
    1, [1, 1, 2], [0.0, 1.0, 2.0], [0.1, 0.0, 0.2], (0.5, 1.5), 0.01, [1 1 2; 1 2 2], :p1))
register_contract!(:multivariate, "BaiNgQResult", () -> BaiNgQResult(
    1, 2, [0.5, 0.3], [0.4, 0.2], 0.1, 3))
register_contract!(:multivariate, "AmengualWatsonResult", () -> AmengualWatsonResult(1, 2, 2, 3, 1))
register_contract!(:multivariate, "IdentifiabilityTestResult", () -> IdentifiabilityTestResult(
    :label_stability, 0.8, NaN, true, Dict{Symbol,Any}(:n => 10, :fallback => :label_stability)))
register_contract!(:multivariate, "OnatskiQTestResult", () -> test_onatski_q(randn(Xoshiro(895), 70, 10), 0, 2))
register_contract!(:multivariate, "AhnHorensteinResult", () -> ahn_horenstein(randn(Xoshiro(895), 70, 10), 3))
register_contract!(:multivariate, "OnatskiEDResult", () -> onatski_ed(randn(Xoshiro(895), 70, 10), 3))

# ── Nowcast (6) ──────────────────────────────────────────────────────────────
register_contract!(:multivariate, "NowcastDFM", _CAT_MV_NC_DFM)
register_contract!(:multivariate, "NowcastBVAR", () -> begin
    Yb = randn(Xoshiro(7781), 60, 4); Yb[55:60, 3:4] .= NaN
    estimate_nowcast_bvar(Yb, 2, 2; lags=2, max_iter=10)
end)
register_contract!(:multivariate, "NowcastBridge", () -> begin
    Yb = dgp_mixed_frequency_panel(Xoshiro(7782); A=reshape([0.7], 1, 1), nM=3, nQ=2, T=90).Y
    estimate_nowcast_bridge(Yb, 3, 2; lagM=1, lagQ=0, lagY=1)
end)
register_contract!(:multivariate, "NowcastResult", () -> nowcast(_CAT_MV_NC_DFM());
                   plot_kwargs=(view=:overview,))
register_contract!(:multivariate, "NowcastNews", () -> begin
    Y = _CAT_MV_NC_Y()
    X_old = copy(Y); X_old[58:60, 1:2] .= NaN
    m_old = estimate_nowcast_dfm(X_old, 4, 1; r=1, p=1, max_iter=10, tol=1e-2)
    nowcast_news(m_old, X_old, Y, 58; target_var=5,
                 groups=[1, 1, 2, 2, 3], group_names=["Industry", "Retail", "GDP"])
end)
register_contract!(:multivariate, "NowcastForecast", () -> forecast(_CAT_MV_NC_DFM(), 4))

# ── SVAR / Non-Gaussian SVAR (26) ────────────────────────────────────────────
register_contract!(:multivariate, "SVARModel", () -> estimate_svar(
    _CAT_MV_VAR2(), recursive_pattern(2); rng=Xoshiro(753)))
register_contract!(:multivariate, "SVARMAModel", () -> begin
    sim = dgp_ssvarma(Xoshiro(905); T=80)
    estimate_svarma(sim.Y, 0, 1; method=:pml, n_starts=1, max_iter=40, seed=6)
end)
register_contract!(:multivariate, "SVECResult", () -> identify_svec(_CAT_MV_VECM()))
register_contract!(:multivariate, "LMSSVARResult", _CAT_MV_LMS)
register_contract!(:multivariate, "SVARHypothesisTest", () -> test_svar_hypothesis(
    _CAT_MV_LMS(), recursiveness_hypothesis(2); method=:wald))
register_contract!(:multivariate, "NonGaussianDiagnostics", () -> diagnose_nongaussian_svar(
    _CAT_MV_LMS(); lags=2))
register_contract!(:multivariate, "LanneLuotoGMMResult", () -> estimate_lanne_luoto_gmm(
    _CAT_MV_NG_VAR(); max_iter=25, n_starts=2, seed=5))
register_contract!(:multivariate, "GMMMomentSelectionResult", () -> select_gmm_moments(_CAT_MV_NG_VAR()))
register_contract!(:multivariate, "FundamentalnessTestResult", () -> test_fundamentalness(
    _CAT_MV_NG_VAR(); max_lag=2, n_boot=15, seed=8))
register_contract!(:multivariate, "SufficientInformationTestResult", () -> test_sufficient_information(
    _CAT_MV_NG_VAR(), randn(Xoshiro(907), size(_CAT_MV_NG_VAR().Y, 1), 6); r_max=2, p_f=2))

for _nm in ("ICASVARResult", "NonGaussianMLResult", "NonGaussianGMMResult", "LewisTVVResult",
            "MarkovSwitchingSVARResult", "GARCHSVARResult", "SmoothTransitionSVARResult",
            "ExternalVolatilitySVARResult", "SVSVARResult", "ProxySVARResult", "MaxShareResult",
            "AriasSVARResult", "UhligSVARResult", "BayesianSetIdentifiedSVAR",
            "SignIdentifiedSet", "RobustBayesResult")
    let nm = _nm
        register_contract!(:multivariate, nm, () -> _CAT_MV_SID()[nm])
    end
end
