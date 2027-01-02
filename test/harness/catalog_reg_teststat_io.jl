# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Contract catalog for :regression, :teststat, and :io pillars
# (123 serializable types including LeontiefModel, GhoshModel, and DIDAggResult).
# Included inside `module TestFixtures`; lazy closures only.

const _CAT_REG_XY = Base.OncePerProcess{Any}() do
    rng = Xoshiro(779)
    n = 60
    X = hcat(ones(n), randn(rng, n), randn(rng, n))
    y = X * [1.0, 0.6, -0.4] .+ 0.4 .* randn(rng, n)
    (y=y, X=X, vn=["const", "x1", "x2"])
end
const _CAT_REG_OLS = Base.OncePerProcess{Any}(() -> begin
    d = _CAT_REG_XY()
    estimate_reg(d.y, d.X; varnames=d.vn)
end)
const _CAT_REG_LOGIT = Base.OncePerProcess{Any}() do
    rng = Xoshiro(7794)
    n = 120
    Xl = hcat(ones(n), randn(rng, n), randn(rng, n))
    yb = Float64.((Xl * [0.0, 0.6, -0.5] .+ randn(rng, n)) .> 0)
    estimate_logit(yb, Xl; varnames=["const", "x1", "x2"])
end
const _CAT_REG_PROBIT = Base.OncePerProcess{Any}() do
    rng = Xoshiro(7794)
    n = 120
    Xl = hcat(ones(n), randn(rng, n), randn(rng, n))
    yb = Float64.((Xl * [0.0, 0.6, -0.5] .+ randn(rng, n)) .> 0)
    estimate_probit(yb, Xl; varnames=["const", "x1", "x2"])
end
const _CAT_REG_MLOGIT = Base.OncePerProcess{Any}() do
    rng = Xoshiro(7795)
    n = 150
    Xm = hcat(ones(n), randn(rng, n), randn(rng, n))
    V = Xm * [0.0 0.6; 0.8 -0.5; -0.4 0.3]
    y = Vector{Int}(undef, n)
    for i in 1:n
        sc = [0.0, V[i, 1], V[i, 2]]; sc .-= maximum(sc)
        p = exp.(sc); p ./= sum(p)
        u = rand(rng); c = 0.0; y[i] = 3
        for j in 1:3
            c += p[j]
            if u < c; y[i] = j; break; end
        end
    end
    estimate_mlogit(y, Xm; varnames=["const", "x1", "x2"])
end
const _CAT_REG_COUNT = Base.OncePerProcess{Any}() do
    d = readdlm(joinpath(dirname(@__DIR__), "fixtures_data", "regression", "count_oracle.csv"), ',', Float64)
    n = size(d, 1)
    Xc = hcat(ones(n), d[:, 4], d[:, 5])
    (y_pois=d[:, 1], y_nb=d[:, 2], X=Xc, vn=["const", "x1", "x2"])
end
const _CAT_REG_POISSON = Base.OncePerProcess{Any}(() -> begin
    d = _CAT_REG_COUNT()
    estimate_poisson(d.y_pois, d.X; varnames=d.vn, cov_type=:mle)
end)
const _CAT_REG_IV = Base.OncePerProcess{Any}() do
    rng = Xoshiro(7796)
    n = 180
    z = randn(rng, n); vv = randn(rng, n)
    u = 0.8 .* vv .+ 0.6 .* randn(rng, n)
    xen = 0.8 .* z .+ vv
    estimate_iv(1.0 .* xen .+ u, hcat(ones(n), xen), hcat(ones(n), z);
                endogenous=[2], varnames=["const", "x"], cov_type=:ols)
end
const _CAT_REG_PANEL_PD = Base.OncePerProcess{Any}() do
    rng = Xoshiro(7798)
    Ng, Tp = 16, 10; N = Ng * Tp
    alpha = repeat(randn(rng, Ng), inner=Tp)
    x1 = 0.5 .* alpha .+ randn(rng, N)
    x2 = randn(rng, N)
    xen = 0.5 .* randn(rng, N) .+ x1
    z1 = randn(rng, N); z2 = randn(rng, N)
    yp = alpha .+ 2.0 .* x1 .- 1.0 .* x2 .+ 0.3 .* randn(rng, N)
    yb = Float64.(yp .> median(yp))
    df = DataFrame(id=repeat(1:Ng, inner=Tp), t=repeat(1:Tp, Ng),
                   y=yp, x1=x1, x2=x2, xen=xen, z1=z1, z2=z2, yb=yb)
    xtset(df, :id, :t)
end
const _CAT_REG_FE = Base.OncePerProcess{Any}(() -> estimate_panel_reg(_CAT_REG_PANEL_PD(), :y, [:x1, :x2]; model=:fe))
const _CAT_REG_RE = Base.OncePerProcess{Any}(() -> estimate_panel_reg(_CAT_REG_PANEL_PD(), :y, [:x1, :x2]; model=:re))
const _CAT_REG_DID_PD = Base.OncePerProcess{Any}() do
    rng = Xoshiro(780)
    n_u, n_t = 30, 14
    treat_times = zeros(Int, n_u)
    for u in 1:10; treat_times[u] = 5; end
    for u in 11:20; treat_times[u] = 8; end
    N = n_u * n_t
    id = Vector{Int}(undef, N); t = Vector{Int}(undef, N)
    y = Vector{Float64}(undef, N); tt = Vector{Float64}(undef, N)
    tr = Vector{Float64}(undef, N); co = Vector{Int}(undef, N)
    row = 1
    for i in 1:n_u
        a = randn(rng)
        for s in 1:n_t
            g = treat_times[i]
            te = (g > 0 && s >= g) ? 1.5 * (1 + 0.1 * (s - g)) : 0.0
            y[row] = a + 0.1 * s + te + 0.4 * randn(rng)
            id[row] = i; t[row] = s; tt[row] = Float64(g)
            tr[row] = (g > 0 && s >= g) ? 1.0 : 0.0; co[row] = g
            row += 1
        end
    end
    xtset(DataFrame(id=id, t=t, y=y, treat_time=tt, treat=tr, cohort=co),
          :id, :t; cohort=:cohort, frequency=Quarterly)
end
const _CAT_REG_DID = Base.OncePerProcess{Any}() do
    estimate_did(_CAT_REG_DID_PD(), :y, :treat_time;
                 method=:callaway_santanna, leads=2, horizon=3, base_period=:universal)
end

# ── :regression (51) ─────────────────────────────────────────────────────────
register_contract!(:regression, "RegModel", fixture_reg;
                   serial_mode=:full, reporting=true, reporting_table=true)
register_contract!(:regression, "LogitModel", _CAT_REG_LOGIT;
                   reporting=true, reporting_table=true)
register_contract!(:regression, "ProbitModel", _CAT_REG_PROBIT)
register_contract!(:regression, "CointRegModel", () -> begin
    x = cumsum(randn(Xoshiro(4), 100))
    estimate_cointreg(2.0 .* x .+ randn(Xoshiro(41), 100), x; method=:fmols, trend=:const)
end)
register_contract!(:regression, "PanelCointRegModel", () -> begin
    df = DataFrame(g=repeat(1:6, inner=25), t=repeat(1:25, outer=6))
    xp = Float64[]; yp = Float64[]
    for gg in 1:6
        xx = cumsum(randn(Xoshiro(100 + gg), 25))
        append!(xp, xx); append!(yp, 1.5 .* xx .+ randn(Xoshiro(200 + gg), 25))
    end
    df.y = yp; df.x = xp
    estimate_panel_cointreg(xtset(df, :g, :t), :y, :x; method=:fmols)
end)
register_contract!(:regression, "PanelRegModel", fixture_panel;
                   serial_mode=:full, reporting=true, reporting_table=true)
register_contract!(:regression, "PanelIVModel", () -> estimate_panel_iv(
    _CAT_REG_PANEL_PD(), :y, [:x1], [:xen], [:z1, :z2]; model=:fe))
register_contract!(:regression, "PanelLogitModel", () -> estimate_panel_logit(
    _CAT_REG_PANEL_PD(), :yb, [:x1, :x2]))
register_contract!(:regression, "PanelProbitModel", () -> estimate_panel_probit(
    _CAT_REG_PANEL_PD(), :yb, [:x1, :x2]))
register_contract!(:regression, "OrderedLogitModel", () -> estimate_ologit(
    rand(Xoshiro(14), 1:3, 160), randn(Xoshiro(13), 160, 2); varnames=["x1", "x2"]))
register_contract!(:regression, "OrderedProbitModel", () -> estimate_oprobit(
    rand(Xoshiro(14), 1:3, 160), randn(Xoshiro(13), 160, 2); varnames=["x1", "x2"]))
register_contract!(:regression, "MultinomialLogitModel", _CAT_REG_MLOGIT)
register_contract!(:regression, "SURModel", () -> begin
    y1 = randn(Xoshiro(30), 60); X1 = hcat(ones(60), randn(Xoshiro(31), 60, 2))
    y2 = randn(Xoshiro(32), 60); X2 = hcat(ones(60), randn(Xoshiro(33), 60, 2))
    estimate_sur([(y1, X1, ["c", "v", "k"]), (y2, X2, ["c", "v", "k"])])
end)
register_contract!(:regression, "ThreeSLSModel", () -> begin
    pd = load_example(:grunfeld)
    ge = group_data(pd, "General Electric"); wh = group_data(pd, "Westinghouse")
    n = 20
    X1 = hcat(ones(n), ge.data[:, 2], ge.data[:, 3])
    X2 = hcat(ones(n), wh.data[:, 2], wh.data[:, 3])
    Z = hcat(ones(n), ge.data[:, 3], wh.data[:, 3], wh.data[:, 2])
    estimate_3sls([(ge.data[:, 1], X1, ["c", "v", "k"]),
                   (wh.data[:, 1], X2, ["c", "v", "k"])], Z)
end)
register_contract!(:regression, "GMMModel", () -> begin
    gdata = randn(Xoshiro(21), 160, 1)
    mfn = (θ, d) -> hcat(d[:, 1] .- θ[1], (d[:, 1] .- θ[1]).^2 .- θ[2])
    estimate_gmm(mfn, [0.0, 1.0], gdata; weighting=:identity)
end)
register_contract!(:regression, "SMMModel", () -> begin
    sim_ar1 = (θ, Tp, burn; rng=Xoshiro(36)) -> begin
        n = Tp + burn; x = zeros(n)
        for t in 2:n; x[t] = θ[1] * x[t - 1] + randn(rng); end
        reshape(x[(burn + 1):end], Tp, 1)
    end
    sdata = reshape(cumsum(randn(Xoshiro(35), 160)) .* 0.1, 160, 1)
    estimate_smm(sim_ar1, d -> [mean(d[:, 1]), var(d[:, 1])], [0.3], sdata;
                 weighting=:identity, sim_ratio=2, seed=36)
end)
register_contract!(:regression, "GMMWeighting", () -> GMMWeighting(method=:two_step, max_iter=100, tol=1e-8))
register_contract!(:regression, "ParameterTransform", () -> ParameterTransform([0.0, -Inf, -1.0], [1.0, Inf, Inf]))
register_contract!(:regression, "RobustRegModel", () -> begin
    d = _CAT_REG_XY()
    estimate_robust(d.y, d.X; psi=:huber, method=:m, varnames=d.vn)
end)
register_contract!(:regression, "PenalizedRegModel", () -> begin
    d = _CAT_REG_XY()
    estimate_elastic_net(d.y, d.X[:, 2:3]; alpha=0.5, lambda=0.1)
end)
register_contract!(:regression, "HeckmanModel", () -> begin
    rng = Xoshiro(7791); n = 140
    z = randn(rng, n); x = 0.3 .* z .+ randn(rng, n); u = randn(rng, n)
    v = 0.6 .* u .+ sqrt(0.64) .* randn(rng, n)
    d = Float64.((0.2 .+ 0.8 .* z .+ 0.3 .* x .+ v) .> 0)
    yh = ifelse.(d .== 1, 1.0 .+ 0.7 .* x .+ u, NaN)
    estimate_heckman(yh, hcat(ones(n), x), d, hcat(ones(n), z, x); method=:two_step,
                     outcome_names=["const", "x"], select_names=["const", "z", "x"])
end)
register_contract!(:regression, "TobitModel", () -> begin
    n = 80
    x1 = [sin(0.3i + 0.7) for i in 1:n]
    x2 = [0.5cos(0.2i) + 0.3sin(0.5i) for i in 1:n]
    e = [0.9sin(1.3i + 0.5) + 0.45cos(2.1i + 0.2) for i in 1:n]
    yt = max.([0.4 + x1[i] - 0.7 * x2[i] + e[i] for i in 1:n], 0.0)
    estimate_tobit(yt, hcat(ones(n), x1, x2); lower=0.0, varnames=["const", "x1", "x2"])
end)
register_contract!(:regression, "TruncRegModel", () -> begin
    n = 80
    x1 = [sin(0.3i + 0.7) for i in 1:n]
    x2 = [0.5cos(0.2i) + 0.3sin(0.5i) for i in 1:n]
    e = [0.9sin(1.3i + 0.5) + 0.45cos(2.1i + 0.2) for i in 1:n]
    ys = [0.4 + x1[i] - 0.7 * x2[i] + e[i] for i in 1:n]
    keep = ys .> 0
    estimate_truncreg(ys[keep], hcat(ones(n), x1, x2)[keep, :]; lower=0.0,
                      varnames=["const", "x1", "x2"])
end)
register_contract!(:regression, "PoissonModel", _CAT_REG_POISSON)
register_contract!(:regression, "NegBinModel", () -> begin
    d = _CAT_REG_COUNT()
    estimate_negbin(d.y_nb, d.X; varnames=d.vn)
end)
register_contract!(:regression, "DispersionTest", () -> test_dispersion(_CAT_REG_POISSON()))
register_contract!(:regression, "QuantileRegModel", () -> begin
    d = _CAT_REG_XY()
    estimate_qreg(d.y, d.X, [0.25, 0.5, 0.75]; cov_type=:iid, varnames=d.vn)
end)
register_contract!(:regression, "RDDResult", () -> begin
    rng = Xoshiro(7792); n = 300
    xr = 2 .* rand(rng, n) .- 1
    yr = @. 1.0 + 0.5 * xr + 0.8 * (xr >= 0) + 0.25 * randn(rng)
    estimate_rdd(yr, xr; cutoff=0.0, kernel=:uniform, p=1, h=0.5, b=0.5)
end)
register_contract!(:regression, "SelectionResult", () -> begin
    rng = Xoshiro(7793); n = 80
    Q = Matrix(qr(randn(rng, n, 5)).Q)[:, 1:5] .* sqrt(n)
    Xs = hcat(ones(n), Q)
    beta = [1.0, 3.0, 0.0, 3.0, 0.0, 3.0]
    select_variables(Xs * beta .+ 0.5 .* randn(rng, n), Xs; method=:forward, criterion=:aic)
end)
register_contract!(:regression, "MarginalEffects", () -> marginal_effects(_CAT_REG_LOGIT()))
register_contract!(:regression, "MultinomialMarginalEffects", () -> marginal_effects(_CAT_REG_MLOGIT()))
register_contract!(:regression, "OddsRatio", () -> odds_ratio(_CAT_REG_LOGIT()))
register_contract!(:regression, "InfluenceStats", () -> influence_stats(_CAT_REG_OLS()))
register_contract!(:regression, "StabilityResult", () -> test_cusum(_CAT_REG_OLS()))
register_contract!(:regression, "RegDiagnosticResult", () -> test_white(_CAT_REG_OLS()))
register_contract!(:regression, "AndersonRubinTest", () -> test_anderson_rubin(_CAT_REG_IV(), 1.0; cov_type=:ols))
register_contract!(:regression, "AndersonRubinCI", () -> anderson_rubin_ci(_CAT_REG_IV(); n_grid=31, span=8))
register_contract!(:regression, "WildClusterBootstrap", () -> begin
    rng = Xoshiro(7797); G, np = 6, 8; n = G * np
    cl = repeat(1:G, inner=np); xw = randn(rng, n)
    mw = estimate_reg(1.0 .+ 0.4 .* xw .+ randn(rng, n), hcat(ones(n), xw); varnames=["const", "x"])
    wild_cluster_bootstrap(mw, "x", 0.0; clusters=cl, n_boot=32, ci=false, rng=Xoshiro(1))
end)
register_contract!(:regression, "PanelTestResult", () -> test_hausman(_CAT_REG_FE(), _CAT_REG_RE()))
register_contract!(:regression, "ArellanoBondARTestResult", () -> ArellanoBondARTestResult{Float64}(-0.5, 0.617, 2))
register_contract!(:regression, "HansenJTestResult", () -> HansenJTestResult{Float64}(1.25, 0.535, 2, false, ""))
register_contract!(:regression, "BrantTestResult", () -> BrantTestResult{Float64}(2.1, 0.35, 2, [0.32], ones(1, 2)))
register_contract!(:regression, "HausmanIIAResult", () -> HausmanIIAResult{Float64}(0.8, 0.67, 2, 3))
register_contract!(:regression, "DIDResult", _CAT_REG_DID; serial_mode=:full)
register_contract!(:regression, "DIDAggResult", () -> aggte(_CAT_REG_DID(); type=:dynamic, n_boot=100, seed=780))
register_contract!(:regression, "EventStudyLP", () -> estimate_did_event_study(
    _CAT_REG_DID_PD(), :y, :treat_time; horizon=3, leads=2, lags=1))
register_contract!(:regression, "LPDiDResult", () -> estimate_did_lp(
    _CAT_REG_DID_PD(), :y, :treat; horizon=3, leads=2, y_lags=1,
    post_pooled=(0, 3), pre_pooled=(1, 2)))
register_contract!(:regression, "BaconDecomposition", () -> bacon_decomposition(_CAT_REG_DID_PD(), :y, :treat_time))
register_contract!(:regression, "PretrendTestResult", () -> test_pretrend(_CAT_REG_DID()))
register_contract!(:regression, "NegativeWeightResult", () -> test_negative_weights(_CAT_REG_DID_PD(), :treat_time))
register_contract!(:regression, "HonestDiDResult", () -> sensitivity_honest_did(_CAT_REG_DID(); Mbar=1.0))

# ── :teststat (48) ───────────────────────────────────────────────────────────
const _CAT_TS_STAT = Base.OncePerProcess{Any}() do
    cv = Dict(1 => -3.43, 5 => -2.86, 10 => -2.57)
    cv_ers = Dict(1 => 1.9, 5 => 3.2, 10 => 4.0)
    npcv = Dict(:MZa => Dict(1 => -13.8, 5 => -8.1, 10 => -5.7),
                :MZt => Dict(1 => -2.58, 5 => -1.98, 10 => -1.62),
                :MSB => Dict(1 => 0.17, 5 => 0.23, 10 => 0.28),
                :MPT => Dict(1 => 1.78, 5 => 3.17, 10 => 4.45))
    llc = LLCResult(-1.8, 0.04, -2.1, -0.05, 1.1, -0.55, 0.85, 38.0, [1, 1, 0, 1, 0, 1], :constant, 40, 6)
    ips = IPSResult(-1.7, 0.04, -1.9, fill(-1.8, 6), -1.53, 0.74, [1, 1, 0, 1, 0, 1], :constant, 40, 6)
    breit = BreitungPanelResult(-1.5, 0.07, 0, :constant, 40, 6)
    fish = FisherPanelResult(18.0, 0.11, 18.0, 0.11, -0.4, 0.34, -0.5, 0.31, 0.3, 0.38,
                             fill(0.2, 6), :adf, :mw, 40, 6)
    had = HadriResult(1.2, 0.11, 0.2, 1 / 6, sqrt(1 / 45), true, :constant, 40, 6)
    panic = PANICResult([-3.5], [0.01], 2.1, 0.03, fill(-2.0, 6), fill(0.1, 6), 1, :pooled, 40, 6)
    cips = PesaranCIPSResult(-2.5, 0.04, fill(-1.8, 6), Dict(1 => -2.88, 5 => -2.32, 10 => -2.07), 1, :constant, 40, 6)
    mp = MoonPerronResult(-2.1, -1.9, 0.02, 0.03, 1, 40, 6)
    jb = NormalityTestResult(:jarque_bera, 3.2, 0.20, 4, 2, 40, nothing, nothing)
    jb2 = NormalityTestResult(:jarque_bera, 2.1, 0.35, 4, 2, 40, [1.0, 1.1], [0.4, 0.3])
    Dict{String,Any}(
        "JohansenResult" => test_johansen(cumsum(randn(Xoshiro(3), 100, 2); dims=1), 2),
        "ADF2BreakResult" => ADF2BreakResult(-4.2, 0.08, 20, 35, 0.4, 0.7, 0, :level, cv, 50),
        "ADFResult" => ADFResult(-2.5, 0.12, 1, :constant, cv, 58),
        "AndrewsResult" => AndrewsResult(3.45, 0.02, 50, 0.5, :supwald,
            Dict(1 => 12.0, 5 => 8.5, 10 => 6.8), fill(2.0, 20), 0.15, 60, 2),
        "BDSResult" => BDSResult([2], [0.5], [0.7], 1.0, reshape([1.2], 1, 1),
            reshape([0.23], 1, 1), reshape([NaN], 1, 1), reshape([0.4], 1, 1), 60, true, 0, 1234),
        "BaiPerronResult" => BaiPerronResult(2, [30, 70], [(25, 35), (65, 75)],
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
            [10.0, 8.0], [0.01, 0.03], [9.0], [0.02], [100.0, 90.0, 85.0],
            [100.0, 92.0, 88.0], 0.15, 100, 0.95, nothing),
        "BoxPierceResult" => BoxPierceResult(8.1, 0.09, 4, 4, 60),
        "BreitungPanelResult" => breit,
        "BubbleResult" => BubbleResult(:sadf, 1.2, 0.3, Dict(1 => 2.0, 5 => 1.5, 10 => 1.2),
            [0.1, 0.8, 1.2], [1.0, 1.0, 1.0], [10, 11, 12], [(10, 12)], 0.4, 0, :asymptotic, 10, 20),
        "CorTestResult" => CorTestResult(:pearson, 0.4, 2.1, 0.04, 40, 38.0, 0.1, 0.6, false, "Fisher z", 0.95),
        "DFGLSResult" => DFGLSResult(-2.1, 0.15, 3.2, 0.20, -8.0, -1.9, 0.24, 3.5, 1, :constant, cv, cv_ers, npcv, 58),
        "DumitrescuHurlinResult" => DumitrescuHurlinResult(3.2, 1.1, 0.14, 0.9, 0.18,
            fill(3.0, 6), 1, 6, 29, 0, 0, 1234, NaN, :x, :y),
        "DurbinWatsonResult" => DurbinWatsonResult(1.95, 0.40, 60),
        "EDFTestResult" => EDFTestResult(:ad, :normal, :estimate, 0.4, 0.35, 0.25, 60, [0.0, 1.0], cv, "estimated normal"),
        "ERSResult" => ERSResult(3.1, 0.18, :constant, cv_ers, 60),
        "EngleGrangerResult" => EngleGrangerResult(-3.1, 0.09, 1, :constant, 1, 2, 60),
        "EqualityTestResult" => EqualityTestResult(:two_sample_t, 1.4, 0.16, 38.0, NaN, 2, [20, 20], false, "Welch"),
        "FactorBreakResult" => FactorBreakResult(3.2, 0.05, nothing, :chen_dolado_gonzalo, 1, 40, 6),
        "FisherJohansenResult" => FisherJohansenResult([0, 1], [12.0, 3.0], [0.02, 0.40], [10.0, 2.0], [0.03, 0.50],
            [0.1 0.4; 0.2 0.5; 0.15 0.3; 0.12 0.45], [0.1 0.4; 0.2 0.5; 0.15 0.3; 0.12 0.45], :mw, :constant, 1, 1, 4, 2),
        "FisherPanelResult" => fish,
        "FourierADFResult" => FourierADFResult(-3.0, 0.10, 1, 5.0, 0.08, 0, :constant, cv, Dict(1 => 6.0, 5 => 4.0, 10 => 3.0), 50),
        "FourierKPSSResult" => FourierKPSSResult(0.08, 0.12, 1, 4.5, 0.09, :constant,
            Dict(1 => 0.22, 5 => 0.15, 10 => 0.12), Dict(1 => 6.0, 5 => 4.0, 10 => 3.0), 2, 50),
        "GregoryHansenResult" => GregoryHansenResult(-4.5, 0.08, -4.4, 0.09, -28.0, 0.10, 20, 22, 21, :C, 1, cv,
            Dict(1 => -40.0, 5 => -32.0, 10 => -28.0), 50),
        "HEGYResult" => HEGYResult(4, :const_trend_seas, 0, [-2.0, -1.5, 0.3, 0.2], -2.0, -1.5, cv, cv,
            [π / 2], [4.0], Dict(1 => 8.0, 5 => 6.0, 10 => 5.0), 5.0, 6.0, 70),
        "HadriResult" => had,
        "HansenInstabilityResult" => HansenInstabilityResult(0.4, 0.12, :constant, :const, 2, 1, 60),
        "IPSResult" => ips,
        "KPSSResult" => KPSSResult(0.15, 0.10, :constant, Dict(1 => 0.74, 5 => 0.46, 10 => 0.35), 3, 60),
        "KaoResult" => KaoResult(["DFrho", "DFt", "DFrho_star", "DFt_star", "ADF"],
            [-1.2, -1.3, -1.1, -1.0, -1.4], [0.11, 0.10, 0.13, 0.16, 0.08], 0.85, -1.3, -1.4, 0.5, 0.6, 1, 2, 1, 30, 6),
        "LLCResult" => llc,
        "LMTestResult" => LMTestResult(4.2, 0.04, 1, 80, 0.3),
        "LMUnitRootResult" => LMUnitRootResult(-2.8, 0.12, 0, Int[], Float64[], 0, :level, cv, 50),
        "LRTestResult" => LRTestResult(5.1, 0.02, 1, -120.0, -117.45, 2, 3, 80, 80),
        "LjungBoxResult" => LjungBoxResult(9.2, 0.06, 4, 4, 60),
        "MoonPerronResult" => mp,
        "NgPerronResult" => NgPerronResult(-8.0, -1.9, 0.24, 3.5, :constant, npcv, 58),
        "NormalityTestResult" => jb,
        "NormalityTestSuite" => NormalityTestSuite([jb, jb2], randn(Xoshiro(782), 40, 2), 2, 40),
        "PANICResult" => panic,
        "PPResult" => PPResult(-2.4, 0.14, :constant, cv, 3, 59),
        "PanelUnitRootSummary" => PanelUnitRootSummary(panic, cips, mp, llc, ips, breit, fish, had, String[]),
        "ParkAddedResult" => ParkAddedResult(3.5, 0.06, 1, 0, :constant, :const, 1, 60),
        "PedroniResult" => PedroniResult(["panel-v", "panel-rho", "panel-t", "panel-adf",
            "group-rho", "group-t", "group-adf"], [1.2, -1.1, -1.3, -1.5, -1.0, -1.2, -1.4],
            [1.1, -1.0, -1.2, -1.4, -0.9, -1.1, -1.3], [0.14, 0.16, 0.11, 0.08, 0.18, 0.13, 0.10],
            fill(0.5, 7), fill(1.0, 7), :constant, 1, 2, 2, 30, 6),
        "PesaranCIPSResult" => cips,
        "PhillipsOuliarisResult" => PhillipsOuliarisResult(-2.8, 0.11, -12.0, 0.15, :constant, :bartlett, 3.0, 1, 2, 60),
        "VarianceRatioResult" => VarianceRatioResult([2, 4], [0.9, 0.8], [0.5, 0.8], [0.4, 0.7],
            [0.62, 0.42], [0.69, 0.48], 0.8, 0.42, 0.7, 0.48, :lomackinlay, true, false,
            Float64[], Float64[], Float64[], Float64[], Float64[], Float64[], 0, :rademacher, 1234, Float64[], NaN, 60),
        "WesterlundResult" => WesterlundResult(["Gt", "Ga", "Pt", "Pa"], [-2.0, -4.0, -3.0, -5.0],
            [-1.2, -1.0, -1.3, -1.1], [0.11, 0.16, 0.10, 0.14], fill(NaN, 4), :constant, 1, 1, 0, 2, 0, 1234, 30, 6),
        "ZAResult" => ZAResult(-4.1, 0.08, 25, 0.5, :constant, cv, 0, 50),
    )
end

for _nm in ("JohansenResult", "ADF2BreakResult", "ADFResult", "AndrewsResult", "BDSResult",
            "BaiPerronResult", "BoxPierceResult", "BreitungPanelResult", "BubbleResult",
            "CorTestResult", "DFGLSResult", "DumitrescuHurlinResult", "DurbinWatsonResult",
            "EDFTestResult", "ERSResult", "EngleGrangerResult", "EqualityTestResult",
            "FactorBreakResult", "FisherJohansenResult", "FisherPanelResult",
            "FourierADFResult", "FourierKPSSResult", "GregoryHansenResult", "HEGYResult",
            "HadriResult", "HansenInstabilityResult", "IPSResult", "KPSSResult", "KaoResult",
            "LLCResult", "LMTestResult", "LMUnitRootResult", "LRTestResult", "LjungBoxResult",
            "MoonPerronResult", "NgPerronResult", "NormalityTestResult", "NormalityTestSuite",
            "PANICResult", "PPResult", "PanelUnitRootSummary", "ParkAddedResult",
            "PedroniResult", "PesaranCIPSResult", "PhillipsOuliarisResult",
            "VarianceRatioResult", "WesterlundResult", "ZAResult")
    let nm = _nm, sm = (_nm in ("ADFResult", "BaiPerronResult", "PanelUnitRootSummary") ? :full : :standard)
        register_contract!(:teststat, nm, () -> _CAT_TS_STAT()[nm]; serial_mode=sm)
    end
end

# ── :io (24 serializable types) ──────────────────────────────────────────────
const _CAT_IO = Base.OncePerProcess{Any}(() -> load_example(:wiot))
const _CAT_IO_NET = Base.OncePerProcess{Any}(() -> production_network(_CAT_IO()))
const _CAT_IO_BFLOC = Base.OncePerProcess{Any}(() -> baqaee_farhi(_CAT_IO_NET()))

register_contract!(:io, "IOData", _CAT_IO; serial_mode=:full)
register_contract!(:io, "IOMetadata", () -> _CAT_IO().meta)
register_contract!(:io, "IOExtension", () -> _CAT_IO().extensions["CO2"])
register_contract!(:io, "FootprintResult", () -> io_footprint(_CAT_IO(), "CO2"); serial_mode=:full)
register_contract!(:io, "IOMultipliers", () -> io_multipliers(_CAT_IO(); kind=:output, closed=false))
register_contract!(:io, "LinkageResult", () -> io_linkages(_CAT_IO()))
register_contract!(:io, "ExtractionResult", () -> hypothetical_extraction(_CAT_IO(), 1))
register_contract!(:io, "PriceModelResult", () -> io_price_model(_CAT_IO(); dva=fill(0.01, length(_CAT_IO().x))))
register_contract!(:io, "ImpactResult", () -> io_impact(_CAT_IO(), [1.0, 0.0]))
register_contract!(:io, "NetworkStatsResult", () -> io_network_stats(_CAT_IO()))
register_contract!(:io, "VerticalSpecialization", () -> vertical_specialization(_CAT_IO()))
register_contract!(:io, "ExportDecomposition", () -> export_decomposition(_CAT_IO()))
register_contract!(:io, "RegionalFootprintResult", () -> io_footprint(_CAT_IO(), "CO2"; by=:region))
register_contract!(:io, "ProductionNetwork", _CAT_IO_NET)
register_contract!(:io, "SDAResult", () -> sda(_CAT_IO(), _CAT_IO()))
register_contract!(:io, "RASResult", () -> begin
    Z = Matrix(_CAT_IO().Z)
    ras(Z, vec(sum(Z; dims=2)), vec(sum(Z; dims=1)))
end)
register_contract!(:io, "BFLocal", _CAT_IO_BFLOC)
register_contract!(:io, "BFElasticities", () -> _CAT_IO_BFLOC().elasticities)
register_contract!(:io, "BFShockCurve", () -> bf_shock_curve(_CAT_IO_NET(), 1; n_points=3))
register_contract!(:io, "BFEquilibrium", () -> bf_equilibrium(_CAT_IO_NET()))
register_contract!(:io, "BFWedgeDecomp", () -> bf_wedge_decomp(_CAT_IO_NET()))
register_contract!(:io, "BFMisallocation", () -> bf_misallocation(_CAT_IO_NET()))
register_contract!(:io, "LeontiefModel", () -> leontief(_CAT_IO()))
register_contract!(:io, "GhoshModel", () -> ghosh(_CAT_IO()))
