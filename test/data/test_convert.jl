# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using DataFrames
using Dates
using LinearAlgebra
using MacroEconometricModels
using Random
using Statistics
using StatsAPI
using Test

const _MEM_CV = MacroEconometricModels

const _CONTAINER_TYPENAMES = (
    Base.unwrap_unionall(TimeSeriesData).name,
    Base.unwrap_unionall(CrossSectionData).name,
    Base.unwrap_unionall(PanelData).name,
)

function _is_container_type(p)
    u = Base.unwrap_unionall(p)
    u isa DataType && return u.name in _CONTAINER_TYPENAMES
    u isa Union && return any(_is_container_type, Base.uniontypes(u))
    return false
end

function _collect_convert_fns!(fns::Vector{Symbol}, ex)
    ex isa Expr || return
    if ex.head === :macrocall && length(ex.args) >= 4 &&
       (ex.args[1] == GlobalRef(Core, Symbol("@doc")) || ex.args[1] === Symbol("@doc"))
        _collect_convert_fns!(fns, ex.args[4])
    elseif ex.head === :function || (ex.head === :(=) && ex.args[1] isa Expr &&
            (ex.args[1].head === :call || ex.args[1].head === :where))
        call = ex.args[1]
        while call isa Expr && call.head === :where
            call = call.args[1]
        end
        if call isa Expr && call.head === :call && call.args[1] isa Symbol
            push!(fns, call.args[1])
        end
    elseif ex.head === :for
        for arg in ex.args[1].args
            if arg isa Expr && arg.head === :tuple
                for q in arg.args
                    q isa QuoteNode && q.value isa Symbol && push!(fns, q.value)
                end
            end
        end
    end
end

@testset "Container Conversion & Estimation Dispatch (src/data/convert.jl)" begin

    # =========================================================================
    # 1. to_matrix / to_vector across all containers
    # =========================================================================
    @testset "to_matrix / to_vector" begin
        rng = Xoshiro(7001)
        ts = TimeSeriesData(randn(rng, 100, 3); varnames=["a", "b", "c"])
        @test to_matrix(ts) === ts.data

        ts1 = TimeSeriesData(randn(rng, 50))
        @test to_vector(ts1) isa Vector
        @test to_vector(ts1) == ts1.data[:, 1]
        @test_throws ArgumentError to_vector(ts)

        @test to_vector(ts, 2) == ts.data[:, 2]
        @test_throws BoundsError to_vector(ts, 0)
        @test_throws BoundsError to_vector(ts, 4)

        @test to_vector(ts, "b") == ts.data[:, 2]
        @test_throws ArgumentError to_vector(ts, "nonexistent")

        df_pd = DataFrame(id=repeat(1:2; inner=5), t=repeat(1:5, 2), x=randn(rng, 10))
        pd = xtset(df_pd, :id, :t)
        cs = CrossSectionData(randn(rng, 4, 2))
        @test to_matrix(pd) === pd.data
        @test to_matrix(cs) === cs.data
    end

    # =========================================================================
    # 2. Core TimeSeriesData Dispatches (Multivariate, Univariate, Volatility, VECM)
    # =========================================================================
    @testset "Multivariate, VECM, Univariate & Volatility dispatches" begin
        rng = Xoshiro(7002)
        Y = randn(rng, 120, 3)
        ts = TimeSeriesData(Y; varnames=["y1", "y2", "y3"])

        m_var = estimate_var(ts, 2)
        @test m_var isa VARModel && nobs(m_var) > 0 && size(m_var.B, 1) > 0

        post = estimate_bvar(ts, 2; n_draws=25, seed=7002)
        @test post isa BVARPosterior

        fac = estimate_factors(ts, 2)
        @test fac isa FactorModel

        lp = estimate_lp(ts, 1, 4)
        @test lp isa LPModel

        # Cointegrated system for Johansen & VECM
        coint = dgp_vecm(Xoshiro(7005); T=200).Y
        ts_coint = TimeSeriesData(coint; varnames=["x1", "x2", "x3"])
        @test test_johansen(ts_coint, 2) isa JohansenResult
        @test estimate_vecm(ts_coint, 2; rank=1) isa VECMModel

        # Univariate ARIMA, filters, unit-root tests
        y_ar = dgp_arima(Xoshiro(7003); phi=[0.7], T=300).y
        ts1 = TimeSeriesData(y_ar; varname="gdp")
        @test estimate_ar(ts1, 2) isa ARModel
        @test estimate_ma(ts1, 1; method=:css) isa MAModel
        @test estimate_arma(ts1, 1, 1; method=:css) isa ARMAModel
        @test estimate_arima(ts1, 1, 0, 1; method=:css) isa ARIMAModel

        @test filter_hp(ts1) isa HPFilterResult
        @test filter_hamilton(ts1) isa HamiltonFilterResult
        @test filter_beveridge_nelson(ts1) isa BeveridgeNelsonFilterResult
        @test filter_baxter_king(ts1) isa BaxterKingFilterResult
        @test filter_boosted_hp(ts1) isa BoostedHPFilterResult

        @test test_adf(ts1) isa ADFResult
        @test test_kpss(ts1) isa KPSSResult
        @test test_pp(ts1) isa PPResult
        @test test_za(ts1) isa ZAResult
        @test test_ng_perron(ts1) isa NgPerronResult

        # Volatility
        y_arch = dgp_garch_family(Xoshiro(7004); kind=:arch, omega=0.1, alpha=0.3, beta=0.0, T=500).y
        ts_vol = TimeSeriesData(y_arch; varname="vol")
        @test estimate_arch(ts_vol, 1) isa ARCHModel
        @test estimate_garch(ts_vol) isa GARCHModel
    end

    # =========================================================================
    # 3. INFRA-03 Unified Container Dispatch & Metadata Forwarding
    # =========================================================================
    @testset "Unified container dispatch & CrossSectionData wrappers" begin
        rng = Xoshiro(1016)
        dts = collect(Date(2000, 1, 1):Month(3):Date(2019, 10, 1))
        Y = randn(rng, length(dts), 2)
        ts = TimeSeriesData(Y; varnames=["GDP", "CPI"], dates=dts)
        bv = estimate_bvar(ts, 1; n_draws=20, rng=rng)
        @test bv.varnames == ["GDP", "CPI"]

        ts1 = TimeSeriesData(randn(rng, 120); varname="r", dates=string.(1:120))
        @test test_dfgls(ts1) isa DFGLSResult
        @test test_ljung_box(ts1) isa LjungBoxResult
        @test test_ers(ts1) isa ERSResult
        @test test_jarque_bera(ts) isa NormalityTestResult

        N = 120
        X = randn(rng, N, 2)
        y = 1.0 .+ 0.5 .* X[:, 1] .- 0.3 .* X[:, 2] .+ randn(rng, N) .* 0.5
        y_cnt = Float64.(floor.(Int, exp.(0.2 .+ 0.3 .* X[:, 1] .+ 0.1 .* randn(rng, N))))
        cs = CrossSectionData(hcat(y, y_cnt, X); varnames=["y", "cnt", "x1", "x2"])
        m_q = estimate_qreg(cs, :y, [:x1, :x2], 0.5)
        @test m_q isa QuantileRegModel && m_q.varnames == ["(Intercept)", "x1", "x2"]
        m_p = estimate_poisson(cs, "cnt", ["x1", "x2"])
        @test m_p isa PoissonModel && m_p.depvar == "cnt"
        m_rob = estimate_robust(cs, :y, [:x1, :x2]; intercept=false)
        @test m_rob isa RobustRegModel && m_rob.varnames == ["x1", "x2"]
        m_rdd = estimate_rdd(cs, :y, :x1; cutoff=0.0)
        @test m_rdd isa RDDResult
    end

    # =========================================================================
    # 4. v1.1.0 TimeSeriesData & PanelData Wrappers (QFM, GDFM, SSVARMA, QVAR, RI, DSGE-VAR)
    # =========================================================================
    @testset "v1.1.0 TimeSeriesData & PanelData wrappers" begin
        rng = Xoshiro(11001)
        sim_qf_t = dgp_quantile_factors(Xoshiro(1101); T=70, N=10,
                                        location_factors=1, scale_factors=1, asym_factors=1)
        sim_qfv_p1 = dgp_qfavar(Xoshiro(1103); T=80, N=10, r=1, p=1, n_key=1)
        sim_gdfm = dgp_infinite_gdfm(Xoshiro(1105); T=80, N=10, q=2)
        sim_gdfm_i1 = dgp_infinite_gdfm(Xoshiro(1106); T=80, N=10, q=2, n_permanent=1)
        sim_sv_t = dgp_ssvarma(Xoshiro(1107); T=90, Phi=[0.35 0.0; 0.0 0.30],
                               Theta=zeros(2, 2, 0), C=[1.0 0.2; -0.15 0.9],
                               dist=:student_t, nu=5.0)
        sim_sv_ma = dgp_ssvarma(Xoshiro(1108); T=90, Phi=[0.35 0.0; 0.0 0.30],
                                Theta=[-0.4 0.0; 0.0 0.3], C=[1.0 0.2; -0.15 0.9],
                                dist=:mixture_normal_asym)

        ts_qf = TimeSeriesData(sim_qf_t.X; varnames=["x$(i)" for i in 1:10])
        ts_gdfm = TimeSeriesData(sim_gdfm.X; varnames=["g$(i)" for i in 1:10])
        ts_i1 = TimeSeriesData(sim_gdfm_i1.X; varnames=["c$(i)" for i in 1:10])
        ts_sv = TimeSeriesData(sim_sv_t.Y; varnames=["s1", "s2"])
        ts_sv2 = TimeSeriesData(sim_sv_ma.Y; varnames=["s1", "s2"])
        ts_pan = TimeSeriesData(randn(rng, 90, 6); varnames=["p$(i)" for i in 1:6])

        _MEM_CV._suppress_warnings() do
            qfm_ts = estimate_qfm(ts_qf, 2, 0.25; method=:iqr, cov_type=:asymptotic, max_iter=25, seed=11)
            qfm_auto_ts = estimate_qfm(ts_qf, :auto, 0.5; r_max=3, max_iter=20, seed=11)
            qfm_grid_ts = estimate_qfm(ts_qf, 2, [0.25, 0.50, 0.75]; max_iter=20, seed=11)
            qfm_ic_ts = select_qfm_factors(ts_qf, 3, 0.25; n_starts=1, max_iter=20, warn_boundary=false)
            @test qfm_ts isa QuantileFactorModel
            @test qfm_auto_ts isa QuantileFactorModel
            @test qfm_grid_ts isa QuantileFactorGrid
            @test qfm_ic_ts isa QFMICResult

            @test test_onatski_q(ts_gdfm, 1, 3) isa OnatskiQTestResult
            @test select_gdfm_factors(ts_gdfm; method=:onatski) isa Tuple{Int, <:AbstractVector}
            @test select_gdfm_factors(ts_gdfm, 3; method=:onatski) isa Tuple{Int, <:AbstractVector}
            @test ahn_horenstein(ts_gdfm, 4) isa AhnHorensteinResult
            @test onatski_ed(ts_gdfm, 4) isa OnatskiEDResult

            fhlz_ts = estimate_gdfm_fhlz(ts_gdfm, 2; p_max=2, n_perm=3, bandwidth=3, seed=11)
            i1_ts = estimate_gdfm_i1(ts_i1, 2; n_permanent=1, n_perm=3, p_max=2, irf_horizon=6, seed=11)
            eur_ts = eurocoin_indicator(ts_gdfm, vec(sim_gdfm.X[:, 1]), 2; cutoff=π / 4, r=3)
            tv_ts = estimate_tv_gdfm(ts_gdfm, 2; n_grid=4)
            gdfm_base = estimate_gdfm(ts_gdfm, 2; r=3)
            X_rag_ts = copy(sim_gdfm.X); X_rag_ts[end, 1] = NaN
            nc_ts = nowcast(gdfm_base, TimeSeriesData(X_rag_ts; varnames=ts_gdfm.varnames), 0)
            @test fhlz_ts isa FHLZModel
            @test i1_ts isa CointegratedGDFM
            @test eur_ts isa EurocoinResult
            @test tv_ts isa TimeVaryingGDFM
            @test nc_ts isa GDFMNowcastResult

            lms_ts = estimate_lms_svar(ts_sv, 1; distributions=[:student_t, :student_t],
                                       method=:three_step, n_starts=1, max_iter=40, seed=11)
            ms_ts = select_gmm_moments(ts_sv, 1)
            ll_ts = estimate_lanne_luoto_gmm(ts_sv, 1; n_starts=1, max_iter=40, seed=11)
            ssv_ts = estimate_svarma(ts_sv2, 1, 1; method=:ml, n_starts=1, max_iter=40, seed=11)
            @test lms_ts isa LMSSVARResult
            @test ms_ts isa GMMMomentSelectionResult
            @test ll_ts isa LanneLuotoGMMResult
            @test ssv_ts isa SVARMAModel

            @test test_sufficient_information(lms_ts, ts_pan; r_max=2, p_f=2) isa SufficientInformationTestResult
            @test test_sufficient_information(ts_sv, ts_pan.data; r_max=2, p_f=2) isa SufficientInformationTestResult
            @test test_sufficient_information(ts_sv, ts_pan; r_max=2, p_f=2) isa SufficientInformationTestResult

            gar_ts = growth_at_risk(ts_qf, "x1", 1; r=2, taus=[0.1, 0.5, 0.9], density=:normal, seed=11)
            qv_ts = estimate_qvar(ts_sv, 1, [0.25, 0.75]; cov_type=:asymptotic, seed=11)
            ts_qfv_panel = TimeSeriesData(sim_qfv_p1.X_panel; varnames=["v$(i)" for i in 1:10])
            ts_qfv_key = TimeSeriesData(sim_qfv_p1.Y_key; varnames=["key1"])
            qfv_ts1 = estimate_qfavar(ts_qfv_panel, [1], 1, 1, [0.25, 0.75]; seed=11)
            qfv_ts2 = estimate_qfavar(ts_qfv_panel, ts_qfv_key, 1, 1, [0.25, 0.75]; seed=11)
            @test gar_ts isa GrowthAtRiskResult
            @test qv_ts isa QuantileVARModel
            @test qfv_ts1 isa QuantileFAVAR
            @test qfv_ts2 isa QuantileFAVAR

            # PanelData wrapper & StatsAPI
            N_p, T_p = 10, 15
            df_p = DataFrame(
                id = repeat(1:N_p, inner=T_p),
                t = repeat(1:T_p, outer=N_p),
                y = randn(rng, N_p * T_p),
                w1 = randn(rng, N_p * T_p),
            )
            pd_q = xtset(df_p, :id, :t)
            qpan_pd = estimate_panel_qfm(pd_q, :y, [:w1], 1, 0.5; max_iter=15, seed=11)
            @test qpan_pd isa QuantileFactorPanelModel
            @test coef(qpan_pd) == qpan_pd.beta
            @test StatsAPI.coefnames(qpan_pd) == qpan_pd.varnames
            @test nobs(qpan_pd) == N_p * T_p
            @test !islinear(qpan_pd)
            @test dof(qpan_pd) >= 1

            # RI & DSGE-VAR TimeSeriesData wrappers
            prob_ri = RationalInattentionProblem(0.85, 1.0, 1.0; capacity=0.8)
            sol_ri = solve_ri_kalman(prob_ri)
            sim_ri = simulate(sol_ri, 50; burn=20, seed=11)
            ts_ri = TimeSeriesData(hcat(sim_ri.states, sim_ri.actions); varnames=["x", "a"])
            rie_ts = estimate_ri(prob_ri, ts_ri; method=:mle, estimate_param=:capacity)
            @test rie_ts isa RIEstimationResult

            A_ab = [0.7 0.0; 0.0 0.5]; B_ab = [1.0 0.0; 0.0 1.0]
            C_ab = [1.0 0.3; 0.0 0.8]; D_ab = [1.0 0.1; 0.0 1.0]
            sys_ab = ABCDSystem(A_ab, B_ab, C_ab, D_ab)
            ts_dv = TimeSeriesData(randn(rng, 50, 2); varnames=["y1", "y2"])
            @test isfinite(marginal_likelihood(dsge_var_prior(sys_ab, 1, 1.0, 49), ts_dv))
            @test isfinite(marginal_likelihood(sys_ab, ts_dv, 1, 1.0))
            @test select_dsge_var_lambda(sys_ab, ts_dv, 1; lambda_grid=[0.5, 2.0, Inf]) isa DSGEVARLambdaProfile
            @test estimate_dsge_var(sys_ab, ts_dv, 1; lambda=1.0, n_draws=15, seed=11) isa DSGEVARPosterior
        end
    end

    # =========================================================================
    # 5. NARDL TimeSeriesData Dispatch Regression (no unsupported dates= kwarg)
    # =========================================================================
    @testset "estimate_nardl TimeSeriesData wrappers" begin
        rng = Xoshiro(7099)
        N = 200
        x1 = cumsum(randn(rng, N))
        x2 = cumsum(randn(rng, N))
        dx1 = vcat(0.0, diff(x1))
        x1p = cumsum(max.(dx1, 0.0))
        x1n = cumsum(min.(dx1, 0.0))
        y = zeros(N)
        θp, θn, θ2 = 1.2, -0.6, 0.5
        φ, ψ, σ = 0.4, 0.2, 0.25
        for t in 2:N
            ec = y[t-1] - (θp * x1p[t-1] + θn * x1n[t-1] + θ2 * x2[t-1])
            y[t] = y[t-1] - φ * ec + ψ * dx1[t] + σ * randn(rng)
        end
        dts = [Date(2000, 1, 1) + Month(3 * (t - 1)) for t in 1:N]
        y_ts = TimeSeriesData(y; varname="cpi", dates=dts)
        X_mat = hcat(x1, x2)
        X_ts = TimeSeriesData(X_mat; varnames=["oil", "fx"], dates=dts)

        # Default asymmetric=:all parity (dated TimeSeriesData must not forward dates=)
        m_ref = estimate_nardl(to_vector(y_ts), to_matrix(X_ts); p=1, q=1,
                               xnames=X_ts.varnames, yname=y_ts.varnames[1])
        m_ref_mat = estimate_nardl(to_vector(y_ts), to_matrix(X_ts); p=1, q=1,
                                   yname=y_ts.varnames[1])
        m_ts_ts = estimate_nardl(y_ts, X_ts; p=1, q=1)
        m_ts_mat = estimate_nardl(y_ts, to_matrix(X_ts); p=1, q=1)

        for (m_w, m_r) in ((m_ts_ts, m_ref), (m_ts_mat, m_ref_mat))
            @test m_w isa NARDLModel
            @test coef(m_w) == coef(m_r)
            @test stderror(m_w) == stderror(m_r)
            lr_w, lr_r = long_run(m_w), long_run(m_r)
            @test lr_w.theta == lr_r.theta
            @test lr_w.se == lr_r.se
            @test lr_w.varnames == lr_r.varnames
            mm_w = dynamic_multipliers(m_w, 12; bootstrap=false)
            mm_r = dynamic_multipliers(m_r, 12; bootstrap=false)
            @test mm_w.horizons == mm_r.horizons
            @test mm_w.m_pos == mm_r.m_pos
            @test mm_w.m_neg == mm_r.m_neg
            @test mm_w.m_diff == mm_r.m_diff
            @test mm_w.theta_pos == mm_r.theta_pos
            @test mm_w.theta_neg == mm_r.theta_neg
            @test mm_w.reg_names == mm_r.reg_names
            @test m_w.bounds.k == m_r.bounds.k == 4
            @test m_w.bounds.fstat == m_r.bounds.fstat
            @test m_w.bounds.tstat == m_r.bounds.tstat
        end
        @test coef(m_ts_mat) == coef(m_ref)
        @test stderror(m_ts_mat) == stderror(m_ref)
        @test m_ts_ts.yname == "cpi"
        @test m_ts_ts.xnames == ["oil", "fx"]
        @test m_ts_ts.enames == ["oil_POS", "oil_NEG", "fx_POS", "fx_NEG"]
        @test m_ts_mat.yname == "cpi"
        @test m_ts_mat.xnames == ["x1", "x2"]
        @test m_ts_mat.enames == ["x1_POS", "x1_NEG", "x2_POS", "x2_NEG"]

        # Kwarg forwarding (asymmetric=[1], case=3), DGP recovery, and k-enlargement
        m_a1 = estimate_nardl(y_ts, X_ts; asymmetric=[1], p=1, q=1, case=3)
        m_a1_ref = estimate_nardl(to_vector(y_ts), to_matrix(X_ts); asymmetric=[1], p=1, q=1,
                                  case=3, xnames=X_ts.varnames, yname=y_ts.varnames[1])
        @test coef(m_a1) == coef(m_a1_ref)
        @test stderror(m_a1) == stderror(m_a1_ref)
        @test m_a1.k_orig == 2 && m_a1.k == 3 && m_a1.bounds.k == 3
        @test m_a1.enames == ["oil_POS", "oil_NEG", "fx"]
        lr_a1 = long_run(m_a1)
        @test isapprox(lr_a1.theta[1], θp; atol=0.10)
        @test isapprox(lr_a1.theta[2], θn; atol=0.10)
        @test isapprox(lr_a1.theta[3], θ2; atol=0.10)
        st_a1 = test_symmetry(m_a1)
        st_a1_ref = test_symmetry(m_a1_ref)
        @test st_a1.lr_stat == st_a1_ref.lr_stat
        @test st_a1.sr_stat == st_a1_ref.sr_stat
        @test st_a1.lr_p_chi2[1] < 0.01

        # Multiplier fixed-point convergence and y-scale equivariance
        mm_long = dynamic_multipliers(m_a1, 60; bootstrap=false)
        @test isapprox(mm_long.m_pos[1, end], lr_a1.theta[1]; atol=1e-6)
        @test isapprox(mm_long.m_neg[1, end], lr_a1.theta[2]; atol=1e-6)
        y_ts_100 = TimeSeriesData(100.0 .* y; varname="cpi", dates=dts)
        m_100 = estimate_nardl(y_ts_100, X_ts; asymmetric=[1], p=1, q=1, case=3)
        @test isapprox(long_run(m_100).theta, 100.0 .* lr_a1.theta; rtol=1e-9)
        @test isapprox(long_run(m_100).se, 100.0 .* lr_a1.se; rtol=1e-9)
        @test isapprox(dynamic_multipliers(m_100, 12; bootstrap=false).m_pos,
                       100.0 .* dynamic_multipliers(m_a1, 12; bootstrap=false).m_pos; rtol=1e-9)
        @test isapprox(m_100.bounds.fstat, m_a1.bounds.fstat; rtol=1e-8)
        @test isapprox(m_100.bounds.tstat, m_a1.bounds.tstat; rtol=1e-8)
        st_100 = test_symmetry(m_100)
        @test isapprox(st_100.lr_stat, st_a1.lr_stat; rtol=1e-8)
        @test isapprox(st_100.sr_stat, st_a1.sr_stat; rtol=1e-8)

        # Boundary / validation errors propagate cleanly
        y_bad = TimeSeriesData(randn(rng, N, 2); varnames=["a", "b"], dates=dts)
        @test_throws ArgumentError estimate_nardl(y_bad, X_ts; p=1, q=1)
        @test_throws ArgumentError estimate_nardl(y_ts, X_ts; asymmetric=Int[], p=1, q=1)
    end

    # =========================================================================
    # 6. Programmatic Reflection Gate: Every Exported Wrapper in src/data/convert.jl
    # =========================================================================
    @testset "Reflection gate: every exported convert.jl wrapper accepts a data container" begin
        convert_path = joinpath(pkgdir(_MEM_CV), "src", "data", "convert.jl")
        @test isfile(convert_path)
        expr = Meta.parseall(read(convert_path, String))
        fns = Symbol[]
        for ex in expr.args
            _collect_convert_fns!(fns, ex)
        end
        exported = Set(names(_MEM_CV; all=false))
        wrapper_fns = sort!(unique!(filter(f -> f in exported && !startswith(string(f), "_"), fns)))
        @test length(wrapper_fns) >= 150

        missing_container = Symbol[]
        for f in wrapper_fns
            fn = getfield(_MEM_CV, f)
            has_container = any(methods(fn)) do m
                ps = Base.unwrap_unionall(m.sig).parameters[2:end]
                any(_is_container_type, ps)
            end
            has_container || push!(missing_container, f)
        end
        @test isempty(missing_container)
    end
end
