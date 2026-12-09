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
using Tables
using Test

const _MEM = MacroEconometricModels

function _subtypes(T::Type)
    out = Type[]
    seen = Set{Module}()
    target = Base.unwrap_unionall(T)
    function _walk(m::Module)
        m in seen && return
        push!(seen, m)
        for nm in names(m; all=true, imported=false)
            isdefined(m, nm) || continue
            v = getfield(m, nm)
            if v isa Module && parentmodule(v) === m && v !== m
                _walk(v)
            elseif v isa Type && v !== T && v !== Union{}
                dt = Base.unwrap_unionall(v)
                dt isa DataType || continue
                if Base.unwrap_unionall(supertype(dt)) === target
                    push!(out, v)
                end
            end
        end
    end
    _walk(_MEM)
    return unique(out)
end

@testset "INFRA-04 (#1011): Full StatsAPI.jl Conformance & Type Hierarchy" begin

    # =========================================================================
    # 1. Abstract Type Hierarchy Reflection Gates
    # =========================================================================
    @testset "Zero untyped models & rehabilitated abstract supertypes" begin
        previously_untyped = (
            _MEM.ARDLModel, _MEM.NARDLModel, _MEM.PMGModel,
            _MEM.SURModel, _MEM.ThreeSLSModel,
            _MEM.BVARPosterior, _MEM.TVPVARPosterior, _MEM.MFVARPosterior,
            _MEM.BayesianFAVARPosterior, _MEM.QuantileFAVAR, _MEM.VBQuantileFAVARPosterior,
            _MEM.EventStudyLP, _MEM.LPDiDResult, _MEM.RDDResult,
            _MEM.LeontiefModel, _MEM.GhoshModel, _MEM.SSJModel,
            _MEM.X13._X13ARIMAModel,
        )
        for MT in previously_untyped
            @test supertype(MT) !== Any
        end

        @test length(_subtypes(AbstractBayesianResult)) >= 6
        @test length(_subtypes(AbstractFrequentistResult)) >= 5
        @test length(_subtypes(AbstractPrior)) >= 4
        @test _MEM.NowcastForecast <: AbstractForecastResult
        @test _MEM.PolicyForecast <: AbstractForecastResult
        @test _MEM.SSJImpulseResponse <: AbstractImpulseResponse
        @test _MEM.OccBinIRF <: AbstractImpulseResponse
        @test _MEM.DSGEVARIRFAudit <: AbstractAnalysisResult
    end

    @testset "AbstractAnalysisResult point_estimate / has_uncertainty / uncertainty_bounds contract" begin
        function _all_concrete_subtypes(T)
            out = Type[]
            for st in _subtypes(T)
                if isconcretetype(st) || st isa UnionAll
                    push!(out, st)
                else
                    append!(out, _all_concrete_subtypes(st))
                end
            end
            return out
        end

        for MT in _all_concrete_subtypes(AbstractAnalysisResult)
            @test any(m -> m.sig != Tuple{typeof(point_estimate), AbstractAnalysisResult},
                      methods(point_estimate, (MT,)))
            @test any(m -> m.sig != Tuple{typeof(has_uncertainty), AbstractAnalysisResult},
                      methods(has_uncertainty, (MT,)))
            @test any(m -> m.sig != Tuple{typeof(uncertainty_bounds), AbstractAnalysisResult},
                      methods(uncertainty_bounds, (MT,)))
        end
    end

    # =========================================================================
    # 2. OrderedLogitModel / OrderedProbitModel Dimension Parity Bugfix
    # =========================================================================
    @testset "OrderedLogitModel & OrderedProbitModel coef/vcov/stderror/confint parity" begin
        rng = Xoshiro(101101)
        n = 400
        X = randn(rng, n, 2)
        latent = X * [0.9, -0.6] .+ randn(rng, n)
        y = [v < -0.5 ? 1 : (v < 0.7 ? 2 : 3) for v in latent]

        for m in (estimate_ologit(y, X; varnames=["x1", "x2"]),
                  estimate_oprobit(y, X; varnames=["x1", "x2"]))
            b = coef(m)
            se = stderror(m)
            V = vcov(m)
            ci = confint(m)
            cn = coefnames(m)
            @test length(b) == 4
            @test length(b) == length(se) == size(V, 1) == size(V, 2) == size(ci, 1) == length(cn) == dof(m)
            @test length(b ./ se) == 4
            @test coef(m; include_thresholds=false) == m.beta
            @test thresholds(m) == m.cutpoints
            @test cn == ["x1", "x2", "cut1", "cut2"]
            @test fitted(m) == predict(m)
            @test nullloglikelihood(m) == m.loglik_null
            @test deviance(m) ≈ -2 * loglikelihood(m)
            @test nulldeviance(m) ≈ -2 * nullloglikelihood(m)
            @test modelmatrix(m) == X
            @test response(m) == m.y
            ct = coeftable(m)
            @test ct isa ModelCoefTable
            @test nrow(DataFrame(ct)) == 4
        end
    end

    # =========================================================================
    # 3. StatsAPI.isfitted on StateSpaceModel & Fitted Models
    # =========================================================================
    @testset "StatsAPI.isfitted namespacing" begin
        rng = Xoshiro(101102)
        spec = StateSpaceModel([1.0;;], [1.0;;], [1.0;;], [0.5;;])
        @test !StatsAPI.isfitted(spec)
        @test !isfitted(spec)

        y = cumsum(randn(rng, 60)) .+ 0.3 .* randn(rng, 60)
        ll = estimate_local_level(y)
        @test StatsAPI.isfitted(ll)
        @test isfitted(ll)
        @test length(fitted(ll)) == length(y)
    end

    # =========================================================================
    # 4. Cross-Pillar StatsAPI Dimension-Parity & Trait Gate
    # =========================================================================
    @testset "Dimension-parity, fitted, coeftable, adjr2, deviance, response/modelmatrix across models" begin
        rng = Xoshiro(101103)
        n = 150
        X = hcat(ones(n), randn(rng, n, 2))
        y = X * [1.0, 0.7, -0.4] .+ randn(rng, n) .* 0.5
        yb = Float64.(rand(rng, n) .< 1 ./ (1 .+ exp.(-(X * [0.2, 0.8, -0.5]))))
        yc = Float64.(floor.(Int, exp.(0.3 .+ 0.4 .* X[:, 2] .+ 0.1 .* randn(rng, n))))
        y_tob = max.(y, 0.0)
        y_ml = map(1:n) do i
            e = -log.(-log.(rand(rng, 3)))
            argmax([e[1], X[i, 2] + e[2], -X[i, 3] + e[3]])
        end

        m_reg = estimate_reg(y, X; varnames=["const", "x1", "x2"], depvar="y")
        m_rob = estimate_robust(y, X; varnames=["const", "x1", "x2"], depvar="y")
        m_log = estimate_logit(yb, X; varnames=["const", "x1", "x2"], depvar="yb")
        m_prb = estimate_probit(yb, X; varnames=["const", "x1", "x2"], depvar="yb")
        m_ml  = estimate_mlogit(y_ml, X; varnames=["const", "x1", "x2"])
        m_poi = estimate_poisson(yc, X; varnames=["const", "x1", "x2"])
        m_nb  = estimate_negbin(yc, X; varnames=["const", "x1", "x2"])
        m_tob = estimate_tobit(y_tob, X; varnames=["const", "x1", "x2"])
        m_qr  = estimate_qreg(y, X, 0.5; varnames=["const", "x1", "x2"])
        m_pen = estimate_ridge(y, X[:, 2:3]; varnames=["x1", "x2"])

        # Panel models
        df_p = DataFrame(
            id=repeat(1:10; inner=15),
            t=repeat(1:15, 10),
            y=y,
            yb=yb,
            x1=X[:, 2],
            x2=X[:, 3],
        )
        pd = xtset(df_p, :id, :t)
        m_xt  = estimate_panel_reg(pd, :y, [:x1, :x2])
        m_xtl = estimate_panel_logit(pd, :yb, [:x1, :x2])
        m_xtp = estimate_panel_probit(pd, :yb, [:x1, :x2])

        # Systems (SUR)
        eq1 = (y, X[:, 1:2], ["c1", "x1"])
        eq2 = (y .+ 0.2 .* randn(rng, n), X[:, [1, 3]], ["c2", "x2"])
        m_sur = estimate_sur([eq1, eq2]; eqnames=["eq1", "eq2"])

        # Time series & multivariate
        Y = randn(rng, 120, 3)
        for t in 2:120
            Y[t, :] .+= 0.35 .* Y[t - 1, :]
        end
        m_var  = estimate_var(Y, 2; varnames=["y1", "y2", "y3"])
        m_bvar = estimate_bvar(Y, 1; n_draws=30, varnames=["y1", "y2", "y3"], rng=rng)
        m_fav  = estimate_favar(randn(rng, 100, 6), Y[1:100, 1:2], 1, 1)
        m_fac  = estimate_factors(randn(rng, 100, 6), 2)
        m_lp   = estimate_lp(Y, 1, 4)
        m_ardl = estimate_ardl(Y[:, 1], Y[:, 2:3]; p=1, q=1)
        m_nardl = estimate_nardl(Y[:, 1], Y[:, 2:3]; p=1, q=1)
        m_ar   = estimate_ar(Y[:, 1], 2)
        m_garch = estimate_garch(Y[:, 1], 1, 1)
        m_coint = estimate_cointreg(cumsum(Y[:, 1]), cumsum(Y[:, 2:3]; dims=1))
        m_th   = estimate_setar(Y[:, 1], 1; d=1)
        m_rdd  = estimate_rdd(y, X[:, 2]; cutoff=0.0)
        m_io   = leontief(load_example(:wiot))

        # Full dimension parity check for models with coef + vcov + stderror + confint
        full_models = (
            m_reg, m_rob, m_log, m_prb, m_ml, m_poi, m_nb, m_tob, m_qr,
            m_xt, m_xtl, m_xtp, m_sur, m_var, m_bvar, m_fav, m_ardl, m_nardl,
            m_garch, m_coint, m_th, m_rdd,
        )
        for m in full_models
            b = coef(m)
            se = stderror(m)
            V = vcov(m)
            ci = confint(m)
            cn = coefnames(m)
            @test length(b) == length(se)
            @test length(b) == size(V, 1) == size(V, 2)
            @test length(b) == size(ci, 1)
            @test size(ci, 2) == 2
            @test length(b) == length(cn)
            @test nobs(m) > 0
            @test StatsAPI.isfitted(m)
            ct = coeftable(m)
            @test ct isa ModelCoefTable
            @test Tables.istable(ct)
            @test nrow(DataFrame(ct)) >= 1
            io = IOBuffer()
            show(io, ct)
            @test !isempty(String(take!(io)))
        end

        # Fitted values across frequentist & regression models
        for m in (m_reg, m_rob, m_log, m_prb, m_ml, m_poi, m_nb, m_tob, m_qr, m_pen,
                  m_xt, m_xtl, m_xtp, m_sur, m_var, m_fav, m_fac, m_lp, m_ardl, m_nardl,
                  m_ar, m_garch, m_coint, m_th)
            @test fitted(m) !== nothing
        end

        # Specific trait checks
        @test adjr2(m_reg) == m_reg.adj_r2
        @test isfinite(adjr2(m_xt))
        @test isfinite(adjr2(m_ardl))
        @test isfinite(adjr2(m_nardl))
        @test length(adjr2(m_var)) == 3

        for m in (m_log, m_prb, m_ml, m_xtl, m_xtp)
            @test nullloglikelihood(m) == m.loglik_null
            @test deviance(m) ≈ -2 * loglikelihood(m)
            @test nulldeviance(m) ≈ -2 * nullloglikelihood(m)
        end

        @test modelmatrix(m_reg) == X
        @test response(m_reg) == y
        @test responsename(m_reg) == "y"
        @test weights(m_reg) === nothing
        @test length(weights(m_rob)) == n
        @test nobs(m_io) == length(m_io.x)
        @test length(coef(m_io)) == length(coefnames(m_io))

        # point_estimate / has_uncertainty / uncertainty_bounds on new AbstractAnalysisResult subtypes
        @test has_uncertainty(m_bvar)
        @test uncertainty_bounds(m_bvar) !== nothing
        @test point_estimate(m_rdd) == coef(m_rdd)
        @test has_uncertainty(m_rdd)
        @test uncertainty_bounds(m_rdd) !== nothing
    end

    # =========================================================================
    # 5. Universal StatsAPI.fit(ModelType, ...) Delegation
    # =========================================================================
    @testset "StatsAPI.fit delegation across model families" begin
        rng = Xoshiro(101104)
        n = 100
        X = hcat(ones(n), randn(rng, n, 2))
        y = X * [1.0, 0.5, -0.3] .+ randn(rng, n) .* 0.4
        yb = Float64.(rand(rng, n) .< 0.5)
        Y = randn(rng, 80, 2)

        @test fit(RegModel, y, X) isa RegModel
        @test fit(LogitModel, yb, X) isa LogitModel
        @test fit(ProbitModel, yb, X) isa ProbitModel
        @test fit(RobustRegModel, y, X) isa RobustRegModel
        @test fit(QuantileRegModel, y, X, 0.5) isa QuantileRegModel
        @test fit(VARModel, Y, 1) isa VARModel
        @test fit(VARModel, TimeSeriesData(Y; varnames=["a", "b"]), 1) isa VARModel
        @test fit(BVARPosterior, Y, 1; n_draws=15, rng=rng) isa BVARPosterior
        @test fit(FactorModel, randn(rng, 80, 5), 2) isa FactorModel
        @test fit(LPModel, Y, 1, 3) isa LPModel
        @test fit(ARDLModel, Y[:, 1], Y[:, 2:2]; p=1, q=1) isa ARDLModel
        @test fit(GARCHModel, Y[:, 1], 1, 1) isa GARCHModel
    end
end
