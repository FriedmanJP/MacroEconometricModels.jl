# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using DataFrames
using Dates
using DelimitedFiles
using LinearAlgebra
using MacroEconometricModels
using Random
using StatsAPI
using Tables
using Test

# Tiny staggered panel for direct DiD-result construction (no estimation).
function _tidy_minipanel()
    rng = Xoshiro(7)
    n_units, n_periods = 12, 10
    treat_times = vcat(fill(4, 4), fill(7, 4), zeros(Int, 4))
    N_obs = n_units * n_periods
    data = Matrix{Float64}(undef, N_obs, 2)
    group_id = Vector{Int}(undef, N_obs)
    time_id = Vector{Int}(undef, N_obs)
    row = 1
    for i in 1:n_units, t in 1:n_periods
        data[row, 1] = randn(rng) + (treat_times[i] > 0 && t >= treat_times[i] ? 2.0 : 0.0)
        data[row, 2] = Float64(treat_times[i])
        group_id[row] = i
        time_id[row] = t
        row += 1
    end
    return PanelData{Float64}(data, ["outcome", "treat_time"], Quarterly, [1, 1],
        group_id, time_id, nothing, ["unit_$i" for i in 1:n_units],
        n_units, 2, N_obs, true, ["tiny"], Dict{String,String}(), Symbol[])
end

@testset "Tables.jl integration (T247/#346)" begin

    # ── Coefficient-bearing models: DataFrame(result) ───────────────────────────
    @testset "DataFrame(RegModel) matches report inputs" begin
        rng = Xoshiro(11)
        X = randn(rng, 90, 3); y = X * [1.0, -0.5, 0.3] .+ randn(rng, 90)
        m = estimate_reg(y, X)
        df = DataFrame(m)
        @test names(df) ==
            ["term", "estimate", "std_error", "stat", "p_value", "ci_lower", "ci_upper"]
        @test nrow(df) == length(coef(m))
        @test df.estimate ≈ coef(m)
        @test df.std_error ≈ stderror(m)
        @test df.stat ≈ coef(m) ./ stderror(m)
        @test all(df.ci_lower .< df.ci_upper)
        # Tables source protocol.
        @test Tables.istable(m)
        @test Tables.columnaccess(typeof(m))
        @test Set(Tables.columnnames(Tables.columns(m))) ==
              Set([:term, :estimate, :std_error, :stat, :p_value, :ci_lower, :ci_upper])
        @test Tables.schema(m) !== nothing
    end

    @testset "DataFrame(LogitModel/ProbitModel)" begin
        rng = Xoshiro(12)
        X = randn(rng, 150, 2); z = X * [0.8, -0.6]
        y = Float64.(rand(rng, 150) .< 1 ./ (1 .+ exp.(-z)))
        lm = estimate_logit(y, X)
        dl = DataFrame(lm)
        @test dl.estimate ≈ coef(lm)
        @test dl.std_error ≈ stderror(lm)
        pm = estimate_probit(y, X)
        @test DataFrame(pm).estimate ≈ coef(pm)
    end

    @testset "DataFrame(MarginalEffects) drops non-finite rows" begin
        rng = Xoshiro(13)
        X = randn(rng, 150, 2); z = X * [0.8, -0.6]
        y = Float64.(rand(rng, 150) .< 1 ./ (1 .+ exp.(-z)))
        me = marginal_effects(estimate_logit(y, X))
        dme = DataFrame(me)
        keep = findall(isfinite, me.effects)
        @test nrow(dme) == length(keep)
        @test dme.estimate ≈ me.effects[keep]
        @test dme.p_value ≈ me.p_values[keep]
        @test dme.ci_lower ≈ me.ci_lower[keep]
    end

    @testset "DataFrame(OrderedModel) — two blocks" begin
        rng = Xoshiro(14)
        n = 300; X = randn(rng, n, 2); latent = X * [1.0, -0.8] .+ randn(rng, n)
        y = map(latent) do v
            if v < -0.7
                return 1
            elseif v < 0.7
                return 2
            else
                return 3
            end
        end
        om = estimate_ologit(y, X)
        d = DataFrame(om)
        @test "block" in names(d)
        @test Set(d.block) == Set(["coef", "cutpoint"])
        @test count(==("coef"), d.block) == length(om.beta)
        @test count(==("cutpoint"), d.block) == length(om.cutpoints)
        @test d.estimate ≈ vcat(om.beta, om.cutpoints)
    end

    @testset "DataFrame(MultinomialLogitModel) — per-alternative blocks" begin
        rng = Xoshiro(15)
        n = 400; X = randn(rng, n, 2)
        # 3-category DGP.
        u2 = X * [1.0, 0.0]; u3 = X * [0.0, 1.0]
        y = map(1:n) do i
            e = -log.(-log.(rand(rng, 3)))
            argmax([0.0 + e[1], u2[i] + e[2], u3[i] + e[3]])
        end
        ml = estimate_mlogit(y, X)
        d = DataFrame(ml)
        @test "alternative" in names(d)
        @test nrow(d) == length(ml.varnames) * size(ml.beta, 2)
        @test length(unique(d.alternative)) == size(ml.beta, 2)
        @test d.estimate ≈ vec(ml.beta)
    end

    @testset "DataFrame(VARModel) — one row per (equation, term)" begin
        rng = Xoshiro(16)
        Y = randn(rng, 120, 2); vm = estimate_var(Y, 2)
        d = DataFrame(vm)
        @test "equation" in names(d)
        @test Set(d.equation) == Set(vm.varnames)
        @test nrow(d) == length(vm.varnames) * (1 + 2 * 2)  # (intercept + n*p) per eq
        # First equation's estimates equal B[:,1].
        d1 = d[d.equation .== vm.varnames[1], :]
        @test d1.estimate ≈ vm.B[:, 1]
    end

    # ── long_table for array-valued results ─────────────────────────────────────
    @testset "long_table(ImpulseResponse)" begin
        rng = Xoshiro(17)
        vm = estimate_var(randn(rng, 120, 3), 2)
        ir = irf(vm, 10; method=:cholesky)
        lt = long_table(ir)
        @test names(lt) == ["horizon", "variable", "shock", "value", "lower", "upper"]
        @test nrow(lt) == 10 * 3 * 3
        @test Set(lt.horizon) == Set(0:9)
        # Bands present when ci_type != :none, else missing.
        if ir.ci_type == :none
            @test all(ismissing, lt.lower)
        end
    end

    @testset "long_table(FEVD) and forecast" begin
        rng = Xoshiro(18)
        vm = estimate_var(randn(rng, 120, 2), 2)
        lf = long_table(fevd(vm, 8))
        @test names(lf) == ["horizon", "variable", "shock", "value"]
        @test nrow(lf) == 8 * 2 * 2
        @test all(0 .<= lf.value .<= 1 .+ 1e-8)
        lfc = long_table(forecast(vm, 6))
        @test names(lfc) == ["horizon", "variable", "value", "lower", "upper"]
        @test nrow(lfc) == 6 * 2
    end

    @testset "long_table(LPImpulseResponse) — direct construction" begin
        vals = reshape(collect(1.0:12.0), 6, 2)
        lpir = MacroEconometricModels.LPImpulseResponse{Float64}(
            vals, vals .- 1, vals .+ 1,
            fill(0.5, 6, 2), 5, ["y1", "y2"], "shock", :hac, 0.95)
        lt = long_table(lpir)
        @test names(lt) == ["horizon", "variable", "shock", "value", "se", "lower", "upper"]
        @test nrow(lt) == 6 * 2
        @test Set(lt.horizon) == Set(0:5)  # LP horizons are 0-based (impact included)
        @test all(lt.shock .== "shock")
    end

    @testset "long_table(HistoricalDecomposition) (#862)" begin
        rng = Xoshiro(21)
        vm = estimate_var(randn(rng, 60, 2), 1)
        hd = historical_decomposition(vm, 20; method=:cholesky)
        lt = long_table(hd)
        @test names(lt) == ["time", "variable", "shock", "value"]
        @test nrow(lt) == hd.T_eff * 2 * 2
        @test Set(lt.time) == Set(1:hd.T_eff)
        @test lt.value[1] ≈ hd.contributions[1, 1, 1]
        @test lt.value[end] ≈ hd.contributions[end, end, end]
        # write_csv routes HD through long_table.
        path = tempname() * ".csv"
        write_csv(hd, path)
        raw, hdr = readdlm(path, ','; header=true)
        @test vec(hdr) == ["time", "variable", "shock", "value"]

        # Bayesian: point estimate plus outer-quantile interval.
        MEM = MacroEconometricModels
        pe = reshape(collect(1.0:24.0), 4, 3, 2)
        q = cat(pe .- 1, pe, pe .+ 1; dims=4)
        bhd = MEM.BayesianHistoricalDecomposition{Float64}(
            q, pe, zeros(4, 3, 3), zeros(4, 3), zeros(4, 2), zeros(4, 3),
            4, ["y1", "y2", "y3"], ["e1", "e2"], [0.16, 0.5, 0.84], :cholesky, 0, 0, 0)
        blt = long_table(bhd)
        @test names(blt) == ["time", "variable", "shock", "value", "lower", "upper"]
        @test nrow(blt) == 4 * 3 * 2
        @test blt.value ≈ vec([pe[t, v, s] for t in 1:4 for v in 1:3 for s in 1:2])
        @test blt.lower ≈ blt.value .- 1
        @test blt.upper ≈ blt.value .+ 1
    end

    @testset "long_table(BayesianFEVD) (#864)" begin
        MEM = MacroEconometricModels
        pe = reshape(collect(1.0:24.0) ./ 100, 2, 2, 6)
        q = cat(pe .- 0.01, pe, pe .+ 0.01; dims=4)
        bf = MEM.BayesianFEVD{Float64}(
            q, pe, 6, ["y1", "y2"], ["e1", "e2"], [0.16, 0.5, 0.84], 0, 0, 0)
        lt = long_table(bf)
        @test names(lt) == ["horizon", "variable", "shock", "value", "lower", "upper"]
        @test nrow(lt) == 6 * 2 * 2
        # Same (horizon, variable, shock) keys as long_table(::FEVD).
        fevd_keys = Set(zip(lt.horizon, lt.variable, lt.shock))
        @test fevd_keys == Set((h, "y$v", "e$s") for h in 1:6 for v in 1:2 for s in 1:2)
        @test lt.value ≈ vec([pe[v, s, h] for h in 1:6 for v in 1:2 for s in 1:2])
        @test lt.lower ≈ lt.value .- 0.01
        @test lt.upper ≈ lt.value .+ 0.01
    end

    @testset "long_table(LPFEVD) (#865)" begin
        MEM = MacroEconometricModels
        raw = fill(0.25, 2, 2, 5)
        bc = reshape(collect(1.0:20.0) ./ 100, 2, 2, 5)
        se = fill(0.05, 2, 2, 5)
        lp = MEM.LPFEVD{Float64}(raw, bc, se, bc .- 0.1, bc .+ 0.1,
                                 :r2, 5, 200, 0.95, true, ["y1", "y2"], ["e1", "e2"],
                                 200, 200, 0)
        lt = long_table(lp)
        @test names(lt) == ["horizon", "variable", "shock", "value", "se", "lower", "upper"]
        @test nrow(lt) == 5 * 2 * 2
        @test Set(lt.horizon) == Set(1:5)
        # Headline value is the bias-corrected estimate, not raw proportions.
        @test lt.value ≈ vec([bc[v, s, h] for h in 1:5 for v in 1:2 for s in 1:2])
        @test all(lt.se .≈ 0.05)
        @test lt.lower ≈ lt.value .- 0.1
        @test lt.upper ≈ lt.value .+ 0.1
    end

    @testset "long_table(MIDASForecast) labels the direct horizon (#867)" begin
        MEM = MacroEconometricModels
        f = MEM.MIDASForecast{Float64}([1.5], [1.2], [1.8], [0.15], 4, 0.95)
        lt = long_table(f)
        @test names(lt) == ["horizon", "variable", "value", "se", "lower", "upper"]
        @test nrow(lt) == 1
        @test lt.horizon == [4]                    # NOT 1 (the pre-#867 mislabel)
        @test lt.value == [1.5]
        @test lt.se == [0.15]
        @test (lt.lower, lt.upper) == ([1.2], [1.8])
    end

    # ── TIDY coefficient families (v1.0.2, #853 series) ─────────────────────────
    @testset "DataFrame(PoissonModel/NegBinModel) (#854)" begin
        csv_path = joinpath((isdefined(Main, :TEST_ROOT) ? Main.TEST_ROOT : let d = @__DIR__; while !isfile(joinpath(d, "runtests.jl")) && dirname(d) != d; d = dirname(d); end; d; end), "regression", "linear", "data", "count_oracle.csv")
        d = readdlm(csv_path, ',', Float64)
        X = hcat(ones(size(d, 1)), d[:, 4], d[:, 5])
        VN = ["const", "x1", "x2"]
        mp = estimate_poisson(d[:, 1], X; varnames=VN)
        df = DataFrame(mp)
        @test names(df) ==
            ["term", "estimate", "std_error", "stat", "p_value", "ci_lower", "ci_upper"]
        @test df.estimate ≈ coef(mp)
        @test df.std_error ≈ stderror(mp)
        mn = estimate_negbin(d[:, 2], X; varnames=VN)
        dn = DataFrame(mn)
        @test names(dn) == [
            "block", "term", "estimate", "std_error",
            "stat", "p_value", "ci_lower", "ci_upper",
        ]
        @test dn.block == ["coef", "coef", "coef", "dispersion"]
        @test dn.term[end] == "alpha"
        @test dn.estimate[end] ≈ mn.alpha
        @test dn.std_error[end] ≈ mn.alpha_se
    end

    @testset "DataFrame(QuantileRegModel) (#855)" begin
        rng = Xoshiro(22)
        X = hcat(ones(200), randn(rng, 200, 2))
        y = X * [1.0, 0.5, -0.3] .+ randn(rng, 200)
        m = estimate_qreg(y, X, [0.25, 0.5, 0.75]; varnames=["const", "x1", "x2"])
        df = DataFrame(m)
        @test names(df) == [
            "tau", "term", "estimate", "std_error",
            "stat", "p_value", "ci_lower", "ci_upper",
        ]
        @test nrow(df) == 9
        @test df.tau == repeat([0.25, 0.5, 0.75]; inner=3)
        @test df.estimate ≈ vec(m.beta)
        @test df.std_error ≈ vec(m.stderr)
        d05 = df[df.tau .== 0.5, :]
        @test d05.term == ["const", "x1", "x2"]
    end

    @testset "DataFrame(RDDResult) (#855)" begin
        rng = Xoshiro(23)
        running = randn(rng, 600)
        y = 0.5 .* running .+ 2.0 .* (running .>= 0) .+ randn(rng, 600)
        r = estimate_rdd(y, running; cutoff=0.0)
        df = DataFrame(r)
        @test names(df) == [
            "term", "estimate", "std_error", "stat",
            "p_value", "ci_lower", "ci_upper", "h", "b",
        ]
        @test df.term == ["Conventional", "Robust (bias-corrected)"]
        @test df.estimate ≈ [r.tau_conventional, r.tau_bias_corrected]
        @test df.std_error ≈ [r.se_conventional, r.se_robust]
        @test df.h == fill(r.h, 2) && df.b == fill(r.b, 2)
    end

    @testset "DataFrame(SURModel/ThreeSLSModel) (#856)" begin
        PD = load_example(:grunfeld)
        GE = group_data(PD, "General Electric")
        WH = group_data(PD, "Westinghouse")
        T = 20
        y1 = GE.data[:, 1]; X1 = hcat(ones(T), GE.data[:, 2], GE.data[:, 3])
        y2 = WH.data[:, 1]; X2 = hcat(ones(T), WH.data[:, 2], WH.data[:, 3])
        VN = ["const", "value", "capital"]
        eqs = [(y1, X1, VN), (y2, X2, VN)]
        ms = estimate_sur(eqs)
        ds = DataFrame(ms)
        @test names(ds) == ["equation", "term", "estimate", "std_error", "stat", "p_value",
            "ci_lower", "ci_upper", "nobs", "mcelroy_r2", "det_sigma", "loglik"]
        @test ds.equation == repeat(ms.eqnames; inner=3)
        @test ds[ds.equation .== ms.eqnames[1], :estimate] ≈ ms.betas[1]
        @test ds[ds.equation .== ms.eqnames[2], :estimate] ≈ ms.betas[2]
        @test all(ds.mcelroy_r2 .≈ ms.mcelroy_r2)
        @test all(ds.loglik .≈ ms.loglik)
        Z = hcat(ones(T), GE.data[:, 3], WH.data[:, 3])
        m3 = estimate_3sls(eqs, Z; eqnames=["GE", "Westinghouse"])
        d3 = DataFrame(m3)
        @test "n_instruments" in names(d3)
        @test d3[d3.equation .== "GE", :estimate] ≈ m3.betas[1]
        @test d3[d3.equation .== "Westinghouse", :estimate] ≈ m3.betas[2]
        @test all(d3.n_instruments .== 3)
    end

    @testset "DataFrame(EventStudyLP/LPDiDResult/BaconDecomposition) (#866)" begin
        MEM = MacroEconometricModels
        pd = _tidy_minipanel()
        et = [-2, -1, 0, 1, 2]
        co = [0.1, 0.0, 1.0, 1.8, 2.2]
        se = fill(0.3, 5)
        eslp = MEM.EventStudyLP{Float64}(co, se, co .- 0.6, co .+ 0.6, et, -1,
            Matrix{Float64}[], Matrix{Float64}[], Matrix{Float64}[], Int[],
            "outcome", "treat_time", 120, 12, 1, 2, 2, false, :unit, 0.95, pd)
        de = DataFrame(eslp)
        @test names(de) == [
            "event_time", "term", "estimate", "std_error",
            "stat", "p_value", "ci_lower", "ci_upper",
        ]
        @test de.event_time == et
        @test de.term == ["h=$e" for e in et]
        @test de.estimate ≈ co
        @test de.ci_lower ≈ co .- 0.6
        lpd = MEM.LPDiDResult{Float64}(co, se, co .- 0.6, co .+ 0.6, et, -1, fill(100, 5),
            (coef=1.9, se=0.2, ci_lower=1.5, ci_upper=2.3, nobs=300),
            (coef=0.05, se=0.15, ci_lower=-0.25, ci_upper=0.35, nobs=200),
            Matrix{Float64}[], "outcome", "treat_time", 1200, 12, :absorbing, nothing,
            false, false, 1, 0, 2, 2, :unit, 0.95, pd)
        dl = DataFrame(lpd)
        @test dl.block == vcat(fill("dynamic", 5), fill("pooled", 2))
        @test dl.term[6:7] == ["Pre-pooled", "Post-pooled"]
        @test ismissing(dl.event_time[6]) && ismissing(dl.event_time[7])
        @test collect(skipmissing(dl.event_time)) == et
        @test dl.estimate[6:7] ≈ [0.05, 1.9]
        bd = MEM.BaconDecomposition{Float64}([2.0, 1.5, 2.2], [0.5, 0.2, 0.3],
            [:earlier_vs_later, :later_vs_earlier, :treated_vs_untreated],
            [5, 8, 5], [8, 5, 0], 2.0)
        db = DataFrame(bd)
        @test names(db) == ["type", "cohort_i", "cohort_j", "estimate", "weight"]
        @test db.weight ≈ [0.5, 0.2, 0.3]
        @test db.cohort_j == [8, 5, 0]
        @test db.type[3] == "treated_vs_untreated"
    end

    @testset "Tables form for per-category marginal effects (#863)" begin
        MEM = MacroEconometricModels
        rng = Xoshiro(24)
        # Multinomial DGP: K=3 (const + 2), J=3.
        n = 400
        beta_true = [0.5 -0.3; 1.0 -0.5; -0.5 0.8]
        X = [ones(n) randn(rng, n, 2)]
        V = X * beta_true
        y = Vector{Int}(undef, n)
        for i in 1:n
            w = [1.0, exp(V[i, 1]), exp(V[i, 2])]
            p = w ./ sum(w)
            u, cum = rand(rng), 0.0
            y[i] = 3
            for j in 1:3
                cum += p[j]
                if u < cum
                    y[i] = j
                    break
                end
            end
        end
        m = estimate_mlogit(y, X; varnames=["const", "x1", "x2"])
        me = marginal_effects(m)
        @test me isa MEM.MultinomialMarginalEffects
        df = DataFrame(me)
        @test names(df) == [
            "variable", "category", "estimate", "std_error",
            "stat", "p_value", "ci_lower", "ci_upper",
        ]
        @test nrow(df) == length(me.varnames) * (length(me.categories) - 1)
        @test Set(df.category) == Set(me.categories[2:end])     # base skipped
        @test df.estimate[1] ≈ me.effects[1, 2]
        # Ordered DGP: same long shape via long_table on the returned NamedTuple.
        Xo = randn(rng, 400, 2)
        xb = Xo * [1.0, -0.5]
        cuts = [0.0, 1.5]
        yo = Vector{Int}(undef, 400)
        for i in 1:400
            u = rand(rng)
            if u < 1 / (1 + exp(-(cuts[1] - xb[i])))
                yo[i] = 1
            elseif u < 1 / (1 + exp(-(cuts[2] - xb[i])))
                yo[i] = 2
            else
                yo[i] = 3
            end
        end
        mo = estimate_ologit(yo, Xo; varnames=["x1", "x2"])
        nto = marginal_effects(mo)
        lt = long_table(nto)
        @test names(lt) == [
            "variable", "category", "estimate", "std_error",
            "stat", "p_value", "ci_lower", "ci_upper",
        ]
        @test nrow(lt) == 2 * 3                                  # all J kept
        @test lt.estimate[1] ≈ nto.effects[1, 1]
        @test lt.std_error[1] ≈ nto.se[1, 1]
    end

    @testset "DataFrame(ForecastEvaluation/ForecastCombination) (#857)" begin
        rng = Xoshiro(25)
        T = 100
        actual = cumsum(randn(rng, T))
        f1 = actual .+ randn(rng, T)
        f2 = actual .+ 2 .* randn(rng, T)
        ev = forecast_evaluate(actual, hcat(f1, f2); model_names=["AR", "RW"])
        df = DataFrame(ev)
        @test names(df) == ["model", "ME", "MAE", "RMSE", "MAPE", "sMAPE", "MASE",
            "U1", "U2", "theil_bias", "theil_variance", "theil_covariance", "n"]
        @test df.model == ["AR", "RW"]
        @test df.n == [T, T]
        @test df.ME ≈ ev.values[:, 1]
        @test df.U2 ≈ ev.values[:, 8]
        @test df.theil_bias .+ df.theil_variance .+ df.theil_covariance ≈ ones(2)
        c = combine_forecasts(actual, hcat(f1, f2); method=:equal, model_names=["AR", "RW"])
        dc = DataFrame(c)
        @test names(dc) == ["model", "weight", "mse", "method"]
        @test dc.weight ≈ [0.5, 0.5]
        @test dc.method == ["equal", "equal"]
        @test dc.mse ≈ c.mse
    end

    @testset "DataFrame(policy counterfactuals) (#858)" begin
        MEM = MacroEconometricModels
        pc = MEM.PolicyCounterfactual{Float64}([:y], [:r],
            [[1.0, 2.0, 3.0]], [[0.1, 0.2, 0.3]], [[1.1, 2.1, 3.1]], [[0.15, 0.25, 0.35]],
            [hcat([1.0, 2.0, 3.0], [1.2, 2.2, 3.2])], nothing,
            [0.5], ["mp"], zeros(3), 0.01, nothing, true, "taylor", 3,
            [0.16, 0.84], 100, 0, NaN, NaN, NaN)
        dp = DataFrame(pc)
        @test names(dp) == [
            "period", "variable", "role", "baseline",
            "counterfactual", "lower", "upper",
        ]
        @test nrow(dp) == 6
        @test dp[dp.role .== "outcome", :variable] == fill("y", 3)
        @test dp[dp.role .== "outcome", :counterfactual] ≈ [1.1, 2.1, 3.1]
        @test dp[dp.role .== "outcome", :lower] ≈ [1.0, 2.0, 3.0]
        @test all(ismissing, dp[dp.role .== "instrument", :lower])
        cm = MEM.CounterfactualMoments{Float64}([:y, :r],
            [1.0 0.2; 0.2 1.0], [0.8 0.1; 0.1 0.9], [1.0, 1.0], [0.9, 0.95],
            [1.0 0.2; 0.2 1.0], [1.0 0.1; 0.1 1.0], nothing, zeros(4, 2, 2),
            "rule", 4, 0.001, nothing)
        dm = DataFrame(cm)
        @test names(dm) ==
            ["variable_i", "variable_j", "cov_base", "cov_cf", "corr_base", "corr_cf"]
        @test nrow(dm) == 4
        @test dm.cov_cf[2] ≈ 0.1
        @test dm[(dm.variable_i .== "y") .& (dm.variable_j .== "y"), :corr_base] == [1.0]
        ch = MEM.CounterfactualHistory{Float64}(["t1", "t2"], [:y, :r],
            [1.0 2.0; 3.0 4.0], [1.1 2.1; 3.1 4.1],
            cat([1.1 2.1; 3.1 4.1] .- 0.1, [1.1 2.1; 3.1 4.1] .+ 0.1; dims=3),
            reshape([0.1, 0.2], 1, 2), [0.01, 0.02], "rule", 4,
            [0.16, 0.84], 50, 1)
        dh = DataFrame(ch)
        @test names(dh) == [
            "date", "variable", "realized", "counterfactual",
            "cf_lower", "cf_upper", "rel_residual",
        ]
        @test nrow(dh) == 4
        @test dh[dh.date .== "t2", :rel_residual] == [0.02, 0.02]
        @test dh.cf_upper ≈ dh.counterfactual .+ 0.1
        bp = MEM.BaselinePath{Float64}([:y], [:r], [[1.0, 2.0]], [[0.1, 0.2]],
            nothing, nothing, 2, "base")
        @test names(DataFrame(bp)) == ["period", "variable", "role", "value"]
        @test nrow(DataFrame(bp)) == 4
        pf = MEM.PolicyForecast{Float64}(
            [:y, :r], [[1.0, 2.0], [3.0, 4.0]], nothing, 2, "2021Q2")
        dpf = DataFrame(pf)
        @test nrow(dpf) == 4
        @test dpf[dpf.variable .== "r", :value] ≈ [3.0, 4.0]
        sq = MEM.OPPSequence{Float64}(["t1", "t2"], reshape([1.0, 2.0], 1, 2),
            reshape([1.0, 2.0], 1, 2), reshape([0.1, 0.2], 1, 2),
            reshape([0.0, 0.0], 1, 2), reshape([0.0, 0.1], 1, 2),
            nothing, nothing, ["mp"], "quad")
        dsq = DataFrame(sq)
        @test names(dsq) == ["date", "shock", "delta", "delta_tc", "news", "pref", "aging"]
        @test dsq.delta ≈ [1.0, 2.0]
        fs = MEM.ForecastSufficiency{Float64}([:y, :r], [1.1 1.2; 1.0 1.1; 1.0 1.0],
            [1.05, 1.02], true, 3)
        dfs = DataFrame(fs)
        @test nrow(dfs) == 6
        @test dfs[dfs.observable .== "r", :one_step_ratio] ≈ fill(1.02, 3)
    end

    @testset "DataFrame(input-output results) (#859)" begin
        io = load_example(:wiot)
        lm = leontief(io)
        dl = DataFrame(lm)
        @test names(dl) == ["sector_i", "sector_j", "A", "L"]
        n = length(lm.x)
        @test nrow(dl) == n * n
        sel_12 = (dl.sector_i .== io.sectors[1]) .& (dl.sector_j .== io.sectors[2])
        @test dl[sel_12, :L] ≈ [lm.L[1, 2]]
        gm = ghosh(io)
        dg = DataFrame(gm)
        @test names(dg) == ["sector_i", "sector_j", "B", "G"]
        @test dg.G ≈ vec([gm.G[i, j] for i in 1:n for j in 1:n])
        lr = io_linkages(io)
        dlink = DataFrame(lr)
        @test names(dlink) ==
            ["sector", "backward", "forward", "Ui", "Uj", "classification"]
        @test dlink.sector == io.sectors
        @test dlink.backward ≈ lr.backward
        mu = io_multipliers(io)
        dmu = DataFrame(mu)
        @test dmu.value ≈ mu.values
        @test dmu.kind == fill("output", n) && dmu.type == fill("open", n)
        fp = io_footprint(io, "CO2")
        dfp = DataFrame(fp)
        @test names(dfp) == ["stressor", "sector", "value", "total"]
        @test dfp.total ≈ repeat([sum(fp.total[i, :]) for i in 1:size(fp.total, 1)];
            inner=size(fp.by_sector, 2))
        io1 = IOData(io.Z .* 1.1, io.Y .* 1.1, io.va .* 1.1; sectors=io.sectors,
            regions=io.regions, fd_cats=io.fd_cats, va_cats=io.va_cats)
        sd = sda(io, io1)
        dsd = DataFrame(sd)
        @test "factor" in names(dsd) && "effect" in names(dsd)
        @test Set(dsd.factor) == Set(string.(keys(sd.effects)))
        f1 = first(sd.factors)
        @test dsd[dsd.factor .== string(f1), :effect] ≈ sd.effects[f1]
        # Regional footprint on a two-region toy.
        Z2 = [100.0 50.0; 0.0 50.0]
        Y2 = [30.0 20.0; 70.0 80.0]
        va2 = reshape([100.0, 100.0], 1, 2)
        io2 = IOData(Z2, Y2, va2; sectors=["USA_e", "CHN_e"], regions=["USA", "CHN"],
            fd_cats=["USA_fd", "CHN_fd"], va_cats=["VA"])
        add_extension!(io2, "co2", [5.0 8.0]; stressors=["CO2"], unit="Mt")
        rf = io_footprint(io2, "co2"; by=:region)
        drf = DataFrame(rf)
        @test names(drf) == ["stressor", "region", "production", "consumption"]
        @test nrow(drf) == 2
        @test drf.production ≈ vec(rf.production)
    end

    # ── Test battery, single-hypothesis rows (#860) ─────────────────────────────
    @testset "DataFrame(unit-root tests) (#860)" begin
        MEM = MacroEconometricModels
        rng = Xoshiro(26)
        y = randn(rng, 200)
        ur_cases = (
            (test_adf(y), "ADF"),
            (test_kpss(y), "KPSS"),
            (test_pp(y), "Phillips-Perron"),
        )
        for (res, label) in ur_cases
            df = DataFrame(res)
            @test names(df) == [
                "test", "statistic", "p_value", "decision",
                "cv_1pct", "cv_5pct", "cv_10pct",
            ]
            @test df.test == [label]
            @test all(isfinite, [df.cv_1pct[1], df.cv_5pct[1], df.cv_10pct[1]])
            @test df.decision[1] in ("reject", "fail to reject")
        end
        za = MEM.ZAResult{Float64}(-4.5, 0.04, 50, 0.5, :both,
            Dict(1 => -5.0, 5 => -4.4, 10 => -4.1), 2, 100)
        dz = DataFrame(za)
        @test dz.decision == ["reject"]                     # -4.5 < -4.4 (left)
        @test (dz.break_index, dz.break_fraction) == ([50], [0.5])
        aw = MEM.AndrewsResult{Float64}(15.0, 0.01, 60, 0.6, :supwald,
            Dict(1 => 20.0, 5 => 15.5, 10 => 13.0), [1.0, 2.0], 0.15, 100, 3)
        da = DataFrame(aw)
        @test da.test == ["Andrews supwald"]
        @test da.decision == ["reject"]                     # p-based, like show()
        @test all(isfinite, [da.cv_1pct[1], da.cv_5pct[1], da.cv_10pct[1]])
        b2 = MEM.ADF2BreakResult{Float64}(-5.0, 0.02, 30, 70, 0.3, 0.7, 2, :level,
            Dict(1 => -5.5, 5 => -4.8, 10 => -4.5), 100)
        db2 = DataFrame(b2)
        @test db2.decision == ["reject"]
        @test (db2.break_1, db2.break_2) == ([30], [70])
        lm = MEM.LMUnitRootResult{Float64}(-3.0, 0.08, 1, [40], [0.4], 2, :constant,
            Dict(1 => -3.5, 5 => -2.8, 10 => -2.5), 100)
        dlm = DataFrame(lm)
        @test dlm.decision == ["reject"]                    # -3.0 < -2.8
        @test ismissing(dlm.break_2[1])                     # one break: padded
        fb = MEM.FactorBreakResult{Float64}(
            -2.0, 0.03, nothing, :han_inoue, 2, 100, 10, nothing, nothing)
        dfb = DataFrame(fb)
        @test dfb.test == ["Factor break han_inoue"]
        @test ismissing(dfb.break_index[1])
        ers = MEM.ERSResult{Float64}(
            2.5, 0.03, :constant, Dict(1 => 1.9, 5 => 2.9, 10 => 3.9), 100)
        @test DataFrame(ers).decision == ["reject"]         # 2.5 < 2.9 (left)
    end

    @testset "DataFrame(panel unit-root tests) (#860)" begin
        MEM = MacroEconometricModels
        llc = MEM.LLCResult{Float64}(
            -2.0, 0.023, -1.5, -0.05, 1.1, 0.5, 1.0, 95.5, [1, 1], :constant, 100, 2)
        dll = DataFrame(llc)
        @test dll.test == ["Levin-Lin-Chu"]
        @test dll.cv_5pct ≈ [-1.645]                        # N(0,1) CVs, like show()
        @test dll.decision == ["reject"]
        ips = MEM.IPSResult{Float64}(
            -1.0, 0.16, -1.8, [-1.7, -1.9], 0.0, 1.0, [1, 1], :constant, 100, 2)
        @test DataFrame(ips).decision == ["fail to reject"]
        br = MEM.BreitungPanelResult{Float64}(-2.5, 0.006, 1, :constant, 100, 2)
        @test DataFrame(br).decision == ["reject"]
        ha = MEM.HadriResult{Float64}(2.0, 0.023, 5.0, 1.0, 2.0, false, :constant, 100, 2)
        dh = DataFrame(ha)
        @test dh.cv_5pct ≈ [1.645]                          # right-tailed
        @test dh.decision == ["reject"]
        cips = MEM.PesaranCIPSResult{Float64}(-2.5, 0.01, [-2.4, -2.6],
            Dict(1 => -2.6, 5 => -2.2, 10 => -2.0), 1, :constant, 100, 2)
        dc = DataFrame(cips)
        @test dc.test == ["Pesaran CIPS"]
        @test dc.statistic == [-2.5]
        @test dc.decision == ["reject"]
    end

    @testset "DataFrame(serial, causality, model comparison) (#860)" begin
        MEM = MacroEconometricModels
        rng = Xoshiro(27)
        y = randn(rng, 200)
        @test DataFrame(test_ljung_box(y)).test == ["Ljung-Box"]
        @test DataFrame(test_box_pierce(y)).test == ["Box-Pierce"]
        @test DataFrame(test_durbin_watson(y)).test == ["Durbin-Watson"]
        @test DataFrame(test_fisher(y)).test == ["Fisher periodicity"]
        @test isfinite(DataFrame(test_fisher(y)).peak_freq[1])
        @test DataFrame(test_bartlett_white_noise(y)).test == ["Bartlett white noise"]
        vm = estimate_var(randn(rng, 60, 2), 1)
        g = test_granger(vm, 1, 2)
        dg = DataFrame(g)
        @test dg.cause == ["1"] && dg.effect == [2]
        lrt = MEM.LRTestResult{Float64}(5.0, 0.08, 2, -100.0, -97.5, 3, 5, 100, 100)
        @test DataFrame(lrt).decision == ["fail to reject"]
        lmt = MEM.LMTestResult{Float64}(7.0, 0.03, 2, 100, 2.6)
        @test DataFrame(lmt).decision == ["reject"]
    end

    @testset "DataFrame(cointegration stability tests) (#860)" begin
        MEM = MacroEconometricModels
        eg = MEM.EngleGrangerResult{Float64}(-3.5, 0.02, 2, :constant, 1, 2, 100)
        @test DataFrame(eg).decision == ["reject"]
        hi = MEM.HansenInstabilityResult{Float64}(0.8, 0.01, :constant, :none, 3, 1, 100)
        @test DataFrame(hi).test == ["Hansen instability"]
        pa = MEM.ParkAddedResult{Float64}(9.0, 0.03, 2, 1, :constant, :constant, 1, 100)
        @test DataFrame(pa).decision == ["reject"]
    end

    @testset "DataFrame(test-battery singles) (#860)" begin
        MEM = MacroEconometricModels
        rng = Xoshiro(28)
        bub = MEM.BubbleResult{Float64}(
            :gsadf, 2.5, 0.01, Dict(1 => 2.0, 5 => 1.5, 10 => 1.2),
            [1.0, 2.0], [1.0, 1.5], [1, 2], [(5, 9)], 0.1, 1, :mc, 2000, 100)
        db = DataFrame(bub)
        @test db.test == ["GSADF"]
        @test db.decision == ["reject"]                     # 2.5 > 1.5 (right)
        ed = MEM.EDFTestResult{Float64}(:ad, :normal, :estimate, 1.2, 1.1, 0.04, 100,
            [0.0, 1.0], Dict(1 => 1.5, 5 => 1.0, 10 => 0.8), "case A")
        de = DataFrame(ed)
        @test de.decision == ["reject"]                     # p-based
        @test de.raw_statistic == [1.1]
        ed2 = MEM.EDFTestResult{Float64}(:ks, :normal, :specified, 0.5, 0.5, NaN, 100,
            Float64[], Dict{Int,Float64}(), "case B")
        de2 = DataFrame(ed2)
        @test ismissing(de2.p_value[1]) &&
            ismissing(de2.decision[1]) &&
            ismissing(de2.cv_5pct[1])
        y = randn(rng, 100)
        g = vcat(fill(1, 50), fill(2, 50))
        @test DataFrame(test_equality(y, g; test=:t)).test == ["Two-Sample t-Test (pooled)"]
        @test DataFrame(test_cor(y, randn(rng, 100))).test == ["Correlation (Pearson)"]
        @test isfinite(DataFrame(test_cor(y, randn(rng, 100))).ci_lower[1])
        X = hcat(ones(100), randn(rng, 100, 2))
        w = test_white(randn(rng, 100), X)
        dw = DataFrame(w)
        @test dw.aux_r2[1] >= 0.0
        dm = test_diebold_mariano(randn(rng, 100), randn(rng, 100))
        dd = DataFrame(dm)
        @test dd.test == ["Diebold-Mariano"]
        @test isfinite(dd.dbar[1]) && isfinite(dd.lrvar[1])
        pt = MEM.PanelTestResult{Float64}("Hausman test", 12.0, 0.01, 3, "reject RE")
        @test DataFrame(pt).decision == ["reject"]
        pv = MEM.PVARTestResult{Float64}("Hansen J-test", 5.0, 0.2, 4, 10, 6)
        @test DataFrame(pv).decision == ["fail to reject"]
        nt = MEM.NormalityTestResult{Float64}(
            :jarque_bera, 8.0, 0.02, 2, 3, 200, nothing, nothing)
        @test endswith(DataFrame(nt).test[1], "(multivariate)")
        cw = MEM.ClarkWestResult{Float64}(1.8, 0.036, 0.05, 0.001, 1, :greater, 200)
        dcw = DataFrame(cw)
        @test dcw.decision == ["reject"] && dcw.fbar == [0.05]
        fe = MEM.ForecastEncompassingResult{Float64}(
            0.7, 0.3, 0.1, 3.0, 0.003, 2, :bartlett, 200)
        dfe = DataFrame(fe)
        @test dfe.statistic == [3.0] && dfe.b1 == [0.7]
    end

    # ── Test battery, multi-hypothesis rows (#860) ──────────────────────────────
    @testset "DataFrame(named panel-cointegration tests) (#860)" begin
        MEM = MacroEconometricModels
        kao = MEM.KaoResult{Float64}(["DFrho", "ADF"], [-1.0, -2.0], [0.16, 0.02],
            -0.05, -1.0, -2.0, 1.0, 1.2, 1, 2, 1, 100, 5)
        dk = DataFrame(kao)
        @test dk.test == ["Kao DFrho", "Kao ADF"]
        @test dk.decision == ["fail to reject", "reject"]
        ped = MEM.PedroniResult{Float64}(["panel-v", "panel-ADF"], [1.5, -2.0], [1.8, -2.5],
            [0.04, 0.006], [0.0, 0.0], [1.0, 1.0], :constant, 1, 3, 1, 100, 5)
        dp = DataFrame(ped)
        @test dp.raw ≈ [1.5, -2.0]
        @test dp.decision == ["reject", "reject"]
        wes = MEM.WesterlundResult{Float64}(
            ["Gt", "Pt"], [0.0, 0.0], [-2.0, -1.0], [0.02, 0.16],
            [0.03, 0.2], :constant, 1, 1, 1, 3, 100, 1, 100, 5)
        dw = DataFrame(wes)
        @test dw.bootstrap_p ≈ [0.03, 0.2]
        wes0 = MEM.WesterlundResult{Float64}(
            ["Gt", "Pt"], [0.0, 0.0], [-2.0, -1.0], [0.02, 0.16],
            Float64[], :constant, 1, 1, 1, 3, 0, 1, 100, 5)
        @test all(ismissing, DataFrame(wes0).bootstrap_p)
    end

    @testset "DataFrame(small multi-stat tests) (#860)" begin
        MEM = MacroEconometricModels
        fp = MEM.FisherPanelResult{Float64}(25.0, 0.01, 25.0, 0.01, -2.0, 0.02, -1.5, 0.07,
            3.0, 0.001, [0.1, 0.2], :adf, :mw, 100, 2)
        dfp = DataFrame(fp)
        @test dfp.test == ["P (Maddala-Wu)", "Z (Choi)", "L* (Choi)", "Pm (Choi)"]
        @test dfp.decision == ["reject", "reject", "fail to reject", "reject"]
        mp = MEM.MoonPerronResult{Float64}(-2.5, -1.0, 0.006, 0.16, 2, 100, 5)
        @test DataFrame(mp).decision == ["reject", "fail to reject"]
        po = MEM.PhillipsOuliarisResult{Float64}(
            -3.0, 0.02, -15.0, 0.08, :constant, :bartlett, 3.0, 1, 2, 100)
        dpo = DataFrame(po)
        @test dpo.test == ["Phillips-Ouliaris Zt", "Phillips-Ouliaris Za"]
        @test dpo.decision == ["reject", "fail to reject"]
        dh = MEM.DumitrescuHurlinResult{Float64}(
            4.0, 2.5, 0.006, 2.0, 0.023, [4.0, 4.0], 1, 2,
            100, 0, 0, 1, NaN, :x, :y)
        ddh = DataFrame(dh)
        @test ddh.Wbar == [4.0, 4.0]
        @test all(ismissing, ddh.boot_p)
        @test ddh.cause == ["x", "x"] && ddh.effect == ["y", "y"]
        mz = MEM.MincerZarnowitzResult{Float64}(
            0.1, 0.95, [0.05, 0.03], 8.0, 0.018, 4.0, 0.02, 2, :bartlett, 100)
        dmz = DataFrame(mz)
        @test dmz.test == ["Mincer-Zarnowitz Wald", "Mincer-Zarnowitz F"]
        @test dmz.a == [0.1, 0.1] && dmz.se_b ≈ [0.03, 0.03]
    end

    @testset "DataFrame(Fourier/GH/Ng-Perron/DF-GLS) (#860)" begin
        MEM = MacroEconometricModels
        fa = MEM.FourierADFResult{Float64}(-4.0, 0.01, 1, 8.0, 0.001, 2, :constant,
            Dict(1 => -4.5, 5 => -3.8, 10 => -3.4),
            Dict(1 => 9.0, 5 => 7.0, 10 => 5.8), 100)
        dfa = DataFrame(fa)
        @test dfa.test == ["Fourier ADF", "Fourier ADF F"]
        @test dfa.decision == ["reject", "reject"]          # -4.0 < -3.8; 8.0 > 7.0
        @test dfa.frequency == [1, 1]
        fk = MEM.FourierKPSSResult{Float64}(0.2, 0.02, 1, 3.0, 0.2, :constant,
            Dict(1 => 0.25, 5 => 0.15, 10 => 0.1),
            Dict(1 => 9.0, 5 => 7.0, 10 => 5.8), 4, 100)
        dfk = DataFrame(fk)
        @test dfk.decision == ["reject", "fail to reject"]  # 0.2 > 0.15; 3.0 < 7.0
        gh = MEM.GregoryHansenResult{Float64}(-5.0, 0.01, -4.5, 0.02, -40.0, 0.03,
            30, 32, 31, :C, 1,
            Dict(1 => -5.5, 5 => -4.8, 10 => -4.5),
            Dict(1 => -45.0, 5 => -38.0, 10 => -33.0), 100)
        dgh = DataFrame(gh)
        @test dgh.test ==
            ["Gregory-Hansen ADF*", "Gregory-Hansen Zt*", "Gregory-Hansen Za*"]
        @test dgh.decision == ["reject", "fail to reject", "reject"]
        @test dgh.break_index == [30, 32, 31]
        @test dgh.cv_5pct[2] ≈ -4.8                            # Zt* shares ADF CVs
        npcv = Dict(:MZa => Dict(1 => -13.8, 5 => -8.1, 10 => -5.7),
            :MZt => Dict(1 => -2.58, 5 => -1.98, 10 => -1.62),
            :MSB => Dict(1 => 0.174, 5 => 0.233, 10 => 0.275),
            :MPT => Dict(1 => 1.78, 5 => 3.17, 10 => 4.45))
        ng = MEM.NgPerronResult{Float64}(-10.0, -2.2, 0.2, 2.5, :constant, npcv, 100)
        dng = DataFrame(ng)
        @test dng.test ==
            ["Ng-Perron MZa", "Ng-Perron MZt", "Ng-Perron MSB", "Ng-Perron MPT"]
        @test all(ismissing, dng.p_value)
        @test dng.decision == ["reject", "reject", "reject", "reject"]
        dg = MEM.DFGLSResult{Float64}(
            -2.5, 0.01, 2.0, 0.02, -10.0, -2.2, 0.2, 2.5, 2, :constant,
            Dict(1 => -2.6, 5 => -1.9, 10 => -1.6),
            Dict(1 => 1.9, 5 => 2.9, 10 => 3.9), npcv, 100)
        ddg = DataFrame(dg)
        @test nrow(ddg) == 6
        @test ddg.test[1:2] == ["DF-GLS τ", "ERS Pt"]
        @test ddg.decision[1:2] == ["reject", "reject"]        # -2.5 < -1.9; 2.0 < 2.9
        @test ismissing(ddg.p_value[3])
    end

    @testset "DataFrame(Johansen/Fisher-Johansen/PANIC/HEGY) (#860)" begin
        MEM = MacroEconometricModels
        jo = MEM.JohansenResult{Float64}(
            [20.0, 3.0], [0.01, 0.4], [17.0, 3.0], [0.02, 0.4], 1,
            Matrix{Float64}(I, 2, 2), Matrix{Float64}(I, 2, 2), [0.5, 0.05],
            [9.0 12.0 15.0; 2.0 3.0 4.0], [8.0 11.0 14.0; 2.0 3.0 4.0], :constant, 2, 100)
        dj = DataFrame(jo)
        @test dj.test == ["Johansen trace (rank ≤ 0)", "Johansen max (rank = 0)",
            "Johansen trace (rank ≤ 1)", "Johansen max (rank = 1)"]
        @test dj.decision == ["reject", "reject", "fail to reject", "fail to reject"]
        @test dj.rank == [0, 0, 1, 1] && dj.kind == ["trace", "max", "trace", "max"]
        @test dj.cv_5pct[1] ≈ 12.0
        fj = MEM.FisherJohansenResult{Float64}(
            [0, 1], [25.0, 8.0], [0.001, 0.3], [20.0, 8.0],
            [0.005, 0.3], [0.01 0.2; 0.05 0.4], [0.02 0.25; 0.06 0.45],
            :mw, :constant, 1, 1, 3, 2)
        dfj = DataFrame(fj)
        @test nrow(dfj) == 4
        @test dfj.decision == ["reject", "reject", "fail to reject", "fail to reject"]
        @test dfj.rank == [0, 0, 1, 1]
        pa = MEM.PANICResult{Float64}([-2.5, -1.0], [0.01, 0.3], -3.0, 0.001,
            [-2.0, -1.5], [0.05, 0.1], 2, :pooled, 100, 2)
        dpa = DataFrame(pa)
        @test dpa.test == ["PANIC factor 1", "PANIC factor 2", "PANIC pooled"]
        @test dpa.decision == ["reject", "fail to reject", "reject"]
        he = MEM.HEGYResult{Float64}(4, :const, 1, [0.1, 0.2, 0.3, 0.4], -3.0, -1.0,
            Dict(1 => -3.5, 5 => -2.9, 10 => -2.6), Dict(1 => -3.5, 5 => -2.9, 10 => -2.6),
            [pi / 2], [8.0], Dict(1 => 9.0, 5 => 6.5, 10 => 5.5), 7.0, 6.0, 100)
        dhe = DataFrame(he)
        @test dhe.test[1:2] == ["HEGY t(0)", "HEGY t(π)"]
        @test dhe.decision[1:2] == ["reject", "fail to reject"]
        @test dhe.decision[3] == "reject"                      # 8.0 > 6.5 (right)
        @test ismissing(dhe.decision[4]) && ismissing(dhe.decision[5])
    end

    @testset "DataFrame(VR/BDS/Bai-Perron) (#860)" begin
        MEM = MacroEconometricModels
        vr = MEM.VarianceRatioResult{Float64}([2, 4], [1.1, 0.9], [1.0, -0.8], [0.9, -0.7],
            [0.32, 0.42], [0.37, 0.48], 1.2, 0.5, 1.1, 0.55, :lomackinlay, true, false,
            Float64[], Float64[], Float64[], Float64[], Float64[], Float64[],
            0, :rademacher, 1, Float64[], NaN, 200)
        dv = DataFrame(vr)
        @test dv.test == ["VR Z(q=2)", "VR Z*(q=2)", "VR Z(q=4)", "VR Z*(q=4)",
            "Chow-Denning CD", "Chow-Denning CD*"]
        @test all(ismissing, dv.boot_p)
        @test dv.q[5] |> ismissing
        vrw = MEM.VarianceRatioResult{Float64}([2], [1.1], [1.0], [0.9], [0.32], [0.37],
            1.2, 0.5, 1.1, 0.55, :wright, true, true,
            [0.5], [0.6], [0.4], [0.6], [0.55], [0.7],
            0, :rademacher, 1, Float64[], NaN, 200)
        @test nrow(DataFrame(vrw)) == 2 + 3 + 2
        @test DataFrame(vrw).test[3:5] ==
            ["Wright R1(q=2)", "Wright R2(q=2)", "Wright S1(q=2)"]
        bds = MEM.BDSResult{Float64}([2, 3], [0.5, 1.0], [0.5, 1.0], 1.0,
            [1.0 2.0; 0.5 3.0], [0.3 0.04; 0.6 0.003], fill(NaN, 2, 2), ones(2, 2),
            500, false, 0, 1)
        dbds = DataFrame(bds)
        @test nrow(dbds) == 4
        @test dbds.decision == ["fail to reject", "reject", "fail to reject", "reject"]
        @test dbds.m == [2, 2, 3, 3] && dbds.eps == [0.5, 1.0, 0.5, 1.0]
        @test all(ismissing, dbds.boot_p)
        bp = MEM.BaiPerronResult{Float64}(
            1, [50], [(45, 55)], [[1.0], [2.0]], [[0.1], [0.1]],
            [12.0, 8.0], [0.001, 0.02], [5.0], [0.1], [100.0, 90.0, 92.0],
            [101.0, 92.0, 95.0], 0.15, 100, 0.95, nothing)
        dbp = DataFrame(bp)
        @test dbp.test ==
            ["Bai-Perron sup-F(1)", "Bai-Perron sup-F(2)", "Bai-Perron seq(2|1)"]
        @test dbp.decision == ["reject", "reject", "fail to reject"]
    end

    @testset "DataFrame(test suites and stability paths) (#860)" begin
        MEM = MacroEconometricModels
        rng = Xoshiro(29)
        U = randn(rng, 200, 3)
        suite = normality_summary(U)
        ds = DataFrame(suite)
        @test nrow(ds) == length(suite.results)
        @test ds.test == MEM._normality_test_label.(suite.results)
        @test all(in(("reject", "fail to reject")), skipmissing(ds.decision))
        llc = MEM.LLCResult{Float64}(
            -2.0, 0.023, -1.5, -0.05, 1.1, 0.5, 1.0, 95.5, [1, 1], :constant, 100, 2)
        had = MEM.HadriResult{Float64}(2.0, 0.023, 5.0, 1.0, 2.0, false, :constant, 100, 2)
        summ = MEM.PanelUnitRootSummary(
            nothing, nothing, nothing, llc, nothing, nothing, nothing, had, String[])
        dsum = DataFrame(summ)
        @test dsum.test == ["Levin-Lin-Chu", "Hadri"]
        @test dsum.decision == ["reject", "reject"]
        X = hcat(ones(80), randn(rng, 80, 2))
        m = estimate_reg(randn(rng, 80), X)
        cu = test_cusum(m)
        dcu = DataFrame(cu)
        @test names(dcu) == ["period", "kind", "stat", "upper", "lower", "breached"]
        @test dcu.period == cu.tindex
        @test dcu.breached ==
            [!(lo <= s <= up) for (s, lo, up) in zip(cu.stat_path, cu.lower, cu.upper)]
        @test cu.crossed == any(dcu.breached)
        vm = estimate_var(randn(rng, 80, 2), 1)
        st = stationarity_summary(vm)
        dst = DataFrame(st)
        @test nrow(dst) == length(st.eigenvalues)
        @test dst.modulus ≈ abs.(st.eigenvalues)
        @test dst.is_stationary == fill(st.is_stationary, nrow(dst))
        @test st.is_stationary == all(dst.modulus .< 1)
    end

    # ── DSGE / HA-DSGE solutions and simulations (#861) ─────────────────────────
    @testset "DataFrame(DSGE solutions) (#861)" begin
        lin = @model TablesTestLin2 begin
            @parameters ρ = 0.8 κ = 0.5 σ = 1.0
            @variables x, y
            @shocks ε
            @equations begin
                x[t] = ρ * x[t-1] + σ * ε[t]
                y[t] = κ * x[t-1]
            end
        end
        lin = compute_steady_state(lin)
        sg = solve(lin; method=:gensys)
        dg = DataFrame(sg)
        @test names(dg) == ["block", "equation", "variable", "coefficient"]
        @test Set(dg.block) == Set(["G1", "impact", "C"])
        sel_g1 = (dg.block .== "G1") .& (dg.equation .== "x") .& (dg.variable .== "x")
        @test dg[sel_g1, :coefficient] ≈ [sg.G1[1, 1]]
        @test dg[dg.block .== "impact", :variable] == fill("ε", 2)
        @test dg[(dg.block .== "C") .& (dg.equation .== "y"), :coefficient] ≈ [sg.C_sol[2]]
        sp = perturbation_solver(lin; order=1)
        dp = DataFrame(sp)
        @test Set(dp.block) == Set(["g", "h"])
        nx = length(sp.state_indices)
        vn1 = sp.spec.varnames[sp.state_indices[1]]
        sel_h = (dp.block .== "h") .& (dp.equation .== vn1) .& (dp.variable .== vn1)
        @test dp[sel_h, :coefficient] ≈ [sp.hx[1, 1]]
        shockrows = dp[(dp.block .== "g") .& (dp.variable .== "ε"), :]
        @test nrow(shockrows) == length(sp.control_indices)
        @test shockrows.coefficient ≈ vec(sp.gx[:, nx+1:end])
    end

    @testset "DataFrame(HA steady state and DSGE simulations) (#861)" begin
        MEM = MacroEconometricModels
        grid = MEM.HAGrid(; assets=(0.0, 10.0, 5), income_states=2)
        inc = MEM.IncomeProcess{Float64}(
            [0.9 0.1; 0.2 0.8], [0.8, 1.2], [2 / 3, 1 / 3], :income)
        hss = MEM.HASteadyState{Float64}(
            Dict(:savings => zeros(5, 2)), fill(0.1, 5, 2), zeros(5, 2),
            Dict(:r => 0.02, :w => 1.0), Dict(:K => 10.0, :L => 0.9),
            grid, inc, true, 50, -6.0, 1e-8)
        dh = DataFrame(hss)
        @test names(dh) == ["block", "name", "value"]
        @test dh.block == ["price", "price", "aggregate", "aggregate"]
        @test dh.name == ["r", "w", "K", "L"]
        @test dh.value ≈ [0.02, 1.0, 10.0, 0.9]
        pe = reshape(collect(1.0:12.0), 4, 3)
        sim = MEM.BayesianDSGESimulation{Float64}(cat(pe .- 1, pe, pe .+ 1; dims=3), pe, 4,
            ["y", "pi", "r"], [0.16, 0.5, 0.84], zeros(10, 4, 3))
        dsim = DataFrame(sim)
        @test names(dsim) == ["period", "variable", "value", "lower", "upper"]
        @test nrow(dsim) == 12
        @test dsim.lower ≈ dsim.value .- 1
        @test dsim.upper ≈ dsim.value .+ 1
        lin_econ = @model TablesTestLin1 begin
            @parameters ρ = 0.8
            @variables x
            @shocks ε
            @equations begin
                x[t] = ρ * x[t-1] + ε[t]
            end
        end
        lin_ss = compute_steady_state(lin_econ)
        lin = MEM._economy_to_compiled_spec(lin_econ, lin_ss)
        pf = MEM.PerfectForesightPath{Float64}(
            reshape([1.0, 3.0], 2, 1), reshape([0.1, 0.3], 2, 1), true, 5, lin)
        dpf = DataFrame(pf)
        @test dpf.level ≈ [1.0, 3.0]
        @test dpf.deviation ≈ [0.1, 0.3]
        @test dpf.variable == ["x", "x"]
        ob = MEM.OccBinSolution{Float64}([1.0 2.0; 3.0 4.0], [1.1 2.1; 3.1 4.1], [0.0, 0.0],
            zeros(Int, 2, 1), true, 5, lin, ["x", "y"], MEM.OccBinConstraint{Float64}[])
        dob = DataFrame(ob)
        @test names(dob) == ["period", "variable", "linear", "piecewise"]
        @test dob.piecewise ≈ [1.1, 2.1, 3.1, 4.1]
        oi = MEM.OccBinIRF{Float64}([0.5 0.2; 0.3 0.1], [0.6 0.25; 0.35 0.12],
            [0 0; 1 0], ["x", "y"], "eps")
        doi = DataFrame(oi)
        @test names(doi) == ["horizon", "variable", "shock", "linear", "piecewise"]
        @test doi.shock == fill("eps", 4)
        @test doi.linear ≈ [0.5, 0.2, 0.3, 0.1]
    end

    # ── write_csv ───────────────────────────────────────────────────────────────
    @testset "write_csv round-trips through a co-author read-back" begin
        rng = Xoshiro(19)
        X = randn(rng, 80, 2); y = X * [1.0, -0.5] .+ randn(rng, 80)
        m = estimate_reg(y, X)
        path = tempname() * ".csv"
        @test write_csv(m, path) == path
        raw, hdr = readdlm(path, ','; header=true)
        @test vec(hdr) ==
            ["term", "estimate", "std_error", "stat", "p_value", "ci_lower", "ci_upper"]
        @test size(raw, 1) == length(coef(m))
        @test Float64.(raw[:, 2]) ≈ coef(m)

        # Passing an array-valued result directly routes through long_table.
        vm = estimate_var(randn(rng, 100, 2), 2)
        ipath = tempname() * ".csv"
        write_csv(irf(vm, 5; method=:cholesky), ipath)
        iraw, ihdr = readdlm(ipath, ','; header=true)
        @test vec(ihdr) == ["horizon", "variable", "shock", "value", "lower", "upper"]
        @test size(iraw, 1) == 5 * 2 * 2
    end

    @testset "v1.1.0 Tables.istable, long_table & write_csv across all 48 structs" begin
        rng = Xoshiro(9910)
        v110_types = (
            QuantileFactorModel, QFMICResult, QuantileFactorGrid, QFMSpanningResult,
            QFMLoadingConstancyTest, QuantileFactorPanelModel, GrowthAtRiskResult,
            QuantileVARModel, QuantileImpulseResponse, QuantileFAVAR, VBQuantileFAVARPosterior,
            FHLZModel, OnatskiQTestResult, AhnHorensteinResult, OnatskiEDResult,
            CointegratedGDFM, BandPassGDFMResult, EurocoinResult, SpectralFEVDResult,
            TimeVaryingGDFM, GDFMNowcastResult,
            LMSSVARResult, SVARHypothesisTest, NonGaussianDiagnostics,
            LanneLuotoGMMResult, GMMMomentSelectionResult, SVARMAModel,
            FundamentalnessTestResult, SufficientInformationTestResult,
            ABCDSystem, InvertibilityResult, InnovationsRepresentation,
            ShockRecoverabilityResult, ObservableSearchResult, DSGEVARIRFAudit,
            DSGEVARPrior, DSGEVARLambdaProfile, DSGEVARPosterior,
            SteadyStateKalman, RationalInattentionProblem, SimsKalmanSolution,
            DynamicRISolution, RIEstimationResult, CGTestResult,
            MultiBlockRIProblem, MultiBlockRISolution, MWAttentionResult,
            RIDiscreteChoiceSolution, RIIIADiagnostic, RILogitModel,
        )
        for T in v110_types
            @test Tables.istable(T)
        end

        # Live fixtures from every series (all RNG separated onto its own line)
        sim_q = dgp_quantile_factors(rng; T=80, N=15)
        qfm = estimate_qfm(sim_q.X, 2, 0.25; cov_type=:none, n_starts=1, max_iter=30, seed=11)
        qfm_ic = select_qfm_factors(sim_q.X, 3, 0.25; n_starts=1, max_iter=30, seed=11)
        qfm_grid = estimate_qfm(sim_q.X, 2, [0.25, 0.5, 0.75]; n_starts=1, max_iter=30, seed=11)
        qfm_span = test_qfm_spanning(qfm_grid, sim_q.X)
        qfm_const = test_qfm_loading_constancy(qfm_grid, 0.25, 0.75; n_boot=5, seed=11)
        Y_qp = randn(rng, 12, 15)
        W_qp = randn(rng, 12, 15, 1)
        qpan = estimate_panel_qfm(Y_qp, W_qp, 1, 0.5; max_iter=15, seed=11)
        gar = growth_at_risk(qfm_grid, 1, 1; density=:normal, seed=11)

        Y_qv = randn(rng, 80, 2)
        qvar = estimate_qvar(Y_qv, 1, [0.25, 0.75]; cov_type=:asymptotic)
        qr = irf(qvar, 4; ci_method=:none)
        dq_fv = dgp_qfavar(rng; T=60, N=8, r=1, p=1)
        qfavar = estimate_qfavar(dq_fv.X_panel, 1:dq_fv.n_key, dq_fv.r, dq_fv.p, [0.5];
                                 method=:two_step, seed=11)
        vb_qfavar = estimate_qfavar(dq_fv.X_panel, 1:dq_fv.n_key, dq_fv.r, dq_fv.p, [0.5];
                                    method=:vb, vb_maxiter=10, n_draws=10, seed=11)

        sim_g = dgp_infinite_gdfm(rng; T=100, N=12, q=2)
        fhlz = estimate_gdfm_fhlz(sim_g.X, 2; p_max=2, n_perm=4, bandwidth=3, seed=11)
        on_q = test_onatski_q(sim_g.X, 1, 3)
        ah = ahn_horenstein(sim_g.X, 4)
        ed = onatski_ed(sim_g.X, 4)
        sim_i1 = dgp_infinite_gdfm(rng; T=100, N=12, q=2, n_permanent=1)
        cgdfm = estimate_gdfm_i1(sim_i1.X, 2; n_permanent=1, n_perm=4, p_max=2, irf_horizon=6, seed=11)
        gdfm_base = estimate_gdfm(sim_g.X, 2; r=3)
        bp = bandpass_gdfm(gdfm_base, (0.0, π / 4))
        eur = eurocoin_indicator(sim_g.X, vec(sim_g.X[:, 1]), 2; cutoff=π / 4, r=3)
        sdfm_g = estimate_structural_dfm(gdfm_base; method=:fglr, r=3, p=1, H=8)
        sf = fevd(sdfm_g; view=:spectral, include_idiosyncratic=true)
        tvg = estimate_tv_gdfm(sim_g.X, 2; n_grid=4)
        X_nan = copy(sim_g.X); X_nan[end, 1] = NaN
        nc = nowcast(gdfm_base, X_nan, 0)

        sim_svarma = dgp_ssvarma(rng; T=120, Phi=[0.35 0.0; 0.0 0.3], Theta=zeros(2, 2, 0),
                                 C=[1.0 0.2; -0.15 0.9], dist=:student_t, nu=5.0)
        var_ng = estimate_var(sim_svarma.Y, 1)
        lms = estimate_lms_svar(var_ng; distributions=[:student_t, :student_t],
                                method=:three_step, n_starts=1, max_iter=60, seed=11)
        ht = test_svar_hypothesis(lms, recursiveness_hypothesis(2); method=:wald)
        nd = diagnose_nongaussian_svar(lms; lags=2)
        gmm_res = estimate_lanne_luoto_gmm(sim_svarma.Y, 1; moment_selection=:msc_rmsc,
                                           n_starts=1, max_iter=60, seed=11)
        sel_res = gmm_res.selection
        sim_svarma2 = dgp_ssvarma(rng; T=120, Phi=[0.35 0.0; 0.0 0.3],
                                  Theta=[-0.4 0.0; 0.0 0.3], C=[1.0 0.2; -0.15 0.9],
                                  dist=:student_t, nu=5.0)
        ssv = estimate_svarma(sim_svarma2.Y, 1, 1; method=:gmm, seed=11)
        fund = test_fundamentalness(var_ng; max_lag=3, n_boot=19, seed=11)
        X_si = randn(rng, 120, 6)
        si_res = test_sufficient_information(var_ng, X_si; r_max=2, p_f=2)

        A_ab = [0.7 0.0; 0.0 0.5]; B_ab = [1.0 0.0; 0.0 1.0]
        C_ab = [1.0 0.3; 0.0 0.8]; D_ab = [1.0 0.1; 0.0 1.0]
        sys_ab = ABCDSystem(A_ab, B_ab, C_ab, D_ab)
        inv_res = check_invertibility(sys_ab)
        inn_res = innovations_representation(sys_ab)
        rec_res = shock_recoverability(sys_ab; max_lead=3)
        srch_res = search_invertible_observables(sys_ab, 2)
        aud_res = compare_dsge_svar_irf(sys_ab, 2, 6)
        Y_dv = randn(rng, 60, 2)
        dv_prior = dsge_var_prior(sys_ab, 1, 1.0, 59)
        dv_prof = select_dsge_var_lambda(sys_ab, Y_dv, 1; lambda_grid=[0.5, 2.0, Inf])
        dv_post = estimate_dsge_var(sys_ab, Y_dv, 1; lambda=1.0, n_draws=20, seed=11)

        A_ri = [0.85;;]; B_ri = [1.0;;]; H_ri = [1.0;;]
        prob_ri = RationalInattentionProblem(A_ri, B_ri, H_ri; capacity=1.0)
        sol_ri = solve_ri_kalman(prob_ri)
        ssk_ri = SteadyStateKalman(sol_ri.Sigma_prior, sol_ri.Sigma_post, sol_ri.K_gain,
                                   A_ri - sol_ri.K_gain * [1.0;;], ComplexF64[0.3 + 0.0im])
        d_ri = solve_ri_transition(prob_ri, [2.0;;]; n_periods=4)
        U_ri = randn(rng, 2, 4) # S > J regression test (Bug 4a)
        dc_ri = solve_ri_discrete(U_ri, [0.25, 0.25, 0.25, 0.25]; omega=1.0)
        iia_ri = test_ri_iia([1.0 0.0; 0.0 1.0], [0.5, 0.5], [1.0, 0.0]; omega=0.8)
        bp_ri = randn(rng, 2, 2, 2)
        m_ri = estimate_ri_logit([1, 2, 1, 2], bp_ri, [1, 1, 2, 2])
        f_now = randn(rng, 50)
        f_lag = vcat(0.0, f_now[1:end-1])
        noise_cg = randn(rng, 50)
        real_cg = f_now .+ 0.5 .* noise_cg
        cg_ri = test_coibion_gorodnichenko(real_cg, f_now, f_lag)
        # Bug 6b: CGTestResult table p_value uses TDist(n_obs - 2)
        df_cg = DataFrame(cg_ri)
        t_alpha_cg = cg_ri.alpha / cg_ri.se_alpha
        @test isapprox(
            df_cg.p_value[1],
            2 * MacroEconometricModels.Distributions.ccdf(
                MacroEconometricModels.Distributions.TDist(cg_ri.n_obs - 2),
                abs(t_alpha_cg),
            );
            atol=1e-12,
        )
        agg_mw = RationalInattentionProblem(reshape([0.9], 1, 1), reshape([1.0], 1, 1), reshape([1.0], 1, 1); omega=0.2)
        idio_mw = RationalInattentionProblem(reshape([0.7], 1, 1), reshape([1.5], 1, 1), reshape([1.0], 1, 1); omega=0.2)
        mw_ri = solve_mw_attention(agg_mw, idio_mw; capacity=1.5, strategic_complementarity=0.0, horizon=6)
        sim_rie = simulate(sol_ri, 50; rng=rng)
        rie_ri = estimate_ri(prob_ri, sim_rie.actions; method=:mle, estimate_param=:capacity)

        samples = (
            qfm, qfm_ic, qfm_grid, qfm_span, qfm_const, qpan, gar, qvar, qr, qfavar, vb_qfavar,
            fhlz, on_q, ah, ed, cgdfm, bp, eur, sf, tvg, nc,
            lms, ht, nd, gmm_res, sel_res, ssv, fund, si_res,
            sys_ab, inv_res, inn_res, rec_res, srch_res, aud_res, dv_prior, dv_prof, dv_post,
            ssk_ri, prob_ri, sol_ri, d_ri, rie_ri, cg_ri, mw_ri, dc_ri, iia_ri, m_ri,
        )
        for obj in samples
            @test Tables.istable(typeof(obj))
            df = DataFrame(obj)
            @test df isa DataFrame
            @test ncol(df) >= 2
            p = tempname() * ".csv"
            @test write_csv(obj, p) == p
            @test isfile(p) && filesize(p) > 0
        end

        for lobj in (qr, qfm, qfm_grid, gar, qfavar, vb_qfavar, fhlz, cgdfm, bp, sf, tvg, aud_res, rec_res, d_ri, dc_ri)
            ldf = long_table(lobj)
            @test ldf isa DataFrame
            @test nrow(ldf) >= 1
        end
        # API-06 (#1028): GrowthAtRiskResult uses :time (not :period), QuantileImpulseResponse uses 0-based horizons
        df_gar = long_table(gar)
        @test "time" in names(df_gar)
        @test !("period" in names(df_gar))
        @test minimum(long_table(qr).horizon) == 0
    end

    # =========================================================================
    # INFRA-03 (#1010): Data Containers, O(1) Schema, Expanded Models, RFC-4180
    # =========================================================================
    @testset "INFRA-03: Data containers Tables.jl round-trip & rowaccess" begin
        rng = Xoshiro(10101)
        # 1. TimeSeriesData without dates
        mat = randn(rng, 12, 2)
        ts0 = TimeSeriesData(mat; varnames=["GDP", "CPI"])
        @test Tables.istable(ts0)
        @test Tables.columnaccess(typeof(ts0))
        @test Tables.rowaccess(typeof(ts0))
        @test Tables.schema(ts0) == Tables.Schema((:GDP, :CPI), (Float64, Float64))
        df_ts0 = DataFrame(ts0)
        @test names(df_ts0) == ["GDP", "CPI"]
        @test TimeSeriesData(df_ts0).data == mat
        @test length(collect(Tables.rows(ts0))) == 12

        # 2. TimeSeriesData with typed Date
        dts = collect(Date(2020, 1, 1):Month(3):Date(2022, 10, 1))
        ts1 = TimeSeriesData(mat; varnames=["GDP", "CPI"], dates=dts)
        @test Tables.schema(ts1) == Tables.Schema((:date, :GDP, :CPI), (Date, Float64, Float64))
        df_ts1 = DataFrame(ts1)
        @test names(df_ts1) == ["date", "GDP", "CPI"]
        ts1_rt = TimeSeriesData(df_ts1)
        @test dates(ts1_rt) == dts
        @test ts1_rt.data == mat

        # 3. CrossSectionData
        cs = CrossSectionData(mat; varnames=["y", "x"])
        @test Tables.istable(cs) && Tables.rowaccess(typeof(cs))
        @test Tables.schema(cs) == Tables.Schema((:y, :x), (Float64, Float64))
        df_cs = DataFrame(cs)
        @test names(df_cs) == ["y", "x"]
        @test CrossSectionData(df_cs).data == mat

        # 4. PanelData (with time_labels & cohort)
        df_p = DataFrame(
            firm=repeat(["A", "B"]; inner=4),
            qdate=repeat(dts[1:4], 2),
            cohort=repeat([2, 0]; inner=4),
            x=randn(rng, 8),
        )
        pd = xtset(df_p, :firm, :qdate; cohort=:cohort)
        @test Tables.istable(pd) && Tables.rowaccess(typeof(pd))
        @test Tables.schema(pd) == Tables.Schema((:group, :time, :cohort, :x), (String, Date, Int, Float64))
        df_pd = DataFrame(pd)
        @test names(df_pd) == ["group", "time", "cohort", "x"]
        pd_rt = xtset(df_pd, :group, :time; cohort=:cohort)
        @test time_labels(pd_rt) == time_labels(pd)
        @test pd_rt.data == pd.data

        # 5. IOData
        io_d = load_example(:wiot)
        @test Tables.istable(io_d) && Tables.rowaccess(typeof(io_d))
        @test Tables.schema(io_d) !== nothing
        df_io = DataFrame(io_d)
        @test names(df_io) == ["sector", "intermediate_sales", "final_demand",
                               "intermediate_purchases", "value_added", "gross_output"]
        @test df_io.gross_output ≈ io_d.x

        # 6. DataSummary & DataDiagnostic
        ds = describe_data(ts0)
        dd = diagnose(ts0)
        @test Tables.istable(ds) && Tables.rowaccess(typeof(ds))
        @test Tables.istable(dd) && Tables.rowaccess(typeof(dd))
        @test nrow(DataFrame(ds)) == 2
        @test nrow(DataFrame(dd)) == 2
    end

    @testset "INFRA-03: O(1) Tables.schema on VARModel & newly wired v2 result types" begin
        rng = Xoshiro(10102)
        Y = randn(rng, 100, 3)
        vm = estimate_var(Y, 2)
        # Warm up then verify O(1) schema (zero matrix allocations!)
        sch = Tables.schema(vm)
        @test sch == Tables.schema(Tables.columns(vm))
        allocs = @allocated Tables.schema(vm)
        @test allocs <= 256
        @test Tables.rowaccess(typeof(vm))
        @test length(collect(Tables.rows(vm))) == nrow(DataFrame(vm))

        # Newly wired array/forecast/filter/spectral/estimator types
        ir = irf(vm, 6; method=:cholesky)
        fv = fevd(vm, 6)
        fc = forecast(vm, 4)
        hp = filter_hp(Y[:, 1])
        ac = acf(Y[:, 1]; lags=8)
        sd = spectral_density(Y[:, 1])
        ar = estimate_ar(Y[:, 1], 2)
        gm = estimate_garch(Y[:, 1], 1, 1)
        bv = estimate_bvar(Y, 1; n_draws=20, rng=rng)
        lp = estimate_lp(Y, 1, 4)
        fm = estimate_factors(Y, 2)
        kd = estimate_kde(Y[:, 1])
        rob = estimate_robust(Y[:, 1], hcat(ones(100), Y[:, 2:3]))
        for obj in (ir, fv, fc, hp, ac, sd, ar, gm, bv, lp, fm, kd, rob)
            @test Tables.istable(typeof(obj))
            @test Tables.columnaccess(typeof(obj))
            @test Tables.rowaccess(typeof(obj))
            df = DataFrame(obj)
            @test nrow(df) >= 1
            @test ncol(df) >= 2
            @test length(collect(Tables.rows(obj))) == nrow(df)
        end
    end

    @testset "INFRA-03: RFC-4180 write_csv quoting (headers & cells)" begin
        tbl = (
            var"col,1" = ["plain", "has,comma", "has \"quote\"", "line1\nline2", "cr\rhere"],
            var"hdr\"2" = [1.0, missing, 3.5, nothing, 5.0],
        )
        p = tempname() * ".csv"
        write_csv(tbl, p)
        txt = read(p, String)
        lines = split(txt, '\n')
        @test lines[1] == "\"col,1\",\"hdr\"\"2\""
        @test occursin("\"has,comma\",", txt)
        @test occursin("\"has \"\"quote\"\"\",3.5", txt)
        @test occursin("\"line1\nline2\",", txt)
        @test occursin("\"cr\rhere\",5.0", txt)
    end

    @testset "API-06 (#1028): 0-based IRF horizons, GrowthAtRisk :time, and new _tabular dispatches" begin
        rng = Xoshiro(10281)
        Y = randn(rng, 100, 3)
        vm = estimate_var(Y, 1)

        # ImpulseResponse: 0-based horizons 0:(H-1)
        ir = irf(vm, 6; method=:cholesky)
        @test Set(long_table(ir).horizon) == Set(0:5)

        # StructuralLP: Tables.istable + long_table with 0-based horizons
        slp = estimate_structural_lp(Y, 4; method=:cholesky, lags=1)
        @test Tables.istable(slp)
        df_slp = long_table(slp)
        @test nrow(df_slp) > 0
        @test minimum(df_slp.horizon) == 0
    end
end
