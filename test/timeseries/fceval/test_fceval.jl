# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# EV-39 (#447): Forecast evaluation suite — accuracy metrics, Diebold–Mariano /
# Clark–West / Mincer–Zarnowitz / forecast-encompassing tests, and combination.
#
# Oracle strategy (no invented numerics):
#   (1) Cross-implementation known values. R's forecast::dm.test is not
#       installable in this environment (fortran toolchain missing), so the
#       reference statistics are produced by a FAITHFUL base-R transcription of
#       the published forecast::dm.test source (default varestimator="acf",
#       HLN 1997 small-sample factor, t_{T-1}) on a DETERMINISTIC dataset built
#       from sin/cos (IEEE-754-identical across R and Julia). The exact R code
#       is reproduced below. Matched to 1e-4 (actually ~1e-10). Likewise the
#       Mincer–Zarnowitz HAC Wald and the HLN encompassing t come from a base-R
#       Newey–West sandwich transcription (S built WITHOUT ÷n, bread (X'X)^{-1},
#       bartlett weights 1−j/(L+1)), matching src/core/covariance.jl newey_west.
#   (2) Analytic identities: Theil U2 = 1 exactly for the naive no-change
#       forecast; the Theil MSE bias/variance/covariance proportions sum to 1.
#   (3) Property: the equal-weights combination beats the WORST individual model
#       on RMSE (seeded 3-model DGP); Granger–Ramanathan in-sample RMSE ≤ equal.
#
#   R reference (Rscript, base R):
#     dm.test <- function(e1,e2,alternative="two.sided",h=1,power=2){
#       d <- c(abs(e1)^power - abs(e2)^power)
#       d.cov <- acf(d,na.action=na.omit,lag.max=h-1,type="covariance",plot=FALSE)$acf[,,1]
#       n <- length(d); d.var <- sum(c(d.cov[1],2*d.cov[-1]))/n
#       STAT <- mean(d)/sqrt(d.var)
#       k <- ((n+1-2*h+(h/n)*(h-1))/n)^(1/2); STAT <- STAT*k
#       PVAL <- 2*pt(-abs(STAT), df=n-1); list(stat=STAT,p=PVAL) }
#     T<-100; t<-1:T
#     e1<-sin(0.3*t)+0.5*cos(0.1*t); e2<-0.8*sin(0.3*t+0.5)+0.2
#     -> h=1,power=1: DM=3.7679806064 p=0.0002797289
#        h=1,power=2: DM=4.6332224783 p=0.0000109800
#        h=4,power=1: DM=1.7155284767 p=0.0893765404
#        h=4,power=2: DM=2.0136524733 p=0.0467599124
#     actual<-2+0.5*sin(0.2*t)+cos(0.15*t); fc<-actual+e1; L=4 bartlett NW:
#        MZ a=1.0153821443 b=0.5072146708 Wald=56.6178338080 se_a=0.2016127303 se_b=0.0668885259
#     f1<-actual+e1; f2<-actual+e2; enc b2=0.8139118702 se=0.1795917105 t=4.5320124621

using Test, MacroEconometricModels, StatsAPI, Random, LinearAlgebra, Statistics

@testset "EV-39 Forecast Evaluation Suite" begin
    # Deterministic, cross-language-identical inputs
    t = collect(1.0:100.0)
    e1 = sin.(0.3 .* t) .+ 0.5 .* cos.(0.1 .* t)
    e2 = 0.8 .* sin.(0.3 .* t .+ 0.5) .+ 0.2
    actual = 2.0 .+ 0.5 .* sin.(0.2 .* t) .+ cos.(0.15 .* t)
    fc = actual .+ e1
    f1 = actual .+ e1
    f2 = actual .+ e2
    atol4 = 1e-4

    @testset "Diebold–Mariano vs R forecast::dm.test (HLN, t_{T-1})" begin
        r11 = test_diebold_mariano(e1, e2; h=1, loss=:ad)
        @test isapprox(r11.statistic, 3.7679806064; atol=atol4)
        @test isapprox(r11.pvalue,    0.0002797289; atol=atol4)

        r12 = test_diebold_mariano(e1, e2; h=1, loss=:se)
        @test isapprox(r12.statistic, 4.6332224783; atol=atol4)
        @test isapprox(r12.pvalue,    0.0000109800; atol=atol4)
        # 3-arg (actual, fc1, fc2) form matches 2-arg (e1, e2)
        r12_3 = test_diebold_mariano(actual, f1, f2; h=1, loss=:se)
        @test r12_3.statistic ≈ r12.statistic atol=1e-12

        r41 = test_diebold_mariano(e1, e2; h=4, loss=:ad)
        @test isapprox(r41.statistic, 1.7155284767; atol=atol4)
        @test isapprox(r41.pvalue,    0.0893765404; atol=atol4)

        r42 = test_diebold_mariano(e1, e2; h=4, loss=:se)
        @test isapprox(r42.statistic, 2.0136524733; atol=atol4)
        @test isapprox(r42.pvalue,    0.0467599124; atol=atol4)

        # StatsAPI + display
        @test MacroEconometricModels.StatsAPI.pvalue(r12) == r12.pvalue
        @test occursin("Diebold", sprint(show, r12))
    end

    @testset "DM without HLN uses N(0,1)" begin
        rt = test_diebold_mariano(e1, e2; h=1, loss=:se, hln=true)
        rn = test_diebold_mariano(e1, e2; h=1, loss=:se, hln=false)
        # HLN scales the h=1 stat by sqrt((n-1)/n)
        n = length(e1)
        @test isapprox(rt.statistic, rn.statistic * sqrt((n - 1) / n); rtol=1e-10)
        # normal p-value is smaller (thinner tails than t_{99})
        @test rn.pvalue < rt.pvalue
        # custom loss function equals :se
        rc = test_diebold_mariano(e1, e2; h=1, loss=(x -> x^2))
        @test isapprox(rc.statistic, rt.statistic; rtol=1e-12)
        @test rc.loss == :custom
    end

    @testset "DM alternatives" begin
        rg = test_diebold_mariano(e1, e2; h=1, loss=:se, alternative=:greater)
        rl = test_diebold_mariano(e1, e2; h=1, loss=:se, alternative=:less)
        rtwo = test_diebold_mariano(e1, e2; h=1, loss=:se, alternative=:two_sided)
        @test isapprox(rg.pvalue + rl.pvalue, 1.0; atol=1e-10)
        @test isapprox(rtwo.pvalue, 2 * rg.pvalue; atol=1e-10)   # positive stat
    end

    @testset "Point metrics + identities" begin
        ev = forecast_evaluate(actual, hcat(f1, f2); model_names=["m1", "m2"])
        @test ev.metrics == ["ME", "MAE", "RMSE", "MAPE", "sMAPE", "MASE", "U1", "U2"]
        @test size(ev.values) == (2, 8)

        # RMSE reconstruction
        rmse1 = sqrt(mean((actual .- f1).^2))
        k_rmse = findfirst(==("RMSE"), ev.metrics)
        @test isapprox(ev.values[1, k_rmse], rmse1; rtol=1e-12)

        # Theil MSE decomposition proportions sum to 1
        @test isapprox(sum(ev.decomp[1, :]), 1.0; atol=1e-10)
        @test isapprox(sum(ev.decomp[2, :]), 1.0; atol=1e-10)

        # Theil U2 == 1 EXACTLY for the naive no-change forecast fc_t = actual_{t-1}
        naive = vcat(actual[1], actual[1:end-1])
        evn = forecast_evaluate(actual, naive)
        k_u2 = findfirst(==("U2"), ev.metrics)
        @test isapprox(evn.values[1, k_u2], 1.0; atol=1e-12)

        # U1 bounded in [0,1]; MASE of a perfect forecast is 0
        k_u1 = findfirst(==("U1"), ev.metrics)
        @test 0 <= ev.values[1, k_u1] <= 1
        evp = forecast_evaluate(actual, actual)
        k_mase = findfirst(==("MASE"), ev.metrics)
        @test isapprox(evp.values[1, k_mase], 0.0; atol=1e-12)

        # Display + refs render
        @test occursin("Forecast Evaluation", sprint(show, ev))
        @test occursin("Theil", sprint(show, ev))
        @test !isempty(sprint(io -> refs(io, ev)))
    end

    @testset "MAPE/sMAPE zero-actual guard" begin
        a = [0.0, 1.0, 2.0, 3.0, 4.0]
        f = [0.1, 1.1, 1.9, 3.2, 3.8]
        ev = forecast_evaluate(a, f)
        k_mape = findfirst(==("MAPE"), ev.metrics)
        # T159: kept — finiteness (not Inf) IS the skip-contract for zero-actual rows.
        @test isfinite(ev.values[1, k_mape])   # zero-actual row skipped, not Inf
    end

    @testset "Mincer–Zarnowitz HAC Wald vs base-R sandwich (L=4)" begin
        mz = test_mincer_zarnowitz(actual, fc; lags=4, kernel=:bartlett)
        @test isapprox(mz.a, 1.0153821443; atol=atol4)
        @test isapprox(mz.b, 0.5072146708; atol=atol4)
        @test isapprox(mz.se[1], 0.2016127303; atol=atol4)
        @test isapprox(mz.se[2], 0.0668885259; atol=atol4)
        @test isapprox(mz.wald, 56.6178338080; atol=1e-3)
        @test isapprox(mz.fstat, 56.6178338080 / 2; atol=1e-3)
        @test occursin("Mincer", sprint(show, mz))

        # An (almost) efficient forecast: a≈0, b≈1, Wald small
        mz_eff = test_mincer_zarnowitz(actual, actual .+ 1e-6 .* e1; lags=0)
        @test isapprox(mz_eff.a, 0.0; atol=1e-3)
        @test isapprox(mz_eff.b, 1.0; atol=1e-3)
    end

    @testset "Forecast encompassing (HLN 1998) vs base-R" begin
        enc = test_encompassing(actual, f1, f2; lags=4, kernel=:bartlett)
        @test isapprox(enc.b2, 0.8139118702; atol=atol4)
        @test isapprox(enc.se_b2, 0.1795917105; atol=atol4)
        @test isapprox(enc.tstat, 4.5320124621; atol=atol4)
        @test enc.pvalue < 0.01   # f1 does NOT encompass f2 here
        @test occursin("Encompassing", sprint(show, enc))
    end

    @testset "Clark–West nested-model test" begin
        # Nested DGP: small = AR(0) mean forecast; big adds a (noisy) signal.
        rng = Random.Xoshiro(4477)
        T = 200
        x = randn(rng, T)
        y = 0.4 .* x .+ randn(rng, T)
        f_small = fill(mean(y), T)          # restricted
        f_big = 0.4 .* x                    # unrestricted (true signal)
        e_small = y .- f_small
        e_big = y .- f_big
        cw = test_clark_west(e_small, e_big; h=1)
        cw3 = test_clark_west(y, f_small, f_big; h=1)
        @test cw3.statistic ≈ cw.statistic atol=1e-12
        @test cw3.pvalue ≈ cw.pvalue atol=1e-12
        # The big model genuinely improves → CW should reject (one-sided greater)
        @test cw.statistic > 1.645
        @test cw.pvalue < 0.05
        @test occursin("Clark", sprint(show, cw))
        @test !isempty(sprint(io -> refs(io, cw)))
    end

    @testset "Forecast combination" begin
        rng = Random.Xoshiro(9931)
        T = 300
        truth = cumsum(randn(rng, T)) .* 0.1
        # 3 models with different error variances
        g1 = truth .+ 0.3 .* randn(rng, T)
        g2 = truth .+ 0.6 .* randn(rng, T)
        g3 = truth .+ 1.2 .* randn(rng, T)   # worst
        F = hcat(g1, g2, g3)

        rmse(f) = sqrt(mean((truth .- f).^2))
        indiv_rmse = [rmse(F[:, j]) for j in 1:3]
        worst = maximum(indiv_rmse)

        ceq = combine_forecasts(truth, F; method=:equal)
        @test isapprox(sum(ceq.weights), 1.0; atol=1e-12)
        @test all(ceq.weights .≈ 1/3)
        # PROPERTY: equal-weights beats the worst individual model on RMSE
        @test rmse(ceq.combined) < worst

        cbg = combine_forecasts(truth, F; method=:bates_granger)
        @test isapprox(sum(cbg.weights), 1.0; atol=1e-12)
        @test all(cbg.weights .> 0)
        # inverse-MSE: worst model gets the smallest weight
        @test argmin(cbg.weights) == argmax(cbg.mse)
        @test rmse(cbg.combined) < worst

        cgr = combine_forecasts(truth, F; method=:granger_ramanathan)
        @test isapprox(sum(cgr.weights), 1.0; atol=1e-8)
        # GR minimizes in-sample SSR s.t. sum(w)=1 → its RMSE ≤ equal-weights RMSE
        @test rmse(cgr.combined) <= rmse(ceq.combined) + 1e-8

        @test occursin("Combination", sprint(show, cgr))
        @test !isempty(sprint(io -> refs(io, cgr)))
    end

    @testset "plot_result renders" begin
        ev = forecast_evaluate(actual, hcat(f1, f2); model_names=["m1", "m2"])
        p = plot_result(ev; metric="RMSE")
        @test p isa MacroEconometricModels.PlotOutput
    end

    @testset "input validation" begin
        @test_throws DimensionMismatch test_diebold_mariano(e1, e2[1:end-1])
        @test_throws ArgumentError test_diebold_mariano(e1, e2; h=0)
        @test_throws ArgumentError combine_forecasts(actual, hcat(f1, f2); method=:bogus)
        @test_throws DimensionMismatch forecast_evaluate(actual, f1[1:end-1])
    end

    @testset "DIAG-04 constant and collinear forecast guards" begin
        @test_throws DataValidationError test_mincer_zarnowitz(actual, fill(1.5, length(actual)))
        @test_throws DataValidationError test_mincer_zarnowitz(actual, zeros(length(actual)))

        # TS1-M11: n < 3 in Mincer-Zarnowitz and n < 4 in Encompassing throw ArgumentError (no FDist DomainError)
        @test_throws ArgumentError test_mincer_zarnowitz([1.0], [1.0])
        @test_throws ArgumentError test_mincer_zarnowitz([1.0, 2.0], [1.0, 2.5])
        @test_throws ArgumentError test_encompassing([1.0, 2.0, 3.0], [1.1, 1.9, 3.2], [0.9, 2.2, 2.8])

        @test_throws DataValidationError test_encompassing(actual, fill(1.0, length(actual)), f2)
        @test_throws DataValidationError test_encompassing(actual, f1, fill(2.0, length(actual)))
        @test_throws DataValidationError test_encompassing(actual, f1, f1)
        @test_throws DataValidationError test_encompassing(actual, f1, f1 .+ 3.0)

        err_enc = try
            test_encompassing(actual, f1, 2.0 .* f1 .+ 1.0)
            nothing
        catch e
            e
        end
        @test err_enc isa SingularSystemError
        @test err_enc.cond !== nothing
    end

    @testset "RPT-04 unified forecast test displays (#974)" begin
        dm = test_diebold_mariano(e1, e2; h=1, loss=:se)
        mz = test_mincer_zarnowitz(actual, fc; lags=4, kernel=:bartlett)
        enc = test_encompassing(actual, f1, f2; lags=4, kernel=:bartlett)
        rng = Random.Xoshiro(97403)
        x = randn(rng, 200)
        y = 0.5 .* x .+ randn(rng, 200)
        f_s = fill(mean(y), 200)
        f_b = 0.5 .* x
        cw = test_clark_west(y .- f_s, y .- f_b; h=1)

        for obj in (dm, cw, mz, enc)
            s = sprint(show, obj)
            @test occursin("Null hypothesis (H₀)", s)
            @test occursin("Alternative (H₁)", s)
            @test occursin("P-value", s)
            @test occursin("Conclusion", s)
            @test !occursin(r"-0\.0+(?![0-9])", s)
            @test !occursin(r"\b(?:true|false)\b", s)
            for be in (:text, :latex, :html)
                out_be = with_display_backend(be) do
                    sprint(show, obj)
                end
                @test !isempty(strip(out_be))
            end
        end

        for (pv, star_tok, lvl_tok) in (
            (0.002, "***", "1% significance level"),
            (0.030, "**",  "5% significance level"),
            (0.075, "*",   "10% significance level"),
            (0.550, "",    "Fail to reject H₀ at 10% significance level"),
        )
            s_dm = sprint(show, MacroEconometricModels.DMTestResult{Float64}(2.5, pv, 0.1, 0.2, 1, :se, true, :two_sided, 100))
            @test occursin(lvl_tok, s_dm)
            !isempty(star_tok) && @test occursin(star_tok, s_dm)
        end
    end

    @testset "Wave 2 Econometric Rigor: Kernels, GR Zero-Forecast Guard & Pillar 4 MC" begin
        @testset "TS1-M4: All 5 DM/CW kernels & horizon/sample guards" begin
            for kern in (:rectangular, :bartlett, :parzen, :qs, :tukey_hanning)
                rdm = test_diebold_mariano(e1, e2; h=4, loss=:se, kernel=kern)
                @test isfinite(rdm.statistic) && 0.0 <= rdm.pvalue <= 1.0
                rcw = test_clark_west(e1, e2; h=4, kernel=kern)
                @test isfinite(rcw.statistic) && 0.0 <= rcw.pvalue <= 1.0
            end
            @test_throws ArgumentError test_diebold_mariano(e1, e2; h=4, kernel=:bogus)
            @test_throws ArgumentError test_clark_west(e1, e2; h=4, kernel=:bogus)
            @test_throws ArgumentError test_diebold_mariano([1.0], [2.0]; h=1)
            @test_throws ArgumentError test_diebold_mariano(e1[1:4], e2[1:4]; h=4)
            @test_throws ArgumentError test_clark_west([1.0], [2.0]; h=1)
            @test_throws ArgumentError test_clark_west(e1[1:4], e2[1:4]; h=4)
        end

        @testset "TS1-M11: Granger-Ramanathan zero & collinear forecasts never return NaN" begin
            y4 = [1.0, 2.0, 3.0, 4.0]
            # All-zero forecast matrix previously produced [NaN, NaN] weights
            cz = combine_forecasts(y4, zeros(4, 2); method=:granger_ramanathan)
            @test all(isfinite, cz.weights)
            @test sum(cz.weights) ≈ 1.0 atol=1e-12
            @test cz.weights ≈ [0.5, 0.5] atol=1e-12

            # Identical (rank-deficient) forecast columns produce valid minimum-norm weights summing to 1
            f_col = [1.1, 2.2, 2.8, 4.1]
            cc = combine_forecasts(y4, hcat(f_col, f_col); method=:granger_ramanathan)
            @test all(isfinite, cc.weights)
            @test sum(cc.weights) ≈ 1.0 atol=1e-12
            @test cc.weights ≈ [0.5, 0.5] atol=1e-12

            # Pillar 3: exact scale invariance of combination weights under (y, F) -> (100y, 100F)
            rng = Xoshiro(20350)
            y_sc = randn(rng, 100)
            F_sc = hcat(y_sc .+ 0.3 .* randn(rng, 100), y_sc .+ 0.6 .* randn(rng, 100))
            for meth in (:equal, :bates_granger, :granger_ramanathan)
                c1 = combine_forecasts(y_sc, F_sc; method=meth)
                c2 = combine_forecasts(100.0 .* y_sc, 100.0 .* F_sc; method=meth)
                @test c2.weights ≈ c1.weights atol=1e-10
            end
        end

        @testset "Pillar 4: Monte Carlo null size & power for DM, MZ, and Encompassing" begin
            rng = Xoshiro(20351)
            n_rep = 80
            T_mc = 150
            rej_dm_h0 = 0
            rej_mz_h0 = 0
            rej_enc_h0 = 0
            for _ in 1:n_rep
                e_a = randn(rng, T_mc)
                e_b = randn(rng, T_mc)
                test_diebold_mariano(e_a, e_b; h=1, loss=:se).pvalue < 0.05 && (rej_dm_h0 += 1)
                f_opt = randn(rng, T_mc)
                y_opt = f_opt .+ randn(rng, T_mc)
                test_mincer_zarnowitz(y_opt, f_opt; lags=0).pvalue_wald < 0.05 && (rej_mz_h0 += 1)
                # Under H₀ (f1 encompasses f2): f2 = f1 + pure noise
                f_noisy = f_opt .+ 0.8 .* randn(rng, T_mc)
                test_encompassing(y_opt, f_opt, f_noisy; lags=0).pvalue < 0.05 && (rej_enc_h0 += 1)
            end
            @test 0.0 <= rej_dm_h0 / n_rep <= 0.14
            @test 0.0 <= rej_mz_h0 / n_rep <= 0.14
            @test 0.0 <= rej_enc_h0 / n_rep <= 0.14

            # Power under clear alternatives
            rej_dm_h1 = 0
            rej_mz_h1 = 0
            for _ in 1:40
                e_good = 0.5 .* randn(rng, T_mc)
                e_bad = 1.2 .* randn(rng, T_mc)
                test_diebold_mariano(e_good, e_bad; h=1, loss=:se).pvalue < 0.05 && (rej_dm_h1 += 1)
                f_bias = randn(rng, T_mc)
                y_bias = 0.6 .+ 1.4 .* f_bias .+ randn(rng, T_mc)
                test_mincer_zarnowitz(y_bias, f_bias; lags=0).pvalue_wald < 0.05 && (rej_mz_h1 += 1)
            end
            @test rej_dm_h1 / 40 >= 0.90
            @test rej_mz_h1 / 40 >= 0.90
        end

        @testset "Wave 4B F5: FCEval _validate_data (NaN/Inf rejection)" begin
            rng = Xoshiro(20425)
            a_ok = randn(rng, 40)
            f1_ok = randn(rng, 40)
            f2_ok = randn(rng, 40)
            bad_nan = copy(f1_ok); bad_nan[7] = NaN
            bad_inf = copy(f1_ok); bad_inf[7] = Inf
            F_nan = hcat(bad_nan, f2_ok)
            F_inf = hcat(f1_ok, bad_inf)

            for (bv, Fm) in ((bad_nan, F_nan), (bad_inf, F_inf))
                @test_throws DataValidationError combine_forecasts(bv, hcat(f1_ok, f2_ok))
                @test_throws DataValidationError combine_forecasts(a_ok, Fm)
                @test_throws DataValidationError forecast_evaluate(bv, f1_ok)
                @test_throws DataValidationError forecast_evaluate(a_ok, bv)
                @test_throws DataValidationError forecast_evaluate(a_ok, Fm)
                @test_throws DataValidationError forecast_evaluate(a_ok, f1_ok; insample=bv)
                @test_throws DataValidationError test_diebold_mariano(bv, f2_ok)
                @test_throws DataValidationError test_diebold_mariano(f1_ok, bv)
                @test_throws DataValidationError test_diebold_mariano(bv, f1_ok, f2_ok)
                @test_throws DataValidationError test_clark_west(bv, f2_ok)
                @test_throws DataValidationError test_clark_west(f1_ok, bv)
                @test_throws DataValidationError test_clark_west(bv, f1_ok, f2_ok)
            end
        end

        @testset "v2.2.2 regressions: EMP-061 Bartlett fallback & EMP-069 Theil scale invariance" begin
            # EMP-061: strongly negatively autocorrelated h=2 differentials yield V_rect < 0 and V_bart > 0
            n_dm = 120
            d_neg = [isodd(t) ? -0.4 : 0.4 for t in 1:n_dm] .+ 0.02
            @test MacroEconometricModels._dm_lrvar(d_neg, 2; kernel=:rectangular) < 0.0
            @test MacroEconometricModels._dm_lrvar(d_neg, 2; kernel=:bartlett) > 0.0
            e1_neg = sqrt.(1.0 .+ d_neg)
            e2_neg = ones(n_dm)
            dm_fb = @test_logs (:warn,) match_mode = :any test_diebold_mariano(e1_neg, e2_neg; h=2)
            dm_ba = test_diebold_mariano(e1_neg, e2_neg; h=2, kernel=:bartlett)
            @test isfinite(dm_fb.statistic)
            @test dm_fb.statistic ≈ dm_ba.statistic rtol=1e-12
            @test dm_fb.lrvar ≈ dm_ba.lrvar rtol=1e-12
            # Identical forecasts (zero variance) still throw ArgumentError
            @test_throws ArgumentError test_diebold_mariano(e2_neg, e2_neg; h=2)
            # Clark-West fallback: e_s = 1.0, e_b = 1.0 - 0.5*d_neg => f̂_t = 2*e_s*(e_s - e_b) = d_neg
            cw_fb = @test_logs (:warn,) match_mode = :any test_clark_west(e2_neg, 1.0 .- 0.5 .* d_neg; h=2)
            cw_ba = test_clark_west(e2_neg, 1.0 .- 0.5 .* d_neg; h=2, kernel=:bartlett)
            @test isfinite(cw_fb.statistic)
            @test cw_fb.statistic ≈ cw_ba.statistic rtol=1e-12
            @test cw_fb.lrvar ≈ cw_ba.lrvar rtol=1e-12

            # EMP-069: Theil MSE decomposition & U1/U2/MASE stay exact on 1e-5 decimal-scale errors
            ev_0 = forecast_evaluate(actual, f1)
            ev_sm = forecast_evaluate(1e-5 .* actual, 1e-5 .* f1)
            @test isapprox(sum(ev_sm.decomp[1, :]), 1.0; atol=1e-10)
            @test ev_sm.decomp ≈ ev_0.decomp atol=1e-10
            for idx in (findfirst(==("MASE"), ev_0.metrics),
                        findfirst(==("U1"), ev_0.metrics),
                        findfirst(==("U2"), ev_0.metrics))
                @test ev_sm.values[1, idx] ≈ ev_0.values[1, idx] rtol=1e-10
            end
        end
    end
end
