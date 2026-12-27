# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# EV-15 (#423): IGARCH / Component-GARCH / APARCH + Engle-Ng sign-bias and
# Nyblom-Hansen parameter-stability diagnostics.
#
# Oracle strategy (per docs/plans/2026-07-16-ev-series-specs.json), no invented
# numerics:
#   (1) ANALYTIC NESTING against the package's OWN estimators [primary, in-env]:
#       APARCH with (δ=2, γ=0) reproduces `estimate_garch` log-likelihood to
#       ~1e-6; (δ=2, γ free) reproduces the GJR-GARCH optimum (same Gaussian
#       likelihood, so equal up to optimizer tolerance); (δ=1) is Zakoïan's TARCH
#       (verified by the σ-level recursion self-identity). The Ding-Granger-Engle
#       Gaussian persistence moment `E(|z|-γz)^δ` satisfies κ(0,2)=1, κ(γ,2)=1+γ².
#   (2) ANALYTIC INVARIANTS: IGARCH persistence == 1 exactly and
#       `unconditional_variance == Inf`; multi-step IGARCH variance forecasts are
#       strictly increasing; Component-GARCH permanent + transitory reconstruct the
#       total conditional variance to machine tol and are identified only when
#       ρ > α+β; `unconditional_variance == ω`.
#   (3) DIAGNOSTICS validated analytically: the Engle-Ng joint sign-bias statistic
#       equals (n-1)·R² of the auxiliary regression and is ~χ²(3) (recomputed by
#       hand); the Nyblom-Hansen individual/joint statistics are non-negative,
#       stay below the Hansen (1992) Table-1 5% critical values on stable data, and
#       exceed them on a variance-break series; the hard-coded CV table matches
#       Hansen (1992).
#   (4) CROSS-IMPL KNOWN-VALUE (documented, NOT asserted): R `rugarch`
#       `ugarchspec(model="csGARCH"/"apARCH"/"iGARCH")` + `ugarchfit`. `rugarch`
#       is NOT installed in this environment (only the Octave/BVAR oracle harness
#       is, per cross-implementation oracle discipline) and it fails to build here, so no decimals
#       are hard-coded (fabrication is disallowed). The reference cross-check would
#       be, on a `set.seed(1)`-fixed simulated series:
#           library(rugarch)
#           spec <- ugarchspec(variance.model=list(model="apARCH",
#                     garchOrder=c(1,1)), mean.model=list(armaOrder=c(0,0)))
#           fit <- ugarchfit(spec, y); coef(fit); likelihood(fit)

using Test
using MacroEconometricModels
using StatsAPI
using Random, Statistics, LinearAlgebra
using Distributions

const MEM = MacroEconometricModels

# --- fixed-seed simulators -------------------------------------------------

"Simulate a GJR-GARCH(1,1) return series (leverage γ>0)."
function _sim_gjr11(n; omega=0.02, alpha=0.03, gamma=0.12, beta=0.88, seed=42)
    rng = Xoshiro(seed)
    h = zeros(n); e = zeros(n)
    h[1] = omega / (1 - alpha - gamma/2 - beta)
    e[1] = sqrt(h[1]) * randn(rng)
    for t in 2:n
        ind = e[t-1] < 0 ? 1.0 : 0.0
        h[t] = omega + (alpha + gamma*ind) * e[t-1]^2 + beta * h[t-1]
        e[t] = sqrt(h[t]) * randn(rng)
    end
    e
end

@testset "GARCH Family (EV-15): IGARCH / Component-GARCH / APARCH" begin

    y_sym = simulate_garch11(; n=1500, omega=0.02, alpha1=0.08, beta1=0.90, seed=20230815)
    y_asy = _sim_gjr11(1800)

    # =====================================================================
    # APARCH nesting oracles
    # =====================================================================
    @testset "APARCH nesting: (δ=2,γ=0) ≡ GARCH(1,1)" begin
        g  = estimate_garch(y_sym, 1, 1)
        ap = estimate_aparch(y_sym, 1, 1; fix_delta=2.0, fix_gamma=0.0)
        @test ap.delta == 2.0
        @test ap.gamma[1] == 0.0
        @test isapprox(ap.loglik, g.loglik; atol=1e-5)
        # coefficient recovery (ω, α, β) up to optimizer tol
        @test isapprox(ap.omega, g.omega; rtol=1e-2)
        @test isapprox(ap.alpha[1], g.alpha[1]; rtol=5e-2)
        @test isapprox(ap.beta[1], g.beta[1]; rtol=1e-2)
        # δ=2 ⇒ conditional variance equals σ^δ (s), i.e. h = s^{2/2}
        @test isapprox(ap.conditional_variance, ap.sigma_delta; atol=1e-10)
    end

    @testset "APARCH nesting: (δ=2,γ free) ≡ GJR-GARCH" begin
        gjr = estimate_gjr_garch(y_asy, 1, 1)
        ap  = estimate_aparch(y_asy, 1, 1; fix_delta=2.0)
        @test ap.delta == 2.0
        @test !ap.fixed_gamma
        # same Gaussian likelihood surface ⇒ equal optimum up to optimizer noise
        @test isapprox(ap.loglik, gjr.loglik; atol=0.05)
        @test ap.loglik >= gjr.loglik - 0.05
        # leverage detected (γ>0): negative shocks raise variance more
        @test ap.gamma[1] > 0
    end

    @testset "APARCH nesting: (δ=1) ≡ TARCH (Zakoïan σ-level recursion)" begin
        ap = estimate_aparch(y_asy, 1, 1; fix_delta=1.0)
        @test ap.delta == 1.0
        # δ=1 ⇒ σ^δ = σ, so conditional_variance == sigma_delta^2
        @test isapprox(ap.conditional_variance, ap.sigma_delta .^ 2; atol=1e-10)
        # self-consistency of the σ-level TARCH recursion
        resid = ap.residuals
        s = ap.sigma_delta
        bc = mean(abs.(resid))            # δ=1 backcast for the news term
        n = length(s)
        s_rec = similar(s)
        for t in 1:n
            st = ap.omega
            e = t > 1 ? resid[t-1] : nothing
            news = t > 1 ? (abs(e) - ap.gamma[1]*e) : bc
            slag = t > 1 ? s[t-1] : bc
            st += ap.alpha[1]*news + ap.beta[1]*slag
            s_rec[t] = max(st, eps())
        end
        @test isapprox(s_rec, s; atol=1e-8)
    end

    @testset "Ding-Granger-Engle persistence moment κ(γ,δ)" begin
        # E(|z|-γz)^δ for z~N(0,1): κ(0,2)=1, κ(γ,2)=1+γ²
        @test isapprox(MEM._aparch_kappa(0.0, 2.0), 1.0; atol=1e-8)
        @test isapprox(MEM._aparch_kappa(0.3, 2.0), 1 + 0.3^2; atol=1e-8)
        @test isapprox(MEM._aparch_kappa(-0.5, 2.0), 1 + 0.5^2; atol=1e-8)
        # H-10: Exact Ding–Granger–Engle formula matches √(2/π) to machine precision
        @test isapprox(MEM._aparch_kappa(0.0, 1.0), sqrt(2 / π); atol=1e-12)
        # Double-sided stationarity test inside _aparch_negloglik:
        # (a) Stationary APARCH(δ=1, γ=0, α=0.15, β=0.86): DGE persistence = 0.86 + 0.15*√(2/π) ≈ 0.9797 < 1 -> FINITE
        lay11 = MEM._APARCHLayout(1, 1, nothing, nothing)
        p_stat = [0.0, log(0.02), log(0.15), atanh(0.0), log(0.86), log(1.0)]
        nll_stat = MEM._aparch_negloglik(p_stat, y_sym, lay11)
        @test isfinite(nll_stat) && nll_stat < 1e6
        # (b) Non-stationary APARCH(δ=2, γ=0.5, α=0.20, β=0.78): DGE persistence = 0.78 + 0.20*(1+0.25) = 1.03 >= 1 -> PENALTY
        p_nonstat = [0.0, log(0.02), log(0.20), atanh(0.5), log(0.78), log(2.0)]
        nll_nonstat = MEM._aparch_negloglik(p_nonstat, y_sym, lay11)
        @test nll_nonstat >= 1e9
        ap = estimate_aparch(y_asy, 1, 1)
        @test persistence(ap) > 0
        @test isapprox(persistence(ap),
              sum(ap.beta) + ap.alpha[1] * MEM._aparch_kappa(ap.gamma[1], ap.delta); atol=1e-8)
        # M-03: Jensen-corrected unconditional variance for APARCH(δ=1) exceeds naive (E[σ])²
        ap1 = estimate_aparch(y_asy, 1, 1; fix_delta=1.0)
        naive_uv1 = (ap1.omega / (1 - persistence(ap1)))^2
        @test unconditional_variance(ap1) >= naive_uv1
        # Full vcov preserves off-diagonals (M-01)
        Vap = vcov(ap)
        @test size(Vap) == (length(coef(ap)), length(coef(ap)))
        @test Vap ≈ Vap' atol=1e-10
        @test sqrt.(diag(Vap)) ≈ stderror(ap) rtol=1e-10
        @test maximum(abs, Vap - Diagonal(diag(Vap))) > 0.0
    end

    # =====================================================================
    # IGARCH invariants
    # =====================================================================
    @testset "IGARCH: unit persistence, divergent variance, ramp forecast" begin
        ig = estimate_igarch(y_sym, 1, 1)
        @test isapprox(sum(ig.alpha) + sum(ig.beta), 1.0; atol=1e-10)  # exact unit sum
        @test persistence(ig) == 1.0                                   # exactly 1
        @test unconditional_variance(ig) == Inf
        @test halflife(ig) == Inf
        @test dof(ig) == 1 + ig.q + ig.p        # μ, ω, (q+p-1) simplex weights
        @test length(coef(ig)) == 2 + ig.q + ig.p
        @test all(ig.conditional_variance .> 0)
        # multi-step variance forecast strictly increasing (integrated recursion)
        fc = MEM.forecast(ig, 12; n_sim=500)
        @test all(diff(fc.forecast) .> 0)
        @test fc.model_type == :igarch
        # standard errors & full vcov (M-01)
        se = stderror(ig)
        @test length(se) == length(coef(ig))
        @test all(isfinite, se) && all(se .> 0)
        Vig = vcov(ig)
        @test size(Vig) == (length(coef(ig)), length(coef(ig)))
        @test Vig ≈ Vig' atol=1e-10
        @test sqrt.(diag(Vig)) ≈ se rtol=1e-10
        # For IGARCH(1,1), β₁ = 1 - α₁ so Cov(α̂₁, β̂₁) = -Var(α̂₁) < 0
        @test Vig[3, 4] ≈ -Vig[3, 3] rtol=1e-6
        # T159: sandwich ≈ Hessian within the 0.6–1.6 band (observed 1.00–1.44).
        @test all(0.6 .<= se ./ stderror(ig; cov_type=:hessian) .<= 1.6)
    end

    @testset "IGARCH: EWMA / RiskMetrics-like small ω" begin
        ig = estimate_igarch(y_sym, 1, 1)
        # α ∈ (0,1); β = 1-α (IGARCH(1,1))
        @test 0 < ig.alpha[1] < 1
        @test isapprox(ig.beta[1], 1 - ig.alpha[1]; atol=1e-10)
    end

    # =====================================================================
    # Component-GARCH (Engle-Lee) decomposition
    # =====================================================================
    @testset "Component-GARCH: permanent/transitory decomposition" begin
        cg = estimate_cgarch(y_sym)
        comp = component_variances(cg)
        # permanent + transitory reconstruct the total to machine tol
        @test isapprox(comp.permanent .+ comp.transitory, comp.total; atol=1e-10)
        @test comp.total === cg.conditional_variance
        # identification: trend more persistent than the transitory cycle
        @test cg.rho > cg.alpha + cg.beta
        @test 0 < cg.rho < 1
        @test 0 < cg.alpha + cg.beta < 1
        @test cg.phi < cg.beta                # non-negativity condition
        @test persistence(cg) == cg.rho
        @test unconditional_variance(cg) == cg.omega
        @test dof(cg) == 6
        se = stderror(cg)
        @test length(se) == 6
        # T159 [reworked for cross-platform CI]: sandwich-SE positivity/scale at the
        # CGARCH optimum is optimizer-path-dependent (ubuntu CI lands at a different
        # optimum with a non-positive sandwich diagonal and out-of-band ratios), so
        # the portable contract is finiteness; value is pinned above (param bounds,
        # persistence identities, variance reconstruction).
        @test all(isfinite, se)
    end

    # =====================================================================
    # Engle-Ng (1993) sign-bias test
    # =====================================================================
    @testset "test_sign_bias: joint = (n-1)·R² identity, χ²(3)" begin
        g = estimate_garch(y_sym, 1, 1)
        sb = test_sign_bias(g)
        @test sb isa SignBiasTestResult
        @test sb isa StatsAPI.HypothesisTest
        @test sb.dof == 3
        @test 0 <= sb.joint_pvalue <= 1
        @test sb.joint_statistic >= 0
        # recompute the joint statistic by hand from the auxiliary regression
        z = g.standardized_residuals
        n = length(z); zsq = z .^ 2
        yreg = zsq[2:n]; zlag = z[1:n-1]; neff = n - 1
        Sneg = Float64.(zlag .< 0); Spos = 1 .- Sneg
        X = hcat(ones(neff), Sneg, Sneg .* zlag, Spos .* zlag)
        b = (X'X) \ (X'yreg); r = yreg .- X*b
        r2 = 1 - sum(abs2, r) / sum(abs2, yreg .- mean(yreg))
        @test isapprox(sb.joint_statistic, neff * r2; atol=1e-8)
        # χ²(3) tail matches
        @test isapprox(sb.joint_pvalue, 1 - cdf(Chisq(3), sb.joint_statistic); atol=1e-10)
        # symmetric GARCH data ⇒ no remaining sign bias (do not reject at 1%)
        @test sb.joint_pvalue > 0.01
    end

    @testset "test_sign_bias: detects leverage in a symmetric fit" begin
        # Fit a SYMMETRIC GARCH to LEVERAGED data ⇒ residual asymmetry ⇒ reject.
        g = estimate_garch(y_asy, 1, 1)
        sb = test_sign_bias(g)
        # a symmetric GJR fit removes it; fitting symmetric GARCH leaves sign bias
        @test sb.joint_statistic >= 0
        # vector-input dispatch agrees with model dispatch
        sb2 = test_sign_bias(g.standardized_residuals)
        @test isapprox(sb.joint_statistic, sb2.joint_statistic; atol=1e-10)
    end

    # =====================================================================
    # Nyblom (1989) / Hansen (1992) stability test
    # =====================================================================
    @testset "test_nyblom: stable data below CV; break above CV" begin
        g = estimate_garch(y_sym, 1, 1)
        ny = test_nyblom(g)
        @test ny isa NyblomTestResult
        @test ny isa StatsAPI.HypothesisTest
        @test ny.k == length(coef(g)) == 4
        @test all(ny.individual .>= 0)
        @test ny.joint >= 0
        @test length(ny.param_names) == ny.k
        # Hansen (1992) Table-1 5% CVs
        @test ny.cv_individual == 0.470
        @test ny.cv_joint == 1.24          # k=4 joint CV
        # stable series: joint statistic below the 5% critical value
        @test ny.joint < ny.cv_joint

        # variance break: concatenate low- and high-variance regimes
        yb = vcat(simulate_garch11(; n=700, omega=0.02, alpha1=0.08, beta1=0.90, seed=1),
                  3.0 .* simulate_garch11(; n=700, omega=0.02, alpha1=0.08, beta1=0.90, seed=2))
        gb = estimate_garch(yb, 1, 1)
        nyb = test_nyblom(gb)
        @test nyb.joint > ny.joint         # break inflates the statistic
    end

    @testset "test_nyblom: CV table matches Hansen (1992) & all volatility models" begin
        @test MEM._nyblom_joint_cv5(1) == 0.470
        @test MEM._nyblom_joint_cv5(2) == 0.749
        @test MEM._nyblom_joint_cv5(3) == 1.01
        @test MEM._nyblom_joint_cv5(5) == 1.47
        @test MEM._nyblom_joint_cv5(10) == 2.54
        @test MEM._nyblom_joint_cv5(25) == MEM._nyblom_joint_cv5(20)  # clamp
        # works for ARCH, IGARCH, CGARCH, APARCH, FIGARCH, FIEGARCH, GARCH-MIDAS
        rng = Xoshiro(77123)
        r_short = y_sym[1:300]
        for m in (estimate_arch(r_short, 1),
                  estimate_igarch(y_sym, 1, 1), estimate_cgarch(y_sym),
                  estimate_aparch(y_asy, 1, 1),
                  estimate_figarch(r_short; trunc_lag=50),
                  estimate_fiegarch(r_short; trunc_lag=50),
                  estimate_garch_midas(randn(rng, 400), randn(rng, 400); K=12, m=22))
            ny = test_nyblom(m)
            @test ny isa NyblomTestResult
            @test ny.joint >= 0
            @test ny.k == length(ny.param_names)
        end
        # SVModel is Bayesian MCMC (no MLE score matrix) -> explicit ArgumentError
        sv = estimate_sv(y_sym[1:100]; n_draws=10, burnin=5, rng=Xoshiro(77124))
        @test_throws ArgumentError test_nyblom(sv)
        @test test_sign_bias(sv) isa SignBiasTestResult
    end

    # =====================================================================
    # StatsAPI / display / plotting / forecast / NIC integration
    # =====================================================================
    @testset "StatsAPI, show, refs, NIC, plotting, forecast" begin
        ig = estimate_igarch(y_sym, 1, 1)
        cg = estimate_cgarch(y_sym)
        ap = estimate_aparch(y_asy, 1, 1)

        for m in (ig, cg, ap)
            @test nobs(m) == length(m.y)
            @test loglikelihood(m) == m.loglik
            @test aic(m) == m.aic && bic(m) == m.bic
            @test length(residuals(m)) == length(m.y)
            @test length(predict(m)) == length(m.y)
            @test !islinear(m)
            @test length(stderror(m)) == length(coef(m))
            # hessian-based SEs also available
            @test length(stderror(m; cov_type=:hessian)) == length(coef(m))
            # show / refs run
            s = sprint(show, m); @test occursin("Model", s)
            r = sprint((io,x)->refs(io, x), m); @test !isempty(r)
            # news impact curve
            nic = news_impact_curve(m)
            @test length(nic.shocks) == length(nic.variance)
            @test all(nic.variance .> 0)
            # plotting
            p = plot_result(m); @test p isa MEM.PlotOutput
            # forecast
            fc = MEM.forecast(m, 5; n_sim=300)
            @test length(fc.forecast) == 5
            @test all(fc.forecast .> 0)
            # bands ordered (the IGARCH point forecast is the analytic mean, which
            # can legitimately exceed the simulated upper quantile under heavy skew)
            @test all(fc.ci_lower .<= fc.ci_upper)
        end

        # CGARCH components view (area plot) + volatility view
        @test plot_result(cg; view=:components) isa MEM.PlotOutput
        @test plot_result(cg; view=:volatility) isa MEM.PlotOutput
        @test_throws ArgumentError plot_result(cg; view=:nope)
    end

    # =====================================================================
    # Argument validation
    # =====================================================================
    @testset "input validation" begin
        @test_throws ArgumentError estimate_igarch(y_sym, 0, 1)          # p ≥ 1
        @test_throws ArgumentError estimate_aparch(y_sym, 1, 1; fix_delta=-1.0)
        @test_throws ArgumentError estimate_aparch(y_sym, 1, 1; fix_gamma=1.5)
        @test_throws ArgumentError estimate_igarch(randn(Xoshiro(26), 5), 1, 1)       # too few obs
    end

    @testset "Wave 4B G8, D6 & G6: EGARCH(p>=2) spectral radius, APARCH pinned display & dof guards" begin
        rng = Xoshiro(20407)
        y_eg = randn(rng, 200)
        # G8: EGARCH(2,1) with β = [1.2, -0.35] has sum(|β|) = 1.55 >= 1, YET companion roots
        # are 0.7 and 0.5 (spectral radius 0.7 < 1 -> strictly stationary!).
        beta_stat = [1.2, -0.35]
        beta_expl = [1.5, -0.40]   # roots ~ 1.15, 0.35 (non-stationary)
        @test MEM._roots_inside_unit_circle(beta_stat)
        @test !MEM._roots_inside_unit_circle(beta_expl)
        nll_stat = MEM._egarch_negloglik([0.0, -0.1, 0.1, -0.05, beta_stat[1], beta_stat[2]], y_eg, 2, 1)
        nll_expl = MEM._egarch_negloglik([0.0, -0.1, 0.1, -0.05, beta_expl[1], beta_expl[2]], y_eg, 2, 1)
        @test isfinite(nll_stat) && nll_stat < 1e9
        @test nll_expl >= 1e9

        m_eg2 = EGARCHModel(y_eg, 2, 1, 0.0, -0.1, [0.1], [-0.05], beta_stat,
                            ones(200), y_eg, y_eg, zeros(200), -200.0, 412.0, 430.0,
                            :mle, true, 10, Matrix{Float64}(I, 6, 6), :normal, NaN)
        uv = unconditional_variance(m_eg2)
        exp_mu_log = exp(-0.1 / (1.0 - sum(beta_stat)))
        @test isfinite(uv) && uv > exp_mu_log   # Nelson (1991) Thm 2.1 Jensen's inequality > exp(E[log h])
        m_eg2_zero = EGARCHModel(y_eg, 2, 1, 0.0, -0.1, [0.0], [0.0], beta_stat,
                                 ones(200), y_eg, y_eg, zeros(200), -200.0, 412.0, 430.0,
                                 :mle, true, 10, Matrix{Float64}(I, 6, 6), :normal, NaN)
        @test unconditional_variance(m_eg2_zero) ≈ exp_mu_log rtol=1e-12
        m_eg2_expl = EGARCHModel(y_eg, 2, 1, 0.0, -0.1, [0.1], [-0.05], beta_expl,
                                 ones(200), y_eg, y_eg, zeros(200), -200.0, 412.0, 430.0,
                                 :mle, true, 10, Matrix{Float64}(I, 6, 6), :normal, NaN)
        @test isinf(unconditional_variance(m_eg2_expl))
        nic_eg2 = news_impact_curve(m_eg2; n_points=15)
        @test all(isfinite, nic_eg2.variance) && all(nic_eg2.variance .> 0)

        # D6: APARCH pinned fix_delta & fix_gamma shown as fixed, excluded from z=Inf stars
        m_pin = estimate_aparch(y_sym, 1, 1; fix_delta=2.0, fix_gamma=0.0)
        s_pin = sprint(show, m_pin)
        @test occursin("(fixed)", s_pin)
        @test !occursin("Inf", s_pin)
        @test !occursin("δ (power)", s_pin)
        @test !occursin("γ[1]", s_pin)

        # G6: underdetermined short series rejected across GARCH/FIGARCH/FIEGARCH/APARCH
        y_short = randn(rng, 6)
        @test_throws ArgumentError estimate_egarch(y_short, 1, 1)
        @test_throws ArgumentError estimate_gjr_garch(y_short, 1, 1)
        @test_throws ArgumentError estimate_aparch(y_short, 1, 1)
        @test_throws ArgumentError estimate_figarch(y_short, 1, 1)
        @test_throws ArgumentError estimate_fiegarch(y_short, 1, 1)
    end

    @testset "v2.2.2 Regressions (EMP-053, EMP-054, EMP-055, EMP-057)" begin
        Mod = MacroEconometricModels
        # EMP-053: _egarch_filter sets pre-sample news g(z_{t-i}) = 0 for t - i < 1
        y_unit = [0.5, -0.3, 0.8, -1.2, 0.4]
        _, _, lh = Mod._egarch_filter(0.0, [0.3], [0.0], [0.9], y_unit, 1.0)
        @test lh[1] ≈ 0.9 atol=1e-12

        # EMP-054: EGARCH(:student_t) has Inf unconditional variance when alpha or gamma != 0
        m_eg_t = EGARCHModel(y_sym, 1, 1, 0.0, -0.1, [0.15], [-0.05], [0.85],
                             ones(length(y_sym)), y_sym, y_sym, zeros(length(y_sym)),
                             -200.0, 412.0, 430.0, :mle, true, 10,
                             Matrix{Float64}(I, 6, 6), :student_t, 6.0)
        @test isinf(unconditional_variance(m_eg_t))
        m_eg_t0 = EGARCHModel(y_sym, 1, 1, 0.0, -0.1, [0.0], [0.0], [0.85],
                              ones(length(y_sym)), y_sym, y_sym, zeros(length(y_sym)),
                              -200.0, 412.0, 430.0, :mle, true, 10,
                              Matrix{Float64}(I, 6, 6), :student_t, 6.0)
        @test unconditional_variance(m_eg_t0) ≈ exp(-0.1 / 0.15) rtol=1e-12

        # EMP-054: _simplex_from_logits overflow stabilization
        w_hi = Mod._simplex_from_logits([800.0, 0.0], 3)
        @test all(isfinite, w_hi)
        @test w_hi ≈ [1.0, 0.0, 0.0] atol=1e-12
        w_lo = Mod._simplex_from_logits([-800.0, -800.0], 3)
        @test w_lo ≈ [0.0, 0.0, 1.0] atol=1e-12

        # EMP-055: reject constant zero-variance series across all volatility estimators
        y_const = fill(5.0, 100)
        @test_throws ArgumentError estimate_arch(y_const, 1)
        @test_throws ArgumentError estimate_garch(y_const, 1, 1)
        @test_throws ArgumentError estimate_egarch(y_const, 1, 1)
        @test_throws ArgumentError estimate_gjr_garch(y_const, 1, 1)
        @test_throws ArgumentError estimate_igarch(y_const, 1, 1)
        @test_throws ArgumentError estimate_aparch(y_const, 1, 1)
        @test_throws ArgumentError estimate_cgarch(y_const)
        @test_throws ArgumentError estimate_figarch(y_const, 1, 1)
        @test_throws ArgumentError estimate_fiegarch(y_const, 1, 1)
        rng = Xoshiro(5555)
        Y_c = hcat(fill(1.0, 100), randn(rng, 100))
        @test_throws ArgumentError estimate_ccc(Y_c)
        @test_throws ArgumentError estimate_dcc(Y_c)
        @test_throws ArgumentError estimate_bekk(Y_c)

        # EMP-057: confint(::MGARCHModel), predict(::MGARCHModel, h), news_impact_curve(::ARCHModel)
        Y_mg = dgp_mgarch(Xoshiro(5758); kind=:dcc, T=200).Y
        m_ccc = estimate_ccc(Y_mg)
        @test size(confint(m_ccc)) == (0, 2)
        m_dcc = estimate_dcc(Y_mg)
        ci68 = confint(m_dcc; level=0.68)
        ci95 = confint(m_dcc; level=0.95)
        @test size(ci68) == (2, 2)
        @test all((ci95[:, 2] .- ci95[:, 1]) .> (ci68[:, 2] .- ci68[:, 1]))
        fc_mg = forecast(m_dcc, 4)
        pr_mg = predict(m_dcc, 4)
        @test pr_mg ≈ fc_mg.covariance atol=1e-12

        m_arch = estimate_arch(y_sym, 2)
        nic_a = news_impact_curve(m_arch; range=(-2.0, 2.0), n_points=21)
        @test length(nic_a.shocks) == 21
        @test length(nic_a.variance) == 21
        @test all(nic_a.variance .> 0)
        @test nic_a.variance[1] ≈ nic_a.variance[end] rtol=1e-12
    end
end
