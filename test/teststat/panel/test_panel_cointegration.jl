# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# EV-21 (#429): Panel cointegration tests — Pedroni / Kao / Westerlund /
# Fisher-Johansen.
#
# Oracle discipline (no invented numerics; see the EV-21 spec's oracle_strategy).
# A live cross-implementation reference is NOT used because the local R
# toolchain has no panel-cointegration package (only `cointReg`, a single-series
# cointegrating-regression estimator; `plm`/`urca`/`pco` are absent and, per the
# EV-20 note, cannot be compiled here) and other external packages are unavailable. Provenance is
# instead preserved through:
#   (1) Machine-tolerance RECONSTRUCTION oracles. The reported p-values are exact
#       functions of the standardized statistics and the tail convention, so we
#       reconstruct them from Distributions' Normal()/Chisq() CDFs. This pins the
#       SIGN TRAP directly: Pedroni panel-v (index 1) is RIGHT-tailed
#       (p = ccdf), the other six Pedroni statistics + all Kao + all Westerlund
#       are LEFT-tailed (p = cdf); Fisher Maddala-Wu is upper-tailed χ²(2N).
#   (2) Published-table spot asserts. The Pedroni (1999, 2004) Table 2 (μ, v)
#       adjustment moments and Kao's (1999) closed-form standardization constants
#       are transcribed from the source papers / the `pco` reference package and
#       spot-checked against the hard-coded table.
#   (3) Degenerate equivalence. `test_fisher_johansen` with N = 1 reproduces the
#       single-unit `test_johansen` trace/max p-values EXACTLY (Maddala-Wu
#       P_r = -2 ln p_{1,r}, whose χ²(2) upper tail is p_{1,r}; Choi
#       Z_r = Φ⁻¹(p_{1,r})/√1, whose normal CDF is p_{1,r}).
#   (4) Analytic DGP behaviour. A cointegrated panel rejects H0(no cointegration)
#       while independent random walks do not (Kao/Westerlund left-tailed; Fisher
#       recovers the true rank).

using Test
using MacroEconometricModels
using StatsAPI
using DataFrames
using Random
using Statistics
using DelimitedFiles
using Distributions

const _M = MacroEconometricModels

# Build a PanelData from a T×N response `Y` and a T×N×k regressor array `X`.
function _mk_coint_panel(Y::AbstractMatrix, X::AbstractArray{<:Any,3})
    Tobs, N = size(Y)
    k = size(X, 3)
    idv = Int[]; tv = Int[]; yy = Float64[]
    xx = [Float64[] for _ in 1:k]
    for i in 1:N, t in 1:Tobs
        push!(idv, i); push!(tv, t); push!(yy, Y[t, i])
        for j in 1:k
            push!(xx[j], X[t, i, j])
        end
    end
    df = DataFrame(id = idv, t = tv, y = yy)
    for j in 1:k
        df[!, Symbol("x", j)] = xx[j]
    end
    xtset(df, :id, :t)
end

# Cointegrated DGP: y_it = β' x_it + stationary AR(1) error; x_it random walks.
function _coint_dgp(rng, Tobs, N; k = 1, beta = ones(k), rho_e = 0.3)
    Y = zeros(Tobs, N)
    X = zeros(Tobs, N, k)
    for i in 1:N
        e = zeros(Tobs)
        for t in 2:Tobs
            e[t] = rho_e * e[t-1] + randn(rng)
        end
        yi = copy(e)
        for j in 1:k
            xj = cumsum(randn(rng, Tobs))
            X[:, i, j] = xj
            yi .+= beta[j] .* xj
        end
        Y[:, i] = yi
    end
    Y, X
end

# No-cointegration DGP: y and each x are independent random walks (spurious).
function _nocoint_dgp(rng, Tobs, N; k = 1)
    Y = zeros(Tobs, N)
    X = zeros(Tobs, N, k)
    for i in 1:N
        Y[:, i] = cumsum(randn(rng, Tobs))
        for j in 1:k
            X[:, i, j] = cumsum(randn(rng, Tobs))
        end
    end
    Y, X
end

# Two-series panel for Fisher-Johansen: b_it = a_it + noise (coint) or an
# independent random walk (no coint); a_it always a random walk.
function _fj_panel(rng, Tobs, N; coint = true, noise = 0.5)
    idv = Int[]; tv = Int[]; av = Float64[]; bv = Float64[]
    for i in 1:N
        a = cumsum(randn(rng, Tobs))
        b = coint ? a .+ noise .* randn(rng, Tobs) : cumsum(randn(rng, Tobs))
        for t in 1:Tobs
            push!(idv, i); push!(tv, t); push!(av, a[t]); push!(bv, b[t])
        end
    end
    xtset(DataFrame(id = idv, t = tv, a = av, b = bv), :id, :t)
end

@testset "Panel Cointegration Tests (EV-21)" begin

    # =========================================================================
    # (2) Published-table spot asserts — Pedroni (1999, 2004) Table 2 (μ, v).
    # Transcribed from the `pco` R package (arrays stamm/stavv), which follows
    # Pedroni (1999) Table 2 (p. 666) verbatim. Row order of the 7 statistics:
    # panel-v, panel-ρ, panel-t, panel-ADF, group-ρ, group-t, group-ADF.
    # =========================================================================
    @testset "Pedroni (1999, 2004) Table 2 moments" begin
        # k = 2..7: Pedroni (1999) Table 2 (p. 666) M = 2..7 verbatim from `pco::pedroni99m`
        mu2c, v2c = _M._pedroni_moments(2, :constant)   # M=2, intercept
        @test mu2c == [11.754, -9.495, -2.177, -2.177, -12.938, -2.453, -2.453]
        @test v2c == [104.546, 57.61, 0.964, 0.964, 51.49, 0.618, 0.618]
        # k = 1: single-regressor bivariate moments (Pedroni 2004, Table 2)
        mu1c, v1c = _M._pedroni_moments(1, :constant)
        @test mu1c == [8.614, -6.020, -1.734, -1.734, -9.051, -2.026, -2.026]
        @test v1c == [59.750, 31.491, 0.949, 0.949, 35.417, 0.664, 0.664]
        # panel-t and panel-ADF share moments (rows 3 & 4); likewise group-t /
        # group-ADF (rows 6 & 7) — a structural property of Pedroni's table.
        @test mu1c[3] == mu1c[4] && mu2c[3] == mu2c[4]
        @test mu1c[6] == mu1c[7] && mu2c[6] == mu2c[7]
        @test v1c[3] == v1c[4] && v2c[3] == v2c[4]
        @test v1c[6] == v1c[7] && v2c[6] == v2c[7]
        # Different (trend, k) slices from Pedroni (1999) Table 2 (M = 3 :trend, M = 2 :none)
        mu3t, v3t = _M._pedroni_moments(3, :trend)
        @test mu3t[1] == 24.556
        @test v3t[1] == 198.167
        mu2n, _ = _M._pedroni_moments(2, :none)
        @test mu2n[1] == 6.982
        # Out-of-range regressor count errors (tabulated for k ∈ 1:7)
        @test_throws ArgumentError _M._pedroni_moments(8, :constant)
        @test_throws ArgumentError _M._pedroni_moments(0, :constant)
    end

    # =========================================================================
    # (1) Machine-tolerance reconstruction oracle — pins the tail convention.
    # =========================================================================
    @testset "Pedroni: p-values reconstruct from N(0,1), correct tails" begin
        rng = Xoshiro(2024)
        Y, X = _coint_dgp(rng, 60, 20)
        r = test_pedroni(_mk_coint_panel(Y, X), :y, :x1; trend = :constant)
        @test length(r.statistics) == 7
        @test r.names[1] == "panel-v"
        # SIGN TRAP: panel-v (index 1) is RIGHT-tailed.
        @test r.pvalues[1] ≈ ccdf(Normal(), r.statistics[1]) rtol = 1e-12
        # The other six are LEFT-tailed.
        for s in 2:7
            @test r.pvalues[s] ≈ cdf(Normal(), r.statistics[s]) rtol = 1e-12
        end
        # Standardization: std = (raw - μ√N)/√v with the stored moments.
        N = r.n_units
        for s in 1:7
            @test r.statistics[s] ≈ (r.raw[s] - r.mu[s] * sqrt(N)) / sqrt(r.v[s]) rtol = 1e-12
        end
    end

    @testset "Kao: p-values reconstruct from N(0,1) (all left-tailed)" begin
        rng = Xoshiro(11)
        Y, X = _coint_dgp(rng, 60, 20)
        r = test_kao(_mk_coint_panel(Y, X), :y, :x1)
        @test length(r.statistics) == 5
        @test r.names == ["DFrho", "DFt", "DFrho_star", "DFt_star", "ADF"]
        for s in 1:5
            @test r.pvalues[s] ≈ cdf(Normal(), r.statistics[s]) rtol = 1e-12
        end
        # Kao (1999) closed-form constants for the unadjusted DFρ / DFt:
        #   DFρ = (√N T (ρ̂-1) + 3√N)/√(10.2),   10.2 = 51/5   (Kao 1999, Thm 4)
        #   DFt = √1.25 · t_ρ + √(1.875 N),      1.25 = 5/4, 1.875 = 15/8
        N = r.n_units; T = r.nobs
        dfrho_manual = (sqrt(N) * T * (r.rho - 1) + 3 * sqrt(N)) / sqrt(51 / 5)
        @test r.statistics[1] ≈ dfrho_manual rtol = 1e-10
        dft_manual = sqrt(5 / 4) * r.t_rho + sqrt(15 / 8 * N)
        @test r.statistics[2] ≈ dft_manual rtol = 1e-10
    end

    @testset "Westerlund: p-values reconstruct from N(0,1) (all left-tailed)" begin
        rng = Xoshiro(101)
        Y, X = _coint_dgp(rng, 60, 20)
        r = test_westerlund(_mk_coint_panel(Y, X), :y, :x1)
        @test r.names == ["Gt", "Ga", "Pt", "Pa"]
        for s in 1:4
            @test r.pvalues[s] ≈ cdf(Normal(), r.statistics[s]) rtol = 1e-12
        end
        # No bootstrap requested ⇒ bootstrap p-values are NaN.
        @test all(isnan, r.bootstrap_pvalues)
    end

    # =========================================================================
    # (3) Degenerate equivalence — Fisher-Johansen with N=1 ≡ single johansen.
    # =========================================================================
    @testset "Fisher-Johansen N=1 ≡ single test_johansen (exact)" begin
        rng = Xoshiro(7)
        Tobs = 80
        a = cumsum(randn(rng, Tobs))
        b = a .+ 0.5 .* randn(rng, Tobs)
        c = cumsum(randn(rng, Tobs))
        pd = xtset(DataFrame(id = fill(1, Tobs), t = 1:Tobs, a = a, b = b, c = c), :id, :t)
        jt = test_johansen(hcat(a, b, c), 2; trend = :constant)

        fj = test_fisher_johansen(pd, :a, :b, :c; lags = 2, trend = :constant, combine = :mw)
        @test fj.n_units == 1
        @test fj.n_series == 3
        # Maddala-Wu: ccdf(Chisq(2), -2 ln p_1) == p_1 exactly.
        @test fj.trace_pvalues ≈ jt.trace_pvalues rtol = 1e-9
        @test fj.max_pvalues ≈ jt.max_eigen_pvalues rtol = 1e-9
        @test fj.trace_statistics ≈ -2 .* log.(jt.trace_pvalues) rtol = 1e-9

        # Choi inverse-normal at N=1: cdf(Normal(), Φ⁻¹(p_1)) == p_1 exactly.
        fjc = test_fisher_johansen(pd, :a, :b, :c; lags = 2, combine = :choi)
        @test fjc.trace_pvalues ≈ jt.trace_pvalues rtol = 1e-9
        @test fjc.max_pvalues ≈ jt.max_eigen_pvalues rtol = 1e-9
    end

    @testset "Fisher-Johansen: MW upper-tailed χ²(2N) reconstruction" begin
        rng = Xoshiro(303)
        fj = test_fisher_johansen(_fj_panel(rng, 60, 12; coint = true), :a, :b; lags = 2)
        N = fj.n_units
        for r in eachindex(fj.ranks)
            @test fj.trace_pvalues[r] ≈ ccdf(Chisq(2N), fj.trace_statistics[r]) rtol = 1e-12
            @test fj.max_pvalues[r] ≈ ccdf(Chisq(2N), fj.max_statistics[r]) rtol = 1e-12
        end
        @test fj.ranks == [0, 1]
    end

    # =========================================================================
    # (4) Analytic DGP behaviour — cointegration rejects, random walks do not.
    # =========================================================================
    @testset "Cointegrated panel rejects H0(no cointegration)" begin
        rng = Xoshiro(42)
        Yc, Xc = _coint_dgp(rng, 60, 20)
        pdc = _mk_coint_panel(Yc, Xc)

        pc = test_pedroni(pdc, :y, :x1)
        # The workhorse group statistics reject strongly.
        @test pc.pvalues[4] < 0.01     # panel-ADF
        @test pc.pvalues[6] < 0.01     # group-t
        @test pc.pvalues[7] < 0.01     # group-ADF

        kc = test_kao(pdc, :y, :x1)
        @test kc.pvalues[5] < 0.01     # ADF
        @test all(kc.pvalues .< 0.05)

        wc = test_westerlund(pdc, :y, :x1)
        @test all(wc.pvalues .< 0.05)  # Gt, Ga, Pt, Pa
    end

    @testset "Independent random walks fail to reject H0" begin
        # Pinned to committed fixtures (test/gen_ev_fixtures.jl): the "fail to
        # reject" p > 0.10 assertions are seed-specific and MersenneTwister is not
        # version-stable. Equivalent to MersenneTwister(42); _nocoint_dgp(rng,60,20).
        Yn = readdlm(joinpath(TEST_ROOT, "fixtures_data", "teststat", "pcoint_nocoint_Y.csv"), ',', Float64)
        Xn = reshape(readdlm(joinpath(TEST_ROOT, "fixtures_data", "teststat", "pcoint_nocoint_X.csv"), ',', Float64), 60, 20, 1)
        pdn = _mk_coint_panel(Yn, Xn)

        # Group statistics (most reliable finite-sample) do not reject.
        pn = test_pedroni(pdn, :y, :x1)
        @test pn.pvalues[5] > 0.10     # group-ρ
        @test pn.pvalues[6] > 0.10     # group-t
        @test pn.pvalues[7] > 0.10     # group-ADF

        kn = test_kao(pdn, :y, :x1)
        @test kn.pvalues[5] > 0.10     # ADF

        wn = test_westerlund(pdn, :y, :x1)
        @test wn.pvalues[1] > 0.10     # Gt
        @test wn.pvalues[2] > 0.10     # Ga

        # Fisher-Johansen recovers rank 0 for independent walks, rank>=1 when
        # cointegrated.
        rng = Xoshiro(55)
        @test test_fisher_johansen(_fj_panel(rng, 60, 15; coint = false), :a, :b; lags = 2).rank == 0
        @test test_fisher_johansen(_fj_panel(rng, 60, 15; coint = true), :a, :b; lags = 2).rank >= 1
    end

    # =========================================================================
    # (5) Wave 7B regression guards: Pedroni ADF null size (RP-C5), trend
    #     invariance (M-10), Westerlund short-T guard & joint CSD bootstrap
    #     (RP-H12), and NaN rejection (M-11).
    # =========================================================================
    @testset "Pedroni panel-adf & group-adf null calibration (RP-C5)" begin
        rng = Xoshiro(7501)
        reps = 80
        rej_padf = 0; rej_gadf = 0
        z_padf = Float64[]; z_gadf = Float64[]
        for _ in 1:reps
            Yn, Xn = _nocoint_dgp(rng, 60, 20; k = 1)
            pr = test_pedroni(_mk_coint_panel(Yn, Xn), :y, :x1; trend = :constant, lags = 2)
            push!(z_padf, pr.statistics[4])
            push!(z_gadf, pr.statistics[7])
            pr.pvalues[4] < 0.05 && (rej_padf += 1)
            pr.pvalues[7] < 0.05 && (rej_gadf += 1)
        end
        @test rej_padf / reps <= 0.14
        @test rej_gadf / reps <= 0.14
        @test abs(mean(z_padf)) < 0.8
        @test abs(mean(z_gadf)) < 0.8

        # Scale invariance of all 7 Pedroni statistics (including FWL panel-adf & group-adf)
        Yc, Xc = _coint_dgp(Xoshiro(7502), 60, 15)
        p1 = test_pedroni(_mk_coint_panel(Yc, Xc), :y, :x1; trend = :constant, lags = 2)
        p2 = test_pedroni(_mk_coint_panel(10.0 .* Yc, 10.0 .* Xc), :y, :x1; trend = :constant, lags = 2)
        @test p1.statistics ≈ p2.statistics rtol = 1e-10
        # lags = 0 and lags = 1 are now supported cleanly too
        @test all(isfinite, test_pedroni(_mk_coint_panel(Yc, Xc), :y, :x1; lags = 0).statistics)
        @test all(isfinite, test_pedroni(_mk_coint_panel(Yc, Xc), :y, :x1; lags = 1).statistics)
    end

    @testset "Pedroni trend=:trend invariance to heterogeneous linear trends (M-10)" begin
        rng = Xoshiro(7503)
        Yc, Xc = _coint_dgp(rng, 60, 12)
        Y_tr = copy(Yc)
        for i in 1:12, t in 1:60
            Y_tr[t, i] += (5.0 * i) * t
        end
        p_base = test_pedroni(_mk_coint_panel(Yc, Xc), :y, :x1; trend = :trend)
        p_tr   = test_pedroni(_mk_coint_panel(Y_tr, Xc), :y, :x1; trend = :trend)
        @test p_base.statistics ≈ p_tr.statistics atol = 1e-8
    end

    @testset "Westerlund short-T DoF guard & CSD joint sieve bootstrap (RP-H12)" begin
        rng = Xoshiro(7504)
        Ys, Xs = _coint_dgp(rng, 15, 6; k = 3, beta = [1.0, 0.5, -0.5])
        pd_short = _mk_coint_panel(Ys, Xs)
        @test_throws ArgumentError test_westerlund(pd_short, :y, :x1, :x2, :x3;
                                                   trend = :constant, lags = 2, leads = 1)

        # Joint CSD common-factor non-cointegrated DGP: Y and X share RW factor F_t
        Tobs, N = 60, 12
        F_rw = cumsum(randn(rng, Tobs))
        Y_csd = zeros(Tobs, N)
        X_csd = zeros(Tobs, N, 1)
        for i in 1:N
            ly = 0.5 + 0.5 * rand(rng)
            lx = 0.5 + 0.5 * rand(rng)
            Y_csd[:, i] = ly .* F_rw .+ cumsum(randn(rng, Tobs))
            X_csd[:, i, 1] = lx .* F_rw .+ cumsum(randn(rng, Tobs))
        end
        pd_csd = _mk_coint_panel(Y_csd, X_csd)
        wb = test_westerlund(pd_csd, :y, :x1; trend = :constant, lags = 1, leads = 0,
                             n_boot = 40, seed = 7505)
        @test all(isfinite, wb.statistics)
        @test all(0 .< wb.bootstrap_pvalues .<= 1)
        # Joint bootstrap reproduces deterministically and resists spurious CSD rejection
        wb2 = test_westerlund(pd_csd, :y, :x1; trend = :constant, lags = 1, leads = 0,
                              n_boot = 40, seed = 7505)
        @test wb.bootstrap_pvalues == wb2.bootstrap_pvalues
        @test wb.bootstrap_pvalues[1] > 0.01 && wb.bootstrap_pvalues[2] > 0.01
    end

    @testset "NaN rejection across panel cointegration tests (M-11)" begin
        rng = Xoshiro(7506)
        Yc, Xc = _coint_dgp(rng, 40, 6)
        Yc[5, 2] = NaN
        pd_nan = _mk_coint_panel(Yc, Xc)
        @test_throws ArgumentError test_pedroni(pd_nan, :y, :x1)
        @test_throws ArgumentError test_kao(pd_nan, :y, :x1)
        @test_throws ArgumentError test_westerlund(pd_nan, :y, :x1)
        @test_throws ArgumentError test_fisher_johansen(pd_nan, :y, :x1; lags = 1)
    end

    # =========================================================================
    # Deterministic specifications, multiple regressors, and options.
    # =========================================================================
    @testset "Trend / none deterministics and k=2 regressors" begin
        rng = Xoshiro(88)
        Yc, Xc = _coint_dgp(rng, 70, 15; k = 2, beta = [1.0, -0.5])
        pd = _mk_coint_panel(Yc, Xc)
        for tr in (:none, :constant, :trend)
            r = test_pedroni(pd, :y, :x1, :x2; trend = tr)
            @test r.n_regressors == 2
            @test r.trend == tr
            @test r.pvalues[7] < 0.05          # group-ADF still rejects
        end
        @test test_kao(pd, :y, :x1, :x2).n_regressors == 2
        wr = test_westerlund(pd, :y, :x1, :x2; trend = :trend, lags = 1, leads = 1)
        @test wr.n_regressors == 2
        @test wr.leads == 1
    end

    @testset "Westerlund seeded bootstrap is reproducible" begin
        rng = Xoshiro(909)
        Yc, Xc = _coint_dgp(rng, 50, 12)
        pd = _mk_coint_panel(Yc, Xc)
        w1 = test_westerlund(pd, :y, :x1; n_boot = 30, seed = 314)
        w2 = test_westerlund(pd, :y, :x1; n_boot = 30, seed = 314)
        @test w1.bootstrap_pvalues == w2.bootstrap_pvalues
        @test all(0 .< w1.bootstrap_pvalues .<= 1)
        # Different seed generally gives a (possibly) different draw but valid p.
        w3 = test_westerlund(pd, :y, :x1; n_boot = 30, seed = 271)
        @test all(0 .< w3.bootstrap_pvalues .<= 1)
    end

    @testset "#1169: Westerlund residual pool Stine variance parity" begin
        rng = Xoshiro(116901)
        # Replicate m_eff=26, k_y=11, k_x=3 residual pool ratio (N=10, T=30, k=2, p=2, q=1, :trend)
        m_eff, k_y, k_x = 26, 11, 3
        R_mc = 200
        raw_ratio = Vector{Float64}(undef, R_mc)
        stine_ratio = Vector{Float64}(undef, R_mc)
        for r in 1:R_mc
            Q1 = Matrix(qr(randn(rng, m_eff, k_y)).Q)
            Q2 = Matrix(qr(randn(rng, m_eff, k_x)).Q)
            ey_raw = randn(rng, m_eff); ey_raw .-= Q1 * (Q1' * ey_raw)
            ex_raw = randn(rng, m_eff); ex_raw .-= Q2 * (Q2' * ex_raw)
            ey_c = ey_raw .- mean(ey_raw)
            ex_c = ex_raw .- mean(ex_raw)
            raw_ratio[r] = var(ey_c) / var(ex_c)
            ey_p = _M._bootstrap_residual_pool(ey_raw, k_y; center=true, dof_adjust=true)
            ex_p = _M._bootstrap_residual_pool(ex_raw, k_x; center=true, dof_adjust=true)
            @test abs(mean(ey_p)) < 1e-12
            @test abs(mean(ex_p)) < 1e-12
            @test isapprox(var(ey_p) / var(ey_c), m_eff / (m_eff - k_y); rtol=1e-12)
            @test isapprox(var(ex_p) / var(ex_c), m_eff / (m_eff - k_x); rtol=1e-12)
            stine_ratio[r] = var(ey_p) / var(ex_p)
        end
        # Unscaled ratio is biased near (26-11)/(26-3) = 0.652; Stine restores ~1.0
        @test abs(mean(raw_ratio) - (m_eff - k_y) / (m_eff - k_x)) < 0.12
        @test abs(mean(stine_ratio) - 1.0) < 0.15

        # End-to-end bootstrap on k=2, p=2, q=1, :trend (both null & cointegrated)
        Yc_null, Xc_null = _nocoint_dgp(rng, 30, 10; k = 2)
        wr_null = test_westerlund(_mk_coint_panel(Yc_null, Xc_null), :y, :x1, :x2;
                                  trend = :trend, lags = 2, leads = 1, n_boot = 49, seed = 1169)
        @test all(p -> 0.0 < p <= 1.0, wr_null.bootstrap_pvalues)
        wr_null2 = test_westerlund(_mk_coint_panel(Yc_null, Xc_null), :y, :x1, :x2;
                                   trend = :trend, lags = 2, leads = 1, n_boot = 49, seed = 1169)
        @test wr_null.bootstrap_pvalues == wr_null2.bootstrap_pvalues

        Yc_ci, Xc_ci = _coint_dgp(rng, 50, 10; k = 2, beta = [1.0, -0.5])
        wr_ci = test_westerlund(_mk_coint_panel(Yc_ci, Xc_ci), :y, :x1, :x2;
                                trend = :trend, lags = 1, leads = 1, n_boot = 49, seed = 1169)
        @test wr_ci.bootstrap_pvalues[1] < 0.10
    end

    # =========================================================================
    # StatsAPI interface, lag options, and input validation.
    # =========================================================================
    @testset "StatsAPI accessors" begin
        rng = Xoshiro(5)
        Yc, Xc = _coint_dgp(rng, 55, 10)
        pd = _mk_coint_panel(Yc, Xc)
        pr = test_pedroni(pd, :y, :x1)
        @test StatsAPI.nobs(pr) == 55
        @test StatsAPI.dof(pr) == 10
        # W4 (C8): StatsAPI.pvalue aligns with primary displayed statistic (not minimum across correlated tests)
        @test StatsAPI.pvalue(pr) == pr.pvalues[4]   # panel-ADF
        kr = test_kao(pd, :y, :x1)
        @test StatsAPI.pvalue(kr) == kr.pvalues[end] # ADF
        wr_acc = test_westerlund(pd, :y, :x1)
        @test StatsAPI.pvalue(wr_acc) == wr_acc.pvalues[1]  # Gt
        fj = test_fisher_johansen(_fj_panel(rng, 55, 8; coint = true), :a, :b; lags = 2)
        @test StatsAPI.dof(fj) == 2 * fj.n_units
        @test StatsAPI.pvalue(fj) == fj.trace_pvalues[1]
    end

    @testset "Explicit lag / bandwidth options" begin
        rng = Xoshiro(17)
        Yc, Xc = _coint_dgp(rng, 60, 12)
        pd = _mk_coint_panel(Yc, Xc)
        pr = test_pedroni(pd, :y, :x1; bandwidth = 3, lags = 3)
        @test pr.bandwidth == 3
        @test pr.adf_lags == 3
        kr = test_kao(pd, :y, :x1; lags = 2, bandwidth = 4)
        @test kr.lags == 2
        @test kr.kernel_lags == 4
    end

    @testset "Input validation" begin
        rng = Xoshiro(9)
        Yc, Xc = _coint_dgp(rng, 40, 6)
        pd = _mk_coint_panel(Yc, Xc)
        @test_throws ArgumentError test_pedroni(pd, :y)                    # no regressor
        @test_throws ArgumentError test_pedroni(pd, :y, :x1; trend = :bad)
        @test_throws ArgumentError test_kao(pd, :y)
        @test_throws ArgumentError test_westerlund(pd, :y)
        @test_throws ArgumentError test_westerlund(pd, :y, :x1; trend = :bad)
        @test_throws ArgumentError test_fisher_johansen(pd, :y)           # needs >=2 series
        @test_throws ArgumentError test_fisher_johansen(pd, :y, :x1; combine = :bad)
        @test_throws ArgumentError test_fisher_johansen(pd, :y, :x1; lags = 0)
    end

    @testset "show / refs render without error" begin
        rng = Xoshiro(21)
        Yc, Xc = _coint_dgp(rng, 50, 10)
        pd = _mk_coint_panel(Yc, Xc)
        for r in (test_pedroni(pd, :y, :x1), test_kao(pd, :y, :x1),
                  test_westerlund(pd, :y, :x1))
            io = IOBuffer()
            show(io, r)
            @test !isempty(String(take!(io)))
            rio = IOBuffer()
            refs(rio, r)
            @test !isempty(String(take!(rio)))
        end
        fj = test_fisher_johansen(_fj_panel(rng, 50, 8; coint = true), :a, :b; lags = 2)
        io = IOBuffer(); show(io, fj)
        @test occursin("Fisher", String(take!(io)))
    end

end
