# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# Issues #1183 and #1181 (timeseries):
#   - Thread `conf_level` through `report` and `Base.show` across all
#     time-series model types (`MSModel`, `STARModel`, `ThresholdModel`,
#     `ARDLModel`, `ARDLLongRun`, `NARDLModel`, `PMGModel`, `MIDASModel`,
#     `ARIMAModel`, `GARCHModel`, `MGARCHModel`, `CointRegModel`,
#     `PanelCointRegModel`), matching `confint(m; level=...)` bounds verbatim.
#   - Verify `estimate_ardl` near-singular collinearity handling
#     (`collinearity=:error` throws `SingularSystemError`; `:omit` warns and
#     recovers exact reference estimates), unit-scaling invariance, and
#     `_safe_diag_se` behavior on `CointRegModel`.

using Test, MacroEconometricModels, StatsAPI, Random, LinearAlgebra, Statistics

function _has_ci_pair_on_same_line(text::String, lo::String, hi::String)
    for line in split(text, '\n')
        if occursin(lo, line) && occursin(hi, line)
            return true
        end
    end
    return false
end

function _assert_report_ci(m, ci68::AbstractMatrix, ci95::AbstractMatrix;
                           check_default::Bool=true,
                           check_io_ctx::Bool=false)
    s68 = sprint(io -> report(io, m; conf_level=0.68))
    s95 = sprint(io -> report(io, m; conf_level=0.95))
    if check_default
        s_def = sprint(io -> report(io, m))
        @test s_def == s68
    end
    if check_io_ctx
        s_ctx = sprint(io -> show(IOContext(io, :conf_level => 0.95), m))
        @test s_ctx == s95
    end
    @test s95 != s68
    @test occursin("68% CI Low", s68)
    @test occursin("68% CI High", s68)
    @test occursin("95% CI Low", s95)
    @test occursin("95% CI High", s95)
    @test_throws ArgumentError report(IOBuffer(), m; conf_level=0.0)
    @test_throws ArgumentError report(IOBuffer(), m; conf_level=1.0)
    @test_throws ArgumentError report(IOBuffer(), m; conf_level=NaN)
    @test_throws ArgumentError report(IOBuffer(), m; conf_level=true)

    fmt = MacroEconometricModels._fmt
    n_checked = 0
    for i in axes(ci95, 1)
        lo68_v, hi68_v = ci68[i, 1], ci68[i, 2]
        lo95_v, hi95_v = ci95[i, 1], ci95[i, 2]
        if !(isfinite(lo68_v) && isfinite(hi68_v) && isfinite(lo95_v) && isfinite(hi95_v))
            continue
        end
        est = 0.5 * (lo95_v + hi95_v)
        approx_se = (hi95_v - lo95_v) / 3.92
        if approx_se <= 1e-4 || approx_se <= 1e-6 * max(abs(est), 1.0)
            continue
        end
        @test (hi95_v - lo95_v) > (hi68_v - lo68_v)
        lo68_s, hi68_s = fmt(lo68_v), fmt(hi68_v)
        lo95_s, hi95_s = fmt(lo95_v), fmt(hi95_v)
        @test _has_ci_pair_on_same_line(s68, lo68_s, hi68_s)
        @test _has_ci_pair_on_same_line(s95, lo95_s, hi95_s)
        @test lo95_s != lo68_s
        @test hi95_s != hi68_s
        n_checked += 1
    end
    @test n_checked >= 1
    return nothing
end

@testset "Issue #1183: report conf_level parity across timeseries models" begin
    @testset "MSModel (:ms_ar and :regression)" begin
        rng = Xoshiro(118301)
        n = 180
        s = 1
        y_msar = zeros(n)
        mu_true = (-2.0, 2.0)
        for t in 2:n
            u = rand(rng)
            s = (s == 1 ? (u < 0.90 ? 1 : 2) : (u < 0.90 ? 2 : 1))
            y_msar[t] = mu_true[s] + 0.35 * (y_msar[t - 1] - mu_true[s]) + 0.5 * randn(rng)
        end
        m_msar = estimate_ms_ar(y_msar, 1; k_regimes=2)
        _assert_report_ci(m_msar, confint(m_msar; level=0.68), confint(m_msar; level=0.95);
                          check_io_ctx=true)

        X_ms = hcat(ones(n), randn(rng, n))
        y_msreg = zeros(n)
        s = 1
        for t in 1:n
            u = rand(rng)
            s = (s == 1 ? (u < 0.88 ? 1 : 2) : (u < 0.88 ? 2 : 1))
            b = s == 1 ? (-1.5, 0.5) : (1.5, -0.5)
            y_msreg[t] = b[1] + b[2] * X_ms[t, 2] + 0.4 * randn(rng)
        end
        m_msreg = estimate_ms(y_msreg, X_ms; k_regimes=2)
        _assert_report_ci(m_msreg, confint(m_msreg; level=0.68), confint(m_msreg; level=0.95))
    end

    @testset "STARModel and ThresholdModel" begin
        rng = Xoshiro(118302)
        n = 160
        y_star = zeros(n)
        for t in 2:n
            g = 1.0 / (1.0 + exp(-5.0 * y_star[t - 1]))
            r1 = 0.2 + 0.2 * y_star[t - 1]
            r2 = -0.6 + 0.65 * y_star[t - 1]
            y_star[t] = r1 * (1.0 - g) + r2 * g + 0.35 * randn(rng)
        end
        m_star = estimate_star(y_star, 1; d=1, type=:lstr1, n_gamma=8, n_c=8, max_iter=200)
        _assert_report_ci(m_star, confint(m_star; level=0.68), confint(m_star; level=0.95);
                          check_io_ctx=true)

        X_thr = hcat(ones(n - 1), y_star[1:(n - 1)])
        q_thr = y_star[1:(n - 1)]
        y_thr = zeros(n)
        for t in 2:n
            if y_star[t - 1] <= 0.0
                y_thr[t] = 0.5 + 0.3 * y_star[t - 1] + 0.4 * randn(rng)
            else
                y_thr[t] = -0.4 - 0.3 * y_star[t - 1] + 0.4 * randn(rng)
            end
        end
        m_thr = estimate_threshold(y_thr[2:end], X_thr, q_thr; conf_level=0.68, linearity=false)
        _assert_report_ci(m_thr, confint(m_thr; level=0.68), confint(m_thr; level=0.95))
    end

    @testset "ARDLModel, ARDLLongRun, NARDLModel, PMGModel" begin
        rng = Xoshiro(118303)
        n = 140
        x = cumsum(randn(rng, n))
        y = zeros(n)
        for t in 2:n
            y[t] = 0.5 + 0.4 * y[t - 1] + 0.8 * x[t] - 0.2 * x[t - 1] + 0.3 * randn(rng)
        end
        m_ardl = estimate_ardl(y, reshape(x, :, 1); p=1, q=1, case=3)
        _assert_report_ci(m_ardl, confint(m_ardl; level=0.68), confint(m_ardl; level=0.95);
                          check_io_ctx=true)

        lr = long_run(m_ardl)
        _assert_report_ci(lr, confint(lr; level=0.68), confint(lr; level=0.95);
                          check_io_ctx=true)

        m_nardl = estimate_nardl(y, reshape(x, :, 1); p=1, q=1, case=3)
        _assert_report_ci(m_nardl, confint(m_nardl; level=0.68), confint(m_nardl; level=0.95))

        N_p, T_p = 10, 35
        yv = Float64[]
        xv = Float64[]
        idv = Int[]
        tmv = Int[]
        for i in 1:N_p
            xi = cumsum(randn(rng, T_p))
            yi = zeros(T_p)
            phi_i = -0.5 - 0.03 * i
            for t in 2:T_p
                dy = phi_i * (yi[t - 1] - 1.5 * xi[t - 1]) + 0.4 * (xi[t] - xi[t - 1]) +
                     0.3 * randn(rng)
                yi[t] = yi[t - 1] + dy
            end
            append!(yv, yi)
            append!(xv, xi)
            append!(idv, fill(i, T_p))
            append!(tmv, 1:T_p)
        end
        m_pmg = estimate_pmg(yv, reshape(xv, :, 1), idv, tmv; p=1, q=1, method=:pmg, xnames=["x"])
        _assert_report_ci(m_pmg, confint(m_pmg; level=0.68), confint(m_pmg; level=0.95);
                          check_io_ctx=true)
        m_dfe = estimate_pmg(yv, reshape(xv, :, 1), idv, tmv; p=1, q=1, method=:dfe, xnames=["x"])
        _assert_report_ci(m_dfe, confint(m_dfe; level=0.68), confint(m_dfe; level=0.95))
    end

    @testset "MIDASModel (:umidas and :expalmon)" begin
        rng = Xoshiro(118304)
        m_freq, K, T_lf = 3, 6, 120
        x_hf = randn(rng, m_freq * T_lf)
        w_true = exp.(-0.25 .* (0:(K - 1)))
        w_true ./= sum(w_true)
        y_lf = zeros(T_lf)
        for t in 1:T_lf
            idx = t * m_freq
            if idx - K + 1 >= 1
                block = x_hf[idx:-1:(idx - K + 1)]
                y_lf[t] = 0.5 + 1.2 * dot(w_true, block) + 0.25 * randn(rng)
            end
        end
        m_umidas = estimate_midas(y_lf, x_hf; m=m_freq, K=K, weights=:umidas, p_ar=1)
        _assert_report_ci(m_umidas, confint(m_umidas; level=0.68), confint(m_umidas; level=0.95);
                          check_io_ctx=true)

        m_exp = estimate_midas(y_lf, x_hf; m=m_freq, K=K, weights=:expalmon, p_ar=0)
        _assert_report_ci(m_exp, confint(m_exp; level=0.68), confint(m_exp; level=0.95))
    end

    @testset "ARIMA, GARCH, MGARCH, CointRegModel, PanelCointRegModel" begin
        rng = Xoshiro(118305)
        n = 300
        e = randn(rng, n)
        y_ar = zeros(n)
        for t in 2:n
            y_ar[t] = 0.3 + 0.55 * y_ar[t - 1] + e[t] + 0.35 * e[t - 1]
        end
        m_arima = estimate_arima(y_ar, 1, 0, 1)
        _assert_report_ci(m_arima, confint(m_arima; level=0.68), confint(m_arima; level=0.95);
                          check_io_ctx=true)

        y_g = zeros(n)
        h_g = fill(0.2, n)
        for t in 2:n
            h_g[t] = 0.04 + 0.12 * y_g[t - 1]^2 + 0.78 * h_g[t - 1]
            y_g[t] = sqrt(h_g[t]) * randn(rng)
        end
        m_garch = estimate_garch(y_g, 1, 1)
        _assert_report_ci(m_garch, confint(m_garch; level=0.68), confint(m_garch; level=0.95);
                          check_io_ctx=true)

        n_dcc = 600
        a_dcc, b_dcc, rho_bar = 0.12, 0.80, 0.5
        c_dcc = 1.0 - a_dcc - b_dcc
        Y_dcc = zeros(n_dcc, 2)
        h1, h2, q11, q22, q12 = 0.5, 0.5, 1.0, 1.0, rho_bar
        for t in 1:n_dcc
            rho = clamp(q12 / sqrt(q11 * q22), -0.95, 0.95)
            z1 = randn(rng)
            z2 = rho * z1 + sqrt(1.0 - rho^2) * randn(rng)
            Y_dcc[t, 1] = sqrt(h1) * z1
            Y_dcc[t, 2] = sqrt(h2) * z2
            q11 = c_dcc * 1.0 + a_dcc * z1^2 + b_dcc * q11
            q22 = c_dcc * 1.0 + a_dcc * z2^2 + b_dcc * q22
            q12 = c_dcc * rho_bar + a_dcc * z1 * z2 + b_dcc * q12
            h1 = 0.05 + 0.10 * Y_dcc[t, 1]^2 + 0.80 * h1
            h2 = 0.05 + 0.10 * Y_dcc[t, 2]^2 + 0.80 * h2
        end
        m_dcc = estimate_dcc(Y_dcc)
        _assert_report_ci(m_dcc, confint(m_dcc; level=0.68), confint(m_dcc; level=0.95);
                          check_io_ctx=true)

        nc = 100
        x_c = cumsum(randn(rng, nc))
        y_c = 1.0 .+ 2.0 .* x_c .+ 0.5 .* randn(rng, nc)
        m_coint = estimate_cointreg(y_c, x_c; method=:fmols, trend=:const, bandwidth=3)
        _assert_report_ci(m_coint, confint(m_coint; level=0.68), confint(m_coint; level=0.95);
                          check_io_ctx=true)

        yv_c = Float64[]
        xv_c = Float64[]
        id_c = Int[]
        tm_c = Int[]
        for i in 1:6
            xi = cumsum(randn(rng, 50))
            yi = (0.5 * i) .+ (1.8 + 0.1 * i) .* xi .+ 0.4 .* randn(rng, 50)
            append!(yv_c, yi)
            append!(xv_c, xi)
            append!(id_c, fill(i, 50))
            append!(tm_c, 1:50)
        end
        m_pcoint = estimate_panel_cointreg(yv_c, xv_c, id_c, tm_c;
                                           method=:fmols, pooling=:group, trend=:const, bandwidth=3)
        _assert_report_ci(m_pcoint, confint(m_pcoint; level=0.68), confint(m_pcoint; level=0.95);
                          check_io_ctx=true)
    end
end

@testset "Issue #1181 (timeseries): near-singular ARDL and _safe_diag_se" begin
    @testset "Near-singular estimate_ardl (noisy and noiseless)" begin
        rng = Xoshiro(118101)
        n = 120
        x1 = randn(rng, n)
        x2_near = 2.0 .* x1 .+ 1e-8
        X_near = hcat(x1, x2_near)

        y_noisy = zeros(n)
        y_exact = zeros(n)
        for t in 2:n
            y_noisy[t] = 0.5 + 0.4 * y_noisy[t - 1] + 1.2 * x1[t] + 0.3 * randn(rng)
            y_exact[t] = 0.5 + 0.4 * y_exact[t - 1] + 1.2 * x1[t]
        end

        @test_throws SingularSystemError estimate_ardl(y_noisy, X_near; p=1, q=0, case=3,
                                                       collinearity=:error)
        @test_throws SingularSystemError estimate_ardl(y_exact, X_near; p=1, q=0, case=3,
                                                       collinearity=:error)

        m_ref = estimate_ardl(y_noisy, reshape(x1, :, 1); p=1, q=0, case=3)
        m_omit = @test_logs (:warn, r"Collinearity") estimate_ardl(
            y_noisy, X_near; p=1, q=0, case=3, collinearity=:omit)
        @test count(m_omit.omitted) == 1
        @test m_omit.omitted[end] == true
        @test dof_residual(m_omit) == dof_residual(m_ref)
        @test coef(m_omit)[1:length(coef(m_ref))] ≈ coef(m_ref) atol=1e-9
        @test stderror(m_omit)[1:length(coef(m_ref))] ≈ stderror(m_ref) atol=1e-9
        @test all(isfinite, stderror(m_omit)[1:length(coef(m_ref))])

        # Pure unit scaling on orthogonal regressors must NOT false-trigger SingularSystemError
        x_orth = randn(rng, n)
        x_orth .-= dot(x_orth, x1) / dot(x1, x1) .* x1
        y_sc = zeros(n)
        for t in 2:n
            y_sc[t] = 0.4 * y_sc[t - 1] + 0.8 * x1[t] - 0.5 * x_orth[t] + 0.3 * randn(rng)
        end
        m_base = estimate_ardl(y_sc, hcat(x1, x_orth); p=1, q=0, case=3, collinearity=:error)
        m_big = estimate_ardl(y_sc, hcat(1e6 .* x1, x_orth); p=1, q=0, case=3, collinearity=:error)
        @test count(m_big.omitted) == 0
        @test coef(m_big)[3] * 1e6 ≈ coef(m_base)[3] rtol=1e-8
        @test stderror(m_big)[3] * 1e6 ≈ stderror(m_base)[3] rtol=1e-8
        @test coef(m_big)[4] ≈ coef(m_base)[4] rtol=1e-8
    end

    @testset "CointRegModel stderror uses _safe_diag_se" begin
        rng = Xoshiro(118102)
        nc = 80
        X_c = cumsum(randn(rng, nc, 2); dims=1)
        y_c = 1.0 .+ 2.0 .* X_c[:, 1] .- 0.5 .* X_c[:, 2] .+ 0.3 .* randn(rng, nc)
        m = estimate_cointreg(y_c, X_c; method=:fmols, trend=:const, bandwidth=3)
        V_bad = Matrix(Diagonal([-0.05, -1e-16, 0.04]))
        m_bad = CointRegModel{Float64}(
            m.y, m.X, m.method, m.trend, m.kernel, m.bandwidth,
            m.coef, V_bad, m.residuals, m.fitted, m.varnames, m.nobs,
            m.leads, m.lags, m.Omega, m.Lambda, m.Sigma, m.omega_uv, m.d, m.k)
        se_bad = stderror(m_bad)
        @test isnan(se_bad[1])
        @test se_bad[2] == 0.0
        @test se_bad[3] ≈ 0.2 atol=1e-14
    end
end
