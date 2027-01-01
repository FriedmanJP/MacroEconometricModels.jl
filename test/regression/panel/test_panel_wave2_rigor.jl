# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, Random, LinearAlgebra, Statistics, Distributions, DataFrames
using StatsAPI: coef, vcov, stderror, nobs, dof, dof_residual, loglikelihood, aic, bic
using MacroEconometricModels

@testset "Wave 2A Panel Econometrics Rigor" begin

    # =========================================================================
    # B4: Two-way clustered panel FE / HDFE / FE-IV nesting-aware DoF
    # =========================================================================
    @testset "B4: Nesting-aware two-way cluster DoF at T=2" begin
        rng = Xoshiro(3101)
        N, T_p = 10, 2
        n = N * T_p
        gid = repeat(1:N, inner=T_p)
        tid = repeat(1:T_p, N)
        x = randn(rng, n)
        y = repeat(randn(rng, N), inner=T_p) .+ repeat([0.0, 1.0], N) .+ 1.5 .* x .+ 0.5 .* randn(rng, n)
        pd = xtset(DataFrame(id=gid, t=tid, y=y, x=x), :id, :t)

        m_tw = estimate_panel_reg(pd, :y, [:x]; model=:fe, twoway=true, cov_type=:twoway)

        # Exact manual CGM (2011) + Correia (2016) nesting-aware DoF:
        # abs_entity = T - 1 = 1, abs_time = N - 1 = 9, abs_inter = N + T - 1 = 11
        ab = absorb_fe(y, reshape(x, :, 1), [gid, tid]; drop_singletons=false)
        X_dm = ab.X; y_dm = ab.y
        XtXinv = inv(X_dm' * X_dm)
        b = XtXinv * (X_dm' * y_dm)
        e = y_dm .- X_dm * b
        Ve = MacroEconometricModels._panel_cluster_vcov(X_dm, e, XtXinv, gid; n_absorbed=T_p - 1)
        Vt = MacroEconometricModels._panel_time_cluster_vcov(X_dm, e, XtXinv, tid; n_absorbed=N - 1)
        inter = collect(1:n)
        Vh = MacroEconometricModels._panel_cluster_vcov(X_dm, e, XtXinv, inter; n_absorbed=N + T_p - 1)
        V_exact = Ve .+ Vt .- Vh
        V_exact = (V_exact .+ V_exact') ./ 2
        F_e = eigen(Symmetric(V_exact))
        if any(<(0.0), F_e.values)
            V_exact = F_e.vectors * Diagonal(max.(F_e.values, 0.0)) * F_e.vectors'
        end
        @test isapprox(vcov(m_tw), V_exact; atol=1e-11)

        # Contrast against old buggy scalar abs=1 across all three components
        Vt_old = MacroEconometricModels._panel_time_cluster_vcov(X_dm, e, XtXinv, tid; n_absorbed=1)
        @test !isapprox(Vt, Vt_old; rtol=0.2)

        # 1-way FE and absorb=[:entity] give identical :twoway VCV (abs_entity=0, abs_time=N, abs_inter=N)
        m_fe1 = estimate_panel_reg(pd, :y, [:x]; model=:fe, cov_type=:twoway)
        m_hd1 = estimate_panel_reg(pd, :y, [:x]; model=:fe, absorb=[:entity], cov_type=:twoway)
        @test isapprox(vcov(m_fe1), vcov(m_hd1); atol=1e-11)

        # FE-IV :twoway uses n_absorbed=0, n_absorbed_time=N, n_absorbed_inter=N
        rng = Xoshiro(3102)
        N2, T2 = 15, 4
        n2 = N2 * T2
        gid2 = repeat(1:N2, inner=T2); tid2 = repeat(1:T2, N2)
        z = randn(rng, n2); u = randn(rng, n2)
        xe = 0.8 .* z .+ 0.4 .* u .+ 0.2 .* randn(rng, n2)
        y2 = repeat(randn(rng, N2), inner=T2) .+ 2.0 .* xe .+ u
        pd_iv = xtset(DataFrame(id=gid2, t=tid2, y=y2, xe=xe, z=z), :id, :t)
        m_iv = estimate_panel_iv(pd_iv, :y, Symbol[], [:xe], [:z]; model=:fe, cov_type=:twoway)
        @test all(isfinite.(stderror(m_iv))) && all(stderror(m_iv) .> 0.0)
    end

    # =========================================================================
    # B5 & B13/M4: Panel Logit/Probit marginal_effects (FE reject, log_sigma_u,
    #              binary {0,1} differences) & RE/CRE null log-likelihood
    # =========================================================================
    @testset "B5 & B13/M4: Panel binary marginal_effects & RE/CRE null loglik" begin
        rng = Xoshiro(3201)
        N, T_p = 45, 8
        n = N * T_p
        gid = repeat(1:N, inner=T_p)
        tid = repeat(1:T_p, N)
        x = randn(rng, n)
        d = Float64.(rand(rng, n) .< 0.5)
        alpha = repeat(randn(rng, N) .* 1.2, inner=T_p)

        # Logit DGP with continuous x and binary dummy d
        p_log = 1.0 ./ (1.0 .+ exp.(-(0.2 .+ 0.9 .* x .+ 1.1 .* d .+ alpha)))
        y_log = Float64.(rand(rng, n) .< p_log)
        pd_log = xtset(DataFrame(id=gid, t=tid, y=y_log, x=x, d=d), :id, :t)

        # 1. FE conditional logit rejects probability-scale marginal_effects
        m_fe_l = estimate_panel_logit(pd_log, :y, [:x, :d]; model=:fe)
        @test_throws ArgumentError marginal_effects(m_fe_l)

        # 2. Pooled Logit discrete {0,1} AME matches exact average finite difference
        m_pool_l = estimate_panel_logit(pd_log, :y, [:x, :d]; model=:pooled)
        me_pool_l = marginal_effects(m_pool_l)
        b_p = coef(m_pool_l)
        eta1 = b_p[1] .+ b_p[2] .* x .+ b_p[3]
        eta0 = b_p[1] .+ b_p[2] .* x
        ame_d_exact = mean(1.0 ./ (1.0 .+ exp.(-eta1)) .- 1.0 ./ (1.0 .+ exp.(-eta0)))
        @test isapprox(me_pool_l.effects[2], ame_d_exact; atol=1e-12)
        # Continuous derivative approximation differs from exact discrete {0,1} difference
        eta_obs = b_p[1] .+ b_p[2] .* x .+ b_p[3] .* d
        p_obs = 1.0 ./ (1.0 .+ exp.(-eta_obs))
        ame_d_cont = mean(p_obs .* (1.0 .- p_obs) .* b_p[3])
        @test !isapprox(me_pool_l.effects[2], ame_d_cont; atol=1e-3)

        # 3. RE & CRE Logit AME delta-method SE matches central-difference Jacobian over (β, log σ_u)!
        m_re_l = estimate_panel_logit(pd_log, :y, [:x, :d]; model=:re, cov_type=:mle)
        me_re_l = marginal_effects(m_re_l; n_quadrature=12)
        nodes, weights = MacroEconometricModels._gauss_hermite_nodes_weights(12)
        function _re_logit_ame_fn(th, X_mat)
            b = th[1:(end - 1)]
            su = exp(th[end])
            eta = X_mat * b
            me_x = 0.0; me_d = 0.0
            for i in axes(X_mat, 1)
                for q in eachindex(nodes)
                    a = sqrt(2.0) * su * nodes[q]
                    wq = weights[q] / sqrt(pi)
                    p = 1.0 / (1.0 + exp(-(eta[i] + a)))
                    me_x += wq * p * (1.0 - p) * b[2]
                    e1 = eta[i] + (1.0 - X_mat[i, 3]) * b[3] + a
                    e0 = eta[i] - X_mat[i, 3] * b[3] + a
                    me_d += wq * (1.0 / (1.0 + exp(-e1)) - 1.0 / (1.0 + exp(-e0)))
                end
            end
            return [me_x / size(X_mat, 1), me_d / size(X_mat, 1)]
        end
        th_l = vcat(m_re_l.beta, log(m_re_l.sigma_u))
        J_fd_l = zeros(2, length(th_l))
        eps_fd = 1e-6
        for c in eachindex(th_l)
            tp = copy(th_l); tp[c] += eps_fd
            tm = copy(th_l); tm[c] -= eps_fd
            J_fd_l[:, c] .= (_re_logit_ame_fn(tp, m_re_l.X) .- _re_logit_ame_fn(tm, m_re_l.X)) ./ (2 * eps_fd)
        end
        V_full_l = MacroEconometricModels._re_logit_full_vcov(m_re_l, 12)
        se_fd_l = sqrt.(diag(J_fd_l * V_full_l * J_fd_l'))
        @test isapprox(me_re_l.effects, _re_logit_ame_fn(th_l, m_re_l.X); atol=1e-10)
        @test isapprox(me_re_l.se, se_fd_l; rtol=1e-5)

        # 4. RE Probit AME delta-method SE matches central-difference Jacobian over (β, log σ_u)!
        rng = Xoshiro(3202)
        p_pr = cdf.(Normal(), 0.2 .+ 0.7 .* x .+ 0.9 .* d .+ alpha)
        y_pr = Float64.(rand(rng, n) .< p_pr)
        pd_pr = xtset(DataFrame(id=gid, t=tid, y=y_pr, x=x, d=d), :id, :t)
        m_re_p = estimate_panel_probit(pd_pr, :y, [:x, :d]; model=:re, cov_type=:mle)
        me_re_p = marginal_effects(m_re_p; n_quadrature=12)
        function _re_probit_ame_fn(th, X_mat)
            b = th[1:(end - 1)]
            su = exp(th[end])
            s = sqrt(1.0 + su^2)
            eta = X_mat * b
            me_x = mean(pdf.(Normal(), eta ./ s) .* (b[2] / s))
            e1 = eta .+ (1.0 .- X_mat[:, 3]) .* b[3]
            e0 = eta .- X_mat[:, 3] .* b[3]
            me_d = mean(cdf.(Normal(), e1 ./ s) .- cdf.(Normal(), e0 ./ s))
            return [me_x, me_d]
        end
        th_p = vcat(m_re_p.beta, log(m_re_p.sigma_u))
        J_fd_p = zeros(2, length(th_p))
        for c in eachindex(th_p)
            tp = copy(th_p); tp[c] += eps_fd
            tm = copy(th_p); tm[c] -= eps_fd
            J_fd_p[:, c] .= (_re_probit_ame_fn(tp, m_re_p.X) .- _re_probit_ame_fn(tm, m_re_p.X)) ./ (2 * eps_fd)
        end
        V_full_p = MacroEconometricModels._re_probit_full_vcov(m_re_p, 12)
        se_fd_p = sqrt.(diag(J_fd_p * V_full_p * J_fd_p'))
        @test isapprox(me_re_p.effects, _re_probit_ame_fn(th_p, m_re_p.X); atol=1e-10)
        @test isapprox(me_re_p.se, se_fd_p; rtol=1e-5)

        # 5. RE Logit & Probit loglik_null under true H0: β_slopes = 0, σ_u = 1.5
        # Previously pooled σ_u=0 null gave LR >> 50 (100% false rejection); RE null gives valid χ²(1)!
        rng = Xoshiro(3203)
        n_null_reps = 25
        rej_logit = 0
        rej_probit = 0
        for _ in 1:n_null_reps
            N0, T0 = 40, 8
            n0 = N0 * T0
            g0 = repeat(1:N0, inner=T0); t0 = repeat(1:T0, N0)
            x0 = randn(rng, n0)
            a0 = repeat(randn(rng, N0) .* 1.5, inner=T0)
            yl0 = Float64.(rand(rng, n0) .< 1.0 ./ (1.0 .+ exp.(-a0)))
            yp0 = Float64.(rand(rng, n0) .< cdf.(Normal(), a0))
            pdl0 = xtset(DataFrame(id=g0, t=t0, y=yl0, x=x0), :id, :t)
            pdp0 = xtset(DataFrame(id=g0, t=t0, y=yp0, x=x0), :id, :t)
            ml = estimate_panel_logit(pdl0, :y, [:x]; model=:re, cov_type=:mle)
            mp = estimate_panel_probit(pdp0, :y, [:x]; model=:re, cov_type=:mle)
            # RE null loglik is strictly above pooled Bernoulli null when σ_u > 0
            pbar_l = clamp(mean(yl0), 1e-10, 1.0 - 1e-10)
            ll_pool_l = n0 * (pbar_l * log(pbar_l) + (1.0 - pbar_l) * log(1.0 - pbar_l))
            @test ml.loglik_null > ll_pool_l + 5.0
            lr_l = max(2.0 * (ml.loglik - ml.loglik_null), 0.0)
            lr_p = max(2.0 * (mp.loglik - mp.loglik_null), 0.0)
            ccdf(Chisq(1), lr_l) < 0.05 && (rej_logit += 1)
            ccdf(Chisq(1), lr_p) < 0.05 && (rej_probit += 1)
        end
        @test rej_logit / n_null_reps <= 0.25
        @test rej_probit / n_null_reps <= 0.25
    end

    # =========================================================================
    # D5: StatsAPI dof / dof_residual / aic / bic / loglik parity across all models
    # =========================================================================
    @testset "D5: Panel loglik / AIC / BIC / dof parity & AB/BB NaN" begin
        rng = Xoshiro(3301)
        N, T_p = 30, 8
        n = N * T_p
        gid = repeat(1:N, inner=T_p); tid = repeat(1:T_p, N)
        x1 = randn(rng, n); x2 = randn(rng, n)
        alpha = repeat(randn(rng, N) .* 2.0, inner=T_p)
        y = 1.0 .+ alpha .+ 1.2 .* x1 .- 0.7 .* x2 .+ 0.6 .* randn(rng, n)
        yb = Float64.(rand(rng, n) .< 1.0 ./ (1.0 .+ exp.(-(0.2 .+ 0.8 .* x1 .+ 0.5 .* alpha))))
        pd = xtset(DataFrame(id=gid, t=tid, y=y, yb=yb, x1=x1, x2=x2), :id, :t)

        models_ll = Any[
            estimate_panel_reg(pd, :y, [:x1, :x2]; model=:fe),
            estimate_panel_reg(pd, :y, [:x1, :x2]; model=:fe, twoway=true),
            estimate_panel_reg(pd, :y, [:x1, :x2]; model=:fe, absorb=[:entity, :time]),
            estimate_panel_reg(pd, :y, [:x1, :x2]; model=:re),
            estimate_panel_reg(pd, :y, [:x1, :x2]; model=:cre),
            estimate_panel_reg(pd, :y, [:x1, :x2]; model=:fd),
            estimate_panel_reg(pd, :y, [:x1, :x2]; model=:between),
            estimate_panel_logit(pd, :yb, [:x1]; model=:pooled),
            estimate_panel_logit(pd, :yb, [:x1]; model=:fe),
            estimate_panel_logit(pd, :yb, [:x1]; model=:re),
            estimate_panel_logit(pd, :yb, [:x1]; model=:cre),
            estimate_panel_probit(pd, :yb, [:x1]; model=:pooled),
            estimate_panel_probit(pd, :yb, [:x1]; model=:re),
            estimate_panel_probit(pd, :yb, [:x1]; model=:cre),
        ]

        for m in models_ll
            @test isfinite(loglikelihood(m))
            @test isapprox(aic(m), -2.0 * loglikelihood(m) + 2.0 * dof(m); atol=1e-10)
            @test isapprox(bic(m), -2.0 * loglikelihood(m) + log(nobs(m)) * dof(m); atol=1e-10)
            @test dof_residual(m) == nobs(m) - dof(m)
        end

        # Verify RE loglik uses true GLS multivariate Gaussian likelihood (strictly > pooled SSR ll)
        m_re = models_ll[4]
        ssr_pool = dot(m_re.residuals, m_re.residuals)
        ll_pool_wrong = -n / 2 * (log(2pi) + log(ssr_pool / n) + 1.0)
        @test loglikelihood(m_re) > ll_pool_wrong + 20.0

        # Dynamic panel GMM (:ab, :bb) have NaN loglik/aic/bic
        rng = Xoshiro(3302)
        N_d, T_d = 35, 8
        y_dyn = zeros(N_d * T_d); x_dyn = randn(rng, N_d * T_d)
        a_dyn = randn(rng, N_d)
        for i in 1:N_d
            off = (i - 1) * T_d
            y_dyn[off + 1] = a_dyn[i] + randn(rng)
            for t in 2:T_d
                y_dyn[off + t] = 0.5 * y_dyn[off + t - 1] + 0.8 * x_dyn[off + t] + a_dyn[i] + 0.5 * randn(rng)
            end
        end
        pd_dyn = xtset(DataFrame(id=repeat(1:N_d, inner=T_d), t=repeat(1:T_d, N_d),
                                 y=y_dyn, x=x_dyn), :id, :t)
        m_ab = estimate_panel_reg(pd_dyn, :y, [:x]; model=:ab)
        m_bb = estimate_panel_reg(pd_dyn, :y, [:x]; model=:bb)
        for md in (m_ab, m_bb)
            @test isnan(loglikelihood(md))
            @test isnan(aic(md))
            @test isnan(bic(md))
        end
    end

    # =========================================================================
    # G4 & G5: Underdetermined guards, CRE time-invariant pruning, AB/BB gaps
    # =========================================================================
    @testset "G4 & G5: Underdetermined guards, CRE pruning, AB/BB short groups & gaps" begin
        rng = Xoshiro(3401)
        # Underdetermined Between (N=3, k=2 => N <= k+1) and RE (n=4, k=3 => n <= k+1)
        pd_small = xtset(DataFrame(id=[1, 1, 2, 2, 3, 3], t=[1, 2, 1, 2, 1, 2],
                                   y=randn(rng, 6), x1=randn(rng, 6), x2=randn(rng, 6),
                                   x3=randn(rng, 6), x4=randn(rng, 6), x5=randn(rng, 6),
                                   yb=[0.0, 1.0, 1.0, 0.0, 1.0, 0.0]), :id, :t)
        @test_throws ArgumentError estimate_panel_reg(pd_small, :y, [:x1, :x2]; model=:between)
        @test_throws ArgumentError estimate_panel_reg(pd_small, :y, [:x1, :x2, :x3, :x4, :x5]; model=:re)
        @test_throws ArgumentError estimate_panel_logit(pd_small, :yb, [:x1, :x2, :x3, :x4, :x5]; model=:pooled)
        @test_throws ArgumentError estimate_panel_probit(pd_small, :yb, [:x1, :x2, :x3, :x4, :x5]; model=:re)

        # CRE with time-invariant covariate z cleanly prunes z_mean across linear/logit/probit
        rng = Xoshiro(3402)
        N, T_p = 35, 6
        n = N * T_p
        gid = repeat(1:N, inner=T_p); tid = repeat(1:T_p, N)
        x = randn(rng, n)
        z = repeat(randn(rng, N), inner=T_p)  # strictly time-invariant
        a = repeat(randn(rng, N) .* 0.7, inner=T_p)
        y = 0.5 .+ 1.2 .* x .+ 0.8 .* z .+ a .+ 0.5 .* randn(rng, n)
        yb = Float64.(rand(rng, n) .< 1.0 ./ (1.0 .+ exp.(-(0.8 .* x .+ 0.6 .* z .+ a))))
        pd_ti = xtset(DataFrame(id=gid, t=tid, y=y, yb=yb, x=x, z=z), :id, :t)

        m_cre_lin = estimate_panel_reg(pd_ti, :y, [:x, :z]; model=:cre, collinearity=:error)
        @test m_cre_lin.varnames == ["x", "z", "x_mean"]
        @test all(isfinite.(stderror(m_cre_lin))) && all(stderror(m_cre_lin) .> 0.0)

        m_cre_log = estimate_panel_logit(pd_ti, :yb, [:x, :z]; model=:cre)
        @test m_cre_log.varnames == ["_cons", "x", "z", "x_mean"]
        @test m_cre_log.converged && all(stderror(m_cre_log) .> 0.0)

        m_cre_pr = estimate_panel_probit(pd_ti, :yb, [:x, :z]; model=:cre)
        @test m_cre_pr.varnames == ["_cons", "x", "z", "x_mean"]
        @test m_cre_pr.converged && all(stderror(m_cre_pr) .> 0.0)

        # AB/BB filters short groups (T_g <= 2) with warning and rejects interior time_id gaps
        rng = Xoshiro(3403)
        N_d, T_d = 25, 7
        gid_d = Int[]; tid_d = Int[]; y_d = Float64[]; x_d = Float64[]
        for i in 1:N_d
            a_i = randn(rng)
            yi_prev = a_i + randn(rng)
            ti_end = i <= 2 ? 2 : T_d  # groups 1 and 2 have T_g = 2 (< 3)
            for t in 1:ti_end
                xi = randn(rng)
                yi = t == 1 ? yi_prev : 0.4 * yi_prev + 0.9 * xi + a_i + 0.5 * randn(rng)
                push!(gid_d, i); push!(tid_d, t); push!(y_d, yi); push!(x_d, xi)
                yi_prev = yi
            end
        end
        pd_short = xtset(DataFrame(id=gid_d, t=tid_d, y=y_d, x=x_d), :id, :t)
        m_ab_short = @test_logs (:warn, r"dropping 2 group") estimate_panel_reg(pd_short, :y, [:x]; model=:ab)
        @test m_ab_short.n_groups == N_d - 2
        @test all(isfinite.(coef(m_ab_short)))

        # Interior gap (group 3 missing t=4) MUST throw ArgumentError
        keep_gap = [!(gid_d[k] == 3 && tid_d[k] == 4) for k in eachindex(gid_d)]
        pd_gap = xtset(DataFrame(id=gid_d[keep_gap], t=tid_d[keep_gap],
                                 y=y_d[keep_gap], x=x_d[keep_gap]), :id, :t)
        @test_throws ArgumentError estimate_panel_reg(pd_gap, :y, [:x]; model=:ab)
        @test_throws ArgumentError estimate_panel_reg(pd_gap, :y, [:x]; model=:bb)
    end

    # =========================================================================
    # G8: Biennial (2000, 2002, ...) == unit-step across panel estimators
    # =========================================================================
    @testset "G8: Biennial panel invariance across FD, FD-IV, Prais-Winsten, DK, tests" begin
        rng = Xoshiro(3501)
        N, T_p = 25, 7
        n = N * T_p
        gid = repeat(1:N, inner=T_p)
        t_unit = repeat(1:T_p, N)
        t_bien = repeat(2000:2:(2000 + 2 * (T_p - 1)), N)
        x = randn(rng, n)
        z = randn(rng, n)
        u = randn(rng, n)
        xe = 0.7 .* z .+ 0.3 .* u .+ 0.2 .* randn(rng, n)
        a = repeat(randn(rng, N), inner=T_p)
        y = a .+ 1.3 .* x .+ 1.8 .* xe .+ u

        pd_u = xtset(DataFrame(id=gid, t=t_unit, y=y, x=x, xe=xe, z=z), :id, :t)
        pd_b = xtset(DataFrame(id=gid, t=t_bien, y=y, x=x, xe=xe, z=z), :id, :t)

        # FD
        fd_u = estimate_panel_reg(pd_u, :y, [:x]; model=:fd)
        fd_b = estimate_panel_reg(pd_b, :y, [:x]; model=:fd)
        @test fd_u.n_obs == fd_b.n_obs == N * (T_p - 1)
        @test isapprox(coef(fd_u), coef(fd_b); atol=1e-12)
        @test isapprox(stderror(fd_u), stderror(fd_b); atol=1e-12)

        # FD-IV
        fdiv_u = estimate_panel_iv(pd_u, :y, [:x], [:xe], [:z]; model=:fd)
        fdiv_b = estimate_panel_iv(pd_b, :y, [:x], [:xe], [:z]; model=:fd)
        @test fdiv_u.n_obs == fdiv_b.n_obs
        @test isapprox(coef(fdiv_u), coef(fdiv_b); atol=1e-11)
        @test isapprox(stderror(fdiv_u), stderror(fdiv_b); atol=1e-11)

        # Prais-Winsten AR(1) (:common and :panel_specific)
        for ar_m in (:common, :panel_specific)
            pw_u = estimate_panel_reg(pd_u, :y, [:x]; model=:fe, ar1=ar_m)
            pw_b = estimate_panel_reg(pd_b, :y, [:x]; model=:fe, ar1=ar_m)
            @test isapprox(coef(pw_u), coef(pw_b); atol=1e-12)
            @test isapprox(pw_u.ar1_rho, pw_b.ar1_rho; atol=1e-12)
        end

        # Driscoll-Kraay HAC
        dk_u = estimate_panel_reg(pd_u, :y, [:x]; model=:fe, cov_type=:driscoll_kraay)
        dk_b = estimate_panel_reg(pd_b, :y, [:x]; model=:fe, cov_type=:driscoll_kraay)
        @test isapprox(stderror(dk_u), stderror(dk_b); atol=1e-12)

        # Wooldridge AR(1) & Pesaran CD on :fd
        w_u = test_wooldridge_ar(estimate_panel_reg(pd_u, :y, [:x]; model=:fe))
        w_b = test_wooldridge_ar(estimate_panel_reg(pd_b, :y, [:x]; model=:fe))
        @test isapprox(w_u.statistic, w_b.statistic; atol=1e-12)
        cd_u = test_pesaran_cd(fd_u)
        cd_b = test_pesaran_cd(fd_b)
        @test isapprox(cd_u.statistic, cd_b.statistic; atol=1e-12)

        # Interior gap on unit-step grid [1, 2, 3, 5, 6] retains dt=1 and skips gap 3->5
        keep_g = t_unit .!= 4
        pd_g = xtset(DataFrame(id=gid[keep_g], t=t_unit[keep_g], y=y[keep_g], x=x[keep_g]), :id, :t)
        fd_g = estimate_panel_reg(pd_g, :y, [:x]; model=:fd)
        @test fd_g.n_obs == N * (T_p - 3)  # drops (3->4) and (4->5) transitions
    end

    # =========================================================================
    # H5: cov_type=:mle alias on estimate_panel_logit & estimate_panel_probit
    # =========================================================================
    @testset "H5: cov_type=:mle matches :ols on panel logit & probit" begin
        rng = Xoshiro(3601)
        N, T_p = 30, 6
        n = N * T_p
        gid = repeat(1:N, inner=T_p); tid = repeat(1:T_p, N)
        x = randn(rng, n)
        a = repeat(randn(rng, N) .* 0.6, inner=T_p)
        y = Float64.(rand(rng, n) .< 1.0 ./ (1.0 .+ exp.(-(0.8 .* x .+ a))))
        pd = xtset(DataFrame(id=gid, t=tid, y=y, x=x), :id, :t)

        for mod in (:pooled, :fe, :re, :cre)
            m_ols = estimate_panel_logit(pd, :y, [:x]; model=mod, cov_type=:ols)
            m_mle = estimate_panel_logit(pd, :y, [:x]; model=mod, cov_type=:mle)
            @test m_mle.cov_type == :mle
            @test isapprox(coef(m_mle), coef(m_ols); atol=1e-12)
            @test isapprox(vcov(m_mle), vcov(m_ols); atol=1e-12)
            @test occursin("LR χ²", sprint(show, m_mle))
        end

        for mod in (:pooled, :re, :cre)
            m_ols = estimate_panel_probit(pd, :y, [:x]; model=mod, cov_type=:ols)
            m_mle = estimate_panel_probit(pd, :y, [:x]; model=mod, cov_type=:mle)
            @test m_mle.cov_type == :mle
            @test isapprox(coef(m_mle), coef(m_ols); atol=1e-12)
            @test isapprox(vcov(m_mle), vcov(m_ols); atol=1e-12)
            @test occursin("LR χ²", sprint(show, m_mle))
        end
    end

    # =========================================================================
    # #1177: RE Step 1 prunes time-invariant columns (unbiased sigma_e^2, 0 warnings)
    # =========================================================================
    @testset "#1177: RE with time-invariant regressors has unbiased sigma_e^2 and zero warnings" begin
        rng = Xoshiro(117701)
        N_re, T_re, R_re = 30, 2, 100
        gid_re = repeat(1:N_re, inner=T_re)
        tid_re = repeat(1:T_re, N_re)
        se2_re = Vector{Float64}(undef, R_re)
        se2_fe = Vector{Float64}(undef, R_re)
        xvars = [:x_tv, :z1, :z2, :z3, :z4, :z5]
        for r in 1:R_re
            x_tv = randn(rng, N_re * T_re)
            Z_ti = repeat(randn(rng, N_re, 5), inner=(T_re, 1))
            a_i = repeat(randn(rng, N_re), inner=T_re)
            y_r = 2.0 .+ a_i .+ 1.5 .* x_tv .+ Z_ti * [0.5, -0.3, 0.2, 0.4, -0.1] .+ randn(rng, N_re * T_re)
            df_r = DataFrame(id=gid_re, t=tid_re, y=y_r, x_tv=x_tv,
                             z1=Z_ti[:, 1], z2=Z_ti[:, 2], z3=Z_ti[:, 3],
                             z4=Z_ti[:, 4], z5=Z_ti[:, 5])
            pd_r = xtset(df_r, :id, :t)
            m_re = @test_logs min_level=Test.Logging.Warn estimate_panel_reg(pd_r, :y, xvars; model=:re)
            m_fe = estimate_panel_reg(pd_r, :y, [:x_tv]; model=:fe)
            se2_re[r] = m_re.sigma_e^2
            se2_fe[r] = m_fe.sigma_e^2
            @test isapprox(se2_re[r], se2_fe[r]; rtol=1e-10)
        end
        # Exact identity: RE Step 1 sigma_e^2 == FE sigma_e^2 on TV columns (old code biased +20.8%)
        @test abs(mean(se2_re) - 1.0) < 0.12

        # All-time-invariant corner (k_tv == 0) runs without singular warning & uses dof = n - N
        Z_only = repeat(randn(rng, N_re, 2), inner=(T_re, 1))
        y_ti = 1.0 .+ repeat(randn(rng, N_re), inner=T_re) .+ Z_only * [0.8, -0.5] .+ randn(rng, N_re * T_re)
        pd_ti = xtset(DataFrame(id=gid_re, t=tid_re, y=y_ti, z1=Z_only[:, 1], z2=Z_only[:, 2]), :id, :t)
        m_ti = @test_logs min_level=Test.Logging.Warn estimate_panel_reg(pd_ti, :y, [:z1, :z2]; model=:re)
        @test isfinite(m_ti.sigma_e) && m_ti.sigma_e > 0.0
    end
end
