# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# AUD-W2 (#1109): LDV cov_type=:mle/:ols parity, Probit :oim/:eim info_type,
# :cluster support & G >= 2 guards across NegBin/Tobit/TruncReg/MNL/Ordered,
# ordered constant & tobit uncensored & RI N > npar guards, discrete {0,1} AMEs,
# and damped backtracking Newton in _nr_mlogit.

using Test
using MacroEconometricModels
using LinearAlgebra
using Statistics
using Random
using Distributions
using ForwardDiff

const _M = MacroEconometricModels

@testset "AUD-W2 LDV Estimators" begin

    @testset "H5: :mle and :ols cov_type interchangeability across LDV estimators" begin
        rng = Xoshiro(1109301)
        n = 300
        x1 = randn(rng, n)
        x2 = randn(rng, n)
        X = hcat(ones(n), x1, x2)

        # Binary logit & probit
        p_bin = 1.0 ./ (1.0 .+ exp.(-(0.2 .+ 0.9 .* x1 .- 0.7 .* x2)))
        y_bin = Float64.(rand(rng, n) .< p_bin)
        ml_ols = estimate_logit(y_bin, X; cov_type=:ols)
        ml_mle = estimate_logit(y_bin, X; cov_type=:mle)
        @test coef(ml_mle) ≈ coef(ml_ols) atol=1e-12
        @test vcov(ml_mle) ≈ vcov(ml_ols) atol=1e-12

        mp_ols = estimate_probit(y_bin, X; cov_type=:ols)
        mp_mle = estimate_probit(y_bin, X; cov_type=:mle)
        @test coef(mp_mle) ≈ coef(mp_ols) atol=1e-12
        @test vcov(mp_mle) ≈ vcov(mp_ols) atol=1e-12

        # Poisson
        mu_p = exp.(0.3 .+ 0.5 .* x1 .- 0.3 .* x2)
        y_cnt = Float64.([rand(rng, Poisson(m)) for m in mu_p])
        mpo_mle = estimate_poisson(y_cnt, X; cov_type=:mle)
        mpo_ols = estimate_poisson(y_cnt, X; cov_type=:ols)
        @test coef(mpo_ols) ≈ coef(mpo_mle) atol=1e-12
        @test vcov(mpo_ols) ≈ vcov(mpo_mle) atol=1e-12

        # Multinomial logit + Hausman IIA with :mle
        V_mnl = hcat(zeros(n), 0.3 .+ 0.8 .* x1 .- 0.4 .* x2, -0.2 .- 0.5 .* x1 .+ 0.7 .* x2)
        P_mnl = exp.(V_mnl) ./ sum(exp.(V_mnl); dims=2)
        u_m = rand(rng, n)
        y_mnl = [u_m[i] < P_mnl[i, 1] ? 1 : (u_m[i] < P_mnl[i, 1] + P_mnl[i, 2] ? 2 : 3) for i in 1:n]
        mm_ols = estimate_mlogit(y_mnl, X; cov_type=:ols)
        mm_mle = estimate_mlogit(y_mnl, X; cov_type=:mle)
        @test coef(mm_mle) ≈ coef(mm_ols) atol=1e-12
        @test vcov(mm_mle) ≈ vcov(mm_ols) atol=1e-12
        iia_ols = test_hausman_iia(mm_ols; omit_category=3)
        iia_mle = test_hausman_iia(mm_mle; omit_category=3)
        @test iia_mle.statistic ≈ iia_ols.statistic rtol=1e-10

        # Ordered logit & probit (no intercept column)
        X_ord = hcat(x1, x2)
        ystar = 0.8 .* x1 .- 0.5 .* x2 .+ randn(rng, n)
        y_ord = [ys < -0.4 ? 1 : (ys < 0.7 ? 2 : 3) for ys in ystar]
        mol_ols = estimate_ologit(y_ord, X_ord; cov_type=:ols)
        mol_mle = estimate_ologit(y_ord, X_ord; cov_type=:mle)
        @test coef(mol_mle) ≈ coef(mol_ols) atol=1e-12
        @test vcov(mol_mle) ≈ vcov(mol_ols) atol=1e-12

        mop_ols = estimate_oprobit(y_ord, X_ord; cov_type=:ols)
        mop_mle = estimate_oprobit(y_ord, X_ord; cov_type=:mle)
        @test coef(mop_mle) ≈ coef(mop_ols) atol=1e-12
        @test vcov(mop_mle) ≈ vcov(mop_ols) atol=1e-12
    end

    @testset "H5: estimate_probit info_type=:oim matches exact observed Hessian" begin
        rng = Xoshiro(1109302)
        n = 250
        X = hcat(ones(n), randn(rng, n, 2))
        y = Float64.(rand(rng, n) .< cdf.(Normal(), X * [0.3, 1.1, -0.8]))

        m_eim = estimate_probit(y, X; cov_type=:mle, info_type=:eim)
        m_oim = estimate_probit(y, X; cov_type=:mle, info_type=:oim)
        @test coef(m_oim) ≈ coef(m_eim) atol=1e-12
        @test !isapprox(vcov(m_oim), vcov(m_eim); rtol=1e-4)

        # Independent oracle: exact ForwardDiff Hessian of negative probit log-likelihood
        function probit_negll(b)
            N = Normal(zero(eltype(b)), one(eltype(b)))
            s = zero(eltype(b))
            for i in 1:n
                eta = dot(@view(X[i, :]), b)
                s -= y[i] == 1.0 ? logcdf(N, eta) : logccdf(N, eta)
            end
            return s
        end
        H_fd = ForwardDiff.hessian(probit_negll, coef(m_oim))
        @test vcov(m_oim) ≈ inv(H_fd) rtol=1e-8

        # Propagates into QML sandwich bread as well
        m_hc0_eim = estimate_probit(y, X; cov_type=:hc0, info_type=:eim)
        m_hc0_oim = estimate_probit(y, X; cov_type=:hc0, info_type=:oim)
        @test !isapprox(vcov(m_hc0_oim), vcov(m_hc0_eim); rtol=1e-4)
        @test_throws ArgumentError estimate_probit(y, X; info_type=:bogus)
    end

    @testset "H5 & G5: :cluster SEs on NegBin, Tobit, TruncReg & G >= 2 guards" begin
        rng = Xoshiro(1109303)
        G = 20
        n_per = 15
        n = G * n_per
        cl = repeat(1:G, inner=n_per)
        g_shock = repeat(randn(rng, G), inner=n_per)
        x1 = randn(rng, n)
        X = hcat(ones(n), x1)

        # 1. NegBin2 :cluster hand-verified via ForwardDiff per-obs score cluster meat
        mu_nb = exp.(0.6 .+ 0.5 .* x1 .+ 0.4 .* g_shock)
        y_nb = Float64.([rand(rng, NegativeBinomial(2.0, 2.0 / (2.0 + m))) for m in mu_nb])
        m_nb_mle = estimate_negbin(y_nb, X; cov_type=:mle)
        m_nb_ols = estimate_negbin(y_nb, X; cov_type=:ols)
        m_nb_hc1 = estimate_negbin(y_nb, X; cov_type=:hc1)
        m_nb_cl  = estimate_negbin(y_nb, X; cov_type=:cluster, clusters=cl)
        @test m_nb_cl.cov_type === :cluster
        @test vcov(m_nb_ols) ≈ vcov(m_nb_mle) atol=1e-12
        @test !isapprox(vcov(m_nb_cl), vcov(m_nb_mle); rtol=1e-3)
        @test !isapprox(vcov(m_nb_hc1), vcov(m_nb_mle); rtol=1e-3)
        # Hand-check analytical NB2 score against ForwardDiff gradient of single-obs loglik
        off0 = zeros(n)
        p_nb = vcat(m_nb_cl.beta, log(m_nb_cl.alpha))
        S_an = _M._nb2_score_matrix(m_nb_cl.beta, m_nb_cl.alpha, y_nb, X, off0; log_alpha=true)
        S_fd = Matrix{Float64}(undef, n, 3)
        for i in 1:n
            S_fd[i, :] .= ForwardDiff.gradient(
                p -> _M._nb2_loglik(@view(p[1:2]), exp(p[3]), [y_nb[i]], X[i:i, :], [0.0]), p_nb)
        end
        @test S_an ≈ S_fd rtol=1e-8
        @test_throws ArgumentError estimate_negbin(y_nb, X; cov_type=:cluster)
        @test_throws ArgumentError estimate_negbin(y_nb, X; cov_type=:cluster, clusters=ones(Int, n))

        # 2. Tobit (:normal and :logistic) + TruncReg :cluster & :hc1
        ystar = 0.6 .+ 1.2 .* x1 .+ 0.6 .* g_shock .+ randn(rng, n)
        y_tob = max.(ystar, 0.0)
        mt_mle = estimate_tobit(y_tob, X; lower=0.0, cov_type=:mle)
        mt_ols = estimate_tobit(y_tob, X; lower=0.0, cov_type=:ols)
        mt_cl  = estimate_tobit(y_tob, X; lower=0.0, cov_type=:cluster, clusters=cl)
        @test vcov(mt_ols) ≈ vcov(mt_mle) atol=1e-12
        @test !isapprox(vcov(mt_cl), vcov(mt_mle); rtol=1e-3)
        @test all(isfinite, stderror(mt_cl)) && all(>(0.0), stderror(mt_cl))

        mt_log_mle = estimate_tobit(y_tob, X; lower=0.0, dist=:logistic, cov_type=:mle)
        mt_log_cl  = estimate_tobit(y_tob, X; lower=0.0, dist=:logistic, cov_type=:cluster, clusters=cl)
        @test !isapprox(vcov(mt_log_cl), vcov(mt_log_mle); rtol=1e-3)

        keep = findall(>(0.0), ystar)
        mtr_mle = estimate_truncreg(ystar[keep], X[keep, :]; lower=0.0, cov_type=:mle)
        mtr_cl  = estimate_truncreg(ystar[keep], X[keep, :]; lower=0.0, cov_type=:cluster, clusters=cl[keep])
        @test !isapprox(vcov(mtr_cl), vcov(mtr_mle); rtol=1e-3)
        @test all(isfinite, stderror(mtr_cl)) && all(>(0.0), stderror(mtr_cl))

        @test_throws ArgumentError estimate_tobit(y_tob, X; lower=0.0, cov_type=:cluster)
        @test_throws ArgumentError estimate_tobit(y_tob, X; lower=0.0, cov_type=:cluster, clusters=ones(Int, n))
        @test_throws ArgumentError estimate_truncreg(ystar[keep], X[keep, :]; lower=0.0, cov_type=:cluster, clusters=ones(Int, length(keep)))

        # 3. G == 1 guard in mlogit, ologit, oprobit (previously divided by G - 1 == 0)
        y_cat = [ystar[i] < 0.0 ? 1 : (ystar[i] < 1.2 ? 2 : 3) for i in 1:n]
        @test_throws ArgumentError estimate_mlogit(y_cat, X; cov_type=:cluster, clusters=ones(Int, n))
        @test_throws ArgumentError estimate_ologit(y_cat, reshape(x1, :, 1); cov_type=:cluster, clusters=ones(Int, n))
        @test_throws ArgumentError estimate_oprobit(y_cat, reshape(x1, :, 1); cov_type=:cluster, clusters=ones(Int, n))
    end

    @testset "G5: ordered constant column, tobit all-censored, RI N > npar guards" begin
        rng = Xoshiro(1109304)
        n = 80
        x1 = randn(rng, n)
        y3 = [x1[i] < -0.3 ? 1 : (x1[i] < 0.4 ? 2 : 3) for i in 1:n]

        # Ordered models reject constant/intercept column in X
        X_with_const = hcat(ones(n), x1)
        @test_throws ArgumentError estimate_ologit(y3, X_with_const)
        @test_throws ArgumentError estimate_oprobit(y3, X_with_const)

        # Tobit rejects all-left-censored and all-right-censored samples
        @test_throws ArgumentError estimate_tobit(zeros(n), X_with_const; lower=0.0)
        @test_throws ArgumentError estimate_tobit(fill(5.0, n), X_with_const; lower=-Inf, upper=5.0)

        # RI discrete choice rejects N <= npar
        J, S, K, M = 2, 2, 2, 1
        attrs = randn(rng, J, S, K, M)
        @test_throws ArgumentError estimate_ri_logit([1, 2], attrs, [1, 1]; normalize=:omega_one)
        @test_throws ArgumentError estimate_ri_logit([1, 2, 1], attrs, [1, 1, 1]; normalize=:none)
    end

    @testset "B10-B13: discrete {0,1} AMEs in Tobit, MNL, Ordered & damped _nr_mlogit" begin
        rng = Xoshiro(1109305)
        n = 400
        x_cont = randn(rng, n)
        d_bin = Float64.(rand(rng, n) .< 0.5)
        X_b = hcat(ones(n), x_cont, d_bin)

        # 1. Tobit discrete {0,1} differences across all 3 targets and normal/logistic
        ystar = -0.3 .+ 0.7 .* x_cont .+ 1.4 .* d_bin .+ randn(rng, n)
        y_tob = max.(ystar, 0.0)
        for dist_sym in (:normal, :logistic)
            mt = estimate_tobit(y_tob, X_b; lower=0.0, dist=dist_sym, varnames=["const", "x", "d"])
            for tgt in (:unconditional, :conditional, :probability)
                me = marginal_effects(mt; target=tgt)
                # Independent discrete-difference oracle for binary column 3
                eta1 = X_b * mt.beta .+ (1.0 .- d_bin) .* mt.beta[3]
                eta0 = X_b * mt.beta .- d_bin .* mt.beta[3]
                disc_ref = mean(_M._tobit_level(eta1[i], mt.sigma, 0.0, Inf, tgt, dist_sym) -
                                _M._tobit_level(eta0[i], mt.sigma, 0.0, Inf, tgt, dist_sym) for i in 1:n)
                cont_old = mean(_M._mm_scale(dot(@view(X_b[i, :]), mt.beta), mt.sigma, 0.0, Inf, tgt, dist_sym)
                                for i in 1:n) * mt.beta[3]
                @test me.effects[3] ≈ disc_ref rtol=1e-10
                @test !isapprox(me.effects[3], cont_old; rtol=1e-3)
                @test isfinite(me.se[3]) && me.se[3] > 0
            end
        end

        # 2. Multinomial logit discrete {0,1} differences (sum to 0 across J, != continuous deriv)
        V_m = hcat(zeros(n), 0.1 .+ 0.7 .* x_cont .+ 1.5 .* d_bin, -0.2 .- 0.6 .* x_cont .- 1.2 .* d_bin)
        P_m = exp.(V_m) ./ sum(exp.(V_m); dims=2)
        u_m = rand(rng, n)
        y_m = [u_m[i] < P_m[i, 1] ? 1 : (u_m[i] < P_m[i, 1] + P_m[i, 2] ? 2 : 3) for i in 1:n]
        mm = estimate_mlogit(y_m, X_b; varnames=["const", "x", "d"])
        me_m = marginal_effects(mm)
        X1 = copy(X_b); X1[:, 3] .= 1.0
        X0 = copy(X_b); X0[:, 3] .= 0.0
        disc_mnl = vec(mean(predict(mm, X1) .- predict(mm, X0); dims=1))
        @test me_m.effects[2, :] ≈ disc_mnl atol=1e-10
        @test abs(sum(me_m.effects[2, :])) < 1e-12
        @test all(isfinite, me_m.se[2, :]) && all(>(0.0), me_m.se[2, :])

        # 3. Ordered logit & probit discrete {0,1} differences
        X_ob = hcat(x_cont, d_bin)
        y_o = [ys < -0.3 ? 1 : (ys < 1.1 ? 2 : 3) for ys in ystar]
        for est_fn in (estimate_ologit, estimate_oprobit)
            mo = est_fn(y_o, X_ob; varnames=["x", "d"])
            me_o = marginal_effects(mo)
            Xo1 = copy(X_ob); Xo1[:, 2] .= 1.0
            Xo0 = copy(X_ob); Xo0[:, 2] .= 0.0
            disc_ord = vec(mean(predict(mo, Xo1) .- predict(mo, Xo0); dims=1))
            @test me_o.effects[2, :] ≈ disc_ord atol=1e-10
            @test abs(sum(me_o.effects[2, :])) < 1e-12
            @test all(isfinite, me_o.se[2, :]) && all(>(0.0), me_o.se[2, :])
        end

        # 4. Damped backtracking _nr_mlogit converges cleanly on steep/ill-scaled covariates
        X_steep = hcat(ones(n), 15.0 .* x_cont, d_bin)
        mm_steep = estimate_mlogit(y_m, X_steep; max_iter=200)
        @test mm_steep.converged
        ll_chk, sc_chk, _ = _M._mlogit_loglik_score_hessian(mm_steep.y, X_steep, mm_steep.beta, 3)
        @test mm_steep.loglik ≈ ll_chk atol=1e-10
        @test maximum(abs, sc_chk) < 1e-5
    end

    @testset "EMP-128: StatsAPI.residuals(::RILogitModel)" begin
        rng = Xoshiro(12801)
        J, S, K, M = 3, 2, 2, 1
        attrs = randn(rng, J, S, K, M)
        n_ri = 60
        choices = rand(rng, 1:J, n_ri)
        env_id = ones(Int, n_ri)
        m_ri = estimate_ri_logit(choices, attrs, env_id; normalize=:omega_one)
        R = residuals(m_ri)
        P = fitted(m_ri)
        @test size(R) == (n_ri, J)
        @test all(abs.(sum(R; dims=2)) .< 1e-12)
        for i in 1:n_ri, j in 1:J
            @test R[i, j] ≈ ((choices[i] == j ? 1.0 : 0.0) - P[i, j]) atol=1e-12
        end
        @test_throws ArgumentError residuals(m_ri; kind=:bogus)
    end

    @testset "#1177: RI logit 15-seed recovery without zero/SE=0 collapse" begin
        J, S, K, M = 3, 2, 2, 2
        attrs = randn(Xoshiro(3600), J, S, K, M)
        priors = [0.6 0.3; 0.4 0.7]
        beta_true = [1.5, -1.0]
        N_obs = 3000

        # Precompute true conditional choice probabilities per environment
        cond_probs = Vector{Matrix{Float64}}(undef, M)
        for m in 1:M
            U_m = reshape(reshape(attrs[:, :, :, m], J * S, K) * beta_true, J, S)
            sol_m = solve_ri_discrete(U_m, priors[:, m]; omega=1.0, tol=1e-12)
            cond_probs[m] = sol_m.cond_probs
        end

        for rep in 1:15
            rng = Xoshiro(36000 + rep)
            envs = [mod1(i, M) for i in 1:N_obs]
            states = [rand(rng) < priors[1, envs[i]] ? 1 : 2 for i in 1:N_obs]
            choices = Vector{Int}(undef, N_obs)
            ll_true = 0.0
            for i in 1:N_obs
                p_col = cond_probs[envs[i]][:, states[i]]
                u = rand(rng)
                c = u < p_col[1] ? 1 : (u < p_col[1] + p_col[2] ? 2 : 3)
                choices[i] = c
                ll_true += log(max(p_col[c], 1e-15))
            end
            m = estimate_ri_logit(choices, attrs, envs;
                                  state_id=states, priors=priors, normalize=:omega_one)
            @test m.converged
            @test m.loglik >= ll_true - 1e-3
            @test all(isfinite, m.beta)
            @test maximum(abs.(m.beta .- beta_true)) < 0.35
            se = stderror(m)[1:K]
            @test all(isfinite, se)
            @test all(>(0.01), se)
        end
    end
end
