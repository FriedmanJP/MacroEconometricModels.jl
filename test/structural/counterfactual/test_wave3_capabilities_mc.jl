# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Wave 3 (#1120) Pillars 2-6:
#   - ConstrainedOPPResult (:projection warm-start & negative R_p bugfixes,
#     JLD2 v2 round-trip, Tables, report, plot_result, reproduce)
#   - OPPResult joint Wald test + StatsAPI + rank-deficient pseudoinverse +
#     reproduce with W_z !== nothing
#   - Kernel ridge / ridge_weights / rule_weights / fat :minnorm (zero false
#     @warn) / ParameterTransform cached-menu RWMH in estimate_irf_matching
#   - Sims-Zha mode=:surprise & lucas_wedge_decomposition
#   - Leeper-Zha test_modesty / ModestyDiagnostic
#   - Antolin-Diaz, Petrella & Rubio-Ramirez (2021) driving_shocks & KL plausibility
#   - Arias SIR weight sensitivity, cross-horizon LP covariance draws across all
#     LP families, SVAR/Proxy/FastICA/VECM adapters & uniform Symbol selectors
#   - Scale & orthogonal-rotation invariance + calibrated R = 200 MC size & power

using Test
using Dates
using DataFrames
using Distributions
using LinearAlgebra
using Random
using Statistics
using StatsAPI
using Tables
using MacroEconometricModels

const MEM = MacroEconometricModels

@testset "Wave 3 Capabilities, Adapters, Invariance & MC (#1120)" begin

    @testset "1. ConstrainedOPPResult bugfixes, JLD2, reproduce & OPP Wald/StatsAPI" begin
        H = 6
        rng = Xoshiro(112010)
        Tx = randn(rng, H, 2)
        # Negative instrument loading column 1, positive column 2
        Tz = hcat(-ones(H), fill(0.6, H))
        ce = PolicyCausalEffects(outcomes=[:u], instruments=[:rate],
                                 Theta_x=[Tx], Theta_z=[Tz])

        # Case A: warm_start_feasible == true with delta_u < 0 (rate hike when Tz[:,1] < 0, or feasible rate cut!)
        # Here P0 = 0.05, delta_u = [0.01, -0.02] => P_opp = 0.05 - 0.01 - 0.012 = 0.028 > 0 (strictly feasible!)
        v_feas = -Tx * [0.01, -0.02]
        fc_feas = PolicyForecast{Float64}([:u], [v_feas], nothing, H, "2024Q1")
        loss = policy_loss([:u], H; lambda=[1.0])
        p0 = fill(0.05, H)
        r_unc = opp(fc_feas, ce, loss; instrument_path=[:rate => p0])
        @test minimum(r_unc.P_opp[1]) > 0.02
        cr_proj_ok = constrained_opp(fc_feas, ce, loss, [zlb_constraint(floor=0.0)];
                                     instrument_path=[:rate => p0], method=:projection)
        @test cr_proj_ok isa ConstrainedOPPResult{Float64}
        @test cr_proj_ok.warm_start_feasible
        # Bugfix: :projection must NEVER zero out feasible shock perturbations!
        @test cr_proj_ok.result.delta ≈ r_unc.delta atol = 1e-10

        # Case B: binding ZLB with negative R_p column (Tz[:,1] = -1.0, delta_u = [0.10, 0.0] => P_opp = -0.05 < 0)
        v_bind = -Tx * [0.10, 0.0]
        fc_bind = PolicyForecast{Float64}([:u], [v_bind], nothing, H, "2024Q2")
        cr_proj_bind = MEM._suppress_warnings() do
            constrained_opp(fc_bind, ce, loss, [zlb_constraint(floor=0.0)];
                            instrument_path=[:rate => p0], method=:projection)
        end
        @test minimum(cr_proj_bind.result.P_opp[1]) >= -1e-8

        # Case C: inference + JLD2 save_model/load_model + reproduce on ConstrainedOPPResult & OPPResult w/ W_z
        sp = smoothing_penalty(H; lambda=0.2, beta=0.99)
        loss_wz = policy_loss([:u], H; lambda=[1.0], instruments=[:rate], W_z=[sp.W_z])
        noises = 0.08 .* randn(rng, 25)
        Dx = cat((Tx .* (1 + e) for e in noises)...; dims=3)
        Dz = cat((Tz .* (1 + e) for e in noises)...; dims=3)
        ce_d = PolicyCausalEffects(outcomes=[:u], instruments=[:rate],
                                   Theta_x=[Tx], Theta_z=[Tz],
                                   Theta_x_draws=[Dx], Theta_z_draws=[Dz])
        r_opp_wz = estimate_opp(fc_feas, ce_d, loss_wz; instrument_path=[:rate => p0],
                                ridge=0.01, n_sim=64, seed=4242)
        @test isfinite(r_opp_wz.wald_stat) && r_opp_wz.wald_df == 2
        @test 0.0 <= pvalue(r_opp_wz) <= 1.0
        @test StatsAPI.pvalue(r_opp_wz) == r_opp_wz.pvalue
        @test StatsAPI.coef(r_opp_wz) == r_opp_wz.delta
        @test size(StatsAPI.vcov(r_opp_wz)) == (2, 2)
        @test length(StatsAPI.stderror(r_opp_wz)) == 2
        @test StatsAPI.dof(r_opp_wz) == 2
        @test reproduce(r_opp_wz, fc_feas, ce_d, loss_wz).matched === true

        # Rank-deficient delta_draws (1-D forecast draws on fixed 2-shock menu): Moore-Penrose pseudoinverse adjusts df = 1!
        fc_1d = PolicyForecast{Float64}([:u], [v_feas], [hcat((v_feas .* (1 + e) for e in noises)...)], H, "2024Q1")
        r_col = MEM._suppress_warnings() do
            estimate_opp(fc_1d, ce, loss; n_sim=64, seed=4243)
        end
        @test r_col.wald_df == 1
        @test isfinite(r_col.wald_stat) && 0.0 <= r_col.pvalue <= 1.0

        cr_sim = MEM._suppress_warnings() do
            constrained_opp(fc_feas, ce_d, loss_wz, [zlb_constraint(floor=-1.0)];
                            instrument_path=[:rate => p0], n_sim=32, seed=5151)
        end
        @test reproduce(cr_sim, fc_feas, ce_d, loss_wz).matched === true
        mktempdir() do dir
            p_jld = joinpath(dir, "copp.jld2")
            save_model(cr_sim, p_jld)
            cr_loaded = load_model(p_jld)
            @test cr_loaded isa ConstrainedOPPResult{Float64}
            @test cr_loaded.result.delta == cr_sim.result.delta
            @test reproduce(cr_loaded, fc_feas, ce_d, loss_wz).matched === true
        end
    end

    @testset "2. Ridge, rule_weights, fat :minnorm (zero false @warn) & ParameterTransform bank" begin
        rng = Xoshiro(112020)
        # Fat underdetermined full-row-rank system (m = 4 < n_s = 10): zero warnings!
        M_fat = randn(rng, 4, 10)
        b_fat = randn(rng, 4)
        res_fat = @test_logs begin
            MEM._policy_projection(M_fat, b_fat)
        end
        @test !res_fat.deficient
        @test res_fat.method_used == :minnorm
        @test M_fat * res_fat.nu + b_fat ≈ zeros(4) atol = 1e-11
        @test res_fat.nu ≈ pinv(M_fat) * (-b_fat) atol = 1e-11

        # Ridge + PSD ridge_weights closed-form check
        M_tall = randn(rng, 12, 4)
        b_tall = randn(rng, 12)
        c_lin = randn(rng, 4)
        W_mat = Matrix(Diagonal(0.5 .+ rand(rng, 12)))
        Z_om = randn(rng, 4, 4)
        Om = Symmetric(Z_om' * Z_om + 0.2 * I)
        lam_r = 0.35
        res_ridge = MEM._policy_projection(M_tall, b_tall; W=W_mat, c=c_lin,
                                           ridge=lam_r, ridge_weights=Matrix(Om))
        nu_exact = -((M_tall' * W_mat * M_tall + lam_r .* Matrix(Om)) \ (M_tall' * W_mat * b_tall + c_lin))
        @test res_ridge.nu ≈ nu_exact atol = 1e-10

        # rule_weights + ridge in counterfactual_rule
        H = 6
        ce_thin = PolicyCausalEffects(outcomes=[:pi], instruments=[:i],
                                      Theta_x=[randn(rng, H, 2)], Theta_z=[randn(rng, H, 2)])
        bp_thin = BaselinePath{Float64}([:pi], [:i], [randn(rng, H)], [zeros(H)], nothing, nothing, H, "b")
        r_peg = inflation_target_rule(H; pi_var=:pi, outcomes=[:pi], instruments=[:i])
        cf_rw = MEM._suppress_warnings() do
            counterfactual_rule(bp_thin, ce_thin, r_peg;
                                rule_weights=collect(1.0:H), ridge=0.1, ridge_weights=[1.0, 2.0])
        end
        @test all(isfinite, cf_rw.nu)

        # ParameterTransform + cached-menu RWMH in estimate_irf_matching + model_average reproduce
        H_m = 6
        target_vec = [-(0.7^h) for h in 1:H_m]
        V_hat = Matrix{Float64}(0.05 * I, H_m, H_m)
        target_nt = (theta_hat=target_vec, V_bar=V_hat,
                     index=[(var=:y, shock=1, h=h) for h in 1:H_m])
        pt = ParameterTransform{Float64}([0.05], [0.95])
        eval_calls = Ref(0)
        builder = th -> begin
            eval_calls[] += 1
            rho = th[1]
            J = [r >= c ? -(rho^(r - c)) : 0.0 for r in 1:H_m, c in 1:H_m]
            PolicyCausalEffects(outcomes=[:y], instruments=[:i],
                                Theta_x=[J], Theta_z=[Matrix{Float64}(I, H_m, H_m)], source=:dsge)
        end
        n_ad, burn_in, n_kp = 10, 10, 20
        mb1 = estimate_irf_matching(builder, target_nt, [Uniform(0.05, 0.95)], [:rho];
                                    name="AR_bounded", transform=pt, init=[0.65],
                                    H_news=1, n_adapt=n_ad, burnin=burn_in, n_keep=n_kp, thin=1,
                                    T_store=H_m, seed=3101)
        @test all(0.05 .< mb1.theta_draws[:, 1] .< 0.95)
        # Cached menu reuse: total builder calls <= 2 (init + post-adapt init) + n_ad + burn_in + n_kp (zero post-loop re-solves!)
        @test eval_calls[] <= 2 + n_ad + burn_in + n_kp
        mb2 = estimate_irf_matching(builder, target_nt, [Beta(2, 2)], [:rho];
                                    name="AR_alt", init=[0.55],
                                    H_news=1, n_adapt=n_ad, burnin=burn_in, n_keep=n_kp, thin=1,
                                    T_store=H_m, seed=3102)
        probs = posterior_model_probs([mb1, mb2])
        ce_avg = model_average([mb1, mb2], probs; n_pool=30, seed=3103)
        @test ce_avg.manifest isa ReproManifest
        @test reproduce(ce_avg, [mb1, mb2], probs).matched === true
    end

    @testset "3. Sims-Zha mode=:surprise, Lucas wedge & Leeper-Zha test_modesty" begin
        H = 16
        # Backward-looking model: zero expectations wedge (anticipated news == unanticipated surprises!)
        back_spec = @model W3BackSurprise begin
            @parameters rho = 0.70 phi = 1.20
            @variables y, i
            @shocks eps_y, eps_i
            @equations begin
                y[t] = rho * y[t - 1] - 0.5 * i[t] + eps_y[t]
                i[t] = phi * y[t] + eps_i[t]
            end
        end
        ce_back = policy_news_matrix(back_spec, :eps_i, [:y], [:i]; H=H)
        bp_back = baseline_path(back_spec, :eps_y, [:y], [:i]; H=H)
        peg_back = rate_peg_rule(H; outcomes=[:y], instruments=[:i])
        lw_back = lucas_wedge_decomposition(bp_back, ce_back, peg_back)
        @test norm(lw_back.x_wedge[1]) < 1e-12
        @test lw_back.wedge_l2_share[1] < 1e-12

        # Forward-looking NK model: nonzero Lucas critique expectations wedge!
        fwd_spec = @model W3FwdSurprise begin
            @parameters beta = 0.99 kappa = 0.15 phi_pi = 1.50 rho_d = 0.80
            @variables pi, y, i, d
            @shocks eps_d, eps_i
            @equations begin
                y[t] = y[t + 1] - (i[t] - pi[t + 1]) + d[t]
                pi[t] = beta * pi[t + 1] + kappa * y[t]
                i[t] = phi_pi * pi[t] + eps_i[t]
                d[t] = rho_d * d[t - 1] + eps_d[t]
            end
        end
        ce_fwd = policy_news_matrix(fwd_spec, :eps_i, [:pi, :y], [:i]; H=H)
        bp_fwd = baseline_path(fwd_spec, :eps_d, [:pi, :y], [:i]; H=H)
        rule_fwd = taylor_rule(H; phi_pi=2.5, phi_y=0.2, pi_var=:pi, y_var=:y,
                               outcomes=[:pi, :y], instruments=[:i])
        cf_news = counterfactual_rule(bp_fwd, ce_fwd, rule_fwd; mode=:news)
        cf_surp = counterfactual_rule(bp_fwd, ce_fwd, rule_fwd; mode=:surprise)
        lw_fwd = lucas_wedge_decomposition(bp_fwd, ce_fwd, rule_fwd)
        @test lw_fwd.x_news[1] ≈ cf_news.x_cf[1] atol = 1e-12
        @test lw_fwd.x_surprise[1] ≈ cf_surp.x_cf[1] atol = 1e-12
        @test lw_fwd.x_wedge[1] ≈ cf_news.x_cf[1] - cf_surp.x_cf[1] atol = 1e-12
        @test lw_fwd.wedge_l2_share[1] > 0.05

        # Leeper-Zha test_modesty: modest mild rule vs immodest aggressive peg
        sol_fwd = solve(fwd_spec)
        rule_mild = taylor_rule(H; phi_pi=1.55, phi_y=0.0, pi_var=:pi, y_var=:y,
                                outcomes=[:pi, :y], instruments=[:i])
        cf_mild = counterfactual_rule(bp_fwd, ce_fwd, rule_mild)
        md_mild = test_modesty(cf_mild, sol_fwd)
        @test md_mild isa ModestyDiagnostic{Float64}
        @test md_mild.modest
        @test md_mild.overall_max_eta < 2.0
        @test 0.0 <= StatsAPI.pvalue(md_mild) <= 1.0

        peg_extreme = rate_target_rule(H, fill(5.0, H); outcomes=[:pi, :y], instruments=[:i])
        cf_ext = counterfactual_rule(bp_fwd, ce_fwd, peg_extreme)
        md_ext = test_modesty(cf_ext, sol_fwd)
        @test !md_ext.modest
        @test md_ext.overall_max_eta >= 2.0
        @test md_ext.mahalanobis > md_mild.mahalanobis
    end

    @testset "4. ADPRR (2021) driving_shocks & KL plausibility in conditional_forecast" begin
        rng = Xoshiro(112040)
        A = [0.55 0.15 0.0; -0.10 0.50 0.10; 0.10 0.15 0.45]
        B0_1 = [1.0 0.0 0.0; 0.3 0.9 0.0; -0.2 0.25 0.8]
        # Distinct structural identification B0_2 with identical reduced-form Sigma = B0 * B0'
        theta_rot = 0.7
        Q_rot = [1.0 0.0 0.0; 0.0 cos(theta_rot) -sin(theta_rot); 0.0 sin(theta_rot) cos(theta_rot)]
        B0_2 = B0_1 * Q_rot
        Y_var = dgp_var(rng; A=A, B0=B0_1, T=220).Y
        m_v = estimate_var(Y_var, 1; varnames=["pi", "y", "i"])

        conds = Dict((3, 1) => 1.5, (3, 2) => 1.5)
        # Full shock set driving_shocks = 1:3 is Q-invariant!
        cf_all_1 = conditional_forecast(m_v, conds, 4; Q=Matrix{Float64}(I, 3, 3),
                                        driving_shocks=1:3, n_sim=40, seed=80)
        cf_all_2 = conditional_forecast(m_v, conds, 4; Q=Q_rot,
                                        driving_shocks=1:3, n_sim=40, seed=80)
        @test cf_all_1.forecast ≈ cf_all_2.forecast atol = 1e-10
        @test cf_all_1.kl_divergence >= 0.0
        @test 0.5 <= cf_all_1.kl_plausibility <= 1.0

        # Restricted driving_shocks = [3] (monetary shock only) IS genuinely Q-dependent!
        cf_sub_1 = conditional_forecast(m_v, conds, 4; Q=Matrix{Float64}(I, 3, 3), driving_shocks=[3],
                                        shock_names=["s1", "s2", "mp"], n_sim=60, seed=81)
        cf_sub_2 = conditional_forecast(m_v, conds, 4; Q=Q_rot, driving_shocks=[3],
                                        shock_names=["s1", "s2", "mp"], n_sim=60, seed=81)
        @test !(cf_sub_1.forecast ≈ cf_sub_2.forecast)
        @test cf_sub_1.driving_shocks == [3]
        # Non-driving shock means are identically zero!
        @test all(iszero, cf_sub_1.shocks[:, 1:2])

        # Extreme condition raises KL divergence and KL plausibility monotonically
        cf_extreme = conditional_forecast(m_v, Dict((3, 1) => 8.0, (3, 2) => 8.0), 4;
                                          Q=Matrix{Float64}(I, 3, 3), driving_shocks=[3], n_sim=30, seed=84)
        @test cf_extreme.kl_divergence > cf_sub_1.kl_divergence
        @test cf_extreme.kl_plausibility >= cf_sub_1.kl_plausibility

        # Bayesian BVARPosterior driving_shocks + String selector
        post_v = estimate_bvar(Y_var, 1; n_draws=40, varnames=["pi", "y", "i"], seed=82)
        cf_bvar = conditional_forecast(post_v, conds, 4;
                                       driving_shocks=["mp"], shock_names=["s1", "s2", "mp"], seed=83)
        @test cf_bvar.driving_shocks == [3]
        @test all(iszero, cf_bvar.shocks[:, 1:2])
        @test cf_bvar.kl_divergence >= 0.0 && 0.5 <= cf_bvar.kl_plausibility <= 1.0
    end

    @testset "5. Empirical Adapters: Arias SIR Weights, Joint LP Draws, SVAR/Proxy/ICA/VECM" begin
        rng = Xoshiro(112050)
        # 5a. AriasSVARResult & BayesianSetIdentifiedSVAR importance-weight sensitivity
        n_d, H_a = 60, 6
        irf_d = zeros(n_d, H_a, 2, 2)
        for d in 1:n_d, h in 1:H_a
            val = d <= 30 ? -1.0 * 0.8^(h - 1) : +2.0 * 0.8^(h - 1)
            irf_d[d, h, 1, 1] = val + 0.01 * randn(rng)
            irf_d[d, h, 2, 1] = 0.5 * val
        end
        Q_d = [Matrix{Float64}(I, 2, 2) for _ in 1:n_d]
        w_neg = vcat(fill(10.0, 30), fill(0.01, 30))
        w_pos = vcat(fill(0.01, 30), fill(10.0, 30))
        srest = SVARRestrictions(2)
        ar_neg = AriasSVARResult{Float64}(Q_d, irf_d, w_neg, 0.5, srest, 30.0, 0.5,
                                          ["y", "i"], ["mp", "d"], 0, 0, 0.01, 0.01)
        ar_pos = AriasSVARResult{Float64}(Q_d, irf_d, w_pos, 0.5, srest, 30.0, 0.5,
                                          ["y", "i"], ["mp", "d"], 0, 0, 0.01, 0.01)
        ce_neg = policy_causal_effects(ar_neg, :mp, [:y], [:i]; H=H_a, n_draws=80, seed=91)
        ce_pos = policy_causal_effects(ar_pos, :mp, [:y], [:i]; H=H_a, n_draws=80, seed=91)
        @test ce_neg.Theta_x[1][1, 1] < -0.5
        @test ce_pos.Theta_x[1][1, 1] > 1.5
        @test mean(ce_neg.Theta_x_draws[1][1, 1, :]) < -0.5
        @test mean(ce_pos.Theta_x_draws[1][1, 1, :]) > 1.5
        @test reproduce(ce_neg, ar_neg).matched === true

        bs_pos = BayesianSetIdentifiedSVAR{Float64}(
            Q_d, irf_d, w_pos, 30.0, srest, ["y", "i"], 0, 0,
            zeros(H_a, 2, 2, 3), zeros(H_a, 2, 2), fill(0.5, n_d),
            0.5, 0, collect(1:n_d), nothing)
        ce_bs = policy_causal_effects(bs_pos, 1, [:y], [:i]; H=H_a, n_draws=60, seed=92)
        @test ce_bs.Theta_x[1][1, 1] > 1.5
        @test reproduce(ce_bs, bs_pos).matched === true

        # 5b. Cross-horizon LP covariance draws across all LP families (positive lag-1 horizon correlation!)
        Y_lp = dgp_var(Xoshiro(112051); A=[0.75 0.10; 0.15 0.70], B0=[1.0 0.0; 0.4 0.9], T=240).Y
        mlp = estimate_lp(Y_lp, 1, 6; varnames=["i", "y"])
        ce_lp = policy_causal_effects(mlp, [:y], [:i]; n_draws=600, seed=101)
        lpr = irf(mlp)
        # Marginal SE preserved AND adjacent horizons are positively correlated (not white noise!)
        @test isapprox(std(ce_lp.Theta_x_draws[1][2, 1, :]), lpr.se[2, 2]; rtol=0.12)
        @test cor(ce_lp.Theta_x_draws[1][2, 1, :], ce_lp.Theta_x_draws[1][3, 1, :]) > 0.15
        @test reproduce(ce_lp, mlp).matched === true
        bp_lp = baseline_path(mlp, [:y], [:i]; n_draws=200, seed=102)
        @test bp_lp.x_draws !== nothing && cor(bp_lp.x_draws[1][2, :], bp_lp.x_draws[1][3, :]) > 0.15

        # SmoothLPModel, LPIVModel, StateLPModel, PropensityLPModel, StructuralLP
        msmooth = estimate_smooth_lp(Y_lp, 1, 6; varnames=["i", "y"])
        ce_sm = policy_causal_effects(msmooth, [:y], [:i]; n_draws=300, seed=103)
        @test cor(ce_sm.Theta_x_draws[1][2, 1, :], ce_sm.Theta_x_draws[1][3, 1, :]) > 0.25

        z_iv = Y_lp[:, 1] .+ 0.3 .* randn(Xoshiro(112052), size(Y_lp, 1))
        mlpiv = estimate_lp_iv(Y_lp, 1, reshape(z_iv, :, 1), 5; varnames=["i", "y"])
        ce_iv = policy_causal_effects(mlpiv, [:y], [:i]; n_draws=200, seed=104)
        @test ce_iv.Theta_x_draws !== nothing && reproduce(ce_iv, mlpiv).matched === true

        mstate = estimate_state_lp(Y_lp, 1, Y_lp[:, 2], 5; varnames=["i", "y"])
        ce_st = policy_causal_effects(mstate, [:y], [:i]; regime=:expansion, n_draws=200, seed=105)
        @test ce_st.Theta_x_draws !== nothing && reproduce(ce_st, mstate).matched === true

        treat = Bool[v > median(Y_lp[:, 1]) for v in Y_lp[:, 1]]
        covs_pr = reshape(Y_lp[:, 2], :, 1)
        mprop = estimate_propensity_lp(Y_lp, treat, covs_pr, 5; varnames=["i", "y"])
        ce_pr = policy_causal_effects(mprop, [:y], [:i]; n_draws=200, seed=106)
        @test ce_pr.Theta_x_draws !== nothing

        slp = estimate_structural_lp(Y_lp, 5; method=:cholesky, varnames=["i", "y"])
        ce_slp = policy_causal_effects(slp, 1, [:y], [:i]; n_draws=500, seed=107)
        @test isapprox(std(ce_slp.Theta_x_draws[1][2, 1, :]), slp.se[2, 2, 1]; rtol=0.12)
        @test cor(ce_slp.Theta_x_draws[1][2, 1, :], ce_slp.Theta_x_draws[1][3, 1, :]) > 0.15

        # 5c. SVARModel, ProxySVARResult, FastICA, SignIdentifiedSet baseline_path, VECMModel
        mv2 = estimate_var(Y_lp, 1; varnames=["i", "y"])
        svar_m = estimate_svar(mv2, recursive_pattern(2); rng=Xoshiro(753))
        ce_svar = policy_causal_effects(svar_m, 1, [:y], [:i]; H=6, ci_method=:bootstrap, n_boot=20, seed=108)
        @test ce_svar.Theta_x_draws !== nothing
        bp_svar = baseline_path(svar_m, 2, [:y], [:i]; H=6)
        @test bp_svar.H == 6

        proxy_z = mv2.U[:, 1] .+ 0.2 .* randn(Xoshiro(112053), size(mv2.U, 1))
        pr_res = identify_proxy(mv2, reshape(proxy_z, :, 1))
        ce_prx = policy_causal_effects(mv2, pr_res, 1, [:y], [:i]; H=6, n_boot=16, seed=110)
        @test ce_prx.H == 6 && ce_prx.Theta_x_draws !== nothing

        # Non-Gaussian FastICA SVAR
        Y_ng = zeros(220, 2)
        rng = Xoshiro(112055)
        for t in 2:220
            e_lap = [rand(rng) < 0.5 ? log(2 * rand(rng)) : -log(2 * (1 - rand(rng))) for _ in 1:2]
            Y_ng[t, :] = [0.5 0.1; 0.0 0.4] * Y_ng[t - 1, :] + [1.0 0.2; -0.3 0.9] * e_lap
        end
        mv_ng = estimate_var(Y_ng, 1; varnames=["i", "y"])
        ica_res = MEM._suppress_warnings() do
            identify_fastica(mv_ng)
        end
        ce_ica = policy_causal_effects(mv_ng, ica_res, 1, [:y], [:i]; H=6)
        @test ce_ica.H == 6

        s_set = identify_sign(mv2, ir -> ir[1, 1, 1] > 0, 6; max_draws=120, store_all=true, rng=Xoshiro(112056))
        bp_sign = baseline_path(s_set, 1, [:y], [:i]; H=6)
        @test bp_sign.x_draws !== nothing

        # VECMModel end-to-end
        Yc = dgp_vecm(Xoshiro(112057); alpha=[0.0; 0.3], beta=[1.0; -1.0],
                      Gamma=Matrix(0.2 * I, 2, 2), T=180).Y
        vecm = estimate_vecm(Yc, 2; rank=1, varnames=["y", "i"])
        ce_vecm = policy_causal_effects(vecm, 2, [:y], [:i]; H=8, ci_method=:bootstrap, n_boot=16, seed=109)
        bp_vecm = baseline_path(vecm, 1, [:y], [:i]; H=8)
        wr_vecm = wold_representation(vecm; H=8)
        pf_vecm = policy_forecast(vecm, [:y]; H=8, targets=[:y => 0.0])
        @test ce_vecm.H == 8 && bp_vecm.H == 8 && size(wr_vecm.Theta, 1) == 8 && pf_vecm.H == 8
    end

    @testset "6. Tables, Tri-Backend report (pc.z_bands, #1124 formatting) & plot_result dates" begin
        rng = Xoshiro(112060)
        H = 6
        Tx = randn(rng, H, 2); Tz = randn(rng, H, 2)
        Dx = cat((Tx .+ 0.1 * d for d in -2:2)...; dims=3)
        Dz = cat((Tz .+ 0.1 * d for d in -2:2)...; dims=3)
        ce = PolicyCausalEffects(outcomes=[:pi], instruments=[:i], Theta_x=[Tx], Theta_z=[Tz],
                                 Theta_x_draws=[Dx], Theta_z_draws=[Dz], source=:var)
        bp = BaselinePath{Float64}([:pi], [:i], [randn(rng, H)], [zeros(H)],
                                   [randn(rng, H, 5)], [randn(rng, H, 5)], H, "scen")
        rule = rate_peg_rule(H; outcomes=[:pi], instruments=[:i])
        pc = MEM._suppress_warnings(() -> counterfactual_rule(bp, ce, rule))
        @test pc.z_bands !== nothing
        # Verify pc.z_bands Lower/Upper rendered in report(pc)
        s_pc = sprint(report, pc)
        @test count("Lower", s_pc) >= 2 && count("Upper", s_pc) >= 2

        pf = PolicyForecast{Float64}([:pi], [randn(rng, H)], [randn(rng, H, 12)], H, "2025Q1")
        @test size(lower_bound(pf)) == (H, 1) && size(upper_bound(pf)) == (H, 1)
        df_pf = DataFrame(pf)
        @test "lower" in names(df_pf) && "upper" in names(df_pf)
        @test all(!ismissing, df_pf.lower)

        loss = policy_loss([:pi], H; lambda=[1.0])
        r_opp = estimate_opp(pf, ce, loss; n_sim=40, seed=601)
        cr = constrained_opp(pf, ce, loss, [zlb_constraint(floor=-2.0, instrument=:i)];
                             instrument_path=[:i => fill(0.02, H)], seed=602)
        md = test_modesty(pc, fill(0.5, H, 1))
        ce_sq = PolicyCausalEffects(outcomes=[:pi], instruments=[:i],
                                    Theta_x=[randn(rng, H, H)], Theta_z=[Matrix{Float64}(I, H, H)], source=:dsge)
        lw = lucas_wedge_decomposition(bp, ce_sq, rule)
        wr = WoldRepresentation{Float64}(ones(H, 2, 2), Matrix{Float64}(I, 2, 2), ["pi", "i"], nothing)
        mb = ModelBankMember{Float64}("M1", [:k], reshape([0.1, 0.2, 0.3], 3, 1), [-1.0, -1.1, -1.2], -2.0, [ce_sq], 0.4, 2)
        sd = MEM._suppress_warnings(() -> spanning_diagnostic(bp, ce, ce_sq, rule; draws=:off))

        for x in (r_opp, cr, ce, mb, sd, wr, md, lw)
            df_x = DataFrame(x)
            @test nrow(df_x) >= 1 && ncol(df_x) >= 2
        end
        for x in (cr, md, lw, pf, bp, wr, rule, loss), be in (:text, :latex, :html)
            s = with_display_backend(be) do
                sprint(report, x)
            end
            @test !isempty(strip(s))
            @test !occursin(r"\b(?:true|false)\b", s)
        end

        # plot_result dates coercion (Date, Int, String)
        d_cal = [Date(2025, 1, 1) + Month(3 * (h - 1)) for h in 1:H]
        for d_arg in (d_cal, collect(2025:(2025 + H - 1)), string.(d_cal))
            @test plot_result(pc; dates=d_arg) isa PlotOutput
            @test plot_result(cr; dates=d_arg) isa PlotOutput
            @test plot_result(md; dates=d_arg) isa PlotOutput
            @test plot_result(lw; dates=d_arg) isa PlotOutput
            @test plot_result(bp; dates=d_arg) isa PlotOutput
            @test plot_result(pf; dates=d_arg) isa PlotOutput
        end
    end

    @testset "7. Scale & Basis Invariance + Calibrated R = 200 MC Size & Power" begin
        rng = Xoshiro(112070)
        H, n_s = 8, 3
        Tx = randn(rng, H, n_s)
        Tz = randn(rng, H, n_s)
        # Orthogonal basis rotation R'R = I
        Q_orth = Matrix(qr(randn(rng, n_s, n_s)).Q)
        ce_orig = PolicyCausalEffects(outcomes=[:y], instruments=[:i], Theta_x=[Tx], Theta_z=[Tz])
        ce_rot = PolicyCausalEffects(outcomes=[:y], instruments=[:i],
                                     Theta_x=[Tx * Q_orth], Theta_z=[Tz * Q_orth])
        bp = BaselinePath{Float64}([:y], [:i], [randn(rng, H)], [zeros(H)], nothing, nothing, H, "b")
        loss = policy_loss([:y], H; lambda=[1.0])
        op_1 = optimal_policy(bp, ce_orig, loss)
        op_2 = optimal_policy(bp, ce_rot, loss)
        @test op_1.x_cf[1] ≈ op_2.x_cf[1] atol = 1e-11
        @test op_1.z_cf[1] ≈ op_2.z_cf[1] atol = 1e-11
        @test op_1.loss_cf ≈ op_2.loss_cf atol = 1e-11

        se_mat = fill(0.5, H, 1)
        md_1 = test_modesty(op_1, se_mat)
        md_2 = test_modesty(op_2, se_mat)
        @test md_1.eta ≈ md_2.eta atol = 1e-11
        @test md_1.mahalanobis ≈ md_2.mahalanobis atol = 1e-11

        # Scale invariance Y -> 100 * Y
        c_scale = 100.0
        ce_100 = PolicyCausalEffects(outcomes=[:y], instruments=[:i],
                                     Theta_x=[c_scale .* Tx], Theta_z=[c_scale .* Tz])
        bp_100 = BaselinePath{Float64}([:y], [:i], [c_scale .* bp.x[1]], [c_scale .* bp.z[1]],
                                       nothing, nothing, H, "b100")
        op_100 = optimal_policy(bp_100, ce_100, loss)
        md_100 = test_modesty(op_100, c_scale .* se_mat)
        @test md_100.eta ≈ md_1.eta atol = 1e-11
        @test md_100.mahalanobis_pvalue ≈ md_1.mahalanobis_pvalue atol = 1e-11

        # Calibrated R = 200 Deterministic Monte Carlo:
        # (A) estimate_opp joint Wald optimality test size under H0 (EY_true = 0) & power under H1
        R_mc = 200
        sd_y = fill(0.4, H)
        Sigma_y_chol = Diagonal(sd_y)
        rej_opp_h0 = 0
        rej_opp_h1 = 0
        shift_h1 = Tx * [0.9, -0.8, 0.7]
        for rep in 1:R_mc
            rng = Xoshiro(700_000 + rep)
            y_hat_0 = Sigma_y_chol * randn(rng, H)
            fc_0 = policy_forecast([:y], [y_hat_0]; sd=[sd_y], rho=0.0, n_draws=250, cross_corr=:independent, seed=800_000 + rep)
            r0 = MEM._suppress_warnings(() -> estimate_opp(fc_0, ce_orig, loss; n_sim=250, seed=900_000 + rep))
            rej_opp_h0 += (pvalue(r0) < 0.05)

            fc_1 = policy_forecast([:y], [y_hat_0 .+ shift_h1]; sd=[sd_y], rho=0.0, n_draws=250, cross_corr=:independent, seed=810_000 + rep)
            r1 = MEM._suppress_warnings(() -> estimate_opp(fc_1, ce_orig, loss; n_sim=250, seed=910_000 + rep))
            rej_opp_h1 += (pvalue(r1) < 0.05)
        end
        size_opp = rej_opp_h0 / R_mc
        power_opp = rej_opp_h1 / R_mc
        @test 0.02 <= size_opp <= 0.10
        @test power_opp >= 0.85

        # (B) test_modesty Mahalanobis shock plausibility test size under H0 (nu ~ N(0, I)) & power under H1
        ce_sq = PolicyCausalEffects(outcomes=[:y], instruments=[:i],
                                    Theta_x=[Matrix{Float64}(I, H, H)],
                                    Theta_z=[Matrix{Float64}(I, H, H)])
        rule_zero = rate_peg_rule(H; outcomes=[:y], instruments=[:i])
        rej_mod_h0 = 0
        rej_mod_h1 = 0
        for rep in 1:R_mc
            rng = Xoshiro(950_000 + rep)
            z0 = randn(rng, H)  # enforcing peg z_cf = 0 requires nu* = -z0 ~ N(0, I_H)!
            bp0 = BaselinePath{Float64}([:y], [:i], [zeros(H)], [z0], nothing, nothing, H, "mc0")
            pc0 = counterfactual_rule(bp0, ce_sq, rule_zero)
            md0 = test_modesty(pc0, ones(H, 1))
            rej_mod_h0 += (StatsAPI.pvalue(md0) < 0.05)

            bp1 = BaselinePath{Float64}([:y], [:i], [zeros(H)], [z0 .+ 1.8], nothing, nothing, H, "mc1")
            pc1 = counterfactual_rule(bp1, ce_sq, rule_zero)
            md1 = test_modesty(pc1, ones(H, 1))
            rej_mod_h1 += (StatsAPI.pvalue(md1) < 0.05)
        end
        size_mod = rej_mod_h0 / R_mc
        power_mod = rej_mod_h1 / R_mc
        @test 0.02 <= size_mod <= 0.10
        @test power_mod >= 0.85
    end
end
