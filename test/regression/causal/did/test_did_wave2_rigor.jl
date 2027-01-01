# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, Random, LinearAlgebra, Statistics, Distributions, DataFrames
using MacroEconometricModels

@testset "Wave 2A Causal DiD / LP-DiD / HonestDiD / RDD Rigor" begin

    # Helper: construct staggered panel with customizable cohort sizes, effects, and time step
    function _make_staggered_panel(; rng::AbstractRNG, n_ctrl::Int=20,
                                     cohort_sizes::Vector{Int}=[15, 15],
                                     cohort_starts::Vector{Int}=[4, 6],
                                     cohort_effects::Vector{Float64}=[2.0, 2.0],
                                     n_periods::Int=8, time_step::Int=1,
                                     time_origin::Int=1, sigma_u::Float64=0.5,
                                     sigma_t::Float64=0.0, sigma_e::Float64=0.5,
                                     never_val::Float64=0.0, with_cov::Bool=false,
                                     binary_treat::Bool=false)
        N_tot = n_ctrl + sum(cohort_sizes)
        times = [time_origin + (k - 1) * time_step for k in 1:n_periods]
        alpha_i = randn(rng, N_tot) .* sigma_u
        gamma_t = randn(rng, n_periods) .* sigma_t

        # Assign cohort per unit (0 = never-treated)
        unit_coh = zeros(Int, N_tot)
        unit_eff = zeros(Float64, N_tot)
        pos = n_ctrl
        for (sz, st, ef) in zip(cohort_sizes, cohort_starts, cohort_effects)
            cal_st = time_origin + (st - 1) * time_step
            for _ in 1:sz
                pos += 1
                unit_coh[pos] = cal_st
                unit_eff[pos] = ef
            end
        end

        n_obs = N_tot * n_periods
        gid = Vector{Int}(undef, n_obs)
        tid = Vector{Int}(undef, n_obs)
        y = Vector{Float64}(undef, n_obs)
        tr = Vector{Float64}(undef, n_obs)
        x = with_cov ? randn(rng, n_obs) : zeros(Float64, n_obs)

        row = 0
        for i in 1:N_tot
            coh = unit_coh[i]
            eff = unit_eff[i]
            for (ti, t) in enumerate(times)
                row += 1
                gid[row] = i
                tid[row] = t
                treated = coh != 0 && t >= coh
                tr[row] = if binary_treat
                    treated ? 1.0 : 0.0
                else
                    coh == 0 ? never_val : Float64(coh)
                end
                y[row] = alpha_i[i] + gamma_t[ti] + (treated ? eff : 0.0) +
                         (with_cov ? 0.7 * x[row] : 0.0) + sigma_e * randn(rng)
            end
        end

        df = with_cov ? DataFrame(id=gid, t=tid, y=y, treat=tr, x=x) :
                        DataFrame(id=gid, t=tid, y=y, treat=tr)
        return xtset(df, :id, :t)
    end

    # =========================================================================
    # B1 & I4: BJS matrix-free solver + Theorem 2 variance (Ne=1, time, twoway)
    # =========================================================================
    @testset "B1 & I4: BJS matrix-free solver & positive singleton/time/twoway variance" begin
        # 1. Exact algebraic equivalence vs dense dummy OLS on Ω₀ with covariates
        rng = Xoshiro(2101)
        pd_cov = _make_staggered_panel(; rng=rng, n_ctrl=8, cohort_sizes=[4, 4],
                                       cohort_starts=[4, 6], cohort_effects=[1.5, 2.5],
                                       n_periods=7, with_cov=true, sigma_e=0.4)
        res_mf = MacroEconometricModels._estimate_bjs(pd_cov, 1, 2; covariate_cols=[3],
                                                      leads=2, horizon=2, cluster=:none)
        # Reconstruct dense Ω₀ OLS independently
        timing = Dict{Int,Int}()
        for i in 1:pd_cov.T_obs
            g = pd_cov.group_id[i]
            v = pd_cov.data[i, 2]
            timing[g] = v > 0 ? round(Int, v) : 0
        end
        ctrl_rows = [i for i in 1:pd_cov.T_obs if timing[pd_cov.group_id[i]] == 0 || pd_cov.time_id[i] < timing[pd_cov.group_id[i]]]
        tr_rows = [i for i in 1:pd_cov.T_obs if timing[pd_cov.group_id[i]] > 0 && pd_cov.time_id[i] >= timing[pd_cov.group_id[i]]]
        u_vals = sort(unique(pd_cov.group_id[ctrl_rows]))
        t_vals = sort(unique(pd_cov.time_id[ctrl_rows]))
        U, P = length(u_vals), length(t_vals)
        u_map = Dict(u => i for (i, u) in enumerate(u_vals))
        t_map = Dict(t => j for (j, t) in enumerate(t_vals))
        X0 = zeros(length(ctrl_rows), U + P + 1)
        y0 = pd_cov.data[ctrl_rows, 1]
        for (o, r) in enumerate(ctrl_rows)
            X0[o, u_map[pd_cov.group_id[r]]] = 1.0
            X0[o, U + t_map[pd_cov.time_id[r]]] = 1.0
            X0[o, U + P + 1] = pd_cov.data[r, 3]
        end
        G0_pinv = pinv(X0' * X0)
        theta0 = G0_pinv * (X0' * y0)
        resid0 = y0 .- X0 * theta0
        s2_ref = sum(abs2, resid0) / (length(ctrl_rows) - (U + P - 1 + 1))

        # Check e = 0 point estimate and :none variance exact match
        e0_rows = [r for r in tr_rows if pd_cov.time_id[r] - timing[pd_cov.group_id[r]] == 0]
        X1_e0 = zeros(length(e0_rows), U + P + 1)
        for (k, r) in enumerate(e0_rows)
            X1_e0[k, u_map[pd_cov.group_id[r]]] = 1.0
            X1_e0[k, U + t_map[pd_cov.time_id[r]]] = 1.0
            X1_e0[k, U + P + 1] = pd_cov.data[r, 3]
        end
        att0_ref = mean(pd_cov.data[e0_rows, 1] .- X1_e0 * theta0)
        w_e0 = vec(mean(X1_e0; dims=1))
        var0_ref = s2_ref * (1.0 / length(e0_rows) + dot(w_e0, G0_pinv * w_e0))
        i0 = findfirst(==(0), res_mf.event_times)
        @test isapprox(res_mf.att[i0], att0_ref; atol=1e-10)
        @test isapprox(res_mf.se[i0], sqrt(var0_ref); atol=1e-10)

        # 2. Singleton horizon Ne = 1 (1 treated unit in cohort): SE strictly positive for all cluster modes
        rng = Xoshiro(2102)
        pd_sng = _make_staggered_panel(; rng=rng, n_ctrl=15, cohort_sizes=[1],
                                       cohort_starts=[5], cohort_effects=[2.0],
                                       n_periods=8, sigma_e=0.8)
        for cl in (:unit, :time, :twoway)
            r = estimate_did(pd_sng, :y, :treat; method=:bjs, leads=1, horizon=2, cluster=cl)
            i_e0 = findfirst(==(0), r.event_times)
            @test isfinite(r.att[i_e0])
            @test isfinite(r.se[i_e0]) && r.se[i_e0] > 0.0
            @test minimum(eigvals(Symmetric(vcov(r)))) >= -1e-12
        end
        r_none = MacroEconometricModels._estimate_bjs(pd_sng, 1, 2; leads=1, horizon=2, cluster=:none)
        i_e0_n = findfirst(==(0), r_none.event_times)
        @test isfinite(r_none.att[i_e0_n]) && r_none.se[i_e0_n] > 0.0

        # 3. Single-cohort horizon (n_te = 1, Ne = 20) with macro time shocks + unit heterogeneity:
        # :unit, :time, and :twoway MUST all remain strictly positive (zero algebraic collapse)
        rng = Xoshiro(2103)
        pd_sc = _make_staggered_panel(; rng=rng, n_ctrl=20, cohort_sizes=[20],
                                      cohort_starts=[5], cohort_effects=[2.5],
                                      n_periods=8, sigma_u=0.6, sigma_t=0.8, sigma_e=0.5)
        r_u = estimate_did(pd_sc, :y, :treat; method=:bjs, leads=1, horizon=2, cluster=:unit)
        r_t = estimate_did(pd_sc, :y, :treat; method=:bjs, leads=1, horizon=2, cluster=:time)
        r_tw = estimate_did(pd_sc, :y, :treat; method=:bjs, leads=1, horizon=2, cluster=:twoway)
        for r in (r_u, r_t, r_tw)
            post_i = findall(>=(0), r.event_times)
            @test all(isfinite.(r.se[post_i]))
            @test all(r.se[post_i] .> 0.0)
        end

        # 4. Larger panel (N=200, T=15 => 3,000 obs) executes cleanly via O(n) matrix-free solver
        rng = Xoshiro(2104)
        pd_big = _make_staggered_panel(; rng=rng, n_ctrl=80, cohort_sizes=[60, 60],
                                       cohort_starts=[6, 10], cohort_effects=[1.5, 2.5],
                                       n_periods=15, sigma_e=0.6)
        r_big = estimate_did(pd_big, :y, :treat; method=:bjs, leads=2, horizon=3, cluster=:unit)
        i_b0 = findfirst(==(0), r_big.event_times)
        @test abs(r_big.att[i_b0] - 2.0) < 0.25
        @test r_big.se[i_b0] > 0.0
    end

    # =========================================================================
    # B2: Callaway-Sant'Anna & Sun-Abraham cohort-share weight-estimation SEs
    # =========================================================================
    @testset "B2: CS & Sun-Abraham cohort-share SEs under heterogeneous cohorts" begin
        # Random cohort assignment across MC draws with heterogeneous cohort ATTs (1.0 vs 5.0):
        # true variance of ATT(e=0) includes Var(w_1 * 1 + w_2 * 5) from empirical cohort shares!
        n_mc = 120
        cs_est = Vector{Float64}(undef, n_mc)
        cs_se = Vector{Float64}(undef, n_mc)
        sa_est = Vector{Float64}(undef, n_mc)
        sa_se = Vector{Float64}(undef, n_mc)

        rng = Xoshiro(2201)
        N_tot = 120; T_p = 7
        for rep in 1:n_mc
            # Multinomial cohort assignment (1/3 never, 1/3 early g=4, 1/3 late g=6)
            u_draw = rand(rng, N_tot)
            coh = [u < 1/3 ? 0 : (u < 2/3 ? 4 : 6) for u in u_draw]
            # Ensure all 3 groups populated
            coh[1] = 0; coh[2] = 4; coh[3] = 6
            gid = repeat(1:N_tot, inner=T_p)
            tid = repeat(1:T_p, N_tot)
            alpha = repeat(randn(rng, N_tot) .* 0.5, inner=T_p)
            y = Vector{Float64}(undef, N_tot * T_p)
            tr = Vector{Float64}(undef, N_tot * T_p)
            for idx in eachindex(gid)
                c = coh[gid[idx]]
                tr[idx] = Float64(c)
                te = (c == 4 && tid[idx] >= 4) ? 1.0 : ((c == 6 && tid[idx] >= 6) ? 5.0 : 0.0)
                y[idx] = alpha[idx] + 0.1 * tid[idx] + te + 0.3 * randn(rng)
            end
            pd = xtset(DataFrame(id=gid, t=tid, y=y, treat=tr), :id, :t)
            r_cs = estimate_did(pd, :y, :treat; method=:callaway_santanna, leads=0, horizon=1, n_boot=1, rng=rng)
            r_sa = estimate_did(pd, :y, :treat; method=:sun_abraham, leads=0, horizon=1)
            i0_cs = findfirst(==(0), r_cs.event_times)
            i0_sa = findfirst(==(0), r_sa.event_times)
            cs_est[rep] = r_cs.att[i0_cs]
            cs_se[rep] = r_cs.se[i0_cs]
            sa_est[rep] = r_sa.att[i0_sa]
            sa_se[rep] = r_sa.se[i0_sa]
        end

        # Empirical SD of ATT(e=0) matches mean reported SE closely (without Eq. 3.10 / Prop. 5
        # weight-estimation term, reported SE is ~0.07 while true MC SD is ~0.24!)
        cs_mc_sd = std(cs_est)
        sa_mc_sd = std(sa_est)
        @test abs(mean(cs_se) - cs_mc_sd) / cs_mc_sd < 0.25
        @test abs(mean(sa_se) - sa_mc_sd) / sa_mc_sd < 0.25
        @test mean(cs_se) > 0.15
        @test mean(sa_se) > 0.15
    end

    # =========================================================================
    # B3: LP-DiD reweight=true first-stage propensity-score SE augmentation
    # =========================================================================
    @testset "B3: LP-DiD IPW first-stage propensity-score SEs under heterogeneity" begin
        # Monte Carlo under random cohort assignment with heterogeneous cohort effects (1.0 vs 5.0):
        # fixed-weight WLS SE severely underestimates empirical SD; augmented IPW SE matches MC SD!
        n_mc = 100
        lp_est = Vector{Float64}(undef, n_mc)
        lp_se = Vector{Float64}(undef, n_mc)
        pool_est = Vector{Float64}(undef, n_mc)
        pool_se = Vector{Float64}(undef, n_mc)

        rng = Xoshiro(2301)
        N_tot = 120; T_p = 7
        for rep in 1:n_mc
            u_draw = rand(rng, N_tot)
            coh = [u < 1/3 ? 0 : (u < 2/3 ? 3 : 5) for u in u_draw]
            coh[1] = 0; coh[2] = 3; coh[3] = 5
            gid = repeat(1:N_tot, inner=T_p)
            tid = repeat(1:T_p, N_tot)
            alpha = repeat(randn(rng, N_tot) .* 0.5, inner=T_p)
            y = Vector{Float64}(undef, N_tot * T_p)
            tr = Vector{Float64}(undef, N_tot * T_p)
            for idx in eachindex(gid)
                c = coh[gid[idx]]
                tr[idx] = Float64(c)
                te = (c == 3 && tid[idx] >= 3) ? 1.0 : ((c == 5 && tid[idx] >= 5) ? 5.0 : 0.0)
                y[idx] = alpha[idx] + 0.1 * tid[idx] + te + 0.3 * randn(rng)
            end
            pd = xtset(DataFrame(id=gid, t=tid, y=y, treat=tr), :id, :t)
            r_lp = estimate_did_lp(pd, :y, :treat; leads=0, horizon=1, reweight=true,
                                   post_pooled=(0, 1))
            i0 = findfirst(==(0), r_lp.event_times)
            lp_est[rep] = r_lp.coefficients[i0]
            lp_se[rep] = r_lp.se[i0]
            pool_est[rep] = r_lp.pooled_post.coef
            pool_se[rep] = r_lp.pooled_post.se
        end

        mc_sd_h0 = std(lp_est)
        mc_sd_pool = std(pool_est)
        @test abs(mean(lp_se) - mc_sd_h0) / mc_sd_h0 < 0.25
        @test abs(mean(pool_se) - mc_sd_pool) / mc_sd_pool < 0.25
        @test mean(lp_se) > 0.15
    end

    # =========================================================================
    # F3: NaN & Inf-coded never-treated units identical to 0 across all methods
    # =========================================================================
    @testset "F3: NaN / Inf never-treated encoding identical to 0" begin
        rng = Xoshiro(2401)
        pd_zero = _make_staggered_panel(; rng=rng, n_ctrl=15, cohort_sizes=[10, 10],
                                        cohort_starts=[4, 6], cohort_effects=[2.0, 3.0],
                                        n_periods=8, never_val=0.0)
        # Replace 0.0 with NaN and Inf in the treat column of copies
        df_nan = DataFrame(id=copy(pd_zero.group_id), t=copy(pd_zero.time_id),
                           y=copy(pd_zero.data[:, 1]),
                           treat=[v == 0.0 ? NaN : v for v in pd_zero.data[:, 2]])
        df_inf = DataFrame(id=copy(pd_zero.group_id), t=copy(pd_zero.time_id),
                           y=copy(pd_zero.data[:, 1]),
                           treat=[v == 0.0 ? Inf : v for v in pd_zero.data[:, 2]])
        pd_nan = xtset(df_nan, :id, :t)
        pd_inf = xtset(df_inf, :id, :t)

        for m in (:twfe, :callaway_santanna, :sun_abraham, :bjs, :did_multiplegt)
            if m in (:callaway_santanna, :did_multiplegt)
                r0 = estimate_did(pd_zero, :y, :treat; method=m, leads=2, horizon=2, n_boot=10, rng=Xoshiro(99))
                rn = estimate_did(pd_nan, :y, :treat; method=m, leads=2, horizon=2, n_boot=10, rng=Xoshiro(99))
                ri = estimate_did(pd_inf, :y, :treat; method=m, leads=2, horizon=2, n_boot=10, rng=Xoshiro(99))
            else
                r0 = estimate_did(pd_zero, :y, :treat; method=m, leads=2, horizon=2)
                rn = estimate_did(pd_nan, :y, :treat; method=m, leads=2, horizon=2)
                ri = estimate_did(pd_inf, :y, :treat; method=m, leads=2, horizon=2)
            end
            @test rn.n_control == r0.n_control == 15
            @test ri.n_control == r0.n_control == 15
            @test rn.n_treated == r0.n_treated == 20
            @test isapprox(rn.att, r0.att; atol=1e-12, nans=true)
            @test isapprox(ri.att, r0.att; atol=1e-12, nans=true)
            @test isapprox(rn.se, r0.se; atol=1e-12, nans=true)
            @test isapprox(ri.se, r0.se; atol=1e-12, nans=true)
        end

        # Also verify estimate_did_lp preserves NaN and Inf timing sentinels
        lp0 = estimate_did_lp(pd_zero, :y, :treat; leads=1, horizon=2)
        lpn = estimate_did_lp(pd_nan, :y, :treat; leads=1, horizon=2)
        lpi = estimate_did_lp(pd_inf, :y, :treat; leads=1, horizon=2)
        @test isapprox(lpn.coefficients, lp0.coefficients; atol=1e-12, nans=true)
        @test isapprox(lpi.coefficients, lp0.coefficients; atol=1e-12, nans=true)
    end

    # =========================================================================
    # H3: Sun-Abraham :never_treated vs :not_yet_treated, TWFE/BJS guards
    # =========================================================================
    @testset "H3: control_group distinction in Sun-Abraham & TWFE/BJS guards" begin
        rng = Xoshiro(2501)
        pd = _make_staggered_panel(; rng=rng, n_ctrl=10, cohort_sizes=[15, 25],
                                   cohort_starts=[4, 7], cohort_effects=[2.0, 2.0],
                                   n_periods=9, sigma_e=0.6)
        sa_nt = estimate_did(pd, :y, :treat; method=:sun_abraham, leads=2, horizon=2,
                             control_group=:never_treated)
        sa_nyt = estimate_did(pd, :y, :treat; method=:sun_abraham, leads=2, horizon=2,
                              control_group=:not_yet_treated)
        i0 = findfirst(==(0), sa_nt.event_times)
        @test abs(sa_nt.att[i0] - 2.0) < 0.5
        @test abs(sa_nyt.att[i0] - 2.0) < 0.5
        # With never-treated units present, :not_yet_treated pools untreated cells so estimates & SEs differ
        @test !isapprox(sa_nt.att[i0], sa_nyt.att[i0]; atol=1e-8)
        @test sa_nyt.se[i0] > 0.0 && isfinite(sa_nyt.se[i0])
        @test minimum(eigvals(Symmetric(vcov(sa_nyt)))) >= -1e-12

        # TWFE requires n_treated > 0
        rng = Xoshiro(2502)
        pd_notreat = _make_staggered_panel(; rng=rng, n_ctrl=10, cohort_sizes=Int[],
                                           cohort_starts=Int[], cohort_effects=Float64[],
                                           n_periods=5)
        @test_throws ArgumentError estimate_did(pd_notreat, :y, :treat; method=:twfe)

        # TWFE warns on inapplicable control_group=:not_yet_treated
        @test_logs (:warn, r"not_yet_treated") estimate_did(pd, :y, :treat; method=:twfe,
                                                            control_group=:not_yet_treated)
        # BJS warns on control_group=:not_yet_treated when never-treated units exist
        @test_logs (:warn, r"not_yet_treated") estimate_did(pd, :y, :treat; method=:bjs,
                                                            control_group=:not_yet_treated)
    end

    # =========================================================================
    # B14: HonestDiD :rm ARP hybrid (C-LF) uniform MC coverage & scale covariance
    # =========================================================================
    @testset "B14: HonestDiD :rm ARP hybrid uniform coverage at tie corner & scale covariance" begin
        # 1. Exact scale covariance & Mbar == 0 collapse
        p, q = 3, 2
        b = [0.05, -0.04, 0.02, 1.2, 1.4]
        S = [0.04 0.01 0.005 0.0 0.0;
             0.01 0.05 0.01 0.0 0.0;
             0.005 0.01 0.04 0.0 0.0;
             0.0 0.0 0.0 0.06 0.02;
             0.0 0.0 0.0 0.02 0.07]
        r1 = sensitivity_honest_did(b, S; num_pre=p, num_post=q, restriction=:rm,
                                    Mbar=1.0, conf_level=0.90)
        @test r1.method == :arp_hybrid
        sc = 7.5
        rs = sensitivity_honest_did(sc .* b, (sc^2) .* S; num_pre=p, num_post=q,
                                    restriction=:rm, Mbar=1.0, conf_level=0.90)
        @test isapprox(rs.ci_lower, sc * r1.ci_lower; rtol=1e-9)
        @test isapprox(rs.ci_upper, sc * r1.ci_upper; rtol=1e-9)
        @test isapprox(rs.breakdown, r1.breakdown; rtol=1e-9)

        # Mbar == 0 collapses to conventional CI
        r0 = sensitivity_honest_did(b, S; num_pre=p, num_post=q, restriction=:rm,
                                    Mbar=0.0, conf_level=0.90)
        @test isapprox(r0.ci_lower, r0.original_ci_lower; atol=1e-12)
        @test isapprox(r0.ci_upper, r0.original_ci_upper; atol=1e-12)

        # 2. Uniform coverage at the exact tie/kink corner δ_pre = 0 (where delta-method under-covers!)
        rng = Xoshiro(2601)
        Sigma_kink = Matrix{Float64}(I, 4, 4)
        theta_true = 1.0
        mu_true = [0.0, 0.0, 0.0, theta_true]  # δ_pre = 0, δ_post = 0 ∈ Δ^RM(1.0)
        n_rep = 250
        covered = 0
        for _ in 1:n_rep
            b_draw = mu_true .+ randn(rng, 4)
            rr = sensitivity_honest_did(b_draw, Sigma_kink; num_pre=3, num_post=1,
                                        restriction=:rm, Mbar=1.0, conf_level=0.90)
            if rr.ci_lower <= theta_true <= rr.ci_upper
                covered += 1
            end
        end
        cov_rate = covered / n_rep
        @test cov_rate >= 0.87
    end

    # =========================================================================
    # G8: Biennial (2000, 2002, ...) == unit-step across causal estimators
    # =========================================================================
    @testset "G8: Biennial panel invariance across did_multiplegt, event_study, lpdid" begin
        rng = Xoshiro(2701)
        pd_unit = _make_staggered_panel(; rng=rng, n_ctrl=15, cohort_sizes=[10, 10],
                                        cohort_starts=[4, 6], cohort_effects=[2.0, 3.0],
                                        n_periods=8, time_step=1, time_origin=1)
        rng = Xoshiro(2701)
        pd_bien = _make_staggered_panel(; rng=rng, n_ctrl=15, cohort_sizes=[10, 10],
                                        cohort_starts=[4, 6], cohort_effects=[2.0, 3.0],
                                        n_periods=8, time_step=2, time_origin=2000)

        # did_multiplegt
        dm_u = estimate_did(pd_unit, :y, :treat; method=:did_multiplegt, leads=2, horizon=2,
                            n_boot=20, rng=Xoshiro(77))
        dm_b = estimate_did(pd_bien, :y, :treat; method=:did_multiplegt, leads=2, horizon=2,
                            n_boot=20, rng=Xoshiro(77))
        @test isapprox(dm_u.att, dm_b.att; atol=1e-11, nans=true)
        @test isapprox(dm_u.se, dm_b.se; atol=1e-11, nans=true)

        # event_study
        es_u = estimate_did_event_study(pd_unit, :y, :treat; leads=2, horizon=2, lags=1)
        es_b = estimate_did_event_study(pd_bien, :y, :treat; leads=2, horizon=2, lags=1)
        @test isapprox(es_u.coefficients, es_b.coefficients; atol=1e-11, nans=true)
        @test isapprox(es_u.se, es_b.se; atol=1e-11, nans=true)

        # lpdid (horizon + pooled + reweight)
        lp_u = estimate_did_lp(pd_unit, :y, :treat; leads=2, horizon=2, y_lags=1,
                               reweight=true, post_pooled=(0, 2))
        lp_b = estimate_did_lp(pd_bien, :y, :treat; leads=2, horizon=2, y_lags=1,
                               reweight=true, post_pooled=(0, 2))
        @test isapprox(lp_u.coefficients, lp_b.coefficients; atol=1e-11, nans=true)
        @test isapprox(lp_u.se, lp_b.se; atol=1e-11, nans=true)
        @test isapprox(lp_u.pooled_post.coef, lp_b.pooled_post.coef; atol=1e-11)
        @test isapprox(lp_u.pooled_post.se, lp_b.pooled_post.se; atol=1e-11)
    end

    # =========================================================================
    # #1176: Biennial (dt=2) SA/CS/BJS/TWFE, CS out-of-support NaN, & rolling-window FE
    # =========================================================================
    @testset "#1176: biennial dt=2 grid, CS omitted horizons & rolling-window TWFE/SA" begin
        # 1. Biennial (dt=2) matches unit-step across TWFE, Sun-Abraham, CS, and BJS
        rng = Xoshiro(117601)
        pd_u = _make_staggered_panel(; rng=rng, n_ctrl=30, cohort_sizes=[25, 25],
                                     cohort_starts=[3, 5], cohort_effects=[3.0, 3.0],
                                     n_periods=6, time_step=1, time_origin=1,
                                     sigma_u=0.5, sigma_t=0.4, sigma_e=0.3)
        rng = Xoshiro(117601)
        pd_b = _make_staggered_panel(; rng=rng, n_ctrl=30, cohort_sizes=[25, 25],
                                     cohort_starts=[3, 5], cohort_effects=[3.0, 3.0],
                                     n_periods=6, time_step=2, time_origin=2000,
                                     sigma_u=0.5, sigma_t=0.4, sigma_e=0.3)
        for meth in (:twfe, :sun_abraham, :callaway_santanna, :bjs)
            kw = meth == :callaway_santanna ? (; base_period=:universal, seed=42) : (;)
            ru = estimate_did(pd_u, :y, :treat; method=meth, leads=2, horizon=2, kw...)
            rb = estimate_did(pd_b, :y, :treat; method=meth, leads=2, horizon=2, kw...)
            @test rb.reference_period == -2
            @test rb.event_times == [-4, -2, 0, 2, 4]
            @test ru.event_times == [-2, -1, 0, 1, 2]
            @test isapprox(rb.att, ru.att; atol=1e-10, nans=true)
            @test isapprox(rb.se, ru.se; atol=1e-10, nans=true)
            @test rb.omitted == ru.omitted
            @test isapprox(rb.overall_att, 3.0; atol=0.15)
        end

        # 2. CS unobserved horizons return NaN ATT/SE/CI and omitted=true (both :universal & :varying)
        rng = Xoshiro(117602)
        pd_cs = _make_staggered_panel(; rng=rng, n_ctrl=25, cohort_sizes=[25],
                                      cohort_starts=[4], cohort_effects=[3.0],
                                      n_periods=6, time_step=1, time_origin=1, sigma_e=0.3)
        cs_u = estimate_did(pd_cs, :y, :treat; method=:callaway_santanna,
                            leads=3, horizon=4, base_period=:universal, seed=11)
        for e_miss in (3, 4)
            ei = findfirst(==(e_miss), cs_u.event_times)
            @test cs_u.omitted[ei]
            @test isnan(cs_u.att[ei])
            @test isnan(cs_u.se[ei])
            @test isnan(cs_u.ci_lower[ei])
            @test isnan(cs_u.ci_upper[ei])
        end
        ei_ref = findfirst(==(-1), cs_u.event_times)
        @test !cs_u.omitted[ei_ref]
        @test cs_u.att[ei_ref] == 0.0
        @test isapprox(cs_u.overall_att, 3.0; atol=0.2)

        cs_v = estimate_did(pd_cs, :y, :treat; method=:callaway_santanna,
                            leads=3, horizon=4, base_period=:varying, seed=11)
        for e_miss in (-3, 3, 4)
            ei = findfirst(==(e_miss), cs_v.event_times)
            @test cs_v.omitted[ei]
            @test isnan(cs_v.att[ei])
            @test isnan(cs_v.se[ei])
        end

        # 3. Weakly connected 3-period rolling-window unbalanced panel with strong linear trend 5t:
        #    Irons-Tuck accelerated _double_demean matches dense dummy-variable OLS to < 1e-6.
        rng = Xoshiro(117603)
        N_rw, T_rw = 180, 40
        gid_rw = Int[]; tid_rw = Int[]; y_rw = Float64[]; g_rw = Float64[]
        for i in 1:N_rw
            t0 = 1 + div((i - 1) * (T_rw - 3), N_rw - 1)
            gi = isodd(i) ? (t0 + 2) : 0
            ai = randn(rng)
            for t in t0:(t0 + 2)
                push!(gid_rw, i)
                push!(tid_rw, t)
                push!(g_rw, Float64(gi))
                push!(y_rw, ai + 5.0 * t + (gi > 0 && t >= gi ? 2.0 : 0.0) + 0.1 * randn(rng))
            end
        end
        pd_rw = xtset(DataFrame(id=gid_rw, t=tid_rw, y=y_rw, g=g_rw), :id, :t)
        n_rw = length(y_rw)
        u_t = sort(unique(tid_rw))
        Du = zeros(n_rw, N_rw); Dt = zeros(n_rw, length(u_t) - 1)
        D_ev = zeros(n_rw, 2)
        for row in 1:n_rw
            Du[row, gid_rw[row]] = 1.0
            tid_rw[row] > u_t[1] && (Dt[row, tid_rw[row] - u_t[1]] = 1.0)
            if g_rw[row] > 0
                ev = tid_rw[row] - Int(g_rw[row])
                ev == -2 && (D_ev[row, 1] = 1.0)
                ev == 0 && (D_ev[row, 2] = 1.0)
            end
        end
        beta_dum = (hcat(D_ev, Du, Dt) \ y_rw)[1:2]
        r_tw_rw = estimate_did(pd_rw, :y, :g; method=:twfe, leads=2, horizon=0)
        @test isapprox(r_tw_rw.att[findfirst(==(-2), r_tw_rw.event_times)], beta_dum[1]; atol=1e-6)
        @test isapprox(r_tw_rw.att[findfirst(==(0), r_tw_rw.event_times)], beta_dum[2]; atol=1e-6)
        @test isapprox(r_tw_rw.overall_att, 2.0; atol=0.15)

        r_sa_rw = estimate_did(pd_rw, :y, :g; method=:sun_abraham, leads=2, horizon=0)
        # Single relative-period shift per treated unit -> exact cohort-weighted dense dummy OLS
        cohs_rw = sort(unique(Int(g) for g in g_rw if g > 0))
        D_sa = zeros(n_rw, 2 * length(cohs_rw))
        cnt_sa = zeros(Int, length(cohs_rw), 2)
        for row in 1:n_rw
            gi = Int(g_rw[row])
            gi == 0 && continue
            ci = findfirst(==(gi), cohs_rw)
            ev = tid_rw[row] - gi
            if ev == -2
                D_sa[row, 2 * ci - 1] = 1.0; cnt_sa[ci, 1] += 1
            elseif ev == 0
                D_sa[row, 2 * ci] = 1.0; cnt_sa[ci, 2] += 1
            end
        end
        keep_sa = [j for j in 1:size(D_sa, 2) if any(!iszero, @view D_sa[:, j])]
        b_sa_dum = (hcat(D_sa[:, keep_sa], Du, Dt) \ y_rw)[1:length(keep_sa)]
        b_full = zeros(2 * length(cohs_rw)); b_full[keep_sa] .= b_sa_dum
        sa_ref_m2 = sum(cnt_sa[ci, 1] * b_full[2 * ci - 1] for ci in eachindex(cohs_rw)) / sum(cnt_sa[:, 1])
        sa_ref_0  = sum(cnt_sa[ci, 2] * b_full[2 * ci]     for ci in eachindex(cohs_rw)) / sum(cnt_sa[:, 2])
        @test isapprox(r_sa_rw.att[findfirst(==(-2), r_sa_rw.event_times)], sa_ref_m2; atol=1e-6)
        @test isapprox(r_sa_rw.att[findfirst(==(0), r_sa_rw.event_times)], sa_ref_0; atol=1e-6)
        @test isapprox(r_sa_rw.overall_att, 2.0; atol=0.15)
    end

    # =========================================================================
    # G5: RDD underdetermined sides & fuzzy zero conventional first stage
    # =========================================================================
    @testset "G5: RDD underdetermined side & fuzzy zero first-stage guards" begin
        rng = Xoshiro(2801)
        # Only 2 observations on left side with p=1 (need > p+1 = 2 positively-weighted obs)
        x_thin = vcat([-0.2, -0.1], collect(range(0.05, 1.0; length=40)))
        y_thin = 2.0 .* (x_thin .>= 0.0) .+ 0.3 .* randn(rng, length(x_thin))
        @test_throws ArgumentError estimate_rdd(y_thin, x_thin; cutoff=0.0, h=0.5, p=1)

        # Boundary obs at |x - c| == h get 0 triangular weight and must not fool side count
        x_bnd = vcat([-0.5, -0.2, -0.1], collect(range(0.05, 0.45; length=30)))
        y_bnd = 2.0 .* (x_bnd .>= 0.0) .+ 0.3 .* randn(rng, length(x_bnd))
        @test_throws ArgumentError estimate_rdd(y_bnd, x_bnd; cutoff=0.0, h=0.5, p=1,
                                                kernel=:triangular)

        # Fuzzy RDD with zero treatment jump throws ArgumentError cleanly
        rng = Xoshiro(2802)
        x_f = collect(range(-1.0, 1.0; length=200))
        y_f = 1.0 .+ 0.5 .* x_f .+ 0.2 .* randn(rng, 200)
        d_zero = fill(0.5, 200)
        @test_throws ArgumentError estimate_rdd(y_f, x_f; cutoff=0.0, fuzzy=d_zero)
    end
end
