# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Arias et al. (2018) typed restriction language (SID-02/14/17/19) and RWZ rank/order checker (SID-23).

using Test
using LinearAlgebra
using Statistics
using Random
using MacroEconometricModels

@testset "Restriction Type Construction" begin
    zr = ZeroRestriction(1, 2, 0)
    @test zr.variable == 1
    @test zr.shock == 2
    @test zr.horizon == 0

    sr = SignRestriction(2, 1, 0, 1)
    @test sr.variable == 2
    @test sr.shock == 1
    @test sr.sign == 1

    zr2 = zero_restriction(3, 1; horizon=2)
    @test zr2.variable == 3
    @test zr2.horizon == 2

    sr2 = sign_restriction(1, 1, :positive)
    @test sr2.sign == 1

    sr3 = sign_restriction(2, 1, :negative; horizon=1)
    @test sr3.sign == -1
    @test sr3.horizon == 1

    zeros_r = [ZeroRestriction(2, 1, 0), ZeroRestriction(3, 1, 0)]
    signs_r = [SignRestriction(1, 1, 0, 1)]
    restrictions = SVARRestrictions(3; zeros=zeros_r, signs=signs_r)
    @test restrictions.n_vars == 3
    @test restrictions.n_shocks == 3
    @test length(restrictions.zeros) == 2
    @test length(restrictions.signs) == 1
end

@testset "SID-02 restriction horizon >= IRF horizon" begin
    rng = Xoshiro(731)
    m = estimate_var(randn(rng, 150, 3), 2)
    r5 = SVARRestrictions(3; signs=[sign_restriction(1, 1, :positive; horizon=5)])
    a = identify_arias(m, r5, 3; n_draws=5, n_rotations=200, rng=Xoshiro(731))
    @test size(a.irf_draws, 2) == 3
    for Q in a.Q_draws
        irf6 = compute_irf(m, Q, 6)
        @test irf6[6, 1, 1] > 0
    end
    r0 = SVARRestrictions(3; zeros=[zero_restriction(2, 1; horizon=4)],
                          signs=[sign_restriction(1, 1, :positive)])
    a0 = identify_arias(m, r0, 2; n_draws=3, n_rotations=400, rng=Xoshiro(7311))
    for Q in a0.Q_draws
        @test abs(compute_irf(m, Q, 5)[5, 2, 1]) < 1e-8
    end
    @test_throws ArgumentError SVARRestrictions(3; signs=[SignRestriction(4, 1, 0, 1)])
    @test_throws ArgumentError sign_restriction(1, 1, :positive; horizon=-1)
end

@testset "SID-19 BayesianSetIdentifiedSVAR" begin
    rng = Xoshiro(748)
    Y = randn(rng, 80, 2)
    post = estimate_bvar(Y, 1; n_draws=20, burnin=5, rng=rng)
    r = SVARRestrictions(2; signs=[sign_restriction(1, 1, :positive)])
    res = identify_arias_bayesian(post, r, 4; n_rotations=50, rng=Xoshiro(748))
    @test res isa BayesianSetIdentifiedSVAR
    @test res.n_unidentified >= 0
    @test res.n_degenerate_weights >= 0
    @test res.total_accepted == size(res.irf_draws, 1)
    @test length(res.weights) == res.total_accepted
    @test hasproperty(res, :ess)
    fv = fevd(res)
    @test fv isa BayesianFEVD
    ir = irf(res)
    @test ir isa BayesianImpulseResponse
    p = plot_result(res)
    @test p isa PlotOutput
end

@testset "SID-14 typed restriction language" begin
    rng = Xoshiro(743)

    @testset "horizons expansion and constructors" begin
        srs = sign_restriction(1, 2, :positive; horizons=0:3)
        @test srs isa Vector
        @test length(srs) == 4
        @test all(s -> s isa SignRestriction, srs)
        @test [s.horizon for s in srs] == collect(0:3)
        @test all(s -> s.variable == 1 && s.shock == 2 && s.sign == 1, srs)

        r = SVARRestrictions(3; signs=[sign_restriction(1, 1, :negative; horizons=0:2)])
        @test length(r.signs) == 3
        @test all(s -> s isa SignRestriction && s.sign == -1, r.signs)

        zr = zero_restriction(1, 2; horizon=:long_run)
        @test zr isa LongRunZeroRestriction
        @test zr.variable == 1 && zr.shock == 2
        @test is_linear_zero(zr)
        @test is_linear_zero(zero_restriction(1, 1))
        @test !is_linear_zero(sign_restriction(1, 1, :positive))

        @test a0_zero_restriction(2, 1) isa A0ZeroRestriction
        @test is_linear_zero(a0_zero_restriction(2, 1))
        @test is_linear_zero(aplus_zero_restriction(1, 1; lag=1))
        @test !is_linear_zero(elasticity_bound(1, 2, 1; lower=0.0, upper=1.0))
        @test !is_linear_zero(magnitude_bound(1, 1; lower=-1.0, upper=1.0))
        @test !is_linear_zero(fevd_share_restriction(1, 1; horizon=4, lower=0.2, upper=1.0))
        @test !is_linear_zero(cumulative_restriction(1, 1, :positive; horizons=0:4))
        @test !is_linear_zero(narrative_shock_restriction(1, [2, 5], :negative))
        @test !is_linear_zero(narrative_contribution_restriction(1, 1, 2:4))

        @test_throws ArgumentError sign_restriction(1, 1, :positive; horizons=-1:2)
        @test_throws ArgumentError elasticity_bound(1, 2, 1; lower=1.0, upper=0.5)
        @test_throws ArgumentError elasticity_bound(1, 2, 1; lower=NaN, upper=1.0)
        @test_throws ArgumentError magnitude_bound(1, 1; lower=-Inf, upper=1.0)
        @test_throws ArgumentError fevd_share_restriction(1, 1; lower=-0.1, upper=0.5)
        @test_throws ArgumentError fevd_share_restriction(1, 1; lower=0.0, upper=1.5)
        @test_throws ArgumentError SVARRestrictions(2; zeros=[zero_restriction(3, 1; horizon=:long_run)])
        @test_throws ArgumentError SVARRestrictions(2; signs=[elasticity_bound(1, 2, 1; lower=2.0, upper=1.0)])
        @test_throws ArgumentError aplus_zero_restriction(2, 1; lag=0)
    end

    @testset "sign_check matches _check_sign_restrictions for pure signs" begin
        n, H = 2, 6
        irf_arr = zeros(H, n, n)
        irf_arr[1, 1, 1] = 1.2
        irf_arr[1, 2, 1] = -0.4
        irf_arr[2, 1, 1] = 0.8
        r = SVARRestrictions(n; signs=[
            sign_restriction(1, 1, :positive),
            sign_restriction(2, 1, :negative),
            sign_restriction(1, 1, :positive; horizon=1),
        ])
        chk = sign_check(r)
        @test chk(irf_arr) == MacroEconometricModels._check_sign_restrictions(irf_arr, r)
        @test chk(irf_arr)
        irf_arr[1, 1, 1] = -0.1
        @test chk(irf_arr) == MacroEconometricModels._check_sign_restrictions(irf_arr, r)
        @test !chk(irf_arr)
        @test_throws ArgumentError sign_check(
            SVARRestrictions(2; signs=[a0_sign_restriction(1, 1, :positive)]))
    end

    @testset "Blanchard-Quah as n(n-1)/2 long-run zeros + impact signs" begin
        T_obs, n, p = 250, 2, 1
        Y = zeros(T_obs, n)
        for t in 2:T_obs
            Y[t, :] = 0.4 .* Y[t-1, :] + randn(rng, n)
        end
        model = estimate_var(Y, p)
        r = SVARRestrictions(n;
            zeros=[zero_restriction(1, 1; horizon=:long_run)],
            signs=[sign_restriction(1, 1, :positive),
                   sign_restriction(2, 2, :positive)])
        result = identify_arias(model, r, 8; n_draws=20, n_rotations=200,
                                rng=Xoshiro(743))
        @test length(result.Q_draws) >= 1
        Q0 = result.Q_draws[1]
        for Q in result.Q_draws
            @test norm(Q' * Q - I(n)) < 1e-8
            for j in 1:n
                @test Q[:, j] ≈ Q0[:, j] atol=1e-8
            end
        end
        L = MacroEconometricModels.safe_cholesky(model.Sigma)
        C1 = MacroEconometricModels._long_run_multiplier(model.B, model.Sigma, n, p)[1]
        C1Q = C1 * L * Q0
        @test abs(C1Q[1, 1]) < 1e-6
        Q_bq = identify_long_run(model)
        C1_bq = C1 * L * Q_bq
        @test abs(C1_bq[1, 2]) < 1e-6
        matched = false
        for perm in ([1, 2], [2, 1])
            Qp = Q0[:, perm]
            for s1 in (1.0, -1.0), s2 in (1.0, -1.0)
                Qs = hcat(s1 * Qp[:, 1], s2 * Qp[:, 2])
                if Qs ≈ Q_bq atol=1e-5
                    matched = true
                end
            end
        end
        @test matched
    end

    @testset "elasticity bound shrinks irf_bounds vs signs alone" begin
        Y = randn(Xoshiro(7432), 180, 2)
        m = estimate_var(Y, 1)
        r_s = SVARRestrictions(2; signs=[
            sign_restriction(1, 1, :positive),
            sign_restriction(2, 1, :positive)])
        s_s = identify_sign(m, sign_check(r_s), 6; store_all=true,
                            max_draws=600, rng=Xoshiro(7433))
        @test s_s.n_accepted > 8
        elas = [s_s.irf_draws[i, 1, 1, 1] / s_s.irf_draws[i, 1, 2, 1] for i in 1:s_s.n_accepted]
        mid = median(elas)
        lo_e, hi_e = mid - 0.15, mid + 0.15
        r_e = SVARRestrictions(2; signs=[
            sign_restriction(1, 1, :positive),
            sign_restriction(2, 1, :positive),
            elasticity_bound(1, 2, 1; horizon=0, lower=lo_e, upper=hi_e)])
        keep = [sign_check(r_e)(s_s.irf_draws[i, :, :, :]) for i in 1:s_s.n_accepted]
        n_keep = count(keep)
        @test 0 < n_keep < s_s.n_accepted
        idx = findall(keep)
        irf_e = s_s.irf_draws[idx, :, :, :]
        s_e = SignIdentifiedSet{Float64}(s_s.Q_draws[idx], irf_e, n_keep, s_s.n_total,
                                         n_keep / s_s.n_total, s_s.variables, s_s.shocks,
                                         fill(1.0 / n_keep, n_keep), Float64(n_keep), 1.0, nothing)
        lo_s, hi_s = irf_bounds(s_s)
        lo_b, hi_b = irf_bounds(s_e)
        @test all((hi_b .- lo_b) .<= (hi_s .- lo_s) .+ 1e-12)
        @test any((hi_b .- lo_b) .< (hi_s .- lo_s) .- 1e-8)
    end

    @testset "A0 zeros, FEVD/cumulative/magnitude rejection, show" begin
        Y = randn(Xoshiro(7434), 160, 2)
        m = estimate_var(Y, 1)
        r_a0 = SVARRestrictions(2;
            zeros=[a0_zero_restriction(2, 1)],
            signs=[sign_restriction(1, 1, :positive)])
        a0res = identify_arias(m, r_a0, 4; n_draws=8, n_rotations=300,
                               rng=Xoshiro(7434))
        L = MacroEconometricModels.safe_cholesky(m.Sigma)
        for Q in a0res.Q_draws
            A0, _ = MacroEconometricModels._rf_to_struct(m.B, L, Q)
            @test abs(A0[2, 1]) < 1e-8
            @test A0 ≈ Matrix(L') \ Q atol=1e-10
        end

        irf_arr = zeros(5, 2, 2)
        irf_arr[1, 1, 1] = 0.4
        irf_arr[1, 2, 1] = 0.2
        irf_arr[2, 1, 1] = 0.3
        irf_arr[3, 1, 1] = 0.1
        @test MacroEconometricModels.check(magnitude_bound(1, 1; lower=0.0, upper=0.5),
                                           irf_arr, nothing, nothing, nothing)
        @test !MacroEconometricModels.check(magnitude_bound(1, 1; lower=0.0, upper=0.2),
                                            irf_arr, nothing, nothing, nothing)
        @test MacroEconometricModels.check(cumulative_restriction(1, 1, :positive; horizons=0:2),
                                           irf_arr, nothing, nothing, nothing)
        fevd_arr = MacroEconometricModels._compute_fevd(irf_arr, 2, 5)[2]
        @test MacroEconometricModels.check(fevd_share_restriction(1, 1; horizon=0, lower=0.5, upper=1.0),
                                           irf_arr, nothing, nothing, fevd_arr)
        ε_pos = zeros(2, 2); ε_pos[1, 1] = 1.2
        @test MacroEconometricModels.check(narrative_shock_restriction(1, [1], :positive),
                                           irf_arr, nothing, nothing, nothing, ε_pos)
        @test !MacroEconometricModels.check(narrative_shock_restriction(1, [1], :positive),
                                            irf_arr, nothing, nothing, nothing)

        rshow = SVARRestrictions(2;
            zeros=[zero_restriction(1, 2; horizon=:long_run), a0_zero_restriction(2, 1)],
            signs=[sign_restriction(1, 1, :positive; horizons=0:1),
                   elasticity_bound(1, 2, 1; lower=0.1, upper=2.0)])
        shown = sprint(show, rshow)
        @test occursin("SVAR Restrictions", shown)
        @test occursin("long run", lowercase(shown))
        @test occursin("positively", lowercase(shown))
        @test occursin("elasticity", lowercase(shown))
    end

    @testset "SID-08 guard on long-run zeros" begin
        rng = Xoshiro(7435)
        trend = cumsum(randn(rng, 200))
        Yc = [trend .+ 0.3 .* randn(rng, 200)  trend .+ 0.3 .* randn(rng, 200)]
        vecm = estimate_vecm(Yc, 2; rank=1)
        r = SVARRestrictions(2; zeros=[zero_restriction(1, 1; horizon=:long_run)])
        @test_throws IdentificationError identify_arias(to_var(vecm), r, 4;
                                                       n_draws=1, n_rotations=5)
    end
end

@testset "SID-23 RWZ rank/order checker" begin
    rng = Xoshiro(752)
    recursive_zeros(n) = [zero_restriction(i, j) for j in 1:n-1 for i in (j + 1):n]

    @testset "recursive zeros → :exact with rank(M_j)=n-j" begin
        n, p = 3, 1
        model = estimate_var(randn(rng, 180, n), p)
        r = SVARRestrictions(n; zeros=recursive_zeros(n))
        st = check_identification(model, r; n_points=8, rng=Xoshiro(752))
        @test st isa IdentificationStatus
        @test st.status === :exact
        @test st.ranks == [n - j for j in 1:n]
        @test st.orders == [n - j for j in 1:n]
        @test st.n_overidentifying == 0
        st_o = check_identification(n, r)
        @test st_o.status === :exact
        @test st_o.orders == st.orders
        @test st_o.n_overidentifying == 0
        result = identify_arias(model, r, 4; n_draws=4, n_rotations=50,
                                rng=Xoshiro(7521))
        @test length(result.Q_draws) >= 1
    end

    @testset "all zeros on shock 1 → :under and IdentificationError" begin
        n, p = 3, 1
        model = estimate_var(randn(rng, 180, n), p)
        r = SVARRestrictions(n; zeros=[zero_restriction(i, 1) for i in 1:n])
        st = check_identification(model, r; n_points=6, rng=Xoshiro(7522))
        @test st.status === :under
        @test st.orders[1] == n
        @test all(st.orders[j] == 0 for j in 2:n)
        @test st.ranks[2] < n - 2 || st.ranks[3] < n - 3 || st.orders[2] < n - 2
        st_o = check_identification(n, r)
        @test st_o.status === :under
        @test st_o.orders == [n, 0, 0]
        @test_throws IdentificationError identify_arias(model, r, 4; n_draws=1, n_rotations=5,
                                                       rng=Xoshiro(7523))
        err = try
            identify_arias(model, r, 4; n_draws=1, n_rotations=5, rng=rng)
            nothing
        catch e
            e
        end
        @test err isa IdentificationError
        @test occursin("under", lowercase(err.msg))
    end

    @testset "sign-only container → :set" begin
        n = 3
        model = estimate_var(randn(rng, 120, n), 1)
        r = SVARRestrictions(n; signs=[sign_restriction(1, 1, :positive),
                                       sign_restriction(2, 1, :negative)])
        st = check_identification(model, r; rng=Xoshiro(7524))
        @test st.status === :set
        @test st.orders == zeros(Int, n)
        @test st.ranks == zeros(Int, n)
        @test st.n_overidentifying == 0
        @test check_identification(n, r).status === :set
        result = identify_arias(model, r, 4; n_draws=6, n_rotations=80,
                                rng=Xoshiro(7525))
        @test length(result.Q_draws) >= 1
    end

    @testset "Impact zero + linearly dependent long-run zero" begin
        n, p = 3, 1
        model = estimate_var(randn(rng, 150, n), p)
        r = SVARRestrictions(n; zeros=[
            zero_restriction(2, 1),
            zero_restriction(2, 1),
            zero_restriction(3, 2),
        ])
        st_o = check_identification(n, r)
        @test st_o.orders == [2, 1, 0]
        @test st_o.status === :exact
        st = check_identification(model, r; n_points=8, rng=Xoshiro(7526))
        @test st.orders == [2, 1, 0]
        @test st.ranks[1] < n - 1
        @test st.status === :under

        B0 = copy(model.B)
        B0[2:end, :] .= 0
        model0 = VARModel(model.Y, p, B0, model.U, Matrix(model.Sigma),
                          model.aic, model.bic, model.hqic, model.varnames)
        r_lr = SVARRestrictions(n; zeros=[
            zero_restriction(2, 1),
            zero_restriction(2, 1; horizon=:long_run),
            zero_restriction(3, 2),
        ])
        Phi = MacroEconometricModels.ma_coefficients(model0, 2)
        L = MacroEconometricModels.safe_cholesky(model0.Sigma)
        C1 = MacroEconometricModels._C1_from_B(model0.B, n, p)
        Z1 = MacroEconometricModels._compute_ZF(r_lr, Phi, L, 1; B=model0.B, C1=C1)
        @test size(Z1, 1) == 2
        @test Z1[1, :] ≈ Z1[2, :] atol=1e-10
        @test rank(Z1) == 1
        st_lr = check_identification(n, r_lr)
        @test st_lr.orders[1] == 2
        @test st_lr.status === :exact
    end

    @testset "show / order-condition dimension check" begin
        r = SVARRestrictions(2; signs=[sign_restriction(1, 1, :positive)])
        st = check_identification(2, r)
        shown = sprint(show, st)
        @test occursin("set", shown)
        @test_throws ArgumentError check_identification(3, r)
    end

    @testset "independent extra zeros → :over and IdentificationError" begin
        n = 2
        model = estimate_var(randn(rng, 120, n), 1)
        r = SVARRestrictions(n; zeros=[zero_restriction(1, 1), zero_restriction(2, 1)])
        st = check_identification(model, r; n_points=6, rng=Xoshiro(7528))
        @test st.status === :over
        @test st.n_overidentifying >= 1
        @test check_identification(n, r).status === :over
        err = try
            identify_arias(model, r, 4; n_draws=1, n_rotations=5, rng=Xoshiro(7529))
            nothing
        catch e
            e
        end
        @test err isa IdentificationError
        @test occursin("over", lowercase(err.msg))
    end

    @testset "RWZ probe does not consume caller rng" begin
        n = 2
        model = estimate_var(randn(rng, 80, n), 1)
        r = SVARRestrictions(n; signs=[sign_restriction(1, 1, :positive)])
        x_a = let rng = Xoshiro(7530)
            MacroEconometricModels._assert_rwz_identified(r, model; rng=rng)
            rand(rng)
        end
        x_b = rand(Xoshiro(7530))
        @test x_a == x_b
        y_c = let rng = Xoshiro(7532)
            identify_arias(model, r, 3; n_draws=1, n_rotations=50, rng=rng)
            rand(rng)
        end
        y_d = let rng = Xoshiro(7532)
            identify_arias(model, r, 3; n_draws=1, n_rotations=50, rng=rng, check_id=false)
            rand(rng)
        end
        @test y_c == y_d
    end
end

@testset "SID-17 Arias set summaries" begin
    Y = randn(Xoshiro(7461), 100, 2)
    model = estimate_var(Y, 1)
    r = SVARRestrictions(2; signs=[sign_restriction(1, 1, :positive)])
    a = identify_arias(model, r, 5; n_draws=24, n_rotations=200, rng=Xoshiro(7461))
    mt = median_target(a)
    @test any(Q -> Q === mt.Q, a.Q_draws)
    @test mt.irf ≈ a.irf_draws[mt.index, :, :, :]
    lo, hi = joint_band(a; conf_level=0.68)
    @test all(lo .<= mt.irf .<= hi)
    mm = modal_model(a)
    @test any(Q -> Q === mm.Q, a.Q_draws)
    slo, shi = sup_t_band(a; conf_level=0.68)
    @test all(slo .<= shi)
    H = 5
    fv = fevd(model, a, H)
    @test fv isa BayesianFEVD
    n = 2
    n_d = length(a.Q_draws)
    props = Array{Float64}(undef, n_d, n, n, H)
    for i in 1:n_d
        _, p = MacroEconometricModels._compute_fevd(a.irf_draws[i, :, :, :], n, H)
        props[i, :, :, :] = p
        for h in 1:H, v in 1:n
            @test sum(p[v, :, h]) ≈ 1 atol=1e-10
        end
    end
    for v in 1:n, sh in 1:n, h in 1:H
        @test fv.point_estimate[v, sh, h] ≈
              MacroEconometricModels._weighted_quantile(view(props, :, v, sh, h), a.weights, 0.5)
    end
    hd = historical_decomposition(model, a)
    @test hd isa BayesianHistoricalDecomposition
    shk = structural_shocks(model, a)
    @test size(shk.median, 2) == n
end
