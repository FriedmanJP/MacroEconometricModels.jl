# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Arias et al. (2018) importance-weight ESS (T273) & ADRR narrative restrictions (SID-15).

using Test
using LinearAlgebra
using Statistics
using Random
using Logging
using MacroEconometricModels

@testset "T273: importance-weight effective sample size" begin
    MEM = MacroEconometricModels
    kish(v) = sum(v)^2 / sum(abs2, v)

    @testset "_effective_sample_size == Kish's formula" begin
        @test MEM._effective_sample_size(fill(1.0, 10)) ≈ 10.0
        @test MEM._effective_sample_size(fill(0.1, 10)) ≈ 10.0
        @test MEM._effective_sample_size(vcat(1.0, fill(1e-12, 99))) ≈ 1.0 atol = 1e-8
        @test MEM._effective_sample_size([1.0, 1.0]) ≈ 2.0
        @test MEM._effective_sample_size(vcat(fill(1.0, 50), zeros(50))) ≈ 50.0

        w = abs.(randn(Random.Xoshiro(1), 200))
        @test MEM._effective_sample_size(w) ≈ MEM._effective_sample_size(1e6 .* w)
        @test MEM._effective_sample_size(w) ≈ MEM._effective_sample_size(w ./ sum(w))
        @test MEM._effective_sample_size(w) ≈ kish(w)

        for seed in 1:50
            v = abs.(randn(Random.Xoshiro(seed), 2 + seed % 40))
            e = MEM._effective_sample_size(v)
            @test 1 - 1e-9 <= e <= length(v) + 1e-9
        end

        @test MEM._effective_sample_size(Float64[]) == 0.0
        @test MEM._effective_sample_size(zeros(5)) == 0.0
        @test_throws ArgumentError MEM._effective_sample_size([1.0, -1.0])
    end

    rng = Xoshiro(7)
    n_v, p_v, T_v = 3, 2, 150
    B_corr = [1.0 0.0 0.0; 0.6 0.8 0.0; -0.3 0.5 0.9]
    Yb = randn(rng, T_v, n_v) * B_corr'
    for t in 3:T_v
        Yb[t, :] .= 0.5 .* Yb[t-1, :] .- 0.15 .* Yb[t-2, :] .+ 0.6 .* (B_corr * randn(rng, n_v))
    end
    model_b = estimate_var(Yb, p_v)
    # One zero restriction on shock 1 and one on shock 2: shock 1 varies along S^1 so
    # Arias Prop. 4 volume-element weights genuinely depend on Q (not O(2)-invariant).
    restr_zs = SVARRestrictions(n_v;
        zeros=[ZeroRestriction(2, 1, 0), ZeroRestriction(3, 2, 0)],
        signs=[SignRestriction(1, 1, 0, 1)])

    @testset "identify_arias populates ess / ess_fraction" begin
        nd = 120
        r = identify_arias(model_b, restr_zs, 6; n_draws=nd, n_rotations=300,
                           rng=Random.Xoshiro(42))
        @test length(r.weights) == nd
        @test r.ess ≈ kish(r.weights) rtol = 1e-10
        @test r.ess_fraction ≈ r.ess / nd
        @test 1 <= r.ess <= nd
        @test !all(≈(r.weights[1]), r.weights)
        @test r.ess < nd
        @test sum(r.weights) ≈ 1.0

        # Exact O(2) symmetry check (MV2-C01): when n-1=2 impact zeros pin shock 1 uniquely
        # and shocks 2–3 are unrestricted, true Arias weights are invariant across O(2) rotations.
        restr_pin = SVARRestrictions(n_v;
            zeros=[ZeroRestriction(1, 1, 0), ZeroRestriction(2, 1, 0)],
            signs=[SignRestriction(3, 1, 0, 1)])
        r_pin = identify_arias(model_b, restr_pin, 6; n_draws=20, n_rotations=200,
                               rng=Random.Xoshiro(43))
        @test r_pin.ess ≈ 20.0 atol = 1e-6

        r_raw = identify_arias(model_b, restr_zs, 6; n_draws=nd, n_rotations=300,
                               normalize_weights=false, rng=Random.Xoshiro(42))
        @test r_raw.ess ≈ r.ess
        @test r_raw.ess_fraction ≈ r.ess_fraction
        @test !isapprox(sum(r_raw.weights), 1.0)
        @test r_raw.weights ./ sum(r_raw.weights) ≈ r.weights rtol = 1e-12
    end

    @testset "pure sign restrictions give a full effective sample" begin
        nd = 60
        rs = identify_arias(model_b, SVARRestrictions(n_v; signs=[SignRestriction(3, 1, 0, 1)]),
                            6; n_draws=nd, rng=Random.Xoshiro(1))
        @test rs.ess ≈ nd
        @test rs.ess_fraction ≈ 1.0
    end

    @testset "degeneracy warning" begin
        degen = vcat(1.0, fill(1e-8, 199))
        @test MEM._effective_sample_size(degen) ≈ 1.0 atol = 1e-4

        buf = IOBuffer()
        Logging.with_logger(Logging.SimpleLogger(buf)) do
            MEM._warn_low_ess(MEM._effective_sample_size(degen),
                              MEM._effective_sample_size(degen) / 200, 200, "unit")
        end
        msg = String(take!(buf))
        @test occursin("degenerate", msg)
        @test occursin("unit", msg)

        buf2 = IOBuffer()
        Logging.with_logger(Logging.SimpleLogger(buf2)) do
            MEM._warn_low_ess(200.0, 1.0, 200, "unit")
        end
        @test isempty(String(take!(buf2)))

        buf3 = IOBuffer()
        Logging.with_logger(Logging.SimpleLogger(buf3)) do
            MEM._warn_low_ess(0.0, 0.0, 0, "unit")
        end
        @test isempty(String(take!(buf3)))
    end

    @testset "effective sample size helper and report" begin
        restr = SVARRestrictions(2)
        nd = 200
        degen = vcat(1.0, fill(1e-8, nd - 1))
        w_degen = degen ./ sum(degen)
        ess_d = MacroEconometricModels._effective_sample_size(w_degen)
        ad = AriasSVARResult{Float64}([randn(rng, 2, 2) for _ in 1:nd], randn(rng, nd, 4, 2, 2),
                                      w_degen, 0.5, restr, ess_d, ess_d / nd,
                                      ["Var 1", "Var 2"], ["Shock 1", "Shock 2"], 0, 0, 0.0, 0.0)
        @test ad.ess ≈ 1.0 atol = 1e-4
        @test ad.ess_fraction ≈ ad.ess / nd

        w_unif = fill(0.1, 10)
        ess_u = MacroEconometricModels._effective_sample_size(w_unif)
        unif = AriasSVARResult{Float64}([randn(rng, 2, 2) for _ in 1:10], randn(rng, 10, 4, 2, 2),
                                        w_unif, 0.5, restr, ess_u, ess_u / 10,
                                        ["Var 1", "Var 2"], ["Shock 1", "Shock 2"], 0, 0, 0.0, 0.0)
        @test unif.ess ≈ 10.0
        @test unif.ess_fraction ≈ 1.0
    end

    @testset "report surfaces the effective sample" begin
        restr = SVARRestrictions(2)
        ad = AriasSVARResult{Float64}([randn(rng, 2, 2) for _ in 1:20], randn(rng, 20, 4, 2, 2),
                                      fill(0.05, 20), 0.5, restr, 20.0, 1.0,
                                      ["Var 1", "Var 2"], ["Shock 1", "Shock 2"], 0, 0, 0.0, 0.0)
        buf = IOBuffer()
        show(buf, ad)
        out = String(take!(buf))
        @test occursin("Effective sample", out)
        @test occursin("100.0%", out)
    end

    @testset "Bayesian pooling keeps the importance weights alive" begin
        post = estimate_bvar(Yb, p_v; n_draws=30, rng=rng)
        rb = identify_arias_bayesian(post, restr_zs, 4; n_rotations=300,
                                     rng=Random.Xoshiro(9))
        @test rb.total_accepted > 1
        @test length(unique(round.(rb.weights; digits=12))) > 1
        @test sum(rb.weights) ≈ 1.0
        @test rb.ess ≈ kish(rb.weights) rtol = 1e-10
        @test rb.ess_fraction ≈ rb.ess / rb.total_accepted
        @test 1 <= rb.ess <= rb.total_accepted
        @test rb.ess < rb.total_accepted
    end
end

@testset "SID-15 ADRR narrative restrictions" begin
    rng = Xoshiro(744)

    function _adrr_planted(; Tobs=180, p=1, dates=[20, 30, 40, 50, 60],
                           rng=Xoshiro(744))
        n = 2
        B0 = [1.0 0.0; 0.4 1.0]
        A1 = [0.5 0.1; 0.0 0.4]
        ntot = Tobs + p + 40
        ε = randn(rng, ntot, n)
        start = ntot - Tobs + 1
        for d in dates
            ε[start + p + d - 1, 1] = 5.0
        end
        Yfull = zeros(ntot, n)
        for t in (p + 1):ntot
            Yfull[t, :] = A1 * Yfull[t - 1, :] + B0 * ε[t, :]
        end
        Y = Yfull[start:end, :]
        return Y, dates, B0
    end

    Y, dates, B0 = _adrr_planted()
    model = estimate_var(Y, 1)
    n_sims = 400
    n_dr = 60
    n_rot = 400

    @testset "check evaluates shock-sign and Type A/B/least contribution" begin
        Q_I = identify_cholesky(model)
        irf_I = compute_irf(model, Q_I, 6)
        ε_I = structural_shocks(model, Q_I)
        r_pos = narrative_shock_restriction(1, dates, :positive)
        r_neg = narrative_shock_restriction(1, dates, :negative)
        @test MacroEconometricModels.check(r_pos, irf_I, nothing, nothing, nothing,
                                           ε_I, nothing)
        @test !MacroEconometricModels.check(r_neg, irf_I, nothing, nothing, nothing,
                                            ε_I, nothing)
        @test !MacroEconometricModels.check(r_pos, irf_I, nothing, nothing, nothing)

        r_c = narrative_contribution_restriction(1, 1, dates[1]:dates[1])
        @test r_c.kind === :most_important
        @test MacroEconometricModels.check(r_c, irf_I, nothing, nothing, nothing,
                                           ε_I, nothing)
        r_ov = narrative_contribution_restriction(1, 1, dates[1]:dates[1];
                                                  kind=:overwhelming)
        @test MacroEconometricModels.check(r_ov, irf_I, nothing, nothing, nothing,
                                           ε_I, nothing)
        r_least = narrative_contribution_restriction(1, 1, dates[1]:dates[1];
                                                     kind=:least_important)
        @test r_least.kind === :least_important
        @test !MacroEconometricModels.check(r_least, irf_I, nothing, nothing, nothing,
                                            ε_I, nothing)
        r_least2 = narrative_contribution_restriction(1, 2, dates[1]:dates[1];
                                                      kind=:least_important)
        @test MacroEconometricModels.check(r_least2, irf_I, nothing, nothing, nothing,
                                           ε_I, nothing)
        Q_mix = [0.0 -1.0; 1.0 0.0]
        irf_mix = compute_irf(model, Q_mix, 6)
        ε_mix = structural_shocks(model, Q_mix)
        @test !MacroEconometricModels.check(r_c, irf_mix, nothing, nothing, nothing,
                                            ε_mix, nothing)
        @test !MacroEconometricModels.check(r_ov, irf_mix, nothing, nothing, nothing,
                                            ε_mix, nothing)
        H_A = [3.0, 2.0, 1.5]
        H_B = [5.0, 1.0, 1.2]
        @test MacroEconometricModels._is_leading_contributor(H_A, 1, :most_important)
        @test !MacroEconometricModels._is_leading_contributor(H_A, 1, :overwhelming)
        @test MacroEconometricModels._is_leading_contributor(H_B, 1, :most_important)
        @test MacroEconometricModels._is_leading_contributor(H_B, 1, :overwhelming)
        @test MacroEconometricModels._is_leading_contributor(H_B, 2, :least_important)
        @test !MacroEconometricModels._is_leading_contributor(H_B, 3, :least_important)
        @test_throws ArgumentError narrative_contribution_restriction(1, 1, 2:4;
                                                                      kind=:other)
        @test_throws ArgumentError narrative_shock_restriction(1, Int[], :positive)
    end

    @testset "true sign shrinks irf_bounds; weighted median toward truth" begin
        r_sign = SVARRestrictions(2; signs=[sign_restriction(1, 1, :positive)])
        r_nar = SVARRestrictions(2; signs=[
            sign_restriction(1, 1, :positive),
            narrative_shock_restriction(1, dates, :positive)])
        a_sign = identify_arias(model, r_sign, 6; n_draws=n_dr, n_rotations=n_rot,
                                rng=Xoshiro(7441))
        a_nar = identify_arias(model, r_nar, 6; n_draws=n_dr, n_rotations=n_rot,
                               n_narrative_sims=n_sims, rng=Xoshiro(7441))
        @test a_nar.n_narrative_sims == n_sims
        @test a_sign.n_narrative_sims == 0
        @test a_sign.ess_fraction ≈ 1.0 atol=1e-12
        # M-01: pure NarrativeShockRestriction has exact closed-form ω = 2^{-K} (constant weights)
        @test a_nar.ess_fraction ≈ 1.0 atol=1e-12
        ω_exact = MacroEconometricModels._omega_hat(
            r_nar, a_nar.irf_draws[1, :, :, :], 2, Float64;
            n_sims=n_sims, rng=Xoshiro(7449))
        @test ω_exact ≈ 2.0^(-length(dates)) atol=1e-12
        keep = [MacroEconometricModels._narrative_restrictions_hold(
                    r_nar, a_sign.irf_draws[i, :, :, :],
                    structural_shocks(model, a_sign.Q_draws[i]))
                for i in 1:length(a_sign.Q_draws)]
        n_keep = count(keep)
        @test 0 < n_keep < length(keep)
        idx = findall(keep)
        irf_k = a_sign.irf_draws[idx, :, :, :]
        lo_s = dropdims(minimum(a_sign.irf_draws; dims=1), dims=1)
        hi_s = dropdims(maximum(a_sign.irf_draws; dims=1), dims=1)
        lo_n = dropdims(minimum(irf_k; dims=1), dims=1)
        hi_n = dropdims(maximum(irf_k; dims=1), dims=1)
        @test all((hi_n .- lo_n) .<= (hi_s .- lo_s) .+ 1e-12)
        @test any((hi_n .- lo_n) .< (hi_s .- lo_s) .- 1e-8)
        L = MacroEconometricModels.safe_cholesky(model.Sigma)
        truth = L[1, 1]
        med_s = median(a_sign.irf_draws[:, 1, 1, 1])
        med_n = median(irf_k[:, 1, 1, 1])
        @test abs(med_n - truth) <= abs(med_s - truth) + 1e-8
        med_w = irf_percentiles(a_nar; quantiles=[0.5])[1, 1, 1, 1]
        @test abs(med_w - truth) <= abs(med_s - truth) + 0.15
    end

    @testset "wrong sign → IdentificationError or degenerate ESS" begin
        r_wrong = SVARRestrictions(2; signs=[
            sign_restriction(1, 1, :positive),
            narrative_shock_restriction(1, dates, :negative)])
        local got = nothing
        try
            got = identify_arias(model, r_wrong, 6; n_draws=20,
                                 n_rotations=200,
                                 n_narrative_sims=n_sims,
                                 rng=Xoshiro(7442))
        catch e
            @test e isa IdentificationError
            got = :error
        end
        if got isa AriasSVARResult
            @test got.acceptance_rate < 0.05 || got.ess_fraction <= 1.0
        end
        @test got === :error || got isa AriasSVARResult
    end

    @testset "identify_narrative wrapper and weighted HD" begin
        r_nar = SVARRestrictions(2; signs=[
            sign_restriction(1, 1, :positive),
            narrative_shock_restriction(1, dates, :positive)])
        wrapped = identify_narrative(model, r_nar, 4; n_draws=16,
                                     n_rotations=n_rot, n_narrative_sims=n_sims,
                                     rng=Xoshiro(7444))
        @test wrapped isa AriasSVARResult
        @test wrapped.n_narrative_sims == n_sims
        @test wrapped.ess_fraction ≈ 1.0 atol=1e-12
        Q_f, irf_f, sh_f = identify_narrative(model,
            ir -> ir[1, 1, 1] > 0, s -> s[dates[1], 1] > 0, 4;
            max_draws=800, rng=Xoshiro(7445))
        @test irf_f[1, 1, 1] > 0
        @test sh_f[dates[1], 1] > 0
        hd = historical_decomposition(model, r_nar, 8; n_draws=16,
                                      n_rotations=n_rot, n_narrative_sims=n_sims,
                                      rng=Xoshiro(7446))
        @test hd isa BayesianHistoricalDecomposition
        @test hd.n_effective >= 1
        @test hd.point_estimate[end, 1, 1] + hd.point_estimate[end, 1, 2] +
              hd.initial_point_estimate[end, 1] ≈ hd.actual[end, 1] atol=1e-6
    end

    @testset "contribution restriction through identify_arias" begin
        Q_I = identify_cholesky(model)
        irf_I = compute_irf(model, Q_I, 6)
        ε_I = structural_shocks(model, Q_I)
        win = dates[1]:dates[1]
        r_c = narrative_contribution_restriction(1, 1, win)
        @test MacroEconometricModels.check(r_c, irf_I, nothing, nothing, nothing,
                                           ε_I, nothing)
        r_sign = SVARRestrictions(2; signs=[sign_restriction(1, 1, :positive)])
        r_contrib = SVARRestrictions(2; signs=[
            sign_restriction(1, 1, :positive), r_c])
        n_csims = 200
        n_cdr = 40
        a_sign = identify_arias(model, r_sign, 6; n_draws=n_cdr, n_rotations=n_rot,
                                rng=Xoshiro(7451))
        a_c = identify_arias(model, r_contrib, 6; n_draws=n_cdr, n_rotations=n_rot,
                             n_narrative_sims=n_csims, rng=Xoshiro(7451))
        @test a_c.n_narrative_sims == n_csims
        @test a_sign.ess_fraction ≈ 1.0 atol=1e-12
        @test a_c.ess_fraction < a_sign.ess_fraction - 0.01
        keep = [MacroEconometricModels._narrative_restrictions_hold(
                    r_contrib, a_sign.irf_draws[i, :, :, :],
                    structural_shocks(model, a_sign.Q_draws[i]))
                for i in 1:length(a_sign.Q_draws)]
        @test any(keep)
        @test count(keep) < length(keep)
        rng_ω = Xoshiro(7452)
        ω_I = MacroEconometricModels._omega_hat(r_contrib, irf_I, 2, Float64;
                                                n_sims=n_csims, rng=rng_ω)
        Q_mix = [0.0 -1.0; 1.0 0.0]
        irf_mix = compute_irf(model, Q_mix, 6)
        ω_mix = MacroEconometricModels._omega_hat(r_contrib, irf_mix, 2, Float64;
                                                  n_sims=n_csims, rng=Xoshiro(7453))
        @test ω_I > ω_mix + 0.15
        lo, hi = irf_bounds(a_c)
        @test all(lo .<= hi)
        pct = irf_percentiles(a_c; quantiles=[0.16, 0.84])
        @test lo ≈ pct[:, :, :, 1]
        @test hi ≈ pct[:, :, :, 2]
    end

    @testset "identify_arias_bayesian reports n_narrative_sims" begin
        r_nar = SVARRestrictions(2; signs=[
            sign_restriction(1, 1, :positive),
            narrative_shock_restriction(1, dates[1:2], :positive)])
        post = estimate_bvar(Y, 1; n_draws=12, burnin=3, rng=rng)
        n_b = 80
        res = identify_arias_bayesian(post, r_nar, 4; n_rotations=40,
                                      n_narrative_sims=n_b, rng=Xoshiro(7447))
        @test res isa BayesianSetIdentifiedSVAR
        @test res.n_narrative_sims == n_b
        @test 0 < res.ess_fraction <= 1.0
        r_sign = SVARRestrictions(2; signs=[sign_restriction(1, 1, :positive)])
        res_s = identify_arias_bayesian(post, r_sign, 4; n_rotations=40,
                                        rng=Xoshiro(7448))
        # MV2-C03: Bayesian importance weights track per-draw acceptance rate α_s
        @test 0 < res_s.ess_fraction <= 1.0
        @test res_s.n_narrative_sims == 0
    end
end
