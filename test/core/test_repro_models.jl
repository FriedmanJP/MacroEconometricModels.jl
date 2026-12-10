# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using MacroEconometricModels
using Test
using Random
using LinearAlgebra
using Distributions

const _MEM = MacroEconometricModels

# =============================================================================
# Helpers for RSER-13 panel/PVAR fixtures
# =============================================================================

function _rser13_did_panel(; n_units=12, n_periods=10, seed=42)
    rng = Xoshiro(seed)
    n_cohorts = 2
    units_per = n_units ÷ (n_cohorts + 1)
    treat_times = zeros(Int, n_units)
    for c in 1:n_cohorts
        for u in ((c - 1) * units_per + 1):(c * units_per)
            treat_times[u] = 4 + 2 * (c - 1)
        end
    end
    N_obs = n_units * n_periods
    data = Matrix{Float64}(undef, N_obs, 2)
    group_id = Vector{Int}(undef, N_obs)
    time_id = Vector{Int}(undef, N_obs)
    row = 1
    for i in 1:n_units
        a = randn(rng)
        for t in 1:n_periods
            te = (treat_times[i] > 0 && t >= treat_times[i]) ? 1.5 : 0.0
            data[row, 1] = a + 0.1 * t + te + 0.4 * randn(rng)
            data[row, 2] = Float64(treat_times[i])
            group_id[row] = i
            time_id[row] = t
            row += 1
        end
    end
    PanelData{Float64}(data, ["outcome", "treat_time"], Quarterly, [1, 1],
                       group_id, time_id, nothing, ["u$i" for i in 1:n_units],
                       n_units, 2, N_obs, true, String[], Dict{String,String}(), Symbol[])
end

function _rser13_pvar(; N=8, T_total=14, m=2, seed=11)
    rng = Xoshiro(seed)
    data_mat = zeros(N * T_total, m)
    for i in 1:N
        mu = randn(rng, m)
        off = (i - 1) * T_total
        data_mat[off + 1, :] = mu + 0.1 * randn(rng, m)
        for t in 2:T_total
            data_mat[off + t, :] = mu + 0.3 * data_mat[off + t - 1, :] + 0.1 * randn(rng, m)
        end
    end
    pd = PanelData{Float64}(data_mat, ["y1", "y2"], Quarterly, [1, 1],
                            repeat(1:N, inner=T_total), repeat(1:T_total, outer=N),
                            nothing, ["g$i" for i in 1:N],
                            N, 2, N * T_total, true, ["pvar test panel"], Dict{String,String}(), Symbol[])
    estimate_pvar_feols(pd, 1; dependent_vars=["y1", "y2"])
end

# =============================================================================
# DSER-11 — Bayesian DSGE seed=/manifest/reproduce
# =============================================================================

@testset "DSER-11 Bayesian DSGE seed=/manifest/reproduce" begin
    spec = @model ReproTestAR1 begin
        @parameters ρ = 0.9 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    sol = solve(spec)
    @test simulate(sol, 20; seed=3) == simulate(sol, 20; seed=3)
    @test simulate(sol, 20; seed=3) != simulate(sol, 20; seed=4)
    rng_path = simulate(sol, 20; rng=Xoshiro(9))
    @test simulate(sol, 20; rng=Xoshiro(9)) == rng_path

    spec_ss = compute_steady_state(spec)
    psol = perturbation_solver(spec_ss; order=2)
    @test simulate(psol, 16; seed=5) == simulate(psol, 16; seed=5)

    data = simulate(sol, 40; seed=1)
    priors = Dict(:ρ => Beta(2, 2))
    b = _MEM._suppress_warnings() do
        estimate_dsge_bayes(spec, data, [0.5];
            priors=priors, method=:smc, observables=[:y],
            n_draws=20, n_mh_steps=1, ess_target=0.5,
            measurement_error=[0.01], seed=7)
    end
    @test b.manifest isa ReproManifest
    @test b.manifest.seed == 7
    @test b.manifest.settings["method"] == "smc"
    @test b.manifest.settings["n_draws"] == 20
    c = _MEM._build_container(b)
    @test c["manifest"] isa AbstractDict
    @test c["manifest"]["seed"] == 7
    b2 = _MEM._reconstruct_from_container(c)
    @test b2.manifest.seed == 7
    @test b2.manifest.settings["n_draws"] == 20
    rep = reproduce(b2)
    @test rep isa ReproReport
    @test rep.matched === true

    pp1 = posterior_predictive(b, 8; n_periods=10, seed=2)
    pp2 = posterior_predictive(b, 8; n_periods=10, seed=2)
    @test pp1 == pp2
    bsim = simulate(b, 12; n_draws=5, seed=11)
    @test bsim isa BayesianDSGESimulation
    @test bsim.manifest isa ReproManifest
    @test bsim.manifest.seed == 11
end

# =============================================================================
# RSER-13 / #786 — seed=/manifest/reproduce for rng-only estimators
# =============================================================================

@testset "RSER-13 seed=/manifest/reproduce (#786)" begin

    @testset "estimate_sv: seed, manifest, reproduce, round-trip" begin
        y = randn(Xoshiro(3), 40)
        m = estimate_sv(y; n_draws=12, burnin=6, seed=20260717)
        @test m.manifest isa ReproManifest
        @test m.manifest.seed == 20260717
        @test estimate_sv(y; n_draws=12, burnin=6, seed=20260717).h_draws == m.h_draws
        @test estimate_sv(y; n_draws=12, burnin=6, seed=9).h_draws != m.h_draws
        @test reproduce(m).matched === true
        m2 = _MEM._reconstruct_from_container(_MEM._build_container(m))
        @test m2.manifest.seed == 20260717
        @test reproduce(m2).matched === true
        m_ns = estimate_sv(y; n_draws=8, burnin=4)
        @test m_ns.manifest isa ReproManifest
        @test m_ns.manifest.seed === nothing
        @test reproduce(m_ns).matched === missing
        # rng= still works
        @test estimate_sv(y; n_draws=8, burnin=4, rng=Xoshiro(1)) isa SVModel
    end

    @testset "estimate_tvpvar: seed, manifest, reproduce, round-trip" begin
        Y = randn(Xoshiro(4), 40, 2)
        post = estimate_tvpvar(Y, 1; tvp=true, sv=true, n_draws=6, burnin=6,
                               n_train=8, seed=314)
        @test post.manifest isa ReproManifest
        @test post.manifest.seed == 314
        @test reproduce(post).matched === true
        post2 = _MEM._reconstruct_from_container(_MEM._build_container(post))
        @test reproduce(post2).matched === true
        @test estimate_tvpvar(Y, 1; n_draws=6, burnin=6, n_train=8,
                              rng=Xoshiro(1)) isa TVPVARPosterior
    end

    @testset "PVAR bootstrap irf: seed, manifest, reproduce, round-trip" begin
        model = _rser13_pvar()
        ir1 = irf(model, 3; ci_method=:bootstrap, n_boot=6, seed=42)
        @test ir1.manifest isa ReproManifest
        @test ir1.manifest.seed == 42
        @test ir1._draws isa Array
        ir2 = irf(model, 3; ci_method=:bootstrap, n_boot=6, seed=42)
        @test ir1._draws == ir2._draws
        @test reproduce(ir1, model).matched === true
        ir_loaded = _MEM._reconstruct_from_container(_MEM._build_container(ir1))
        @test reproduce(ir_loaded, model).matched === true
        @test irf(model, 3; ci_method=:bootstrap, n_boot=4,
                  rng=Xoshiro(1))._draws isa Array
        # Legacy PVARModel with stored boot_draws + manifest also reproduces via _pvar_bootstrap_irf
        boot = _MEM._pvar_bootstrap_irf(model, 3; n_boot=6, seed=42)
        @test reproduce(boot.model).matched === true
        loaded = _MEM._reconstruct_from_container(_MEM._build_container(boot.model))
        @test reproduce(loaded).matched === true
    end

    @testset "PVARModel v2 payload requires boot_* and manifest keys" begin
        @test SERIALIZATION_FORMAT_VERSION == 2
        model = _rser13_pvar()
        c = _MEM._build_container(model)
        @test c["format_version"] == 2
        payload = c["payload"]
        for k in ("boot_irf", "boot_lower", "boot_upper", "boot_draws")
            @test haskey(payload, k)
        end
        # INFRA-01 (#1008): manifest stored once in header, never duplicated in payload
        @test haskey(c, "manifest")
        @test !haskey(payload, "manifest")
        delete!(payload, "boot_irf")
        @test_throws _MEM.SerializationError _MEM._reconstruct_from_container(c)
    end

    @testset "estimate_structural_dfm: seed, manifest on both methods" begin
        X = randn(Xoshiro(1), 80, 8)
        sdfm = estimate_structural_dfm(X, 2; r=2, p=1, H=4, seed=1)
        @test sdfm.manifest isa ReproManifest
        @test sdfm.manifest.seed == 1
        @test sdfm.manifest.settings["method"] == "fglr"
        sdfm_h = estimate_structural_dfm(X, 2; r=2, p=1, H=4, method=:fhlz, n_perm=5, seed=7)
        @test sdfm_h.manifest isa ReproManifest
        @test sdfm_h.manifest.seed == 7
        @test sdfm_h.manifest.settings["method"] == "fhlz"
        @test_throws ArgumentError estimate_structural_dfm(X, 2; r=2, p=1, H=4, method=:gdfm_var)
        gdfm = estimate_gdfm(X, 2)
        sdfm2 = estimate_structural_dfm(gdfm; r=2, p=1, H=4, seed=3)
        @test sdfm2.manifest.seed == 3
        sdfm_ns = estimate_structural_dfm(X, 2; r=2, p=1, H=4)
        @test sdfm_ns.manifest isa ReproManifest
        @test sdfm_ns.manifest.seed === nothing
    end

    @testset "estimate_did bootstrap SEs: seed, manifest, reproduce, round-trip" begin
        pd = _rser13_did_panel()
        r = estimate_did(pd, :outcome, :treat_time; method=:did_multiplegt,
                         leads=1, horizon=2, n_boot=8, seed=1234)
        @test r.manifest isa ReproManifest
        @test r.manifest.seed == 1234
        r_same = estimate_did(pd, :outcome, :treat_time; method=:did_multiplegt,
                              leads=1, horizon=2, n_boot=8, seed=1234)
        @test r.att == r_same.att
        @test r.se == r_same.se
        @test !haskey(r.manifest.settings, "data")
        @test r.manifest.data_sha256 isa String
        @test reproduce(r).matched === missing
        @test reproduce(r, pd).matched === true
        r2 = _MEM._reconstruct_from_container(_MEM._build_container(r))
        @test reproduce(r2, pd).matched === true
        pd_bad = _rser13_did_panel(; seed=99)
        rep_bad = reproduce(r, pd_bad)
        @test rep_bad.matched === false
        @test occursin("SHA-256 mismatch", rep_bad.note)
        @test estimate_did(pd, :outcome, :treat_time; method=:did_multiplegt,
                           leads=1, horizon=2, n_boot=6,
                           rng=Xoshiro(1)) isa DIDResult
    end

    @testset "forecast(::MSRegModel): seed, manifest, reproduce, round-trip" begin
        rng = Xoshiro(510)
        n = 120
        y = zeros(n)
        s = 1
        P = [0.9 0.1; 0.2 0.8]
        mu = (-0.5, 1.0)
        for t in 1:n
            s = rand(rng) < P[s, 1] ? 1 : 2
            y[t] = mu[s] + 0.4 * (t == 1 ? 0.0 : y[t-1]) + 0.3 * randn(rng)
        end
        ms = estimate_ms_ar(y, 1; k_regimes=2)
        fc = forecast(ms, 4; n_sim=30, seed=77)
        @test fc isa MSForecast
        @test fc.manifest isa ReproManifest
        @test fc.manifest.seed == 77
        @test forecast(ms, 4; n_sim=30, seed=77).forecast == fc.forecast
        @test !haskey(fc.manifest.settings, "model")
        @test fc.manifest.data_sha256 isa String
        @test reproduce(fc).matched === missing
        @test reproduce(fc, ms).matched === true
        fc2 = _MEM._reconstruct_from_container(_MEM._build_container(fc))
        @test reproduce(fc2, ms).matched === true
        @test forecast(ms, 3; n_sim=10, rng=Xoshiro(2)) isa MSForecast
    end

    @testset "estimate_opp: seed, manifest, reproduce, round-trip" begin
        H, n_s = 6, 2
        Tx0 = randn(Xoshiro(8), H, n_s)
        v0 = randn(Xoshiro(9), H)
        noises = 0.05 .* randn(Xoshiro(2), 12)
        D = cat((Tx0 .* (1 + e) for e in noises)...; dims=3)
        ce = PolicyCausalEffects(outcomes=[:u], Theta_x=[Tx0], Theta_x_draws=[D])
        d = [hcat((v0 .* (1 + e) for e in noises)...)]
        fc = PolicyForecast{Float64}([:u], [v0], d, H, "t")
        loss = policy_loss([:u], H; lambda=[1.0])
        r = estimate_opp(fc, ce, loss; n_sim=24, seed=5)
        @test r.manifest isa ReproManifest
        @test r.manifest.seed == 5
        @test estimate_opp(fc, ce, loss; n_sim=24, seed=5).delta_draws == r.delta_draws
        @test !haskey(r.manifest.settings, "fc")
        @test !haskey(r.manifest.settings, "ce")
        @test !haskey(r.manifest.settings, "loss")
        @test r.manifest.data_sha256 isa String
        @test reproduce(r).matched === missing
        @test reproduce(r, fc, ce, loss).matched === true
        r2 = _MEM._reconstruct_from_container(_MEM._build_container(r))
        @test reproduce(r2, fc, ce, loss).matched === true
        @test estimate_opp(fc, ce, loss; n_sim=16,
                           rng=Xoshiro(3)) isa OPPResult
    end
end

# =============================================================================
# INFRA-02 (#1009) — Model reproduce() round-trips
# =============================================================================

@testset "INFRA-02: Model reproduce() round-trips (#1009)" begin

    @testset "BayesianDSGE multi-chain + BayesianDSGESimulation + DSGEVARPosterior reproduce()" begin
        spec = @model Infra02AR1 begin
            @parameters ρ = 0.85 σ = 0.02
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
            @steady_state begin
                y = 0.0
            end
        end
        sol = solve(spec)
        data = simulate(sol, 40; seed=101)
        priors = Dict(:ρ => Beta(2, 2))
        b_mc = _MEM._suppress_warnings() do
            estimate_dsge_bayes(spec, data, [0.5];
                priors=priors, method=:rwmh, observables=[:y],
                n_draws=24, burnin=6, n_chains=2,
                measurement_error=[0.01], seed=19)
        end
        @test b_mc.n_chains == 2
        @test reproduce(b_mc).matched === true

        bsim = simulate(b_mc, 10; n_draws=6, seed=23)
        @test reproduce(bsim).matched === missing
        @test reproduce(bsim, b_mc).matched === true

        # DSGEVARPosterior (now delegated to shared NIW engine — bit-for-bit!)
        Y_dv = hcat(vec(data), vec(data) .+ 0.05 .* randn(Xoshiro(77), length(data)))
        spec2 = @model Infra02DV begin
            @parameters ρ1 = 0.7 ρ2 = 0.6 σ1 = 0.02 σ2 = 0.02
            @variables y1 y2
            @shocks ε1 ε2
            @equations begin
                y1[t] = ρ1 * y1[t-1] + σ1 * ε1[t]
                y2[t] = ρ2 * y2[t-1] + 0.2 * y1[t-1] + σ2 * ε2[t]
            end
            @steady_state begin
                y1 = 0.0
                y2 = 0.0
            end
        end
        sol2 = solve(spec2)
        dv_post = estimate_dsge_var(sol2, Y_dv, 1; lambda=2.0, n_draws=25,
                                    observables=[:y1, :y2], seed=55)
        @test reproduce(dv_post).matched === true
    end

    @testset "All 12 previously-stubbed types + nonlinear source types reproduce bit-for-bit" begin
        rng = Xoshiro(2026)

        # 1. QuantileRegModel
        Xq = hcat(ones(60), randn(rng, 60, 2))
        yq = Xq * [1.0, 0.5, -0.3] + 0.4 .* randn(rng, 60)
        qreg = estimate_qreg(yq, Xq, [0.25, 0.5, 0.75]; cov_type=:bootstrap, n_boot=15, seed=101)
        @test reproduce(qreg).matched === true

        # 2. RobustRegModel
        rob = estimate_robust(yq, Xq; method=:mm, psi=:bisquare, n_resample=30, seed=102)
        @test reproduce(rob).matched === true

        # 3. ThresholdModel + ThresholdForecast + HansenLinearityTest
        y_nl = zeros(80)
        for t in 2:80
            y_nl[t] = (y_nl[t-1] <= 0.0 ? 0.6 : -0.4) * y_nl[t-1] + 0.5 * randn(rng)
        end
        setar = estimate_setar(y_nl, 1; d=1, n_boot=20, seed=103)
        @test reproduce(setar).matched === true
        tfc = forecast(setar, 3; n_sim=20, seed=104)
        @test !haskey(tfc.manifest.settings, "model")
        @test reproduce(tfc).matched === missing
        @test reproduce(tfc, setar).matched === true
        hlt = test_hansen_linearity(setar.y, setar.X, setar.q; n_boot=20, seed=105)
        @test !haskey(hlt.manifest.settings, "y")
        @test reproduce(hlt).matched === missing
        @test reproduce(hlt, setar.y, setar.X, setar.q).matched === true
        @test reproduce(hlt, setar.y .+ 1.0, setar.X, setar.q).matched === false

        # 4. STARModel + STARForecast
        star = _MEM._suppress_warnings() do
            estimate_star(y_nl, 1; type=:lstr1, n_gamma=5, n_c=5, max_iter=50)
        end
        @test star.manifest isa ReproManifest
        @test reproduce(star).matched === true
        sfc = forecast(star, 3; n_sim=20, seed=106)
        @test !haskey(sfc.manifest.settings, "model")
        @test reproduce(sfc).matched === missing
        @test reproduce(sfc, star).matched === true

        # 5. BayesianFAVARPosterior
        X_panel = randn(rng, 60, 8)
        Y_key = randn(rng, 60, 1)
        bfavar = estimate_favar(X_panel, Y_key, 2, 1; method=:bayesian,
                                n_draws=12, burnin=6, seed=107)
        @test reproduce(bfavar).matched === true

        # 6. FHLZModel
        fhlz = estimate_gdfm_fhlz(X_panel, 2; p_max=2, n_perm=4, irf_horizon=6, seed=108)
        @test reproduce(fhlz).matched === true

        # 7. CointegratedGDFM
        X_i1 = cumsum(randn(rng, 65, 8); dims=1)
        cgdfm = estimate_gdfm_i1(X_i1, 2; p_max=2, n_perm=4, irf_horizon=6, seed=109)
        @test reproduce(cgdfm).matched === true

        # 8. QuantileFactorModel
        qfm = estimate_qfm(X_panel, 2, 0.5; n_starts=2, max_iter=30, seed=110)
        @test reproduce(qfm).matched === true

        # 9. GrowthAtRiskResult (always attaches manifest, 2-arg + hash mismatch)
        gar_ns = growth_at_risk(X_panel, 1, 1; r=2, taus=[0.10, 0.25, 0.50, 0.75, 0.90], density=:normal)
        @test gar_ns.manifest isa ReproManifest
        @test gar_ns.manifest.seed === nothing
        gar = growth_at_risk(X_panel, 1, 1; r=2, taus=[0.10, 0.25, 0.50, 0.75, 0.90],
                             density=:normal, seed=111)
        @test reproduce(gar).matched === missing
        @test reproduce(gar, X_panel).matched === true
        @test reproduce(gar, X_panel .+ 1.0).matched === false

        # 10. QuantileVARModel
        Y_qv = randn(rng, 70, 2)
        qvar = estimate_qvar(Y_qv, 1, [0.25, 0.5, 0.75]; cov_type=:bootstrap, n_boot=10, seed=112)
        @test reproduce(qvar).matched === true

        # 11. QuantileFAVAR (two-step)
        qfav = estimate_qfavar(X_panel, [1], 1, 1, [0.25, 0.5, 0.75]; method=:two_step, seed=113)
        @test reproduce(qfav).matched === true

        # 12. VBQuantileFAVARPosterior (variational Bayes)
        vbqfav = estimate_qfavar(X_panel, [1], 1, 1, [0.25, 0.5]; method=:vb,
                                 vb_maxiter=15, n_draws=10, seed=114)
        @test reproduce(vbqfav).matched === true
    end
end
