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
import TOML

const _MEM = MacroEconometricModels

@testset "Reproducibility manifest (T246/#345)" begin

    @testset "capture_manifest populates the environment and never throws" begin
        m = capture_manifest()
        @test m isa ReproManifest
        @test m.seed === nothing
        @test m.n_threads == Threads.nthreads()
        @test m.julia_version == string(VERSION)
        @test !isempty(m.package_version)
        @test haskey(m.dependency_versions, "Distributions")
        @test haskey(m.dependency_versions, "StatsAPI")
        @test !isempty(m.timestamp)
        @test m.git_sha isa String              # a sha or "unknown", never an error
        @test m.git_dirty isa Bool
        @test m.os == string(Sys.KERNEL)

        m2 = capture_manifest(; seed=42, settings=Dict{String,Any}("reps" => 100))
        @test m2.seed == 42
        @test m2.settings["reps"] == 100
    end

    @testset "manifest ↔ dict round-trip (serialization bridge)" begin
        m = capture_manifest(; seed=7, settings=Dict{String,Any}("burnin" => 200, "thin" => 2))
        d = _MEM._manifest_to_dict(m)
        @test d["__manifest__"] == true
        m2 = _MEM._manifest_from_dict(d)
        @test m2.seed == m.seed
        @test m2.n_threads == m.n_threads
        @test m2.julia_version == m.julia_version
        @test m2.package_version == m.package_version
        @test m2.git_sha == m.git_sha
        @test m2.settings["burnin"] == 200
        @test m2.dependency_versions == m.dependency_versions
        @test _MEM._manifest_to_dict(nothing) === nothing
        @test _MEM._manifest_from_dict(nothing) === nothing
    end

    @testset "BVAR posterior carries a manifest and reproduces bit-for-bit" begin
        Y = randn(Xoshiro(1), 80, 2)
        post = estimate_bvar(Y, 2; n_draws=100, seed=20260717)
        @test post.manifest isa ReproManifest
        @test post.manifest.seed == 20260717

        rep = reproduce(post)
        @test rep isa ReproReport
        @test rep.matched === true
        @test occursin("matched", rep.note)

        # same seed ⇒ identical draws; different seed ⇒ different draws
        post_same = estimate_bvar(Y, 2; n_draws=100, seed=20260717)
        @test post.B_draws == post_same.B_draws
        @test post.Sigma_draws == post_same.Sigma_draws
        post_diff = estimate_bvar(Y, 2; n_draws=100, seed=999)
        @test post.B_draws != post_diff.B_draws
    end

    @testset "BVAR gibbs sampler reproduces (burnin/thin recorded)" begin
        Y = randn(Xoshiro(5), 70, 2)
        post = estimate_bvar(Y, 2; n_draws=60, sampler=:gibbs, thin=2, seed=314)
        @test post.manifest.settings["thin"] == 2
        @test post.manifest.settings["burnin"] == 200   # gibbs default recorded
        @test reproduce(post).matched === true
    end

    @testset "BVAR without a seed: manifest present, reproduction declines" begin
        Y = randn(Xoshiro(2), 80, 2)
        post = estimate_bvar(Y, 2; n_draws=50)          # no seed
        @test post.manifest isa ReproManifest
        @test post.manifest.seed === nothing
        rep = reproduce(post)
        @test rep.matched === missing
        @test occursin("no recorded seed", rep.note)
    end

    @testset "bootstrap IRF carries a manifest and reproduces via reproduce(ir, model)" begin
        Y = randn(Xoshiro(3), 100, 2)
        model = estimate_var(Y, 2)
        ir = irf(model, 10; ci_method=:bootstrap, n_boot=80, seed=123)
        @test ir.manifest isa ReproManifest
        @test ir.manifest.seed == 123
        @test ir.manifest.settings["n_boot"] == 80
        @test ir.manifest.settings["method"] == "cholesky"

        rep = reproduce(ir, model)
        @test rep.matched === true

        # single-arg form asks for the source model rather than throwing
        rep1 = reproduce(ir)
        @test rep1.matched === missing
        @test occursin("source model", rep1.note)

        # a deterministic (no-CI) IRF has no manifest
        ir_none = irf(model, 10)
        @test ir_none.manifest === nothing
    end

    @testset "thread-count caveat wording in the report note" begin
        # A fabricated manifest whose thread count differs from the current one
        # exercises both caveat branches deterministically.
        m = _MEM.ReproManifest(1, "Xoshiro", Threads.nthreads() + 1, "OpenBLAS", 1,
                               "v", "p", Dict{String,String}(), "os", "mach", "ts",
                               "sha", false, nothing, nothing, Dict{String,Any}())
        matched = _MEM._finalize_repro([_MEM.ReproFieldDiff("x", true, 0.0)], m)
        @test matched.matched === true
        @test occursin("thread-count-invariant", matched.note)

        mismatched = _MEM._finalize_repro([_MEM.ReproFieldDiff("x", false, 1.0)], m)
        @test mismatched.matched === false
        @test occursin("thread count changed", mismatched.note)
    end

    @testset "generic reproduce fallback for unsupported types" begin
        rep = reproduce(42)
        @test rep.matched === missing
        @test occursin("not implemented", rep.note)
    end

    @testset "reproducibility footer is opt-in (#521)" begin
        Y = randn(Xoshiro(4), 80, 2)
        post = estimate_bvar(Y, 2; n_draws=50, seed=5)
        model = estimate_var(Y, 2)
        boot = irf(model, 10; ci_method=:bootstrap, n_boot=20, seed=5)

        # Off by default, so no git revision is baked into built docs or any
        # other durable artifact that captures `show`/`report` output.
        for obj in (post, boot)
            @test !occursin("Reproducibility:", sprint(show, obj))
        end

        # Opt in via the IOContext key or the `report` keyword.
        s = sprint(io -> show(IOContext(io, :repro => true), post))
        @test occursin("Reproducibility:", s)
        @test occursin("seed=5", s)

        s_irf = sprint(io -> show(IOContext(io, :repro => true), boot))
        @test occursin("Reproducibility:", s_irf)
        @test occursin("seed=5", s_irf)

        # `report` plumbs the keyword into that same IOContext key (guard redirect_stdout on threaded Windows).
        if !Sys.iswindows() || Threads.nthreads() == 1
            @test (redirect_stdout(devnull) do; report(post; repro=true) end; true)
            @test (redirect_stdout(devnull) do; report(boot; repro=true) end; true)
            @test (redirect_stdout(devnull) do; report(post) end; true)
            @test (redirect_stdout(devnull) do; report(boot) end; true)
        end

        post_ns = estimate_bvar(Y, 2; n_draws=50)
        s_ns = sprint(io -> show(IOContext(io, :repro => true), post_ns))
        @test occursin("seed=unset", s_ns)

        # A manifest-free result never emits the footer, opt-in or not.
        plain = irf(model, 10)
        @test plain.manifest === nothing
        @test !occursin("Reproducibility:",
                        sprint(io -> show(IOContext(io, :repro => true), plain)))
    end

    @testset "ReproManifest display gates only the git line (#521)" begin
        Y = randn(Xoshiro(4), 80, 2)
        post = estimate_bvar(Y, 2; n_draws=50, seed=5)
        m = post.manifest

        # Shown by default — asking for the manifest is asking for provenance.
        full = sprint(show, m)
        @test occursin("ReproManifest", full)
        @test occursin("git", full)
        @test occursin(m.git_sha, full)

        # `:repro => false` drops it, leaving every stable field in place.
        masked = sprint(io -> show(IOContext(io, :repro => false), m))
        @test occursin("ReproManifest", masked)
        @test !occursin(m.git_sha, masked)
        @test !occursin("(dirty)", masked)
        for field in ("seed", "threads", "julia", "package", "os / machine", "captured")
            @test occursin(field, masked)
        end

        # The revision is suppressed from the display only, never from the data.
        @test m.git_sha isa AbstractString

        @test occursin("ReproReport", sprint(show, reproduce(post)))
    end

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
end

# =============================================================================
# RSER-13 / #786 — seed=/manifest/reproduce for rng-only estimators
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

@testset "RSER-13 seed=/manifest/reproduce (#786)" begin

    @testset "listed result types carry a trailing manifest field" begin
        types = (SVModel{Float64}, TVPVARPosterior{Float64}, MFVARPosterior{Float64},
                 BayesianFAVARPosterior{Float64}, StructuralDFM{Float64}, PVARModel{Float64},
                 SMMModel{Float64}, QuantileRegModel{Float64}, RobustRegModel{Float64},
                 ThresholdModel{Float64}, STARModel{Float64}, MSForecast{Float64},
                 STARForecast{Float64}, ThresholdForecast{Float64},
                 WildClusterBootstrap{Float64}, DIDResult{Float64}, StructuralLP{Float64},
                 ConditionalForecast{Float64}, BayesianHistoricalDecomposition{Float64},
                 OPPResult{Float64}, OPPSequence{Float64}, PolicyCausalEffects{Float64},
                 PolicyForecast{Float64}, SpanningDiagnostic{Float64},
                 ModelBankMember{Float64}, NARDLMultipliers{Float64},
                 HansenLinearityTest{Float64})
        for Tw in types
            @test :manifest in fieldnames(Tw)
            @test fieldnames(Tw)[end] === :manifest
        end
        # Identification helpers do not grow a manifest field (SID-19 coordination).
        @test !(:manifest in fieldnames(SignIdentifiedSet{Float64}))
        @test !(:manifest in fieldnames(UhligSVARResult{Float64}))
        @test !(:manifest in fieldnames(AriasSVARResult{Float64}))
        @test !(:manifest in fieldnames(ICASVARResult{Float64}))
    end

    @testset "seed= identity; rng= still works (identification helpers)" begin
        Q1 = generate_Q(3; seed=17)
        Q2 = generate_Q(3; seed=17)
        @test Q1 == Q2
        Q3 = generate_Q(3; seed=18)
        @test Q1 != Q3
        Qr = generate_Q(3; rng=Xoshiro(17))
        @test Qr isa Matrix
        # seed wins when both are passed
        @test generate_Q(3; rng=Xoshiro(99), seed=17) == Q1
    end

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

    @testset "two-arg reproduce(ir, model) is unchanged" begin
        Y = randn(Xoshiro(3), 80, 2)
        model = estimate_var(Y, 2)
        ir = irf(model, 8; ci_method=:bootstrap, n_boot=40, seed=123)
        @test reproduce(ir, model).matched === true
        @test reproduce(ir).matched === missing
    end

    @testset "RPT-05 ReproManifest & ReproReport tri-backend display (#975)" begin
        Y = randn(Xoshiro(11), 80, 2)
        post = estimate_bvar(Y, 2; n_draws=40, seed=99)
        m = post.manifest
        rep_ok = reproduce(post)
        m_diff = _MEM.ReproManifest(1, "Xoshiro", Threads.nthreads() + 1, "OpenBLAS", 1,
                                    "1.11.0", "2.0.0", Dict{String,String}(), "os", "mach",
                                    "ts", "sha", false, nothing, nothing, Dict{String,Any}())
        rep_fail = _MEM._finalize_repro([_MEM.ReproFieldDiff("B_draws", false, 0.12345678901234)], m_diff)

        for obj in (m, rep_ok, rep_fail), be in (:text, :latex, :html)
            s = with_display_backend(be) do
                sprint(show, obj)
            end
            @test !isempty(strip(s))
            @test !occursin("═", s)
            @test !occursin(r"\b(?:true|false)\b", s)
            @test !occursin(r"\.\d{8,}", s)
            be === :latex && @test occursin("\\begin{tabular}", s)
            be === :html && @test occursin("<table", s)
        end
    end
end

# =============================================================================
# INFRA-02 (#1009) — Reproducibility v2 provenance engine
# =============================================================================

@testset "INFRA-02: Reproducibility v2 provenance engine (#1009)" begin

    @testset "v2 ReproManifest schema, auto-discovered deps & primitive-only settings" begin
        rng = Xoshiro(1009)
        Y = randn(rng, 40, 2)
        m = capture_manifest(; seed=42, data=Y, spec=(p=2, trend=:const),
                             settings=Dict{String,Any}("reps" => 10, "tags" => ["a", "b"]))
        @test m.seed == 42
        @test m.rng_type == "Xoshiro"
        @test !isempty(m.blas_config)
        @test m.blas_threads >= 1
        @test m.data_sha256 isa String && length(m.data_sha256) == 64
        @test m.spec_sha256 isa String && length(m.spec_sha256) == 64
        # Auto-discovered active [deps]
        for pkg in ("Distributions", "StatsAPI", "JLD2", "MadNLPCore", "SuiteSparse", "NLopt")
            @test haskey(m.dependency_versions, pkg)
        end

        # rng_type captured when seed=nothing and rng is passed
        m_mt = capture_manifest(; rng=MersenneTwister(1))
        @test m_mt.seed === nothing
        @test m_mt.rng_type == "MersenneTwister"

        # Primitive-only guard rejects matrices, oversized vectors, containers & model structs
        @test_throws ArgumentError capture_manifest(; settings=Dict{String,Any}("X" => randn(rng, 5, 2)))
        @test_throws ArgumentError capture_manifest(; settings=Dict{String,Any}("v" => zeros(300)))
        pd = _rser13_did_panel(; seed=7)
        @test_throws ArgumentError capture_manifest(; settings=Dict{String,Any}("pd" => pd))
        vm = estimate_var(Y, 1)
        @test_throws ArgumentError capture_manifest(; settings=Dict{String,Any}("m" => vm))
    end

    @testset "manifest, has_manifest, export_manifest, diff_manifests, repro_script" begin
        rng = Xoshiro(1010)
        Y = randn(rng, 60, 2)
        post1 = estimate_bvar(Y, 1; n_draws=20, seed=11)
        post2 = estimate_bvar(Y, 1; n_draws=20, seed=22)

        @test has_manifest(post1)
        @test manifest(post1) === post1.manifest
        @test manifest(post1.manifest) === post1.manifest
        @test !has_manifest(42)
        @test manifest(42) === nothing

        d_same = diff_manifests(post1, post1)
        @test isempty(d_same)
        d_diff = diff_manifests(post1, post2)
        @test haskey(d_diff, "seed")
        @test d_diff["seed"] == (11, 22)

        mktempdir() do dir
            toml_path = joinpath(dir, "m.toml")
            json_path = joinpath(dir, "m.json")
            @test export_manifest(post1, toml_path) == toml_path
            @test export_manifest(post1, json_path) == json_path
            parsed_toml = TOML.parsefile(toml_path)
            @test parsed_toml["seed"] == 11
            @test parsed_toml["rng_type"] == "Xoshiro"
            @test haskey(parsed_toml, "data_sha256")
            json_txt = read(json_path, String)
            @test startswith(strip(json_txt), "{") && endswith(strip(json_txt), "}")
            @test occursin("\"seed\": 11", json_txt)
            @test occursin("\"rng_type\": \"Xoshiro\"", json_txt)
            @test_throws ArgumentError export_manifest(42, toml_path)
            @test_throws ArgumentError export_manifest(post1, toml_path; format=:xml)
        end

        scr = repro_script(post1; path="bvar_out.jld2")
        @test occursin("using MacroEconometricModels", scr)
        @test occursin("load_model(\"bvar_out.jld2\")", scr)
        @test occursin("reproduce(res)", scr)
        @test occursin("seed=11", scr)
        @test_throws ArgumentError repro_script(42)
    end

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

    @testset "Universal report(; repro=true) & symmetric (rng, seed) reflection gates" begin
        M = MacroEconometricModels
        manifest_types = DataType[]
        for n in names(M; all=false)
            v = getfield(M, n)
            ub = v isa UnionAll ? Base.unwrap_unionall(v) : v
            if ub isa DataType && isconcretetype(ub) && hasfield(ub, :manifest)
                push!(manifest_types, ub)
            elseif v isa UnionAll && ub isa DataType && hasfield(ub, :manifest)
                push!(manifest_types, ub)
            end
        end
        unique!(manifest_types)
        @test length(manifest_types) >= 47
        missing_report = Symbol[]
        for T in manifest_types
            ms2 = methods(report, Tuple{IO, T})
            ms1 = methods(report, Tuple{T})
            ok2 = any(m -> :repro in Base.kwarg_decl(m), ms2)
            ok1 = any(m -> :repro in Base.kwarg_decl(m), ms1)
            (ok2 && ok1) || push!(missing_report, nameof(T))
        end
        @test isempty(missing_report)

        # Zero asymmetric keyword (rng, seed) exported functions
        # (positional-AbstractRNG functions like dgp_*(rng) / sample_prior(rng, p) follow Base.rand(rng, ...);
        #  any method accepting keyword `rng` must also accept `seed`, and any method accepting keyword
        #  `seed` must also accept either keyword `rng` or a positional `AbstractRNG`.)
        asym_fns = Symbol[]
        for n in names(M; all=false)
            v = getfield(M, n)
            v isa Function || continue
            n === :capture_manifest && continue
            for m in methods(v)
                kws = Base.kwarg_decl(m)
                any(k -> startswith(string(k), "..."), kws) && continue
                has_kw_r = :rng in kws
                has_kw_s = :seed in kws
                (has_kw_r || has_kw_s) || continue
                sig_params = Base.unwrap_unionall(m.sig).parameters
                pos_rng = any(p -> p isa Type && p <: Random.AbstractRNG, sig_params[2:end])
                if (has_kw_r && !has_kw_s) || (has_kw_s && !(has_kw_r || pos_rng))
                    push!(asym_fns, n)
                    break
                end
            end
        end
        @test isempty(asym_fns)
    end
end

