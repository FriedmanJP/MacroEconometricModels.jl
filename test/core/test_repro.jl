# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using MacroEconometricModels
using Test
using Random
using LinearAlgebra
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
# INFRA-02 (#1009) — Reproducibility v2 provenance engine & reflection gates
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
        pd = PanelData{Float64}(randn(rng, 8, 2), ["y1", "y2"], Quarterly, [1, 1],
                                repeat(1:2, inner=4), repeat(1:4, outer=2),
                                nothing, ["u1", "u2"], 2, 2, 8, true, String[],
                                Dict{String,String}(), Symbol[])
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

        # J2: source-dependent types emit valid 2-arg reproduce(res, source) templates
        vm_s = estimate_var(Y, 1)
        ir_s = irf(vm_s, 4; ci_method=:bootstrap, n_boot=10, seed=13)
        scr_ir = repro_script(ir_s; path="irf_out.jld2")
        @test occursin("reproduce(res, model)", scr_ir)
        @test !occursin("reproduce(res)\n", scr_ir)

        ic_s = select_qfm_factors(randn(rng, 40, 8), 2, 0.5; n_starts=1, max_iter=20, seed=14)
        scr_ic = repro_script(ic_s; path="qfm_ic.jld2")
        @test occursin("reproduce(res, X)", scr_ic)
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

    @testset "Relocated provenance fallbacks & LBT BLAS config (#1185)" begin
        expected_ver = String(TOML.parsefile(joinpath(dirname(TEST_ROOT), "Project.toml"))["version"])
        @test !isempty(_MEM._REPRO_COMPILED_PKG_VERSION)
        @test _MEM._REPRO_COMPILED_PKG_VERSION == expected_ver
        @test _MEM._REPRO_COMPILED_PKG_VERSION != "unknown"
        @test haskey(_MEM._REPRO_COMPILED_DEPS, "Distributions")
        @test haskey(_MEM._REPRO_COMPILED_DEPS, "StatsAPI")
        @test _MEM._REPRO_COMPILED_DEP_VERSIONS["Distributions"] != "unknown"
        @test _MEM._REPRO_COMPILED_DEP_VERSIONS["Distributions"] != "stdlib"
        expected_la = let v = Base.pkgversion(LinearAlgebra)
            v === nothing ? "stdlib" : string(v)
        end
        @test _MEM._REPRO_COMPILED_DEP_VERSIONS["LinearAlgebra"] == expected_la

        # Runtime pkgversion unavailable (relocated binary) falls back to compiled constant
        @test _MEM._repro_package_version(; runtime_ver=nothing) == expected_ver
        @test _MEM._repro_package_version(; runtime_ver=nothing) != "unknown"
        @test _MEM._repro_package_version(; runtime_ver=nothing, compiled_ver="") == "unknown"

        # LBT BLAS config formatting
        bc = _MEM._repro_blas_config()
        @test !isempty(bc) && bc != "unknown"
        @test !occursin('\n', bc)
        if isdefined(LinearAlgebra.BLAS, :lbt_get_config)
            expected_bc = replace(strip(string(LinearAlgebra.BLAS.lbt_get_config())), r"\s+" => " ")
            @test bc == expected_bc
        end

        # Missing Project.toml / non-git directory simulation
        mktempdir() do empty_dir
            deps_missing = _MEM._repro_dependency_versions(; dir=empty_dir)
            @test !isempty(deps_missing)
            @test deps_missing["Distributions"] == _MEM._REPRO_COMPILED_DEP_VERSIONS["Distributions"]
            @test deps_missing["Distributions"] != "stdlib"
            @test deps_missing["LinearAlgebra"] == expected_la
            @test !isempty(_MEM._repro_dependency_versions(; dir=nothing))

            # Fallback to compile-time captured version when module is unloaded
            deps_unloaded = _MEM._repro_dependency_versions(
                ; dir=empty_dir,
                compiled_deps=Dict("SyntheticPkg" => "00000000-0000-0000-0000-000000000001"),
                compiled_versions=Dict("SyntheticPkg" => "1.2.3"))
            @test deps_unloaded["SyntheticPkg"] == "1.2.3"

            # Git fallback when .git/ is absent
            @test _MEM._compute_git_info(; dir=empty_dir) == _MEM._REPRO_COMPILED_GIT_INFO
            @test _MEM._compute_git_info(; dir=nothing) == _MEM._REPRO_COMPILED_GIT_INFO
            @test _MEM._compute_git_info(; dir=empty_dir, fallback=("unknown", false)) == ("unknown", false)

            # Registry Manifest.toml git-tree-sha1 discovery (UUID-checked)
            fake_tree = "0123456789abcdef0123456789abcdef01234567"
            good_manifest = joinpath(empty_dir, "Manifest_good.toml")
            write(good_manifest, """
            manifest_format = "2.0"
            [[deps.MacroEconometricModels]]
            uuid = "14a6ec33-bcac-448e-845f-2fb6769698f1"
            git-tree-sha1 = "$fake_tree"
            """)
            @test _MEM._compute_git_info(; dir=empty_dir, manifest_paths=[good_manifest],
                                         fallback=("unknown", false)) == ("tree:" * fake_tree, false)

            bad_manifest = joinpath(empty_dir, "Manifest_bad.toml")
            write(bad_manifest, """
            manifest_format = "2.0"
            [[deps.MacroEconometricModels]]
            uuid = "99999999-9999-9999-9999-999999999999"
            git-tree-sha1 = "$fake_tree"
            """)
            @test _MEM._compute_git_info(; dir=empty_dir, manifest_paths=[bad_manifest],
                                         fallback=("unknown", false)) == ("unknown", false)

            # Package slug fallback for registry directory layout
            slug_dir = joinpath(empty_dir, "packages", "MacroEconometricModels", "AbCdE")
            mkpath(slug_dir)
            @test _MEM._compute_git_info(; dir=slug_dir, manifest_paths=String[],
                                         fallback=("unknown", false)) == ("slug:AbCdE", false)
        end

        # Serialized container headers record non-"unknown" package_version
        let rng = Xoshiro(1185)
            vm = estimate_var(randn(rng, 40, 2), 1)
            @test _MEM._build_container(vm)["package_version"] == expected_ver
        end
    end
end
