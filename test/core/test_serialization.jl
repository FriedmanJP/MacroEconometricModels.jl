# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Serial v2 format, schema, integrity, bundle, codec, security & committed v2
# golden-fixture tests (TEST-02, #1019). Per-type round-trip & consumer tests
# live in `test/harness/test_contracts_*.jl` via `contract_serialization_v2`.

using JLD2, SparseArrays

const _MEM = MacroEconometricModels
const _V1_FIXTURE_DIR = joinpath(TEST_ROOT, "fixtures", "serialization", "v1")
const _V2_FIXTURE_DIR = joinpath(TEST_ROOT, "fixtures", "serialization", "v2")

struct _SerDummyDist <: Distribution{Univariate,Continuous} end

_ser_rt_leaf(x) = begin
    enc = _MEM._ser_field(x)
    _MEM._assert_plain_payload(enc)
    _MEM._deser_field(enc)
end

_ser_report_text(x) = applicable(report, IOBuffer(), x) ? sprint(report, x) : sprint(show, x)

_ser_load_and_solve(p) = solve(load_model(p))
_ser_load_and_ss(p) = steady_state(load_model(p))

function _ser_patch_symexpr(container; kind=nothing, val=nothing)
    c = deepcopy(container)
    blocks = c["payload"]["ir"]["blocks"]
    blk = blocks isa AbstractDict ? blocks["data"][1] : blocks[1]
    eqs = blk["equations"]
    eq = eqs isa AbstractDict ? eqs["data"][1] : eqs[1]
    lhs = eq["lhs"]
    kind !== nothing && (lhs["kind"] = kind)
    val !== nothing && (lhs["val"] = val)
    return c
end

@testset "Serial v2 Format, Schema, Codecs, Security & Golden Fixtures" begin

    @testset "1. Registry completeness & 100% contract catalog coverage" begin
        exported_names = String[]
        for n in names(MacroEconometricModels)
            T = getfield(MacroEconometricModels, n)
            T isa Type || continue
            while T isa UnionAll
                T = T.body
            end
            T isa DataType || continue
            isstructtype(T) || continue
            T <: Exception && continue
            startswith(string(n), "_") && continue
            push!(exported_names, string(n))
        end
        for name in exported_names
            in_reg = haskey(_MEM._SERIALIZABLE_TYPES, name)
            in_exc = haskey(_MEM._SERIALIZATION_EXCLUDED, name)
            @test in_reg ⊻ in_exc
        end
        @test !any(contains(v, "pending") for v in values(_MEM._SERIALIZATION_EXCLUDED))
        for (tag, T) in _MEM._SERIALIZABLE_TYPES
            @test tag == string(nameof(T))
            m = which(_MEM._from_serializable, Tuple{Type{T}, AbstractDict, Int})
            @test (m.sig isa UnionAll) || (m.sig isa DataType)
        end
        @test !any(startswith(k, "_X13") for k in keys(_MEM._SERIALIZABLE_TYPES))
        @test !any(startswith(k, "_X13") for k in keys(_MEM._SERIALIZATION_EXCLUDED))

        reg = Set(keys(_MEM._SERIALIZABLE_TYPES))
        cat_names = [e.name for e in all_contract_entries() if e.serial]
        @test length(cat_names) == length(unique(cat_names))
        @test Set(cat_names) == reg
    end

    @testset "2. Format v2 layout, single-copy manifest, note=, compress= & atomic writes" begin
        vm = fixture_var()
        post = fixture_bvar()
        mktempdir() do dir
            p = joinpath(dir, "bvar.jld2")
            @test save_model(post, p; note="v2-layout") == p
            JLD2.jldopen(p, "r") do f
                @test haskey(f, "header") && haskey(f, "payload") && !haskey(f, "container")
                hdr, pay = f["header"], f["payload"]
                @test hdr["format_version"] == SERIALIZATION_FORMAT_VERSION == 2
                @test hdr["type"] == "BVARPosterior"
                @test hdr["note"] == "v2-layout"
                @test hdr["manifest"] isa AbstractDict
                @test !haskey(pay, "manifest")
                @test haskey(hdr, "payload_sha256") && ncodeunits(hdr["payload_sha256"]) == 64
            end
            post2 = load_model(p)
            @test typeof(post2) === typeof(post) && _deep_equal(post2, post)
            @test reproduce(post2).matched === true

            # Container without "note" key defaults note to ""
            oldp = joinpath(dir, "nonote.jld2")
            c_no = _MEM._build_container(vm)
            delete!(c_no, "note")
            _MEM._write_model_container(oldp, c_no)
            @test model_info(oldp)["note"] == ""
            @test _deep_equal(load_model(oldp), vm)

            # compress=true shrinks file size and reloads identically
            Ybig = randn(Xoshiro(772), 350, 4)
            mbig = estimate_var(Ybig, 3)
            p_raw, p_z = joinpath(dir, "raw.jld2"), joinpath(dir, "z.jld2")
            save_model(mbig, p_raw)
            save_model(mbig, p_z; compress=true)
            @test filesize(p_z) < filesize(p_raw)
            @test _deep_equal(load_model(p_z), mbig)

            # Atomic write preserves existing valid file on failed save
            ap = joinpath(dir, "atomic.jld2")
            save_model(vm, ap; note="original-good")
            @test_throws SerializationError save_model(3.14, ap)
            @test_throws SerializationError save_model(Dict("ok" => vm, "bad" => (x -> x + 1)), ap)
            @test model_info(ap)["note"] == "original-good"
            @test _deep_equal(load_model(ap), vm)
        end
    end

    @testset "3. Format-v1 rejection, schema errors, tamper detection & O(1) model_info" begin
        vm = fixture_var()
        v1_path = joinpath(_V1_FIXTURE_DIR, "var_irf.jld2")
        @test isfile(v1_path)
        @test_throws SerializationError load_model(v1_path)

        c = _MEM._build_container(vm)
        bad_ver = copy(c); bad_ver["format_version"] = 999
        err = try; _MEM._reconstruct_from_container(bad_ver); nothing; catch e; e; end
        @test err isa SerializationError && occursin("999", err.msg)
        bad_type = copy(c); bad_type["type"] = "NopeModel"
        @test_throws SerializationError _MEM._reconstruct_from_container(bad_type)
        no_ver = copy(c); delete!(no_ver, "format_version")
        @test_throws SerializationError _MEM._reconstruct_from_container(no_ver)
        @test_throws SerializationError _MEM._build_container(3.14)
        @test_throws SerializationError load_model(joinpath(mktempdir(), "missing.jld2"))
        @test_throws SerializationError model_info(joinpath(mktempdir(), "missing.jld2"))

        # Strict v2 required fields (no v1 missing-key fallbacks)
        c_reg = _MEM._build_container(fixture_reg())
        delete!(c_reg["payload"], "depvar")
        @test_throws SerializationError _MEM._reconstruct_from_container(c_reg)

        yss = cumsum(randn(Xoshiro(23), 60))
        ssm = estimate_statespace(yss, StateSpaceModel(
            reshape([1.0], 1, 1), reshape([0.5], 1, 1),
            reshape([0.7], 1, 1), reshape([0.8], 1, 1); G=reshape([0.3], 1, 1)))
        for req in ("G", "Z")
            cs = _MEM._build_container(ssm)
            delete!(cs["payload"], req)
            @test_throws SerializationError _MEM._reconstruct_from_container(cs)
        end

        rng = Xoshiro(7763)
        dfp = DataFrame(randn(rng, 120, 2), ["y1", "y2"])
        dfp.id = repeat(1:15, inner=8); dfp.time = repeat(1:8, outer=15)
        cpv = _MEM._build_container(estimate_pvar(xtset(dfp, :id, :time), 1; collapse=true))
        delete!(cpv["payload"], "boot_irf")
        @test_throws SerializationError _MEM._reconstruct_from_container(cpv)

        ar1 = @model SerV2ReqAR1 linear=true begin
            @parameters rho=0.7 sig=0.05
            @variables y
            @shocks eps ~ Normal(0, 1)
            @equations begin
                :ar1 => y[t] = rho * y[t - 1] + sig * eps[t]
            end
        end
        bdsge = _MEM._suppress_warnings() do
            Y_mc = simulate(solve(ar1), 25; seed=94820)
            estimate_dsge_bayes(ar1, Y_mc, Dict(:rho => 0.7);
                priors=Dict(:rho => Beta(6, 2)), observables=[:y],
                measurement_error=[0.02], method=:rwmh,
                n_draws=20, burnin=10, n_chains=2, seed=94821)
        end
        @test bdsge.n_chains == 2
        pay_b = _MEM._to_serializable(bdsge)
        delete!(pay_b, "n_chains")
        @test_throws SerializationError _MEM._from_serializable(BayesianDSGE, pay_b, 2)

        # SHA-256 tamper rejection, verify_integrity=false opt-out & O(1) model_info
        mktempdir() do dir
            p = joinpath(dir, "tamper.jld2")
            save_model(vm, p; note="integrity-test")
            hdr, pay = JLD2.jldopen(p, "r") do f
                f["header"], f["payload"]
            end
            pay_bad = deepcopy(pay)
            pay_bad["aic"] = pay_bad["aic"] + 123.45
            JLD2.jldopen(p, "w") do f
                f["header"] = hdr; f["payload"] = pay_bad
            end
            info = model_info(p)
            @test info["type"] == "VARModel" && info["note"] == "integrity-test"
            @test_throws SerializationError load_model(p)
            @test load_model(p; verify_integrity=false).aic ≈ vm.aic + 123.45

            JLD2.jldopen(p, "w") do f
                f["header"] = hdr; f["payload"] = UInt8[0xde, 0xad, 0xbe, 0xef]
            end
            @test model_info(p)["type"] == "VARModel"
            @test_throws SerializationError load_model(p)
        end
    end

    @testset "4. Bundles, selective load_model(path, key) & list_bundle_keys" begin
        vm = fixture_var()
        post = fixture_bvar()
        ir = irf(vm, 4)
        mktempdir() do dir
            bp = joinpath(dir, "bundle.jld2")
            save_model(Dict("var" => vm, "irf" => ir, "bvar" => post), bp; note="sel-test")
            @test list_bundle_keys(bp) == ["bvar", "irf", "var"]
            info = model_info(bp)
            @test info["bundle"] === true && info["note"] == "sel-test" && !haskey(info, "payload")
            @test info["entries"]["var"]["type"] == "VARModel"

            # Corrupt sibling payload on disk — selective load of healthy siblings succeeds
            JLD2.jldopen(bp, "r+") do f
                delete!(f, "entries/bvar/payload")
                f["entries/bvar/payload"] = "corrupted-sibling"
            end
            @test list_bundle_keys(bp) == ["bvar", "irf", "var"]
            @test _deep_equal(load_model(bp, "var"), vm)
            @test _deep_equal(load_model(bp, "irf"), ir)
            @test_throws SerializationError load_model(bp, "bvar")
            @test_throws SerializationError load_model(bp, "nonexistent")
            @test_throws SerializationError load_model(bp)

            # Vector bundle preserves Vector type and numeric index order (J3)
            vp = joinpath(dir, "vec.jld2")
            save_model([vm, ir], vp; compress=true)
            vb = load_model(vp)
            @test vb isa Vector
            @test length(vb) == 2
            @test _deep_equal(vb[1], vm) && _deep_equal(vb[2], ir)
            @test model_info(vp)["bundle_kind"] == "vector"
            @test _deep_equal(load_model(vp, "1"), vm)
            @test _deep_equal(load_model(vp, "2"), ir)

            # 12-element Vector bundle preserves numeric order 1..12 (never lexicographic "1","10",...)
            vp12 = joinpath(dir, "vec12.jld2")
            objs12 = [estimate_var(randn(Xoshiro(750 + i), 60, 2), 1) for i in 1:12]
            save_model(objs12, vp12)
            @test list_bundle_keys(vp12) == string.(1:12)
            vb12 = load_model(vp12)
            @test vb12 isa Vector && length(vb12) == 12
            for i in 1:12
                @test _deep_equal(vb12[i], objs12[i])
            end

            # Special Dict keys "", ".", "..", and "%" / "/" sanitize cleanly in _bundle_slot (J3)
            sp_keys = joinpath(dir, "special_keys.jld2")
            d_spec = Dict("" => vm, "." => ir, ".." => post, "a/b%c" => vm)
            save_model(d_spec, sp_keys)
            loaded_spec = load_model(sp_keys)
            @test loaded_spec isa Dict{String,Any}
            @test Set(keys(loaded_spec)) == Set(keys(d_spec))
            @test _deep_equal(loaded_spec[""], vm)
            @test _deep_equal(loaded_spec["."], ir)
            @test _deep_equal(loaded_spec[".."], post)
            @test _deep_equal(loaded_spec["a/b%c"], vm)
            @test _deep_equal(load_model(sp_keys, ""), vm)
            @test _deep_equal(load_model(sp_keys, "."), ir)
            @test _deep_equal(load_model(sp_keys, ".."), post)

            # Single-object file rejects bundle APIs; bad member fails before writing
            sp = joinpath(dir, "single.jld2")
            save_model(vm, sp)
            @test_throws SerializationError list_bundle_keys(sp)
            @test_throws SerializationError load_model(sp, "var")
            badp = joinpath(dir, "bad_bundle.jld2")
            @test_throws SerializationError save_model(Dict("ok" => vm, "bad" => 3.14), badp)
            @test !isfile(badp)
        end
    end

    @testset "5. Leaf codecs, Distributions, GlobalRef, closures & security" begin
        _Dt, _Di, _SF = _MEM.Dates, _MEM.Distributions, _MEM.SpecialFunctions
        ex = :(a + log(b)^2)
        @test _ser_rt_leaf(ex) == Base.remove_linenums!(ex)
        qn = Expr(:call, :+, QuoteNode(:x), 1)
        @test _ser_rt_leaf(qn) == qn
        nt = (midpoints=(points=:a, max=1.5), n=3)
        @test _ser_rt_leaf(nt) == nt
        pr = :K => identity
        @test _ser_rt_leaf(pr).first === :K
        @test _ser_rt_leaf(1:3) === 1:3
        @test _ser_rt_leaf(1:3:19) === 1:3:19
        @test _ser_rt_leaf(LinRange(0.0, 1.0, 7)) == LinRange(0.0, 1.0, 7)
        @test _ser_rt_leaf(_Dt.Date(2026, 12, 9)) === _Dt.Date(2026, 12, 9)
        @test _ser_rt_leaf(_Dt.DateTime(2026, 12, 9, 3, 15, 0)) === _Dt.DateTime(2026, 12, 9, 3, 15, 0)
        @test _ser_rt_leaf(Set{Symbol}([:a, :b])) == Set{Symbol}([:a, :b])

        # Typed containers, empty typed arrays/dicts, nested tuples & LinearAlgebra wrappers
        d_mat = Dict{Symbol,Matrix{Float64}}(:a => [1.0 2.0; 3.0 4.0])
        @test typeof(_ser_rt_leaf(d_mat)) === Dict{Symbol,Matrix{Float64}} && _ser_rt_leaf(d_mat) == d_mat
        @test typeof(_ser_rt_leaf(Dict{Symbol,Vector{Float32}}())) === Dict{Symbol,Vector{Float32}}
        @test typeof(_ser_rt_leaf(Vector{Float32}())) === Vector{Float32}
        sets = Matrix{Vector{Tuple{Float64,Float64}}}(undef, 2, 1)
        sets[1, 1] = [(1.0, 2.0)]; sets[2, 1] = [(3.0, 4.0), (5.0, 6.0)]
        sets2 = _ser_rt_leaf(sets)
        @test typeof(sets2) === Matrix{Vector{Tuple{Float64,Float64}}} && sets2 == sets

        S = sprand(Xoshiro(759), 8, 8, 0.3)
        S2 = _ser_rt_leaf(S)
        @test S2 isa SparseMatrixCSC && Array(S2) == Array(S)
        A = [2.0 0.5; 0.5 3.0]
        @test _ser_rt_leaf(view(A, 1:2, 1:1)) == collect(view(A, 1:2, 1:1))
        @test _ser_rt_leaf(Symmetric(A)) isa Symmetric
        @test _ser_rt_leaf(Hermitian(A)) isa Hermitian
        @test _ser_rt_leaf(Diagonal([1.0, 2.0])) isa Diagonal
        @test _ser_rt_leaf(A') isa Adjoint
        @test _ser_rt_leaf(transpose(A)) isa Transpose
        @test _MEM._ser_field(lu(randn(Xoshiro(760), 4, 4))) === nothing
        @test _MEM._ser_field(cholesky(Matrix{Float64}(I, 2, 2))) === nothing

        # CRRA callable struct & named function round-trips
        u, _, _ = _MEM._crra_utility(2.0)
        @test _ser_rt_leaf(u).sigma == 2.0
        @test _ser_rt_leaf(_MEM._ks_budget) === _MEM._ks_budget
        @test _ser_rt_leaf(sin) === sin

        # Distributions codec (univariate, truncated, affine, multivariate, matrix, mixture)
        dists = Any[
            NormalMS(0.0, 1.0), GammaMS(1.5, 0.25), BetaMS(0.7, 0.1),
            InvGamma1MS(0.02, 0.05), InvGamma2MS(0.02, 0.05), UniformMS(; mean=0.5, std=0.1),
            InverseGamma(2, 3), truncated(Normal(0, 1), 0, 1), 0.2 + 0.7 * Beta(2, 3),
            LogNormal(0.0, 1.0), Exponential(2.0), TDist(5.0), Cauchy(0.0, 1.0),
            MvNormal([0.5, 0.2], [0.04 0.01; 0.01 0.09]),
            Wishart(5.0, [2.0 0.2; 0.2 1.0]), InverseWishart(6.0, [2.0 0.2; 0.2 1.0]),
            Dirichlet([1.5, 2.5, 3.0]), LKJ(3, 2.0),
            MixtureModel([Normal(-1.0, 0.5), Normal(2.0, 1.0)], [0.3, 0.7]),
        ]
        for dist in dists
            d2 = _ser_rt_leaf(dist)
            @test typeof(d2).name === typeof(dist).name
        end
        @test_throws SerializationError _MEM._ser_field(_SerDummyDist())

        # GlobalRef resolution from non-Main modules
        for gr in (GlobalRef(_Di, :Normal), GlobalRef(_SF, :gamma), GlobalRef(Statistics, :mean))
            exg = Expr(:call, gr, :x)
            @test _ser_rt_leaf(exg).args[1] === gr
        end

        # Strict anonymous-closure rejection across bare lambdas & callable structs
        @test_throws SerializationError _MEM._ser_field(x -> x + 1)
        @test_throws SerializationError _MEM._ser_field(Dict(:f => (x -> 2x)))
        @test_throws SerializationError _MEM._build_container(FunctionConstraint((d, p) -> [1.0], 1, "pledge"))
        @test_throws SerializationError _MEM._ser_field(SimpleBlock(
            x -> [x[1]]; inputs=[:a], outputs=[:b], ss_inputs=Dict(:a => 1.0), name=:firm))
        @test_throws SerializationError _MEM._ser_field(IndividualProblem{Float64}(
            c -> log(max(c, 1e-15)), c -> 1.0 / max(c, 1e-15), m -> 1.0 / max(m, 1e-15), 0.99,
            (a, e, p) -> a + e, [0.0], nothing, 1))
        @test_throws SerializationError _MEM._ser_field(DCEGMProblem(
            ; beta=0.96, R=1.0, utility=(c, d) -> log(c), utility_prime=(c, d) -> 1 / c,
            utility_prime_inv=(m, d) -> 1 / m, income=(d, j) -> 1.0,
            options=[:work], absorbing=[false], asset_grid=[0.0, 1.0],
            income_process=IncomeProcess{Float64}(ones(1, 1), [1.0], [1.0], :income)))

        # Malicious SymExpr payload rejection & same-world-age parallel solve
        nk_econ = fixture_nk_econ()
        c_nk = _MEM._build_container(nk_econ)
        @test_throws SerializationError _MEM._reconstruct_from_container(_ser_patch_symexpr(c_nk; kind=:evil_node))
        for bad_op in (:eval, :ccall, :include, :run)
            @test_throws SerializationError _MEM._reconstruct_from_container(
                _ser_patch_symexpr(c_nk; kind=:call, val=bad_op))
        end
        mktempdir() do dir
            p = joinpath(dir, "nk.jld2")
            save_model(nk_econ, p)
            @test is_determined(_ser_load_and_solve(p))
            @test _ser_load_and_ss(p).values == steady_state(nk_econ).values
            econs = [load_model(p) for _ in 1:2]
            res = Vector{Any}(undef, 2)
            Threads.@threads for i in 1:2
                res[i] = solve(econs[i])
            end
            @test res[1].G1 == res[2].G1 && res[1].impact == res[2].impact
        end

        # Static zero Core.eval & zero Base.invokelatest audit across structural & serial src
        src_root = joinpath(dirname(TEST_ROOT), "src")
        hits = String[]
        for sub in ("structural", joinpath("core", "serial"))
            for (root, _, files) in walkdir(joinpath(src_root, sub))
                for fn in files
                    endswith(fn, ".jl") || continue
                    path = joinpath(root, fn)
                    in_doc = false
                    for (ln, raw) in enumerate(eachline(path))
                        s = strip(raw)
                        if isodd(length(collect(eachmatch(r"\"\"\"", s))))
                            in_doc = !in_doc; continue
                        end
                        (in_doc || startswith(s, "#")) && continue
                        code = split(s, "#"; limit=2)[1]
                        if occursin("Core.eval", code) || occursin("Base.invokelatest", code)
                            push!(hits, "$(relpath(path, src_root)):$ln: $code")
                        end
                    end
                end
            end
        end
        @test isempty(hits)
    end

    @testset "6. All 11 committed v2 golden binary fixtures" begin
        # dsge_rbc & ha_ks
        sol = load_model(joinpath(_V2_FIXTURE_DIR, "dsge_rbc.jld2"))
        @test sol isa DSGESolution && sol.eu == [1, 1]
        @test sol.G1[1, 1] ≈ 0.9652763987036223 atol=1e-8
        @test sol.G1[3, 3] ≈ 0.9 atol=1e-12
        @test solve(sol.spec).G1 ≈ sol.G1 atol=1e-8

        hh = load_model(joinpath(_V2_FIXTURE_DIR, "ha_ks.jld2"))
        @test hh isa HouseholdSystem && hh.model === :huggett && hh.grid.n_points == [20]

        # var_irf bundle
        p_vi = joinpath(_V2_FIXTURE_DIR, "var_irf.jld2")
        @test model_info(p_vi)["bundle"] === true && model_info(p_vi)["note"] == "v2 VAR+IRF"
        b_vi = load_model(p_vi)
        @test b_vi["var"] isa VARModel
        @test b_vi["var"].B[1, 1] ≈ 0.07081226845682394 atol=1e-12
        @test b_vi["irf"] isa ImpulseResponse
        @test b_vi["irf"].values[1, 1, 1] ≈ 0.8799475022032175 atol=1e-12

        # bvar, arima, garch, factor, nowcast_dfm, did_event_study, opp, teststat
        bvar = load_model(joinpath(_V2_FIXTURE_DIR, "bvar.jld2"))
        @test bvar isa BVARPosterior && bvar.manifest.seed == 787
        @test bvar.B_draws[1, 1, 1] ≈ 0.18267924176409844 atol=1e-12

        ar = load_model(joinpath(_V2_FIXTURE_DIR, "arima.jld2"))
        @test ar isa ARIMAModel
        @test ar.phi[1] ≈ 0.6674653302811457 atol=1e-12

        g = load_model(joinpath(_V2_FIXTURE_DIR, "garch.jld2"))
        @test g isa GARCHModel
        @test g.omega ≈ 0.03726517444676602 atol=1e-12

        fm = load_model(joinpath(_V2_FIXTURE_DIR, "factor.jld2"))
        @test fm isa FactorModel && fm.r == 2
        @test fm.loadings[1, 1] ≈ 0.2571180804510769 atol=1e-12

        dfm = load_model(joinpath(_V2_FIXTURE_DIR, "nowcast_dfm.jld2"))
        @test dfm isa NowcastDFM
        @test dfm.C[1, 1] ≈ 0.5361319853159928 atol=1e-12
        @test nowcast(dfm).nowcast ≈ -0.19577163358544722 atol=1e-12

        es = load_model(joinpath(_V2_FIXTURE_DIR, "did_event_study.jld2"))
        @test es isa EventStudyLP
        @test es.B[1][1, 1] ≈ 0.040550268021155765 atol=1e-12

        o = load_model(joinpath(_V2_FIXTURE_DIR, "opp.jld2"))
        @test o isa OPPResult
        @test o.delta[1] ≈ -0.2023713160761598 atol=1e-12

        ts = load_model(joinpath(_V2_FIXTURE_DIR, "teststat.jld2"))
        @test ts["adf"] isa ADFResult
        @test ts["adf"].statistic ≈ -4.713534278830027 atol=1e-12
        @test ts["kpss"] isa KPSSResult
        @test ts["kpss"].statistic ≈ 0.17142972566878253 atol=1e-12
        @test occursin("Dickey-Fuller", _ser_report_text(ts["adf"]))
    end
end
