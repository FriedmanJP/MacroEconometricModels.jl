# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# API-01 (#1023) .. API-06 (#1028): Automated method-table, export-surface,
# type-hierarchy, and module-boundary linter enforcing `docs/apirule.md`
# (Universal Laws U1–U5 and all 11 Pillar Constitutions) at zero allowlist.

using Test
using MacroEconometricModels

const _API_MEM = MacroEconometricModels

const _API_TRADEMARK_RE = r"\bStata\b(?!\s+Journal)|\bEViews\b|\bMATLAB\b|\bGretl\b|\bOxMetrics\b|\bSPSS\b|\bMicrofit\b|\bPcGive\b|\bMinitab\b|\bSHAZAM\b|\bLIMDEP\b|\bNLOGIT\b"i

function _api_base_type(t)
    u = Base.unwrap_unionall(t)
    return u isa DataType ? u.name.wrapper : t
end

function _api_repo_root()
    test_root = if @isdefined(TEST_ROOT)
        TEST_ROOT
    else
        d = @__DIR__
        while !isfile(joinpath(d, "runtests.jl")) && dirname(d) != d
            d = dirname(d)
        end
        d
    end
    return dirname(test_root)
end

@testset "API-01 (#1023): docs/apirule.md Method-Table & Export-Surface Lint Gate" begin
    exports = Set(names(_API_MEM; all=false))
    exp_funcs = Symbol[s for s in exports if isdefined(_API_MEM, s) && getfield(_API_MEM, s) isa Function]

    # =========================================================================
    # Gate 1: Strict INFRA-05 Banned Kwargs (0 allowlist)
    # =========================================================================
    @testset "Gate 1: Zero retired INFRA-05 kwargs across all exported functions" begin
        banned_infra05 = Set([
            :maxiter, :ci_type, :quantile_levels, :vcov_type,
            :n_samples, :nreps, :reps, :thresh, :quiet,
            :n_burn, :T_burn, :ci_level, :se,
        ])
        level_allowed = Set([:confint, :coeftable])

        offenders = String[]
        for mod in (_API_MEM, _API_MEM.X13)
            for sym in names(mod; all=false)
                isdefined(mod, sym) || continue
                obj = getfield(mod, sym)
                obj isa Function || continue
                for m in methods(obj)
                    for k in Base.kwarg_decl(m)
                        ks = Symbol(replace(string(k), "..." => ""))
                        if ks in banned_infra05 || (ks === :level && !(sym in level_allowed))
                            push!(offenders, "$(mod).$(sym) ($(m.file):$(m.line)) -> :$(ks)")
                        end
                    end
                end
            end
        end
        @test isempty(offenders)
    end

    # =========================================================================
    # Gate 2: Verb-First Export Naming (U1, bidirectional wave ratchet)
    # =========================================================================
    @testset "Gate 2: Verb-first export naming (U1 ratchet)" begin
        found_test_suffix = Set(s for s in exp_funcs if endswith(string(s), "_test"))
        @test isempty(found_test_suffix)

        found_filter_suffix = Set(s for s in exp_funcs if endswith(string(s), "_filter") && s !== :apply_filter)
        @test isempty(found_filter_suffix)

        bare_filter_candidates = Set([:beveridge_nelson, :baxter_king, :boosted_hp, :ideal_bandpass])
        found_bare_filters = intersect(Set(exp_funcs), bare_filter_candidates)
        @test isempty(found_bare_filters)

        found_xt = Set(s for s in exp_funcs if startswith(string(s), "estimate_xt"))
        @test isempty(found_xt)

        bespoke_candidates = Set([
            :lp_irf, :lp_iv_irf, :smooth_lp_irf, :state_irf, :propensity_irf,
            :pvar_oirf, :pvar_girf, :pvar_irf, :pvar_bootstrap_irf, :qirf,
            :favar_panel_irf, :sdfm_panel_irf, :qfavar_panel_irf,
            :lp_fevd, :pvar_fevd, :pvar_fevd_result, :spectral_fevd,
            :favar_panel_forecast, :qfavar_panel_forecast, :nowcast_gdfm,
        ])
        found_bespoke = intersect(Set(exp_funcs), bespoke_candidates)
        @test isempty(found_bespoke)
    end

    # =========================================================================
    # Gate 3: Extended API-Track Banned Kwargs (U3, bidirectional wave ratchet)
    # =========================================================================
    @testset "Gate 3: Extended API-track banned kwargs (U3 ratchet)" begin
        banned_ext = Set([
            :nperiods, :adflag, :sig_p, :m_freq, :shock_idx, :shock_index,
            :magnitude, :dampen, :relax, :T_periods, :T_path, :n_smc, :mc_reps,
        ])
        found_ext = Set{Tuple{Symbol,Symbol}}()
        for mod in (_API_MEM, _API_MEM.X13)
            for sym in names(mod; all=false)
                isdefined(mod, sym) || continue
                obj = getfield(mod, sym)
                obj isa Function || continue
                for m in methods(obj)
                    for k in Base.kwarg_decl(m)
                        ks = Symbol(replace(string(k), "..." => ""))
                        ks in banned_ext && push!(found_ext, (sym, ks))
                    end
                end
            end
        end
        @test isempty(found_ext)
    end

    # =========================================================================
    # Gate 4: Abstract Type Export & Naming Integrity (U5)
    # =========================================================================
    @testset "Gate 4: Abstract type export & naming integrity (U5)" begin
        unexported_abstract = Set{Symbol}()
        for sym in names(_API_MEM; all=true)
            sym in exports && continue
            startswith(string(sym), "Abstract") || continue
            isdefined(_API_MEM, sym) || continue
            obj = getfield(_API_MEM, sym)
            obj isa Type && isabstracttype(obj) && push!(unexported_abstract, sym)
        end
        @test isempty(unexported_abstract)

        allowed_non_abstract_prefix = Set([:MacroModelError, :DSGEConstraint, :OPPConstraint])
        bad_abs_names = Symbol[]
        for sym in exports
            isdefined(_API_MEM, sym) || continue
            obj = getfield(_API_MEM, sym)
            if obj isa Type && isabstracttype(obj) &&
               !startswith(string(sym), "Abstract") && !(sym in allowed_non_abstract_prefix)
                push!(bad_abs_names, sym)
            end
        end
        @test isempty(bad_abs_names)
    end

    # =========================================================================
    # Gate 5: Strict 1-arg / 2-arg report() Keyword Symmetry (U4 / Pillar 10)
    # =========================================================================
    @testset "Gate 5: 1-arg / 2-arg report() keyword symmetry (strict)" begin
        rep_1 = Dict{Any,Set{Symbol}}()
        rep_2 = Dict{Any,Set{Symbol}}()
        for m in methods(report)
            sig = Base.unwrap_unionall(m.sig)
            ps = sig.parameters
            kws = Set(Symbol(replace(string(k), "..." => "")) for k in Base.kwarg_decl(m))
            if length(ps) == 2
                rep_1[_api_base_type(ps[2])] = kws
            elseif length(ps) == 3 && ps[2] <: IO
                rep_2[_api_base_type(ps[3])] = kws
            end
        end
        asym = String[]
        for (T, k1) in rep_1
            haskey(rep_2, T) || continue
            k2 = rep_2[T]
            (:kwargs in k1 || :kwargs in k2) && continue
            if k1 != k2
                push!(asym, "$T: 1-arg=$(sort(collect(k1))) vs 2-arg=$(sort(collect(k2)))")
            end
        end
        @test isempty(asym)

        # Manifest-bearing structs with report(io, x) must expose repro=...
        missing_repro = String[]
        for (T, k2) in rep_2
            T isa DataType || continue
            isconcretetype(T) || continue
            :manifest in fieldnames(T) || continue
            if !(:repro in k2 || :kwargs in k2)
                push!(missing_repro, string(T))
            end
        end
        @test isempty(missing_repro)
    end

    # =========================================================================
    # Gate 6: Matrix Utility `::Real` Keyword Tolerance Probe (U3 / Pillar 1)
    # =========================================================================
    @testset "Gate 6: Matrix utility Float32 + Float64 tolerance probe (U3)" begin
        A32 = Float32[2 0; 0 2]
        probes = (
            (:robust_inv, () -> _API_MEM.robust_inv(A32; rcond_tol=1e-6)),
            (:safe_cholesky, () -> _API_MEM.safe_cholesky(A32; rel_jitter=1e-6)),
            (:safe_cholesky_jitter, () -> _API_MEM.safe_cholesky_jitter(A32; rel_jitter=1e-6)),
        )
        for (_, probe) in probes
            res = probe()
            @test res !== nothing
        end
    end

    # =========================================================================
    # Gate 7: Plotting Module Boundary Gate (U5 / Pillar 11)
    # =========================================================================
    @testset "Gate 7: Zero model/solution constructors in src/plotting/ (U5 ratchet)" begin
        repo_root = _api_repo_root()
        plot_dir = joinpath(repo_root, "src", "plotting")
        found_files = Set{String}()
        re_ctor = r"^\s*function\s+(?:OccBinIRF|OccBinSolution)\b"
        for (dir, _, files) in walkdir(plot_dir)
            for f in files
                endswith(f, ".jl") || continue
                full = joinpath(dir, f)
                rel = replace(relpath(full, repo_root), '\\' => '/')
                for line in eachline(full)
                    if occursin(re_ctor, line)
                        push!(found_files, rel)
                        break
                    end
                end
            end
        end
        @test isempty(found_files)
    end

    # =========================================================================
    # Gate 8: docs/apirule.md Constitution & Trademark Hygiene Gate
    # =========================================================================
    @testset "Gate 8: docs/apirule.md presence, completeness & trademark hygiene" begin
        repo_root = _api_repo_root()
        apirule_path = joinpath(repo_root, "docs", "apirule.md")
        @test isfile(apirule_path)
        txt = read(apirule_path, String)
        for law in ("Law U1", "Law U2", "Law U3", "Law U4", "Law U5")
            @test occursin(law, txt)
        end
        for p in 1:11
            @test occursin("### Pillar $p", txt)
        end
        @test !occursin(_API_TRADEMARK_RE, txt)
    end

    # =========================================================================
    # Gate 9: Zero Duplicate Exports in src/exports.jl (#1048)
    # =========================================================================
    @testset "Gate 9: Zero duplicate export identifiers in src/exports.jl" begin
        repo_root = _api_repo_root()
        exports_path = joinpath(repo_root, "src", "exports.jl")
        seen = Set{Symbol}()
        dups = Symbol[]
        for line in eachline(exports_path)
            s = strip(first(split(line, '#'; limit=2)))
            startswith(s, "export ") || continue
            for tok in split(s[8:end], ',')
                sym_str = strip(tok)
                isempty(sym_str) && continue
                sym = Symbol(sym_str)
                if sym in seen
                    push!(dups, sym)
                else
                    push!(seen, sym)
                end
            end
        end
        @test isempty(dups)
    end

    # =========================================================================
    # Gate 10: Export-Surface Hygiene — Zero Internal Compiler/Plumbing Leaks (ADR-01)
    # =========================================================================
    @testset "Gate 10: Zero leaked internal compiler/plumbing exports (ADR-01)" begin
        pruned_internals = Set([
            # Symbolic AST constructors & parser/unparser
            :sym_const, :sym_var, :sym_shock, :sym_param, :sym_ident,
            :sym_ref, :sym_call, :sym_expect, :sym_diff, :parse_symexpr, :to_expr,
            # Compiler bytecode kernels, concrete IR passes & lowering helpers
            :TapeOp, :TapeKernel, :PackedKernel, :OptimizeFOCPass,
            :ScopePortCheckPass, :ExpectationLiftPass, :LogScaleTransformPass,
            :CanonicalLagLeadPass, :DependencyAndSparsityPass,
            :default_passes, :kernel_jacobians, :kernel_hessian,
            :lower_sticky_truncation, :ssj_arg_order,
            # Low-level linear algebra & numerical plumbing
            :robust_inv, :safe_cholesky, :safe_cholesky_jitter, :numerical_gradient,
            # Estimator-internal plumbing
            :construct_var_matrices, :extract_ar_coefficients, :gen_dummy_obs,
            :gmm_sandwich_vcov, :linear_gmm_solve, :lms_project_B,
            :ssvarma_filter_shocks,
        ])
        leaked = intersect(exports, pruned_internals)
        @test isempty(leaked)

        # Every pruned internal helper remains defined inside MacroEconometricModels
        missing_internals = [s for s in pruned_internals if !isdefined(_API_MEM, s)]
        @test isempty(missing_internals)

        # Pattern ratchet: no symbolic AST constructors, bytecode Tape* types, or
        # concrete *Pass compiler stages may re-enter the public export surface.
        @test isempty([s for s in exports if startswith(string(s), "sym_")])
        @test isempty([s for s in exports if startswith(string(s), "Tape")])
        @test isempty([s for s in exports if endswith(string(s), "Pass") && s !== :AbstractIRPass])
        @test !(:PackedKernel in exports)
    end
end
