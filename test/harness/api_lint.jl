# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# API-01 (#1023): Automated method-table, export-surface, type-hierarchy, and
# module-boundary linter enforcing `docs/apirule.md` (Universal Laws U1–U5 and
# all 11 Pillar Constitutions).
#
# Pre-overhaul violations scheduled for Waves 23–27 (`API-02`..`API-06`) are
# tracked in bidirectional wave-bucketed ratchet sets (`_API0x_PENDING_*`):
#   1. `unexpected = setdiff(found, pending)` must be empty (blocks regressions).
#   2. `stale = setdiff(pending, found)` must be empty (forces each wave to
#      shrink and delete its bucket as items land).

using Test
using MacroEconometricModels

const _API_MEM = MacroEconometricModels

const _API_TRADEMARK_RE = r"\bStata\b(?!\s+Journal)|\bEViews\b|\bMATLAB\b|\bGretl\b|\bOxMetrics\b|\bSPSS\b|\bMicrofit\b|\bPcGive\b|\bMinitab\b|\bSHAZAM\b|\bLIMDEP\b|\bNLOGIT\b"i

# =============================================================================
# Bidirectional Wave-Bucketed Ratchet Sets (emptied across API-02..API-06)
# =============================================================================

# --- Gate 1: plot_result `level=` ratcheted until API-06 (#1028) ---
const _API06_PENDING_PLOT_LEVEL = Set([:plot_result])

# --- Gate 2: Verb-first export naming ratchets ---
const _API02_PENDING_TEST_SUFFIX = Set([
    :bartlett_white_noise_test, :bounds_test, :fisher_test, :gph_test,
    :hansen_linearity_test, :nyblom_test, :sign_bias_test,
    :star_linearity_test, :symmetry_test,
])
const _API03_PENDING_TEST_SUFFIX = Set([
    :onatski_q_test, :sargan_test, :weak_instrument_test,
])
const _API04_PENDING_TEST_SUFFIX = Set([
    :adf_2break_test, :adf_test, :anderson_rubin_test, :andrews_test,
    :anova_test, :arch_lm_test, :arellano_bond_ar_test, :bai_perron_test,
    :bds_test, :box_pierce_test, :brant_test, :breitung_panel_test,
    :breusch_godfrey_test, :breusch_pagan_test, :chow_test, :cor_test,
    :cusum_test, :cusumsq_test, :dfgls_test, :dh_causality_test,
    :dispersion_test, :doornik_hansen_test, :durbin_watson_test, :edf_test,
    :engle_granger_test, :equality_test, :ers_test, :factor_break_test,
    :fisher_johansen_test, :fisher_panel_test, :fourier_adf_test,
    :fourier_kpss_test, :glejser_test, :granger_test, :gregory_hansen_test,
    :gsadf_test, :hadri_test, :hansen_instability_test, :harvey_test,
    :hausman_test, :hegy_test, :henze_zirkler_test, :ips_test, :j_test,
    :jarque_bera_test, :johansen_test, :kao_test, :kpss_test,
    :ljung_box_test, :llc_test, :lm_test, :lm_unitroot_test, :lr_test,
    :mardia_test, :modified_wald_test, :moon_perron_test, :ngperron_test,
    :panic_test, :park_added_test, :pedroni_test, :pesaran_cd_test,
    :pesaran_cips_test, :phillips_ouliaris_test, :pp_test, :pretrend_test,
    :reset_test, :sadf_test, :variance_ratio_test, :westerlund_test,
    :white_test, :wooldridge_ar_test, :za_test,
])
const _API05_PENDING_TEST_SUFFIX = Set([:den_haan_test])

const _API02_PENDING_FILTER_SUFFIX = Set([
    :hamilton_filter, :hp_filter, :x13_filter,
])
const _API02_PENDING_BARE_FILTERS = Set([
    :beveridge_nelson, :baxter_king, :boosted_hp, :ideal_bandpass,
])
const _API04_PENDING_XT = Set([
    :estimate_xtcointreg, :estimate_xtiv, :estimate_xtlogit,
    :estimate_xtprobit, :estimate_xtqreg_factors, :estimate_xtreg,
])
const _API03_PENDING_BESPOKE = Set([
    :lp_irf, :lp_iv_irf, :smooth_lp_irf, :state_irf, :propensity_irf,
    :pvar_oirf, :pvar_girf, :pvar_irf, :pvar_bootstrap_irf, :qirf,
    :favar_panel_irf, :sdfm_panel_irf, :qfavar_panel_irf,
    :lp_fevd, :pvar_fevd, :pvar_fevd_result, :spectral_fevd,
    :favar_panel_forecast, :qfavar_panel_forecast, :nowcast_gdfm,
])

# --- Gate 3: Extended API-track banned kwargs ratchets ---
const _API02_PENDING_EXT_KW = Set{Tuple{Symbol,Symbol}}([
    (:boosted_hp, :sig_p),
    (:estimate_garch_midas, :m_freq),
])
const _API04_PENDING_EXT_KW = Set{Tuple{Symbol,Symbol}}([
    (:gsadf_test, :adflag),
    (:sadf_test, :adflag),
    (:gsadf_test, :mc_reps),
    (:sadf_test, :mc_reps),
])
const _API05_PENDING_EXT_KW = Set{Tuple{Symbol,Symbol}}([
    (:solve_ri_transition, :T_path),
    (:transition, :T_path),
    (:inequality_irf, :T_periods),
    (:perfect_foresight, :T_periods),
    (:posterior_predictive, :T_periods),
    (:prior_predictive, :T_periods),
    (:simulate_panel, :T_periods),
    (:transition, :T_periods),
    (:khan_thomas_mit, :dampen),
    (:khan_thomas_steady_state, :dampen),
    (:irf, :magnitude),
    (:occbin_irf, :magnitude),
    (:estimate_dsge_bayes, :n_smc),
    (:learning_rate_check, :n_smc),
    (:occbin_solve, :nperiods),
    (:ct_mit_shock, :relax),
    (:lifecycle_transition, :relax),
    (:irf, :shock_idx),
    (:distribution_irf, :shock_index),
    (:inequality_irf, :shock_index),
])
const _API06_PENDING_EXT_KW = Set{Tuple{Symbol,Symbol}}([
    (:plot_result, :shock_index),
])

# --- Gate 4: Abstract type export ratchets ---
const _API02_PENDING_ABSTRACT = Set([:AbstractStateSpaceModel])
const _API05_PENDING_ABSTRACT = Set([:AbstractCounterfactual])

# --- Gate 6: Matrix util `::T` keyword tolerance ratchets ---
const _API02_PENDING_TOL_TYPES = Set([
    :robust_inv, :safe_cholesky, :safe_cholesky_jitter,
])

# --- Gate 7: Plotting module boundary constructor ratchets ---
const _API06_PENDING_PLOT_CONSTRUCTORS = Set([
    "src/plotting/engine/models_ts.jl",
])

function _api_base_type(t)
    u = Base.unwrap_unionall(t)
    return u isa DataType ? u.name.wrapper : t
end

function _api_repo_root()
    test_root = if isdefined(Main, :TEST_ROOT)
        Main.TEST_ROOT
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
        level_allowed = union(Set([:confint, :coeftable]), _API06_PENDING_PLOT_LEVEL)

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
        pending_test_suffix = union(
            _API02_PENDING_TEST_SUFFIX,
            _API03_PENDING_TEST_SUFFIX,
            _API04_PENDING_TEST_SUFFIX,
            _API05_PENDING_TEST_SUFFIX,
        )
        @test isempty(setdiff(found_test_suffix, pending_test_suffix))
        @test isempty(setdiff(pending_test_suffix, found_test_suffix))

        found_filter_suffix = Set(s for s in exp_funcs if endswith(string(s), "_filter") && s !== :apply_filter)
        @test isempty(setdiff(found_filter_suffix, _API02_PENDING_FILTER_SUFFIX))
        @test isempty(setdiff(_API02_PENDING_FILTER_SUFFIX, found_filter_suffix))

        bare_filter_candidates = Set([:beveridge_nelson, :baxter_king, :boosted_hp, :ideal_bandpass])
        found_bare_filters = intersect(Set(exp_funcs), bare_filter_candidates)
        @test isempty(setdiff(found_bare_filters, _API02_PENDING_BARE_FILTERS))
        @test isempty(setdiff(_API02_PENDING_BARE_FILTERS, found_bare_filters))

        found_xt = Set(s for s in exp_funcs if startswith(string(s), "estimate_xt"))
        @test isempty(setdiff(found_xt, _API04_PENDING_XT))
        @test isempty(setdiff(_API04_PENDING_XT, found_xt))

        bespoke_candidates = Set([
            :lp_irf, :lp_iv_irf, :smooth_lp_irf, :state_irf, :propensity_irf,
            :pvar_oirf, :pvar_girf, :pvar_irf, :pvar_bootstrap_irf, :qirf,
            :favar_panel_irf, :sdfm_panel_irf, :qfavar_panel_irf,
            :lp_fevd, :pvar_fevd, :pvar_fevd_result, :spectral_fevd,
            :favar_panel_forecast, :qfavar_panel_forecast, :nowcast_gdfm,
        ])
        found_bespoke = intersect(Set(exp_funcs), bespoke_candidates)
        @test isempty(setdiff(found_bespoke, _API03_PENDING_BESPOKE))
        @test isempty(setdiff(_API03_PENDING_BESPOKE, found_bespoke))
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
        pending_ext = union(
            _API02_PENDING_EXT_KW,
            _API04_PENDING_EXT_KW,
            _API05_PENDING_EXT_KW,
            _API06_PENDING_EXT_KW,
        )
        @test isempty(setdiff(found_ext, pending_ext))
        @test isempty(setdiff(pending_ext, found_ext))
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
        pending_abs = union(_API02_PENDING_ABSTRACT, _API05_PENDING_ABSTRACT)
        @test isempty(setdiff(unexported_abstract, pending_abs))
        @test isempty(setdiff(pending_abs, unexported_abstract))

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
    end

    # =========================================================================
    # Gate 6: Matrix Utility `::Real` Keyword Tolerance Probe (U3 / Pillar 1)
    # =========================================================================
    @testset "Gate 6: Matrix utility Float32 + Float64 tolerance probe (U3)" begin
        A32 = Float32[2 0; 0 2]
        probes = (
            (:robust_inv, () -> robust_inv(A32; rcond_tol=1e-6)),
            (:safe_cholesky, () -> safe_cholesky(A32; jitter=1e-6)),
            (:safe_cholesky_jitter, () -> safe_cholesky_jitter(A32; rel_jitter=1e-6)),
        )
        for (fn_sym, probe) in probes
            if fn_sym in _API02_PENDING_TOL_TYPES
                @test_throws TypeError probe()
            else
                res = probe()
                @test res !== nothing
            end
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
        @test isempty(setdiff(found_files, _API06_PENDING_PLOT_CONSTRUCTORS))
        @test isempty(setdiff(_API06_PENDING_PLOT_CONSTRUCTORS, found_files))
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
end
