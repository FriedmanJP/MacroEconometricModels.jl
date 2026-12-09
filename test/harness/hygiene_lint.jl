# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# TEST-01 (#1018): Automated test-suite hygiene, isolation, GPL-3.0-only header,
# and tier/CI-suite manifest lint gate enforcing `docs/testrule.md`.

using Test

include(joinpath(@__DIR__, "hygiene_scan.jl"))

const _HYGIENE_TEST_ROOT = @isdefined(TEST_ROOT) ? TEST_ROOT : normpath(joinpath(@__DIR__, ".."))

# Explicit one-file allowlist for BLAS.set_num_threads: tests the #944 MadNLPCore
# BLAS thread-count preservation contract (restored inside `finally`).
const _ALLOWED_BLAS_MUTATION_FILES = Set([
    "structural/dsge/test_dsge.jl",
])

# Explicit allowlist of non-runner ENV keys read inside test files.
const _ALLOWED_TEST_ENV_KEYS = Set([
    "MACRO_UPDATE_GOLDENS",
    "MACRO_ORACLE_TESTS",
    "BVAR_TOOLBOX",
])

# =============================================================================
# Bidirectional ratchets — emptied by TEST-03 (#1020) and TEST-04 (#1021)
# =============================================================================

const _TEST01_PENDING_SEED_FILES = Set([
    "core/test_summary.jl",
    "coverage/test_nowcast_coverage.jl",
    "coverage/test_vecm_teststat_coverage.jl",
    "ext/test_constrained_ext.jl",
    "multivariate/nongaussian/test_nongaussian_svar.jl",
    "multivariate/var/test_id_recovery.jl",
    "plotting/test_plot_forecast_filters.jl",
    "plotting/test_plot_irf_fevd_hd.jl",
    "plotting/test_plot_models.jl",
    "plotting/test_plot_reg_micro.jl",
    "plotting/test_plot_render.jl",
    "plotting/test_plot_wave2_laneA.jl",
    "plotting/test_plot_wave2_laneB.jl",
    "plotting/test_plot_wave2_laneE.jl",
    "regression/linear/test_penalized.jl",
    "reporting/display/display_helpers.jl",
    "structural/dsge/test_dsge.jl",
    "timeseries/volatility/test_volatility.jl",
    "timeseries/volatility/test_volatility_coverage.jl",
])

const _TEST01_PENDING_FAST_FILES = Set([
    "core/test_kalman.jl",
    "coverage/test_data_types_coverage.jl",
    "coverage/test_display_coverage.jl",
    "coverage/test_dsge_bayes_coverage.jl",
    "coverage/test_pvar_nongaussian_coverage.jl",
    "multivariate/bvar/test_bayesian.jl",
    "multivariate/bvar/test_bgr.jl",
    "multivariate/bvar/test_glp.jl",
    "multivariate/bvar/test_mfvar.jl",
    "multivariate/bvar/test_minnesota.jl",
    "multivariate/bvar/test_samplers.jl",
    "multivariate/bvar/test_tvpvar.jl",
    "multivariate/factor/test_factor_forecast.jl",
    "multivariate/factor/test_factormodel.jl",
    "multivariate/factor/test_favar.jl",
    "multivariate/factor/test_gdfm.jl",
    "multivariate/factor/test_qfm.jl",
    "multivariate/factor/test_qfm_forecast.jl",
    "multivariate/factor/test_qfm_panel.jl",
    "multivariate/factor/test_sdfm_recovery.jl",
    "multivariate/lp/test_lp_fevd.jl",
    "multivariate/lp/test_lp_forecast.jl",
    "multivariate/lp/test_lp_structural.jl",
    "multivariate/lp/test_lp_weak_iv.jl",
    "multivariate/nongaussian/test_lanne_luoto_gmm.jl",
    "multivariate/nongaussian/test_lewis_tvv.jl",
    "multivariate/nongaussian/test_lms_hypothesis.jl",
    "multivariate/nongaussian/test_lms_svar.jl",
    "multivariate/nongaussian/test_nongaussian_internals.jl",
    "multivariate/nongaussian/test_nongaussian_svar.jl",
    "multivariate/nongaussian/test_sv_svar.jl",
    "multivariate/pvar/test_pvar.jl",
    "multivariate/svarma/test_fundamentalness.jl",
    "multivariate/svarma/test_ssvarma_estimation.jl",
    "multivariate/var/test_ab.jl",
    "multivariate/var/test_arias2018.jl",
    "multivariate/var/test_fevd.jl",
    "multivariate/var/test_hd.jl",
    "multivariate/var/test_id_recovery.jl",
    "multivariate/var/test_irf.jl",
    "multivariate/var/test_irf_ci.jl",
    "multivariate/var/test_irf_ci_bands.jl",
    "multivariate/var/test_proxy.jl",
    "multivariate/var/test_robust_bayes.jl",
    "multivariate/var/test_uhlig.jl",
    "regression/gmm/test_gmm.jl",
    "regression/linear/test_anderson_rubin.jl",
    "regression/linear/test_wildboot.jl",
    "structural/dsge/test_bayesian_dsge.jl",
    "structural/dsge/test_dsge.jl",
    "structural/dsge/test_ha_dsge.jl",
    "structural/dsge/test_ha_dsge_advanced.jl",
    "timeseries/nonlinear/test_threshold.jl",
    "timeseries/volatility/test_volatility.jl",
    "timeseries/volatility/test_volatility_coverage.jl",
])

const _TEST01_PENDING_OVERSIZE_FILES = Set([
    "core/test_repro.jl",
    "core/test_summary.jl",
    "core/test_tables.jl",
    "coverage/test_data_types_coverage.jl",
    "coverage/test_dsge_bayes_coverage.jl",
    "coverage/test_dsge_coverage.jl",
    "coverage/test_teststat_break_panel_coverage.jl",
    "data/test_data.jl",
    "multivariate/bvar/test_bayesian.jl",
    "multivariate/factor/test_favar.jl",
    "multivariate/factor/test_gdfm.jl",
    "multivariate/factor/test_qfm.jl",
    "multivariate/factor/test_structural_dfm.jl",
    "multivariate/lp/test_lp.jl",
    "multivariate/nongaussian/test_nongaussian_internals.jl",
    "multivariate/nongaussian/test_nongaussian_svar.jl",
    "multivariate/nowcast/test_nowcast.jl",
    "multivariate/pvar/test_pvar.jl",
    "multivariate/var/test_arias2018.jl",
    "multivariate/var/test_core_var.jl",
    "multivariate/var/test_uhlig.jl",
    "multivariate/vecm/test_vecm.jl",
    "plotting/test_plot_render.jl",
    "regression/causal/did/test_did.jl",
    "regression/gmm/test_gmm.jl",
    "regression/linear/test_reg.jl",
    "regression/panel/test_panel_reg.jl",
    "structural/dsge/test_abcd.jl",
    "structural/dsge/test_bayesian_dsge.jl",
    "structural/dsge/test_dsge.jl",
    "structural/dsge/test_ha_dsge.jl",
    "structural/dsge/test_ha_dsge_advanced.jl",
    "structural/ri/test_ri_kalman.jl",
    "structural/test_dsl_agents.jl",
    "teststat/test_unitroot.jl",
    "timeseries/arima/test_arima.jl",
    "timeseries/spectral/test_spectral.jl",
    "timeseries/volatility/test_volatility.jl",
])

@testset "TEST-01 (#1018): Test Suite Hygiene & Isolation Lint Gate" begin
    root = _HYGIENE_TEST_ROOT

    @testset "1. GPL-3.0-only license header across 100% of test/**/*.jl" begin
        all_jl = _test_jl_files(root; include_excluded=true)
        @test !isempty(all_jl)
        missing_hdr = String[]
        stale_or_later = String[]
        stale_pat = "GPL-3.0" * "-or-later"
        for rel in all_jl
            txt = read(joinpath(root, rel), String)
            occursin("# Licensed under GPL-3.0-only. See LICENSE for details.", txt) ||
                push!(missing_hdr, rel)
            occursin(stale_pat, txt) && push!(stale_or_later, rel)
        end
        @test isempty(missing_hdr)
        @test isempty(stale_or_later)
    end

    @testset "2. Zero FAST conditional-return traps" begin
        hits = _files_matching(root, r"\bFAST\b[^\n]*\breturn\b")
        @test isempty(hits)
    end

    @testset "3. Zero retired MACRO_* runner env vars & strict ENV allowlist" begin
        retired = _files_matching(
            root,
            r"MACRO_(FAST_TESTS|CI_SUITE|SERIAL_TESTS|MULTIPROCESS_TESTS|CHECK_BOUNDS)";
            keep_strings=true,
        )
        @test isempty(retired)

        bad_env = String[]
        for rel in _content_scope(root)
            txt = _scan_code(read(joinpath(root, rel), String); keep_strings=true)
            for m in eachmatch(r"ENV\s*(?:\[\s*\"([A-Za-z0-9_]+)\"|,\s*\"([A-Za-z0-9_]+)\")", txt)
                k = something(m.captures[1], m.captures[2])
                k in _ALLOWED_TEST_ENV_KEYS || push!(bad_env, "$rel -> $k")
            end
        end
        @test isempty(bad_env)
    end

    @testset "4. Zero Main. namespace leaks" begin
        hits = _files_matching(root, r"\bMain\.|isdefined\(\s*Main")
        @test isempty(hits)
    end

    @testset "5. Zero @eval using/import, const FAST=, IOError catches, unapproved BLAS mutations" begin
        @test isempty(_files_matching(root, r"@eval\s+(using|import)"))
        @test isempty(_files_matching(root, r"(^|\n)\s*(const\s+)?FAST\s*=[^=]"))
        @test isempty(_files_matching(root, r"IOError"))
        blas_hits = setdiff(_files_matching(root, r"BLAS\.set_num_threads"), _ALLOWED_BLAS_MUTATION_FILES)
        @test isempty(blas_hits)
    end

    @testset "6. Bidirectional ratchets (Random.seed!, FAST, >800 LOC)" begin
        found_seed = Set(_files_matching(root, r"\bRandom\.seed!\s*\("))
        @test isempty(setdiff(found_seed, _TEST01_PENDING_SEED_FILES))
        @test isempty(setdiff(_TEST01_PENDING_SEED_FILES, found_seed))

        found_fast = Set(_files_matching(root, r"\bFAST\b"))
        @test isempty(setdiff(found_fast, _TEST01_PENDING_FAST_FILES))
        @test isempty(setdiff(_TEST01_PENDING_FAST_FILES, found_fast))

        found_over = Set(_oversize_files(root; limit=800))
        @test isempty(setdiff(found_over, _TEST01_PENDING_OVERSIZE_FILES))
        @test isempty(setdiff(_TEST01_PENDING_OVERSIZE_FILES, found_over))
    end

    @testset "7. Tier, CI-suite & orphan-discovery manifest" begin
        disc = discover_tests(root)
        disc_keys = Set(keys(disc))
        @test !isempty(disc_keys)

        # Tier/isolation sets reference valid discovered keys and are disjoint
        @test issubset(UNIT_TESTS, disc_keys)
        @test issubset(SLOW_TESTS, disc_keys)
        @test issubset(ISOLATED_TESTS, disc_keys)
        @test isempty(intersect(UNIT_TESTS, SLOW_TESTS))

        # No orphan test_*.jl files outside EXCLUDED_DIRS; INCLUDED_ONLY entries exist and are excluded
        in_suite_tests = Set(
            rel[1:(end - 3)] for rel in _test_jl_files(root; include_excluded=false)
            if startswith(basename(rel), "test_")
        )
        @test isempty(setdiff(in_suite_tests, union(disc_keys, INCLUDED_ONLY)))
        for inc in INCLUDED_ONLY
            @test isfile(joinpath(root, inc * ".jl"))
            @test !(inc in disc_keys)
        end

        # Helper/support files & excluded dirs are never discovered
        for helper in ("harness/fixtures", "harness/tiers", "harness/hygiene_scan",
                       "harness/contracts", "harness/contract_parsers",
                       "harness/catalog_data_ts", "harness/catalog_multivariate",
                       "harness/catalog_reg_teststat_io", "harness/catalog_structural_dsl_ra",
                       "harness/catalog_structural_ha", "plotting/plot_test_helpers",
                       "reporting/display/display_helpers")
            @test !(helper in disc_keys)
        end
        for k in disc_keys
            @test !(first(split(k, '/')) in EXCLUDED_DIRS)
        end

        # Every discovered test maps to a valid CI suite, all 4 suites are non-empty, spot checks hold
        counts = Dict(s => 0 for s in CI_SUITES)
        for k in disc_keys
            s = ci_suite(k)
            @test s in CI_SUITES
            counts[s] += 1
        end
        for s in CI_SUITES
            @test counts[s] >= 1
        end

        @test ci_suite("structural/dsge/test_dsge") == "dsge"
        @test ci_suite("harness/test_contracts_structural_ra") == "serialization"
        @test ci_suite("core/test_serialization") == "serialization"
        @test ci_suite("multivariate/nongaussian/test_lms_svar") == "empirical2"
        @test ci_suite("multivariate/factor/test_gdfm") == "serialization"
        @test ci_suite("structural/ri/test_ri_kalman") == "empirical"
        @test ci_suite("harness/api_lint") == "empirical"
    end
end
