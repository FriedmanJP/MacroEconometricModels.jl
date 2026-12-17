# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Test discovery, execution tiers and CI-suite partition for test/runtests.jl
# (ParallelTestRunner). Plain definitions only; included by runtests.jl and by
# harness/hygiene_lint.jl. See docs/testrule.md.

# Directories excluded from root test discovery (`test/ext/` has its own
# isolated sub-project `test/ext/Project.toml`; `fixtures*` hold golden data).
const EXCLUDED_DIRS = ("ext", "fixtures", "fixtures_data")

# `test_*.jl` files that are only `include`d by another test file (not entry points).
const INCLUDED_ONLY = Set{String}()

# Files run by default-named discovery: `test_*.jl` anywhere, plus harness lint gates.
function _is_test_file(rel::AbstractString)
    base = basename(rel)
    parts = split(rel, '/')
    parts[1] in EXCLUDED_DIRS && return false
    startswith(base, "test_") && return true
    return parts[1] == "harness" && length(parts) == 2 &&
           (endswith(base, "_lint.jl") || base == "ci_defaults_audit.jl")
end

"""
    discover_tests(root) -> Dict{String,Expr}

Map test names (relative path without `.jl`, `/` separators) to `include` expressions.
"""
function discover_tests(root::AbstractString)
    tests = Dict{String,Expr}()
    for (dir, _, files) in walkdir(root)
        for f in files
            endswith(f, ".jl") || continue
            full = joinpath(dir, f)
            rel = replace(relpath(full, root), '\\' => '/')
            _is_test_file(rel) || continue
            rel[1:(end - 3)] in INCLUDED_ONLY && continue
            tests[rel[1:(end - 3)]] = :(include($full))
        end
    end
    return tests
end

# Fast deterministic unit tests and lint gates (`--unit`, local TDD loop, < 60 s).
const UNIT_TESTS = Set([
    "harness/api_lint",
    "harness/hygiene_lint",
    "harness/test_contracts_smoke",
    "core/test_keyword_lint",
    "core/test_diagnostic_lint",
    "data/dgp/test_dgp_lint",
    "core/test_exceptions",
    "core/test_logging",
    "math/test_quadrature",
    "structural/test_dsl_ir",
])

# Heavy Monte Carlo / convergence studies (`--slow`, nightly / pre-release).
const SLOW_TESTS = Set([
    "multivariate/bvar/test_bvar_niw_oracle_slow",
    "multivariate/svar/test_svar_mc_slow",
    "multivariate/nongaussian/test_nongaussian_mc_slow",
    "multivariate/nongaussian/test_ng_lms_mc_slow",
])

# Files that mutate process-global state: fresh worker each.
const ISOLATED_TESTS = Set([
    "reporting/test_display_backends",
])

"""
    test_tier(name) -> Symbol

`:unit`, `:slow` or `:integration` (default).
"""
test_tier(name::AbstractString) =
    name in UNIT_TESTS ? :unit : name in SLOW_TESTS ? :slow : :integration

const CI_SUITES = ("structural-ra", "structural-ha", "multivariate", "econometrics")

"""
    ci_suite(name) -> String

Balanced pillar CI shard (`--suite=structural-ra|structural-ha|multivariate|econometrics`).
"""
function ci_suite(name::AbstractString)
    if startswith(name, "structural/dsge/test_bayes_") ||
       startswith(name, "structural/dsge/test_ha_") ||
       name == "harness/test_contracts_structural_ha" ||
       startswith(name, "plotting/") ||
       startswith(name, "multivariate/var/") ||
       startswith(name, "multivariate/bvar/") ||
       startswith(name, "multivariate/nowcast/") ||
       startswith(name, "multivariate/mgarch/")
        return "structural-ha"
    elseif startswith(name, "structural/") ||
           name == "harness/test_contracts_structural_ra" ||
           startswith(name, "reporting/") ||
           startswith(name, "multivariate/svarma/") ||
           startswith(name, "multivariate/favar/")
        return "structural-ra"
    elseif startswith(name, "multivariate/") ||
           startswith(name, "harness/test_contracts_multivariate")
        return "multivariate"
    end
    return "econometrics"
end

# Cold-start LPT duration priors (seconds, Ubuntu x64 --check-bounds=yes).
# Seeded into PTR TestHistory only when no history file exists yet so heavy
# 150-650 s tests always launch at t = 0 instead of straggling at the tail.
const HEAVY_TEST_PRIORS = Dict{String,Float64}(
    "harness/test_contracts_structural_ra"                   => 646.0,
    "multivariate/svarma/test_ssvarma_estimation"            => 619.0,
    "harness/test_contracts_data_ts"                         => 590.0,
    "structural/dsge/test_bayes_hmc_nuts_nlfilters"          => 530.0,
    "harness/test_contracts_multivariate"                    => 500.0,
    "harness/test_contracts_multivariate_svar"               => 500.0,
    "structural/dsge/test_ha_winberry_twoasset_ge"           => 495.0,
    "multivariate/nongaussian/test_nongaussian_mc_slow"      => 490.0,
    "reporting/test_tables_tests_containers"                 => 472.0,
    "harness/test_contracts_reg_teststat_io"                 => 444.0,
    "multivariate/nongaussian/test_ng_identification"        => 405.0,
    "multivariate/nongaussian/test_ng_vcov_overid_reg"       => 395.0,
    "core/test_repro_models"                                 => 378.0,
    "multivariate/nongaussian/test_lms_svar"                 => 363.0,
    "harness/test_contracts_structural_ha"                   => 349.0,
    "data/test_convert"                                      => 342.0,
    "multivariate/factor/test_qfm_selection_grid"            => 341.0,
    "structural/dsge/test_ha_bayes_huggett_ssjblocks"        => 328.0,
    "structural/test_dsl_estimation"                         => 320.0,
    "timeseries/nonlinear/test_markov_switching"             => 290.0,
    "multivariate/favar/test_qfavar"                         => 282.0,
    "multivariate/nongaussian/test_ng_vcov_charts"           => 257.0,
    "multivariate/nongaussian/test_lanne_luoto_gmm"          => 241.0,
    "plotting/test_ngid_plots"                               => 240.0,
    "plotting/test_timeseries_plots"                         => 238.0,
    "multivariate/nongaussian/test_ng_identifiability_kregime" => 229.0,
    "structural/dsge/test_ha_winberry_ct_dcegm_fixes"        => 220.0,
    "multivariate/nongaussian/test_ng_lms_mc_slow"           => 205.0,
    "structural/dsge/test_ha_search_matching"                => 195.0,
    "structural/dsge/test_ha_ssj_reiter_ks_fixes"            => 194.0,
    "multivariate/factor/test_structural_dfm"                => 184.0,
    "multivariate/svar/test_ab_proxy_maxshare"               => 182.0,
    "multivariate/nongaussian/test_lms_hypothesis"           => 178.0,
    "multivariate/nongaussian/test_ng_tests_gmm"             => 176.0,
    "timeseries/test_kalman_ffbs_mgarch_bvar_fixes"          => 174.0,
    "structural/dsge/test_abcd_system"                       => 169.0,
    "plotting/test_factor_plots"                             => 169.0,
    "plotting/test_ri_plots"                                 => 160.0,
    "core/test_perf_core_filters_struct"                     => 160.0,
    "structural/dsge/test_ha_ss_ks_ssj_reiter"               => 159.0,
    "reporting/test_display_parity"                          => 154.0,
    "multivariate/svar/test_svar_mc_slow"                    => 85.0,
    "harness/test_contracts_smoke"                           => 50.0,
    "core/test_diagnostic_lint"                              => 36.0,
    "structural/test_dsl_ir"                                 => 30.0,
)
