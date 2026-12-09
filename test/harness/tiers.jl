# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Test discovery, execution tiers and CI-suite partition for test/runtests.jl
# (ParallelTestRunner). Plain definitions only; included by runtests.jl and by
# harness/hygiene_lint.jl. See docs/testrule.md.

# Directories that hold data, oracles and replication scripts, not test files.
const EXCLUDED_DIRS = ("oracle", "dynare_replication", "fixtures", "fixtures_data")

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
    "multivariate/svar/test_svar_mc_slow",
    "multivariate/nongaussian/test_nongaussian_mc_slow",
    "multivariate/nongaussian/test_ng_lms_mc_slow",
])

# Files that load optional packages or mutate process-global state: fresh worker each.
const ISOLATED_TESTS = Set([
    "ext/test_constrained_ext",
    "io/test_io_ext_parse",
    "io/test_io_source_parse",
    "core/test_display_backends",
])

"""
    test_tier(name) -> Symbol

`:unit`, `:slow` or `:integration` (default).
"""
test_tier(name::AbstractString) =
    name in UNIT_TESTS ? :unit : name in SLOW_TESTS ? :slow : :integration

const CI_SUITES = ("dsge", "empirical", "empirical2", "serialization")

const _SERIALIZATION_EXTRA_TESTS = (
    "multivariate/var/test_conditional_forecast",
    "regression/panel/test_panel_nonlinear",
)

"""
    ci_suite(name) -> String

CI job partition (`--suite=dsge|empirical|empirical2|serialization`), first matching rule wins.
"""
function ci_suite(name::AbstractString)
    if endswith(name, "_serialization") || startswith(name, "harness/test_contracts") ||
       name == "core/test_serialization" || startswith(name, "coverage/") ||
       startswith(name, "multivariate/bvar/") || startswith(name, "multivariate/svar/") ||
       name in _SERIALIZATION_EXTRA_TESTS
        return "serialization"
    elseif startswith(name, "multivariate/factor/test_qfm") ||
           startswith(name, "multivariate/favar/") ||
           startswith(name, "multivariate/nongaussian/") ||
           startswith(name, "multivariate/svarma/")
        return "empirical2"
    elseif startswith(name, "multivariate/factor/")
        return "serialization"
    elseif any(p -> startswith(name, p),
               ("structural/dsge/", "structural/test_dsl", "ext/", "plotting/",
                "multivariate/lp/", "multivariate/nowcast/", "regression/causal/"))
        return "dsge"
    end
    return "empirical"
end
