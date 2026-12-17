# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Test entry point: ParallelTestRunner.jl worker pool, one isolated sandbox module
# per test file, worker-cached fixtures (harness/fixtures.jl). See docs/testrule.md.
#
#   julia --project=. -e 'using Pkg; Pkg.test(; julia_args=["--check-bounds=yes"],
#                                             test_args=["--unit"])'
#
# Flags: --unit | --slow | --slow-only |
#        --suite=structural-ra|structural-ha|multivariate|econometrics |
#        --worker-threads=N | --jobs=N|auto | --list | --verbose | --quickfail | [!]FILTER...

using ParallelTestRunner
using MacroEconometricModels

const TEST_ROOT = @__DIR__
include(joinpath(TEST_ROOT, "harness", "tiers.jl"))

# Normalize `--jobs=auto` to PTR's default automatic job sizing (`default_njobs()`).
const _raw_args = filter(!=("--jobs=auto"), ARGS)
const _args = parse_args(_raw_args; custom=["unit", "slow", "slow-only", "suite", "worker-threads"])
const _unit = _args.custom["unit"] !== nothing
const _slow = _args.custom["slow"] !== nothing
const _slow_only = _args.custom["slow-only"] !== nothing
count((_unit, _slow, _slow_only)) <= 1 || throw(ArgumentError(
    "--unit, --slow, and --slow-only are mutually exclusive"))

const _suite = let s = _args.custom["suite"]
    s === nothing ? nothing : something(s)
end
(_suite === nothing || _suite in CI_SUITES) || throw(ArgumentError(
    "--suite must be one of $(join(CI_SUITES, ", ")); got $(repr(_suite))"))
const _worker_threads = let w = _args.custom["worker-threads"]
    w === nothing ? 2 : parse(Int, something(w))
end

testsuite = discover_tests(TEST_ROOT)
if filter_tests!(testsuite, _args)
    # No explicit file filters: apply tier and CI-suite selection.
    for name in collect(keys(testsuite))
        tier = test_tier(name)
        keep = _unit ? (tier === :unit) :
               _slow_only ? (tier === :slow) :
               _slow ? true : (tier !== :slow)
        keep &= _suite === nothing || ci_suite(name) == _suite
        keep || delete!(testsuite, name)
    end
end

const _contracts_path = joinpath(TEST_ROOT, "harness", "contracts.jl")
const _fixtures_path = joinpath(TEST_ROOT, "harness", "fixtures.jl")
init_worker_code = :(begin include($_contracts_path); include($_fixtures_path) end)
init_code = quote
    using Test, Random, LinearAlgebra, Statistics, Distributions, DataFrames
    using MacroEconometricModels
    using Main.TestFixtures
    using Main.TestContracts
    const TEST_ROOT = $TEST_ROOT
end
exeflags = ["--threads=$(_worker_threads)"]
test_worker(name, iwc) = name in ISOLATED_TESTS ?
    ParallelTestRunner.addworker(; init_worker_code=iwc, exeflags) : nothing

const _history_key = _suite !== nothing ? _suite :
                     _unit ? "unit" : _slow_only ? "slow" : nothing

# Seed LPT priors when no duration history exists yet (ephemeral/cold CI runners).
# Missing keys default to 10.0 (never Inf, which PTR sorts ahead of known tests).
if _args.list === nothing && length(testsuite) > 1 && isdefined(ParallelTestRunner, :TestHistory)
    try
        th = ParallelTestRunner.TestHistory
        hist_durs, _ = th.load_test_history(MacroEconometricModels, _history_key)
        if isempty(hist_durs)
            priors = Dict{String,Float64}(
                k => get(HEAVY_TEST_PRIORS, k, 10.0) for k in keys(testsuite)
            )
            th.save_test_history(MacroEconometricModels, (priors, Set{String}());
                                 history_key=_history_key)
        end
    catch e
        e isa InterruptException && rethrow()
    end
end

println("MacroEconometricModels tests: ",
        _unit ? "unit" : _slow_only ? "slow-only" : _slow ? "all+slow" : "unit+integration",
        _suite === nothing ? "" : ", suite=$(_suite)",
        ", $(length(testsuite)) files, $(_worker_threads) threads/worker")

runtests(MacroEconometricModels, _args; testsuite, init_code, init_worker_code,
         test_worker, exeflags, memory_per_worker=4 * Int64(2)^30,
         history_key=_history_key)
