# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Empirical diagnostic: IRF CI band width across horizons
# Verifies that VAR, BVAR, and LP CI bands are well-formed and LP bands do not
# collapse pathologically at long horizons.

using Test
using MacroEconometricModels
using Random, Statistics, Printf

if !@isdefined(FAST)
    const FAST = get(ENV, "MACRO_FAST_TESTS", "") == "1"
end

@testset "IRF CI band width diagnostic" begin
    rng = Random.Xoshiro(2024)

    # Persistent 3-variable VAR(1) system
    T_obs = 300
    n = 3
    A = [0.7 0.1 0.0;
         0.1 0.6 0.1;
         0.0 0.1 0.5]

    Y = zeros(T_obs, n)
    for t in 2:T_obs
        Y[t, :] = A * Y[t-1, :] + randn(rng, n)
    end

    H = FAST ? 15 : 30
    n_boot = FAST ? 40 : 150
    n_bvar = FAST ? 80 : 300

    # VAR bootstrap CI
    var_model = estimate_var(Y, 2)
    var_irf = irf(var_model, H; method=:cholesky, ci_method=:bootstrap, n_boot=n_boot, rng=rng)
    var_widths = var_irf.ci_upper .- var_irf.ci_lower
    @test size(var_widths) == (H, n, n)
    @test all(isfinite, var_widths)
    @test all(>=(0.0), var_widths)
    @test var_widths[1, 1, 1] > 0.0

    # BVAR posterior CI
    bvar_post = estimate_bvar(Y, 2; n_draws=n_bvar, rng=rng)
    bvar_irf = irf(bvar_post, H; method=:cholesky)
    bvar_widths = bvar_irf.quantiles[:, :, :, 3] .- bvar_irf.quantiles[:, :, :, 1]
    @test size(bvar_widths) == (H, n, n)
    @test all(isfinite, bvar_widths)
    @test all(>=(0.0), bvar_widths)
    @test bvar_widths[1, 1, 1] > 0.0

    # LP (Newey-West CI with auto bandwidth + h+1 floor)
    lp_model = estimate_lp(Y, 1, H; lags=2, cov_type=:newey_west)
    lp_result = lp_irf(lp_model; conf_level=0.95)
    lp_widths = lp_result.ci_upper .- lp_result.ci_lower
    @test size(lp_widths) == (H + 1, n)
    @test all(isfinite, lp_widths)
    @test all(>(0.0), lp_widths)
    # Long-horizon LP CI bands should not collapse toward zero
    @test lp_widths[end, 1] > 0.25 * lp_widths[1, 1]
end
