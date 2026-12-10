# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# PrecompileTools workload (#253, #988): pay the JIT/inference cost for high-frequency
# entry points at PRECOMPILE time on tiny SEEDED synthetic inputs so users' first-call
# latency (TTFX) drops across VAR, BVAR, LP, OLS/IV/Logit, GARCH, HP filter, Johansen,
# Panel FE, and DSGE workflows.

using PrecompileTools: @setup_workload, @compile_workload

@setup_workload begin
    # Seeded so precompile inputs are deterministic (and rng-lint clean, #243).
    rng = Random.Xoshiro(0)
    Y = randn(rng, 60, 3)
    X = Y[:, 2:3]
    yv = collect(@view Y[:, 1])
    # Well-conditioned synthetic GARCH(1,1) series so MLE Hessian is nonsingular
    y_garch = Vector{Float64}(undef, 150)
    h_g = 0.5
    @inbounds for t in 1:150
        y_garch[t] = sqrt(h_g) * randn(rng)
        h_g = 0.05 + 0.15 * y_garch[t]^2 + 0.75 * h_g
    end
    y_bin = Float64.(yv .> 0.0)
    z_inst = 0.6 .* Y[:, 2] .+ 0.4 .* randn(rng, 60)
    X_iv = hcat(ones(60), Y[:, 2], Y[:, 3])
    Z_iv = hcat(ones(60), z_inst, Y[:, 3])
    df_panel = DataFrame(
        id = repeat(1:5, inner=12),
        t = repeat(1:12, outer=5),
        y = yv,
        x = Y[:, 2],
    )
    spec_pc = @model _pc_ar1 begin
        @parameters begin
            ρ = 0.85
            σ = 0.01
        end
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t - 1] + σ * ε[t]
        end
    end
    @compile_workload begin
        m = estimate_var(Y, 2)
        irf(m, 8)
        fevd(m, 8)
        estimate_reg(yv, X)
        estimate_bvar(Y, 2; n_draws=10, rng=rng)
        estimate_lp(Y, 1, 4)
        filter_hp(yv)
        test_johansen(Y, 2)
        estimate_garch(y_garch, 1, 1)
        estimate_logit(y_bin, X)
        estimate_iv(yv, X_iv, Z_iv; endogenous=[2])
        pd = xtset(df_panel, :id, :t)
        estimate_panel_reg(pd, :y, [:x])
        solve(spec_pc)
    end
end
