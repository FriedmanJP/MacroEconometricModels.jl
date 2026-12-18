# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# PrecompileTools workload (#253, #988, #1113): balanced cross-pillar TTFX entry points
# on tiny seeded synthetic inputs (rng-lint clean, zero disk I/O). Relies on decoupled
# Dict{Symbol,Function} dispatch in `compute_Q`, `solve`, and concrete-algorithm barriers
# in `_minimize_unconstrained` to keep clean-depot Linux x86_64 precompile RSS < 3.5 GB.

using PrecompileTools: @setup_workload, @compile_workload

@setup_workload begin
    rng = Random.Xoshiro(0)
    Y = randn(rng, 40, 2)
    X = hcat(ones(40), Y[:, 2])
    yv = collect(@view Y[:, 1])
    y_bin = Float64.(yv .> 0.0)
    y_garch = Vector{Float64}(undef, 120)
    h_g = 0.5
    @inbounds for t in 1:120
        y_garch[t] = sqrt(h_g) * randn(rng)
        h_g = 0.05 + 0.15 * y_garch[t]^2 + 0.75 * h_g
    end
    df_panel = DataFrame(
        id = repeat(1:4, inner=10),
        t  = repeat(1:10, outer=4),
        y  = yv,
        x  = Y[:, 2],
    )
    @compile_workload begin
        # Multivariate: VAR, decoupled Cholesky IRF (point + bootstrap), FEVD, BVAR, LP
        m = estimate_var(Y, 1)
        compute_irf(m, identify_cholesky(m), 4)
        irf(m, 4)
        irf(m, 4; ci_method=:bootstrap, n_boot=4, seed=0)
        fevd(m, 4)
        estimate_bvar(Y, 1; n_draws=8, seed=0)
        estimate_lp(Y, 1, 3; lags=1)

        # Regression, Panel & Reporting/Tables (top-called across all 4 CI shards)
        m_reg = estimate_reg(yv, X)
        estimate_logit(y_bin, X)
        pd = xtset(df_panel, :id, :t)
        estimate_panel_reg(pd, :y, [:x])
        DataFrame(m_reg)
        sprint(io -> report(io, m_reg))
        sprint(io -> report(io, m))

        # Time-Series, TestStat & Shared Optim/ForwardDiff Anchor
        filter_hp(yv)
        test_adf(yv)
        test_johansen(Y, 1)
        estimate_garch(y_garch, 1, 1)

        # Structural DSL + decoupled linear gensys solve
        spec_pc = @model _pc_ar1 linear=true begin
            @parameters ρ = 0.85 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t - 1] + σ * ε[t]
            end
        end
        solve(spec_pc)
    end
end
