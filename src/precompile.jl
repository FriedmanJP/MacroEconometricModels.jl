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

        # Structural DSL: linear gensys + compact nonlinear RA + tiny 1-asset HA (#1143)
        spec_pc = @model _pc_ar1 linear=true begin
            @parameters ρ = 0.85 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t - 1] + σ * ε[t]
            end
        end
        solve(spec_pc)

        econ_pc_rbc = @model _pc_rbc begin
            @parameters β = 0.96 α = 0.36 δ = 0.10 ρ = 0.85 σ = 0.01
            @variables c, k, a
            @shocks ε ~ Normal(0, σ)
            @equations begin
                :euler => 1 / c[t] = β * 𝔼[(1 / c[t + 1]) * (α * exp(a[t + 1]) * k[t]^(α - 1) + 1 - δ)]
                :res   => c[t] + k[t] = exp(a[t]) * k[t - 1]^α + (1 - δ) * k[t - 1]
                :tfp   => a[t] = ρ * a[t - 1] + ε[t]
            end
            @steady_state begin
                local rk = 1 / β - 1 + δ
                k = (α / rk)^(1 / (1 - α))
                a = 0.0
                c = k^α - δ * k
            end
        end
        ss_pc_rbc = steady_state(econ_pc_rbc)
        sol_pc_rbc = solve(econ_pc_rbc; ss=ss_pc_rbc)
        irf(sol_pc_rbc, 4)
        solve(econ_pc_rbc, Perturbation(; order=2); ss=ss_pc_rbc)
        transition(econ_pc_rbc, zeros(4, 1); ss=ss_pc_rbc, n_periods=4)

        hh_pc = @agent _pc_hh begin
            @time discrete infinite
            @inputs r, w
            @outputs A, C
            @parameters β = 0.96 γ = 2.0
            @states begin
                @state a ∈ [0.0, 20.0] grid=DoubleExpGrid(10)
            end
            @shocks begin
                e ~ Rouwenhorst(0.8, 0.15, 2)
            end
            @controls c
            @objective discount=β flow=(c^(1.0 - γ) / (1.0 - γ))
            @transition begin
                a' = (1.0 + r) * a + w * e - c
            end
            @aggregate begin
                A := ∫(a)
                C := ∫(c)
            end
        end
        firms_pc = @block _pc_firms begin
            @inputs K, Z
            @outputs r, w, Y
            @parameters α = 0.36 δ = 0.08 L_bar = 1.0
            @equations begin
                :r => r[t] = α * Z[t] * (K[t - 1] / L_bar)^(α - 1.0) - δ
                :w => w[t] = (1.0 - α) * Z[t] * (K[t - 1] / L_bar)^α
                :Y => Y[t] = Z[t] * K[t - 1]^α * L_bar^(1.0 - α)
            end
        end
        clear_pc = @block _pc_clear begin
            @inputs A, K
            @outputs K_mkt
            @equations begin
                :K_mkt => K_mkt[t] = A[t] - K[t]
            end
        end
        econ_pc_ha = Economy(firms_pc, hh_pc, clear_pc;
                             name=:_pc_ha,
                             unknowns=[:K], targets=[:K_mkt], ge_shocks=[:Z],
                             exogenous=(Z=1.0,),
                             shock_rho=0.85, shock_sigma=0.01)
        ss_pc_ha = steady_state(econ_pc_ha; tol=1e-5)
        solve(econ_pc_ha, SSJ(; T_horizon=24, n_reduced=3); ss=ss_pc_ha)
    end
end
