# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using LinearAlgebra
using Random
using Statistics
using ForwardDiff
using MacroEconometricModels

@testset "V2X-01 (#1003): Epstein-Zin Preferences, Sparse Order-3 & Macro-Finance Suite" begin

    # =========================================================================
    # 1. Smooth overflow-free :expm1_div bytecode operator & nested ForwardDiff
    # =========================================================================
    @testset "Smooth expm1_div value & nested ForwardDiff through order 3" begin
        for p in (0.0, 1e-8, -1e-8, -79.0, 0.5, -150.0)
            f = x -> MacroEconometricModels._expm1_div(x, oftype(x, p))
            @test f(0.0) == 0.0
            d1 = ForwardDiff.derivative(f, 0.0)
            d2 = ForwardDiff.derivative(x -> ForwardDiff.derivative(f, x), 0.0)
            d3 = ForwardDiff.derivative(x -> ForwardDiff.derivative(y -> ForwardDiff.derivative(f, y), x), 0.0)
            @test d1 ≈ 1.0 atol=1e-12
            @test d2 ≈ p atol=1e-10
            @test d3 ≈ p^2 atol=1e-8
            # Away from zero with moderate argument
            x_test = 1e-3
            expected = p == 0.0 ? x_test : expm1(p * x_test) / p
            @test f(x_test) ≈ expected rtol=1e-11 atol=1e-14
        end

        # Verify TapeKernel compilation and evaluation of :expm1_div
        se = MacroEconometricModels.sym_call(:expm1_div, MacroEconometricModels.sym_var(:x, 0), MacroEconometricModels.sym_param(:p))
        k = MacroEconometricModels.compile_tape(
            SymExpr[se], Dict(:x => 1), Dict{Symbol,Int}(), Dict(:p => 1);
            n_endog=1, n_exog=0, n_params=1)
        F = residual(k, [0.002], [0.0], [0.0], Float64[], [-79.0])
        @test F[1] ≈ expm1(-79.0 * 0.002) / (-79.0) rtol=1e-12
        F0 = residual(k, [0.002], [0.0], [0.0], Float64[], [0.0])
        @test F0[1] ≈ 0.002 atol=1e-14
    end

    # =========================================================================
    # 2. @optimize recursive=EpsteinZin & inline 𝔼[V^(1-γ)]^(1/(1-γ)) lifting
    # =========================================================================
    @testset "@optimize recursive=EpsteinZin CRRA limit, γ=1/ψ=1 limits & extreme γ" begin
        # (a) CRRA baseline via standard @optimize
        m_crra = @model CRRARBC_EZTest begin
            @parameters begin
                β = 0.99
                σ = 2.0
                α = 0.36
                δ = 0.025
                ρ = 0.95
                σ_z = 0.01
            end
            @variables C, K, z
            @shocks begin
                ε_z ~ Normal(0, σ_z)
            end
            @optimize begin
                @objective discount=β flow=(C[t]^(1 - σ) / (1 - σ))
                @choose C, K
                @subject_to begin
                    :resource => C[t] + K[t] = exp(z[t]) * K[t - 1]^α + (1 - δ) * K[t - 1]
                end
            end
            @equations begin
                :tfp => z[t] = ρ * z[t - 1] + ε_z[t]
            end
            @steady_state begin
                z = 0.0
                K = ((1 / β - 1 + δ) / α)^(1 / (α - 1))
                C = K^α - δ * K
            end
        end

        # (b) Epstein-Zin with γ = σ = 2.0 and ψ = 1 / σ = 0.5 MUST reduce identically to CRRA
        m_ez_crra = @model EZRBC_CRRALimit begin
            @parameters begin
                β = 0.99
                γ = 2.0
                ψ = 0.5
                α = 0.36
                δ = 0.025
                ρ = 0.95
                σ_z = 0.01
            end
            @variables C, K, z
            @shocks begin
                ε_z ~ Normal(0, σ_z)
            end
            @optimize begin
                @objective recursive=EpsteinZin(β, γ, ψ) flow=C[t]
                @choose C, K
                @subject_to begin
                    :resource => C[t] + K[t] = exp(z[t]) * K[t - 1]^α + (1 - δ) * K[t - 1]
                end
            end
            @equations begin
                :tfp => z[t] = ρ * z[t - 1] + ε_z[t]
            end
            @steady_state begin
                z = 0.0
                K = ((1 / β - 1 + δ) / α)^(1 / (α - 1))
                C = K^α - δ * K
            end
        end

        sol_crra = solve(m_crra; order=2)
        sol_ez_crra = solve(m_ez_crra; order=2)
        @test is_determined(sol_crra)
        @test is_determined(sol_ez_crra)

        irf_crra = irf(sol_crra, 15)
        irf_ez = irf(sol_ez_crra, 15)
        @test irf_ez.values ≈ irf_crra.values atol=1e-10

        # Order-2 stochastic steady states must also match between EZ (γ=1/ψ) and CRRA
        sss_crra = stochastic_steady_state(sol_crra)
        sss_ez = stochastic_steady_state(sol_ez_crra)
        @test sss_ez.values ≈ sss_crra.values atol=1e-9

        # (c) Smooth unit limits: γ = 1.0 and ψ = 1.0 (log aggregator & expected-log CE)
        m_unit = update_params(m_ez_crra; γ=1.0, ψ=1.0)
        sol_unit = solve(m_unit; order=3)
        @test is_determined(sol_unit)
        @test all(isfinite, sol_unit.hxxx)
        @test all(isfinite, sol_unit.gxxx)

        # (d) Extreme risk aversion γ = 80, σ_z = 0.05 without overflow or NaN
        m_high = Presets.caldara_ez_rbc(; gamma=80.0, psi=1.5, sigma_z=0.05)
        sol_high = solve(m_high; order=3)
        @test is_determined(sol_high)
        @test all(isfinite, sol_high.hxxx)
        @test all(isfinite, sol_high.gxxx)
        @test all(isfinite, sol_high.hσσx)
        @test all(isfinite, sol_high.gσσx)
        sss_high = stochastic_steady_state(sol_high)
        @test sss_high.converged
        @test sss_high.residual_norm < 1e-10
        # High risk aversion builds precautionary capital stock (K_sss > K_det)
        k_idx = findfirst(==("K"), sss_high.varnames)
        @test sss_high.deviations[k_idx] > 0.0

        # (e) Inline textbook 𝔼[V[t+1]^(1 - γ)]^(1 / (1 - γ)) lowering at γ = 80
        m_inline = @model InlineEZCE begin
            @parameters begin
                β = 0.99
                γ = 80.0
                ρ = 0.9
                σ = 0.02
            end
            @variables V, μ, z
            @shocks begin
                ε ~ Normal(0, σ)
            end
            @equations begin
                :ce  => μ[t] = 𝔼[V[t + 1]^(1 - γ)]^(1 / (1 - γ))
                :val => log(V[t]) = (1 - β) * z[t] + β * log(μ[t])
                :sh  => z[t] = ρ * z[t - 1] + ε[t]
            end
            @steady_state begin
                z = 0.0
                V = 1.0
                μ = 1.0
            end
        end
        sol_inl = solve(m_inline; order=3)
        @test is_determined(sol_inl)
        @test all(isfinite, sol_inl.gσσ)
        @test all(isfinite, sol_inl.gxxx)
        # Risk-averse certainty equivalent lies strictly below expected value (μ_sss < V_sss)
        sss_inl = stochastic_steady_state(sol_inl)
        @test sss_inl.values[findfirst(==("μ"), sss_inl.varnames)] <
              sss_inl.values[findfirst(==("V"), sss_inl.varnames)]

        # (f) JLD2 v2 serialization round-trip of recursive EZ Economy
        tmp_path = joinpath(mktempdir(), "ez_econ.jld2")
        save_model(m_ez_crra, tmp_path)
        m_loaded = load_model(tmp_path)
        @test m_loaded isa Economy
        @test m_loaded.ir == m_ez_crra.ir
        sol_loaded = solve(m_loaded; order=2)
        @test sol_loaded.gx ≈ sol_ez_crra.gx atol=1e-12
    end

    # =========================================================================
    # 3. Sparse per-equation derivative parity & exact order-3 SV verification
    # =========================================================================
    @testset "Sparse higher-order derivative parity & exact order-3 SV analytical check" begin
        # Exact analytical stochastic-volatility benchmark:
        #   x[t] = ρ_x * x[t-1] + (σ_bar + s[t-1]) * ε_x[t]
        #   s[t] = ρ_s * s[t-1] + σ_s * ε_s[t]
        #   z[t] = E_t[exp(x[t+1])]  =>  ∂³z / (∂σ² ∂s_{t-1}) = 2 * σ_bar * ρ_s
        m_sv = @model ExactSVTest begin
            @parameters begin
                ρ_x = 0.8
                ρ_s = 0.7
                σ_bar = 0.05
                σ_s = 0.01
            end
            @variables x, s, z
            @shocks begin
                ε_x ~ Normal(0, 1.0)
                ε_s ~ Normal(0, σ_s)
            end
            @equations begin
                :x_law => x[t] = ρ_x * x[t - 1] + (σ_bar + s[t - 1]) * ε_x[t]
                :s_law => s[t] = ρ_s * s[t - 1] + ε_s[t]
                :z_def => z[t] = exp(x[t + 1])
            end
            @steady_state begin
                x = 0.0
                s = 0.0
                z = 1.0
            end
        end

        ss_sv = steady_state(m_sv)
        spec_sv = MacroEconometricModels._economy_to_compiled_spec(m_sv, ss_sv)

        # Verify sparse Hessian and 3rd derivative match dense stacked ForwardDiff to machine precision
        H_sparse = MacroEconometricModels._full_hessian(spec_sv, spec_sv.steady_state)
        D3_sparse = MacroEconometricModels._full_third(spec_sv, spec_sv.steady_state)
        R_fn = MacroEconometricModels._stacked_residual(spec_sv)
        v0 = vcat(spec_sv.steady_state, spec_sv.steady_state, spec_sv.steady_state, zeros(spec_sv.n_exog))
        n = spec_sv.n_endog
        N = 3n + spec_sv.n_exog
        cfg1 = ForwardDiff.JacobianConfig(nothing, v0, ForwardDiff.Chunk{1}())
        H_dense = reshape(ForwardDiff.jacobian(v -> vec(ForwardDiff.jacobian(R_fn, v, ForwardDiff.JacobianConfig(nothing, v, ForwardDiff.Chunk{1}()))), v0, cfg1), n, N, N)
        D3_dense = reshape(
            ForwardDiff.jacobian(
                v -> vec(ForwardDiff.jacobian(
                    w -> vec(ForwardDiff.jacobian(R_fn, w, ForwardDiff.JacobianConfig(nothing, w, ForwardDiff.Chunk{1}()))),
                    v, ForwardDiff.JacobianConfig(nothing, v, ForwardDiff.Chunk{1}()),
                )),
                v0, cfg1,
            ),
            n, N, N, N,
        )
        @test H_sparse ≈ H_dense atol=1e-12
        @test D3_sparse ≈ D3_dense atol=1e-12

        # Verify exact analytical order-3 f_σσv coefficient for volatility state s:
        # Exact Taylor expansion: z_t = 1 + ... + 0.5 * σ_bar^2 + (σ_bar * ρ_s) * s_{t-1} + ...
        # => gσσ = σ_bar^2, gσσx[z, s] = 2 * σ_bar * ρ_s
        sol_sv = solve(m_sv; order=3)
        z_ctrl = findfirst(==(findfirst(==(:z), spec_sv.endog)), sol_sv.control_indices)
        s_state = findfirst(==(findfirst(==(:s), spec_sv.endog)), sol_sv.state_indices)
        x_state = findfirst(==(findfirst(==(:x), spec_sv.endog)), sol_sv.state_indices)
        @test sol_sv.gσσ[z_ctrl] ≈ 0.05^2 atol=1e-12
        @test sol_sv.gσσx[z_ctrl, s_state] ≈ 2.0 * 0.05 * 0.7 atol=1e-12
        @test sol_sv.gσσx[z_ctrl, x_state] ≈ (0.05^2) * (0.8^2) atol=1e-12

        # Exact analytical forward-state order-3 check where f_f * G_state != 0:
        #   x[t] = ρ * x[t-1] + σ * ε[t]
        #   y[t] = exp(x[t+1])   (also referenced as y[t-1] in w[t] = y[t-1], so y is in state_idx!)
        #   q[t] = y[t+1]        => q[t] = E_t[E_{t+1}[exp(x_{t+2})]] = exp(ρ² x_t + 0.5*(1+ρ²)*σ²)
        # Exact derivatives at (x_{t-1}, ε_t) = (0, 0), σ = 0:
        #   x_t = ρ x_{t-1} + σ ε_t  =>  q_t = exp(ρ²(ρ x_{t-1} + σ ε_t) + 0.5*(1+ρ²)*σ²)
        m_fwd = @model ExactFwdStateOrder3 begin
            @parameters begin
                ρ = 0.8
                σ = 0.05
            end
            @variables x, y, w, q
            @shocks begin
                ε ~ Normal(0, σ)
            end
            @equations begin
                :x_eq => x[t] = ρ * x[t - 1] + ε[t]
                :y_eq => y[t] = exp(x[t + 1])
                :w_eq => w[t] = y[t - 1]
                :q_eq => q[t] = y[t + 1]
            end
            @steady_state begin
                x = 0.0
                y = 1.0
                w = 1.0
                q = 1.0
            end
        end
        sol_fwd = solve(m_fwd; order=3)
        q_c = findfirst(==(findfirst(==(:q), sol_fwd.spec.endog)), sol_fwd.control_indices)
        x_s = findfirst(==(findfirst(==(:x), sol_fwd.spec.endog)), sol_fwd.state_indices)
        nv_f = length(sol_fwd.state_indices) + 1
        @test sol_fwd.gσσ[q_c] ≈ (1.0 + 0.8^2) * 0.05^2 atol=1e-12
        @test sol_fwd.gxx[q_c, (x_s - 1) * nv_f + x_s] ≈ (0.8^3)^2 atol=1e-12
        @test sol_fwd.gxxx[q_c, ((x_s - 1) * nv_f + (x_s - 1)) * nv_f + x_s] ≈ (0.8^3)^3 atol=1e-12
        @test sol_fwd.gσσx[q_c, x_s] ≈ (1.0 + 0.8^2) * 0.05^2 * (0.8^3) atol=1e-12
    end

    # =========================================================================
    # 4. Full 33-variable Basu & Bundick (2017) order-3 & SSS uncertainty IRFs
    # =========================================================================
    @testset "Basu & Bundick (2017) 33-var order-3, SSS & uncertainty-shock comovement" begin
        bb = Presets.basu_bundick_2017()
        ce_bb = compile(bb)
        @test length(ce_bb.original_endog) == 33

        ss_bb = steady_state(bb)
        @test ss_bb.converged
        @test ss_bb.residual_norm < 1e-10

        sol1 = solve(bb; order=1, ss=ss_bb)
        sol3 = solve(bb; order=3, ss=ss_bb)
        @test is_determined(sol3)
        @test is_stable(sol3)
        @test all(isfinite, sol3.hxxx)
        @test all(isfinite, sol3.gxxx)
        @test all(isfinite, sol3.hσσx)
        @test all(isfinite, sol3.gσσx)

        # Stochastic steady state (both :pruned and :fixed_point)
        sss_p = stochastic_steady_state(sol3; method=:pruned)
        sss_fp = stochastic_steady_state(sol3; method=:fixed_point)
        @test sss_p.converged && sss_p.residual_norm < 1e-10
        @test sss_fp.converged && sss_fp.residual_norm < 1e-9
        @test maximum(abs, sss_p.deviations) > 1e-6

        # Order-1 IRF has zero real response to uncertainty shock eps_vol_a
        irf1 = irf(sol1, 20)
        vol_sh = findfirst(==("eps_vol_a"), irf1.shocks)
        y_idx = findfirst(==("Y"), irf1.variables)
        c_idx = findfirst(==("C"), irf1.variables)
        i_idx = findfirst(==("I"), irf1.variables)
        n_idx = findfirst(==("N"), irf1.variables)
        @test maximum(abs, irf1.values[:, y_idx, vol_sh]) < 1e-12

        # Order-3 deterministic SSS IRF reproduces contractionary uncertainty comovement:
        # higher demand volatility lowers Y, C, I, and N simultaneously
        irf_sss = irf(sol3, 20; from=:stochastic_ss)
        @test minimum(irf_sss.values[1:8, y_idx, vol_sh]) < 0.0
        @test minimum(irf_sss.values[1:8, c_idx, vol_sh]) < 0.0
        @test minimum(irf_sss.values[1:8, i_idx, vol_sh]) < 0.0
        @test minimum(irf_sss.values[1:8, n_idx, vol_sh]) < 0.0

        # report() clean output check
        io = IOBuffer()
        report(io, sss_p)
        @test occursin("Stochastic Steady State", String(take!(io)))
    end

    # =========================================================================
    # 5. Bansal & Yaron (2004), Rudebusch & Swanson (2012) & Global Smolyak
    # =========================================================================
    @testset "Bansal-Yaron (2004) analytical benchmark & Rudebusch-Swanson (2012) term premium" begin
        # Bansal & Yaron (2004) Case II (monthly, annualization=12)
        by = Presets.bansal_yaron_2004()
        sol_by1 = solve(by; order=1)
        sol_by2 = solve(by; order=2)
        @test is_determined(sol_by2)

        rng = Random.Xoshiro(12345)
        apm_by1 = asset_pricing_moments(sol_by1; sdf=:m_sdf, equity_return=:r_m,
                                        annualization=12, maturities=1:12, n_periods=4000, burnin=200, rng=rng)
        @test apm_by1.equity_premium == 0.0
        @test all(==(0.0), apm_by1.term_premia)

        rng = Random.Xoshiro(12345)
        apm_by2 = asset_pricing_moments(sol_by2; sdf=:m_sdf, equity_return=:r_m,
                                        annualization=12, maturities=[1, 6, 12],
                                        n_periods=8000, burnin=500, rng=rng)
        @test isfinite(apm_by2.rf_mean) && 0.0 < apm_by2.rf_mean < 5.0
        @test isfinite(apm_by2.equity_premium) && apm_by2.equity_premium > 2.0
        @test apm_by2.sharpe_ratio > 0.15
        @test apm_by2.hansen_jagannathan_bound >= apm_by2.sharpe_ratio - 0.1

        # Compare against analytical log-linear Bansal-Yaron (2004) equity premium (Case I homoskedastic)
        by_c1 = Presets.bansal_yaron_2004(; stochastic_volatility=false)
        sol_c1 = solve(by_c1; order=2)
        rng = Random.Xoshiro(2026)
        apm_c1 = asset_pricing_moments(sol_c1; sdf=:m_sdf, equity_return=:r_m,
                                       annualization=12, maturities=[1, 12],
                                       n_periods=8000, burnin=500, rng=rng)
        # Analytical Campbell-Shiller Case I approximation (Bansal & Yaron 2004 eq. A.8–A.11):
        # θ = (1 - γ)/(1 - 1/ψ), 1 - θ = (γ - 1/ψ)/(1 - 1/ψ),
        # κ_1 = exp(z_ss)/(1+exp(z_ss)), A_1 = (1 - 1/ψ)/(1 - κ_1 ρ), A_{1,m} = (φ_d - 1/ψ)/(1 - κ_1 ρ)
        β, γ, ψ = 0.998, 10.0, 1.5
        ρ, φ_e, σ_bar, φ_d, μ_c = 0.979, 0.044, 0.0078, 3.0, 0.0015
        rf_ss = -log(β) + μ_c / ψ
        κ1 = exp(-(rf_ss - μ_c))
        A1 = (1.0 - 1.0 / ψ) / (1.0 - κ1 * ρ)
        A1m = (φ_d - 1.0 / ψ) / (1.0 - κ1 * ρ)
        one_minus_theta = (γ - 1.0 / ψ) / (1.0 - 1.0 / ψ)
        λ_e = one_minus_theta * κ1 * A1 * φ_e
        β_me = κ1 * A1m * φ_e
        ep_analytic_ann = 1200.0 * (β_me * λ_e * σ_bar^2)
        @test abs(apm_c1.equity_premium - ep_analytic_ann) < 1.0

        # Rudebusch & Swanson (2012) nominal term premium at order 3
        rs = Presets.rudebusch_swanson_2012()
        sol_rs1 = solve(rs; order=1)
        sol_rs3 = solve(rs; order=3)
        @test is_determined(sol_rs3)
        rng = Random.Xoshiro(77)
        apm_rs1 = asset_pricing_moments(sol_rs1; sdf=:m_sdf, inflation=:pi,
                                        maturities=[1, 4, 20, 40], annualization=4,
                                        n_periods=3000, burnin=200, rng=rng)
        @test apm_rs1.nominal_term_premia !== nothing
        @test all(==(0.0), apm_rs1.nominal_term_premia)

        rng = Random.Xoshiro(77)
        apm_rs3 = asset_pricing_moments(sol_rs3; sdf=:m_sdf, inflation=:pi,
                                        maturities=[1, 4, 20, 40], annualization=4,
                                        n_periods=5000, burnin=300, rng=rng)
        @test apm_rs3.nominal_term_premia !== nothing
        @test apm_rs3.nominal_term_premia[end] > 0.0
        @test apm_rs3.nominal_term_premia[end] > apm_rs3.nominal_term_premia[1]

        io = IOBuffer()
        report(io, apm_rs3)
        rep_str = String(take!(io))
        @test occursin("Asset-Pricing Moments", rep_str)
        @test occursin("Zero-Coupon Yield Curve", rep_str)

        # Global Smolyak projection vs order-3 perturbation on 2-state recursive EZ-RBC (γ = 10, ψ = 1.5)
        ez_smol = @model EZRBCSmolyak begin
            @parameters begin
                β = 0.99
                γ = 10.0
                ψ = 1.5
                α = 0.36
                δ = 0.025
                ρ = 0.95
                σ_z = 0.01
            end
            @variables C, K, z
            @shocks begin
                ε_z ~ Normal(0, σ_z)
            end
            @optimize begin
                @objective recursive=EpsteinZin(β, γ, ψ) flow=C[t]
                @choose C, K
                @subject_to begin
                    :resource => C[t] + K[t] = exp(z[t]) * K[t - 1]^α + (1 - δ) * K[t - 1]
                end
            end
            @equations begin
                :tfp => z[t] = ρ * z[t - 1] + ε_z[t]
            end
            @steady_state begin
                z = 0.0
                K = ((1 / β - 1 + δ) / α)^(1 / (α - 1))
                C = K^α - δ * K
            end
        end
        sol_p3 = solve(ez_smol; order=3)
        proj_sol = collocation_solver(ez_smol; grid=:smolyak, smolyak_mu=2, n_quad=3, max_iter=80, tol=1e-7)
        @test proj_sol.converged
        c_idx_p = findfirst(==(:C), sol_p3.spec.endog)
        c_ctrl_p = findfirst(==(c_idx_p), sol_p3.control_indices)
        x_ss = sol_p3.steady_state[sol_p3.state_indices]
        c_proj_ss = evaluate_policy(proj_sol, x_ss)[c_ctrl_p]
        sss_p3 = stochastic_steady_state(sol_p3)
        c_p3_ss = sss_p3.values[findfirst(==("C"), sss_p3.varnames)]
        @test abs(c_proj_ss - c_p3_ss) / abs(c_p3_ss) < 0.02
    end
end
