# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using LinearAlgebra
using Random
using SparseArrays
using MacroEconometricModels

const _M = MacroEconometricModels
const _FD = _M.ForwardDiff

@testset "Auto-NSSS Symbolic Planner & Cached Steady-State Engine" begin

    # =========================================================================
    # 1. Algebraic simplification, 0/0 safety & zero-coefficient guards
    # =========================================================================
    @testset "Symbolic simplification & zero false-cancellation (0/0 safety)" begin
        # Identities, offset collapse, shock annihilation, ratio & power cancellations
        x0 = _M.sym_var(:x, 0)
        x_lead = _M.sym_var(:x, 1)
        x_lag = _M.sym_var(:x, -1)
        eps_z = _M.sym_shock(:ε, 0)
        p_a = _M.sym_param(:α)
        p_b = _M.sym_param(:β)

        @test _M._ss_simplify(_M._ss_collapse(_M.sym_call(:-, x_lead, x_lag))) == _M.sym_const(0.0)
        @test _M._ss_simplify(_M._ss_collapse(_M.sym_call(:+, x0, eps_z))) == x0
        @test _M._ss_simplify(_M._ss_collapse(_M.sym_call(:/, x_lead, x_lag))) == _M.sym_const(1.0)
        @test _M._ss_simplify(_M._ss_collapse(
            _M.sym_call(:^, _M.sym_call(:/, x_lead, x0), p_a))) == _M.sym_const(1.0)
        @test _M._ss_simplify(_M._ss_collapse(
            _M.sym_call(:-, _M.sym_call(:log, x_lead), _M.sym_call(:log, x_lag)))) == _M.sym_const(0.0)
        @test _M._ss_simplify(_M.sym_call(:log, _M.sym_const(1.0))) == _M.sym_const(0.0)
        @test _M._ss_simplify(_M.sym_call(:exp, _M.sym_const(0.0))) == _M.sym_const(1.0)
        @test _M._ss_simplify(_M.sym_call(:+, _M.sym_call(:*, p_a, x0), _M.sym_call(:*, p_b, x0))) isa _M.SymExpr

        # 0/0 safety: zero-target parameter + variable-coupled product A(y)*v = 0
        # Must NOT manufacture v = 0 or divide by zero-valued target parameter.
        econ_zero_guard = @model AutoNSSSZeroGuard begin
            @parameters begin
                β = 0.99
                θ = 6.0
                ξ = 0.75
                bfy_target = 0.0
                g_adj = 0.01
                ρ_r = 0.8
            end
            @variables P_reset P_agg MC H_tot F_num G_den BF RER RP GammaB
            @shocks ε_r ~ Normal(0, 0.01)
            @equations begin
                RP[t] = ρ_r * RP[t-1] + ε_r[t]
                GammaB[t] = 0.0
                # Zero-target bond portfolio adjustment: must isolate BF = 0, NOT RER = 0/0!
                GammaB[t] = g_adj * (exp(RER[t] * BF[t] / (P_agg[t] * H_tot[t]) - bfy_target) - 1.0) - RP[t]
                RER[t] = 1.0 + 0.1 * BF[t]
                # Calvo pricing: substituting F_num and G_den yields ((θ-1)/θ*P_reset - MC)*H_tot = 0;
                # must NEVER collapse H_tot to 0.0!
                P_agg[t]^(1.0 - θ) = (1.0 - ξ) * P_reset[t]^(1.0 - θ) + ξ * P_agg[t-1]^(1.0 - θ)
                P_reset[t] / P_agg[t] = (θ / (θ - 1.0)) * F_num[t] / G_den[t]
                F_num[t] = MC[t] * H_tot[t] + β * ξ * F_num[t+1]
                G_den[t] = P_agg[t] * H_tot[t] + β * ξ * G_den[t+1]
                P_agg[t] = 1.0
                H_tot[t] = 2.5 + 0.5 * MC[t]
            end
        end

        ce_zg = _M._ensure_compiled(econ_zero_guard)
        plan_zg = _M.build_ss_plan(ce_zg)
        @test plan_zg.valid
        ss_zg = steady_state(econ_zero_guard)
        @test ss_zg.converged
        @test ss_zg.residual_norm < 1e-10
        idx_zg = ce_zg.endog_index
        mc_true = (6.0 - 1.0) / 6.0
        h_true = 2.5 + 0.5 * mc_true
        @test ss_zg.values[idx_zg[:BF]] ≈ 0.0 atol = 1e-12
        @test ss_zg.values[idx_zg[:RER]] ≈ 1.0 atol = 1e-12
        @test ss_zg.values[idx_zg[:MC]] ≈ mc_true atol = 1e-10
        @test ss_zg.values[idx_zg[:H_tot]] ≈ h_true atol = 1e-10
        @test ss_zg.values[idx_zg[:P_reset]] ≈ 1.0 atol = 1e-10
        @test ss_zg.values[idx_zg[:F_num]] ≈ mc_true * h_true / (1.0 - 0.99 * 0.75) atol = 1e-10
        @test ss_zg.values[idx_zg[:G_den]] ≈ h_true / (1.0 - 0.99 * 0.75) atol = 1e-10

        # Parameter-parametric check: shifting bfy_target away from 0 reuses same plan cleanly
        econ_zg2 = update_params(econ_zero_guard, :bfy_target => 0.05)
        @test econ_zg2.compiled.ss_plan_cache === ce_zg.ss_plan_cache
        ss_zg2 = steady_state(econ_zg2)
        @test ss_zg2.converged
        @test ss_zg2.residual_norm < 1e-10
        @test ss_zg2.values[idx_zg[:BF]] > 0.01

        # Baseline-zero numerator guard on reciprocal term: C/(1 + v) + D = 0 with C == 0 at SS
        econ_recip = @model AutoNSSSRecipGuard begin
            @parameters g0 = 0.02 gam2 = 5.0 ϕ_π = 1.5
            @variables g_inv pi_c q_val r_nom
            @shocks ε_g
            @equations begin
                g_inv[t] = g0 + 0.5 * (g_inv[t-1] - g0) + ε_g[t]
                q_val[t] = 1.0 + gam2 * (g_inv[t] - g0) - (gam2 / (1.0 + r_nom[t])) * (g_inv[t+1] - g0)
                r_nom[t] = 0.01 + pi_c[t]
                r_nom[t] = 0.01 + g0 + ϕ_π * (pi_c[t] - g0)
            end
        end
        ss_rec = steady_state(econ_recip)
        @test ss_rec.converged
        @test ss_rec.residual_norm < 1e-10
        idx_rec = _M._ensure_compiled(econ_recip).endog_index
        @test ss_rec.values[idx_rec[:g_inv]] ≈ 0.02 atol = 1e-12
        @test ss_rec.values[idx_rec[:q_val]] ≈ 1.0 atol = 1e-12
        @test ss_rec.values[idx_rec[:pi_c]] ≈ 0.02 atol = 1e-12
        @test ss_rec.values[idx_rec[:r_nom]] ≈ 0.03 atol = 1e-12
    end

    # =========================================================================
    # 2. Closed-form peeling, AST domain inference & affine linear blocks
    # =========================================================================
    @testset "Closed-form peeling, AST domains & affine linear blocks" begin
        # Combined affine, log/exp, power, monomial ratio, unit-interval & negative log-ratio vars
        econ_peel = @model AutoNSSSPeelDomains begin
            @parameters begin
                ρ_z = 0.9
                ρ_a = 0.85
                a_bar = 1.2
                α = 0.35
                η = 0.5
                c_shift = -0.4
            end
            @variables z_ar a_tfp k_pow x_mon l_unit log_neg y_out
            @shocks ε_z ε_a
            @equations begin
                z_ar[t] = ρ_z * z_ar[t-1] + ε_z[t]
                log(a_tfp[t]) = (1.0 - ρ_a) * log(a_bar) + ρ_a * log(a_tfp[t-1]) + ε_a[t]
                k_pow[t]^(1.0 - α) = a_tfp[t] * 2.0
                x_mon[t] = 3.0 * x_mon[t]^η
                (1.0 - l_unit[t])^0.5 = 0.8
                exp(log_neg[t]) = exp(c_shift) * (a_tfp[t] / a_bar)
                y_out[t] = a_tfp[t] * k_pow[t]^α * l_unit[t]^(1.0 - α) + exp(log_neg[t]) + z_ar[t]
            end
        end

        ce_p = _M._ensure_compiled(econ_peel)
        plan_p = _M.build_ss_plan(ce_p)
        @test plan_p.valid
        @test plan_p.all_closed_form
        idx_p = ce_p.endog_index
        @test plan_p.domains[idx_p[:z_ar]].kind === :free
        @test plan_p.domains[idx_p[:a_tfp]].kind === :positive
        @test plan_p.domains[idx_p[:k_pow]].kind === :positive
        @test plan_p.domains[idx_p[:l_unit]].kind in (:positive, :unit)
        @test plan_p.domains[idx_p[:log_neg]].kind === :free

        ss_p = steady_state(econ_peel)
        @test ss_p.converged
        @test ss_p.residual_norm < 1e-12
        @test ss_p.values[idx_p[:z_ar]] ≈ 0.0 atol = 1e-12
        @test ss_p.values[idx_p[:a_tfp]] ≈ 1.2 atol = 1e-12
        @test ss_p.values[idx_p[:k_pow]] ≈ (2.4)^(1.0 / 0.65) atol = 1e-11
        @test ss_p.values[idx_p[:x_mon]] ≈ 9.0 atol = 1e-11
        @test ss_p.values[idx_p[:l_unit]] ≈ 0.36 atol = 1e-12
        @test ss_p.values[idx_p[:log_neg]] ≈ -0.4 atol = 1e-12

        # Coupled non-homogeneous linear system (NOT declared linear=true): must build :linear_block with symJ
        econ_lin_coupled = @model AutoNSSSLinearBlock begin
            @parameters a11 = 0.4 a12 = 0.25 a21 = 0.3 a22 = 0.5 c1 = 1.2 c2 = -0.8
            @variables x1 x2 x3
            @shocks ε
            @equations begin
                x1[t] = c1 + a11 * x1[t-1] + a12 * x2[t+1] + ε[t]
                x2[t] = c2 + a21 * x1[t] + a22 * x2[t-1]
                x3[t] = 2.0 * x1[t] - x2[t]
            end
        end
        ce_lc = _M._ensure_compiled(econ_lin_coupled)
        plan_lc = _M.build_ss_plan(ce_lc)
        @test plan_lc.valid
        @test any(s -> s.kind === :linear_block && s.jac_nz_tape !== nothing, plan_lc.steps)
        ss_lc = steady_state(econ_lin_coupled)
        @test ss_lc.converged
        @test ss_lc.residual_norm < 1e-12
        A_ref = [1.0 - 0.4 -0.25; -0.3 1.0 - 0.5]
        x12_ref = A_ref \ [1.2, -0.8]
        idx_lc = ce_lc.endog_index
        @test ss_lc.values[idx_lc[:x1]] ≈ x12_ref[1] atol = 1e-12
        @test ss_lc.values[idx_lc[:x2]] ≈ x12_ref[2] atol = 1e-12
        @test ss_lc.values[idx_lc[:x3]] ≈ 2.0 * x12_ref[1] - x12_ref[2] atol = 1e-12

        # Homogeneous zero linear model without linear=true: fast exact zero solve
        econ_hom = @model AutoNSSSHomZero begin
            @parameters ρ1 = 0.7 ρ2 = 0.6 κ = 0.2
            @variables y π r
            @shocks ε
            @equations begin
                y[t] = ρ1 * y[t-1] - 0.5 * (r[t] - π[t+1]) + ε[t]
                π[t] = ρ2 * π[t+1] + κ * y[t]
                r[t] = 1.5 * π[t] + 0.125 * y[t]
            end
        end
        ce_hom = _M._ensure_compiled(econ_hom)
        plan_hom = _M.build_ss_plan(ce_hom)
        @test plan_hom.valid
        @test plan_hom.all_zero_homogeneous || any(s -> s.kind === :linear_block && s.is_homogeneous, plan_hom.steps)
        ss_hom = steady_state(econ_hom)
        @test ss_hom.converged
        @test ss_hom.residual_norm == 0.0
        @test all(iszero, ss_hom.values)
    end

    # =========================================================================
    # 3. Recursive utility RBC (Epstein-Zin-Weil archetype, no @steady_state)
    # =========================================================================
    @testset "Recursive utility RBC (high risk aversion, unit labor domain)" begin
        econ_ez = @model AutoNSSSRecursiveRBC begin
            @parameters begin
                β = 0.991
                ζ = 0.30
                δ = 0.0196
                ψ = 0.5
                γ = 40.0
                λ = 0.95
                ρ_σ = 0.90
                σ_bar = 0.021
                η_σ = 0.001
                k_l_ss := ((1.0 / β - 1.0 + δ) / ζ)^(1.0 / (ζ - 1.0))
                y_l_ss := k_l_ss^ζ
                c_l_ss := y_l_ss - δ * k_l_ss
                ν := 1.0 / (1.0 + (1.0 - ζ) * y_l_ss * (2.0 / 3.0) / (c_l_ss * (1.0 / 3.0)))
            end
            @variables V c l s z k Rk SDF Rf i_inv σ_v y
            @shocks begin
                ε_z ~ Normal(0, 1.0)
                ε_σ ~ Normal(0, 1.0)
            end
            @equations begin
                V[t] = ((1.0 - β) * (c[t]^ν * (1.0 - l[t])^(1.0 - ν))^(1.0 - 1.0 / ψ) +
                        β * V[t+1]^(1.0 - 1.0 / ψ))^(1.0 / (1.0 - 1.0 / ψ))
                exp(s[t]) = V[t+1]^(1.0 - γ)
                1.0 = ((1.0 + ζ * exp(z[t+1]) * k[t]^(ζ - 1.0) * l[t+1]^(1.0 - ζ) - δ) * c[t] * β *
                       (((1.0 - l[t+1]) / (1.0 - l[t]))^(1.0 - ν) * (c[t+1] / c[t])^ν)^(1.0 - 1.0 / ψ)) / c[t+1]
                Rk[t] = ζ * exp(z[t+1]) * k[t]^(ζ - 1.0) * l[t+1]^(1.0 - ζ) - δ
                SDF[t] = (c[t] * β * (((1.0 - l[t+1]) / (1.0 - l[t]))^(1.0 - ν) * (c[t+1] / c[t])^ν)^(1.0 - 1.0 / ψ)) / c[t+1]
                1.0 + Rf[t] = 1.0 / SDF[t]
                ((1.0 - ν) / ν) * c[t] / (1.0 - l[t]) = (1.0 - ζ) * exp(z[t]) * k[t-1]^ζ * l[t]^(-ζ)
                c[t] + i_inv[t] = exp(z[t]) * k[t-1]^ζ * l[t]^(1.0 - ζ)
                k[t] = i_inv[t] + (1.0 - δ) * k[t-1]
                z[t] = λ * z[t-1] + σ_v[t] * ε_z[t]
                y[t] = exp(z[t]) * k[t-1]^ζ * l[t]^(1.0 - ζ)
                log(σ_v[t]) = (1.0 - ρ_σ) * log(σ_bar) + ρ_σ * log(σ_v[t-1]) + η_σ * ε_σ[t]
            end
        end

        ce_ez = _M._ensure_compiled(econ_ez)
        plan_ez = _M.build_ss_plan(ce_ez)
        @test plan_ez.valid
        idx_ez = ce_ez.endog_index
        @test plan_ez.domains[idx_ez[:l]].kind === :unit
        @test plan_ez.domains[idx_ez[:V]].kind === :positive

        ss_ez = steady_state(econ_ez)
        @test ss_ez.converged
        # Exact analytical reference
        β = 0.991; ζ = 0.30; δ = 0.0196; γ = 40.0
        kl = ((1.0 / β - 1.0 + δ) / ζ)^(1.0 / (ζ - 1.0))
        yl = kl^ζ
        cl = yl - δ * kl
        ν_v = 1.0 / (1.0 + (1.0 - ζ) * yl * (2.0 / 3.0) / (cl * (1.0 / 3.0)))
        l_ref = 1.0 / 3.0
        c_ref = cl * l_ref
        k_ref = kl * l_ref
        V_ref = c_ref^ν_v * (1.0 - l_ref)^(1.0 - ν_v)
        s_ref = log(V_ref^(1.0 - γ))

        @test ss_ez.values[idx_ez[:l]] ≈ l_ref atol = 1e-11
        @test ss_ez.values[idx_ez[:c]] ≈ c_ref atol = 1e-11
        @test ss_ez.values[idx_ez[:k]] ≈ k_ref atol = 1e-10
        @test ss_ez.values[idx_ez[:V]] ≈ V_ref atol = 1e-11
        @test ss_ez.values[idx_ez[:s]] ≈ s_ref atol = 1e-11
        @test ss_ez.values[idx_ez[:SDF]] ≈ β atol = 1e-12
        @test ss_ez.values[idx_ez[:z]] ≈ 0.0 atol = 1e-12
        @test ss_ez.values[idx_ez[:σ_v]] ≈ 0.021 atol = 1e-12
    end

    # =========================================================================
    # 4. Nonlinear NK with Calvo dispersion, utilization & SCC tearing
    # =========================================================================
    @testset "Nonlinear NK with Calvo pricing, capital utilization & tearing" begin
        econ_nk = @model AutoNSSSNonlinearNK begin
            @parameters begin
                β = 0.99
                α = 0.33
                δ = 0.025
                σ_c = 1.5
                φ = 1.5
                θ_p = 0.75
                ϵ_p = 6.0
                ϕ_π = 1.5
                ϕ_y = 0.125
                π_bar = 1.005
                γ_u2 = 0.05
                ϕ_I = 4.0
                ρ_a = 0.90
                r_k_bar := 1.0 / β - 1.0 + δ
                mc_ref := (ϵ_p - 1.0) / ϵ_p
                kl_ref := (mc_ref * α / r_k_bar)^(1.0 / (1.0 - α))
                w_ref := mc_ref * (1.0 - α) * kl_ref^α
                cy_ref := 1.0 - δ * kl_ref^(1.0 - α)
                l_ref := (w_ref / (cy_ref * kl_ref^α)^σ_c)^(1.0 / (σ_c + φ))
                y_ref := kl_ref^α * l_ref
            end
            @variables Y C I_inv K Kp u_cap a_u q_tok Rk W L R_nom Pi Pi_star S_disp MC x1 x2 A_tfp
            @shocks ε_a ~ Normal(0, 0.01)
            @equations begin
                log(A_tfp[t]) = ρ_a * log(A_tfp[t-1]) + ε_a[t]
                # Euler & Taylor rule
                1.0 = β * (C[t+1] / C[t])^(-σ_c) * R_nom[t] / Pi[t+1]
                R_nom[t] = (π_bar / β) * (Pi[t] / π_bar)^ϕ_π * (Y[t] / y_ref)^ϕ_y
                # Capital utilization & Tobin's q
                a_u[t] = r_k_bar * (u_cap[t] - 1.0) + 0.5 * γ_u2 * (u_cap[t] - 1.0)^2
                Rk[t] = r_k_bar + γ_u2 * (u_cap[t] - 1.0)
                q_tok[t] = 1.0 + ϕ_I * (I_inv[t] / I_inv[t-1] - 1.0) * (I_inv[t] / I_inv[t-1]) -
                           β * (C[t+1] / C[t])^(-σ_c) * ϕ_I * (I_inv[t+1] / I_inv[t] - 1.0) * (I_inv[t+1] / I_inv[t])^2
                q_tok[t] = β * (C[t+1] / C[t])^(-σ_c) * (Rk[t+1] * u_cap[t+1] - a_u[t+1] + (1.0 - δ) * q_tok[t+1])
                K[t] = u_cap[t] * Kp[t-1]
                Kp[t] = (1.0 - δ) * Kp[t-1] + I_inv[t]
                # Production, factor prices & resource constraint
                Y[t] * S_disp[t] = A_tfp[t] * K[t]^α * L[t]^(1.0 - α)
                Rk[t] = MC[t] * α * Y[t] * S_disp[t] / K[t]
                W[t] = MC[t] * (1.0 - α) * Y[t] * S_disp[t] / L[t]
                W[t] = C[t]^σ_c * L[t]^φ
                Y[t] = C[t] + I_inv[t] + a_u[t] * Kp[t-1]
                # Calvo pricing & price dispersion
                1.0 = θ_p * (Pi[t] / π_bar)^(ϵ_p - 1.0) + (1.0 - θ_p) * Pi_star[t]^(1.0 - ϵ_p)
                S_disp[t] = (1.0 - θ_p) * Pi_star[t]^(-ϵ_p) + θ_p * (Pi[t] / π_bar)^ϵ_p * S_disp[t-1]
                Pi_star[t] = (ϵ_p / (ϵ_p - 1.0)) * x1[t] / x2[t]
                x1[t] = MC[t] * Y[t] * C[t]^(-σ_c) + β * θ_p * (Pi[t+1] / π_bar)^ϵ_p * x1[t+1]
                x2[t] = Y[t] * C[t]^(-σ_c) + β * θ_p * (Pi[t+1] / π_bar)^(ϵ_p - 1.0) * x2[t+1]
            end
        end

        ce_nk = _M._ensure_compiled(econ_nk)
        plan_nk = _M.build_ss_plan(ce_nk)
        @test plan_nk.valid
        # Verify tearing strictly reduces the coupled nonlinear core
        torn_steps = filter(s -> s.kind === :torn_nonlinear, plan_nk.steps)
        @test all(s -> length(s.tear_vars) < length(s.vars), torn_steps)

        ss_nk = steady_state(econ_nk)
        @test ss_nk.converged
        @test ss_nk.residual_norm < 1e-10
        idx_nk = ce_nk.endog_index
        β = 0.99; α = 0.33; δ = 0.025; σ_c = 1.5; φ = 1.5; ϵ_p = 6.0; π_bar = 1.005
        rk_a = 1.0 / β - 1.0 + δ
        mc_a = (ϵ_p - 1.0) / ϵ_p
        kl_a = (mc_a * α / rk_a)^(1.0 / (1.0 - α))
        w_a = mc_a * (1.0 - α) * kl_a^α
        cy_a = 1.0 - δ * kl_a^(1.0 - α)
        l_a = (w_a / (cy_a * kl_a^α)^σ_c)^(1.0 / (σ_c + φ))
        y_a = kl_a^α * l_a

        @test ss_nk.values[idx_nk[:Pi]] ≈ π_bar atol = 1e-10
        @test ss_nk.values[idx_nk[:Pi_star]] ≈ 1.0 atol = 1e-10
        @test ss_nk.values[idx_nk[:S_disp]] ≈ 1.0 atol = 1e-10
        @test ss_nk.values[idx_nk[:u_cap]] ≈ 1.0 atol = 1e-10
        @test ss_nk.values[idx_nk[:a_u]] ≈ 0.0 atol = 1e-10
        @test ss_nk.values[idx_nk[:q_tok]] ≈ 1.0 atol = 1e-10
        @test ss_nk.values[idx_nk[:MC]] ≈ mc_a atol = 1e-10
        @test ss_nk.values[idx_nk[:W]] ≈ w_a atol = 1e-10
        @test ss_nk.values[idx_nk[:L]] ≈ l_a atol = 1e-10
        @test ss_nk.values[idx_nk[:Y]] ≈ y_a atol = 1e-10
    end

    # =========================================================================
    # 5. Two-region open-economy DSGE (CES aggregators, zero NFA, negative transfers)
    # =========================================================================
    @testset "Two-region coupled steady state (CES bundles, zero NFA & negative transfers)" begin
        econ_2r = @model AutoNSSSTwoRegion begin
            @parameters begin
                β = 0.99
                α = 0.30
                δ = 0.025
                σ_c = 1.5
                ζ_l = 1.5
                μ_c = 1.5
                ν_h = 0.80
                ν_f = 0.85
                θ = 6.0
                ξ = 0.75
                g_share = 0.18
                τ_c = 0.15
                bf_target = 0.0
                γ_b = 0.01
                γ_u2 = 0.01
                r_k_bar := 1.0 / β - 1.0 + δ
            end
            @variables begin
                # Home region
                H_Y, H_C, H_HC, H_IMC, H_K, H_I, H_L, H_U, H_GU, H_GUD, H_Q, H_PI, H_RK, H_W, H_MC
                H_PH, H_PHT, H_FH, H_GH, H_PIM, H_T, H_BF
                # Foreign region + real exchange rate
                F_Y, F_C, F_HC, F_IMC, F_K, F_I, F_L, F_U, F_GU, F_GUD, F_Q, F_PI, F_RK, F_W, F_MC
                F_PH, F_PHT, F_FH, F_GH, F_PIM, F_T, RER
            end
            @shocks ε_h ε_f
            @equations begin
                # Home utilization & Tobin's q (H_PI = H_Q -> H_Q cancels -> H_U = 1)
                H_PI[t] = H_Q[t]
                H_RK[t] = H_GUD[t] * H_PI[t]
                H_GU[t] = r_k_bar * (H_U[t] - 1.0) + 0.5 * γ_u2 * (H_U[t] - 1.0)^2
                H_GUD[t] = r_k_bar + γ_u2 * (H_U[t] - 1.0)
                H_Q[t] = β * (H_RK[t+1] * H_U[t+1] - H_GU[t+1] * H_PI[t+1] + (1.0 - δ) * H_Q[t+1])
                H_PI[t] = H_PH[t]
                # Home production, Calvo pricing & CES consumption bundle (forward positive CES sum!)
                H_K[t] = (1.0 - δ) * H_K[t-1] + H_I[t]
                H_Y[t] = (H_U[t] * H_K[t-1])^α * H_L[t]^(1.0 - α) + 0.0 * ε_h[t]
                H_RK[t] = H_MC[t] * α * H_Y[t] / (H_U[t] * H_K[t-1])
                H_W[t] = H_MC[t] * (1.0 - α) * H_Y[t] / H_L[t]
                H_PH[t]^(1.0 - θ) = (1.0 - ξ) * H_PHT[t]^(1.0 - θ) + ξ * H_PH[t-1]^(1.0 - θ)
                H_PHT[t] / H_PH[t] = (θ / (θ - 1.0)) * H_FH[t] / H_GH[t]
                H_FH[t] = H_MC[t] * H_Y[t] + β * ξ * H_FH[t+1]
                H_GH[t] = H_PH[t] * H_Y[t] + β * ξ * H_GH[t+1]
                H_C[t]^((μ_c - 1.0) / μ_c) = ν_h^(1.0 / μ_c) * H_HC[t]^((μ_c - 1.0) / μ_c) +
                                             (1.0 - ν_h)^(1.0 / μ_c) * H_IMC[t]^((μ_c - 1.0) / μ_c)
                H_HC[t] = ν_h * H_PH[t]^(-μ_c) * H_C[t]
                H_IMC[t] = (1.0 - ν_h) * H_PIM[t]^(-μ_c) * H_C[t]
                H_W[t] = (1.0 + τ_c) * H_C[t]^σ_c * H_L[t]^ζ_l
                H_Y[t] = H_HC[t] + F_IMC[t] + H_I[t] + g_share * H_Y[t] + H_GU[t] * H_K[t-1]
                # Lump-sum transfer (negative in SS because τ_c * C > g_share * Y - surplus)
                H_T[t] = g_share * H_PH[t] * H_Y[t] - τ_c * H_C[t] - 0.15 * H_PH[t] * H_Y[t]
                # Zero-target NFA portfolio friction (must NOT divide by bf_target = 0!)
                0.0 = γ_b * (exp(RER[t] * H_BF[t] / (H_PH[t] * H_Y[t]) - bf_target) - 1.0)

                # Foreign region (asymmetric home bias ν_f = 0.85)
                F_PI[t] = F_Q[t]
                F_RK[t] = F_GUD[t] * F_PI[t]
                F_GU[t] = r_k_bar * (F_U[t] - 1.0) + 0.5 * γ_u2 * (F_U[t] - 1.0)^2
                F_GUD[t] = r_k_bar + γ_u2 * (F_U[t] - 1.0)
                F_Q[t] = β * (F_RK[t+1] * F_U[t+1] - F_GU[t+1] * F_PI[t+1] + (1.0 - δ) * F_Q[t+1])
                F_PI[t] = F_PH[t]
                F_K[t] = (1.0 - δ) * F_K[t-1] + F_I[t]
                F_Y[t] = (F_U[t] * F_K[t-1])^α * F_L[t]^(1.0 - α) + 0.0 * ε_f[t]
                F_RK[t] = F_MC[t] * α * F_Y[t] / (F_U[t] * F_K[t-1])
                F_W[t] = F_MC[t] * (1.0 - α) * F_Y[t] / F_L[t]
                F_PH[t]^(1.0 - θ) = (1.0 - ξ) * F_PHT[t]^(1.0 - θ) + ξ * F_PH[t-1]^(1.0 - θ)
                F_PHT[t] / F_PH[t] = (θ / (θ - 1.0)) * F_FH[t] / F_GH[t]
                F_FH[t] = F_MC[t] * F_Y[t] + β * ξ * F_FH[t+1]
                F_GH[t] = F_PH[t] * F_Y[t] + β * ξ * F_GH[t+1]
                F_C[t]^((μ_c - 1.0) / μ_c) = ν_f^(1.0 / μ_c) * F_HC[t]^((μ_c - 1.0) / μ_c) +
                                             (1.0 - ν_f)^(1.0 / μ_c) * F_IMC[t]^((μ_c - 1.0) / μ_c)
                F_HC[t] = ν_f * F_PH[t]^(-μ_c) * F_C[t]
                F_IMC[t] = (1.0 - ν_f) * F_PIM[t]^(-μ_c) * F_C[t]
                F_W[t] = (1.0 + τ_c) * F_C[t]^σ_c * F_L[t]^ζ_l
                F_Y[t] = F_HC[t] + H_IMC[t] + F_I[t] + g_share * F_Y[t] + F_GU[t] * F_K[t-1]
                F_T[t] = g_share * F_PH[t] * F_Y[t] - τ_c * F_C[t] - 0.15 * F_PH[t] * F_Y[t]
                # Law of one price & balanced trade in steady state
                H_PIM[t] = RER[t] * F_PH[t]
                F_PIM[t] = H_PH[t] / RER[t]
                H_PH[t] * F_IMC[t] = H_PIM[t] * H_IMC[t] + (1.0 / β - 1.0) * RER[t] * H_BF[t]
            end
        end

        ce_2r = _M._ensure_compiled(econ_2r)
        plan_2r = _M.build_ss_plan(ce_2r)
        @test plan_2r.valid
        idx_2r = ce_2r.endog_index
        # Transfers and NFA must remain :free (not misclassified as :positive)
        @test plan_2r.domains[idx_2r[:H_T]].kind === :free
        @test plan_2r.domains[idx_2r[:F_T]].kind === :free
        @test plan_2r.domains[idx_2r[:H_BF]].kind === :free

        ss_2r = steady_state(econ_2r)
        @test ss_2r.converged
        @test ss_2r.residual_norm < 1e-10
        @test ss_2r.values[idx_2r[:H_U]] ≈ 1.0 atol = 1e-10
        @test ss_2r.values[idx_2r[:F_U]] ≈ 1.0 atol = 1e-10
        @test ss_2r.values[idx_2r[:H_GU]] ≈ 0.0 atol = 1e-10
        @test ss_2r.values[idx_2r[:F_GU]] ≈ 0.0 atol = 1e-10
        @test ss_2r.values[idx_2r[:H_BF]] ≈ 0.0 atol = 1e-10
        @test ss_2r.values[idx_2r[:H_T]] < 0.0
        @test ss_2r.values[idx_2r[:F_T]] < 0.0
        @test ss_2r.values[idx_2r[:RER]] > 0.0
        @test ss_2r.values[idx_2r[:H_MC]] / ss_2r.values[idx_2r[:H_PH]] ≈ 5.0 / 6.0 atol = 1e-10
        @test ss_2r.values[idx_2r[:F_MC]] / ss_2r.values[idx_2r[:F_PH]] ≈ 5.0 / 6.0 atol = 1e-10
    end

    # =========================================================================
    # 6. Plan reuse, ForwardDiff.Dual AD, thread-safety & validate=true
    # =========================================================================
    @testset "Plan reuse, ForwardDiff.Dual AD, thread-safety & backward compatibility" begin
        econ_ad = @model AutoNSSSADCheck begin
            @parameters β = 0.99 α = 0.36 δ = 0.025 σ_c = 1.5 ρ = 0.90 σ_z = 0.01
            @variables c k y i_inv z
            @shocks ε ~ Normal(0, σ_z)
            @equations begin
                c[t]^(-σ_c) = β * c[t+1]^(-σ_c) * (α * exp(z[t+1]) * k[t]^(α - 1.0) + 1.0 - δ)
                y[t] = exp(z[t]) * k[t-1]^α
                k[t] = (1.0 - δ) * k[t-1] + i_inv[t]
                y[t] = c[t] + i_inv[t]
                z[t] = ρ * z[t-1] + ε[t]
            end
        end

        # 6a. Lazy cache creation + zero-recompile reuse across update_params & _economy_with_params
        ce1 = _M._ensure_compiled(econ_ad)
        @test (@atomic :acquire ce1.ss_plan_cache.plan) === nothing
        ss1 = steady_state(econ_ad)
        @test ss1.converged && ss1.residual_norm < 1e-12
        plan1 = @atomic :acquire ce1.ss_plan_cache.plan
        @test plan1 isa _M.CompiledSSPlan && plan1.valid

        econ_u = update_params(econ_ad, :β => 0.985, :α => 0.33)
        @test econ_u.compiled.ss_plan_cache === ce1.ss_plan_cache
        ss_u = steady_state(econ_u)
        @test ss_u.converged && ss_u.residual_norm < 1e-12
        @test (@atomic :acquire econ_u.compiled.ss_plan_cache.plan) === plan1
        @test maximum(abs, ss_u.values .- ss1.values) > 0.1

        econ_w = _M._economy_with_params(econ_ad, Dict(:β => 0.985, :α => 0.33))
        @test econ_w.compiled.ss_plan_cache === ce1.ss_plan_cache
        ss_w = steady_state(econ_w)
        @test ss_w.converged
        @test ss_w.values ≈ ss_u.values atol = 1e-12
        @test (@atomic :acquire econ_w.compiled.ss_plan_cache.plan) === plan1

        # 6b. Exact implicit AD (steady_state_sensitivity) & ForwardDiff.Dual through _eval_ssa_tape!
        S_ift = steady_state_sensitivity(econ_ad, ss1)
        @test size(S_ift) == (length(ce1.endog), length(ce1.partition.free_params))
        eps_fd = 1e-6
        for (j, pname) in enumerate((:β, :α, :δ))
            p0 = ce1.param_values[ce1.param_index[pname]]
            sp = steady_state(update_params(econ_ad, pname => p0 + eps_fd))
            sm = steady_state(update_params(econ_ad, pname => p0 - eps_fd))
            fd_col = (sp.values .- sm.values) ./ (2.0 * eps_fd)
            @test S_ift[:, j] ≈ fd_col rtol = 1e-5 atol = 1e-6
        end

        # Direct ForwardDiff.Dual propagation through _eval_ssa_tape!
        cf_step = first(filter(s -> s.kind === :closed_form_tape, plan1.steps))
        n_fp = length(ce1.partition.free_params)
        θ0 = Float64.(ce1.param_values[1:n_fp])
        J_dual = _FD.jacobian(θ0) do θd
            D = eltype(θd)
            θf = _M._build_full_params(ce1, θd)
            yd = zeros(D, plan1.ny)
            _M._eval_ssa_tape!(yd, cf_step.res_tape, cf_step.vars, θf)
            return yd[cf_step.vars]
        end
        @test all(isfinite, J_dual)
        @test size(J_dual) == (length(cf_step.vars), n_fp)

        # 6c. Thread-safety: concurrent cold cache init + hot solves match 1T bit-for-bit
        econ_par = @model AutoNSSSThreadSafe begin
            @parameters β = 0.99 α = 0.36 δ = 0.025 ρ = 0.90
            @variables c k y z
            @shocks ε
            @equations begin
                c[t]^(-1) = β * c[t+1]^(-1) * (α * exp(z[t+1]) * k[t]^(α - 1.0) + 1.0 - δ)
                y[t] = exp(z[t]) * k[t-1]^α
                k[t] = (1.0 - δ) * k[t-1] + y[t] - c[t]
                z[t] = ρ * z[t-1] + ε[t]
            end
        end
        tasks = [Threads.@spawn steady_state(econ_par) for _ in 1:8]
        results = [fetch(t) for t in tasks]
        for r in results
            @test r.converged
            @test r.residual_norm < 1e-12
            @test r.values == results[1].values
        end

        # 6d. validate=true rejects bad @steady_state override; @calibrate still works cleanly
        econ_bad_ov = @model AutoNSSSBadOverride begin
            @parameters β = 0.99 α = 0.36 δ = 0.025
            @variables c k y
            @shocks ε
            @equations begin
                c[t]^(-1) = β * c[t+1]^(-1) * (α * k[t]^(α - 1.0) + 1.0 - δ)
                y[t] = k[t-1]^α + 0.0 * ε[t]
                k[t] = (1.0 - δ) * k[t-1] + y[t] - c[t]
            end
            @steady_state begin
                c = 1.0; k = 1.0; y = 1.0
            end
        end
        @test_throws DSGESolveError steady_state(econ_bad_ov; validate=true)
        ss_noval = steady_state(econ_bad_ov; validate=false)
        @test ss_noval.residual_norm > 0.1

        econ_cal = @model AutoNSSSCalibrate begin
            @parameters β = 0.99 α = 0.36 δ = 0.025 χ = 1.0
            @variables c k y l
            @shocks ε
            @equations begin
                c[t]^(-1) = β * c[t+1]^(-1) * (α * k[t]^(α - 1.0) * l[t+1]^(1.0 - α) + 1.0 - δ)
                y[t] = k[t-1]^α * l[t]^(1.0 - α) + 0.0 * ε[t]
                k[t] = (1.0 - δ) * k[t-1] + y[t] - c[t]
                χ * l[t] = (1.0 - α) * y[t] / (c[t] * l[t])
            end
            @calibrate begin
                l = 1.0 / 3.0 => χ
            end
        end
        ss_cal = steady_state(econ_cal)
        @test ss_cal.converged
        @test ss_cal.residual_norm < 1e-10
        @test ss_cal.values[_M._ensure_compiled(econ_cal).endog_index[:l]] ≈ 1.0 / 3.0 atol = 1e-10
    end

end
