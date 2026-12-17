# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using LinearAlgebra
using Random
using ForwardDiff
using JLD2
using MacroEconometricModels

const _MEM = MacroEconometricModels

@testset "DSL-01: EconomyIR, Core Information, AbstractBlock, Passes & TapeKernel (#997)" begin

    # =========================================================================
    # 1. Pillar 1 Core Information Structures (src/core/information.jl)
    # =========================================================================
    @testset "Core information structures & unit conversions" begin
        fi = FullInformation()
        @test fi isa AbstractInformationStructure
        @test information_noise(fi) === :common
        @test occursin("FullInformation", sprint(show, fi))

        s_bits = Shannon(capacity=1.5, units=:bits, noise=:idiosyncratic)
        @test s_bits isa AbstractInformationStructure
        @test s_bits.cost_fn isa ShannonEntropy
        @test s_bits.cost_fn isa AbstractInformationCost
        @test information_capacity_nats(s_bits) ≈ 1.5 * log(2.0)
        @test information_cost_per_nat(s_bits) === nothing
        @test information_noise(s_bits) === :idiosyncratic
        @test occursin("capacity=1.5", sprint(show, s_bits))

        s_nats = Shannon(capacity=1.5 * log(2.0), units=:nats)
        @test information_capacity_nats(s_nats) ≈ information_capacity_nats(s_bits)

        # Cost conversion: ω_bit = ω_nat * ln(2) => ω_nat = ω_bit / ln(2)
        sc_bits = Shannon(cost=2.0, units=:bits)
        sc_nats = Shannon(cost=2.0 / log(2.0), units=:nats)
        @test information_cost_per_nat(sc_bits) ≈ 2.0 / log(2.0)
        @test information_cost_per_nat(sc_bits) ≈ information_cost_per_nat(sc_nats)
        @test information_capacity_nats(sc_bits) === nothing

        # Boundary values allowed: capacity=0.0, capacity=Inf, cost=0.0, cost=Inf
        @test Shannon(capacity=0.0).capacity == 0.0
        @test isinf(Shannon(capacity=Inf).capacity)
        @test Shannon(cost=0.0).cost == 0.0
        @test isinf(Shannon(cost=Inf).cost)

        # Validation errors
        @test_throws ArgumentError Shannon()
        @test_throws ArgumentError Shannon(capacity=1.0, cost=0.5)
        @test_throws ArgumentError Shannon(capacity=-0.1)
        @test_throws ArgumentError Shannon(cost=-1.0)
        @test_throws ArgumentError Shannon(capacity=NaN)
        @test_throws ArgumentError Shannon(capacity=1.0, units=:bytes)
        @test_throws ArgumentError Shannon(capacity=1.0, noise=:other)
        @test_throws ArgumentError Shannon(capacity=1.0, rho_news=1.0)

        si = StickyInformation(0.25)
        @test si.lambda == 0.25
        @test information_noise(si) === :idiosyncratic
        @test StickyInformation(0.0).lambda == 0.0
        @test StickyInformation(1.0).lambda == 1.0
        @test_throws ArgumentError StickyInformation(-0.1)
        @test_throws ArgumentError StickyInformation(1.1)

        cd = CognitiveDiscounting(0.85)
        @test cd.m == 0.85
        @test information_noise(cd) === :common
        @test_throws ArgumentError CognitiveDiscounting(-0.01)
        @test_throws ArgumentError CognitiveDiscounting(1.05)

        nc1 = NoisyChannel(precision=4.0)
        @test nc1.H == ones(1, 1)
        @test nc1.Sigma_v == fill(0.25, 1, 1)
        nc2 = NoisyChannel([1.0 0.0; 0.0 1.0], [0.5 0.0; 0.0 0.25]; noise=:common)
        nc2_copy = NoisyChannel([1.0 0.0; 0.0 1.0], [0.5 0.0; 0.0 0.25]; noise=:common)
        @test nc2 == nc2_copy
        @test hash(nc2) == hash(nc2_copy)
        @test_throws DimensionMismatch NoisyChannel(ones(2, 3), ones(3, 3))
        @test_throws ArgumentError NoisyChannel(precision=0.0)
    end

    # =========================================================================
    # 2. SymExpr & ExpectationNode AST Parsing (All 11 Forms + ASCII E Free)
    # =========================================================================
    @testset "SymExpr and ExpectationNode parsing" begin
        # Bare FIRE 𝔼[x[t+1]]
        e1 = MacroEconometricModels.parse_symexpr(:(𝔼[x[t+1]]))
        @test e1.kind === :expect
        @test e1.val == ExpectationNode(:full, 0, :default)
        @test e1.args[1] == MacroEconometricModels.sym_ref(:x, 1)

        # Unparenthesized lagged FIRE 𝔼[p[t] | t - 2] (Julia equal-precedence | and -)
        e2 = MacroEconometricModels.parse_symexpr(:(𝔼[p[t] | t - 2]))
        @test e2.kind === :expect
        @test e2.val == ExpectationNode(:full, -2, :default)
        @test e2.args[1] == MacroEconometricModels.sym_ref(:p, 0)

        # Parenthesized lagged FIRE 𝔼[p[t] | (t - 2)]
        e3 = MacroEconometricModels.parse_symexpr(:(𝔼[p[t] | (t - 2)]))
        @test e3 == e2

        # Compound LHS before bar 𝔼[a[t] + b[t] | t - 2]
        e3b = MacroEconometricModels.parse_symexpr(:(𝔼[a[t] + b[t] | t - 2]))
        @test e3b.kind === :expect
        @test e3b.val == ExpectationNode(:full, -2, :default)
        @test e3b.args[1] == MacroEconometricModels.sym_call(:+, MacroEconometricModels.sym_ref(:a, 0), MacroEconometricModels.sym_ref(:b, 0))

        # Channel expectation 𝔼[π[t+1] | :firms]
        e4 = MacroEconometricModels.parse_symexpr(:(𝔼[π[t+1] | :firms]))
        @test e4.val == ExpectationNode(:firms, 0, :default)
        @test e4.args[1] == MacroEconometricModels.sym_ref(:π, 1)

        # Lagged channel expectation 𝔼[π[t+1] | firms[t-1]]
        e5 = MacroEconometricModels.parse_symexpr(:(𝔼[π[t+1] | firms[t-1]]))
        @test e5.val == ExpectationNode(:firms, -1, :default)

        # Lagged channel expectation 𝔼[π[t+1] | :firms, t - 2]
        e6 = MacroEconometricModels.parse_symexpr(:(𝔼[π[t+1] | :firms, t - 2]))
        @test e6.val == ExpectationNode(:firms, -2, :default)

        # Explicit mode overrides
        e7 = MacroEconometricModels.parse_symexpr(:(𝔼[π[t+1] | :firms, :individual]))
        @test e7.val == ExpectationNode(:firms, 0, :individual)
        e8 = MacroEconometricModels.parse_symexpr(:(𝔼[π[t+1] | :firms, :consensus]))
        @test e8.val == ExpectationNode(:firms, 0, :consensus)
        e9 = MacroEconometricModels.parse_symexpr(:(𝔼[π[t+1] | :firms, t - 1, :individual]))
        @test e9.val == ExpectationNode(:firms, -1, :individual)

        # Nested Epstein-Zin expectation
        e10 = MacroEconometricModels.parse_symexpr(:(𝔼[V[t+1]^(1 - γ)]^(1 / (1 - γ))))
        @test e10.kind === :call && e10.val === :^
        @test e10.args[1].kind === :expect
        @test e10.args[1].val == ExpectationNode(:full, 0, :default)

        # ASCII E is NEVER an expectation operator — free for employment/endowment!
        e11 = MacroEconometricModels.parse_symexpr(:(E[t] + E[t+1]))
        @test e11.kind === :call && e11.val === :+
        @test e11.args[1] == MacroEconometricModels.sym_ref(:E, 0)
        @test e11.args[2] == MacroEconometricModels.sym_ref(:E, 1)

        # Positive vintage rejected
        @test_throws SpecificationError MacroEconometricModels.parse_symexpr(:(𝔼[p[t] | t + 1]))
        @test_throws SpecificationError ExpectationNode(:full, 1, :default)
        @test_throws SpecificationError ExpectationNode(:full, 0, :invalid)

        # Round-trip to_expr -> parse_symexpr
        for ex_se in (e1, e2, e4, e6, e7, e9, e10, e11)
            @test MacroEconometricModels.parse_symexpr(MacroEconometricModels.to_expr(ex_se)) == ex_se
        end
    end

    # =========================================================================
    # 3. ScopePortCheckPass Hygiene (No Caller-Scope Leaks, Cycle Detection)
    # =========================================================================
    @testset "ScopePortCheckPass validation & hygiene" begin
        # Undeclared symbol rejected (even if same name exists in caller scope)
        leaked_var = 42.0
        ir_undecl = EconomyIR(:bad; blocks=[
            EquationBlock(:m;
                variables=[:y],
                equations=[:e => :(y[t] = leaked_var * y[t-1])]).ir
        ])
        @test_throws SpecificationError compile(ir_undecl)

        # Unindexed variable in dynamic equation rejected
        ir_unidx = EconomyIR(:bad2; blocks=[
            EquationBlock(:m;
                params=[:ρ => 0.9],
                variables=[:y],
                equations=[:e => :(y[t] = ρ * y)]).ir
        ])
        @test_throws SpecificationError compile(ir_unidx)

        # Positive shock lead rejected
        ir_slead = EconomyIR(:bad3; blocks=[
            EquationBlock(:m;
                variables=[:y],
                shocks=[:ε],
                equations=[:e => :(y[t] = ε[t+1])]).ir
        ])
        @test_throws SpecificationError compile(ir_slead)

        # Unknown information channel rejected
        ir_badinfo = EconomyIR(:bad4; blocks=[
            EquationBlock(:m;
                variables=[:π],
                equations=[:e => :(π[t] = 𝔼[π[t+1] | :nonexistent])]).ir
        ])
        @test_throws SpecificationError compile(ir_badinfo)

        # Cyclic block DAG rejected
        b_cyc1 = EquationBlock(:b1; inputs=[:x], outputs=[:y], variables=[:x, :y],
                               equations=[:e1 => :(y[t] = x[t])])
        b_cyc2 = EquationBlock(:b2; inputs=[:y], outputs=[:x], variables=[:x, :y],
                               equations=[:e2 => :(x[t] = y[t])])
        @test_throws SpecificationError Economy(b_cyc1, b_cyc2)

        # Cyclic derived parameters rejected
        ir_dcyc = EconomyIR(:bad_dcyc; blocks=[
            EquationBlock(:m;
                params=[:a => :(b + 1), :b => :(a + 1)],
                variables=[:y],
                equations=[:e => :(y[t] = a)]).ir
        ])
        @test_throws SpecificationError compile(ir_dcyc)
    end

    # =========================================================================
    # 4. Zero-eval Deterministic JLD2 Round-Trip & PackedKernel/TapeKernel AD
    # =========================================================================
    @testset "JLD2 v2 EconomyIR round-trip, PackedKernel parity & ForwardDiff AD" begin
        rbc_blk = EquationBlock(:rbc;
            params=[
                :α => 0.36,
                :β => 0.99,
                :δ => 0.025,
                :ρ => 0.95,
                :σ => 0.01,
                :κ => 0.5,
                :r_ss => :(1 / β - 1 + δ),
                :ky_ss => :(α / r_ss),
            ],
            variables=[(:Y, :log), (:C, :log), (:K, :log), (:A, :log)],
            shocks=[:ε => :σ],
            information=[
                InformationDecl(:firms, :shannon;
                    param_bindings=[:capacity => MacroEconometricModels.sym_param(:κ)],
                    noise=:idiosyncratic),
            ],
            equations=[
                :prod  => :(Y[t] = A[t] * K[t-1]^α),
                :res   => :(C[t] + K[t] = Y[t] + (1 - δ) * K[t-1]),
                :euler => :(1 / C[t] = β * 𝔼[(1 / C[t+1]) * (α * A[t+1] * K[t]^(α - 1) + 1 - δ)]),
                :tfp   => :(log(A[t]) = ρ * log(A[t-1]) + σ * ε[t]),
            ],
        )
        econ = Economy(rbc_blk; name=:rbc_log)
        ce1 = compile(econ)

        # Round-trip EconomyIR through JLD2 with ZERO Core.eval / invokelatest
        tmp = tempname() * ".jld2"
        try
            JLD2.jldsave(tmp; ir=econ.ir)
            ir_loaded = JLD2.load(tmp, "ir")
            @test ir_loaded == econ.ir
            ce2 = compile(ir_loaded)

            @test ce2.endog == ce1.endog
            @test ce2.original_endog == ce1.original_endog
            @test ce2.sparsity == ce1.sparsity
            @test ce2.partition == ce1.partition
            @test ce2.kernel == ce1.kernel
            @test ce2.param_values == ce1.param_values

            # Analytical RBC steady state in log-levels
            α, β, δ = 0.36, 0.99, 0.025
            r_ss = 1 / β - 1 + δ
            K_ss = (α / r_ss)^(1 / (1 - α))
            Y_ss = K_ss^α
            C_ss = Y_ss - δ * K_ss
            y_ss = log.([Y_ss, C_ss, K_ss, 1.0])
            ε_ss = [0.0]

            F1 = residual(ce1, y_ss, y_ss, y_ss, ε_ss)
            F2 = residual(ce2, y_ss, y_ss, y_ss, ε_ss)
            @test F1 == F2
            @test maximum(abs, F1) < 1e-13

            # Verify Float32 execution
            F32 = residual(ce1, Float32.(y_ss), Float32.(y_ss), Float32.(y_ss), Float32.(ε_ss),
                           Float32.(ce1.param_values[1:length(ce1.partition.free_params)]))
            @test eltype(F32) == Float32
            @test maximum(abs, F32) < 1e-5

            # Verify PackedKernel matches TapeKernel to machine precision & supports Dual AD
            pk = MacroEconometricModels.PackedKernel(
                (F, yc, yl, yf, ep, th) -> begin
                    αp, βp, δp, ρp, σp = th[1], th[2], th[3], th[4], th[5]
                    Y_c, C_c, K_c, A_c = exp(yc[1]), exp(yc[2]), exp(yc[3]), exp(yc[4])
                    K_l, A_l = exp(yl[3]), exp(yl[4])
                    C_f, A_f = exp(yf[2]), exp(yf[4])
                    F[1] = Y_c - A_c * K_l^αp
                    F[2] = (C_c + K_c) - (Y_c + (1 - δp) * K_l)
                    F[3] = (1 / C_c) - βp * ((1 / C_f) * (αp * A_f * K_c^(αp - 1) + 1 - δp))
                    F[4] = log(A_c) - (ρp * log(A_l) + σp * ep[1])
                    nothing
                end,
                4, 4, 1, length(ce1.partition.all_params),
            )
            y_pert = y_ss .+ [0.02, -0.01, 0.03, 0.015]
            y_lag  = y_ss .+ [-0.01, 0.02, -0.02, 0.005]
            y_lead = y_ss .+ [0.01, 0.005, -0.01, -0.008]
            ep     = [0.05]
            F_tape = residual(ce1.kernel, y_pert, y_lag, y_lead, ep, ce1.param_values)
            F_pack = residual(pk, y_pert, y_lag, y_lead, ep, ce1.param_values)
            @test maximum(abs, F_tape .- F_pack) < 1e-14

            # Exact ForwardDiff Jacobians w.r.t. (y_lag, y_t, y_lead, ε, θ_free) vs FD
            jacs = MacroEconometricModels.kernel_jacobians(ce1, y_pert, ep)
            h = 1e-6
            θ_free = ce1.param_values[1:length(ce1.partition.free_params)]
            for j in 1:4
                dp = zeros(4); dp[j] = h
                fd_cur = (residual(ce1, y_pert .+ dp, y_pert, y_pert, ep, θ_free) .-
                          residual(ce1, y_pert .- dp, y_pert, y_pert, ep, θ_free)) ./ (2h)
                @test maximum(abs, jacs.J_cur[:, j] .- fd_cur) < 1e-7
            end
            for j in 1:length(θ_free)
                dp = zeros(length(θ_free)); dp[j] = h
                fd_p = (residual(ce1, y_pert, y_pert, y_pert, ep, θ_free .+ dp) .-
                        residual(ce1, y_pert, y_pert, y_pert, ep, θ_free .- dp)) ./ (2h)
                @test maximum(abs, jacs.J_param[:, j] .- fd_p) < 1e-7
            end

            # Verify derived parameter AD propagation: ∂(r_ss)/∂β = -1/β^2
            ir_der = EconomyIR(:der_ad; blocks=[
                EquationBlock(:m;
                    params=[:β => 0.99, :δ => 0.025, :r_ss => :(1 / β - 1 + δ), :y_bar => :(2 * r_ss)],
                    variables=[:x],
                    equations=[:e => :(x[t] = y_bar)]).ir
            ])
            ce_der = compile(ir_der)
            @test ce_der.param_values[ce_der.param_index[:r_ss]] ≈ 1 / 0.99 - 1 + 0.025
            @test ce_der.param_values[ce_der.param_index[:y_bar]] ≈ 2 * (1 / 0.99 - 1 + 0.025)
            j_der = MacroEconometricModels.kernel_jacobians(ce_der, [0.0])
            # Residual is x[t] - 2*(1/β - 1 + δ) => ∂F/∂β = +2 / β^2, ∂F/∂δ = -2
            @test j_der.J_param[1, 1] ≈ 2.0 / 0.99^2 atol=1e-12
            @test j_der.J_param[1, 2] ≈ -2.0 atol=1e-12

            # Verify exact Hessian via kernel_hessian
            H3 = MacroEconometricModels.kernel_hessian(ce1, 3, y_ss, ε_ss)
            @test size(H3) == (13, 13)
            @test norm(H3 - H3') < 1e-12
            # Equation 3 (Euler): ∂²F₃/∂(log C_t)² = 1 / C_ss
            # In stacked z = [y_lag(1:4); y_cur(5:8); y_lead(9:12); ε(13)], log C_t is index 6
            @test H3[6, 6] ≈ 1.0 / C_ss atol=1e-11
        finally
            isfile(tmp) && rm(tmp)
        end
    end

    # =========================================================================
    # 5. ExpectationLiftPass: Lagged Expectations + Epstein-Zin Order 2-3
    # =========================================================================
    @testset "ExpectationLiftPass: lagged 𝔼[p[t] | t - 2] and Epstein-Zin nested 𝔼" begin
        # 5a. Lagged expectation model: p[t] = ρ * p[t-1] + ε[t], w[t] = 𝔼[p[t] | t - 2]
        ρ_val = 0.8
        ir_lag = EconomyIR(:lagged_exp; blocks=[
            EquationBlock(:m;
                params=[:ρ => ρ_val],
                variables=[:p, :w],
                shocks=[:ε],
                equations=[
                    :price => :(p[t] = ρ * p[t-1] + ε[t]),
                    :wage  => :(w[t] = 𝔼[p[t] | t - 2]),
                ]).ir
        ])
        ce_lag = compile(ir_lag)
        @test ce_lag.original_endog == [:p, :w]
        @test length(ce_lag.endog) > 2
        @test count(!, ce_lag.is_auxiliary) == 2

        # Extract exact linear canonical form from AD Jacobians and solve via Klein QZ:
        # J_lead * y_{t+1} + J_cur * y_t + J_lag * y_{t-1} + J_shock * ε_t = 0
        ny = length(ce_lag.endog)
        jacs = MacroEconometricModels.kernel_jacobians(ce_lag, zeros(ny), [0.0])
        # Verify Sims canonical system: Γ0 * y_t = Γ1 * y_{t-1} + Ψ * ε_t + Π * η_t
        # Build augmented state z_t = [y_t; y_{t+1|t}] or solve directly via generalized Schur
        # Here the model is linear with exact forward-looking forecast states:
        #   e1_t = E_t[p_{t+1}] = ρ * p_t
        #   e2_t = E_t[e1_{t+1}] = ρ^2 * p_t
        #   lag_e2_1_t = e2_{t-1}
        #   w_t = lag_e2_1_{t-1} = e2_{t-2} = ρ^2 * p_{t-2}
        # Verify via direct residual check along exact rational-expectations IRF trajectory!
        H = 6
        p_irf = [ρ_val^(t - 1) for t in 1:H]           # p_1=1, p_2=ρ, p_3=ρ^2, ...
        w_irf = [t <= 2 ? 0.0 : ρ_val^(t - 1) for t in 1:H] # w_1=0, w_2=0, w_3=ρ^2, w_4=ρ^3
        e1_irf = [ρ_val * p_irf[t] for t in 1:H]
        e2_irf = [ρ_val^2 * p_irf[t] for t in 1:H]
        le2_irf = [t == 1 ? 0.0 : e2_irf[t - 1] for t in 1:H]
        # Map each variable name in ce_lag.endog to its IRF path
        path_map = Dict{Symbol,Vector{Float64}}(
            :p => p_irf, :w => w_irf,
            ce_lag.endog[3] => e1_irf,
            ce_lag.endog[4] => e2_irf,
            ce_lag.endog[5] => le2_irf,
        )
        Y_path = hcat([path_map[v] for v in ce_lag.endog]...)  # H × ny
        for t in 1:(H - 1)
            y_c = Y_path[t, :]
            y_l = t == 1 ? zeros(ny) : Y_path[t - 1, :]
            y_f = Y_path[t + 1, :]
            # Expected residual at date t (with E_t[ε_{t+1}]=0; realized shock at t=1 only)
            ep = t == 1 ? [1.0] : [0.0]
            # Note: at t=1..H-1, p_{t+1} has zero future shock so E_t[p_{t+1}] = p_{t+1}
            F_t = residual(ce_lag, y_c, y_l, y_f, ep)
            @test maximum(abs, F_t) < 1e-13
        end
        @test w_irf[1] == 0.0 && w_irf[2] == 0.0
        @test w_irf[3] ≈ ρ_val^2
        @test w_irf[4] ≈ ρ_val^3

        # 5b. Epstein-Zin nested expectation: V[t] = ((1-β)*C[t]^(1-ψ) + β*𝔼[V[t+1]^(1-γ)]^((1-ψ)/(1-γ)))^(1/(1-ψ))
        β_ez, ψ_ez, γ_ez = 0.99, 0.5, 10.0
        ir_ez = EconomyIR(:epstein_zin; blocks=[
            EquationBlock(:ez;
                params=[:β => β_ez, :ψ => ψ_ez, :γ => γ_ez, :ρ => 0.9, :σ => 0.01],
                variables=[:V, :C],
                shocks=[:ε],
                equations=[
                    :value => :(V[t] = ((1 - β) * C[t]^(1 - ψ) + β * 𝔼[V[t+1]^(1 - γ)]^((1 - ψ) / (1 - γ)))^(1 / (1 - ψ))),
                    :cons  => :(log(C[t]) = ρ * log(C[t-1]) + σ * ε[t]),
                ]).ir
        ])
        ce_ez = compile(ir_ez)
        @test ce_ez.original_endog == [:V, :C]
        @test length(ce_ez.endog) == 3  # V, C, and lifted __exp_lift_1
        @test ce_ez.is_auxiliary == [false, false, true]
        @test length(ce_ez.expectation_aux) == 1

        # Deterministic steady state: C = 1, V = 1, __exp_lift_1 = 1^(1-γ) = 1
        y_ez_ss = [1.0, 1.0, 1.0]
        @test maximum(abs, residual(ce_ez, y_ez_ss, y_ez_ss, y_ez_ss, [0.0])) < 1e-13

        # Order-2 Hessian of lifted auxiliary equation (eq 3): z_t - V_{t+1}^(1 - γ) = 0
        # Exact second derivative w.r.t. V_{t+1} (index 2*3 + 1 = 7) is -(1 - γ)*(-γ) = γ*(1 - γ)
        H_lift = MacroEconometricModels.kernel_hessian(ce_ez, 3, y_ez_ss, [0.0])
        @test H_lift[7, 7] ≈ -(1 - γ_ez) * (-γ_ez) atol=1e-10
        # Order-3 derivative w.r.t. V_{t+1} via nested ForwardDiff.derivative:
        # d^3/dV^3 (-V^(1-γ)) at V=1 is -(1-γ)*(-γ)*(-γ-1)
        d3 = ForwardDiff.derivative(1.0) do v1
            ForwardDiff.derivative(v1) do v2
                ForwardDiff.derivative(v2) do v3
                    yf = [v3, 1.0, 1.0]
                    residual(ce_ez, y_ez_ss, y_ez_ss, yf, [0.0])[3]
                end
            end
        end
        @test d3 ≈ -(1 - γ_ez) * (-γ_ez) * (-γ_ez - 1) atol=1e-9
    end

    # =========================================================================
    # 6. CanonicalLagLeadPass Determinism (Deep Lags, Deep Leads, News Shocks)
    # =========================================================================
    @testset "CanonicalLagLeadPass deterministic declaration-order augmentation" begin
        ir_news = EconomyIR(:rbc_news; blocks=[
            EquationBlock(:m;
                params=[:ρ => 0.9, :φ => 0.2],
                variables=[:y, :k, :a],
                shocks=[:ε_news, :ε_surp],
                equations=[
                    :e1 => :(y[t] = a[t] + k[t-2] + φ * y[t+2]),
                    :e2 => :(k[t] = 0.5 * k[t-1] + 0.5 * y[t]),
                    :e3 => :(a[t] = ρ * a[t-1] + ε_news[t-3] + ε_surp[t]),
                ]).ir
        ])
        ce_a = compile(ir_news)
        ce_b = compile(ir_news)
        @test ce_a.endog == ce_b.endog
        @test ce_a.original_endog == [:y, :k, :a]
        # Exact deterministic order: original [:y, :k, :a], then y leads, k lags, ε_news lags
        @test ce_a.endog == [
            :y, :k, :a,
            :__lead_y_1, :__lag_k_1,
            :__news_ε_news_1, :__news_ε_news_2, :__news_ε_news_3,
        ]
        @test ce_a.is_auxiliary == [false, false, false, true, true, true, true, true]
        @test ce_a.max_lag == 3
        @test ce_a.max_lead == 2
    end

    # =========================================================================
    # 7. Static Sparsity vs _pf_detect_sparsity, Tarjan SCC & Parameter Partition
    # =========================================================================
    @testset "Static sparsity parity, Tarjan SCC & ParameterPartition" begin
        # Compare static StructuralSparsity against _pf_detect_sparsity on canonical NK
        nk_econ = @model nk_sparsity_ref begin
            @parameters begin
                β = 0.99; κ = 0.15; φ_π = 1.5; φ_y = 0.125; ρ_a = 0.8; ρ_m = 0.5
            end
            @variables y π_inf i_nom a m
            @shocks ε_a ε_m
            @equations begin
                y[t] = y[t + 1] - (i_nom[t] - π_inf[t + 1]) + a[t]
                π_inf[t] = β * π_inf[t + 1] + κ * y[t]
                i_nom[t] = φ_π * π_inf[t] + φ_y * y[t] + m[t]
                a[t] = ρ_a * a[t - 1] + ε_a[t]
                m[t] = ρ_m * m[t - 1] + ε_m[t]
            end
        end
        pat_lag_fd, pat_cur_fd, pat_lead_fd = _MEM._pf_detect_sparsity(_MEM._economy_to_compiled_spec(nk_econ))

        nk_ir = EconomyIR(:nk; blocks=[
            EquationBlock(:nk;
                params=[:β => 0.99, :κ => 0.15, :φ_π => 1.5, :φ_y => 0.125, :ρ_a => 0.8, :ρ_m => 0.5],
                variables=[:y, :π_inf, :i_nom, :a, :m],
                shocks=[:ε_a, :ε_m],
                equations=[
                    :is  => :(y[t] = y[t+1] - (i_nom[t] - π_inf[t+1]) + a[t]),
                    :pc  => :(π_inf[t] = β * π_inf[t+1] + κ * y[t]),
                    :tr  => :(i_nom[t] = φ_π * π_inf[t] + φ_y * y[t] + m[t]),
                    :ar_a => :(a[t] = ρ_a * a[t-1] + ε_a[t]),
                    :ar_m => :(m[t] = ρ_m * m[t-1] + ε_m[t]),
                ]).ir
        ])
        ce_nk = compile(nk_ir)
        @test ce_nk.sparsity.S_lag == pat_lag_fd
        @test ce_nk.sparsity.S_cur == pat_cur_fd
        @test ce_nk.sparsity.S_lead == pat_lead_fd

        # Tarjan SCC decomposition on triangular + coupled system:
        #   eq1: x1 = 1              (scalar SCC [1])
        #   eq2: x2 + x3 = x1        (coupled 2x2 SCC [2, 3])
        #   eq3: x2 - 2*x3 = 0
        #   eq4: x4 = x2 + x3 + x1   (scalar SCC [4] after [2, 3])
        ir_scc = EconomyIR(:scc_test; blocks=[
            EquationBlock(:m;
                variables=[:x1, :x2, :x3, :x4],
                equations=[
                    :e1 => :(x1[t] = 1.0),
                    :e2 => :(x2[t] + x3[t] = x1[t]),
                    :e3 => :(x2[t] - 2.0 * x3[t] = 0.0),
                    :e4 => :(x4[t] = x2[t] + x3[t] + x1[t]),
                ]).ir
        ])
        ce_scc = compile(ir_scc)
        sccs = ce_scc.sparsity.ss_scc_blocks
        @test length(sccs) == 3
        @test sccs[1] == [1]
        @test sccs[2] == [2, 3]
        @test sccs[3] == [4]

        # ParameterPartition: (κ, ω, λ, m) -> θ_dyn; adj cost Φ -> θ_dyn; σ_z -> θ_shock; (α, β, δ) -> θ_ss
        ir_part = EconomyIR(:part_test; blocks=[
            EquationBlock(:m;
                params=[
                    :α => 0.36, :β => 0.99, :δ => 0.025,
                    :Φ => 4.0, :σ_z => 0.01,
                    :κ_info => 0.5, :ω_info => 0.1, :λ_info => 0.25, :m_info => 0.85,
                ],
                variables=[:Y, :C, :K, :A],
                shocks=[:ε => :σ_z],
                information=[
                    InformationDecl(:firms, :shannon; param_bindings=[:capacity => MacroEconometricModels.sym_param(:κ_info)], noise=:idiosyncratic),
                    InformationDecl(:banks, :shannon; param_bindings=[:cost => MacroEconometricModels.sym_param(:ω_info)], noise=:common),
                    InformationDecl(:hh, :sticky; param_bindings=[:lambda => MacroEconometricModels.sym_param(:λ_info)], noise=:idiosyncratic),
                    InformationDecl(:behav, :cognitive; param_bindings=[:m => MacroEconometricModels.sym_param(:m_info)], noise=:common),
                ],
                equations=[
                    :prod => :(Y[t] = A[t] * K[t-1]^α),
                    :res  => :(C[t] + K[t] + 0.5 * Φ * (K[t] / K[t-1] - 1.0)^2 = Y[t] + (1 - δ) * K[t-1]),
                    :eul  => :(1 / C[t] = β * 𝔼[(1 / C[t+1]) * (α * A[t+1] * K[t]^(α - 1) + 1 - δ) | :firms]),
                    :tfp  => :(A[t] = 1.0 + σ_z * ε[t]),
                ]).ir
        ])
        ce_part = compile(ir_part)
        part = ce_part.partition
        @test :α in part.ss && :β in part.ss && :δ in part.ss
        @test :Φ in part.dyn && !(:Φ in part.ss)
        @test :σ_z in part.shock && !(:σ_z in part.ss)
        for ip in (:κ_info, :ω_info, :λ_info, :m_info)
            @test ip in part.dyn
            @test !(ip in part.ss)
        end
        # Check channel expectation resolved mode from InformationDecl.noise (:idiosyncratic => :consensus)
        @test length(ce_part.expectation_aux) == 1
        @test ce_part.expectation_aux[1][2] == ExpectationNode(:firms, 0, :consensus)
    end

    # =========================================================================
    # 8. Open-World External Custom AbstractBlock Plug-In Inside Economy
    # =========================================================================
    @testset "Open-world external AbstractBlock plug-in inside Economy" begin
        # External user-defined block implementing ONLY the 6 protocol methods
        struct ToyExternalDemandBlock <: AbstractBlock
            name::Symbol
            mpc::Float64
            r_sens::Float64
        end
        _MEM.block_name(b::ToyExternalDemandBlock) = b.name
        _MEM.block_ports(::ToyExternalDemandBlock) = (inputs=[:Y, :r], outputs=[:C])
        _MEM.block_parameters(b::ToyExternalDemandBlock) = Dict(:mpc => b.mpc, :r_sens => b.r_sens)
        _MEM.block_capabilities(::ToyExternalDemandBlock) = (HasMITTransition(), HasMitSSJ())
        function _MEM.block_steady_state(b::ToyExternalDemandBlock, inputs::AbstractDict, params::AbstractDict)
            mpc = get(params, :mpc, b.mpc)
            r_sens = get(params, :r_sens, b.r_sens)
            return Dict(:C => mpc * inputs[:Y] - r_sens * inputs[:r])
        end
        function _MEM.block_transition(b::ToyExternalDemandBlock, input_paths::AbstractDict,
                                       ss, params::AbstractDict, T::Int)
            mpc = get(params, :mpc, b.mpc)
            r_sens = get(params, :r_sens, b.r_sens)
            Y_p = input_paths[:Y]
            r_p = input_paths[:r]
            return Dict(:C => mpc .* Y_p .- r_sens .* r_p)
        end

        hh_ext = ToyExternalDemandBlock(:ext_hh, 0.6, 2.0)
        @test has_capability(hh_ext, HasMITTransition)
        @test has_capability(hh_ext, HasMitSSJ())
        @test !has_capability(hh_ext, HasPerturbation)

        # Pair with a standard EquationBlock for goods market clearing: mkt = C + G - Y
        mkt_blk = EquationBlock(:market_clearing;
            inputs=[:C, :G, :Y],
            outputs=[:mkt],
            variables=[:C, :G, :Y, :mkt],
            equations=[:mc => :(mkt[t] = C[t] + G[t] - Y[t])],
        )

        econ_ext = Economy(hh_ext, mkt_blk; name=:open_world_keynesian)
        exo = Dict(:Y => 1.0, :r => 0.0, :G => 0.4)
        ss = economy_steady_state(econ_ext; exogenous=exo)
        @test ss[:C] ≈ 0.6
        @test ss[:mkt] ≈ 0.0

        # Generic central-difference block_jacobian + GE SSJ multiplier: dY/dG = 1 / (1 - mpc) = 2.5
        T_h = 5
        ge = economy_ssj_jacobian(econ_ext, T_h;
                                  unknowns=[:Y], targets=[:mkt], shocks=[:G],
                                  exogenous=exo)
        @test size(ge.H_U) == (T_h, T_h)
        @test size(ge.H_Z) == (T_h, T_h)
        @test ge.G_U ≈ 2.5 * Matrix{Float64}(I, T_h, T_h) atol=1e-8
    end

    # =========================================================================
    # 9. Programmatic N-Sector Economy Loop Construction
    # =========================================================================
    @testset "Programmatic N-sector loop construction" begin
        N = 5
        blocks = EquationBlock[]
        for i in 1:N
            yi = Symbol("y_", i)
            ai = Symbol("a_", i)
            ei = Symbol("ε_", i)
            push!(blocks, EquationBlock(Symbol("sector_", i);
                params=[Symbol("ρ_", i) => 0.5 + 0.05 * i],
                variables=[yi, ai],
                shocks=[ei],
                equations=[
                    Symbol("prod_", i) => Expr(:(=), :($(yi)[t]), :($(ai)[t])),
                    Symbol("tfp_", i)  => Expr(:(=), :($(ai)[t]),
                                               Expr(:call, :+,
                                                    Expr(:call, :*, Symbol("ρ_", i), :($(ai)[t-1])),
                                                    :($(ei)[t]))),
                ],
            ))
        end
        econ_n = Economy(blocks...; name=:five_sector)
        ce_n = compile(econ_n)
        @test length(ce_n.endog) == 2N
        @test length(ce_n.exog) == N
        @test size(ce_n.sparsity.S_cur) == (2N, 2N)
        @test maximum(abs, residual(ce_n, zeros(2N), zeros(2N), zeros(2N), zeros(N))) == 0.0
    end

    # =========================================================================
    # 10. Concrete Economy, Flat Auto-NSSS, Zero-residual_fns _CompiledSpec & Block Kernel Cache (#1116)
    # =========================================================================
    @testset "Concrete Economy, flat Auto-NSSS workspaces, fast _respec & block TapeKernel cache (#1116)" begin
        M = MacroEconometricModels
        @test isconcretetype(Economy)
        @test isconcretetype(EconomySteadyState{Float64})
        @test fieldtype(Economy, :blocks) === Vector{AbstractBlock}
        @test fieldtype(Economy, :compiled) === Union{Nothing,CompiledEconomy{M.TapeKernel}}
        @test !(:residual_fns in fieldnames(M._CompiledSpec))

        b_inf = EquationBlock(:inf_chk;
            params=[:α => 0.35, :β => 0.98, :δ => 0.05, :ρ => 0.9, :σ1 => 0.02, :σ2 => 0.03, :r_bar => :(1 / β - 1 + δ)],
            variables=[:k, :c, :z1, :z2], shocks=[:e1 => :σ1, :e2 => :σ2],
            equations=[
                :z1_eq => :(z1[t] = ρ * z1[t - 1] + e1[t]),
                :z2_eq => :(z2[t] = 0.5 * z2[t - 1] + e2[t]),
                :res   => :(k[t] = exp(z1[t]) * k[t - 1]^α * exp(0.2 * z2[t]) + (1 - δ) * k[t - 1] - c[t]),
                :euler => :(1 / c[t] = β * 𝔼[(1 / c[t + 1]) * (α * exp(z1[t + 1]) * k[t]^(α - 1) * exp(0.2 * z2[t + 1]) + 1 - δ)]),
            ])
        corr_se = M.parse_symexpr(:(0.4 * ρ))
        ec_lazy = @inferred Economy(b_inf; name=:inf_econ, shock_correlations=[(:e1, :e2, corr_se)], compile_now=false)
        ec_comp = @inferred Economy(b_inf; name=:inf_econ, shock_correlations=[(:e1, :e2, corr_se)], compile_now=true)
        ce_inf = @inferred M._ensure_compiled(ec_lazy)
        @test ce_inf isa CompiledEconomy{M.TapeKernel}
        ec_tup = @inferred Economy(ec_comp.name, Tuple(ec_comp.blocks), ec_comp.ir, ec_comp.compiled)
        @test ec_tup.blocks == ec_comp.blocks && ec_tup.compiled === ec_comp.compiled
        ec_upd = @inferred update_params(ec_comp, Dict(:α => 0.40, :ρ => 0.85))
        @test ec_upd.blocks[1].kernel_cache === ec_comp.blocks[1].kernel_cache

        # Parameter SymExpr TapeKernel cache hit on shock correlation expression :(0.4 * ρ)
        Σ_u, L_u = shock_covariance(ec_upd)
        @test length(ec_upd.compiled.ss_plan_cache.param_tapes) == 1
        @test Σ_u[1, 2] ≈ (0.4 * 0.85) * 0.02 * 0.03 atol=1e-14
        @test L_u * L_u' ≈ Σ_u atol=1e-14

        # Coupled multi-variable nonlinear tear Auto-NSSS exact closed-form parity & zero Core.Box
        tear_blk = EquationBlock(:tear2d; params=[:a => 0.4, :b => 0.3],
            variables=[VariableDecl(:x; bounds=(0.0, Inf)), VariableDecl(:y; bounds=(0.0, Inf)), VariableDecl(:z; bounds=(0.0, Inf))],
            equations=[:e1 => :(x[t] * exp(0.2 * y[t]) = 1.5 + a * y[t]),
                       :e2 => :(y[t]^2 + b * x[t] = 2.2),
                       :e3 => :(z[t] = x[t] + 2.0 * y[t])])
        ec_tear = Economy(tear_blk; name=:tear2d, compile_now=true)
        ss_tear = steady_state(ec_tear)
        @test ss_tear.converged && ss_tear.residual_norm < 1e-11
        xv, yv, zv = ss_tear.original
        @test xv * exp(0.2 * yv) ≈ 1.5 + 0.4 * yv atol=1e-11
        @test yv^2 + 0.3 * xv ≈ 2.2 atol=1e-11
        @test zv ≈ xv + 2.0 * yv atol=1e-11
        nd_body = Base.bodyfunction(only(methods(M._solve_ss_step_nd_typed!)))
        ct_nd = first(code_typed(nd_body,
            Tuple{Nothing,typeof(M._solve_ss_step_nd_typed!),Vector{Float64},Vector{Int},M.TapeKernel,
                  Nothing,Vector{Int},BitMatrix,Vector{Int},Int,Vector{M.VarDomain},Vector{Float64},
                  Nothing,Bool,Float64,Vector{Float64}}))[1]
        @test !any(t -> t === Core.Box, ct_nd.slottypes)
        s1_body = Base.bodyfunction(only(methods(M._solve_ss_step_1d_typed!)))
        ct_1d = first(code_typed(s1_body,
            Tuple{Nothing,typeof(M._solve_ss_step_1d_typed!),Vector{Float64},Int,M.TapeKernel,
                  Nothing,Vector{Int},Vector{M.VarDomain},Vector{Float64},Float64,Bool,Float64,Vector{Float64}}))[1]
        @test !any(t -> t === Core.Box, ct_1d.slottypes)

        # Pure-data SymExpr equations, zero-to_expr pointer reuse in _respec_from_ir, & O(ny) residuals
        ss_u = steady_state(ec_upd)
        sp1 = M._economy_to_compiled_spec(ec_upd, ss_u)
        @test all(eq -> eq.expr isa M.SymExpr, sp1.equations)
        @test occursin("=", M._equation_to_display(sp1.equations[1], sp1.endog, sp1.exog, sp1.params; mode=:text))
        @test occursin("=", M._equation_to_display(sp1.equations[1], sp1.endog, sp1.exog, sp1.params; mode=:latex))
        sp2 = M._respec_from_ir(sp1, Dict(:α => 0.32, :β => 0.97, :δ => 0.06, :ρ => 0.80, :σ1 => 0.025, :σ2 => 0.035))
        @test sp2.equations === sp1.equations && sp2.original_equations === sp1.original_equations
        @test sp2.param_values[:r_bar] ≈ (1 / 0.97 - 1 + 0.06) atol=1e-14
        let rng = Xoshiro(111601)
            yt = ss_u.values .+ 0.03 .* randn(rng, sp2.n_endog)
            yl = ss_u.values .+ 0.02 .* randn(rng, sp2.n_endog)
            yf = ss_u.values .+ 0.02 .* randn(rng, sp2.n_endog)
            ep = randn(rng, sp2.n_exog)
            F_vec = zeros(sp2.n_endog)
            M._eval_spec_residuals!(F_vec, sp2, yt, yl, yf, ep)
            F_ref = residual(sp2.compiled.kernel, yt, yl, yf, sp2.shock_L * ep, sp2.compiled.param_values)
            @test F_vec ≈ F_ref atol=1e-14
            for i in 1:sp2.n_endog
                @test M._eval_spec_residual(sp2, i, yt, yl, yf, ep) ≈ F_ref[i] atol=1e-14
            end
        end

        # EquationBlock & AgentBlock TapeKernel cache hits across economy_ssj_jacobian + JLD2 v2 round-trip
        hh_c = @agent CacheHH1116 begin
            @time discrete infinite
            @parameters beta = 0.96 gamma = 2.0
            @inputs r, w
            @outputs A, C
            @states begin
                @state a ∈ [0.0, 20.0] grid=DoubleExpGrid(20)
            end
            @shocks begin
                e ~ Rouwenhorst(rho=0.8, sigma=0.2, n=3)
            end
            @controls c
            @objective discount=beta flow=c^(1 - gamma) / (1 - gamma)
            @transition a′ = (1 + r) * a + w * e - c
            @aggregate A := ∫(a)
            @aggregate C := ∫(c)
        end
        firm_c = EquationBlock(:firm_c1116; inputs=[:K, :Z], outputs=[:r, :w],
            params=[:alpha => 0.36, :delta => 0.08], variables=[:K, :Z, :r, :w],
            equations=[:r_eq => :(r[t] = alpha * Z[t] * K[t]^(alpha - 1) - delta),
                       :w_eq => :(w[t] = (1 - alpha) * Z[t] * K[t]^alpha)])
        mkt_c = EquationBlock(:mkt_c1116; inputs=[:A, :K], outputs=[:mkt], variables=[:A, :K, :mkt],
            equations=[:m_eq => :(mkt[t] = A[t] - K[t])])
        dag_c = Economy(firm_c, hh_c, mkt_c; name=:dag_c1116)
        ge1 = economy_ssj_jacobian(dag_c, 8; unknowns=[:K], targets=[:mkt], shocks=[:Z], exogenous=Dict(:K => 3.0, :Z => 1.0))
        p_firm1 = firm_c.kernel_cache.payload
        p_hh1 = hh_c.kernel_cache.payload
        @test p_firm1 !== nothing && p_hh1 !== nothing
        ge2 = economy_ssj_jacobian(dag_c, 8; unknowns=[:K], targets=[:mkt], shocks=[:Z], exogenous=Dict(:K => 3.0, :Z => 1.0))
        @test firm_c.kernel_cache.payload === p_firm1 && hh_c.kernel_cache.payload === p_hh1
        @test ge1.G_U ≈ ge2.G_U atol=1e-13

        @test M.serial_fields(EquationBlock) == (:ir,) && M.serial_fields(AgentBlock) == (:ir,)
        mktempdir() do tmp
            f_ec = joinpath(tmp, "econ.jld2"); save_model(dag_c, f_ec)
            dag_l = load_model(f_ec)
            @test dag_l isa Economy && dag_l.blocks == dag_c.blocks
            f_ss = joinpath(tmp, "ss.jld2"); save_model(ss_tear, f_ss)
            ss_l = load_model(f_ss)
            @test ss_l isa EconomySteadyState{Float64} && ss_l.values == ss_tear.values
            # Legacy 2-type-param EconomySteadyState arity reduction fallback
            @test M._apply_type_params(EconomySteadyState, Any["Float64", Dict("kind" => "MEM", "name" => "Economy", "params" => nothing)]) === EconomySteadyState{Float64}
        end
    end

end
