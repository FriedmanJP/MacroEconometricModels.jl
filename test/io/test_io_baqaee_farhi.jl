# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, LinearAlgebra, SparseArrays

@testset "Baqaee-Farhi (2019) ProductionNetwork, Hessian & Equilibrium (6-Pillar Rigor)" begin
    # ── Shared helpers & read-only fixtures ──────────────────────────────────
    io_wiot = load_example(:wiot)

    function _fd_hessian(net; ε=1e-4)
        n = net.n
        H = zeros(n, n)
        for j in 1:n, k in 1:n
            function y(dj, dk)
                dA = zeros(n); dA[j] += dj; dA[k] += dk
                bf_equilibrium(net; dlogA=dA, tol=1e-12).dlogY
            end
            H[j, k] = (y(ε, ε) - y(ε, -ε) - y(-ε, ε) + y(-ε, -ε)) / (4ε^2)
        end
        H
    end

    io_3s = let
        Z = [50.0 80.0 40.0; 60.0 100.0 50.0; 30.0 70.0 40.0]
        Y = reshape([200.0, 300.0, 150.0], 3, 1)
        x = vec(sum(Z; dims=2)) .+ vec(Y)
        va_tot = x .- vec(sum(Z; dims=1))
        IOData(Z, Y, vcat(0.6 .* va_tot', 0.4 .* va_tot');
               sectors=["A", "B", "C"], va_cats=["L", "K"])
    end

    _roundabout_io(ω::Float64=0.4) =
        IOData(reshape([ω], 1, 1), reshape([1 - ω], 1, 1), reshape([1 - ω], 1, 1); sectors=["X"])

    function _roundabout_closed(dlogA::Float64, θ::Float64, ω::Float64=0.4)
        A = exp(dlogA)
        abs(θ - 1.0) < 1e-12 ? dlogA / (1 - ω) : -(1 / (1 - θ)) * log((1 - ω) / (A^(1 - θ) - ω))
    end

    @testset "1. ProductionNetwork calibration & elasticity validation (M-3)" begin
        # Single-nest, single-factor invariants
        net = production_network(io_wiot)
        @test net isa ProductionNetwork && net.n == 2 && net.M == 2 && net.F == 1 && net.nests === :single
        N = 1 + net.M + net.F
        Ω = Matrix(net.Omega)
        @test all(abs.(sum(Ω[1:(1 + net.M), :]; dims=2) .- 1) .< 1e-12)
        @test all(abs.(sum(Ω[(net.M + 2):N, :]; dims=2)) .< 1e-12)
        @test net.lambda[1] ≈ 1.0 atol=1e-12
        @test sum(net.lambda[(net.M + 2):N]) ≈ 1.0 atol=1e-12
        @test [net.lambda[g] for g in net.outer_nodes] ≈ domar_weights(io_wiot) atol=1e-12
        @test Ω[2, 2] ≈ io_wiot.Z[1, 1] / io_wiot.x[1] atol=1e-12
        @test Ω[2, 3] ≈ io_wiot.Z[2, 1] / io_wiot.x[1] atol=1e-12
        @test Ω[2, 4] ≈ sum(io_wiot.va[:, 1]) / io_wiot.x[1] atol=1e-12

        # Multi-factor via :va_cats & explicit matrix; two-nest structure
        net_f = production_network(io_wiot; factors=:va_cats)
        @test net_f.F == 2
        @test net_f.lambda[(net_f.M + 2):end] ≈ vec(sum(io_wiot.va; dims=2)) ./ sum(io_wiot.va) atol=1e-12

        net_2 = production_network(io_wiot; nests=:two, theta=0.5, epsilon=0.8, eta=1.0, sigma=0.9)
        @test net_2.M == 3 * net_2.n && net_2.nests === :two
        @test [net_2.lambda[g] for g in net_2.outer_nodes] ≈ domar_weights(io_wiot) atol=1e-10
        @test net_2.theta ≈ [0.9, 0.8, 0.8, 0.5, 0.5, 1.0, 1.0] atol=1e-12

        V = [300.0 1000.0; 350.0 400.0]
        net_h = production_network(io_wiot; theta=[0.2, 1.5], sigma=0.9, factors=V)
        @test net_h.F == 2 && net_h.theta ≈ [0.9, 0.2, 1.5]

        # Negative-share clipping (<=1% warns & passes; >1% errors with check=true)
        Zneg = copy(io_wiot.Z); Zneg[2, 1] = -5.0
        io_neg = IOData(Zneg, io_wiot.Y, reshape([1000.0, 2000.0] .- vec(sum(Zneg; dims=1)), 1, 2); check=false)
        net_neg = @test_logs (:warn, r"clipped") production_network(io_neg; check=true)
        @test all(Matrix(net_neg.Omega) .>= -1e-15)
        Zbig = copy(io_wiot.Z); Zbig[2, 1] = -20.0
        io_big = IOData(Zbig, io_wiot.Y, reshape([1000.0, 2000.0] .- vec(sum(Zbig; dims=1)), 1, 2); check=false)
        @test_throws ArgumentError production_network(io_big; check=true)
        @test all(Matrix(production_network(io_big; check=false).Omega) .>= -1e-15)

        # M-3: Reject negative / non-finite CES elasticities; accept Leontief (0.0)
        @test production_network(io_wiot; theta=0.0, sigma=0.0, epsilon=0.0, eta=0.0) isa ProductionNetwork
        @test_throws ArgumentError production_network(io_wiot; theta=-2.0)
        @test_throws ArgumentError production_network(io_wiot; sigma=-1.0)
        @test_throws ArgumentError production_network(io_wiot; epsilon=-0.5)
        @test_throws ArgumentError production_network(io_wiot; eta=-0.1)
        @test_throws ArgumentError production_network(io_wiot; theta=[1.0, -0.1])
        @test_throws ArgumentError production_network(io_wiot; sigma=NaN)
        @test_throws ArgumentError production_network(io_wiot; nests=:custom)
        @test_throws ArgumentError production_network(io_wiot; factors=:bogus)
        @test_throws ArgumentError production_network(io_wiot; factors=ones(1, 3))
    end

    @testset "2. Generalized Hessian, Elasticities & bf_quadratic (Oracles 3a–7)" begin
        # Cobb-Douglas zero Hessian + substitutes positive diagonal
        bf_cd = baqaee_farhi(production_network(io_wiot))
        @test bf_cd.first_order ≈ domar_weights(io_wiot) atol=1e-12
        @test maximum(abs, bf_cd.second_order) <= 1e-12
        bf_sub = baqaee_farhi(production_network(io_wiot; theta=2.0, sigma=1.0))
        @test all(diag(bf_sub.second_order) .> 0.0)

        # Oracle 3a: 2-sector 1-factor FD match
        net_a = production_network(io_wiot; theta=2.0, sigma=0.9)
        Ha = baqaee_farhi(net_a).second_order
        @test maximum(abs.(Ha .- _fd_hessian(net_a))) < 1e-5
        @test maximum(abs.(Ha .- Ha')) < 1e-12

        # Oracle 3b: 3-sector 2-factor FD match
        net_b = production_network(io_3s; theta=0.5, sigma=0.9, factors=:va_cats)
        Hb = baqaee_farhi(net_b).second_order
        @test maximum(abs.(Hb .- _fd_hessian(net_b))) < 1e-5
        @test maximum(abs.(Hb .- Hb')) < 1e-12

        # Oracle 3c: two-nest FD match
        net_c = production_network(io_wiot; nests=:two, theta=0.5, epsilon=0.8, eta=1.0, sigma=0.9)
        Hc = baqaee_farhi(net_c).second_order
        @test maximum(abs.(Hc .- _fd_hessian(net_c))) < 1e-5

        # Uniform-θ consistency (scalar vs vector) & structural invariants
        @test baqaee_farhi(production_network(io_wiot; theta=[2.0, 2.0], sigma=0.9)).second_order ≈ Ha atol=1e-12
        net_inv = production_network(io_wiot; theta=0.3, sigma=0.8, factors=:va_cats, nests=:two)
        bf_inv = baqaee_farhi(net_inv)
        @test bf_inv.elasticities.dlambda_dlogA ≈ bf_inv.second_order atol=1e-14
        sys = MacroEconometricModels._bf_local_system(net_inv)
        @test all(abs.(vec(sum(sys.Ψ_F; dims=2)) .- 1) .< 1e-8)
        @test maximum(abs, bf_elasticities(net_a).dlogw_dlogA) < 1e-12

        # L-4: near-Leontief multi-factor accuracy (no normal-equation squaring)
        net_near_l = production_network(io_3s; theta=0.05, sigma=0.05, factors=:va_cats)
        H_nl = baqaee_farhi(net_near_l).second_order
        @test maximum(abs.(H_nl .- _fd_hessian(net_near_l; ε=1e-5))) < 1e-4

        # bf_quadratic matches v' H v on 1-factor, 2-factor, and two-nest networks + FD check
        v3 = [0.1, -0.05, 0.02]
        @test bf_quadratic(net_b, v3) ≈ dot(v3, Hb * v3) atol=1e-12
        v2 = [0.1, -0.2]
        @test bf_quadratic(net_a, v2) ≈ dot(v2, Ha * v2) atol=1e-12
        @test bf_quadratic(net_inv, v2) ≈ dot(v2, bf_inv.second_order * v2) atol=1e-12

        # Directional central FD match of 0.5 * bf_quadratic(net, v) against bf_equilibrium
        ε_d = 1e-4
        eq_p = bf_equilibrium(net_b; dlogA=ε_d .* v3, tol=1e-13).dlogY
        eq_m = bf_equilibrium(net_b; dlogA=-ε_d .* v3, tol=1e-13).dlogY
        fd_quad_b = (eq_p + eq_m) / (ε_d^2)
        @test bf_quadratic(net_b, v3) ≈ fd_quad_b atol=1e-6

        # I3: True sparse O(N + nnz(Ω)) memory & parity on banded two-nest multi-factor network
        let n_sp = 250
            Z_sp = zeros(n_sp, n_sp)
            for i in 1:n_sp
                Z_sp[i, i] = 10.0
                Z_sp[i, mod1(i + 1, n_sp)] = 5.0
            end
            Y_sp = reshape(fill(50.0, n_sp), n_sp, 1)
            x_sp = vec(sum(Z_sp; dims=2)) .+ vec(Y_sp)
            va_tot = x_sp .- vec(sum(Z_sp; dims=1))
            alpha_sp = [isodd(i) ? 0.75 : 0.25 for i in 1:n_sp]
            va_sp = vcat((alpha_sp .* va_tot)', ((1.0 .- alpha_sp) .* va_tot)')
            io_sp = IOData(Z_sp, Y_sp, va_sp; va_cats=["L", "K"])
            net_sp = production_network(io_sp; nests=:two, factors=:va_cats,
                                        theta=0.6, epsilon=0.8, eta=1.3, sigma=1.1)
            N_sp = 1 + net_sp.M + net_sp.F   # 1 + 750 + 2 = 753; dense N×N = 4.54 MB
            v_sp = [sin(Float64(i)) * 0.05 for i in 1:n_sp]
            bf_none = baqaee_farhi(net_sp; hessian=:none, elasticities=false)
            @test isempty(bf_none.second_order) && bf_none.elasticities === nothing
            q_warm = bf_quadratic(net_sp, v_sp)
            alloc_q = @allocated bf_quadratic(net_sp, v_sp)
            @test isfinite(q_warm) && abs(q_warm) > 1e-8
            # Must stay strictly below half a single dense N×N Float64 matrix (proves zero N×N!)
            @test alloc_q < (N_sp * N_sp * sizeof(Float64)) ÷ 2
        end

        # Options & warnings
        bf0 = baqaee_farhi(net_a; hessian=:none, elasticities=false)
        @test isempty(bf0.second_order) && bf0.elasticities === nothing
        @test size(baqaee_farhi(net_a; hessian=:full).second_order) == (2, 2)
        @test_throws ArgumentError baqaee_farhi(net_a; hessian=:bogus)
        net_mu = production_network(io_wiot; mu=[1.2, 1.0])
        @test_logs (:warn, r"μ ≠ 1") baqaee_farhi(net_mu; hessian=:none, elasticities=false)
    end

    @testset "3. bf_equilibrium oracles, log-sum-exp & near-CD stability (M-2)" begin
        # Oracle 1: Cobb-Douglas exactness for large shocks across nests & factors
        for nests in (:single, :two), factors in (:single, :va_cats)
            net = production_network(io_wiot; nests=nests, factors=factors,
                                     theta=1.0, sigma=1.0, epsilon=1.0, eta=1.0)
            λ_out = [net.lambda[g] for g in net.outer_nodes]
            Λ = net.lambda[(net.M + 2):end]
            for dA in ([0.5, -0.5], [-0.5, -0.3], [0.0, 0.0])
                eq = bf_equilibrium(net; dlogA=dA)
                @test eq.converged
                @test eq.dlogY ≈ dot(λ_out, dA) atol=1e-10
            end
            dL = fill(0.2, net.F)
            @test bf_equilibrium(net; dlogL=dL).dlogY ≈ dot(Λ, dL) atol=1e-10
        end

        # Oracle 2: Hulten gradient via central FD (productivity & factor supplies)
        net2 = production_network(io_wiot; theta=0.5, sigma=0.9, factors=:va_cats)
        ε = 1e-5
        gA = [(bf_equilibrium(net2; dlogA=(v = zeros(2); v[i] = ε; v)).dlogY -
               bf_equilibrium(net2; dlogA=(v = zeros(2); v[i] = -ε; v)).dlogY) / (2ε) for i in 1:2]
        @test gA ≈ [net2.lambda[g] for g in net2.outer_nodes] atol=1e-6
        gL = [(bf_equilibrium(net2; dlogL=(v = zeros(2); v[f] = ε; v)).dlogY -
               bf_equilibrium(net2; dlogL=(v = zeros(2); v[f] = -ε; v)).dlogY) / (2ε) for f in 1:2]
        @test gL ≈ net2.lambda[(net2.M + 2):end] atol=1e-6

        # Oracle 4: closed-form roundabout economy
        io1 = _roundabout_io(0.4)
        for θ in (0.5, 1.0, 2.0)
            net_r = production_network(io1; theta=θ, sigma=1.0)
            for dA in (-0.3, 0.0, 0.1, 0.5)
                eq = bf_equilibrium(net_r; dlogA=[dA])
                @test eq.converged
                @test eq.dlogY ≈ _roundabout_closed(dA, θ, 0.4) atol=1e-10
            end
        end

        # M-2 (1): Near-Cobb-Douglas cancellation-free precision at θ = 1 ± 1e-10 (F=2)
        net_cd = production_network(io_wiot; theta=1.0, sigma=1.0, factors=:va_cats)
        net_near = production_network(io_wiot; theta=1.0 + 1e-10, sigma=1.0, factors=:va_cats)
        eq_cd = bf_equilibrium(net_cd; dlogA=[0.2, 0.0], tol=1e-12)
        eq_near = bf_equilibrium(net_near; dlogA=[0.2, 0.0], tol=1e-12)
        @test eq_near.converged && eq_near.residual < 1e-12
        @test eq_near.dlogY ≈ eq_cd.dlogY atol=1e-9

        # M-2 (2): Log-sum-exp overflow/underflow immunity at extreme (θ=50, log_p=[-20, 0])
        lp_ext = [0.0, -20.0, 0.0]
        c_ext = MacroEconometricModels._bf_unit_log_cost_nz(1, lp_ext, [2, 3], [0.5, 0.5], 50.0, 0.0)
        @test isfinite(c_ext)
        # Exact: (1/-49) * log(0.5*exp(980) + 0.5) ≈ -20 - log(0.5)/49 = -20 + log(2)/49
        @test c_ext ≈ -20.0 + log(2.0) / 49.0 atol=1e-12
        oc = Int[]; ov = Float64[]
        MacroEconometricModels._bf_cost_share_row!(oc, ov, [2, 3], [0.5, 0.5], lp_ext, 50.0)
        @test all(isfinite, ov)
        @test sum(ov) ≈ 1.0 atol=1e-12
        @test ov[1] ≈ 1.0 atol=1e-12

        # High-elasticity large feasible shocks converge cleanly without overflow/NaN
        # (Note: at θ=50, dlogA=[-20,-2], naive exp((1-θ)*log_p) underflows/overflows!)
        net_hi = production_network(io_wiot; theta=50.0, sigma=5.0)
        eq_hi = bf_equilibrium(net_hi; dlogA=[-20.0, -2.0])
        @test eq_hi.converged && isfinite(eq_hi.dlogY) && all(eq_hi.p .> 0)
        net_hi2 = production_network(io_wiot; theta=10.0, sigma=5.0)
        eq_hi2 = bf_equilibrium(net_hi2; dlogA=[-2.0, 0.2])
        @test eq_hi2.converged && isfinite(eq_hi2.dlogY) && all(eq_hi2.p .> 0)

        # method=:fixedpoint agrees with :newton; zero shock = 0; max_iter=1 warns
        net_fp = production_network(io_wiot; theta=0.5, sigma=0.9)
        @test bf_equilibrium(net_fp; dlogA=[0.1, 0.0], method=:fixedpoint).dlogY ≈
              bf_equilibrium(net_fp; dlogA=[0.1, 0.0], method=:newton).dlogY atol=1e-8
        @test abs(bf_equilibrium(net_fp).dlogY) < 1e-12
        eq_nc = @test_logs (:warn, r"failed to converge") bf_equilibrium(
            net2; dlogA=[0.5, -0.4], max_iter=1, tol=1e-14)
        @test !eq_nc.converged
        @test_throws ArgumentError bf_equilibrium(net_fp; method=:bogus)
    end

    @testset "4. bf_shock_curve: O(s^3) accuracy & μ ≠ 1 warning (M-4)" begin
        net_s = production_network(io_wiot; theta=0.5, sigma=0.9)
        sc = bf_shock_curve(net_s, 1; range=(-0.2, 0.2), n_points=5)
        @test sc isa BFShockCurve && sc.sector_index == 1 && length(sc.shocks) == 5
        iz = findfirst(iszero, sc.shocks)
        @test abs(sc.exact[iz]) < 1e-12 && abs(sc.hulten[iz]) < 1e-14 && abs(sc.second_order[iz]) < 1e-14
        # Complements amplify negative shocks: exact < Hulten strictly at s = -0.2
        @test sc.exact[1] < sc.hulten[1] - 1e-4

        # Pillar 4: Perturbation scaling check — 2nd-order error scales as O(s^3) (ratio ~8 when s doubles)
        sc_pert = bf_shock_curve(net_s, 1; range=(0.02, 0.04), n_points=2, tol=1e-13)
        err1 = abs(sc_pert.exact[1] - sc_pert.second_order[1])
        err2 = abs(sc_pert.exact[2] - sc_pert.second_order[2])
        @test err1 < 1e-5 && (err2 / err1 > 6.5 && err2 / err1 < 9.5)

        # String & Symbol sector selectors + invalid selector/range errors
        @test bf_shock_curve(net_s, "Manufacturing"; n_points=3).sector_index == 2
        @test bf_shock_curve(net_s, :Manufacturing; n_points=3).sector_index == 2
        @test_throws ArgumentError bf_shock_curve(net_s, 1; n_points=1)
        @test_throws ArgumentError bf_shock_curve(net_s, 1; range=(0.2, 0.1))
        @test_throws ArgumentError bf_shock_curve(net_s, 99)
        @test_throws ArgumentError bf_shock_curve(net_s, "NoSuchSector")

        # M-4: μ ≠ 1 emits warning because efficient-economy Hulten/2nd-order is non-tangent
        net_w = production_network(io_wiot; theta=0.5, sigma=2.0, mu=[1.5, 1.0])
        @test_logs (:warn, r"μ ≠ 1") bf_shock_curve(net_w, 1; range=(-0.05, 0.05), n_points=3)
    end
end
