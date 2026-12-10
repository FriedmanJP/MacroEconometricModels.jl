# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, LinearAlgebra, SparseArrays

# ── hard-coded economies (no RNG) ────────────────────────────────────────────

"""Central finite-difference Hessian of bf_equilibrium dlogY w.r.t. dlogA."""
function _fd_hessian(net; ε=1e-4)
    n = net.n
    H = zeros(n, n)
    for j in 1:n, k in 1:n
        function y(dj, dk)
            dA = zeros(n)
            dA[j] += dj
            dA[k] += dk
            return bf_equilibrium(net; dlogA=dA, tol=1e-12).dlogY
        end
        H[j, k] = (y(ε, ε) - y(ε, -ε) - y(-ε, ε) + y(-ε, -ε)) / (4ε^2)
    end
    return H
end

"""Balanced 3-sector 2-factor IO table (hard-coded)."""
function _three_sector_io()
    Z = [50.0 80.0 40.0;
         60.0 100.0 50.0;
         30.0 70.0 40.0]
    Y = reshape([200.0, 300.0, 150.0], 3, 1)
    x = vec(sum(Z; dims=2)) .+ vec(Y)
    va_tot = x .- vec(sum(Z; dims=1))
    va = vcat(0.6 .* va_tot', 0.4 .* va_tot')
    return IOData(Z, Y, va; sectors=["A", "B", "C"], va_cats=["L", "K"])
end

"""One-sector roundabout economy: ω intermediate share, labour share 1−ω."""
function _roundabout_io(ω::Float64=0.4)
    # x=1, Z=ω, Y=1−ω, va=1−ω  (GDP = 1−ω, Domar λ = 1/(1−ω))
    Z = reshape([ω], 1, 1)
    Y = reshape([1 - ω], 1, 1)
    va = reshape([1 - ω], 1, 1)
    return IOData(Z, Y, va; sectors=["X"])
end

"""Closed-form dlogY for the one-sector CES roundabout economy (E=1, no dlogL).

Hand derivation
---------------
Cost: p = A⁻¹ [ω p^{1−θ} + (1−ω) w^{1−θ}]^{1/(1−θ)}  (θ≠1)
      log p = −log A + ω log p + (1−ω) log w          (θ=1)
Single factor, E=1 ⇒ w L = 1 with L = Λ̃ = 1 ⇒ w = 1.
From the CES fixed point:
  p^{1−θ} = (1−ω) / (A^{1−θ} − ω)
  p = [(1−ω)/(A^{1−θ} − ω)]^{1/(1−θ)}
  dlogY = −log p = −1/(1−θ) · log( (1−ω)/(A^{1−θ} − ω) )
Cobb-Douglas limit θ→1: dlogY = log A / (1−ω) = λ · dlogA.
"""
function _roundabout_closed(dlogA::Float64, θ::Float64, ω::Float64=0.4)
    A = exp(dlogA)
    if abs(θ - 1.0) < 1e-12
        return dlogA / (1 - ω)
    else
        return -(1 / (1 - θ)) * log((1 - ω) / (A^(1 - θ) - ω))
    end
end

@testset "ProductionNetwork calibration" begin
    io = load_example(:wiot)

    @testset "single nest, single factor" begin
        net = production_network(io)
        @test net isa ProductionNetwork
        @test net.n == 2
        @test net.M == 2
        @test net.F == 1
        @test net.nests === :single
        N = 1 + net.M + net.F
        @test size(net.Omega) == (N, N)
        @test length(net.theta) == 1 + net.M
        @test length(net.lambda) == N
        @test length(net.factor_supplies) == net.F
        @test length(net.parent) == N
        @test length(net.outer_nodes) == net.n

        # structural invariants
        Ω = Matrix(net.Omega)
        @test all(abs.(sum(Ω[1:1+net.M, :]; dims=2) .- 1) .< 1e-12)  # HH+producers rows sum to 1
        @test all(abs.(sum(Ω[net.M+2:N, :]; dims=2)) .< 1e-12)       # factor rows zero
        @test net.lambda[1] ≈ 1 atol=1e-12
        @test sum(net.lambda[net.M+2:N]) ≈ 1 atol=1e-12

        # Domar on real sectors matches sales/GDP
        gdp = sum(io.va)
        λ_sec = [net.lambda[g] for g in net.outer_nodes]
        @test λ_sec ≈ io.x ./ gdp atol=1e-12

        # row-orientation share check: producer 1 on supplier 1 = Z[1,1]/x[1]
        # node of producer 1 is 2; supplier 1 is node 2
        @test Ω[2, 2] ≈ io.Z[1, 1] / io.x[1] atol=1e-12
        @test Ω[2, 3] ≈ io.Z[2, 1] / io.x[1] atol=1e-12
        @test Ω[2, 4] ≈ sum(io.va[:, 1]) / io.x[1] atol=1e-12
    end

    @testset "multi-factor via :va_cats" begin
        net = production_network(io; factors=:va_cats)
        @test net.F == 2
        @test net.lambda[1] ≈ 1 atol=1e-12
        @test sum(net.lambda[net.M+2:end]) ≈ 1 atol=1e-12
        # factor Domars = factor income / GDP
        gdp = sum(io.va)
        Λ = net.lambda[net.M+2:end]
        @test Λ ≈ vec(sum(io.va; dims=2)) ./ gdp atol=1e-12
    end

    @testset "two-nest structure" begin
        net = production_network(io; nests=:two, theta=0.5, epsilon=0.8, eta=1.0)
        @test net.M == 3 * net.n
        @test net.nests === :two
        N = 1 + net.M + net.F
        Ω = Matrix(net.Omega)
        @test all(abs.(sum(Ω[1:1+net.M, :]; dims=2) .- 1) .< 1e-12)
        @test net.lambda[1] ≈ 1 atol=1e-12
        @test sum(net.lambda[net.M+2:N]) ≈ 1 atol=1e-12
        # outer-node Domars still equal sales/GDP
        gdp = sum(io.va)
        λ_out = [net.lambda[g] for g in net.outer_nodes]
        @test λ_out ≈ io.x ./ gdp atol=1e-10
        # parent map: fictitious nodes point to real sectors
        @test net.parent[1] == 0
        @test all(net.parent[g] > 0 for g in 2:1+net.M)
        @test all(net.parent[net.M+2:N] .== 0)
        # theta length and assignment: [σ, ε…, θ…, η…]
        @test length(net.theta) == 1 + net.M
        @test net.theta[1] ≈ 1.0          # default sigma
        @test all(net.theta[2:3] .≈ 0.8)  # epsilon on outers
        @test all(net.theta[4:5] .≈ 0.5)  # theta on inter bundles
        @test all(net.theta[6:7] .≈ 1.0)  # eta on VA bundles
    end

    @testset "heterogeneous elasticities + factor matrix" begin
        V = [300.0 1000.0; 350.0 400.0]   # same as wiot va
        net = production_network(io; theta=[0.2, 1.5], sigma=0.9,
                                 factors=V)
        @test net.F == 2
        @test net.theta[1] ≈ 0.9
        @test net.theta[2] ≈ 0.2
        @test net.theta[3] ≈ 1.5
    end

    @testset "negative-share clipping" begin
        # Inject a small negative intermediate flow; keep column balance via VA.
        Z = [150.0 500.0; 200.0 100.0]
        Y = reshape([350.0, 1700.0], 2, 1)
        Zneg = copy(Z)
        Zneg[2, 1] = -5.0          # small negative (~0.5% of x=1000)
        x = [1000.0, 2000.0]
        va_adj = reshape(x .- vec(sum(Zneg; dims=1)), 1, 2)
        io_neg = IOData(Zneg, Y, va_adj; check=false)
        net = production_network(io_neg; check=false)
        Ω = Matrix(net.Omega)
        @test all(Ω .>= -1e-15)
        @test all(abs.(sum(Ω[1:1+net.M, :]; dims=2) .- 1) .< 1e-10)

        # >1% clipped mass with check=true is an error.
        Zbig = copy(Z)
        Zbig[2, 1] = -20.0         # 20 / (150+20+650) = 2.4% of producer-1 row
        va_big = reshape(x .- vec(sum(Zbig; dims=1)), 1, 2)
        io_big = IOData(Zbig, Y, va_big; check=false)
        @test_throws ArgumentError production_network(io_big; check=true)
        net_ok = production_network(io_big; check=false)
        @test all(Matrix(net_ok.Omega) .>= -1e-15)
    end

    @testset "rejects :custom nests" begin
        @test_throws ArgumentError production_network(io; nests=:custom)
    end

    @testset "show / report smoke" begin
        net = production_network(io)
        s = sprint(show, net)
        @test occursin("ProductionNetwork", s)
        mktemp() do _, ioh
            redirect_stdout(ioh) do
                report(net)
            end
        end
    end

    @testset "ProductionNetwork serialization" begin
        net = production_network(io; theta=0.5, sigma=0.9)
        net2 = MacroEconometricModels._reconstruct_from_container(
            MacroEconometricModels._build_container(net))
        @test net2 isa ProductionNetwork
        @test Matrix(net2.Omega) ≈ Matrix(net.Omega)
        @test net2.theta ≈ net.theta
        @test net2.lambda ≈ net.lambda
        @test net2.n == net.n && net2.M == net.M && net2.F == net.F
        @test net2.nests === net.nests
    end
end

@testset "Baqaee-Farhi first-order (Hulten)" begin
    io = load_example(:wiot)
    λ = domar_weights(io)
    gdp = sum(io.va)
    @test λ ≈ io.x ./ gdp                              # sales / GDP
    @test sum(λ) ≈ sum(io.x) / gdp

    bf = baqaee_farhi(production_network(io))
    # Hulten: first-order output elasticity to productivity = Domar weight
    @test bf.first_order ≈ λ atol=1e-10
    @test length(bf.first_order) == 2
end

@testset "Baqaee-Farhi second-order term" begin
    io = load_example(:wiot)
    bf = baqaee_farhi(production_network(io))   # Cobb-Douglas default
    H = bf.second_order
    @test size(H) == (2, 2)
    @test issymmetric(round.(H; digits=10))     # Hessian is symmetric
    # Cobb-Douglas (θ=σ=1): no second-order reallocation, term is zero
    @test all(abs.(H) .<= 1e-8)
    # gross substitutes (θ>1) raise the diagonal (variance ≥ 0)
    bf_s = baqaee_farhi(production_network(io; theta=2.0, sigma=1.0))
    @test sum(diag(bf_s.second_order)) >= sum(diag(H)) - 1e-8
    @test all(diag(bf_s.second_order) .>= -1e-8)
end

@testset "B&F generalized Hessian (IO2-B2)" begin
    io = load_example(:wiot)

    # ── Oracle 3a: 2-sector single-factor FD ──────────────────────────────────
    @testset "Oracle 3a: 2-sec 1-factor FD" begin
        net = production_network(io; theta=2.0, sigma=0.9)
        H = baqaee_farhi(net).second_order
        H_fd = _fd_hessian(net)
        @test maximum(abs.(H .- H_fd)) < 1e-5
        @test maximum(abs.(H .- H')) < 1e-8
    end

    # ── Oracle 3b: 3-sector 2-factor FD ───────────────────────────────────────
    @testset "Oracle 3b: 3-sec 2-factor FD" begin
        io3 = _three_sector_io()
        net = production_network(io3; theta=0.5, sigma=0.9, factors=:va_cats)
        @test net.n == 3 && net.F == 2
        H = baqaee_farhi(net).second_order
        H_fd = _fd_hessian(net)
        @test maximum(abs.(H .- H_fd)) < 1e-5
        @test maximum(abs.(H .- H')) < 1e-8
    end

    # ── Oracle 3c: two-nest FD ────────────────────────────────────────────────
    @testset "Oracle 3c: two-nest FD" begin
        net = production_network(io; nests=:two, theta=0.5, epsilon=0.8,
                                 eta=1.0, sigma=0.9)
        H = baqaee_farhi(net).second_order
        H_fd = _fd_hessian(net)
        @test maximum(abs.(H .- H_fd)) < 1e-5
        @test size(H) == (2, 2)
    end

    # ── Oracle 6: uniform-θ consistency ───────────────────────────────────────
    @testset "Oracle 6: uniform-θ consistency" begin
        # Scalar θ vs constant vector θ on ProductionNetwork must match exactly
        net_s = production_network(io; theta=2.0, sigma=0.9)
        net_v = production_network(io; theta=[2.0, 2.0], sigma=0.9)
        Hs = baqaee_farhi(net_s).second_order
        Hv = baqaee_farhi(net_v).second_order
        @test Hs ≈ Hv atol=1e-12

        # First-order (Hulten) matches Domar weights
        bf_net = baqaee_farhi(net_s)
        @test bf_net.first_order ≈ domar_weights(io) atol=1e-12

        # Cobb-Douglas gives zero Hessian
        @test all(abs.(baqaee_farhi(production_network(io)).second_order) .<= 1e-10)
    end

    # ── Oracle 7: structural invariants ───────────────────────────────────────
    @testset "Oracle 7: structural invariants" begin
        net = production_network(io; theta=0.3, sigma=0.8, factors=:va_cats,
                                 nests=:two)
        bf = baqaee_farhi(net)
        H = bf.second_order
        @test H ≈ H' atol=1e-8
        @test bf.lambda[1] ≈ 1 atol=1e-12
        @test sum(bf.Lambda) ≈ 1 atol=1e-12
        @test length(bf.first_order) == net.n

        # Ψ factor columns sum to ~1 node-wise (CRS homogeneity)
        sys = MacroEconometricModels._bf_local_system(net)
        Ψ_F = sys.Ψ_F
        @test all(abs.(vec(sum(Ψ_F; dims=2)) .- 1) .< 1e-8)

        # Elasticities shapes
        e = bf.elasticities
        @test e !== nothing
        @test size(e.dlogw_dlogA) == (net.F, net.n)
        @test size(e.dlogp_dlogA) == (net.n, net.n)
        @test size(e.dlambda_dlogA) == (net.n, net.n)
        @test e.dlambda_dlogA ≈ H atol=1e-14

        # Single-factor: dlogw/dlogA ≡ 0
        net1 = production_network(io; theta=2.0)
        e1 = bf_elasticities(net1)
        @test all(abs.(e1.dlogw_dlogA) .< 1e-12)
    end

    # ── bf_quadratic without forming H ────────────────────────────────────────
    @testset "bf_quadratic" begin
        io3 = _three_sector_io()
        net = production_network(io3; theta=0.5, sigma=0.9, factors=:va_cats)
        H = baqaee_farhi(net).second_order
        v = [0.1, -0.05, 0.02]
        @test bf_quadratic(net, v) ≈ dot(v, H * v) atol=1e-12

        # Single-factor path
        net1 = production_network(io; theta=2.0, sigma=0.9)
        H1 = baqaee_farhi(net1).second_order
        v1 = [0.1, -0.2]
        @test bf_quadratic(net1, v1) ≈ dot(v1, H1 * v1) atol=1e-12
    end

    # ── μ ≠ 1 warns: Hessian is the efficient 2019 formula ────────────────────
    @testset "μ ≠ 1 Hessian warning" begin
        netμ = production_network(io; mu=[1.2, 1.0])
        @test_logs (:warn, r"μ ≠ 1") baqaee_farhi(netμ; hessian=:none, elasticities=false)
    end

    # ── hessian=:none / :auto ─────────────────────────────────────────────────
    @testset "hessian options" begin
        net = production_network(io; theta=2.0)
        bf0 = baqaee_farhi(net; hessian=:none, elasticities=false)
        @test isempty(bf0.second_order)
        @test bf0.elasticities === nothing
        bf1 = baqaee_farhi(net; hessian=:full)
        @test size(bf1.second_order) == (2, 2)
        bf2 = baqaee_farhi(net; hessian=:auto)
        @test size(bf2.second_order) == (2, 2)
    end

    # ── bf_shock_curve ────────────────────────────────────────────────────────
    @testset "bf_shock_curve" begin
        net = production_network(io; theta=0.5, sigma=0.9)
        sc = bf_shock_curve(net, 1; range=(-0.2, 0.2), n_points=5)
        @test sc isa BFShockCurve
        @test length(sc.shocks) == 5
        @test sc.sector_index == 1
        # At zero shock all three series are ~0
        iz = findfirst(iszero, sc.shocks)
        @test iz !== nothing
        @test abs(sc.exact[iz]) < 1e-10
        @test abs(sc.hulten[iz]) < 1e-14
        @test abs(sc.second_order[iz]) < 1e-14
        # Complements (θ<1): exact curve more concave than Hulten for large |shock|
        # At negative shock end, exact ≤ Hulten + tol (losses amplified)
        @test sc.exact[1] <= sc.hulten[1] + 1e-6

        sc2 = bf_shock_curve(net, "Manufacturing"; n_points=3)
        @test sc2.sector_index == 2
    end

    # ── show / report / plot ──────────────────────────────────────────────────
    @testset "show / report / plot" begin
        net = production_network(io; theta=2.0, sigma=0.9)
        bf = baqaee_farhi(net)
        e = bf.elasticities
        sc = bf_shock_curve(net, 1; n_points=5, range=(-0.1, 0.1))
        for obj in (bf, e, sc)
            s = sprint(show, obj)
            @test !isempty(s)
            mktemp() do _, ioh
                redirect_stdout(ioh) do
                    report(obj)
                end
            end
            p = plot_result(obj)
            @test p isa PlotOutput
        end
    end
end

@testset "bf_equilibrium oracles" begin
    io = load_example(:wiot)

    # ── Oracle 1: Cobb-Douglas exactness for large shocks ────────────────────
    @testset "Oracle 1: Cobb-Douglas exactness" begin
        for nests in (:single, :two), factors in (:single, :va_cats)
            net = production_network(io; nests=nests, factors=factors,
                                     theta=1.0, sigma=1.0, epsilon=1.0, eta=1.0)
            λ_out = [net.lambda[g] for g in net.outer_nodes]
            Λ = net.lambda[net.M+2:end]
            for dA in ([0.5, -0.5], [0.5, 0.5], [-0.5, -0.3], [0.0, 0.0])
                eq = bf_equilibrium(net; dlogA=dA)
                @test eq.converged
                hult = dot(λ_out, dA)
                @test eq.dlogY ≈ hult atol=1e-10
                @test eq.hulten ≈ hult atol=1e-14
            end
            # factor-supply shock only
            dL = fill(0.2, net.F)
            eqL = bf_equilibrium(net; dlogL=dL)
            @test eqL.converged
            @test eqL.dlogY ≈ dot(Λ, dL) atol=1e-10
        end
    end

    # ── Oracle 2: Hulten gradient via central FD ─────────────────────────────
    @testset "Oracle 2: Hulten gradient (central FD)" begin
        net = production_network(io; theta=0.5, sigma=0.9, factors=:va_cats)
        λ_out = [net.lambda[g] for g in net.outer_nodes]
        ε = 1e-5
        g = zeros(net.n)
        for i in 1:net.n
            dAp = zeros(net.n); dAp[i] = ε
            dAm = zeros(net.n); dAm[i] = -ε
            yp = bf_equilibrium(net; dlogA=dAp).dlogY
            ym = bf_equilibrium(net; dlogA=dAm).dlogY
            g[i] = (yp - ym) / (2ε)
        end
        @test g ≈ λ_out atol=1e-6

        # multi-factor labour gradient
        Λ = net.lambda[net.M+2:end]
        gL = zeros(net.F)
        for f in 1:net.F
            dLp = zeros(net.F); dLp[f] = ε
            dLm = zeros(net.F); dLm[f] = -ε
            yp = bf_equilibrium(net; dlogL=dLp).dlogY
            ym = bf_equilibrium(net; dlogL=dLm).dlogY
            gL[f] = (yp - ym) / (2ε)
        end
        @test gL ≈ Λ atol=1e-6
    end

    # ── Oracle 4: closed-form roundabout economy ──────────────────────────────
    @testset "Oracle 4: closed-form roundabout" begin
        ω = 0.4
        io1 = _roundabout_io(ω)
        for θ in (0.5, 1.0, 2.0)
            net = production_network(io1; theta=θ, sigma=1.0)
            @test net.n == 1 && net.F == 1
            @test net.lambda[net.outer_nodes[1]] ≈ 1 / (1 - ω) atol=1e-12
            for dA in (-0.3, -0.1, 0.0, 0.1, 0.3, 0.5)
                eq = bf_equilibrium(net; dlogA=[dA])
                @test eq.converged
                closed = _roundabout_closed(dA, θ, ω)
                @test eq.dlogY ≈ closed atol=1e-10
            end
        end
        # θ-continuity at 1 ± 1e-6
        net_lo = production_network(io1; theta=1 - 1e-6)
        net_hi = production_network(io1; theta=1 + 1e-6)
        net_cd = production_network(io1; theta=1.0)
        dA = [0.2]
        y_lo = bf_equilibrium(net_lo; dlogA=dA).dlogY
        y_hi = bf_equilibrium(net_hi; dlogA=dA).dlogY
        y_cd = bf_equilibrium(net_cd; dlogA=dA).dlogY
        @test y_lo ≈ y_cd atol=1e-5
        @test y_hi ≈ y_cd atol=1e-5
    end

    # ── Structural invariants along the solve ────────────────────────────────
    @testset "structural invariants" begin
        net = production_network(io; theta=0.3, sigma=0.8, factors=:va_cats,
                                 nests=:two)
        eq = bf_equilibrium(net; dlogA=[0.1, -0.05], dlogL=[0.0, 0.05])
        @test eq.converged
        Ω = Matrix(eq.Omega)
        M, F = net.M, net.F
        N = 1 + M + F
        @test all(abs.(sum(Ω[1:1+M, :]; dims=2) .- 1) .< 1e-8)
        @test eq.lambda[1] ≈ 1 atol=1e-8
        @test sum(eq.Lambda) ≈ 1 atol=1e-8
        # prices positive
        @test all(eq.p .> 0) && all(eq.w .> 0)
    end

    # ── method=:fixedpoint fallback path ─────────────────────────────────────
    @testset "fixedpoint method" begin
        net = production_network(io; theta=0.5)
        eq = bf_equilibrium(net; dlogA=[0.1, 0.0], method=:fixedpoint)
        @test eq.converged
        eq_n = bf_equilibrium(net; dlogA=[0.1, 0.0], method=:newton)
        @test eq.dlogY ≈ eq_n.dlogY atol=1e-8
    end

    # ── zero shocks → zero change ────────────────────────────────────────────
    @testset "zero shock identity" begin
        net = production_network(io; theta=2.0, sigma=0.5)
        eq = bf_equilibrium(net)
        @test eq.converged
        @test abs(eq.dlogY) < 1e-12
        @test all(abs.(eq.dlog_p) .< 1e-10)
        @test all(abs.(log.(eq.p)) .< 1e-10)
    end

    # ── show / report / plot smoke ───────────────────────────────────────────
    @testset "show / report / plot" begin
        net = production_network(io)
        eq = bf_equilibrium(net; dlogA=[0.05, 0.0])
        s = sprint(show, eq)
        @test occursin("BFEquilibrium", s)
        mktemp() do _, ioh
            redirect_stdout(ioh) do
                report(eq)
            end
        end
        p = plot_result(eq)
        @test p isa PlotOutput
        p2 = plot_result(net)
        @test p2 isa PlotOutput
    end
end
