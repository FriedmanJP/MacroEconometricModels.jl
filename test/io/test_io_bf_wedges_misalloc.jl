# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, LinearAlgebra, SparseArrays

@testset "Baqaee-Farhi (2020) Wedges, Prop 3 Jacobian & Misallocation (6-Pillar Rigor)" begin
    # ── Shared hard-coded economies (no RNG) ─────────────────────────────────
    io_wiot = load_example(:wiot)

    # Horizontal 2-sector 1-factor economy: Z=0, Y=[1,1], va=[1,1], λ=[0.5, 0.5]
    io_horiz = IOData(zeros(2, 2), reshape([1.0, 1.0], 2, 1), reshape([1.0, 1.0], 1, 2);
                      sectors=["A", "B"])

    # 2-sector 2-factor economy (exact analytical oracle for Prop 3 D & eq. 14 first_order!)
    io_2s2f = IOData(zeros(2, 2), reshape([1.0, 1.0], 2, 1), [0.8 0.2; 0.2 0.8];
                     sectors=["S1", "S2"], va_cats=["L", "K"])

    # Asymmetric 3-sector 2-factor supply chain with non-proportional L/K intensities
    io_3s2f = IOData([50.0 80.0 40.0; 60.0 100.0 50.0; 30.0 70.0 40.0],
                     reshape([200.0, 300.0, 150.0], 3, 1),
                     [184.0 130.0 48.0; 46.0 130.0 112.0];
                     sectors=["A", "B", "C"], va_cats=["L", "K"])

    function _fd_hessian_mu(net; ε=1e-4)
        n = net.n
        H = zeros(n, n)
        for j in 1:n, k in 1:n
            function y(dj, dk)
                dμ = zeros(n); dμ[j] += dj; dμ[k] += dk
                bf_equilibrium(net; dlogmu=dμ, tol=1e-14).dlogY
            end
            H[j, k] = (y(ε, ε) - y(ε, -ε) - y(-ε, ε) + y(-ε, -ε)) / (4ε^2)
        end
        H
    end

    function _fd_prop3(net; ε=1e-6)
        n, F = net.n, net.F
        D_fd = zeros(F, n)
        g_fd = zeros(n)
        for k in 1:n
            dμp = zeros(n); dμp[k] = ε
            dμm = zeros(n); dμm[k] = -ε
            ep = bf_equilibrium(net; dlogmu=dμp, tol=1e-13)
            em = bf_equilibrium(net; dlogmu=dμm, tol=1e-13)
            D_fd[:, k] = (log.(ep.Lambda) .- log.(em.Lambda)) ./ (2ε)
            g_fd[k] = (ep.dlogY - em.dlogY) / (2ε)
        end
        D_fd, g_fd
    end

    @testset "1. B&F (2020) wedges, Theorem 1 & horizontal closed form" begin
        # μ ≡ 1 matches efficient path bit-compatibly
        net0 = production_network(io_wiot; theta=0.5, sigma=0.9)
        net1 = production_network(io_wiot; theta=0.5, sigma=0.9, mu=[1.0, 1.0])
        @test cost_based_domar(net0) ≈ revenue_based_domar(net0) atol=1e-14
        eq0 = bf_equilibrium(net0; dlogA=[0.1, -0.05])
        eq1 = bf_equilibrium(net1; dlogA=[0.1, -0.05])
        @test eq1.dlogY ≈ eq0.dlogY atol=1e-14
        @test eq0.profit_share ≈ 0.0 atol=1e-12
        @test abs(eq0.allocative) < 1e-8

        # μ > 1: cost vs revenue Domar & profit share identity
        μ = [1.2, 1.5]
        net = production_network(io_wiot; mu=μ)
        Λr = net.lambda_rev[(net.M + 2):end]
        Λc = net.lambda[(net.M + 2):end]
        @test sum(Λc) ≈ 1.0 atol=1e-12
        @test sum(Λr) < 1.0 - 1e-6
        eq_zero = bf_equilibrium(net)
        @test eq_zero.converged && abs(eq_zero.dlogY) < 1e-10
        @test eq_zero.profit_share ≈ 1.0 - sum(Λr) atol=1e-10

        # Theorem 1 FD check (productivity + markup shocks)
        net_t = production_network(io_wiot; theta=0.5, sigma=1.5, mu=[1.3, 1.1])
        λ̃ = cost_based_domar(net_t)
        ε = 1e-5
        ep = bf_equilibrium(net_t; dlogA=[ε, 0.0]); em = bf_equilibrium(net_t; dlogA=[-ε, 0.0])
        @test (ep.dlogY - em.dlogY) / (2ε) ≈
              (ep.technology - em.technology + ep.allocative - em.allocative) / (2ε) atol=1e-4
        @test (ep.technology - em.technology) / (2ε) ≈ λ̃[1] atol=1e-10

        epμ = bf_equilibrium(net_t; dlogmu=[0.0, ε]); emμ = bf_equilibrium(net_t; dlogmu=[0.0, -ε])
        @test (epμ.dlogY - emμ.dlogY) / (2ε) ≈
              (epμ.allocative - emμ.allocative) / (2ε) atol=1e-4
        @test epμ.technology == 0.0

        # Horizontal economy closed form (B&F 2020 §2.4 eqs. 5–6)
        net_h = production_network(io_horiz; sigma=2.0, theta=1.0, mu=[1.2, 1.5])
        dY_dA_cf, dY_dμ_cf = MacroEconometricModels._bf_horizontal_elasticities(
            revenue_based_domar(net_h), [1.2, 1.5], 2.0)
        for k in 1:2
            dA = zeros(2); dA[k] = ε
            @test (bf_equilibrium(net_h; dlogA=dA).dlogY -
                   bf_equilibrium(net_h; dlogA=-dA).dlogY) / (2ε) ≈ dY_dA_cf[k] atol=1e-5
            dμ = zeros(2); dμ[k] = ε
            @test (bf_equilibrium(net_h; dlogmu=dμ).dlogY -
                   bf_equilibrium(net_h; dlogmu=-dμ).dlogY) / (2ε) ≈ dY_dμ_cf[k] atol=1e-5
        end

        # Two-nest wedges + bf_wedge_decomp + factor_supply term
        net_2n = production_network(io_wiot; nests=:two, theta=0.5, epsilon=0.8,
                                    eta=1.0, sigma=0.9, mu=[1.25, 1.1])
        @test net_2n.mu ≈ [1.25, 1.1, 1.0, 1.0, 1.0, 1.0]
        w = bf_wedge_decomp(net_2n; dlogA=[0.05, -0.05])
        @test w isa BFWedgeDecomp && w.factor_supply == 0.0
        @test w.allocative ≈ w.allocative_mu + w.allocative_factor atol=1e-14

        wL = bf_wedge_decomp(production_network(io_wiot; theta=1.0, sigma=1.0); dlogL=[0.05])
        @test wL.dlogY ≈ wL.factor_supply atol=1e-10
        @test wL.technology == 0.0

        # Cobb-Douglas + wedges: pure A-shock has near-zero first-order AE
        net_cdw = production_network(io_wiot; theta=1.0, sigma=1.0, mu=[1.3, 1.1])
        ep_c = bf_equilibrium(net_cdw; dlogA=[ε, 0.0]); em_c = bf_equilibrium(net_cdw; dlogA=[-ε, 0.0])
        @test abs((ep_c.allocative - em_c.allocative) / (2ε)) < 1e-3
        @test (ep_c.dlogY - em_c.dlogY) / (2ε) ≈ cost_based_domar(net_cdw)[1] atol=1e-3

        @test_throws ArgumentError production_network(io_wiot; mu=[0.5, 1.0])
        @test_throws ArgumentError production_network(io_wiot; mu=[1.0])
    end

    @testset "2. IO-C3: Prop 3 Jacobian D & eq. 14 first_order at :observed vs FD (< 1e-6)" begin
        # Oracle A: 1-sector 1-factor μ=2 ⇒ Λ = 1/μ ⇒ ∂logΛ/∂logμ = -1.0 (NOT -2.0!)
        io_1 = IOData(zeros(1, 1), reshape([1.0], 1, 1), reshape([1.0], 1, 1); sectors=["X"])
        net_1 = production_network(io_1; mu=[2.0])
        D1 = MacroEconometricModels._bf_dlogLambda_dlogmu(net_1, :observed)
        @test D1 ≈ reshape([-1.0], 1, 1) atol=1e-12

        # Oracle B: 2-sector 2-factor μ=[3, 1], θ=[2, 1], σ=1 — exact rational closed form & FD
        net_22 = production_network(io_2s2f; sigma=1.0, theta=[2.0, 1.0],
                                    factors=:va_cats, mu=[3.0, 1.0])
        D_code = MacroEconometricModels._bf_dlogLambda_dlogmu(net_22, :observed)
        D_fd, g_fd = _fd_prop3(net_22; ε=1e-6)
        @test D_code[:, 1] ≈ [-1400.0 / 2675.0, -275.0 / 2675.0] atol=1e-10
        @test maximum(abs, D_code .- D_fd) < 1e-6

        m_obs = bf_misallocation(net_22; point=:observed)
        @test m_obs.first_order / log(3.0) ≈ -20.0 / 107.0 atol=1e-10
        @test abs(m_obs.first_order - dot(g_fd, log.([3.0, 1.0]))) < 1e-6

        # Oracle C: Multi-stage asymmetric 3-sector 2-factor chain with μ=[1.0, 1.3, 1.5]
        net_32 = production_network(io_3s2f; sigma=1.2, theta=[0.5, 1.5, 2.0],
                                    factors=:va_cats, mu=[1.0, 1.3, 1.5])
        D3_code = MacroEconometricModels._bf_dlogLambda_dlogmu(net_32, :observed)
        D3_fd, g3_fd = _fd_prop3(net_32; ε=1e-6)
        @test maximum(abs, D3_code .- D3_fd) < 1e-6

        m3_obs = bf_misallocation(net_32; point=:observed)
        @test abs(m3_obs.first_order - dot(g3_fd, log.([1.0, 1.3, 1.5]))) < 1e-6
        @test bf_wedge_quadratic(net_32, m3_obs.delta_logmu; point=:observed) ≈
              dot(m3_obs.delta_logmu, m3_obs.H_mu * m3_obs.delta_logmu) atol=1e-12
    end

    @testset "3. IO-H3: Exact bf_misallocation.distance == bf_equilibrium(net; dlogmu=-log.(mu))" begin
        # Exact analytical closed form on 2-sector horizontal CES (σ=2, μ=[2, 1]):
        # Removing markups from observed net gives log(Y*/Y) = log(9/8) = 0.11778303565638346
        # (NOT log(10/9) = 0.1053605 from distorting the efficient twin!)
        net_h2 = production_network(io_horiz; sigma=2.0, theta=1.0, mu=[2.0, 1.0])
        m_e = bf_misallocation(net_h2; point=:efficient)
        m_o = bf_misallocation(net_h2; point=:observed)
        eq_rem = bf_equilibrium(net_h2; dlogmu=-log.([2.0, 1.0]), tol=1e-13)
        @test m_e.distance ≈ log(9.0 / 8.0) atol=1e-10
        @test m_o.distance ≈ log(9.0 / 8.0) atol=1e-10
        @test m_e.distance ≈ eq_rem.dlogY atol=1e-12

        # Multi-factor asymmetric 3-sector network with heterogeneous markups
        μ3 = [1.0, 1.3, 1.5]
        net_32 = production_network(io_3s2f; sigma=1.2, theta=[0.5, 1.5, 2.0],
                                    factors=:va_cats, mu=μ3)
        eq3_rem = bf_equilibrium(net_32; dlogmu=-log.(μ3), tol=1e-13)
        m3_e = bf_misallocation(net_32; point=:efficient)
        m3_o = bf_misallocation(net_32; point=:observed)
        @test m3_e.distance ≈ eq3_rem.dlogY atol=1e-9
        @test m3_o.distance ≈ eq3_rem.dlogY atol=1e-9
        @test m3_e.distance ≈ m3_o.distance atol=1e-12
        @test m3_e.distance > 0.0

        # Small-μ second-order Harberger approximation tracks exact distance to O(|Δlogμ|^3)
        net_sm = production_network(io_wiot; theta=0.5, sigma=1.5, mu=[1.02, 1.03])
        m_sm = bf_misallocation(net_sm; point=:efficient)
        @test m_sm.distance > 0.0 && abs(m_sm.distance - m_sm.second_order) < 5e-5
    end

    @testset "4. Prop 5 efficient-point H_μ FD oracles, Harberger & corner guards" begin
        # Horizontal Harberger closed form: L ≈ (1/2) σ Var_λ(log μ)
        μ = [1.2, 1.5]; v = log.(μ); λ = [0.5, 0.5]
        net_h = production_network(io_horiz; sigma=2.0, theta=1.0, mu=μ)
        m_h = bf_misallocation(net_h; point=:efficient)
        L_hk = 0.5 * 2.0 * sum(λ .* (v .- dot(λ, v)).^2)
        @test m_h.second_order ≈ L_hk atol=1e-12
        @test m_h.first_order == 0.0
        @test m_h.second_order ≈ -0.5 * dot(v, m_h.H_mu * v) atol=1e-12

        # μ ≡ 1 => L = 0; Leontief (all θ = σ = 0) => H_μ = 0 and L = 0
        m_unit = bf_misallocation(production_network(io_wiot; theta=0.5, sigma=0.9))
        @test m_unit.distance == 0.0 && m_unit.second_order == 0.0
        m_leo = bf_misallocation(production_network(io_wiot; theta=0.0, sigma=0.0, mu=[1.3, 1.1]))
        @test maximum(abs, m_leo.H_mu) < 1e-12
        @test m_leo.second_order ≈ 0.0 atol=1e-12
        m_cor2 = bf_misallocation(production_network(io_horiz; sigma=0.0, theta=1.0, mu=[1.4, 1.8]))
        @test abs(m_cor2.distance) < 1e-10 && abs(m_cor2.second_order) < 1e-10

        # FD Hessian in log μ at :efficient: 2sec 1fac, 3sec 2fac, two-nest 2fac
        for net_case in (
            production_network(io_wiot; theta=0.5, sigma=0.9, mu=1.0),
            production_network(io_3s2f; theta=0.5, sigma=0.9, factors=:va_cats, mu=1.0),
            production_network(io_wiot; nests=:two, theta=0.5, epsilon=0.8,
                               eta=1.0, sigma=0.9, factors=:va_cats, mu=1.0),
        )
            H = bf_misallocation(net_case; point=:efficient).H_mu
            @test maximum(abs.(H .- _fd_hessian_mu(net_case; ε=1e-4))) < 1e-5
            @test maximum(abs.(H .- H')) < 1e-12
        end

        # bf_wedge_quadratic & hessian=:none parity at BOTH :efficient and :observed (with μ > 1)
        net_q = production_network(io_3s2f; theta=0.5, sigma=0.9, factors=:va_cats, mu=[1.1, 1.2, 1.0])
        m_full = bf_misallocation(net_q; point=:efficient, hessian=:full)
        m_none = bf_misallocation(net_q; point=:efficient, hessian=:none)
        @test isempty(m_none.H_mu)
        @test m_none.second_order ≈ m_full.second_order atol=1e-12
        @test m_none.distance ≈ m_full.distance atol=1e-12
        @test m_none.first_order == 0.0
        v3 = [0.1, -0.05, 0.02]
        @test bf_wedge_quadratic(net_q, v3; point=:efficient) ≈ dot(v3, m_full.H_mu * v3) atol=1e-12

        # I3: Two-nest multi-factor heterogeneous-markup parity at :efficient AND :observed
        net_2mu = production_network(io_3s2f; nests=:two, factors=:va_cats,
                                     theta=[0.5, 1.5, 2.0], epsilon=[0.7, 1.1, 0.9],
                                     eta=[0.8, 1.3, 0.6], sigma=1.2, mu=[1.0, 1.3, 1.5])
        for pt in (:efficient, :observed)
            mf = bf_misallocation(net_2mu; point=pt, hessian=:full)
            mn = bf_misallocation(net_2mu; point=pt, hessian=:none)
            @test isempty(mn.H_mu)
            @test mn.second_order ≈ mf.second_order atol=1e-12
            @test mn.first_order ≈ mf.first_order atol=1e-12
            @test mn.distance ≈ mf.distance atol=1e-12
            @test bf_wedge_quadratic(net_2mu, v3; point=pt) ≈ dot(v3, mf.H_mu * v3) atol=1e-12
            D_mat = MacroEconometricModels._bf_dlogLambda_dlogmu(net_2mu, pt)
            D_vec = MacroEconometricModels._bf_dlogLambda_dlogmu_vec(net_2mu, v3, pt)
            @test D_vec ≈ D_mat * v3 atol=1e-12
        end
        # Central FD check of observed eq. 14 first_order on two-nest heterogeneous-markup network
        _, g_2mu_fd = _fd_prop3(net_2mu; ε=1e-6)
        @test bf_misallocation(net_2mu; point=:observed, hessian=:none).first_order ≈
              dot(g_2mu_fd, log.([1.0, 1.3, 1.5])) atol=1e-6

        # I3: Sparse memory bound (zero dense N×N) for bf_wedge_quadratic & _bf_first_order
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
            μ_sp = [1.0 + 0.25 * (i % 3) / 2.0 for i in 1:n_sp]
            net_sp = production_network(io_sp; nests=:two, factors=:va_cats,
                                        theta=0.6, epsilon=0.8, eta=1.3, sigma=1.1, mu=μ_sp)
            N_sp = 1 + net_sp.M + net_sp.F   # 753; dense N×N Float64 = 4.54 MB
            dense_bytes = N_sp * N_sp * sizeof(Float64)
            v_sp = log.(μ_sp)
            # Warmup then verify sub-dense allocations at both :efficient and :observed
            qe = bf_wedge_quadratic(net_sp, v_sp; point=:efficient)
            qo = bf_wedge_quadratic(net_sp, v_sp; point=:observed)
            fo = MacroEconometricModels._bf_first_order(net_sp, v_sp, :observed)
            alloc_we = @allocated bf_wedge_quadratic(net_sp, v_sp; point=:efficient)
            alloc_wo = @allocated bf_wedge_quadratic(net_sp, v_sp; point=:observed)
            alloc_fo = @allocated MacroEconometricModels._bf_first_order(net_sp, v_sp, :observed)
            @test isfinite(qe) && qe < 0.0
            @test isfinite(qo) && isfinite(fo)
            @test alloc_we < dense_bytes ÷ 2
            @test alloc_wo < dense_bytes
            @test alloc_fo < dense_bytes
        end

        # Zero-intermediate sector coverage branch + validation errors
        io_zi = IOData([100.0 0.0; 50.0 0.0], reshape([200.0, 300.0], 2, 1), [150.0 350.0])
        @test size(baqaee_farhi(production_network(io_zi; sigma=2.0)).second_order) == (2, 2)
        @test_throws ArgumentError bf_misallocation(net_q; point=:bogus)
        @test_throws ArgumentError bf_misallocation(net_q; hessian=:bogus)
        @test_throws ArgumentError bf_wedge_quadratic(net_q, v3; point=:bogus)
        @test_throws ArgumentError MacroEconometricModels._bf_dlogLambda_dlogmu(net_q, :bogus)
    end
end
