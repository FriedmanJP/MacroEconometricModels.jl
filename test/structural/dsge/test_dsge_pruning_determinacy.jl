# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using LinearAlgebra
using Random
using Statistics

@testset "DSGE Pruned State-Space, Determinacy Mapping & Sparse Linear" begin

@testset "Pruned state-space object (#368, T269)" begin
    M = MacroEconometricModels

    # An EXACTLY linear model with a genuine control. Every derivative above first order is
    # zero, so perturbation at orders 2 and 3 must reproduce the first-order / gensys solution
    # to machine precision. That makes this an oracle, not an approximation check — and it is
    # what exposed the control map being time-shifted at orders ≥ 2 (S-01 / #119).
    lin = @model DSGEMod31 begin
        @parameters ρ = 0.8 κ = 0.5 σ = 1.0
        @variables x, y
        @shocks ε
        @equations begin
            x[t] = ρ * x[t-1] + σ * ε[t]
            y[t] = κ * x[t-1]
        end
    end
    lin = compute_steady_state(lin)
    sg = solve(lin; method=:gensys)

    @testset "orders 2 and 3 reproduce the linear solution exactly" begin
        @test maximum(abs, perturbation_solver(lin; order=2).hxx) < 1e-8   # the premise
        Tn = 12
        rng = Random.Xoshiro(269)
        e = randn(rng, Tn, 1)
        # Ground truth: iterate y_t = G1·y_{t-1} + impact·ε_t directly.
        truth = zeros(Tn, 2)
        yv = zeros(2)
        for t in 1:Tn
            yv = sg.G1 * yv + sg.impact * e[t, :]
            truth[t, :] = yv
        end
        for order in 1:3
            sim = simulate(perturbation_solver(lin; order=order), Tn; shock_draws=e)
            @test sim ≈ truth atol = 1e-8
        end
    end

    @testset "the control map reads the LAGGED state" begin
        # One step from a known lagged state with no shock: y must be gx_state·x_lag, NOT
        # gx_state·x_new. With rho=0.8, kappa=0.5 those differ by a factor of 0.8.
        for order in 1:3
            pss = pruned_state_space(perturbation_solver(lin; order=order))
            xf = [1.0]; z = zeros(1)
            xf_new, xs_new, xrd_new, x_obs, y_obs =
                M._pss_step(pss, xf, z, z, [0.0])
            @test x_obs[1] ≈ 0.8 rtol = 1e-8              # x_t = ρ·x_{t-1}
            @test y_obs[1] ≈ 0.5 rtol = 1e-8              # y_t = κ·x_{t-1}, NOT κ·x_t = 0.4
        end
    end

    @testset "irf reduces to the first-order solution at every order" begin
        ig = irf(sg, 15)
        for order in 1:3
            @test irf(perturbation_solver(lin; order=order), 15).values ≈ ig.values atol = 1e-10
        end
    end

    @testset "object structure, show and report" begin
        pss = pruned_state_space(perturbation_solver(lin; order=3))
        @test pss isa PrunedStateSpace
        @test pss.order == 3
        @test pss.nx == 1 && pss.ny == 1 && pss.n_eps == 1 && pss.n == 2
        @test pss.nv == pss.nx + pss.n_eps
        @test size(pss.hxx) == (pss.nx, pss.nv^2)
        @test size(pss.hxxx) == (pss.nx, pss.nv^3)
        @test length(pss.hss) == pss.nx && length(pss.gss) == pss.ny
        @test sort(vcat(pss.state_indices, pss.control_indices)) == 1:2
        s = sprint(show, pss)
        @test occursin("PrunedStateSpace", s) && occursin("order 3", s)
        r = sprint(report, pss)
        @test occursin("Pruned State-Space System", r) && occursin("hxxx", r)
        # order 1 keeps the higher blocks as empty zeros, not `nothing`
        p1 = pruned_state_space(perturbation_solver(lin; order=1))
        @test all(iszero, p1.hxx) && all(iszero, p1.hsss)
        @test !occursin("hxxx", sprint(report, p1))
    end

    @testset "closed-form order-2 moments are exact on the linear model" begin
        # var(x) = σ²/(1−ρ²) = 2.7777…, cov(x,y) = κ·ρ·var(x), var(y) = κ²·var(x),
        # acov₁(x) = ρ·var(x), acov₁(y) = κ²·ρ·var(x).
        vx = 1 / (1 - 0.8^2)
        expected = [vx, 0.5 * 0.8 * vx, 0.25 * vx, 0.8 * vx, 0.25 * 0.8 * vx]
        s2 = perturbation_solver(lin; order=2)
        @test analytical_moments(s2; lags=1) ≈ expected rtol = 1e-10
        # the full moment Dict agrees, including the cross-autocovariances
        d = M._augmented_moments_2nd(s2; lags=[1])
        @test d[:Var_y] ≈ [vx 0.5*0.8*vx; 0.5*0.8*vx 0.25*vx] rtol = 1e-10
        @test d[:Cov_y][2, 1, 1] ≈ 0.5 * vx rtol = 1e-10          # cov(y_t, x_{t-1})
        @test d[:Cov_y][1, 2, 1] ≈ 0.5 * 0.8^2 * vx rtol = 1e-10  # cov(x_t, y_{t-1})
        @test all(iszero, d[:E_y])                                 # linear ⇒ no σ² shift
    end

    @testset "order-3 moments are exact and simulation-free" begin
        # Andreasen et al.'s own reference code gives the observation map as
        #   D = [gx + 3/6·gssx, gx, ½·gxx, gx, 2·½·gxx, ⅙·gxxx],  d = ½·gss + ⅙·gsss
        # i.e. the state map with h → g — NOT `gx·C_state`, which is what this package used.
        # On the exactly-linear model the corrected order-3 machinery must reproduce the
        # analytic moments to machine precision, including both autocovariance lags.
        vx = 1 / (1 - 0.8^2)
        sol3 = perturbation_solver(lin; order=3)
        d3 = M._augmented_moments_3rd(sol3; lags=[1, 2])
        @test d3[:Var_y] ≈ [vx 0.5*0.8*vx; 0.5*0.8*vx 0.25*vx] atol = 1e-9
        @test d3[:Cov_y][:, :, 1] ≈ [0.8*vx 0.5*0.64*vx; 0.5*vx 0.25*0.8*vx] atol = 1e-9
        @test d3[:Cov_y][:, :, 2] ≈ [0.64*vx 0.5*0.8^3*vx; 0.5*0.8*vx 0.25*0.64*vx] atol = 1e-9
        @test all(iszero, d3[:E_y])
        @test abs(d3[:Var_y][1, 2] - 0.5 * vx) > 0.2      # not the old, wrong value
        # `analytical_moments` at order 3 now routes here rather than simulating
        @test analytical_moments(sol3; lags=1) ≈
              [vx, 0.5 * 0.8 * vx, 0.25 * vx, 0.8 * vx, 0.25 * 0.8 * vx] atol = 1e-9
    end

    @testset "order-3 moments carry no Monte Carlo" begin
        rbc = @model DSGEMod32 begin
            @parameters begin
                β = 0.99
                α = 0.36
                δ = 0.025
                ρ = 0.9
                σ = 0.03
            end
            @variables k, c, z
            @shocks ε
            @equations begin
                z[t] = ρ * z[t-1] + σ * ε[t]
                k[t] = exp(z[t]) * k[t-1]^α + (1 - δ) * k[t-1] - c[t]
                1 / c[t] = β * (1 / c[t+1]) * (α * exp(z[t+1]) * k[t]^(α - 1) + 1 - δ)
            end
        end
        rbc = compute_steady_state(rbc)
        sol = perturbation_solver(rbc; order=3)
        # Repeated calls are BIT-identical — there is no RNG left in this path.
        @test M._augmented_moments_3rd(sol; lags=[1])[:Var_y] ==
              M._augmented_moments_3rd(sol; lags=[1])[:Var_y]

        # The shock integral is exact at 4 Gauss-Hermite nodes: the integrand is degree 6 in ε
        # and an m-node rule is exact through degree 2m−1 = 7. More nodes must change nothing.
        pss = pruned_state_space(sol)
        hxx_xx = M._extract_xx_block(pss.hxx, pss.nx, pss.nv)
        nz = 3 * pss.nx + 2 * pss.nx^2 + pss.nx^3
        Ez = zeros(nz)
        Vz = Matrix{Float64}(0.01I, nz, nz)
        ref = M._pss_inov_moments_3rd(pss, Ez, Vz, hxx_xx; n_gh=4)[1]
        for m in (6, 8)
            @test M._pss_inov_moments_3rd(pss, Ez, Vz, hxx_xx; n_gh=m)[1] ≈ ref atol = 1e-12
        end
        # The Cov(ξ,z) cross term is genuinely nonzero at third order — omitting it (as this
        # package did) biases the variance.
        _, BCov, Xbar, _ = M._pss_inov_moments_3rd(pss, Ez, Vz, hxx_xx)
        @test maximum(abs, Xbar) > 0
        @test maximum(abs, BCov) > 0
    end

    @testset "pruning prevents the explosion it exists to prevent" begin
        # The three pre-T269 pruning testsets all used `y[t] = ρ·y[t-1] + σ·ε[t]` — a linear
        # AR(1) with no control, where hxx = gxx = hxxx = 0 exactly and pruning is a no-op.
        # They would pass with the pruning recursion deleted. This is the missing test: run the
        # SAME policy functions with the Kronecker terms fed the TOTAL state (what pruning
        # removes) and show the unpruned path diverges where the pruned one stays bounded.
        function simulate_unpruned(sol, e)
            p = pruned_state_space(sol)
            dev = zeros(size(e, 1), p.n)
            x = zeros(p.nx)
            for t in 1:size(e, 1)
                v = vcat(x, e[t, :])
                kv = kron(v, v)
                xn = p.hx_state * x + p.eta_x * e[t, :] + 0.5 * (p.hxx * kv) + 0.5 * p.hss
                yv = p.gx_state * x + p.eta_y * e[t, :] + 0.5 * (p.gxx * kv) + 0.5 * p.gss
                if p.order >= 3
                    k3 = kron(v, kv)
                    xn += (1 / 6) * (p.hxxx * k3) + 0.5 * (p.hssx * v) + (1 / 6) * p.hsss
                    yv += (1 / 6) * (p.gxxx * k3) + 0.5 * (p.gssx * v) + (1 / 6) * p.gsss
                end
                for (k, si) in enumerate(p.state_indices); dev[t, si] = xn[k]; end
                for (k, ci) in enumerate(p.control_indices); dev[t, ci] = yv[k]; end
                x = xn
            end
            return dev
        end
        function cubic_spec(a2_val, a3_val, sig)
            sp = @model DSGEMod33 begin
                @parameters begin
                    ρ = 0.7
                    a2 = 0.15
                    a3 = 0.05
                    κ = 0.5
                    σ = 0.3
                end
                @variables x, y
                @shocks ε
                @equations begin
                    x[t] = ρ * x[t-1] + a2 * x[t-1]^2 + a3 * x[t-1]^3 + σ * ε[t]
                    y[t] = κ * x[t-1] + 0.2 * x[t-1]^2
                end
            end
            sp = update_params(sp, :a2 => a2_val, :a3 => a3_val, :σ => sig)
            return compute_steady_state(sp)
        end

        # Mild nonlinearity. Starting from the steady state the second-order component is zero
        # at t=1 and only feeds back from t=3, so the two recursions coincide exactly through
        # t=2 and separate after — pruning is a genuinely different recursion, not a filter
        # that only engages near blow-up. Over the full path both stay bounded here, so the
        # divergence below is about stability, not about the paths differing at all.
        mild = cubic_spec(0.15, 0.05, 0.2)
        for order in (2, 3)
            sol = perturbation_solver(mild; order=order)
            e = randn(Random.Xoshiro(4), 2000, 1)
            sp = simulate(sol, 2000; shock_draws=e) .- sol.steady_state'
            su = simulate_unpruned(sol, e)
            @test sp[1:2, :] ≈ su[1:2, :] rtol = 1e-10
            @test !isapprox(sp, su; rtol=1e-8)
            # T159: kept — pruned≈unpruned + divergence pins above guard both paths.
            @test all(isfinite, sp) && all(isfinite, su)
            @test maximum(abs, sp) < 5 && maximum(abs, su) < 5
        end

        # Strong nonlinearity: the unpruned Kronecker terms compound and blow up, at BOTH
        # orders and every seed, while the pruned path stays bounded.
        strong = cubic_spec(0.4, 0.2, 0.6)
        for order in (2, 3), seed in (1, 2, 3, 4)
            sol = perturbation_solver(strong; order=order)
            e = randn(Random.Xoshiro(seed), 2000, 1)
            sp = simulate(sol, 2000; shock_draws=e) .- sol.steady_state'
            # T159: kept — the < 50 boundedness pin below guards the pruned path.
            @test all(isfinite, sp)
            @test maximum(abs, sp) < 50
            # T159: kept — negative assertion (unpruned path explodes) is already the strong form.
            @test !all(isfinite, simulate_unpruned(sol, e))     # the premise of pruning
        end
    end

    @testset "order-3 σ² state correction is live in both paths" begin
        # `hσσx`/`gσσx` are exactly zero on the cubic fixture above, so nothing there exercises
        # the σ²·state term. On a CRRA model with a risky return (σ = 0.05, σ² = 0.0025), the
        # exact SGU/Andreasen (f_c + f_f * G_state) order-3 system yields O(σ²) corrections
        # (‖hσσx‖ ≈ 4.66e-3), exact O(s⁴) conditional Euler residuals (< 1e-15 at s = 0.01),
        # and consistent closed-form and pruned-simulation variance shifts.
        risky = @model DSGEMod34 begin
            @parameters begin
                β = 0.99
                α = 0.36
                δ = 0.025
                ρ = 0.9
                σ = 0.05
                γ = 5.0
            end
            @variables k, c, z, r
            @shocks ε
            @equations begin
                z[t] = ρ * z[t-1] + σ * ε[t]
                k[t] = exp(z[t]) * k[t-1]^α + (1 - δ) * k[t-1] - c[t]
                c[t]^(-γ) = β * c[t+1]^(-γ) * (α * exp(z[t+1]) * k[t]^(α - 1) + 1 - δ)
                r[t] = α * exp(z[t]) * k[t-1]^(α - 1) - δ
            end
        end
        risky = compute_steady_state(risky)
        sol = perturbation_solver(risky; order=3)
        pss = pruned_state_space(sol)
        @test maximum(abs, pss.hssx) > 4e-3        # the premise: a genuinely live O(σ²) correction
        @test maximum(abs, pss.gssx) > 4e-3

        # A solution with the σ² state corrections switched off, to measure their effect.
        sol0 = perturbation_solver(risky; order=3)
        sol0.hσσx .= 0.0
        sol0.gσσx .= 0.0

        # Direct 7-node Gauss-Hermite conditional Euler residual check well above Float64 ULP floor:
        # E_t[F_euler] scales as O(s⁴) (≈ 16× between s = 0.05 and s = 0.10) with hσσx/gσσx included,
        # and degrades by ~100× to O(s³) (≈ 8× scaling) when hσσx/gσσx are zeroed out.
        F_gh = eigen(SymTridiagonal(zeros(7), sqrt.(1.0:6.0)))
        gh_x = F_gh.values
        gh_w = vec(F_gh.vectors[1, :] .^ 2)
        eval_3rd = (s_obj, x_dev, eps_v, sc) -> begin
            v = vcat(x_dev, eps_v)
            v2 = kron(v, v)
            v3 = kron(v2, v)
            xh = s_obj.hx * v + 0.5 .* (s_obj.hxx * v2) + 0.5 * sc^2 .* s_obj.hσσ +
                 (1.0 / 6.0) .* (s_obj.hxxx * v3) + 0.5 * sc^2 .* (s_obj.hσσx * v)
            yh = s_obj.gx * v + 0.5 .* (s_obj.gxx * v2) + 0.5 * sc^2 .* s_obj.gσσ +
                 (1.0 / 6.0) .* (s_obj.gxxx * v3) + 0.5 * sc^2 .* (s_obj.gσσx * v)
            full = copy(s_obj.steady_state)
            for (i, si) in enumerate(s_obj.state_indices); full[si] += xh[i]; end
            for (i, ci) in enumerate(s_obj.control_indices); full[ci] += yh[i]; end
            (xh, full)
        end
        R_fn = M._stacked_residual(sol.spec)
        euler_res = (s_obj, sc) -> begin
            x0 = [0.0, sc * 0.2]
            e0 = [0.0]
            y_lag = copy(s_obj.steady_state)
            for (i, si) in enumerate(s_obj.state_indices); y_lag[si] += x0[i]; end
            xt, yt = eval_3rd(s_obj, x0, e0, sc)
            ef = zeros(length(s_obj.steady_state))
            for (xq, wq) in zip(gh_x, gh_w)
                _, ytp = eval_3rd(s_obj, xt, [sc * xq], sc)
                ef .+= wq .* R_fn(vcat(yt, y_lag, ytp, e0))
            end
            abs(ef[3])
        end
        r1_10 = euler_res(sol, 0.10)
        r0_10 = euler_res(sol0, 0.10)
        r1_05 = euler_res(sol, 0.05)
        r0_05 = euler_res(sol0, 0.05)
        @test r1_10 < 1e-10
        @test r0_10 > 50 * r1_10
        @test isapprox(r1_10 / r1_05, 16.0; rtol=0.10)
        @test isapprox(r0_10 / r0_05, 8.0; rtol=0.10)

        m1 = M._augmented_moments_3rd(sol; lags=[1])
        m0 = M._augmented_moments_3rd(sol0; lags=[1])
        # Both closed-form variances move cleanly at O(σ²)...
        rel_k = abs(m1[:Var_y][1, 1] - m0[:Var_y][1, 1]) / m1[:Var_y][1, 1]
        rel_c = abs(m1[:Var_y][2, 2] - m0[:Var_y][2, 2]) / m1[:Var_y][2, 2]
        @test rel_k > 2e-3
        @test rel_c > 1e-4
        # ... while the MEAN does not, and that is correct rather than a dropped term:
        # hσσx multiplies xf, and E[xf] = 0 exactly, so the σ²·state term is mean-zero.
        @test m1[:E_y] ≈ m0[:E_y] atol = 1e-12

        # The pruned simulation responds the same way and quantitatively matches the closed form.
        v1 = var(simulate(sol, 200_000; rng=Random.Xoshiro(9))[:, 1])
        v0 = var(simulate(sol0, 200_000; rng=Random.Xoshiro(9))[:, 1])
        rel_sim = abs(v1 - v0) / v1
        @test rel_sim > 2e-3
        @test sign(m1[:Var_y][1, 1] - m0[:Var_y][1, 1]) == sign(v1 - v0)
        @test isapprox(rel_k, rel_sim; rtol=0.10)
    end

    @testset "order-3 closed form matches simulation when hxx has no shock blocks" begin
        # Nonlinear in the STATE but linear in the shock, so hxx/hxxx carry only x⊗x blocks —
        # exactly what the augmented state can represent. The closed form must then land
        # inside Monte-Carlo scatter, which pins that the machinery itself is exact.
        nl = @model DSGEMod35 begin
            @parameters begin
                ρ = 0.7
                a2 = 0.15
                a3 = 0.05
                κ = 0.5
                σ = 0.3
            end
            @variables x, y
            @shocks ε
            @equations begin
                x[t] = ρ * x[t-1] + a2 * x[t-1]^2 + a3 * x[t-1]^3 + σ * ε[t]
                y[t] = κ * x[t-1] + 0.2 * x[t-1]^2
            end
        end
        nl = compute_steady_state(nl)
        sol = perturbation_solver(nl; order=3)
        pss = pruned_state_space(sol)
        hxx_xx = M._extract_xx_block(pss.hxx, pss.nx, pss.nv)
        @test maximum(abs, pss.hxx) ≈ maximum(abs, hxx_xx)    # the premise: no shock blocks
        d = M._augmented_moments_3rd(sol; lags=[1])
        dev = simulate(sol, 1_000_000; rng=Random.Xoshiro(11)) .- sol.steady_state'
        @test d[:Var_y] ≈ cov(dev) rtol = 0.02
        @test d[:E_y] ≈ vec(mean(dev; dims=1)) rtol = 0.05
    end

    @testset "closed-form moments match a pruned simulation (nonlinear)" begin
        rbc = @model DSGEMod36 begin
            @parameters begin
                β = 0.99
                α = 0.36
                δ = 0.025
                ρ = 0.95
                σ = 0.02
            end
            @variables k, c, z
            @shocks ε
            @equations begin
                z[t] = ρ * z[t-1] + σ * ε[t]
                k[t] = exp(z[t]) * k[t-1]^α + (1 - δ) * k[t-1] - c[t]
                1 / c[t] = β * (1 / c[t+1]) * (α * exp(z[t+1]) * k[t]^(α - 1) + 1 - δ)
            end
        end
        rbc = compute_steady_state(rbc)
        sol = perturbation_solver(rbc; order=2)
        d = M._augmented_moments_2nd(sol; lags=[1])
        dev = simulate(sol, 400_000; rng=Random.Xoshiro(11), antithetic=true) .- sol.steady_state'
        V = cov(dev)
        @test d[:Var_y] ≈ V rtol = 0.05
        @test vec(d[:E_y]) ≈ vec(mean(dev; dims=1)) atol = 0.05 * maximum(abs, d[:E_y])
        # The σ² correction is real: consumption's mean is shifted off the deterministic SS.
        @test abs(d[:E_y][2]) > 1e-3
    end

    @testset "simulate, moments and FEVD share one observation map" begin
        rbc = @model DSGEMod37 begin
            @parameters begin
                β = 0.99
                α = 0.36
                δ = 0.025
                ρ = 0.9
                σ = 0.02
            end
            @variables k, c, z
            @shocks ε
            @equations begin
                z[t] = ρ * z[t-1] + σ * ε[t]
                k[t] = exp(z[t]) * k[t-1]^α + (1 - δ) * k[t-1] - c[t]
                1 / c[t] = β * (1 / c[t+1]) * (α * exp(z[t+1]) * k[t]^(α - 1) + 1 - δ)
            end
        end
        rbc = compute_steady_state(rbc)
        sol = perturbation_solver(rbc; order=2)
        pss = pruned_state_space(sol)
        C, noise, d = M._pss_obs_map_2nd(pss)
        A, c, Var_z, E_z, Mx = M._pss_augmented_2nd(pss)

        # The linear-in-z map reproduces the pruned step exactly up to the bilinear x⊗ε term
        # that no C·z + noise·ε form can represent. Assert BOTH halves of that claim: the gap
        # is exactly the omitted second-order shock blocks, not an unexplained residual.
        rng = Random.Xoshiro(3)
        e = randn(rng, 40, 1)
        dev = M._pss_simulate_dev(pss, e)
        nv, nx = pss.nv, pss.nx
        xf = zeros(nx); xs = zeros(nx); zr = zeros(nx)
        gaps = Float64[]
        for t in 1:40
            zvec = vcat(xf, xs, vec(kron(xf, xf)))
            pred = C * zvec + noise * e[t, :] + d
            # the terms the augmented state cannot carry: ½·Hxx·(v⊗v) minus its x⊗x and the
            # (already-folded-in) mean of its ε⊗ε block
            vf = vcat(xf, e[t, :])
            kvf = kron(vf, vf)
            full = zeros(pss.n)
            for (k, si) in enumerate(pss.state_indices)
                full[si] = 0.5 * (pss.hxx[k, :]' * kvf)
            end
            for (k, ci) in enumerate(pss.control_indices)
                full[ci] = 0.5 * (pss.gxx[k, :]' * kvf)
            end
            xxonly = zeros(pss.n)
            hxx_xx = M._extract_xx_block(pss.hxx, nx, nv)
            gxx_xx = M._extract_xx_block(pss.gxx, nx, nv)
            kxx = vec(kron(xf, xf))
            for (k, si) in enumerate(pss.state_indices)
                xxonly[si] = 0.5 * (hxx_xx[k, :]' * kxx) +
                             0.5 * M._pss_ee_mean(pss.hxx, nx, nv, pss.n_eps)[k]
            end
            for (k, ci) in enumerate(pss.control_indices)
                xxonly[ci] = 0.5 * (gxx_xx[k, :]' * kxx) +
                             0.5 * M._pss_ee_mean(pss.gxx, nx, nv, pss.n_eps)[k]
            end
            @test pred + (full - xxonly) ≈ dev[t, :] atol = 1e-10
            push!(gaps, maximum(abs, dev[t, :] - pred))
            xf, xs, zr, _, _ = M._pss_step(pss, xf, xs, zr, e[t, :])
        end
        @test maximum(gaps) > 0            # this model DOES have shock blocks in hxx

        # A model whose shocks enter linearly has no such blocks, and the map is then exact.
        lin2 = @model DSGEMod38 begin
            @parameters ρ = 0.7 κ = 0.4 σ = 1.0
            @variables x, y
            @shocks ε
            @equations begin
                x[t] = ρ * x[t-1] + σ * ε[t]
                y[t] = κ * x[t-1]
            end
        end
        lin2 = compute_steady_state(lin2)
        pl = pruned_state_space(perturbation_solver(lin2; order=2))
        Cl, nl, dl = M._pss_obs_map_2nd(pl)
        devl = M._pss_simulate_dev(pl, e)
        xf = zeros(pl.nx); xs = zeros(pl.nx); zr = zeros(pl.nx)
        for t in 1:40
            @test Cl * vcat(xf, xs, vec(kron(xf, xf))) + nl * e[t, :] + dl ≈
                  devl[t, :] atol = 1e-10
            xf, xs, zr, _, _ = M._pss_step(pl, xf, xs, zr, e[t, :])
        end

        # With one shock, the unconditional FEVD attributes everything to it, and its variance
        # equals the total closed-form variance — i.e. FEVD and moments agree.
        fv = fevd(sol, 1; unconditional=true)
        @test all(≈(1.0; atol=1e-10), fv.proportions[:, 1, 1])
        mom = M._augmented_moments_2nd(sol; lags=[1])
        @test fv.decomposition[:, 1, 1] ≈ diag(mom[:Var_y]) rtol = 1e-8
    end
end

@testset "Determinacy-region mapping (#367, T268)" begin
    M = MacroEconometricModels

    # Textbook 3-equation NK model. Its determinacy frontier is analytic:
    #   determinate  ⇔  κ·(φ_π − 1) + (1 − β)·φ_y > 0
    # (Woodford's "generalized Taylor principle"), which is what every check below is
    # measured against rather than against the code's own output.
    nk = @model DSGEMod39 begin
        @parameters begin
            β = 0.99
            σ_c = 1.0
            κ = 0.3
            φ_π = 1.5
            φ_y = 0.5
            ρ_d = 0.8
            σ_d = 0.01
        end
        @variables y, π, R, d
        @shocks ε_d
        @equations begin
            y[t] = y[t+1] - (1 / σ_c) * (R[t] - π[t+1]) + d[t]
            R[t] = φ_π * π[t] + φ_y * y[t]
            π[t] = β * π[t+1] + κ * y[t]
            d[t] = ρ_d * d[t-1] + σ_d * ε_d[t]
        end
    end
    nk = compute_steady_state(nk)
    frontier(pp, py; beta=0.99, kappa=0.3) = kappa * (pp - 1) + (1 - beta) * py

    @testset "1-D sweep reproduces the Taylor-principle boundary" begin
        grid = range(0.0, 3.0; length=61)
        m = determinacy_region(nk; params=:φ_π, grids=grid)
        @test m isa DeterminacyMap
        @test m.params == [:φ_π]
        @test size(m.verdict) == (length(grid), 1)
        @test isempty(m.failures)
        # Every cell matches the closed-form frontier (φ_y = 0.5 held at its base value).
        for (i, pp) in enumerate(grid)
            abs(frontier(pp, 0.5)) < 1e-8 && continue      # skip the frontier itself
            @test m.verdict[i, 1] == (frontier(pp, 0.5) > 0 ? 1 : 0)
        end
        # ... and the located boundary sits within half a grid step of the analytic one.
        b = determinacy_boundary(m)
        @test length(b) == 1
        analytic = 1 - (1 - 0.99) * 0.5 / 0.3
        @test abs(b[1] - analytic) <= step(grid)
        # eu is the raw Sims pair, consistent with the verdict code
        @test m.eu[end, 1, :] == [1, 1]                     # φ_π = 3 ⇒ determinate
        @test m.eu[1, 1, :] == [1, 0]                       # φ_π = 0 ⇒ indeterminate
    end

    @testset "2-D sweep matches the analytic frontier cell by cell" begin
        g1 = range(0.0, 2.0; length=11)
        g2 = range(0.0, 4.0; length=9)
        m = determinacy_region(nk; params=(:φ_π, :φ_y), grids=(g1, g2))
        @test size(m.verdict) == (length(g1), length(g2))
        @test sort(unique(m.verdict)) == [0, 1]
        bad = 0
        for (i, pp) in enumerate(g1), (j, py) in enumerate(g2)
            abs(frontier(pp, py)) < 1e-8 && continue
            m.verdict[i, j] == (frontier(pp, py) > 0 ? 1 : 0) || (bad += 1)
        end
        @test bad == 0
        # The frontier slopes: a larger output response lowers the inflation response needed.
        imid = findmin(abs.(collect(g1) .- 1.0))[2]
        @test m.verdict[imid, 1] == 0 && m.verdict[imid, end] == 1
        @test_throws ArgumentError determinacy_boundary(m)   # a curve, not points
    end

    @testset "no stable solution is a distinct region" begin
        # div below the largest stable root leaves too few stable roots.
        m = determinacy_region(nk; params=:φ_π, grids=[1.5], div=0.5)
        @test m.verdict[1, 1] == DETERMINACY_CODES.no_solution
        @test m.eu[1, 1, 1] == 0
    end

    @testset "solve failures are marked, not fatal" begin
        # Nonlinear RBC: the steady state is solved numerically, so invalid capital shares
        # genuinely fail instead of merely changing the verdict.
        rbc = @model DSGEMod40 begin
            @parameters begin
                β = 0.99
                α = 0.36
                δ = 0.025
                ρ = 0.95
                σ = 0.01
            end
            @variables k, c, z
            @shocks ε
            @equations begin
                z[t] = ρ * z[t-1] + σ * ε[t]
                k[t] = exp(z[t]) * k[t-1]^α + (1 - δ) * k[t-1] - c[t]
                1 / c[t] = β * (1 / c[t+1]) * (α * exp(z[t+1]) * k[t]^(α - 1) + 1 - δ)
            end
        end
        rbc = compute_steady_state(rbc)
        m = determinacy_region(rbc; params=:α, grids=[-0.5, 0.0, 0.36, 0.9, 1.0, 1.5])
        @test m.verdict[3, 1] == DETERMINACY_CODES.determinate    # the valid calibration
        @test count(==(DETERMINACY_CODES.failed), m.verdict) >= 3
        @test length(m.failures) == count(==(DETERMINACY_CODES.failed), m.verdict)
        @test all(k -> m.verdict[k...] == DETERMINACY_CODES.failed, keys(m.failures))
        @test all(!isempty, values(m.failures))
        @test m.eu[1, 1, :] == [-1, -1]                            # sentinel at failed cells
        # A failed cell is missing information, not a region: the step from "failed" to
        # "determinate" must not be reported as a determinacy boundary.
        @test isempty(determinacy_boundary(m))
        @test !isempty(sprint(report, m))
    end

    @testset "threaded equals serial" begin
        g1 = range(0.5, 2.0; length=7)
        g2 = range(0.0, 3.0; length=5)
        ms = determinacy_region(nk; params=(:φ_π, :φ_y), grids=(g1, g2))
        mt = determinacy_region(nk; params=(:φ_π, :φ_y), grids=(g1, g2), threaded=true)
        @test mt.verdict == ms.verdict
        @test mt.eu == ms.eu
    end

    @testset "argument validation and accessors" begin
        @test_throws ArgumentError determinacy_region(nk; params=:nope, grids=[1.0])
        @test_throws ArgumentError determinacy_region(nk; params=(:φ_π, :φ_π),
                                                      grids=([1.0], [1.0]))
        @test_throws ArgumentError determinacy_region(nk; params=(:φ_π, :φ_y, :κ),
                                                      grids=([1.0], [1.0], [1.0]))
        @test_throws ArgumentError determinacy_region(nk; params=:φ_π, grids=Float64[])
        @test_throws ArgumentError determinacy_region(nk; params=(:φ_π, :φ_y), grids=([1.0],))
        @test_throws ArgumentError determinacy_region(nk; params=:φ_π, grids=[1.0],
                                                      method=:bogus)
        @test determinacy_label(1) == "determinate"
        @test determinacy_label(0) == "indeterminate"
        @test determinacy_label(-1) == "no stable solution"
        @test determinacy_label(-2) == "solve failed"
        @test_throws ArgumentError determinacy_label(7)
        @test DETERMINACY_CODES.determinate == 1
    end

    @testset "base parameter vector is respected" begin
        # Holding φ_y at 0 moves the frontier to exactly φ_π = 1.
        nk_cs = MacroEconometricModels._economy_to_compiled_spec(nk.economy, nk)
        base = copy(nk_cs.param_values)
        base[:φ_y] = 0.0
        m = determinacy_region(nk, base; params=:φ_π, grids=[0.9, 0.99, 1.01, 1.1])
        @test vec(m.verdict) == [0, 0, 1, 1]
        @test m.base_values[:φ_y] == 0.0
        # and the default base reproduces the model's own values
        m2 = determinacy_region(nk; params=:φ_π, grids=[1.5])
        @test m2.base_values[:φ_y] == nk_cs.param_values[:φ_y]
    end

    @testset "report and show" begin
        m = determinacy_region(nk; params=:φ_π, grids=range(0.0, 3.0; length=21))
        s = sprint(show, m)
        @test occursin("DeterminacyMap", s) && occursin("determinate", s)
        r = sprint(report, m)
        @test occursin("Determinacy Region", r)
        @test occursin("Boundary at", r)
        @test occursin("D", r) && occursin("I", r)        # the ASCII map
        m2 = determinacy_region(nk; params=(:φ_π, :φ_y),
                                grids=(range(0.0, 2.0; length=5), range(0.0, 2.0; length=4)))
        r2 = sprint(report, m2)
        @test occursin("rows:", r2) && occursin("cols:", r2)
    end

    @testset "plot_result renders both shapes" begin
        m1 = determinacy_region(nk; params=:φ_π, grids=range(0.0, 3.0; length=21))
        p1 = plot_result(m1)
        @test p1 isa MacroEconometricModels.PlotOutput
        @test occursin("dsge_determinacy", p1.html)
        m2 = determinacy_region(nk; params=(:φ_π, :φ_y),
                                grids=(range(0.0, 2.0; length=6), range(0.0, 3.0; length=5)))
        p2 = plot_result(m2; title="NK determinacy")
        @test occursin("NK determinacy", p2.html)
        @test occursin("φ_y", p2.html)                     # second parameter labels the x axis
    end
end

@testset "Sparse/structured linear solution (#369, T270)" begin
    M = MacroEconometricModels

    # Multi-sector linear RE system: each sector carries a predetermined capital-like state and
    # a forward-looking price, coupled to a couple of neighbours. Sparse by construction.
    function multisector(ns; couple=2)
        n = 2ns
        f0 = zeros(n, n); f1 = zeros(n, n); fl = zeros(n, n); fe = zeros(n, 1)
        for i in 1:ns
            ki, pk = i, ns + i
            f0[ki, ki] = 1.0; f1[ki, ki] = -0.9; f0[ki, pk] = 0.1
            f0[pk, pk] = 1.0; fl[pk, pk] = -0.95; f1[pk, ki] = -0.3
            for j in 1:couple
                nb = mod1(i + j, ns)
                f1[ki, nb] = -0.02
                fl[pk, ns+nb] = -0.01
            end
        end
        fe[1, 1] = -1.0
        return (f0, f1, fl, fe)
    end

    @testset "sparse route reproduces the dense route" begin
        # The whole point: this is a performance path, not a semantics change. G, impact and
        # the determinacy verdict must all match the dense companion-QZ core.
        for ns in (5, 25, 60)
            f0, f1, fl, fe = multisector(ns)
            d = M._solve_qz_quadratic(f0, f1, fl, fe; sparse=false)
            s = M._solve_qz_quadratic(f0, f1, fl, fe; sparse=true)
            @test s.G ≈ d.G atol = 1e-9
            @test s.impact ≈ d.impact atol = 1e-9
            @test s.eu == d.eu
            @test s.n_stable == d.n_stable
            @test s.residual < 1e-9
            @test s.sparse.reason == :converged
            @test s.sparse.iterations <= 15          # Newton converges quadratically
            @test s.sparse.spectral_radius < 1.0
        end
    end

    @testset "sparse route agrees on the package's own small models" begin
        # Forced onto the sparse path, the standard fixtures must come out identical — the
        # routing heuristic would send them to the dense core, so this checks the path itself
        # rather than the heuristic.
        for (f0, f1, fl, fe) in (
            (reshape([1.0], 1, 1), reshape([-0.9], 1, 1), reshape([0.0], 1, 1),
             reshape([-1.0], 1, 1)),                                     # backward AR(1)
            (reshape([1.0], 1, 1), reshape([0.0], 1, 1), reshape([-0.5], 1, 1),
             reshape([1.0], 1, 1)),                                      # pure forward
            ([0.5 1.0; 1.0 1.0], [-0.5 0.0; -1.5 0.0], [0.0 -1.0; 0.0 0.0],
             reshape([-0.01, -0.01], 2, 1)))                             # double unit root
            d = M._solve_qz_quadratic(f0, f1, fl, fe; sparse=false, cluster_tol=1e-12)
            s = M._solve_qz_quadratic(f0, f1, fl, fe; sparse=true, cluster_tol=1e-12)
            @test s.eu == d.eu
            @test s.G ≈ d.G atol = 1e-9
        end
    end

    @testset "routing sends small or dense models to the dense core" begin
        # Small and sparse → dense (the QZ is faster there; measured 0.21× at n = 100).
        for ns in (5, 25, 50)
            f0, f1, fl, fe = multisector(ns)
            @test !M._should_use_sparse_klein(f0, f1, fl)
            @test M._solve_qz_quadratic(f0, f1, fl, fe).sparse === nothing
        end
        # Large and sparse → sparse.
        f0, f1, fl, fe = multisector(250)
        @test M._should_use_sparse_klein(f0, f1, fl)
        @test M._solve_qz_quadratic(f0, f1, fl, fe).sparse !== nothing
        # Large but DENSE → dense, because the advantage vanishes without sparsity.
        rng = Random.Xoshiro(270)
        nd = 420
        f0d = Matrix{Float64}(4.0I, nd, nd) .+ 0.02 .* randn(rng, nd, nd)
        @test M._sparse_density(f0d, f0d, f0d) > 0.9
        @test !M._should_use_sparse_klein(f0d, 0.02 .* randn(rng, nd, nd),
                                          0.02 .* randn(rng, nd, nd))
    end

    @testset "an unstable solvent is rejected, not returned" begin
        # Newton finds A solvent, not necessarily the stable one. An explosive purely backward
        # model has no stable solvent, so the sparse route must decline and hand over.
        f0 = reshape([1.0], 1, 1); f1 = reshape([-1.5], 1, 1)
        fl = reshape([0.0], 1, 1); fe = reshape([-1.0], 1, 1)
        G, info = M._newton_solvent(f0, f1, fl; div=1.0 + 1e-8)
        @test G === nothing
        @test !info.ok
        @test info.reason == :unstable_solvent
        @test info.spectral_radius >= 1.0
        # Forcing sparse=true still yields the dense answer, with a warning.
        s = @test_logs (:warn,) match_mode = :any M._solve_qz_quadratic(
            f0, f1, fl, fe; sparse=true)
        @test s.eu == M._solve_qz_quadratic(f0, f1, fl, fe; sparse=false).eu
        @test s.sparse === nothing               # fell through to the dense core
    end

    @testset "argument validation and density helper" begin
        f0, f1, fl, fe = multisector(5)
        @test_throws ArgumentError M._solve_qz_quadratic(f0, f1, fl, fe; sparse=:bogus)
        @test M._sparse_density(zeros(4, 4)) == 0.0
        @test M._sparse_density(ones(4, 4)) == 1.0
        @test M._sparse_density(Matrix{Float64}(I, 4, 4)) == 0.25
        @test M._sparse_density() == 1.0                       # degenerate input is not "sparse"
        @test M._newton_solvent(zeros(0, 0), zeros(0, 0), zeros(0, 0))[2].reason == :empty
    end
end

end
