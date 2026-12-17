# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Performance & numerical-parity regression tests for issues #1079, #1080 (parts 1-2),
# and #1081: sovereign default Howard caching, sticky-info in-place Riccati + k_eff,
# RI log-barrier analytical gradient, counterfactual prepared projections, single-pass
# LRV accumulation, cached dogleg QR, banded boosted-HP eigenvalues, and O(nk) Hansen
# threshold prefix-sum bootstrap + CI SSR reuse.

using Test
using LinearAlgebra
using Random
using Statistics
using ForwardDiff
using MacroEconometricModels

const _MEM_PERF = MacroEconometricModels

@testset "Perf & Parity: Core, Filters & Structural (#1079, #1080, #1081)" begin

    # =========================================================================
    # 1. #1079 Part 1: Sovereign Default — preallocated Howard buffers & u_pol
    # =========================================================================
    @testset "#1079.1: Sovereign Default discrete VFI Howard utility cache" begin
        for gamma_val in (1.0, 2.0, 3.5)
            blk_h = EndogenousPricingBlock(;
                name=:sov_h, n_b=31, b_min=-0.35, b_max=0.05, n_y=7,
                gamma=gamma_val, damping=0.5, howard_steps=10,
                max_iter=300, tol=1e-6,
            )
            blk_0 = EndogenousPricingBlock(;
                name=:sov_0, n_b=31, b_min=-0.35, b_max=0.05, n_y=7,
                gamma=gamma_val, damping=0.5, howard_steps=0,
                max_iter=400, tol=1e-6,
            )
            sol_h = solve(blk_h)
            sol_0 = solve(blk_0)
            @test sol_h.converged
            @test sol_0.converged
            @test maximum(abs.(sol_h.q .- sol_0.q)) < 1e-4
            @test maximum(abs.(sol_h.V .- sol_0.V)) < 1e-3
        end

        # Long-term debt with finite-horizon warm start & deterministic repeatability
        blk_lt = EndogenousPricingBlock(;
            name=:sov_lt, n_b=31, b_min=-0.50, b_max=0.05, n_y=7,
            delta=0.05, coupon=0.03, damping=0.3, howard_steps=8,
            init_horizon=5, max_iter=300, tol=1e-5,
        )
        sol_a = solve(blk_lt)
        sol_b = solve(blk_lt)
        @test sol_a.converged
        @test sol_a.q == sol_b.q
        @test sol_a.V == sol_b.V
        @test sol_a.b_policy_idx == sol_b.b_policy_idx
    end

    # =========================================================================
    # 2. #1079 Part 2: Sticky Info — in-place lu!/ldiv! & early k_eff
    # =========================================================================
    @testset "#1079.2: Sticky Information in-place Riccati & early k_eff" begin
        # (a) Large λ (small k_eff ~ 12) vs M = 250 / 400: tail matches G1_fire exactly
        mr_fast = Presets.mankiw_reis_2002(; lambda=0.9, alpha=0.1, rho_m=0.5, sigma_m=0.01)
        sol_250 = solve(mr_fast, StickyInfo(; max_lag=250))
        sol_400 = solve(mr_fast, StickyInfo(; max_lag=400))
        @test is_determined(sol_250) && is_determined(sol_400)
        @test maximum(abs, irf(sol_250, 30).values .- irf(sol_400, 30).values) < 1e-12
        G1_f = sol_250.fire_solution.G1
        for k in 25:50
            @test sol_250.thetas[k + 1] ≈ G1_f * sol_250.thetas[k] atol=1e-12
        end

        # (b) Standard λ = 0.25 matches high-order CSE truncation (< 1e-8)
        mr_std = Presets.mankiw_reis_2002(; lambda=0.25, alpha=0.1, rho_m=0.5, sigma_m=0.01)
        sol_si = solve(mr_std, StickyInfo(; max_lag=250))
        sol_tr = solve(MacroEconometricModels.lower_sticky_truncation(mr_std; trunc=60); method=:gensys)
        irf_si = irf(sol_si, 25)
        irf_tr = irf(sol_tr, 25)
        for v in ("pi", "y", "dm")
            i1 = findfirst(==(v), irf_si.variables)
            i2 = findfirst(==(v), irf_tr.variables)
            @test maximum(abs, irf_si.values[:, i1, 1] .- irf_tr.values[:, i2, 1]) < 1e-8
        end

        # (c) Small λ = 0.05 (long k_eff) & multi-cohort Mankiw-Reis (2007)
        mr_slow = Presets.mankiw_reis_2002(; lambda=0.05, alpha=0.1, rho_m=0.5, sigma_m=0.01)
        sol_slow = solve(mr_slow, StickyInfo(; max_lag=250))
        @test is_determined(sol_slow)
        @test sol_slow.max_lag > 250
        @test all(isfinite, irf(sol_slow, 30).values)

        mr07 = Presets.mankiw_reis_2007(; lambda_p=0.2, lambda_w=0.5, lambda_c=0.8)
        sol07 = solve(mr07, StickyInfo(; max_lag=200))
        @test is_determined(sol07)
        @test all(isfinite, irf(sol07, 25).values)
    end

    # =========================================================================
    # 3. #1079 Part 3: RI logdet_barrier — exact analytical gradient vs ForwardDiff
    # =========================================================================
    @testset "#1079.3: RI logdet_barrier analytical gradient & warm-start L-BFGS" begin
        rng = Xoshiro(107903)
        for T in (Float64, Float32)
            tol_g = T === Float64 ? 1e-11 : 1e-4
            for n in (1, 2, 4, 6)
                # General SPD Sp_hat & Oeff_hat
                R1 = randn(rng, T, n, n)
                R2 = randn(rng, T, n, n)
                Sp_hat = _MEM_PERF._symmetrize(R1 * R1' / T(n) + T(0.2) * Matrix{T}(I, n, n))
                Oeff_hat = _MEM_PERF._symmetrize(R2 * R2' / T(n) + T(0.1) * Matrix{T}(I, n, n))
                omega_hat = T(0.35)
                base_loss = tr(Oeff_hat * Sp_hat)
                tie = T(1e-16)
                m_th = div(n * (n + 1), 2)
                theta = T(0.5) .* randn(rng, T, m_th)

                f_ref(th) = _MEM_PERF._ri_lb_barrier_value(th, Sp_hat, Oeff_hat, omega_hat, base_loss, tie)
                g_fd = ForwardDiff.gradient(f_ref, theta)
                g_an = zeros(T, m_th)
                _MEM_PERF._ri_lb_barrier_grad!(g_an, theta, Sp_hat, Oeff_hat, omega_hat, tie)
                @test isapprox(g_an, g_fd; atol=tol_g, rtol=tol_g)

                # Rank-deficient PSD Sp_hat & Oeff_hat (rank 1)
                if n >= 3
                    v1 = randn(rng, T, n)
                    v2 = randn(rng, T, n)
                    Sp_psd = _MEM_PERF._symmetrize(v1 * v1')
                    Oeff_psd = _MEM_PERF._symmetrize(v2 * v2')
                    base_psd = tr(Oeff_psd * Sp_psd)
                    f_psd(th) = _MEM_PERF._ri_lb_barrier_value(th, Sp_psd, Oeff_psd, omega_hat, base_psd, tie)
                    g_fd_psd = ForwardDiff.gradient(f_psd, theta)
                    g_an_psd = zeros(T, m_th)
                    _MEM_PERF._ri_lb_barrier_grad!(g_an_psd, theta, Sp_psd, Oeff_psd, omega_hat, tie)
                    @test isapprox(g_an_psd, g_fd_psd; atol=tol_g, rtol=tol_g)
                end
            end
        end

        # End-to-end :logdet_barrier matches :water_filling & supports warm-start
        A4 = [0.85 0.1 0.0 0.0; 0.0 0.75 0.1 0.0; 0.0 0.0 0.65 0.05; 0.0 0.0 0.0 0.5]
        B4 = [1.0 0.2 0.0; 0.0 0.8 0.1; 0.0 0.0 0.7; 0.1 0.0 0.6]
        H4 = [1.0 0.2 0.0; 0.0 1.0 0.1; 0.0 0.0 1.0; 0.2 -0.1 0.3]
        M4 = [2.0 0.3 0.0; 0.3 1.5 0.1; 0.0 0.1 1.0]
        prob4 = RationalInattentionProblem(A4, B4, H4; M=M4, beta=0.95, omega=1.2)
        sol_wf = solve_ri_kalman(prob4; method=:water_filling)
        sol_lb = solve_ri_kalman(prob4; method=:logdet_barrier)
        @test sol_wf.converged && sol_lb.converged
        @test sol_lb.signal_rank == sol_wf.signal_rank
        @test isapprox(sol_lb.Sigma_post, sol_wf.Sigma_post; atol=1e-7)
        @test isapprox(sol_lb.Omega_benefit, sol_wf.Omega_benefit; atol=1e-7)
        @test isapprox(sol_lb.K_gain, sol_wf.K_gain; atol=1e-7)

        # Warm-start from converged solution converges in far fewer iters on same problem
        # and accurately on a perturbed problem
        sol_warm_same = solve_ri_kalman(prob4; method=:logdet_barrier, warm_state=sol_lb)
        @test sol_warm_same.converged
        @test sol_warm_same.iterations <= 10 && sol_warm_same.iterations < sol_lb.iterations
        @test isapprox(sol_warm_same.Sigma_post, sol_lb.Sigma_post; atol=1e-9)

        prob4_near = RationalInattentionProblem(A4, B4, H4; M=M4, beta=0.95, omega=1.22)
        sol_cold = solve_ri_kalman(prob4_near; method=:logdet_barrier)
        sol_warm = solve_ri_kalman(prob4_near; method=:logdet_barrier, warm_state=sol_lb)
        @test sol_cold.converged && sol_warm.converged
        @test isapprox(sol_warm.Sigma_post, sol_cold.Sigma_post; atol=1e-7)
    end

    # =========================================================================
    # 4. #1079 Part 4: Counterfactual _prepare_projection / _apply_projection
    # =========================================================================
    @testset "#1079.4: Counterfactual prepared projection & hoisted draw loops" begin
        rng = Xoshiro(107904)
        # (a) Unweighted, SPD-weighted, PSD-weighted, rank-deficient, and exact square
        M = randn(rng, 40, 3)
        Q0 = qr(randn(rng, 40, 40)).Q
        W_spd = Matrix(Q0 * Diagonal(0.2 .+ rand(rng, 40)) * Q0')
        W_spd = (W_spd + W_spd') / 2
        w_vec = randn(rng, 40)
        W_r1 = w_vec * w_vec'

        prep_u = _MEM_PERF._prepare_projection(M)
        prep_w = _MEM_PERF._prepare_projection(M; W=W_spd)
        prep_r1 = _MEM_PERF._suppress_warnings() do
            _MEM_PERF._prepare_projection(M; W=W_r1)
        end
        M_def = copy(M)
        M_def[:, 3] = M_def[:, 1]
        prep_def = _MEM_PERF._suppress_warnings() do
            _MEM_PERF._prepare_projection(M_def)
        end
        M_sq = randn(rng, 12, 12)
        prep_sq = _MEM_PERF._prepare_projection(M_sq)

        for _ in 1:5
            b = randn(rng, 40)
            c = randn(rng, 3)
            for (prep, W_arg, M_arg) in ((prep_u, nothing, M), (prep_w, W_spd, M))
                r1 = _MEM_PERF._apply_projection(prep, b)
                r0 = _MEM_PERF._policy_projection(M_arg, b; W=W_arg)
                @test r1.nu ≈ r0.nu atol=1e-12
                @test r1.error_path ≈ r0.error_path atol=1e-12
                @test r1.rel_residual ≈ r0.rel_residual atol=1e-12
                @test r1.rank == r0.rank && r1.method_used === r0.method_used

                r1c = _MEM_PERF._apply_projection(prep, b; c=c)
                r0c = _MEM_PERF._policy_projection(M_arg, b; W=W_arg, c=c)
                @test r1c.nu ≈ r0c.nu atol=1e-12
                @test r1c.error_path ≈ r0c.error_path atol=1e-12
            end

            r_r1 = _MEM_PERF._apply_projection(prep_r1, b)
            r_r1_ref = _MEM_PERF._suppress_warnings() do
                _MEM_PERF._policy_projection(M, b; W=W_r1)
            end
            @test r_r1.nu ≈ r_r1_ref.nu atol=1e-11
            @test r_r1.deficient && r_r1.method_used === :ls_minnorm

            r_def = _MEM_PERF._apply_projection(prep_def, b; c=c)
            r_def_ref = _MEM_PERF._suppress_warnings() do
                _MEM_PERF._policy_projection(M_def, b; c=c)
            end
            @test r_def.nu ≈ r_def_ref.nu atol=1e-11
            @test r_def.rank == 2 && r_def.deficient

            b_sq = randn(rng, 12)
            c_sq = randn(rng, 12)
            r_sq = _MEM_PERF._apply_projection(prep_sq, b_sq)
            r_sq_ref = _MEM_PERF._policy_projection(M_sq, b_sq)
            @test r_sq.nu ≈ r_sq_ref.nu atol=1e-12
            @test r_sq.method_used === :exact

            # Square :auto prepared without c still falls back cleanly to :ls when c is supplied
            r_sq_c = _MEM_PERF._apply_projection(prep_sq, b_sq; c=c_sq)
            r_sq_c_ref = _MEM_PERF._policy_projection(M_sq, b_sq; c=c_sq)
            @test r_sq_c.nu ≈ r_sq_c_ref.nu atol=1e-11
            @test r_sq_c.method_used === :ls
        end

        # (b) Hoisted counterfactual_rule with invariant ce draws + varying baseline draws
        H, n_s = 6, 2
        Tx0 = randn(rng, H, n_s)
        Tz0 = randn(rng, H, n_s)
        nd = 25
        Dx = cat((Tx0 for _ in 1:nd)...; dims=3)
        Dz = cat((Tz0 for _ in 1:nd)...; dims=3)
        ce_inv = PolicyCausalEffects(outcomes=[:x], instruments=[:z],
                                     Theta_x=[Tx0], Theta_z=[Tz0],
                                     Theta_x_draws=[Dx], Theta_z_draws=[Dz])
        xb0 = randn(rng, H)
        zb0 = zeros(H)
        bx_draws = hcat([xb0 .+ 0.05 .* randn(rng, H) for _ in 1:nd]...)
        bz_draws = zeros(H, nd)
        base_v = _MEM_PERF.BaselinePath{Float64}([:x], [:z], [xb0], [zb0],
                                                 [bx_draws], [bz_draws], H, "shock")
        rule = inflation_target_rule(H; pi_var=:x, outcomes=[:x], instruments=[:z])
        pc = _MEM_PERF._suppress_warnings() do
            counterfactual_rule(base_v, ce_inv, rule; baseline_draws=:match)
        end
        @test pc.n_draws_used == nd && pc.n_draws_failed == 0
        @test size(pc.x_bands[1]) == (H, 3)

        # (c) Hoisted estimate_opp with nd_R == 0 (forecast-only draws) & nd_R < n_sim
        loss = policy_loss([:x], H; lambda=[1.0])
        ce_nodraw = PolicyCausalEffects(outcomes=[:x], Theta_x=[Tx0])
        fc_draws = _MEM_PERF.PolicyForecast{Float64}([:x], [xb0], [bx_draws], H, "t")
        opp_fc = _MEM_PERF._suppress_warnings() do
            estimate_opp(fc_draws, ce_nodraw, loss; n_sim=150, rng=rng)
        end
        @test opp_fc.n_failed == 0
        @test size(opp_fc.delta_draws) == (n_s, 150)

        Dx_var = cat((Tx0 .* (1.0 + 0.02 * randn(rng)) for _ in 1:15)...; dims=3)
        ce_var = PolicyCausalEffects(outcomes=[:x], Theta_x=[Tx0], Theta_x_draws=[Dx_var])
        opp_both = _MEM_PERF._suppress_warnings() do
            estimate_opp(fc_draws, ce_var, loss; n_sim=150, rng=rng)
        end
        @test opp_both.n_failed == 0
        @test size(opp_both.delta_draws) == (n_s, 150)
    end

    # =========================================================================
    # 5. #1080 Part 1: Single-pass _lrv_accumulate exact parity
    # =========================================================================
    @testset "#1080.1: Single-pass _lrv_accumulate exact parity" begin
        rng = Xoshiro(108001)
        for T in (Float64, Float32)
            tol_m = T === Float64 ? 1e-11 : 1e-4
            U = randn(rng, T, 60, 3)
            Ud = U .- mean(U, dims=1)
            n = size(Ud, 1)

            for kernel in (:bartlett, :parzen, :quadratic_spectral, :tukey_hanning)
                for bw in (0, 1, 5, 12, 80)
                    Ω, Λ, Γ0 = _MEM_PERF._lrv_accumulate(Ud, bw, kernel)
                    @test eltype(Ω) === T && eltype(Λ) === T && eltype(Γ0) === T
                    # Exact identity Ω = Λ + Λ' - Γ0
                    @test maximum(abs.(Ω .- (Λ .+ Λ' .- Γ0))) <= (T === Float64 ? 1e-14 : 1e-6)
                    # Matches _hac_meat / n
                    Ω_ref = _MEM_PERF._hac_meat(Ud, bw, kernel) / T(n)
                    @test isapprox(Ω, Ω_ref; atol=tol_m, rtol=tol_m)
                    # Direct one-sided sum matches Λ
                    Λ_ref = Matrix{T}((Ud' * Ud) / T(n))
                    jmax = bw == 0 ? 0 : min(kernel == :quadratic_spectral ? (n - 1) : bw, n - 1)
                    for j in 1:jmax
                        w = _MEM_PERF.kernel_weight(j, bw, kernel, T)
                        w == zero(T) && continue
                        Λ_ref .+= w .* ((@view(Ud[(j + 1):n, :])' * @view(Ud[1:(n - j), :])) / T(n))
                    end
                    @test isapprox(Λ, Λ_ref; atol=tol_m, rtol=tol_m)
                end
            end
        end
    end

    # =========================================================================
    # 6. #1080 Part 2: Cached QR / Cauchy / Newton in _solve_nonlinear_dogleg
    # =========================================================================
    @testset "#1080.2: _solve_nonlinear_dogleg caches step data across rejected steps" begin
        # Rosenbrock gradient with oversized initial Δ forces trust-region rejections
        function f_rosen!(F, x)
            F[1] = one(x[1]) - x[1]
            F[2] = oftype(x[1], 10) * (x[2] - x[1]^2)
        end
        jac_evals = Ref(0)
        function j_rosen!(J, x)
            jac_evals[] += 1
            J[1, 1] = -one(x[1])
            J[1, 2] = zero(x[1])
            J[2, 1] = -oftype(x[1], 20) * x[1]
            J[2, 2] = oftype(x[1], 10)
        end

        res = _MEM_PERF._solve_nonlinear_dogleg(f_rosen!, [-1.2, 1.0];
                                                jac! = j_rosen!, delta0=100.0, maxiters=200)
        @test res.converged && res.retcode === :Success
        @test isapprox(res.u, [1.0, 1.0]; atol=1e-10)
        # Rejected steps must NOT re-evaluate Jacobian or QR
        @test jac_evals[] <= res.iterations

        # Domain-boundary rejections: from [100, 50] full Newton step is [-160, -145.6],
        # overshooting into x < 0 (DomainError) and forcing trust-region shrinkage without re-QR
        function f_dom2!(F, x)
            F[1] = sqrt(x[1]) - oftype(x[1], 2)
            F[2] = log(x[2]) - one(x[2])
        end
        jac_dom_evals = Ref(0)
        function j_dom2!(J, x)
            jac_dom_evals[] += 1
            J[1, 1] = oftype(x[1], 0.5) / sqrt(x[1])
            J[1, 2] = zero(x[1])
            J[2, 1] = zero(x[1])
            J[2, 2] = inv(x[2])
        end
        res_dom = _MEM_PERF._solve_nonlinear_dogleg(f_dom2!, [100.0, 50.0];
                                                    jac! = j_dom2!, delta0=50.0, maxiters=200)
        @test res_dom.converged && res_dom.retcode === :Success
        @test isapprox(res_dom.u, [4.0, exp(1.0)]; atol=1e-9)
        @test jac_dom_evals[] < res_dom.iterations

        # Float32 parity
        res32 = _MEM_PERF._solve_nonlinear_dogleg(f_rosen!, Float32[-1.2, 1.0];
                                                  delta0=Float32(50.0), maxiters=200)
        @test res32.converged && res32.u isa Vector{Float32}
        @test isapprox(res32.u, Float32[1.0, 1.0]; atol=1e-3)
    end

    # =========================================================================
    # 7. #1081 Part 1: Boosted HP banded pentadiagonal eigensolver
    # =========================================================================
    @testset "#1081.1: Boosted HP banded pentadiagonal eigenvalues" begin
        # Exact parity against dense Symmetric(D*D') and Symmetric(_hp_penalty) across sizes & lambdas
        for T_obs in (3, 4, 5, 6, 7, 10, 50, 150)
            m_dd = T_obs - 2
            DDt = zeros(Float64, m_dd, m_dd)
            for i in 1:m_dd
                DDt[i, i] = 6.0
                i + 1 <= m_dd && (DDt[i, i + 1] = -4.0; DDt[i + 1, i] = -4.0)
                i + 2 <= m_dd && (DDt[i, i + 2] = 1.0; DDt[i + 2, i] = 1.0)
            end
            mu_dense = eigvals(Symmetric(DDt))
            if m_dd >= 3
                d0, d1, d2 = fill(6.0, m_dd), fill(-4.0, m_dd - 1), fill(1.0, m_dd - 2)
                _MEM_PERF._pentadiag_to_symtridiag!(d0, d1, d2)
                mu_band = eigvals!(SymTridiagonal(d0, d1))
                @test maximum(abs.(mu_band .- mu_dense)) < 1e-13
            end
            for lam in (0.0, 6.25, 100.0, 1600.0, 129600.0)
                e_band = _MEM_PERF._eigenvalues_I_minus_S(T_obs, lam)
                @test length(e_band) == T_obs
                @test issorted(e_band)
                @test e_band[1] == 0.0 && e_band[2] == 0.0
                e_ref = vcat([0.0, 0.0], [(lam * mu) / (1.0 + lam * mu) for mu in mu_dense])
                # Amplification of O(‖DD'‖·eps) ≈ 1e-14 rounding in μ_min scales with λ
                @test maximum(abs.(e_band .- e_ref)) < max(1e-13, 1e-14 * lam)
                if lam <= 100.0
                    A = _MEM_PERF._hp_penalty(T_obs, lam)
                    e_dense = [1.0 - 1.0 / e for e in eigvals(Symmetric(Matrix(A)))]
                    @test maximum(abs.(e_band .- e_dense)) < 1e-12
                end
            end
        end

        # T_obs < 3 edge cases & Float32 precision
        @test _MEM_PERF._eigenvalues_I_minus_S(0, 1600.0) == Float64[]
        @test _MEM_PERF._eigenvalues_I_minus_S(1, 1600.0) == [0.0]
        @test _MEM_PERF._eigenvalues_I_minus_S(2, 1600.0) == [0.0, 0.0]

        e32 = _MEM_PERF._eigenvalues_I_minus_S(60, 1600.0f0)
        e64 = _MEM_PERF._eigenvalues_I_minus_S(60, 1600.0)
        @test eltype(e32) === Float32
        @test maximum(abs.(Float64.(e32) .- e64)) < 1e-5

        # Large T = 1500 runs cleanly in O(T) memory
        e_large = _MEM_PERF._eigenvalues_I_minus_S(1500, 1600.0)
        @test length(e_large) == 1500
        @test issorted(e_large)
        @test e_large[1] == 0.0 && e_large[2] == 0.0
        @test all(x -> 0.0 <= x < 1.0, e_large)

        rng = Xoshiro(108101)
        y_big = cumsum(randn(rng, 600))
        r_big = filter_boosted_hp(y_big; stopping=:bic)
        @test r_big.trend .+ r_big.cycle ≈ y_big atol=1e-10
        @test r_big.iterations >= 1 && all(isfinite, r_big.bic_path)
    end

    # =========================================================================
    # 8. #1081 Part 2: Hansen threshold prefix-sum bootstrap & CI SSR reuse
    # =========================================================================
    @testset "#1081.2: Hansen linearity O(nk) prefix-sum parity & CI SSR reuse" begin
        # Naive reference implementing the original Zstar / _split_ssr / per-draw OLS formulas
        function _naive_hansen_linearity(y::Vector{Float64}, X::Matrix{Float64},
                                         q::Vector{Float64}; trim::Float64=0.15,
                                         n_boot::Int=80, seed::Int=4242)
            n, k = size(X)
            _, resid0, ssr0, XtX_inv = _MEM_PERF._ols_fit(y, X)
            grid = _MEM_PERF._threshold_grid(q, trim)
            min_obs = k + 1
            XtXinvXt = XtX_inv * X'

            Zstar_list = Vector{Matrix{Float64}}(undef, length(grid))
            Vinv_list = Vector{Matrix{Float64}}(undef, length(grid))
            obs_lm = fill(-Inf, length(grid))
            obs_wald = fill(-Inf, length(grid))
            valid = falses(length(grid))

            for (gi, g) in enumerate(grid)
                mask1 = q .<= g
                n1 = count(mask1)
                (n1 < min_obs || n - n1 < min_obs) && continue
                Z = X .* Float64.(mask1)
                Zstar = Z .- X * (XtXinvXt * Z)
                Zstar_list[gi] = Zstar
                Ze = Zstar .* resid0
                Vinv = Matrix{Float64}(_MEM_PERF.robust_inv(Symmetric(Ze' * Ze); silent=true))
                Vinv_list[gi] = Vinv
                score = Zstar' * resid0
                obs_lm[gi] = dot(score, Vinv * score)
                s, _, ok = _MEM_PERF._split_ssr(y, X, q, g; min_obs=min_obs)
                obs_wald[gi] = ok ? n * (ssr0 - s) / s : -Inf
                valid[gi] = true
            end

            sup_lm = maximum(obs_lm)
            sup_wald = maximum(obs_wald[valid])
            gamma_sup = grid[argmax(obs_lm)]

            rng = Xoshiro(seed)
            boot_seeds = rand(rng, UInt64, n_boot)
            ex_lm = 0
            ex_wald = 0
            for r_idx in 1:n_boot
                rng = Xoshiro(boot_seeds[r_idx])
                estar = randn(rng, Float64, n)
                u = resid0 .* estar
                Xtu = X' * u
                ssr0_b = dot(u, u) - dot(Xtu, XtX_inv * Xtu)
                slm = -Inf
                swald = -Inf
                for gi in eachindex(grid)
                    valid[gi] || continue
                    sc = Zstar_list[gi]' * u
                    lm_b = dot(sc, Vinv_list[gi] * sc)
                    lm_b > slm && (slm = lm_b)
                    mask1 = q .<= grid[gi]
                    _, _, s1, _ = _MEM_PERF._ols_fit(u[mask1], X[mask1, :])
                    _, _, s2, _ = _MEM_PERF._ols_fit(u[.!mask1], X[.!mask1, :])
                    sb = s1 + s2
                    wb = n * (ssr0_b - sb) / sb
                    wb > swald && (swald = wb)
                end
                slm >= sup_lm && (ex_lm += 1)
                swald >= sup_wald && (ex_wald += 1)
            end
            return (sup_lm=sup_lm, sup_wald=sup_wald, gamma_sup=gamma_sup,
                    pval_lm=ex_lm / n_boot, pval_wald=ex_wald / n_boot, n_grid=count(valid))
        end

        rng = Xoshiro(108102)
        n, k = 90, 3
        X_base = hcat(ones(n), randn(rng, n, k - 1))
        q_cont = randn(rng, n)
        eps = 0.5 .* randn(rng, n)
        y_switch = [q_cont[t] <= 0.1 ?
            (0.5 + 0.8 * X_base[t, 2] - 0.3 * X_base[t, 3] + eps[t]) :
            (-0.4 - 0.5 * X_base[t, 2] + 0.7 * X_base[t, 3] + eps[t]) for t in 1:n]
        q_tied = round.(q_cont; digits=1)   # repeated ties in threshold variable
        y_offset = y_switch .+ 1.0e6        # large constant offset tests cancellation safety

        for (y_case, q_case, tol_s) in ((y_switch, q_cont, 1e-9),
                                        (y_switch, q_tied, 1e-9),
                                        (y_offset, q_cont, 1e-6))
            grid = _MEM_PERF._threshold_grid(q_case, 0.15)
            ssrs_fast = _MEM_PERF._grid_split_ssrs(y_case, X_base, q_case, grid; min_obs=k + 1)
            for (gi, g) in enumerate(grid)
                s_ref, _, ok = _MEM_PERF._split_ssr(y_case, X_base, q_case, g; min_obs=k + 1)
                if ok
                    @test isapprox(ssrs_fast[gi], s_ref; rtol=tol_s, atol=tol_s)
                else
                    @test isinf(ssrs_fast[gi])
                end
            end

            ref = _naive_hansen_linearity(y_case, X_base, q_case; trim=0.15, n_boot=60, seed=4242)
            fast = test_hansen_linearity(y_case, X_base, q_case; trim=0.15, n_boot=60, seed=4242)
            @test isapprox(fast.sup_lm, ref.sup_lm; rtol=tol_s, atol=tol_s)
            @test isapprox(fast.sup_wald, ref.sup_wald; rtol=tol_s, atol=tol_s)
            @test fast.gamma_sup == ref.gamma_sup
            @test fast.n_grid == ref.n_grid
            @test fast.pvalue_lm == ref.pval_lm
            @test fast.pvalue_wald == ref.pval_wald
        end

        # _hansen2000_ci with reused ssr_grid matches standalone call (het=false & het=true)
        m = estimate_threshold(y_switch, X_base, q_cont; linearity=false, conf_level=0.95)
        grid = _MEM_PERF._threshold_grid(q_cont, 0.15)
        ssrs = _MEM_PERF._grid_split_ssrs(y_switch, X_base, q_cont, grid; min_obs=k + 1)
        for het_flag in (false, true)
            ci_reused = _MEM_PERF._hansen2000_ci(
                y_switch, X_base, q_cont, grid, m.gamma, m.ssr,
                m.beta1, m.beta2, m.residuals; level=0.95, het=het_flag, ssr_grid=ssrs)
            ci_fresh = _MEM_PERF._hansen2000_ci(
                y_switch, X_base, q_cont, grid, m.gamma, m.ssr,
                m.beta1, m.beta2, m.residuals; level=0.95, het=het_flag)
            @test ci_reused == ci_fresh
        end

        # Seed reproducibility across calls
        lt1 = test_hansen_linearity(y_switch, X_base, q_cont; n_boot=150, seed=777)
        lt2 = test_hansen_linearity(y_switch, X_base, q_cont; n_boot=150, seed=777)
        @test lt1.sup_lm == lt2.sup_lm
        @test lt1.sup_wald == lt2.sup_wald
        @test lt1.pvalue_lm == lt2.pvalue_lm
        @test lt1.pvalue_wald == lt2.pvalue_wald
    end

end
