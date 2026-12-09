# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using LinearAlgebra
using MacroEconometricModels
using Random
using Statistics
using Test

const _MEM_OPT = MacroEconometricModels

@testset "Math Solvers, RI Primitives & ParameterTransform" begin

    # =========================================================================
    # 1. src/math/optimize.jl — unconstrained, box-constrained, 1D minimizers
    # =========================================================================
    @testset "optimize.jl — _minimize_unconstrained, _minimize_box, _minimize_1d" begin
        @test_throws ArgumentError _MEM_OPT._resolve_optimizer(:not_an_optimizer)

        for T in (Float64, Float32)
            tol_x = T === Float64 ? 1e-5 : 1e-2

            # Rosenbrock-like smooth quadratic with cross-term
            f_quad(x) = (x[1] - T(1.5))^2 + T(2) * (x[2] + T(0.5))^2 + T(0.5) * (x[1] - T(1.5)) * (x[2] + T(0.5))
            function g_quad!(G, x)
                G[1] = T(2) * (x[1] - T(1.5)) + T(0.5) * (x[2] + T(0.5))
                G[2] = T(4) * (x[2] + T(0.5)) + T(0.5) * (x[1] - T(1.5))
            end
            function fg_quad!(Fv, G, x)
                G !== nothing && g_quad!(G, x)
                return Fv === nothing ? nothing : f_quad(x)
            end

            # :lbfgs (default AD :auto), :bfgs, :nelder_mead
            r_lbfgs = _MEM_OPT._minimize_unconstrained(f_quad, T[0.0, 0.0]; method=:lbfgs, m=5)
            @test r_lbfgs isa _MEM_OPT._OptResult{T}
            @test r_lbfgs.converged
            @test isapprox(r_lbfgs.minimizer, T[1.5, -0.5]; atol=tol_x)
            @test isapprox(r_lbfgs.minimum, zero(T); atol=tol_x)

            r_bfgs = _MEM_OPT._minimize_unconstrained(f_quad, T[0.0, 0.0]; method=:bfgs, ad=:forward)
            @test r_bfgs isa _MEM_OPT._OptResult{T}
            @test r_bfgs.converged
            @test isapprox(r_bfgs.minimizer, T[1.5, -0.5]; atol=tol_x)

            r_nm = _MEM_OPT._minimize_unconstrained(f_quad, T[0.0, 0.0]; method=:nelder_mead)
            @test r_nm isa _MEM_OPT._OptResult{T}
            @test r_nm.converged
            @test isapprox(r_nm.minimizer, T[1.5, -0.5]; atol=T(2e-2))

            # Explicit grad! and fg! callbacks
            r_grad = _MEM_OPT._minimize_unconstrained(f_quad, T[0.0, 0.0]; method=:lbfgs, grad! = g_quad!)
            @test r_grad.converged
            @test isapprox(r_grad.minimizer, T[1.5, -0.5]; atol=tol_x)

            r_fg = _MEM_OPT._minimize_unconstrained(f_quad, T[0.0, 0.0]; method=:bfgs, fg! = fg_quad!)
            @test r_fg.converged
            @test isapprox(r_fg.minimizer, T[1.5, -0.5]; atol=tol_x)

            # Non-Dual-compatible objective falls back gracefully under ad=:auto
            f_nodual(x) = (Float64(x[1]) - 1.25)^2 + (Float64(x[2]) + 0.75)^2
            r_fd = _MEM_OPT._minimize_unconstrained(f_nodual, T[0.0, 0.0]; method=:lbfgs, ad=:auto)
            @test r_fd isa _MEM_OPT._OptResult{T}
            @test isapprox(r_fd.minimizer, T[1.25, -0.75]; atol=T(1e-2))

            # Box-constrained minimization: active upper bound on x[1], active lower bound on x[2]
            lo = T[-2.0, 0.0]
            hi = T[1.0, 2.0]
            x0_box = T[0.2, 0.5]
            f_box(x) = (x[1] - T(2.0))^2 + (x[2] + T(1.0))^2
            for meth in (:lbfgsb, :fminbox_lbfgs, :fminbox_nm)
                rb = _MEM_OPT._minimize_box(f_box, lo, hi, x0_box; method=meth)
                @test rb isa _MEM_OPT._OptResult{T}
                @test rb.converged
                @test isapprox(rb.minimizer, T[1.0, 0.0]; atol=T(2e-2))
                @test all(rb.minimizer .>= lo .- T(1e-5))
                @test all(rb.minimizer .<= hi .+ T(1e-5))
            end

            # 1D bounded scalar minimizer (Brent)
            r1 = _MEM_OPT._minimize_1d(x -> (x - T(0.35))^2 + T(1.2), T(-1.0), T(2.0))
            @test r1 isa _MEM_OPT._Opt1DResult{T}
            @test r1.converged
            @test isapprox(r1.minimizer, T(0.35); atol=tol_x)
            @test isapprox(r1.minimum, T(1.2); atol=tol_x)
        end
    end

    # =========================================================================
    # 2. src/math/nonlinear_solve.jl — _solve_nonlinear_dogleg
    # =========================================================================
    @testset "nonlinear_solve.jl — _solve_nonlinear_dogleg" begin
        function f_sys!(F, x)
            F[1] = x[1]^2 + x[2] - 2
            F[2] = x[1] + x[2]^2 - 2
        end
        function j_sys!(J, x)
            J[1, 1] = 2 * x[1]; J[1, 2] = one(x[1])
            J[2, 1] = one(x[1]); J[2, 2] = 2 * x[2]
        end

        for T in (Float64, Float32)
            tol_u = T === Float64 ? 1e-7 : 1e-3

            # FD Jacobian and analytic Jacobian
            r_fd = _MEM_OPT._solve_nonlinear_dogleg(f_sys!, T[2.5, 0.5])
            @test r_fd isa _MEM_OPT.NonlinearSolveResult{T}
            @test r_fd.converged && r_fd.retcode === :Success
            @test isapprox(r_fd.u, T[1.0, 1.0]; atol=tol_u)
            @test r_fd.resnorm <= default_abstol(T)

            r_jac = _MEM_OPT._solve_nonlinear_dogleg(f_sys!, T[2.5, 0.5]; jac! = j_sys!)
            @test r_jac.converged && r_jac.retcode === :Success
            @test isapprox(r_jac.u, T[1.0, 1.0]; atol=tol_u)

            # Empty system (n == 0) and already-converged starting point
            r_empty = _MEM_OPT._solve_nonlinear_dogleg(f_sys!, T[])
            @test r_empty.converged && r_empty.iterations == 0 && r_empty.retcode === :Success
            r_done = _MEM_OPT._solve_nonlinear_dogleg(f_sys!, T[1.0, 1.0])
            @test r_done.converged && r_done.iterations == 0 && r_done.retcode === :Success

            # Domain-restricted CRRA-style equation: sqrt(x) - 2 = 0 (throws DomainError for x < 0)
            function f_dom!(F, x)
                F[1] = sqrt(x[1]) - T(2.0)
            end
            r_dom = _MEM_OPT._solve_nonlinear_dogleg(f_dom!, T[0.05])
            @test r_dom.converged
            @test isapprox(r_dom.u[1], T(4.0); atol=tol_u)

            # Infeasible initial guess -> :DomainFailure
            r_fail = _MEM_OPT._solve_nonlinear_dogleg(f_dom!, T[-1.0])
            @test !r_fail.converged && r_fail.retcode === :DomainFailure

            # Singular Jacobian at x = [0, 0] exercises stacked LM QR fallback
            function f_sing!(F, x)
                F[1] = x[1]^2 + x[2] - T(1.0)
                F[2] = x[1]^2 - x[2] + T(1.0)
            end
            r_sing = _MEM_OPT._solve_nonlinear_dogleg(f_sing!, T[0.0, 0.0]; maxiters=200)
            @test r_sing isa _MEM_OPT.NonlinearSolveResult{T}
            @test r_sing.converged
            @test isapprox(r_sing.u, T[0.0, 1.0]; atol=T(1e-2))

            # Iteration cap
            r_cap = _MEM_OPT._solve_nonlinear_dogleg(f_sys!, T[5.0, -3.0]; maxiters=1)
            @test !r_cap.converged && r_cap.retcode === :MaxIters
        end
    end

    # =========================================================================
    # 3. src/math/ri_utils.jl — PSD, Brent root, Anderson, control DARE
    # =========================================================================
    @testset "ri_utils.jl — _project_psd, _psd_sqrt, _brent_root, _anderson_accelerate, _solve_control_dare" begin
        for T in (Float64, Float32)
            tol_v = T === Float64 ? 1e-9 : 1e-4

            # _project_psd (1x1 and 2x2)
            P1_pos, ok1 = _MEM_OPT._project_psd(fill(T(2.0), 1, 1))
            @test ok1 && P1_pos == fill(T(2.0), 1, 1)
            P1_neg, ok_neg = _MEM_OPT._project_psd(fill(T(-0.5), 1, 1))
            @test !ok_neg && P1_neg == zeros(T, 1, 1)

            M_pd = T[2.0 0.5; 0.5 1.5]
            Mp, ok_pd = _MEM_OPT._project_psd(M_pd)
            @test ok_pd && Mp ≈ M_pd

            M_indef = T[1.0 0.0; 0.0 -0.25]
            M_proj, ok_indef = _MEM_OPT._project_psd(M_indef)
            @test !ok_indef
            @test M_proj isa Matrix{T}
            @test minimum(eigvals(Symmetric(M_proj))) >= -eps(T)
            @test M_proj ≈ T[1.0 0.0; 0.0 0.0] atol=tol_v

            # _psd_sqrt
            L1 = _MEM_OPT._psd_sqrt(T, fill(T(4.0), 1, 1))
            @test L1 isa Matrix{T} && L1[1, 1] ≈ T(2.0)
            L2 = _MEM_OPT._psd_sqrt(T, T[1.0 0.5; 0.5 1.0])
            @test L2 isa Matrix{T}
            @test L2 * L2' ≈ T[1.0 0.5; 0.5 1.0] atol=tol_v
            @test_throws DimensionMismatch _MEM_OPT._psd_sqrt(T, ones(T, 2, 3))
            @test_throws ArgumentError _MEM_OPT._psd_sqrt(T, T[1.0 0.0; 0.0 -1.0])
            @test_throws ArgumentError _MEM_OPT._psd_sqrt(T, fill(T(-1.0), 1, 1))

            # _brent_root & _bracket_decreasing_root
            f_root(x) = cos(x) - x
            rt, frt, evals = _MEM_OPT._brent_root(
                f_root, zero(T), one(T), f_root(zero(T)), f_root(one(T)); tol=T(1e-6))
            @test rt isa T && abs(frt) < T(1e-5) && evals > 0
            @test isapprox(rt, T(0.7390851332); atol=T(1e-5))
            # Endpoint exact root short-circuit
            rt0, frt0, ev0 = _MEM_OPT._brent_root(x -> x - T(1.0), T(1.0), T(2.0), zero(T), one(T); tol=T(1e-6))
            @test rt0 == T(1.0) && frt0 == zero(T) && ev0 == 0
            @test_throws ArgumentError _MEM_OPT._brent_root(x -> x^2 + one(T), zero(T), one(T), one(T), T(2.0); tol=T(1e-6))

            # Monotone decreasing root bracketing (above root, below root, warm, known hi)
            f_dec(x) = inv(x) - T(0.5)  # root at x = 2
            xlo, xhi, flo, fhi = _MEM_OPT._bracket_decreasing_root(f_dec, T(0.5))
            @test xlo < T(2.0) < xhi && flo >= zero(T) && fhi <= zero(T)
            xlo2, xhi2, flo2, fhi2 = _MEM_OPT._bracket_decreasing_root(f_dec, T(10.0); warm=true)
            @test xlo2 < T(2.0) < xhi2 && flo2 >= zero(T) && fhi2 <= zero(T)
            xlo3, xhi3, flo3, fhi3 = _MEM_OPT._bracket_decreasing_root(
                f_dec, T(4.0); x_hi_known=T(5.0), f_hi_known=f_dec(T(5.0)))
            @test xlo3 <= T(2.0) <= xhi3 && flo3 >= zero(T) && fhi3 <= zero(T)

            # _anderson_accelerate on linear contraction g(x) = 0.7 * x + [0.3, -0.6] -> x* = [1, -2]
            g_fp(x) = T(0.7) .* x .+ T[0.3, -0.6]
            hist = Vector{Vector{T}}()
            resids = Vector{Vector{T}}()
            x_cur = T[0.0, 0.0]
            for _ in 1:6
                r_cur = g_fp(x_cur) .- x_cur
                push!(hist, copy(x_cur))
                push!(resids, r_cur)
                x_cur = _MEM_OPT._anderson_accelerate(hist, resids, 3)
            end
            @test x_cur isa Vector{T}
            @test isapprox(x_cur, T[1.0, -2.0]; atol=T(1e-4))
            # Degenerate identical residuals path (m_eff == 2, dr == 0)
            x_deg = _MEM_OPT._anderson_accelerate([T[1.0], T[1.0]], [T[0.1], T[0.1]], 2)
            @test x_deg ≈ T[1.1]

            # _solve_control_dare (discounted 2-state LQR)
            A_c = T[0.9 0.2; 0.0 0.8]
            Bu_c = reshape(T[0.0, 1.0], 2, 1)
            Qx_c = T[1.0 0.0; 0.0 0.5]
            Nxu_c = zeros(T, 2, 1)
            Ru_c = fill(T(0.5), 1, 1)
            beta_c = T(0.95)
            P_c, F_c, Meff_c = _MEM_OPT._solve_control_dare(A_c, Bu_c, Qx_c, Nxu_c, Ru_c, beta_c)
            @test eltype(P_c) === T && eltype(F_c) === T && eltype(Meff_c) === T
            @test minimum(eigvals(Symmetric(P_c))) >= -T(1e-5)
            @test maximum(abs, eigvals(A_c + Bu_c * F_c)) < one(T)
            @test Meff_c ≈ Ru_c + beta_c * Bu_c' * P_c * Bu_c atol=tol_v
            # Verify Riccati equation residual
            rhs_c = Qx_c + beta_c * A_c' * P_c * A_c -
                    (Nxu_c + beta_c * A_c' * P_c * Bu_c) * (Meff_c \ (Nxu_c' + beta_c * Bu_c' * P_c * A_c))
            @test P_c ≈ rhs_c atol=T(1e-4)

            # Exact zero-cost tracking shortcut: Q_x = N R^{-1} N', stable A - B R^{-1} N' -> P = 0
            A_tr = fill(T(0.5), 1, 1); Bu_tr = fill(T(0.2), 1, 1)
            Ru_tr = fill(T(1.0), 1, 1); N_tr = fill(T(1.0), 1, 1); Q_tr = fill(T(1.0), 1, 1)
            P_tr, F_tr, M_tr = _MEM_OPT._solve_control_dare(A_tr, Bu_tr, Q_tr, N_tr, Ru_tr, T(0.9))
            @test P_tr == zeros(T, 1, 1)
            @test F_tr ≈ fill(T(-1.0), 1, 1)
            @test M_tr == Ru_tr
        end

        # Unstabilizable system throws ArgumentError
        @test_throws ArgumentError _MEM_OPT._solve_control_dare(
            [1.5 0.0; 0.0 0.5], reshape([0.0, 1.0], 2, 1),
            Matrix{Float64}(I, 2, 2), zeros(2, 1), fill(1.0, 1, 1), 0.99)
    end

    # =========================================================================
    # 4. ParameterTransform coverage (src/gmm/transforms.jl)
    # =========================================================================
    @testset "ParameterTransform coverage" begin

        @testset "Lower-only bound (a, Inf) with a != 0" begin
            pt = ParameterTransform([2.0], [Inf])
            theta = [5.0]
            phi = to_unconstrained(pt, theta)
            @test phi[1] ≈ log(5.0 - 2.0)  # log(theta - a)
            theta_back = to_constrained(pt, phi)
            @test theta_back[1] ≈ 5.0 atol=1e-12  # round-trip

            # Jacobian for (a, Inf) branch: d(a + exp(phi))/dphi = exp(phi)
            J = transform_jacobian(pt, phi)
            @test J[1, 1] ≈ exp(phi[1]) atol=1e-10
            @test J[1, 1] > 0.0

            # Verify constrained value respects lower bound
            @test to_constrained(pt, [-10.0])[1] > 2.0
            @test to_constrained(pt, [0.0])[1] ≈ 2.0 + 1.0  # a + exp(0) = a + 1
        end

        @testset "Upper-only bound (-Inf, b) with b != 0" begin
            pt = ParameterTransform([-Inf], [3.0])
            theta = [1.0]
            phi = to_unconstrained(pt, theta)
            @test phi[1] ≈ log(3.0 - 1.0)  # log(b - theta)
            theta_back = to_constrained(pt, phi)
            @test theta_back[1] ≈ 1.0 atol=1e-12  # round-trip

            # Jacobian for (-Inf, b) branch: d(b - exp(phi))/dphi = -exp(phi)
            J = transform_jacobian(pt, phi)
            @test J[1, 1] ≈ -exp(phi[1]) atol=1e-10
            @test J[1, 1] < 0.0

            # Verify constrained value respects upper bound
            @test to_constrained(pt, [10.0])[1] < 3.0
            @test to_constrained(pt, [0.0])[1] ≈ 3.0 - 1.0  # b - exp(0) = b - 1
        end

        @testset "Mixed bound types in a single transform" begin
            # Combines ALL branch types in one ParameterTransform:
            # 1: (-Inf, Inf) identity
            # 2: (0, Inf) exp/log
            # 3: (-Inf, 0) -exp
            # 4: (2, Inf) shifted exp
            # 5: (-Inf, 5) shifted negative exp
            # 6: (0, 1) logistic
            pt = ParameterTransform(
                [-Inf, 0.0, -Inf, 2.0, -Inf, 0.0],
                [ Inf, Inf,  0.0, Inf,  5.0, 1.0]
            )
            theta = [3.5, 2.0, -1.5, 4.0, 2.0, 0.7]
            phi = to_unconstrained(pt, theta)
            theta_back = to_constrained(pt, phi)
            @test theta_back ≈ theta atol=1e-10

            # Jacobian should be diagonal
            J = transform_jacobian(pt, phi)
            for i in 1:6, j in 1:6
                if i != j
                    @test J[i, j] == 0.0
                end
            end
            @test J[1, 1] == 1.0
            @test J[2, 2] ≈ exp(phi[2]) atol=1e-10
            @test J[3, 3] ≈ -exp(phi[3]) atol=1e-10
            @test J[4, 4] ≈ exp(phi[4]) atol=1e-10
            @test J[5, 5] ≈ -exp(phi[5]) atol=1e-10
            e = exp(-phi[6])
            @test J[6, 6] ≈ (1.0 - 0.0) * e / (1.0 + e)^2 atol=1e-10
        end

        @testset "ParameterTransform construction from integers" begin
            pt = ParameterTransform([0, -1], [1, 1])
            @test pt isa ParameterTransform{Float64}
            @test pt.lower == [0.0, -1.0]
            @test pt.upper == [1.0, 1.0]
        end

        @testset "ParameterTransform validation errors" begin
            @test_throws DimensionMismatch ParameterTransform([0.0, 1.0], [1.0])
            @test_throws ArgumentError ParameterTransform([2.0], [1.0])
        end

        @testset "Negative lower-only bound" begin
            pt = ParameterTransform([-3.0], [Inf])
            theta = [0.5]
            phi = to_unconstrained(pt, theta)
            @test phi[1] ≈ log(0.5 - (-3.0))
            @test to_constrained(pt, phi)[1] ≈ 0.5 atol=1e-12
        end

        @testset "Negative upper-only bound" begin
            pt = ParameterTransform([-Inf], [-2.0])
            theta = [-5.0]
            phi = to_unconstrained(pt, theta)
            @test phi[1] ≈ log(-2.0 - (-5.0))
            @test to_constrained(pt, phi)[1] ≈ -5.0 atol=1e-12
        end

        @testset "Float32 parameter transform" begin
            pt = ParameterTransform(Float32[0.0], Float32[1.0])
            @test pt isa ParameterTransform{Float32}
            theta = Float32[0.5]
            phi = to_unconstrained(pt, theta)
            @test eltype(phi) == Float32
            J = transform_jacobian(pt, phi)
            @test eltype(J) == Float32
        end
    end
end
