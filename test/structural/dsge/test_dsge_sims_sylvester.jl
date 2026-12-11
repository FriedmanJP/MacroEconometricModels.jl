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

@testset "DSGE Sims (2002) Rank Test, AD Tensors & Sylvester/Lyapunov Solvers" begin

@testset "Sims (2002) existence/uniqueness rank test (#366, T267)" begin
    M = MacroEconometricModels

    # The Blanchard-Kahn root count, reproduced verbatim from the pre-T267 implementation, so
    # the knife-edge tests below DEMONSTRATE the disagreement rather than merely asserting it.
    function bk_count_eu(Gamma0, Gamma1, Psi, Pi; div=1.0 + 1e-8)
        n = size(Gamma0, 1)
        F = schur(complex(Gamma0), complex(Gamma1))
        gev = [abs(F.S[i, i]) > eps(Float64) ? abs(F.T[i, i] / F.S[i, i]) : Inf for i in 1:n]
        sel = BitVector(gev .< div)
        Fo = ordschur(F, sel)
        nstab = count(sel); nunstab = n - nstab; Qp = Fo.Q'
        ev = [abs(Fo.S[i, i]) > eps(Float64) ? Fo.T[i, i] / Fo.S[i, i] : complex(Inf) for i in 1:n]
        eu = [0, 0]; n_fwd = size(Pi, 2)
        if n_fwd > 0 && nunstab > 0
            Q2Pi = Qp[nstab+1:n, :] * complex(Pi)
            Q2Psi = Qp[nstab+1:n, :] * complex(Psi)
            sv = svd(Q2Pi)
            rank_Q2Pi = count(s -> s > eps(Float64) * 1e6 * maximum(sv.S), sv.S)
            consistent = maximum(abs.(Q2Psi - Q2Pi * pinv(Q2Pi) * Q2Psi)) < 1e-8
            (consistent || rank_Q2Pi >= nunstab) && (eu[1] = 1)
            nfu = count(i -> !isinf(abs(ev[i])) && abs(ev[i]) >= div, 1:n)
            (nfu == n_fwd || (consistent && nfu <= n_fwd)) && (eu[2] = 1)
        elseif nunstab == 0
            eu = [1, 1]
        end
        return eu
    end
    sims_eu(G0, G1, Psi, Pi) = M.gensys(G0, G1, zeros(size(G0, 1)), Psi, Pi).eu

    # Textbook 3-equation New Keynesian model, written directly in Jacobian form.
    function nk_jacobians(phi_pi; beta=0.99, kappa=0.3)
        f0 = zeros(3, 3); fl = zeros(3, 3); f1 = zeros(3, 3); fe = zeros(3, 1)
        f0[1, 1] = 1.0; f0[1, 3] = 1.0; fl[1, 1] = -1.0; fl[1, 2] = -1.0   # IS
        f0[2, 2] = -1.0; f0[2, 1] = kappa; fl[2, 2] = beta                  # Phillips
        f0[3, 3] = -1.0; f0[3, 2] = phi_pi; fe[3, 1] = 1.0                  # Taylor rule
        return (f0, f1, fl, fe)
    end

    @testset "Taylor principle: determinate iff phi_pi > 1" begin
        for phi in (0.0, 0.5, 0.9, 1.01, 1.5, 3.0)
            r = M._solve_qz_quadratic(nk_jacobians(phi)...)
            @test r.eu == (phi > 1 ? [1, 1] : [1, 0])
            @test r.sims.n_expect == 2          # only pi and x carry leads; i does not
        end
        # The mechanism, not just the verdict: below the Taylor principle one expectational
        # error is left unconstrained by the unstable block.
        @test M._solve_qz_quadratic(nk_jacobians(0.5)...).sims.n_loose == 1
        @test M._solve_qz_quadratic(nk_jacobians(1.5)...).sims.n_loose == 0
    end

    @testset "pure forward model: determinate iff |a| < 1" begin
        # y_t = a·E_t[y_{t+1}] + e_t. Roots of -a·mu^2 + mu = 0 are 0 and 1/a, so the forward
        # root is stable exactly when |a| > 1 — and a stable forward root IS indeterminacy.
        for a in (0.5, 0.9, 1.5, 3.0)
            r = M._solve_qz_quadratic(reshape([1.0], 1, 1), reshape([0.0], 1, 1),
                                      reshape([-a], 1, 1), reshape([1.0], 1, 1))
            @test r.eu == (abs(a) < 1 ? [1, 1] : [1, 0])
        end
    end

    @testset "backward-looking model and existence failure" begin
        for rho in (0.5, 0.95)
            r = M._solve_qz_quadratic(reshape([1.0], 1, 1), reshape([-rho], 1, 1),
                                      reshape([0.0], 1, 1), reshape([-1.0], 1, 1))
            @test r.eu == [1, 1]
            @test r.sims.n_expect == 0          # no leads ⇒ no expectational errors at all
            @test r.G[1, 1] ≈ rho rtol = 1e-10
        end
        # Explosive and purely backward: the shock drives the unstable block and there is no
        # expectational error to absorb it, so no bounded solution exists.
        r = M._solve_qz_quadratic(reshape([1.0], 1, 1), reshape([-1.5], 1, 1),
                                  reshape([0.0], 1, 1), reshape([-1.0], 1, 1))
        @test r.eu[1] == 0
        @test r.sims.existence_residual ≈ 1.0 rtol = 1e-10   # Q2·Psi entirely outside the span
    end

    @testset "knife edge: root count claims uniqueness that does not hold" begin
        # s1_t = 0.5·s1_{t-1} + Psi1·e + eta2   (stable block)
        # s2_t = 2.0·s2_{t-1} + Psi2·e + eta1   (unstable block)
        # Killing the unstable block pins eta1. eta2 is untouched by it yet moves s1 — a
        # sunspot. The root count sees one unstable root and two error columns and calls it
        # determinate; Sims's row-span condition catches the free direction.
        G0 = Matrix{Float64}(I, 2, 2); G1 = [0.5 0.0; 0.0 2.0]
        Pi = [0.0 1.0; 1.0 0.0]; Psi = reshape([1.0, 1.0], 2, 1)
        @test bk_count_eu(G0, G1, Psi, Pi) == [1, 1]      # the OLD verdict — wrong
        @test sims_eu(G0, G1, Psi, Pi) == [1, 0]          # the NEW verdict — correct
        s = M._sims_rank_eu(ordschur(schur(complex(G0), complex(G1)),
                                     BitVector([true, false])).Q', 1, complex(Psi), complex(Pi))
        @test s.n_loose == 1 && s.rank_Q2Pi == 1 && s.rank_Q1Pi == 1

        # Pi loads only on the stable row, Psi only on the unstable row: nothing can absorb the
        # shock. The old rule returned the incoherent [0,1] — "unique" but non-existent.
        Pi2 = reshape([1.0, 0.0], 2, 1); Psi2 = reshape([0.0, 1.0], 2, 1)
        @test bk_count_eu(G0, G1, Psi2, Pi2) == [0, 1]
        @test sims_eu(G0, G1, Psi2, Pi2) == [0, 0]
    end

    @testset "span condition is weaker than Sims's own full-row-rank test" begin
        # gensys.m tests rank(Q2·Pi) >= nunstab, which is sufficient but NOT necessary: with a
        # rank-deficient Q2·Pi a solution still exists whenever Q2·Psi lands inside the span.
        G0 = Matrix{Float64}(I, 3, 3); G1 = [0.5 0 0; 0 2.0 0; 0 0 3.0]
        Qp = ordschur(schur(complex(G0), complex(G1)), BitVector([true, false, false])).Q'
        Pi = reshape([0.0, 1.0, 1.0], 3, 1)
        inside = M._sims_rank_eu(Qp, 1, complex(reshape([0.0, 2.0, 2.0], 3, 1)), complex(Pi))
        @test inside.rank_Q2Pi == 1 && !inside.full_row_rank    # gensys.m would say "no"
        @test inside.eu[1] == 1                                  # the span condition says "yes"
        @test inside.existence_residual < 1e-12
        outside = M._sims_rank_eu(Qp, 1, complex(reshape([0.0, 1.0, -1.0], 3, 1)), complex(Pi))
        @test outside.eu[1] == 0
        @test outside.existence_residual > 0.1
    end

    @testset "agrees with the root count on generic models" begin
        # The count is a theorem under a rank condition; where the rank condition holds — i.e.
        # essentially always for randomly drawn systems — the two verdicts must coincide.
        rng = Random.Xoshiro(267)
        agree = 0; total = 0
        for _ in 1:300
            n = rand(rng, 1:4)
            f0 = Matrix{Float64}(I, n, n) .+ 0.3 .* randn(rng, n, n)
            r = try
                M._solve_qz_quadratic(f0, 0.3 .* randn(rng, n, n),
                                      0.3 .* randn(rng, n, n), randn(rng, n, 1))
            catch
                continue
            end
            total += 1
            agree += (r.eu == r.eu_count)
        end
        @test total > 250
        @test agree == total
    end

    @testset "scale-relative tolerances" begin
        # Rescaling equations by a diagonal matrix leaves the model unchanged, so the verdict
        # must not move. An absolute rank cutoff would fail this.
        for s in (1e-6, 1.0, 1e6)
            f0, f1, fl, fe = nk_jacobians(1.5)
            D = Diagonal([s, 1.0, 1 / s])
            @test M._solve_qz_quadratic(D * f0, D * f1, D * fl, D * fe).eu == [1, 1]
            f0i, f1i, fli, fei = nk_jacobians(0.5)
            @test M._solve_qz_quadratic(D * f0i, D * f1i, D * fli, D * fei).eu == [1, 0]
        end
        # _orth_basis cuts relative to the largest singular value, not an absolute floor.
        A = Diagonal([1.0, 1e-14]) * ones(2, 2)
        @test M._orth_basis(A, -1)[3] == 1
        @test M._orth_basis(1e-12 .* A, -1)[3] == 1          # same rank after uniform scaling
        @test M._orth_basis(Matrix(Diagonal([1.0, 0.5])), -1)[3] == 2
        @test M._orth_basis(zeros(0, 3), -1)[3] == 0
        # the returned bases really are orthonormal spans of the column/row spaces
        U, V, r = M._orth_basis([1.0 2.0; 2.0 4.0; 0.0 0.0], -1)
        @test r == 1                                          # rank-1 by construction
        @test U' * U ≈ Matrix{Float64}(I, 1, 1) atol = 1e-12
        @test V' * V ≈ Matrix{Float64}(I, 1, 1) atol = 1e-12
    end

    @testset "augmented Sims form matches the quadratic" begin
        f0, f1, fl, fe = nk_jacobians(1.5)
        G0, G1, Psi, Pi, fwd = M._sims_augmented_system(f0, f1, fl, fe)
        @test fwd == [1, 2]                       # only x and pi appear with a lead
        @test size(Pi, 2) == 2 && size(G0, 1) == 5
        # det(Gamma1 - mu*Gamma0) has the same finite roots as det(f_lead*mu^2 + f0*mu + f1)
        quad_roots = sort(filter(isfinite, abs.(
            M._solve_qz_quadratic(f0, f1, fl, fe).eigenvalues)))
        aug = eigvals(complex(G1), complex(G0))
        aug_roots = sort(filter(isfinite, abs.(aug)))
        @test length(aug_roots) >= 3
        for r in aug_roots
            @test minimum(abs.(quad_roots .- r)) < 1e-8
        end
        # a variable with no lead contributes no expectational error
        fl_none = zeros(3, 3)
        @test size(M._sims_augmented_system(f0, f1, fl_none, fe)[4], 2) == 0
    end

    @testset "defective double unit root resolves consistently" begin
        # det(f_lead·mu^2 + f0·mu + f1) = mu·(mu-1)^2 — a double root sitting exactly ON the
        # unit circle. The companion QZ splits such a root by about sqrt(eps) ~ 1e-8, which
        # straddles the default div = 1 + 1e-8 and makes the ROOT COUNT report a spurious
        # `n_stable == n`. The verdict must not depend on that accident.
        f0 = [0.5 1.0; 1.0 1.0]; f1 = [-0.5 0.0; -1.5 0.0]
        fl = [0.0 -1.0; 0.0 0.0]; fe = reshape([-0.01, -0.01], 2, 1)
        @test det(fl .* 1.0^2 .+ f0 .* 1.0 .+ f1) ≈ 0 atol = 1e-14   # mu = 1 is a root
        @test det(fl .* 0.0 .+ f1) ≈ 0 atol = 1e-14                   # mu = 0 is a root
        @test det(fl .* 4.0 .+ f0 .* 2.0 .+ f1) ≈ 2.0 rtol = 1e-12    # ... and only those

        # Not determinate on EITHER side of the knife edge.
        @test M._solve_qz_quadratic(f0, f1, fl, fe; div=0.99, cluster_tol=1e-12).eu == [0, 0]
        @test M._solve_qz_quadratic(f0, f1, fl, fe; div=1.01, cluster_tol=1e-12).eu == [1, 0]
        # ... and so also at the default div (under the single real QZ on the Sims pencil,
        # the conjugate-split double unit root is no longer split across div, so eu_count
        # agrees with Sims's rank verdict [1, 0]).
        r = M._solve_qz_quadratic(f0, f1, fl, fe; cluster_tol=1e-12)
        @test r.eu == [1, 0]
        @test r.eu_count == [1, 0]
        @test r.sims.n_loose == 1               # eta is unconstrained: a sunspot
    end

    @testset "div is honored by the rank test" begin
        # y_t = 0.9·y_{t-1}: determinate at the default div, no stable solution once div < 0.9.
        args = (reshape([1.0], 1, 1), reshape([-0.9], 1, 1),
                reshape([0.0], 1, 1), reshape([-1.0], 1, 1))
        @test M._solve_qz_quadratic(args...).eu == [1, 1]
        @test M._solve_qz_quadratic(args...; div=0.5).eu == [0, 0]
    end

    @testset "solve() forwards div and rank_rtol to the rank test" begin
        spec = @model DSGEMod41 begin
            @parameters ρ = 0.9 σ = 1.0
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        @test solve(spec; method=:gensys).eu == [1, 1]
        @test solve(spec; method=:gensys, div=0.5).eu == [0, 0]
        @test solve(spec; method=:gensys, rank_rtol=1e-6).eu == [1, 1]

        # rank_rtol reaches the rank test: an absurd tolerance accepts a span that the default
        # rejects. Asserted on the rank test itself, because `_solve_qz_quadratic` additionally
        # forces eu = [0,0] whenever n_stable < n — no stable solvent can be built at all then,
        # whatever the canonical form's rank conditions say — and that guard would mask this.
        explosive = (reshape([1.0], 1, 1), reshape([-1.5], 1, 1),
                     reshape([0.0], 1, 1), reshape([-1.0], 1, 1))
        @test M._sims_existence_uniqueness(explosive...; divhat=1.0 + 1e-8).eu[1] == 0
        @test M._sims_existence_uniqueness(explosive...; divhat=1.0 + 1e-8,
                                           rank_rtol=2.0).eu[1] == 1
        @test M._solve_qz_quadratic(explosive...; rank_rtol=2.0).eu == [0, 0]   # guard wins
    end
end

@testset "Exact AD derivative tensors (#212)" begin
    M = MacroEconometricModels
    # residual f = y_t - y_lag² - a·e  ⇒ ∂²f/∂y_lag² = -2 exactly; all other 2nd/3rd derivs 0
    spec = @model DSGEMod42 begin
        @parameters a = 1.0
        @variables y
        @shocks e
        @equations begin
            y[t] = y[t-1]^2 + a * e[t]
        end
    end
    spec_ss = compute_steady_state(spec)
    cspec = M._economy_to_compiled_spec(spec, spec_ss)
    y_ss = cspec.steady_state
    @test M._compute_hessian(cspec, y_ss, :lag, :lag)[1, 1, 1] ≈ -2.0 atol = 1e-10
    @test abs(M._compute_hessian(cspec, y_ss, :current, :current)[1, 1, 1]) < 1e-12
    @test abs(M._compute_hessian(cspec, y_ss, :current, :lag)[1, 1, 1]) < 1e-12
    @test abs(M._third_derivative(cspec, y_ss, :lag, :lag, :lag)[1, 1, 1, 1]) < 1e-10
    # symmetry of the full Hessian tensor in its last two axes
    Hfull = M._full_hessian(cspec, y_ss)
    @test Hfull ≈ permutedims(Hfull, (1, 3, 2)) atol = 1e-12
    # build-once path returns all 10 blocks, consistent with the single-block slice
    allH = M._compute_all_hessians(cspec, y_ss)
    @test length(allH) == 10
    @test allH[(:lag, :lag)] ≈ M._compute_hessian(cspec, y_ss, :lag, :lag)
end

@testset "GMRES Sylvester residual guard (#215)" begin
    M = MacroEconometricModels
    rng = Random.Xoshiro(215)
    n = 80
    nvd = 80                                   # total = 6400 > 5000 → matrix-free GMRES branch
    f_c = Matrix{Float64}(3.0I, n, n) .+ 0.02 .* randn(rng, n, n)   # diagonally dominant
    f_f = 0.02 .* randn(rng, n, n)
    Mkd = 0.02 .* randn(rng, n, n)
    RHS = randn(rng, n, nvd)
    # Default solve satisfies the Sylvester equation f_c·X + f_f·X·Mkd = -RHS
    X = M._solve_kronecker_sylvester(f_c, f_f, Mkd, RHS, n, nvd)
    @test norm(f_c * X + f_f * (X * Mkd) + RHS) / norm(RHS) < 1e-6
    # The GMRES path is a FALLBACK since [T266] — :auto now solves this directly and never
    # reaches GMRES, so the guard is exercised by forcing the path. An unreachable tolerance
    # must still warn rather than silently return the last iterate.
    @test_logs (:warn,) match_mode = :any M._solve_kronecker_sylvester(
        f_c, f_f, Mkd, RHS, n, nvd; sylvester_method=:gmres,
        gmres_max_outer=1, gmres_tol=1e-18)
    Xg = M._solve_kronecker_sylvester(f_c, f_f, Mkd, RHS, n, nvd; sylvester_method=:gmres)
    @test norm(f_c * Xg + f_f * (Xg * Mkd) + RHS) / norm(RHS) < 1e-6
    # rhs = 0 → zeros, not 0/0 = NaN (on both the default and the GMRES path)
    Z = M._solve_kronecker_sylvester(f_c, f_f, Mkd, zeros(n, nvd), n, nvd)
    @test all(iszero, Z)
    Zg = M._solve_kronecker_sylvester(f_c, f_f, Mkd, zeros(n, nvd), n, nvd;
                                      sylvester_method=:gmres)
    @test all(iszero, Zg)
end

@testset "Matrix-free Kronecker power (#225 part 1)" begin
    M = MacroEconometricModels
    rng = Random.Xoshiro(1225)

    # _kron_power reproduces Julia's left-associative kron exactly.
    A = randn(rng, 4, 4)
    @test M._kron_power(A, 1) == A
    @test M._kron_power(A, 2) == kron(A, A)
    @test M._kron_power(A, 3) == kron(kron(A, A), A)

    # _apply_kron_power(X, M, d) == X * kron(M,…,M) to fp tol, for orders 1–3, without ever
    # forming the nv^d × nv^d Kronecker operator.
    for (nv, nrow) in ((3, 5), (6, 7), (8, 4))
        Mm = 0.2 .* randn(rng, nv, nv)
        for d in 1:3
            X = randn(rng, nrow, nv^d)
            ref = X * M._kron_power(Mm, d)
            got = M._apply_kron_power(X, Mm, d)
            @test size(got) == (nrow, nv^d)
            @test got ≈ ref rtol = 1e-10
        end
    end

    # The order-aware Sylvester solve equals the general method with an explicit Kronecker
    # power on the dense (small) branch — bit-identical, since both build the same operator.
    n, nv = 4, 3
    nv2 = nv^2                                    # total = 36 ≤ 5000 → dense
    f_c = Matrix{Float64}(3.0I, n, n) .+ 0.05 .* randn(rng, n, n)
    f_f = 0.05 .* randn(rng, n, n)
    Mm = 0.2 .* randn(rng, nv, nv)
    RHS = randn(rng, n, nv2)
    X_gen = M._solve_kronecker_sylvester(f_c, f_f, kron(Mm, Mm), RHS, n, nv2)
    X_ord = M._solve_kronecker_sylvester(f_c, f_f, Mm, RHS, n, nv2, 2)
    @test X_ord ≈ X_gen rtol = 1e-12

    # Large system (total > 5000) exercises the matrix-free GMRES matvec on a Kronecker power.
    n2, nvL = 80, 9
    nvL2 = nvL^2                                  # total = 6480 > 5000 → GMRES
    f_cL = Matrix{Float64}(3.0I, n2, n2) .+ 0.02 .* randn(rng, n2, n2)
    f_fL = 0.02 .* randn(rng, n2, n2)
    MmL = 0.1 .* randn(rng, nvL, nvL)
    RHSL = randn(rng, n2, nvL2)
    X_ordL = M._solve_kronecker_sylvester(f_cL, f_fL, MmL, RHSL, n2, nvL2, 2)
    resid = f_cL * X_ordL + f_fL * (X_ordL * kron(MmL, MmL)) + RHSL
    @test norm(resid) / norm(RHSL) < 1e-6
end

@testset "Generalized-Schur Sylvester solver (#365, T266)" begin
    M = MacroEconometricModels
    rng = Random.Xoshiro(266)

    # Dense-Kronecker reference: [(I ⊗ A) + (C^{⊗d}' ⊗ B)] vec(X) = vec(D).
    function sylv_dense(A, B, C, D, d)
        nvd = size(C, 1)^d
        LHS = kron(Matrix{Float64}(I, nvd, nvd), A) + kron(M._kron_power(C, d)', B)
        return reshape(LHS \ vec(D), size(A, 1), nvd)
    end

    @testset "matches the dense Kronecker solve, orders 1-3" begin
        for (n, nv, d) in ((4, 3, 1), (4, 3, 2), (5, 3, 3), (6, 4, 2), (3, 5, 2), (7, 2, 3))
            A = Matrix{Float64}(3.0I, n, n) .+ 0.2 .* randn(rng, n, n)
            B = 0.3 .* randn(rng, n, n)
            C = 0.25 .* randn(rng, nv, nv)
            D = randn(rng, n, nv^d)
            X, info = M._kamenik_sylvester(A, B, C, D, d)
            @test info.ok
            @test info.residual < 1e-12
            @test X ≈ sylv_dense(A, B, C, D, d) rtol = 1e-9
        end
    end

    @testset "complex spectra in both factors" begin
        # Rotation blocks give purely complex eigenvalues — the 2×2 blocks that the REAL Schur
        # form of Kamenik (2005) has to special-case. The complex Schur form used here has no
        # 2×2 blocks at all, so this must be as accurate as the real-spectrum case above.
        rot(th, r) = r .* [cos(th) -sin(th); sin(th) cos(th)]
        C = [rot(0.7, 0.5) zeros(2, 2); zeros(2, 2) rot(1.3, 0.4)]
        B = [rot(0.9, 0.6) zeros(2, 2); zeros(2, 2) rot(2.1, 0.3)]
        A = Matrix{Float64}(I, 4, 4)
        @test all(!isreal, eigvals(C))       # the premise: no real eigenvalue anywhere
        @test all(!isreal, eigvals(B))
        for d in 1:3
            D = randn(rng, 4, 4^d)
            X, info = M._kamenik_sylvester(A, B, C, D, d)
            @test info.ok
            @test X ≈ sylv_dense(A, B, C, D, d) rtol = 1e-9
        end
    end

    @testset "singular A — the QZ pencil solves what A\\B cannot" begin
        # Kamenik's published algorithm forms A⁻¹B, so a singular A kills it outright. Working
        # on the (A, B) pencil instead keeps the solve exact even at rank(A) = 0, and f_c IS
        # singular for any model with a purely static or purely forward-looking equation.
        Bs = Matrix{Float64}(I, 3, 3)
        Cs = 0.3 .* Matrix{Float64}(I, 2, 2)
        for As in (Float64[1 0 0; 0 0 0; 0 0 0], zeros(3, 3), Float64[1 2 0; 2 4 0; 0 0 1])
            @test det(As) == 0                        # the premise
            for d in (1, 2)
                D = randn(rng, 3, 2^d)
                X, info = M._kamenik_sylvester(As, Bs, Cs, D, d)
                @test info.ok
                @test X ≈ sylv_dense(As, Bs, Cs, D, d) rtol = 1e-9
            end
        end
    end

    @testset "singular equation is reported, not returned" begin
        # A = I, B = μI, C = λI  ⇒  (1 + μλᵈ)·X = D, singular exactly at μ = -λ^{-d}.
        lam, d = 0.5, 2
        A = Matrix{Float64}(I, 3, 3)
        C = lam .* Matrix{Float64}(I, 2, 2)
        D = randn(rng, 3, 4)
        Xs, infos = M._kamenik_sylvester(A, (-1 / lam^d) .* Matrix{Float64}(I, 3, 3), C, D, d)
        @test Xs === nothing
        @test !infos.ok
        @test infos.reason == :near_singular
        # Just off the singularity it solves, and matches the closed form.
        mu = -0.5 / lam^d
        X2, info2 = M._kamenik_sylvester(A, mu .* Matrix{Float64}(I, 3, 3), C, D, d)
        @test info2.ok
        @test X2 ≈ D ./ (1 + mu * lam^d) rtol = 1e-12
        # A wholly singular pencil is reported rather than throwing.
        Xn, infon = M._kamenik_sylvester(zeros(2, 2), zeros(2, 2), C, randn(rng, 2, 4), 2)
        @test Xn === nothing && !infon.ok
    end

    @testset "all four _solve_kronecker_sylvester paths agree" begin
        n, nv, order = 4, 3, 2
        nvd = nv^order
        f_c = Matrix{Float64}(3.0I, n, n) .+ 0.05 .* randn(rng, n, n)
        f_f = 0.05 .* randn(rng, n, n)
        Mm = 0.2 .* randn(rng, nv, nv)
        RHS = randn(rng, n, nvd)
        ref = M._solve_kronecker_sylvester(f_c, f_f, Mm, RHS, n, nvd, order;
                                           sylvester_method=:dense)
        for meth in (:auto, :kamenik, :gmres)
            X = M._solve_kronecker_sylvester(f_c, f_f, Mm, RHS, n, nvd, order;
                                             sylvester_method=meth)
            @test X ≈ ref rtol = 1e-8
            @test norm(f_c * X + f_f * (X * kron(Mm, Mm)) + RHS) / norm(RHS) < 1e-8
        end
        @test_throws ArgumentError M._solve_kronecker_sylvester(
            f_c, f_f, Mm, RHS, n, nvd, order; sylvester_method=:bogus)

        # An unreachable acceptance tolerance forces the certify-or-fall-back branch on a
        # perfectly well-conditioned system: :auto must warn and hand off, :kamenik must warn
        # and keep its own answer, and BOTH must still return the right solution.
        Xa = @test_logs (:warn,) match_mode = :any M._solve_kronecker_sylvester(
            f_c, f_f, Mm, RHS, n, nvd, order; sylvester_method=:auto, sylvester_tol=1e-30)
        @test Xa ≈ ref rtol = 1e-8
        Xk = @test_logs (:warn,) match_mode = :any M._solve_kronecker_sylvester(
            f_c, f_f, Mm, RHS, n, nvd, order; sylvester_method=:kamenik, sylvester_tol=1e-30)
        @test Xk ≈ ref rtol = 1e-8
    end

    @testset "n > 50 where the dense form is infeasible" begin
        # n·nv³ = 60·1000 = 60000 ⇒ the vectorized operator is 60000² Float64 = 28.8 GB.
        # The direct solve runs in milliseconds and certifies its own residual.
        n, nv, order = 60, 10, 3
        nvd = nv^order
        f_c = Matrix{Float64}(3.0I, n, n) .+ 0.02 .* randn(rng, n, n)
        f_f = 0.02 .* randn(rng, n, n)
        Mm = 0.1 .* randn(rng, nv, nv)
        RHS = randn(rng, n, nvd)
        X, info = M._kamenik_sylvester(f_c, f_f, Mm, -RHS, order)
        @test info.ok
        @test info.residual < 1e-10
        @test size(X) == (n, nvd)
        # Verified matrix-free — kron(Mm,Mm,Mm) is 1000×1000 here, but X·(·) never forms it.
        @test norm(f_c * X + f_f * M._apply_kron_power(X, Mm, order) + RHS) / norm(RHS) < 1e-10
    end

    @testset "Bartels-Stewart Lyapunov" begin
        for n in (1, 2, 5, 12, 30)
            Araw = randn(rng, n, n)
            A = 0.7 .* Araw ./ maximum(abs.(eigvals(Araw)))     # spectral radius exactly 0.7
            Bm = randn(rng, n, 3)
            Qm = Bm * Bm'
            P, info = M._bartels_stewart_dlyap(A, Qm)
            @test info.ok
            @test info.residual < 1e-12
            @test P == P'                                        # exactly symmetric
            @test minimum(eigvals(Symmetric(P))) > -1e-10        # PSD
            # matches BOTH the doubling solver and the dense Kronecker solve
            @test P ≈ M._dlyap_doubling(A, Qm) rtol = 1e-8
            Pk = reshape((Matrix{Float64}(I, n * n, n * n) - kron(A, A)) \ vec(Qm), n, n)
            @test P ≈ Pk rtol = 1e-8
        end
    end

    @testset "Lyapunov: closed forms" begin
        # scalar AR(1): σ² / (1 - ρ²)
        P, info = M._bartels_stewart_dlyap(reshape([0.9], 1, 1), reshape([1.0], 1, 1))
        @test info.ok
        @test P[1, 1] ≈ 1 / (1 - 0.81) rtol = 1e-12
        # complex-conjugate pair: a rotation of radius r has P = Q/(1-r²) when Q = I
        r, th = 0.8, 0.6
        A = r .* [cos(th) -sin(th); sin(th) cos(th)]
        P2, info2 = M._bartels_stewart_dlyap(A, Matrix{Float64}(I, 2, 2))
        @test info2.ok
        @test P2 ≈ Matrix{Float64}(I, 2, 2) ./ (1 - r^2) rtol = 1e-12
        # zero driving term ⇒ zero covariance
        P3, _ = M._bartels_stewart_dlyap(A, zeros(2, 2))
        @test all(iszero, P3)
        @test size(M._bartels_stewart_dlyap(zeros(0, 0), zeros(0, 0))[1]) == (0, 0)
    end

    @testset "_dlyap agrees with doubling and survives a near unit root" begin
        for rho in (0.5, 0.99, 0.9999)
            n = 6
            Araw = randn(rng, n, n)
            A = rho .* Araw ./ maximum(abs.(eigvals(Araw)))
            Bm = randn(rng, n, 2)
            Qm = Bm * Bm'
            P = M._dlyap(A, Qm)
            @test norm(A * P * A' + Qm - P) / norm(Qm) < 1e-8
            @test P ≈ M._dlyap_doubling(A, Qm) rtol = 1e-6
        end
    end

    @testset "solve_lyapunov unchanged through the new path" begin
        @test M.solve_lyapunov(reshape([0.9], 1, 1), reshape([1.0], 1, 1))[1, 1] ≈
              1 / (1 - 0.81) rtol = 1e-10
        G1 = [0.5 0.1; -0.2 0.6]
        imp = randn(Random.Xoshiro(2661), 2, 2)
        Sig = M.solve_lyapunov(G1, imp)
        @test Sig ≈ G1 * Sig * G1' + imp * imp' rtol = 1e-10
        @test Sig == Sig'
        @test_throws ArgumentError M.solve_lyapunov(reshape([1.0], 1, 1), reshape([1.0], 1, 1))
    end

    @testset "order-2/3 perturbation coefficients are solver-independent" begin
        # The regression that matters: a real model solved through :kamenik and through the
        # historical :dense path must give the same policy tensors, hence the same IRFs.
        spec = @model DSGEMod43 begin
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
        spec = compute_steady_state(spec)
        for order in (2, 3)
            sk = perturbation_solver(spec; order=order, sylvester_method=:kamenik)
            sd = perturbation_solver(spec; order=order, sylvester_method=:dense)
            @test sk.hxx ≈ sd.hxx rtol = 1e-7
            @test sk.gxx ≈ sd.gxx rtol = 1e-7
            @test sk.hσσ ≈ sd.hσσ rtol = 1e-7
            if order == 3
                @test sk.hxxx ≈ sd.hxxx rtol = 1e-7
                @test sk.gxxx ≈ sd.gxxx rtol = 1e-7
            end
            @test irf(sk, 12).values ≈ irf(sd, 12).values rtol = 1e-7
        end
        # and reachable through solve(), which used to drop every kwarg but `order`
        ss = solve(spec; method=:perturbation, order=2, sylvester_method=:kamenik)
        @test ss.hxx ≈ perturbation_solver(spec; order=2).hxx rtol = 1e-7
    end
end


@testset "pruning.jl: _dlyap_doubling" begin
    A = [0.5 0.0; 0.0 0.3]
    B = [1.0 0.0; 0.0 1.0]
    Sigma = MacroEconometricModels._dlyap_doubling(A, B)
    @test size(Sigma) == (2, 2)
    # Check Sigma = A*Sigma*A' + B
    @test norm(Sigma - (A * Sigma * A' + B)) < 1e-8
    @test issymmetric(Sigma) || norm(Sigma - Sigma') < 1e-10
end

# =========================================================================
# 15. perturbation.jl -- _solve_kronecker_sylvester (dense + matrix-free GMRES)
# =========================================================================
# The 2nd/3rd-order perturbation steps solve the Kronecker-Sylvester system
#   f_c * X + f_f * X * Mkd = -RHS
# directly for small systems (n*nvd <= 5000) and via matrix-free GMRES for
# larger ones. Small DSGE test models never trip the GMRES branch, so we
# exercise it here with synthetic, well-conditioned operators.

# Build a strongly diagonally-dominant operator so GMRES converges quickly and
# the dense solve is well-posed. f_c ≈ 3·I dominates the f_f·X·Mkd perturbation.
function _make_sylvester_problem(n::Int, nvd::Int, rng)
    f_c = Matrix{Float64}(I, n, n) .* 3.0 .+ 0.1 .* randn(rng, n, n)
    f_f = 0.1 .* randn(rng, n, n)
    Mraw = randn(rng, nvd, nvd)
    Mkd = 0.3 .* Mraw ./ opnorm(Mraw)      # operator norm 0.3 (contraction)
    RHS = randn(rng, n, nvd)
    return (f_c, f_f, Mkd, RHS)
end

@testset "perturbation.jl: _solve_kronecker_sylvester dense path" begin
    rng = Random.Xoshiro(2024)
    n, nvd = 8, 8                           # total = 64 <= 5000 -> dense solve
    f_c, f_f, Mkd, RHS = _make_sylvester_problem(n, nvd, rng)

    X = MacroEconometricModels._solve_kronecker_sylvester(f_c, f_f, Mkd, RHS, n, nvd)
    @test size(X) == (n, nvd)
    # T159: kept — the residual < 1e-8 + dense-reference pins below are exact.
    @test all(isfinite, X)

    # X must satisfy the Sylvester equation
    resid = f_c * X + f_f * (X * Mkd) + RHS
    @test maximum(abs.(resid)) < 1e-8

    # Cross-check against the explicit dense Kronecker solve
    LHS = kron(Matrix{Float64}(I, nvd, nvd), f_c) + kron(Mkd', f_f)
    X_ref = reshape(LHS \ (-vec(RHS)), n, nvd)
    @test maximum(abs.(X - X_ref)) < 1e-9
end

@testset "perturbation.jl: _solve_kronecker_sylvester GMRES path (large system)" begin
    rng = Random.Xoshiro(99)
    n, nvd = 60, 100                        # total = 6000 > 5000 -> matrix-free GMRES
    f_c, f_f, Mkd, RHS = _make_sylvester_problem(n, nvd, rng)

    X = MacroEconometricModels._solve_kronecker_sylvester(f_c, f_f, Mkd, RHS, n, nvd)
    @test size(X) == (n, nvd)
    # T159: kept — the residual < 1e-6 pin below uniquely pins X (per the comment).
    @test all(isfinite, X)

    # GMRES must drive the Sylvester residual to (near) zero. For this
    # well-conditioned, invertible operator that uniquely pins down X, so no
    # dense reference is needed (and would cost a 6000x6000 dense factorization).
    resid = f_c * X + f_f * (X * Mkd) + RHS
    @test maximum(abs.(resid)) < 1e-6
end
end
