# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
const _hh = MacroEconometricModels._hh
using LinearAlgebra
using Statistics

# ─────────────────────────────────────────────────────────────────────────────
# Winberry (2018) parametric distribution dynamics (#356/T257)
# ─────────────────────────────────────────────────────────────────────────────

# Small Aiyagari spec: the Winberry end-to-end tests solve TWO steady states and
# TWO linearizations, so the shipped 200x7 examples would dominate this file.
function _win_small_spec(; distribution::Symbol=:young, n_a::Int=80, n_e::Int=3)
    u, up, upi = MacroEconometricModels._crra_utility(1.0)
    income = MacroEconometricModels._unit_mean_lognormal_income(0.90, 0.30, n_e)
    grid = HAGrid(; assets=(0.0, 300.0, n_a), income_states=n_e, grid_type=:geometric)
    ip = IndividualProblem{Float64}(u, up, upi, 0.99,
                                    MacroEconometricModels._ks_budget,
                                    [0.0], nothing, 1)
    aggregation = Pair{Symbol,Function}[:K => MacroEconometricModels._agg_var1]
    het = Dict{Symbol,Float64}(:alpha => 0.36, :delta => 0.025, :Z => 1.0, :L => 1.0,
                               :rho_z => 0.95, :sigma_z => 0.007)
    hh = HouseholdSystem{Float64}(ip, income, grid, aggregation, het;
                                  distribution=distribution)
    return MacroEconometricModels._wrap_ha_spec(hh;
        params=[:alpha, :delta, :rho_z, :sigma_z],
        param_values=Dict{Symbol,Float64}(:alpha => 0.36, :delta => 0.025,
                                          :rho_z => 0.95, :sigma_z => 0.007))
end

@testset "HA Winberry, Euler Error & Two-Asset GE" begin

@testset "Winberry parametric density (#356/T257)" begin

    @testset "Gauss-Legendre and composite quadrature are exact" begin
        # A k-point Gauss-Legendre rule integrates polynomials of degree 2k-1 exactly.
        for k in 2:6
            x, w = MacroEconometricModels._gauss_legendre(Float64, k)
            @test length(x) == k && length(w) == k
            @test sum(w) ≈ 2.0 atol=1e-14
            for d in 0:(2k - 1)
                exact = iseven(d) ? 2 / (d + 1) : 0.0
                @test sum(w .* x .^ d) ≈ exact atol=1e-12
            end
        end
        # Composite rule on arbitrary (unequal) segments: same exactness, and the
        # weights integrate the domain width.
        edges = [0.0, 0.3, 1.7, 5.0]
        nodes, wts = MacroEconometricModels._composite_quadrature(edges, 4)
        @test length(nodes) == 3 * 4
        @test sum(wts) ≈ 5.0 atol=1e-12
        for d in 0:7
            @test sum(wts .* nodes .^ d) ≈ 5.0^(d + 1) / (d + 1) atol=1e-9
        end
        # Grid-derived rule inherits the asset grid as its segment edges.
        g = HAGrid(; assets=(0.0, 50.0, 40), income_states=2)
        nq, wq = winberry_quadrature(g; n_quad=3)
        @test length(nq) == 39 * 3
        @test sum(wq) ≈ 50.0 atol=1e-10
        @test all(g.grids[1][1] .<= nq .<= g.grids[1][end])
        g2 = HAGrid(; liquid=(0.0, 5.0, 10), illiquid=(0.0, 5.0, 10), income_states=2)
        @test_throws ArgumentError winberry_quadrature(g2)
    end

    @testset "analytic oracles: the max-entropy fit IS the known density" begin
        # (a) Matching mean 0 and variance 1 on a wide symmetric interval must return
        #     the Gaussian exactly: g ∝ exp(−z²/2), i.e. λ = (0, −1/2).
        pd = fit_parametric_density([0.0, 1.0]; bounds=(-8.0, 8.0),
                                    n_segments=200, n_quad=6)
        @test pd.converged
        @test pd.lambda[1] ≈ 0.0 atol=1e-10
        @test pd.lambda[2] ≈ -0.5 atol=1e-7
        @test pd.residual < 1e-10
        for a in (-2.0, -0.5, 0.0, 1.0, 2.5)
            @test parametric_density(pd, a) ≈ exp(-a^2 / 2) / sqrt(2π) rtol=1e-6
        end

        # (b) The exponential distribution with rate 1 has centered moments
        #     (1, 1, 2, 9); the four-moment max-entropy fit must recover exp(−a)
        #     POINTWISE, not merely match the moments. In standardized coordinates
        #     z = a − 1, so the answer is λ = (−1, 0, 0, 0).
        pd4 = fit_parametric_density([1.0, 1.0, 2.0, 9.0]; bounds=(0.0, 40.0),
                                     n_segments=400, n_quad=6, tol=1e-12)
        # `tol` is RELATIVE to the target scale since #514, so the flag is portable
        # on the ill-conditioned four-moment basis again. Measured residual 4.1e-15
        # against an effective tolerance of 9e-12 — 2177x of headroom.
        @test pd4.converged
        @test pd4.residual < 1e-6
        @test pd4.lambda[1] ≈ -1.0 atol=1e-8
        @test all(abs.(pd4.lambda[2:end]) .< 1e-8)
        for a in (0.0, 0.25, 1.0, 2.0, 5.0)
            @test parametric_density(pd4, a) ≈ exp(-a) rtol=1e-6
        end
    end

    @testset "moment round trip (fit ∘ moments = identity)" begin
        nodes, wts = MacroEconometricModels._composite_quadrature(
            collect(range(-6.0, 12.0; length=301)), 5)
        # `converged` used to compare an ABSOLUTE residual against `tol`, which the
        # four-moment basis (Hessian cond ~1e8) could not meet portably — its
        # residual is 2.8e-10 here against a 1e-10 request, so the flag was asserted
        # only for the well-conditioned bases. Since #514 the test is relative to the
        # target scale max(1, max|mu|), which is 3.5 for this basis, so 2.8e-10 sits
        # inside an effective 3.5e-10 and every basis can assert the flag again.
        for targets in ([2.0, 4.0], [2.0, 4.0, 3.0], [1.0, 2.0, 1.5, 14.0])
            pd = MacroEconometricModels._fit_parametric_density(
                copy(targets), nodes, wts; tol=1e-10)
            @test pd.converged
            @test pd.residual < 1e-6            # a hard bound for every basis
            @test parametric_moments(pd, nodes, wts) ≈ targets rtol=1e-7
            # The density integrates to one over the reference interval.
            @test sum(wts .* [parametric_density(pd, a) for a in nodes]) ≈ 1.0 atol=1e-10
        end
    end

    @testset "#514: convergence is relative to the target scale, not absolute" begin
        MEM = MacroEconometricModels
        # The residual is a moment mismatch in STANDARDIZED units, so an absolute
        # threshold demands more relative precision the larger the targets are --
        # and they are largest exactly where the basis is worst conditioned.
        for (mom, want) in (([0.0, 1.0], 1.0), ([2.0, 4.0, 3.0], 1.0),
                            ([1.0, 2.0, 1.5, 14.0], 3.5), ([1.0, 1.0, 2.0, 9.0], 9.0))
            _, _, mu = MEM._standardized_targets(collect(Float64, mom))
            @test max(1.0, maximum(abs, mu)) ≈ want
        end

        # Every basis converges, including the two four-moment ones that could not
        # meet an absolute tolerance.
        pd4 = fit_parametric_density([1.0, 1.0, 2.0, 9.0]; bounds=(0.0, 40.0),
                                     n_segments=400, n_quad=6, tol=1e-12)
        @test pd4.converged
        # 1e-8 relative, not 1e-12: where Newton stalls inside the
        # gradient-noise basin is hardware arithmetic — 4e-15 on arm64 but
        # 3.3e-9 on a windows x64 runner (OpenBLAS kernels differ by CPU, and
        # the threaded runner flips the GLOBAL BLAS thread count between 1
        # and 2 while HA groups run concurrently). Still relative to the
        # target scale (×9.0), 100× looser than requested yet still inside
        # the sqrt(eps) floor; a genuinely broken solve stalls at O(1)
        # (see infeasible/starved below).
        @test pd4.residual < 1e-8 * 9.0

        # A tolerance no arithmetic can meet still converges, because below
        # sqrt(eps) relative the residual is gradient noise rather than a mismatch
        # the solve could act on. The fit is fully accurate there.
        pd_floor = fit_parametric_density([1.0, 1.0, 2.0, 9.0]; bounds=(0.0, 40.0),
                                          n_segments=400, n_quad=6, tol=1e-30)
        @test pd_floor.converged
        @test pd_floor.residual < sqrt(eps(Float64)) * 9.0
        @test pd_floor.lambda[1] ≈ -1.0 atol=1e-8
        for a in (0.0, 1.0, 5.0)
            @test parametric_density(pd_floor, a) ≈ exp(-a) rtol=1e-6
        end

        # ... and that leniency must NOT rescue a fit that genuinely failed. Both
        # of these stall at an O(1) residual, nowhere near the floor.
        infeasible = fit_parametric_density([0.0, 1.0, 3.0, 1.0]; bounds=(-8.0, 8.0),
                                            tol=1e-30)
        @test !infeasible.converged
        @test infeasible.residual > 1.0
        starved = fit_parametric_density([1.0, 1.0, 2.0, 9.0]; bounds=(0.0, 40.0),
                                         n_segments=400, n_quad=6, max_iter=1)
        @test !starved.converged
        @test starved.residual > 1.0
    end

    @testset "analytic gradient/Hessian match ForwardDiff" begin
        # The fit uses closed-form derivatives of the log-normalizer rather than AD.
        # Cross-check both against ForwardDiff on the same objective (the docstring
        # promises this).
        FD = MacroEconometricModels.ForwardDiff
        nodes, wts = MacroEconometricModels._composite_quadrature(
            collect(range(-5.0, 9.0; length=201)), 5)
        moments = [1.5, 2.25, 1.2, 16.0]
        center, scale, mu = MacroEconometricModels._standardized_targets(moments)
        B = MacroEconometricModels._winberry_basis(nodes, center, scale, mu)
        F(lam) = begin
            u = B * lam
            umax = maximum(u)
            umax + log(sum(wts .* exp.(u .- umax)))
        end
        for lam in ([0.0, -0.5, 0.0, 0.0], [-0.4, -0.3, 0.05, -0.02])
            _, p = MacroEconometricModels._log_normalizer(B * lam, wts)
            grad_analytic = B' * p
            hess_analytic = B' * (B .* p) - grad_analytic * grad_analytic'
            @test grad_analytic ≈ FD.gradient(F, lam) rtol=1e-8
            @test hess_analytic ≈ FD.hessian(F, lam) rtol=1e-6
            # The Hessian is a covariance matrix, hence symmetric PSD.
            @test hess_analytic ≈ hess_analytic' atol=1e-12
            @test minimum(eigvals(Symmetric(hess_analytic))) > -1e-12
        end
        # ∇ = 0 is exactly the moment-matching condition: at the converged λ the
        # analytic gradient vanishes and the fitted density's central moments are
        # the targets.
        pd = MacroEconometricModels._fit_parametric_density(copy(moments), nodes, wts;
                                                            tol=1e-12)
        @test pd.converged
        _, p_star = MacroEconometricModels._log_normalizer(B * pd.lambda, wts)
        @test maximum(abs, B' * p_star) < 1e-11
        @test parametric_moments(pd, nodes, wts) ≈ moments rtol=1e-7
    end

    @testset "input validation" begin
        @test_throws ArgumentError fit_parametric_density([1.0]; bounds=(0.0, 1.0))
        @test_throws ArgumentError fit_parametric_density([1.0, -1.0]; bounds=(0.0, 1.0))
        @test_throws ArgumentError fit_parametric_density([1.0, 1.0])   # no quadrature
        @test_throws ArgumentError fit_parametric_density([1.0, 1.0]; nodes=[0.0, 1.0],
                                                          weights=[0.5])
        nodes, wts = MacroEconometricModels._composite_quadrature([0.0, 4.0], 5)
        @test_throws ArgumentError MacroEconometricModels._fit_parametric_density(
            [1.0, 1.0], nodes, wts; lambda_init=[0.0, 0.0, 0.0])
        ws = _win_small_spec()
        @test_throws ArgumentError HouseholdSystem{Float64}(
            _hh(ws).individual, _hh(ws).income, _hh(ws).grid,
            _hh(ws).aggregation, _hh(ws).het_params;
            distribution=:histogram)
    end

    @testset "histogram ↔ moments" begin
        g = HAGrid(; assets=(0.0, 20.0, 60), income_states=2)
        a = g.grids[1]
        d = zeros(60, 2)
        d[:, 1] .= exp.(-a ./ 3); d[:, 2] .= exp.(-a ./ 8)
        d ./= sum(d)
        M, mass = winberry_moments(d, g; n_moments=4)
        @test size(M) == (2, 4)
        @test sum(mass) ≈ 1.0 atol=1e-12
        # Rows must equal the discrete conditional moments, computed independently.
        for j in 1:2
            p = d[:, j] ./ mass[j]
            m1 = sum(p .* a)
            @test M[j, 1] ≈ m1 rtol=1e-12
            for i in 2:4
                @test M[j, i] ≈ sum(p .* (a .- m1) .^ i) rtol=1e-10
            end
        end
        # Flattened input is accepted and gives the same answer.
        @test first(winberry_moments(vec(d), g; n_moments=4)) ≈ M
        @test_throws ArgumentError winberry_moments(d, g; n_moments=1)

        # Explicit tol for the same reason as above: under the 1e-10 default this fit
        # lands at 7.5e-11 (75% of the threshold), so `converged` is decided by
        # rounding rather than by the fit. The lambda vector and the reconstructed
        # histogram are identical to 4e-10 / 1e-11 across tol in [1e-10, 1e-6].
        fam = estimate_winberry(d, g; n_moments=3, tol=1e-8)
        @test fam isa WinberryFamily{Float64}
        @test fam.converged
        @test length(fam.densities) == 2
        @test fam.n_moments == 3
        h = winberry_histogram(fam, g)
        @test length(h) == 120
        @test all(h .>= 0)
        @test sum(h) ≈ 1.0 atol=1e-12
        # Per-income-state mass is preserved by the rendering.
        for j in 1:2
            @test sum(h[((j - 1) * 60 + 1):(j * 60)]) ≈ mass[j] rtol=1e-10
        end
        # The rendered histogram carries roughly the family's own mean.
        @test sum(h .* repeat(a, 2)) ≈ sum(mass .* M[:, 1]) rtol=1e-3
    end

    @testset "moment fixed point is genuinely stationary and tracks Young" begin
        spec = _win_small_spec()
        ss = compute_steady_state(spec; grid_check=:none)
        a_pol = ss.policies[:savings]
        nodes, wts = winberry_quadrature(ss.grid; n_quad=4)
        M_young, mass_y = winberry_moments(ss.distribution, ss.grid; n_moments=3)
        K_young = sum(mass_y .* M_young[:, 1])
        @test K_young ≈ ss.aggregates[:K] rtol=1e-10

        errs = Float64[]
        for nm in (2, 3, 4)
            st = MacroEconometricModels._winberry_stationary(
                a_pol, ss.grid, ss.income; n_moments=nm)
            @test st.converged
            @test size(st.moments) == (3, nm)
            # Income-state masses are the ergodic distribution of the income chain.
            @test st.mass ≈ vec(sum(ss.distribution; dims=1)) rtol=1e-8
            # It really is a FIXED POINT: one more application of the law of motion
            # leaves it where it is (this is the property the linearization needs).
            M_next, _, _ = MacroEconometricModels._winberry_forward(
                st.moments, st.mass, a_pol, ss.grid, ss.income, nodes, wts;
                lambda_warm=st.lambdas)
            dev = MacroEconometricModels._winberry_to_state(
                M_next .- st.moments, MacroEconometricModels._winberry_scales(st.moments))
            @test maximum(abs, dev) < 1e-8
            K_w = sum(st.mass .* st.moments[:, 1])
            push!(errs, abs(K_w - K_young) / K_young)
            # A parametric solve started with no guess must find the same point.
            st_cold = MacroEconometricModels._winberry_stationary(
                a_pol, ss.grid, ss.income; n_moments=nm, M_init=nothing)
            @test st_cold.moments ≈ st.moments rtol=1e-6
        end
        # The reduction is accurate, and more moments do not make it worse.
        @test all(errs .< 0.10)
        @test errs[3] <= errs[1] + 1e-12
    end

    @testset "steady state with distribution=:winberry" begin
        spec_y = _win_small_spec()
        spec_w = _win_small_spec(; distribution=:winberry)
        @test _hh(spec_y).distribution === :young
        @test _hh(spec_w).distribution === :winberry
        ss_y = compute_steady_state(spec_y; grid_check=:none)
        ss_w = compute_steady_state(spec_w; grid_check=:none)

        # The equilibrium is cleared on the histogram either way, so prices and
        # aggregates are identical — only the extra parametric object differs.
        @test ss_y.parametric === nothing
        @test ss_w.parametric isa WinberryFamily{Float64}
        @test ss_w.prices[:r] == ss_y.prices[:r]
        @test ss_w.aggregates[:K] == ss_y.aggregates[:K]
        @test ss_w.parametric.converged
        @test ss_w.parametric.n_moments == 3
        @test length(ss_w.parametric.densities) == 3
        @test sum(ss_w.parametric.mass) ≈ 1.0 atol=1e-12
        @test all(pd -> pd.residual < 1e-9, ss_w.parametric.densities)

        # aggregates[:K_winberry] is the family's OWN stationary aggregate, so the
        # gap against :K is the reduction error — small but not zero.
        @test haskey(ss_w.aggregates, :K_winberry)
        @test !haskey(ss_y.aggregates, :K_winberry)
        rel = abs(ss_w.aggregates[:K_winberry] - ss_w.aggregates[:K]) / ss_w.aggregates[:K]
        @test 0 < rel < 0.10

        # n_moments is honoured, and more moments do not degrade the aggregate.
        ss_w5 = compute_steady_state(spec_w; grid_check=:none, n_moments=5)
        @test ss_w5.parametric.n_moments == 5
        rel5 = abs(ss_w5.aggregates[:K_winberry] - ss_w5.aggregates[:K]) / ss_w5.aggregates[:K]
        @test rel5 <= rel + 1e-10

        # `distribution=` on the call overrides the spec in both directions.
        @test compute_steady_state(spec_y; grid_check=:none,
                                   distribution=:winberry).parametric !== nothing
        @test compute_steady_state(spec_w; grid_check=:none,
                                   distribution=:young).parametric === nothing
        @test_throws ArgumentError compute_steady_state(spec_y; grid_check=:none,
                                                        distribution=:bogus)
    end

    @testset "Reiter linearization on the moment state" begin
        spec_y = _win_small_spec()
        spec_w = _win_small_spec(; distribution=:winberry)
        ss_y = compute_steady_state(spec_y; grid_check=:none)
        ss_w = compute_steady_state(spec_w; grid_check=:none)
        sol_y = solve(spec_y; method=:reiter, ss=ss_y)
        sol_w = solve(spec_w; method=:reiter, ss=ss_w)

        n_e = _hh(spec_w).grid.n_income
        # The distribution state is n_income × n_moments — far fewer than the
        # histogram's n_a × n_income, and fewer than the SVD reduction as well.
        @test sol_w.n_reduced == n_e * 3
        @test sol_w.n_reduced < sol_y.n_reduced
        @test sol_w.n_reduced < _hh(spec_w).grid.total_individual_states
        @test sol_w.method === :reiter
        @test is_determined(sol_w)
        @test maximum(abs, eigvals(sol_w.linear_solution.G1)) < 1.0
        @test 0.5 < sol_w.explained_variance <= 1.0

        # The reduction basis maps moment deviations back to the full histogram, so
        # distribution IRFs work unchanged — and every column is mass-preserving.
        @test size(sol_w.reduction_basis) == (_hh(spec_w).grid.total_individual_states,
                                              sol_w.n_reduced)
        @test maximum(abs, vec(sum(sol_w.reduction_basis; dims=1))) < 1e-8
        di = distribution_irf(sol_w, 6)
        @test size(di) == (_hh(spec_w).grid.n_points[1], n_e, 6)
        @test maximum(abs, di) > 0
        @test abs(sum(di[:, :, 1])) < 1e-8

        # Aggregate capital IRFs agree with the Young-based Reiter system. K is the
        # state just after the distribution block in both.
        function _agg_path(sol, H)
            G1 = sol.linear_solution.G1
            x = sol.linear_solution.impact[:, 1]
            out = zeros(H)
            for h in 1:H
                out[h] = x[sol.n_reduced + 1]
                x = G1 * x
            end
            return out
        end
        H = 20
        iy = _agg_path(sol_y, H)
        iw = _agg_path(sol_w, H)
        scale = maximum(abs, iy)
        @test scale > 0
        @test maximum(abs, iw .- iy) / scale < 0.05
        @test cor(iy, iw) > 0.999

        # More moments must not move the aggregate IRF much further away.
        sol_w5 = solve(spec_w; method=:reiter,
                       ss=compute_steady_state(spec_w; grid_check=:none, n_moments=5),
                       n_moments=5)
        @test sol_w5.n_reduced == n_e * 5
        @test maximum(abs, _agg_path(sol_w5, H) .- iy) / scale < 0.05
    end

    @testset "Huggett closure and the built-in examples" begin
        spec = load_ha_example(:huggett; distribution=:winberry)
        @test _hh(spec).distribution === :winberry
        @test _hh(load_ha_example(:huggett)).distribution === :young
        @test _hh(load_ha_example(:krusell_smith; distribution=:winberry)).distribution === :winberry
        ss = compute_steady_state(spec; grid_check=:none)
        @test ss.parametric isa WinberryFamily{Float64}
        # Huggett is zero net supply: the parametric family's own aggregate must
        # also be (nearly) zero, without ever having been told so.
        @test abs(ss.aggregates[:K_winberry]) < 1e-2
        sol = solve(spec; method=:reiter, ss=ss)
        @test sol.n_reduced == _hh(spec).grid.n_income * 3
        @test is_determined(sol)
        @test maximum(abs, eigvals(sol.linear_solution.G1)) < 1.0
    end

    @testset "display" begin
        spec = _win_small_spec(; distribution=:winberry)
        ss = compute_steady_state(spec; grid_check=:none)
        fam = ss.parametric
        str_f = sprint(show, fam)
        @test occursin("WinberryFamily", str_f)
        @test occursin("3 moments", str_f)
        @test occursin("converged=true", str_f)
        str_d = sprint(show, fam.densities[1])
        @test occursin("ParametricDensity", str_d)
        @test occursin("converged=true", str_d)
        # `report` writes to stdout; on Julia 1.12 redirect_stdout no longer accepts
        # an IOBuffer, so capture through a temporary file.
        out = mktemp() do path, f
            redirect_stdout(() -> report(ss), f)
            flush(f)
            read(path, String)
        end
        @test occursin("Winberry Parametric Family", out)
        @test occursin("K_winberry", out)
    end

end

@testset "#508: Euler-error metric measures approximation, not round-trip" begin
    MEM = MacroEconometricModels

    @testset "analytic fixture (hand-computed residuals)" begin
        # Everything below is exactly computable with pen and paper.
        #   a_grid = [0,1,2,3,4], one income state, u = log c so u'(c) = 1/c,
        #   beta = 0.96, r = 0.02, c(a) = 1 + a (linear, so the interpolant is
        #   EXACT at midpoints), a'(a) = 1.5 for every a.
        # Then c(a') = 2.5 always, E[u'(c')] = 0.4, and
        #   resid(a) = |1 - beta(1+r)*0.4*(1+a)| = |1 - 0.39168*(1+a)|.
        a_grid = [0.0, 1.0, 2.0, 3.0, 4.0]
        c_pol = reshape([1.0, 2.0, 3.0, 4.0, 5.0], 5, 1)
        a_pol = reshape(fill(1.5, 5), 5, 1)
        ip = MEM.IndividualProblem{Float64}(
            log, c -> 1 / c, u -> 1 / u, 0.96,
            (a, e, p) -> (1 + p[:r]) * a + e, [0.0], nothing, 1)
        grid = MEM.HAGrid{Float64}([a_grid], [5], 1, 1, [(0.0, 4.0)], [:assets])
        income = MEM.IncomeProcess{Float64}(reshape([1.0], 1, 1), [1.0], [1.0], :income)
        prices = Dict(:r => 0.02, :w => 1.0)

        sn = MEM._euler_error_stats(c_pol, a_pol, ip, grid, income, prices; points=:nodes)
        sm = MEM._euler_error_stats(c_pol, a_pol, ip, grid, income, prices; points=:midpoints)

        @test sn.n_evaluated == 5 && sn.n_constrained == 0 && sn.n_offgrid == 0
        @test sm.n_evaluated == 4 && sm.n_constrained == 0 && sm.n_offgrid == 0
        @test sn.max ≈ log10(0.9584) atol = 1e-12
        @test sn.mean ≈ log10(0.505024) atol = 1e-12
        @test sm.max ≈ log10(0.76256) atol = 1e-12
        @test sm.mean ≈ log10(0.39168) atol = 1e-12
        @test sm.points === :midpoints && sn.points === :nodes
        # the scalar wrapper is exactly the `max` field
        @test MEM._compute_euler_error(c_pol, a_pol, ip, grid, income, prices) == sm.max
        @test_throws ArgumentError MEM._euler_error_stats(c_pol, a_pol, ip, grid,
                                                          income, prices; points=:bogus)

        # Off-grid cells are excluded and counted, not scored: with a' = 10 > a_max
        # the last node leaves the grid, and so does the last midpoint, whose
        # interpolated a' is (1.5 + 10)/2 = 5.75.
        a_off = reshape([1.5, 1.5, 1.5, 1.5, 10.0], 5, 1)
        on = MEM._euler_error_stats(c_pol, a_off, ip, grid, income, prices; points=:nodes)
        om = MEM._euler_error_stats(c_pol, a_off, ip, grid, income, prices; points=:midpoints)
        @test on.n_offgrid == 1 && on.n_evaluated == 4
        @test om.n_offgrid == 1 && om.n_evaluated == 3
        # The remaining cells are untouched, so the max is the surviving maximum.
        @test on.max ≈ log10(0.60832) atol = 1e-12
        @test om.max ≈ log10(0.41248) atol = 1e-12

        # Constrained cells are excluded too (the Euler equation is an inequality there).
        a_con = reshape([0.0, 1.5, 1.5, 1.5, 1.5], 5, 1)
        cn = MEM._euler_error_stats(c_pol, a_con, ip, grid, income, prices; points=:nodes)
        @test cn.n_constrained == 1 && cn.n_evaluated == 4
    end

    @testset "shipped examples: the node metric flatters by 2.5-3.8 log10 units" begin
        for (ex, mid, nodes) in ((:krusell_smith, -2.2531, -6.0397),
                                 (:one_asset_hank, -2.2781, -6.0555),
                                 (:huggett, -1.9363, -4.4699))
            ss = compute_steady_state(load_ha_example(ex))
            @test ss.euler !== nothing
            # The headline number is now the off-node one.
            @test ss.euler_error ≈ mid atol = 1e-3
            @test ss.euler.midpoints.max ≈ mid atol = 1e-3
            @test ss.euler.nodes.max ≈ nodes atol = 1e-3
            # The node metric is optimistic by construction, never pessimistic.
            @test ss.euler.nodes.max < ss.euler.midpoints.max
            # mean < max, and both are finite and reported.
            @test ss.euler.midpoints.mean < ss.euler.midpoints.max
            # T159: kept — mean < max above is the pin; max ≈ mid/nodes are pinned too.
            @test isfinite(ss.euler.midpoints.mean)
            @test ss.euler.midpoints.n_evaluated > 0

            # The old convention is still reachable for continuity.
            ss_n = compute_steady_state(load_ha_example(ex); euler_points=:nodes)
            @test ss_n.euler_error ≈ nodes atol = 1e-3
        end
        @test_throws ArgumentError compute_steady_state(load_ha_example(:huggett);
                                                        euler_points=:bogus)
    end

    @testset "a truncating model no longer reports the better accuracy" begin
        # Same pre-fix Krusell-Smith clone the grid diagnostics use. Under the node
        # metric its 22 truncated cells were excused to ~1e-11 while the interior sat
        # at 2.5e-3, so truncation bought accuracy. Off-node it is scored worse than
        # the shipped calibration, which is the point of the change.
        base = load_ha_example(:krusell_smith)
        raw = rouwenhorst(0.966, 0.5, 7)
        e = exp.(raw.states); e ./= dot(raw.stationary_dist, e)
        old_inc = IncomeProcess{Float64}(raw.transition, e, raw.stationary_dist, :income)
        old = MacroEconometricModels._replace_household(base; income=old_inc,
            grid=HAGrid(; assets=(0.0, 200.0, 200), income_states=7))
        ss_bad = compute_steady_state(old; grid_check=:none)
        ss_good = compute_steady_state(base)

        @test ss_bad.euler_error > ss_good.euler_error      # measured -1.66 vs -2.25
        @test ss_bad.euler.midpoints.n_offgrid > 0          # and its cells do leave the grid
        @test ss_good.euler.midpoints.n_offgrid == 0
        # Under the OLD metric the gap was 3.4 log10 units the other way, which is
        # what made a truncating fit look respectable.
        @test ss_bad.euler.nodes.max ≈ -2.5952 atol = 1e-3
        @test ss_bad.euler.nodes.max < ss_bad.euler.midpoints.max
    end

    @testset "report(ss) names the convention" begin
        ss = compute_steady_state(load_ha_example(:huggett))
        io = IOBuffer(); report(io, ss); s = String(take!(io))
        @test occursin("Euler error", s)
        @test occursin("midpoints", s)          # the convention is stated, not implied
        @test occursin("mean (log10)", s)
        @test occursin("at grid nodes", s)
    end
end

@testset "Two-asset compute_steady_state closer is live (MSR-14)" begin
    spec = MacroEconometricModels._two_asset_hank_example(;
        n_liquid=8, n_illiquid=6, n_e=2, B_supply=2.0)
    # 8×6×2 cannot represent tol=1e-4 clearing (grid quantum above tol),
    # so this grid either runs finite (best-tracked, unconverged) or
    # fails loudly with a diagnostic. Either outcome is a live closer;
    # silent garbage is what is excluded.
    # O(1) residuals by design on this grid; finiteness XOR
    # diagnostic-throw is the live-closer contract.
    outcome = try
        ss = compute_steady_state(spec; max_iter=60, tol=1e-4, grid_check=:none)
        (:ok, ss)
    catch e
        e isa ArgumentError || rethrow()
        (:err, e)
    end
    if outcome[1] === :ok
        ss = outcome[2]
        @test isfinite(ss.aggregates[:resid_liquid])
        @test isfinite(ss.aggregates[:resid_illiquid])
        @test isfinite(ss.prices[:r_a]) && isfinite(ss.prices[:r_b])
        @test ss.iterations >= 1
        @test haskey(ss.aggregates, :K) && isfinite(ss.aggregates[:K])
        @test 0 <= ss.aggregates[:K] <= 100  # unit-mass average over the [0, 100] illiquid grid (exact)
        @test ss.aggregates[:B_supply] == 2.0
    else
        @test outcome[2] isa ArgumentError
        msg = sprint(showerror, outcome[2])
        @test occursin("bracket", msg) || occursin("floor", msg) ||
              occursin("clearing", msg) || occursin("clamp binds", msg)
    end
end

@testset "Two-asset GE clears both markets numerically (#709)" begin
    # Production-grid clearing (50×50×7) is verified locally (see the #709
    # plan); CI pins the same nested closer on a 25×25×3 grid that clears
    # in ~1 min. CT-twin pattern: numeric residual bounds + premium + FOC.
    spec = MacroEconometricModels._two_asset_hank_example(;
        n_liquid=25, n_illiquid=25, n_e=3, B_supply=2.0)
    # A' regime pin (#709): pure VFI (howard_steps=0) to genuine policy
    # stability (stable_iters=20). Howard evaluation re-targets V on
    # every deposit flip and the legacy 1-iter backstop fires in transit
    # (resid ~0.1) — both leave slop that stalls the outer. tol=2e-3 is
    # the default (basin-spread floor × outer slope); pinned explicitly
    # against default drift.
    ss = compute_steady_state(spec; tol=2e-3, howard_steps=0,
                              stable_iters=20, hh_max_iter=500,
                              grid_check=:none)
    # Measured 2026-09-19 (A' regime): resid_liquid 8.2e-4,
    # resid_illiquid 1.4e-3, K 35.265, r_a 0.01181, r_b 0.00881.
    # Bounds ≈ 3.5× (illiquid) / 6× (liquid) headroom; the regime is
    # deterministic (pure-VFI basin-locked), cross-platform FP noise ~1e-12.
    @test ss.converged
    @test abs(ss.aggregates[:resid_liquid]) < 5e-3
    @test abs(ss.aggregates[:resid_illiquid]) < 5e-3
    @test ss.prices[:r_a] > ss.prices[:r_b]   # positive illiquidity premium
    @test ss.prices[:r_a] ≈ 0.36 * (ss.aggregates[:K])^(0.36 - 1) - 0.025 rtol = 1e-14
    @test ss.aggregates[:hh_converged] == 1.0
    @test ss.aggregates[:B_supply] == 2.0
end

# P1.3 (#709): nested-bisection guardrails — instant/tiny-grid, always run.
@testset "Two-asset infeasible liquid supply fails loudly (#709)" begin
    M = MacroEconometricModels
    # B_supply=1e6 exceeds the grid-representable maximum (B is a unit-mass
    # average over liquid nodes in [-2, 50]): fail fast before any solve.
    spec = M._two_asset_hank_example(; n_liquid=8, n_illiquid=6, n_e=2, B_supply=1e6)
    hh = only(values(spec.agents))
    err = try
        M._ha_two_asset_steady_state(hh.individual, hh.grid, hh.income,
                                     copy(hh.het_params); grid_check=:none)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("grid-representable range", sprint(showerror, err))
end

@testset "Two-asset K floor clamps explicit k_lo (#709)" begin
    M = MacroEconometricModels
    spec = M._two_asset_hank_example(; n_liquid=8, n_illiquid=6, n_e=2)
    hh = only(values(spec.agents))
    # k_lo=10 is below the RA-stock floor (≈32.1): clamped up, run proceeds.
    # Tight explicit k_hi keeps every evaluation near the floor: on this
    # chaos-amplifier grid, far-flung widening points poison the warm-start
    # chain (inner bracket flips run-to-run); small jumps stay on-branch.
    # Reduced budgets keep this quick; the clamp is what is tested.
    ss = M._ha_two_asset_steady_state(hh.individual, hh.grid, hh.income,
                                      copy(hh.het_params);
                                      k_lo=10.0, k_hi=33.0, max_iter=1,
                                      inner_max_iter=3, grid_check=:none)
    @test ss.aggregates[:K] >= 32.0
    @test isfinite(ss.aggregates[:resid_liquid])
    # Whole bracket below the floor: loud error before any household solve.
    err = try
        M._ha_two_asset_steady_state(hh.individual, hh.grid, hh.income,
                                     copy(hh.het_params);
                                     k_lo=10.0, k_hi=20.0, grid_check=:none)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("below the capital floor", sprint(showerror, err))
end

@testset "Two-asset public path forwards closer kwargs (#709)" begin
    M = MacroEconometricModels
    # 25×25×3 (not 8×6×2): the tiny grid cannot represent tol-level
    # clearing, while the 25-grid brackets deterministically. Reduced
    # budgets via the PUBLIC path: max_iter observes iterations==2,
    # inner_max_iter passes the kwargs catchall (MethodError before Phase 2).
    spec = M._two_asset_hank_example(; n_liquid=25, n_illiquid=25, n_e=3)
    ss = compute_steady_state(spec; max_iter=2, inner_max_iter=5, grid_check=:none)
    @test ss.iterations == 2
    @test isfinite(ss.aggregates[:B])
    @test ss.aggregates[:B_supply] == 2.0
    # stable_iters validation edges (instant: thrown before any solve).
    tiny = M._two_asset_hank_example(; n_liquid=8, n_illiquid=6, n_e=2)
    hh_t = only(values(tiny.agents))
    pr = Dict{Symbol,Float64}(:r => 0.01, :w => 1.0, :tau => 0.0, :div => 0.0)
    err_st = try
        M._two_asset_egm_solve(hh_t.individual, hh_t.grid, hh_t.income, pr;
                               stable_iters=0)
        nothing
    catch e
        e
    end
    @test err_st isa ArgumentError
    err_vfi = try
        M._two_asset_hh_solve(hh_t.individual, hh_t.grid, hh_t.income, pr;
                              hh_solver=:vfi, stable_iters=20)
        nothing
    catch e
        e
    end
    @test err_vfi isa ArgumentError
end

@testset "One-asset path rejects unknown kwargs (#709)" begin
    spec = load_ha_example(:krusell_smith)
    err = try
        compute_steady_state(spec; bogus_kwarg=1)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("unknown keyword", sprint(showerror, err))
end

end # @testset "HA Winberry, Euler Error & Two-Asset GE"
