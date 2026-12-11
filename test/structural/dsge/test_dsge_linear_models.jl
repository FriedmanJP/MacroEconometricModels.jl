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
import Logging

const _suppress_warnings = MacroEconometricModels._suppress_warnings

function _vfi_rbc_spec()
    spec = @model DSGEMod208 begin
        @parameters begin
            β = 0.99
            α = 0.36
            δ = 0.025
            ρ = 0.95
            σ = 0.007
        end
        @variables c, k, a
        @shocks ε
        @equations begin
            1 / c[t] = β * (1 / c[t+1]) * (α * exp(a[t+1]) * k[t]^(α - 1) + 1 - δ)
            c[t] + k[t] = exp(a[t]) * k[t-1]^α + (1 - δ) * k[t-1]
            a[t] = ρ * a[t-1] + σ * ε[t]
        end
    end
    return compute_steady_state(spec)
end

function _vfi_rbc_bellman(spec)
    function transition(x, ctrl, ε, θ)
        k, a = x[1], x[2]
        c = ctrl[1]
        k_next = exp(a) * k^θ[:α] + (1 - θ[:δ]) * k - c
        a_next = θ[:ρ] * a + θ[:σ] * ε[1]
        return [k_next, a_next]
    end
    function control_bounds(x, θ)
        k, a = x[1], x[2]
        y = exp(a) * k^θ[:α] + (1 - θ[:δ]) * k
        lo = max(y * T_lo(θ), 1e-8)
        hi = max(y - 1e-8, lo + 1e-8)
        return ([lo], [hi])
    end
    function outcome(x, ctrl, θ)
        k, a = x[1], x[2]
        c = ctrl[1]
        k_next = exp(a) * k^θ[:α] + (1 - θ[:δ]) * k - c
        return [c, k_next, a]
    end
    return (
        utility = log,
        beta = :β,
        consumption = :c,
        controls = [:c],
        transition = transition,
        control_bounds = control_bounds,
        outcome = outcome,
    )
end

T_lo(::Dict) = 1e-4

@testset "DSGE Linear Models, Companion-QZ Core & DIAG-05" begin

@testset "Linear model support" begin

@testset "Simple 3-equation NK (linear)" begin
    spec = @model DSGEMod233 linear=true begin
        @parameters rho = 0.9 sigma_y = 0.5 kappa = 0.3 phi_pi = 1.5
        @variables y, pi_v, i_rate
        @shocks eps_y
        @equations begin
            y[t] = y[t+1] - sigma_y * (i_rate[t] - pi_v[t+1])
            pi_v[t] = 0.99 * pi_v[t+1] + kappa * y[t]
            i_rate[t] = phi_pi * pi_v[t] + eps_y[t]
        end
    end

    @test MacroEconometricModels._is_linear_economy(spec) == true
    cspec = MacroEconometricModels._economy_to_compiled_spec(spec; include_steady_state=false)
    @test cspec.linear == true
    @test isempty(cspec.steady_state)

    sol = solve(spec; method=:gensys)
    @test is_determined(sol)
    @test all(sol.spec.steady_state .== 0.0)
    @test all(sol.C_sol .== 0.0)  # no constants in pure linear model
end

@testset "Linear NK with persistence" begin
    spec = @model DSGEMod234 linear=true begin
        @parameters begin
            rho = 0.9
            sigma_y = 0.5
            kappa = 0.3
            phi_pi = 1.5
            rho_r = 0.7
        end
        @variables y, pi_v, i_rate, a
        @shocks eps_y
        @equations begin
            y[t] = y[t+1] - sigma_y * (i_rate[t] - pi_v[t+1])
            pi_v[t] = 0.99 * pi_v[t+1] + kappa * y[t]
            i_rate[t] = rho_r * i_rate[t-1] + (1.0 - rho_r) * phi_pi * pi_v[t] + a[t]
            a[t] = rho * a[t-1] + eps_y[t]
        end
    end

    @test MacroEconometricModels._is_linear_economy(spec) == true
    sol = solve(spec; method=:gensys)
    @test is_determined(sol)
    @test is_stable(sol)
    @test all(sol.spec.steady_state .== 0.0)

    # IRF should be non-trivial
    ir = irf(sol, 20)
    @test size(ir.values) == (20, 4, 1)
    @test ir.values[1, 4, 1] ≈ 1.0  # AR(1) shock: unit impact
    @test abs(ir.values[1, 1, 1]) > 0.1  # output responds
end

@testset "Linear model with observation constants" begin
    # Test model with measurement equations that add constants
    # (like SW07's dy = y - y(-1) + ctrend)
    ctrend = 0.5
    spec_obs = @model DSGEMod234Obs linear=true begin
        @parameters rho = 0.9 ctrend_p = 0.5
        @variables y, dy, a
        @shocks eps
        @equations begin
            y[t] = rho * y[t-1] + eps[t]
            dy[t] = y[t] - y[t-1] + ctrend_p
            a[t] = rho * a[t-1] + eps[t]
        end
    end

    sol_obs = solve(spec_obs; method=:gensys)
    @test is_determined(sol_obs)
    @test all(sol_obs.spec.steady_state .== 0.0)

    # C_sol should be nonzero for measurement equations
    @test norm(sol_obs.C_sol) > 0

    # Effective SS: y_ss = (I-G1)^{-1} * C_sol
    eff_ss = (I - sol_obs.G1) \ sol_obs.C_sol
    @test eff_ss[1] ≈ 0.0 atol=1e-8  # model var y: SS = 0
    @test eff_ss[2] ≈ ctrend atol=1e-8  # obs var dy: SS = ctrend
    @test eff_ss[3] ≈ 0.0 atol=1e-8  # model var a: SS = 0
end

@testset "Linear model C_sol includes the lead block (S-06 / #114)" begin
    # Pre-linearized forward-looking model with a constant:
    #   y_t = a·E[y_{t+1}] + b·y_{t-1} + c + eps  ⇒  SS: (1-a-b)·y = c.
    # Dropping f_lead gives the wrong SS c/(1-b); the correct SS is c/(1-a-b).
    a, b, c = 0.5, 0.3, 1.0
    spec_fwd = @model DSGEMod234Fwd linear=true begin
        @parameters a = 0.5 b = 0.3 c = 1.0
        @variables y
        @shocks eps
        @equations begin
            y[t] = a * y[t+1] + b * y[t-1] + c + eps[t]
        end
    end
    y_ss_correct = c / (1 - a - b)   # 5.0     = (f₀+f₁+f_lead)⁻¹C
    y_ss_wrong   = c / (1 - b)       # ≈1.4286 = (f₀+f₁)⁻¹C  (pre-fix, drops f_lead)
    @test !isapprox(y_ss_correct, y_ss_wrong; atol=1e-6)

    for method in (:gensys, :klein, :blanchard_kahn)
        sol = solve(spec_fwd; method=method)
        @test is_determined(sol)
        eff_ss = ((I - sol.G1) \ sol.C_sol)[1]
        @test eff_ss ≈ y_ss_correct atol=1e-8
        @test !isapprox(eff_ss, y_ss_wrong; atol=1e-6)
    end
end

@testset "Nonlinear model: linear field is false" begin
    spec = @model DSGEMod235 begin
        @parameters begin
            alpha = 0.36
            beta = 0.99
            delta = 0.025
            rho = 0.95
            sigma = 0.01
        end
        @variables Y, C, K, A
        @shocks eps
        @equations begin
            1/C[t] = beta * (1/C[t+1]) * (alpha * A[t+1] * K[t]^(alpha-1) + 1 - delta)
            Y[t] = A[t] * K[t-1]^alpha
            Y[t] = C[t] + K[t] - (1-delta)*K[t-1]
            log(A[t]) = rho * log(A[t-1]) + sigma * eps[t]
        end
        @steady_state begin
            local A_ss = 1.0
            local rk = 1.0/beta - 1.0 + delta
            local K_ss = (alpha * A_ss / rk)^(1/(1-alpha))
            local Y_ss = A_ss * K_ss^alpha
            local C_ss = Y_ss - delta * K_ss
            Y = Y_ss
            C = C_ss
            K = K_ss
            A = A_ss
        end
    end
    @test MacroEconometricModels._is_linear_economy(spec) == false
end

end # Linear model support

@testset "DIAG-05 logging, non-convergence & extrapolation warnings" begin
    M = MacroEconometricModels
    spec_ar = compute_steady_state(@model DSGEMod236 begin
        @parameters ρ = 0.9 σ = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end)

    # 1. Non-convergence @warn decoupled from verbose in PFI and Projection
    logs_pfi_nc, _ = Test.collect_test_logs() do
        pfi_solver(spec_ar; degree=3, max_iter=0, tol=1e-20, verbose=false)
    end
    @test any(l -> l.level == Logging.Warn && occursin("did not converge", string(l.message)), logs_pfi_nc)

    logs_proj_nc, _ = Test.collect_test_logs() do
        collocation_solver(spec_ar; degree=3, max_iter=0, tol=1e-20, verbose=false)
    end
    @test any(l -> l.level == Logging.Warn && occursin("did not converge", string(l.message)), logs_proj_nc)

    # 2. Per-iteration traces use @info when verbose=true (visible under default Info min_level)
    logs_pfi_v, _ = Test.collect_test_logs(min_level=Logging.Info) do
        pfi_solver(spec_ar; degree=3, max_iter=5, tol=1e-4, verbose=true)
    end
    @test !isempty(logs_pfi_v)
    @test all(l -> l.level == Logging.Info, logs_pfi_v)

    logs_pfi_q, _ = Test.collect_test_logs(min_level=Logging.Info) do
        pfi_solver(spec_ar; degree=3, max_iter=5, tol=1e-4, verbose=false)
    end
    @test isempty(logs_pfi_q)

    logs_proj_v, _ = Test.collect_test_logs(min_level=Logging.Info) do
        collocation_solver(spec_ar; degree=3, max_iter=5, tol=1e-4, verbose=true)
    end
    @test !isempty(logs_proj_v)
    @test all(l -> l.level == Logging.Info, logs_proj_v)

    # VFI verbose=true emits @info and non-convergence warns via _warn_nonconvergence
    spec_vfi = _vfi_rbc_spec()
    kw_vfi = _vfi_rbc_bellman(spec_vfi)
    logs_vfi_v, _ = Test.collect_test_logs(min_level=Logging.Info) do
        vfi_solver(spec_vfi; kw_vfi..., degree=3, n_grid=5, max_iter=2, howard_steps=0,
                   n_choice=9, tol=1e-20, verbose=true)
    end
    @test any(l -> l.level == Logging.Info && occursin("VFI iteration", string(l.message)), logs_vfi_v)
    @test any(l -> l.level == Logging.Warn && occursin("vfi_solver did not converge", string(l.message)), logs_vfi_v)

    # 3. Extrapolation warning: no maxlog=1 on single calls, once per matrix/simulate/irf call
    sol_proj = collocation_solver(spec_ar; degree=3, max_iter=10, tol=1e-6, verbose=false)
    big_x = [sol_proj.state_bounds[1, 2] * 2.0]
    X_big = repeat(reshape(big_x, 1, 1), 4, 1)

    logs_2x, _ = Test.collect_test_logs() do
        evaluate_policy(sol_proj, big_x)
        evaluate_policy(sol_proj, big_x)
    end
    @test count(l -> l.level == Logging.Warn && occursin("extrapolating", string(l.message)), logs_2x) == 2

    logs_mat, _ = Test.collect_test_logs() do
        evaluate_policy(sol_proj, X_big)
    end
    @test count(l -> l.level == Logging.Warn && occursin("extrapolating", string(l.message)), logs_mat) == 1

    # Shifted state_bounds so initial steady state is out of domain: simulate and irf warn at most once per call
    shifted_bounds = sol_proj.state_bounds .+ 100.0
    sol_shifted = M.ProjectionSolution{Float64}(
        sol_proj.coefficients, shifted_bounds, sol_proj.grid_type, sol_proj.degree,
        sol_proj.collocation_nodes, sol_proj.residual_norm, sol_proj.n_basis,
        sol_proj.multi_indices, sol_proj.quadrature, sol_proj.spec, sol_proj.linear,
        sol_proj.impact, sol_proj.steady_state, sol_proj.state_indices,
        sol_proj.control_indices, sol_proj.converged, sol_proj.iterations, sol_proj.method
    )
    rng = Random.Xoshiro(98201)
    logs_sim, _ = Test.collect_test_logs() do
        simulate(sol_shifted, 10; rng=rng)
    end
    @test count(l -> l.level == Logging.Warn && occursin("extrapolating", string(l.message)), logs_sim) == 1

    logs_irf, _ = Test.collect_test_logs() do
        irf(sol_shifted, 5; n_sim=10, rng=rng)
    end
    @test count(l -> l.level == Logging.Warn && occursin("extrapolating", string(l.message)), logs_irf) == 1
end

# =========================================================================
# 16. Forward-looking models: companion-QZ solvers (gensys / klein / bk)
# =========================================================================
# klein, blanchard_kahn, and solve(:gensys) all build on the shared companion-QZ
# core (_solve_qz_quadratic), so they produce the same correct solution for
# forward-looking models. solve(:gensys) keeps the undetermined-coefficients
# solver for G1/impact and takes its determinacy flag from the core.

# Asset-pricing model: forward-looking jump `p` priced off an AR(1) state `d`.
# p_t = (1/(1+r))·E_t[p_{t+1}] + (r/(1+r))·d_t ,  d_t = ρ·d_{t-1} + e_t.
# Closed form: p_t = r/((1+r)-ρ)·d_t = 0.2·d_t.
function _asset_pricing_spec()
    spec = @model testdsgecoverage43 begin
        @parameters r = 0.05 rho = 0.8
        @variables p, d
        @shocks e
        @equations begin
            p[t] = (1.0 / (1.0 + r)) * p[t+1] + (r / (1.0 + r)) * d[t]
            d[t] = rho * d[t-1] + e[t]
        end
    end
    return compute_steady_state(spec)
end

@testset "forward-looking: gensys UC two-phase solves correctly" begin
    spec = _asset_pricing_spec()
    sol = solve(spec; method=:gensys)
    @test sol.eu == [1, 1]
    # T159: kept — the impact ≈ + eigenvalue ≈ pins below guard the gensys solve.
    @test all(isfinite, sol.G1)
    @test all(isfinite, sol.impact)
    # A unit shock to e moves d by 1 and p by r/((1+r)-ρ) = 0.2 on impact.
    # Endogenous order is [p, d].
    @test sol.impact[2, 1] ≈ 1.0 atol = 1e-6   # d on impact
    @test sol.impact[1, 1] ≈ 0.2 atol = 1e-4   # p on impact
    # d follows AR(0.8); p tracks d, so the persistent root is ρ = 0.8
    @test maximum(abs.(sol.eigenvalues)) ≈ 0.8 atol = 1e-6
end


@testset "forward-looking: _solve_undetermined_coefficients converges" begin
    econ_ap = _asset_pricing_spec()
    cspec_ap = MacroEconometricModels._economy_to_compiled_spec(econ_ap.economy, econ_ap)
    uc = MacroEconometricModels._solve_undetermined_coefficients(cspec_ap)
    @test uc.converged
    # T159: kept — the stable-roots + quadratic-residual pins below guard UC.
    @test all(isfinite, uc.G1)
    @test all(isfinite, uc.impact)
    # G1 eigenvalues are the stable roots of the saddle system
    @test all(abs.(uc.eigenvalues) .< 1.0 + 1e-6)

    # UC G1 must satisfy the quadratic matrix equation it solves
    f0 = MacroEconometricModels._dsge_jacobian(cspec_ap, cspec_ap.steady_state, :current)
    f1 = MacroEconometricModels._dsge_jacobian(cspec_ap, cspec_ap.steady_state, :lag)
    fl = MacroEconometricModels._dsge_jacobian(cspec_ap, cspec_ap.steady_state, :lead)
    resid = (f0 + fl * uc.G1) * uc.G1 + f1
    @test maximum(abs.(resid)) < 1e-8
end

@testset "forward-looking: IRFs decay and match closed form" begin
    spec = _asset_pricing_spec()
    sol = solve(spec; method=:gensys)
    ir = irf(sol, 15)
    @test size(ir.values) == (15, 2, 1)
    # T159: kept — the p = 0.2d identity + decay pins below guard the IRF.
    @test all(isfinite, ir.values)
    # p_t = 0.2·d_t at every horizon for this model
    for h in 1:15
        @test ir.values[h, 1, 1] ≈ 0.2 * ir.values[h, 2, 1] atol = 1e-4
    end
    # d follows AR(0.8): response halves roughly every ~3 periods, -> decays
    @test abs(ir.values[15, 2, 1]) < abs(ir.values[1, 2, 1])
end

@testset "cross-solver: gensys == klein == bk on asset model" begin
    spec = _asset_pricing_spec()
    sol_g  = solve(spec; method=:gensys)
    sol_k  = solve(spec; method=:klein)
    sol_bk = solve(spec; method=:blanchard_kahn)

    @test sol_g.eu  == [1, 1]
    @test sol_k.eu  == [1, 1]
    @test sol_bk.eu == [1, 1]

    @test sol_k.G1      ≈ sol_g.G1     atol = 1e-6
    @test sol_k.impact  ≈ sol_g.impact atol = 1e-6
    @test sol_bk.G1     ≈ sol_g.G1     atol = 1e-6
    @test sol_bk.impact ≈ sol_g.impact atol = 1e-6

    # Closed form: p = 0.2·d ; endogenous order [p, d]
    @test sol_k.impact[2, 1] ≈ 1.0 atol = 1e-6
    @test sol_k.impact[1, 1] ≈ 0.2 atol = 1e-6
end

@testset "cross-solver: gensys == klein == bk on NK 3-equation" begin
    spec = @model testdsgecoverage44 begin
        @parameters begin
            β = 0.99
            κ = 0.3
            φ_π = 1.5
            φ_y = 0.125
            ρ_v = 0.5
            σ_v = 0.25
        end
        @variables π, y, i
        @shocks ε_v
        @equations begin
            π[t] = β * π[t+1] + κ * y[t]
            y[t] = y[t+1] - (i[t] - π[t+1]) + σ_v * ε_v[t]
            i[t] = φ_π * π[t] + φ_y * y[t] + ρ_v * ε_v[t]
        end
        @steady_state begin
            π = 0.0
            y = 0.0
            i = 0.0
        end
    end
    spec = compute_steady_state(spec)

    sol_g  = solve(spec; method=:gensys)
    sol_k  = solve(spec; method=:klein)
    sol_bk = solve(spec; method=:blanchard_kahn)

    @test is_determined(sol_g)
    @test sol_k.eu  == sol_g.eu
    @test sol_bk.eu == sol_g.eu
    @test sol_k.G1      ≈ sol_g.G1     atol = 1e-5
    @test sol_k.impact  ≈ sol_g.impact atol = 1e-5
    @test sol_bk.G1     ≈ sol_g.G1     atol = 1e-5
    @test sol_bk.impact ≈ sol_g.impact atol = 1e-5
end

# =========================================================================
# 17. parser.jl / display.jl -- linear: true declaration plumbing
# =========================================================================
@testset "@model linear=true/false/error" begin
    e_lin = @model testdsgecoverage45a linear=true begin
        @parameters rho = 0.9
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    e_nonlin = @model testdsgecoverage45b linear=false begin
        @parameters rho = 0.9
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    @test MacroEconometricModels._is_linear_economy(e_lin) === true
    @test MacroEconometricModels._is_linear_economy(e_nonlin) === false
    @test_throws LoadError @eval @model testdsgecoverage45c linear=maybe begin
        @parameters rho = 0.9
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
end

# =========================================================================
# 18. _solve_qz_quadratic -- companion-QZ solver of f_lead·G² + f_0·G + f_1 = 0
# =========================================================================
@testset "_solve_qz_quadratic: AR(1) backward model" begin
    # y_t = 0.9 y_{t-1} + ε ; residual f = y_t - 0.9 y_{t-1} - ε
    f_0 = reshape([1.0], 1, 1)
    f_1 = reshape([-0.9], 1, 1)
    f_lead = reshape([0.0], 1, 1)
    f_ε = reshape([-1.0], 1, 1)
    r = MacroEconometricModels._solve_qz_quadratic(f_0, f_1, f_lead, f_ε)
    @test r.eu == [1, 1]
    @test r.n_stable == 1
    @test r.G[1, 1] ≈ 0.9 atol = 1e-10
    @test r.impact[1, 1] ≈ 1.0 atol = 1e-10
    @test r.residual < 1e-8
end

@testset "_solve_qz_quadratic: purely forward model" begin
    # x_t = 0.5 E_t[x_{t+1}] + ε ; f = x_t - 0.5 x_{t+1} - ε
    f_0 = reshape([1.0], 1, 1)
    f_1 = reshape([0.0], 1, 1)
    f_lead = reshape([-0.5], 1, 1)
    f_ε = reshape([-1.0], 1, 1)
    r = MacroEconometricModels._solve_qz_quadratic(f_0, f_1, f_lead, f_ε)
    @test r.eu == [1, 1]            # determinate: stable solvent G = 0
    @test r.n_stable == 1
    @test r.G[1, 1] ≈ 0.0 atol = 1e-10
    @test r.impact[1, 1] ≈ 1.0 atol = 1e-10
    @test r.residual < 1e-8
end

@testset "_solve_qz_quadratic: explosive model" begin
    # y_t = 1.5 y_{t-1} + ε ; no forward var, root 1.5 outside unit circle
    f_0 = reshape([1.0], 1, 1)
    f_1 = reshape([-1.5], 1, 1)
    f_lead = reshape([0.0], 1, 1)
    f_ε = reshape([-1.0], 1, 1)
    r = MacroEconometricModels._solve_qz_quadratic(f_0, f_1, f_lead, f_ε)
    @test r.n_stable == 0
    @test r.eu == [0, 0]           # no stable solution
end

@testset "_solve_qz_quadratic: indeterminate (n_stable > n)" begin
    # x_t = 2·E_t[x_{t+1}] ; f = x_t - 2·x_{t+1}. Forward root 0.5 is stable, so the
    # 2-root companion {0, 0.5} has 2 stable roots for n=1 ⇒ indeterminate.
    f_0 = reshape([1.0], 1, 1)
    f_1 = reshape([0.0], 1, 1)
    f_lead = reshape([-2.0], 1, 1)
    f_ε = reshape([-1.0], 1, 1)
    r = MacroEconometricModels._solve_qz_quadratic(f_0, f_1, f_lead, f_ε)
    @test r.n_stable == 2
    @test r.eu == [1, 0]
end

@testset "_solve_qz_quadratic: forward jump + backward state (asset model)" begin
    # p_t = (1/(1+r)) E_t[p_{t+1}] + (r/(1+r)) d_t ;  d_t = ρ d_{t-1} + e
    # Order [p, d]. Closed form: p = 0.2 d, d AR(0.8). r=0.05, ρ=0.8.
    rr = 0.05; ρ = 0.8; β = 1 / (1 + rr); κ = rr / (1 + rr)
    # residuals: f1 = p_t - β p_{t+1} - κ d_t ; f2 = d_t - ρ d_{t-1} - e
    f_0 = [1.0  -κ; 0.0  1.0]          # ∂f/∂y_t
    f_1 = [0.0   0.0; 0.0  -ρ]         # ∂f/∂y_{t-1}
    f_lead = [-β  0.0; 0.0  0.0]       # ∂f/∂y_{t+1}
    f_ε = reshape([0.0, -1.0], 2, 1)   # ∂f/∂ε
    r = MacroEconometricModels._solve_qz_quadratic(f_0, f_1, f_lead, f_ε)
    @test r.eu == [1, 1]
    @test r.n_stable == 2
    @test r.residual < 1e-8
    # impact: d responds 1, p responds 0.2
    @test r.impact[2, 1] ≈ 1.0 atol = 1e-6
    @test r.impact[1, 1] ≈ 0.2 atol = 1e-6
    # G eigenvalues are {0, 0.8}
    @test maximum(abs.(eigvals(r.G))) ≈ 0.8 atol = 1e-6
end
end
