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

# Shared RBC / stochastic-growth spec and Bellman primitives for the VFI suite.
# State x = [k_{t-1}, a_t] (matches linearization state_indices = [:k, :a]).
# Control is consumption. Next capital is residual from the resource constraint.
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


@testset "Value Function Iteration" begin

    spec = _vfi_rbc_spec()
    kw = _vfi_rbc_bellman(spec)
    sol = vfi_solver(spec; kw..., degree=3, n_grid=8, max_iter=200, howard_steps=10,
                     n_choice=17, verbose=false)
    x_ss = spec.values[sol.state_indices]

@testset "@model @optimize Bellman fields fill vfi_solver kwargs" begin
    econ_opt = @model DSGEMod212 begin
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
            a[t] = ρ * a[t-1] + σ * ε[t]
        end
        @optimize begin
            @objective discount=β flow=log(c[t])
            @choose c, k
            @subject_to begin
                :budget => c[t] + k[t] = exp(a[t]) * k[t-1]^α + (1 - δ) * k[t-1]
            end
        end
    end
    @test econ_opt.compiled.optimize !== nothing
    @test econ_opt.compiled.optimize.choices == [:c, :k]
    econ_opt2 = update_params(econ_opt, :β => 0.985)
    @test econ_opt2.compiled.optimize !== nothing
    @test econ_opt2.compiled.optimize.choices == [:c, :k]
end

@testset "@model @optimize compound utility: CRRA (MSR-12)" begin
    # @testset is a soft local scope: `sol =` / `spec =` would clobber the
    # hoisted log-utility solve used by the rest of this file.
    econ_crra = @model DSGEMod213 begin
        @parameters begin
            β = 0.99
            α = 0.36
            δ = 0.025
            ρ = 0.95
            σ = 0.007
            γ = 1.01
        end
        @variables c, k, a
        @shocks ε
        @equations begin
            a[t] = ρ * a[t-1] + σ * ε[t]
        end
        @optimize begin
            @objective discount=β flow=(c[t]^(1 - γ) / (1 - γ))
            @choose c, k
            @subject_to begin
                :budget => c[t] + k[t] = exp(a[t]) * k[t-1]^α + (1 - δ) * k[t-1]
            end
        end
    end
    ss_crra = compute_steady_state(econ_crra)
    sol_crra = solve(econ_crra; ss=ss_crra, method=:vfi, degree=3, n_grid=8,
                     max_iter=200, howard_steps=10, n_choice=17, verbose=false)
    @test sol_crra.converged
    x_ss_crra = ss_crra.values[sol_crra.state_indices]
    @test isfinite(evaluate_policy(sol_crra, x_ss_crra)[1])
    @test evaluate_policy(sol_crra, x_ss_crra)[1] > 0  # T159: CRRA consumption is positive at an interior SS (exact)
end

@testset "@model @optimize utility: unknown symbol (MSR-12)" begin
    err = try
        @eval @model DSGEMod214 begin
            @parameters β = 0.99
            @variables c, k
            @shocks ε
            @equations begin
                k[t] = 0.9 * k[t-1] + ε[t]
            end
            @optimize begin
                @objective discount=β flow=log(Q[t])
                @choose c
                @subject_to begin
                    :budget => c[t] + k[t] = k[t-1]
                end
            end
        end
        error("should have thrown")
    catch e
        e
    end
    @test occursin("Q", sprint(showerror, err))
end

@testset "Euler-only spec errors and names pfi_solver" begin
    spec_ar = @model DSGEMod215 begin
        @parameters ρ = 0.9 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec_ar = compute_steady_state(spec_ar)
    err = try
        vfi_solver(spec_ar)
        error("vfi_solver should have thrown")
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("pfi_solver", sprint(showerror, err))
    @test occursin("utility", sprint(showerror, err))
    err2 = try
        solve(spec_ar; method=:vfi)
        error("solve(:vfi) should have thrown")
    catch e
        e
    end
    @test err2 isa ArgumentError
    @test occursin("pfi_solver", sprint(showerror, err2))
end

@testset "Smolyak VFI solves the RBC (#819)" begin
    # Supersedes the pre-#819 guard (grid=:smolyak threw ArgumentError).
    sol_s = vfi_solver(spec; kw..., degree=3, n_grid=8, grid=:smolyak, smolyak_mu=2,
                       max_iter=200, howard_steps=10, n_choice=17, tol=1e-6,
                       verbose=false)
    @test sol_s.converged
    @test sol_s.grid_type == :smolyak
    @test size(sol_s.collocation_nodes, 1) == 13       # N(2,2)
    @test sol_s.n_basis == 13
    @test size(sol_s.smolyak_levels) == (6, 2)
    @test size(sol_s.value_fn) == (13, 1)
    # T159: kept — converged-solver smoke; grid dims pinned above.
    @test all(isfinite, sol_s.value_fn)
    v_ss = evaluate_value(sol_s, x_ss)
    @test isfinite(v_ss)
    # T159: Smolyak vs tensor VFI agree at SS (observed 4.9% — different grids, same Bellman problem).
    @test abs(v_ss - evaluate_value(sol, x_ss)) / abs(evaluate_value(sol, x_ss)) < 0.10
    nodes_s = physical_nodes(sol_s)
    @test size(nodes_s) == size(sol_s.collocation_nodes)
    @test all(-1 .<= sol_s.collocation_nodes .<= 1)
    # T159: kept — collocation-node smoke; the SS agreement above guards accuracy.
    @test isfinite(evaluate_value(sol_s, nodes_s[1, :]))
    y_ss = evaluate_policy(sol_s, x_ss)
    # T159: kept — the 0 < c < 10 pin below guards policy sanity.
    @test all(isfinite, y_ss)
    @test 0 < y_ss[1] < 10
end

@testset "Growth model stores V and converges" begin
    @test sol isa MacroEconometricModels.ProjectionSolution
    @test sol.converged
    @test sol.method == :vfi
    @test !isempty(sol.value_fn)
    @test !isempty(sol.value_coefficients)
    @test all(isfinite, sol.value_fn)
    @test !all(iszero, sol.value_fn)
    @test all(sol.value_fn .> 0)  # T159: log-utility RBC with c_ss > 1 ⇒ V > 0 everywhere (observed range [77, 112])
end

@testset "evaluate_value and V increasing in capital" begin
    v_ss = evaluate_value(sol, x_ss)
    # T159: kept — the monotonicity + lower-bound pins below guard V shape.
    @test isfinite(v_ss)
    k_ss = x_ss[1]
    v_lo = evaluate_value(sol, [0.95 * k_ss, 0.0])
    v_hi = evaluate_value(sol, [1.05 * k_ss, 0.0])
    @test v_hi > v_lo
    cspec_vfi = MacroEconometricModels._economy_to_compiled_spec(spec.economy, spec)
    @test v_ss > log(spec.values[1]) / (1 - cspec_vfi.param_values[:β]) * 0.25
end

@testset "#829 collocation_nodes are Chebyshev coords; physical_nodes are levels" begin
    nodes_u = sol.collocation_nodes
    @test all(-1 .<= nodes_u .<= 1)
    nodes_p = physical_nodes(sol)
    @test size(nodes_p) == size(nodes_u)
    lo = sol.state_bounds[:, 1]
    hi = sol.state_bounds[:, 2]
    for j in 1:size(nodes_p, 1)
        for d in 1:size(nodes_p, 2)
            @test lo[d] - 1e-10 <= nodes_p[j, d] <= hi[d] + 1e-10
        end
        # T159: kept — per-node smoke; the coordinate-mapping ≈ below is the test's real pin.
        @test isfinite(evaluate_value(sol, nodes_p[j, :]))
    end
    @test nodes_p ≈ MacroEconometricModels._scale_from_unit(nodes_u, sol.state_bounds)
end

@testset "Bellman residual is small after Howard PE" begin
    cspec_vfi = MacroEconometricModels._economy_to_compiled_spec(spec.economy, spec)
    β = cspec_vfi.param_values[:β]
    θ = cspec_vfi.param_values
    n_eps = cspec_vfi.n_exog
    Sigma_e = Matrix{Float64}(I, n_eps, n_eps)
    qn, qw = MacroEconometricModels._gauss_hermite_scaled(5, Sigma_e)
    max_res = 0.0
    for j in 1:size(sol.collocation_nodes, 1)
        z = sol.collocation_nodes[j, :]
        x = MacroEconometricModels._scale_from_unit(reshape(z, 1, :), sol.state_bounds)[1, :]
        y = evaluate_policy(sol, x)
        c = y[1]
        ev = 0.0
        for q in 1:length(qw)
            iszero(qw[q]) && continue
            ε = qn[q, :]
            xp = kw.transition(x, [c], ε, θ)
            ev += qw[q] * evaluate_value(sol, xp)
        end
        max_res = max(max_res, abs(evaluate_value(sol, x) - (log(c) + β * ev)))
    end
    # Residual uses the exported Chebyshev policy, not the native grid policy,
    # so it is larger than the iteration tolerance on V.
    @test max_res < 0.03
end

@testset "VFI policy agrees with PFI near SS (a = 0)" begin
    sol_p = pfi_solver(spec; degree=3, damping=0.5, max_iter=200, verbose=false)
    @test sol.converged
    k_ss = x_ss[1]
    for k in (0.97 * k_ss, k_ss, 1.03 * k_ss)
        y_v = evaluate_policy(sol, [k, 0.0])
        y_p = evaluate_policy(sol_p, [k, 0.0])
        @test abs(y_v[1] - y_p[1]) / max(abs(y_p[1]), 1e-8) < 0.08
    end
end

@testset "Howard PE reduces iteration count" begin
    sol0 = vfi_solver(spec; kw..., degree=3, n_grid=8, max_iter=250, howard_steps=0,
                      n_choice=17, verbose=false)
    @test sol.converged
    @test sol.iterations < sol0.iterations
    @test abs(evaluate_policy(sol0, x_ss)[1] - evaluate_policy(sol, x_ss)[1]) /
          evaluate_policy(sol0, x_ss)[1] < 0.05
end

@testset "solve(; method=:vfi) forwards Bellman kwargs" begin
    sol_solve = solve(spec; method=:vfi, kw..., degree=3, n_grid=8, max_iter=200,
                      howard_steps=10, n_choice=17, verbose=false)
    @test sol_solve isa ProjectionSolution
    @test sol_solve.method == :vfi
    @test sol_solve.converged
end

@testset "VFI show() and simulate/irf" begin
    io = IOBuffer()
    show(io, sol)
    output = String(take!(io))
    @test occursin("Converged", output)
    @test occursin("Value", output) || occursin("VFI", output) || occursin("value", output)

    # One shared rng ⇒ same stream as the old seed!(42)
    rng = Random.Xoshiro(42)
    Y_sim = simulate(sol, 40; rng=rng)
    @test size(Y_sim) == (40, 3)
    # T159: kept — the c > 0 pin below guards simulation sanity.
    @test all(isfinite, Y_sim)
    @test all(Y_sim[:, 1] .> 0)   # consumption

    irfs = irf(sol, 6; n_sim=8, rng=rng)
    @test irfs isa ImpulseResponse
    @test size(irfs.values, 1) == 6
    @test size(irfs.values, 2) == 3
end

@testset "VFI infers transition and bounds from @model @optimize (#658)" begin
    econ_inf = @model DSGEMod216 begin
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
            a[t] = ρ * a[t-1] + σ * ε[t]
        end
        @optimize begin
            @objective discount=β flow=log(c[t])
            @choose c, k
            @subject_to begin
                :budget => c[t] + k[t] = exp(a[t]) * k[t-1]^α + (1 - δ) * k[t-1]
            end
        end
    end
    ss_inf = compute_steady_state(econ_inf)
    sol_def = solve(econ_inf; ss=ss_inf, method=:vfi, degree=3, n_grid=8, max_iter=200,
                    howard_steps=10, n_choice=17, verbose=false)
    @test sol_def isa ProjectionSolution
    @test sol_def.method == :vfi
    @test sol_def.converged

    # Also test internal _CompiledSpec next_state=:residual inference path
    econ_res = @model DSGEMod216Res begin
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
            :euler => 1 / c[t] = β * (1 / c[t+1]) * (α * exp(a[t+1]) * k[t]^(α - 1) + 1 - δ)
            c[t] + k[t] = exp(a[t]) * k[t-1]^α + (1 - δ) * k[t-1]
            a[t] = ρ * a[t-1] + σ * ε[t]
        end
    end
    ss_res = compute_steady_state(econ_res)
    ce_res = MacroEconometricModels._ensure_compiled(econ_res)
    cspec_res = MacroEconometricModels._compiled_spec_from_ir(
        econ_res.ir, ce_res, ss_res.params, ss_res.values;
        bellman_utility=log, bellman_beta=:β, bellman_consumption=:c, bellman_controls=[:c])
    sol_res = vfi_solver(cspec_res; next_state=:residual, degree=3, n_grid=8,
                         max_iter=200, howard_steps=10, n_choice=17, verbose=false)
    @test sol_res.converged
    @test sol_res.method == :vfi
    x_ss_i = ss_res.values[sol_res.state_indices]
    c_res = evaluate_policy(sol_res, x_ss_i)[1]
    c_def = evaluate_policy(sol_def, ss_inf.values[sol_def.state_indices])[1]
    c_pfi = evaluate_policy(pfi_solver(ss_res; degree=3, max_iter=80, verbose=false),
                            ss_res.values[sol_res.state_indices])[1]
    @test abs(c_def - c_pfi) / max(abs(c_pfi), 1e-8) < 0.05
    c_exp = evaluate_policy(sol, x_ss)[1]
    @test abs(c_res - c_exp) / max(abs(c_exp), 1e-8) < 0.15
    x_hi = copy(x_ss_i); x_hi[1] *= 1.1
    x_hi_inf = copy(ss_inf.values[sol_def.state_indices]); x_hi_inf[1] *= 1.1
    @test abs(evaluate_policy(sol_def, x_hi_inf)[1] - evaluate_policy(sol_res, x_hi)[1]) /
          max(abs(evaluate_policy(sol_res, x_hi)[1]), 1e-8) < 0.10
end

@testset "VFI :linear throws when G1 ignores controls (MSR-01)" begin
    econ_lin = @model DSGEMod217 begin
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
            :euler => 1 / c[t] = β * (1 / c[t+1]) * (α * exp(a[t+1]) * k[t]^(α - 1) + 1 - δ)
            c[t] + k[t] = exp(a[t]) * k[t-1]^α + (1 - δ) * k[t-1]
            a[t] = ρ * a[t-1] + σ * ε[t]
        end
    end
    ss_lin = compute_steady_state(econ_lin)
    ce_lin = MacroEconometricModels._ensure_compiled(econ_lin)
    spec_lin = MacroEconometricModels._compiled_spec_from_ir(
        econ_lin.ir, ce_lin, ss_lin.params, ss_lin.values;
        bellman_utility=log, bellman_beta=:β, bellman_consumption=:c, bellman_controls=[:c])
    err = try
        vfi_solver(spec_lin; next_state=:linear, degree=3, n_grid=6, max_iter=2)
        error("should have thrown")
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin(":residual", sprint(showerror, err)) ||
          occursin("transition=", sprint(showerror, err))
end

@testset "VFI NaN value cannot converge (MSR-15)" begin
    spec_nan = _vfi_rbc_spec()
    kw_nan = _vfi_rbc_bellman(spec_nan)
    sol_nan = vfi_solver(spec_nan; kw_nan..., utility = c -> NaN, degree=3, n_grid=6,
                         max_iter=3, howard_steps=0, n_choice=5, verbose=false)
    @test sol_nan.converged == false
end

@testset "VFI :residual without defines throws (#658)" begin
    econ_nd = @model DSGEMod218 begin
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
    ss_nd = compute_steady_state(econ_nd)
    ce_nd = MacroEconometricModels._ensure_compiled(econ_nd)
    spec_nd = MacroEconometricModels._compiled_spec_from_ir(
        econ_nd.ir, ce_nd, ss_nd.params, ss_nd.values;
        bellman_utility=log, bellman_beta=:β, bellman_consumption=:c, bellman_controls=[:c])
    err = try
        vfi_solver(spec_nd; next_state=:residual, degree=3, n_grid=6, max_iter=2)
        error("vfi_solver should have thrown")
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("defines", sprint(showerror, err))
end

@testset "VFI threaded matches sequential" begin
    # Same budget as the hoisted solve. 150/8 misses ||ΔV||_∞ < 1e-8 on
    # Ubuntu OpenBLAS (macOS/Windows still converge).
    sol_seq = vfi_solver(spec; kw..., degree=3, n_grid=8, max_iter=250, howard_steps=10,
                         n_choice=17, threaded=false, verbose=false)
    sol_par = vfi_solver(spec; kw..., degree=3, n_grid=8, max_iter=250, howard_steps=10,
                         n_choice=17, threaded=true, verbose=false)
    @test sol_seq.converged
    @test sol_par.converged
    @test abs(evaluate_policy(sol_seq, x_ss)[1] - evaluate_policy(sol_par, x_ss)[1]) < 1e-6
    @test abs(evaluate_value(sol_seq, x_ss) - evaluate_value(sol_par, x_ss)) < 1e-6
end

end # Value Function Iteration
