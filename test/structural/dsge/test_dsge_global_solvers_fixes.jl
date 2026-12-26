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

const _MEM_GS = MacroEconometricModels

@testset "DSGE Global Solvers Fixes (#1059, #1060, #1061, #1062)" begin

# =============================================================================
# #1061: Linear Parity & i.i.d. (ρ = 0) Shock Timing across Projection, PFI,
#        simulate(::ProjectionSolution), and irf(::ProjectionSolution)
# =============================================================================
@testset "#1061: Linear AR(1) and i.i.d. (ρ = 0) simulate/irf parity" begin
    spec_base = @model GSFixAR1 begin
        @parameters ρ = 0.85 σ = 0.02
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    # (a) Persistent AR(1) state model (ρ = 0.85)
    spec = compute_steady_state(spec_base)
    sol_lin = solve(spec; method=:gensys)
    sol_proj = solve(spec; method=:projection, degree=4, verbose=false)
    sol_pfi = solve(spec; method=:pfi, degree=4, verbose=false)

    @test sol_proj.converged
    @test sol_pfi.converged

    # Zero-shock lagged-state policy contract: g(x_{t-1}) ≈ G1 * x_{t-1}
    for x_val in (-0.03, 0.0, 0.03)
        y_ref = sol_lin.G1[1, 1] * x_val
        @test evaluate_policy(sol_proj, [x_val])[1] ≈ y_ref atol=1e-7
        @test evaluate_policy(sol_pfi, [x_val])[1] ≈ y_ref atol=1e-7
    end

    # Exact simulation parity at EVERY t = 1..30 (including t = 1!)
    rng = Random.Xoshiro(1061)
    shocks = randn(rng, 30, 1) * 0.5   # keep inside approximation box
    Y_lin = simulate(sol_lin, 30; shock_draws=shocks)
    Y_proj = simulate(sol_proj, 30; shock_draws=shocks)
    Y_pfi = simulate(sol_pfi, 30; shock_draws=shocks)
    @test Y_proj ≈ Y_lin atol=1e-6
    @test Y_pfi ≈ Y_lin atol=1e-6
    @test Y_proj[1, 1] ≈ 0.02 * shocks[1, 1] atol=1e-7
    @test Y_pfi[1, 1] ≈ 0.02 * shocks[1, 1] atol=1e-7

    # Exact IRF parity at h = 1 (impact = σ, NOT ρ*σ) and all horizons h = 1..10
    ir_lin = irf(sol_lin, 10)
    rng = Random.Xoshiro(10610)
    ir_proj = irf(sol_proj, 10; n_sim=40, rng=rng)
    rng = Random.Xoshiro(10610)
    ir_pfi = irf(sol_pfi, 10; n_sim=40, rng=rng)
    @test ir_proj.values[:, 1, 1] ≈ ir_lin.values[:, 1, 1] atol=1e-6
    @test ir_pfi.values[:, 1, 1] ≈ ir_lin.values[:, 1, 1] atol=1e-6
    @test ir_proj.values[1, 1, 1] ≈ 0.02 atol=1e-8
    @test ir_pfi.values[1, 1, 1] ≈ 0.02 atol=1e-8

    # Deterministic h = 1 independent of rng
    rng = Random.Xoshiro(9999)
    ir_proj2 = irf(sol_proj, 10; n_sim=15, rng=rng)
    @test ir_proj.values[1, 1, 1] ≈ ir_proj2.values[1, 1, 1] atol=1e-12

    # (b) Model with an i.i.d. (ρ = 0) shock variable alongside a persistent state
    spec_iid = compute_steady_state(@model GSFixIID begin
        @parameters ρ = 0.85 σ_x = 0.02 σ_z = 0.03
        @variables x, z
        @shocks ε_x, ε_z
        @equations begin
            x[t] = ρ * x[t-1] + σ_x * ε_x[t]
            z[t] = 0.5 * x[t] + σ_z * ε_z[t]
        end
        @steady_state begin
            x = 0.0
            z = 0.0
        end
    end)
    sol_lin_iid = solve(spec_iid; method=:gensys)
    sol_proj_iid = solve(spec_iid; method=:projection, degree=3, scale=4.0, verbose=false)
    sol_pfi_iid = solve(spec_iid; method=:pfi, degree=3, scale=4.0, verbose=false)
    @test sol_proj_iid.converged && sol_pfi_iid.converged

    rng = Random.Xoshiro(10612)
    shocks2 = randn(rng, 25, 2) * 0.5
    @test simulate(sol_proj_iid, 25; shock_draws=shocks2) ≈ simulate(sol_lin_iid, 25; shock_draws=shocks2) atol=1e-6
    @test simulate(sol_pfi_iid, 25; shock_draws=shocks2) ≈ simulate(sol_lin_iid, 25; shock_draws=shocks2) atol=1e-6

    ir_lin_iid = irf(sol_lin_iid, 8)
    rng = Random.Xoshiro(10613)
    ir_proj_iid = irf(sol_proj_iid, 8; n_sim=30, rng=rng)
    # i.i.d. shock ε_z hits z by full σ_z = 0.03 at h = 1 and decays to 0 at h >= 2
    @test ir_proj_iid.values[1, 2, 2] ≈ 0.03 atol=1e-8
    @test maximum(abs, ir_proj_iid.values[2:end, 2, 2]) < 1e-6
    @test ir_proj_iid.values ≈ ir_lin_iid.values atol=1e-6
end

# =============================================================================
# #1061: Jensen's Inequality — Nonlinear CRRA RBC Precautionary Saving
# =============================================================================
@testset "#1061: CRRA RBC precautionary saving matches Order-2 perturbation" begin
    spec = @model GSFixCRRARBC begin
        @parameters begin
            β = 0.99
            α = 0.36
            δ = 0.025
            γ = 5.0
            ρ = 0.9
            σ = 0.03
        end
        @variables c, k, a
        @shocks ε
        @equations begin
            c[t]^(-γ) = β * c[t+1]^(-γ) * (α * exp(a[t+1]) * k[t]^(α - 1) + 1 - δ)
            c[t] + k[t] = exp(a[t]) * k[t-1]^α + (1 - δ) * k[t-1]
            a[t] = ρ * a[t-1] + σ * ε[t]
        end
    end
    spec = compute_steady_state(spec)

    sol_proj = solve(spec; method=:projection, degree=6, n_quad=5, tol=1e-7, max_iter=50, verbose=false)
    sol_pfi = solve(spec; method=:pfi, degree=6, n_quad=5, damping=0.8, howard_steps=5,
                    tol=1e-7, max_iter=200, verbose=false)
    sol_ce = solve(spec; method=:pfi, degree=6, n_quad=5, next_state=:policy, damping=0.8,
                   howard_steps=5, tol=1e-7, max_iter=200, verbose=false)
    sol_pert2 = solve(spec; method=:perturbation, order=2)

    @test sol_proj.converged
    @test sol_pfi.converged
    @test sol_ce.converged

    x_ss = spec.values[sol_proj.state_indices]
    c_ss = spec.values[1]
    k_ss = spec.values[2]

    y_proj_ss = evaluate_policy(sol_proj, x_ss)
    y_pfi_ss = evaluate_policy(sol_pfi, x_ss)
    y_ce_ss = evaluate_policy(sol_ce, x_ss)

    Δc_proj = y_proj_ss[1] - c_ss
    Δk_proj = y_proj_ss[2] - k_ss
    Δc_pfi = y_pfi_ss[1] - c_ss
    Δk_pfi = y_pfi_ss[2] - k_ss
    Δc_ce = y_ce_ss[1] - c_ss
    c_ctrl_pos = findfirst(==(1), sol_pert2.control_indices)
    Δc_pert2 = 0.5 * sol_pert2.gσσ[c_ctrl_pos]

    # True nonlinear stochastic solution exhibits precautionary saving: c(x_ss) < c_ss, k'(x_ss) > k_ss
    @test Δc_pert2 < -1e-4
    @test Δc_proj < -1e-4
    @test Δc_pfi < -1e-4
    @test Δk_proj > 1e-4
    @test Δk_pfi > 1e-4
    # Certainty-equivalent (:policy) has virtually zero precautionary shift at deterministic SS
    @test abs(Δc_ce) < 0.1 * abs(Δc_proj)
    # Collocation and PFI agree closely with each other and match Order-2 perturbation sign & scale
    @test isapprox(Δc_proj, Δc_pfi; rtol=0.05)
    @test 0.3 < Δc_proj / Δc_pert2 < 3.0

    # max_euler_error integrates residuals (detects CE error cleanly)
    rng = Random.Xoshiro(10611)
    err_proj = max_euler_error(sol_proj; n_test=100, rng=rng)
    rng = Random.Xoshiro(10611)
    err_ce = max_euler_error(sol_ce; n_test=100, rng=rng)
    @test err_proj < 1e-2
    @test err_proj < err_ce
end

# =============================================================================
# #1062: Analytical AD Collocation Jacobian, Matrix-Free GMRES, & Safeguarded
#        Thin-QR Anderson Acceleration
# =============================================================================
@testset "#1062: Analytical AD collocation Jacobian matches finite differences" begin
    spec = @model GSFixJacCheck begin
        @parameters begin
            β = 0.99
            α = 0.36
            δ = 0.025
            ρ = 0.9
            σ = 0.01
        end
        @variables c, k, a
        @shocks ε
        @equations begin
            1 / c[t] = β * (1 / c[t+1]) * (α * exp(a[t+1]) * k[t]^(α - 1) + 1 - δ)
            c[t] + k[t] = exp(a[t]) * k[t-1]^α + (1 - δ) * k[t-1]
            a[t] = ρ * a[t-1] + σ * ε[t]
        end
    end
    spec_ss = compute_steady_state(spec)
    cspec = _MEM_GS._economy_to_compiled_spec(spec_ss.economy, spec_ss)
    ld = linearize(cspec)
    state_idx, control_idx = _MEM_GS._state_control_indices(ld)
    res1 = _MEM_GS._gensys_qz(cspec, ld)
    sb = Matrix{Float64}(_MEM_GS._compute_state_bounds(cspec, ld, state_idx, 3.0; result_1st=res1))
    nodes_u, mi = _MEM_GS._tensor_grid(length(state_idx), 2)
    nodes_p = Matrix{Float64}(_MEM_GS._scale_from_unit(nodes_u, sb))
    B = Matrix{Float64}(_MEM_GS._chebyshev_basis_multi(nodes_u, mi))
    qn, qw = _MEM_GS._gauss_hermite_scaled(3, Matrix{Float64}(I, 1, 1))
    ctx = _MEM_GS._build_dsge_kernel_ctx(cspec)

    n_vars = cspec.n_endog
    n_basis = size(mi, 1)
    Y_init = (nodes_p .- transpose(cspec.steady_state[state_idx])) * transpose(res1.G[:, state_idx])
    c0 = vec(Matrix{Float64}(transpose(B \ Y_init)))

    J_cur_eff, J_lead, B_prime = _MEM_GS._collocation_jacobian_blocks(
        c0, n_vars, n_basis, B, nodes_p, state_idx, cspec,
        Matrix{Float64}(qn), Vector{Float64}(qw), sb, mi, cspec.steady_state,
        res1.impact, ctx; threaded=false)
    J_ad = _MEM_GS._assemble_collocation_jacobian(J_cur_eff, J_lead, B, B_prime, ctx.any_lead)

    # Central finite-difference Jacobian of _collocation_residual
    h = 1e-6
    J_fd = zeros(Float64, size(J_ad))
    for i in eachindex(c0)
        cp = copy(c0); cp[i] += h
        cm = copy(c0); cm[i] -= h
        Rp = _MEM_GS._collocation_residual(cp, n_vars, n_basis, B, nodes_p, state_idx, control_idx,
                                           cspec, Matrix{Float64}(qn), Vector{Float64}(qw),
                                           sb, mi, cspec.steady_state, res1.impact; ctx=ctx)
        Rm = _MEM_GS._collocation_residual(cm, n_vars, n_basis, B, nodes_p, state_idx, control_idx,
                                           cspec, Matrix{Float64}(qn), Vector{Float64}(qw),
                                           sb, mi, cspec.steady_state, res1.impact; ctx=ctx)
        J_fd[:, i] = (Rp .- Rm) ./ (2h)
    end

    @test maximum(abs, J_ad .- J_fd) < 1e-5
    @test isapprox(J_ad, J_fd; rtol=1e-5, atol=1e-6)
end

@testset "#1062: Matrix-free GMRES & large collocation system (n_residuals > 500)" begin
    # Direct _gmres_solve! test on nonsymmetric matrix
    rng = Random.Xoshiro(1062)
    n_g = 60
    A = Matrix{Float64}(3.0I, n_g, n_g) .+ 0.2 .* randn(rng, n_g, n_g)
    x_true = randn(rng, n_g)
    b = A * x_true
    x_sol = zeros(Float64, n_g)
    _, ok = _MEM_GS._gmres_solve!(x_sol, (y, v) -> mul!(y, A, v), b; rtol=1e-10)
    @test ok
    @test norm(x_sol - x_true) < 1e-8

    # End-to-end collocation triggering GMRES path: 3 vars × 13^2 = 507 > 500 residuals
    spec = @model GSFixLargeColloc begin
        @parameters begin
            β = 0.99
            α = 0.36
            δ = 0.025
            ρ = 0.9
            σ = 0.01
        end
        @variables c, k, a
        @shocks ε
        @equations begin
            1 / c[t] = β * (1 / c[t+1]) * (α * exp(a[t+1]) * k[t]^(α - 1) + 1 - δ)
            c[t] + k[t] = exp(a[t]) * k[t-1]^α + (1 - δ) * k[t-1]
            a[t] = ρ * a[t-1] + σ * ε[t]
        end
    end
    spec = compute_steady_state(spec)
    sol_big = collocation_solver(spec; grid=:tensor, degree=12, n_quad=3, tol=1e-5, max_iter=20, verbose=false)
    @test sol_big.n_basis == 169
    @test sol_big.converged
    @test sol_big.residual_norm < 1e-5
end

@testset "#1062: Safeguarded thin-QR Anderson acceleration" begin
    # Ill-conditioned linear contraction: thin QR avoids DR'DR condition squaring
    A_fp = [0.85 0.0; 0.0 0.85 + 1e-6]
    b_fp = [0.15, -0.30]
    x_star = (I - A_fp) \ b_fp
    hist = Vector{Vector{Float64}}()
    res = Vector{Vector{Float64}}()
    x = [0.0, 0.0]
    for _ in 1:8
        r = (A_fp * x + b_fp) - x
        push!(hist, copy(x))
        push!(res, copy(r))
        x = _MEM_GS._anderson_accelerate(hist, res, 4; beta=1.0, cond_max=1e10)
    end
    @test norm(x - x_star) < 1e-6

    # Collinear / rank-deficient history triggers column dropping and remains finite
    h_col = [[1.0, 2.0], [1.0, 2.0], [1.1, 1.9], [1.15, 1.85]]
    r_col = [[0.2, -0.2], [0.2, -0.2], [0.1, -0.1], [0.05, -0.05]]
    x_col = _MEM_GS._anderson_accelerate(h_col, r_col, 4; beta=0.5, cond_max=1e8)
    @test all(isfinite, x_col)

    # Damping beta parameter is respected when falling back to Picard
    x_pic = _MEM_GS._anderson_accelerate([[1.0, 2.0]], [[0.4, -0.6]], 3; beta=0.5)
    @test x_pic ≈ [1.2, 1.7] atol=1e-14
end

# =============================================================================
# #1059: Zero-Alloc Chebyshev, Strided Multilinear Interpolation, Single QZ
# =============================================================================
@testset "#1059: Single-point Chebyshev, derivatives, and strided multilinear V" begin
    # _chebyshev_basis_point! and _chebyshev_basis_and_deriv_point!
    _, mi = _MEM_GS._tensor_grid(2, 4)
    n_basis = size(mi, 1)
    max_deg = maximum(mi)
    z = [0.37, -0.62]
    b_pt = Vector{Float64}(undef, n_basis)
    db_dx = Matrix{Float64}(undef, n_basis, 2)
    t_buf = Matrix{Float64}(undef, max_deg + 1, 2)
    dt_buf = Matrix{Float64}(undef, max_deg + 1, 2)
    scale_fac = [2.5, 4.0]

    _MEM_GS._chebyshev_basis_point!(b_pt, t_buf, z, mi, max_deg)
    B_ref = _MEM_GS._chebyshev_basis_multi(reshape(z, 1, 2), mi)
    @test b_pt ≈ vec(B_ref) atol=1e-14

    _MEM_GS._chebyshev_basis_and_deriv_point!(b_pt, db_dx, t_buf, dt_buf, z, scale_fac, mi, max_deg)
    h = 1e-7
    for d in 1:2
        zp = copy(z); zp[d] += h
        zm = copy(z); zm[d] -= h
        bp = Vector{Float64}(undef, n_basis)
        bm = Vector{Float64}(undef, n_basis)
        _MEM_GS._chebyshev_basis_point!(bp, t_buf, zp, mi, max_deg)
        _MEM_GS._chebyshev_basis_point!(bm, t_buf, zm, mi, max_deg)
        @test db_dx[:, d] ≈ ((bp .- bm) ./ (2h)) .* scale_fac[d] atol=1e-6
    end

    # VSmolyakInterpolant 1-arg == 2-arg scratch version
    bounds = [0.5 2.5; -0.2 0.2]
    cache = _MEM_GS._vfi_build_smolyak_grid(bounds, 2, 2)
    Vvals = [2.0 * cache.nodes[j, 1] - 3.0 * cache.nodes[j, 2] + 0.5 for j in 1:size(cache.nodes, 1)]
    itp = _MEM_GS.build_V_interpolant(cache, Vvals)
    t_sm = Matrix{Float64}(undef, itp.max_deg + 1, 2)
    for pt in ([1.3, 0.07], [0.1, -0.5], [3.0, 0.4])
        @test itp(pt) == itp(pt, t_sm)
    end

    # Strided _vfi_multilinear_scalar exactness for 1D..5D + out-of-box penalty
    for nx in 1:5
        sb = hcat(zeros(nx), ones(nx))
        grids = [collect(range(0.0, 1.0; length=4)) for _ in 1:nx]
        w_lin = collect(1.0:nx)
        dims = ntuple(_ -> 4, nx)
        V_arr = Array{Float64,nx}(undef, dims)
        for ci in CartesianIndices(V_arr)
            V_arr[ci] = sum(w_lin[d] * grids[d][ci[d]] for d in 1:nx) + 0.25
        end
        pt_in = fill(0.37, nx)
        expected = sum(w_lin[d] * pt_in[d] for d in 1:nx) + 0.25
        @test _MEM_GS._vfi_multilinear_scalar(grids, V_arr, pt_in, sb) ≈ expected atol=1e-12
        pt_out = fill(1.2, nx)
        v_corner = sum(w_lin) + 0.25
        @test _MEM_GS._vfi_multilinear_scalar(grids, V_arr, pt_out, sb) ≈
              v_corner - 50.0 * 0.2 * nx atol=1e-10
    end
end

# =============================================================================
# #1060: VFI Post-Shock Timing, Level-TFP Bounds, initial_coeffs, -Inf,
#        Smolyak Anderson, PFI Linearized Howard, & HA Non-Convex VFI
# =============================================================================
@testset "#1060: VFI level-form TFP bounds & explicit state_bounds kwarg" begin
    # Level-form TFP z_ss = 1.0 (> 0.5!) must NOT be blown up to [0.2, 2.0]
    spec_z = @model GSFixLevelTFP begin
        @parameters begin
            β = 0.99
            α = 0.36
            δ = 0.025
            ρ = 0.9
            σ = 0.01
        end
        @variables c, k, z
        @shocks ε
        @equations begin
            1 / c[t] = β * (1 / c[t+1]) * (α * z[t+1] * k[t]^(α - 1) + 1 - δ)
            c[t] + k[t] = z[t] * k[t-1]^α + (1 - δ) * k[t-1]
            z[t] = (1 - ρ) + ρ * z[t-1] + σ * ε[t]
        end
        @steady_state begin
            local k_ss = (α / (1 / β - 1 + δ))^(1 / (1 - α))
            local c_ss = k_ss^α - δ * k_ss
            c = c_ss
            k = k_ss
            z = 1.0
        end
    end
    spec_z = compute_steady_state(spec_z)
    cspec_z = _MEM_GS._economy_to_compiled_spec(spec_z.economy, spec_z)
    ld_z = linearize(cspec_z)
    st_z, _ = _MEM_GS._state_control_indices(ld_z)
    bounds_z = _MEM_GS._vfi_state_bounds(cspec_z, ld_z, st_z, 3.0)
    k_pos = findfirst(==(findfirst(==(:k), cspec_z.endog)), st_z)
    z_pos = findfirst(==(findfirst(==(:z), cspec_z.endog)), st_z)
    @test k_pos !== nothing && z_pos !== nothing
    # Endogenous capital IS widened to its ±25% collar ([0.75*k_ss, 1.25*k_ss]; #1134)
    @test bounds_z[k_pos, 1] <= 0.76 * cspec_z.steady_state[st_z[k_pos]]
    @test bounds_z[k_pos, 2] >= 1.24 * cspec_z.steady_state[st_z[k_pos]]
    # Exogenous level TFP z_ss = 1.0 stays tightly around 1.0 (NOT widened like capital!)
    @test bounds_z[z_pos, 1] > 0.8
    @test bounds_z[z_pos, 2] < 1.2
end

@testset "#1060: VFI @optimize post-shock timing, initial_coeffs, state_bounds, -Inf, & Smolyak Anderson" begin
    econ_opt = @model GSFixOptRBC begin
        @parameters begin
            β = 0.99
            α = 0.36
            δ = 0.025
            ρ = 0.90
            σ = 0.01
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
    ss_opt = compute_steady_state(econ_opt)
    k_ss = ss_opt.values[2]
    custom_sb = [0.6 * k_ss 1.4 * k_ss; -0.08 0.08]

    sol_opt = vfi_solver(econ_opt; ss=ss_opt, state_bounds=custom_sb,
                         degree=3, n_grid=7, max_iter=150, howard_steps=10,
                         n_choice=15, tol=1e-6, verbose=false)
    @test sol_opt.converged
    @test sol_opt.state_bounds ≈ custom_sb

    # Invalid state_bounds throws ArgumentError
    @test_throws ArgumentError vfi_solver(econ_opt; ss=ss_opt, state_bounds=[1.0 2.0],
                                          degree=3, n_grid=5, max_iter=2, verbose=false)

    # Compare against explicit post-shock Bellman OFF steady state at a_t = 0.04
    function _tr_ref(x, ctrl, ε, θ)
        k_next = exp(x[2]) * x[1]^θ[:α] + (1 - θ[:δ]) * x[1] - ctrl[1]
        a_next = θ[:ρ] * x[2] + θ[:σ] * ε[1]
        return [k_next, a_next]
    end
    function _cb_ref(x, θ)
        y = exp(x[2]) * x[1]^θ[:α] + (1 - θ[:δ]) * x[1]
        return ([max(y * 1e-4, 1e-8)], [max(y - 1e-8, 2e-8)])
    end
    _out_ref(x, ctrl, θ) = [ctrl[1], exp(x[2]) * x[1]^θ[:α] + (1 - θ[:δ]) * x[1] - ctrl[1], x[2], inv(ctrl[1])]

    sol_exp = vfi_solver(ss_opt; utility=log, beta=:β, consumption=:c, controls=[:c],
                         transition=_tr_ref, control_bounds=_cb_ref, outcome=_out_ref,
                         state_bounds=custom_sb, degree=3, n_grid=7, max_iter=150,
                         howard_steps=10, n_choice=15, tol=1e-6, verbose=false)
    @test sol_exp.converged

    # Agreement at BOTH steady state and off-SS post-shock state a_t = 0.04
    for pt in ([k_ss, 0.0], [k_ss, 0.04], [0.9 * k_ss, -0.04])
        y_opt = evaluate_policy(sol_opt, pt)
        y_exp = evaluate_policy(sol_exp, pt)
        @test abs(y_opt[1] - y_exp[1]) / y_exp[1] < 0.03
        @test abs(y_opt[2] - y_exp[2]) / y_exp[2] < 0.03
    end

    # Warm-start via initial_coeffs converges cleanly (no dead overwrite)
    sol_warm = vfi_solver(ss_opt; utility=log, beta=:β, consumption=:c, controls=[:c],
                          transition=_tr_ref, control_bounds=_cb_ref, outcome=_out_ref,
                          state_bounds=custom_sb, initial_coeffs=sol_exp.coefficients,
                          degree=3, n_grid=7, max_iter=150, howard_steps=10,
                          n_choice=15, tol=1e-6, verbose=false)
    @test sol_warm.converged
    @test evaluate_policy(sol_warm, [k_ss, 0.0])[1] ≈ evaluate_policy(sol_exp, [k_ss, 0.0])[1] atol=1e-5

    # Infeasible c <= 0 returns -Inf (not log(1e-12)), and unconverged NaN transition returns -Inf
    cspec_opt = _MEM_GS._economy_to_compiled_spec(econ_opt, ss_opt)
    r_neg = _MEM_GS._vfi_reward([k_ss, 0.0], [-0.5], cspec_opt, log, :c, _out_ref,
                                [1], sol_exp.state_indices, _tr_ref, cspec_opt.param_values, [0.0])
    @test r_neg == -Inf
    ev_nan = _MEM_GS._vfi_expected_V([k_ss, 0.0], [1.0], (x, a, ε, θ) -> [NaN, NaN],
                                     cspec_opt.param_values, x -> 0.0, zeros(1, 1), [1.0])
    @test ev_nan == -Inf

    # Smolyak VFI with optional anderson_m converges accurately
    sol_saa = vfi_solver(ss_opt; utility=log, beta=:β, consumption=:c, controls=[:c],
                         transition=_tr_ref, control_bounds=_cb_ref, outcome=_out_ref,
                         state_bounds=custom_sb, grid=:smolyak, smolyak_mu=2,
                         anderson_m=3, max_iter=200, howard_steps=8,
                         n_choice=15, tol=1e-6, verbose=false)
    @test sol_saa.converged
    @test abs(evaluate_policy(sol_saa, [k_ss, 0.0])[1] - evaluate_policy(sol_exp, [k_ss, 0.0])[1]) /
          evaluate_policy(sol_exp, [k_ss, 0.0])[1] < 0.05

    # VFI simulate/irf respect post-shock timing (deterministic h = 1, uncorrupted k_0)
    # and return original declared variables (excluding lowered @optimize auxiliaries; A11)
    rng = Random.Xoshiro(1060)
    Y_vfi = simulate(sol_exp, 25; rng=rng)
    @test size(Y_vfi) == (25, length(ss_opt.original)) && all(isfinite, Y_vfi) && all(Y_vfi[:, 1] .> 0)
    rng = Random.Xoshiro(10601)
    ir_v1 = irf(sol_exp, 6; n_sim=12, rng=rng)
    rng = Random.Xoshiro(98765)
    ir_v2 = irf(sol_exp, 6; n_sim=20, rng=rng)
    @test ir_v1.values[1, :, 1] ≈ ir_v2.values[1, :, 1] atol=1e-12
    @test ir_v1.values[1, 3, 1] ≈ 0.01 atol=1e-5   # a_1 jumps by σ = 0.01
end

@testset "#1060: PFI linearized Howard steps reduce iterations and preserve damping" begin
    spec = @model GSFixPFIHoward begin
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
    spec = compute_steady_state(spec)
    sol0 = pfi_solver(spec; degree=3, damping=0.5, howard_steps=0, tol=1e-6, max_iter=200, verbose=false)
    solH = pfi_solver(spec; degree=3, damping=0.5, howard_steps=5, tol=1e-6, max_iter=200, verbose=false)
    @test sol0.converged && solH.converged
    @test solH.iterations < sol0.iterations
    x_ss = spec.values[sol0.state_indices]
    @test evaluate_policy(sol0, x_ss) ≈ evaluate_policy(solH, x_ss) rtol=1e-4
end

@testset "#1060: HA individual_vfi monotone=false handles non-convex jumps & two-asset fallback" begin
    # Non-convex 1-asset problem with a discrete wealth-threshold penalty in budget_fn:
    # Crossing a = 1.2 drops disposable income sharply, causing optimal a'(a) to jump DOWN.
    a_grid = collect(range(0.0, 5.0; length=41))
    grid = HAGrid(assets=(0.0, 5.0, 41), income_states=2)
    inc = rouwenhorst(0.5, 0.2, 2)
    function nonconvex_budget(a, e, prices)
        base = (1 + prices[:r]) * a + prices[:w] * e
        # Large means-tested transfer cliff at a > 2.0 creates non-monotone savings a'(a)
        bonus = a <= 2.0 ? 1.5 : 0.0
        return base + bonus
    end
    ip = IndividualProblem{Float64}(
        c -> log(c), c -> 1.0 / c, m -> 1.0 / m, 0.90,
        nonconvex_budget, [0.0], nothing, 1
    )
    prices = Dict(:r => 0.02, :w => 1.0)
    V_global, _, a_global, conv_g = _MEM_GS._vfi_solve(ip, grid, inc, prices;
                                                        max_iter=200, tol=1e-7,
                                                        howard_steps=10)   # default monotone=false
    V_mono, _, a_mono, conv_m = _MEM_GS._vfi_solve(ip, grid, inc, prices;
                                                    max_iter=200, tol=1e-7,
                                                    howard_steps=10, monotone=true)
    @test conv_g && conv_m
    # Global scan (default monotone=false) must never achieve lower value than monotone pruning,
    # and strictly beats monotone pruning across the cliff!
    @test minimum(V_global .- V_mono) >= -1e-6
    @test maximum(V_global .- V_mono) > 1e-3

    # Two-asset VFI with positive r_a and nonzero adjustment cost + tight resource state
    grid2 = HAGrid(; liquid=(0.0, 10.0, 8), illiquid=(0.0, 20.0, 6), income_states=2)
    inc2 = _MEM_GS._unit_mean_lognormal_income(0.8, 0.2, 2)
    adj_cost(d, a) = 0.05 * d^2 / max(a, 0.5)
    ip2 = IndividualProblem{Float64}(
        c -> log(c), c -> 1.0 / c, m -> 1.0 / m, 0.94,
        (b, a, e, p) -> (1 + p[:r_b]) * b + p[:w] * e,
        [0.0, 0.0], adj_cost, 2
    )
    prices2 = Dict(:r => 0.02, :r_b => 0.01, :r_a => 0.04, :w => 0.5)
    res2 = _MEM_GS._two_asset_vfi_solve(ip2, grid2, inc2, prices2;
                                        max_iter=60, tol=1e-5, howard_steps=6)
    @test all(isfinite, res2[:value])
    @test all(res2[:consumption] .> 0)
end

end # DSGE Global Solvers Fixes
