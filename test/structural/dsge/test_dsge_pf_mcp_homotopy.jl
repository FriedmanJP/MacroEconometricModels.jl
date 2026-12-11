# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using LinearAlgebra
using Random
using SparseArrays
using MacroEconometricModels

const _M = MacroEconometricModels

@testset "Perfect Foresight MCP Pairing, Sparsity & Homotopy (#1056-#1058)" begin

    # =========================================================================
    # #1056 — Explicit complementarity pairing, sign orientation & DomainError guard
    # =========================================================================
    @testset "Issue #1056: MCP complementarity pairing, sign orientation & DomainError guard" begin
        # 1. Misaligned variable/equation order: R is variable #3, :taylor is equation #1!
        econ_zlb_fwd = @model DMPerfZLBFwd1056 begin
            @parameters β = 0.99 κ = 0.15 σ = 1.0 ϕ_π = 1.5 ϕ_y = 0.125 r_ss = 0.01 ρ_d = 0.8
            @variables y π R d
            @shocks ε_d
            @equations begin
                :taylor => R[t] = r_ss + ϕ_π * π[t] + ϕ_y * y[t]
                :is     => y[t] = y[t+1] - (1 / σ) * (R[t] - r_ss - π[t+1]) + d[t]
                :pc     => π[t] = β * π[t+1] + κ * y[t]
                :demand => d[t] = ρ_d * d[t-1] + ε_d[t]
            end
            @constraints begin
                :zlb => (R[t] >= 0.0) ⟂ :taylor
            end
        end

        # 2. Exact same economic model with REVERSED Taylor-rule sign (∂F_taylor/∂R = -1)
        econ_zlb_rev = @model DMPerfZLBRev1056 begin
            @parameters β = 0.99 κ = 0.15 σ = 1.0 ϕ_π = 1.5 ϕ_y = 0.125 r_ss = 0.01 ρ_d = 0.8
            @variables y π R d
            @shocks ε_d
            @equations begin
                :taylor => r_ss + ϕ_π * π[t] + ϕ_y * y[t] = R[t]
                :is     => y[t] = y[t+1] - (1 / σ) * (R[t] - r_ss - π[t+1]) + d[t]
                :pc     => π[t] = β * π[t+1] + κ * y[t]
                :demand => d[t] = ρ_d * d[t-1] + ε_d[t]
            end
            @constraints begin
                :zlb => (R[t] >= 0.0) ⟂ :taylor
            end
        end

        T_zlb = 40
        sh_zlb = zeros(T_zlb, 1)
        sh_zlb[1, 1] = -0.05   # large negative demand shock pushing nominal rate into ZLB

        pf_fwd = transition(econ_zlb_fwd, sh_zlb)
        pf_rev = transition(econ_zlb_rev, sh_zlb)
        @test pf_fwd.converged
        @test pf_rev.converged
        # ZLB genuinely binds (R hits 0) and reversed orientation gives the identical path!
        @test minimum(pf_fwd.path[:, 3]) <= 1e-6
        @test all(pf_fwd.path[:, 3] .>= -1e-9)
        @test pf_fwd.path ≈ pf_rev.path atol = 1e-8

        # Verify IS, Phillips curve, and demand equations hold with ZERO residual at ALL periods
        # (proving ZLB dropped :taylor eq #1, NOT eq #3 :pc!)
        β = 0.99; κ = 0.15; ϕ_π = 1.5; ϕ_y = 0.125; r_ss = 0.01; ρ_d = 0.8
        for t in 1:T_zlb
            yt, pit, Rt, dt = pf_fwd.path[t, :]
            y_next = t == T_zlb ? 0.0 : pf_fwd.path[t + 1, 1]
            pi_next = t == T_zlb ? 0.0 : pf_fwd.path[t + 1, 2]
            d_lag = t == 1 ? 0.0 : pf_fwd.path[t - 1, 4]
            @test abs(yt - (y_next - (Rt - r_ss - pi_next) + dt)) < 1e-7
            @test abs(pit - (β * pi_next + κ * yt)) < 1e-7
            @test abs(dt - (ρ_d * d_lag + sh_zlb[t, 1])) < 1e-7
            r_notional = r_ss + ϕ_π * pit + ϕ_y * yt
            if Rt > 1e-6
                @test abs(Rt - r_notional) < 1e-7
            else
                @test Rt >= r_notional - 1e-7
            end
        end

        # 3. Explicit target_eq on variable_bound, automatic `defines` pairing & error on ambiguous pairing
        vb_explicit = variable_bound(:R; lower=0.0, target_eq=:taylor)
        @test vb_explicit.target_eq === :taylor
        sp_fwd = _M._economy_to_compiled_spec(econ_zlb_fwd)
        pf_autodef = perfect_foresight(sp_fwd; n_periods=T_zlb, shock_path=sh_zlb,
                                       constraints=[variable_bound(:R; lower=0.0)])
        @test pf_autodef.converged
        @test pf_autodef.path ≈ pf_fwd.path atol = 1e-8
        sp_rev = _M._economy_to_compiled_spec(econ_zlb_rev)
        pf_exp = perfect_foresight(sp_rev; n_periods=T_zlb, shock_path=sh_zlb,
                                   constraints=[vb_explicit])
        @test pf_exp.converged
        @test pf_exp.path ≈ pf_fwd.path atol = 1e-8

        # Ambiguous pairing: variable x appears in 2 equations, neither defines :x -> ArgumentError
        econ_amb = @model DMPerfAmb1056 begin
            @parameters a = 0.5
            @variables x z
            @shocks ε
            @equations begin
                :eq1 => x[t] + z[t] = a * x[t-1] + ε[t]
                :eq2 => x[t] - z[t] = 0.0
            end
        end
        sp_amb = _M._economy_to_compiled_spec(econ_amb)
        @test_throws ArgumentError _M._resolve_mcp_pairing(
            sp_amb, [variable_bound(:x; lower=0.0)], [0.0, -Inf], [Inf, Inf])

        # 4. Domain-guarded backtracking on log(c[t]) under projected Newton + unified contract
        econ_log_zlb = @model DMPerfLogZLB1056 begin
            @parameters β = 0.99 α = 0.36 δ = 0.025 ρ = 0.8
            @variables c k a
            @shocks ε
            @equations begin
                :euler => log(c[t]) = log(c[t+1]) - log(β * (α * exp(a[t+1]) * k[t]^(α - 1) + 1 - δ))
                :cap   => k[t] = (1 - δ) * k[t-1] + exp(a[t]) * k[t-1]^α - c[t]
                :tfp   => a[t] = ρ * a[t-1] + ε[t]
            end
        end
        ss_lz = steady_state(econ_log_zlb)
        sp_lz = _M._economy_to_compiled_spec(econ_log_zlb, ss_lz)
        sh_lz = zeros(20, 1)
        sh_lz[1, 1] = -0.25
        # Binding lower bound on capital near SS exercises domain-safe projected Newton backtracking
        pf_lz = perfect_foresight(sp_lz; n_periods=20, shock_path=sh_lz,
                                  constraints=[variable_bound(:k; lower=ss_lz.values[2] * 0.99, target_eq=:cap)])
        @test pf_lz isa PerfectForesightPath
        @test pf_lz.converged
        @test all(pf_lz.path[:, 2] .>= ss_lz.values[2] * 0.99 - 1e-6)

        # Unified non-convergence contract (warn + converged=false, not ConvergenceError)
        pf_nc = @test_logs (:warn,) match_mode = :any perfect_foresight(
            sp_rev; n_periods=T_zlb, shock_path=sh_zlb,
            constraints=[vb_explicit], max_iter=1, abstol=1e-14)
        @test pf_nc isa PerfectForesightPath
        @test !pf_nc.converged

        # Binding ZLB transition via homotopy=true matches direct projected Newton
        pf_zlb_hom = transition(econ_zlb_rev, sh_zlb; homotopy=true)
        @test pf_zlb_hom.converged
        @test pf_zlb_hom.path ≈ pf_fwd.path atol = 1e-8
    end

    # =========================================================================
    # #1057 — PF compiled sparsity, TapeKernel AD, sparse-LU mode & MadNLP cache
    # =========================================================================
    @testset "Issue #1057: PF compiled sparsity, TapeKernel AD, sparse-LU mode & MadNLP cache" begin
        # 1. Large sparse compiled Economy (n = 48 >= 40) routes to direct sparse-LU with 0 dense blocks
        N_pf = 48
        vsyms = [Symbol("z_", i) for i in 1:N_pf]
        vars_ir = [_M.VariableDecl(v; scale=:level) for v in vsyms]
        params_ir = [_M.ParameterDecl(:ρ, 0.7), _M.ParameterDecl(:γ, 0.15), _M.ParameterDecl(:α, 0.05)]
        shocks_ir = [_M.ShockDecl(:ε; std=0.02)]
        eqs_ir = _M.EquationIR[]
        p_rho = _M.sym_param(:ρ); p_gam = _M.sym_param(:γ); p_alp = _M.sym_param(:α)
        for i in 1:N_pf
            vt = _M.sym_var(vsyms[i], 0)
            vl = _M.sym_var(vsyms[i], -1)
            vf = _M.sym_var(vsyms[i], 1)
            # Mildly nonlinear cubic term so Newton genuinely iterates
            rhs = _M.sym_call(:+,
                _M.sym_call(:*, p_rho, vl),
                _M.sym_call(:*, p_gam, vf))
            if i > 1
                rhs = _M.sym_call(:+, rhs, _M.sym_call(:*, p_alp, _M.sym_var(vsyms[i - 1], 0)))
            end
            if i < N_pf
                rhs = _M.sym_call(:+, rhs, _M.sym_call(:*, p_alp, _M.sym_var(vsyms[i + 1], 0)))
            end
            if i == 1
                rhs = _M.sym_call(:+, rhs, _M.sym_shock(:ε, 0))
            end
            lhs = _M.sym_call(:+, vt, _M.sym_call(:*, _M.sym_const(0.02), _M.sym_call(:^, vt, _M.sym_const(3.0))))
            push!(eqs_ir, _M.EquationIR(Symbol("eq_", i), lhs, rhs; defines=vsyms[i]))
        end
        blk_ir = _M.BlockIR(:DMPerfPF48; parameters=params_ir, variables=vars_ir,
                            shocks=shocks_ir, equations=eqs_ir)
        ir_pf = _M.EconomyIR(:DMPerfPF48; blocks=_M.BlockIR[blk_ir],
                             parameters=params_ir, variables=vars_ir, shocks=shocks_ir)
        econ_pf48 = _M.Economy(:DMPerfPF48, (_M.EquationBlock(blk_ir),), ir_pf, nothing)

        ss_48 = steady_state(econ_pf48)
        @test ss_48.converged
        sp_48 = _M._economy_to_compiled_spec(econ_pf48, ss_48)
        Tp_48 = 30
        cache_48 = _M._pf_make_cache(sp_48, Tp_48; sparsity=:auto)
        @test cache_48.use_sparse_lu
        @test cache_48.use_kernel_ad
        @test isempty(cache_48.A_blocks)    # zero 4*T dense n×n blocks allocated!
        @test isempty(cache_48.Y_blocks)

        sh_48 = zeros(Tp_48, 1)
        sh_48[1, 1] = 1.0
        pf_sp = perfect_foresight(sp_48; n_periods=Tp_48, shock_path=sh_48, sparsity=:auto)
        pf_dn = perfect_foresight(sp_48; n_periods=Tp_48, shock_path=sh_48, sparsity=:dense)
        @test pf_sp.converged && pf_dn.converged
        @test pf_sp.path ≈ pf_dn.path atol = 1e-10

        # 2. Block-Thomas lazy CSC scatter check on small model (n < 40)
        econ_sm = @model DMPerfPFSmall1057 begin
            @parameters ρ = 0.85 σ = 0.01
            @variables y k
            @shocks ε ~ Normal(0, σ)
            @equations begin
                y[t] = ρ * y[t-1] + ε[t]
                k[t] = 0.5 * y[t] + 0.3 * k[t-1]
            end
        end
        sp_sm = _M._economy_to_compiled_spec(econ_sm)
        cache_sm = _M._pf_make_cache(sp_sm, 15; sparsity=:auto)
        @test !cache_sm.use_sparse_lu
        @test cache_sm.use_kernel_ad
        J_wrap = _M._PFStackedJac{Float64}(cache_sm.J, cache_sm)
        _M._pf_assemble_jacobian!(J_wrap, repeat(sp_sm.steady_state, 15), sp_sm, zeros(15, 1), 15, cache_sm)
        @test !cache_sm.csc_valid[]         # skipped redundant CSC scatter on Block-Thomas path!

        # 3. MadNLP PF sparse Jacobian + jtprod! cache reuse parity
        NLPModels = _M.NLPModels
        nlc_sm = nonlinear_constraint((y, yl, yld, e, th) -> y[1] - 5.0; label="cap")
        nlp = _M._DSGEPFNLPModel(sp_sm, 10, zeros(10, 1), [nlc_sm])
        @test nlp.ce !== nothing
        # Intra-period sparse nnz is strictly smaller than dense block-tridiagonal
        dense_eq_nnz = (2 * 2 + 8 * 3) * 2 * 2
        @test count(r -> r <= 20, nlp.jac_rows) < dense_eq_nnz
        x_test = collect(range(0.01, 0.2; length=20))
        vals_j = zeros(nlp.meta.nnzj)
        NLPModels.jac_coord!(nlp, x_test, vals_j)
        @test nlp.jac_cache_valid[]
        v_test = collect(range(-1.0, 1.0; length=nlp.meta.ncon))
        jtv_cached = zeros(20)
        NLPModels.jtprod!(nlp, x_test, v_test, jtv_cached)
        J_explicit = sparse(nlp.jac_rows, nlp.jac_cols, vals_j, nlp.meta.ncon, nlp.meta.nvar)
        @test jtv_cached ≈ J_explicit' * v_test atol = 1e-11
    end

    # =========================================================================
    # #1058 — Boundary conditions (permanent shifts), warm-start & homotopy
    # =========================================================================
    @testset "Issue #1058: permanent shifts, warm-start, and homotopy continuation" begin
        # 1. Permanent TFP shift (A_bar = 1.0 → 1.25) on nonlinear RBC economy
        econ_rbc_old = @model DMPerfRBCOld1058 begin
            @parameters β = 0.99 α = 0.36 δ = 0.025 γ = 2.0 A_bar = 1.0
            @variables c k y
            @shocks ε
            @equations begin
                c[t]^(-γ) = β * c[t+1]^(-γ) * (α * A_bar * k[t]^(α - 1) + 1 - δ)
                y[t] = A_bar * k[t-1]^α + ε[t]
                k[t] = (1 - δ) * k[t-1] + y[t] - c[t]
            end
        end
        econ_rbc_new = update_params(econ_rbc_old, :A_bar => 1.25)
        ss_old = steady_state(econ_rbc_old)
        ss_new = steady_state(econ_rbc_new)
        @test ss_new.values[2] > ss_old.values[2]   # higher terminal capital steady state

        Tp_sh = 250
        pf_perm = transition(econ_rbc_new, zeros(Tp_sh, 1);
                             initial_state=ss_old, terminal_state=ss_new, tol=1e-11)
        @test pf_perm.converged
        # Transition starts near old capital and converges smoothly to new capital SS
        @test ss_old.values[2] < pf_perm.path[1, 2] < ss_new.values[2]
        @test pf_perm.path[end, :] ≈ ss_new.values atol = 0.2
        # Verify stacked nonlinear residuals with y_0 = ss_old, y_{T+1} = ss_new
        sp_new = _M._economy_to_compiled_spec(econ_rbc_new, ss_new)
        F_perm = zeros(Tp_sh * 3)
        _M._pf_residual_packed!(F_perm, vec(Matrix(pf_perm.path')), sp_new, zeros(Tp_sh, 1), Tp_sh;
                                y_init=ss_old.values, y_term=ss_new.values)
        @test maximum(abs, F_perm) < 1e-10

        # 2. warm_start=:linear and initial_path (exact start converges in 0 iterations!)
        pf_lin = transition(econ_rbc_new, zeros(Tp_sh, 1);
                            initial_state=ss_old, terminal_state=ss_new,
                            warm_start=:linear, tol=1e-11)
        @test pf_lin.converged
        @test pf_lin.path ≈ pf_perm.path atol = 1e-8

        pf_warm = transition(econ_rbc_new, zeros(Tp_sh, 1);
                             initial_state=ss_old, terminal_state=ss_new,
                             initial_path=pf_perm.path)
        @test pf_warm.converged
        @test pf_warm.iterations == 0
        @test pf_warm.path ≈ pf_perm.path atol = 1e-12

        # 3. Homotopy continuation on high-curvature large permanent capital drop (γ = 6, k_0 = 0.25*k_ss)
        econ_hc = @model DMPerfHighCurv1058 begin
            @parameters β = 0.99 α = 0.36 δ = 0.025 γ = 6.0
            @variables c k y
            @shocks ε
            @equations begin
                c[t]^(-γ) = β * c[t+1]^(-γ) * (α * k[t]^(α - 1) + 1 - δ)
                y[t] = k[t-1]^α + ε[t]
                k[t] = (1 - δ) * k[t-1] + y[t] - c[t]
            end
        end
        ss_hc = steady_state(econ_hc)
        y_init_hc = copy(ss_hc.values)
        y_init_hc[2] = 0.25 * ss_hc.values[2]  # 75% capital destruction!
        Tp_hc = 120
        pf_hom = transition(econ_hc, zeros(Tp_hc, 1);
                            initial_state=y_init_hc, terminal_state=ss_hc, homotopy=true)
        @test pf_hom.converged
        @test all(pf_hom.path[:, 1] .> 0.0) && all(pf_hom.path[:, 2] .> 0.0)
        sp_hc = _M._economy_to_compiled_spec(econ_hc, ss_hc)
        F_hc = zeros(Tp_hc * 3)
        _M._pf_residual_packed!(F_hc, vec(Matrix(pf_hom.path')), sp_hc, zeros(Tp_hc, 1), Tp_hc;
                                y_init=y_init_hc, y_term=ss_hc.values)
        @test maximum(abs, F_hc) < 1e-7

        # homotopy=:auto also succeeds cleanly
        pf_auto_h = transition(econ_hc, zeros(Tp_hc, 1);
                               initial_state=y_init_hc, terminal_state=ss_hc, homotopy=:auto)
        @test pf_auto_h.converged
        @test pf_auto_h.path ≈ pf_hom.path atol = 1e-7

        # Invalid kwargs throw ArgumentError
        @test_throws ArgumentError perfect_foresight(sp_hc; n_periods=10, warm_start=:bogus)
        @test_throws ArgumentError perfect_foresight(sp_hc; n_periods=10, homotopy=:bogus)
        @test_throws DimensionMismatch perfect_foresight(sp_hc; n_periods=10, initial_state=[1.0])
    end
end
