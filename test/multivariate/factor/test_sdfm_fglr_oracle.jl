# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using LinearAlgebra
using Statistics
using Random
using DelimitedFiles
using MacroEconometricModels

const _SDFM_REF = joinpath(TEST_ROOT, "fixtures_data", "sdfm_ref")

function _align_irf_columns(est::Array{T,3}, truth::Array{T,3}) where {T}
    _, _, q = size(est)
    used = falses(q)
    out = similar(est)
    for j in 1:q
        best = 0
        bests = zero(T)
        for k in 1:q
            used[k] && continue
            d = dot(@view(est[1, :, k]), @view(truth[1, :, j]))
            if abs(d) >= abs(bests)
                bests = d
                best = k
            end
        end
        used[best] = true
        sg = bests < 0 ? -one(T) : one(T)
        out[:, :, j] = sg .* est[:, :, best]
    end
    out
end

function _rel_rmse(est, truth)
    num = sqrt(mean(abs2, est .- truth))
    den = sqrt(mean(abs2, truth))
    den <= 0 ? num : num / den
end

"""True if `A` matches `B` after independent ±1 row and column signs (PCA/eigen LAPACK)."""
function _same_up_to_row_col_signs(A::AbstractMatrix, B::AbstractMatrix; atol=1e-6, rtol=1e-6)
    size(A) == size(B) || return false
    r, c = size(A)
    (r > 8 || c > 8) && throw(ArgumentError("_same_up_to_row_col_signs: r,c ≤ 8"))
    sr = Vector{eltype(A)}(undef, r)
    sc = Vector{eltype(A)}(undef, c)
    for maskr in 0:(2^r - 1), maskc in 0:(2^c - 1)
        @inbounds for i in 1:r
            sr[i] = ((maskr >> (i - 1)) & 1) == 1 ? -one(eltype(A)) : one(eltype(A))
        end
        @inbounds for j in 1:c
            sc[j] = ((maskc >> (j - 1)) & 1) == 1 ? -one(eltype(A)) : one(eltype(A))
        end
        ok = true
        @inbounds for j in 1:c, i in 1:r
            if !isapprox(sr[i] * A[i, j] * sc[j], B[i, j]; atol=atol, rtol=rtol)
                ok = false
                break
            end
        end
        ok && return true
    end
    false
end

@testset "Structural DFM — FGLR, Panel Signs, Bootstrap, FHLZ, Oracle & Proxy" begin

    function make_sdfm_data(; T_obs=200, N=20, q=3, seed=42)
        rng = Random.Xoshiro(seed)
        d = dgp_dynamic_factors(rng; A=0.5 * Matrix{Float64}(I, q, q), N=N,
                                T=T_obs, idio_sd=0.3)
        return d.X, q
    end

    # =========================================================================
    # FGLR (2009): r ≥ q, rank-q reduction, lagged-factor recovery
    # =========================================================================

    @testset "FGLR r < q, K shape & factor-space sign_check" begin
        X, _ = make_sdfm_data(; q=2, N=12, T_obs=80)
        @test_throws ArgumentError estimate_structural_dfm(X, 2; r=1, method=:fglr, p=1, H=10)

        X2, _ = make_sdfm_data(; q=2, N=20, T_obs=150)
        sdfm = estimate_structural_dfm(X2, 2; r=4, method=:fglr, identification=:cholesky,
                                       order=[1, 2], p=1, H=10, standardize=false)
        @test sdfm.method === :fglr && sdfm.r == 4 && size(sdfm.K) == (4, 2)
        KtK = sdfm.K' * sdfm.K
        @test isapprox(KtK, Diagonal(diag(KtK)); atol=1e-8)
        @test 0 < sdfm.shock_variance_share <= 1
        @test size(sdfm.B0) == (4, 2) && nvars(sdfm.factor_var) == 4
        r12 = irf(sdfm, 12)
        @test r12.horizon == 12 && size(r12.values) == (12, 20, 2)
        sdfm2 = MacroEconometricModels._reconstruct_from_container(
            MacroEconometricModels._build_container(sdfm))
        @test sdfm2.r == 4 && sdfm2.method === :fglr && sdfm2.K ≈ sdfm.K

        # sign_check receives factor-space IRFs H×r×q
        X3, _ = make_sdfm_data(; q=2, N=16, T_obs=100)
        seen = Ref{Tuple{Int,Int,Int}}((0, 0, 0))
        sign_check = irf -> (seen[] = size(irf); irf[1, 1, 1] > 0 && irf[1, 1, 2] < 0)
        sdfm_s = estimate_structural_dfm(X3, 2; r=4, method=:fglr, identification=:sign,
                                         restriction_space=:factor, sign_check=sign_check,
                                         max_draws=5000, p=1, H=10, rng=Random.Xoshiro(7), standardize=false)
        @test seen[] == (10, 4, 2) && seen[][2] != size(X3, 2)
        fac = MacroEconometricModels._sdfm_factor_structural_irf(sdfm_s, 10)
        @test fac[1, 1, 1] > 0 && fac[1, 1, 2] < 0
        @test size(irf(sdfm_s, 10).values) == (10, 16, 2)
    end

    @testset "FGLR lagged-factor Monte Carlo recovers panel IRFs" begin
        rng = Random.Xoshiro(20260830)
        T_obs, N, q, rstat = 400, 60, 2, 4
        Φ = [0.5 0.0; 0.1 0.4]
        Λ = 0.4 .* randn(rng, N, rstat)
        Λ[1:2, 1:2] .= [1.0 0.0; 0.6 1.0]
        Λ[1:2, 3:4] .= [0.3 0.1; 0.2 0.4]
        f = zeros(T_obs + 1, q)
        X = zeros(T_obs, N)
        true_irf = zeros(10, N, q)
        for h in 1:10
            Ah = h == 1 ? Matrix{Float64}(I, q, q) : Φ^(h - 1)
            Alag = h == 1 ? zeros(q, q) : Φ^(h - 2)
            true_irf[h, :, :] = Λ * vcat(Ah, Alag)
        end
        f[1, :] = randn(rng, q)
        for t in 1:T_obs
            f[t + 1, :] = Φ * f[t, :] + randn(rng, q)
            X[t, :] = Λ * vcat(f[t + 1, :], f[t, :]) + 0.15 .* randn(rng, N)
        end

        sdfm = estimate_structural_dfm(X, q; r=rstat, method=:fglr,
                                       identification=:cholesky, order=[1, 2],
                                       p=1, H=10, standardize=false)
        est = irf(sdfm, 10).values
        aligned = copy(est)
        for j in 1:q
            dot(est[1, :, j], true_irf[1, :, j]) < 0 && (aligned[:, :, j] .*= -1)
        end
        @test _rel_rmse(aligned, true_irf) < 0.20
        @test_throws ArgumentError estimate_structural_dfm(X, q; method=:gdfm_var, p=1, H=10)

        # Bootstrap 90% bands cover true IRF on the FGLR DGP
        ir = irf(sdfm, 10; ci_method=:bootstrap, n_boot=200, conf_level=0.90,
                 rng=Random.Xoshiro(714200))
        aligned_t = copy(true_irf)
        for j in 1:q
            dot(ir.values[1, :, j], true_irf[1, :, j]) < 0 && (aligned_t[:, :, j] .*= -1)
        end
        @test mean(ir.ci_lower .<= aligned_t .<= ir.ci_upper) >= 0.75
    end

    # =========================================================================
    # SDFM-03 & SID-14: Panel-Space Sign Restrictions & Identified Set
    # =========================================================================

    @testset "Panel-space sign restrictions, identified set & sign parser" begin
        rng = Random.Xoshiro(72503)
        T_obs, N, q = 180, 12, 2
        Λ = 0.5 .* randn(rng, N, q)
        Λ[1:2, :] .= [1.0 0.0; -0.6 1.0]
        X = dgp_dynamic_factors(rng; A=0.4 * Matrix{Float64}(I, q, q), Lambda=Λ,
                                N=N, T=T_obs, idio_sd=0.15).X
        names = ["x$i" for i in 1:N]
        sdfm = estimate_structural_dfm(X, q; r=2, method=:fglr, identification=:sign,
            sign_restrictions=[("x1", 1, 1:2, :positive), ("x2", 1, 1:2, :negative)],
            restriction_space=:panel, p=1, H=8, max_draws=4000,
            rng=Random.Xoshiro(72503), standardize=false, varnames=names)
        ir = irf(sdfm, 8)
        @test size(ir.values, 2) == N
        @test all(ir.values[h, 1, 1] > 0 for h in 1:2)
        @test all(ir.values[h, 2, 1] < 0 for h in 1:2)
        @test varindex(sdfm, "x1") == 1 && varindex(sdfm, "x2") == 2

        # store_all identified set has sign-set bands
        rng = Random.Xoshiro(72504)
        T2, N2 = 150, 10
        Λ2 = 0.5 .* randn(rng, N2, q)
        Λ2[1:2, :] .= [1.0 0.0; -0.6 1.0]
        X2 = dgp_dynamic_factors(rng; A=0.4 * Matrix{Float64}(I, q, q), Lambda=Λ2,
                                 N=N2, T=T2, idio_sd=0.15).X
        names2 = ["x$i" for i in 1:N2]
        sdfm_set = estimate_structural_dfm(X2, q; r=2, method=:fglr, identification=:sign,
            sign_restrictions=[("x1", 1, 1:2, :positive), ("x2", 1, 1:2, :negative)],
            restriction_space=:panel, store_all=true, p=1, H=6, max_draws=3000,
            rng=Random.Xoshiro(72504), standardize=false, varnames=names2)
        @test sdfm_set.identified_set !== nothing && sdfm_set.identified_set.n_accepted >= 1
        @test size(sdfm_set.identified_set.irf_draws) == (sdfm_set.identified_set.n_accepted, 6, N2, q)
        ir_set = irf(sdfm_set, 6)
        @test ir_set.ci_type === :sign_set && all(ir_set.ci_lower .<= ir_set.values .<= ir_set.ci_upper)
        ir_first = irf(sdfm_set, 6; point=:first)
        @test ir_first.ci_type === :none
        @test all(ir_first.values[h, 1, 1] > 0 for h in 1:2)
        @test all(ir_first.values[h, 2, 1] < 0 for h in 1:2)

        # Declarative & closure forms share Haar draws
        X3 = randn(Random.Xoshiro(91), 120, 8)
        names3 = ["x$i" for i in 1:8]
        decl = estimate_structural_dfm(X3, q; identification=:sign, method=:fglr, r=2,
            sign_restrictions=[("x1", 1, 1:1, :positive)], restriction_space=:panel,
            p=1, H=5, max_draws=2000, rng=Random.Xoshiro(91), standardize=false, varnames=names3)
        clo = estimate_structural_dfm(X3, q; identification=:sign, method=:fglr, r=2,
            sign_check=(irf -> irf[1, 1, 1] > 0), restriction_space=:panel,
            p=1, H=5, max_draws=2000, rng=Random.Xoshiro(91), standardize=false, varnames=names3)
        @test decl.Q ≈ clo.Q

        # Unsatisfiable restriction names the variable
        Xu = randn(Random.Xoshiro(11), 80, 6)
        names_u = ["x$i" for i in 1:6]
        err = try
            estimate_structural_dfm(Xu, 2; identification=:sign, method=:fglr, r=2,
                sign_restrictions=[("x2", 1, 1:1, :positive), ("x2", 1, 1:1, :negative)],
                restriction_space=:panel, p=1, H=4, max_draws=50,
                rng=Random.Xoshiro(11), standardize=false, varnames=names_u)
            nothing
        catch e
            e
        end
        @test err isa IdentificationError && occursin("x2", err.msg)

        # Factor-space path returns first-accepted point
        Xf, _ = make_sdfm_data(; q=2, N=12, T_obs=80)
        sdfm_f = estimate_structural_dfm(Xf, 2; identification=:sign, restriction_space=:factor,
            sign_check=(irf -> irf[1, 1, 1] > 0), max_draws=3000, p=1, H=6,
            rng=Random.Xoshiro(3), standardize=false)
        @test sdfm_f.identified_set === nothing
        @test MacroEconometricModels._sdfm_factor_structural_irf(sdfm_f, 6)[1, 1, 1] > 0
        @test irf(sdfm_f, 6).ci_type === :none

        # SID-14 SDFM sign parser 0-based horizon and mixed types
        pnames = ["x1", "x2", "x3"]
        rules0 = MacroEconometricModels._sdfm_parse_sign_rules(
            SVARRestrictions(3; signs=[sign_restriction(1, 1, :positive)]), pnames, 3, 2, 8)
        @test length(rules0) == 1 && rules0[1].horizons == 1:1 && rules0[1].variable == 1 && rules0[1].sign == 1

        rmix = SVARRestrictions(3; signs=[
            sign_restriction(2, 1, :negative; horizon=0),
            elasticity_bound(1, 2, 1; lower=0.0, upper=2.0),
            a0_sign_restriction(1, 1, :positive),
        ])
        rulesm = MacroEconometricModels._sdfm_parse_sign_rules(rmix, pnames, 3, 2, 8)
        @test length(rulesm) == 1 && rulesm[1].variable == 2 && rulesm[1].horizons == 1:1 && rulesm[1].sign == -1

        rules2 = MacroEconometricModels._sdfm_parse_sign_rules(
            SVARRestrictions(3; signs=[sign_restriction(1, 1, :positive; horizon=2)]), pnames, 3, 2, 8)
        @test rules2[1].horizons == 3:3
        @test_throws ArgumentError MacroEconometricModels._sdfm_parse_sign_rules(
            SVARRestrictions(3; signs=[sign_restriction(1, 1, :positive; horizon=8)]), pnames, 3, 2, 8)
        @test MacroEconometricModels._sdfm_parse_sign_rules(
            [("x1", 1, 1:2, :positive)], pnames, 3, 2, 8)[1].horizons == 1:2
    end

    # =========================================================================
    # Bootstrap Panel IRF Bands, Shocks, Forecast, Lag Selection & Stability
    # =========================================================================

    @testset "Bootstrap panel IRF bands, shocks, forecast & lag stability" begin
        X, q = make_sdfm_data(; T_obs=120, N=12, q=2, seed=714)
        sdfm = estimate_structural_dfm(X, q; r=2, identification=:cholesky, p=1, H=10, standardize=false)
        ir = irf(sdfm, 10; ci_method=:bootstrap, n_boot=50, rng=Random.Xoshiro(1))
        @test ir.ci_type === :bootstrap && size(ir._draws) == (50, 10, 12, 2)
        @test all(isfinite, ir.values) && all(isfinite, ir.ci_lower) && all(isfinite, ir.ci_upper)
        @test all(ir.ci_lower .<= ir.ci_upper)
        @test mean(ir.ci_lower .<= ir.values .<= ir.ci_upper) >= 0.50
        ir2 = irf(sdfm, 10; ci_method=:bootstrap, n_boot=50, rng=Random.Xoshiro(1))
        @test ir.ci_lower == ir2.ci_lower && ir.ci_upper == ir2.ci_upper
        for sch in (:iid, :wild, :block)
            ir_s = irf(sdfm, 6; ci_method=:bootstrap, n_boot=8, bootstrap=sch, rng=Random.Xoshiro(2))
            @test ir_s.ci_type === :bootstrap && size(ir_s._draws, 1) == 8
        end
        fv = irf(sdfm.factor_var, 10; ci_method=:bootstrap, n_boot=30, rng=Random.Xoshiro(3))
        pan = irf(sdfm, fv)
        @test pan.ci_type === :bootstrap && any(pan.ci_upper .!= pan.ci_lower)
        m2 = MacroEconometricModels._reconstruct_from_container(MacroEconometricModels._build_container(sdfm))
        @test m2.p_var == sdfm.p_var && m2.id_order == sdfm.id_order

        # Structural shocks and forecast
        rng = Random.Xoshiro(716)
        T_sh, N_sh = 400, 16
        Λ_sh = randn(rng, N_sh, 2); Λ_sh[1:2, :] .= [1.2 0.0; 0.4 1.0]
        X_sh = dgp_dynamic_factors(rng; A=0.4 * Matrix{Float64}(I, 2, 2), Lambda=Λ_sh,
                                   N=N_sh, T=T_sh, idio_sd=0.2).X
        names_sh = ["x$i" for i in 1:N_sh]
        sdfm_c = estimate_structural_dfm(X_sh, 2; r=2, identification=:cholesky,
            order=[1, 2], p=1, H=8, standardize=false, varnames=names_sh)
        εc = structural_shocks(sdfm_c)
        @test size(εc, 2) == 2
        @test cov(εc) ≈ Matrix{Float64}(I, 2, 2) atol=0.05
        sdfm_s = estimate_structural_dfm(X_sh, 2; r=2, identification=:sign,
            sign_restrictions=[("x1", 1, 1:1, :positive)], max_draws=800,
            p=1, H=8, standardize=false, varnames=names_sh, rng=Random.Xoshiro(7162))
        @test cov(structural_shocks(sdfm_s)) ≈ Matrix{Float64}(I, 2, 2) atol=0.05
        fc = forecast(sdfm_c, 6; ci_method=:none)
        @test size(fc.observables) == (6, N_sh) && all(isfinite, fc.observables)
        fcb = forecast(sdfm_c, 6; ci_method=:bootstrap, n_boot=40, rng=Random.Xoshiro(7163))
        @test all(fcb.observables_lower .<= fcb.observables .<= fcb.observables_upper)
        @test fc.observables == fcb.observables
        @test sprint(report, fc) isa String && plot_result(fc) isa MacroEconometricModels.PlotOutput

        # Factor-VAR lag selection and stability
        rng = Random.Xoshiro(718)
        Φ1 = [0.35 0.12; 0.05 0.30]; Φ2 = [0.25 0.00; 0.00 0.22]
        X_l2 = dgp_dynamic_factors(rng; A=[Φ1, Φ2], N=20, T=500, idio_sd=0.15).X
        sdfm_bic = estimate_structural_dfm(X_l2, 2; r=2, p=:bic, p_max=5, H=8,
            identification=:cholesky, standardize=false)
        @test sdfm_bic.p_var == 2 && sdfm_bic.lag_criterion === :bic
        @test occursin("Max eigenvalue modulus", sprint(show, sdfm_bic))

        rng = Random.Xoshiro(7182)
        Fe = zeros(80, 1); Fe[1] = randn(rng)
        for t in 2:80
            Fe[t] = 1.08 * Fe[t-1] + 0.3 * randn(rng)
        end
        Xe = Fe * randn(rng, 10, 1)' .+ 0.05 .* randn(rng, 80, 10)
        sdfm_e = @test_logs (:warn, r"stab") estimate_structural_dfm(Xe, 1; r=1, p=1, H=6,
            identification=:cholesky, standardize=false, check_stability=true)
        @test is_stable(sdfm_e) == false && sdfm_e.max_eigenvalue_modulus >= 1
    end

    # =========================================================================
    # FHLZ Integration (#894) & DIAG-04 Singular Guards
    # =========================================================================

    @testset "FHLZ method integration (#894) & DIAG-04 singular guards" begin
        rng = Random.Xoshiro(8941)
        T_obs, N, q = 180, 16, 2
        X = dgp_dynamic_factors(rng; A=0.5 * Matrix{Float64}(I, q, q), N=N, T=T_obs, idio_sd=0.25).X
        names = ["s$i" for i in 1:N]

        gdfm = estimate_gdfm(X, q; varnames=names)
        sdfm_2step = estimate_structural_dfm(gdfm; method=:fhlz, identification=:cholesky,
            order=[1, 2], H=12, n_perm=10, seed=42)
        @test sdfm_2step.method === :fhlz && sdfm_2step.gdfm === gdfm
        @test size(irf(sdfm_2step, 12).values) == (12, N, q)
        @test size(irf(sdfm_2step, 70).values) == (70, N, q)
        @test MacroEconometricModels.loadings(sdfm_2step) == sdfm_2step.loadings_td
        @test size(MacroEconometricModels.factors(sdfm_2step), 2) == q

        sdfm_std_aic = estimate_structural_dfm(X, q; method=:fhlz, p=:aic, p_max=4,
            units=:standardized, H=10, n_perm=8, varnames=names, seed=43)
        @test sdfm_std_aic.units === :standardized
        @test verify_decomposition(historical_decomposition(sdfm_std_aic); tol=1e-8)
        @test size(forecast(sdfm_std_aic, 4).observables) == (4, N)

        sdfm_nar = estimate_structural_dfm(X, q; method=:fhlz, identification=:narrative,
            sign_check=(ir -> ir[1, 1, 1] > 0), narrative_check=(sh -> true),
            H=8, n_perm=8, max_draws=500, varnames=names, seed=44)
        @test sdfm_nar.identification === :narrative && irf(sdfm_nar, 8).values[1, 1, 1] > 0

        sdfm_asym = estimate_structural_dfm(X, q; method=:fhlz, identification=:mixture_normal_asym,
            H=8, n_perm=8, varnames=names, seed=45)
        @test sdfm_asym.identification === :mixture_normal_asym
        @test sdfm_asym.Q' * sdfm_asym.Q ≈ I(q) atol=1e-8

        sdfm_ms = estimate_structural_dfm(X, q; method=:fhlz, identification=:max_share,
            H=10, n_perm=8, varnames=names, seed=46)
        @test sdfm_ms.identification === :max_share
        @test sdfm_ms.Q' * sdfm_ms.Q ≈ I(q) atol=1e-8
        @test occursin("Max-Share", sprint(report, sdfm_ms))

        fv = fevd(sdfm_2step, 8; space=:panel, include_idiosyncratic=true, idio_model=:ar1)
        @test size(fv.proportions) == (N, q + 1, 8)
        for h in 1:8, i in 1:N
            @test sum(fv.proportions[i, :, h]) ≈ 1.0 atol=1e-10
        end
        for sch in (:iid, :wild, :block)
            irb = irf(sdfm_2step, 6; ci_method=:bootstrap, n_boot=10, bootstrap=sch, rng=Random.Xoshiro(7))
            @test irb.ci_type === :bootstrap && all(irb.ci_lower .<= irb.ci_upper) &&
                  all(isfinite, irb.ci_lower) && all(isfinite, irb.ci_upper) &&
                  any(irb.ci_upper .> irb.ci_lower)
        end

        # DIAG-04 singular impact / long-run identification guards
        rng = Random.Xoshiro(98104)
        X_s = randn(rng, 100, 10)
        for (meth, id, kw) in (
            (:fglr, :cholesky, (r=2, p=1, order=[1, 1])),
            (:fglr, :long_run, (r=2, p=1, target_vars=[1, 1])),
            (:fhlz, :cholesky, (n_perm=2, order=[1, 1])),
            (:fhlz, :long_run, (n_perm=2, target_vars=[1, 1])),
        )
            err = try
                estimate_structural_dfm(X_s, 2; method=meth, identification=id, seed=1, kw...)
                nothing
            catch e
                e
            end
            @test err isa SingularSystemError && err.cond !== nothing
        end

        X_col = copy(X_s)
        X_col[:, 3] .= X_col[:, 1] .+ X_col[:, 2]
        err_col = try
            estimate_structural_dfm(X_col, 3; method=:fglr, identification=:cholesky,
                                    r=3, p=1, order=[1, 2, 3], seed=1)
            nothing
        catch e
            e
        end
        @test err_col isa SingularSystemError && err_col.cond !== nothing
        @test estimate_structural_dfm(X_col, 3; method=:fglr, identification=:cholesky,
                                      r=3, p=1, order=[1, 2, 4], seed=1) isa StructuralDFM{Float64}

        # DIAG-04 _sdfm_structural_shocks singular B0 guard
        rng = Random.Xoshiro(98105)
        X_b0 = dgp_dynamic_factors(rng; A=0.5 * Matrix{Float64}(I, 2, 2), N=10, T=80, idio_sd=0.3).X
        sdfm_ok = estimate_structural_dfm(X_b0, 2; r=2, method=:fglr, p=1, H=6, standardize=false)
        B0_sing = [1.0 1.0; 1.0 1.0]
        sdfm_sing = StructuralDFM{Float64}(
            sdfm_ok.gdfm, sdfm_ok.factor_var, B0_sing, sdfm_ok.Q, sdfm_ok.identification,
            sdfm_ok.structural_irf, sdfm_ok.loadings_td, sdfm_ok.p_var, sdfm_ok.shock_names,
            sdfm_ok.varnames, sdfm_ok.K, sdfm_ok.r, sdfm_ok.method, sdfm_ok.static_factors,
            sdfm_ok.loadings_static, sdfm_ok.shock_variance_share, sdfm_ok.units,
            sdfm_ok.identified_set, sdfm_ok.acceptance_rate, sdfm_ok.id_order,
            sdfm_ok.lag_criterion, sdfm_ok.max_eigenvalue_modulus, sdfm_ok.instrument,
            sdfm_ok.first_stage_F, sdfm_ok.manifest,
        )
        err_b0 = try
            MacroEconometricModels._sdfm_structural_shocks(sdfm_sing)
            nothing
        catch e
            e
        end
        @test err_b0 isa SingularSystemError && err_b0.cond !== nothing
    end

    # =========================================================================
    # Promoted SDFM Oracle Fixture, Full Recovery & Proxy Identification
    # =========================================================================

    @testset "Promoted FGLR Cholesky oracle fixture (fixtures_data/sdfm_ref)" begin
        X = readdlm(joinpath(_SDFM_REF, "X.csv"), ',', Float64)
        Kref = readdlm(joinpath(_SDFM_REF, "K.csv"), ',', Float64)
        B0ref = readdlm(joinpath(_SDFM_REF, "B0.csv"), ',', Float64)
        irfref = readdlm(joinpath(_SDFM_REF, "irf.csv"), ',', Float64)
        sdfm = estimate_structural_dfm(X, 2; r=2, p=1, H=12, identification=:cholesky,
            order=[1, 2], standardize=true, method=:fglr)
        @test _same_up_to_row_col_signs(sdfm.K, Kref; atol=1e-6, rtol=1e-6)
        @test _same_up_to_row_col_signs(sdfm.B0, B0ref; atol=1e-6, rtol=1e-6)
        ir = irf(sdfm, 12).values
        H, N, q = size(ir)
        irref3 = reshape(irfref, H, N, q)
        @test _align_irf_columns(ir, irref3) ≈ irref3 atol=1e-6 rtol=1e-6
        m2 = MacroEconometricModels._reconstruct_from_container(
            MacroEconometricModels._build_container(sdfm))
        @test m2.identification === sdfm.identification
        @test m2.K ≈ sdfm.K atol=1e-10
    end

    @testset "FGLR recovers r>q DGP and structural shocks" begin
        rng = Random.Xoshiro(72602)
        T_obs, N, q, rstat = 500, 60, 2, 4
        Φ = [0.5 0.0; 0.1 0.4]
        Λ = 0.4 .* randn(rng, N, rstat)
        Λ[1:2, 1:2] .= [1.0 0.0; 0.6 1.0]
        Λ[1:2, 3:4] .= [0.3 0.1; 0.2 0.4]
        f = zeros(T_obs + 1, q)
        εtrue = zeros(T_obs, q)
        X = zeros(T_obs, N)
        true_irf = zeros(12, N, q)
        for h in 1:12
            Ah = h == 1 ? Matrix{Float64}(I, q, q) : Φ^(h - 1)
            Alag = h == 1 ? zeros(q, q) : Φ^(h - 2)
            true_irf[h, :, :] = Λ * vcat(Ah, Alag)
        end
        f[1, :] = randn(rng, q)
        for t in 1:T_obs
            εtrue[t, :] = randn(rng, q)
            f[t + 1, :] = Φ * f[t, :] + εtrue[t, :]
            X[t, :] = Λ * vcat(f[t + 1, :], f[t, :]) + 0.15 .* randn(rng, N)
        end
        sdfm = estimate_structural_dfm(X, q; r=rstat, method=:fglr,
            identification=:cholesky, order=[1, 2], p=1, H=12, standardize=false)
        est = _align_irf_columns(irf(sdfm, 12).values, true_irf)
        @test _rel_rmse(est, true_irf) < 0.15
        εhat = structural_shocks(sdfm)
        Tε = min(size(εhat, 1), size(εtrue, 1))
        εe = εhat[end - Tε + 1:end, :]
        εt = εtrue[end - Tε + 1:end, :]
        for j in 1:q
            c = [cor(εe[:, k], εt[:, j]) for k in 1:q]
            @test abs(c[argmax(abs.(c))]) > 0.9
        end
        @test_throws ArgumentError estimate_structural_dfm(X, q; method=:gdfm_var,
            identification=:cholesky, p=1, H=12, standardize=false)
    end

    @testset "Proxy identification recovers the instrumented shock" begin
        rng = Random.Xoshiro(72701)
        T_obs, N, q = 600, 20, 2
        F = zeros(T_obs, q)
        εtrue = zeros(T_obs, q)
        F[1, :] = randn(rng, q)
        for t in 2:T_obs
            εtrue[t, :] = randn(rng, q)
            F[t, :] = 0.4 .* F[t - 1, :] .+ εtrue[t, :]
        end
        εtrue[1, :] = F[1, :]
        Λ = randn(rng, N, q)
        Λ[1, :] .= [1.2, 0.1]
        X = F * Λ' .+ 0.2 .* randn(rng, T_obs, N)
        names = ["y$i" for i in 1:N]
        z = εtrue[:, 1] .+ 0.5 .* randn(rng, T_obs)
        sdfm = estimate_structural_dfm(X, q; r=2, p=1, H=8, standardize=false,
            identification=:proxy, instrument=z, normalize=("y1", 1.0), varnames=names)
        @test sdfm.identification === :proxy && sdfm.first_stage_F > 10
        ir = irf(sdfm, 1).values
        true_imp = Λ[:, 1] ./ Λ[1, 1]
        @test norm(ir[1, :, 1] - true_imp) / norm(true_imp) < 0.15
        z_noise = randn(rng, T_obs)
        @test_logs (:warn, r"(?i)weak") estimate_structural_dfm(X, q; r=2, p=1, H=6,
            standardize=false, identification=:proxy, instrument=z_noise,
            normalize=("y1", 1.0), varnames=names)

        # MV4-H4: proxy normalize=(i, val) holds in requested units=:raw when standardize=true
        X_sc = 10.0 .* X
        sdfm_px_raw = estimate_structural_dfm(X_sc, q; r=2, p=1, H=6, standardize=true,
            units=:raw, identification=:proxy, instrument=z, normalize=("y1", 1.0), varnames=names)
        @test irf(sdfm_px_raw, 4).values[1, 1, 1] ≈ 1.0 atol=1e-10
    end

    @testset "MV4-C4 & MV5-H06: FGLR long-run bootstrap dispatch & stationary_only enforcement" begin
        rng = Xoshiro(40406)
        T_obs, N, q = 220, 12, 2
        Φ = [0.5 0.0; 0.1 0.4]
        Λ = 0.4 .* randn(rng, N, q)
        Λ[1:2, :] .= [1.0 0.3; 0.4 1.0]
        X = dgp_dynamic_factors(rng; A=Φ, Lambda=Λ, N=N, T=T_obs, idio_sd=0.15).X
        names = ["y$i" for i in 1:N]

        sdfm_lr = estimate_structural_dfm(X, q; r=2, method=:fglr, identification=:long_run,
            target_vars=["y1", "y2"], varnames=names, p=1, H=10, standardize=false)
        ir_lr = irf(sdfm_lr, 10; ci_method=:bootstrap, n_boot=30, rng=Xoshiro(404))
        @test ir_lr.ci_type === :bootstrap
        # Under :long_run, impact [1, 1, 2] is NOT constrained to 0 (unlike Cholesky!)
        @test std(ir_lr._draws[:, 1, 1, 2]) > 1e-4

        # MV5-H06: stationary_only=true enforces companion eigenvalue modulus < 1
        ir_stat = irf(sdfm_lr, 8; ci_method=:bootstrap, n_boot=15, stationary_only=true, rng=Xoshiro(405))
        @test ir_stat.ci_type === :bootstrap
        @test all(isfinite, ir_stat.values) && all(isfinite, ir_stat._draws)
    end
end
