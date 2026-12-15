# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Combined non-MC tests for AB-model ML (SID-13), proxy SVAR (SID-11), and max-share (SID-12).

using Test
using MacroEconometricModels
using LinearAlgebra
using Random
using Statistics

if !@isdefined(simulate_svar)
    include(joinpath(TEST_ROOT, "multivariate", "svar", "id_dgps.jl"))
end

const MEM = MacroEconometricModels

@testset "SID-13 AB-model ML" begin

    @testset "recursive_pattern structure and order condition" begin
        n = 3
        pat = recursive_pattern(n)
        @test pat isa SVARPattern
        @test size(pat.A) == (n, n)
        @test size(pat.B) == (n, n)
        @test diag(pat.A) == ones(n)
        @test istril(replace(pat.A, NaN => 0.0))
        for i in 1:n, j in i+1:n
            @test pat.A[i, j] == 0
        end
        st = check_identification(n, pat)
        @test st isa IdentificationStatus
        @test st.status === :exact
        @test st.n_overidentifying == 0
    end

    @testset "convenience constructors" begin
        n = 2
        A = [1.0 0.0; NaN 1.0]
        B = Matrix{Float64}(I, n, n)
        @test a_model_pattern(A).B ≈ I(n)
        @test b_model_pattern(B).A ≈ I(n)
        ab = ab_model_pattern(fill(NaN, n, n), fill(NaN, n, n))
        @test all(isnan, ab.A) && all(isnan, ab.B)
        bq = blanchard_quah_pattern(n)
        @test bq.A ≈ I(n)
        @test all(isnan, bq.B)
        @test bq.long_run !== nothing
        @test bq.long_run[1, 2] == 0
        @test isnan(bq.long_run[1, 1]) && isnan(bq.long_run[2, 1]) && isnan(bq.long_run[2, 2])
        @test check_identification(n, bq).status === :exact
    end

    @testset "recursive pattern reproduces Cholesky" begin
        rng = Xoshiro(7421)
        Y, _ = simulate_svar([1.0 0.3; 0.4 1.0], [0.5 * Matrix{Float64}(I, 2, 2)];
                             Tobs=400, rng=rng)
        model = estimate_var(Y, 1)
        svar = estimate_svar(model, recursive_pattern(2); rng=Xoshiro(74211))
        @test svar isa SVARModel
        @test svar.Q ≈ I(2) atol = 1e-6
        @test svar.lr_df == 0
        @test svar.lr_stat ≈ 0 atol = 1e-6
        @test svar.identification.status === :exact
        L = cholesky_factor(model)
        B0 = svar.A \ svar.B
        @test B0 ≈ L atol = 1e-5
        @test B0 * B0' ≈ model.Sigma atol = 1e-6
    end

    @testset "Blanchard–Quah long-run form ≈ identify_long_run" begin
        rng = Xoshiro(7422)
        Y, _ = simulate_svar([1.2 0.2; 0.3 0.9], [0.4 * Matrix{Float64}(I, 2, 2)];
                             Tobs=500, rng=rng)
        model = estimate_var(Y, 1)
        svar = estimate_svar(model, blanchard_quah_pattern(2);
                             rng=Xoshiro(74221), n_starts=3)
        Q_lr = identify_long_run(model)
        @test size(svar.Q) == (2, 2)
        @test svar.Q ≈ Q_lr atol = 1e-4
        @test svar.lr_df == 0
        @test svar.identification.status === :exact
        C1 = MEM._C1_from_B(model.B, 2, model.p)
        LR = C1 * (svar.A \ svar.B)
        @test abs(LR[1, 2]) < 1e-5
        @test LR[1, 1] > 0 && LR[2, 2] > 0
    end

    @testset "underidentified pattern throws IdentificationError" begin
        rng = Xoshiro(7423)
        Y, _ = simulate_svar(Matrix{Float64}(I, 2, 2), [0.3 * Matrix{Float64}(I, 2, 2)];
                             Tobs=200, rng=rng)
        model = estimate_var(Y, 1)
        pat = ab_model_pattern(fill(NaN, 2, 2), Matrix{Float64}(I, 2, 2))
        @test check_identification(2, pat).status === :under
        @test_throws IdentificationError estimate_svar(model, pat; rng=Xoshiro(1))
    end

    @testset "registry flags and compute_Q" begin
        @test haskey(MEM.IDENTIFICATION_REGISTRY, :ab)
        @test !MEM._needs_residuals(:ab)
        @test !MEM._is_set_identified(:ab)
        @test !MEM._is_partial(:ab)
        rng = Xoshiro(7424)
        Y, _ = simulate_svar([1.0 0.2; 0.3 1.0], [0.4 * Matrix{Float64}(I, 2, 2)];
                             Tobs=250, rng=rng)
        model = estimate_var(Y, 1)
        pat = recursive_pattern(2)
        Q = MEM.compute_Q(model, :ab; pattern=pat, rng=Xoshiro(74241))
        @test Q ≈ I(2) atol = 1e-6
        @test_throws ArgumentError MEM.compute_Q(model, :ab)
    end

    @testset "irf/fevd/hd method=:ab" begin
        rng = Xoshiro(7425)
        Y, _ = simulate_svar([1.0 0.25; 0.2 1.0], [0.45 * Matrix{Float64}(I, 2, 2)];
                             Tobs=250, rng=rng)
        model = estimate_var(Y, 1)
        pat = recursive_pattern(2)
        ir = irf(model, 6; method=:ab, pattern=pat, rng=Xoshiro(74251))
        @test ir isa ImpulseResponse
        @test size(ir.values) == (6, 2, 2)
        @test ir.values[1, :, :] ≈ cholesky_factor(model) atol = 1e-5
        @test fevd(model, 6; method=:ab, pattern=pat, rng=Xoshiro(74252)) isa FEVD
        @test historical_decomposition(model, 20; method=:ab, pattern=pat,
                                       rng=Xoshiro(74253)) isa HistoricalDecomposition
    end

    @testset "report and refs" begin
        rng = Xoshiro(7426)
        Y, _ = simulate_svar([1.0 0.2; 0.3 1.0], [0.4 * Matrix{Float64}(I, 2, 2)];
                             Tobs=200, rng=rng)
        model = estimate_var(Y, 1)
        svar = estimate_svar(model, recursive_pattern(2); rng=Xoshiro(74261))
        buf = IOBuffer()
        report(buf, svar)
        txt = String(take!(buf))
        @test occursin("AB-Model", txt) || occursin("SVAR", txt)
        @test occursin("A[", txt) || occursin("B[", txt)
        rbuf = IOBuffer()
        refs(rbuf, svar)
        rtxt = String(take!(rbuf))
        @test occursin("Amisano", rtxt)
        @test occursin("Lütkepohl", rtxt) || occursin("Lutkepohl", rtxt)
        @test occursin("Sims", rtxt)
    end

    @testset "overidentified A-model LR" begin
        n = 3
        A_true = [1.0 0.0 0.0; 0.4 1.0 0.0; 0.0 0.3 1.0]
        B_true = Diagonal([0.8, 1.1, 0.9])
        B0 = A_true \ Matrix(B_true)
        rng = Xoshiro(7427)
        Y, _ = simulate_svar(Matrix(B0), [0.35 * Matrix{Float64}(I, n, n)];
                             Tobs=800, rng=rng)
        model = estimate_var(Y, 1)
        A_pat = [1.0 0.0 0.0; NaN 1.0 0.0; 0.0 NaN 1.0]
        B_pat = fill(0.0, n, n)
        B_pat[1, 1] = B_pat[2, 2] = B_pat[3, 3] = NaN
        pat = SVARPattern(A_pat, B_pat)
        st = check_identification(n, pat)
        @test st.status === :over
        @test st.n_overidentifying >= 1
        svar = estimate_svar(model, pat; rng=Xoshiro(74271), n_starts=5)
        @test svar.lr_df == st.n_overidentifying || svar.lr_df >= 1
        @test svar.identification.status === :over
        @test svar.lr_pvalue > 0.01

        A_false = [1.0 0.0 0.0; 0.0 1.0 0.0; NaN NaN 1.0]
        pat_f = SVARPattern(A_false, B_pat)
        svar_f = estimate_svar(model, pat_f; rng=Xoshiro(74272), n_starts=4)
        @test svar_f.lr_df >= 1
        @test svar_f.lr_pvalue < 0.05
    end

    @testset "theoretical CI uses residual sample size" begin
        rng = Xoshiro(7428)
        Y, _ = simulate_svar([1.0 0.35; 0.4 1.0], [0.5 * Matrix{Float64}(I, 2, 2)];
                             Tobs=220, rng=rng)
        model = estimate_var(Y, 1)
        A_pat = Matrix{Float64}(I, 2, 2)
        B_pat = fill(0.0, 2, 2)
        B_pat[1, 1] = B_pat[2, 2] = NaN
        pat = SVARPattern(A_pat, B_pat)
        @test check_identification(2, pat).status === :over
        @test MEM._ab_nobs(model) == size(model.U, 1)
        T = eltype(model.Sigma)
        n = nvars(model)
        m_emptyU = VARModel(model.Y, model.p, model.B, zeros(T, 0, n),
                            model.Sigma, model.aic, model.bic, model.hqic,
                            model.varnames)
        @test MEM._ab_nobs(m_emptyU) == size(model.Y, 1) - model.p
        @test MEM._ab_nobs(m_emptyU) == effective_nobs(model)
        svar_full = estimate_svar(model, pat; n_starts=2, rng=Xoshiro(74281))
        svar_empty = estimate_svar(m_emptyU, pat; n_starts=2, rng=Xoshiro(74281))
        @test svar_empty.Q ≈ svar_full.Q atol = 1e-5
        L = cholesky_factor(model)
        B0 = svar_full.A \ svar_full.B
        @test B0 ≉ L atol = 1e-3
        ir = irf(model, 4; method=:ab, pattern=pat, ci_method=:theoretical,
                 n_boot=16, n_starts=1, rng=Xoshiro(74282))
        @test ir.ci_type === :theoretical
        @test ir.values[1, :, :] ≉ L atol = 1e-3
        @test all(ir.ci_lower .<= ir.values .+ sqrt(eps(T)))
        @test all(ir.values .<= ir.ci_upper .+ sqrt(eps(T)))
    end

    @testset "non-BQ long-run throws ArgumentError" begin
        rng = Xoshiro(7429)
        Y, _ = simulate_svar([1.0 0.2; 0.3 1.0], [0.4 * Matrix{Float64}(I, 2, 2)];
                             Tobs=180, rng=rng)
        model = estimate_var(Y, 1)
        A_mix = [1.0 0.0; NaN 1.0]
        B_mix = fill(0.0, 2, 2)
        B_mix[1, 1] = B_mix[2, 2] = NaN
        lr_mix = fill(NaN, 2, 2)
        lr_mix[1, 2] = 0.0
        pat_mix = SVARPattern(A_mix, B_mix; long_run=lr_mix)
        err = nothing
        try
            check_identification(2, pat_mix)
        catch e
            err = e
        end
        @test err isa ArgumentError
        @test occursin("Blanchard", sprint(showerror, err))
        @test_throws ArgumentError check_identification(model, pat_mix)
        @test_throws ArgumentError estimate_svar(model, pat_mix; rng=Xoshiro(1))
        @test_throws ArgumentError irf(model, 4; method=:ab, pattern=pat_mix)
        svar_bq = estimate_svar(model, blanchard_quah_pattern(2);
                                rng=Xoshiro(74291), n_starts=2)
        @test svar_bq.identification.status === :exact
        @test svar_bq.Q ≈ identify_long_run(model) atol = 1e-4
    end

    @testset "Wave 5A AB-model regressions (MV2-H01, MV2-H02, MV2-H03)" begin
        # MV2-H01: fixed nonzero entries in A/B must NEVER be sign-flipped
        rng = Xoshiro(7430)
        Y, _ = simulate_svar([1.0 0.25; 0.35 1.0], [0.4 * Matrix{Float64}(I, 2, 2)];
                             Tobs=300, rng=rng)
        m = estimate_var(Y, 1)
        B_fixed = [-2.0 NaN; 0.0 NaN]
        pat_fix = b_model_pattern(B_fixed)
        svar_fix = estimate_svar(m, pat_fix; rng=Xoshiro(74301), n_starts=3)
        @test svar_fix.B[1, 1] == -2.0
        @test svar_fix.B[2, 1] == 0.0

        # MV2-H02: exact overidentification LR includes tr(Σ_r⁻¹ Σ̂) - n
        A_id = Matrix{Float64}(I, 2, 2)
        B_diag = [NaN 0.0; 0.0 NaN]
        pat_over = SVARPattern(A_id, B_diag)
        sv_over = estimate_svar(m, pat_over; rng=Xoshiro(74302), n_starts=3)
        B0_r = sv_over.A \ sv_over.B
        Sig_r = B0_r * B0_r'
        T_eff = size(m.U, 1)
        lr_exact = max(0.0, T_eff * (logdet(Hermitian(Sig_r)) - logdet(Hermitian(m.Sigma)) +
                                     tr(Hermitian(Sig_r) \ m.Sigma) - 2.0))
        @test isapprox(sv_over.lr_stat, lr_exact; rtol=1e-6, atol=1e-8)

        # MV2-H03: rank check rejects redundant parameterization, honors long_run_matrix, bootstrap re-estimates
        A_deg = [1.0 0.0; 0.0 1.0]
        B_deg = [NaN NaN; 0.0 0.0]
        @test check_identification(2, SVARPattern(A_deg, B_deg)).status === :under
        C1_custom = [1.0 0.5; 0.0 1.0]
        sv_lr = estimate_svar(m, blanchard_quah_pattern(2);
                              long_run_matrix=C1_custom, rng=Xoshiro(74303))
        LR_mat = C1_custom * (sv_lr.A \ sv_lr.B)
        @test abs(LR_mat[1, 2]) < 1e-8
        @test LR_mat[1, 1] > 0 && LR_mat[2, 2] > 0
        ir_boot = irf(sv_over, 4; ci_method=:bootstrap, n_boot=12, rng=Xoshiro(74304))
        @test ir_boot isa ImpulseResponse
        @test all(ir_boot.ci_lower .<= ir_boot.ci_upper .+ 1e-10)
    end
end

@testset "SID-11 proxy SVAR" begin
    B_true = [1.0 0.3 0.2; 0.5 1.0 0.1; 0.4 0.2 1.0]
    A = [0.5 * Matrix{Float64}(I, 3, 3)]

    @testset "vector method still returns NamedTuple" begin
        rng = Xoshiro(7401)
        Y, _, z = simulate_proxy_svar(B_true, A; Tobs=400, ρ=0.8, rng=rng)
        m = estimate_var(Y, 1)
        nt = identify_proxy(m, z)
        @test nt isa NamedTuple
        @test keys(nt) == (:Q, :b1, :first_stage_F, :z_eff)
        @test size(nt.Q) == (3, 3)
        @test length(nt.b1) == 3
        @test nt.first_stage_F > 150
    end

    @testset "matrix method returns ProxySVARResult" begin
        rng = Xoshiro(7402)
        Y, _, z = simulate_proxy_svar(B_true, A; Tobs=400, ρ=0.8, rng=rng)
        m = estimate_var(Y, 1)
        r = identify_proxy(m, reshape(z, :, 1))
        @test r isa ProxySVARResult
        @test r.k == 1
        @test r.is_partial
        @test size(r.Q) == (3, 3)
        @test size(r.B0) == (3, 3)
        @test r.first_stage_F > 10
        @test 0 < r.reliability < 1
        @test length(r.varnames) == 3
        @test length(r.shock_names) == 3
        @test length(r.instrument_names) == 1
    end

    @testset "vector and matrix k=1 unit-effect agree" begin
        rng = Xoshiro(7403)
        Y, _, z = simulate_proxy_svar(B_true, A; Tobs=400, ρ=0.8, rng=rng)
        m = estimate_var(Y, 1)
        nt = identify_proxy(m, z; normalize=1, normalize_value=1)
        r = identify_proxy(m, reshape(z, :, 1); normalize=:unit_effect, normalize_var=1)
        @test r.Q[:, 1] ≈ nt.Q[:, 1] atol = 1e-8
        @test r.B0[1, 1] ≈ 1 atol = 1e-8
    end

    @testset "first-stage F matches first_stage_regression" begin
        rng = Xoshiro(7404)
        Y, _, z = simulate_proxy_svar(B_true, A; Tobs=500, ρ=0.7, rng=rng)
        m = estimate_var(Y, 1)
        r = identify_proxy(m, reshape(z, :, 1); normalize=:unit_effect, normalize_var=1)
        U = m.U
        z_eff = MEM._align_instrument(z, size(m.Y, 1), m.p, size(U, 1))
        mask = [isfinite(z_eff[t]) && all(isfinite, @view U[t, :]) for t in 1:size(U, 1)]
        y = U[mask, 1]
        Zc = reshape(z_eff[mask], :, 1)
        controls = zeros(eltype(y), length(y), 0)
        fs = MEM.first_stage_regression(y, Zc, controls)
        @test r.first_stage_F ≈ fs.F_stat rtol = 1e-6
    end

    @testset "reliability rises with ρ" begin
        rels = Float64[]
        for (i, ρ) in enumerate((0.3, 0.9))
            rng = Xoshiro(7405 + i)
            Y, _, z = simulate_proxy_svar(B_true, A; Tobs=800, ρ=ρ, rng=rng)
            m = estimate_var(Y, 1)
            r = identify_proxy(m, reshape(z, :, 1); normalize=:unit_variance)
            push!(rels, r.reliability)
        end
        @test rels[2] > rels[1]
    end

    @testset "registry flags and compute_Q" begin
        @test haskey(MEM.IDENTIFICATION_REGISTRY, :proxy)
        @test MEM._needs_residuals(:proxy)
        @test !MEM._is_set_identified(:proxy)
        @test MEM._is_partial(:proxy)
        @test !MEM._should_match_columns(:proxy)
        @test MEM._should_match_columns(:fastica)
        rng = Xoshiro(7406)
        Y, _, z = simulate_proxy_svar(B_true, A; Tobs=300, ρ=0.8, rng=rng)
        m = estimate_var(Y, 1)
        Q = MEM.compute_Q(m, :proxy; instruments=reshape(z, :, 1), normalize=:unit_variance)
        @test size(Q) == (3, 3)
        @test norm(Q' * Q - I(3)) < 1e-8
        @test_throws ArgumentError MEM.compute_Q(m, :proxy)
    end

    @testset "irf/fevd/hd method=:proxy" begin
        rng = Xoshiro(7407)
        Y, _, z = simulate_proxy_svar(B_true, A; Tobs=300, ρ=0.8, rng=rng)
        m = estimate_var(Y, 1)
        Z = reshape(z, :, 1)
        ir = irf(m, 8; method=:proxy, instruments=Z, normalize=:unit_variance)
        @test ir isa ImpulseResponse
        @test size(ir.values) == (8, 3, 3)
        @test ir.values[1, 1, 1] ≈ 1.0 atol = 0.05
        @test fevd(m, 8; method=:proxy, instruments=Z, normalize=:unit_variance) isa FEVD
        @test historical_decomposition(m, 20; method=:proxy, instruments=Z,
                                       normalize=:unit_variance) isa HistoricalDecomposition
    end

    @testset "align=true drops NaN instrument rows" begin
        rng = Xoshiro(7408)
        Y, _, z = simulate_proxy_svar(B_true, A; Tobs=400, ρ=0.8, rng=rng)
        z[1:20] .= NaN
        m = estimate_var(Y, 1)
        r = identify_proxy(m, reshape(z, :, 1); align=true)
        @test r isa ProxySVARResult
        @test r.first_stage_F > 400
    end

    @testset "weak instrument warns" begin
        rng = Xoshiro(7409)
        Y, _, z = simulate_proxy_svar(B_true, A; Tobs=300, ρ=0.05, rng=rng)
        m = estimate_var(Y, 1)
        @test_logs (:warn, r"(?i)weak") identify_proxy(m, reshape(z, :, 1))
    end

    @testset "report / refs / plot_result" begin
        rng = Xoshiro(7410)
        Y, _, z = simulate_proxy_svar(B_true, A; Tobs=250, ρ=0.8, rng=rng)
        m = estimate_var(Y, 1)
        r = identify_proxy(m, reshape(z, :, 1))
        buf = IOBuffer()
        report(buf, r)
        s = String(take!(buf))
        @test occursin("Proxy", s) || occursin("proxy", lowercase(s))
        @test occursin("B", s)
        rs = sprint(refs, r)
        @test occursin("Mertens", rs)
        @test occursin("Stock", rs)
        @test plot_result(r) isa MEM.PlotOutput
        @test plot_result(r; view=:B0) isa MEM.PlotOutput
        @test_throws ArgumentError plot_result(r; view=:bogus)
    end

    @testset "k=1 Anderson-Rubin bands reuse lp_iv_ar_band" begin
        rng = Xoshiro(7411)
        Y, _, z = simulate_proxy_svar(B_true, A; Tobs=400, ρ=0.8, rng=rng)
        m = estimate_var(Y, 1)
        band = proxy_ar_band(m, z; horizon=2, normalize_var=1, n_grid=81, span=8)
        @test band isa LPIVARBand
        @test size(band.point, 1) == 3
        @test band.point[1, 1] ≈ 1 atol = 1e-9
        @test band.point[1, 2] ≈ 0.5 atol = 0.1
        z_eff = z[(m.p + 1):end]
        @test length(z_eff) == size(m.U, 1)
        band_eff = proxy_ar_band(m, z_eff; horizon=2, normalize_var=1, n_grid=81, span=8)
        @test band_eff.point ≈ band.point atol = 1e-10
    end

    @testset "LP-IV and proxy impact agree on :mp_shocks" begin
        td = load_example(:mp_shocks)
        row(yr, q) = (yr - 1960) * 4 + q
        rows = row(1988, 4):row(2012, 2)
        Y = td.data[rows, 1:3]
        z = td.data[rows, 6]
        @test !any(isnan, Y)
        @test !any(isnan, z)
        p = 4
        m = estimate_var(Y, p; varnames=["ygap", "infl", "ffr"])
        r = identify_proxy(m, reshape(z, :, 1); normalize=:unit_effect, normalize_var=3)
        lp = estimate_lp_iv(Y, 3, reshape(z, :, 1), 0; lags=p, varnames=["ygap", "infl", "ffr"])
        lir = irf(lp)
        b = r.B0[:, 1]
        @test abs(b[3] - 1) < 1e-8
        @test b ≈ lir.values[1, :] atol = 1e-8
    end

    @testset "unit-effect proxy HD uses B0\\u" begin
        rng = Xoshiro(7412)
        Y, _, z = simulate_proxy_svar(B_true, A; Tobs=300, ρ=0.8, rng=rng)
        m = estimate_var(Y, 1)
        Z = reshape(z, :, 1)
        r = identify_proxy(m, Z)
        @test !MEM._q_is_orthogonal(r.Q)
        hd = historical_decomposition(m; method=:proxy, instruments=Z)
        eps_B0 = (r.B0 \ m.U')'
        L = MEM.safe_cholesky(m.Sigma)
        eps_orth = (r.Q' * (L \ m.U'))'
        @test hd.shocks[:, 1] ≈ eps_B0[:, 1] atol = 1e-8
        @test !isapprox(hd.shocks[:, 1], eps_orth[:, 1]; atol=1e-6, rtol=0)
        ir = irf(m, 1; method=:proxy, instruments=Z)
        @test hd.contributions[1, :, 1] ≈ ir.values[1, :, 1] .* hd.shocks[1, 1] atol = 1e-8
        @test m.U ≈ hd.shocks * r.B0' atol = 1e-8
    end

    @testset "reliability is invariant to instrument location" begin
        rng = Xoshiro(7413)
        Y, _, z = simulate_proxy_svar(B_true, A; Tobs=400, ρ=0.8, rng=rng)
        m = estimate_var(Y, 1)
        r0 = identify_proxy(m, reshape(z, :, 1); normalize=:unit_variance)
        r1 = identify_proxy(m, reshape(z .+ 5, :, 1); normalize=:unit_variance)
        @test r0.reliability ≈ r1.reliability atol = 1e-8
        @test r0.Q ≈ r1.Q atol = 1e-8
    end

    @testset "NaN-heavy proxy bootstrap skips failed draws" begin
        @test MEM._is_skippable_proxy_boot_error(
            ArgumentError("instrument has too few finite observations"))
        @test MEM._is_skippable_proxy_boot_error(IdentificationError("unidentified"))
        @test !MEM._is_skippable_proxy_boot_error(ArgumentError("proxy requires instruments"))
        rng = Xoshiro(7414)
        Y, _, z = simulate_proxy_svar(B_true, A; Tobs=100, ρ=0.8, rng=rng)
        z[21:end] .= NaN
        m = estimate_var(Y, 1)
        ir = irf(m, 2; method=:proxy, instruments=reshape(z, :, 1),
                 ci_method=:bootstrap, bootstrap=:block, block_length=20,
                 n_boot=40, seed=7414)
        @test ir isa ImpulseResponse
        @test all(isfinite, ir.values)
        @test ir.values[1, 1, 1] == 1.0
        @test maximum(abs, ir.values[1, :, 1] .- [1.0, 0.5, 0.4]) < 0.2
        @test ir._draws !== nothing
        @test 1 <= size(ir._draws, 1) <= 40
    end

    @testset "proxy iid bootstrap is recorded as block" begin
        rng = Xoshiro(7415)
        Y, _, z = simulate_proxy_svar(B_true, A; Tobs=150, ρ=0.8, rng=rng)
        m = estimate_var(Y, 1)
        ir = irf(m, 2; method=:proxy, instruments=reshape(z, :, 1),
                 ci_method=:bootstrap, bootstrap=:iid, n_boot=8, seed=7415)
        @test ir.manifest.settings["bootstrap"] == "block"
    end

    @testset "unit-effect proxy bootstrap keeps identified impact" begin
        rng = Xoshiro(7416)
        Y, _, z = simulate_proxy_svar(B_true, A; Tobs=200, ρ=0.8, rng=rng)
        m = estimate_var(Y, 1)
        nv, nval = 2, 1.0
        ir = irf(m, 1; method=:proxy, instruments=reshape(z, :, 1),
                 normalize=:unit_effect, normalize_var=nv,
                 ci_method=:bootstrap, bootstrap=:block, n_boot=12, seed=7416)
        @test ir.values[1, nv, 1] ≈ nval atol = 1e-8
        @test ir._draws !== nothing
        @test all(x -> isapprox(x, nval; atol=1e-6), ir._draws[:, 1, nv, 1])
    end

    @testset "Wave 5A proxy regressions (MV2-H04: vector F, k=2 lower-tri, AR band)" begin
        rng = Xoshiro(7417)
        Y, _, Z2 = simulate_proxy_svar(B_true, A; Tobs=600, ρ=0.8, k=2, rng=rng)
        m = estimate_var(Y, 1)

        # Vector F matches normalized variable (not max over variables)
        nt1 = identify_proxy(m, Z2[:, 1]; normalize=1)
        r1 = identify_proxy(m, reshape(Z2[:, 1], :, 1); normalize=:unit_effect, normalize_var=1)
        @test isapprox(nt1.first_stage_F, r1.first_stage_F; rtol=1e-6)
        @test_throws ArgumentError identify_proxy(m, Z2[:, 1]; bogus_kw=1)
        @test_throws ArgumentError identify_proxy(m, Z2; bogus_kw=1)

        # k=2: B0[1:2, 1:2] is lower-triangular with positive diagonal & invariant to Z -> Z * M
        r_k2 = identify_proxy(m, Z2; normalize=:unit_variance)
        @test abs(r_k2.B0[1, 2]) < 1e-10
        @test r_k2.B0[1, 1] > 0 && r_k2.B0[2, 2] > 0
        M_inv = [1.5 -0.4; 0.7 0.9]
        r_k2_rot = identify_proxy(m, Z2 * M_inv; normalize=:unit_variance)
        @test isapprox(r_k2.B0[:, 1:2], r_k2_rot.B0[:, 1:2]; atol=1e-8)

        # proxy_ar_band point estimate matches SVAR-IV irf(model; method=:proxy) across horizons
        band4 = proxy_ar_band(m, Z2[:, 1]; horizon=4, normalize_var=1)
        ir_px = irf(m, 5; method=:proxy, instruments=reshape(Z2[:, 1], :, 1),
                    normalize=:unit_effect, normalize_var=1)
        @test size(band4.point) == (5, 3)
        @test isapprox(band4.point, ir_px.values[:, :, 1]; atol=1e-8)
        @test all(band4.lower .<= band4.point .+ 1e-8)
        @test all(band4.point .<= band4.upper .+ 1e-8)
    end
end

"""Population VAR with known companion coefficients (no sampling error)."""
function _known_var(A1::AbstractMatrix{T}, Sigma::AbstractMatrix{T};
                    Tobs::Int=40, varnames::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
    n = size(A1, 1)
    p = 1
    Y = zeros(T, Tobs, n)
    B = zeros(T, 1 + n * p, n)
    B[2:(1 + n), :] = A1'
    U = zeros(T, Tobs - p, n)
    vn = something(varnames, ["y$i" for i in 1:n])
    VARModel(Y, p, B, U, Matrix{T}(Sigma), zero(T), zero(T), zero(T), vn)
end

@testset "SID-12 max-share identification" begin
    A1 = Diagonal([0.85, 0.30, 0.15])
    Sigma = Matrix{Float64}(I, 3, 3)
    model = _known_var(Matrix{Float64}(A1), Sigma; varnames=["prod", "gdp", "hours"])

    @testset "registry flags and compute_Q" begin
        @test haskey(MEM.IDENTIFICATION_REGISTRY, :max_share)
        @test !MEM._needs_residuals(:max_share)
        @test !MEM._is_set_identified(:max_share)
        @test MEM._is_partial(:max_share)
        @test !MEM._should_match_columns(:max_share)
        Q = MEM.compute_Q(model, :max_share; target=1, horizons=0:20)
        @test size(Q) == (3, 3)
        @test norm(Q' * Q - I(3)) < 1e-8
        @test_throws ArgumentError MEM.compute_Q(model, :max_share)
    end

    @testset "identify_max_share returns MaxShareResult" begin
        r = identify_max_share(model; target=1, horizons=0:20)
        @test r isa MaxShareResult
        @test r.target == 1
        @test r.horizons == 0:20
        @test r.band === nothing
        @test r.is_partial
        @test size(r.Q) == (3, 3)
        @test length(r.q) == 3
        @test r.Q[:, 1] ≈ r.q
        @test norm(r.Q' * r.Q - I(3)) < 1e-10
        @test 0 < r.share <= 1
        @test length(r.eigvals) == 3
        @test r.share ≈ r.eigvals[1] / sum(r.eigvals) atol = 1e-10
        @test length(r.varnames) == 3
        @test length(r.shock_names) == 3
        @test occursin("Unidentified", r.shock_names[2])
    end

    @testset "string target and sign normalisation" begin
        r = identify_max_share(model; target="prod", horizons=0:8)
        @test r.target == 1
        L = cholesky_factor(model)
        @test (L * r.q)[1] > 0
    end

    @testset "FEVD share equals leading eigenvalue / total" begin
        Hwin = 0:12
        r = identify_max_share(model; target=1, horizons=Hwin)
        H = last(Hwin) + 1
        fv = fevd(model, H; method=:max_share, target=1, horizons=Hwin)
        @test fv.proportions[1, 1, H] ≈ r.share atol = 1e-8
        @test r.share ≈ r.eigvals[1] / sum(r.eigvals) atol = 1e-10
        Aoff = [0.5 0.35 0.0; 0.25 0.5 0.1; 0.0 0.15 0.4]
        moff = _known_var(Aoff, Sigma; varnames=["prod", "gdp", "hours"])
        roff = identify_max_share(moff; target=1, horizons=Hwin)
        fvoff = fevd(moff, H; method=:max_share, target=1, horizons=Hwin)
        @test 0 < roff.share < 1
        @test fvoff.proportions[1, 1, H] ≈ roff.share atol = 1e-8
        @test roff.share ≈ roff.eigvals[1] / sum(roff.eigvals) atol = 1e-10
    end

    @testset "frequency band recovers the same shock" begin
        r_time = identify_max_share(model; target=1, horizons=0:200)
        r_freq = identify_max_share(model; target=1, band=(0.0, Float64(π)))
        @test r_freq.horizons === nothing
        @test r_freq.band !== nothing
        @test abs(dot(r_time.q, r_freq.q)) > 0.99
    end

    @testset "time and frequency mutually exclusive" begin
        @test_throws ArgumentError identify_max_share(model; target=1,
                                                      horizons=0:8, band=(0.1, 0.5))
    end

    @testset "sequential shocks are orthogonal to previous" begin
        Aoff = [0.5 0.35 0.0; 0.25 0.5 0.1; 0.0 0.15 0.4]
        moff = _known_var(Aoff, Sigma; varnames=["prod", "gdp", "hours"])
        surprise = identify_max_share(moff; target=1, horizons=0:0)
        news = identify_max_share(moff; target=1, horizons=0:20, previous=surprise.q)
        @test abs(dot(news.q, surprise.q)) < 1e-8
        one = identify_max_share(moff; target=1, horizons=0:20)
        two = identify_max_share(moff; target=1, horizons=0:20, n_shocks=2)
        @test abs(dot(two.Q[:, 1], one.q)) > 0.99
        @test abs(dot(two.Q[:, 1], two.Q[:, 2])) < 1e-8
    end

    @testset "irf/fevd/hd method=:max_share" begin
        ir = irf(model, 8; method=:max_share, target=1, horizons=0:8)
        @test ir isa ImpulseResponse
        @test size(ir.values) == (8, 3, 3)
        @test maximum(abs, ir.values[1, :, 1] .- [1.0, 0.0, 0.0]) < 1e-8
        @test fevd(model, 8; method=:max_share, target=1, horizons=0:8) isa FEVD
        @test historical_decomposition(model, 20; method=:max_share, target=1,
                                       horizons=0:8) isa HistoricalDecomposition
    end

    @testset "report, refs, cumulative, plot_result" begin
        r = identify_max_share(model; target=1, horizons=0:8)
        report(r)
        refs(r)
        @test point_estimate(r) == r.Q

        rc = identify_max_share(model; target=1, horizons=0:8, cumulative=true)
        @test rc isa MaxShareResult
        @test abs(dot(r.q, rc.q)) > 0.99
        Aoff = [0.7 0.4 0.0; 0.2 0.5 0.1; 0.0 0.1 0.4]
        moff = _known_var(Aoff, Sigma)
        @test identify_max_share(moff; target=1, horizons=0:8, cumulative=false) isa MaxShareResult
        @test identify_max_share(moff; target=1, horizons=0:8, cumulative=true) isa MaxShareResult
        @test plot_result(r) !== nothing
    end

    @testset "Wave 5A max-share & custom Q regressions (MV2-H06, MV2-C10)" begin
        # Band validation, cumulative+band guard, unknown kwargs, positional dispatch
        @test_throws ArgumentError identify_max_share(model; target=1, band=(-0.1, 1.0))
        @test_throws ArgumentError identify_max_share(model; target=1, band=(1.0, 0.5))
        @test_throws ArgumentError identify_max_share(model; target=1, band=(0.1, 4.0))
        @test_throws ArgumentError identify_max_share(model; target=1, band=(0.1, 1.0), cumulative=true)
        @test_throws ArgumentError identify_max_share(model; target=1, horizons=0:8, bogus_kw=1)
        r_pos = identify_max_share(model, 1; horizons=0:8)
        r_kw = identify_max_share(model; target=1, horizons=0:8)
        @test isapprox(r_pos.Q, r_kw.Q; atol=1e-12)

        # Conditional share under previous matches FEVD proportion & Barsky-Sims news shock sign
        Aoff = [0.5 0.35 0.0; 0.25 0.5 0.1; 0.0 0.15 0.4]
        moff = _known_var(Aoff, Sigma; varnames=["prod", "gdp", "hours"])
        surp = identify_max_share(moff; target=1, horizons=0:0)
        news = identify_max_share(moff; target=1, horizons=0:12, previous=surp.q)
        @test 0 < news.share <= 1.0
        fv_news = fevd(moff, 13; Q=news.Q)
        @test isapprox(fv_news.proportions[1, 1, 13], news.share; atol=1e-8)
        ir_news = irf(moff, 13; Q=news.Q)
        @test isapprox(ir_news.values, compute_irf(moff, news.Q, 13); atol=1e-12)
        @test abs(ir_news.values[1, 1, 1]) < 1e-10
        @test ir_news.values[13, 1, 1] > 0
        @test_throws ArgumentError irf(moff, 5; method=:long_run, Q=news.Q)
    end
end
