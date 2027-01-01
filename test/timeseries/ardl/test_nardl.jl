# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# EV-09 (#417): Nonlinear ARDL (NARDL) — Shin, Yu & Greenwood-Nimmo (2014).
#
# Oracle strategy (no invented numerics):
#   (1) Analytic self-consistency (primary):
#         • partial-sum identity  x_t = x_1 + x⁺_t + x⁻_t  to machine precision;
#         • the k-enlargement check — an asymmetric regressor contributes TWO
#           columns to the bounds-table k (reusing EV-08 bounds_test without
#           enlarging k is the classic NARDL bug); assert bounds.k == enlarged k;
#         • multiplier convergence m⁺_H → θ⁺, m⁻_H → θ⁻ as H grows (the recursive
#           ARDL difference equation's fixed point IS the long-run coefficient).
#   (2) Size spot-check (seeded single draw, NOT a Monte Carlo): on a SYMMETRIC
#       DGP (θ⁺ = θ⁻) the long-run symmetry Wald does not reject at 5%.
#   (3) Cross-implementation known-value oracle: on the fixed-seed asymmetric DGP
#       below, θ⁺, θ⁻ and the bounds F/t are matched against an independent R
#       `lm` fit of the identical levels design. R is used because the `nardl`
#       CRAN package would not build in this environment; the equivalent
#       hand-rolled R computation is reproduced verbatim in the comment block so
#       the numbers are provenanced, not invented.
#
# R oracle (R 4.5.0), run on the SAME data this test regenerates
# (MersenneTwister(987654321), N=250; CSV = hcat(y,x)):
#   d <- read.csv("nardl.csv", header=FALSE); y<-d$V1; x<-d$V2; N<-length(x)
#   dx <- c(0,diff(x)); xp <- cumsum(pmax(dx,0)); xn <- cumsum(pmin(dx,0))
#   t<-2:N; fit <- lm(y[t] ~ y[t-1] + xp[t] + xp[t-1] + xn[t] + xn[t-1])
#   b<-coef(fit); denom<-1-b[2]
#   (b[3]+b[4])/denom  ->  theta+ = 1.1835065373
#   (b[5]+b[6])/denom  ->  theta- = -0.7151284394
#   # bounds F: joint Wald {b[2]=1, b[3]+b[4]=0, b[5]+b[6]=0}/3 = 27.4905998610
#   # bounds t: (b[2]-1)/se(b[2]) = -8.9676996239

using Test, MacroEconometricModels, StatsAPI, Random, LinearAlgebra, Statistics, DelimitedFiles

@testset "NARDL — Nonlinear ARDL (EV-09 #417)" begin

    # -------------------------------------------------------------------------
    # Fixed-seed DGP generators
    # -------------------------------------------------------------------------
    # Asymmetric error-correction DGP with KNOWN long-run θ⁺, θ⁻ and speed φ.
    function _nardl_dgp(seed::Int, N::Int; θp, θn, φ=0.35, ψ=0.25, σ=0.5)
        # The (seed,N)=(987654321,250; θp=1.2, θn=-0.7) series is the R oracle; it is
        # pinned to a committed fixture (test/gen_ev_fixtures.jl) because
        # MersenneTwister is not stable across Julia versions. Other seeds stay RNG.
        if seed == 987654321 && N == 250 && φ == 0.35 && ψ == 0.25 && σ == 0.5
            f = joinpath(TEST_ROOT, "fixtures_data", "timeseries", "nardl_987654321_250.csv")
            d = readdlm(f, ',', Float64)
            return d[:, 1], d[:, 2]
        end
        rng = Xoshiro(seed)
        x = zeros(N)
        for t in 2:N
            x[t] = x[t-1] + randn(rng)
        end
        dx = diff(x)
        xp = zeros(N); xn = zeros(N)
        for t in 2:N
            xp[t] = xp[t-1] + max(dx[t-1], 0.0)
            xn[t] = xn[t-1] + min(dx[t-1], 0.0)
        end
        y = zeros(N)
        for t in 2:N
            ec = y[t-1] - (θp * xp[t-1] + θn * xn[t-1])
            y[t] = y[t-1] - φ * ec + ψ * dx[t-1] + σ * randn(rng)
        end
        (y, x)
    end

    # =========================================================================
    # (1a) Partial-sum decomposition identity — machine tolerance
    # =========================================================================
    @testset "partial-sum identity" begin
        rng = Xoshiro(42)
        x = cumsum(randn(rng, 300))
        xp, xn = MacroEconometricModels._partial_sums(x)
        # x_t = x_1 + x⁺_t + x⁻_t  exactly (baseline is the first level)
        @test maximum(abs.(x .- (x[1] .+ xp .+ xn))) < 1e-10
        @test xp[1] == 0.0 && xn[1] == 0.0            # x⁺_0 = x⁻_0 = 0
        @test all(diff(xp) .>= -1e-14)                # x⁺ is non-decreasing
        @test all(diff(xn) .<= 1e-14)                 # x⁻ is non-increasing
        # a hand-built Δx path: [+2, -1, +3, -4]
        xh = [0.0, 2.0, 1.0, 4.0, 0.0]
        php, phn = MacroEconometricModels._partial_sums(xh)
        @test php ≈ [0.0, 2.0, 2.0, 5.0, 5.0]
        @test phn ≈ [0.0, 0.0, -1.0, -1.0, -5.0]
        @test xh ≈ xh[1] .+ php .+ phn
    end

    # =========================================================================
    # (1b) + (3) Long-run θ⁺/θ⁻ recovery and R cross-implementation oracle
    # =========================================================================
    @testset "long-run θ⁺/θ⁻ + R oracle" begin
        y, x = _nardl_dgp(987654321, 250; θp=1.2, θn=-0.7)
        m = estimate_nardl(y, reshape(x, :, 1); asymmetric=:all, p=1, q=1, case=3)

        lr = long_run(m)
        @test lr.varnames == ["x1_POS", "x1_NEG"]

        # --- cross-implementation known values (R lm, see header comment) ---
        @test isapprox(lr.theta[1],  1.1835065373; atol=1e-6)   # θ⁺
        @test isapprox(lr.theta[2], -0.7151284394; atol=1e-6)   # θ⁻
        @test isapprox(m.bounds.fstat, 27.4905998610; atol=1e-5)
        @test isapprox(m.bounds.tstat, -8.9676996239; atol=1e-5)

        # --- recovery of the true DGP long-run coefficients ---
        @test isapprox(lr.theta[1],  1.2; atol=0.15)
        @test isapprox(lr.theta[2], -0.7; atol=0.15)
        @test all(lr.se .> 0)
    end

    # =========================================================================
    # (1c) k-enlargement — the classic NARDL bounds bug
    # =========================================================================
    @testset "bounds k counts partial sums separately" begin
        # two regressors: x1 asymmetric (→ 2 cols), x2 symmetric (→ 1 col) ⇒ k=3
        y, x1 = _nardl_dgp(555, 220; θp=1.0, θn=-0.4)
        rng = Xoshiro(556)
        x2 = cumsum(randn(rng, 220))
        X = hcat(x1, x2)
        m = estimate_nardl(y, X; asymmetric=[1], p=1, q=1, case=3)
        @test m.k_orig == 2
        @test m.k == 3                                 # 2 (split x1) + 1 (x2)
        @test m.bounds.k == 3                          # PSS table indexed at enlarged k
        @test length(m.ardl.q) == 3
        @test m.enames == ["x1_POS", "x1_NEG", "x2"]

        # all-asymmetric: k doubles
        m2 = estimate_nardl(y, X; asymmetric=:all, p=1, q=1, case=3)
        @test m2.k == 4
        @test m2.bounds.k == 4
    end

    # =========================================================================
    # (1d) Cumulative dynamic multiplier convergence to θ⁺/θ⁻
    # =========================================================================
    @testset "multiplier convergence m±_H → θ±" begin
        y, x = _nardl_dgp(2024, 300; θp=1.5, θn=-0.5)
        m = estimate_nardl(y, reshape(x, :, 1); asymmetric=:all, p=1, q=1, case=3)
        lr = long_run(m)
        mm = dynamic_multipliers(m, 250; bootstrap=false)

        @test mm.horizons == collect(0:250)
        # fixed point of the ARDL difference equation IS the long-run coefficient
        @test isapprox(mm.m_pos[1, end], lr.theta[1]; atol=1e-6)
        @test isapprox(mm.m_neg[1, end], lr.theta[2]; atol=1e-6)
        @test isapprox(mm.theta_pos[1], lr.theta[1]; atol=1e-10)
        @test isapprox(mm.theta_neg[1], lr.theta[2]; atol=1e-10)
        # monotone-ish approach: far-horizon multiplier closer than early one
        @test abs(mm.m_pos[1, end] - lr.theta[1]) <= abs(mm.m_pos[1, 1] - lr.theta[1])
        # asymmetry curve is the difference
        @test mm.m_diff[1, :] ≈ mm.m_pos[1, :] .- mm.m_neg[1, :]
    end

    # =========================================================================
    # (2) Size spot-check — SYMMETRIC DGP does not reject long-run symmetry
    # =========================================================================
    @testset "symmetry Wald: size on symmetric DGP (20-draw count)" begin
        # θ⁺ = θ⁻ on the shared simulator (DGP-04 #793) — a single-draw
        # p-value threshold on an unpinned RNG series proves nothing, so count
        # rejections over 20 draws (probed 0; a 5% Wald rejects only rarely).
        nrej = let n = 0
            for seed in 1:20
                d = dgp_nardl(Xoshiro(seed); beta_pos=0.6, beta_neg=0.6,
                              T=300)
                m = estimate_nardl(d.y, reshape(d.x, :, 1); asymmetric=:all,
                                   p=1, q=1, case=3)
                test_symmetry(m).lr_p_chi2[1] < 0.05 && (n += 1)
            end
            n
        end
        @test nrej <= 3
        # Interface on one symmetric draw (kept from the old spot-check).
        d = dgp_nardl(Xoshiro(31337); beta_pos=0.6, beta_neg=0.6, T=300)
        m = estimate_nardl(d.y, reshape(d.x, :, 1); asymmetric=:all, p=1, q=1,
                           case=3)
        st = test_symmetry(m)
        @test st isa StatsAPI.HypothesisTest
        @test st.reg_names == ["x1"]
        @test st.df == 1
        @test st.sr_p_chi2[1] >= 0.0 && st.sr_p_chi2[1] <= 1.0
        @test isapprox(st.theta_pos[1], st.theta_neg[1]; atol=0.2)
    end

    @testset "symmetry Wald: power on asymmetric DGP (20-draw count)" begin
        # Sign asymmetry θ⁺ = 3.0 vs θ⁻ = −1.0 on the shared simulator
        # (DGP-04 #793): the Wald must reject nearly always (probed 20/20).
        nrej = let n = 0
            for seed in 1:20
                d = dgp_nardl(Xoshiro(seed); beta_pos=1.2, beta_neg=-0.4,
                              T=400)
                m = estimate_nardl(d.y, reshape(d.x, :, 1); asymmetric=:all,
                                   p=1, q=1, case=3)
                test_symmetry(m).lr_p_chi2[1] < 0.05 && (n += 1)
            end
            n
        end
        @test nrej >= 18
    end

    # =========================================================================
    # symmetry Wald: power — asymmetric DGP DOES reject
    # =========================================================================
    @testset "symmetry Wald: rejects under asymmetry" begin
        y, x = _nardl_dgp(987654321, 250; θp=1.2, θn=-0.7)
        m = estimate_nardl(y, reshape(x, :, 1); asymmetric=:all, p=1, q=1, case=3)
        st = test_symmetry(m)
        @test st isa StatsAPI.HypothesisTest
        @test st.lr_p_chi2[1] < 0.01                   # strongly reject symmetry
        @test st.lr_stat[1] > 0
        # χ²(1) and F(1, n−K) p-values both defined and ordered sensibly
        @test 0.0 <= st.lr_p_f[1] <= 1.0
        @test st.lr_p_f[1] >= st.lr_p_chi2[1] - 1e-8   # F p-value ≥ χ² p-value (finite dof)
    end

    # =========================================================================
    # Bootstrap dynamic-multiplier bands
    # =========================================================================
    @testset "recursive-design residual bootstrap bands" begin
        y, x = _nardl_dgp(2024, 260; θp=1.5, θn=-0.5)
        m = estimate_nardl(y, reshape(x, :, 1); asymmetric=:all, p=1, q=1, case=3)
        rng = Xoshiro(7)
        mm = dynamic_multipliers(m, 24; bootstrap=true, n_boot=500, conf_level=0.90, rng=rng)

        @test mm.nreps == 500
        @test size(mm.m_pos_lo) == (1, 25)
        # bands bracket the point estimate at every horizon
        @test all(mm.m_pos_lo[1, :] .<= mm.m_pos[1, :] .+ 1e-8)
        @test all(mm.m_pos[1, :] .<= mm.m_pos_hi[1, :] .+ 1e-8)
        @test all(mm.m_neg_lo[1, :] .<= mm.m_neg[1, :] .+ 1e-8)
        @test all(mm.m_neg[1, :] .<= mm.m_neg_hi[1, :] .+ 1e-8)
        @test all(mm.m_diff_lo[1, :] .<= mm.m_diff_hi[1, :] .+ 1e-8)
        # bands have positive width away from h=0
        @test mm.m_pos_hi[1, end] > mm.m_pos_lo[1, end]

        # bootstrap=false ⇒ empty bands
        mm0 = dynamic_multipliers(m, 10; bootstrap=false)
        @test mm0.nreps == 0
        @test size(mm0.m_pos_lo) == (0, 0)
    end

    # =========================================================================
    # asymmetric column selection + symmetric passthrough
    # =========================================================================
    @testset "asymmetric selection" begin
        y, x1 = _nardl_dgp(111, 200; θp=1.0, θn=-0.3)
        rng = Xoshiro(112)
        x2 = cumsum(randn(rng, 200))
        X = hcat(x1, x2)
        m = estimate_nardl(y, X; asymmetric=[2], p=1, q=1, case=3,
                           xnames=["oil", "fx"])
        @test m.asym == [2]
        @test m.enames == ["oil", "fx_POS", "fx_NEG"]   # x1 passes through, x2 split
        st = test_symmetry(m)
        @test st isa StatsAPI.HypothesisTest
        @test st.reg_names == ["fx"]                    # only the asymmetric one is tested
        @test_throws ArgumentError estimate_nardl(y, X; asymmetric=Int[])
        @test_throws ArgumentError estimate_nardl(y, X; asymmetric=[3])
    end

    # =========================================================================
    # Display / refs / plotting smoke tests
    # =========================================================================
    @testset "report / refs / plot_result" begin
        y, x = _nardl_dgp(2024, 260; θp=1.5, θn=-0.5)
        m = estimate_nardl(y, reshape(x, :, 1); asymmetric=:all, p=1, q=1, case=3)
        st = test_symmetry(m)
        @test st isa StatsAPI.HypothesisTest
        rng = Xoshiro(9)
        mm = dynamic_multipliers(m, 20; bootstrap=true, n_boot=200, conf_level=0.90, rng=rng)

        io = IOBuffer()
        show(io, m);   s = String(take!(io)); @test occursin("NARDL", s)
        @test occursin("θ⁺", s) || occursin("_POS", s)
        show(io, st);  @test occursin("Symmetry", String(take!(io)))
        show(io, mm);  @test occursin("multiplier", lowercase(String(take!(io))))

        refs(io, m);   @test occursin("Shin", String(take!(io)))

        p = plot_result(mm; view=:multipliers)
        @test p isa MacroEconometricModels.PlotOutput
        p2 = plot_result(m; view=:multipliers, horizon=12, bootstrap=false)
        @test p2 isa MacroEconometricModels.PlotOutput
        @test_throws ArgumentError plot_result(mm; view=:bogus)
        @test_throws ArgumentError dynamic_multipliers(m, -1)
    end

    # =========================================================================
    # Integer inputs + vector convenience
    # =========================================================================
    @testset "input conversions" begin
        y, x = _nardl_dgp(77, 180; θp=1.1, θn=-0.6)
        # vector-x convenience path
        m = estimate_nardl(y, x; asymmetric=:all, p=1, q=1, case=3)
        @test m.k == 2
        @test coef(m) == coef(m.ardl)
        @test nobs(m) == m.ardl.n
        @test dof(m) == dof(m.ardl)
        @test MacroEconometricModels.dof_residual(m) == MacroEconometricModels.dof_residual(m.ardl)
    end

    # =========================================================================
    # Wave 3 regressions: C-03 (SR symmetry Wald weights (1-l) & q=0, q=2) & L-07
    # =========================================================================
    @testset "Wave 3 regressions (C-03, L-07): exact conditional ECM SR symmetry" begin
        # 1. NARDL(1,1) with EXACT SR symmetry (π₀⁺ = π₀⁻ = 0.5) & strong LR asymmetry (θ⁺=2, θ⁻=-1):
        #    Old buggy formula tested β₁⁺=β₁⁻ and rejected 100% with sr_stat ≈ 430!
        nrej_sr_null = 0
        nrej_lr_alt = 0
        for s in 1:25
            rng = Xoshiro(202600 + s)
            N = 300
            x = cumsum(randn(rng, N))
            dx = diff(x)
            xp = vcat(0.0, cumsum(max.(dx, 0.0)))
            xn = vcat(0.0, cumsum(min.(dx, 0.0)))
            y = zeros(N)
            for t in 2:N
                y[t] = y[t - 1] - 0.4 * (y[t - 1] - 2.0 * xp[t - 1] + 1.0 * xn[t - 1]) +
                       0.5 * dx[t - 1] + 0.3 * randn(rng)
            end
            m = estimate_nardl(y, x; p=1, q=1, case=3)
            st = test_symmetry(m)
            st.sr_p_chi2[1] < 0.05 && (nrej_sr_null += 1)
            st.lr_p_chi2[1] < 0.05 && (nrej_lr_alt += 1)
        end
        @test nrej_sr_null <= 5      # nominal 5% size (~1.25/25), NOT 25/25!
        @test nrej_lr_alt >= 23      # strong LR asymmetry detected

        # 2. Power under genuine SR asymmetry (π₀⁺ = 0.9, π₀⁻ = 0.1) with LR symmetry (θ⁺ = θ⁻ = 1.0)
        nrej_sr_alt = 0
        for s in 1:20
            rng = Xoshiro(202700 + s)
            N = 300
            x = cumsum(randn(rng, N))
            dx = diff(x)
            xp = vcat(0.0, cumsum(max.(dx, 0.0)))
            xn = vcat(0.0, cumsum(min.(dx, 0.0)))
            y = zeros(N)
            for t in 2:N
                dxp = xp[t] - xp[t - 1]
                dxn = xn[t] - xn[t - 1]
                y[t] = y[t - 1] - 0.4 * (y[t - 1] - 1.0 * xp[t - 1] - 1.0 * xn[t - 1]) +
                       0.9 * dxp + 0.1 * dxn + 0.3 * randn(rng)
            end
            m = estimate_nardl(y, x; p=1, q=1, case=3)
            test_symmetry(m).sr_p_chi2[1] < 0.05 && (nrej_sr_alt += 1)
        end
        @test nrej_sr_alt >= 17

        # 3. q = 0 tests contemporaneous impact β₀⁺ = β₀⁻ (non-zero statistic, rejects asymmetry!)
        rng = Xoshiro(202801)
        N = 300
        x = cumsum(randn(rng, N))
        dx = diff(x)
        xp = vcat(0.0, cumsum(max.(dx, 0.0)))
        xn = vcat(0.0, cumsum(min.(dx, 0.0)))
        y0 = zeros(N)
        for t in 2:N
            y0[t] = 0.5 * y0[t - 1] + 1.2 * xp[t] - 0.4 * xn[t] + 0.3 * randn(rng)
        end
        m0 = estimate_nardl(y0, x; p=1, q=0, case=3)
        st0 = test_symmetry(m0)
        @test st0.sr_stat[1] > 10.0
        @test st0.sr_p_chi2[1] < 0.01

        # 4. q = 2 exact hand Wald check for Σ_{l=0}^2 (1 - l)(β_l⁺ - β_l⁻) = (β₀⁺ - β₂⁺) - (β₀⁻ - β₂⁻)
        m2 = estimate_nardl(y0, x; p=1, q=2, case=3)
        st2 = test_symmetry(m2)
        a2 = m2.ardl
        r2 = zeros(a2.K)
        r2[a2.x_idx[1][1]] = 1.0; r2[a2.x_idx[1][3]] = -1.0
        r2[a2.x_idx[2][1]] = -1.0; r2[a2.x_idx[2][3]] = 1.0
        wald_hand = dot(r2, a2.coef)^2 / dot(r2, a2.vcov * r2)
        @test st2.sr_stat[1] ≈ wald_hand rtol=1e-10
    end

    @testset "Wave 4B D6 & F5: NARDL dof/aic parity & _validate_data" begin
        rng = Xoshiro(20417)
        x = cumsum(randn(rng, 120))
        y = 0.5 .* x .+ randn(rng, 120)
        m = estimate_nardl(y, x; p=1, q=1, case=3)
        @test dof(m) == m.ardl.K + 1
        @test aic(m) ≈ -2 * loglikelihood(m) + 2 * dof(m) atol=1e-10
        @test bic(m) ≈ -2 * loglikelihood(m) + log(nobs(m)) * dof(m) atol=1e-10

        y_nan = copy(y); y_nan[5] = NaN
        x_inf = copy(x); x_inf[5] = Inf
        @test_throws DataValidationError estimate_nardl(y_nan, x; p=1, q=1)
        @test_throws DataValidationError estimate_nardl(y, x_inf; p=1, q=1)
    end

    @testset "v2.2.2 regression: EMP-065 test_bounds(::NARDLModel) forwards kwargs" begin
        rng = Xoshiro(222065)
        x = cumsum(randn(rng, 55))
        y = 0.6 .* x .+ randn(rng, 55)
        m = estimate_nardl(y, x; p=1, q=1, case=3)
        @test test_bounds(m) === m.bounds
        bt_nar = test_bounds(m; cv_source=:narayan, alpha=0.01)
        bt_nar_ref = test_bounds(m.ardl; cv_source=:narayan, alpha=0.01)
        @test bt_nar.cv_source === :narayan
        @test bt_nar.level ≈ 0.01 atol=1e-12
        @test bt_nar.fstat ≈ bt_nar_ref.fstat atol=1e-12
        @test bt_nar.f_upper ≈ bt_nar_ref.f_upper atol=1e-12
        bt_c2 = test_bounds(m; case=2, alpha=0.10)
        bt_c2_ref = test_bounds(m.ardl; case=2, alpha=0.10)
        @test bt_c2.case == 2
        @test bt_c2.fstat ≈ bt_c2_ref.fstat atol=1e-12
        @test_throws ArgumentError test_bounds(m; cv_source=:bogus)
        @test_throws ArgumentError test_bounds(m; cv_source=:narayan, alpha=0.025)
    end

    @testset "Issue #1169: Stine DoF-rescaled dynamic-multiplier bootstrap" begin
        # Pillar 1: exact pool variance identity (k_eff includes lag 0 for both partial sums)
        y_p, x_p = _nardl_dgp(116901, 40; θp=1.2, θn=-0.6)
        m_p = estimate_nardl(y_p, x_p; p=2, q=2, case=3)
        a_p = m_p.ardl
        k_eff = isempty(a_p.omitted) ? a_p.K : count(.!a_p.omitted)
        @test k_eff == 9  # intercept + 2 AR + 3 pos lags (0:2) + 3 neg lags (0:2)
        pool = MacroEconometricModels._bootstrap_residual_pool(a_p.residuals, k_eff;
                                                               center=true, dof_adjust=true)
        @test abs(mean(pool)) < 1e-12
        @test mean(abs2, pool) ≈ a_p.ssr / (a_p.n - k_eff) rtol=1e-12
        @test mean(abs2, pool) ≈ a_p.sigma2 rtol=1e-12

        # Pillar 2: scale equivariance (y -> 100y scales multiplier band widths by 100x)
        m_s = estimate_nardl(100.0 .* y_p, x_p; p=2, q=2, case=3)
        mm_1 = dynamic_multipliers(m_p, 4; bootstrap=true, n_boot=250, conf_level=0.68, rng=Xoshiro(116902))
        mm_s = dynamic_multipliers(m_s, 4; bootstrap=true, n_boot=250, conf_level=0.68, rng=Xoshiro(116902))
        w_1 = mm_1.m_pos_hi .- mm_1.m_pos_lo
        w_s = mm_s.m_pos_hi .- mm_s.m_pos_lo
        @test w_s ≈ 100.0 .* w_1 rtol=1e-6

        # Pillar 3: collinear regressor uses k_eff = count(.!a.omitted) < a.K without crashing
        X_col = hcat(x_p, fill(3.0, length(x_p)))
        m_col = estimate_nardl(y_p, X_col; asymmetric=[1], p=2, q=1, case=3)
        @test any(m_col.ardl.omitted)
        k_col = count(.!m_col.ardl.omitted)
        @test k_col == m_col.ardl.K - count(m_col.ardl.omitted)
        mm_col = dynamic_multipliers(m_col, 3; bootstrap=true, n_boot=120, conf_level=0.68, rng=Xoshiro(116903))
        @test all(isfinite, mm_col.m_pos_lo) && all(isfinite, mm_col.m_pos_hi)
        @test all(mm_col.m_pos_hi .> mm_col.m_pos_lo)

        # Pillar 4: small-T (T=40, n=38, k_eff=9, Stine sqrt(38/29)=1.1447) MC h=0 width & coverage
        R_mc = 120
        z68 = 0.994457883209753
        cov68_0 = 0
        cov90_0 = 0
        width_ratios = Float64[]
        φ_true = (0.5, 0.2)
        βp_true = (0.8, 0.3, 0.2)
        βn_true = (-0.5, -0.1, -0.1)
        for r in 1:R_mc
            rng = Xoshiro(1169100 + r)
            T_mc = 40
            x_mc = cumsum(randn(rng, T_mc))
            xp, xn = MacroEconometricModels._partial_sums(x_mc)
            y_mc = zeros(T_mc)
            for t in 3:T_mc
                y_mc[t] = 0.5 + φ_true[1] * y_mc[t - 1] + φ_true[2] * y_mc[t - 2] +
                          βp_true[1] * xp[t] + βp_true[2] * xp[t - 1] + βp_true[3] * xp[t - 2] +
                          βn_true[1] * xn[t] + βn_true[2] * xn[t - 1] + βn_true[3] * xn[t - 2] +
                          randn(rng)
            end
            m_mc = estimate_nardl(y_mc, x_mc; p=2, q=2, case=3)
            c_b0p = m_mc.ardl.x_idx[1][1]
            ols_se0 = sqrt(m_mc.ardl.vcov[c_b0p, c_b0p])
            mm68 = dynamic_multipliers(m_mc, 2; bootstrap=true, n_boot=200, conf_level=0.68, rng=Xoshiro(1169500 + r))
            mm90 = dynamic_multipliers(m_mc, 2; bootstrap=true, n_boot=200, conf_level=0.90, rng=Xoshiro(1169500 + r))
            push!(width_ratios, (mm68.m_pos_hi[1, 1] - mm68.m_pos_lo[1, 1]) / (2.0 * z68 * ols_se0))
            (mm68.m_pos_lo[1, 1] <= βp_true[1] <= mm68.m_pos_hi[1, 1]) && (cov68_0 += 1)
            (mm90.m_pos_lo[1, 1] <= βp_true[1] <= mm90.m_pos_hi[1, 1]) && (cov90_0 += 1)
        end
        # Pre-fix unscaled ratio was 0.8616 (cov68=0.550, cov90=0.842); post-fix tracks ~1.00
        @test 0.94 <= mean(width_ratios) <= 1.07
        @test 0.56 <= cov68_0 / R_mc <= 0.80
        @test 0.82 <= cov90_0 / R_mc <= 0.97
    end
end
