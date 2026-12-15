# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using DataFrames
using LinearAlgebra
using MacroEconometricModels
using Random
using Statistics
using Test

function _make_nowcast_data(; T_obs=120, nM=6, nQ=2, r=2, seed=42)
    rng = Random.Xoshiro(seed)
    A = r == 1 ? reshape([0.7], 1, 1) : r == 2 ? [0.7 0.1; 0.05 0.6] :
        0.5 * Matrix{Float64}(I, r, r)
    d = dgp_mixed_frequency_panel(rng; A=A, nM=nM, nQ=nQ, T=T_obs)
    return d.Y, d.F, d.Lambda_M, d.Lambda_Q
end

function _make_ragged_data(; T_obs=120, nM=6, nQ=2, n_missing=5, seed=42)
    Y, _, _, _ = _make_nowcast_data(T_obs=T_obs, nM=nM, nQ=nQ, seed=seed)
    for j in 1:3
        Y[(T_obs - n_missing + 1):T_obs, j] .= NaN
    end
    return Y
end

# =============================================================================
# 1. DFM Nowcasting
# =============================================================================

@testset "DFM Nowcasting" begin
    @testset "Basic estimation & EM convergence" begin
        Y, _, _, _ = _make_nowcast_data(T_obs=90, nM=4, nQ=1, r=2, seed=123)
        m = estimate_nowcast_dfm(Y, 4, 1; r=2, p=1, max_iter=20, tol=1e-3)
        @test m isa NowcastDFM{Float64}
        @test size(m.X_sm) == size(Y) && !any(isnan, m.X_sm)
        @test m.r == 2 && m.p == 1 && m.nM == 4 && m.nQ == 1
        @test m.n_iter >= 1 && isfinite(m.loglik)

        Y2, _, _, _ = _make_nowcast_data(T_obs=120, nM=6, nQ=2, r=2, seed=456)
        m2 = estimate_nowcast_dfm(Y2, 6, 2; r=2, p=1, max_iter=50, tol=1e-4)
        @test m2.n_iter <= 50 && isfinite(m2.loglik)

        # All monthly (no quarterly)
        rng = Random.Xoshiro(789)
        Ym = randn(rng, 80, 5)
        Ym[75:80, 3:5] .= NaN
        mm = estimate_nowcast_dfm(Ym, 5, 0; r=2, p=1, max_iter=20, tol=1e-3)
        @test size(mm.X_sm) == (80, 5) && !any(isnan, mm.X_sm) && mm.nM == 5 && mm.nQ == 0

        # Fills NaN correctly
        Y3, _, _, _ = _make_nowcast_data(T_obs=60, nM=3, nQ=1, r=1, seed=321)
        @test count(isnan, Y3) > 0
        @test count(isnan, estimate_nowcast_dfm(Y3, 3, 1; r=1, p=1, max_iter=30, tol=1e-3).X_sm) == 0

        # Single factor
        rng = Random.Xoshiro(111)
        F = cumsum(randn(rng, 60, 1), dims=1) * 0.1
        Y1 = F * randn(rng, 4, 1)' + 0.1 * randn(rng, 60, 4)
        m1 = estimate_nowcast_dfm(Y1, 4, 0; r=1, p=1, max_iter=20, tol=1e-3)
        @test m1.r == 1 && size(m1.F, 2) >= 1
    end

    @testset "Block structure, fewer series than factors (#209 R-30) & IID idio" begin
        Y, _, _, _ = _make_nowcast_data(T_obs=90, nM=6, nQ=2, r=2, seed=222)
        blocks = zeros(Int, 8, 2)
        blocks[1:3, 1] .= 1; blocks[4:6, 2] .= 1; blocks[7, 1] = 1; blocks[8, 2] = 1
        m = estimate_nowcast_dfm(Y, 6, 2; r=1, p=1, blocks=blocks, max_iter=20, tol=1e-3)
        @test size(m.blocks) == (8, 2) && !any(isnan, m.X_sm)

        # N = 4 < r * n_blocks = 6
        Y4, _, _, _ = _make_nowcast_data(T_obs=80, nM=3, nQ=1, r=2, seed=777)
        b3 = zeros(Int, 4, 3)
        b3[1, 1] = 1; b3[2, 2] = 1; b3[3, 3] = 1; b3[4, 1] = 1
        m3 = estimate_nowcast_dfm(Y4, 3, 1; r=2, p=1, blocks=b3, max_iter=15, tol=1e-3)
        @test size(m3.blocks) == (4, 3) && !any(isnan, m3.X_sm)

        # IID idiosyncratic
        Yi, _, _, _ = _make_nowcast_data(T_obs=60, nM=4, nQ=1, r=1, seed=333)
        mi = estimate_nowcast_dfm(Yi, 4, 1; r=1, p=1, idio=:iid, max_iter=20, tol=1e-3)
        @test mi.idio == :iid && !any(isnan, mi.X_sm)

        # MV5-H11: multi-block preserves all block factors in m.F and block-diagonal A/Q
        Ymb, _, _, _ = _make_nowcast_data(T_obs=90, nM=6, nQ=1, r=1, seed=811)
        b2 = hcat(ones(Int, 7), [1, 1, 1, 0, 0, 0, 1])
        m_mb = estimate_nowcast_dfm(Ymb, 6, 1; r=1, p=1, blocks=b2, max_iter=25, tol=1e-4)
        @test size(m_mb.F) == (90, 2)
        @test m_mb.A[1, 2] == 0.0 && m_mb.A[2, 1] == 0.0
        @test m_mb.Q[1, 2] == 0.0 && m_mb.Q[2, 1] == 0.0
    end

    @testset "EM monotonicity, quarterly AR(1) & identified idio loadings (MV5-C05, MED-05)" begin
        rng = Xoshiro(1205)
        d = dgp_mixed_frequency_panel(rng; A=reshape([-0.75], 1, 1), nM=4, nQ=1, T=60, idio_ar=0.7)
        Y = d.Y
        Mx = [mean(filter(!isnan, Y[:, j])) for j in 1:5]
        Wx = [std(filter(!isnan, Y[:, j])) for j in 1:5]
        xNaN = (Y .- Mx') ./ Wx'
        blocks = ones(Int, 5, 1)
        i_idio = collect(1:5)
        A, C, Q, R, Z0, V0 = MacroEconometricModels._dfm_init_cond(xNaN, 1, 1, blocks, 1, i_idio, :ar1)
        lls = Float64[]
        for _ in 1:15
            A, C, Q, R, Z0, V0, ll = MacroEconometricModels._dfm_em_step(
                xNaN, A, C, Q, R, Z0, V0, 1, 1, 1, i_idio, blocks, :ar1)
            push!(lls, ll)
        end
        @test all(isfinite, lls)
        @test all(diff(lls) .>= -1e-5)

        m = estimate_nowcast_dfm(Y, 4, 1; r=1, p=1, idio=:ar1, max_iter=30, tol=1e-6)
        # Monthly idiosyncratic loadings stay pinned at 1.0 under :ar1
        @test all(m.C[i, 5 + i] == 1.0 for i in 1:4)
        # Quarterly idiosyncratic AR(1) is updated (not frozen at 0.0)
        base_q = 5 + 4
        @test abs(m.A[base_q + 1, base_q + 1]) > 1e-4 && abs(m.A[base_q + 1, base_q + 1]) < 1.0
        # Normalized Mariano-Murasawa [1, 2, 3, 2, 1] / 3 weights on quarterly idio
        @test m.C[5, (base_q + 1):(base_q + 5)] ≈ [1.0, 2.0, 3.0, 2.0, 1.0] ./ 3.0 atol=1e-12

        # Mixed-frequency & block-structured panels converge cleanly without Z_0/scale drift
        sim_mf = dgp_mixed_frequency_panel(Xoshiro(202632); nM=6, nQ=1, T=120,
                                           ragged=1, ragged_target=true, burn=60)
        m_mf = @test_nowarn estimate_nowcast_dfm(sim_mf.Y, 6, 1; r=2, p=1, idio=:ar1, max_iter=100)
        @test m_mf.converged && m_mf.n_iter <= 50
        @test all(iszero, m_mf.Z_0)
        @test m_mf.Q[1:2, 1:2] == Matrix{Float64}(I, 2, 2)

        blocks_2 = hcat(ones(Int, 7), [1, 1, 1, 0, 0, 0, 1])
        m_blk = @test_nowarn estimate_nowcast_dfm(sim_mf.Y, 6, 1;
                                                  r=1, p=1, idio=:ar1, blocks=blocks_2, max_iter=100)
        @test m_blk.converged && m_blk.n_iter <= 50
        @test all(iszero, m_blk.C[4:6, 2])
    end

    @testset "Mariano-Murasawa temporal aggregation (#38)" begin
        rng = Random.Xoshiro(3838)
        T_obs, nM, nQ, r = 120, 3, 2, 2
        Y = randn(rng, T_obs, nM + nQ)
        for j in (nM+1):(nM+nQ), t in 1:T_obs
            mod(t, 3) != 0 && (Y[t, j] = NaN)
        end
        m = estimate_nowcast_dfm(Y, nM, nQ; r=r, p=1, max_iter=30)

        @test size(m.A, 1) == r * 5 + nM + 5 * nQ
        weights = [1.0, 2.0, 3.0, 2.0, 1.0]
        for q in 1:nQ, c in 1:r
            base_load = m.C[nM + q, c]
            if abs(base_load) > 1e-10
                for k in 1:4
                    @test m.C[nM + q, k * r + c] ≈ weights[k + 1] * base_load
                end
            end
        end
        for i in 1:nM, k in 1:4, c in 1:r
            @test m.C[i, k * r + c] == 0.0
        end

        m0 = estimate_nowcast_dfm(randn(rng, 80, 4), 4, 0; r=2, p=1, max_iter=10)
        @test size(m0.A, 1) == 2 * 1 + 4
    end

    @testset "Ragged edge filling, accuracy (DGP-07 #796), StatsAPI & validation" begin
        Y_rag = _make_ragged_data(T_obs=90, nM=5, nQ=1, n_missing=5, seed=444)
        m_rag = estimate_nowcast_dfm(Y_rag, 5, 1; r=2, p=1, max_iter=30, tol=1e-3)
        @test !any(isnan, m_rag.X_sm[86:90, 1:3])
        for j in 1:3
            valid = filter(!isnan, Y_rag[:, j])
            @test all(abs.(m_rag.X_sm[86:90, j]) .< 10 * std(valid) + abs(mean(valid)))
        end

        # EM-Kalman ragged nowcast beats naive carry-forward
        T_obs, nM, nQ, k = 240, 6, 2, 6
        ratios = map(444:448) do s
            d = dgp_mixed_frequency_panel(Random.Xoshiro(s); nM=nM, nQ=nQ, T=T_obs)
            truth = copy(d.Y)
            Y = copy(d.Y)
            Y[(T_obs - k + 1):T_obs, 1:3] .= NaN
            m = estimate_nowcast_dfm(Y, nM, nQ; r=2, p=1, max_iter=50)
            rows = (T_obs - k + 1):T_obs
            rmse_model = sqrt(mean((m.X_sm[rows, 1:3] .- truth[rows, 1:3]) .^ 2))
            rmse_naive = sqrt(mean((repeat(Y[T_obs - k, 1:3]', k, 1) .- truth[rows, 1:3]) .^ 2))
            @test isfinite(rmse_model) && isfinite(rmse_naive)
            rmse_model / rmse_naive
        end
        @test sum(ratios) / length(ratios) < 0.5

        # StatsAPI & input validation
        Ys, _, _, _ = _make_nowcast_data(T_obs=60, nM=4, nQ=1, r=1, seed=555)
        ms = estimate_nowcast_dfm(Ys, 4, 1; r=1, p=1, max_iter=10, tol=1e-2)
        @test loglikelihood(ms) == ms.loglik && predict(ms) == ms.X_sm && nobs(ms) == 60

        Yv = randn(Xoshiro(7203), 50, 5)
        @test_throws ArgumentError estimate_nowcast_dfm(Yv, 3, 3)
        @test_throws ArgumentError estimate_nowcast_dfm(Yv, 5, 0; r=0)
        @test_throws ArgumentError estimate_nowcast_dfm(Yv, 5, 0; idio=:foo)
    end

    @testset "DIAG-04 singular DFM init & DIAG-05 EM convergence guard" begin
        rng = Random.Xoshiro(98102)
        for Y_bad in (zeros(40, 4), ones(40, 4))
            err = try; estimate_nowcast_dfm(Y_bad, 4, 0; r=2, p=1, max_iter=5); nothing; catch e; e; end
            @test err isa SingularSystemError && err.cond !== nothing
        end
        x = randn(rng, 40)
        Y_rank1 = hcat(x, 2 .* x, 3 .* x, 4 .* x)
        err_r2 = try; estimate_nowcast_dfm(Y_rank1, 4, 0; r=2, p=1, max_iter=5); nothing; catch e; e; end
        @test err_r2 isa SingularSystemError && err_r2.cond !== nothing
        @test estimate_nowcast_dfm(Y_rank1, 4, 0; r=1, p=1, max_iter=5) isa NowcastDFM{Float64}

        rng = Random.Xoshiro(98201)
        Yd = randn(rng, 60, 3)
        Yd[55:60, 3] .= NaN
        for _ in 1:5
            m_nc = @test_logs (:warn, r"nowcast_dfm did not converge") match_mode=:any estimate_nowcast_dfm(
                Yd, 3, 0; r=1, p=1, max_iter=2, tol=1e-12)
            @test !m_nc.converged && m_nc.iterations == 2
        end
        m_conv = estimate_nowcast_dfm(Yd, 3, 0; r=1, p=1, max_iter=200, tol=1e-3)
        @test m_conv.converged && m_conv.iterations <= 200
        @test !(@test_logs (:warn, r"decreased") MacroEconometricModels._em_converged(90.0, 100.0, 1e-4))
        @test MacroEconometricModels._em_converged(100.001, 100.0, 1e-4)
    end
end

# =============================================================================
# 2. Bridge Equation Nowcasting & Coverage
# =============================================================================

@testset "Bridge Equation Nowcasting" begin
    @testset "Basic estimation, incomplete current quarter (T104 #203) & helpers" begin
        rng = Random.Xoshiro(500)
        Y = randn(rng, 90, 5)
        for t in 1:90
            mod(t, 3) != 0 && (Y[t, 4:5] .= NaN)
        end
        m = estimate_nowcast_bridge(Y, 3, 2; lagM=1, lagQ=1, lagY=1)
        @test m isa NowcastBridge{Float64} && m.nM == 3 && m.nQ == 2
        @test m.n_equations >= 1 && length(m.Y_nowcast) == 30 && !all(isnan, m.Y_nowcast)

        # Incomplete current quarter (T_obs = 92)
        rng = Random.Xoshiro(203)
        Y92 = randn(rng, 92, 5)
        for t in 1:92
            mod(t, 3) != 0 && (Y92[t, 4:5] .= NaN)
        end
        m92 = estimate_nowcast_bridge(Y92, 3, 2; lagM=1, lagQ=1, lagY=1)
        @test length(m92.Y_nowcast) == cld(92, 3) == 31
        @test isfinite(m92.Y_nowcast[end]) && abs(m92.Y_nowcast[end]) < 10

        # Equation combinations & monthly-to-quarterly aggregation
        combos4 = MacroEconometricModels._bridge_combinations(4, 1)
        @test size(combos4) == (10, 2)
        @test size(MacroEconometricModels._bridge_combinations(2, 0), 1) == 3
        @test size(MacroEconometricModels._bridge_combinations(5, 0), 1) == 15
        combos1 = MacroEconometricModels._bridge_combinations(1, 0)
        @test size(combos1, 1) == 1 && combos1[1, :] == [1, 1]
        combos3 = MacroEconometricModels._bridge_combinations(3, 0)
        @test size(combos3, 1) == 6
        @test combos3[1, :] == [1, 2] && combos3[2, :] == [1, 3] && combos3[3, :] == [2, 3]
        @test combos3[4, :] == [1, 1] && combos3[5, :] == [2, 2] && combos3[6, :] == [3, 3]

        Xm = hcat(ones(12), fill(2.0, 12))
        Xq = MacroEconometricModels._bridge_m2q(Xm, 4)
        @test size(Xq) == (4, 2) && all(Xq[:, 1] .≈ 1.0) && all(Xq[:, 2] .≈ 2.0)

        # Reasonable nowcast values & validation
        rng = Random.Xoshiro(600)
        Y600 = randn(rng, 120, 5)
        for t in 1:120; mod(t, 3) != 0 && (Y600[t, 4:5] .= NaN); end
        m600 = estimate_nowcast_bridge(Y600, 3, 2; lagM=1, lagQ=0, lagY=1)
        valid_nc = filter(!isnan, m600.Y_nowcast)
        !isempty(valid_nc) && @test all(abs.(valid_nc) .< 100)

        Yv = randn(Xoshiro(7205), 60, 5)
        @test_throws ArgumentError estimate_nowcast_bridge(Yv, 3, 3)
        @test_throws ArgumentError estimate_nowcast_bridge(Yv, 5, 0)
        @test_throws ArgumentError estimate_nowcast_bridge(Yv, 4, 1; lagQ=-1)
        @test_throws ArgumentError estimate_nowcast_bridge(Yv, 4, 1; lagY=-1)
    end

    @testset "Unreleased quarterly target isolation & exact Q20 recovery (MV5-C01)" begin
        rng = Xoshiro(2026)
        T_obs = 60  # 20 quarters
        Xm = randn(rng, T_obs, 2)
        Y = fill(NaN, T_obs, 3)
        Y[:, 1:2] = Xm
        for q in 1:19
            Y[3q, 3] = 2.0 * mean(Xm[(3q - 2):(3q), 1])
        end
        # Large Q20 shock on monthly indicator 1 while Q20 quarterly target is unreleased (NaN)
        Y[58:60, 1] .= 10.0
        m = estimate_nowcast_bridge(Y, 2, 1; lagM=0, lagQ=0, lagY=0)

        # Quarterly target column must NOT be forward-filled into X_sm
        @test isnan(m.X_sm[60, 3])
        # Univariate equation on indicator 1 (row 2 of combinations: [1, 1]) recovers [0.0, 2.0]
        @test m.coefficients[2] ≈ [0.0, 2.0] atol=1e-3
        @test m.Y_nowcast[20] ≈ 20.0 atol=1e-2

        # Multi-quarter trailing NaN targets with AR lag (iterative prediction)
        Y2 = copy(Y); Y2[57, 3] = NaN
        m2 = estimate_nowcast_bridge(Y2, 2, 1; lagM=0, lagQ=0, lagY=1)
        @test isfinite(m2.Y_nowcast[19]) && isfinite(m2.Y_nowcast[20])
    end

    @testset "Bridge edge cases: pairs, gaps, collinearity, short sample & multiple nQ" begin
        # 5 monthly indicators -> C(5,2) + 5 = 15 equations
        rng = Random.Xoshiro(9100)
        Y5 = randn(rng, 120, 7)
        for t in 1:120; mod(t, 3) != 0 && (Y5[t, 6:7] .= NaN); end
        m5 = estimate_nowcast_bridge(Y5, 5, 2; lagM=1, lagQ=1, lagY=1)
        @test m5.n_equations == 15 && size(m5.Y_individual, 2) == 15
        @test count(c -> length(c) > 0, m5.coefficients) >= 10

        # Interior / beginning / block gaps in monthly columns
        rng = Random.Xoshiro(9110)
        Yg = randn(rng, 90, 4)
        for t in 1:90; mod(t, 3) != 0 && (Yg[t, 4] = NaN); end
        Yg[15, 1] = NaN; Yg[30:32, 2] .= NaN; Yg[1:2, 3] .= NaN
        mg = estimate_nowcast_bridge(Yg, 3, 1; lagM=1, lagQ=0, lagY=1)
        @test mg isa NowcastBridge{Float64} && !any(isnan, mg.X_sm[1:90, 1:3])

        # End-of-column NaN forward fill
        rng = Random.Xoshiro(9120)
        Ye = randn(rng, 60, 3)
        for t in 1:60; mod(t, 3) != 0 && (Ye[t, 3] = NaN); end
        Ye[58:60, 1] .= NaN
        @test !any(isnan, estimate_nowcast_bridge(Ye, 2, 1; lagM=1, lagQ=0, lagY=1).X_sm[:, 1:2])

        # Entire column NaN fallback
        rng = Random.Xoshiro(9130)
        Yc = randn(rng, 60, 4)
        for t in 1:60; mod(t, 3) != 0 && (Yc[t, 4] = NaN); end
        Yc[:, 2] .= NaN
        mc = estimate_nowcast_bridge(Yc, 3, 1; lagM=1, lagQ=0, lagY=1)
        @test mc isa NowcastBridge{Float64} && all(isfinite.(mc.X_sm[:, 2]))

        # Collinear monthly indicators (singular XtX)
        rng = Random.Xoshiro(9140)
        Ycol = randn(rng, 90, 4)
        Ycol[:, 2] .= Ycol[:, 1]
        for t in 1:90; mod(t, 3) != 0 && (Ycol[t, 4] = NaN); end
        mcol = estimate_nowcast_bridge(Ycol, 3, 1; lagM=1, lagQ=0, lagY=1)
        @test mcol isa NowcastBridge{Float64} && !all(isnan, mcol.Y_nowcast)

        # Very short sample (6 quarters)
        rng = Random.Xoshiro(9150)
        Ys = randn(rng, 18, 4)
        for t in 1:18; mod(t, 3) != 0 && (Ys[t, 4] = NaN); end
        Ys[[6, 9, 12], 4] .= NaN
        @test estimate_nowcast_bridge(Ys, 3, 1; lagM=1, lagQ=0, lagY=1) isa NowcastBridge{Float64}

        # Multiple quarterly variables with pairs
        rng = Random.Xoshiro(9160)
        Yq = randn(rng, 120, 7)
        for t in 1:120; mod(t, 3) != 0 && (Yq[t, 5:7] .= NaN); end
        mq = estimate_nowcast_bridge(Yq, 4, 3; lagM=1, lagQ=1, lagY=1)
        @test mq.n_equations == 10 && mq.nQ == 3 && length(mq.Y_nowcast) == 40
    end

    @testset "Direct _bridge_fill_monthly coverage" begin
        X1 = MacroEconometricModels._bridge_fill_monthly(Float64[1 10; 2 20; NaN NaN; 4 40; 5 50], 2)
        @test !any(isnan, X1) && X1[3, 1] ≈ 3.0 && X1[3, 2] ≈ 30.0

        X2 = MacroEconometricModels._bridge_fill_monthly(Float64[NaN 10; NaN 20; 3 30; 4 40], 2)
        @test !any(isnan, X2) && X2[1, 1] ≈ 3.0 && X2[2, 1] ≈ 3.0

        X3 = MacroEconometricModels._bridge_fill_monthly(Float64[1 10; 2 20; NaN NaN], 2)
        @test !any(isnan, X3) && X3[3, 1] ≈ 2.0 && X3[3, 2] ≈ 20.0

        X4 = MacroEconometricModels._bridge_fill_monthly(Float64[1 NaN; 2 NaN; 3 NaN], 2)
        @test !any(isnan, X4) && all(X4[:, 2] .== 0.0)

        Y5 = zeros(Float64, 8, 1); Y5[1, 1] = 2.0; Y5[2:6, 1] .= NaN; Y5[7, 1] = 8.0; Y5[8, 1] = 10.0
        X5 = MacroEconometricModels._bridge_fill_monthly(Y5, 1)
        @test !any(isnan, X5)
        for t in 2:6
            @test X5[t, 1] ≈ 2.0 + (8.0 - 2.0) * Float64(t - 1) / 6.0
        end
    end
end

# =============================================================================
# 3. Unified nowcast() & forecast() Dispatches
# =============================================================================

@testset "Nowcast and Forecast Dispatches" begin
    Y_nc, _, _, _ = _make_nowcast_data(T_obs=60, nM=4, nQ=1, r=1, seed=700)
    m_dfm = estimate_nowcast_dfm(Y_nc, 4, 1; r=1, p=1, max_iter=20, tol=1e-3)

    res_dfm = nowcast(m_dfm)
    @test res_dfm isa NowcastResult{Float64} && res_dfm.method == :dfm
    @test isfinite(res_dfm.nowcast) && isfinite(res_dfm.forecast)
    @test abs(res_dfm.nowcast) < 10 && abs(res_dfm.forecast) < 10 && res_dfm.target_index == 5
    @test nowcast(m_dfm; target_var=3).target_index == 3

    fc_dfm = forecast(m_dfm, 6)
    @test size(fc_dfm) == (6, 5) && !any(isnan, fc_dfm)
    @test length(forecast(m_dfm, 3; target_var=1)) == 3

    # MV5-H05: partial-quarter (T_obs % 3 != 0) DFM aligns nowcast & forecast to quarter-ends
    Y_nc61, _, _, _ = _make_nowcast_data(T_obs=61, nM=4, nQ=1, r=1, seed=701)
    m_dfm61 = estimate_nowcast_dfm(Y_nc61, 4, 1; r=1, p=1, max_iter=20, tol=1e-3)
    res_dfm61 = nowcast(m_dfm61)
    fc_dfm61 = forecast(m_dfm61, 5; target_var=5)
    @test res_dfm61.nowcast ≈ fc_dfm61.values[2] atol=1e-10
    @test res_dfm61.forecast ≈ fc_dfm61.values[5] atol=1e-10

    rng = Random.Xoshiro(1300)
    Yb = randn(rng, 60, 4); Yb[55:60, 3:4] .= NaN
    m_bvar = estimate_nowcast_bvar(Yb, 2, 2; lags=2, max_iter=20)
    res_bvar = nowcast(m_bvar)
    @test res_bvar isa NowcastResult{Float64} && res_bvar.method == :bvar
    @test isfinite(res_bvar.nowcast) && abs(res_bvar.nowcast) < 10

    fc_bvar = forecast(estimate_nowcast_bvar(randn(Random.Xoshiro(1600), 60, 4), 2, 2; lags=2, max_iter=10), 6)
    @test size(fc_bvar) == (6, 4) && !any(isnan, fc_bvar)

    rng = Random.Xoshiro(1400)
    Ybr = randn(rng, 90, 4)
    for t in 1:90; mod(t, 3) != 0 && (Ybr[t, 4] = NaN); end
    res_br = nowcast(estimate_nowcast_bridge(Ybr, 3, 1; lagM=1, lagQ=0, lagY=1))
    @test res_br isa NowcastResult{Float64} && res_br.method == :bridge
end
