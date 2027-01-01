# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using LinearAlgebra
using Statistics
using Distributions
using Random
using StatsAPI
using MacroEconometricModels

const qfm_nobs = MacroEconometricModels.nobs

function _qfm_trace_r2(A::AbstractMatrix, B::AbstractMatrix)
    QA = Matrix(qr(A).Q)
    QB = Matrix(qr(B).Q)
    size(QA, 2) == size(QB, 2) ||
        throw(DimensionMismatch("_qfm_trace_r2 requires equal column counts"))
    return tr((QA' * QB) * (QB' * QA)) / size(B, 2)
end

@testset "Quantile Factor Model — Selection, Grid, Spanning & Constancy (QFM-04/05)" begin

    # =========================================================================
    # QFM-04 (#886): Rank-minimization & check-loss IC factor selection
    # =========================================================================
    @testset "Quantile Factor Selection & IC (QFM-04)" begin
        @testset "Location-scale DGP rank detection across quantiles" begin
            rng = MersenneTwister(8861)
            T_obs, N = 200, 80
            z = randn(rng, T_obs)
            f1 = 1.5 .* randn(rng, T_obs)
            f2 = exp.(0.6 .* z) .+ 0.3
            e = randn(rng, T_obs, N)

            lam1 = 1.5 .* randn(rng, N)
            lam2 = 0.6 .+ 0.8 .* rand(rng, N)
            X_ls = f1 * lam1' .+ (f2 * lam2') .* e

            ic_low = select_qfm_factors(X_ls, 5, 0.1; init=:quantile_svd, n_starts=2, seed=42)
            ic_med = select_qfm_factors(X_ls, 5, 0.5; init=:quantile_svd, n_starts=2, seed=42)
            ic_high = select_qfm_factors(X_ls, 5, 0.9; init=:quantile_svd, n_starts=2, seed=42)

            @test ic_low isa QFMICResult{Float64}
            @test ic_low.tau == 0.1 && ic_low.r_max == 5
            @test length(ic_low.sigma_sq) == 5 && length(ic_low.loss) == 6
            @test length(ic_low.IC1) == 6 && length(ic_low.IC2) == 6 && length(ic_low.IC3) == 6
            @test issorted(ic_low.loss; rev=true)
            @test ic_low.r_rank == 2 && ic_med.r_rank == 1 && ic_high.r_rank == 2
            @test ic_med.r_IC1 == 1 && ic_med.r_IC2 == 1
            @test ic_low.r_IC1 >= 2 && ic_high.r_IC1 >= 2

            # Heavy-tailed t(3) location-scale DGP
            rng = Random.Xoshiro(8862)
            T2, N2 = 200, 80
            f1_t = 1.5 .* randn(rng, T2)
            f2_t = exp.(0.6 .* randn(rng, T2)) .+ 0.3
            lam1_t = 1.2 .* randn(rng, N2)
            lam2_t = 0.7 .+ 1.1 .* rand(rng, N2)
            X_t3 = f1_t * lam1_t' .+ (f2_t * lam2_t') .* (0.5 .* rand(rng, TDist(3), T2, N2))

            ic_t_low = select_qfm_factors(X_t3, 5, 0.1; init=:quantile_svd, n_starts=2, seed=42)
            ic_t_med = select_qfm_factors(X_t3, 5, 0.5; init=:quantile_svd, n_starts=2, seed=42)
            ic_t_high = select_qfm_factors(X_t3, 5, 0.9; init=:quantile_svd, n_starts=2, seed=42)
            @test ic_t_low.r_rank == 2 && ic_t_med.r_rank == 1 && ic_t_high.r_rank == 2
        end

        @testset "Pure location DGP and zero-factor noise panel" begin
            rng = MersenneTwister(8863)
            T_obs, N = 150, 60
            X_loc = randn(rng, T_obs, 2) * randn(rng, N, 2)' .+ 0.35 .* randn(rng, T_obs, N)

            ic_loc = select_qfm_factors(X_loc, 5, 0.5; n_starts=2, seed=42)
            @test ic_loc.r_rank == 2 && ic_loc.r_IC1 == 2 && ic_loc.r_IC2 == 2 && ic_loc.r_IC3 == 2

            ic_sm = select_qfm_factors(X_loc, 4, 0.5; method=:smoothed_iqr, n_starts=2, seed=42)
            @test ic_sm.r_rank == 2 && ic_sm.r_IC2 == 2

            X_noise = randn(rng, T_obs, N)
            ic_noise = select_qfm_factors(X_noise, 4, 0.5; warn_boundary=false, n_starts=2, seed=42)
            @test ic_noise.r_IC1 == 0 && ic_noise.r_IC2 == 0 && ic_noise.r_IC3 == 0
            @test ic_noise.loss[1] >= ic_noise.loss[end]
        end

        @testset "Threshold scale, boundary warnings, and :auto dispatch" begin
            rng = MersenneTwister(8864)
            T_obs, N = 120, 50
            X3 = randn(rng, T_obs, 3) * randn(rng, N, 3)' .+ 0.3 .* randn(rng, T_obs, N)

            ic_bnd = @test_logs (:warn, r"boundary|r_max") select_qfm_factors(X3, 2, 0.5; n_starts=2)
            @test ic_bnd.r_rank == 2 || ic_bnd.r_IC1 == 2
            ic_nowarn = @test_nowarn select_qfm_factors(X3, 2, 0.5; warn_boundary=false, n_starts=2)
            @test ic_nowarn.r_rank == ic_bnd.r_rank

            ic_s1 = select_qfm_factors(X3, 5, 0.5; threshold_scale=1.0, n_starts=2)
            ic_s2 = select_qfm_factors(X3, 5, 0.5; threshold_scale=2.0, n_starts=2)
            ic_big = select_qfm_factors(X3, 5, 0.5; threshold_scale=100.0, n_starts=2)
            @test ic_s2.threshold_PNT ≈ 2.0 * ic_s1.threshold_PNT rtol=1e-12
            @test ic_s2.r_rank <= ic_s1.r_rank && ic_big.r_rank == 0

            qfm_auto_rank = estimate_qfm(X3, :auto, 0.5; r_max=5, criterion=:rank, n_starts=2)
            @test qfm_auto_rank isa QuantileFactorModel{Float64}
            @test qfm_auto_rank.r == 3 && qfm_auto_rank.tau == 0.5

            qfm_auto_ic2 = estimate_qfm(X3, :auto, 0.5; r_max=5, criterion=:ic2,
                                        method=:smoothed_iqr, cov_type=:asymptotic, n_starts=2)
            @test qfm_auto_ic2.r == 3 && qfm_auto_ic2.method == :smoothed_iqr
            @test size(qfm_auto_ic2.se_loadings) == (N, 3) && size(qfm_auto_ic2.se_factors) == (T_obs, 3)

            for crit in (:ic1, :ic3)
                @test estimate_qfm(X3, :auto, 0.5; r_max=5, criterion=crit, n_starts=2).r == 3
            end

            X_noise = randn(rng, 100, 40)
            q_zero = @test_logs (:warn, r"clamping to r=1") estimate_qfm(
                X_noise, :auto, 0.5; r_max=3, criterion=:ic2, warn_boundary=false, n_starts=2,
            )
            @test q_zero.r == 1
        end

        @testset "RSER-01 constructor, display, Float32, fallback, and validation" begin
            rng = MersenneTwister(8865)
            T_obs, N = 100, 40
            X = randn(rng, T_obs, 2) * randn(rng, N, 2)' .+ 0.35 .* randn(rng, T_obs, N)

            ic = select_qfm_factors(X, 4, 0.25; n_starts=2)
            ic_copy = QFMICResult{Float64}(
                ic.tau, ic.r_max, ic.sigma_sq, ic.threshold_PNT, ic.r_rank,
                ic.loss, ic.IC1, ic.IC2, ic.IC3, ic.r_IC1, ic.r_IC2, ic.r_IC3,
            )
            @test ic_copy.tau == ic.tau && ic_copy.r_rank == ic.r_rank && ic_copy.IC2 == ic.IC2

            for backend in (:text, :latex, :html)
                MacroEconometricModels.with_display_backend(backend) do
                    @test !isempty(sprint(show, ic))
                    @test !isempty(sprint(report, ic))
                end
            end

            X32 = Float32.(X)
            ic32 = select_qfm_factors(X32, 4, 0.25f0; n_starts=2)
            @test ic32 isa QFMICResult{Float32} && eltype(ic32.sigma_sq) === Float32
            @test eltype(ic32.IC1) === Float32 && typeof(ic32.threshold_PNT) === Float32
            @test ic32.r_rank == 2

            qfm32 = estimate_qfm(X32, :auto, 0.25f0; r_max=4, n_starts=2)
            @test qfm32 isa QuantileFactorModel{Float32} && qfm32.r == 2

            @test select_qfm_factors(round.(Int, 10 .* X), 4, 0.5; n_starts=2) isa QFMICResult{Float64}

            @test_throws ArgumentError select_qfm_factors(X, 0, 0.5)
            @test_throws ArgumentError select_qfm_factors(X, N + 1, 0.5)
            @test_throws ArgumentError select_qfm_factors(X, 4, 0.0)
            @test_throws ArgumentError select_qfm_factors(X, 4, 1.0)
            @test_throws ArgumentError select_qfm_factors(X, 4, 0.5; threshold_scale=0.0)
            @test_throws ArgumentError select_qfm_factors(X, 4, 0.5; threshold_scale=-1.0)
            @test_throws ArgumentError select_qfm_factors(X, 4, 0.5; method=:invalid_method)
            @test_throws ArgumentError estimate_qfm(X, :bogus, 0.5)
            @test_throws ArgumentError estimate_qfm(X, :auto, 0.5; criterion=:invalid_crit)

            # EMP-108: :cov_type forwards cleanly through estimate_qfm(:auto) via _qfm_ic_split_kwargs
            qfm_ct = estimate_qfm(X, :auto, 0.5; r_max=4, cov_type=:asymptotic, n_starts=2, seed=42)
            qfm_fix_ct = estimate_qfm(X, qfm_ct.r, 0.5; cov_type=:asymptotic, n_starts=2, seed=42)
            @test qfm_ct.se_loadings !== nothing && size(qfm_ct.se_loadings) == (N, qfm_ct.r)
            @test isapprox(qfm_ct.se_loadings, qfm_fix_ct.se_loadings; atol=1e-10)
            @test isapprox(qfm_ct.se_factors, qfm_fix_ct.se_factors; atol=1e-10)
            @test_throws MethodError estimate_qfm(X, 2, 0.5; se=:asymptotic)
            @test_throws MethodError estimate_qfm(X, :auto, 0.5; r_max=4, se=:asymptotic)
        end
    end

    # =========================================================================
    # QFM-05 (#887): QuantileFactorGrid, Spanning Diagnostics & Loading Constancy
    # =========================================================================
    @testset "Multi-Quantile Grid, Spanning & Loading Constancy (QFM-05)" begin
        @testset "Homoskedastic Gaussian DGP: spanning cancor > 0.95 & non-rejection" begin
            rng = Random.Xoshiro(88707)
            T_obs, N, r = 200, 80, 2
            X_hom = randn(rng, T_obs, r) * randn(rng, N, r)' .+ 0.2 .* randn(rng, T_obs, N)
            taus = [0.1, 0.5, 0.9]
            vnames = ["S$i" for i in 1:N]

            grid = estimate_qfm(X_hom, r, taus; varnames=vnames, n_starts=2, seed=42, threaded=true)
            grid_seq = estimate_qfm(X_hom, r, taus; varnames=vnames, n_starts=2, seed=42, threaded=false)

            @test grid isa QuantileFactorGrid{Float64}
            @test length(grid) == 3 && eachindex(grid) == 1:3
            @test firstindex(grid) == 1 && lastindex(grid) == 3
            @test collect(grid) == grid.models && grid.r_by_tau == [2, 2, 2]
            @test grid.varnames == vnames && qfm_nobs(grid) == T_obs
            @test grid[1] === grid.models[1] && grid[tau=0.1] === grid[1]
            @test grid[tau=0.5] === grid[2] && grid[tau=0.9] === grid[3]
            @test grid[tau=0.5 + 5e-9] === grid[2]
            @test_throws KeyError grid[tau=0.25]
            @test_throws BoundsError grid[4]

            for j in 1:3
                @test grid[j].factors == grid_seq[j].factors
                @test grid[j].loadings == grid_seq[j].loadings
                @test grid[j].objective == grid_seq[j].objective
            end
            @test grid.manifest isa ReproManifest && grid.manifest.seed == 42

            pca = estimate_factors(X_hom, r)
            span_grid = test_qfm_spanning(grid, pca)
            span_mat = test_qfm_spanning(grid, X_hom; r_pca=r, standardize=pca.standardized)
            span_auto = test_qfm_spanning(grid)
            span_single = test_qfm_spanning(grid[tau=0.1], pca)

            @test span_grid isa QFMSpanningResult{Float64}
            @test span_grid.r_pca == r && span_grid.r_qfm == [2, 2, 2] && qfm_nobs(span_grid) == T_obs
            for j in 1:3
                @test length(span_grid.cancor[j]) == r
                @test all(>(0.95), span_grid.cancor[j])
                @test all(>(0.90), span_grid.ols_r2[j])
                @test all(>(0.70), span_grid.quantile_r1[j])
                @test !any(span_grid.unspanned[j])
            end
            @test span_grid.cancor == span_mat.cancor && span_auto.r_pca == r
            @test span_single.ols_r2[1] == span_grid.ols_r2[1]
            @test span_single.quantile_r1[1] == span_grid.quantile_r1[1]
            @test span_single.cancor[1] == span_grid.cancor[1]

            ct_block = test_qfm_loading_constancy(grid, 0.1, 0.5;
                                                  n_boot=299, bootstrap=:block, seed=101)
            @test ct_block isa QFMLoadingConstancyTest{Float64} && ct_block isa StatsAPI.HypothesisTest
            @test StatsAPI.pvalue(ct_block) >= 0.05
            @test StatsAPI.nobs(ct_block) == T_obs && StatsAPI.dof(ct_block) == 2 * (N - 2)
            @test ct_block.n_boot == 299 && length(ct_block.boot_stats) == 299

            ct_wild = test_qfm_loading_constancy(grid, 0.1, 0.9;
                                                 n_boot=99, bootstrap=:wild, seed=102)
            @test StatsAPI.pvalue(ct_wild) >= 0.05

            ct_seq = test_qfm_loading_constancy(grid, 0.1, 0.5;
                                                n_boot=49, bootstrap=:block, threaded=false, seed=101)
            ct_par = test_qfm_loading_constancy(grid, 0.1, 0.5;
                                                n_boot=49, bootstrap=:block, threaded=true, seed=101)
            @test ct_seq.statistic == ct_par.statistic
            @test ct_seq.boot_stats == ct_par.boot_stats
            @test ct_seq.pvalue == ct_par.pvalue

            ct_same = test_qfm_loading_constancy(grid, 0.5, 0.5; n_boot=29, seed=1)
            @test ct_same.statistic == 0.0 && StatsAPI.pvalue(ct_same) == 1.0
        end

        @testset "Tail-risk factor DGP: unspanned 2nd factor & loading constancy rejection" begin
            rng = Random.Xoshiro(88702)
            T_obs, N = 200, 80
            f1 = 1.7 .* randn(rng, T_obs)
            lam1 = 1.5 .* randn(rng, N)
            g = 0.2 .+ 1.9 .* Float64.(rand(rng, T_obs) .> 0.5)
            lam2 = 0.6 .+ 0.8 .* rand(rng, N)
            X_tail = f1 * lam1' .+ (g * lam2') .* randn(rng, T_obs, N)

            grid_tail = estimate_qfm(X_tail, :auto, [0.1, 0.5, 0.9]; r_max=5,
                                     init=:quantile_svd, n_starts=2, seed=77)
            @test grid_tail.r_by_tau == [2, 1, 2]

            span_tail = test_qfm_spanning(grid_tail, X_tail)
            @test span_tail.r_pca == 1
            @test span_tail.ols_r2[1][1] > 0.85 && span_tail.ols_r2[1][2] < 0.25
            @test span_tail.unspanned[1] == [false, true]
            @test span_tail.unspanned[2] == [false]
            @test span_tail.ols_r2[3][2] < 0.25 && span_tail.unspanned[3][2] == true

            span_pca2 = test_qfm_spanning(grid_tail[tau=0.1], X_tail; r_pca=2)
            @test span_pca2.ols_r2[1][2] < 0.25 && span_pca2.unspanned[1][2] == true

            ct_tail = test_qfm_loading_constancy(grid_tail, 0.1, 0.5;
                                                 n_boot=299, bootstrap=:block, seed=77)
            @test StatsAPI.pvalue(ct_tail) < 0.05

            ct_rev = test_qfm_loading_constancy(grid_tail, 0.5, 0.1;
                                                n_boot=49, bootstrap=:block, seed=77)
            @test StatsAPI.pvalue(ct_rev) < 0.05

            ct_mat = test_qfm_loading_constancy(X_tail, 0.1, 0.5; r=2,
                                                init=:quantile_svd, n_boot=49,
                                                bootstrap=:wild, seed=77)
            @test StatsAPI.pvalue(ct_mat) < 0.05

            # MV4-H6: :wild bootstrap preserves power under skewness/asymmetry alternatives
            # (previously double-centered by .- R_obs and used PCA null, killing power).
            # (a) Asymmetric tail factor active at τ=0.1 vs inactive at median τ=0.5
            dq_sk = dgp_quantile_factors(Xoshiro(42); T=150, N=40,
                                         location_factors=1, scale_factors=0, asym_factors=1)
            ct_wild_sk = test_qfm_loading_constancy(dq_sk.X, 0.1, 0.5; r=2,
                                                    init=:quantile_svd, n_boot=49,
                                                    bootstrap=:wild, seed=77)
            @test StatsAPI.pvalue(ct_wild_sk) < 0.05

            # (b) Distinct orthogonal left-tail vs right-tail loading subspaces (τ=0.1 vs τ=0.9)
            dq_lr = dgp_quantile_factors(Xoshiro(88705); T=200, N=60, location_factors=1,
                                         scale_factors=0, asym_factors=0, nu=Inf, idio_scale=1.0)
            dq_neg = dgp_quantile_factors(Xoshiro(88706); T=200, N=60, location_factors=0,
                                          scale_factors=1, asym_factors=0, nu=Inf)
            dq_pos = dgp_quantile_factors(Xoshiro(88707); T=200, N=60, location_factors=0,
                                          scale_factors=1, asym_factors=0, nu=Inf)
            e_lr = dq_lr.X .- dq_lr.F_loc * dq_lr.Lambda_loc'
            l_neg = vcat(ones(30), zeros(30))
            l_pos = vcat(zeros(30), ones(30))
            X_lr = dq_lr.F_loc * dq_lr.Lambda_loc' .+ (dq_neg.F_scale * l_neg') .* min.(e_lr, 0.0) .+
                   (dq_pos.F_scale * l_pos') .* max.(e_lr, 0.0) .+ 0.25 .* e_lr
            ct_wild_lr = test_qfm_loading_constancy(X_lr, 0.1, 0.9; r=2,
                                                    init=:quantile_svd, n_boot=49,
                                                    bootstrap=:wild, seed=77)
            @test StatsAPI.pvalue(ct_wild_lr) < 0.05
        end

        @testset "Vector rank specification, smoothed grid, constructors, display & Float32" begin
            rng = Random.Xoshiro(88703)
            T_obs, N = 100, 30
            X = randn(rng, T_obs, 2) * randn(rng, N, 2)' .+ 0.2 .* randn(rng, T_obs, N)

            grid_vec = estimate_qfm(X, [2, 1, 2], [0.1, 0.5, 0.9]; seed=12)
            @test grid_vec.r_by_tau == [2, 1, 2] && grid_vec[2].r == 1

            grid_sm = estimate_qfm(X, 2, [0.25, 0.75]; method=:smoothed_iqr, seed=13)
            ct_sm = test_qfm_loading_constancy(grid_sm, 0.25, 0.75; n_boot=29, seed=13)
            @test ct_sm isa QFMLoadingConstancyTest{Float64} && 0.0 < StatsAPI.pvalue(ct_sm) <= 1.0

            # Compact asymmetric DGP grid + spanning + constancy coverage
            sim_qf = dgp_quantile_factors(Xoshiro(1101); T=70, N=10,
                                          location_factors=1, scale_factors=1, asym_factors=1)
            qgrid_sm = estimate_qfm(sim_qf.X, 2, [0.25, 0.75]; max_iter=15, seed=11)
            @test test_qfm_spanning(qgrid_sm, sim_qf.X) isa QFMSpanningResult
            @test test_qfm_loading_constancy(qgrid_sm, 0.25, 0.75; n_boot=5, seed=11) isa QFMLoadingConstancyTest

            g_copy = QuantileFactorGrid{Float64}(
                grid_vec.taus, grid_vec.models, grid_vec.r_by_tau,
                grid_vec.varnames, grid_vec.manifest,
            )
            @test g_copy.taus == grid_vec.taus && g_copy.r_by_tau == grid_vec.r_by_tau

            span_v = test_qfm_spanning(grid_vec, X; r_pca=2)
            s_copy = QFMSpanningResult{Float64}(
                span_v.taus, span_v.r_qfm, span_v.r_pca, span_v.ols_r2,
                span_v.quantile_r1, span_v.cancor, span_v.unspanned,
                span_v.threshold, span_v.n_obs, span_v.n_vars,
            )
            @test s_copy.ols_r2 == span_v.ols_r2

            ct_copy = QFMLoadingConstancyTest{Float64}(
                ct_sm.tau1, ct_sm.tau2, ct_sm.r1, ct_sm.r2, ct_sm.statistic,
                ct_sm.pvalue, ct_sm.boot_stats, ct_sm.n_boot, ct_sm.block_length,
                ct_sm.bootstrap, ct_sm.n_obs, ct_sm.n_vars, ct_sm.dof, ct_sm.manifest,
            )
            @test ct_copy.statistic == ct_sm.statistic && ct_copy.pvalue == ct_sm.pvalue

            for obj in (grid_vec, span_v, ct_sm)
                for be in (:text, :latex, :html)
                    MacroEconometricModels.with_display_backend(be) do
                        @test !isempty(sprint(show, obj))
                        @test !isempty(sprint(report, obj))
                    end
                end
            end
            @test occursin("Reproducibility: seed=12", sprint(io -> report(io, grid_vec; repro=true)))
            @test occursin("Reproducibility: seed=13", sprint(io -> report(io, ct_sm; repro=true)))

            X32 = Float32.(X)
            g32 = estimate_qfm(X32, 2, Float32[0.2, 0.8]; seed=32)
            @test g32 isa QuantileFactorGrid{Float32} && eltype(g32.taus) === Float32
            @test test_qfm_spanning(g32, X32; r_pca=2) isa QFMSpanningResult{Float32}
            @test test_qfm_loading_constancy(g32, 0.2f0, 0.8f0; n_boot=19, seed=32) isa QFMLoadingConstancyTest{Float32}

            X_int = round.(Int, 10 .* X)
            @test estimate_qfm(X_int, 2, [0.25, 0.75]; seed=1) isa QuantileFactorGrid{Float64}
            @test test_qfm_loading_constancy(X_int, 0.25, 0.75; r=2, n_boot=19, seed=1) isa QFMLoadingConstancyTest{Float64}

            @test_throws ArgumentError estimate_qfm(X, 2, Float64[])
            @test_throws ArgumentError estimate_qfm(X, 2, [0.0, 0.5])
            @test_throws ArgumentError estimate_qfm(X, 2, [0.5, 1.0])
            @test_throws ArgumentError estimate_qfm(X, [1, 2], [0.2, 0.5, 0.8])
            @test_throws ArgumentError estimate_qfm(X, :bogus, [0.2, 0.8])
            @test_throws ArgumentError estimate_qfm(X, 2, [0.2, 0.8]; varnames=["bad"])
            @test_throws ArgumentError test_qfm_spanning(grid_vec, X; threshold=1.5)
            @test_throws ArgumentError test_qfm_spanning(grid_vec, X; r_pca=:bogus)
            @test_throws ArgumentError test_qfm_loading_constancy(grid_vec, 0.1, 0.5; n_boot=0)
            @test_throws ArgumentError test_qfm_loading_constancy(grid_vec, 0.1, 0.5; block_length=-1)
            @test_throws ArgumentError test_qfm_loading_constancy(grid_vec, 0.1, 0.5; bootstrap=:bogus)
            @test_throws ArgumentError test_qfm_loading_constancy(X, 0.0, 0.5; r=2)
            @test_throws ArgumentError test_qfm_loading_constancy(X, 0.1, 0.5; r=[1])
        end
    end

    @testset "dgp_quantile_factors heavy-tail breakdown & rank recovery (#891, #892)" begin
        rng = Random.Xoshiro(101)
        d1 = dgp_quantile_factors(rng; T=80, N=30, seed=77)
        d2 = dgp_quantile_factors(; T=80, N=30, seed=77)
        @test d1.X == d2.X && d1.F_loc == d2.F_loc && d1.Lambda_scale == d2.Lambda_scale
        @test d1.seed == 77 && size(d1.X) == (80, 30) && d1.r == 2
        @test d1.true_r(0.50) == 1 && d1.true_r(0.10) == 2 && d1.true_r(0.90) == 2
        @test size(d1.true_factors(0.50)) == (80, 1) && size(d1.true_loadings(0.10)) == (30, 2)
        @test_throws ArgumentError dgp_quantile_factors(; T=1, N=30)
        @test_throws ArgumentError dgp_quantile_factors(; T=80, N=1)
        @test_throws ArgumentError dgp_quantile_factors(; T=80, N=30, location_factors=-1)
        @test_throws ArgumentError dgp_quantile_factors(; T=80, N=30, nu=-1.0)
        @test_throws ArgumentError d1.true_r(0.0)
        @test_throws ArgumentError d1.true_factors(1.0)
        @test_throws ArgumentError d1.true_loadings(-0.1)

        T_qfm, N_qfm = 200, 80
        rng = Random.Xoshiro(1)
        dq = dgp_quantile_factors(rng; T=T_qfm, N=N_qfm,
                                  location_factors=1, scale_factors=1,
                                  asym_factors=0, nu=2.0)
        @test dq.true_r(0.50) == 1 && dq.true_r(0.10) == 2 && dq.true_r(0.90) == 2

        pca2 = estimate_factors(dq.X, 2)
        r2_pca2 = _qfm_trace_r2(pca2.factors, dq.true_factors(0.10))

        q50 = estimate_qfm(dq.X, 1, 0.50; standardize=false, cov_type=:none,
                           n_starts=2, threaded=false, rng=Random.Xoshiro(89102))
        @test _qfm_trace_r2(q50.factors, dq.true_factors(0.50)) > 0.90

        q10 = estimate_qfm(dq.X, 2, 0.10; standardize=false, cov_type=:none,
                           n_starts=2, threaded=false, rng=Random.Xoshiro(89103))
        r2_q10 = _qfm_trace_r2(q10.factors, dq.true_factors(0.10))
        @test r2_q10 > 0.85 && r2_pca2 < 0.65 && r2_q10 > r2_pca2 + 0.25

        dq_cauchy = dgp_quantile_factors(Random.Xoshiro(89108); T=T_qfm, N=N_qfm,
                                         location_factors=1, scale_factors=1,
                                         asym_factors=0, nu=1.0)
        pca_c = estimate_factors(dq_cauchy.X, 1; standardize=false)
        q50_c = estimate_qfm(dq_cauchy.X, 1, 0.50; init=:quantile_svd, cov_type=:none,
                             n_starts=2, threaded=false, rng=Random.Xoshiro(89109))
        @test _qfm_trace_r2(pca_c.factors, dq_cauchy.true_factors(0.50)) < 0.60
        @test _qfm_trace_r2(q50_c.factors, dq_cauchy.true_factors(0.50)) > 0.90

        ic10 = select_qfm_factors(dq.X, 4, 0.10; standardize=false, n_starts=2, threaded=false, rng=Random.Xoshiro(89104))
        ic50 = select_qfm_factors(dq.X, 4, 0.50; standardize=false, n_starts=2, threaded=false, rng=Random.Xoshiro(89105))
        ic90 = select_qfm_factors(dq.X, 4, 0.90; standardize=false, n_starts=2, threaded=false, rng=Random.Xoshiro(89106))
        @test ic10.r_IC1 == 2 || ic10.r_IC2 == 2
        @test ic50.r_IC1 == 1 || ic50.r_IC2 == 1
        @test ic90.r_IC1 == 2 || ic90.r_IC2 == 2

        dq_asym = dgp_quantile_factors(Random.Xoshiro(89107); T=120, N=40,
                                       location_factors=1, scale_factors=1,
                                       asym_factors=1, nu=4.0)
        @test dq_asym.r == 3 && dq_asym.true_r(0.50) == 1 && dq_asym.true_r(0.10) == 3 && dq_asym.true_r(0.90) == 3
        @test size(dq_asym.true_loadings(0.10)) == (40, 3) && size(dq_asym.true_factors(0.50)) == (120, 1)
    end

    @testset "#1169 wild QFM constancy bootstrap Stine DoF scaling" begin
        rng = Xoshiro(116905)
        T_w, N_w, r_w = 32, 20, 3
        F_w = sqrt(T_w) .* Matrix(qr(randn(rng, T_w, r_w)).Q)
        L_w = randn(rng, N_w, r_w)
        R_w = 0.5 .* randn(rng, T_w, N_w)
        X_w = F_w * L_w' .+ R_w

        # Pool variance identity under k = r_w
        E_pool = MacroEconometricModels._bootstrap_residual_pool(R_w, r_w; center=true, dof_adjust=true)
        E_raw = R_w .- mean(R_w; dims=1)
        @test isapprox(sum(abs2, E_pool) / sum(abs2, E_raw), T_w / (T_w - r_w); rtol=1e-12)

        # End-to-end wild constancy test on small-T H0 panel produces valid non-degenerate distribution
        ct_w = test_qfm_loading_constancy(X_w, 0.25, 0.75; r=r_w, bootstrap=:wild, n_boot=60, seed=1169)
        @test ct_w.bootstrap === :wild
        @test length(ct_w.boot_stats) == 60
        @test all(x -> isfinite(x) && x >= 0, ct_w.boot_stats)
        @test std(ct_w.boot_stats) > 1e-6
        @test 0.0 <= ct_w.pvalue <= 1.0
        @test ct_w.pvalue == (1 + count(>=(ct_w.statistic), ct_w.boot_stats)) / 61
    end
end
