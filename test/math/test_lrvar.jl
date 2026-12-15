# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using Statistics
using LinearAlgebra
using Random

const MEM = MacroEconometricModels

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Shims over the shared DGP library (DGP-02 #791): identical math, one
# implementation. `_sim_var1` keeps its (A, Σ, T) signature; callers unchanged.
function _lyap_gamma0(A::AbstractMatrix, Σ::AbstractMatrix)
    return true_lyapunov_gamma0(A, Σ)
end

# Simulate a stationary VAR(1): U_t = A U_{t-1} + e_t, e_t ~ N(0, Σ_e).
function _sim_var1(A::AbstractMatrix, Σ::AbstractMatrix, T::Int; rng, burn::Int=500)
    return dgp_var(rng; A=A, Sigma=Matrix(Σ), T=T, burn=burn).Y
end

@testset "Long-run variance toolkit (EV-12)" begin

    # =======================================================================
    # 1. End-to-end: vector + matrix, every kernel, every bandwidth selector
    # =======================================================================
    @testset "end-to-end runs" begin
        rng = Xoshiro(42)
        U = randn(rng, 300, 3)
        u = randn(rng, 300)

        for kernel in (:bartlett, :parzen, :qs, :quadratic_spectral, :tukey_hanning)
            for bw in (:andrews, :nw94, 6)
                Ω = lrcov(U; kernel=kernel, bandwidth=bw)
                @test size(Ω) == (3, 3)
                @test issymmetric(Ω) || maximum(abs.(Ω - Ω')) < 1e-10
                @test isposdef(Symmetric(Ω) + 1e-8I)   # PSD-projected
                Λ = lrcov_oneside(U; kernel=kernel, bandwidth=bw)
                @test size(Λ) == (3, 3)
                s = lrvar(u; kernel=kernel, bandwidth=bw)
                @test s isa Real && s ≥ 0
            end
        end

        # prewhiten on/off
        @test size(lrcov(U; prewhiten=true)) == (3, 3)
        @test lrvar(u; prewhiten=true) ≥ 0

        # VARHAC vector + matrix, both criteria
        @test size(varhac(U; ic=:aic)) == (3, 3)
        @test size(varhac(U; ic=:bic)) == (3, 3)
        @test varhac(u) ≥ 0
        @test size(varhac(U; max_lag=4)) == (3, 3)
        @test size(varhac(U; max_lag=0)) == (3, 3)   # white-noise fallback → Γ₀
    end

    # =======================================================================
    # 2. Analytic identity Ω = Λ + Λ' − Γ₀  (machine tolerance)
    # =======================================================================
    @testset "one/two-sided consistency Ω = Λ + Λ' − Γ₀" begin
        rng = Xoshiro(7)
        U = randn(rng, 250, 2)
        n = size(U, 1)
        Ud = U .- mean(U, dims=1)
        Γ0 = (Ud' * Ud) / n

        for kernel in (:bartlett, :parzen, :qs, :tukey_hanning)
            for bw in (5, 12)
                # Use the RAW two-sided accumulator (skip PSD projection) so the algebraic
                # identity holds to machine precision (projection would perturb Ω).
                _, Λ, Γ0acc = MEM._lrv_accumulate(Ud, bw, MEM._lrv_kernel(kernel))
                Ω, _, _ = MEM._lrv_accumulate(Ud, bw, MEM._lrv_kernel(kernel))
                @test maximum(abs.(Ω - (Λ + Λ' - Γ0acc))) < 1e-12
                @test maximum(abs.(Γ0acc - Γ0)) < 1e-12
            end
        end
    end

    # =======================================================================
    # 3. Internal cross-check: lrvar(u) == lrcov(reshape(u, :, 1))[1, 1]
    # =======================================================================
    @testset "lrvar matches 1×1 lrcov across kernels and bandwidths" begin
        rng = Xoshiro(99)
        U = randn(rng, 200, 3)
        u = U[:, 1]
        for kernel in (:bartlett, :parzen, :quadratic_spectral, :tukey_hanning)
            for bw in (4, 9)
                @test abs(lrvar(u; kernel=kernel, bandwidth=bw) -
                          lrcov(reshape(u, :, 1); kernel=kernel, bandwidth=bw)[1, 1]) < 1e-12
            end
        end
    end

    # =======================================================================
    # 4. One-sided Λ equals the DIRECT Σ_{j≥0} k(j/b) Γ_j
    # =======================================================================
    @testset "one-sided Λ = direct one-sided kernel sum" begin
        rng = Xoshiro(123)
        A = [0.5 0.1; -0.2 0.4]
        Σe = [1.0 0.3; 0.3 0.8]
        U = _sim_var1(A, Σe, 1000; rng=rng)
        n = size(U, 1)
        Ud = U .- mean(U, dims=1)
        bw = 8
        kernel = :bartlett

        Γ0 = (Ud' * Ud) / n
        Λ_direct = Matrix(Γ0)
        for j in 1:bw
            w = MEM.kernel_weight(j, bw, kernel, Float64)
            Γj = (Ud[(j+1):n, :]' * Ud[1:(n-j), :]) / n
            Λ_direct .+= w * Γj
        end
        @test maximum(abs.(lrcov_oneside(U; kernel=kernel, bandwidth=bw) - Λ_direct)) < 1e-10

        # Λ is genuinely one-sided (asymmetric here) — NOT the symmetric Ω.
        @test maximum(abs.(Λ_direct - Λ_direct')) > 1e-3
    end

    # =======================================================================
    # 5. Analytic VAR(1) long-run objects
    #    True two-sided Ω = (I−A)⁻¹ Σ_e (I−A)⁻ᵀ ; one-sided Λ = (I−A)⁻¹ Γ₀.
    # =======================================================================
    @testset "VAR(1) analytic Ω and Λ (large sample)" begin
        rng = Xoshiro(2024)
        A = [0.6 0.0; 0.2 0.3]
        Σe = [1.0 0.2; 0.2 1.5]
        U = _sim_var1(A, Σe, 8000; rng=rng)
        k = 2
        D = inv(I(k) - A)
        Ω_true = D * Σe * D'
        Γ0_true = _lyap_gamma0(A, Σe)
        Λ_true = D * Γ0_true

        # Kernel HAC with a generous bandwidth should approach the analytic Ω.
        Ω_hat = lrcov(U; kernel=:qs, bandwidth=:andrews)
        @test norm(Ω_hat - Ω_true) / norm(Ω_true) < 0.20

        Λ_hat = lrcov_oneside(U; kernel=:qs, bandwidth=:andrews)
        @test norm(Λ_hat - Λ_true) / norm(Λ_true) < 0.25
    end

    # =======================================================================
    # 6. VARHAC recovers B(1)⁻¹ Σ B(1)⁻ᵀ of a fixed-seed VAR(1)
    # =======================================================================
    @testset "VARHAC recovers zero-frequency spectral density" begin
        rng = Xoshiro(555)
        A = [0.5 0.1; 0.0 0.4]
        Σe = [1.0 0.25; 0.25 0.9]
        U = _sim_var1(A, Σe, 6000; rng=rng)
        k = 2
        D = inv(I(k) - A)
        Ω_true = D * Σe * D'

        Ω_vh = varhac(U; ic=:aic)
        @test norm(Ω_vh - Ω_true) / norm(Ω_true) < 0.15

        # Scalar AR(1): analytic LRV = σ²/(1−ρ)².
        ρ = 0.7
        x = dgp_arima(rng; phi=[ρ], T=6000).y  # DGP-02 #791: shared simulator
        lrv_true = 1.0 / (1 - ρ)^2
        @test abs(varhac(x) - lrv_true) / lrv_true < 0.20
    end

    # =======================================================================
    # 7. Refactor safety: newey_west unchanged after rerouting through _hac_meat
    #    Independent re-implementation of the ORIGINAL inline meat formula.
    # =======================================================================
    @testset "newey_west regression guard (bit-for-bit meat)" begin
        rng = Xoshiro(2718)
        n, k = 180, 3
        X = hcat(ones(n), randn(rng, n, k - 1))
        u = randn(rng, n)
        XtX_inv = inv(X' * X)

        for kernel in (:bartlett, :parzen, :quadratic_spectral, :tukey_hanning)
            bw = 5
            # ORIGINAL formula, recomputed independently.
            M = X .* u
            m = size(M, 1)
            S = M' * M
            jmax = kernel == :quadratic_spectral ? (m - 1) : bw
            for j in 1:jmax
                w = MEM.kernel_weight(j, bw, kernel, Float64)
                w == 0 && continue
                Γj = M[(j+1):m, :]' * M[1:(m-j), :]
                S .+= w * (Γj + Γj')
            end
            V_expected = XtX_inv * S * XtX_inv
            V_expected = (V_expected + V_expected') / 2

            V_actual = newey_west(X, u; bandwidth=bw, kernel=kernel)
            @test V_actual == V_expected           # bit-for-bit
        end
        # The shared _hac_meat kernel IS lrcov's un-normalized two-sided accumulator
        # (before PSD projection): T · Ω = _hac_meat, verified on a PSD-safe Bartlett meat.
        M = X .* u
        Ωraw, _, _ = MEM._lrv_accumulate(M .- mean(M, dims=1), 5, :bartlett)
        @test MEM._hac_meat(M .- mean(M, dims=1), 5, :bartlett) ≈ n * Ωraw atol=1e-8
    end

    # =======================================================================
    # 8. Newey–West (1994) automatic bandwidth
    # =======================================================================
    @testset "optimal_bandwidth_nw94" begin
        rng = Xoshiro(11)
        # Persistent AR(1) → longer bandwidth than iid.
        ρ = 0.8
        x = dgp_arima(rng; phi=[ρ], T=500).y  # DGP-02 #791: shared simulator
        bw_persist = optimal_bandwidth_nw94(x; kernel=:bartlett)
        bw_iid = optimal_bandwidth_nw94(randn(rng, 500); kernel=:bartlett)
        @test bw_persist isa Int && bw_persist ≥ 0
        @test bw_iid isa Int && bw_iid ≥ 0
        @test bw_persist > bw_iid

        # Matrix input aggregates to a scalar and returns a valid lag.
        Xm = randn(rng, 400, 2)
        @test optimal_bandwidth_nw94(Xm; kernel=:parzen) ≥ 0
        @test optimal_bandwidth_nw94(Xm; kernel=:quadratic_spectral) ≥ 0
        @test optimal_bandwidth_nw94(Xm; kernel=:tukey_hanning) ≥ 0
        # TC-M09: :qs short alias accepted and identical to :quadratic_spectral
        @test optimal_bandwidth_nw94(x; kernel=:qs) == optimal_bandwidth_nw94(x; kernel=:quadratic_spectral)
        @test optimal_bandwidth_nw94(Xm; kernel=:qs) == optimal_bandwidth_nw94(Xm; kernel=:quadratic_spectral)
        # Scale invariance (Pillar 2): x -> 100x leaves NW94 bandwidth unchanged
        @test optimal_bandwidth_nw94(100.0 .* x; kernel=:bartlett) == bw_persist
        # prewhiten lowers the pilot constant (3 vs 4).
        @test optimal_bandwidth_nw94(x; kernel=:bartlett, prewhiten=true) ≥ 0
        # Invalid kernel rejected even on short inputs
        @test_throws ArgumentError optimal_bandwidth_nw94(x; kernel=:bogus)
        @test_throws ArgumentError optimal_bandwidth_nw94([1.0, 2.0]; kernel=:bogus)
    end

    # =======================================================================
    # 9. Prewhitening (TC-H10 post-whitening bandwidth & TC-M10 MA(1) one-sided)
    # =======================================================================
    @testset "Andrews–Monahan prewhitening" begin
        rng = Xoshiro(321)
        A = [0.6 0.1; 0.1 0.5]
        Σe = [1.0 0.2; 0.2 1.0]
        U = _sim_var1(A, Σe, 4000; rng=rng)
        k = 2
        D = inv(I(k) - A)
        Ω_true = D * Σe * D'

        Ω_pw = lrcov(U; kernel=:bartlett, bandwidth=:andrews, prewhiten=true)
        @test isposdef(Symmetric(Ω_pw) + 1e-8I)
        @test norm(Ω_pw - Ω_true) / norm(Ω_true) < 0.25

        # One-sided prewhitened recolor reduces to (I−A)⁻¹Γ₀ on VAR(1) data.
        Γ0_true = _lyap_gamma0(A, Σe)
        Λ_true = D * Γ0_true
        Λ_pw = lrcov_oneside(U; kernel=:bartlett, bandwidth=:andrews, prewhiten=true)
        @test norm(Λ_pw - Λ_true) / norm(Λ_true) < 0.25

        # TC-H10: automatic bandwidth (:andrews and :nw94) MUST run on whitened Ehat, NOT raw Ud
        x_ar = dgp_arima(rng; phi=[0.88], T=400).y
        U_ar = reshape(x_ar, :, 1)
        Ud_ar = U_ar .- mean(U_ar; dims=1)
        Ehat_ar, _ = MEM._prewhiten_moments(Ud_ar)
        bw_raw = optimal_bandwidth_andrews(Ud_ar; kernel=:bartlett)
        bw_e   = optimal_bandwidth_andrews(Ehat_ar; kernel=:bartlett)
        @test bw_raw >= 12 && bw_e <= 3 && bw_e < bw_raw
        @test lrcov(U_ar; kernel=:bartlett, bandwidth=:andrews, prewhiten=true) ≈
              lrcov(U_ar; kernel=:bartlett, bandwidth=bw_e, prewhiten=true) atol = 1e-12
        @test lrcov_oneside(U_ar; kernel=:bartlett, bandwidth=:andrews, prewhiten=true) ≈
              lrcov_oneside(U_ar; kernel=:bartlett, bandwidth=bw_e, prewhiten=true) atol = 1e-12
        bw_nw_e = optimal_bandwidth_nw94(Ehat_ar; kernel=:bartlett, prewhiten=true)
        @test lrcov(U_ar; kernel=:bartlett, bandwidth=:nw94, prewhiten=true) ≈
              lrcov(U_ar; kernel=:bartlett, bandwidth=bw_nw_e, prewhiten=true) atol = 1e-12

        # TC-M10: Asymmetric MA(1) (non-VAR(1)): verify exact identity Ω ≈ Λ + Λ' - Γ0
        #         and asymptotic recovery of true one-sided Λ = Γ0 + M via OLS recoloring.
        M_ma = [0.7 0.5; -0.4 0.3]
        T_ma = 4000
        eps_ma = randn(rng, T_ma + 1, 2)
        U_ma = eps_ma[2:end, :] .+ eps_ma[1:end-1, :] * M_ma'
        Ud_ma = U_ma .- mean(U_ma; dims=1)
        Γ0_ma_hat = (Ud_ma' * Ud_ma) / T_ma
        Ω_ma_pw = lrcov(U_ma; kernel=:qs, bandwidth=:andrews, prewhiten=true)
        Λ_ma_pw = lrcov_oneside(U_ma; kernel=:qs, bandwidth=:andrews, prewhiten=true)
        @test maximum(abs, Ω_ma_pw - (Λ_ma_pw + Λ_ma_pw' - Γ0_ma_hat)) < 0.02
        Γ0_ma_true = Matrix{Float64}(I, 2, 2) + M_ma * M_ma'
        Λ_ma_true = Γ0_ma_true + M_ma
        Ω_ma_true = Γ0_ma_true + M_ma + M_ma'
        @test norm(Λ_ma_pw - Λ_ma_true) / norm(Λ_ma_true) < 0.15
        @test norm(Ω_ma_pw - Ω_ma_true) / norm(Ω_ma_true) < 0.15

        # Near-unit-root moments: prewhitening falls back gracefully (no throw, PSD result).
        rw = let rng = Xoshiro(4)
            cumsum(randn(rng, 300, 2), dims=1)
        end
        Ω_rw = @test_logs (:warn,) match_mode=:any lrcov(rw; prewhiten=true)
        @test size(Ω_rw) == (2, 2)
    end

    # =======================================================================
    # 10. Scale Equivariance, RP-H14 _long_run_variance & Error Handling
    # =======================================================================
    @testset "scale equivariance, _long_run_variance (RP-H14) & errors" begin
        rng = Xoshiro(1)
        U = randn(rng, 120, 2)

        # Scale equivariance (Pillar 2): 100*U scales Ω, Λ, varhac by 1e4
        @test lrcov(100.0 .* U; kernel=:qs, bandwidth=:andrews) ≈
              1e4 .* lrcov(U; kernel=:qs, bandwidth=:andrews) rtol = 1e-8
        @test lrcov_oneside(100.0 .* U; kernel=:bartlett, bandwidth=5) ≈
              1e4 .* lrcov_oneside(U; kernel=:bartlett, bandwidth=5) rtol = 1e-8
        @test varhac(100.0 .* U; ic=:bic) ≈ 1e4 .* varhac(U; ic=:bic) rtol = 1e-6

        # demean=false differs from demean=true on a non-zero-mean series.
        Um = U .+ [5.0 -3.0]
        @test lrcov(Um; demean=true, bandwidth=4) ≈ lrcov(U; demean=true, bandwidth=4) atol = 1e-8
        @test !(lrcov(Um; demean=false, bandwidth=4) ≈ lrcov(Um; demean=true, bandwidth=4))

        # RP-H14: shared _long_run_variance centers BOTH γ_0 and γ_j consistently
        # (old bug returned ~404.05 on 10 + N(0,1) instead of ~1.0!)
        u_wn = randn(rng, 200)
        u_shift = 10.0 .+ u_wn
        lrv_base = MEM._long_run_variance(u_wn, 4)
        lrv_shift = MEM._long_run_variance(u_shift, 4)
        @test isapprox(lrv_shift, lrv_base; atol=1e-11)
        @test 0.4 < lrv_shift < 2.0
        @test isapprox(lrv_shift, lrvar(u_shift; kernel=:bartlett, bandwidth=4, demean=true); atol=1e-11)
        # Consistent uncentered mode when demean=false
        lrv_unc = MEM._long_run_variance(u_shift, 4; demean=false)
        @test isapprox(lrv_unc, lrvar(u_shift; kernel=:bartlett, bandwidth=4, demean=false); atol=1e-10)
        @test lrv_unc > 50.0
        # Boundary guards: bw == 0, bw >= n, Float32 preservation, negative bw throws
        @test MEM._long_run_variance(u_wn, 0) ≈ var(u_wn; corrected=false) atol = 1e-12
        @test MEM._long_run_variance(u_wn[1:5], 20) >= 0.0
        @test MEM._long_run_variance(Float32.(u_shift), 4) isa Float32
        @test_throws ArgumentError MEM._long_run_variance(u_wn, -1)

        # :qs alias == :quadratic_spectral
        @test lrcov(U; kernel=:qs, bandwidth=6) == lrcov(U; kernel=:quadratic_spectral, bandwidth=6)

        @test_throws ArgumentError lrcov(U; kernel=:not_a_kernel)
        @test_throws ArgumentError lrcov(U; bandwidth=:not_a_selector)
        @test_throws ArgumentError lrcov(U; bandwidth=-3)
        @test_throws ArgumentError lrcov(U; bandwidth=:not_a_selector, prewhiten=true)
        @test_throws ArgumentError lrcov_oneside(U; bandwidth=-1, prewhiten=true)
        @test_throws ArgumentError varhac(U; ic=:xic)

        # Float32 input stays Float32.
        U32 = Float32.(U)
        @test eltype(lrcov(U32; bandwidth=4)) == Float32
        @test lrvar(Float32.(U[:, 1])) isa Float32
    end

    # =======================================================================
    # 11. refs() renders for the toolkit
    # =======================================================================
    @testset "refs(:lrvar)" begin
        io = IOBuffer()
        refs(io, :lrvar)
        s = String(take!(io))
        @test occursin("Andrews", s)
        @test occursin("Newey", s)
        @test occursin("Den Haan", s) || occursin("Haan", s)
    end
end
