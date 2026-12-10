# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using LinearAlgebra
using Random
using Logging

const _suppress_warnings = MacroEconometricModels._suppress_warnings

@testset "FVRSW Poor Man's Invertibility & Komunjer-Ng Zeros (#910)" begin
    MEM = MacroEconometricModels

    # =========================================================================
    # 1. FVRSW (2007, pp. 1023-1024) Permanent Income Model
    # =========================================================================
    @testset "FVRSW (2007) Permanent Income: square non-invertible, invertible, tall" begin
        spec_fv = @model ABCDFVRSW2 linear=true begin
            @parameters R_gross = 1.2 sigma_w = 1.0
            @variables y, c, y_m_c
            @shocks w
            @equations begin
                c[t] = c[t - 1] + sigma_w * (1 - 1 / R_gross) * w[t]
                y_m_c[t] = -c[t - 1] + sigma_w * (1 / R_gross) * w[t]
                y_m_c[t] = y[t] - c[t]
            end
        end
        sol_fv = solve(spec_fv; method=:gensys)

        # (a) Observable = y_m_c (saving): M = [1.2], non-invertible!
        res_ymc = check_invertibility(sol_fv, [:y_m_c])
        @test res_ymc isa InvertibilityResult{Float64}
        @test res_ymc isa MEM.StatsAPI.HypothesisTest
        @test res_ymc.status === :non_invertible_zeros
        @test !res_ymc.invertible
        @test !is_invertible(res_ymc)
        @test !is_invertible(sol_fv, [:y_m_c])
        @test res_ymc.M ≈ [1.2;;] atol=1e-10
        @test res_ymc.max_modulus ≈ 1.2 atol=1e-10
        @test res_ymc.rho ≈ 1.2 atol=1e-10
        @test res_ymc.n_unstable == 1
        @test res_ymc.n_infinite_zeros == 0
        @test res_ymc.eigenvalues ≈ [1.2 + 0.0im] atol=1e-10
        @test res_ymc.transmission_zeros ≈ [1.2 + 0.0im] atol=1e-10
        @test isempty(res_ymc.var_lag_matrices)
        @test MEM.StatsAPI.pvalue(res_ymc) == 0.0

        # (b) Observable = c (consumption): M = [0.0], exact AR(1) random walk!
        res_c = check_invertibility(sol_fv, [:c]; max_var_lags=10)
        @test res_c.status === :invertible
        @test res_c.invertible
        @test is_invertible(res_c)
        @test is_invertible(sol_fv, [:c])
        @test res_c.M ≈ [0.0;;] atol=1e-12
        @test res_c.max_modulus < 1e-12
        @test res_c.n_unstable == 0
        @test res_c.Omega ≈ [1.0 / (1.0 - 1.0 / 1.2);;] atol=1e-10
        @test length(res_c.var_lag_matrices) == 10
        @test res_c.Pi[1] ≈ [1.0;;] atol=1e-10
        for j in 2:10
            @test norm(res_c.Pi[j]) < 1e-12
        end
        @test MEM.StatsAPI.pvalue(res_c) == 1.0

        # (c) Observable = y (white noise) with minimal reduction -> 0 states, invertible
        res_y_min = check_invertibility(sol_fv, [:y]; reduction=:minimal)
        @test res_y_min.status === :invertible
        @test res_y_min.invertible
        @test res_y_min.n_states == 0
        @test res_y_min.max_modulus == 0.0

        # (d) Tall pair [:c, :y_m_c] (k=2, m=1): observable c_t kills the zero -> invertible_tall!
        res_tall = check_invertibility(sol_fv, [:c, :y_m_c])
        @test res_tall.status === :invertible_tall
        @test res_tall.invertible
        @test is_invertible(sol_fv, [:c, :y_m_c])
        @test isempty(res_tall.transmission_zeros)
        @test res_tall.n_obs == 2
        @test res_tall.n_shocks == 1
        @test res_tall.rank_D == 1
    end

    # =========================================================================
    # 2. Square invertible VAR(∞) lag matrices & borderline unit circle
    # =========================================================================
    @testset "Square ARMA(1,1) VAR(∞) parity and borderline unit circle" begin
        # y_{t+1} = (1 + 0.4L)/(1 - 0.7L) w_{t+1} => x_{t+1} = 0.7 x_t + w_{t+1}, y_{t+1} = 1.1 x_t + w_{t+1}
        sys_arma = ABCDSystem([0.7;;], [1.0;;], [1.1;;], [1.0;;])
        res_arma = check_invertibility(sys_arma; max_var_lags=15)
        @test res_arma.status === :invertible
        @test res_arma.invertible
        @test res_arma.M ≈ [-0.4;;] atol=1e-12
        @test res_arma.max_modulus ≈ 0.4 atol=1e-12
        for j in 1:15
            @test res_arma.var_lag_matrices[j] ≈ [1.1 * (-0.4)^(j - 1);;] atol=1e-12
        end

        # Complex conjugate eigenvalues inside unit circle
        A_cx = [0.5 0.3; -0.3 0.5]
        B_cx = [1.0 0.0; 0.0 1.0]
        C_cx = [0.2 0.1; -0.1 0.2]
        D_cx = [1.0 0.0; 0.0 1.0]
        sys_cx = ABCDSystem(A_cx, B_cx, C_cx, D_cx)
        res_cx = check_invertibility(sys_cx; max_var_lags=5)
        @test res_cx.status === :invertible
        @test !all(iszero, res_cx.zero_im)
        @test res_cx.eigenvalues ≈ eigvals(A_cx - B_cx * inv(D_cx) * C_cx) atol=1e-12

        # Over-differenced MA(1): y_{t+1} = w_{t+1} - w_t => M = [1.0], unit circle
        sys_uc = ABCDSystem([0.0;;], [1.0;;], [-1.0;;], [1.0;;])
        res_uc = check_invertibility(sys_uc)
        @test res_uc.status === :borderline_unit_circle
        @test !res_uc.invertible
        @test res_uc.max_modulus ≈ 1.0 atol=1e-12
        @test res_uc.n_unstable == 0
        @test isempty(res_uc.var_lag_matrices)
    end

    # =========================================================================
    # 3. Underdetermined (k < m) and singular D / news-shock regimes
    # =========================================================================
    @testset "Underdetermined (k < m) and singular D / news shocks" begin
        # Wide system k = 1 < m = 2
        sys_wide = ABCDSystem([0.5;;], [1.0 0.5], [1.0;;], [1.0 0.5])
        res_wide = check_invertibility(sys_wide)
        @test res_wide.status === :non_invertible_underdetermined
        @test !res_wide.invertible
        @test isnan(res_wide.max_modulus)
        @test isempty(res_wide.eigenvalues)
        @test size(res_wide.Omega) == (2, 1)
        @test isempty(res_wide.var_lag_matrices)

        # Pure delayed news shock (GMR 2020 eq. 2.10 root at L = 0): y_{t+1} = w_t
        sys_delay1 = ABCDSystem([0.0;;], [1.0;;], [1.0;;], [0.0;;])
        res_d1 = check_invertibility(sys_delay1)
        @test res_d1.status === :non_invertible_singular_D
        @test !res_d1.invertible
        @test res_d1.rank_D == 0
        @test res_d1.n_infinite_zeros == 1
        @test isempty(res_d1.transmission_zeros)
        @test isinf(res_d1.max_modulus)

        # Delayed news shock with finite zero: y_{t+1} = w_t - 0.5 w_{t-1}
        A_d2 = [0.0 0.0; 1.0 0.0]
        B_d2 = [1.0; 0.0;;]
        C_d2 = [1.0 -0.5]
        D_d2 = [0.0;;]
        sys_d2 = ABCDSystem(A_d2, B_d2, C_d2, D_d2)
        res_d2 = check_invertibility(sys_d2)
        @test res_d2.status === :non_invertible_singular_D
        @test !res_d2.invertible
        @test res_d2.n_infinite_zeros == 1
        @test res_d2.transmission_zeros ≈ [0.5 + 0.0im] atol=1e-12
        @test res_d2.max_modulus ≈ 0.5 atol=1e-12
        @test res_d2.n_unstable == 0

        # Delayed news shock with unstable finite zero: y_{t+1} = w_t - 1.4 w_{t-1}
        sys_d2u = ABCDSystem(A_d2, B_d2, [1.0 -1.4], D_d2)
        res_d2u = check_invertibility(sys_d2u)
        @test res_d2u.status === :non_invertible_singular_D
        @test res_d2u.transmission_zeros ≈ [1.4 + 0.0im] atol=1e-12
        @test res_d2u.n_unstable == 1

        # Singular square pencil (collinear rows + unobserved mode at -0.6)
        A_sp = [0.4 0.0; 0.0 0.7]
        B_sp = [1.0 0.0; 0.0 1.0]
        C_sp = [1.0 0.0; 2.0 0.0]
        D_sp = [1.0 0.0; 2.0 0.0]
        res_sp = check_invertibility(ABCDSystem(A_sp, B_sp, C_sp, D_sp))
        @test res_sp.status === :non_invertible_singular_D
        @test !res_sp.invertible
        @test res_sp.rank_D == 1
        @test res_sp.transmission_zeros ≈ [-0.6 + 0.0im] atol=1e-12

        # Tall rank-deficient D (k = 3 > m = 2, rank(D) = 1)
        A_tr = [0.5 0.0; 0.0 0.3]
        B_tr = [1.0 0.0; 0.0 1.0]
        C_tr = [1.0 0.0; 0.0 1.0; 1.0 2.0]
        D_tr = [1.0 0.0; 0.0 0.0; 0.0 0.0]
        res_tr = check_invertibility(ABCDSystem(A_tr, B_tr, C_tr, D_tr))
        @test res_tr.status === :non_invertible_singular_D
        @test !res_tr.invertible
        @test res_tr.rank_D == 1
        @test res_tr.n_infinite_zeros >= 1
        @test isempty(res_tr.transmission_zeros)
    end

    # =========================================================================
    # 4. Komunjer & Ng (2011) tall full-column-rank systems (k > m, rank(D) == m)
    # =========================================================================
    @testset "Komunjer-Ng (2011) tall full-column-rank systems" begin
        # 4a. Unstable eigenvalue in A_red = [1.5] that IS observable via C_2 -> NO zeros -> invertible_tall!
        sys_tall_obs = ABCDSystem([1.5;;], [1.0;;], [0.0; 1.0;;], [1.0; 0.0;;])
        res_to = check_invertibility(sys_tall_obs)
        @test res_to.status === :invertible_tall
        @test res_to.invertible
        @test isempty(res_to.transmission_zeros)
        @test res_to.max_modulus == 0.0
        @test res_to.Omega * sys_tall_obs.D ≈ [1.0;;] atol=1e-12

        # 4b. Tall system with stable unobservable zero at 0.4 (under orthogonal rotation)
        rng = MersenneTwister(910)
        Q_st = Matrix(qr(randn(rng, 2, 2)).Q)
        Q_ob = Matrix(qr(randn(rng, 3, 3)).Q)
        A_red_st = [0.4 0.25; 0.0 0.6]
        B_st = [1.0; 0.8;;]
        C1_st = [0.5 0.3]
        C2_st = [0.0 1.0; 0.0 0.4]
        R1_st = [2.0;;]
        A_raw_st = A_red_st + B_st * inv(R1_st) * C1_st
        C_raw_st = vcat(C1_st, C2_st)
        D_raw_st = vcat(R1_st, zeros(2, 1))
        sys_tall_st = ABCDSystem(Q_st * A_raw_st * Q_st', Q_st * B_st, Q_ob * C_raw_st * Q_st', Q_ob * D_raw_st)
        res_tall_st = check_invertibility(sys_tall_st)
        @test res_tall_st.status === :invertible_tall
        @test res_tall_st.invertible
        @test res_tall_st.transmission_zeros ≈ [0.4 + 0.0im] atol=1e-10
        @test res_tall_st.max_modulus ≈ 0.4 atol=1e-10
        @test res_tall_st.n_unstable == 0
        @test res_tall_st.Omega * sys_tall_st.D ≈ [1.0;;] atol=1e-12

        # 4c. Tall system with unstable unobservable zero at 1.5 (under orthogonal rotation)
        A_red_un = [1.5 0.3; 0.0 0.4]
        A_raw_un = A_red_un + B_st * inv(R1_st) * C1_st
        sys_tall_un = ABCDSystem(Q_st * A_raw_un * Q_st', Q_st * B_st, Q_ob * C_raw_st * Q_st', Q_ob * D_raw_st)
        res_tall_un = check_invertibility(sys_tall_un)
        @test res_tall_un.status === :non_invertible_tall_zeros
        @test !res_tall_un.invertible
        @test res_tall_un.transmission_zeros ≈ [1.5 + 0.0im] atol=1e-10
        @test res_tall_un.max_modulus ≈ 1.5 atol=1e-10
        @test res_tall_un.n_unstable == 1
    end

    # =========================================================================
    # 5. Convenience dispatches, Float32, display/report, RSER-01, error paths
    # =========================================================================
    @testset "Convenience dispatches, Float32, display, RSER-01, and validation" begin
        spec_nk = steady_state(@model ABCDNKConv1 linear=true begin
            @parameters rho = 0.9 sigma_y = 0.5 kappa = 0.3 phi_pi = 1.5 rho_r = 0.7
            @variables y, pi_v, i_rate, a
            @shocks eps_y
            @equations begin
                y[t] = 𝔼[y[t + 1]] - sigma_y * (i_rate[t] - 𝔼[pi_v[t + 1]])
                pi_v[t] = 0.99 * 𝔼[pi_v[t + 1]] + kappa * y[t]
                i_rate[t] = rho_r * i_rate[t - 1] + (1.0 - rho_r) * phi_pi * pi_v[t] + a[t]
                a[t] = rho * a[t - 1] + eps_y[t]
            end
        end)
        sol_nk = solve(spec_nk; method=:gensys)
        psol_nk = perturbation_solver(spec_nk; order=1)

        r_dsge = check_invertibility(sol_nk, [:y])
        r_pert = check_invertibility(psol_nk, [:y])
        @test r_dsge.status === r_pert.status
        @test r_dsge.max_modulus ≈ r_pert.max_modulus atol=1e-8
        @test is_invertible(sol_nk, [:y]) == r_dsge.invertible

        # Adding measurement error makes 1-obs / 2-shock underdetermined
        r_me = check_invertibility(sol_nk, [:y]; measurement_error=[0.05])
        @test r_me.status === :non_invertible_underdetermined
        @test !is_invertible(sol_nk, [:y]; measurement_error=[0.05])

        # StateSpaceModel dispatch
        ss = StateSpaceModel([1.0 0.0], [0.2;;], [0.6 0.1; 0.0 0.4], [0.5;;]; R=[1.0; 0.2;;])
        r_ss = check_invertibility(ss)
        @test r_ss.status === :non_invertible_underdetermined  # 1 obs, 2 uncorrelated shocks (state + H)
        @test !is_invertible(ss)

        # HADSGESolution dispatch
        ha_spec = load_ha_example(:krusell_smith)
        ha_ss = compute_steady_state(ha_spec; max_iter=100, tol=1e-4)
        ha_sol = solve(ha_spec; method=:ssj, ss=ha_ss, T_horizon=50, n_reduced=10)
        r_ha = check_invertibility(ha_sol)
        @test r_ha isa InvertibilityResult{Float64}
        @test is_invertible(ha_sol) == r_ha.invertible

        # Float32 precision preservation
        sys32 = ABCDSystem(Float32[0.7;;], Float32[1.0;;], Float32[1.1;;], Float32[1.0;;])
        res32 = check_invertibility(sys32; max_var_lags=5)
        @test res32 isa InvertibilityResult{Float32}
        @test res32.invertible
        @test eltype(res32.zero_re) === Float32
        @test eltype(res32.zero_im) === Float32
        @test eltype(res32.eigenvalues) === ComplexF32
        @test eltype(res32.M) === Float32
        @test eltype(res32.Omega) === Float32
        @test eltype(res32.var_lag_matrices[1]) === Float32
        @test res32.max_modulus ≈ 0.4f0 atol=1e-5
        @test MEM.StatsAPI.pvalue(res32) === 1.0f0

        # show and report across text and LaTeX backends
        res_d2_loc = check_invertibility(ABCDSystem([0.0 0.0; 1.0 0.0], [1.0; 0.0;;], [1.0 -0.5], [0.0;;]))
        res_wide_loc = check_invertibility(ABCDSystem([0.5;;], [1.0 0.5], [1.0;;], [1.0 0.5]))

        io = IOBuffer()
        show(io, res32)
        s_txt = String(take!(io))
        @test occursin("Poor Man", s_txt)
        @test occursin("invertible", s_txt)

        report(io, res_d2_loc)
        r_txt = String(take!(io))
        @test occursin("Transmission Zeros", r_txt)

        report(io, res32)
        r32_txt = String(take!(io))
        @test occursin("Shock Recovery Matrix", r32_txt)

        with_display_backend(:latex) do
            show(io, res_d2_loc)
            l_txt = String(take!(io))
            @test occursin("tabular", l_txt)
            report(io, res32)
            l_rep = String(take!(io))
            @test occursin("tabular", l_rep)
        end

        # RSER-01 positional constructor & plain-field round-trip check
        for obj in (res32, res_d2_loc, res_wide_loc)
            payload = Dict{String,Any}(string(f) => MEM._ser_field(getfield(obj, f)) for f in fieldnames(typeof(obj)))
            MEM._assert_plain_payload(payload)
            reconstructed = MEM._from_serializable(InvertibilityResult, payload, MEM.SERIALIZATION_FORMAT_VERSION)
            @test typeof(reconstructed) === typeof(obj)
            @test reconstructed.invertible == obj.invertible
            @test reconstructed.status === obj.status
            @test reconstructed.zero_re == obj.zero_re
            @test reconstructed.zero_im == obj.zero_im
            @test reconstructed.var_lag_matrices == obj.var_lag_matrices
            @test isequal(reconstructed.max_modulus, obj.max_modulus)
        end

        # Propertynames check
        pnames = propertynames(res32)
        @test :eigenvalues in pnames
        @test :transmission_zeros in pnames
        @test :rho in pnames
        @test :Pi in pnames

        # Validation errors
        @test_throws ArgumentError check_invertibility(sys32; tol=-1e-5)
        @test_throws ArgumentError check_invertibility(sys32; max_var_lags=-1)
    end
end

@testset "Hansen-Sargent DARE Innovations Representation (#911)" begin
    MEM = MacroEconometricModels

    # =========================================================================
    # 1. FVRSW (2007, §II eqs. 15-16) Permanent Income analytical benchmark
    # =========================================================================
    @testset "FVRSW (2007) Permanent Income closed-form DARE & forecast_sufficiency" begin
        spec_fv = @model ABCDFVRSW3 linear=true begin
            @parameters R_gross = 1.2 sigma_w = 1.0
            @variables y, c, y_m_c
            @shocks w
            @equations begin
                c[t] = c[t - 1] + sigma_w * (1 - 1 / R_gross) * w[t]
                y_m_c[t] = -c[t - 1] + sigma_w * (1 / R_gross) * w[t]
                y_m_c[t] = y[t] - c[t]
            end
        end
        sol_fv = solve(spec_fv; method=:gensys)
        abcd_fv = to_abcd(sol_fv, [:y_m_c])
        innov = innovations_representation(abcd_fv)

        @test innov isa InnovationsRepresentation{Float64}
        @test !innov.invertible
        @test innov.dare_residual < 1e-12
        @test innov.P ≈ [11.0 / 36.0;;] atol=1e-11
        @test innov.K ≈ [-1.0 / 6.0;;] atol=1e-11
        @test innov.Sigma_u ≈ [1.0;;] atol=1e-11
        @test innov.Sigma_u_chol ≈ [1.0;;] atol=1e-11
        @test innov.information_loss ≈ [11.0 / 36.0] atol=1e-11

        # Derived getproperty aliases matching FVRSW eqs. (9)-(12)
        @test innov.Sigma_state ≈ [11.0 / 36.0;;] atol=1e-11
        @test innov.Omega_innov ≈ [1.0;;] atol=1e-11
        @test innov.D_hat ≈ [1.0;;] atol=1e-11
        @test innov.B_hat ≈ [-1.0 / 6.0;;] atol=1e-11
        @test innov.M_innov ≈ [1.0 / 1.2;;] atol=1e-11
        @test maximum(abs, eigvals(innov.A - innov.K * innov.C)) ≈ 1.0 / 1.2 atol=1e-11

        # Wold-fundamental ABCD conversion & IRF
        wold_fv = to_abcd(innov)
        @test wold_fv isa ABCDSystem{Float64}
        @test is_invertible(wold_fv)
        @test check_invertibility(wold_fv).M ≈ [1.0 / 1.2;;] atol=1e-11
        ir_wold = irf(innov, 8)
        @test ir_wold isa ImpulseResponse{Float64}
        @test ir_wold.values ≈ irf(wold_fv, 8).values atol=1e-12
        @test ir_wold.values[1, 1, 1] ≈ 1.0 atol=1e-11
        @test !(ir_wold.values ≈ irf(abcd_fv, 8).values)

        # Upgraded forecast_sufficiency on unit-root FVRSW runs with zero warnings
        fs_fv = @test_logs min_level=Logging.Warn forecast_sufficiency(sol_fv, [:y_m_c]; H=20)
        @test fs_fv isa ForecastSufficiency{Float64}
        @test !fs_fv.invertible
        @test fs_fv.one_step_ratio[1] ≈ 1.44 atol=1e-11  # 1.0 / (25/36) = 36/25

        # Invertible observable (:c) -> zero state error, zero info loss, exact Sigma_u = D*D'
        abcd_c = to_abcd(sol_fv, [:c])
        innov_c = innovations_representation(sol_fv, [:c])
        @test innov_c.invertible
        @test norm(innov_c.P) < 1e-12
        @test innov_c.Sigma_u ≈ abcd_c.D * abcd_c.D' atol=1e-11
        @test maximum(innov_c.information_loss) < 1e-12
        @test irf(innov_c, 8).values ≈ irf(abcd_c, 8).values atol=1e-11
    end

    # =========================================================================
    # 2. Invertible benchmark & Leeper-Walker-Yang (2013) fiscal foresight
    # =========================================================================
    @testset "Leeper-Walker-Yang (2013) fiscal foresight & autocovariance parity" begin
        # Stationary invertible ARMA(1,1)
        sys_arma = ABCDSystem([0.7;;], [1.0;;], [1.1;;], [1.0;;])
        innov_arma = innovations_representation(sys_arma)
        @test innov_arma.invertible
        @test norm(innov_arma.P) < 1e-12
        @test innov_arma.Sigma_u ≈ [1.0;;] atol=1e-12
        @test maximum(innov_arma.information_loss) < 1e-12
        @test irf(innov_arma, 12).values ≈ irf(sys_arma, 12).values atol=1e-12

        # Leeper-Walker-Yang (2013) 2-period fiscal foresight news shock:
        # k_t responds to announced tax news before tax rate tau_t moves -> rank(D) = 1 < 2
        alpha = 0.5
        kappa = 0.4
        theta = 0.8
        A_lwy = [alpha -kappa * theta -kappa; 0.0 0.0 0.0; 0.0 1.0 0.0]
        B_lwy = [1.0 -kappa * theta^2; 0.0 1.0; 0.0 0.0]
        C_lwy = [alpha -kappa * theta -kappa; 0.0 0.0 1.0]
        D_lwy = [1.0 -kappa * theta^2; 0.0 0.0]
        abcd_lwy = ABCDSystem(A_lwy, B_lwy, C_lwy, D_lwy;
                              state_names=[:k, :eps_tau, :eps_tau_lag],
                              obs_names=[:k_obs, :tau_obs],
                              shock_names=[:u_A, :eps_tau_news])

        @test !is_invertible(abcd_lwy)
        @test check_invertibility(abcd_lwy).status === :non_invertible_singular_D

        innov_lwy = innovations_representation(abcd_lwy)
        @test !innov_lwy.invertible
        @test innov_lwy.dare_residual < 1e-12
        @test maximum(abs, eigvals(innov_lwy.A - innov_lwy.K * innov_lwy.C)) < 1.0
        @test minimum(eigvals(Symmetric(innov_lwy.Sigma_u))) > 0.0
        @test all(>=(0.0), innov_lwy.information_loss)
        @test maximum(innov_lwy.information_loss) > 0.1

        # Wold representation is square & invertible and matches ALL autocovariances < 1e-11
        wold_lwy = to_abcd(innov_lwy)
        @test is_invertible(wold_lwy)
        moms_orig = analytical_moments(abcd_lwy; lags=6, format=:matrices)
        moms_wold = analytical_moments(wold_lwy; lags=6, format=:matrices)
        @test length(moms_wold) == length(moms_orig) == 7
        for h in eachindex(moms_orig)
            @test moms_wold[h] ≈ moms_orig[h] atol=1e-11
        end

        # Default horizon H=20 IRF matches to_abcd(innov_lwy)
        ir_def = irf(innov_lwy)
        @test ir_def.horizon == 20
        @test size(ir_def.values) == (20, 2, 2)
        @test ir_def.values ≈ irf(wold_lwy, 20).values atol=1e-12
    end

    # =========================================================================
    # 3. Convenience dispatches, n==0, Float32, display/report, RSER-01, errors
    # =========================================================================
    @testset "Convenience dispatches, Float32, display, RSER-01, and validation" begin
        spec_nk = steady_state(@model ABCDNKConv2 linear=true begin
            @parameters rho = 0.9 sigma_y = 0.5 kappa = 0.3 phi_pi = 1.5 rho_r = 0.7
            @variables y, pi_v, i_rate, a
            @shocks eps_y
            @equations begin
                y[t] = 𝔼[y[t + 1]] - sigma_y * (i_rate[t] - 𝔼[pi_v[t + 1]])
                pi_v[t] = 0.99 * 𝔼[pi_v[t + 1]] + kappa * y[t]
                i_rate[t] = rho_r * i_rate[t - 1] + (1.0 - rho_r) * phi_pi * pi_v[t] + a[t]
                a[t] = rho * a[t - 1] + eps_y[t]
            end
        end)
        sol_nk = solve(spec_nk; method=:gensys)
        psol_nk = perturbation_solver(spec_nk; order=1)

        inn_dsge = innovations_representation(sol_nk, [:y])
        inn_pert = innovations_representation(psol_nk, [:y])
        @test inn_dsge.Sigma_u ≈ inn_pert.Sigma_u atol=1e-8
        @test inn_dsge.P ≈ inn_pert.P atol=1e-8

        # StateSpaceModel dispatch
        ss_corr = StateSpaceModel([1.0 0.2], [0.1;;], [0.7 0.1; 0.0 0.5], [0.4;;];
                                  R=[1.0; 0.3;;], G=[0.05;;])
        inn_ss = innovations_representation(ss_corr)
        @test inn_ss isa InnovationsRepresentation{Float64}
        @test inn_ss.dare_residual < 1e-12
        @test analytical_moments(to_abcd(inn_ss); lags=4, format=:matrices) ≈
              analytical_moments(to_abcd(ss_corr); lags=4, format=:matrices) atol=1e-11

        # Zero-state system (n == 0)
        sys_zero = ABCDSystem(zeros(0, 0), zeros(0, 2), zeros(2, 0), [1.0 0.0; 0.0 2.0])
        inn_zero = innovations_representation(sys_zero)
        @test size(inn_zero.P) == (0, 0)
        @test inn_zero.Sigma_u ≈ [1.0 0.0; 0.0 4.0] atol=1e-12
        @test inn_zero.invertible
        @test all(iszero, inn_zero.information_loss)
        @test irf(inn_zero, 5).values[1, :, :] ≈ [1.0 0.0; 0.0 2.0] atol=1e-12

        # Float32 precision preservation (both invertible and non-invertible FVRSW)
        sys32_ni = ABCDSystem(Float32[1.0;;], Float32[1.0 - 1.0 / 1.2;;],
                              Float32[-1.0;;], Float32[1.0 / 1.2;;])
        inn32 = innovations_representation(sys32_ni)
        @test inn32 isa InnovationsRepresentation{Float32}
        @test eltype(inn32.P) === Float32
        @test eltype(inn32.K) === Float32
        @test eltype(inn32.Sigma_u) === Float32
        @test eltype(inn32.Sigma_u_chol) === Float32
        @test eltype(inn32.information_loss) === Float32
        @test inn32.dare_residual isa Float32
        @test inn32.P ≈ Float32[11.0 / 36.0;;] atol=1f-5
        @test inn32.Sigma_u ≈ Float32[1.0;;] atol=1f-5
        @test to_abcd(inn32) isa ABCDSystem{Float32}
        @test irf(inn32, 8) isa ImpulseResponse{Float32}

        # show and report across text and LaTeX backends
        io = IOBuffer()
        show(io, inn32)
        s_txt = String(take!(io))
        @test occursin("Wold Innovations", s_txt)

        report(io, inn32)
        r_txt = String(take!(io))
        @test occursin("Information Loss", r_txt)
        @test occursin("Kalman Gain", r_txt)

        with_display_backend(:latex) do
            show(io, inn_ss)
            l_txt = String(take!(io))
            @test occursin("tabular", l_txt)
            report(io, inn32)
            l_rep = String(take!(io))
            @test occursin("tabular", l_rep)
        end

        # RSER-01 positional constructor & plain-field round-trip check
        for obj in (inn32, inn_ss, inn_zero)
            payload = Dict{String,Any}(string(f) => MEM._ser_field(getfield(obj, f)) for f in fieldnames(typeof(obj)))
            MEM._assert_plain_payload(payload)
            reconstructed = MEM._from_serializable(InnovationsRepresentation, payload, MEM.SERIALIZATION_FORMAT_VERSION)
            @test typeof(reconstructed) === typeof(obj)
            @test reconstructed.A == obj.A
            @test reconstructed.K == obj.K
            @test reconstructed.Sigma_u == obj.Sigma_u
            @test reconstructed.P == obj.P
            @test reconstructed.invertible == obj.invertible
            @test reconstructed.information_loss == obj.information_loss
        end

        # Propertynames check
        pnames = propertynames(inn32)
        @test :Sigma_state in pnames
        @test :Omega_innov in pnames
        @test :D_hat in pnames
        @test :B_hat in pnames
        @test :M_innov in pnames

        # Validation errors
        @test_throws ArgumentError innovations_representation(sys32_ni; rcond_tol=0.0)
        @test_throws ArgumentError irf(inn32, 0)
        @test_throws ArgumentError InnovationsRepresentation{Float64}(
            zeros(2, 3), zeros(2, 1), zeros(1, 2), zeros(1, 1), zeros(1, 1), zeros(2, 2),
            0.0, true, [0.0], ["x_1", "x_2"], ["y_1"],
        )
    end
end
