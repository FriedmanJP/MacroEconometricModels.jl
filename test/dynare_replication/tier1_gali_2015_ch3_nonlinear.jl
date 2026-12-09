# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Tier 1: Gali (2015) Chapter 3 — Baseline NK Model (Nonlinear)
# Dynare source: DSGE_mod/Gali_2015/Gali_2015_chapter_3_nonlinear.mod
# Mat ref: dynare_results/gali_2015_ch3_nl.mat
#
# money_growth_rule=1 variant (money supply rule, not Taylor rule)
#
# 29 endogenous + we skip some pure-log definitions to keep the system clean.
# Core NK model: C, W_real, Pi, A, N, R, realinterest, Y, Q, Z, S, Pi_star,
#                x_aux_1, x_aux_2, MC, M_real, P, money_growth, money_growth_ann,
#                i_ann, pi_ann, r_real_ann, log_y, log_W_real, log_N, log_m_nominal,
#                log_P, log_A, log_Z
#
# Dynare IRFs use different shock sizes for the 3 stoch_simul runs:
#   eps_m: stderr 0.0025, eps_z: stderr 0.005, eps_a: stderr 0.01
# We embed these in the equations as sigma_* * eps_*[t].
using MacroEconometricModels, MAT, Printf

# Parameters
const _siggma = 1.0
const _varphi = 5.0
const _phi_pi = 1.5
const _phi_y = 0.125
const _theta = 0.75
const _rho_m = 0.5
const _rho_z = 0.5
const _rho_a = 0.9
const _betta = 0.99
const _eta = 3.77
const _alppha = 0.25
const _epsilon = 9.0
const _tau = 0.0

# Steady state (from steady_state_model block in .mod)
const _MC_ss = (_epsilon - 1) / _epsilon / (1 - _tau)
const _R_ss = 1 / _betta
const _Pi_ss = 1.0
const _Q_ss = _betta
const _N_ss = ((1 - _alppha) * _MC_ss)^(1 / ((1 - _siggma) * _alppha + _varphi + _siggma))
const _C_ss = _N_ss^(1 - _alppha)
const _W_real_ss = _C_ss^_siggma * _N_ss^_varphi
const _Y_ss = _C_ss
const _S_ss = 1.0
const _Pi_star_ss = 1.0
const _x_aux_1_ss = _C_ss^(-_siggma) * _Y_ss * _MC_ss / (1 - _betta * _theta)
const _x_aux_2_ss = _C_ss^(-_siggma) * _Y_ss / (1 - _betta * _theta)
const _M_real_ss = _Y_ss / _R_ss^_eta
const _P_ss = 1.0

spec = @model Gali2015Ch3NL begin
    @parameters begin
        siggma = 1.0
        varphi = 5.0
        theta = 0.75
        betta = 0.99
        eta_money = 3.77
        alppha = 0.25
        epsilon_d = 9.0
        tau = 0.0
        rho_m = 0.5
        rho_z = 0.5
        rho_a = 0.9
        sigma_m = 0.0025
        sigma_z = 0.005
        sigma_a = 0.01
    end
    @variables C, W_real, Pi, A, N, R, realinterest, Y, Q, Z,
               S, Pi_star, x_aux_1, x_aux_2, MC, M_real,
               i_ann, pi_ann, r_real_ann, P, log_m_nominal,
               log_y, log_W_real, log_N, log_P, log_A, log_Z,
               money_growth, money_growth_ann
    @shocks begin
        eps_a ~ Normal(0, 1)
        eps_z ~ Normal(0, 1)
        eps_m ~ Normal(0, 1)
    end
    @equations begin
        :wage    => W_real[t] = C[t]^siggma * N[t]^varphi
        :euler   => Q[t] = betta * 𝔼[(C[t + 1] / C[t])^(-siggma) * (Z[t + 1] / Z[t]) / Pi[t + 1]]
        :rate    => R[t] = 1 / Q[t]
        :prod    => Y[t] = A[t] * (N[t] / S[t])^(1 - alppha)
        :ri_eq   => R[t] = realinterest[t] * 𝔼[Pi[t + 1]]
        :mkt     => C[t] = Y[t]
        :a_proc  => log(A[t]) = rho_a * log(A[t - 1]) + sigma_a * eps_a[t]
        :z_proc  => log(Z[t]) = rho_z * log(Z[t - 1]) - sigma_z * eps_z[t]
        :mg_def  => money_growth[t] = log(M_real[t] / M_real[t - 1] * Pi[t])
        :mg_proc => money_growth[t] = rho_m * money_growth[t - 1] + sigma_m * eps_m[t]
        :mga_def => money_growth_ann[t] = 4 * money_growth[t]
        :mc_eq   => MC[t] = W_real[t] / ((1 - alppha) * Y[t] / N[t] * S[t])
        :pi_lom  => 1 = theta * Pi[t]^(epsilon_d - 1) + (1 - theta) * Pi_star[t]^(1 - epsilon_d)
        :s_lom   => S[t] = (1 - theta) * Pi_star[t]^(-epsilon_d / (1 - alppha)) + theta * Pi[t]^(epsilon_d / (1 - alppha)) * S[t - 1]
        :pstar   => Pi_star[t]^(1 + epsilon_d * alppha / (1 - alppha)) = x_aux_1[t] / x_aux_2[t] * (1 - tau) * epsilon_d / (epsilon_d - 1)
        :x1_eq   => x_aux_1[t] = Z[t] * C[t]^(-siggma) * Y[t] * MC[t] + betta * theta * 𝔼[Pi[t + 1]^(epsilon_d + alppha * epsilon_d / (1 - alppha)) * x_aux_1[t + 1]]
        :x2_eq   => x_aux_2[t] = Z[t] * C[t]^(-siggma) * Y[t] + betta * theta * 𝔼[Pi[t + 1]^(epsilon_d - 1) * x_aux_2[t + 1]]
        :ly_eq   => log_y[t] = log(Y[t])
        :lw_eq   => log_W_real[t] = log(W_real[t])
        :ln_eq   => log_N[t] = log(N[t])
        :pia_eq  => pi_ann[t] = 4 * log(Pi[t])
        :ia_eq   => i_ann[t] = 4 * log(R[t])
        :ra_eq   => r_real_ann[t] = 4 * log(realinterest[t])
        :md_eq   => M_real[t] = Y[t] / R[t]^eta_money
        :lmn_eq  => log_m_nominal[t] = log(M_real[t] * P[t])
        :p_eq    => Pi[t] = P[t] / P[t - 1]
        :lp_eq   => log_P[t] = log(P[t])
        :la_eq   => log_A[t] = log(A[t])
        :lz_eq   => log_Z[t] = log(Z[t])
    end
    @steady_state begin
        local MC_val = (epsilon_d - 1) / epsilon_d / (1 - tau)
        local R_ss = 1.0 / betta
        local N_ss = ((1 - alppha) * MC_val)^(1 / ((1 - siggma) * alppha + varphi + siggma))
        local C_ss = N_ss^(1 - alppha)
        local W_ss = C_ss^siggma * N_ss^varphi
        local M_real_ss = C_ss / R_ss^eta_money
        C = C_ss
        W_real = W_ss
        Pi = 1.0
        A = 1.0
        N = N_ss
        R = R_ss
        realinterest = R_ss
        Y = C_ss
        Q = betta
        Z = 1.0
        S = 1.0
        Pi_star = 1.0
        x_aux_1 = C_ss^(-siggma) * C_ss * MC_val / (1 - betta * theta)
        x_aux_2 = C_ss^(-siggma) * C_ss / (1 - betta * theta)
        MC = MC_val
        M_real = M_real_ss
        i_ann = 4 * log(R_ss)
        pi_ann = 0.0
        r_real_ann = 4 * log(R_ss)
        P = 1.0
        log_m_nominal = log(M_real_ss)
        log_y = log(C_ss)
        log_W_real = log(W_ss)
        log_N = log(N_ss)
        log_P = 0.0
        log_A = 0.0
        log_Z = 0.0
        money_growth = 0.0
        money_growth_ann = 0.0
    end
end

sol = solve(spec; method=:gensys)
ir = irf(sol, 15)
ss = sol.spec.steady_state

println("=" ^ 60)
println("  Gali (2015) Chapter 3 — Baseline NK (Nonlinear)")
println("=" ^ 60)
println("  determined = ", is_determined(sol))

# ── Load Dynare reference ──
dynare_mat = joinpath(@__DIR__, "dynare_results", "gali_2015_ch3_nl.mat")
if !isfile(dynare_mat)
    println("  (No Dynare .mat file found — run run_dynare_reference.m first)")
    exit(0)
end

data = matread(dynare_mat)
d_ss = vec(data["steady_state"])
d_names_raw = data["endo_names"]
d_names = d_names_raw isa Matrix ? vec(d_names_raw) : d_names_raw
irfs = data["irfs"]

# Build Dynare name -> index mapping
dynare_idx = Dict{String,Int}()
for (i, n) in enumerate(d_names)
    dynare_idx[strip(string(n))] = i
end

let
    # Steady state comparison — match our variables to Dynare
    our_names = ["C", "W_real", "Pi", "A", "N", "R", "realinterest", "Y", "Q", "Z",
                 "S", "Pi_star", "x_aux_1", "x_aux_2", "MC", "M_real",
                 "i_ann", "pi_ann", "r_real_ann", "P", "log_m_nominal",
                 "log_y", "log_W_real", "log_N", "log_P", "log_A", "log_Z",
                 "money_growth", "money_growth_ann"]

    println("\n=== Steady State ===")
    ss_pass = true
    for (j_idx, name) in enumerate(our_names)
        haskey(dynare_idx, name) || continue
        d_idx = dynare_idx[name]
        j_val = ss[j_idx]
        d_val = d_ss[d_idx]
        diff = abs(j_val - d_val)
        ok = diff < 1e-6
        ss_pass = ss_pass && ok
        @printf("  %-15s  Julia=%14.8f  Dynare=%14.8f  diff=%8.2e  %s\n",
                name, j_val, d_val, diff, ok ? "PASS" : "FAIL")
    end

    # ── IRFs ──
    # Dynare IRFs are linear deviations from steady state for a 1-std-dev shock.
    # Since we embedded sigma_m, sigma_z, sigma_a in the equations, our unit-shock IRFs
    # already incorporate the scaling. So our IRFs should match Dynare directly.
    #
    # Dynare .mat has IRFs from 3 separate stoch_simul runs:
    # Run 1: eps_m (sigma=0.0025), Run 2: eps_z (sigma=0.005), Run 3: eps_a (sigma=0.01)
    # Our shock order: eps_a(1), eps_z(2), eps_m(3)

    # Map: Julia var name -> Julia var index for log-definition vars
    j_idx_map = Dict(n => i for (i, n) in enumerate(our_names))

    println("\n=== IRFs ===")
    irf_pass = true

    # Technology shock (eps_a is shock 1 in our model)
    irf_checks_a = [
        ("log_y_eps_a", "log_y", 1),
        ("log_N_eps_a", "log_N", 1),
        ("log_W_real_eps_a", "log_W_real", 1),
        ("pi_ann_eps_a", "pi_ann", 1),
        ("i_ann_eps_a", "i_ann", 1),
        ("r_real_ann_eps_a", "r_real_ann", 1),
        ("log_A_eps_a", "log_A", 1),
        ("log_m_nominal_eps_a", "log_m_nominal", 1),
        ("log_P_eps_a", "log_P", 1),
    ]
    # Preference shock (eps_z is shock 2, but enters with minus sign)
    irf_checks_z = [
        ("log_y_eps_z", "log_y", 2),
        ("log_N_eps_z", "log_N", 2),
        ("log_W_real_eps_z", "log_W_real", 2),
        ("pi_ann_eps_z", "pi_ann", 2),
        ("i_ann_eps_z", "i_ann", 2),
        ("r_real_ann_eps_z", "r_real_ann", 2),
        ("log_Z_eps_z", "log_Z", 2),
        ("log_m_nominal_eps_z", "log_m_nominal", 2),
        ("log_P_eps_z", "log_P", 2),
    ]
    # Monetary shock (eps_m is shock 3)
    irf_checks_m = [
        ("log_y_eps_m", "log_y", 3),
        ("log_N_eps_m", "log_N", 3),
        ("log_W_real_eps_m", "log_W_real", 3),
        ("pi_ann_eps_m", "pi_ann", 3),
        ("i_ann_eps_m", "i_ann", 3),
        ("r_real_ann_eps_m", "r_real_ann", 3),
        ("money_growth_ann_eps_m", "money_growth_ann", 3),
        ("log_m_nominal_eps_m", "log_m_nominal", 3),
        ("log_P_eps_m", "log_P", 3),
    ]

    for irf_checks in [irf_checks_a, irf_checks_z, irf_checks_m]
        for (d_key, j_name, s_idx) in irf_checks
            haskey(irfs, d_key) || continue
            haskey(j_idx_map, j_name) || continue
            j_idx = j_idx_map[j_name]
            d_vals = vec(irfs[d_key])
            H = min(length(d_vals), 15)
            j_vals = [ir.values[h, j_idx, s_idx] for h in 1:H]
            max_diff = maximum(abs.(j_vals .- d_vals[1:H]))
            scale = max(maximum(abs.(d_vals[1:H])), 1e-10)
            rel_diff = max_diff / scale
            ok = max_diff < 1e-4 || (max_diff < 1e-3 && rel_diff < 0.01)
            irf_pass = irf_pass && ok
            @printf("  %-30s  max|diff|=%8.2e  rel=%8.2e  %s\n",
                    d_key, max_diff, rel_diff, ok ? "PASS" : "FAIL")
        end
    end

    println("\n  Overall: SS=", ss_pass ? "PASS" : "FAIL",
            ", IRF=", irf_pass ? "PASS" : "FAIL")
    println("  ", (ss_pass && irf_pass) ? "ALL PASS" : "SOME FAIL")
end
