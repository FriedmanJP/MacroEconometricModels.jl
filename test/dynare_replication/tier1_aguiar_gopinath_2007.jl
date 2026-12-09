# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Tier 1: Aguiar & Gopinath (2007) — Emerging Market Business Cycles — Dynare Replication
# Dynare source: DSGE_mod/Aguiar_Gopinath_2007/Aguiar_Gopinath_2007.mod
#
# Emerging market business cycle model with trend and transitory TFP shocks.
# Mexico calibration (@#define mexico=1). Detrended model with exp(g) growth.
#
# 21 endogenous: c, k, y, b, q, g, l, u, z, uc, ul, c_y, i_y, invest, nx,
#                i_y_percentage, c_y_percentage, log_y, log_c, log_i, delta_y
# 2 exogenous:  eps_z (transitory TFP), eps_g (trend shock)
#
# Dynare uses `predetermined_variables k b`:
#   k, b in equations = beginning-of-period stock (our k[t-1], b[t-1])
#   k(+1) = our k[t], k(+2) = our k[t+1]
#   b(+1) = our b[t], b(+2) = our b[t+1]
#
# Dynare IRFs use `stderr 1` → unit shock. Level deviations from SS.
using MacroEconometricModels, MAT, Printf

# ── Parameters ──
# beta = 1/1.02, gamma = 0.36, b_share = 0.1, psi = 0.001
# alpha = 0.68, sigma = 2, delta = 0.05, phi = 4
# Mexico: mu_g = log(1.0066), rho_z = 0.95, rho_g = 0.01
# Derived: r_star = 0.02916638148458217, b_star = 0.06451768392329356

spec = @model AguiarGopinath2007 begin
    @parameters begin
        mu_g = 0.006578315360122507
        sigma_risk = 2.0
        rho_g = 0.01
        delta = 0.05
        phi = 4.0
        psi_debt = 0.001
        alpha = 0.68
        rho_z = 0.95
        gamma_util = 0.36
        beta_disc = 0.9803921568627451
        b_star = 0.06451768392329356
        r_star = 0.02916638148458217
    end
    @variables c, k, y, b, q, g, l, u, z, uc, ul, c_y, i_y, invest, nx,
               i_y_pct, c_y_pct, log_y, log_c, log_i, delta_y
    @shocks begin
        eps_z ~ Normal(0, 1)
        eps_g ~ Normal(0, 1)
    end
    @equations begin
        :prod    => y[t] = exp(z[t]) * k[t - 1]^(1 - alpha) * (exp(g[t]) * l[t])^alpha
        :z_proc  => z[t] = rho_z * z[t - 1] + eps_z[t]
        :g_proc  => g[t] = (1 - rho_g) * mu_g + rho_g * g[t - 1] + eps_g[t]
        :util    => u[t] = (c[t]^gamma_util * (1 - l[t])^(1 - gamma_util))^(1 - sigma_risk) / (1 - sigma_risk)
        :uc_eq   => uc[t] = gamma_util * u[t] / c[t] * (1 - sigma_risk)
        :ul_eq   => ul[t] = -(1 - gamma_util) * u[t] / (1 - l[t]) * (1 - sigma_risk)
        :res     => c[t] + exp(g[t]) * k[t] = y[t] + (1 - delta) * k[t - 1] - phi / 2 * (exp(g[t]) * k[t] / k[t - 1] - exp(mu_g))^2 * k[t - 1] - b[t - 1] + q[t] * exp(g[t]) * b[t]
        :debt_q  => 1 / q[t] = 1 + r_star + psi_debt * (exp(b[t] - b_star) - 1)
        :k_euler => uc[t] * (1 + phi * (exp(g[t]) * k[t] / k[t - 1] - exp(mu_g))) * exp(g[t]) = beta_disc * exp(g[t] * (gamma_util * (1 - sigma_risk))) * 𝔼[uc[t + 1] * (1 - delta + (1 - alpha) * y[t + 1] / k[t] - phi / 2 * (2 * (exp(g[t + 1]) * k[t + 1] / k[t] - exp(mu_g)) * (-1) * exp(g[t + 1]) * k[t + 1] / k[t] + (exp(g[t + 1]) * k[t + 1] / k[t] - exp(mu_g))^2))]
        :l_foc   => ul[t] + uc[t] * alpha * y[t] / l[t] = 0
        :b_euler => uc[t] * exp(g[t]) * q[t] = beta_disc * exp(g[t] * (gamma_util * (1 - sigma_risk))) * 𝔼[uc[t + 1]]
        :inv_eq  => invest[t] = exp(g[t]) * k[t] - (1 - delta) * k[t - 1] + phi / 2 * (exp(g[t]) * k[t] / k[t - 1] - exp(mu_g))^2 * k[t - 1]
        :cy_eq   => c_y[t] = c[t] / y[t]
        :iy_eq   => i_y[t] = invest[t] / y[t]
        :nx_eq   => nx[t] = (b[t - 1] - exp(g[t]) * q[t] * b[t]) / y[t]
        :iyp_eq  => i_y_pct[t] = log(i_y[t])
        :cyp_eq  => c_y_pct[t] = log(c_y[t])
        :ly_eq   => log_y[t] = log(y[t])
        :lc_eq   => log_c[t] = log(c[t])
        :li_eq   => log_i[t] = log(invest[t])
        :dy_eq   => delta_y[t] = log(y[t]) - log(y[t - 1]) + g[t - 1]
    end
    @steady_state begin
        local q_ss = beta_disc * exp(mu_g)^(gamma_util * (1 - sigma_risk) - 1)
        local YKbar = ((1 / q_ss) - (1 - delta)) / (1 - alpha)
        local c_y_ss = 1 + (1 - exp(mu_g) - delta) * (1 / YKbar) - (1 - exp(mu_g) * q_ss) * 0.1
        local l_ss = (alpha * gamma_util) / (c_y_ss - gamma_util * c_y_ss + alpha * gamma_util)
        local k_ss = (((exp(mu_g)^alpha) * (l_ss^alpha)) / YKbar)^(1 / alpha)
        local y_ss = k_ss^(1 - alpha) * (l_ss * exp(mu_g))^alpha
        local c_ss = c_y_ss * y_ss
        local invest_ss = (exp(mu_g) - 1 + delta) * k_ss
        local nx_ss = (y_ss - c_ss - invest_ss) / y_ss
        local u_ss = (c_ss^gamma_util * (1 - l_ss)^(1 - gamma_util))^(1 - sigma_risk) / (1 - sigma_risk)
        local i_y_ss = invest_ss / y_ss
        c = c_ss
        k = k_ss
        y = y_ss
        b = 0.1 * y_ss
        q = q_ss
        g = mu_g
        l = l_ss
        u = u_ss
        z = 0.0
        uc = gamma_util * u_ss / c_ss * (1 - sigma_risk)
        ul = -(1 - gamma_util) * u_ss / (1 - l_ss) * (1 - sigma_risk)
        c_y = c_y_ss
        i_y = i_y_ss
        invest = invest_ss
        nx = nx_ss
        i_y_pct = log(i_y_ss)
        c_y_pct = log(c_y_ss)
        log_y = log(y_ss)
        log_c = log(c_ss)
        log_i = log(invest_ss)
        delta_y = mu_g
    end
end

sol = solve(spec; method=:gensys)
ir  = irf(sol, 40)
ss  = sol.spec.steady_state

println("=" ^ 60)
println("  Aguiar & Gopinath (2007) — Mexico Calibration")
println("=" ^ 60)
println("  determined = ", is_determined(sol))

# ── Load Dynare reference ──
dynare_mat = joinpath(@__DIR__, "dynare_results", "aguiar_gopinath_2007.mat")
if !isfile(dynare_mat)
    println("  (No Dynare .mat file found — run run_dynare_reference.m first)")
    exit(0)
end

data  = matread(dynare_mat)
d_ss  = vec(data["steady_state"])
irfs  = data["irfs"]

let
    # ── Steady State comparison ──
    # Dynare endo order (21 vars):
    # c(1), k(2), y(3), b(4), q(5), g(6), l(7), u(8), z(9), uc(10), ul(11),
    # c_y(12), i_y(13), invest(14), nx(15), i_y_percentage(16), c_y_percentage(17),
    # log_y(18), log_c(19), log_i(20), delta_y(21)
    # Our endo order: same
    println("\n=== Steady State ===")
    ss_pass = true
    names_map = [("c",1,1), ("k",2,2), ("y",3,3), ("b",4,4), ("q",5,5), ("g",6,6),
                 ("l",7,7), ("u",8,8), ("z",9,9), ("uc",10,10), ("ul",11,11),
                 ("c_y",12,12), ("i_y",13,13), ("invest",14,14), ("nx",15,15),
                 ("i_y_pct",16,16), ("c_y_pct",17,17), ("log_y",18,18),
                 ("log_c",19,19), ("log_i",20,20), ("delta_y",21,21)]
    for (name, j_idx, d_idx) in names_map
        diff = abs(ss[j_idx] - d_ss[d_idx])
        ok = diff < 1e-6
        ss_pass = ss_pass && ok
        @printf("  %-15s  Julia=%14.8f  Dynare=%14.8f  diff=%8.2e  %s\n",
                name, ss[j_idx], d_ss[d_idx], diff, ok ? "PASS" : "FAIL")
    end

    # ── IRF comparison ──
    # Dynare IRFs are level deviations from SS.
    # Variable mapping from stoch_simul outputs.
    # First stoch_simul: nx, c_y_percentage, i_y_percentage
    # Second stoch_simul: log_y, log_c, log_i, g
    # All share eps_z and eps_g shocks.
    println("\n=== IRFs (level deviations from SS) ===")
    irf_pass = true

    # Map: (dynare_irf_name, our_var_idx)
    # Only compare variables from AG2007 stoch_simul lists:
    #   First call:  nx, c_y_percentage, i_y_percentage
    #   Second call: log_y, log_c, log_i, g
    # Other IRFs (z, r, etc.) in the .mat are contamination from prior model runs
    var_map = [
        ("nx", 15), ("c_y_percentage", 17), ("i_y_percentage", 16),
        ("log_y", 18), ("log_c", 19), ("log_i", 20), ("g", 6),
    ]
    shock_map = [("eps_z",1), ("eps_g",2)]

    for (sn, si) in shock_map
        for (vn, vi) in var_map
            vi == -1 && continue
            d_key = vn * "_" * sn
            haskey(irfs, d_key) || continue
            d_vals = vec(irfs[d_key])
            H = min(length(d_vals), 40)
            j_vals = [ir.values[h, vi, si] for h in 1:H]
            max_diff = maximum(abs.(j_vals .- d_vals[1:H]))
            ok = max_diff < 1e-4
            irf_pass = irf_pass && ok
            @printf("  %-30s  max|diff|=%8.2e  %s\n", d_key, max_diff, ok ? "PASS" : "FAIL")
        end
    end

    println("\n  Overall: SS=$(ss_pass ? "PASS" : "FAIL"), IRF=$(irf_pass ? "PASS" : "FAIL")")
    println("  ", (ss_pass && irf_pass) ? "ALL PASS" : "SOME FAIL")
end
