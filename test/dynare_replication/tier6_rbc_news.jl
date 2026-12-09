# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Tier 6: RBC News Shock Model (Beaudry & Portier 2004 style)
# Reference: Beaudry, P. & Portier, F. (2004), "An exploration into Pigou's theory
#   of cycles", Journal of Monetary Economics, 51, pp. 1183-1216.
#
# Standard RBC model with additively separable utility and an 8-period anticipated
# TFP news shock:
#   z[t] = rho * z[t-1] + eps_z_surprise[t] + eps_z_news[t-8]
#
# Uses v2.0 `@model` with `scale=:log` (automatic log-level substitution, zero
# manual `exp(...)` wrappers), `:=` derived calibration parameters, automatic
# 8-period news-shock lag augmentation, and un-padded original-variable `@steady_state`.
using MacroEconometricModels, MAT, Printf

# ── Model specification ───────────────────────────────────────────────────
econ = @model RBCNews begin
    @parameters begin
        sigma_p  = 1.0
        alpha_p  = 0.33
        i_y_p    = 0.25
        k_y_p    = 10.4
        x_p      = 0.0055
        n_p      = 0.0027
        rhoz_p   = 0.97
        gammax_p := (1.0 + n_p) * (1.0 + x_p)
        delta_p  := i_y_p / k_y_p - x_p - n_p - n_p * x_p
        beta_p   := gammax_p / (alpha_p / k_y_p + (1.0 - delta_p))
        k_ss_cal := ((1.0 / beta_p * gammax_p - (1.0 - delta_p)) / alpha_p)^(1.0 / (alpha_p - 1.0)) * 0.33
        y_ss_cal := k_ss_cal^alpha_p * 0.33^(1.0 - alpha_p)
        c_ss_cal := y_ss_cal - (x_p + n_p + delta_p + n_p * x_p) * k_ss_cal
        psi_p    := (1.0 - alpha_p) * (k_ss_cal / 0.33)^alpha_p * (1.0 - 0.33) / c_ss_cal^sigma_p
    end

    @variables begin
        @var y > 0 scale=:log
        @var c > 0 scale=:log
        @var k > 0 scale=:log
        @var l > 0 scale=:log
        @var z
        @var r
        @var w > 0 scale=:log
        @var invest > 0 scale=:log
    end

    @shocks begin
        eps_z_news     ~ Normal(0, 1)
        eps_z_surprise ~ Normal(0, 1)
    end

    @equations begin
        :euler    => c[t]^(-sigma_p) = beta_p / gammax_p * 𝔼[c[t + 1]^(-sigma_p) * (alpha_p * exp(z[t + 1]) * (k[t] / l[t + 1])^(alpha_p - 1.0) + (1.0 - delta_p))]
        :labor    => psi_p * c[t]^sigma_p / (1.0 - l[t]) = w[t]
        :cap_lom  => gammax_p * k[t] = (1.0 - delta_p) * k[t - 1] + invest[t]
        :resource => y[t] = invest[t] + c[t]
        :prod     => y[t] = exp(z[t]) * k[t - 1]^alpha_p * l[t]^(1.0 - alpha_p)
        :wage     => w[t] = (1.0 - alpha_p) * y[t] / l[t]
        :rate     => r[t] = 4.0 * alpha_p * y[t] / k[t - 1]
        :tfp      => z[t] = rhoz_p * z[t - 1] + eps_z_surprise[t] + eps_z_news[t - 8]
    end

    # Un-padded original-variable steady state in natural levels (compiler applies
    # log transform for scale=:log variables and solves the 8 news auxiliaries)
    @steady_state begin
        local l_s = 0.33
        local k_s = ((1.0 / beta_p * gammax_p - (1.0 - delta_p)) / alpha_p)^(1.0 / (alpha_p - 1.0)) * l_s
        local i_s = (gammax_p - 1.0 + delta_p) * k_s
        local y_s = k_s^alpha_p * l_s^(1.0 - alpha_p)
        local c_s = y_s - i_s
        y = y_s
        c = c_s
        k = k_s
        l = l_s
        z = 0.0
        r = 4.0 * alpha_p * y_s / k_s
        w = (1.0 - alpha_p) * y_s / l_s
        invest = i_s
    end
end

ss = steady_state(econ)
sol = solve(econ; method=:gensys, ss=ss)
spec = sol.spec

# ── Verify model setup ────────────────────────────────────────────────────
println("=" ^ 60)
println("  RBC News Shock Model (Beaudry & Portier 2004 style)")
println("=" ^ 60)
println("  n_endog = ", spec.n_endog, " (8 original + 8 news auxiliaries)")
println("  n_exog  = ", spec.n_exog)
println("  augmented = ", spec.augmented)
println("  is_determined = ", is_determined(sol))

# ── Load reference ────────────────────────────────────────────────────────
dynare_mat = joinpath(@__DIR__, "dynare_results", "rbc_news.mat")
if !isfile(dynare_mat)
    println("  (No reference .mat file found)")
    exit(1)
end

data = matread(dynare_mat)
d_ss = vec(data["steady_state"])
d_irfs = data["irfs"]
d_names_raw = data["endo_names"]
d_names = d_names_raw isa Matrix ?
    vec([strip(string(d_names_raw[i, 1])) for i in 1:size(d_names_raw, 1)]) :
    vec([strip(string(x)) for x in d_names_raw])

# ── 1. Steady State Comparison ────────────────────────────────────────────
println("\n=== Steady State ===")
our_to_ref = Dict(
    "y" => 1, "c" => 2, "k" => 3, "l" => 4,
    "z" => 5, "r" => 6, "w" => 7, "invest" => 8
)
our_names = string.(spec.original_endog)

@printf("  %-10s %14s %14s %10s %s\n", "Variable", "Julia", "Ref", "diff", "")
all_ss_pass = true
for (i, n) in enumerate(our_names)
    global all_ss_pass
    di = get(our_to_ref, n, 0)
    di == 0 && continue
    diff = abs(ss.values[i] - d_ss[di])
    ok = diff < 1e-6
    all_ss_pass = all_ss_pass && ok
    @printf("  %-10s %14.8f %14.8f %10.2e %s\n",
            n, ss.values[i], d_ss[di], diff, ok ? "PASS" : "FAIL")
end
println("  Steady State: ", all_ss_pass ? "ALL PASS" : "SOME FAIL")

# ── 2. IRF Comparison ────────────────────────────────────────────────────
ir = irf(sol, 40)
orig_var_idx = Dict{String,Int}(n => i for (i, n) in enumerate(our_names))
shock_names = ["eps_z_news", "eps_z_surprise"]

@printf("\n  %-30s %12s %s\n", "Response", "MaxAbsDiff", "Status")
println("  ", "-" ^ 55)
all_irf_pass = true
for (si, sn) in enumerate(shock_names)
    for (vn, vi) in orig_var_idx
        global all_irf_pass
        d_key = vn * "_" * sn
        haskey(d_irfs, d_key) || continue
        d_vec = vec(d_irfs[d_key])
        H = min(length(d_vec), 40)
        j_vec = [ir.values[h, vi, si] for h in 1:H]
        max_diff = maximum(abs.(j_vec .- d_vec[1:H]))
        max_abs_d = maximum(abs.(d_vec[1:H]))
        ok = max_abs_d > 1e-6 ? (max_diff / max_abs_d < 0.02 || max_diff < 1e-4) : (max_diff < 1e-4)
        all_irf_pass = all_irf_pass && ok
        @printf("  %-30s %12.2e %s\n", d_key, max_diff, ok ? "PASS" : "FAIL")
    end
end

# ── 3. News shock behavior check ─────────────────────────────────────────
z_idx = orig_var_idx["z"]
y_idx = orig_var_idx["y"]
c_idx = orig_var_idx["c"]
news_shock_idx = 1

z_news_irfs = [ir.values[h, z_idx, news_shock_idx] for h in 1:40]
max_z_pre_arrive = maximum(abs.(z_news_irfs[1:8]))
z_at_arrival = z_news_irfs[9]
news_timing_ok = max_z_pre_arrive < 1e-8 && abs(z_at_arrival) > 0.1

y_pre = maximum(abs.(ir.values[1:8, y_idx, news_shock_idx]))
c_pre = maximum(abs.(ir.values[1:8, c_idx, news_shock_idx]))
anticipation_ok = y_pre > 0.01 && c_pre > 0.01

println("\n" * "=" ^ 60)
overall = all_ss_pass && all_irf_pass && news_timing_ok && anticipation_ok
println("  Summary:")
println("    Steady State:     ", all_ss_pass ? "ALL PASS" : "SOME FAIL")
println("    IRFs:             ", all_irf_pass ? "ALL PASS" : "SOME FAIL")
println("    News timing:      ", news_timing_ok ? "PASS" : "FAIL")
println("    Anticipation:     ", anticipation_ok ? "PASS" : "FAIL")
println("    Overall:          ", overall ? "ALL PASS" : "SOME FAIL")
println("=" ^ 60)
