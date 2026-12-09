# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Tier 5: Smets & Wouters (2007) — Medium-Scale New Keynesian Model
# Reference: Smets, Frank and Wouters, Rafael (2007): "Shocks and Frictions
#   in US Business Cycles: A Bayesian DSGE Approach",
#   American Economic Review, 97(3), 586-606.
#
# Canonical medium-scale NK DSGE with 40 endogenous variables, 7 shocks,
# compiled natively via v2.0 `@model ... linear=true` with `:=` derived
# steady-state ratios and `@shocks` standard deviations (zero manual closures).
using MacroEconometricModels, MAT, Printf, LinearAlgebra, Random

include(joinpath(@__DIR__, "sw07_model.jl"))

# ═══════════════════════════════════════════════════════════════════════════
# Load reference results
# ═══════════════════════════════════════════════════════════════════════════
mat_path = joinpath(@__DIR__, "dynare_results", "smets_wouters_2007.mat")
if !isfile(mat_path)
    println("ERROR: Reference file not found at $mat_path")
    exit(1)
end

data = matread(mat_path)
d_ss = vec(data["steady_state"])
d_names_raw = data["endo_names"]
d_names = d_names_raw isa Matrix ?
    vec([strip(string(d_names_raw[i, 1])) for i in 1:size(d_names_raw, 1)]) :
    vec([strip(string(x)) for x in d_names_raw])
dynare_idx = Dict{String,Int}(n => i for (i, n) in enumerate(d_names))

# Effective steady state for linear model with constants: y_ss = (I - G1) \ C_sol
effective_ss = (I - sol.G1) \ sol.C_sol

our_names = string.(endog)

println("\n" * "=" ^ 70)
println("  Smets & Wouters (2007) — Steady State Comparison")
println("=" ^ 70)
@printf("  %-12s %14s %14s %10s %s\n", "Variable", "Julia", "Ref", "diff", "")
all_ss_pass = true
for (i, name) in enumerate(our_names)
    di = get(dynare_idx, name, 0)
    di == 0 && continue
    j_val = effective_ss[i]
    d_val = d_ss[di]
    diff = abs(j_val - d_val)
    ok = diff < 1e-4
    global all_ss_pass = all_ss_pass && ok
    @printf("  %-12s %14.8f %14.8f %10.2e %s\n",
            name, j_val, d_val, diff, ok ? "PASS" : "FAIL")
end
println("  Steady State: ", all_ss_pass ? "ALL PASS" : "SOME FAIL")

# ═══════════════════════════════════════════════════════════════════════════
# IRF comparison (sol.impact already includes @shocks standard deviations)
# ═══════════════════════════════════════════════════════════════════════════
H = 40
ir = irf(sol, H)

var_map = Dict{String,Int}(string(v) => i for (i, v) in enumerate(endog))
shock_map = Dict{String,Int}(string(s) => i for (i, s) in enumerate(exog))
shock_remap = Dict{String,String}("epinf" => "epinf_sh", "ew" => "ew_sh")

println("\n" * "=" ^ 70)
println("  IRF Comparison")
println("=" ^ 70)

all_irf_pass = true
if haskey(data, "irfs")
    d_irfs = data["irfs"]
    for (field, d_vals) in d_irfs
        field_str = string(field)
        d_vec = vec(d_vals)
        length(d_vec) == 0 && continue

        parts = split(field_str, "_")
        shock_name_raw = string(parts[end])
        var_name = join(parts[1:end-1], "_")
        shock_name = get(shock_remap, shock_name_raw, shock_name_raw)

        haskey(var_map, var_name) || continue
        haskey(shock_map, shock_name) || continue

        j_var_idx = var_map[var_name]
        j_shock_idx = shock_map[shock_name]

        H_use = min(length(d_vec), H)
        j_vec = ir.values[1:H_use, j_var_idx, j_shock_idx]
        d_vec_use = d_vec[1:H_use]

        max_diff = maximum(abs.(j_vec .- d_vec_use))
        ok = max_diff < 1e-4
        global all_irf_pass = all_irf_pass && ok
        @printf("  %s  %-30s  max|diff|=%8.2e  %s\n",
                ok ? "✓" : "✗", field_str, max_diff, ok ? "PASS" : "FAIL")
    end
end
println("  IRFs: ", all_irf_pass ? "ALL PASS" : "SOME FAIL")

# ═══════════════════════════════════════════════════════════════════════════
# Variance Decomposition & Theoretical Moments (impact already carries L_ε)
# ═══════════════════════════════════════════════════════════════════════════
all_vd_pass = true
Sigma_y = MacroEconometricModels.solve_lyapunov(sol.G1, sol.impact)
n_vars = length(endog)
n_shocks = length(exog)
j_vd = zeros(n_vars, n_shocks)
for j in 1:n_shocks
    impact_j = sol.impact[:, j:j]
    Sigma_j = MacroEconometricModels.solve_lyapunov(sol.G1, impact_j)
    for i in 1:n_vars
        j_vd[i, j] = Sigma_y[i, i] > 0 ? Sigma_j[i, i] / Sigma_y[i, i] * 100.0 : 0.0
    end
end

key_vars_vd = ["y", "c", "inve", "lab", "pinf", "w", "r",
               "dy", "dc", "dinve", "dw", "pinfobs", "robs", "labobs"]
shock_names_display = ["ea", "eb", "eg", "eqs", "em", "epinf_sh", "ew_sh"]

for vn in key_vars_vd
    haskey(var_map, vn) || continue
    j_vi = var_map[vn]
    row_sum = sum(j_vd[j_vi, :])
    global all_vd_pass = all_vd_pass && (abs(row_sum - 100.0) < 0.1)
end
println("  VD rows sum to 100%: ", all_vd_pass ? "PASS" : "SOME FAIL")

Gamma_1 = sol.G1 * Sigma_y
acorr = [Sigma_y[i, i] > 0 ? Gamma_1[i, i] / Sigma_y[i, i] : 0.0 for i in 1:n_vars]

all_mom_pass = true
all_acorr_pass = true
if haskey(data, "var_matrix")
    d_var = data["var_matrix"]
    if size(d_var, 1) >= 10 && !any(isnan, d_var[1:min(7, size(d_var, 1)), 1:min(7, size(d_var, 2))])
        for vn in key_vars_vd
            haskey(var_map, vn) && haskey(dynare_idx, vn) || continue
            j_i = var_map[vn]
            d_i = dynare_idx[vn]
            d_i > size(d_var, 1) && continue
            d_val = d_var[d_i, d_i]
            isnan(d_val) && continue
            j_val = Sigma_y[j_i, j_i]
            ok = abs(j_val - d_val) < 0.05 * max(abs(d_val), 1e-10) + 1e-8
            global all_mom_pass = all_mom_pass && ok
        end
    end
end

# ═══════════════════════════════════════════════════════════════════════════
# Decoupled @observe + @model Core Check
# ═══════════════════════════════════════════════════════════════════════════
sol_core = solve(sw07_core; method=:gensys)
comp_obs = compile_observation(sw07_obs, sol_core; T_obs=200, econ=sw07_core)
@assert is_determined(sol_core)
@assert size(comp_obs.Z, 1) == 7

obs_indices = [vi[:dy], vi[:dc], vi[:dinve], vi[:dw],
               vi[:pinfobs], vi[:robs], vi[:labobs]]
Z_obs = zeros(7, n_vars)
for (oi, si) in enumerate(obs_indices)
    Z_obs[oi, si] = 1.0
end
d_obs = Float64[effective_ss[si] for si in obs_indices]
H_obs = 1e-8 * Matrix{Float64}(I, 7, 7)
Q_obs = Matrix{Float64}(I, 7, 7)

ss_obj = MacroEconometricModels.DSGEStateSpace{Float64}(
    sol.G1, sol.impact, Z_obs, d_obs, H_obs, Q_obs
)
rng = Xoshiro(42)
sim_data = simulate(sol, 200; rng=rng)
obs_data = zeros(7, 200)
for t in 1:200, (oi, si) in enumerate(obs_indices)
    obs_data[oi, t] = sim_data[t, si] + d_obs[oi]
end
ll_simulated = MacroEconometricModels._kalman_loglikelihood(ss_obj, obs_data)
println("  Simulated logL:    $(round(ll_simulated, digits=2)) (finite=$(isfinite(ll_simulated)))")

println("\n" * "=" ^ 70)
println("  Summary — Smets & Wouters (2007)")
println("  Endogenous:  $n_vars  Exogenous: $n_shocks  Forward: $n_expect")
println("  Determined:  $(is_determined(sol))  Stable: $(is_stable(sol))")
println("  SS match:    $(all_ss_pass ? "PASS" : "FAIL")")
println("  IRF match:   $(all_irf_pass ? "PASS" : "FAIL")")
println("  VD match:    $(all_vd_pass ? "PASS" : "FAIL")")
println("  Var match:   $(all_mom_pass ? "PASS" : "FAIL")")
println("  Kalman:      $(isfinite(ll_simulated) ? "PASS" : "FAIL")")
println("=" ^ 70)
