# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Logging
using MacroEconometricModels
using Test

# Capture any Warning+ log messages emitted during a Quick-Start workflow.
struct _WarnCaptureLogger <: AbstractLogger
    warnings::Vector{String}
end
Logging.min_enabled_level(::_WarnCaptureLogger) = Logging.Warn
Logging.shouldlog(::_WarnCaptureLogger, level, _module, group, id) = level >= Logging.Warn
Logging.catch_exceptions(::_WarnCaptureLogger) = false
function Logging.handle_message(lg::_WarnCaptureLogger, level, message, _module, group, id, file, line; kwargs...)
    push!(lg.warnings, string(message))
    return nothing
end

function _with_zero_warnings(f::Function)
    lg = _WarnCaptureLogger(String[])
    val = with_logger(f, lg)
    return val, lg.warnings
end

function _extract_readme_text_blocks(readme_path::AbstractString)
    txt = replace(read(readme_path, String), "\r\n" => "\n")
    blocks = String[]
    for m in eachmatch(r"```text\r?\n(.*?)```"s, txt)
        push!(blocks, String(m.captures[1]))
    end
    return txt, blocks
end

function _parse_row_floats(txt::AbstractString, label::AbstractString)
    for ln in split(txt, '\n')
        occursin(label, ln) || continue
        s = replace(ln, label => ""; count=1)
        nums = Float64[]
        for m in eachmatch(r"-?\d+\.\d+(?:e[+-]?\d+)?", s)
            push!(nums, parse(Float64, m.match))
        end
        !isempty(nums) && return nums
    end
    return Float64[]
end

@testset "README.md Quick-Start Live Execution & Output Parity (J4 / #1112)" begin
    root = pkgdir(MacroEconometricModels)
    readme_path = joinpath(root, "README.md")
    @test isfile(readme_path)
    readme_txt, text_blocks = _extract_readme_text_blocks(readme_path)
    @test length(text_blocks) >= 3
    mktempdir() do dir
        crlf_path = joinpath(dir, "README_crlf.md")
        write(crlf_path, replace(readme_txt, "\n" => "\r\n"))
        _, crlf_blocks = _extract_readme_text_blocks(crlf_path)
        @test crlf_blocks == text_blocks && all(b -> !occursin('\r', b), crlf_blocks)
    end

    # Verify all 10 light/dark README SVG assets exist and are valid SVG documents
    for stem in ("readme_uhlig_irf", "readme_occbin_zlb", "readme_lpiv_ar",
                 "readme_lpiv_dsge_params", "readme_lpiv_dsge_irf")
        for suffix in ("", "_dark")
            rel = "docs/src/assets/plots/$(stem)$(suffix).svg"
            @test occursin(rel, readme_txt)
            fpath = joinpath(root, rel)
            @test isfile(fpath)
            svg = read(fpath, String)
            @test startswith(svg, "<?xml version=\"1.0\"")
            @test occursin("<svg ", svg) && occursin("</svg>", svg)
        end
    end

    # =========================================================================
    # Example 1: Uhlig (2005) Sign-Restricted Monetary SVAR
    # =========================================================================
    @testset "Example 1: Uhlig (2005) Monetary SVAR" begin
        (res_irf, out1, p1), warns1 = _with_zero_warnings() do
            qd  = load_example(:fred_qd)
            raw = qd[25:180, ["GDPC1", "GDPCTPI", "PPICMM", "FEDFUNDS"]]
            X   = copy(to_matrix(raw))
            X[:, 1:3] .= 100.0 .* (log.(X[:, 1:3]) .- log.(X[1:1, 1:3]))
            d   = TimeSeriesData(X; varnames=["Real GDP", "GDP Deflator", "Commodity", "Fed Funds"],
                                 frequency=Quarterly)
            bvar = estimate_bvar(d, 4; prior=:minnesota,
                                 hyper=MinnesotaHyperparameters(; tau=0.5),
                                 n_draws=300, seed=42)
            rest = SVARRestrictions(4; signs=[
                sign_restriction(2, 1, :negative; horizons=0:2),
                sign_restriction(3, 1, :negative; horizons=0:2),
                sign_restriction(4, 1, :positive; horizons=0:2),
            ])
            ir = irf(bvar, 20; method=:arias, restrictions=rest,
                     n_rotations=80, compute_weights=false,
                     shock_names=["Monetary Policy", "Unidentified 1", "Unidentified 2", "Unidentified 3"],
                     seed=42)
            txt = sprint(io -> report(io, ir))
            plt = plot_result(ir; shock="Monetary Policy", ncols=2)
            (ir, txt, plt)
        end
        @test isempty(warns1)
        @test p1 isa PlotOutput
        @test occursin("20 (h = 0..19)", out1)
        @test occursin("h=0", out1) && occursin("h=19", out1) && !occursin("h=20", out1)
        @test occursin("Shock: Monetary Policy (Point)", out1)
        @test occursin("* Credible interval excludes zero", out1)

        # Output parity against README Example 1 text block
        blk1 = text_blocks[1]
        @test occursin("20 (h = 0..19)", blk1)
        @test occursin("h=0", blk1) && occursin("h=19", blk1) && !occursin("h=20", blk1)
        mp_section = split(out1, "Shock: Unidentified 1")[1]
        for vname in ("Real GDP", "GDP Deflator", "Commodity", "Fed Funds")
            live_vals = _parse_row_floats(mp_section, vname)
            doc_vals  = _parse_row_floats(blk1, vname)
            @test length(live_vals) == length(doc_vals) == 6
            @test live_vals ≈ doc_vals atol=5e-2
        end
    end

    # =========================================================================
    # Example 2: New Keynesian Zero Lower Bound (OccBin)
    # =========================================================================
    @testset "Example 2: New Keynesian ZLB (OccBin)" begin
        (ob, oirf, out2, p2), warns2 = _with_zero_warnings() do
            nk_zlb = @model ReadmeNKZLB begin
                @parameters begin
                    β    = 0.99
                    σ    = 1.0
                    κ    = 0.15
                    φ_π  = 1.5
                    φ_y  = 0.125
                    ρ_r  = 0.80
                    i_ss = 1.0
                end
                @variables y, π, i, r_n
                @shocks ε_r ~ Normal(0, 1.0)
                @equations begin
                    :is     => y[t] = 𝔼[y[t + 1]] - (1 / σ) * (i[t] - i_ss - 𝔼[π[t + 1]]) + r_n[t]
                    :nkpc   => π[t] = β * 𝔼[π[t + 1]] + κ * y[t]
                    :taylor => i[t] = i_ss + φ_π * π[t] + φ_y * y[t]
                    :nat    => r_n[t] = ρ_r * r_n[t - 1] + ε_r[t]
                end
                @steady_state begin
                    y   = 0.0
                    π   = 0.0
                    i   = i_ss
                    r_n = 0.0
                end
                @constraints begin
                    :zlb => (i[t] >= 0.0) ⟂ :taylor
                end
            end
            shocks = zeros(40, 1)
            shocks[1, 1] = -1.8
            sol = occbin_solve(nk_zlb, shocks)
            oir = irf(sol, 16; shock=:ε_r, shock_size=-1.8)
            txt = sprint(io -> (report(io, sol); report(io, oir)))
            plt = plot_result(oir; var=["y", "π", "i"])
            (sol, oir, txt, plt)
        end
        @test isempty(warns2)
        @test p2 isa PlotOutput
        @test occursin("\"h\":0", p2.html) && occursin("\"h\":15", p2.html) && !occursin("\"h\":16", p2.html)
        @test ob.converged && count(ob.regime_history[:, 1] .> 0) == 5
        @test occursin("16 (h = 0..15)", out2)
        @test strip(out2) == strip(text_blocks[2])
    end

    # =========================================================================
    # Example 3: Narrative LP-IV and Minimum-Distance DSGE Estimation
    # =========================================================================
    @testset "Example 3: Narrative LP-IV + Hybrid NK DSGE IRF Matching" begin
        (fit_dsge, out3, p_ar, p_par, p_cmp), warns3 = _with_zero_warnings() do
            mp   = load_example(:mp_shocks)
            win  = 37:192
            Y_us = mp.data[win, 1:4]
            Z_rr = reshape(mp.data[win, 5], :, 1)

            lp_iv = estimate_lp_iv(Y_us, 3, Z_rr, 12; lags=2, response_vars=[1, 2, 3],
                                   varnames=["Output Gap", "Inflation", "Fed Funds", "Commodity Prices"])
            mop   = montiel_olea_pflueger_f(lp_iv; tau=0.10)
            ar_b  = lp_iv_ar_band(lp_iv; conf_level=0.68, n_grid=121, responses=[1, 2])

            hybrid_nk = @model ReadmeHybridNK begin
                @parameters begin
                    β   = 0.99
                    σ   = 1.0
                    h   = 0.75
                    γ_p = 0.65
                    κ   = 0.04
                    φ_π = 1.50
                    φ_y = 0.15
                    ρ_i = 0.82
                    ρ_m = 0.25
                    σ_m = 0.25
                end
                @variables y, π, i, m
                @shocks ε_m ~ Normal(0, σ_m)
                @equations begin
                    :is     => y[t] = (1 / (1 + h)) * 𝔼[y[t + 1]] + (h / (1 + h)) * y[t - 1] -
                                      ((1 - h) / (σ * (1 + h))) * (i[t - 1] - 𝔼[π[t]])
                    :nkpc   => π[t] = (β / (1 + β * γ_p)) * 𝔼[π[t + 1]] +
                                      (γ_p / (1 + β * γ_p)) * π[t - 1] + (κ / (1 + β * γ_p)) * y[t]
                    :taylor => i[t] = ρ_i * i[t - 1] + (1 - ρ_i) * (φ_π * π[t] + φ_y * y[t]) + m[t]
                    :mon    => m[t] = ρ_m * m[t - 1] + ε_m[t]
                end
                @steady_state begin
                    y = 0.0
                    π = 0.0
                    i = 0.0
                    m = 0.0
                end
            end

            obs_us = @observe ReadmeUSMonetaryObs begin
                ygap[t] ~ y[t]
                infl[t] ~ 4.0 * π[t]
                ffr[t]  ~ 4.0 * i[t]
            end

            bounds_pr = @priors begin
                h   ~ BetaMS(0.75, 0.10)
                γ_p ~ BetaMS(0.65, 0.15)
                κ   ~ GammaMS(0.04, 0.03)
                ρ_i ~ BetaMS(0.80, 0.08)
                ρ_m ~ BetaMS(0.30, 0.15)
                σ_m ~ GammaMS(0.25, 0.12)
            end

            ir_emp   = irf(lp_iv)
            data_us  = TimeSeriesData(Y_us[:, 1:3]; varnames=["ygap", "infl", "ffr"])
            prob_irf = EstimationProblem(
                hybrid_nk, obs_us, data_us;
                priors=bounds_pr, moments=ir_emp,
                theta0=[0.75, 0.65, 0.03, 0.82, 0.25, 0.25])
            fit_d = estimate(prob_irf, IRFMatching(; horizon=13, weighting=:two_step,
                                                   optimizer=:lbfgs, max_iter=400))

            ir_mod  = irf(fit_d.solution, 13)
            dsge_us = hcat(ir_mod.values[:, 1, 1], 4.0 .* ir_mod.values[:, 2, 1], 4.0 .* ir_mod.values[:, 3, 1])
            ir_comp = ImpulseResponse{Float64}(
                cat(ir_emp.values, dsge_us; dims=3),
                cat(ir_emp.ci_lower, dsge_us; dims=3),
                cat(ir_emp.ci_upper, dsge_us; dims=3),
                13, ["Output Gap", "Inflation", "Fed Funds"],
                ["Empirical LP-IV (Romer–Romer)", "Fitted Hybrid NK DSGE"], :analytical)

            txt = sprint(io -> (report(io, lp_iv); report(io, mop); report(io, fit_d); report(io, ir_comp)))
            (fit_d, txt, plot_result(ar_b), plot_result(fit_d), plot_result(ir_comp))
        end

        @test isempty(warns3)
        @test p_ar isa PlotOutput && p_par isa PlotOutput && p_cmp isa PlotOutput
        @test fit_dsge.converged
        @test nobs(fit_dsge) == 156
        @test isfinite(fit_dsge.J_stat) && fit_dsge.J_stat > 0.0
        @test isfinite(fit_dsge.J_pvalue) && 0.0 < fit_dsge.J_pvalue < 1.0
        @test all(s -> isfinite(s) && s > 0.0, stderror(fit_dsge))

        # E1 & E2 guarantees in live output and README block
        blk3 = text_blocks[3]
        @test occursin("13 (h = 0..12)", out3) && occursin("13 (h = 0..12)", blk3)
        @test occursin("h=0", out3) && occursin("h=12", out3) && !occursin("h=13", out3)
        @test occursin("h=0", blk3) && occursin("h=12", blk3) && !occursin("h=13", blk3)
        @test occursin("\"x\":0", p_ar.html) && occursin("\"x\":12", p_ar.html)

        # Deterministic zero-width DSGE IRF panel must carry zero significance stars
        dsge_panel = split(split(out3, "Shock: Fitted Hybrid NK DSGE")[2], "* CI excludes zero")[1]
        @test !occursin("*", dsge_panel)

        # Numerical parity against README Example 3 text block
        @test _parse_row_floats(out3, "Effective F")[1] ≈ _parse_row_floats(blk3, "Effective F")[1] atol=1e-2
        @test _parse_row_floats(out3, "J-statistic")[1] ≈ _parse_row_floats(blk3, "J-statistic")[1] atol=5e-2
        @test _parse_row_floats(out3, "J p-value")[1] ≈ _parse_row_floats(blk3, "J p-value")[1] atol=5e-3
        for pname in ("  h ", "  γ_p ", "  κ ", "  ρ_i ", "  ρ_m ", "  σ_m ")
            lv = _parse_row_floats(out3, pname)
            dv = _parse_row_floats(blk3, pname)
            @test length(lv) >= 2 && length(dv) >= 2
            @test lv[1] ≈ dv[1] atol=5e-3
            @test lv[2] ≈ dv[2] atol=5e-3
        end
    end
end
