# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, Random, Distributions, LinearAlgebra, MacroEconometricModels
isdefined(@__MODULE__, :check_plot) || include(joinpath(@__DIR__, "plot_test_helpers.jl"))

const MEM = MacroEconometricModels
const _MEM = MacroEconometricModels

function _sd_first_data(html::AbstractString)
    for (nm, lit) in extract_json_blocks(html)
        nm == "data" && return assert_strict_json(lit)
    end
    return Any[]
end
_sd_first_data_len(html::AbstractString) = length(_sd_first_data(html))

function _sd_extract_fan_block(html::AbstractString)
    anchor = "const fan ="
    r = findfirst(anchor, html)
    r === nothing && return nothing
    j = nextind(html, last(r))
    while j <= lastindex(html) && isspace(html[j]); j = nextind(html, j); end
    k = _tj_balance(html, j)
    k == 0 ? nothing : String(html[j:k])
end

# Directly-constructed DSGE fixtures.
function _laneD_spec(varnames::Vector{Symbol}, ss::Vector{Float64})
    n = length(varnames)
    eqs = Expr[:($(v)[t] = $(v)[t]) for v in varnames]
    _MEM._CompiledSpec{Float64}(varnames, [:e], Symbol[], Dict{Symbol,Float64}(),
        eqs, Function[identity for _ in 1:n], 0, Int[], ss)
end

function _laneD_pf(; nvar=2, nanpath=false)
    varnames = [Symbol("v$i") for i in 1:nvar]
    ss = Float64.(1:nvar)
    spec = _laneD_spec(varnames, ss)
    path = zeros(4, nvar)
    for j in 1:nvar, t in 1:4
        path[t, j] = ss[j] + 0.1 * sin(t + j)
    end
    nanpath && (path[2, 1] = NaN)
    _MEM.PerfectForesightPath(path, path .- ss', true, 7, spec)
end

function _laneD_ks(; ns=2, Tn=6, nancov=false)
    states = randn(Xoshiro(7), ns, Tn)
    covs = zeros(ns, ns, Tn)
    for t in 1:Tn
        covs[:, :, t] = Matrix(0.5I, ns, ns)
    end
    nancov && (states[1, 2] = NaN)
    _MEM.KalmanSmootherResult(states, covs, randn(Xoshiro(8), ns, Tn),
        states, covs, states, covs, -123.0)
end

# DSGEEstimation needs a real solution object for its Union-typed field.
function _laneD_est(; hostile=false)
    econ = @model PlotLaneDAR1 begin
        @parameters rho = 0.5
        @variables y
        @shocks eps
        @equations begin
            y[t] = rho * y[t-1] + eps[t]
        end
    end
    sol = solve(econ)
    names = hostile ? [Symbol(HOSTILE_NAME), :beta] : [:rho, :beta]
    _MEM.DSGEEstimation{Float64}([0.5, 0.9], [0.01 0.0; 0.0 0.02], names,
        :euler_gmm, 3.2, 0.35, sol, true, sol.spec)
end

@testset "Plotting — Structural DSGE, MCMC & Bayesian Diagnostics" begin
    @testset "PLT-26 MCMC — BVARPosterior" begin
        rng = Xoshiro(2601)
        post = estimate_bvar(randn(rng, 120, 2), 2; n_draws=80)

        for v in (:trace, :density, :running, :acf)
            p = plot_result(post; view=v)
            check_plot(p)
            assert_all_json_valid(p)
        end

        # thin honored: thin=2 halves the plotted trace points (C4 live kwarg)
        n = post.n_draws
        p1 = plot_result(post; view=:trace, params=[1])
        p2 = plot_result(post; view=:trace, params=[1], thin=2)
        @test _sd_first_data_len(p1.html) == length(1:1:n)
        @test _sd_first_data_len(p2.html) == length(1:2:n)
        @test _sd_first_data_len(p2.html) < _sd_first_data_len(p1.html)

        # Selection by Int and by String resolve to the same coefficient panel
        labels = MEM._bvar_param_labels(post)
        pI = plot_result(post; view=:trace, params=[2])
        pS = plot_result(post; view=:trace, params=[labels[2]])
        @test panel_titles(pI.html) == panel_titles(pS.html)

        # Bad selectors → ArgumentError (C3)
        @test_throws ArgumentError plot_result(post; view=:trace, params=[999])
        @test_throws ArgumentError plot_result(post; view=:trace, params=["nope"])
        @test_throws ArgumentError plot_result(post; view=:nope)

        # A hostile coefficient label round-trips into valid HTML (A8)
        posth = MEM.BVARPosterior{Float64}(post.B_draws, post.Sigma_draws,
                    post.n_draws, post.p, post.n, post.data, post.prior,
                    post.sampler, [HOSTILE_NAME, "y2"])
        ph = plot_result(posth; view=:trace, params=[1])
        assert_escapes(ph)

        # A draw with NaN → null (no bare NaN in a data literal)
        B2 = copy(post.B_draws); B2[3, 1, 1] = NaN
        postn = MEM.BVARPosterior{Float64}(B2, post.Sigma_draws, post.n_draws,
                    post.p, post.n, post.data, post.prior, post.sampler, post.varnames)
        pnan = plot_result(postn; view=:trace, params=[1])
        assert_nan_becomes_null(pnan)
    end

    @testset "PLT-26 MCMC — BayesianDSGE" begin
        rng = Xoshiro(2602)
        # Cheap valid (spec, sol, ss) from a 1-param AR(1); attach a 2-parameter
        # draws matrix + prior so the fixture exercises multi-parameter selection.
        econ = MEM.@model PlotLaneBAR1 begin
            @parameters rho = 0.5 sig = 0.5
            @variables y
            @shocks eps
            @equations begin
                y[t] = rho * y[t-1] + sig * eps[t]
            end
            @steady_state begin
                y = 0.0
            end
        end
        spec = MEM._economy_to_compiled_spec(econ, MEM.compute_steady_state(econ))
        sol, ss = MEM._build_solution_at_theta(spec, [:rho], [0.5], [:y],
                                               nothing, :gensys, NamedTuple())
        N = 60
        td = hcat(0.4 .+ 0.1 .* randn(rng, N), 0.5 .+ 0.1 .* randn(rng, N))
        prior = MEM.DSGEPrior{Float64}([:rho, :sig],
                    Distribution[Normal(0.5, 0.2), Normal(0.5, 0.2)],
                    [0.0, 0.0], [1.0, 1.0])
        bd = MEM.BayesianDSGE{Float64}(td, zeros(N), [:rho, :sig], prior, 0.0,
                    :rwmh, 0.5, Float64[], Float64[], spec, sol, ss, 0, 0, :posterior_mean)

        for v in (:trace, :density, :running, :acf)
            p = plot_result(bd; view=v)
            check_plot(p)
            assert_all_json_valid(p)
        end
        @test_throws ArgumentError plot_result(bd; view=:bogus)

        # params=:rho vs "rho" vs 1 select the SAME single parameter panel
        pSym = plot_result(bd; view=:trace, params=:rho)
        pStr = plot_result(bd; view=:trace, params="rho")
        pInt = plot_result(bd; view=:trace, params=1)
        @test panel_titles(pSym.html) == panel_titles(pStr.html) == panel_titles(pInt.html)
        @test length(panel_titles(pSym.html)) == 1

        # :density draws the prior overlay + a posterior-mean vertical line (axis:"x")
        pden = plot_result(bd; view=:density, params=:rho)
        @test "Prior" in series_names(pden.html)
        @test "Posterior" in series_names(pden.html)
        @test occursin("\"axis\":\"x\"", pden.html)

        # NaN draw → null on a BayesianDSGE trace too
        td2 = copy(td); td2[3, 1] = NaN
        bdn = MEM.BayesianDSGE{Float64}(td2, zeros(N), [:rho, :sig], prior, 0.0,
                    :rwmh, 0.5, Float64[], Float64[], spec, sol, ss, 0, 0, :posterior_mean)
        assert_nan_becomes_null(plot_result(bdn; view=:trace, params=1))
    end

    @testset "PLT-26 MCMC — MCMCDiagnostics" begin
        d = MEM.MCMCDiagnostics{Float64}([:alpha, :beta, :gamma],
                [1.0, 1.02, 1.005],                 # R-hat: beta > 1.01
                [500.0, 300.0, 800.0],              # ESS bulk: beta < 400
                [450.0, 200.0, 600.0],              # ESS tail: beta < 400
                zeros(3), ones(3), zeros(3), ones(3), 1000, :rwmh)
        p = plot_result(d)
        check_plot(p)
        assert_all_json_valid(p)
        # Three horizontal panels with threshold flags in the alert color
        titles = panel_titles(p.html)
        @test any(t -> occursin("R-hat", t) && occursin("flagged", t), titles)
        @test any(t -> occursin("ESS (bulk)", t), titles)
        @test any(t -> occursin("ESS (tail)", t), titles)
        @test occursin(MEM._PLOT_ALERT, p.html)            # threshold reference line
    end

    # =========================================================================
    # PLT-27 — Prior/posterior & predictive-check plots
    # =========================================================================
    @testset "PLT-27 Bayes static" begin
        rng = Xoshiro(2701)
        # PriorPosteriorOverlap — horizontal bar + threshold line, flagged annotated
        o = MEM.PriorPosteriorOverlap{Float64}([:a, :b, :c],
                [0.30, 0.90, 0.85], [false, true, true], 0.8)
        po = plot_result(o)
        check_plot(po)
        assert_all_json_valid(po)
        @test occursin("flagged", po.html)
        @test occursin("threshold 0.8", po.html)           # _fmt threshold (C9)
        @test occursin(MEM._PLOT_ALERT, po.html)           # alert reference line

        # NaN overlap → null, no bare NaN
        onan = MEM.PriorPosteriorOverlap{Float64}([:a, :b], [NaN, 0.9],
                [false, true], 0.8)
        assert_nan_becomes_null(plot_result(onan))

        # PriorPredictiveResult — one histogram/density panel per statistic
        pp = MEM.PriorPredictiveResult{Float64}(["mean", "var", "ac1"],
                randn(rng, 80, 3), 100, 80, 50)
        ppp = plot_result(pp)
        check_plot(ppp)
        assert_all_json_valid(ppp)
        @test length(panel_titles(ppp.html)) == 3
        @test_throws ArgumentError plot_result(pp; view=:bad)

        # C7 cap: > 12 statistics → cap note in the title
        big = MEM.PriorPredictiveResult{Float64}(
                String["s$(i)" for i in 1:15], randn(rng, 40, 15), 50, 40, 30)
        pbig = plot_result(big)
        @test occursin("showing 12 of 15", pbig.html)

        # PosteriorPredictiveCheck — observed vline (axis:"x") + p-value in title
        ppc = MEM.PosteriorPredictiveCheck{Float64}(["mean", "var"],
                [0.10, 1.20], randn(rng, 80, 2), [0.40, 0.03], 100, 80)
        pc = plot_result(ppc)
        check_plot(pc)
        assert_all_json_valid(pc)
        @test occursin("\"axis\":\"x\"", pc.html)          # observed reference line
        @test occursin("p = 0.4000", pc.html)              # _fmt p-value (C9)
        # NaN p-value renders as "n/a", not a serialized NaN
        ppcn = MEM.PosteriorPredictiveCheck{Float64}(["mean"], [0.1],
                randn(rng, 50, 1), [NaN], 60, 50)
        pcn = plot_result(ppcn)
        check_plot(pcn)
        @test occursin("p = n/a", pcn.html)

        # A statistic name with a quote round-trips (A8)
        pph = MEM.PriorPredictiveResult{Float64}([HOSTILE_NAME, "b"],
                randn(rng, 60, 2), 70, 60, 40)
        assert_escapes(plot_result(pph))

        # IdentificationDiagnostics — log-scaled singular values + tol line + verdict
        idg = MEM.IdentificationDiagnostics{Float64}([:a, :b, :c],
                [0.5, 0.5, 0.5], 2, 3, 10, 5, [1.2, 0.4, 1e-9], 1e-6, zeros(3, 1), false)
        pid = plot_result(idg)
        check_plot(pid)
        assert_all_json_valid(pid)
        @test occursin("UNIDENTIFIED", pid.html)
        @test occursin("rank 2/3", pid.html)
        @test occursin("logx = true", pid.html)            # log scale
        @test occursin(MEM._PLOT_ALERT, pid.html)          # tol reference line

        # PosteriorMode — dot-and-whisker (mode ± 1.96·√diag(inv_hessian))
        pm = MEM.PosteriorMode{Float64}([0.5, 0.3],
                [0.01 0.0; 0.0 0.04], [100.0 0.0; 0.0 25.0],
                -10.0, -8.0, -12.0, [:a, :b], true, 20)
        pmo = plot_result(pm)
        check_plot(pmo)
        assert_all_json_valid(pmo)
        dm = _sd_first_data(pmo.html)
        @test all(o -> o isa AbstractDict && haskey(o, "ci_lo") && haskey(o, "ci_hi"), dm)
        # 68% default Laplace interval half-width for a=0.5, var 0.01 ⇒ z_0.84*0.1
        row_a = first(x for x in dm if x isa AbstractDict && get(x, "name", "") == "a")
        @test isapprox(Float64(row_a["ci_hi"]) - Float64(row_a["effect"]), quantile(Normal(), 0.84) * 0.1; atol=1e-9)
        pmo95 = plot_result(pm; conf_level=0.95)
        dm95 = _sd_first_data(pmo95.html)
        row_a95 = first(x for x in dm95 if x isa AbstractDict && get(x, "name", "") == "a")
        @test isapprox(Float64(row_a95["ci_hi"]) - Float64(row_a95["effect"]), quantile(Normal(), 0.975) * 0.1; atol=1e-9)
    end

    @testset "PLT-28 BayesianDSGESimulation — bands, NaN, escaping" begin
        rng = Xoshiro(2802)
            Tn = 16; nv = 2; nd = 500
            levels = [0.025, 0.05, 0.16, 0.5, 0.84, 0.95, 0.975]   # 3 symmetric pairs
            ap = randn(rng, nd, Tn, nv)
            q = zeros(Tn, nv, length(levels)); pe = zeros(Tn, nv)
            for t in 1:Tn, v in 1:nv
                col = sort(ap[:, t, v])
                for (qi, l) in enumerate(levels); q[t, v, qi] = _MEM._quantile(col, l); end
                pe[t, v] = _MEM._quantile(col, 0.5)
            end
            sim = _MEM.BayesianDSGESimulation{Float64}(q, pe, Tn,
                                                       [HOSTILE_NAME, "b"], levels, ap)
            p = plot_result(sim)
            check_plot(p); assert_all_json_valid(p)
            @test length(panel_titles(p.html)) == 2                   # one panel per variable
            fanlit = _sd_extract_fan_block(p.html)
            @test fanlit !== nothing && count("lo_key", fanlit) == 3   # 3 pairs → 3 bands
            assert_escapes(p)                                          # hostile var name (A8)
            @test_throws ArgumentError plot_result(sim; stat=:bogus)

            # var selection Int + label, and a bad selector throws
            @test length(panel_titles(plot_result(sim; var=1).html)) == 1
            @test length(panel_titles(plot_result(sim; var="b").html)) == 1
            @test_throws ArgumentError plot_result(sim; var="nope")

            # panel cap (C7): max_panels truncates with a visible figure note
            pc = plot_result(sim; max_panels=1)
            @test length(panel_titles(pc.html)) == 1
            @test occursin("Showing 1 of 2 variables", pc.html)

            # draws cap ≤200 with note
            pdr = plot_result(sim; stat=:mean, draws=500)
            check_plot(pdr)
            @test series_count(pdr.html) <= 201
            @test any(t -> occursin("draws", t), panel_titles(pdr.html))

            # NaN quantile → null gap (Rule 4)
            q2 = copy(q); q2[3, 1, 1] = NaN
            sim2 = _MEM.BayesianDSGESimulation{Float64}(q2, pe, Tn, ["a", "b"], levels, ap)
            assert_nan_becomes_null(plot_result(sim2; var=1))
        end

    @testset "PLT-33 DSGE extras" begin

        @testset "PerfectForesightPath levels/deviations + SS ref + var select" begin
            pf = _laneD_pf(nvar=3)
            pl = plot_result(pf; view=:levels)
            check_plot(pl); assert_all_json_valid(pl)
            @test length(panel_titles(pl.html)) == 3            # one panel per variable
            @test occursin("Transition Path (levels)", pl.html)
            @test occursin("\"axis\":\"y\"", pl.html)           # steady-state ref line
            pd = plot_result(pf; view=:deviations)
            check_plot(pd)
            @test occursin("deviations from SS", pd.html)
            # var selection Int + String
            @test length(panel_titles(plot_result(pf; var=1).html)) == 1
            @test length(panel_titles(plot_result(pf; var="v2").html)) == 1
            @test_throws ArgumentError plot_result(pf; var="nope")
            @test_throws ArgumentError plot_result(pf; var=99)
            @test_throws ArgumentError plot_result(pf; view=:bad)
            assert_nan_becomes_null(plot_result(_laneD_pf(nanpath=true); view=:levels))
        end

        @testset "PerfectForesightPath panel cap (C7)" begin
            pf = _laneD_pf(nvar=4)
            p = plot_result(pf; max_panels=2)
            @test length(panel_titles(p.html)) == 2
            @test occursin("Showing 2 of 4 variables", p.html)  # cap note visible
        end

        @testset "KalmanSmoother states + band + required var_labels" begin
            ks = _laneD_ks(ns=2, Tn=6)
            p = plot_result(ks; var_labels=["a", "b"])
            check_plot(p); assert_all_json_valid(p)
            @test length(panel_titles(p.html)) == 2
            @test occursin("Smoothed States", p.html)
            @test occursin("\"lo_key\":\"lo\"", p.html)          # ±1.96 s.e. band
            # observed overlay
            po = plot_result(ks; var_labels=["a", "b"], data=randn(Xoshiro(1), 6, 2))
            @test occursin("Observed", po.html)
            # required + validated kwargs
            @test_throws ArgumentError plot_result(ks)                       # missing var_labels
            @test_throws ArgumentError plot_result(ks; var_labels=["a"])     # wrong length
            @test_throws ArgumentError plot_result(ks; var_labels=["a", "b"], data=randn(Xoshiro(2), 3, 3))
            # var selection
            @test length(panel_titles(plot_result(ks; var_labels=["a", "b"], var="b").html)) == 1
            assert_nan_becomes_null(plot_result(_laneD_ks(nancov=true); var_labels=["a", "b"]))
        end

        @testset "DSGEEstimation parameter coef plot + J-test note" begin
            est = _laneD_est()
            p = plot_result(est)
            check_plot(p); assert_all_json_valid(p)
            @test occursin("Estimated Parameters", p.html)
            @test occursin("J = 3.2", p.html)                    # J-stat rounded (C9)
            @test occursin("p = 0.35", p.html)                   # J p-value
            # hostile param name survives every sink
            assert_escapes(plot_result(_laneD_est(hostile=true)))
        end
        # NOTE: BayesianDSGESimulation is plotted by the bayesfan.jl dispatch (PLT-28);
        # its authoritative test lives in the Lane E file (test_plot_wave2_laneE.jl).

        @testset "DeterminacyMap heatmap (T268)" begin
            nk = @model PlotLaneDNK begin
                @parameters begin
                    β = 0.99
                    σ_c = 1.0
                    κ = 0.3
                    φ_π = 1.5
                    φ_y = 0.5
                    ρ_d = 0.8
                    σ_d = 0.01
                end
                @variables y, π, R, d
                @shocks ε_d
                @equations begin
                    y[t] = y[t+1] - (1 / σ_c) * (R[t] - π[t+1]) + d[t]
                    R[t] = φ_π * π[t] + φ_y * y[t]
                    π[t] = β * π[t+1] + κ * y[t]
                    d[t] = ρ_d * d[t-1] + σ_d * ε_d[t]
                end
            end
            nk = compute_steady_state(nk)

            # 2-D map: both axes labelled, both regions present, fixed colour domain.
            m2 = determinacy_region(nk; params=(:φ_π, :φ_y),
                                    grids=(range(0.0, 2.0; length=6),
                                           range(0.0, 3.0; length=5)))
            p = plot_result(m2)
            check_plot(p); assert_all_json_valid(p)
            @test length(panel_titles(p.html)) == 1
            @test occursin("Determinacy Region", p.html)
            @test occursin("φ_π", p.html) && occursin("φ_y", p.html)
            # Domain is PINNED to [-1, 1] so colours mean the same across maps, rather than
            # rescaling to whatever regions this particular sweep happens to contain.
            @test occursin("[-1.0, 1.0]", p.html)
            @test occursin("determinate", p.html)

            # 1-D map renders as a single row; title override honoured.
            m1 = determinacy_region(nk; params=:φ_π, grids=range(0.0, 3.0; length=9))
            p1 = plot_result(m1; title="Taylor principle")
            check_plot(p1); assert_all_json_valid(p1)
            @test occursin("Taylor principle", p1.html)

            # Failed grid points serialize as JSON null (grey "Missing" cell), never as a
            # fourth region code and never as NaN.
            rbc = @model PlotLaneDRBC begin
                @parameters begin
                    β = 0.99
                    α = 0.36
                    δ = 0.025
                    ρ = 0.95
                    σ = 0.01
                end
                @variables k, c, z
                @shocks ε
                @equations begin
                    z[t] = ρ * z[t-1] + σ * ε[t]
                    k[t] = exp(z[t]) * k[t-1]^α + (1 - δ) * k[t-1] - c[t]
                    1 / c[t] = β * (1 / c[t+1]) * (α * exp(z[t+1]) * k[t]^(α - 1) + 1 - δ)
                end
            end
            rbc = compute_steady_state(rbc)
            mf = determinacy_region(rbc; params=:α, grids=[-0.5, 0.36, 1.5])
            @test any(==(-2), mf.verdict)                        # the premise
            pf = plot_result(mf)
            check_plot(pf); assert_all_json_valid(pf)
            assert_nan_becomes_null(pf)          # failed cell -> JSON null, never a bare NaN
            # and never leaks the internal -2 sentinel into the data literal
            for (_, lit) in extract_json_blocks(pf.html)
                @test !occursin(r"\"v\"\s*:\s*-2", lit)
            end

            # save_path writes a standalone document
            mktempdir() do dir
                f = joinpath(dir, "dm.html")
                plot_result(m2; save_path=f)
                @test startswith(read(f, String), "<!DOCTYPE html>")
            end
        end
    end
end
