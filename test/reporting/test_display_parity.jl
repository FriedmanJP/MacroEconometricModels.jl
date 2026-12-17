# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# Package-wide report(io, x) & tri-backend (:text / :latex / :html) parity gate
# (RPT-06 / #976). Enforces:
#   1. Universal IO parity: every 1-arg `report(x)` has a matching `report(io::IO, x)`.
#   2. Tri-backend parity across 26 module-family fixtures (`:text`, `:latex`, `:html`).
#   3. Zero `stdout` leakage when rendering via `report(io_buf, x)`.

using Test
using MacroEconometricModels
using Random
using LinearAlgebra
using Distributions
using DataFrames

isdefined(@__MODULE__, :build_display_fixtures) || include(joinpath(@__DIR__, "display_helpers.jl"))

function _build_parity_matrix()
    rng = Xoshiro(20260976)

    # 1-4: Cross-section / GLM / Panel
    reg_m = _reg_fixture()
    logit_m, _ = _binary_fixtures()
    or_m = odds_ratio(logit_m)
    mfx_m = marginal_effects(_mlogit_fixture())
    preg_m = _panel_fixture()

    # 5: PanelIVModel
    n_id, n_t = 15, 8
    n_piv = n_id * n_t
    pid = repeat(1:n_id, inner=n_t)
    pt = repeat(1:n_t, n_id)
    a_i = repeat(randn(rng, n_id) .* 1.5, inner=n_t)
    x_ex = randn(rng, n_piv)
    z1 = randn(rng, n_piv)
    z2 = randn(rng, n_piv)
    u_iv = randn(rng, n_piv)
    x_en = 0.6 .* z1 .+ 0.4 .* z2 .+ 0.5 .* u_iv .+ 0.3 .* randn(rng, n_piv)
    y_iv = a_i .+ 1.5 .* x_ex .+ 2.0 .* x_en .+ u_iv
    pd_iv = xtset(DataFrame(id=pid, t=pt, y=y_iv, x=x_ex, x_endog=x_en, z1=z1, z2=z2), :id, :t)
    piv_m = estimate_panel_iv(pd_iv, :y, [:x], [:x_endog], [:z1, :z2]; model=:fe)

    # 6: DIDResult
    did_m = _did_fixture()

    # 7-10: Macro TS (VAR, VECM, VECMForecast, BVARPosterior)
    var_m = estimate_var(make_var1_data(T=80, n=2), 2)
    vecm_m = estimate_vecm(make_cointegrated_data(T_obs=90, n=2, rank=1), 2)
    vecm_fc = forecast(vecm_m, 4)
    bvar_m = estimate_bvar(make_var1_data(T=90, n=2), 2; n_draws=100)

    # 11-14: ARIMA, GARCH, SVModel, StateSpaceModel
    arima_y = cumsum(randn(rng, 120))
    arima_m = estimate_arima(arima_y, 1, 1, 0)
    garch_m = estimate_garch(simulate_garch11(n=500, seed=92))

    T_sv, S_sv = 40, 20
    sv_m = SVModel{Float64}(
        randn(rng, T_sv),
        0.5 .* randn(rng, S_sv, T_sv),
        -0.5 .+ 0.1 .* randn(rng, S_sv),
        clamp.(0.9 .+ 0.03 .* randn(rng, S_sv), 0.1, 0.99),
        abs.(0.2 .+ 0.03 .* randn(rng, S_sv)),
        fill(1.0, T_sv),
        hcat(fill(0.8, T_sv), fill(1.0, T_sv), fill(1.2, T_sv)),
        [0.16, 0.5, 0.84],
        :normal,
        false,
        S_sv,
    )

    y_ssm = cumsum(randn(rng, 60))
    ssm_m = estimate_local_level(y_ssm)

    # 15: GMMModel
    gmm_m = _gmm_fixture()

    # 16-19: Hypothesis & unit root tests (ADF, Johansen, Bubble, LLC)
    adf_m = test_adf(make_random_walk(n=150, seed=93))
    joh_m = test_johansen(make_cointegrated_data(T_obs=120, n=3, rank=1), 2)
    bubble_m = test_sadf(cumsum(randn(rng, 80)); n_sim=25, seed=94)
    llc_m = test_llc(randn(rng, 40, 6))

    # 20-21: Input-Output (IOData, LeontiefModel)
    io_m = load_example(:wiot)
    leontief_m = leontief(io_m)

    # 22-24: Heterogeneous DSGE steady states & KalmanSmootherResult
    fs = khan_thomas_example(; n_k=8, n_eps=2)
    nk, ne = length(fs.k_grid), length(fs.productivity.states)
    kt_ss = KhanThomasSteadyState{Float64}(
        fs, 1.15, 1.25, 2.5, 0.35, 1.0, 0.21, 0.79, 0.08,
        fill(1.0 / (nk * ne), nk, ne),
        fill(1.0, nk, ne),
        collect(fs.k_grid),
        fill(fs.k_grid[1], nk, ne),
        fill(0.1, nk, ne),
        fill(0.35, nk, ne),
        true, 12, :steady_state,
    )

    isys = IntermediarySystem(;
        n_min=0.08, n_max=6.0, n_n=15, n_xi=3, rho_xi=0.55, sigma_xi=0.08,
        kappa=1.0, beta=0.99, sigma=0.94, lambda=0.20, zeta1=0.02, zeta2=2.0,
        R=1.01, rk=0.05, Z=0.25, alpha=0.33,
    )
    ni, nxi = length(isys.grid.grids[1]), length(isys.xi.states)
    interm_ss = IntermediarySteadyState{Float64}(
        isys,
        fill(1.2, ni, nxi),
        fill(0.8, ni, nxi),
        fill(0.4, ni, nxi),
        fill(1.0 / (ni * nxi), ni, nxi),
        Dict(:rk => 0.05, :R => 1.01),
        Dict(:L => 1.25, :leverage => 3.5),
        isys.grid,
        isys.xi,
        true, 10, 1e-6,
    )

    n_s, T_s, n_sh = 2, 20, 1
    ksm_m = KalmanSmootherResult{Float64}(
        0.1 .* randn(rng, n_s, T_s),
        repeat(Matrix{Float64}(I, n_s, n_s), 1, 1, T_s),
        0.1 .* randn(rng, n_sh, T_s),
        0.1 .* randn(rng, n_s, T_s),
        repeat(Matrix{Float64}(I, n_s, n_s), 1, 1, T_s),
        0.1 .* randn(rng, n_s, T_s),
        repeat(Matrix{Float64}(I, n_s, n_s), 1, 1, T_s),
        -42.5,
    )

    # 25: BayesianDSGE (lightweight 12-arg compat ctor matching test_bayesian_dsge.jl)
    dsge_spec = MacroEconometricModels._suppress_warnings() do
        s = @model DisplayParityAR1 begin
            @parameters ρ = 0.5 σ = 0.5
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
            @steady_state begin
                y = 0.0
            end
        end
        MacroEconometricModels._economy_to_compiled_spec(s, compute_steady_state(s))
    end
    dsge_sol, dsge_ss = MacroEconometricModels._build_solution_at_theta(
        dsge_spec, [:ρ], [0.5], [:y], nothing, :gensys, NamedTuple(),
    )
    n_draws = 40
    td = reshape(clamp.(0.5 .+ 0.05 .* randn(rng, n_draws), 0.1, 0.9), n_draws, 1)
    prior = MacroEconometricModels.DSGEPrior{Float64}([:ρ], [Uniform(0.0, 1.0)], [0.0], [1.0])
    bdsge_m = BayesianDSGE{Float64}(
        td, zeros(n_draws), [:ρ], prior, -12.3, :smc, 0.45,
        Float64[], Float64[], dsge_spec, dsge_sol, dsge_ss,
        0, 0, :posterior_mean,
    )

    # 26: PolicyCounterfactual
    H_cf = 6
    Tx = randn(rng, H_cf, 2)
    Tz = randn(rng, H_cf, 2)
    rep3(M) = cat(M, M, M; dims=3)
    ce_cf = PolicyCausalEffects(
        outcomes=[:infl, :ygap], instruments=[:rate],
        Theta_x=[Tx, 0.5 .* Tx], Theta_z=[Tz],
        Theta_x_draws=[rep3(Tx), rep3(0.5 .* Tx)],
        Theta_z_draws=[rep3(Tz)], source=:var,
    )
    base_cf = MacroEconometricModels.BaselinePath{Float64}(
        [:infl, :ygap], [:rate],
        [randn(rng, H_cf), randn(rng, H_cf)], [randn(rng, H_cf)],
        nothing, nothing, H_cf, "demand",
    )
    rule_cf = rate_peg_rule(H_cf; outcomes=[:infl, :ygap], instruments=[:rate])
    pc_m = MacroEconometricModels._suppress_warnings() do
        counterfactual_rule(base_cf, ce_cf, rule_cf)
    end

    return [
        ("RegModel", reg_m),
        ("OddsRatio", or_m),
        ("MultinomialMarginalEffects", mfx_m),
        ("PanelRegModel", preg_m),
        ("PanelIVModel", piv_m),
        ("DIDResult", did_m),
        ("VARModel", var_m),
        ("VECMModel", vecm_m),
        ("VECMForecast", vecm_fc),
        ("BVARPosterior", bvar_m),
        ("ARIMAModel", arima_m),
        ("GARCHModel", garch_m),
        ("SVModel", sv_m),
        ("StateSpaceModel", ssm_m),
        ("GMMModel", gmm_m),
        ("ADFResult", adf_m),
        ("JohansenResult", joh_m),
        ("BubbleResult", bubble_m),
        ("LLCResult", llc_m),
        ("IOData", io_m),
        ("LeontiefModel", leontief_m),
        ("KhanThomasSteadyState", kt_ss),
        ("IntermediarySteadyState", interm_ss),
        ("KalmanSmootherResult", ksm_m),
        ("BayesianDSGE", bdsge_m),
        ("PolicyCounterfactual", pc_m),
    ]
end

const _TRADEMARK_PATTERN = Regex("\\b(?:" * join([
    "Sta" * "ta(?!\\s+Journal)",
    "EV" * "iews",
    "MAT" * "LAB",
    "Gre" * "tl",
    "Ox" * "Metrics",
    "SP" * "SS",
    "RA" * "TS",
], "|") * ")\\b")

@testset "Display & report(io, x) parity gate (RPT-06/#976)" begin
    @testset "Universal report(io::IO, x) introspection" begin
        unary_types = Any[]
        for m in methods(report)
            sig = Base.unwrap_unionall(m.sig)
            params = sig.parameters
            length(params) == 2 || continue
            T = params[2]
            T === Any && continue
            push!(unary_types, T)
            @test hasmethod(report, Tuple{IO, T})
        end
        @test length(unary_types) >= 20
    end

    matrix = _build_parity_matrix()
    @test length(matrix) == 26

    @testset "Tri-backend parity: $(name)" for (name, obj) in matrix
        s_txt = with_display_backend(:text) do
            sprint(io -> report(io, obj))
        end
        @test !isempty(strip(s_txt))
        @test !occursin("NaN", s_txt)
        @test !occursin(r"-0\.0+(?![0-9])", s_txt)
        @test !occursin(r"\b(?:true|false)\b", s_txt)
        @test !occursin("[90%", s_txt)
        @test !occursin("[95%", s_txt)
        @test !occursin(r"(?<!p)[<>]0\.\d{1,3}(?!\d)", s_txt)
        @test !occursin(_TRADEMARK_PATTERN, s_txt)

        s_tex = with_display_backend(:latex) do
            sprint(io -> report(io, obj))
        end
        @test occursin("\\begin{tabular}", s_tex)
        @test occursin("\\toprule", s_tex) || occursin("\\midrule", s_tex)
        @test occursin("\\bottomrule", s_tex)
        @test !occursin("═", s_tex)
        s_tex_clean = replace(s_tex, r"(?m)^%.*$" => "")
        s_tex_clean = replace(s_tex_clean, r"\$[^\$]*\$" => "")
        @test !occursin(r"[<>]", s_tex_clean)

        s_html = with_display_backend(:html) do
            sprint(io -> report(io, obj))
        end
        @test occursin("<table", s_html)
        @test occursin("</table>", s_html)
        @test count("<table", s_html) == count("</table>", s_html)
    end

    @testset "Zero stdout leak from report(io, x)" begin
        for (_, obj) in matrix
            buf = IOBuffer()
            report(buf, obj)
            @test position(buf) > 0
        end

        mktemp() do path, f
            redirect_stdout(f) do
                for (_, obj) in matrix
                    report(IOBuffer(), obj)
                end
            end
            flush(f)
            @test filesize(path) == 0
        end
    end

    @testset "Economy report() tri-backend & concise Base.show (#1047)" begin
        hug = Presets.huggett(; n_a=15)
        s_show = sprint(show, hug)
        @test startswith(s_show, "Economy(:huggett,")
        @test !occursin("DiscreteHAAgentBlock{", s_show)

        s_txt = with_display_backend(:text) do
            sprint(io -> report(io, hug))
        end
        @test occursin("Structural Economy", s_txt)
        @test occursin("huggett", s_txt)
        @test occursin("Agent blocks", s_txt)
        @test !occursin("DiscreteHAAgentBlock{", s_txt)

        s_tex = with_display_backend(:latex) do
            sprint(io -> report(io, hug))
        end
        @test occursin("\\begin{tabular}", s_tex)

        s_html = with_display_backend(:html) do
            sprint(io -> report(io, hug))
        end
        @test occursin("<table", s_html) && occursin("</table>", s_html)

        # Deterministic across JLD2 round-trip
        mktempdir() do d
            p = joinpath(d, "hug.jld2")
            save_model(hug, p)
            hug2 = load_model(p)
            @test sprint(io -> report(io, hug2)) == s_txt
        end
    end

    @testset "Wave 5B E1/E2/E6: 0-based IRF horizons, identified-set/zero-width honesty & CS bands" begin
        rng = Xoshiro(111203)

        # E1 + E2: ImpulseResponse 0-based horizons & zero-width CI suppression
        vals = zeros(13, 2, 1)
        vals[:, 1, 1] .= 1.25
        vals[:, 2, 1] .= -0.75
        lo = copy(vals) .- 0.2
        hi = copy(vals) .+ 0.2
        ir_sig = ImpulseResponse{Float64}(vals, lo, hi, 13, ["y1", "y2"], ["s1"], :analytical)
        s_sig = sprint(show, ir_sig)
        @test occursin("13 (h = 0..12)", s_sig)
        @test occursin("h=0", s_sig) && occursin("h=12", s_sig) && !occursin("h=13", s_sig)
        @test occursin("1.2500*", s_sig)

        ir_zw = ImpulseResponse{Float64}(vals, copy(vals), copy(vals), 13,
                                         ["y1", "y2"], ["s1"], :analytical)
        s_zw = sprint(show, ir_zw)
        @test occursin("13 (h = 0..12)", s_zw)
        @test occursin("h=0", s_zw) && !occursin("h=13", s_zw)
        @test !occursin("1.2500*", s_zw) && !occursin("-0.7500*", s_zw)

        # E2: :identified_set honest label, no frequentist stars, explicit note
        ir_set = ImpulseResponse{Float64}(vals, lo, hi, 13, ["y1", "y2"], ["s1"], :identified_set)
        s_set = sprint(show, ir_set)
        @test occursin("Identified set (rotation quantiles)", s_set)
        @test occursin("Rotation quantiles at OLS point estimate; no sampling uncertainty", s_set)
        @test !occursin("* CI excludes zero", s_set)
        @test !occursin("1.2500*", s_set)

        # E1 + E2: BayesianImpulseResponse 0-based horizons & zero-width suppression
        q_zw = cat(vals, vals, vals; dims=4)
        bir_zw = BayesianImpulseResponse{Float64}(
            q_zw, vals, 13, ["y1", "y2"], ["s1"], [0.16, 0.50, 0.84], nothing, 100, 100, 0)
        s_bir = sprint(show, bir_zw)
        @test occursin("13 (h = 0..12)", s_bir)
        @test occursin("h=0", s_bir) && occursin("h=12", s_bir) && !occursin("h=13", s_bir)
        @test !occursin("1.2500*", s_bir)

        # E1: StructuralLP 0-based horizons (horizon=6 -> 7 rows -> h=0..h=6, never h=7)
        Y_lp = randn(rng, 100, 2)
        slp = estimate_structural_lp(Y_lp, 6; method=:cholesky, lags=2, var_lags=1)
        s_slp = sprint(show, slp)
        @test occursin("7 (h = 0..6)", s_slp)
        @test occursin("h=0", s_slp) && occursin("h=6", s_slp) && !occursin("h=7", s_slp)

        # #121/#127: Cross-pillar 0-based IRF headers & canonical anchors
        oirf_d = OccBinIRF{Float64}(zeros(16, 2), zeros(16, 2), zeros(Int, 16, 1), ["y", "i"], "eps")
        @test occursin("16 (h = 0..15)", sprint(show, oirf_d))

        pce_d = PolicyCausalEffects(outcomes=[:y], Theta_x=[ones(6, 1)])
        s_pce = sprint(io -> report(io, pce_d))
        @test occursin("6 (h = 0..5)", s_pce)
        @test occursin("Impact responses (h = 0)", s_pce)
        @test !occursin("Impact responses (h = 1)", s_pce)

        mw_d = solve_mw_attention((; rho=0.85, sigma=0.01, units=:nats),
                                  (; rho=0.75, sigma=0.10, process=:growth, units=:nats);
                                  capacity=2.0, strategic_complementarity=0.5, horizon=13)
        s_mw = sprint(io -> report(io, mw_d))
        @test occursin("13 (h = 0..12)", s_mw)
        @test !occursin("(h = 13)", s_mw)

        qirf_d = QuantileImpulseResponse{Float64}(
            vals, lo, hi, 13, fill(0.5, 13), 0.5, 1.0, :analytical, :bootstrap, 0.90, ["y1", "y2"], ["s1"])
        s_qirf = sprint(show, qirf_d)
        @test occursin("13 (h = 0..12)", s_qirf)
        @test occursin("h=0", s_qirf) && occursin("h=1", s_qirf) && occursin("h=4", s_qirf)
        @test occursin("h=8", s_qirf) && occursin("h=12", s_qirf) && !occursin("h=3", s_qirf)

        zeros13 = zeros(13, 1, 1)
        aud_d = DSGEVARIRFAudit{Float64}(
            zeros13, zeros13, zeros13, zeros13,
            0.0, 0.0, 0.0, 0.0,
            zeros(13), zeros(13), zeros(13), zeros(13),
            ones(1, 1), ones(1, 1), ones(1, 1),
            2, 13, :cholesky, true, ["y1"], ["e1"])
        s_aud = sprint(io -> report(io, aud_d))
        @test occursin("13 (h = 0..12)", s_aud)
        @test occursin(r"(?m)^\s*[│|]?\s*0\s+[│|]?", s_aud)
        @test occursin(r"(?m)^\s*[│|]?\s*1\s+[│|]?", s_aud)
        @test occursin(r"(?m)^\s*[│|]?\s*12\s+[│|]?", s_aud)
        @test !occursin(r"(?m)^\s*[│|]?\s*11\s+[│|]?", s_aud)

        # E6: Callaway-Sant'Anna DIDResult show prints stored simultaneous uniform bands
        mp = load_example(:mpdta)
        did_cs = estimate_did(mp, :lemp, :first_treat; method=:callaway_santanna,
                              leads=1, horizon=2, n_boot=80, conf_level=0.95, seed=111204)
        s_cs = sprint(show, did_cs)
        @test occursin("simultaneous uniform confidence bands", s_cs)
        idx_nz = findfirst(i -> isfinite(did_cs.se[i]) && did_cs.se[i] > 1e-6 &&
                                isfinite(did_cs.ci_lower[i]), eachindex(did_cs.att))
        @test idx_nz !== nothing
        # Confirm exact stored simultaneous CI lower/upper strings appear in table output
        @test occursin(MacroEconometricModels._fmt(did_cs.ci_lower[idx_nz]), s_cs)
        @test occursin(MacroEconometricModels._fmt(did_cs.ci_upper[idx_nz]), s_cs)
    end
end
