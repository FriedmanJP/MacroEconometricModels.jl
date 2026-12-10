# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# Generate native pure-Julia PX light/dark SVG plot pairs for documentation embedding.
# Run with: julia --project=docs docs/generate_plots.jl
#
# Uses bundled datasets (FRED-MD, FRED-QD, Penn World Table, Mroz, WIOT).
# Every asset writes both `<stem>.svg` (:default) and `<stem>_dark.svg` (:dark)
# into docs/src/assets/plots/ with strict failure on any broken plot (DOCS-02 / #1014).

using MacroEconometricModels
using DataFrames
using Distributions
using Random
using LinearAlgebra
using SparseArrays
using Statistics

const MEM = MacroEconometricModels

# Output directory
const PLOT_DIR = joinpath(@__DIR__, "src", "assets", "plots")
mkpath(PLOT_DIR)

const _SVG_LINE_RE = r"^<line x1=\"([^\"]+)\" y1=\"([^\"]+)\" x2=\"([^\"]+)\" y2=\"([^\"]+)\" ([^/>]+)/>$"
const _SVG_RECT_RE = r"^<rect x=\"([^\"]+)\" y=\"([^\"]+)\" width=\"([^\"]+)\" height=\"([^\"]+)\" ([^/>]+)/>$"
const _SVG_CIRC_RE = r"^<circle cx=\"([^\"]+)\" cy=\"([^\"]+)\" r=\"([^\"]+)\" ([^/>]+)/>$"
const _SVG_TEXT_RE = r"^<text x=\"([^\"]+)\" y=\"([^\"]+)\" ([^>]+)>([^<]*)</text>$"
const _SVG_ATTR_RE = r"((?:text-anchor=\"[^\"]+\" )?(?:font-size=\"[^\"]+\" )?(?:font-weight=\"[^\"]+\" )?fill=\"[^\"]+\"(?: fill-opacity=\"[^\"]+\")?(?: stroke=\"[^\"]+\")?(?: stroke-width=\"[^\"]+\")?(?: stroke-dasharray=\"[^\"]+\")?(?: stroke-opacity=\"[^\"]+\")?)"

function _compact_svg(svg::String)::String
    idx = findfirst("?>", svg)
    body = idx === nothing ? svg : svg[(last(idx) + 1):end]

    # Round >=2-decimal floats to 1 decimal place and strip redundant .0
    body = replace(body, r"(\d+\.\d)\d+" => s"\1")
    body = replace(body, r"(\d)\.0(?=[,\" ZMLHVCSQTAa-z\s])" => s"\1")

    # Hoist DejaVu Sans font-family onto root <svg>
    body = replace(body, "<svg xmlns=\"http://www.w3.org/2000/svg\"" =>
        "<svg xmlns=\"http://www.w3.org/2000/svg\" font-family=\"DejaVu Sans\""; count=1)
    body = replace(body, " font-family=\"DejaVu Sans\"" => "")
    body = replace(body, "<svg xmlns=\"http://www.w3.org/2000/svg\"" =>
        "<svg xmlns=\"http://www.w3.org/2000/svg\" font-family=\"DejaVu Sans\""; count=1)

    tokens = [strip(line) for line in split(body, '\n') if !isempty(strip(line))]
    out = String[]
    i = 1
    n = length(tokens)

    while i <= n
        # 1. Runs of axis <line> and non-transformed <text> elements
        j = i
        n_line = 0
        n_text = 0
        while j <= n
            s = tokens[j]
            if occursin(_SVG_LINE_RE, s)
                n_line += 1
                j += 1
            elseif occursin(_SVG_TEXT_RE, s) && !occursin("transform=", s)
                n_text += 1
                j += 1
            else
                break
            end
        end
        if (j - i) >= 4 && (n_line >= 2 || n_text >= 2)
            line_groups = Dict{String,Vector{NTuple{4,String}}}()
            line_order = String[]
            text_groups = Dict{String,Vector{NTuple{3,String}}}()
            text_order = String[]
            for k in i:(j - 1)
                s = tokens[k]
                ml = match(_SVG_LINE_RE, s)
                if ml !== nothing
                    st = String(ml.captures[5])
                    if !haskey(line_groups, st)
                        push!(line_order, st)
                        line_groups[st] = NTuple{4,String}[]
                    end
                    push!(line_groups[st], (String(ml.captures[1]), String(ml.captures[2]),
                                            String(ml.captures[3]), String(ml.captures[4])))
                else
                    mt = match(_SVG_TEXT_RE, s)
                    st = String(mt.captures[3])
                    if !haskey(text_groups, st)
                        push!(text_order, st)
                        text_groups[st] = NTuple{3,String}[]
                    end
                    push!(text_groups[st], (String(mt.captures[1]), String(mt.captures[2]),
                                            String(mt.captures[4])))
                end
            end
            for st in line_order
                segs = line_groups[st]
                if length(segs) == 1
                    x1, y1, x2, y2 = segs[1]
                    push!(out, "<line x1=\"$x1\" y1=\"$y1\" x2=\"$x2\" y2=\"$y2\" $st/>")
                else
                    io = IOBuffer()
                    for (x1, y1, x2, y2) in segs
                        if x1 == x2
                            print(io, "M", x1, ",", y1, "V", y2)
                        elseif y1 == y2
                            print(io, "M", x1, ",", y1, "H", x2)
                        else
                            print(io, "M", x1, ",", y1, "L", x2, ",", y2)
                        end
                    end
                    push!(out, "<path d=\"$(String(take!(io)))\" fill=\"none\" $st/>")
                end
            end
            for st in text_order
                items = text_groups[st]
                if length(items) == 1
                    x, y, c = items[1]
                    push!(out, "<text x=\"$x\" y=\"$y\" $st>$c</text>")
                else
                    io = IOBuffer()
                    print(io, "<g ", st, ">")
                    for (x, y, c) in items
                        print(io, "<text x=\"", x, "\" y=\"", y, "\">", c, "</text>")
                    end
                    print(io, "</g>")
                    push!(out, String(take!(io)))
                end
            end
            i = j
            continue
        end

        # 2. Consecutive runs of non-rounded <rect> (bars/heatmaps)
        mr = match(_SVG_RECT_RE, tokens[i])
        if mr !== nothing && !occursin("rx=", mr.captures[5]) && !occursin("width=\"100%\"", tokens[i])
            j = i
            rect_groups = Dict{String,Vector{NTuple{4,String}}}()
            rect_order = String[]
            while j <= n
                mrj = match(_SVG_RECT_RE, tokens[j])
                if mrj !== nothing && !occursin("rx=", mrj.captures[5]) && !occursin("width=\"100%\"", tokens[j])
                    st = String(mrj.captures[5])
                    if !haskey(rect_groups, st)
                        push!(rect_order, st)
                        rect_groups[st] = NTuple{4,String}[]
                    end
                    push!(rect_groups[st], (String(mrj.captures[1]), String(mrj.captures[2]),
                                            String(mrj.captures[3]), String(mrj.captures[4])))
                    j += 1
                else
                    break
                end
            end
            if (j - i) >= 2
                for st in rect_order
                    items = rect_groups[st]
                    if length(items) == 1
                        x, y, w, h = items[1]
                        push!(out, "<rect x=\"$x\" y=\"$y\" width=\"$w\" height=\"$h\" $st/>")
                    else
                        io = IOBuffer()
                        for (x, y, w, h) in items
                            print(io, "M", x, ",", y, "h", w, "v", h, "h-", w, "Z")
                        end
                        push!(out, "<path d=\"$(String(take!(io)))\" $st/>")
                    end
                end
                i = j
                continue
            end
        end

        # 3. Consecutive runs of <circle> (scatter points)
        mc = match(_SVG_CIRC_RE, tokens[i])
        if mc !== nothing
            j = i
            circ_groups = Dict{String,Vector{NTuple{3,String}}}()
            circ_order = String[]
            while j <= n
                mcj = match(_SVG_CIRC_RE, tokens[j])
                if mcj !== nothing
                    st = String(mcj.captures[4])
                    if !haskey(circ_groups, st)
                        push!(circ_order, st)
                        circ_groups[st] = NTuple{3,String}[]
                    end
                    push!(circ_groups[st], (String(mcj.captures[1]), String(mcj.captures[2]),
                                            String(mcj.captures[3])))
                    j += 1
                else
                    break
                end
            end
            if (j - i) >= 2
                for st in circ_order
                    items = circ_groups[st]
                    io = IOBuffer()
                    print(io, "<g ", st, ">")
                    for (cx, cy, rv) in items
                        print(io, "<circle cx=\"", cx, "\" cy=\"", cy, "\" r=\"", rv, "\"/>")
                    end
                    print(io, "</g>")
                    push!(out, String(take!(io)))
                end
                i = j
                continue
            end
        end

        push!(out, String(tokens[i]))
        i += 1
    end

    joined = join(out)

    # 4. Extract repeated presentation-attribute bundles into compact <style> classes
    counts = Dict{String,Int}()
    for m in eachmatch(_SVG_ATTR_RE, joined)
        s = strip(m.captures[1])
        length(s) >= 18 || continue
        counts[s] = get(counts, s, 0) + 1
    end
    ranked = sort([kv for kv in counts if kv.second >= 3]; by = kv -> -(kv.second * length(kv.first)))
    top_attrs = [kv.first for kv in ranked[1:min(24, length(ranked))]]
    # Replace longest attribute bundles first so shorter bundles never shadow longer ones
    sort!(top_attrs; by = length, rev = true)
    rules = String[]
    for (k, attr_str) in enumerate(top_attrs)
        cls = "c$(k - 1)"
        props = String[]
        for pm in eachmatch(r"([a-z-]+)=\"([^\"]+)\"", attr_str)
            key, val = pm.captures[1], pm.captures[2]
            push!(props, key == "font-size" ? "$key:$(val)px" : "$key:$val")
        end
        push!(rules, ".$cls{$(join(props, ';'))}")
        pat = Regex("(?<= )" * replace(attr_str, r"([.+*?^$()\[\]{}|\\])" => s"\\\1") * "(?=[ />])")
        joined = replace(joined, pat => "class=\"$cls\"")
    end
    if !isempty(rules)
        style_tag = "<style>" * join(rules) * "</style>"
        joined = replace(joined, r"(<svg[^>]*>)" => SubstitutionString("\\1" * style_tag); count=1)
    end
    return joined
end

function save_svg(name::AbstractString, p::PlotOutput)
    stem = replace(String(name), r"\.(?:html|svg)$" => "")
    light_path = joinpath(PLOT_DIR, stem * ".svg")
    dark_path  = joinpath(PLOT_DIR, stem * "_dark.svg")
    save_plot(p, light_path; theme=:default)
    save_plot(p, dark_path; theme=:dark)
    write(light_path, _compact_svg(read(light_path, String)))
    write(dark_path,  _compact_svg(read(dark_path, String)))
    println("  ✓ $(stem).svg (+ _dark.svg)")
end

# Strict wrapper preserving do-block call sites — never silently skips failures.
function strict_save(thunk, name::AbstractString)
    save_svg(name, thunk())
end
const save = save_svg
const try_save = strict_save

function _clean_rows(M::Matrix)
    mask = [all(isfinite, M[i,:]) for i in 1:size(M,1)]
    M[mask, :]
end

function main()
    println("Generating documentation plots...")

    # -------------------------------------------------------------------
    # Load real datasets (fallback to synthetic if unavailable)
    # -------------------------------------------------------------------
    use_real = true
    fred_md = nothing; fred_qd = nothing; pwt = nothing
    try
        fred_md = load_example(:fred_md)
        fred_qd = load_example(:fred_qd)
        pwt     = load_example(:pwt)
        println("  ✓ FRED-MD: $(nobs(fred_md)) × $(nvars(fred_md))")
        println("  ✓ FRED-QD: $(nobs(fred_qd)) × $(nvars(fred_qd))")
        println("  ✓ PWT: $(ngroups(pwt)) countries")
    catch e
        @warn "Dataset loading failed, using synthetic data" exception=e
        use_real = false
    end

    # -------------------------------------------------------------------
    # Prepare shared data
    # -------------------------------------------------------------------
    if use_real
        # Subset to Great Moderation (1987:01–2007:12) for cleaner macro data
        gm_start = (1987 - 1959) * 12 + 1  # row 337
        gm_end   = min((2007 - 1959) * 12 + 12, nobs(fred_md))  # row 588
        fred_gm = TimeSeriesData(fred_md.data[gm_start:gm_end, :];
                     varnames=fred_md.varnames, frequency=fred_md.frequency,
                     tcode=fred_md.tcode)
        println("  ✓ Great Moderation subset: $(nobs(fred_gm)) monthly obs")

        # 3-variable stationary macro panel (VAR / IRF / FEVD / HD / LP)
        # Must match doc @setup blocks: ["INDPRO", "CPIAUCSL", "FEDFUNDS"]
        key_md = fred_gm[:, ["INDPRO", "CPIAUCSL", "FEDFUNDS"]]
        Y3 = _clean_rows(to_matrix(apply_tcode(key_md)))
        # INDPRO and CPIAUCSL are log differences; the innovation-accounting pages
        # (ia_irf/ia_fevd/ia_hd) express them in percent, so scale to match their axes.
        Y3[:, 1:2] .*= 100

        # Trending I(1) series: log INDPRO (for filters + ARIMA(1,1,0) with widening CIs)
        y_rw = filter(isfinite, log.(fred_gm[:, "INDPRO"]))

        # Volatility: Consumer Goods Industrial Production monthly log growth (public-domain FRB G.17)
        y_vol = filter(isfinite, apply_tcode(fred_gm[:, "INDPRO"], 5))
        if "IPCONGD" in varnames(fred_gm)
            ip_ret = filter(isfinite, apply_tcode(fred_gm[:, "IPCONGD"], 5))
            length(ip_ret) > 100 && (y_vol = ip_ret)
        end

        # Wide panel for factor models: ≤20 clean transformed series
        safe_idx = [i for i in 1:nvars(fred_gm)
                    if fred_gm.tcode[i] < 4 || all(x -> isfinite(x) && x > 0, fred_gm.data[:, i])]
        fred_safe = fred_gm[:, varnames(fred_gm)[safe_idx]]
        X_all = to_matrix(apply_tcode(fred_safe))
        good_cols = [j for j in 1:size(X_all,2) if !any(isnan, X_all[:,j])]
        X20 = X_all[:, good_cols[1:min(20, length(good_cols))]]

        # Cointegrated quarterly data for VECM: log GDP components (Great Moderation)
        gm_q_start = (1987 - 1959) * 4 + 1  # row 113
        gm_q_end   = min((2007 - 1959) * 4 + 4, nobs(fred_qd))  # row 196
        fred_qd_gm = TimeSeriesData(fred_qd.data[gm_q_start:gm_q_end, :];
                       varnames=fred_qd.varnames, frequency=fred_qd.frequency,
                       tcode=fred_qd.tcode)
        qd_sub = fred_qd_gm[:, ["GDPC1", "PCECC96", "GPDIC1"]]
        Y_ci = _clean_rows(log.(to_matrix(qd_sub)))
    else
        Y3    = randn(200, 3)
        y_rw  = cumsum(0.002 .+ 0.01 .* randn(200))
        y_vol = randn(200)
        X20   = randn(200, 20)
        Y_ci  = cumsum(randn(150, 3), dims=1)
    end

    # -------------------------------------------------------------------
    # 1. Quick Start IRF
    # -------------------------------------------------------------------
    rng_main = Xoshiro(42)
    m_var = estimate_var(Y3, 4; varnames=["INDPRO", "CPI", "FFR"])
    r_qs  = irf(m_var, 20; ci_method=:bootstrap, n_boot=200, rng=Xoshiro(421))
    save("quickstart_irf.svg", plot_result(r_qs))

    # -------------------------------------------------------------------
    # 2. Frequentist IRF (full grid)
    # -------------------------------------------------------------------
    save("irf_freq.svg", plot_result(r_qs))

    # -------------------------------------------------------------------
    # 2b. Sign-restricted IRF
    # -------------------------------------------------------------------
    check_fn = (irfs) -> irfs[1, 1, 1] > 0 && irfs[1, 2, 1] < 0
    r_sign = irf(m_var, 20; method=:sign, check_func=check_fn, rng=Xoshiro(422))
    save("irf_sign.svg", plot_result(r_sign))

    # -------------------------------------------------------------------
    # 2c. Long-run restricted IRF
    # -------------------------------------------------------------------
    r_lr = irf(m_var, 40; method=:long_run)
    save("irf_longrun.svg", plot_result(r_lr))

    # -------------------------------------------------------------------
    # 3. Bayesian IRF
    # -------------------------------------------------------------------
    post = estimate_bvar(Y3, 4; n_draws=300, varnames=["INDPRO", "CPI", "FFR"], rng=Xoshiro(423))
    r_birf = irf(post, 20)
    save("irf_bayesian.svg", plot_result(r_birf))

    # -------------------------------------------------------------------
    # 4. LP IRF
    # -------------------------------------------------------------------
    lp_m = estimate_lp(Y3, 1, 20; lags=4, varnames=["INDPRO", "CPI", "FFR"])
    r_lp = irf(lp_m)
    save("irf_lp.svg", plot_result(r_lp))

    # -------------------------------------------------------------------
    # 5. Structural LP IRF
    # -------------------------------------------------------------------
    slp = estimate_structural_lp(Y3, 20; method=:cholesky, lags=4, varnames=["INDPRO", "CPI", "FFR"])
    save("irf_structural_lp.svg", plot_result(slp))

    # -------------------------------------------------------------------
    # 6. Frequentist FEVD
    # -------------------------------------------------------------------
    f_freq = fevd(m_var, 20)
    save("fevd_freq.svg", plot_result(f_freq))

    # -------------------------------------------------------------------
    # 7. Bayesian FEVD
    # -------------------------------------------------------------------
    f_bay = fevd(post, 20)
    save("fevd_bayesian.svg", plot_result(f_bay))

    # -------------------------------------------------------------------
    # 8. LP-FEVD
    # -------------------------------------------------------------------
    f_lp = fevd(slp, 20)
    save("fevd_lp.svg", plot_result(f_lp))

    # -------------------------------------------------------------------
    # 9. Frequentist HD
    # -------------------------------------------------------------------
    # 9-10. Frequentist & Bayesian HD (72-month window so monthly stacked bars are legible)
    Y3_hd = Y3[max(1, size(Y3, 1) - 75):end, :]
    m_var_hd = estimate_var(Y3_hd, 4; varnames=["INDPRO", "CPI", "FFR"])
    hd_freq = historical_decomposition(m_var_hd)
    save("hd_freq.svg", plot_result(hd_freq))

    # -------------------------------------------------------------------
    # 10. Bayesian HD
    # -------------------------------------------------------------------
    post_hd = estimate_bvar(Y3_hd, 4; n_draws=150, varnames=["INDPRO", "CPI", "FFR"], rng=Xoshiro(4231))
    hd_bay = historical_decomposition(post_hd)
    save("hd_bayesian.svg", plot_result(hd_bay))

    # -------------------------------------------------------------------
    # 11-15. Time Series Filters
    # -------------------------------------------------------------------
    save("filter_hp.svg",         plot_result(filter_hp(y_rw)))
    save("filter_hamilton.svg",   plot_result(filter_hamilton(y_rw); original=y_rw))
    save("filter_bn.svg",         plot_result(filter_beveridge_nelson(y_rw)))
    save("filter_bk.svg",         plot_result(filter_baxter_king(y_rw); original=y_rw))
    save("filter_boosted_hp.svg", plot_result(filter_boosted_hp(y_rw)))

    # X-13ARIMA-SEATS decomposition (Box-Jenkins airline passengers, 1949-1960)
    airline = Float64[
        112,118,132,129,121,135,148,148,136,119,104,118,
        115,126,141,135,125,149,170,170,158,133,114,140,
        145,150,178,163,172,178,199,199,184,162,146,166,
        171,180,193,181,183,218,230,242,209,191,172,194,
        196,196,236,235,229,243,264,272,237,211,180,201,
        204,188,235,227,234,264,302,293,259,229,203,229,
        242,233,267,269,270,315,364,347,312,274,237,278,
        284,277,317,313,318,374,413,405,355,306,271,306,
        315,301,356,348,355,422,465,467,404,347,305,336,
        340,318,362,348,363,435,491,505,404,359,310,337,
        360,342,406,396,420,472,548,559,463,407,362,405,
        417,391,419,461,472,535,622,606,508,461,390,432]
    save("x13_decomp.svg", plot_result(filter_x13(airline; frequency=12, method=:x11);
         title="X-13ARIMA-SEATS — Box-Jenkins Airline Passengers (1949–1960)"))

    # -------------------------------------------------------------------
    # 16. ARIMA Forecast (matches arima.md @setup: CPI log differences)
    # -------------------------------------------------------------------
    y_cpi = filter(isfinite, diff(log.(fred_gm[:, "CPIAUCSL"])))
    arima_m = estimate_arima(y_cpi, 1, 1, 0)
    fc_arima = forecast(arima_m, 20)
    save("forecast_arima.svg", plot_result(fc_arima; history=y_cpi, n_history=30))

    # -------------------------------------------------------------------
    # 16b. AR Forecast (stationary CPI inflation, matches arima.md Recipe 6)
    # -------------------------------------------------------------------
    ar_pure = estimate_ar(y_cpi, 2)
    fc_ar_pure = forecast(ar_pure, 20)
    save("forecast_ar.svg", plot_result(fc_ar_pure; history=y_cpi, n_history=30))

    # -------------------------------------------------------------------
    # 16c. ARMA Forecast (stationary CPI inflation)
    # -------------------------------------------------------------------
    arma_m = estimate_arma(y_cpi, 2, 1)
    fc_arma = forecast(arma_m, 12)
    save("forecast_arma.svg", plot_result(fc_arma; history=y_cpi, n_history=30))

    # -------------------------------------------------------------------
    # 17. Volatility Forecast
    # -------------------------------------------------------------------
    gm = estimate_garch(y_vol, 1, 1)
    fc_vol = forecast(gm, 10)
    save("forecast_volatility.svg", plot_result(fc_vol; history=gm.conditional_variance))

    # -------------------------------------------------------------------
    # 18. VAR Forecast
    # -------------------------------------------------------------------
    # Use same 3-variable macro data; bootstrap CIs show forecast uncertainty
    fc_var = forecast(m_var, 12; ci_method=:bootstrap, n_boot=200, rng=Xoshiro(424))
    save("forecast_var.svg", plot_result(fc_var))

    # -------------------------------------------------------------------
    # 19. BVAR Forecast
    # -------------------------------------------------------------------
    fc_bvar = forecast(post, 12)
    save("forecast_bvar.svg", plot_result(fc_bvar))

    # -------------------------------------------------------------------
    # 20. VECM Forecast + IRF + FEVD
    # -------------------------------------------------------------------
    local vecm_m
    try
        vecm_m  = estimate_vecm(Y_ci, 2; rank=1, varnames=["GDP", "PCE", "Investment"])
    catch e
        @warn "VECM with real data failed, using synthetic" exception=e
        Y_ci_syn = cumsum(randn(150, 3), dims=1)
        vecm_m   = estimate_vecm(Y_ci_syn, 2; rank=1, varnames=["GDP", "PCE", "Investment"])
    end
    fc_vecm = forecast(vecm_m, 10)
    save("forecast_vecm.svg", plot_result(fc_vecm))
    vecm_irf_r = irf(vecm_m, 20; method=:cholesky)
    save("vecm_irf.svg", plot_result(vecm_irf_r))
    vecm_fevd_r = fevd(vecm_m, 20)
    save("vecm_fevd.svg", plot_result(vecm_fevd_r))

    # -------------------------------------------------------------------
    # 21. Factor Forecast
    # -------------------------------------------------------------------
    # Use raw-level FRED-MD interest rate/spread panel (no tcode transform)
    # for visually meaningful factor forecasts with non-zero magnitudes
    _fac_vars = ["FEDFUNDS", "TB3MS", "TB6MS", "GS1", "GS5", "GS10",
                 "TB3SMFFM", "T5YFFM", "T10YFFM"]
    _fac_avail = [v for v in _fac_vars if v in varnames(fred_gm)]
    _X_fac = to_matrix(fred_gm[:, _fac_avail])
    _fac_good = [j for j in 1:size(_X_fac,2) if !any(isnan, _X_fac[:,j])]
    _X_fac = _X_fac[:, _fac_good]
    fm = estimate_dynamic_factors(_X_fac, 3, 2; standardize=true)
    fc_fm = forecast(fm, 12)
    save("forecast_factor.svg", plot_result(fc_fm; n_obs=4))

    # -------------------------------------------------------------------
    # 22. LP Forecast
    # -------------------------------------------------------------------
    # Use raw-level FRED-MD macro data (no tcode transform) for meaningful
    # LP forecasts: 1pp fed funds rate shock → unemployment + 10y yield
    _lp_vars = ["FEDFUNDS", "UNRATE", "GS10"]
    _lp_avail = [v for v in _lp_vars if v in varnames(fred_gm)]
    _Y_lp = to_matrix(fred_gm[:, _lp_avail])
    _lp_good = [i for i in 1:size(_Y_lp,1) if all(isfinite, _Y_lp[i,:])]
    _Y_lp = _Y_lp[_lp_good, :]
    _Y_lp = _Y_lp[end-99:end, :]
    lp_fc_m = estimate_lp(_Y_lp, 1, 10; lags=4, varnames=_lp_avail)
    shock_path = zeros(10); shock_path[1] = 1.0
    fc_lp = forecast(lp_fc_m, shock_path)
    save("forecast_lp.svg", plot_result(fc_lp))

    # -------------------------------------------------------------------
    # 23. GARCH diagnostic
    # -------------------------------------------------------------------
    save("model_garch.svg", plot_result(gm))

    # -------------------------------------------------------------------
    # 24. SV posterior volatility
    # -------------------------------------------------------------------
    sv_m = estimate_sv(y_vol; n_draws=250, burnin=100, rng=Xoshiro(425))
    save("model_sv.svg", plot_result(sv_m))

    # -------------------------------------------------------------------
    # 25. Static factor model
    # -------------------------------------------------------------------
    fm_static = estimate_factors(X20, 3)
    save("model_factor_static.svg", plot_result(fm_static))

    # -------------------------------------------------------------------
    # 26. TimeSeriesData
    # -------------------------------------------------------------------
    if use_real
        d_ts = fred_gm[:, ["INDPRO", "UNRATE", "CPIAUCSL"]]
    else
        d_ts = TimeSeriesData(randn(100, 3); varnames=["GDP", "CPI", "RATE"])
    end
    save("data_timeseries.svg", plot_result(d_ts))

    # -------------------------------------------------------------------
    # 27. PanelData
    # -------------------------------------------------------------------
    if use_real
        save("data_panel.svg", plot_result(pwt; vars=["rgdpna", "pop", "emp", "hc"]))
    else
        df = DataFrame(group=repeat(1:3, inner=20), time=repeat(1:20, 3),
                       x=randn(60), y=randn(60))
        pd = xtset(df, :group, :time)
        save("data_panel.svg", plot_result(pd))
    end

    # -------------------------------------------------------------------
    # 28. Nowcast result (matches the nowcast.md @setup exactly: the last 100
    #     months of the FRED-MD panel, four monthly indicators plus a quarterly
    #     target observed every third month, AR(1) idiosyncratic components)
    # -------------------------------------------------------------------
    if use_real
        nc_md  = fred_md[:, ["INDPRO", "UNRATE", "CPIAUCSL", "M2SL", "FEDFUNDS"]]
        Y_nc   = to_matrix(apply_tcode(nc_md))
        Y_nc   = Y_nc[all.(isfinite, eachrow(Y_nc)), :]
        Y_nc   = Y_nc[end-99:end, :]
    else
        Y_nc = randn(rng_main, 100, 5)
    end
    for t in 1:size(Y_nc, 1)
        mod(t, 3) != 0 && (Y_nc[t, end] = NaN)   # quarterly target, monthly panel
    end
    Y_nc[end, end] = NaN                          # current quarter not yet published
    dfm_nc = estimate_nowcast_dfm(Y_nc, 4, 1; r=2, p=1, idio=:ar1)
    nr = nowcast(dfm_nc)
    save("nowcast_result.svg", plot_result(nr))
    save("nowcast_heatmap.svg", plot_result(nr; view=:heatmap,
         var_labels=["INDPRO", "UNRATE", "CPIAUCSL", "M2SL", "FEDFUNDS"]))
    save("nowcast_contributions.svg", plot_result(nr; view=:contributions))

    # -------------------------------------------------------------------
    # 29. Nowcast news
    # -------------------------------------------------------------------
    if use_real
        nc_news_md = fred_md[:, ["INDPRO", "UNRATE", "CPIAUCSL", "M2SL", "FEDFUNDS"]]
        Y_news = to_matrix(apply_tcode(nc_news_md))
        Y_news = Y_news[all.(isfinite, eachrow(Y_news)), :]
        Y_news = Y_news[end-59:end, :]
    else
        Y_news = randn(rng_main, 60, 5)
    end
    for t in 1:size(Y_news, 1)
        mod(t, 3) != 0 && (Y_news[t, end] = NaN)   # quarterly target, monthly panel
    end
    Y_news[end, end] = NaN                          # current quarter not yet published
    T_news = size(Y_news, 1)
    dfm_news = estimate_nowcast_dfm(Y_news, 4, 1; r=2, p=1, idio=:ar1)

    X_old_news = copy(Y_news)
    X_old_news[end, 1:3] .= NaN                     # INDPRO, UNRATE, CPI still unpublished
    nn = nowcast_news(dfm_news, X_old_news, Y_news, T_news; target_var=5)
    save("nowcast_news.svg", plot_result(nn))

    nn_grp = nowcast_news(dfm_news, X_old_news, Y_news, T_news;
             target_var=5, groups=[1, 1, 2, 2, 2],
             group_names=["Real", "Nominal"])
    save("nowcast_news_groups.svg", plot_result(nn_grp; view=:groups))
    save("nowcast_news_individual.svg", plot_result(nn_grp; view=:individual))

    # -------------------------------------------------------------------
    # 30. DSGE IRF
    # -------------------------------------------------------------------
    dsge_spec = @model RBCDoc begin
        @parameters begin
            β = 0.99
            α = 0.36
            δ = 0.025
            ρ = 0.9
            σ = 0.01
        end
        @variables Y, C, K, A
        @shocks ε_A ~ Normal(0, σ)

        @equations begin
            :prod  => Y[t] = A[t] * K[t-1]^α
            :res   => C[t] + K[t] = Y[t] + (1 - δ) * K[t-1]
            :euler => 1 = β * 𝔼[(C[t] / C[t+1]) * (α * A[t+1] * K[t]^(α - 1) + 1 - δ)]
            :tfp   => A[t] = A[t-1]^ρ * exp(ε_A[t])
        end

        @steady_state begin
            A = 1.0
            K = (α * β / (1 - β * (1 - δ)))^(1 / (1 - α))
            Y = K^α
            C = Y - δ * K
        end
    end
    dsge_sol = solve(dsge_spec)
    dsge_irf = irf(dsge_sol, 40)
    save("dsge_irf.svg", plot_result(dsge_irf))

    # -------------------------------------------------------------------
    # 31. DSGE FEVD (NK model with demand + supply shocks)
    # -------------------------------------------------------------------
    nk_fevd_spec = @model NKFEVDDoc begin
        @parameters begin
            β = 0.99
            σ_c = 1.0
            κ = 0.3
            φ_π = 1.5
            φ_y = 0.5
            ρ_d = 0.8
            ρ_s = 0.7
            σ_d = 0.01
            σ_s = 0.01
        end
        @variables y, π, R, d, s
        @shocks begin
            ε_d ~ Normal(0, σ_d)
            ε_s ~ Normal(0, σ_s)
        end

        @equations begin
            :is   => y[t] = 𝔼[y[t+1]] - (1 / σ_c) * (R[t] - 𝔼[π[t+1]]) + d[t]
            :nkpc => π[t] = β * 𝔼[π[t+1]] + κ * y[t] + s[t]
            :tr   => R[t] = φ_π * π[t] + φ_y * y[t]
            :dem  => d[t] = ρ_d * d[t-1] + ε_d[t]
            :sup  => s[t] = ρ_s * s[t-1] + ε_s[t]
        end
    end
    nk_fevd_sol = solve(nk_fevd_spec)
    dsge_fevd = fevd(nk_fevd_sol, 40)
    save("dsge_fevd.svg", plot_result(dsge_fevd))

    # -------------------------------------------------------------------
    # 32. OccBin IRF comparison (borrowing constraint)
    # -------------------------------------------------------------------
    borrow_spec = @model BorrowDoc begin
        @parameters begin
            β = 20/21
            R = 21/20
            ρ = 0.9
            σ = 0.05
            M = 1.0
        end
        @variables b, c, y
        @shocks u ~ Normal(0, σ)

        @equations begin
            :borr => b[t] = (𝔼[y[t+1]] + 𝔼[b[t+1]] + R * b[t-1] - y[t]) / (1 + R)
            :budg => c[t] = y[t] + b[t] - R * b[t-1]
            :inc  => y[t] = y[t-1]^ρ * exp(u[t])
        end

        @steady_state begin
            b = 0.0
            c = 1.0
            y = 1.0
        end

        @constraints begin
            :borrow_cap => (b[t] <= M) ⟂ :borr
        end
    end
    borrow_ss = steady_state(borrow_spec)
    borrow_constraint = parse_constraint(:(b[t] <= 1.0), borrow_spec)
    oirf = occbin_irf(borrow_ss, borrow_constraint, 1, 60; shock_size=-40.0)
    save("occbin_irf.svg", plot_result(oirf))

    # -------------------------------------------------------------------
    # 33. OccBin solution path (borrowing constraint)
    # -------------------------------------------------------------------
    occ_shocks = zeros(60, 1)
    occ_shocks[1, 1] = -40.0
    occ_sol = occbin_solve(borrow_ss, borrow_constraint; shock_path=occ_shocks)
    save("occbin_solution.svg", plot_result(occ_sol))

    # -------------------------------------------------------------------
    # 34. DiD Event Study (DIDResult)
    # -------------------------------------------------------------------
    begin
        rng_did = Xoshiro(426)
        n_units_did = 30; n_times_did = 20
        did_rows = []
        for i in 1:n_units_did
            g_time = i <= 10 ? 0 : (i <= 20 ? 8 : 14)
            for t in 1:n_times_did
                treat_effect = (g_time > 0 && t >= g_time) ? 2.0 + 0.3 * (t - g_time) : 0.0
                push!(did_rows, (group=i, time=t,
                                 y=randn(rng_did) + treat_effect,
                                 treat_timing=Float64(g_time),
                                 x=randn(rng_did)))
            end
        end
        did_df = DataFrame(did_rows)
        pd_did = xtset(did_df, :group, :time)
        did_result = estimate_did(pd_did, :y, :treat_timing;
                                  method=:callaway_santanna, leads=3, horizon=5)
        save("did_event_study.svg", plot_result(did_result))
    end

    # -------------------------------------------------------------------
    # 35. Bacon Decomposition (BaconDecomposition)
    # -------------------------------------------------------------------
    begin
        bd = bacon_decomposition(pd_did, :y, :treat_timing)
        save("did_bacon.svg", plot_result(bd))
    end

    # -------------------------------------------------------------------
    # 36. HonestDiD Sensitivity (HonestDiDResult)
    # -------------------------------------------------------------------
    begin
        hd = sensitivity_honest_did(did_result; Mbar=1.0)
        save("did_honest.svg", plot_result(hd))
    end

    # -------------------------------------------------------------------
    # 37. Event Study LP (EventStudyLP)
    # -------------------------------------------------------------------
    begin
        eslp = estimate_did_event_study(pd_did, :y, :treat_timing; horizon=5, leads=3, lags=2)
        save("eslp_event_study.svg", plot_result(eslp))
    end

    # -------------------------------------------------------------------
    # 38. OLS Regression Diagnostics
    # -------------------------------------------------------------------
    begin
        rng_reg = Xoshiro(123)
        n_reg = 200
        X_reg = hcat(ones(n_reg), randn(rng_reg, n_reg), randn(rng_reg, n_reg))
        y_reg = X_reg * [1.0, 2.0, 0.5] + 0.5 * randn(rng_reg, n_reg)
        m_ols = estimate_reg(y_reg, X_reg; varnames=["const", "x₁", "x₂"])
        save("reg_ols_diagnostics.svg", plot_result(m_ols))
    end

    # -------------------------------------------------------------------
    # 39. IV/2SLS Regression
    # -------------------------------------------------------------------
    begin
        rng_iv = Xoshiro(124)
        n_iv = 300
        z1 = randn(rng_iv, n_iv); z2 = randn(rng_iv, n_iv)
        u = randn(rng_iv, n_iv)
        x_endog = 0.5 .* z1 .+ 0.3 .* z2 .+ 0.7 .* u
        x_exog = randn(rng_iv, n_iv)
        y_iv = 1.0 .+ 1.5 .* x_endog .+ 0.8 .* x_exog .+ u
        X_iv = hcat(ones(n_iv), x_endog, x_exog)
        Z_iv = hcat(ones(n_iv), z1, z2, x_exog)
        m_iv = estimate_iv(y_iv, X_iv, Z_iv;
                           endogenous=[2],
                           varnames=["const", "x_endog", "x_exog"])
        save("reg_iv.svg", plot_result(m_iv))
    end

    # -------------------------------------------------------------------
    # 40-42 + 60. Logit, probit, average marginal effects, and odds-ratio
    # -------------------------------------------------------------------
    begin
        mroz_bc  = load_example(:mroz)
        y_bc = mroz_bc[:, "inlf"]
        X_bc = hcat(ones(mroz_bc.N_obs), mroz_bc[:, "nwifeinc"], mroz_bc[:, "educ"],
                    mroz_bc[:, "exper"], mroz_bc[:, "expersq"], mroz_bc[:, "age"],
                    mroz_bc[:, "kidslt6"], mroz_bc[:, "kidsge6"])
        xnames_bc = ["(Intercept)", "nwifeinc", "educ", "exper", "expersq", "age",
                     "kidslt6", "kidsge6"]
        m_logit  = estimate_logit(y_bc, X_bc; varnames=xnames_bc)
        m_probit_bc = estimate_probit(y_bc, X_bc; varnames=xnames_bc)
        save("reg_logit.svg", plot_result(m_logit))
        save("reg_probit.svg", plot_result(m_probit_bc))
        save("reg_marginal_effects.svg", plot_result(marginal_effects(m_logit)))
        save("odds_ratio_forest.svg", plot_result(odds_ratio(m_logit)))
    end

    # -------------------------------------------------------------------
    # 44. ACF/PACF Correlogram (ACFResult)
    #     (43 was a duplicate of the LogitModel figure under a different title —
    #      plot_result(::LogitModel) has no classification view; entry removed)
    # -------------------------------------------------------------------
    begin
        y_acf = use_real ? filter(isfinite, diff(log.(fred_gm[:, "INDPRO"]))) : randn(200)
        r_acf = acf_pacf(y_acf; lags=24)
        save("spectral_acf.svg", plot_result(r_acf))
    end

    # -------------------------------------------------------------------
    # 45. Spectral Density (SpectralDensityResult)
    # -------------------------------------------------------------------
    begin
        y_sd = use_real ? filter(isfinite, diff(log.(fred_gm[:, "INDPRO"]))) : randn(200)
        r_sd = spectral_density(y_sd; method=:welch)
        save("spectral_density.svg", plot_result(r_sd))
    end

    # -------------------------------------------------------------------
    # 46. Cross-Spectrum Coherence + Phase (CrossSpectrumResult)
    # -------------------------------------------------------------------
    begin
        if use_real
            y_cs1 = filter(isfinite, diff(log.(fred_gm[:, "INDPRO"])))
            y_cs2 = filter(isfinite, diff(log.(fred_gm[:, "CPIAUCSL"])))
            n_cs = min(length(y_cs1), length(y_cs2))
            r_cs = cross_spectrum(y_cs1[1:n_cs], y_cs2[1:n_cs])
        else
            r_cs = cross_spectrum(randn(200), randn(200))
        end
        save("spectral_cross.svg", plot_result(r_cs))
    end

    # -------------------------------------------------------------------
    # 47. Transfer Function — HP filter (TransferFunctionResult)
    # -------------------------------------------------------------------
    begin
        r_tf = transfer_function(:hp; lambda=1600)
        save("spectral_transfer.svg", plot_result(r_tf))
    end

    # -------------------------------------------------------------------
    # 48. DSGE GIRF (2nd-order perturbation)
    # -------------------------------------------------------------------
    begin
        psol2 = solve(dsge_spec; method=:perturbation, order=2)
        girf = irf(psol2, 40; method=:girf, n_sim=100, rng=Xoshiro(427))
        save("dsge_girf.svg", plot_result(girf))
    end

    # -------------------------------------------------------------------
    # 49. Non-Gaussian SVAR IRF (ICA identification)
    # -------------------------------------------------------------------
    begin
        ng_irf = irf(m_var, 20; method=:fastica, rng=Xoshiro(428))
        save("nongaussian_irf.svg", plot_result(ng_irf))
    end

    # -------------------------------------------------------------------
    # 50. Structural DFM IRF
    # -------------------------------------------------------------------
    begin
        sdfm = estimate_structural_dfm(X20, 3; p=1, H=20)
        r_sdfm = irf(sdfm, 20; ci_method=:bootstrap, n_boot=40, rng=Xoshiro(20))
        save("sdfm_irf.svg", plot_result(r_sdfm; shock=1, ncols=4))
        save("sdfm_impact.svg", plot_result(sdfm; view=:impact))
        save("sdfm_fevd.svg", plot_result(sdfm; view=:fevd, var=1))
        gdfm_plot = estimate_gdfm(X20, 3; standardize=true)
        save("gdfm_eigenvalues.svg", plot_result(gdfm_plot; view=:eigenvalues))
    end

    # -------------------------------------------------------------------
    # 51. Structural DFM Panel IRF
    # -------------------------------------------------------------------
    begin
        panel_irf = irf(sdfm, 20; space=:panel)
        save("sdfm_panel_irf.svg", plot_result(panel_irf; shock=1, ncols=4))
    end

    # -------------------------------------------------------------------
    # 52. Bayesian DSGE IRF (estimate + credible bands)
    # -------------------------------------------------------------------
    begin
        Y_dsge_sim = simulate(dsge_sol, 200; rng=Xoshiro(429))
        Y_data = Y_dsge_sim[:, [1, 4]]  # observe Y and A
        obs_m = @observe RBCObs begin
            @parameters begin
                σ_y = 0.01
                σ_a = 0.01
            end
            Y_obs[t] ~ Y[t] + Normal(0, σ_y)
            A_obs[t] ~ A[t] + Normal(0, σ_a)
        end
        pr_m = @priors begin
            ρ ~ Beta(5, 2)
        end
        eprob = EstimationProblem(dsge_spec, obs_m, Y_data; priors=pr_m)
        bayes_result = estimate(eprob, RWMH(; n_draws=300, burnin=100); rng=Xoshiro(430))
        birf_dsge = irf(bayes_result, 40; n_draws=50, rng=Xoshiro(431))
        save("dsge_bayes_irf.svg", plot_result(birf_dsge))
    end

    # -------------------------------------------------------------------
    # 53. DSGE Historical Decomposition (linear)
    # -------------------------------------------------------------------
    begin
        Y_dsge_hd = simulate(dsge_sol, 80; rng=Xoshiro(432))
        dsge_hd = historical_decomposition(dsge_sol, Y_dsge_hd, [:Y, :C, :K, :A];
                                           measurement_error=fill(0.01, 4))
        save("dsge_hd.svg", plot_result(dsge_hd))
    end

    # ===================================================================
    # Gallery assets (strict — zero silent skips)
    # ===================================================================
    println("\n-- Gallery assets --")

    # 54. Panel VAR — orthogonalized IRF + companion-eigenvalue stability
    begin
        rng = Xoshiro(7)
        N, Tt, mm = 18, 22, 2
        A1 = [0.35 0.05; -0.04 0.30] .+ 0.02 .* randn(rng, mm, mm)
        dm = zeros(N * Tt, mm)
        for i in 1:N
            mu = randn(rng, mm); off = (i - 1) * Tt; dm[off + 1, :] = mu
            for t in 2:Tt
                dm[off + t, :] = mu .+ A1 * dm[off + t - 1, :] .+ 0.10 .* randn(rng, mm)
            end
        end
        df_pv = DataFrame(dm, ["output", "prices"])
        df_pv.id = repeat(1:N, inner=Tt); df_pv.time = repeat(1:Tt, outer=N)
        pv = estimate_pvar_feols(xtset(df_pv, :id, :time), 1)
        save("pvar_irf.svg", plot_result(pv; view=:oirf, horizon=12))
        save("pvar_stability.svg", plot_result(pv; view=:stability))
    end

    # 55. Set-identified SVAR — median response + nested identified-set band
    try_save("svar_setid_band.svg") do
        H = 20; n = 2; nd = 300
        draws = randn(Xoshiro(3), nd, H, n, n) .* 0.35
        for a in 1:nd, hh in 1:H
            draws[a, hh, :, :] .+= 0.9 * exp(-0.14 * (hh - 1))
        end
        sis = MEM.SignIdentifiedSet{Float64}([randn(Xoshiro(100 + k), n, n) for k in 1:nd], draws, nd,
                600, nd / 600, ["output", "inflation"], ["demand", "supply"],
                fill(1.0 / nd, nd), Float64(nd), 1.0, nothing)
        plot_result(sis)
    end

    try_save("svar_median_target.svg") do
        H = 20; n = 2; nd = 300
        draws = randn(Xoshiro(3), nd, H, n, n) .* 0.35
        for a in 1:nd, hh in 1:H
            draws[a, hh, :, :] .+= 0.9 * exp(-0.14 * (hh - 1))
        end
        sis = MEM.SignIdentifiedSet{Float64}([randn(Xoshiro(100 + k), n, n) for k in 1:nd], draws, nd,
                600, nd / 600, ["output", "inflation"], ["demand", "supply"],
                fill(1.0 / nd, nd), Float64(nd), 1.0, nothing)
        plot_result(sis; view=:median_target)
    end

    try_save("svar_robust_bayes.svg") do
        H = 20; n = 2
        t = collect(0:(H - 1))
        decay = 0.85 .^ t
        lower = zeros(H, n, n)
        upper = zeros(H, n, n)
        rlo = zeros(H, n, n)
        rhi = zeros(H, n, n)
        slo = zeros(H, n, n)
        shi = zeros(H, n, n)
        for j in 1:n, i in 1:n
            mid = (i == j ? 0.8 : -0.3) .* decay
            lower[:, i, j] = mid .- 0.25
            upper[:, i, j] = mid .+ 0.25
            rlo[:, i, j] = mid .- 0.45
            rhi[:, i, j] = mid .+ 0.45
            slo[:, i, j] = mid .- 0.18
            shi[:, i, j] = mid .+ 0.18
        end
        rb = MEM.RobustBayesResult(lower, upper, rlo, rhi, slo, shi, 0.35, 0.0, 0.68,
                ["output", "inflation"], ["demand", "supply"])
        plot_result(rb; var_labels=["output", "inflation"], shock_labels=["demand", "supply"])
    end

    # 56. Markov-switching SVAR — smoothed regime probabilities (stacked area)
    try_save("ms_regime_probs.svg") do
        Tt = 140; K = 2
        rp = zeros(Tt, K)
        for t in 1:Tt
            p1 = clamp(0.5 + 0.45 * sin(2π * t / 70), 0.02, 0.98)
            rp[t, 1] = p1; rp[t, 2] = 1 - p1
        end
        ms = MEM.MarkovSwitchingSVARResult([1.0 0.2; 0.3 1.0], Matrix(1.0I, 2, 2),
                [Matrix(1.0I, 2, 2), Matrix(2.0I, 2, 2)], [[1.0, 1.0], [1.5, 2.0]],
                rp, [0.9 0.1; 0.2 0.8], -100.0, true, 25, K,
                zeros(2, 2), zeros(4, 4), 0.9, zeros(Tt, 2), ["shock1", "shock2"])
        plot_result(ms; view=:regimes)
    end

    # 57. HA-DSGE (Krusell-Smith) — distribution IRF + inequality response
    begin
        ha_econ = Presets.krusell_smith()
        ha_ss   = steady_state(ha_econ; r_bounds=(-0.02, 0.04), max_iter=60, tol=1e-3)
        ha_sol  = solve(ha_econ, Reiter(; n_reduced=12); ss=ha_ss)
        save("ha_distribution_dynamics.svg", plot_result(ha_sol; horizon=16, n_bins=50))
        save("ha_inequality.svg", plot_result(ha_sol; view=:inequality, horizon=16))
    end

    # 58. Continuous-time Aiyagari — wealth distribution + policy functions
    begin
        Ig = 60
        ag = collect(range(0.0, 15.0; length=Ig))
        gg = hcat(exp.(-0.30 .* ag), 0.6 .* exp.(-0.24 .* ag))
        da = ag[2] - ag[1]; gg ./= (sum(gg) * da)
        cg = hcat(0.5 .+ 0.30 .* ag, 0.7 .+ 0.30 .* ag)
        sg = hcat(0.10 .* (8 .- ag), 0.10 .* (9 .- ag))
        vg = -exp.(-0.10 .* hcat(ag, ag))
        ct_ss = MEM.CTSteadyState{Float64}(0.03, 1.2, 4.0, 1.0, ag, gg, vg, cg, sg,
                    spzeros(2Ig, 2Ig), true)
        save("ct_distribution.svg", plot_result(ct_ss; view=:distribution))
        save("ct_policy.svg", plot_result(ct_ss; view=:policy))
    end

    # 59. Panel-regression coefficient forest (fixed effects)
    try_save("micro_coef_forest.svg") do
        rng = Xoshiro(61); Np, Tp = 20, 15
        dfm = DataFrame(id=repeat(1:Np, inner=Tp), time=repeat(1:Tp, outer=Np))
        dfm.capital = randn(rng, Np * Tp); dfm.labor = randn(rng, Np * Tp)
        dfm.rnd = randn(rng, Np * Tp)
        dfm.output = 0.5 .* dfm.capital .- 0.3 .* dfm.labor .+ 0.2 .* dfm.rnd .+
                     randn(rng, Np * Tp)
        preg = estimate_panel_reg(xtset(dfm, :id, :time), :output, [:capital, :labor, :rnd])
        plot_result(preg)
    end

    # 60. Odds-ratio forest plot — moved into the 40-42 Mroz block above so it
    #     shares m_logit's scope (the synthetic entry drifted from the page).

    # 61. GMM moment-discrepancy bar + J-test annotation
    try_save("gmm_moment_fit.svg") do
        rng = Xoshiro(63); ng = 300
        Xg = randn(rng, ng, 2); yg = Xg * [1.0, -0.5] .+ randn(rng, ng)
        Zg = hcat(Xg, randn(rng, ng)); datag = hcat(yg, Zg)
        mfn = (theta, d) -> d[:, 2:4] .* (d[:, 1] .- d[:, 2:3] * theta)
        plot_result(estimate_gmm(mfn, [0.0, 0.0], datag; weighting=:two_step))
    end

    # 62. GARCH news-impact curve (view=:news_impact on the existing GARCH fit)
    try_save("news_impact_curve.svg") do
        plot_result(gm; view=:news_impact)
    end

    # 63. Mincer-Zarnowitz forecast-efficiency line vs the 45° reference
    try_save("mincer_zarnowitz.svg") do
        rng = Xoshiro(64); a_mz = randn(rng, 80)
        f_mz = 0.2 .+ 0.9 .* a_mz .+ 0.3 .* randn(rng, 80)
        plot_result(test_mincer_zarnowitz(a_mz, f_mz))
    end

    # 64. State-dependent local projection — expansion vs recession IRFs
    try_save("state_lp.svg") do
        Yl = randn(Xoshiro(51), 160, 2)
        statev = cumsum(randn(Xoshiro(52), 160))
        slp = estimate_state_lp(Yl, 1, statev, 12; lags=3, varnames=["activity", "spread"])
        plot_result(slp)
    end

    # 65. Leontief inverse heatmap (sequential single-hue ramp + color legend)
    try_save("leontief_heatmap.svg") do
        plot_result(leontief(load_example(:wiot)))
    end

    # 65b. B&F shock curve — io_baqaee_farhi.md (Agriculture, ±40%, 9 points)
    try_save("bf_shock_curve.svg") do
        net = production_network(load_example(:wiot); theta=0.5, sigma=0.9)
        plot_result(bf_shock_curve(net, "Agriculture"; range=(-0.4, 0.4), n_points=9))
    end

    # 66. TimeSeriesData correlation heatmap (view=:correlation)
    try_save("data_timeseries_corr.svg") do
        if use_real
            cv = [v for v in ["INDPRO", "CPIAUCSL", "FEDFUNDS", "UNRATE", "M2SL",
                              "GS10", "PAYEMS", "TB3MS"] if v in varnames(fred_gm)]
            Xc = to_matrix(apply_tcode(fred_gm[:, cv]))
            gc = [j for j in 1:size(Xc, 2) if !any(isnan, Xc[:, j])]
            TimeSeriesData(_clean_rows(Xc[:, gc]); varnames=cv[gc])
        else
            d_ts
        end |> d -> plot_result(d; view=:correlations)
    end

    # 67. Binscatter with controls (CrossSectionData view=:binscatter)
    try_save("binscatter.svg") do
        rng = Xoshiro(65); nbc = 800
        xb = randn(rng, nbc); zb = randn(rng, nbc)
        yb = 0.7 .* xb .+ 0.4 .* zb .+ randn(rng, nbc)
        csb = CrossSectionData(hcat(xb, yb, zb); varnames=["schooling", "wage", "ability"])
        plot_result(csb; view=:binscatter, x="schooling", y="wage", controls=["ability"])
    end

    # 68. MCMC trace (BVAR posterior draws, view=:trace)
    try_save("mcmc_trace.svg") do
        plot_result(post; view=:trace, params=[1, 2, 3])
    end

    # 69. Prior/posterior overlap diagnostic (identification screen)
    try_save("prior_posterior.svg") do
        o = MEM.PriorPosteriorOverlap{Float64}([:β, :α, :δ, :ρ, :σ],
                [0.28, 0.62, 0.91, 0.45, 0.83], [false, false, true, false, true], 0.8)
        plot_result(o)
    end

    # ===================================================================
    # Page-faithful assets. Each block reproduces the owning page's own
    # @setup data exactly, so the embedded figure matches the numbers the
    # page quotes (docrule "Embedding Plot Iframes", plotrule Docs Rules).
    # ===================================================================
    println("\n-- page-faithful assets --")

    # 70. MIDAS weight curve — midas.md (quarterly GDP on six monthly IP lags)
    try_save("midas_weights.svg") do
        ip_monthly = vec(to_matrix(apply_tcode(fred_md[:, ["INDPRO"]]))) .* 100
        gdp_all    = vec(to_matrix(apply_tcode(fred_qd[:, ["GDPC1"]]))) .* 100
        gdp_q = gdp_all[1:end-1][end-119:end]
        ip_m  = ip_monthly[1:end-3][end-359:end]
        plot_result(estimate_midas(gdp_q, ip_m; m=3, K=6, weights=:expalmon, p_ar=1);
                    view=:weights)
    end

    # 71. Forecast-accuracy ranking — forecast_evaluation.md (80-quarter
    #     pseudo-out-of-sample race on GDP growth through 2019Q4). One metric,
    #     ranked: the all-metrics grouped bar puts MAPE (~163) and MAE (~0.4)
    #     on one linear axis, which hides six of the eight metrics.
    try_save("fceval_rmse.svg") do
        gdp_fe = vec(to_matrix(apply_tcode(fred_qd[:, ["GDPC1"]]))) .* 100
        gdp_fe = gdp_fe[1:243]
        f_ar, f_rw, f_mean = Float64[], Float64[], Float64[]
        for t in (length(gdp_fe) - 79):length(gdp_fe)
            train = gdp_fe[1:t-1]
            push!(f_ar, forecast(estimate_ar(train, 2), 1).forecast[1])
            push!(f_rw, train[end])
            push!(f_mean, mean(train))
        end
        plot_result(forecast_evaluate(gdp_fe[end-79:end], hcat(f_ar, f_rw, f_mean);
                    model_names=["AR(2)", "Random walk", "Mean"]); metric="RMSE")
    end

    # 72-74. Nonlinear models — nonlinear.md.
    begin
        rng_nl = Xoshiro(20240716)
        n_nl = 400
        y_nl = zeros(n_nl)
        for t in 2:n_nl
            y_nl[t] = y_nl[t-1] <= 0.0 ? 0.6 + 0.5 * y_nl[t-1] + 0.4 * randn(rng_nl) :
                                         -0.6 - 0.4 * y_nl[t-1] + 0.4 * randn(rng_nl)
        end
        try_save("nonlinear_regimes.svg") do
            plot_result(estimate_setar(y_nl, 1; d=1); view=:regimes)
        end
        try_save("nonlinear_star_transition.svg") do
            plot_result(estimate_star(y_nl, 1; d=1, type=:lstr1); view=:transition)
        end
        try_save("nonlinear_ms_probabilities.svg") do
            g_gnp = vec(load_example(:gnp_hamilton).data)
            plot_result(estimate_ms_ar(g_gnp, 4); view=:probabilities)
        end
    end

    # 75-76. Ordered & multinomial coefficients — ordered_multinomial.md
    begin
        mroz_om = load_example(:mroz)
        supply_om = [h == 0 ? 1 : h < 1000 ? 2 : h < 2000 ? 3 : 4
                     for h in mroz_om[:, "hours"]]
        Xo_om = hcat(mroz_om[:, "nwifeinc"], mroz_om[:, "educ"], mroz_om[:, "exper"],
                     mroz_om[:, "age"], mroz_om[:, "kidslt6"])
        onames_om = ["nwifeinc", "educ", "exper", "age", "kidslt6"]
        try_save("ordered_coef.svg") do
            plot_result(estimate_ologit(supply_om, Xo_om; varnames=onames_om))
        end
        try_save("mlogit_coef.svg") do
            plot_result(estimate_mlogit(supply_om, hcat(ones(mroz_om.N_obs), Xo_om);
                        varnames=["(Intercept)"; onames_om]))
        end
    end

    # 77-78. FAVAR — favar.md
    begin
        fav_names = ["INDPRO", "CPIAUCSL", "UNRATE", "M2SL", "FEDFUNDS", "TB3MS", "GS10"]
        X_fav = to_matrix(apply_tcode(fred_md[:, fav_names]))
        X_fav = X_fav[all.(isfinite, eachrow(X_fav)), :]
        X_fav = X_fav[end-59:end, :]
        favar_m = estimate_favar(X_fav, [5], 2, 2; panel_varnames=fav_names)
        save("favar_factors.svg", plot_result(favar_m))
        save("favar_panel_irf.svg", plot_result(irf(favar_m, 20; method=:cholesky, space=:panel); shock="FEDFUNDS", ncols=3))
    end

    # 79. GSADF bubble monitor
    try_save("bubble_monitor.svg") do
        rng_b = Xoshiro(7)
        price_b = zeros(160)
        for t in 2:160
            price_b[t] = (70 <= t <= 110 ? 1.05 : 1.0) * price_b[t-1] + randn(rng_b)
        end
        plot_result(test_gsadf(price_b; lags=0, n_sim=199, rng=Xoshiro(70)))
    end

    # 80. Panel fixed-effects coefficients — panel_reg.md (PWT growth regression)
    try_save("panel_reg_coef.svg") do
        df_pwt = DataFrame(pwt.data, pwt.varnames)
        df_pwt.country = pwt.group_names[pwt.group_id]
        df_pwt.year = pwt.time_id
        valid_pwt = .!isnan.(df_pwt.rgdpna) .& .!isnan.(df_pwt.rkna) .&
                    .!isnan.(df_pwt.emp) .& .!isnan.(df_pwt.pop) .&
                    .!isnan.(df_pwt.hc) .& .!isnan.(df_pwt.labsh) .&
                    .!isnan.(df_pwt.csh_i) .&
                    (df_pwt.emp .> 0) .& (df_pwt.pop .> 0) .&
                    (df_pwt.rgdpna .> 0) .& (df_pwt.rkna .> 0)
        df_pwt = df_pwt[valid_pwt, :]
        df_pwt.lngdppc = log.(df_pwt.rgdpna ./ df_pwt.pop)
        df_pwt.lnk = log.(df_pwt.rkna ./ df_pwt.emp)
        plot_result(estimate_panel_reg(xtset(df_pwt, :country, :year), :lngdppc, [:hc, :lnk]))
    end

    # ===================================================================
    # Policy-counterfactual plots
    # ===================================================================
    println("\n-- Policy counterfactual assets --")

    begin
        cf_spec = @model CFNKDoc begin
            @parameters begin
                β = 0.99
                κ = 0.1
                σ = 1.0
                φπ = 1.5
            end
            @variables π, y, i
            @shocks begin
                eps_i ~ Normal(0, 1.0)
                eps_d ~ Normal(0, 1.0)
            end
            @equations begin
                :nkpc => π[t] = β * 𝔼[π[t+1]] + κ * y[t]
                :is   => y[t] = 𝔼[y[t+1]] - σ * (i[t] - 𝔼[π[t+1]]) + eps_d[t]
                :tr   => i[t] = φπ * π[t] + eps_i[t]
            end
        end
        Hcf = 16
        ce_cf = policy_news_matrix(cf_spec, :eps_i, [:infl => :π, :ygap => :y],
                                   [:rate => :i]; H=Hcf)
        base_cf = baseline_path(irf(solve(cf_spec), Hcf), "eps_d",
                                [:infl => "π", :ygap => "y"], [:rate => "i"]; H=Hcf)
        peg = rate_peg_rule(Hcf; outcomes=[:infl, :ygap], instruments=[:rate])
        pc_cf = counterfactual_rule(base_cf, ce_cf, peg)
        save("cf_counterfactual.svg", plot_result(pc_cf; title="Rate-peg counterfactual (NK news menu)"))

        loss_cf = policy_loss([:infl, :ygap], Hcf; lambda=[1.0, 0.25], beta=0.99)
        sdg = MacroEconometricModels._suppress_warnings() do
            ce_thin = PolicyCausalEffects(outcomes=[:infl, :ygap], instruments=[:rate],
                                          Theta_x=[ce_cf.Theta_x[1][:, 1:2], ce_cf.Theta_x[2][:, 1:2]],
                                          Theta_z=[ce_cf.Theta_z[1][:, 1:2]])
            spanning_diagnostic(base_cf, ce_thin, ce_cf, loss_cf)
        end
        save("cf_spanning.svg", plot_result(sdg))

        fs_cf = forecast_sufficiency(solve(cf_spec), [:π, :y]; H=24)
        save("cf_sufficiency.svg", plot_result(fs_cf))
    end

    begin
        # OPP sequence fan over synthetic decision dates
        rngc = Xoshiro(22)
        Hq = 8
        Txq = randn(rngc, Hq, 2)
        noises = 0.08 .* randn(rngc, 40)
        Dxq = cat((Txq .* (1 + e) for e in noises)...; dims=3)
        ce_q = PolicyCausalEffects(outcomes=[:u], Theta_x=[Txq], Theta_x_draws=[Dxq])
        loss_q = policy_loss([:u], Hq; lambda=[1.0])
        fcs = [MacroEconometricModels.PolicyForecast{Float64}([:u], [randn(rngc, Hq)],
                                                              nothing, Hq, "t$q")
               for q in 1:12]
        sq_q = opp_sequence(fcs, ce_q, loss_q; n_sim=200, rng=Xoshiro(23))
        save("cf_opp_sequence.svg", plot_result(sq_q; view=:fan,
                                                 title="OPP sequence with 60/75/90% fans"))

        # second moments under strict inflation targeting (synthetic Wold)
        wold_q = MacroEconometricModels.WoldRepresentation{Float64}(
            permutedims(cat(([0.6^h .* Matrix{Float64}(I, 3, 3) .+
                              0.1 .* 0.5^h .* ones(3, 3) for h in 0:29])...; dims=3),
                        (3, 1, 2)),
            Matrix{Float64}(I, 3, 3), ["u", "infl", "rate"], nothing)
        ce_m = PolicyCausalEffects(outcomes=[:u, :infl], instruments=[:rate],
                                   Theta_x=[randn(rngc, 30, 2), randn(rngc, 30, 2)],
                                   Theta_z=[randn(rngc, 30, 2)])
        cm_q = MacroEconometricModels._suppress_warnings() do
            counterfactual_moments(wold_q, ce_m,
                                   inflation_target_rule(30; pi_var=:infl,
                                                         outcomes=[:u, :infl],
                                                         instruments=[:rate]);
                                   outcomes=[:u => 1, :infl => 2],
                                   instruments=[:rate => 3],
                                   warn_invertibility=false)
        end
        save("cf_moments.svg", plot_result(cm_q; title="Volatility under strict inflation targeting"))
    end

    # 79-89. IO pages
    println("\n-- IO page-faithful assets --")
    begin
        io_w = load_example(:wiot)
        save("io_multipliers.svg", plot_result(io_multipliers(io_w; kind=:output, closed=false)))
        save("io_linkages.svg", plot_result(io_linkages(io_w)))
        save("io_price_model.svg", plot_result(io_price_model(io_w; dva=Dict("Agriculture" => 0.10))))
        save("io_impact.svg", plot_result(io_impact(io_w, Dict("Agriculture" => 1.0))))
        save("io_network_stats.svg", plot_result(io_network_stats(io_w)))

        net_bf = production_network(io_w; theta=0.5, sigma=0.9)
        save("bf_local.svg", plot_result(baqaee_farhi(net_bf)))
        save("bf_elasticities.svg", plot_result(bf_elasticities(net_bf)))
        net_w = production_network(io_w; mu=[1.25, 1.10])
        save("bf_network_wedges.svg", plot_result(net_w))
        save("bf_wedge_decomp.svg", plot_result(bf_wedge_decomp(net_w; dlogA=[0.05, 0.0])))
        save("bf_misalloc.svg", plot_result(bf_misallocation(net_w)))

        Z_kww = [50.0 50.0; 0.0 0.0]
        Y_kww = [30.0 20.0; 50.0 0.0]
        va_kww = reshape([100.0, 0.0], 1, 2)
        io_kww = IOData(Z_kww, Y_kww, va_kww;
                        sectors=["A_goods", "B_goods"], regions=["A", "B"],
                        fd_cats=["A_fd", "B_fd"], va_cats=["VA"])
        save("io_kww_decomp.svg", plot_result(export_decomposition(io_kww, "A")))
        add_extension!(io_kww, "CO2", [10.0 0.0]; stressors=["CO2"], unit=["kt"])
        save("io_regional_footprint.svg", plot_result(io_footprint(io_kww, "CO2"; by=:region)))
    end

    # 90-92. Priority dispatch assets
    println("\n-- Priority dispatch assets --")
    begin
        rng_tv = Xoshiro(9681)
        tvp = TVPVARPosterior{Float64}(
            0.05 .* randn(rng_tv, 12, 36, 10),
            0.05 .* randn(rng_tv, 12, 36, 1),
            -0.5 .+ 0.25 .* randn(rng_tv, 12, 36, 2),
            fill(0.01, 12, 10, 10), fill(0.01, 12, 1, 1), fill(0.02, 12, 2),
            randn(rng_tv, 40, 2), 2, 2, 36, 2, true, true, ["Output Growth", "Inflation"],
            nothing,
        )
        save("tvpvar_volatility.svg", plot_result(tvp; title="TVP-VAR Stochastic Volatility"))
        rng_qv = Xoshiro(9682)
        Y_q = randn(rng_qv, 100, 2)
        qv = estimate_qvar(Y_q, 1, [0.10, 0.25, 0.50, 0.75, 0.90]; seed=42)
        save("qvar_coefficients.svg", plot_result(qv; eq=1))
        ar_ci = AndersonRubinCI{Float64}(
            [(-0.45, 0.25), (0.85, 1.35)], false, false, true, 0.95, 3.841,
            -0.8, 1.6, -0.05, 0.75, 0.35, 1, :chi2, "Education Return",
        )
        save("anderson_rubin_ci.svg", plot_result(ar_ci))
    end

    println("\nDone! Generated $(length(readdir(PLOT_DIR))) SVG files in $PLOT_DIR")
end

main()
