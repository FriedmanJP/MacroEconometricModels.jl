# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using MacroEconometricModels, Test, Random

const M = MacroEconometricModels

@testset "Bibliographic References & License Reporting" begin
    # =================================================================
    # refs() Returns String (Issue #16)
    # =================================================================
    @testset "refs() prints to stdout (#530)" begin
        rng = Xoshiro(7123)  # DGP-01: explicit rng
        Y = randn(rng, 100, 3)
        model = estimate_var(Y, 2)

        # one-arg refs() prints (like report()) and returns nothing
        result = sprint(io -> refs(io, model))
        @test result isa String
        @test !isempty(result)
        @test occursin("Sims", result) || occursin("Lütkepohl", result) || length(result) > 10
        @test refs(model) === nothing

        # BibTeX format
        bib = sprint(io -> refs(io, model; format=:bibtex))
        @test bib isa String
        @test occursin("@", bib)

        # Multiple formats
        for fmt in (:text, :bibtex, :html, :latex)
            r = sprint(io -> refs(io, model; format=fmt))
            @test r isa String
            @test !isempty(r)
        end
    end


    # =================================================================
    # refs() comprehensive format and dispatch
    # =================================================================
    @testset "refs() comprehensive format and dispatch" begin
        rng = Xoshiro(7132)  # DGP-01: explicit rng
        # Symbol dispatch
        r = sprint(io -> refs(io, :johansen))
        @test r isa String
        @test !isempty(r)

        # All four formats for various types
        Y = randn(rng, 100, 3)
        lp = estimate_lp(Y, 1, 8)
        for fmt in (:text, :latex, :bibtex, :html)
            r = sprint(io -> refs(io, lp; format=fmt))
            @test r isa String
            @test !isempty(r)
        end

        # refs for BVAR posterior
        post = estimate_bvar(Y, 2; n_draws=50)
        r = sprint(io -> refs(io, post))
        @test r isa String
        @test !isempty(r)

        # refs for filter types
        y = cumsum(randn(rng, 200))
        for f in [filter_hp(y), filter_hamilton(y)]
            r = sprint(io -> refs(io, f))
            @test r isa String
            @test !isempty(r)
        end

        # LaTeX format should have \bibitem
        r_latex = sprint(io -> refs(io, estimate_var(Y, 2); format=:latex))
        @test occursin("\\bibitem", r_latex)

        # BibTeX format should have @article or @book
        r_bib = sprint(io -> refs(io, estimate_var(Y, 2); format=:bibtex))
        @test occursin("@article", r_bib) || occursin("@book", r_bib)

        # HTML format should have <p> tags
        r_html = sprint(io -> refs(io, estimate_var(Y, 2); format=:html))
        @test occursin("<p>", r_html)

        # refs for ARIMA models
        ar = estimate_ar(randn(rng, 200), 2)
        r = sprint(io -> refs(io, ar; format=:bibtex))
        @test r isa String
        @test !isempty(r)

        # refs for volatility models
        gm = estimate_garch(randn(rng, 300), 1, 1)
        r = sprint(io -> refs(io, gm))
        @test r isa String
        @test !isempty(r)

        # refs for unit root tests
        adf_r = test_adf(randn(rng, 200))
        r = sprint(io -> refs(io, adf_r))
        @test r isa String
    end

    # =================================================================
    # _delatex() Unicode replacements
    # =================================================================
    @testset "_delatex() Unicode replacements" begin
        rng = Xoshiro(7133)  # DGP-01: explicit rng
        @test MacroEconometricModels._delatex("L\\\"utkepohl") == "Lütkepohl"
        @test MacroEconometricModels._delatex("Jord\\'e") == "Jordé"
        @test MacroEconometricModels._delatex("em---dash") == "em\u2014dash"
        @test MacroEconometricModels._delatex("en--dash") == "en\u2013dash"
        @test MacroEconometricModels._delatex("\\&") == "&"
        @test MacroEconometricModels._delatex("{braces}") == "braces"
    end


    @testset "API-06 (#1028): refs() format validation & warranty/conditions" begin
        # 1. refs() strict format validation (4 canonical formats only)
        for fmt in (:text, :latex, :html, :bibtex)
            s = sprint(io -> refs(io, :garch; format=fmt))
            @test !isempty(strip(s))
        end
        for bad_fmt in (:apa, :plain, :bogus)
            @test_throws ArgumentError refs(IOBuffer(), :garch; format=bad_fmt)
        end

        # 2. warranty(io) & conditions(io) write to IO and return nothing
        io_w = IOBuffer()
        @test warranty(io_w) === nothing
        @test occursin("WARRANTY", uppercase(String(take!(io_w))))
        io_c = IOBuffer()
        @test conditions(io_c) === nothing
        cond_txt = uppercase(String(take!(io_c)))
        @test occursin("CONVEYING", cond_txt) && occursin("LICENSE", cond_txt)

    end

    # =========================================================================
    # 4. summary_refs.jl — refs() dispatches for new types, format functions
    # =========================================================================
    @testset "refs.jl — _delatex" begin
        @test M._delatex("L\\\"utkepohl") == "L\u00fctkepohl"
        @test M._delatex("\\&") == "&"
        @test M._delatex("em---dash") == "em\u2014dash"
        @test M._delatex("en--dash") == "en\u2013dash"
        @test M._delatex("{braces}") == "braces"
    end

    @testset "refs.jl — 4 formats on VARModel" begin
        rng = Random.Xoshiro(9050)
        Y = randn(rng, 100, 3)
        m = estimate_var(Y, 2)
        for fmt in (:text, :latex, :bibtex, :html)
            r = sprint(io -> refs(io, m; format=fmt))
            @test r isa String
            @test !isempty(r)
        end
        # Spot-check format-specific content
        @test occursin("\\bibitem", sprint(io -> refs(io, m; format=:latex)))
        @test occursin("@article", sprint(io -> refs(io, m; format=:bibtex))) || occursin("@book", sprint(io -> refs(io, m; format=:bibtex)))
        @test occursin("<p>", sprint(io -> refs(io, m; format=:html)))
    end

    @testset "refs.jl — symbol dispatch" begin
        r = sprint(io -> refs(io, :johansen))
        @test r isa String
        @test !isempty(r)

        r2 = sprint(io -> refs(io, :fastica; format=:bibtex))
        @test occursin("@article", r2)

        r3 = sprint(io -> refs(io, :gensys; format=:latex))
        @test occursin("Sims", r3)
    end

    @testset "refs.jl — AndrewsResult" begin
        rng = Random.Xoshiro(9051)
        y = randn(rng, 200)
        X = hcat(ones(200), randn(rng, 200))
        ar = test_andrews(y, X; test=:supwald)
        for fmt in (:text, :bibtex)
            r = sprint(io -> refs(io, ar; format=fmt))
            @test r isa String
            @test !isempty(r)
        end
    end

    @testset "refs.jl — BaiPerronResult" begin
        rng = Random.Xoshiro(9052)
        y = randn(rng, 200)
        X = hcat(ones(200), randn(rng, 200))
        bp = test_bai_perron(y, X; max_breaks=2, trimming=0.15)
        r = sprint(io -> refs(io, bp))
        @test occursin("Bai", r)
    end

    @testset "refs.jl — PANICResult" begin
        rng = Random.Xoshiro(9053)
        X = randn(rng, 100, 10)
        pr = test_panic(X; r=2)
        for fmt in (:text, :html)
            r = sprint(io -> refs(io, pr; format=fmt))
            @test r isa String
            @test !isempty(r)
        end
    end

    @testset "refs.jl — PesaranCIPSResult" begin
        rng = Random.Xoshiro(9054)
        X = randn(rng, 100, 10)
        pc = test_pesaran_cips(X; lags=1)
        r = sprint(io -> refs(io, pc))
        @test occursin("Pesaran", r)
    end

    @testset "refs.jl — MoonPerronResult" begin
        rng = Random.Xoshiro(9055)
        X = randn(rng, 100, 10)
        mp = test_moon_perron(X; r=2)
        r = sprint(io -> refs(io, mp))
        @test occursin("Moon", r)
    end

    @testset "refs.jl — FactorBreakResult" begin
        rng = Random.Xoshiro(9056)
        X = randn(rng, 200, 20)
        fb = test_factor_break(X, 3)
        for fmt in (:text, :latex, :bibtex, :html)
            r = sprint(io -> refs(io, fb; format=fmt))
            @test r isa String
            @test !isempty(r)
        end
    end

    @testset "refs.jl — FactorModel refs" begin
        rng = Random.Xoshiro(9057)
        X = randn(rng, 200, 20)
        fm = estimate_factors(X, 3)
        r = sprint(io -> refs(io, fm))
        @test occursin("Bai", r) || occursin("Stock", r)
    end

    @testset "refs.jl — LP types refs" begin
        rng = Random.Xoshiro(9058)
        Y = randn(rng, 100, 3)
        lp = estimate_lp(Y, 1, 8; lags=2)
        r = sprint(io -> refs(io, lp))
        @test occursin("Jord", r)

        slp = estimate_structural_lp(Y, 8; method=:cholesky, lags=2)
        r2 = sprint(io -> refs(io, slp))
        @test r2 isa String
    end

    @testset "refs.jl — Volatility refs" begin
        rng = Random.Xoshiro(9059)
        y = randn(rng, 300)
        arch_m = estimate_arch(y, 1)
        garch_m = estimate_garch(y, 1, 1)
        egarch_m = estimate_egarch(y, 1, 1)
        gjr_m = estimate_gjr_garch(y, 1, 1)

        @test occursin("Engle", sprint(io -> refs(io, arch_m)))
        @test occursin("Bollerslev", sprint(io -> refs(io, garch_m)))
        @test occursin("Nelson", sprint(io -> refs(io, egarch_m)))
        @test occursin("Glosten", sprint(io -> refs(io, gjr_m)))
    end

    @testset "refs.jl — Filter refs" begin
        rng = Random.Xoshiro(9060)
        y = cumsum(randn(rng, 200))
        @test !isempty(sprint(io -> refs(io, filter_hp(y))))
        @test !isempty(sprint(io -> refs(io, filter_hamilton(y))))
        @test !isempty(sprint(io -> refs(io, filter_beveridge_nelson(y))))
        @test !isempty(sprint(io -> refs(io, filter_baxter_king(y))))
        @test !isempty(sprint(io -> refs(io, filter_boosted_hp(y))))
    end

    @testset "refs.jl — DSGE type refs" begin
        spec = @model DispCovMod3 begin
            @parameters rho = 0.9
            @variables y
            @shocks e
            @equations begin
                y[t] = rho * y[t-1] + e[t]
            end
        end
        spec = compute_steady_state(spec)
        sol = solve(spec; method=:gensys)
        r = sprint(io -> refs(io, sol))
        @test occursin("Sims", r)
        r2 = sprint(io -> refs(io, spec))
        @test r2 isa String
    end

    @testset "refs.jl — OccBin refs via symbol" begin
        r = sprint(io -> refs(io, :occbin))
        @test occursin("Guerrieri", r)
    end

    @testset "refs.jl — VECM refs" begin
        rng = Random.Xoshiro(9062)
        Y = cumsum(randn(rng, 150, 3), dims=1)
        vecm = estimate_vecm(Y, 2; rank=1)
        r = sprint(io -> refs(io, vecm))
        @test occursin("Johansen", r) || occursin("Engle", r)
    end

    @testset "refs.jl — Nowcast refs" begin
        rng = Random.Xoshiro(9063)
        nM = 4; nQ = 1
        Y_nc = randn(rng, 100, nM + nQ)
        Y_nc[end, end] = NaN
        dfm_nc = estimate_nowcast_dfm(Y_nc, nM, nQ; r=2, p=1)
        r = sprint(io -> refs(io, dfm_nc))
        @test r isa String
        @test !isempty(r)
    end

    @testset "refs.jl — DiD refs via symbol" begin
        r = sprint(io -> refs(io, :callaway_santanna))
        @test occursin("Callaway", r)

        r2 = sprint(io -> refs(io, :twfe))
        @test occursin("Goodman", r2) || occursin("Bacon", r2)
    end

    @testset "refs.jl — ARIMA refs" begin
        rng = Random.Xoshiro(9064)
        y = randn(rng, 200)
        ar = estimate_ar(y, 2)
        r = sprint(io -> refs(io, ar))
        @test occursin("Box", r)
    end

    @testset "refs.jl — Granger refs" begin
        r = sprint(io -> refs(io, :granger))
        @test occursin("Granger", r)
    end

    @testset "refs.jl — _format_ref with book and article" begin
        # Article
        ref_article = M._REFERENCES[:sims1980]
        io = IOBuffer()
        M._format_ref_text(io, ref_article)
        @test occursin("Sims", String(take!(io)))

        io = IOBuffer()
        M._format_ref_latex(io, ref_article)
        @test occursin("\\bibitem", String(take!(io)))

        io = IOBuffer()
        M._format_ref_bibtex(io, ref_article)
        @test occursin("@article", String(take!(io)))

        io = IOBuffer()
        M._format_ref_html(io, ref_article)
        @test occursin("<p>", String(take!(io)))

        # Book
        ref_book = M._REFERENCES[:lutkepohl2005]
        io = IOBuffer()
        M._format_ref_text(io, ref_book)
        out = String(take!(io))
        @test occursin("Springer", out)
        @test occursin("ISBN", out)

        io = IOBuffer()
        M._format_ref_latex(io, ref_book)
        @test occursin("\\textit{", String(take!(io)))

        io = IOBuffer()
        M._format_ref_bibtex(io, ref_book)
        out = String(take!(io))
        @test occursin("@book", out)
        @test occursin("publisher", out)

        io = IOBuffer()
        M._format_ref_html(io, ref_book)
        @test occursin("<em>", String(take!(io)))
    end

    @testset "refs.jl — _format_ref dispatcher" begin
        ref = M._REFERENCES[:sims1980]
        io = IOBuffer()
        M._format_ref(io, ref, :text)
        @test !isempty(String(take!(io)))

        io = IOBuffer()
        M._format_ref(io, ref, :latex)
        @test !isempty(String(take!(io)))

        io = IOBuffer()
        M._format_ref(io, ref, :bibtex)
        @test !isempty(String(take!(io)))

        io = IOBuffer()
        M._format_ref(io, ref, :html)
        @test !isempty(String(take!(io)))

        @test_throws ArgumentError M._format_ref(IOBuffer(), ref, :unknown)
    end

    @testset "refs.jl — incollection entry type" begin
        # Test a reference with :incollection entry type
        ref = M._REFERENCES[:gretton2005]
        io = IOBuffer()
        M._format_ref_bibtex(io, ref)
        out = String(take!(io))
        @test occursin("@incollection", out)
        @test occursin("booktitle", out)
    end

    @testset "refs.jl — error handling" begin
        @test_throws ArgumentError refs(:nonexistent_method_xyz)
        @test_throws ArgumentError M._format_ref(IOBuffer(), M._REFERENCES[:sims1980], :badformat)
    end

    @testset "refs.jl — Panel VAR refs" begin
        r = sprint(io -> refs(io, :pvar))
        @test occursin("Holtz-Eakin", r) || occursin("Arellano", r)
    end

    @testset "refs.jl — GMM/SMM refs" begin
        rng = Random.Xoshiro(9065)
        data_gmm = randn(rng, 200, 3)
        g = (theta, data) -> data[:, 2:3] .* (data[:, 1] .- theta[1])
        gmm_m = estimate_gmm(g, [0.0], data_gmm)
        r = sprint(io -> refs(io, gmm_m))
        @test occursin("Hansen", r)
    end

    @testset "refs.jl — BayesianDSGE refs via symbol" begin
        r = sprint(io -> refs(io, :estimate_dsge_bayes))
        @test occursin("Herbst", r) || occursin("Schorfheide", r)
    end

    @testset "refs.jl — Normality test refs" begin
        r = sprint(io -> refs(io, :jarque_bera))
        @test occursin("Jarque", r)

        r2 = sprint(io -> refs(io, :doornik_hansen))
        @test occursin("Doornik", r2)
    end

end
