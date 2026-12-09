# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# DIAG-06 (#983): Automated codebase diagnostic hygiene, GPL-3.0-only header,
# zero maxlog / bare error() / @assert / solver println, trademark hygiene,
# and runtime regression gate.

using Test
using MacroEconometricModels
using DataFrames
using Logging
using Random
using Statistics

const _DIAG_MEM = MacroEconometricModels

# Char-based scanner that strips `#` comments, triple-quoted `"""..."""`
# docstrings, and string-literal contents while tracking state across lines.
# Keeps identifier/call syntax intact for static code checks.
function _strip_code_tokens(line::String, in_triple::Bool)
    cs = collect(line)
    out = IOBuffer()
    i, n = 1, length(cs)
    in_str = false
    rest(k, len) = k + len - 1 <= n ? String(cs[k:(k + len - 1)]) : ""
    while i <= n
        c = cs[i]
        if in_triple
            if rest(i, 3) == "\"\"\""
                in_triple = false
                i += 3
            else
                i += 1
            end
        elseif in_str
            if c == '\\'
                i += 2
            elseif c == '"'
                write(out, '"')
                in_str = false
                i += 1
            else
                i += 1
            end
        elseif rest(i, 3) == "\"\"\""
            in_triple = true
            i += 3
        elseif c == '"'
            write(out, '"')
            in_str = true
            i += 1
        elseif c == '#'
            break
        else
            write(out, c)
            i += 1
        end
    end
    return String(take!(out)), in_triple
end

function _collect_jl_files(root::AbstractString)
    out = String[]
    for (dir, _, files) in walkdir(root)
        for f in sort(files)
            endswith(f, ".jl") && push!(out, joinpath(dir, f))
        end
    end
    return sort!(out)
end

const _DIAG_TRADEMARK_RE = r"\bStata\b(?!\s+Journal)|\bEViews\b|\bMATLAB\b|\bGretl\b|\bOxMetrics\b|\bSPSS\b|\bMicrofit\b|\bPcGive\b|\bMinitab\b|\bSHAZAM\b|\bLIMDEP\b|\bNLOGIT\b"i

@testset "DIAG-06 (#983): Diagnostic & Codebase Hygiene Gate" begin
    repo_root = dirname((isdefined(Main, :TEST_ROOT) ? Main.TEST_ROOT : let d = @__DIR__; while !isfile(joinpath(d, "runtests.jl")) && dirname(d) != d; d = dirname(d); end; d; end))
    src_files = _collect_jl_files(joinpath(repo_root, "src"))
    ext_files = isdir(joinpath(repo_root, "ext")) ? _collect_jl_files(joinpath(repo_root, "ext")) : String[]
    all_files = vcat(src_files, ext_files)

    @testset "1. GPL-3.0-only license header across all src/ & ext/" begin
        missing_headers = String[]
        forbidden_or_later = String[]
        for path in all_files
            rel = relpath(path, repo_root)
            head = read(path, String)
            first_chunk = first(head, 800)
            occursin("# Licensed under GPL-3.0-only. See LICENSE for details.", first_chunk) ||
                push!(missing_headers, rel)
            occursin("GPL-3.0-or-" * "later", head) &&
                push!(forbidden_or_later, rel)
        end
        @test isempty(missing_headers)
        @test isempty(forbidden_or_later)
    end

    @testset "2-5. Zero bare error()/ErrorException, @assert, maxlog=, and solver println" begin
        err_hits = String[]
        assert_hits = String[]
        maxlog_hits = String[]
        println_hits = String[]

        for path in all_files
            rel = relpath(path, repo_root)
            in_triple = false
            for (lineno, raw) in enumerate(eachline(path))
                code, in_triple = _strip_code_tokens(raw, in_triple)
                isempty(strip(code)) && continue
                if occursin(r"(?<![\w.])error\s*\(|\bErrorException\s*\(", code)
                    push!(err_hits, "$rel:$lineno")
                end
                if occursin(r"@assert\b", code)
                    push!(assert_hits, "$rel:$lineno")
                end
                if occursin(r"\bmaxlog\s*=", code)
                    push!(maxlog_hits, "$rel:$lineno")
                end
                m = match(r"\bprintln\s*\((.*)", code)
                if m !== nothing
                    arg = strip(m.captures[1])
                    is_stream = isempty(arg) || startswith(arg, ")") ||
                                startswith(arg, "io") || startswith(arg, "buf") ||
                                startswith(arg, "stdout") || startswith(arg, "stderr") ||
                                startswith(arg, "\"\"")
                    # Interactive GPL warranty/conditions/startup notices in module entrypoint / license_notices.jl
                    if !is_stream && !(rel in ("src/MacroEconometricModels.jl", "src/license_notices.jl"))
                        push!(println_hits, "$rel:$lineno")
                    end
                end
            end
        end

        @test isempty(err_hits)
        @test isempty(assert_hits)
        @test isempty(maxlog_hits)
        @test isempty(println_hits)
    end

    @testset "6. Zero proprietary software trademarks across src/ & ext/" begin
        tm_hits = String[]
        for path in all_files
            rel = relpath(path, repo_root)
            for (lineno, raw) in enumerate(eachline(path))
                occursin(_DIAG_TRADEMARK_RE, raw) && push!(tm_hits, "$rel:$lineno")
            end
        end
        @test isempty(tm_hits)
    end

    @testset "Runtime Diagnostic Behavioral Gate" begin
        rng = Xoshiro(98301)

        # 1. Non-convergent estimator warns on every repeated call (1..5), zero maxlog muting
        n = 60
        X_lc = hcat(ones(n), randn(rng, n))
        y_bin = Float64.(X_lc[:, 2] .> 0)
        for call_idx in 1:5
            m_nc = @test_logs (:warn, r"did not converge") match_mode = :any estimate_logit(y_bin, X_lc; max_iter=1)
            @test !m_nc.converged
        end

        # 2. Non-convergent QuantileRegModel show()/report() emit 0 @warn while displaying banner
        y_cont = 1.0 .+ 2.0 .* X_lc[:, 2] .+ 0.3 .* randn(rng, n)
        mq_nc = @test_logs (:warn, r"did not converge") estimate_qreg(y_cont, X_lc, 0.5; max_iter=1)
        @test !all(mq_nc.converged)
        show_str = @test_nowarn sprint(show, mq_nc)
        rep_str = @test_nowarn sprint(report, mq_nc)
        @test occursin("WARNING", uppercase(show_str))
        @test occursin("WARNING", uppercase(rep_str))

        # 3. Collinear OLS, panel FE, and DiD omission + SingularSystemError with :error
        d1 = randn(rng, n)
        d2 = randn(rng, n)
        X_col = hcat(ones(n), d1, d2, d1 .+ d2)
        y_col = 1.0 .+ d1 .- d2 .+ 0.2 .* randn(rng, n)
        m_ols = @test_logs (:info, r"Note: .* omitted due to collinearity") estimate_reg(y_col, X_col; varnames=["const", "x1", "x2", "x3"])
        @test m_ols.omitted == [false, false, false, true]
        @test_throws SingularSystemError estimate_reg(y_col, X_col; collinearity=:error)

        N_g = 10; T_p = 6; np = N_g * T_p
        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        px1 = randn(rng, np); px2 = randn(rng, np)
        py = 0.5 .* ids .+ 1.2 .* px1 .- 0.8 .* px2 .+ 0.2 .* randn(rng, np)
        pd_col = xtset(DataFrame(id=ids, t=ts, y=py, x1=px1, x2=px2, x3=px1 .+ px2), :id, :t)
        m_fe = @test_logs (:info, r"Note: .* omitted due to collinearity") estimate_panel_reg(pd_col, :y, [:x1, :x2, :x3]; model=:fe)
        @test m_fe.omitted == [false, false, true]
        @test_throws SingularSystemError estimate_panel_reg(pd_col, :y, [:x1, :x2, :x3]; model=:fe, collinearity=:error)

        tr_col = [ids[i] <= 5 ? 4.0 : 0.0 for i in 1:np]
        pd_did = xtset(DataFrame(id=ids, t=ts, y=py, tr=tr_col, tr_dup=2.0 .* tr_col), :id, :t)
        did_col = estimate_did(pd_did, "y", "tr"; method=:twfe, covariates=["tr_dup"])
        @test any(did_col.omitted)

        # 4. IV underidentification & weak-IV warning
        X_iv = hcat(ones(n), d1, 0.5 .* d1 .+ randn(rng, n))
        @test_throws IdentificationError estimate_iv(y_col, X_iv, hcat(ones(n), d1, zeros(n)); endogenous=[3])
        z_weak = randn(rng, n) # orthogonal to d1/noise => weak instrument
        X_weak = hcat(ones(n), d1, 0.01 .* z_weak .+ randn(rng, n))
        @test_logs (:warn, r"weak instrument"i) match_mode = :any estimate_iv(y_col, X_weak, hcat(ones(n), d1, z_weak); endogenous=[3])

        # 5. Constant-series unit-root DataValidationError
        cvec = ones(60)
        @test_throws DataValidationError test_adf(cvec)
        @test_throws DataValidationError test_pp(cvec)
        @test_throws DataValidationError test_kpss(cvec)

        # 6. Recoverable draw classifier & concrete MacroModelError subtypes
        rde = _DIAG_MEM._is_recoverable_draw_error
        @test !rde(StochasticSingularityError("singular obs"))
        @test !rde(SpecificationError("bad spec"))
        @test !rde(DataValidationError("bad data"))
        @test rde(ConvergenceError("nc"))
        @test rde(SingularSystemError("sing"))
        @test rde(DSGESolveError("bk"))

        instances = [
            ConvergenceError("stalled"; iters=5, max_iter=10, residual=0.1, tol=1e-6),
            IdentificationError("underid"; rank=1, required_rank=2),
            SingularSystemError("collinear"; cond=1e16, collinear_vars=["x3"]),
            SerializationError("bad format"),
            SpecificationError("invalid option"; context="estimate_reg"),
            DataValidationError("missing data"; n_missing=3, columns=["y"]),
            DSGESolveError("indeterminacy"),
            StochasticSingularityError("more obs than shocks"),
        ]
        for err in instances
            @test err isa MacroModelError
            msg = sprint(showerror, err)
            @test !isempty(msg)
            caught = try
                throw(err)
            catch e
                e
            end
            @test caught === err
        end
    end
end
