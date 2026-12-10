# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using LinearAlgebra
using Random
using Statistics

const _suppress_warnings = MacroEconometricModels._suppress_warnings

@testset "DSGE Display Backends & Formatting" begin

@testset "DSGE Display (#57)" begin
    spec = @model DSGEMod125 begin
        @parameters begin
            β = 0.99
            σ = 1.0
            κ = 0.3
            φ_π = 1.5
            φ_y = 0.5
            ρ = 0.8
        end
        @variables y, π, R, d
        @shocks ε_d
        @equations begin
            y[t] = y[t+1] - (1 / σ) * (R[t] - π[t+1]) + d[t]
            π[t] = β * π[t+1] + κ * y[t]
            R[t] = φ_π * π[t] + φ_y * y[t]
            d[t] = ρ * d[t-1] + σ * ε_d[t]
        end
    end

    cspec = MacroEconometricModels._economy_to_compiled_spec(spec; include_steady_state=false)

    # ── _sym_to_latex ──
    @testset "_sym_to_latex" begin
        @test MacroEconometricModels._sym_to_latex(:β) == "\\beta"
        @test MacroEconometricModels._sym_to_latex(:σ) == "\\sigma"
        @test MacroEconometricModels._sym_to_latex(:φ_π) == "\\phi_{\\pi}"
        @test MacroEconometricModels._sym_to_latex(:σ_c) == "\\sigma_{c}"
        @test MacroEconometricModels._sym_to_latex(:A) == "A"
        @test MacroEconometricModels._sym_to_latex(:ρ_d) == "\\rho_{d}"
    end

    # ── _format_num_display ──
    @testset "_format_num_display" begin
        @test MacroEconometricModels._format_num_display(1) == "1"
        @test MacroEconometricModels._format_num_display(1.0) == "1"
        @test MacroEconometricModels._format_num_display(0.99) == "0.99"
        @test MacroEconometricModels._format_num_display(0.3) == "0.3"
    end

    # ── _expr_to_text ──
    @testset "_expr_to_text" begin
        endog = [:y, :π, :R, :d]
        exog = [:ε_d]
        params = [:β, :σ, :κ, :φ_π, :φ_y, :ρ]

        # Simple ref
        @test MacroEconometricModels._expr_to_text(:(y[t]), endog, exog, params) == "y_t"
        @test occursin("t-1", MacroEconometricModels._expr_to_text(:(y[t-1]), endog, exog, params))

        # Forward-looking → E_t
        txt = MacroEconometricModels._expr_to_text(:(y[t+1]), endog, exog, params)
        @test occursin("E_t", txt)
        @test occursin("t+1", txt)

        # Shock with subscript
        txt_shock = MacroEconometricModels._expr_to_text(:(ε_d[t]), endog, exog, params)
        @test occursin("ε", txt_shock)
        @test occursin("d", txt_shock)

        # Full equation (RHS only — = sign rendered by _equation_to_display)
        eq_text = MacroEconometricModels._expr_to_text(cspec.equations[2], endog, exog, params)
        @test occursin("β", eq_text) || occursin("π", eq_text)
        @test occursin("κ", eq_text)
    end

    # ── _expr_to_latex ──
    @testset "_expr_to_latex" begin
        endog = [:y, :π, :R, :d]
        exog = [:ε_d]
        params = [:β, :σ, :κ, :φ_π, :φ_y, :ρ]

        @test MacroEconometricModels._expr_to_latex(:(y[t]), endog, exog, params) == "y_{t}"

        # Forward-looking → \mathbb{E}_t
        latex = MacroEconometricModels._expr_to_latex(:(y[t+1]), endog, exog, params)
        @test occursin("\\mathbb{E}_t", latex)

        # Greek parameter
        @test MacroEconometricModels._expr_to_latex(:β, endog, exog, params) == "\\beta"

        # Division → \frac
        latex_div = MacroEconometricModels._expr_to_latex(:(1 / σ), endog, exog, params)
        @test occursin("\\frac", latex_div)

        # Subscripted shock
        eq_latex = MacroEconometricModels._expr_to_latex(cspec.equations[4], endog, exog, params)
        @test occursin("\\rho", eq_latex)
        @test occursin("\\varepsilon", eq_latex)
    end

    # ── show() text backend ──
    @testset "show text backend" begin
        with_display_backend(:text) do
            io = IOBuffer()
            show(io, cspec)
            output = String(take!(io))

            @test occursin("DSGE Model", output)
            @test occursin("4", output)  # 4 equations
            @test occursin("Calibration", output)
            @test occursin("β", output)
            @test occursin("Equations", output)
            @test occursin("(1)", output)
            @test occursin("(4)", output)
            @test occursin("E_t", output)

            # report() should not error
            @test report(devnull, cspec) === nothing
        end
    end

    # ── show() LaTeX backend ──
    @testset "show latex backend" begin
        with_display_backend(:latex) do
            io = IOBuffer()
            show(io, cspec)
            output = String(take!(io))

            @test occursin("\\begin{align}", output)
            @test occursin("\\end{align}", output)
            @test occursin("\\mathbb{E}_t", output)
            @test occursin("\\beta", output)
            @test occursin("\\frac", output)
            @test occursin("\\begin{tabular}", output)
        end
    end

    # ── show() HTML backend ──
    @testset "show html backend" begin
        with_display_backend(:html) do
            io = IOBuffer()
            show(io, cspec)
            output = String(take!(io))

            @test occursin("<div", output)
            @test occursin("\\begin{align}", output)
            @test occursin("<table>", output)
            @test occursin("\\mathbb{E}_t", output)
        end
    end

    # ── Spec without steady state ──
    @testset "show without steady state" begin
        spec_noss = @model DSGEMod126 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        cspec_noss = MacroEconometricModels._economy_to_compiled_spec(spec_noss; include_steady_state=false)
        io = IOBuffer()
        show(io, cspec_noss)
        output = String(take!(io))
        @test occursin("1", output)  # 1 equation
        @test !occursin("Steady State", output)
    end
end


@testset "display.jl: LaTeX/HTML backends for DSGESpec" begin
    spec = @model testdsgecoverage1 begin
        @parameters alpha = 0.33 beta = 0.99 rho = 0.9
        @variables y, k
        @shocks e
        @equations begin
            y[t] = alpha * k[t-1] + e[t]
            k[t] = beta * y[t] + rho * k[t-1]
        end
    end
    spec_ss = compute_steady_state(spec)
    spec = MacroEconometricModels._economy_to_compiled_spec(spec, spec_ss)
    s_text = with_display_backend(:text) do
        sprint(show, spec)
    end
    @test occursin("DSGE Model Specification", s_text)
    @test occursin("Endogenous", s_text)
    @test occursin("Steady State", s_text)

    # -- LaTeX backend --
    s_latex = with_display_backend(:latex) do
        sprint(show, spec)
    end
    @test occursin("\\begin{align}", s_latex)
    @test occursin("\\end{align}", s_latex)
    @test occursin("\\begin{tabular}", s_latex)
    @test occursin("\\hline", s_latex)
    # Check that Greek letters map correctly
    @test occursin("\\alpha", s_latex) || occursin("alpha", s_latex)
    @test occursin("\\beta", s_latex) || occursin("beta", s_latex)
    # Steady state in LaTeX
    @test occursin("\\bar{", s_latex)

    # -- HTML backend --
    s_html = with_display_backend(:html) do
        sprint(show, spec)
    end
    @test occursin("<div class=\"dsge-spec\">", s_html)
    @test occursin("<h3>", s_html)
    @test occursin("<table>", s_html)
    @test occursin("</table>", s_html)
    @test occursin("MathJax", s_html) || occursin("\\begin{align}", s_html)
    @test occursin("Steady State", s_html)
    @test occursin("</div>", s_html)
end

@testset "display.jl: LaTeX/HTML for DSGESpec without steady state" begin
    spec_no_ss = @model testdsgecoverage2 begin
        @parameters rho = 0.5
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec_no_ss = MacroEconometricModels._economy_to_compiled_spec(spec_no_ss; include_steady_state=false)
    # No steady state computed -- should not show steady state section

    s = with_display_backend(:latex) do
        sprint(show, spec_no_ss)
    end
    @test occursin("\\begin{align}", s)
    @test !occursin("\\bar{", s)  # no steady state

    s2 = with_display_backend(:html) do
        sprint(show, spec_no_ss)
    end
    @test occursin("<div class=\"dsge-spec\">", s2)
    @test !occursin("Steady State", s2)
end

@testset "display.jl: LaTeX/HTML for forward-looking model" begin
    spec_fwd = @model testdsgecoverage3 begin
        @parameters beta = 0.99 rho = 0.9
        @variables c, k
        @shocks e
        @equations begin
            c[t] = beta * c[t+1] + e[t]
            k[t] = rho * k[t-1] + c[t]
        end
    end
    spec_fwd = MacroEconometricModels._economy_to_compiled_spec(spec_fwd, compute_steady_state(spec_fwd))
    s = with_display_backend(:latex) do
        sprint(show, spec_fwd)
    end
    @test occursin("\\mathbb{E}", s) || occursin("E_t", s)

    # HTML with forward-looking
    s2 = with_display_backend(:html) do
        sprint(show, spec_fwd)
    end
    @test occursin("<div", s2)
end

@testset "display.jl: expression converters edge cases" begin
    # Test _expr_to_latex with division, power, unary minus
    endog = [:y, :k]
    exog = [:e]
    params = [:alpha]

    # Division -> \frac
    div_expr = :(y[t] / k[t-1])
    s = MacroEconometricModels._expr_to_latex(div_expr, endog, exog, params)
    @test occursin("\\frac", s)

    # Power -> ^{}
    pow_expr = :(k[t-1] ^ alpha)
    s2 = MacroEconometricModels._expr_to_latex(pow_expr, endog, exog, params)
    @test occursin("^{", s2)

    # Generic function: log()
    log_expr = :(log(y[t]))
    s3 = MacroEconometricModels._expr_to_latex(log_expr, endog, exog, params)
    @test occursin("\\log", s3)

    # Text division
    s4 = MacroEconometricModels._expr_to_text(div_expr, endog, exog, params)
    @test occursin("/", s4)

    # Unary minus
    neg_expr = :(-(y[t]))
    s5 = MacroEconometricModels._expr_to_text(neg_expr, endog, exog, params)
    @test startswith(s5, "-")

    s6 = MacroEconometricModels._expr_to_latex(neg_expr, endog, exog, params)
    @test startswith(s6, "-")
end

@testset "display: DSGESolution, PerturbationSolution, ProjectionSolution in LaTeX/HTML" begin
    spec = @model testdsgecoverage36 begin
        @parameters rho = 0.9
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec = compute_steady_state(spec)

    # DSGESolution
    sol_gensys = solve(spec; method=:gensys)
    s1 = with_display_backend(:text) do
        sprint(show, sol_gensys)
    end
    @test occursin("DSGE Solution", s1)

    # PerturbationSolution
    sol_pert = perturbation_solver(spec; order=2)
    s2 = sprint(show, sol_pert)
    @test occursin("Perturbation Solution", s2)

    # ProjectionSolution
    _suppress_warnings() do
        sol_proj = MacroEconometricModels.collocation_solver(spec; degree=3, max_iter=5, tol=1e-4)
        s3 = sprint(show, sol_proj)
        @test occursin("Projection Solution", s3)
    end
end

@testset "display.jl: _format_num_display" begin
    @test MacroEconometricModels._format_num_display(3) == "3"
    @test MacroEconometricModels._format_num_display(3.0) == "3"
    @test MacroEconometricModels._format_num_display(3.14) == "3.14"
    @test MacroEconometricModels._format_num_display(Inf) == "Inf"
end

@testset "display.jl: _sym_to_latex" begin
    @test MacroEconometricModels._sym_to_latex(:alpha) == "alpha"
    @test MacroEconometricModels._sym_to_latex(:α) == "\\alpha"
    @test MacroEconometricModels._sym_to_latex(:φ_π) == "\\phi_{\\pi}"
end

@testset "display.jl: _time_offset" begin
    @test MacroEconometricModels._time_offset(:t) == 0
    @test MacroEconometricModels._time_offset(:(t + 1)) == 1
    @test MacroEconometricModels._time_offset(:(t - 1)) == -1
    @test MacroEconometricModels._time_offset(:(t - 2)) == -2
    @test MacroEconometricModels._time_offset(:x) == 0  # non-time symbol
end

@testset "display.jl: _equation_to_display" begin
    endog = [:y]
    exog = [:e]
    params = [:rho]

    # Binary subtraction -> LHS = RHS
    eq = :(y[t] - rho * y[t-1])
    s = MacroEconometricModels._equation_to_display(eq, endog, exog, params; mode=:text)
    @test occursin("=", s)

    # LaTeX mode
    s2 = MacroEconometricModels._equation_to_display(eq, endog, exog, params; mode=:latex)
    @test occursin("=", s2)

    # Non-subtraction -> expr = 0
    eq2 = :(y[t])
    s3 = MacroEconometricModels._equation_to_display(eq2, endog, exog, params; mode=:text)
    @test occursin("= 0", s3)
end

@testset "display.jl: _steady_state_latex" begin
    s = MacroEconometricModels._steady_state_latex([:y, :k], [1.0, 2.0])
    @test occursin("\\bar{y}", s)
    @test occursin("\\bar{k}", s)
    @test occursin("1", s)
    @test occursin("2", s)
end

@testset "display.jl: linear flag in text show" begin
    econ = @model testdsgecoverage45 linear=true begin
        @parameters rho = 0.9
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec = MacroEconometricModels._economy_to_compiled_spec(econ; include_steady_state=false)
    @test spec.linear == true

    s = with_display_backend(:text) do
        sprint(show, spec)
    end
    @test occursin("Linear:", s)
    @test occursin("pre-linearized", s)
end
end
