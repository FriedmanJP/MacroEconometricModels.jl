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

@testset "DSGE Augmentation — Deep Lags, Deep Leads & News Shocks (#54)" begin

@testset "Augmentation: @model with news shock (#54)" begin
    econ = @model DSGEMod127 begin
        @parameters ρ = 0.9 σ_0 = 0.01 σ_3 = 0.007
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ_0 * ε[t] + σ_3 * ε[t-3]
        end
    end
    spec = MacroEconometricModels._economy_to_compiled_spec(econ; include_steady_state=false)
    @test spec.augmented == true
    @test spec.n_original_endog == 1
    @test spec.original_endog == [:y]
    @test spec.n_endog == 4  # y + 3 news auxiliaries
    @test spec.max_lag == 3
    @test length(spec.original_equations) == 1
    @test length(spec.equations) == 4  # 1 user + 3 identity
end

@testset "Augmentation: @model with deep endogenous lag (#54)" begin
    econ = @model DSGEMod128 begin
        @parameters a1 = 0.5 a2 = 0.3 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = a1 * y[t-1] + a2 * y[t-2] + σ * ε[t]
        end
    end
    spec = MacroEconometricModels._economy_to_compiled_spec(econ; include_steady_state=false)
    @test spec.augmented == true
    @test spec.n_original_endog == 1
    @test spec.n_endog == 2  # y + 1 lag auxiliary
    @test spec.max_lag == 2
end

@testset "Augmentation: backward compat — no augmentation needed (#54)" begin
    econ = @model DSGEMod129 begin
        @parameters ρ = 0.9 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
    end
    spec = MacroEconometricModels._economy_to_compiled_spec(econ; include_steady_state=false)
    @test spec.augmented == false
    @test spec.n_original_endog == spec.n_endog
    @test spec.original_endog == spec.endog
    @test spec.max_lag == 1
    @test spec.max_lead == 1
end

@testset "Augmentation: @model with deep lead (#54)" begin
    econ = @model DSGEMod130 begin
        @parameters a = 0.3 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = a * y[t+2] + σ * ε[t]
        end
    end
    spec = MacroEconometricModels._economy_to_compiled_spec(econ; include_steady_state=false)
    @test spec.augmented == true
    @test spec.n_original_endog == 1
    @test spec.n_endog == 2  # y + 1 fwd auxiliary
    @test spec.max_lead == 2
end

@testset "Augmentation: solve and simulate AR(2) (#54)" begin
    spec = @model DSGEMod131 begin
        @parameters a1 = 0.5 a2 = 0.3 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = a1 * y[t-1] + a2 * y[t-2] + σ * ε[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:gensys)

    @test is_determined(sol)

    # IRF should only show original variable 'y'
    ir = irf(sol, 20)
    @test length(ir.variables) == 1
    @test ir.variables == ["y"]
    @test size(ir.values, 2) == 1  # only 1 variable

    # FEVD should only show original variable
    fv = fevd(sol, 20)
    @test length(fv.variables) == 1
    @test fv.variables == ["y"]

    # Simulate should return only original variable
    sim = simulate(sol, 100; shock_draws=zeros(100, 1))
    @test size(sim, 2) == 1  # only 'y' column
end

@testset "Augmentation: news shock IRF timing (#54)" begin
    # Pure news shock model: y[t] = σ_0 * ε[t] + σ_3 * ε[t-3]
    # No persistence (no y[t-1] term), so shock effects are isolated
    spec = @model DSGEMod132 begin
        @parameters σ_0 = 1.0 σ_3 = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = σ_0 * ε[t] + σ_3 * ε[t-3]
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:gensys)

    @test is_determined(sol)

    ir = irf(sol, 10)
    @test length(ir.variables) == 1  # only 'y'
    @test ir.variables == ["y"]

    # At h=1: immediate impact σ_0 = 1.0
    @test abs(ir.values[1, 1, 1] - 1.0) < 0.05
    # At h=4: delayed news impact σ_3 = 0.5
    # ε drawn at t=1 feeds __news_ε_3 at t=4, which enters y via the lag chain
    @test abs(ir.values[4, 1, 1] - 0.5) < 0.05
end

@testset "Augmentation: display shows original equations (#54)" begin
    econ = @model DSGEMod133 begin
        @parameters ρ = 0.9 σ_0 = 0.01 σ_3 = 0.007
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ_0 * ε[t] + σ_3 * ε[t-3]
        end
    end
    spec = MacroEconometricModels._economy_to_compiled_spec(econ; include_steady_state=false)

    # Text display
    io = IOBuffer()
    show(io, spec)
    output = String(take!(io))

    # Should show original equation count (1), not augmented (4)
    @test occursin("Equations:             1", output)
    # Should show original variable (y), not auxiliaries
    @test occursin("(y)", output)
    @test !occursin("__news", output)
    # Should show augmented state dim
    @test occursin("Augmented state dim", output)

    # LaTeX display
    latex_output = with_display_backend(:latex) do
        io2 = IOBuffer()
        show(io2, spec)
        String(take!(io2))
    end
    @test occursin("Augmented state dimension", latex_output)
    @test !occursin("__news", latex_output)

    # HTML display
    html_output = with_display_backend(:html) do
        io3 = IOBuffer()
        show(io3, spec)
        String(take!(io3))
    end
    @test occursin("Augmented state dim", html_output)
    @test !occursin("__news", html_output)

    # Non-augmented model should NOT show augmented state dim
    econ2 = @model DSGEMod134 begin
        @parameters ρ = 0.9 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
    end
    spec2 = MacroEconometricModels._economy_to_compiled_spec(econ2; include_steady_state=false)
    io4 = IOBuffer()
    show(io4, spec2)
    output2 = String(take!(io4))
    @test !occursin("Augmented state dim", output2)
end

# ─────────────────────────────────────────────────────────────────────────────
# Section: Full Integration Tests for News Shocks and Augmentation (#54)
# ─────────────────────────────────────────────────────────────────────────────

@testset "News Shocks: Full Pipeline (#54)" begin
    # Beaudry-Portier style: technology with news component
    spec = @model DSGEMod135 begin
        @parameters ρ = 0.9 σ_0 = 0.01 σ_4 = 0.007
        @variables A, Y
        @shocks ε_A
        @equations begin
            A[t] = ρ * A[t-1] + σ_0 * ε_A[t] + σ_4 * ε_A[t-4]
            Y[t] = A[t]
        end
        @steady_state begin
            A = 0.0
            Y = 0.0
        end
    end
    spec_ss = compute_steady_state(spec)
    sol = solve(spec_ss; method=:gensys)

    @test is_determined(sol)
    @test sol.spec.augmented
    @test sol.spec.n_original_endog == 2

    # IRF: only A and Y shown
    ir = irf(sol, 20)
    @test length(ir.variables) == 2
    @test ir.variables == ["A", "Y"]

    # News shock timing: impact at h=1 from σ_0
    @test abs(ir.values[1, 1, 1]) > 0  # immediate impact on A

    # FEVD
    fv = fevd(sol, 20)
    @test length(fv.variables) == 2

    # Simulate
    sim = simulate(sol, 50; shock_draws=zeros(50, 1))
    @test size(sim, 2) == 2

    # Display
    io = IOBuffer()
    show(io, sol.spec)
    output = String(take!(io))
    @test occursin("Augmented state dim", output)
    @test !occursin("__news", output)
end

@testset "Higher-Order Lead: y[t+2] (#54)" begin
    econ = @model DSGEMod136 begin
        @parameters a = 0.3 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = a * y[t+2] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec_ss = compute_steady_state(econ)
    cspec = MacroEconometricModels._economy_to_compiled_spec(econ, spec_ss)
    @test cspec.augmented
    @test cspec.max_lead == 2
    @test cspec.n_endog == 2

    # y[t] = a*y[t+2] may be indeterminate — test what gensys reports
    sol = solve(spec_ss; method=:gensys)

    # Whether determined or not, IRF filtering should work
    ir = irf(sol, 10)
    @test length(ir.variables) == 1
    @test ir.variables == ["y"]
end

@testset "Mixed: deep lag + news shock (#54)" begin
    econ = @model DSGEMod137 begin
        @parameters a1 = 0.4 a2 = 0.2 σ_0 = 1.0 σ_2 = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = a1 * y[t-1] + a2 * y[t-2] + σ_0 * ε[t] + σ_2 * ε[t-2]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec_ss = compute_steady_state(econ)
    cspec = MacroEconometricModels._economy_to_compiled_spec(econ, spec_ss)
    @test cspec.augmented
    @test cspec.n_original_endog == 1
    @test cspec.n_endog == 4  # y + __lag_y_1 + __news_ε_1 + __news_ε_2

    sol = solve(spec_ss; method=:gensys)
    @test is_determined(sol)

    ir = irf(sol, 20)
    @test length(ir.variables) == 1
end

@testset "Augmentation: analytical_moments with news (#54)" begin
    spec = @model DSGEMod138 begin
        @parameters ρ = 0.9 σ_0 = 0.01 σ_2 = 0.005
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ_0 * ε[t] + σ_2 * ε[t-2]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:gensys)

    @test is_determined(sol)

    # analytical_moments should work on augmented system (uses Lyapunov)
    # Returns Vector{T} — length = k*(k+1)/2 + k*lags where k = n_endog (augmented)
    moments = analytical_moments(sol)
    k = sol.spec.n_endog  # 3 (augmented)
    expected_len = div(k * (k + 1), 2) + k  # upper-tri variance + 1 lag autocov
    @test length(moments) == expected_len
    # T159: kept — analytic-vs-theory/simulation siblings (AR(1), 2D testsets) guard the values.
    @test all(isfinite, moments)
end

@testset "Augmentation: metadata correctness (#54)" begin
    # No augmentation needed
    econ1 = @model DSGEMod139 begin
        @parameters ρ = 0.9 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
    end
    spec1 = MacroEconometricModels._economy_to_compiled_spec(econ1; include_steady_state=false)
    @test !spec1.augmented
    @test spec1.n_original_endog == spec1.n_endog
    @test spec1.original_endog == spec1.endog
    @test spec1.max_lag == 1
    @test spec1.max_lead == 1

    # Deep lag only
    econ2 = @model DSGEMod140 begin
        @parameters a1 = 0.5 a2 = 0.3 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = a1 * y[t-1] + a2 * y[t-2] + σ * ε[t]
        end
    end
    spec2 = MacroEconometricModels._economy_to_compiled_spec(econ2; include_steady_state=false)
    @test spec2.augmented
    @test spec2.max_lag == 2
    @test spec2.max_lead == 1
    @test spec2.n_original_endog == 1
    @test spec2.n_endog == 2

    # News shock only
    econ3 = @model DSGEMod141 begin
        @parameters σ_0 = 0.01 σ_3 = 0.007
        @variables y
        @shocks ε
        @equations begin
            y[t] = σ_0 * ε[t] + σ_3 * ε[t-3]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec3 = MacroEconometricModels._economy_to_compiled_spec(econ3; include_steady_state=false)
    @test spec3.augmented
    @test spec3.max_lag == 3
    @test spec3.n_original_endog == 1
    @test spec3.n_endog == 4  # y + 3 news aux

    # Deep lead only
    econ4 = @model DSGEMod142 begin
        @parameters a = 0.3 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = a * y[t+2] + σ * ε[t]
        end
    end
    spec4 = MacroEconometricModels._economy_to_compiled_spec(econ4; include_steady_state=false)
    @test spec4.augmented
    @test spec4.max_lead == 2
    @test spec4.n_endog == 2  # y + 1 fwd aux
end

# ─────────────────────────────────────────────────────────────────────────────
# Section: Klein (2000) Solver (#49)
# ─────────────────────────────────────────────────────────────────────────────

end
