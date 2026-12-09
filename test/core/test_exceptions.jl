# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using LinearAlgebra
using MacroEconometricModels

const MEM_EX = MacroEconometricModels

# T146 / #245 & DIAG-01 / #978 — typed exception hierarchy
@testset "T146 / DIAG-01: exception hierarchy (#245, #978)" begin
    # Abstract root + complete subtyping
    @test isabstracttype(MacroModelError)
    @test MacroModelError <: Exception
    @test ConvergenceError           <: MacroModelError
    @test IdentificationError        <: MacroModelError
    @test SingularSystemError        <: MacroModelError
    @test SerializationError         <: MacroModelError
    @test SpecificationError         <: MacroModelError
    @test DataValidationError        <: MacroModelError
    @test DSGESolveError             <: MacroModelError
    @test StochasticSingularityError <: MacroModelError

    # ConvergenceError (positional + extended keywords)
    ce = ConvergenceError("did not converge")
    @test ce isa MacroModelError
    @test ce.msg == "did not converge"
    @test ce.iters === nothing && ce.max_iter === nothing && ce.residual === nothing && ce.tol === nothing
    ce2 = ConvergenceError("diverged"; iters=7, residual=1.5e-3)
    @test ce2.iters == 7 && ce2.residual == 1.5e-3
    @test sprint(showerror, ce2) == "ConvergenceError: diverged (iters=7) (residual=0.0015)"
    ce3 = ConvergenceError("stalled"; iters=20, max_iter=50, residual=0.125, tol=1e-6)
    @test ce3.max_iter == 50 && ce3.tol == 1.0e-6
    @test occursin("iters=20/50", sprint(showerror, ce3))
    @test occursin("tol=1.0e-6", sprint(showerror, ce3))
    ce_pos = ConvergenceError("pos", 3, 1.2)
    @test ce_pos.iters == 3 && ce_pos.residual == 1.2

    # IdentificationError
    ie = IdentificationError("not identified")
    @test ie isa MacroModelError && ie.msg == "not identified"
    @test ie.rank === nothing && ie.required_rank === nothing
    ie2 = IdentificationError("underidentified"; rank=1, required_rank=2)
    @test ie2.rank == 1 && ie2.required_rank == 2
    @test occursin("rank=1/2", sprint(showerror, ie2))

    # SingularSystemError
    se = SingularSystemError("singular"; cond=1e12)
    @test se isa MacroModelError && se.cond == 1e12 && se.collinear_vars === nothing
    se2 = SingularSystemError("collinear"; cond=Inf, collinear_vars=["x2", "x3"])
    @test se2.collinear_vars == ["x2", "x3"]
    @test occursin("collinear=x2, x3", sprint(showerror, se2))
    se_pos = SingularSystemError("pos", 1e8)
    @test se_pos.cond == 1e8

    # SerializationError, SpecificationError, DataValidationError, DSGESolveError, StochasticSingularityError
    xe = SerializationError("bad version")
    @test sprint(showerror, xe) == "SerializationError: bad version"

    spe = SpecificationError("invalid DSL equation"; context="@model")
    @test spe isa MacroModelError && spe.context == "@model"
    @test occursin("context=@model", sprint(showerror, spe))

    dve = DataValidationError("missing values"; n_missing=4, columns=["gdp", "cpi"])
    @test dve isa MacroModelError && dve.n_missing == 4 && dve.columns == ["gdp", "cpi"]
    @test occursin("n_missing=4", sprint(showerror, dve))
    @test occursin("columns=gdp, cpi", sprint(showerror, dve))

    dse = DSGESolveError("BK indeterminacy")
    @test dse isa MacroModelError && sprint(showerror, dse) == "DSGESolveError: BK indeterminacy"

    sse = StochasticSingularityError("n_obs > n_shocks")
    @test sse isa MacroModelError && sprint(showerror, sse) == "StochasticSingularityError: n_obs > n_shocks"

    # A single `catch e; e isa MacroModelError` handles all 8 concrete subtypes
    for E in (ConvergenceError, IdentificationError, SingularSystemError, SerializationError,
              SpecificationError, DataValidationError, DSGESolveError, StochasticSingularityError)
        caught = try
            throw(E("boom"))
        catch e
            e isa MacroModelError
        end
        @test caught
    end
end

# T145 / #244 & DIAG-01 / #978 — recoverable-draw-error classifier
@testset "T145 / DIAG-01: _is_recoverable_draw_error & _benign_solve_error" begin
    rde = MEM_EX._is_recoverable_draw_error
    bse = MEM_EX._benign_solve_error

    # Recoverable per-draw numeric errors -> caught & skipped
    @test rde(LinearAlgebra.SingularException(1))
    @test rde(LinearAlgebra.PosDefException(1))
    @test rde(DomainError(-1.0, "x"))
    @test rde(ConvergenceError("nc"))
    @test rde(SingularSystemError("sing"))
    @test rde(IdentificationError("ni"))
    @test rde(DSGESolveError("indeterminate"))

    # NOT recoverable: misspecifications, validation, serialization, and code bugs propagate
    @test !rde(StochasticSingularityError("too many obs"))
    @test !rde(SerializationError("bad format"))
    @test !rde(SpecificationError("bad spec"))
    @test !rde(DataValidationError("nan"))
    @test !rde(MethodError(sin, (1,)))
    @test !rde(BoundsError([1], 5))
    @test !rde(UndefVarError(:x))
    @test !rde(ErrorException("generic"))

    # _benign_solve_error includes ConvergenceError & SingularSystemError, excludes StochasticSingularityError
    @test bse(DSGESolveError("indeterminate"))
    @test bse(ConvergenceError("nc"))
    @test bse(SingularSystemError("sing"))
    @test !bse(StochasticSingularityError("too many obs"))
    @test !bse(SpecificationError("bad spec"))
    @test !bse(DataValidationError("nan"))
end

@testset "typed exception showerror" begin
    ce = MEM_EX.ConvergenceError("nope"; iters=3, residual=1.2)
    ie = MEM_EX.IdentificationError("unid")
    se = MEM_EX.SingularSystemError("sing"; cond=1e16)
    xe = MEM_EX.SerializationError("bad file")
    @test sprint(showerror, ce) == "ConvergenceError: nope (iters=3) (residual=1.2)"
    @test sprint(showerror, ie) == "IdentificationError: unid"
    @test occursin("cond≈", sprint(showerror, se))
    @test sprint(showerror, xe) == "SerializationError: bad file"
    @test MEM_EX._is_recoverable_draw_error(ce)
    @test MEM_EX._is_recoverable_draw_error(ie)
    @test MEM_EX._is_recoverable_draw_error(se)
    @test MEM_EX._is_recoverable_draw_error(LinearAlgebra.SingularException(1))
    @test MEM_EX._is_recoverable_draw_error(DomainError(0.0, "x"))
    @test !MEM_EX._is_recoverable_draw_error(MethodError(sin, (1,)))
end
