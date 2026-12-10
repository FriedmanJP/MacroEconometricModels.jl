# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using MacroEconometricModels
using Test
using Logging

const _MEM = MacroEconometricModels

# Behavioral check helper: run `f` under `with_log_level(_, level)` while a TestLogger
# is the base logger, and return the records that survived the min-level filter.
function _captured(f, level)
    tl = Test.TestLogger(min_level=Logging.BelowMinLevel)
    with_logger(tl) do
        _MEM.with_log_level(f, level)
    end
    return tl.logs
end

@testset "Structured logging facade (T249/#348, INFRA-05/#1012)" begin

    @testset "with_log_level(Error) hides @warn/@info, surfaces @error" begin
        logs = _captured(() -> (@debug "d"; @info "i"; @warn "w"; @error "e"), Logging.Error)
        @test length(logs) == 1
        @test logs[1].level == Logging.Error
    end

    @testset "with_log_level admits its level and above" begin
        logs = _captured(() -> (@info "i"; @warn "w"; @error "e"), Logging.Warn)
        @test Set(r.level for r in logs) == Set([Logging.Warn, Logging.Error])
        # Debug level admits everything.
        logs2 = _captured(() -> (@debug "d"; @info "i"), Logging.Debug)
        @test length(logs2) == 2
    end

    @testset "Symbol level shorthand" begin
        @test _MEM._log_level(:debug) == Logging.Debug
        @test _MEM._log_level(:info)  == Logging.Info
        @test _MEM._log_level(:warn)  == Logging.Warn
        @test _MEM._log_level(:error) == Logging.Error
        @test _MEM._log_level(Logging.Warn) == Logging.Warn
        @test_throws ArgumentError _MEM._log_level(:bogus)
        # `:warn` shorthand routes @info away but keeps @warn.
        logs = _captured(() -> (@info "drop"; @warn "keep"), :warn)
        @test all(r.level == Logging.Warn for r in logs)
    end

    @testset "_suppress_warnings == with_log_level(_, Error)" begin
        logs = let tl = Test.TestLogger(min_level=Logging.BelowMinLevel)
            with_logger(tl) do
                _MEM._suppress_warnings() do
                    @warn "hidden"
                    @error "still surfaces"
                end
            end
            tl.logs
        end
        @test length(logs) == 1
        @test logs[1].level == Logging.Error
    end

    @testset "set_log_level updates package-local threshold without mutating global_logger()" begin
        old_global = global_logger()
        old_pkg = get_log_level()
        try
            @test get_log_level() == Logging.Info
            @test set_log_level(:debug) == Logging.Debug
            @test get_log_level() == Logging.Debug
            # Host / sibling-package global_logger() MUST remain literally untouched!
            @test global_logger() === old_global

            @test set_log_level(:error) == Logging.Error
            @test get_log_level() == Logging.Error
            @test global_logger() === old_global

            # _warn_nonconvergence respects package-local :error threshold without global mutation
            tl = Test.TestLogger(min_level=Logging.Info)
            with_logger(tl) do
                _MEM._warn_nonconvergence("test_solver", 10, 10)
            end
            @test isempty(tl.logs)

            @test set_log_level(Logging.Info) == Logging.Info
            @test get_log_level() == Logging.Info
            @test_throws ArgumentError set_log_level(:bogus)

            with_logger(tl) do
                _MEM._warn_nonconvergence("test_solver", 10, 10)
            end
            @test length(tl.logs) == 1
            @test tl.logs[1].level == Logging.Warn
        finally
            set_log_level(old_pkg)
        end
    end

    @testset "with_log_level scopes get_log_level via ScopedValue across concurrent tasks" begin
        @test get_log_level() == Logging.Info
        seen_inner = with_log_level(:debug) do
            @test get_log_level() == Logging.Debug
            t1 = Threads.@spawn get_log_level()
            t2 = Threads.@spawn with_log_level(:error) do
                get_log_level()
            end
            (fetch(t1), fetch(t2), get_log_level())
        end
        @test seen_inner == (Logging.Debug, Logging.Error, Logging.Debug)
        @test get_log_level() == Logging.Info
    end

    @testset "verbose=true emits @info cleanly under default TestLogger and respects _suppress_warnings" begin
        # Minimal 1-equation AR(1) spec solved with collocation_solver (projection.jl verbose=true)
        spec = @model VerboseLogTest begin
            @parameters ρ = 0.5 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)

        # Default TestLogger (min_level = Logging.Info) MUST capture verbose=true traces
        tl_info = Test.TestLogger(min_level=Logging.Info)
        with_logger(tl_info) do
            collocation_solver(spec; degree=2, max_iter=5, verbose=true)
        end
        @test any(r.level == Logging.Info && occursin("Iteration", r.message) for r in tl_info.logs)

        # Under _suppress_warnings (Logging.Error), verbose=true @info is cleanly muted
        tl_muted = Test.TestLogger(min_level=Logging.Info)
        with_logger(tl_muted) do
            _MEM._suppress_warnings() do
                collocation_solver(spec; degree=2, max_iter=5, verbose=true)
            end
        end
        @test isempty(tl_muted.logs)
    end

    @testset "with_log_level returns the wrapped computation's value" begin
        @test _MEM.with_log_level(() -> 42, Logging.Error) == 42
    end

    @testset "_suppress_warnings surfaces @error, hides @warn/@info (#244)" begin
        logger = Test.TestLogger()
        Base.CoreLogging.with_logger(logger) do
            _MEM._suppress_warnings() do
                @warn "hidden warning"
                @error "surfaced error"
                @info "hidden info"
            end
        end
        levels = [r.level for r in logger.logs]
        @test Base.CoreLogging.Error in levels          # @error survives
        @test !(Base.CoreLogging.Warn in levels)        # @warn suppressed
        @test !(Base.CoreLogging.Info in levels)        # @info suppressed
        @test any(r -> occursin("surfaced error", string(r.message)), logger.logs)
    end
end
