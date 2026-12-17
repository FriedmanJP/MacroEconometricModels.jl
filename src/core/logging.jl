# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# =============================================================================
# Structured logging facade (T249 / #348, INFRA-05 / #1012)
# =============================================================================
# All library diagnostic output flows through the `Logging` stdlib rather than
# bare `println`/`print` to `stdout`:
#   - `@debug`  — verbose iteration traces (solver residuals, EGM/VFI progress).
#                 OFF by default; opt in with `set_log_level(:debug)`,
#                 `with_log_level(f, :debug)`, or `JULIA_DEBUG`.
#   - `@info`   — high-level progress or explicit `verbose=true` solver traces.
#   - `@warn`   — recoverable numerical issues.
#   - `@error` / typed exceptions — genuine failures.
# Package log verbosity is stored in a package-local hybrid `Ref` + `ScopedValue`
# (never mutating `Logging.global_logger()`), so host IDE/notebook loggers and
# sibling packages remain completely untouched.

const _LOG_LEVEL_DEFAULT = Ref{Base.CoreLogging.LogLevel}(Logging.Info)
const _LOG_LEVEL = ScopedValue{Union{Nothing,Base.CoreLogging.LogLevel}}(nothing)

"""
Logger that forwards only records at or above `min_level` to `inner`, discarding
lower-severity records. Lets [`with_log_level`](@ref) / `_suppress_warnings` hide
`@warn`/`@info` in noisy Monte-Carlo/bootstrap loops while ALWAYS surfacing
`@error` — unlike a `NullLogger`, which silently swallows errors too.
"""
struct _MinLevelLogger{L<:Base.CoreLogging.AbstractLogger} <: Base.CoreLogging.AbstractLogger
    inner::L
    min_level::Base.CoreLogging.LogLevel
end
Base.CoreLogging.min_enabled_level(l::_MinLevelLogger) = l.min_level
Base.CoreLogging.shouldlog(l::_MinLevelLogger, level, _module, group, id) =
    level >= l.min_level && Base.CoreLogging.shouldlog(l.inner, level, _module, group, id)
Base.CoreLogging.handle_message(l::_MinLevelLogger, level, message, _module, group, id,
                                filepath, line; kwargs...) =
    Base.CoreLogging.handle_message(l.inner, level, message, _module, group, id,
                                    filepath, line; kwargs...)
Base.CoreLogging.catch_exceptions(l::_MinLevelLogger) = Base.CoreLogging.catch_exceptions(l.inner)

# Normalize a level given as a `Symbol` (:debug/:info/:warn/:error) or a raw `LogLevel`.
_log_level(level::Base.CoreLogging.LogLevel) = level
function _log_level(level::Symbol)
    level === :debug ? Logging.Debug :
    level === :info  ? Logging.Info  :
    level === :warn  ? Logging.Warn  :
    level === :error ? Logging.Error :
    throw(ArgumentError("unknown log level :$level; use :debug, :info, :warn, or :error"))
end

"""
    get_log_level() -> LogLevel

Return the active `MacroEconometricModels` log level threshold: the task-scoped
override from an enclosing [`with_log_level`](@ref) if active, otherwise the
package-local default set by [`set_log_level`](@ref) (default `Logging.Info`).
"""
get_log_level() = something(_LOG_LEVEL[], _LOG_LEVEL_DEFAULT[])

# Compiler firewall for `with_log_level` / `_suppress_warnings`: wrapping caller
# `do`-block closures in a concrete non-parameterized callable keeps `with_log_level`,
# `ScopedValues.with`, and `CoreLogging.with_logger` compiled once per process rather
# than specializing per closure (preventing quadratic `append_edges!` inference hangs
# when large `Economy` call graphs are wrapped under `--check-bounds=yes -g1`).
struct _UnspecializedLogThunk <: Function
    f::Any
end
@noinline (t::_UnspecializedLogThunk)() = (Base.inferencebarrier(t.f))()

"""
    with_log_level(f, level) -> f()

Run the zero-argument function `f` with a task-local minimum log level of `level`
(both binding the package-local `ScopedValue` threshold and wrapping the current
logger so lower-severity records are discarded). `level` is a `Logging.LogLevel`
(`Logging.Debug`, `Logging.Info`, `Logging.Warn`, `Logging.Error`) or the matching
`Symbol` (`:debug`, `:info`, `:warn`, `:error`).

This generalizes the internal `_suppress_warnings` (which pins `Logging.Error`):
use it to mute `@debug`/`@info`/`@warn` noise emitted inside a wrapped computation
while ALWAYS surfacing `@error`, without touching `Logging.global_logger()`.

```julia
with_log_level(Logging.Error) do
    # per-draw @warn noise from the bootstrap is hidden; a genuine @error still shows
    irf(model, 12; ci_method = :bootstrap, n_boot = 500)
end
```
"""
function with_log_level(@nospecialize(f), level)
    lvl = _log_level(level)
    t = _UnspecializedLogThunk(f)
    return with(_LOG_LEVEL => lvl) do
        Base.CoreLogging.with_logger(t, _MinLevelLogger(Base.CoreLogging.current_logger(), lvl))
    end
end

"""Suppress `@warn`/`@info` within `f()` while ALWAYS surfacing `@error`. Used in
bootstrap / Monte-Carlo loops where per-draw warnings are noise but a genuine error must
never be hidden (T145/#244 — the old `NullLogger` swallowed errors too). Thin alias for
`with_log_level(f, Logging.Error)`."""
_suppress_warnings(@nospecialize(f)) = with_log_level(f, Logging.Error)

"""
    set_log_level(level) -> LogLevel

Set the package-local minimum log level for `MacroEconometricModels` and return the
resolved `Logging.LogLevel`. `level` is a `Symbol` (`:debug`, `:info`, `:warn`,
`:error`) or a `Logging.LogLevel`.

Unlike mutating `Logging.global_logger()`, this only updates the package-local
threshold so host IDE/notebook loggers and non-`MacroEconometricModels` modules
remain completely untouched. For a task-local, concurrency-safe scoped change
that restores automatically on exit, prefer [`with_log_level`](@ref).

```julia
set_log_level(:debug)                 # show solver iteration traces
collocation_solver(spec; verbose = false)
set_log_level(:info)                  # back to the default verbosity
```
"""
function set_log_level(level)
    lvl = _log_level(level)
    _LOG_LEVEL_DEFAULT[] = lvl
    return lvl
end

"""
    _warn_nonconvergence(fn, iters, max_iter; metric=nothing)

Emit a standardized non-convergence warning from iterative estimators and solvers
when `!converged`. Always fires without session-muting `maxlog` limits (unless
muted by `set_log_level(:error)` or `with_log_level(..., Logging.Error)`).
"""
function _warn_nonconvergence(fn::AbstractString, iters::Integer, max_iter::Integer;
                              metric=nothing)
    get_log_level() <= Logging.Warn || return nothing
    detail = metric === nothing ? "" : " (final criterion = $metric)"
    @warn "$fn did not converge after $iters / $max_iter iterations$detail. Increase `max_iter` or relax convergence tolerance; results may be unreliable."
    return nothing
end

"""
    _check_mcmc_health(draws::AbstractMatrix{<:Real}, fn::AbstractString; n_chains::Int=1)

Compute per-parameter split-chain R-hat and bulk ESS across columns of `draws` and emit
a single summary `@warn` if `max(R̂) > 1.05` or `min(ESS) < 100`.
"""
function _check_mcmc_health(draws::AbstractMatrix{<:Real}, fn::AbstractString;
                            n_chains::Int=1)
    get_log_level() <= Logging.Warn || return nothing
    n_draws, n_params = size(draws)
    (n_draws < 8 || n_params == 0) && return nothing
    max_rhat = -Inf
    min_ess = Inf
    any_valid = false
    for j in 1:n_params
        col = Float64.(view(draws, :, j))
        all(isfinite, col) || continue
        rh = _rhat_rank(col; n_chains=n_chains)
        es = _ess_bulk(col; n_chains=n_chains)
        if isfinite(rh)
            max_rhat = max(max_rhat, rh)
            any_valid = true
        end
        if isfinite(es)
            min_ess = min(min_ess, es)
            any_valid = true
        end
    end
    any_valid || return nothing
    if (isfinite(max_rhat) && max_rhat > 1.05) || (isfinite(min_ess) && min_ess < 100.0)
        rhat_str = isfinite(max_rhat) ? string(round(max_rhat; digits=3)) : "NaN"
        ess_str = isfinite(min_ess) ? string(round(min_ess; digits=1)) : "NaN"
        @warn "$fn: MCMC convergence diagnostics indicate poor mixing or short chain (max R-hat = $rhat_str, min ESS = $ess_str; recommended R-hat <= 1.05, ESS >= 100). Consider increasing `n_draws` / `burnin`."
    end
    return nothing
end
