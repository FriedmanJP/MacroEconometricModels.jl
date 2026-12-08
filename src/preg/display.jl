# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# =============================================================================
# Panel regression display — report() dispatches
# =============================================================================
# Note: Base.show(io, m) methods are defined in types.jl
# This file adds report() convenience wrappers.

"""
    report(m::PanelRegModel; conf_level=DEFAULT_CI_MICRO)

Print a regression table for a panel linear model.
"""
report(m::PanelRegModel; conf_level::Real=DEFAULT_CI_MICRO) =
    report(stdout, m; conf_level=conf_level)
report(io::IO, m::PanelRegModel; conf_level::Real=DEFAULT_CI_MICRO) =
    (show(io, m; conf_level=conf_level); nothing)

"""
    report(m::PanelIVModel; conf_level=DEFAULT_CI_MICRO)

Print a regression table for a panel IV model.
"""
report(m::PanelIVModel; conf_level::Real=DEFAULT_CI_MICRO) =
    report(stdout, m; conf_level=conf_level)
report(io::IO, m::PanelIVModel; conf_level::Real=DEFAULT_CI_MICRO) =
    (show(io, m; conf_level=conf_level); nothing)

"""
    report(m::PanelLogitModel; conf_level=DEFAULT_CI_MICRO)

Print a regression table for a panel logit model.
"""
report(m::PanelLogitModel; conf_level::Real=DEFAULT_CI_MICRO) =
    report(stdout, m; conf_level=conf_level)
report(io::IO, m::PanelLogitModel; conf_level::Real=DEFAULT_CI_MICRO) =
    (show(io, m; conf_level=conf_level); nothing)

"""
    report(m::PanelProbitModel; conf_level=DEFAULT_CI_MICRO)

Print a regression table for a panel probit model.
"""
report(m::PanelProbitModel; conf_level::Real=DEFAULT_CI_MICRO) =
    report(stdout, m; conf_level=conf_level)
report(io::IO, m::PanelProbitModel; conf_level::Real=DEFAULT_CI_MICRO) =
    (show(io, m; conf_level=conf_level); nothing)

"""
    report(t::PanelTestResult)

Print a specification test result.
"""
report(t::PanelTestResult) = report(stdout, t)
report(io::IO, t::PanelTestResult) = (show(io, t); nothing)
