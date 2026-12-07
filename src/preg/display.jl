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
    report(m::PanelRegModel)

Print a regression table for a panel linear model.
"""
report(m::PanelRegModel) = report(stdout, m)
report(io::IO, m::PanelRegModel) = (show(io, m); nothing)

"""
    report(m::PanelIVModel)

Print a regression table for a panel IV model.
"""
report(m::PanelIVModel) = report(stdout, m)
report(io::IO, m::PanelIVModel) = (show(io, m); nothing)

"""
    report(m::PanelLogitModel)

Print a regression table for a panel logit model.
"""
report(m::PanelLogitModel) = report(stdout, m)
report(io::IO, m::PanelLogitModel) = (show(io, m); nothing)

"""
    report(m::PanelProbitModel)

Print a regression table for a panel probit model.
"""
report(m::PanelProbitModel) = report(stdout, m)
report(io::IO, m::PanelProbitModel) = (show(io, m); nothing)

"""
    report(t::PanelTestResult)

Print a specification test result.
"""
report(t::PanelTestResult) = report(stdout, t)
report(io::IO, t::PanelTestResult) = (show(io, t); nothing)
