# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Shared cross-pillar generic verb declarations.
# Pillars extend these generic functions via multiple dispatch without
# cross-pillar circular dependencies.

function irf end
function fevd end
function historical_decomposition end
function forecast end
function nowcast end
function solve end
function simulate end
function steady_state end
function report end
function plot_result end
function reproduce end
function save_result end
function load_result end
function refs end
