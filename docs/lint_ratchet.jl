# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# Bidirectional wave ratchets for docs/lint_docs.jl v2 (DOCS-01 / #1013).
# - _PENDING_NARRATIVE_REWRITE_PAGES: legacy pre-v2 pages rewritten in DSL-06 (#1002) & DOCS-04 (#1016).
# - _DOCS05_PENDING_DOCSTRING_SYMBOLS: legacy docstrings standardized in DOCS-05 (#1017).
# Both sets are emptied to Set() as of DOCS-05 (#1017); any stale entry fails [RATCHET_STALE].

const _PENDING_NARRATIVE_REWRITE_PAGES = Set{String}()

const _DOCS05_PENDING_DOCSTRING_SYMBOLS = Set{Symbol}()
