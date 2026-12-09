# DGP white-noise lint allowlist (DGP-01 #790, consumed by `test_dgp_lint.jl`)

Format: one `test/...` path per bullet. The lint parses every bullet under
both headings; a file on either list is exempt.

- **Permanent**: render / dispatch / throws-only / oracle-regeneration files.
  An allowlisted file must not carry a statistical claim (`@test` on a
  statistical quantity). Finalised by DGP-18 (#807).
- **Grandfathered**: files that still violate today and are tracked by a
  per-module issue (DGP-02…18). Each module issue deletes its files from
  this section as it migrates them to `dgp.*` simulators. Nothing is added
  here except by landing the owning module issue.

## Permanent (render/dispatch/throws-only — statistical claims forbidden)

- test/plotting/plot_test_helpers.jl
- test/plotting/test_data_plots.jl
- test/plotting/test_engine_design_system.jl
- test/plotting/test_engine_px_scene.jl
- test/plotting/test_engine_safety_primitives.jl
- test/plotting/test_factor_plots.jl
- test/plotting/test_multivariate_plots.jl
- test/plotting/test_pvar_breaks_nowcast_plots.jl
- test/plotting/test_regression_plots.jl
- test/plotting/test_structural_dsge_plots.jl
- test/plotting/test_structural_ha_plots.jl
- test/plotting/test_timeseries_plots.jl
- test/reporting/display_helpers.jl
- test/reporting/test_display_goldens.jl
- test/reporting/test_display_invariants.jl
- test/ext/test_constrained_ext.jl

## Grandfathered (pending per-module DGP migration — remove as DGP-02…18 land)

(All entries migrated; section intentionally left empty — DGP-18 #807.)
