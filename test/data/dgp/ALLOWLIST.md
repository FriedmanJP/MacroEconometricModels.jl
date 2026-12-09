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
- test/plotting/test_plot_forecast_filters.jl
- test/plotting/test_plot_irf_fevd_hd.jl
- test/plotting/test_plot_models.jl
- test/plotting/test_plot_nowcast.jl
- test/plotting/test_plot_reg_micro.jl
- test/plotting/test_plot_render.jl
- test/plotting/test_plot_wave2_laneA.jl
- test/plotting/test_plot_wave2_laneB.jl
- test/plotting/test_plot_wave2_laneC.jl
- test/plotting/test_plot_wave2_laneD.jl
- test/plotting/test_plot_wave2_laneE.jl
- test/plotting/test_plot_wave2_laneF.jl
- test/reporting/display/display_helpers.jl
- test/reporting/display/test_display_goldens.jl
- test/reporting/display/test_display_invariants.jl
- test/data/test_data.jl
- test/ext/test_constrained_ext.jl

## Grandfathered (pending per-module DGP migration — remove as DGP-02…18 land)

(All entries migrated; section intentionally left empty — DGP-18 #807.)
