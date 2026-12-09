# Format-v2 Serialization Fixtures

Committed `SERIALIZATION_FORMAT_VERSION == 2` JLD2 fixtures used to guard
round-trip fidelity across releases.

Regenerate (only on a `SERIALIZATION_FORMAT_VERSION` bump):

```bash
julia --project=. test/gen_serialization_v2_fixtures.jl
julia --project=. test/structural/dsge/gen_serialization_v2_fixtures.jl
```
