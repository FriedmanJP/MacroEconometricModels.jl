# Format-v1 Serialization Rejection Fixture

`var_irf.jld2` is retained as a frozen `SERIALIZATION_FORMAT_VERSION == 1` file
solely so `test/core/test_serialization.jl` verifies that the v2 reader rejects
format-v1 containers cleanly with `SerializationError`.
