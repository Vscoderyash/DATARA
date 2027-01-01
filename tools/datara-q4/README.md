# DATARA Q4 Rust tool

This Rust CLI reads and writes the same blockwise Q4 format as
`training/paged_experts.py`. It streams raw little-endian float32 data in
batches, so packing does not need a second full-size weights array in memory.
The codec currently accepts float32 scale shards and outputs float32 raw values
when unpacking.

```powershell
cargo test --manifest-path tools/datara-q4/Cargo.toml
cargo run --release --manifest-path tools/datara-q4/Cargo.toml -- pack weights.f32le expert.dtaq4 8192,4096
cargo run --release --manifest-path tools/datara-q4/Cargo.toml -- unpack expert.dtaq4 restored.f32le
```

The input file is raw little-endian float32 with exactly the product of the
shape's dimensions as values. The Rust codec is an optional data tool; the
deployed Python API does not call it. The GitHub Actions interop test checks
that Python and Rust can read each other's shards. Performance claims require a
separate benchmark on the intended hosting hardware.

`benchmark.py` compares three 10M-parameter Q4 packing runs on the same
memory-mapped input. It includes SHA-256 work in both timings. GitHub Actions
prints the median timings as informational output; runner timings vary, and the
benchmark does not measure chat generation or API latency.
