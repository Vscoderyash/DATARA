# DATARA paged expert storage (experimental)

This prototype adds a bounded-memory storage primitive for a future sparse
mixture-of-experts model. It stores each expert in blockwise signed 4-bit form
with one float32 scale per 256 weights. The writer and reader process blocks in
batches instead of making one Python file operation per block.
`PagedExpertCache` decodes requested experts and evicts least-recently-used
arrays when its byte budget is reached.

## What fits

For the default block size, the archive uses 128 packed bytes plus a 4-byte
scale for each 256 parameters. That is about 0.516 bytes per parameter before a
small header. A 1B-parameter shard is about 516 MB on disk and 2 GB when decoded
to float16, so its weights can fit in a 16 GB memory budget with room for
runtime state and context.

A 1T-parameter archive is about 516 GB on disk. It cannot be stored entirely in
16 GB. A sparse model could have 1T total parameters while activating about 1B
parameters for a token; the cache would load only those selected expert shards.
This requires a trained router and expert weights, persistent storage for the
full archive, and enough bandwidth to fetch missing experts. It can be much
slower when the active experts are not cached.

## Format and API

Each `.dtaq4` file contains a self-describing header followed by fixed-size Q4
blocks. The encoder is symmetric and lossy: values map to integers from -7 to 7
with a per-block scale. `write_q4_shard()` emits one shard,
`read_q4_shard()` decodes it to float16, and `PagedExpertCache` caps the decoded
arrays it retains. The cache limit covers arrays retained by the cache, not
references a caller keeps after an entry is evicted, the Python process, or
temporary runtime activations.

`PagedMoEFeedForward` is a working NumPy top-k routed feed-forward layer over
those shards. Each expert file contains the flattened `w_in`, `b_in`, `w_out`,
and `b_out` arrays in that order. The router stays resident while selected
experts are loaded through the LRU. This is an inference building block;
DATARA's current trained models do not use it, and no 1B/1T weights or trained
router are included.

An optional [Rust Q4 tool](../tools/datara-q4/README.md) streams raw float32
files into the same shard format. The Rust and Python formats are checked for
interoperability in GitHub Actions. The live Python API does not use the Rust
binary, so it does not change chat latency until a supported runtime integration
is built and benchmarked.

```python
from training.paged_experts import PagedExpertCache, write_q4_shard

write_q4_shard(weights, "expert-000.dtaq4")
cache = PagedExpertCache(".", max_cache_bytes=8 * 1024**3)
expert_weights = cache.load("expert-000")
```

This is not yet connected to DATARA's API or training loop, and it does not
create a 1B or 1T model. The currently deployed DATARA models remain the models
listed in `models/manifest.json`. Training a trillion-parameter model also
requires vastly more data and compute than this storage layer provides.
