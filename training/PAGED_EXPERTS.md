# DATARA paged expert storage (experimental)

This prototype adds a bounded-memory storage primitive for a future sparse
mixture-of-experts model. It stores each expert in blockwise signed 4-bit form
with one float16 scale per 128 weights. `PagedExpertCache` decodes only requested
experts and evicts least-recently-used decoded arrays when its byte budget is
reached.

## What fits

For the default block size, the archive uses 64 packed bytes plus a 2-byte scale
for each 128 parameters. That is about 0.516 bytes per parameter before a small
header. A 1B-parameter shard is about 516 MB on disk and 2 GB when decoded to
float16, so it can fit in a 16 GB memory budget with room for runtime state and
the active context.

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
arrays it retains.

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
