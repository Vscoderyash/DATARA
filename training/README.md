# DATARA compact model training

DATARA trains three decoder-only models from a clean, source-attributed snapshot of its shared Brain:

| Model | Vocabulary | Width | Blocks | Heads | Context | Trainable parameters |
|---|---:|---:|---:|---:|---:|---:|
| `datara-100k` | 672 | 48 | 2 | 4 | 256 | 101,248 |
| `datara-500k` | 3,072 | 80 | 3 | 5 | 256 | 500,000 |
| `datara-1m` | 4,333 | 96 | 5 | 6 | 256 | 1,000,000 |

The actual trainable count is computed from each PyTorch model at runtime. Token embeddings are tied to the output projection, and all blocks participate in causal attention and gradient updates.

## Build the corpus and train

Install the training packages and fetch a rowid-paginated, fixed snapshot of the public Brain:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-training.txt
$env:DATARA_API_KEY = "YOUR_DATARA_API_KEY"
.venv\Scripts\python.exe training/train_sizes.py --fetch
```

By default this trains all three models with 1,000, 1,400, and 1,800 gradient steps. You can select one model with `--model datara-100k`, `--model datara-500k`, or `--model datara-1m`, or set a shared step count with `--steps 100` for a short experiment. Training uses CUDA when available and CPU otherwise.

The trainer applies these gates and records the results:

- Only English Wikipedia extracts with `en.wikipedia.org` page URLs are used for gradients. These pages provide CC BY-SA source attribution. Other Brain records remain retrieval-only until their individual reuse terms are verified.
- Markup and repeated whitespace are removed; unusable, duplicate-ID, and normalized duplicate-content records are excluded.
- A deterministic 90/10 split separates training and validation records before model training.
- Each model gets its own tokenizer with the exact vocabulary size required by its architecture.
- Training loss is calculated on answer tokens. The best validation-loss checkpoint is saved.
- The trainer requires at least 20,000 training answer tokens for this initial experiment. This is an execution floor, not a data-sufficiency or quality target.
- Corpus digest, record/source/category counts, removed duplicates, excluded sources, validation metrics, exact parameter count, and checkpoint SHA-256 are written to manifests.
- `models/ATTRIBUTION.md` lists the source pages used by the run. See [Wikimedia Terms of Use](https://foundation.wikimedia.org/wiki/Terms_of_Use) and [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

The corpus endpoint requires a valid `DATARA_API_KEY` and enforces a shared one-page-per-second limit. The current shared Brain has substantially more feed records than Wikipedia records, but those feed records are not added to training until their terms are confirmed. A small parameter count and a falling validation loss do not establish broad language ability. These models are experimental; DATARA retrieves current source records at inference time and includes their URLs in answers.

## Files

Each completed model has a deployment folder:

- `models/<model-id>/weights.npz.part-*` — compressed float32 weights for the NumPy inference runtime, stored in small verified parts
- `models/<model-id>/tokenizer.json` — matching BPE tokenizer
- `models/<model-id>/manifest.json` — config, dataset provenance, measured metrics, and PyTorch/NumPy weight digests
- `models/manifest.json` — available model summary
- `models/ATTRIBUTION.md` — page-level source links

The PyTorch training checkpoint is a local intermediate and is ignored by Git. The raw corpus and intermediate dataset manifest are stored in ignored `training/artifacts/data/`. The compact NumPy weights and tokenizer are included in the deployment so `/v1/models` lists only models the API can actually load. Inference reassembles `weights.npz.part-*` in memory and checks its SHA-256 digest before loading.

## API inference

`api/knowledge.py` validates a DATARA key created by `POST /api/personal/register`, retrieves shared Brain records, and supplies that evidence to the selected DATARA model. Training uses PyTorch; runtime inference uses NumPy and the matching tokenizer. A repetition and evidence-overlap check replaces a weak model draft with readable source excerpts and marks the fallback in `datara.generation_fallback`. The API supports OpenAI-compatible `GET /v1/models` and `POST /v1/chat/completions`, including server-sent-event streaming. Each model's context is limited to 256 tokens and the API accepts at most 128 generated tokens; the API key is limited to one chat request per second.

The legacy `training/model.py` 10M experiment is not deployed and is not advertised as a trained DATARA model.
