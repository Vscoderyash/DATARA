# DATARA 10M

DATARA now has a separate, locally trainable **10,164,288-parameter decoder-only language model**. Model weights are distinct from Brain records. Training and inference run on a local machine or dedicated model host; the Vercel API does not train or serve this checkpoint.

## Architecture

| Component | Configuration |
|---|---:|
| Vocabulary | 7,828 BPE tokens |
| Hidden width | 256 |
| Transformer blocks | 10 |
| Attention heads | 8 |
| Feed-forward width | 1,024 |
| Context window | 1,024 tokens |
| Token embeddings | Tied to output projection |
| Trainable parameters | **10,164,288** |

The model checks that its trainable parameter count is at least 10 million. The small task-calibration vector is used in the first 64 output logits; it is not an unused padding parameter.

Training samples are drawn from individual document windows, so next-token targets do not cross unrelated record boundaries. Long documents are split into context windows, short samples are padded with their padding targets excluded from the loss, and a fixed seed makes runs easier to reproduce (`--seed 1337` by default).

## How Brain and model work together

- DATARA Brain stores and retrieves changing, source-attributed facts.
- DATARA 10M is a separate language model that learns statistical language patterns from a training corpus.
- Updating Brain records does **not** update model weights.
- Fine-tuning DATARA 10M changes model weights and requires a new training run.
- The 10M model is an early experiment, not a Claude/GPT replacement. Parameter count alone does not establish capability.

## Requirements

Use Python 3.10+ and preferably a GPU. CPU training is supported but can be slow.

From the repository root:

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements-training.txt
```

Set the API URL and secret in your own terminal environment. Never commit the secret or paste it into a public issue/chat.

PowerShell:
```powershell
$env:DATARA_API_URL="https://datara-xi.vercel.app"
$env:CRON_SECRET="YOUR_CRON_SECRET"
python training/train.py --fetch --steps 1000
```

macOS/Linux:
```bash
export DATARA_API_URL="https://datara-xi.vercel.app"
export CRON_SECRET="YOUR_CRON_SECRET"
python training/train.py --fetch --steps 1000
```

The corpus export is paginated and protected by the existing CRON_SECRET. It exports only shared public Brain records, not private user indexes.

## Data requirement

The script refuses to train if it has fewer than 100,000 tokens or cannot build the required 7,828-token vocabulary. This is only a smoke-test threshold, not enough data to establish useful quality. Scaling-law research has suggested roughly 20 training tokens per parameter in one compute-optimal setting; for 10M parameters, that is about 200M tokens. This is an estimate, not a guarantee. Use clean, appropriately licensed data and evaluate on held-out data.

Outputs default to `training/artifacts/` (override with `DATARA_ARTIFACT_DIR`). The fetched corpus and dataset manifest are in `training/artifacts/data/`; tokenizer, checkpoint, run manifest, and JSONL training log are in `training/artifacts/`.

Do not upload training checkpoints or secrets to the public repository. The model is not trained until the training script completes and produces a checkpoint with a measured validation loss. After training, start the local chat with `python training/chat.py`.

## Serve the trained model

`training/server.py` provides `/v1/models` and `/v1/chat/completions` on a dedicated host. It requires a verified completed checkpoint and manifest in a persistent artifact directory, plus `TURSO_DATABASE_URL` and `TURSO_AUTH_TOKEN` so it can validate existing DATARA personal API keys. It returns HTTP 503 until a valid checkpoint is installed. Keep those environment values in the model host's secret settings.

Build the provided CPU inference container from the repository root and mount completed artifacts read-only at `/models/datara-10m`:

```bash
docker build -f Dockerfile.model -t datara-model .
docker run --rm -p 8000:8000 \
  -v "$PWD/training/artifacts:/models/datara-10m:ro" \
  -e TURSO_DATABASE_URL="$TURSO_DATABASE_URL" \
  -e TURSO_AUTH_TOKEN="$TURSO_AUTH_TOKEN" \
  datara-model
```

The container is a deployment package; it does not provision a host, HTTPS domain, or persistent volume. The repository currently has no production model-host URL or trained checkpoint, so the public production API is not yet available. Once hosted, the base URL is the host's HTTPS origin and the model ID is `datara-10m`.

Create a key by registering at `POST https://datara-xi.vercel.app/api/personal/register`; the response contains a key once. Revoke it through `POST https://datara-xi.vercel.app/api/personal/revoke-key` with `Authorization: Bearer <key>`. The server stores only the key hash and reuses the same key for model API access. Default limits are 30 requests per minute and 1,000 per day per key; configure them with `DATARA_MODEL_RATE_LIMIT_PER_MINUTE` and `DATARA_MODEL_RATE_LIMIT_PER_DAY`.

OpenAI-compatible request shape after deployment:

```bash
curl https://YOUR_MODEL_HOST/v1/chat/completions \
  -H "Authorization: Bearer YOUR_DATARA_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"datara-10m","messages":[{"role":"user","content":"Summarize the latest climate research."}],"stream":true}'
```

The response's `datara` metadata separates model-generated text from retrieved DATARA records and lists source URLs. `stream: true` returns server-sent events. This does not connect JARVIS or another client automatically; configure the client only if it supports a custom OpenAI-compatible base URL. The existing retrieval endpoint continues to expose `datara-brain`, a separate service that returns sourced records without generating an answer from model weights.

