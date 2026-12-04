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

Outputs are written locally:
- `training/data/brain_corpus.jsonl`
- `training/tokenizer.json`
- `training/datara-10m.pt`

Do not upload training checkpoints or secrets to the public repository. The model is not trained until the training script completes and produces a checkpoint with a measured validation loss. After training, start the local chat with `python training/chat.py`.

## Connect a chat client

The existing personal API-key and MCP flow can connect Jarvis to DATARA Brain search. That returns retrieved records; it does not run the 10M model. Generated model answers through DATARA's API require a separately hosted, authenticated inference service and an explicit server-side provider connection. This repository does not currently configure that host or contain a trained checkpoint.

