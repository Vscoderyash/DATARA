# DATARA Tiny-1M

DATARA now has a separate, offline-trainable **1,000,000-parameter decoder-only language model**. It is not deployed inside the Vercel API: training and inference belong on a local machine or a GPU host, while Vercel continues to serve the shared Brain and retrieval API.

## Architecture

| Component | Configuration |
|---|---:|
| Vocabulary | 7,828 BPE tokens |
| Hidden width | 96 |
| Transformer blocks | 2 |
| Attention heads | 4 |
| Feed-forward width | 384 |
| Context window | 256 tokens |
| Token embeddings | Tied to output projection |
| Trainable parameters | **Exactly 1,000,000** |

The parameter count is checked by the model itself. The small task-calibration vector is used in the first 64 output logits; it is not an unused padding parameter.

Training samples are drawn from individual document windows, so next-token targets do not cross unrelated record boundaries. Long documents are split into overlapping context windows, short samples are padded with their padding targets excluded from the loss, and a fixed seed makes runs easier to reproduce (`--seed 1337` by default). This improves the quality and repeatability of training while keeping the architecture at exactly one million parameters.

## How Brain and model work together

- DATARA Brain stores and retrieves changing, source-attributed facts.
- Tiny-1M is a separate language model that learns statistical language patterns from a training corpus.
- Updating Brain records does **not** update model weights.
- Fine-tuning Tiny-1M changes model weights and requires a new training run.
- The 1M model is an experimental starter model, not a Claude/GPT replacement. A million parameters is tiny by modern language-model standards.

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

The script refuses to train if it has fewer than 100,000 tokens or cannot build the required 7,828-token vocabulary. That prevents a misleading "trained model" result from a tiny dataset. For useful language-model quality, aim for millions to billions of clean tokens and evaluate on held-out data. More parameters alone do not create intelligence.

Outputs are written locally:
- `training/data/brain_corpus.jsonl`
- `training/tokenizer.json`
- `training/datara-tiny-1m.pt`

Do not upload training checkpoints or secrets to the public repository. The model is not trained until the training script completes and produces a checkpoint with a measured validation loss. After training, start the local chat with `python training/chat.py`.

