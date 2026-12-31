# DATARA 1M text-and-code Transformer

This is a decoder-only Transformer trained from random initialization. It uses PyTorch for backpropagation and AdamW updates, then exports float32 weights for DATARA's NumPy CPU inference runtime. It does not use a pretrained checkpoint.

## Run it

Install the training dependencies into the project environment, then train:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-training.txt
.venv\Scripts\python.exe -m training.train_coder --steps 2500
```

The default device is CUDA when PyTorch finds a compatible GPU and CPU otherwise. A short smoke run can use `--steps 2 --batch-size 2`; that checks the pipeline but does not train a useful model. Print the parameter count without training with:

```powershell
.venv\Scripts\python.exe -m training.train_coder --show-parameters
```

Run a prompt after training:

```powershell
.venv\Scripts\python.exe -m training.run_coder --prompt "Write a Python function that adds two numbers."
```

Omit `--prompt` for a small interactive terminal chat. `--temperature` controls sampling randomness and `--max-tokens` limits the answer. DATARA exposes this model as `datara-coder-1m` at `GET /v1/models` and `POST /v1/chat/completions` after deployment.

## Architecture and exact parameter count

The tokenizer is byte-level BPE with 4,333 token IDs. The Transformer has a 96-value embedding, five causal blocks, six attention heads per block, a 384-value feed-forward layer, a 256-token context, learned position embeddings, LayerNorm, and residual connections. Training and generation both use beginning/end markers. Each block's combined Q, K, and V projection is split into three matrices during attention. The output projection reuses the token embedding weights, so it adds no second copy of the vocabulary matrix.

| Component | Parameters |
|---|---:|
| Token embeddings | 415,968 |
| Position embeddings | 24,576 |
| Transformer block 1 | 111,840 |
| Transformer block 2 | 111,840 |
| Transformer block 3 | 111,840 |
| Transformer block 4 | 111,840 |
| Transformer block 5 | 111,840 |
| Final LayerNorm | 192 |
| Task calibration vector | 64 |
| Tied output projection, additional weights | 0 |
| **Total** | **1,000,000** |

Each block contains 192 LayerNorm values, 27,936 Q/K/V projection values, 9,312 attention-output projection values, another 192 LayerNorm values, 37,248 feed-forward expansion values, and 36,960 feed-forward contraction values. Those add up to 111,840 parameters per block.

## Dataset and what this model can do

The built-in corpus is assembled from up to 600 Python standard-library `.py` source files available in the installed Python distribution, their module/function/class docstrings, and original short text-and-code examples. About 40% of training batches draw from those examples so the model sees basic user-to-assistant patterns repeatedly. It filters duplicate documents and excludes test and package-install directories. The script records corpus sizes, file names, tokenizer digest, model-weight digest, training loss, and validation loss in the model manifest. The Python standard library retains its PSF License. The checkpoint in this workspace completed a 2,500-step from-scratch run followed by two instruction-mix passes; a prompt asking it to add two numbers generated `def add(a, b): return a + b` in the local check.

Tokens are small text pieces. The BPE tokenizer maps each piece to an integer ID. The embedding table turns each ID into a 96-number vector, and the learned position table adds information about where the token appears. Causal attention uses Q, K, and V matrices so each position can use only earlier tokens. The feed-forward layer transforms the attended vector. Residual connections add the old vector back, and LayerNorm keeps values steady. Training compares the predicted next-token scores with the next real token, backpropagates the cross-entropy loss, clips gradients, and updates the weights with AdamW. Generation repeatedly samples a next token from temperature-scaled scores.

This 1M-parameter experiment is not comparable to Claude or Codex and cannot know everything or reliably solve arbitrary coding tasks. Its local corpus is small and its context is 256 tokens; the early 500-step pilot produced weak text. Longer training and the instruction-mix pass improved the narrow examples, but the model still lacks the scale, data, and post-training of frontier systems. BPE, much larger licensed code/text corpora, instruction and preference post-training, evaluation, and sandboxed tool execution are separate scaling steps; tools add external capabilities and do not come from parameter count alone.

The full transformer architecture and training loop are in `training/small_models.py` and `training/train_coder.py`; the CPU generation path is in `training/inference.py` and `training/run_coder.py`.
