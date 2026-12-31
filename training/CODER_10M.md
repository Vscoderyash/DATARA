# DATARA 10M text-and-code Transformer

`datara-coder-10m` is a decoder-only Transformer architecture trained from random initialization. The existing `datara-coder-1m` checkpoint remains unchanged. The new model uses PyTorch for training and the existing NumPy CPU inference runtime.

## Train and run

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-training.txt
.venv\Scripts\python.exe -m training.train_coder --model datara-coder-10m --show-parameters
.venv\Scripts\python.exe -m training.train_coder --model datara-coder-10m --steps 2500 --batch-size 1
.venv\Scripts\python.exe -m training.run_coder --model datara-coder-10m --prompt "Write a Python function that adds two numbers."
```

The architecture has 9,072,960 trainable parameters, approximately ten million. The default device is CUDA when available and CPU otherwise. CPU training at this size can take a long time; use `--steps 2 --batch-size 1` only to smoke-test the pipeline. A smoke run is not a usable trained checkpoint. The API lists and serves the model only after a full training run has exported its weights, tokenizer, and trained manifest into `models/datara-coder-10m/`.

## Architecture

The model uses the existing 4,333-token byte-level BPE tokenizer, 256-value embeddings, ten causal Transformer blocks, eight attention heads, a 1,024-value feed-forward layer, a 256-token context, learned position embeddings, LayerNorm, residual connections, and tied token input/output weights.

| Component | Parameters |
|---|---:|
| Token embeddings | 1,109,248 |
| Position embeddings | 65,536 |
| Ten Transformer blocks | 7,897,600 |
| Final LayerNorm | 512 |
| Task calibration vector | 64 |
| Additional output projection | 0 |
| **Total** | **9,072,960** |

The model is about nine times larger than `datara-coder-1m`, but size alone does not establish better quality. It uses the same small local standard-library corpus and original examples. Evaluate the trained model before treating it as broadly capable; it is not comparable to Claude or Codex.

The committed CPU run completed 2,500 optimizer steps with batch size 1. Its best validation loss was 6.4450 at step 2,450, using 483 local Python standard-library source files plus the built-in examples. The NumPy generation runtime loads the checkpoint, but direct free-form generations are still unreliable at this size and with this small corpus. DATARA's chat API separately handles greetings and arithmetic and can use retrieved Brain records as evidence; this checkpoint does not contain all of Wikipedia.
