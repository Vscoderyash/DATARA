# DATARA 5M text-and-code Transformer

`datara-coder-5m` is a decoder-only Transformer trained from random initialization. It uses the same PyTorch training loop and NumPy CPU inference runtime as the DATARA 10M model, with a smaller architecture suitable for standard hardware.

## Train and run

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-training.txt
.venv\Scripts\python.exe -m training.train_coder --model datara-coder-5m --show-parameters
.venv\Scripts\python.exe -m training.train_coder --model datara-coder-5m --steps 2500 --batch-size 1
.venv\Scripts\python.exe -m training.run_coder --model datara-coder-5m --prompt "Write a Python function that adds two numbers."
```

CUDA is used automatically when PyTorch finds a compatible GPU; CPU is used otherwise. Training starts from random weights. The API lists the model after its weights, tokenizer, and trained manifest are deployed.

The committed CPU run completed 2,500 optimizer steps with batch size 1. Its best validation loss was 6.4903 at step 2,400, using 483 local Python standard-library source files plus the built-in examples. The NumPy generation runtime loads the checkpoint, but direct free-form generations are still unreliable at this size and with this small corpus. DATARA's chat API separately handles greetings and arithmetic and can use retrieved Brain records as evidence; this checkpoint does not contain all of Wikipedia.

## Architecture and exact parameter count

The byte-level BPE tokenizer has 3,708 token IDs. The Transformer has 208-value embeddings, eight causal blocks, eight attention heads per block, a 832-value feed-forward layer, a 256-token context, learned position embeddings, LayerNorm, residual connections, and tied token input/output weights.

| Component | Parameters |
|---|---:|
| Token embeddings | 771,264 |
| Position embeddings | 53,248 |
| Transformer block 1 | 521,872 |
| Transformer block 2 | 521,872 |
| Transformer block 3 | 521,872 |
| Transformer block 4 | 521,872 |
| Transformer block 5 | 521,872 |
| Transformer block 6 | 521,872 |
| Transformer block 7 | 521,872 |
| Transformer block 8 | 521,872 |
| Final LayerNorm | 416 |
| Task calibration vector | 96 |
| Tied output projection, additional weights | 0 |
| **Total** | **5,000,000** |

Each block contains 416 LayerNorm values, 130,416 Q/K/V projection values, 43,472 attention-output projection values, another 416 LayerNorm values, 173,888 feed-forward expansion values, and 173,264 feed-forward contraction values. Those add up to 521,872 parameters per block.

## Training data and limits

The built-in corpus is assembled from up to 600 local Python standard-library source files, their docstrings, and a small set of original text-and-code examples. It removes exact normalized duplicate documents before training. The model learns next-token prediction through cross-entropy, backpropagation, and AdamW updates. The manifest records the files, tokenizer and weight digests, training steps, and validation loss.

This model has five times as many weights as the 1M experiment, but it uses the same small corpus and 256-token context. More parameters alone do not add Wikipedia knowledge or guarantee better answers. It remains an experiment, not a replacement for Claude or Codex.
