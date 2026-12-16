"""Small, CPU-only NumPy inference for DATARA compact models."""
import hashlib
import io
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_ROOT = PROJECT_ROOT / "models"
MODEL_CONFIGS = {
    "datara-100k": {"vocab_size": 672, "d_model": 48, "n_layers": 2, "n_heads": 4,
                    "max_seq_len": 256, "task_bias": 64},
    "datara-500k": {"vocab_size": 3072, "d_model": 80, "n_layers": 3, "n_heads": 5,
                    "max_seq_len": 256, "task_bias": 80},
    "datara-1m": {"vocab_size": 4333, "d_model": 96, "n_layers": 5, "n_heads": 6,
                  "max_seq_len": 256, "task_bias": 64},
}


def _checkpoint_bytes(directory, manifest):
    checkpoint = directory / "weights.npz"
    if checkpoint.is_file():
        checkpoint_bytes = checkpoint.read_bytes()
    else:
        parts = sorted(directory.glob("weights.npz.part-*"))
        expected_names = [f"weights.npz.part-{index:03d}" for index in range(len(parts))]
        if not parts or [part.name for part in parts] != expected_names:
            raise FileNotFoundError(f"{manifest.get('id', 'DATARA')} inference weights are incomplete.")
        checkpoint_bytes = b"".join(part.read_bytes() for part in parts)
    expected_hash = manifest.get("inference_sha256")
    actual_hash = hashlib.sha256(checkpoint_bytes).hexdigest()
    if expected_hash and actual_hash != expected_hash:
        raise ValueError(f"The {manifest.get('id', 'DATARA')} inference weights failed their SHA-256 check.")
    return checkpoint_bytes


@lru_cache(maxsize=3)
def load_model(model_name):
    if model_name not in MODEL_CONFIGS:
        raise ValueError("Unknown DATARA model.")
    directory = MODEL_ROOT / model_name
    checkpoint = directory / "weights.npz"
    checkpoint_parts = list(directory.glob("weights.npz.part-*"))
    tokenizer_file = directory / "tokenizer.json"
    manifest_file = directory / "manifest.json"
    if not (checkpoint.is_file() or checkpoint_parts) or not tokenizer_file.is_file() or not manifest_file.is_file():
        raise FileNotFoundError(f"{model_name} is not trained and available on this deployment.")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    with np.load(io.BytesIO(_checkpoint_bytes(directory, manifest)), allow_pickle=False) as archive:
        weights = {name: archive[name] for name in archive.files}
    parameter_count = sum(value.size for value in weights.values())
    if parameter_count != manifest.get("parameter_count"):
        raise ValueError(f"The deployed {model_name} weights failed their parameter-count check.")
    if any(value.dtype != np.float32 or not np.isfinite(value).all() for value in weights.values()):
        raise ValueError(f"The deployed {model_name} weights contain invalid numeric values.")
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    return weights, tokenizer, manifest


def model_info(model_name):
    _, _, manifest = load_model(model_name)
    return manifest


def _layer_norm(values, weights, prefix):
    mean = values.mean(axis=-1, keepdims=True)
    centered = values - mean
    variance = np.mean(centered * centered, axis=-1, keepdims=True)
    normalized = centered / np.sqrt(variance + np.float32(1e-5))
    return normalized * weights[prefix + ".weight"] + weights[prefix + ".bias"]


def _linear(values, weights, prefix):
    return values @ weights[prefix + ".weight"].T + weights[prefix + ".bias"]


def _forward(weights, token_ids, config):
    """Run one causal forward pass using the same trained transformer weights."""
    length = len(token_ids)
    if not length or length > config["max_seq_len"]:
        raise ValueError("DATARA inference requires 1 to 256 context tokens.")
    positions = np.arange(length, dtype=np.int64)
    x = weights["token_embedding.weight"][np.asarray(token_ids, dtype=np.int64)]
    x = x + weights["position_embedding.weight"][positions]
    heads = config["n_heads"]
    head_dim = config["d_model"] // heads
    causal_mask = np.triu(np.full((length, length), -np.inf, dtype=np.float32), k=1)
    for index in range(config["n_layers"]):
        prefix = f"blocks.{index}"
        qkv = _linear(_layer_norm(x, weights, prefix + ".norm1"), weights, prefix + ".qkv")
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(length, heads, head_dim).transpose(1, 0, 2)
        k = k.reshape(length, heads, head_dim).transpose(1, 0, 2)
        v = v.reshape(length, heads, head_dim).transpose(1, 0, 2)
        scores = (q @ k.transpose(0, 2, 1)) * np.float32(1.0 / math.sqrt(head_dim))
        scores = scores + causal_mask[None, :, :]
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        attention = np.exp(scores)
        attention /= np.sum(attention, axis=-1, keepdims=True)
        attended = attention @ v
        attended = attended.transpose(1, 0, 2).reshape(length, config["d_model"])
        x = x + _linear(attended, weights, prefix + ".proj")
        hidden = _layer_norm(x, weights, prefix + ".norm2")
        hidden = _linear(hidden, weights, prefix + ".fc1")
        # Tanh GELU closely matches PyTorch's exact GELU for these compact models.
        inner = np.float32(math.sqrt(2.0 / math.pi)) * (hidden + np.float32(0.044715) * hidden ** 3)
        hidden = np.float32(0.5) * hidden * (np.float32(1.0) + np.tanh(inner))
        x = x + _linear(hidden, weights, prefix + ".fc2")
    x = _layer_norm(x, weights, "final_norm")
    logits = x @ weights["token_embedding.weight"].T
    bias_size = config["task_bias"]
    logits[:, :bias_size] += weights["task_bias"][None, :]
    return logits


def _sample_next(logits, temperature, top_k):
    if temperature <= 0:
        return int(np.argmax(logits))
    scores = logits.astype(np.float64) / max(0.05, min(float(temperature), 1.5))
    if top_k > 0:
        top_k = min(int(top_k), scores.size)
        keep = np.argpartition(scores, -top_k)[-top_k:]
        mask = np.ones(scores.size, dtype=bool)
        mask[keep] = False
        scores[mask] = -np.inf
    scores -= np.max(scores)
    probabilities = np.exp(scores)
    probabilities /= probabilities.sum()
    return int(np.random.choice(scores.size, p=probabilities))


def generate_stream(model_name, prompt, max_tokens=96, temperature=0.2):
    weights, tokenizer, _ = load_model(model_name)
    config = MODEL_CONFIGS[model_name]
    encoded = tokenizer.encode(prompt).ids
    bos = tokenizer.token_to_id("[BOS]")
    eos = tokenizer.token_to_id("[EOS]")
    input_ids = ([bos] if bos is not None else []) + encoded
    input_ids = input_ids[-(config["max_seq_len"] - 1):]
    generated = []
    previous_text = ""
    for _ in range(max(1, min(int(max_tokens), config["max_seq_len"] - 1))):
        context = (input_ids + generated)[-config["max_seq_len"]:]
        logits = _forward(weights, context, config)
        next_id = _sample_next(logits[-1], temperature, top_k=24)
        if next_id == eos:
            break
        generated.append(next_id)
        current_text = tokenizer.decode(generated, skip_special_tokens=True)
        if current_text.startswith(previous_text):
            delta = current_text[len(previous_text):]
            if delta:
                yield delta
                previous_text = current_text
        else:
            yield current_text
            previous_text = current_text


def generate_text(model_name, prompt, max_tokens=96, temperature=0.2):
    return "".join(generate_stream(model_name, prompt, max_tokens, temperature))
