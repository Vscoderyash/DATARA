"""Local, retrieval-grounded inference for DATARA's compact models."""
import json
from functools import lru_cache
from pathlib import Path

import torch
from tokenizers import Tokenizer

from training.small_models import DATARACompact, MODEL_CONFIGS, count_parameters

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_ROOT = PROJECT_ROOT / "models"


@lru_cache(maxsize=3)
def load_model(model_name):
    if model_name not in MODEL_CONFIGS:
        raise ValueError("Unknown DATARA model.")
    directory = MODEL_ROOT / model_name
    checkpoint = directory / "model.pt"
    tokenizer_file = directory / "tokenizer.json"
    manifest_file = directory / "manifest.json"
    if not checkpoint.is_file() or not tokenizer_file.is_file() or not manifest_file.is_file():
        raise FileNotFoundError(f"{model_name} is not trained and available on this deployment.")
    config = MODEL_CONFIGS[model_name]
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    model = DATARACompact(config)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    if count_parameters(model) != manifest.get("parameter_count"):
        raise ValueError(f"The deployed {model_name} checkpoint failed its parameter-count check.")
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    return model, tokenizer, manifest


def model_info(model_name):
    _, _, manifest = load_model(model_name)
    return manifest


def _sample_next(logits, temperature, top_k):
    if temperature <= 0:
        return int(torch.argmax(logits).item())
    logits = logits / max(0.05, min(float(temperature), 1.5))
    if top_k > 0:
        top_k = min(int(top_k), logits.numel())
        threshold = torch.topk(logits, top_k).values[-1]
        logits[logits < threshold] = float("-inf")
    probabilities = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probabilities, num_samples=1).item())


def generate_stream(model_name, prompt, max_tokens=96, temperature=0.2):
    model, tokenizer, _ = load_model(model_name)
    config = MODEL_CONFIGS[model_name]
    encoded = tokenizer.encode(prompt).ids
    bos = tokenizer.token_to_id("[BOS]")
    eos = tokenizer.token_to_id("[EOS]")
    input_ids = ([bos] if bos is not None else []) + encoded
    input_ids = input_ids[-(config.max_seq_len - 1):]
    generated = []
    previous_text = ""
    with torch.inference_mode():
        for _ in range(max(1, min(int(max_tokens), config.max_seq_len - 1))):
            context = torch.tensor([(input_ids + generated)[-config.max_seq_len:]], dtype=torch.long)
            logits, _ = model(context)
            next_id = _sample_next(logits[0, -1].clone(), temperature, top_k=24)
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
                # Byte-level tokenizers can finish a Unicode sequence across tokens.
                # Emit the full corrected prefix only when a decoder revises it.
                yield current_text
                previous_text = current_text


def generate_text(model_name, prompt, max_tokens=96, temperature=0.2):
    return "".join(generate_stream(model_name, prompt, max_tokens, temperature))
