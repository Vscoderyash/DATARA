"""Run a trained DATARA 10M checkpoint as a local command-line chat."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import torch

try:
    from .model import DATARA10M, MAX_SEQ_LEN, MODEL_NAME, MIN_PARAMETER_COUNT, count_parameters
except ImportError:
    from model import DATARA10M, MAX_SEQ_LEN, MODEL_NAME, MIN_PARAMETER_COUNT, count_parameters

ROOT = Path(__file__).resolve().parent
ARTIFACT_DIR = Path(os.getenv("DATARA_ARTIFACT_DIR", ROOT / "artifacts")).expanduser()


def _sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.no_grad()
def generate_tokens(model, tokenizer, prompt, device, max_new_tokens=120, temperature=0.8, top_k=40):
    bos = tokenizer.token_to_id("[BOS]")
    eos = tokenizer.token_to_id("[EOS]")
    encoded = tokenizer.encode(prompt).ids
    ids = [bos] + encoded
    previous_text = ""
    for _ in range(max_new_tokens):
        context = torch.tensor([ids[-MAX_SEQ_LEN:]], dtype=torch.long, device=device)
        logits, _ = model(context)
        next_logits = logits[0, -1, :] / max(temperature, 1e-4)
        if top_k > 0:
            threshold = torch.topk(next_logits, min(top_k, next_logits.numel())).values[-1]
            next_logits[next_logits < threshold] = float("-inf")
        probabilities = torch.softmax(next_logits, dim=-1)
        next_id = int(torch.multinomial(probabilities, num_samples=1).item())
        if next_id == eos:
            break
        ids.append(next_id)
        decoded = tokenizer.decode(ids[1:], skip_special_tokens=True)
        fragment = decoded[len(previous_text):]
        previous_text = decoded
        if fragment:
            yield fragment


def generate(model, tokenizer, prompt, device, max_new_tokens=120, temperature=0.8, top_k=40):
    return "".join(generate_tokens(model, tokenizer, prompt, device, max_new_tokens, temperature, top_k))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=os.getenv("DATARA_CHECKPOINT_PATH", str(ARTIFACT_DIR / "datara-10m.pt")))
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    tokenizer_path = checkpoint_path.parent / "tokenizer.json"
    manifest_path = checkpoint_path.parent / "run_manifest.json"
    if not checkpoint_path.exists() or not tokenizer_path.exists() or not manifest_path.exists():
        raise SystemExit("Train DATARA first; a verified checkpoint, tokenizer, and run manifest are required.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("training_completed") is not True
            or manifest.get("model_name") != MODEL_NAME
            or int(manifest.get("parameter_count", 0)) < MIN_PARAMETER_COUNT
            or int(manifest.get("best_checkpoint_step", 0) or 0) < 1
            or not isinstance(manifest.get("validation_loss"), (float, int))
            or not math.isfinite(float(manifest["validation_loss"]))):
        raise SystemExit("The training run is not marked complete.")
    if _sha256_file(checkpoint_path) != manifest.get("checkpoint_sha256"):
        raise SystemExit("The checkpoint does not match the completed training manifest.")
    if _sha256_file(tokenizer_path) != manifest.get("tokenizer_sha256"):
        raise SystemExit("The tokenizer does not match the completed training manifest.")

    from tokenizers import Tokenizer
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"
    )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = DATARA10M().to(device)
    parameter_count = count_parameters(model)
    if (checkpoint.get("model_name") != MODEL_NAME
            or checkpoint.get("parameter_count") != parameter_count
            or checkpoint.get("parameter_count", 0) < MIN_PARAMETER_COUNT
            or checkpoint.get("step", 0) != manifest.get("best_checkpoint_step")
            or not isinstance(checkpoint.get("validation_loss"), (float, int))
            or not math.isfinite(float(checkpoint["validation_loss"]))
            or float(checkpoint["validation_loss"]) != float(manifest["validation_loss"])):
        raise SystemExit("Checkpoint is not a verified DATARA 10M-plus model.")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    print(f"DATARA 10M loaded on {device}. Type /exit to quit.")
    while True:
        try:
            prompt = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if prompt.lower() in {"/exit", "/quit"}:
            break
        if not prompt:
            continue
        answer = generate(model, tokenizer, "User: " + prompt + "\nAssistant:", device,
                          max_new_tokens=args.max_new_tokens, temperature=args.temperature)
        print("\nDATARA: " + answer)


if __name__ == "__main__":
    main()

