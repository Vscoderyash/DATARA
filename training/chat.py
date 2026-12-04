"""Run a trained DATARA 10M checkpoint as a local command-line chat."""
import argparse
from pathlib import Path

import torch

from model import DATARA10M, MAX_SEQ_LEN, MODEL_NAME, MIN_PARAMETER_COUNT

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def generate(model, tokenizer, prompt, device, max_new_tokens=120, temperature=0.8, top_k=40):
    bos = tokenizer.token_to_id("[BOS]")
    eos = tokenizer.token_to_id("[EOS]")
    encoded = tokenizer.encode(prompt).ids
    ids = [bos] + encoded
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
    return tokenizer.decode(ids[1:], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(ROOT / "datara-10m.pt"))
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    tokenizer_path = ROOT / "tokenizer.json"
    if not checkpoint_path.exists() or not tokenizer_path.exists():
        raise SystemExit("Train DATARA first; checkpoint and tokenizer files are missing.")

    from tokenizers import Tokenizer
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"
    )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint.get("model_name") != MODEL_NAME or checkpoint.get("parameter_count", 0) < MIN_PARAMETER_COUNT:
        raise SystemExit("Checkpoint is not a verified DATARA 10M-plus model.")
    model = DATARA10M().to(device)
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

