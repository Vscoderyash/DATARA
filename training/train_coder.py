"""Train a from-scratch five-million or approximately ten-million-parameter text-and-code Transformer."""
import argparse
import ast
import hashlib
import json
import random
import sysconfig
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_SPECS = {
    "datara-coder-5m": {
        "vocab_size": 3708, "d_model": 208, "n_layers": 8, "n_heads": 8,
        "max_seq_len": 256, "task_bias": 96, "target_parameters": 5_000_000,
    },
    "datara-coder-10m": {
        "vocab_size": 4333, "d_model": 256, "n_layers": 10, "n_heads": 8,
        "max_seq_len": 256, "task_bias": 64, "target_parameters": 9_072_960,
    },
}
MODEL_NAME = "datara-coder-10m"
MODEL_DIR = PROJECT_ROOT / "models" / MODEL_NAME
VOCAB_SIZE = 4333
D_MODEL = 256
N_LAYERS = 10
N_HEADS = 8
MAX_SEQ_LEN = 256
TASK_BIAS = 64
BOS, EOS, PAD = "[BOS]", "[EOS]", "[PAD]"
MAX_FILES = 600
MAX_SOURCE_BYTES = 8_000_000
EXCLUDED_PARTS = {"test", "tests", "__pycache__", "site-packages", "ensurepip", "idle_test"}

from training.small_models import DATARACompact, ModelConfig, count_parameters

CONFIG = ModelConfig(MODEL_NAME, VOCAB_SIZE, D_MODEL, N_LAYERS, N_HEADS,
                     MAX_SEQ_LEN, TASK_BIAS, 9_072_960)


def configure_model(model_name):
    """Select one exact model configuration before building or training it."""
    global MODEL_NAME, MODEL_DIR, VOCAB_SIZE, D_MODEL, N_LAYERS, N_HEADS, MAX_SEQ_LEN, TASK_BIAS, CONFIG
    if model_name not in MODEL_SPECS:
        raise SystemExit(f"Choose one of the supported coder models: {', '.join(MODEL_SPECS)}.")
    spec = MODEL_SPECS[model_name]
    MODEL_NAME = model_name
    MODEL_DIR = PROJECT_ROOT / "models" / MODEL_NAME
    VOCAB_SIZE = spec["vocab_size"]
    D_MODEL = spec["d_model"]
    N_LAYERS = spec["n_layers"]
    N_HEADS = spec["n_heads"]
    MAX_SEQ_LEN = spec["max_seq_len"]
    TASK_BIAS = spec["task_bias"]
    CONFIG = ModelConfig(MODEL_NAME, VOCAB_SIZE, D_MODEL, N_LAYERS, N_HEADS,
                         MAX_SEQ_LEN, TASK_BIAS, spec["target_parameters"])
    return CONFIG

BUILTIN_TEXT_AND_CODE = [
    "User: Hi.\nAssistant: Hello! I can explain a topic or help with a small Python example.\n",
    "User: What is a variable in Python?\nAssistant: A variable is a name that refers to a value. For example, count = 3 binds the name count to the integer 3.\n",
    "User: What is a function?\nAssistant: A function groups reusable instructions. Define one with def, give it a name, and return a result when needed.\n",
    "User: Write a function that adds two numbers.\nAssistant: def add(a, b):\n    return a + b\n",
    "User: How do I handle an error in Python?\nAssistant: Use try and except around the operation that may fail, and catch the specific exception you can handle.\n",
    "User: Write a function to count words.\nAssistant: def count_words(text):\n    return len(text.split())\n",
    "User: What does a loop do?\nAssistant: A loop repeats instructions for each item or while a condition is true. Use for when iterating over a collection.\n",
    "User: Write a function that returns even numbers.\nAssistant: def evens(values):\n    return [value for value in values if value % 2 == 0]\n",
    "User: What is a dictionary?\nAssistant: A dictionary maps keys to values. Example: person = {\"name\": \"Ada\", \"age\": 36}.\n",
    "User: Write a JSON reader.\nAssistant: import json\n\ndef read_json(path):\n    with open(path, encoding=\"utf-8\") as handle:\n        return json.load(handle)\n",
    "User: Why use tests?\nAssistant: Tests check expected behavior and help catch regressions after code changes. Small focused tests are easier to diagnose.\n",
    "User: Write a simple test.\nAssistant: def test_add():\n    assert add(2, 3) == 5\n",
    "User: Explain a list comprehension.\nAssistant: A list comprehension builds a list from an iterable, optionally filtering items: squares = [n * n for n in numbers if n > 0].\n",
    "User: How can I read a file safely?\nAssistant: Use a with block so the file is closed automatically: with open(path, encoding=\"utf-8\") as handle: text = handle.read().\n",
    "User: What is an API?\nAssistant: An API is a defined interface that lets one program request data or actions from another program.\n",
    "User: Write a small HTTP handler example.\nAssistant: from http.server import BaseHTTPRequestHandler\n\nclass Handler(BaseHTTPRequestHandler):\n    def do_GET(self):\n        self.send_response(200)\n        self.end_headers()\n        self.wfile.write(b\"hello\")\n",
    "User: Write a function that checks whether a number is even.\nAssistant: def is_even(number):\n    return number % 2 == 0\n",
    "User: Write a function that reverses text.\nAssistant: def reverse_text(text):\n    return text[::-1]\n",
    "User: Write a factorial function.\nAssistant: def factorial(number):\n    if number < 0:\n        raise ValueError(\"number must be non-negative\")\n    result = 1\n    for value in range(2, number + 1):\n        result *= value\n    return result\n",
    "User: Write a function that finds the largest number.\nAssistant: def largest(values):\n    if not values:\n        raise ValueError(\"values must not be empty\")\n    return max(values)\n",
    "User: Write a function that calculates an average.\nAssistant: def average(values):\n    if not values:\n        return 0\n    return sum(values) / len(values)\n",
    "User: What does an if statement do?\nAssistant: An if statement runs a block when its condition is true. Use elif for another condition and else for the fallback.\n",
    "User: What is a class in Python?\nAssistant: A class defines a type of object and its behavior. Methods are functions defined inside the class and usually receive self as the first parameter.\n",
    "User: Write a class for a counter.\nAssistant: class Counter:\n    def __init__(self):\n        self.value = 0\n\n    def increment(self):\n        self.value += 1\n        return self.value\n",
    "User: Write a function that removes duplicates while preserving order.\nAssistant: def unique_items(values):\n    return list(dict.fromkeys(values))\n",
    "User: Write a function that counts letters.\nAssistant: from collections import Counter\n\ndef count_letters(text):\n    return Counter(character for character in text if character.isalpha())\n",
    "User: How do I sort a list of dictionaries by name?\nAssistant: people.sort(key=lambda item: item[\"name\"])\n",
    "User: Write a function that safely gets a dictionary value.\nAssistant: def get_name(record):\n    return record.get(\"name\", \"unknown\")\n",
    "User: Write a function that checks if a string is a palindrome.\nAssistant: def is_palindrome(text):\n    normalized = \"\".join(character.casefold() for character in text if character.isalnum())\n    return normalized == normalized[::-1]\n",
    "User: What is a list?\nAssistant: A list is an ordered, mutable collection. Example: colors = [\"red\", \"blue\"]. Use append to add an item.\n",
    "User: How can I write a text file?\nAssistant: def write_text(path, text):\n    with open(path, \"w\", encoding=\"utf-8\") as handle:\n        handle.write(text)\n",
    "User: Write a function that returns the first item or None.\nAssistant: def first_or_none(values):\n    return values[0] if values else None\n",
    "User: How can I catch a missing file?\nAssistant: from pathlib import Path\n\ndef read_if_present(path):\n    try:\n        return Path(path).read_text(encoding=\"utf-8\")\n    except FileNotFoundError:\n        return None\n",
    "User: What is recursion?\nAssistant: Recursion is when a function calls itself on a smaller problem. It needs a base case so the calls eventually stop.\n",
    "User: How should I debug a Python error?\nAssistant: Read the traceback from the bottom, identify the failing line, inspect the values at that point, and fix the cause. Add a small regression test.\n",
]


def _sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _deduplicate(documents):
    cleaned, seen = [], set()
    for document in documents:
        text = str(document).replace("\x00", "").strip()
        if len(text) < 40:
            continue
        fingerprint = hashlib.sha256(" ".join(text.casefold().split()).encode("utf-8")).hexdigest()
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        cleaned.append(text)
    return cleaned


def build_builtin_dataset(max_files=MAX_FILES, max_bytes=MAX_SOURCE_BYTES):
    """Use local Python standard-library source and docstrings; no network is needed."""
    root = Path(sysconfig.get_path("stdlib"))
    documents = list(BUILTIN_TEXT_AND_CODE)
    source_files, source_bytes = [], 0
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        if any(part.casefold() in EXCLUDED_PARTS for part in relative.parts):
            continue
        try:
            size = path.stat().st_size
            if size < 40 or size > 256_000 or source_bytes + size > max_bytes:
                continue
            source = path.read_text(encoding="utf-8", errors="replace")
            if not source.strip():
                continue
        except OSError:
            continue
        source_files.append(relative.as_posix())
        source_bytes += size
        documents.append(f"# Python standard-library source: {relative.as_posix()}\n{source}")
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        module_doc = ast.get_docstring(tree, clean=True)
        if module_doc and len(module_doc) >= 80:
            documents.append(f"Python module documentation for {relative.stem}:\n{module_doc}")
        for node in tree.body:
            if not isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            doc = ast.get_docstring(node, clean=True)
            if doc and len(doc) >= 80:
                documents.append(f"Python {node.__class__.__name__.replace('Def', '').lower()} {node.name}:\n{doc}")
        if len(source_files) >= max_files:
            break
    documents = _deduplicate(documents)
    if len(source_files) < 10 or source_bytes < 250_000 or len(documents) < 30:
        raise SystemExit(
            f"The local Python standard library source is too small ({len(source_files)} files, "
            f"{source_bytes:,} bytes). Install a full Python distribution and run again."
        )
    return documents, {"source_root": str(root), "source_files": source_files,
                       "source_file_count": len(source_files), "source_bytes": source_bytes}


def _split_documents(documents, seed):
    shuffled = list(documents)
    random.Random(seed).shuffle(shuffled)
    split = max(1, min(len(shuffled) - 1, int(len(shuffled) * 0.9)))
    return shuffled[:split], shuffled[split:]


def _train_tokenizer(documents, path):
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        documents,
        trainers.BpeTrainer(
            vocab_size=VOCAB_SIZE,
            min_frequency=1,
            special_tokens=[PAD, BOS, EOS, "[UNK]"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=True,
        ),
    )
    if tokenizer.get_vocab_size() != VOCAB_SIZE:
        raise SystemExit(f"BPE learned {tokenizer.get_vocab_size():,} IDs; the model requires {VOCAB_SIZE:,}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(path))
    return tokenizer


def _encode_chunks(documents, tokenizer):
    bos = tokenizer.token_to_id(BOS)
    eos = tokenizer.token_to_id(EOS)
    chunks = []
    for document in documents:
        token_ids = tokenizer.encode(document).ids
        if not token_ids:
            continue
        token_ids = [bos, *token_ids, eos]
        for start in range(0, len(token_ids) - 1, MAX_SEQ_LEN):
            sample = token_ids[start:start + MAX_SEQ_LEN + 1]
            if len(sample) >= 2:
                chunks.append((torch.tensor(sample[:-1], dtype=torch.long),
                               torch.tensor(sample[1:], dtype=torch.long)))
    return chunks


def _batch(chunks, batch_size, device):
    selected = random.choices(chunks, k=batch_size)
    length = max(len(inputs) for inputs, _ in selected)
    inputs, targets = [], []
    for x, y in selected:
        missing = length - len(x)
        inputs.append(torch.nn.functional.pad(x, (0, missing), value=0))
        targets.append(torch.nn.functional.pad(y, (0, missing), value=-100))
    return torch.stack(inputs).to(device), torch.stack(targets).to(device)


@torch.no_grad()
def _evaluate(model, chunks, device, batch_size, batches=12):
    model.eval()
    losses = []
    for offset in range(0, min(len(chunks), batch_size * batches), batch_size):
        selected = chunks[offset:offset + batch_size]
        if not selected:
            break
        length = max(len(x) for x, _ in selected)
        xs = [torch.nn.functional.pad(x, (0, length - len(x)), value=0) for x, _ in selected]
        ys = [torch.nn.functional.pad(y, (0, length - len(y)), value=-100) for _, y in selected]
        _, loss = model(torch.stack(xs).to(device), torch.stack(ys).to(device))
        if loss is not None and torch.isfinite(loss):
            losses.append(float(loss.item()))
    model.train()
    return sum(losses) / max(1, len(losses))


def parameter_breakdown(model):
    rows = []
    for label, prefix in [("Token embeddings", "token_embedding."),
                          ("Position embeddings", "position_embedding.")]:
        rows.append((label, sum(p.numel() for n, p in model.named_parameters() if n.startswith(prefix))))
    for index in range(CONFIG.n_layers):
        prefix = f"blocks.{index}."
        rows.append((f"Transformer block {index + 1}",
                     sum(p.numel() for n, p in model.named_parameters() if n.startswith(prefix))))
    rows.append(("Final LayerNorm", sum(p.numel() for n, p in model.named_parameters() if n.startswith("final_norm."))))
    rows.append(("Task calibration vector", sum(p.numel() for n, p in model.named_parameters() if n == "task_bias")))
    rows.append(("Output projection", 0))  # Tied to token_embedding.weight.
    return rows


def print_parameter_breakdown(model):
    rows = parameter_breakdown(model)
    print(f"{MODEL_NAME}: {count_parameters(model):,} trainable parameters")
    print(f"Architecture: vocab={VOCAB_SIZE:,}, width={D_MODEL}, blocks={N_LAYERS}, heads={N_HEADS}, context={MAX_SEQ_LEN}")
    for label, count in rows:
        print(f"  {label:<24} {count:>9,}")
    print(f"  {'TOTAL':<24} {sum(count for _, count in rows):>9,}")


def _export_weights(model_dir):
    checkpoint = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True)
    arrays = {name: tensor.detach().cpu().numpy().astype(np.float32, copy=False)
              for name, tensor in checkpoint["state_dict"].items()}
    inference_path = model_dir / "weights.npz"
    np.savez_compressed(inference_path, **arrays)
    digest = _sha256_file(inference_path)
    for old in model_dir.glob("weights.npz.part-*"):
        old.unlink()
    with inference_path.open("rb") as source:
        index = 0
        while chunk := source.read(128 * 1024):
            (model_dir / f"weights.npz.part-{index:03d}").write_bytes(chunk)
            index += 1
    inference_path.unlink()
    return digest


def train(steps=2500, batch_size=4, eval_every=100, seed=1337, device="auto", resume=False):
    if steps < 1 or batch_size < 1 or eval_every < 1:
        raise SystemExit("steps, batch-size, and eval-every must be positive integers.")
    documents, dataset = build_builtin_dataset()
    instruction_set = {document.strip() for document in BUILTIN_TEXT_AND_CODE}
    instruction_docs = [document for document in documents if document in instruction_set]
    corpus_docs = [document for document in documents if document not in BUILTIN_TEXT_AND_CODE]
    train_docs, val_docs = _split_documents(corpus_docs, seed)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer_path = MODEL_DIR / "tokenizer.json"
    previous_training = None
    previous_weights = None
    if resume:
        try:
            from training.inference import load_model
            previous_weights, tokenizer, previous_manifest = load_model(MODEL_NAME)
            previous_training = previous_manifest.get("training")
        except Exception as exc:
            raise SystemExit(f"Could not resume {MODEL_NAME}: {exc}") from exc
    else:
        tokenizer = _train_tokenizer([*train_docs, *instruction_docs], tokenizer_path)
    train_chunks = _encode_chunks(train_docs, tokenizer)
    val_chunks = _encode_chunks(val_docs, tokenizer)
    instruction_chunks = _encode_chunks(instruction_docs, tokenizer)
    if not train_chunks or not val_chunks or not instruction_chunks:
        raise SystemExit("The built-in corpus did not produce both training and validation token windows.")

    selected_device = "cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device
    random.seed(seed)
    torch.manual_seed(seed)
    model = DATARACompact(CONFIG).to(selected_device)
    if previous_weights is not None:
        model.load_state_dict({name: torch.from_numpy(value) for name, value in previous_weights.items()}, strict=True)
    parameter_count = count_parameters(model)
    if parameter_count != CONFIG.target_parameters:
        raise SystemExit(f"Expected exactly {CONFIG.target_parameters:,} parameters, got {parameter_count:,}.")
    print_parameter_breakdown(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    best_loss = _evaluate(model, val_chunks, selected_device, batch_size) if resume else float("inf")
    best_step = 0
    if resume:
        torch.save({"state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()}},
                   MODEL_DIR / "model.pt")
    started = time.perf_counter()
    log_path = MODEL_DIR / "training.jsonl"
    log_path.write_text("", encoding="utf-8")
    for step in range(1, steps + 1):
        model.train()
        batch_source = instruction_chunks if random.random() < 0.4 else train_chunks
        inputs, targets = _batch(batch_source, batch_size, selected_device)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(inputs, targets)
        if loss is None or not torch.isfinite(loss):
            raise SystemExit(f"Training became unstable at step {step}.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % eval_every == 0 or step == steps:
            validation = _evaluate(model, val_chunks, selected_device, batch_size)
            elapsed = round(time.perf_counter() - started, 1)
            print(f"step {step}/{steps} · train loss {loss.item():.4f} · validation loss {validation:.4f} · {elapsed}s", flush=True)
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"step": step, "training_loss": float(loss.item()),
                                         "validation_loss": validation, "elapsed_seconds": elapsed}) + "\n")
            if validation < best_loss:
                best_loss, best_step = validation, step
                torch.save({"state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()}},
                           MODEL_DIR / "model.pt")

    checkpoint_hash = _sha256_file(MODEL_DIR / "model.pt")
    inference_hash = _export_weights(MODEL_DIR)
    manifest = {
        "id": MODEL_NAME, "status": "trained", "architecture": "decoder_lm",
        "parameter_count": parameter_count,
        "config": {"vocab_size": VOCAB_SIZE, "d_model": D_MODEL, "n_layers": N_LAYERS,
                   "n_heads": N_HEADS, "max_seq_len": MAX_SEQ_LEN, "task_bias": TASK_BIAS,
                   "feed_forward_width": 4 * D_MODEL, "tied_token_output_weights": True},
        "parameter_breakdown": {name: count for name, count in parameter_breakdown(model)},
        "created_at": datetime.now(timezone.utc).isoformat(),
        "training": {"steps_requested": steps, "best_step": best_step, "batch_size": batch_size,
                     "training_documents": len(train_docs) + len(instruction_docs), "validation_documents": len(val_docs),
                     "instruction_examples": len(instruction_docs), "instruction_batch_ratio": 0.4,
                     "training_windows": len(train_chunks), "instruction_windows": len(instruction_chunks),
                     "validation_windows": len(val_chunks),
                     "best_validation_loss": best_loss, "device": selected_device, "seed": seed,
                     "optimizer": "AdamW", "objective": "causal next-token cross entropy",
                     "resumed_from_previous_checkpoint": bool(resume),
                     "previous_training": previous_training},
        "dataset": {"kind": "local Python standard library plus original built-in text/code examples",
                    "license": "Python standard-library sources retain their PSF License; built-in examples are original.",
                    "source_file_count": dataset["source_file_count"], "source_bytes": dataset["source_bytes"],
                    "document_count": len(documents), "source_root": "Python standard library via sysconfig",
                    "source_file_names": dataset["source_files"]},
        "checkpoint_sha256": checkpoint_hash, "inference_sha256": inference_hash,
        "tokenizer_sha256": _sha256_file(tokenizer_path),
    }
    (MODEL_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (MODEL_DIR / "model.pt").unlink(missing_ok=True)
    summary_path = PROJECT_ROOT / "models" / "manifest.json"
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        model_rows = [row for row in summary.get("models", []) if row.get("id") != MODEL_NAME]
    except (OSError, ValueError):
        model_rows = []
    model_rows.append({"id": MODEL_NAME, "parameter_count": parameter_count,
                       "architecture": "decoder_lm", "validation_loss": best_loss,
                       "source_files": dataset["source_file_count"]})
    summary_path.write_text(json.dumps({"models": model_rows}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {MODEL_NAME}: {parameter_count:,} parameters, best validation loss {best_loss:.4f} at step {best_step}.")
    print(f"Runnable model artifacts: {MODEL_DIR}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--model", choices=sorted(MODEL_SPECS), default=MODEL_NAME,
                        help="select the 5M or 10M class text-and-code model")
    parser.add_argument("--resume", action="store_true", help="continue training this model's existing checkpoint")
    parser.add_argument("--show-parameters", action="store_true", help="print the exact model parameter breakdown and exit")
    args = parser.parse_args()
    configure_model(args.model)
    if args.show_parameters:
        model = DATARACompact(CONFIG)
        print_parameter_breakdown(model)
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but PyTorch cannot find a CUDA device.")
    train(args.steps, args.batch_size, args.eval_every, args.seed, args.device, args.resume)


if __name__ == "__main__":
    main()
