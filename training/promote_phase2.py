"""Install a completed local Phase 2 QA model for DATARA inference."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", help="Training job ID shown in the Input tab or worker terminal")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{32}", args.job):
        parser.error("Expected a 32-character job ID.")
    source = ROOT / "training/artifacts/phase2" / args.job / "model"
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("id") != "datara-phase2" or manifest.get("status") != "trained"
            or manifest.get("architecture") != "extractive_qa"):
        raise ValueError("The staged model is incomplete.")
    parts = sorted(source.glob("weights.npz.part-*"))
    if not parts or [p.name for p in parts] != [f"weights.npz.part-{i:03d}" for i in range(len(parts))]:
        raise ValueError("The staged weights are incomplete.")
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part.read_bytes())
    if digest.hexdigest() != manifest.get("inference_sha256") or not (source / "tokenizer.json").is_file():
        raise ValueError("The staged model failed verification.")
    destination = ROOT / "models/datara-phase2"
    if destination.exists():
        raise SystemExit("models/datara-phase2 already exists. Move it aside before installing another model.")
    with tempfile.TemporaryDirectory(dir=ROOT / "models") as temporary:
        staged = Path(temporary) / "model"
        shutil.copytree(source, staged)
        staged.rename(destination)
    summary_path = ROOT / "models/manifest.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["models"] = [m for m in summary.get("models", []) if m.get("id") != "datara-phase2"]
    summary["models"].append({"id": "datara-phase2", "parameter_count": manifest["parameter_count"],
                              "architecture": "extractive_qa",
                              "validation_loss": manifest["training"]["validation_loss"],
                              "span_token_f1": manifest["training"]["span_token_f1"]})
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Installed {destination}. Commit and deploy the model files to enable the API model.")


if __name__ == "__main__":
    main()
