"""Install all completed, verified span checkpoints into the deployment folder."""
import hashlib
import json
import shutil

from training.qa_data import ROOT
from training.small_models import MODEL_CONFIGS
from training.train_spans import STAGE


def main():
    verified = []
    for name in MODEL_CONFIGS:
        folder = STAGE / 'models' / name
        manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
        parts = sorted(folder.glob('weights.npz.part-*'))
        digest = hashlib.sha256(b''.join(part.read_bytes() for part in parts)).hexdigest()
        if not parts or digest != manifest.get('inference_sha256') or manifest.get('architecture') != 'extractive_qa':
            raise ValueError(f'{name}: incomplete or mismatched checkpoint')
        verified.append((name, folder, manifest, parts))
    summaries = []
    for name, folder, manifest, parts in verified:
        destination = ROOT / 'models' / name
        destination.mkdir(parents=True, exist_ok=True)
        for file in [*parts, folder / 'tokenizer.json', folder / 'training.jsonl', folder / 'manifest.json']:
            shutil.copyfile(file, destination / file.name)
        keep = {part.name for part in parts}
        for stale in destination.glob('weights.npz.part-*'):
            if stale.name not in keep:
                stale.unlink()
        summaries.append({'id': name, 'parameter_count': manifest['parameter_count'],
                          'architecture': 'extractive_qa',
                          'validation_loss': manifest['training']['best_validation_loss'],
                          'span_token_f1': manifest['training']['validation_metrics']['span_token_f1']})
    (ROOT / 'models/manifest.json').write_text(json.dumps({'models': summaries}, indent=2) + '\n', encoding='utf-8')
    print('Installed all three verified extractive checkpoints')


if __name__ == '__main__':
    main()
