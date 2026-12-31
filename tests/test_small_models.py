import importlib.util
import hashlib
import tempfile
import unittest
from pathlib import Path


if importlib.util.find_spec("torch"):
    import torch
    import numpy as np
    from training.small_models import DATARACompact, MODEL_CONFIGS, ModelConfig, count_parameters
    from training.train_coder import CONFIG as CODER_CONFIG, parameter_breakdown
    from training.inference import (
        MODEL_CONFIGS as INFERENCE_CONFIGS,
        _checkpoint_bytes,
        _forward,
        load_model,
    )
else:
    torch = None
    np = None
    DATARACompact = None
    MODEL_CONFIGS = {}
    ModelConfig = None
    CODER_CONFIG = None
    parameter_breakdown = None
    INFERENCE_CONFIGS = {}
    _checkpoint_bytes = None
    _forward = None
    load_model = None


class CompactModelTests(unittest.TestCase):
    @unittest.skipIf(DATARACompact is None, "Install requirements-training.txt to verify model architectures")
    def test_coder_transformer_has_exact_ten_million_class_parameters_and_complete_breakdown(self):
        model = DATARACompact(CODER_CONFIG)
        self.assertEqual(count_parameters(model), 9_072_960)
        breakdown = parameter_breakdown(model)
        self.assertEqual(sum(count for _, count in breakdown), 9_072_960)
        blocks = [count for name, count in breakdown if name.startswith("Transformer block ")]
        self.assertEqual(blocks, [789_760] * 10)

    @unittest.skipIf(DATARACompact is None, "Install requirements-training.txt to verify model architectures")
    def test_models_have_the_requested_trainable_parameter_counts(self):
        expected = {
            "datara-100k": 101_248,
            "datara-500k": 500_000,
            "datara-1m": 1_000_000,
        }
        self.assertEqual(set(MODEL_CONFIGS), set(expected))
        for model_name, parameter_count in expected.items():
            with self.subTest(model=model_name):
                model = DATARACompact(MODEL_CONFIGS[model_name])
                self.assertEqual(count_parameters(model), parameter_count)

    @unittest.skipIf(DATARACompact is None, "Install requirements-training.txt to verify model architectures")
    def test_each_model_runs_a_causal_forward_pass(self):
        for config in MODEL_CONFIGS.values():
            with self.subTest(model=config.name):
                model = DATARACompact(config).eval()
                tokens = torch.zeros((1, 3), dtype=torch.long)
                with torch.inference_mode():
                    logits, loss = model(tokens)
                self.assertEqual(tuple(logits.shape), (1, 3, config.vocab_size))
                self.assertIsNone(loss)

    @unittest.skipIf(_checkpoint_bytes is None, "Install requirements-training.txt to verify checkpoint loading")
    def test_checkpoint_parts_are_reassembled_and_hash_checked(self):
        content = b"DATARA checkpoint bytes split across several deployment files"
        manifest = {"id": "datara-test", "inference_sha256": hashlib.sha256(content).hexdigest()}
        with tempfile.TemporaryDirectory() as temporary_dir:
            directory = Path(temporary_dir)
            for index, start in enumerate(range(0, len(content), 11)):
                part = directory / f"weights.npz.part-{index:03d}"
                part.write_bytes(content[start:start + 11])
            self.assertEqual(_checkpoint_bytes(directory, manifest), content)
            manifest["inference_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                _checkpoint_bytes(directory, manifest)

    @unittest.skipIf(_forward is None, "Install inference requirements to verify NumPy model execution")
    def test_numpy_forward_matches_pytorch_weights_for_coder_model(self):
        token_ids = [1, 3, 5]
        model_config = ModelConfig("datara-coder-1m", **INFERENCE_CONFIGS["datara-coder-1m"], target_parameters=1_000_000)
        for model_name, model_config in [("datara-coder-1m", model_config)]:
            with self.subTest(model=model_name):
                weights, _, _ = load_model(model_name)
                model = DATARACompact(model_config).eval()
                model.load_state_dict({name: torch.from_numpy(value) for name, value in weights.items()}, strict=True)
                with torch.inference_mode():
                    expected = model(torch.tensor([token_ids], dtype=torch.long))[0][0].numpy()
                actual = _forward(weights, token_ids, INFERENCE_CONFIGS[model_name])
                np.testing.assert_allclose(actual, expected, rtol=0.005, atol=0.005)


if __name__ == "__main__":
    unittest.main()
