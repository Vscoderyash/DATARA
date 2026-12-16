import importlib.util
import unittest


if importlib.util.find_spec("torch"):
    import torch
    from training.small_models import DATARACompact, MODEL_CONFIGS, count_parameters
else:
    torch = None
    DATARACompact = None
    MODEL_CONFIGS = {}


class CompactModelTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
