import importlib.util
import unittest


if importlib.util.find_spec("torch"):
    from training.model import DATARA10M, MIN_PARAMETER_COUNT, count_parameters
else:
    DATARA10M = None


class ModelArchitectureTests(unittest.TestCase):
    @unittest.skipIf(DATARA10M is None, "Install requirements-training.txt to verify the model architecture")
    def test_model_implementation_meets_ten_million_parameters(self):
        parameter_count = count_parameters(DATARA10M())
        self.assertEqual(parameter_count, 10_164_288)
        self.assertGreaterEqual(parameter_count, MIN_PARAMETER_COUNT)


if __name__ == "__main__":
    unittest.main()
