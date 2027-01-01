import importlib.util
import os
import subprocess
import tempfile
import unittest
from pathlib import Path


if importlib.util.find_spec("numpy"):
    import numpy as np
    from training.paged_experts import (
        PagedExpertCache,
        PagedMoEFeedForward,
        float16_resident_bytes,
        q4_storage_bytes,
        read_q4_header,
        read_q4_shard,
        write_q4_shard,
    )
else:
    np = None


@unittest.skipIf(np is None, "Install numpy to verify Q4 expert storage")
class PagedExpertTests(unittest.TestCase):
    def test_q4_round_trip_preserves_shape_and_stays_within_quantization_error(self):
        weights = np.linspace(-4.0, 4.0, 517, dtype=np.float32).reshape(11, 47)
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "expert.dtaq4"
            metadata = write_q4_shard(weights, path, block_size=64, io_blocks=3)
            restored = read_q4_shard(path, io_blocks=2)

        self.assertEqual(metadata["parameter_count"], weights.size)
        self.assertEqual(restored.shape, weights.shape)
        self.assertEqual(restored.dtype, np.float16)
        scales = [max(np.max(np.abs(block)), 0.0) / 7.0 for block in np.array_split(weights.reshape(-1), 9)]
        self.assertLessEqual(
            float(np.max(np.abs(restored.astype(np.float32) - weights))), max(scales) / 2 + 0.002
        )

    def test_zero_and_large_magnitude_blocks_round_trip(self):
        weights = np.array([0, 0, 0, 0, 1e4, -1e4, 5e3, -5e3], dtype=np.float32)
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "mixed.dtaq4"
            write_q4_shard(weights, path, block_size=4)
            restored = read_q4_shard(path)
        self.assertTrue(np.isfinite(restored).all())
        np.testing.assert_array_equal(restored[:4], np.zeros(4, dtype=np.float16))
        self.assertAlmostEqual(float(restored[4]), float(weights[4]), delta=2.0)

    def test_payload_size_matches_the_capacity_estimate(self):
        weights = np.arange(257, dtype=np.float32)
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "sized.dtaq4"
            write_q4_shard(weights, path)
            _, payload_offset = read_q4_header(path)
            self.assertEqual(path.stat().st_size - payload_offset, q4_storage_bytes(weights.size))
        self.assertEqual(float16_resident_bytes(1_000_000_000), 2_000_000_000)
        self.assertEqual(q4_storage_bytes(1_000_000_000), 515_625_000)
        self.assertEqual(q4_storage_bytes(1_000_000_000_000), 515_625_000_000)

    def test_writer_rejects_nonfinite_values_and_cleans_partial_file(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "bad.dtaq4"
            with self.assertRaisesRegex(ValueError, "finite"):
                write_q4_shard(np.array([1.0, np.nan], dtype=np.float32), path)
            self.assertFalse(path.exists())
            self.assertEqual(list(Path(temporary_dir).iterdir()), [])

    def test_float16_scale_rejects_values_outside_its_range(self):
        weights = np.array([1e6, -1e6], dtype=np.float32)
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "too-large.dtaq4"
            with self.assertRaisesRegex(ValueError, "float16 scales"):
                write_q4_shard(weights, path, block_size=2, scale_dtype="float16")
            self.assertFalse(path.exists())

    def test_float16_scale_remains_readable_for_supported_weights(self):
        weights = np.linspace(-2.0, 2.0, 300, dtype=np.float32)
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "f16-scale.dtaq4"
            write_q4_shard(weights, path, block_size=64, scale_dtype="float16")
            restored = read_q4_shard(path)
        self.assertTrue(np.isfinite(restored).all())
        self.assertLess(float(np.max(np.abs(restored.astype(np.float32) - weights))), 0.16)

    def test_reader_rejects_values_that_cannot_fit_decoded_float16(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "outside-f16.dtaq4"
            write_q4_shard(np.array([1e6, -1e6], dtype=np.float32), path, block_size=2)
            with self.assertRaisesRegex(ValueError, "exceed float16 range"):
                read_q4_shard(path)

    def test_reader_rejects_corrupt_scale(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "corrupt.dtaq4"
            write_q4_shard(np.ones(16, dtype=np.float32), path, block_size=16)
            _, payload_offset = read_q4_header(path)
            with path.open("r+b") as stream:
                stream.seek(payload_offset + 16 // 2)
                stream.write(np.asarray(np.nan, dtype="<f4").tobytes())
            with self.assertRaisesRegex(ValueError, "invalid Q4 scale"):
                read_q4_shard(path)

    def test_lru_cache_evicts_the_least_recently_used_expert(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            for name, offset in (("expert-a", 0), ("expert-b", 1), ("expert-c", 2)):
                write_q4_shard(np.arange(16, dtype=np.float32) + offset, root / f"{name}.dtaq4")
            cache = PagedExpertCache(root, max_cache_bytes=64)
            cache.load("expert-a")
            cache.load("expert-b")
            cache.load("expert-a")  # Refresh A so B is the next eviction.
            cache.load("expert-c")

        self.assertEqual(cache.resident_bytes, 64)
        self.assertEqual(list(cache._cache), ["expert-a", "expert-c"])
        cache.clear()
        self.assertEqual(cache.resident_bytes, 0)

    def test_cache_rejects_an_expert_larger_than_its_limit(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            write_q4_shard(np.arange(17, dtype=np.float32), root / "large.dtaq4")
            cache = PagedExpertCache(root, max_cache_bytes=32)
            with self.assertRaisesRegex(MemoryError, "over the"):
                cache.load("large")

    def test_cache_rejects_path_traversal(self):
        cache = PagedExpertCache(".", max_cache_bytes=1024)
        with self.assertRaisesRegex(ValueError, "plain file name"):
            cache.load("../outside")

    def test_top_one_moe_routes_and_loads_selected_experts(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            identity = np.array([[1, 0], [0, 1]], dtype=np.float32)
            zeros = np.zeros(2, dtype=np.float32)
            for name, output_scale in (("expert-a", 1.0), ("expert-b", 2.0)):
                params = np.concatenate(
                    (identity.reshape(-1), zeros, (identity * output_scale).reshape(-1), zeros)
                )
                write_q4_shard(params, root / f"{name}.dtaq4")
            cache = PagedExpertCache(root, max_cache_bytes=float16_resident_bytes(12))
            layer = PagedMoEFeedForward(
                cache,
                router_weights=np.array([[5, 0], [-5, 0]], dtype=np.float32),
                expert_inner_sizes={"expert-a": 2, "expert-b": 2},
                top_k=1,
            )
            result = layer(np.array([[1, 0], [-1, 0]], dtype=np.float32))

        self.assertEqual(result.shape, (2, 2))
        self.assertTrue(np.isfinite(result).all())
        self.assertGreater(float(result[0, 0]), 0.5)
        self.assertLess(float(result[1, 0]), 0.0)
        self.assertEqual(cache.resident_bytes, float16_resident_bytes(12))
        self.assertEqual(list(cache._cache), ["expert-b"])

    def test_moe_rejects_invalid_router_and_expert_shapes(self):
        cache = PagedExpertCache(".", max_cache_bytes=1024)
        with self.assertRaisesRegex(ValueError, "one row per expert"):
            PagedMoEFeedForward(cache, np.zeros((1, 2)), {"a": 2, "b": 2})
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            write_q4_shard(np.zeros(4, dtype=np.float32), root / "expert.dtaq4")
            layer = PagedMoEFeedForward(
                PagedExpertCache(root, 1024), np.zeros((1, 2)), {"expert": 2}
            )
            with self.assertRaisesRegex(ValueError, "expected 12"):
                layer(np.ones((1, 2), dtype=np.float32))

    @unittest.skipUnless(os.environ.get("DATARA_Q4_BIN"), "Rust Q4 binary is only present in the cloud interop job")
    def test_rust_and_python_q4_files_are_interoperable(self):
        binary = os.environ["DATARA_Q4_BIN"]
        weights = np.linspace(-4.0, 4.0, 517, dtype=np.float32).reshape(11, 47)
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            raw = root / "weights.f32le"
            rust_shard = root / "rust.dtaq4"
            python_shard = root / "python.dtaq4"
            rust_decoded = root / "rust-decoded.f32le"
            python_decoded = root / "python-decoded.f32le"
            raw.write_bytes(weights.astype("<f4").tobytes())

            subprocess.run([binary, "pack", str(raw), str(rust_shard), "11,47", "64"], check=True)
            rust_result = read_q4_shard(rust_shard)
            subprocess.run([binary, "unpack", str(rust_shard), str(rust_decoded)], check=True)
            rust_values = np.fromfile(rust_decoded, dtype="<f4").reshape(weights.shape).astype(np.float16)
            np.testing.assert_array_equal(rust_values, rust_result)

            write_q4_shard(weights, python_shard, block_size=64)
            subprocess.run([binary, "unpack", str(python_shard), str(python_decoded)], check=True)
            python_values = np.fromfile(python_decoded, dtype="<f4").reshape(weights.shape).astype(np.float16)
            np.testing.assert_array_equal(python_values, read_q4_shard(python_shard))


if __name__ == "__main__":
    unittest.main()
