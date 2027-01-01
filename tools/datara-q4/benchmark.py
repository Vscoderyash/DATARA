"""Informational Python-versus-Rust Q4 packing benchmark for GitHub Actions."""
import hashlib
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main():
    binary = os.environ.get("DATARA_Q4_BIN")
    if not binary:
        raise SystemExit("DATARA_Q4_BIN must point to the compiled Rust CLI")
    parameter_count = 10_000_000
    rng = np.random.default_rng(73)
    values = rng.standard_normal(parameter_count, dtype=np.float32) * np.float32(0.25)

    with tempfile.TemporaryDirectory(prefix="datara-q4-bench-") as temporary_dir:
        root = Path(temporary_dir)
        raw_path = root / "weights.f32le"
        values.astype("<f4", copy=False).tofile(raw_path)
        mapped = np.memmap(raw_path, dtype="<f4", mode="r", shape=(parameter_count,))
        python_seconds = []
        rust_seconds = []
        python_bytes = rust_bytes = 0

        for index in range(3):
            python_path = root / f"python-{index}.dtaq4"
            started = time.perf_counter()
            from training.paged_experts import write_q4_shard
            python_meta = write_q4_shard(mapped, python_path)
            digest(python_path)
            python_seconds.append(time.perf_counter() - started)
            python_bytes = python_meta["file_bytes"]

            rust_path = root / f"rust-{index}.dtaq4"
            started = time.perf_counter()
            subprocess.run(
                [binary, "pack", str(raw_path), str(rust_path), str(parameter_count), "256"],
                check=True,
                capture_output=True,
                text=True,
            )
            digest(rust_path)
            rust_seconds.append(time.perf_counter() - started)
            rust_bytes = rust_path.stat().st_size

        python_median = statistics.median(python_seconds)
        rust_median = statistics.median(rust_seconds)
        print(f"Q4 pack benchmark: {parameter_count:,} float32 parameters; 3 runs; shared input file")
        print(f"Python/NumPy pack plus SHA-256: {python_median:.3f}s; {python_bytes:,} bytes")
        print(f"Rust streaming pack plus SHA-256: {rust_median:.3f}s; {rust_bytes:,} bytes")
        print(f"Rust/Python elapsed-time ratio: {rust_median / python_median:.3f}x")
        if python_bytes != rust_bytes:
            raise SystemExit("Python and Rust produced different Q4 file sizes")


if __name__ == "__main__":
    main()
