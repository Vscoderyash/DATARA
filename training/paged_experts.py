"""Experimental, bounded-cache Q4 expert shards for DATARA.

This is a storage/runtime primitive, not a trained language model. It lets a
sparse model keep its full expert archive on disk while loading only the
experts currently needed by inference into a byte-bounded float16 cache.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
from collections import OrderedDict
from pathlib import Path

import numpy as np


_MAGIC = b"DTARQ4\x00\x01"
_PREFIX = struct.Struct("<8sI")
_MAX_HEADER_BYTES = 1_000_000
_SCALE_BYTES = 2  # little-endian float16, one scale per block


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def q4_storage_bytes(parameter_count: int, block_size: int = 128) -> int:
    """Return exact shard bytes, excluding its small JSON header."""
    count = int(parameter_count)
    block = int(block_size)
    if count < 0 or block <= 0 or block % 2:
        raise ValueError("parameter_count must be nonnegative and block_size must be positive and even")
    blocks = (count + block - 1) // block
    return blocks * (block // 2 + _SCALE_BYTES)


def float16_resident_bytes(parameter_count: int) -> int:
    """Bytes needed for the decoded float16 cache entry, before runtime overhead."""
    count = int(parameter_count)
    if count < 0:
        raise ValueError("parameter_count must be nonnegative")
    return count * 2


def write_q4_shard(weights, destination, block_size: int = 128) -> dict:
    """Write one tensor as signed symmetric Q4 blocks with float16 scales.

    Input must be a C-contiguous numeric array. Each record contains a fixed
    half-byte-per-weight payload and one float16 scale. The writer processes
    one block at a time, so a memory-mapped source need not be copied wholesale.
    """
    block_size = int(block_size)
    if block_size <= 0 or block_size % 2:
        raise ValueError("block_size must be positive and even")
    array = np.asarray(weights)
    if array.size == 0 or not np.issubdtype(array.dtype, np.number):
        raise ValueError("weights must be a non-empty numeric array")
    if not array.flags.c_contiguous:
        raise ValueError("weights must be C-contiguous; convert or memory-map them in C order")

    flat = array.reshape(-1)
    count = int(flat.size)
    metadata = {
        "format": "datara-q4-block-v1",
        "shape": list(array.shape),
        "parameter_count": count,
        "block_size": block_size,
        "scale": "float16-per-block",
        "signed_values": "symmetric-minus7-to-plus7",
    }
    encoded_header = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
    if len(encoded_header) > _MAX_HEADER_BYTES:
        raise ValueError("shard header is unexpectedly large")

    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False
        ) as stream:
            temporary_name = stream.name
            stream.write(_PREFIX.pack(_MAGIC, len(encoded_header)))
            stream.write(encoded_header)
            for start in range(0, count, block_size):
                source = np.asarray(flat[start:start + block_size], dtype=np.float32)
                if not np.isfinite(source).all():
                    raise ValueError("weights must contain only finite values")
                max_abs = float(np.max(np.abs(source))) if source.size else 0.0
                scale = max_abs / 7.0 if max_abs else 1.0
                quantized = np.clip(np.rint(source / scale), -7, 7).astype(np.int8)
                if quantized.size < block_size:
                    quantized = np.pad(quantized, (0, block_size - quantized.size))
                nibbles = (quantized.astype(np.int16) & 0x0F).astype(np.uint8)
                packed = nibbles[0::2] | (nibbles[1::2] << 4)
                stream.write(packed.tobytes())
                stream.write(np.asarray(scale, dtype="<f2").tobytes())
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
        temporary_name = None
    finally:
        if temporary_name and os.path.exists(temporary_name):
            os.unlink(temporary_name)

    return {
        **metadata,
        "file": path.name,
        "file_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def read_q4_header(path) -> tuple[dict, int]:
    """Read and validate a shard header; return metadata and payload offset."""
    path = Path(path)
    with path.open("rb") as stream:
        prefix = stream.read(_PREFIX.size)
        if len(prefix) != _PREFIX.size:
            raise ValueError(f"{path.name}: truncated Q4 prefix")
        magic, header_size = _PREFIX.unpack(prefix)
        if magic != _MAGIC or header_size > _MAX_HEADER_BYTES:
            raise ValueError(f"{path.name}: unsupported Q4 shard format")
        encoded_header = stream.read(header_size)
        if len(encoded_header) != header_size:
            raise ValueError(f"{path.name}: truncated Q4 header")
        try:
            metadata = json.loads(encoded_header)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"{path.name}: invalid Q4 header") from error
        if metadata.get("format") != "datara-q4-block-v1":
            raise ValueError(f"{path.name}: unsupported Q4 shard version")
        shape = metadata.get("shape")
        count = metadata.get("parameter_count")
        block = metadata.get("block_size")
        if (not isinstance(shape, list) or not shape or
                any(not isinstance(dimension, int) or dimension <= 0 for dimension in shape) or
                not isinstance(count, int) or count <= 0 or
                not isinstance(block, int) or block <= 0 or block % 2 or
                int(np.prod(shape, dtype=np.int64)) != count):
            raise ValueError(f"{path.name}: invalid Q4 tensor dimensions")
        payload_offset = stream.tell()
        records = (count + block - 1) // block
        expected_size = payload_offset + records * (block // 2 + _SCALE_BYTES)
        if path.stat().st_size != expected_size:
            raise ValueError(f"{path.name}: Q4 payload length does not match its header")
        return metadata, payload_offset


def read_q4_shard(path) -> np.ndarray:
    """Decode one shard to float16, one block at a time."""
    path = Path(path)
    metadata, payload_offset = read_q4_header(path)
    count = metadata["parameter_count"]
    block_size = metadata["block_size"]
    packed_bytes = block_size // 2
    record_bytes = packed_bytes + _SCALE_BYTES
    output = np.empty(count, dtype=np.float16)

    with path.open("rb") as stream:
        stream.seek(payload_offset)
        for start in range(0, count, block_size):
            record = stream.read(record_bytes)
            if len(record) != record_bytes:
                raise ValueError(f"{path.name}: truncated Q4 block at parameter {start}")
            packed = np.frombuffer(record, dtype=np.uint8, count=packed_bytes)
            scale = float(np.frombuffer(record, dtype="<f2", count=1, offset=packed_bytes)[0])
            low = (packed & 0x0F).astype(np.int8)
            high = (packed >> 4).astype(np.int8)
            nibbles = np.empty(block_size, dtype=np.int8)
            nibbles[0::2] = low
            nibbles[1::2] = high
            signed = np.where(nibbles >= 8, nibbles - 16, nibbles)
            length = min(block_size, count - start)
            output[start:start + length] = signed[:length] * scale
    return output.reshape(metadata["shape"])


class PagedExpertCache:
    """LRU cache with an explicit cap on retained decoded float16 expert bytes.

    Shard files remain on disk. Callers should not keep references to evicted
    arrays if they need the process's total resident memory to stay near the cap.
    """

    def __init__(self, archive_dir, max_cache_bytes: int):
        self.archive_dir = Path(archive_dir)
        self.max_cache_bytes = int(max_cache_bytes)
        if self.max_cache_bytes <= 0:
            raise ValueError("max_cache_bytes must be positive")
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.resident_bytes = 0

    def _path(self, expert_id: str) -> Path:
        name = str(expert_id)
        if not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError("expert_id must be a plain file name")
        return self.archive_dir / f"{name}.dtaq4"

    def load(self, expert_id: str) -> np.ndarray:
        """Return a decoded expert; evict least-recently-used entries as needed."""
        expert_id = str(expert_id)
        cached = self._cache.get(expert_id)
        if cached is not None:
            self._cache.move_to_end(expert_id)
            return cached

        path = self._path(expert_id)
        metadata, _ = read_q4_header(path)
        required_bytes = float16_resident_bytes(metadata["parameter_count"])
        if required_bytes > self.max_cache_bytes:
            raise MemoryError(
                f"expert {expert_id!r} needs {required_bytes:,} decoded bytes, "
                f"over the {self.max_cache_bytes:,}-byte cache cap"
            )
        while self._cache and self.resident_bytes + required_bytes > self.max_cache_bytes:
            _, removed = self._cache.popitem(last=False)
            self.resident_bytes -= removed.nbytes
        decoded = read_q4_shard(path)
        self._cache[expert_id] = decoded
        self.resident_bytes += decoded.nbytes
        return decoded

    def clear(self) -> None:
        """Release all arrays retained by the cache."""
        self._cache.clear()
        self.resident_bytes = 0
