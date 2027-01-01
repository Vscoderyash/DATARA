"""Experimental, bounded-cache Q4 expert shards for DATARA.

This storage/runtime primitive lets a sparse model keep its expert archive on
disk while loading only requested experts into a byte-bounded float16 cache.
It does not train a model or provide a complete Transformer implementation.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import tempfile
from collections import OrderedDict
from pathlib import Path

import numpy as np


_MAGIC = b"DTARQ4\x00\x01"
_PREFIX = struct.Struct("<8sI")
_MAX_HEADER_BYTES = 1_000_000
_SCALE_FORMATS = {
    "float16": ("<f2", 2),
    "float32": ("<f4", 4),
}
_DEFAULT_BLOCK_SIZE = 256
_IO_BLOCKS = 4096


def _scale_format(metadata: dict) -> tuple[str, int]:
    """Return the little-endian scale dtype and byte count for a shard."""
    scale_dtype = metadata.get("scale_dtype")
    if scale_dtype is None:
        # Read the first experimental format emitted before scale_dtype was
        # explicit. No released model weights used that format.
        scale_dtype = "float16" if metadata.get("scale") == "float16-per-block" else None
    try:
        return _SCALE_FORMATS[scale_dtype]
    except (KeyError, TypeError) as error:
        raise ValueError("unsupported Q4 scale dtype") from error


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def q4_storage_bytes(
    parameter_count: int,
    block_size: int = _DEFAULT_BLOCK_SIZE,
    scale_dtype: str = "float32",
) -> int:
    """Return exact Q4 payload bytes, excluding the small JSON header."""
    count = int(parameter_count)
    block = int(block_size)
    if count < 0 or block <= 0 or block % 2:
        raise ValueError("parameter_count must be nonnegative and block_size must be positive and even")
    try:
        _, scale_bytes = _SCALE_FORMATS[scale_dtype]
    except KeyError as error:
        raise ValueError("scale_dtype must be 'float16' or 'float32'") from error
    blocks = (count + block - 1) // block
    return blocks * (block // 2 + scale_bytes)


def float16_resident_bytes(parameter_count: int) -> int:
    """Bytes needed for decoded float16 weights, excluding runtime overhead."""
    count = int(parameter_count)
    if count < 0:
        raise ValueError("parameter_count must be nonnegative")
    return count * 2


def write_q4_shard(
    weights,
    destination,
    block_size: int = _DEFAULT_BLOCK_SIZE,
    scale_dtype: str = "float32",
    io_blocks: int = _IO_BLOCKS,
) -> dict:
    """Write one C-contiguous tensor as blockwise signed symmetric Q4.

    Each block uses integer values from -7 through 7 and one floating scale.
    Processing is vectorized in bounded batches, so a large memory-mapped source
    need not be copied into a second full-size array.
    """
    block_size = int(block_size)
    io_blocks = int(io_blocks)
    if block_size <= 0 or block_size % 2:
        raise ValueError("block_size must be positive and even")
    if io_blocks <= 0:
        raise ValueError("io_blocks must be positive")
    try:
        scale_format, scale_bytes = _SCALE_FORMATS[scale_dtype]
    except KeyError as error:
        raise ValueError("scale_dtype must be 'float16' or 'float32'") from error

    array = np.asarray(weights)
    if array.size == 0 or not (
        np.issubdtype(array.dtype, np.integer) or np.issubdtype(array.dtype, np.floating)
    ):
        raise ValueError("weights must be a non-empty real numeric array")
    if not array.flags.c_contiguous:
        raise ValueError("weights must be C-contiguous; convert or memory-map them in C order")

    flat = array.reshape(-1)
    count = int(flat.size)
    metadata = {
        "format": "datara-q4-block-v1",
        "shape": list(array.shape),
        "parameter_count": count,
        "block_size": block_size,
        "scale_dtype": scale_dtype,
        "scale": f"{scale_dtype}-per-block",
        "signed_values": "symmetric-minus7-to-plus7",
    }
    encoded_header = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
    if len(encoded_header) > _MAX_HEADER_BYTES:
        raise ValueError("shard header is unexpectedly large")

    packed_bytes = block_size // 2
    record_bytes = packed_bytes + scale_bytes
    blocks_total = (count + block_size - 1) // block_size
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

            for first_block in range(0, blocks_total, io_blocks):
                batch_blocks = min(io_blocks, blocks_total - first_block)
                start = first_block * block_size
                stop = min(count, (first_block + batch_blocks) * block_size)
                source = np.asarray(flat[start:stop], dtype=np.float32)
                if not np.isfinite(source).all():
                    raise ValueError("weights must contain only finite float32-representable values")
                values = np.zeros((batch_blocks, block_size), dtype=np.float32)
                values.reshape(-1)[:source.size] = source

                maxima = np.max(np.abs(values), axis=1)
                scales = np.ones(batch_blocks, dtype=np.float32)
                np.divide(maxima, 7.0, out=scales, where=maxima != 0)
                with np.errstate(over="ignore", under="ignore"):
                    stored_scales = scales.astype(scale_format)
                if not np.isfinite(stored_scales).all() or np.any(stored_scales == 0):
                    raise ValueError(
                        f"{scale_dtype} scales cannot represent this block; use float32 scales"
                    )

                quantized = np.clip(np.rint(values / scales[:, None]), -7, 7).astype(np.int8)
                nibbles = (quantized.astype(np.int16) & 0x0F).astype(np.uint8)
                packed = nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)
                scale_bytes_array = stored_scales.view(np.uint8).reshape(batch_blocks, scale_bytes)
                records = np.empty((batch_blocks, record_bytes), dtype=np.uint8)
                records[:, :packed_bytes] = packed
                records[:, packed_bytes:] = scale_bytes_array
                stream.write(records.tobytes(order="C"))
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
        if magic != _MAGIC or header_size == 0 or header_size > _MAX_HEADER_BYTES:
            raise ValueError(f"{path.name}: unsupported Q4 shard format")
        encoded_header = stream.read(header_size)
        if len(encoded_header) != header_size:
            raise ValueError(f"{path.name}: truncated Q4 header")
        try:
            metadata = json.loads(encoded_header)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"{path.name}: invalid Q4 header") from error
        if not isinstance(metadata, dict) or metadata.get("format") != "datara-q4-block-v1":
            raise ValueError(f"{path.name}: unsupported Q4 shard version")
        shape = metadata.get("shape")
        count = metadata.get("parameter_count")
        block = metadata.get("block_size")
        _, scale_bytes = _scale_format(metadata)
        if (not isinstance(shape, list) or
                any(type(dimension) is not int or dimension <= 0 for dimension in shape) or
                type(count) is not int or count <= 0 or
                type(block) is not int or block <= 0 or block % 2 or
                math.prod(shape) != count):
            raise ValueError(f"{path.name}: invalid Q4 tensor dimensions")
        payload_offset = stream.tell()
        records = (count + block - 1) // block
        expected_size = payload_offset + records * (block // 2 + scale_bytes)
        if path.stat().st_size != expected_size:
            raise ValueError(f"{path.name}: Q4 payload length does not match its header")
        return metadata, payload_offset


def read_q4_shard(path, io_blocks: int = _IO_BLOCKS) -> np.ndarray:
    """Decode one shard to float16 in bounded, vectorized I/O batches."""
    io_blocks = int(io_blocks)
    if io_blocks <= 0:
        raise ValueError("io_blocks must be positive")
    path = Path(path)
    metadata, payload_offset = read_q4_header(path)
    count = metadata["parameter_count"]
    block_size = metadata["block_size"]
    scale_format, scale_bytes = _scale_format(metadata)
    packed_bytes = block_size // 2
    record_bytes = packed_bytes + scale_bytes
    blocks_total = (count + block_size - 1) // block_size
    output = np.empty(count, dtype=np.float16)

    with path.open("rb") as stream:
        stream.seek(payload_offset)
        for first_block in range(0, blocks_total, io_blocks):
            batch_blocks = min(io_blocks, blocks_total - first_block)
            raw = stream.read(batch_blocks * record_bytes)
            if len(raw) != batch_blocks * record_bytes:
                raise ValueError(f"{path.name}: truncated Q4 block batch at block {first_block}")
            records = np.frombuffer(raw, dtype=np.uint8).reshape(batch_blocks, record_bytes)
            packed = records[:, :packed_bytes]
            nibbles = np.empty((batch_blocks, block_size), dtype=np.uint8)
            nibbles[:, 0::2] = packed & 0x0F
            nibbles[:, 1::2] = packed >> 4
            signed = nibbles.astype(np.int8)
            signed[signed >= 8] -= 16
            scales = records[:, packed_bytes:].copy().view(scale_format).reshape(batch_blocks)
            if not np.isfinite(scales).all() or np.any(scales <= 0):
                raise ValueError(f"{path.name}: invalid Q4 scale at block {first_block}")

            decoded = signed.astype(np.float32) * scales[:, None]
            if np.any(np.abs(decoded) > np.finfo(np.float16).max):
                raise ValueError(f"{path.name}: decoded Q4 weights exceed float16 range")
            start = first_block * block_size
            length = min(batch_blocks * block_size, count - start)
            output[start:start + length] = decoded.reshape(-1)[:length]
    return output.reshape(metadata["shape"])


class PagedExpertCache:
    """LRU cache with a cap on retained decoded float16 expert bytes.

    Shard files remain on disk. Callers should not keep references to evicted
    arrays if they need process memory to stay near the cache cap.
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
