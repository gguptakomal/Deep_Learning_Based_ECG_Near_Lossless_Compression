"""
codec/container.py
==================
Binary container format for the compressed ECG image.

Structure (Section IV-E of the paper):
  ┌─────────────────────────────────┐
  │ Header                          │
  │   magic (4B), version (1B),     │
  │   tau (1B), layout_id (1B),     │
  │   model_hash (16B),             │
  │   n_segments (1B)               │
  ├─────────────────────────────────┤
  │ Segment 0: Grid parameters      │
  │   type (1B), length (4B), data  │
  ├─────────────────────────────────┤
  │ Segment 1: Text tokens          │
  │   type (1B), length (4B), data  │
  ├─────────────────────────────────┤
  │ Segment 2: Trace bitstream      │
  │   type (1B), length (4B), data  │
  ├─────────────────────────────────┤
  │ Segment 3: Correction data      │
  │   type (1B), length (4B), data  │
  ├─────────────────────────────────┤
  │ Checksum (CRC-32, 4B)           │
  └─────────────────────────────────┘

Deterministic decoding: the decoder verifies the model hash and
checksum, then reproduces the same decoded trace as the encoder,
applies corrections, and composes layers.
"""

import struct
import hashlib
import zlib
from typing import Dict, List, Optional, Tuple
import io
import pickle


# ── Constants ────────────────────────────────────────────────────────

MAGIC = b"ECGC"
VERSION = 1

SEG_GRID = 0x01
SEG_TEXT = 0x02
SEG_TRACE = 0x03
SEG_CORRECTION = 0x04
SEG_FALLBACK = 0x05

HEADER_FMT = "<4s B B B 16s B"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 4+1+1+1+16+1 = 24 bytes

SEGMENT_HEADER_FMT = "<B I"
SEGMENT_HEADER_SIZE = struct.calcsize(SEGMENT_HEADER_FMT)  # 1+4 = 5 bytes


def compute_model_hash(model_state_dict: dict) -> bytes:
    """
    Compute a 16-byte MD5 hash of the model weights.
    Used for deterministic-decoding verification.
    """
    hasher = hashlib.md5()
    for key in sorted(model_state_dict.keys()):
        param = model_state_dict[key]
        hasher.update(key.encode("utf-8"))
        hasher.update(param.cpu().numpy().tobytes())
    return hasher.digest()


def compute_model_hash_from_file(weights_path: str) -> bytes:
    """Compute model hash from a saved weights file."""
    import torch
    state_dict = torch.load(weights_path, map_location="cpu")
    return compute_model_hash(state_dict)


# ── Container writer ─────────────────────────────────────────────────

class ContainerWriter:
    """
    Write the compressed ECG container file.
    """

    def __init__(self, tau: int = 0, layout_id: int = 0, model_hash: bytes = b"\x00" * 16):
        self.tau = tau
        self.layout_id = layout_id
        self.model_hash = model_hash
        self.segments: List[Tuple[int, bytes]] = []

    def add_segment(self, seg_type: int, data: bytes):
        """Add a segment (grid, text, trace, or correction)."""
        self.segments.append((seg_type, data))

    def write(self, filepath: str) -> int:
        """
        Write the container to a file.

        Returns
        -------
        total_bytes : int — total file size
        """
        buf = io.BytesIO()

        # Write header (without checksum — that comes at the end)
        header = struct.pack(
            HEADER_FMT,
            MAGIC,
            VERSION,
            self.tau,
            self.layout_id,
            self.model_hash[:16],
            len(self.segments),
        )
        buf.write(header)

        # Write segments
        for seg_type, data in self.segments:
            seg_header = struct.pack(SEGMENT_HEADER_FMT, seg_type, len(data))
            buf.write(seg_header)
            buf.write(data)

        # Compute CRC-32 over everything so far
        content = buf.getvalue()
        checksum = zlib.crc32(content) & 0xFFFFFFFF
        buf.write(struct.pack("<I", checksum))

        # Write to file
        final = buf.getvalue()
        with open(filepath, "wb") as f:
            f.write(final)

        return len(final)


# ── Container reader ─────────────────────────────────────────────────

class ContainerReader:
    """
    Read and parse the compressed ECG container file.
    """

    def __init__(self):
        self.tau = 0
        self.layout_id = 0
        self.model_hash = b""
        self.segments: Dict[int, bytes] = {}

    def read(self, filepath: str) -> bool:
        """
        Read and verify the container.

        Returns True if checksum is valid, False otherwise.
        """
        with open(filepath, "rb") as f:
            data = f.read()

        # Verify checksum
        content = data[:-4]
        stored_checksum = struct.unpack_from("<I", data, len(data) - 4)[0]
        computed_checksum = zlib.crc32(content) & 0xFFFFFFFF

        if stored_checksum != computed_checksum:
            print(f"WARNING: Checksum mismatch! File may be corrupted.")
            return False

        # Parse header
        magic, version, tau, layout_id, model_hash, n_segments = struct.unpack_from(
            HEADER_FMT, data, 0
        )

        if magic != MAGIC:
            raise ValueError(f"Invalid magic: {magic}")
        if version != VERSION:
            raise ValueError(f"Unsupported version: {version}")

        self.tau = tau
        self.layout_id = layout_id
        self.model_hash = model_hash

        # Parse segments
        offset = HEADER_SIZE
        self.segments = {}

        for _ in range(n_segments):
            seg_type, seg_len = struct.unpack_from(
                SEGMENT_HEADER_FMT, data, offset
            )
            offset += SEGMENT_HEADER_SIZE
            seg_data = data[offset:offset + seg_len]
            offset += seg_len

            self.segments[seg_type] = seg_data

        return True

    def get_grid_data(self) -> Optional[bytes]:
        return self.segments.get(SEG_GRID)

    def get_text_data(self) -> Optional[bytes]:
        return self.segments.get(SEG_TEXT)

    def get_trace_data(self) -> Optional[bytes]:
        return self.segments.get(SEG_TRACE)

    def get_correction_data(self) -> Optional[bytes]:
        return self.segments.get(SEG_CORRECTION)

    def verify_model(self, model_hash: bytes) -> bool:
        """Verify that the model hash matches."""
        return self.model_hash == model_hash[:16]


# NOTE: Trace data is now serialised directly in codec/trace_coder.py
# using _pack_tensor / _unpack_tensor (zlib-compressed int16 latents).
# The encoder stores the raw bitstream from encode_trace_strip() as the
# SEG_TRACE segment, and the decoder passes it to decode_trace_strip().


if __name__ == "__main__":
    # Test container round-trip
    writer = ContainerWriter(tau=0, layout_id=0)
    writer.add_segment(SEG_GRID, b"grid_data_here")
    writer.add_segment(SEG_TEXT, b"text_data_here")
    writer.add_segment(SEG_TRACE, b"trace_data_here")
    writer.add_segment(SEG_CORRECTION, b"correction_data")

    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".ecgc", delete=False) as f:
        filepath = f.name

    total = writer.write(filepath)
    print(f"Container written: {total} bytes to {filepath}")

    reader = ContainerReader()
    ok = reader.read(filepath)
    print(f"Checksum valid: {ok}")
    print(f"tau={reader.tau}, layout={reader.layout_id}")
    print(f"Segments: {list(reader.segments.keys())}")
    print(f"Grid data: {reader.get_grid_data()}")
    print(f"Text data: {reader.get_text_data()}")

    import os
    os.unlink(filepath)
