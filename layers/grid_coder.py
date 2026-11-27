"""
layers/grid_coder.py
====================
Encode and decode the grid layer as a compact set of parameters.

The grid is fully determined by a small number of values:
  - pitch (major and minor, in pixels)
  - offset (x and y start)
  - colour (RGB)
  - line width
  - image dimensions

These are stored as a binary blob typically under 50 bytes,
and the grid is re-rendered deterministically at the decoder.
"""

import struct
import numpy as np
from typing import Dict, Tuple


# Binary format:  all little-endian
# Field              Type      Bytes
# ─────────────────────────────────
# image_width        uint16    2
# image_height       uint16    2
# major_pitch        uint16    2
# minor_divisions    uint8     1
# offset_x           uint16    2
# offset_y           uint16    2
# colour_r           uint8     1
# colour_g           uint8     1
# colour_b           uint8     1
# line_width         uint8     1
# minor_colour_r     uint8     1
# minor_colour_g     uint8     1
# minor_colour_b     uint8     1
# ─────────────────────────────────
# Total:                       18 bytes

GRID_STRUCT_FMT = "<HH H B HH BBB B BBB"
GRID_STRUCT_SIZE = struct.calcsize(GRID_STRUCT_FMT)  # 18 bytes


def encode_grid(metadata: Dict) -> bytes:
    """
    Encode grid parameters to a compact binary representation.

    Parameters
    ----------
    metadata : dict
        Must contain 'grid' sub-dict and 'image_width', 'image_height'.

    Returns
    -------
    data : bytes
        Packed binary grid parameters.
    """
    g = metadata["grid"]
    w = metadata["image_width"]
    h = metadata["image_height"]

    major_pitch = g["pitch_px"]
    minor_div = g.get("minor_divisions", 5)
    colour = g["colour"]
    lw = g.get("line_width", 1)

    # Compute minor colour (slightly lighter than major)
    minor_colour = tuple(min(255, c + 30) for c in colour)

    # Offset: where the first major line falls (default: 0, 0)
    offset_x = g.get("offset_x", 0)
    offset_y = g.get("offset_y", 0)

    data = struct.pack(
        GRID_STRUCT_FMT,
        w, h,
        major_pitch, minor_div,
        offset_x, offset_y,
        colour[0], colour[1], colour[2],
        lw,
        minor_colour[0], minor_colour[1], minor_colour[2],
    )
    return data


def decode_grid(data: bytes) -> Dict:
    """
    Decode grid parameters from binary representation.

    Returns
    -------
    params : dict with all grid parameters needed to re-render.
    """
    values = struct.unpack(GRID_STRUCT_FMT, data[:GRID_STRUCT_SIZE])
    (
        w, h,
        major_pitch, minor_div,
        offset_x, offset_y,
        r, g, b,
        lw,
        mr, mg, mb,
    ) = values

    return {
        "image_width": w,
        "image_height": h,
        "major_pitch": major_pitch,
        "minor_divisions": minor_div,
        "offset_x": offset_x,
        "offset_y": offset_y,
        "colour": (r, g, b),
        "line_width": lw,
        "minor_colour": (mr, mg, mb),
    }


def render_grid_from_params(params: Dict) -> np.ndarray:
    """
    Re-render the grid from decoded parameters.
    This must produce a pixel-identical grid at the decoder.

    Returns
    -------
    grid : np.ndarray (H, W, 3) uint8
    """
    w = params["image_width"]
    h = params["image_height"]
    major_pitch = params["major_pitch"]
    minor_div = params["minor_divisions"]
    lw = params["line_width"]
    major_col = params["colour"]
    minor_col = params["minor_colour"]
    ox = params["offset_x"]
    oy = params["offset_y"]

    minor_pitch = max(1, major_pitch // minor_div)

    grid = np.full((h, w, 3), 255, dtype=np.uint8)

    # Minor grid lines
    for x in range(ox, w, minor_pitch):
        grid[:, max(0, x):x + 1, :] = minor_col
    for y in range(oy, h, minor_pitch):
        grid[max(0, y):y + 1, :, :] = minor_col

    # Major grid lines
    for x in range(ox, w, major_pitch):
        x0 = max(0, x - lw // 2)
        x1 = min(w, x + lw // 2 + 1)
        grid[:, x0:x1, :] = major_col
    for y in range(oy, h, major_pitch):
        y0 = max(0, y - lw // 2)
        y1 = min(h, y + lw // 2 + 1)
        grid[y0:y1, :, :] = major_col

    return grid


if __name__ == "__main__":
    # Test round-trip
    test_meta = {
        "image_width": 2200,
        "image_height": 1700,
        "grid": {
            "pitch_px": 40,
            "minor_divisions": 5,
            "colour": (255, 200, 200),
            "line_width": 1,
        }
    }

    encoded = encode_grid(test_meta)
    print(f"Grid encoded: {len(encoded)} bytes")

    decoded = decode_grid(encoded)
    print(f"Grid decoded: {decoded}")

    grid_img = render_grid_from_params(decoded)
    print(f"Grid rendered: {grid_img.shape}")
