"""
layers/text_coder.py
====================
Encode and decode the text layer as a compact list of tokens.

Each token stores: text string, (x, y) position, font size.
Total overhead is typically < 200 bytes for a standard 12-lead ECG.
"""

import struct
import json
from typing import Dict, List

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def encode_text(metadata: Dict) -> bytes:
    """
    Encode text tokens to a compact binary format.

    Format per token:
      - 1 byte: length of text string
      - N bytes: text string (UTF-8)
      - 2 bytes: x position (uint16)
      - 2 bytes: y position (uint16)
      - 1 byte:  font size  (uint8)

    Header:
      - 2 bytes: number of tokens (uint16)

    Parameters
    ----------
    metadata : dict
        Must contain 'text_tokens' list.

    Returns
    -------
    data : bytes
    """
    tokens = metadata.get("text_tokens", [])
    parts = [struct.pack("<H", len(tokens))]

    for tok in tokens:
        text_bytes = tok["text"].encode("utf-8")
        text_len = len(text_bytes)
        if text_len > 255:
            text_bytes = text_bytes[:255]
            text_len = 255

        parts.append(struct.pack("<B", text_len))
        parts.append(text_bytes)
        parts.append(struct.pack("<HHB", tok["x"], tok["y"], tok["font_size"]))

    return b"".join(parts)


def decode_text(data: bytes) -> List[Dict]:
    """
    Decode text tokens from binary format.

    Returns
    -------
    tokens : list of dict, each with keys: text, x, y, font_size
    """
    offset = 0
    n_tokens = struct.unpack_from("<H", data, offset)[0]
    offset += 2

    tokens = []
    for _ in range(n_tokens):
        text_len = struct.unpack_from("<B", data, offset)[0]
        offset += 1

        text = data[offset:offset + text_len].decode("utf-8")
        offset += text_len

        x, y, font_size = struct.unpack_from("<HHB", data, offset)
        offset += 5

        tokens.append({
            "text": text,
            "x": x,
            "y": y,
            "font_size": font_size,
        })

    return tokens


def render_text_from_tokens(
    tokens: List[Dict], width: int, height: int,
    text_colour=(0, 0, 0),
) -> np.ndarray:
    """
    Re-render the text layer from decoded tokens.

    Returns
    -------
    text_layer : np.ndarray (H, W, 3) uint8
    """
    text_layer = np.full((height, width, 3), 255, dtype=np.uint8)
    img = Image.fromarray(text_layer)
    draw = ImageDraw.Draw(img)

    for tok in tokens:
        try:
            font = ImageFont.truetype("arial.ttf", tok["font_size"])
        except (IOError, OSError):
            font = ImageFont.load_default()
        draw.text((tok["x"], tok["y"]), tok["text"], fill=text_colour, font=font)

    return np.array(img)


if __name__ == "__main__":
    # Test round-trip
    test_meta = {
        "text_tokens": [
            {"text": "I", "x": 100, "y": 50, "font_size": 14},
            {"text": "II", "x": 100, "y": 200, "font_size": 14},
            {"text": "25 mm/s  10 mm/mV", "x": 10, "y": 1670, "font_size": 14},
        ]
    }

    encoded = encode_text(test_meta)
    print(f"Text encoded: {len(encoded)} bytes")

    decoded = decode_text(encoded)
    print(f"Text decoded: {len(decoded)} tokens")
    for tok in decoded:
        print(f"  '{tok['text']}' at ({tok['x']}, {tok['y']}) size={tok['font_size']}")
