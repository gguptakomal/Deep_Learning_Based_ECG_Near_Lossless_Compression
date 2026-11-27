"""
data/render_ecg.py
==================
Synthetic 12-lead ECG image renderer with exact ground-truth layers.

This is the "ECG-Image-Kit extension" described in the paper (C6).
For every rendered image it outputs:
    - full composite image
    - grid-only layer   (for grid coder ground truth)
    - text-only layer   (for text coder ground truth)
    - trace-only layer  (for trace coder ground truth)
    - trace mask        (binary: 1 where trace pixels are)
    - metadata JSON     (grid params, text tokens, lead envelopes)

Usage:
    python -m data.render_ecg --num_images 100 --output_dir data/rendered
"""

import os
import sys
import json
import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from typing import Dict, List, Tuple, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import render_cfg, RenderConfig


class ECGRenderer:
    """
    Renders a 12-lead ECG signal into a synthetic image with separate
    grid, text, and trace layers (exact ground truth for layer separation).
    """

    def __init__(self, cfg: RenderConfig = render_cfg):
        self.cfg = cfg
        # Compute pixel-per-mm from DPI (1 inch = 25.4 mm)
        self.px_per_mm = cfg.dpi / 25.4
        # Grid pitch in pixels
        self.grid_pitch_px = int(round(cfg.grid_pitch_mm * self.px_per_mm))
        self.minor_pitch_px = max(
            1, int(round(self.grid_pitch_px / cfg.grid_minor_divisions))
        )
        # ECG calibration in pixels
        # speed: mm/s → px/s
        self.px_per_s = cfg.speed_mm_per_s * self.px_per_mm
        # gain: mm/mV → px/mV
        self.px_per_mV = cfg.gain_mm_per_mV * self.px_per_mm

    def _draw_grid(self, width: int, height: int) -> np.ndarray:
        """Draw the background grid and return as an RGB array."""
        grid = np.full((height, width, 3), 255, dtype=np.uint8)  # white bg

        minor_col = tuple(
            min(255, c + 30) for c in self.cfg.grid_colour
        )
        major_col = self.cfg.grid_colour

        # Minor grid lines
        for x in range(0, width, self.minor_pitch_px):
            grid[:, max(0, x):x + 1, :] = minor_col
        for y in range(0, height, self.minor_pitch_px):
            grid[max(0, y):y + 1, :, :] = minor_col

        # Major grid lines
        lw = self.cfg.grid_line_width
        for x in range(0, width, self.grid_pitch_px):
            x0 = max(0, x - lw // 2)
            x1 = min(width, x + lw // 2 + 1)
            grid[:, x0:x1, :] = major_col
        for y in range(0, height, self.grid_pitch_px):
            y0 = max(0, y - lw // 2)
            y1 = min(height, y + lw // 2 + 1)
            grid[y0:y1, :, :] = major_col

        return grid

    def _compute_lead_regions(self, width: int, height: int):
        """
        Compute bounding boxes for each lead in the standard 3×4 + rhythm
        layout.

        Returns
        -------
        regions : list of dict
            Each dict has keys: lead_idx, lead_name, x_start, x_end,
            y_center, duration_s
        """
        cfg = self.cfg
        margin_left = int(10 * self.px_per_mm)
        margin_top = int(10 * self.px_per_mm)
        margin_right = int(5 * self.px_per_mm)
        margin_bottom = int(15 * self.px_per_mm)

        usable_w = width - margin_left - margin_right
        usable_h = height - margin_top - margin_bottom

        if cfg.layout == "3x4+rhythm":
            n_cols = 4
            n_rows = 3
            col_width = usable_w // n_cols
            row_height = usable_h // (n_rows + 1)  # +1 for rhythm strip

            # Column-to-lead mapping: standard clinical order
            col_leads = [
                [0, 1, 2],       # col 0: I, II, III
                [3, 4, 5],       # col 1: aVR, aVL, aVF
                [6, 7, 8],       # col 2: V1, V2, V3
                [9, 10, 11],     # col 3: V4, V5, V6
            ]

            regions = []
            for col_idx in range(n_cols):
                for row_idx, lead_idx in enumerate(col_leads[col_idx]):
                    x_start = margin_left + col_idx * col_width
                    x_end = x_start + col_width
                    y_center = margin_top + row_idx * row_height + row_height // 2
                    regions.append({
                        "lead_idx": lead_idx,
                        "lead_name": cfg.lead_names[lead_idx],
                        "x_start": x_start,
                        "x_end": x_end,
                        "y_center": y_center,
                        "duration_s": cfg.strip_duration_s,
                        "col": col_idx,
                        "row": row_idx,
                    })

            # Rhythm strip (lead II, full 10 s)
            rhythm_y = margin_top + n_rows * row_height + row_height // 2
            regions.append({
                "lead_idx": 1,  # Lead II
                "lead_name": "II (rhythm)",
                "x_start": margin_left,
                "x_end": margin_left + usable_w,
                "y_center": rhythm_y,
                "duration_s": cfg.record_duration_s,
                "col": -1,
                "row": n_rows,
            })

        elif cfg.layout == "12x1":
            row_height = usable_h // 12
            regions = []
            for i in range(12):
                regions.append({
                    "lead_idx": i,
                    "lead_name": cfg.lead_names[i],
                    "x_start": margin_left,
                    "x_end": margin_left + usable_w,
                    "y_center": margin_top + i * row_height + row_height // 2,
                    "duration_s": cfg.record_duration_s,
                    "col": 0,
                    "row": i,
                })
        else:
            raise ValueError(f"Unknown layout: {cfg.layout}")

        return regions

    def _draw_trace(
        self,
        signal: np.ndarray,
        width: int,
        height: int,
        sampling_rate: int = 500,
    ) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        Draw waveform traces and return the trace layer + binary mask.

        Parameters
        ----------
        signal : np.ndarray, shape (n_samples, 12)
        width, height : image dimensions in pixels
        sampling_rate : Hz

        Returns
        -------
        trace_layer : np.ndarray (H, W, 3) — trace on white background
        trace_mask  : np.ndarray (H, W) — binary uint8 mask
        envelope_data : dict — per-lead envelope arrays {lead_name: {a, b}}
        """
        trace_layer = np.full((height, width, 3), 255, dtype=np.uint8)
        trace_mask = np.zeros((height, width), dtype=np.uint8)
        envelope_data = {}

        regions = self._compute_lead_regions(width, height)
        trace_img = Image.fromarray(trace_layer)
        draw = ImageDraw.Draw(trace_img)
        lw = self.cfg.trace_line_width
        tc = self.cfg.trace_colour

        for reg in regions:
            lead_idx = reg["lead_idx"]
            lead_signal = signal[:, lead_idx]  # (n_samples,)

            # Time range for this strip
            if reg["col"] >= 0:
                t_start = reg["col"] * self.cfg.strip_duration_s
            else:
                t_start = 0.0
            t_end = t_start + reg["duration_s"]

            s_start = int(t_start * sampling_rate)
            s_end = min(int(t_end * sampling_rate), len(lead_signal))
            seg = lead_signal[s_start:s_end]

            if len(seg) < 2:
                continue

            # Map samples to pixel coordinates
            n_px = reg["x_end"] - reg["x_start"]
            x_coords = np.linspace(reg["x_start"], reg["x_end"] - 1, len(seg))
            # mV → pixels (inverted y-axis: positive mV goes up)
            y_coords = reg["y_center"] - seg * self.px_per_mV

            # Clip to image bounds
            y_coords = np.clip(y_coords, 0, height - 1)

            # Draw as polyline
            points = list(zip(x_coords.astype(int), y_coords.astype(int)))
            for i in range(len(points) - 1):
                draw.line(
                    [points[i], points[i + 1]],
                    fill=tc,
                    width=lw,
                )

            # Build envelope: for each column x, record [a(x), b(x)]
            # a(x) = top row (min y), b(x) = bottom row (max y)
            x_int = np.round(x_coords).astype(int)
            y_int = np.round(y_coords).astype(int)

            envelope_a = {}  # x -> min y
            envelope_b = {}  # x -> max y
            for xi, yi in zip(x_int, y_int):
                if xi not in envelope_a:
                    envelope_a[xi] = yi
                    envelope_b[xi] = yi
                else:
                    envelope_a[xi] = min(envelope_a[xi], yi)
                    envelope_b[xi] = max(envelope_b[xi], yi)

            # Expand for line width
            for xi in envelope_a:
                envelope_a[xi] = max(0, envelope_a[xi] - lw // 2)
                envelope_b[xi] = min(height - 1, envelope_b[xi] + lw // 2)

            envelope_data[reg["lead_name"]] = {
                "a": envelope_a,
                "b": envelope_b,
                "x_start": reg["x_start"],
                "x_end": reg["x_end"],
                "y_center": reg["y_center"],
            }

        # Convert back to numpy
        trace_layer = np.array(trace_img)

        # Build mask: any pixel that differs from white on the trace layer
        trace_mask = np.any(trace_layer != 255, axis=2).astype(np.uint8) * 255

        return trace_layer, trace_mask, envelope_data

    def _draw_text(
        self, width: int, height: int
    ) -> Tuple[np.ndarray, List[Dict]]:
        """
        Draw text labels (lead names, calibration) and return the text
        layer and token list.
        """
        text_layer = np.full((height, width, 3), 255, dtype=np.uint8)
        text_img = Image.fromarray(text_layer)
        draw = ImageDraw.Draw(text_img)

        try:
            font = ImageFont.truetype("arial.ttf", self.cfg.font_size)
        except (IOError, OSError):
            font = ImageFont.load_default()

        regions = self._compute_lead_regions(width, height)
        tokens = []

        for reg in regions:
            label = reg["lead_name"]
            x = reg["x_start"] + 5
            y_center = reg["y_center"]
            # Place label above the trace area
            y = y_center - int(8 * self.px_per_mm)
            draw.text((x, y), label, fill=self.cfg.text_colour, font=font)
            tokens.append({
                "text": label,
                "x": x,
                "y": y,
                "font_size": self.cfg.font_size,
            })

        # Calibration text
        cal_text = f"{self.cfg.speed_mm_per_s} mm/s  {self.cfg.gain_mm_per_mV} mm/mV"
        draw.text(
            (10, height - 30), cal_text,
            fill=self.cfg.text_colour, font=font
        )
        tokens.append({
            "text": cal_text,
            "x": 10,
            "y": height - 30,
            "font_size": self.cfg.font_size,
        })

        text_layer = np.array(text_img)
        return text_layer, tokens

    def render(
        self,
        signal: np.ndarray,
        sampling_rate: int = 500,
        output_dir: Optional[str] = None,
        record_id: str = "ecg",
    ) -> Dict:
        """
        Render a full 12-lead ECG image with separate ground-truth layers.

        Parameters
        ----------
        signal : np.ndarray, shape (n_samples, 12)
            ECG signal in mV.
        sampling_rate : int
            Sampling rate in Hz.
        output_dir : str or None
            If given, save all layers as PNG files.
        record_id : str
            Identifier for naming output files.

        Returns
        -------
        result : dict with keys:
            "composite" : np.ndarray (H, W, 3)
            "grid"      : np.ndarray (H, W, 3)
            "text"      : np.ndarray (H, W, 3)
            "trace"     : np.ndarray (H, W, 3)
            "mask"      : np.ndarray (H, W) uint8
            "metadata"  : dict (grid params, text tokens, envelopes)
        """
        W = self.cfg.image_width
        H = self.cfg.image_height

        # 1. Draw each layer independently
        grid_layer = self._draw_grid(W, H)
        text_layer, text_tokens = self._draw_text(W, H)
        trace_layer, trace_mask, envelopes = self._draw_trace(
            signal, W, H, sampling_rate
        )

        # 2. Composite: start with grid, overlay text, then trace
        composite = grid_layer.copy()

        # Overlay text (non-white pixels from text layer)
        text_pixels = np.any(text_layer != 255, axis=2)
        composite[text_pixels] = text_layer[text_pixels]

        # Overlay trace (non-white pixels from trace layer)
        trace_pixels = trace_mask > 0
        composite[trace_pixels] = trace_layer[trace_pixels]

        # 3. Build metadata
        # Convert envelope dicts to serialisable form (int keys → str keys)
        serialisable_envelopes = {}
        for lead_name, env in envelopes.items():
            serialisable_envelopes[lead_name] = {
                "a": {str(k): int(v) for k, v in env["a"].items()},
                "b": {str(k): int(v) for k, v in env["b"].items()},
                "x_start": int(env["x_start"]),
                "x_end": int(env["x_end"]),
                "y_center": int(env["y_center"]),
            }

        metadata = {
            "record_id": record_id,
            "image_width": W,
            "image_height": H,
            "dpi": self.cfg.dpi,
            "grid": {
                "pitch_mm": self.cfg.grid_pitch_mm,
                "pitch_px": self.grid_pitch_px,
                "minor_divisions": self.cfg.grid_minor_divisions,
                "colour": list(self.cfg.grid_colour),
                "line_width": self.cfg.grid_line_width,
            },
            "calibration": {
                "speed_mm_per_s": self.cfg.speed_mm_per_s,
                "gain_mm_per_mV": self.cfg.gain_mm_per_mV,
                "px_per_s": self.px_per_s,
                "px_per_mV": self.px_per_mV,
            },
            "text_tokens": text_tokens,
            "envelopes": serialisable_envelopes,
            "layout": self.cfg.layout,
        }

        result = {
            "composite": composite,
            "grid": grid_layer,
            "text": text_layer,
            "trace": trace_layer,
            "mask": trace_mask,
            "metadata": metadata,
        }

        # 4. Optionally save to disk
        if output_dir is not None:
            os.makedirs(output_dir, exist_ok=True)
            prefix = os.path.join(output_dir, record_id)

            Image.fromarray(composite).save(f"{prefix}_composite.png")
            Image.fromarray(grid_layer).save(f"{prefix}_grid.png")
            Image.fromarray(text_layer).save(f"{prefix}_text.png")
            Image.fromarray(trace_layer).save(f"{prefix}_trace.png")
            Image.fromarray(trace_mask).save(f"{prefix}_mask.png")

            with open(f"{prefix}_metadata.json", "w") as f:
                json.dump(metadata, f, indent=2)

        return result


def render_dataset(
    num_images: int = 100,
    output_dir: str = None,
    sampling_rate: int = 500,
):
    """
    Render a batch of synthetic ECG images from PTB-XL records.
    """
    if output_dir is None:
        from config import RENDERED_DIR
        output_dir = RENDERED_DIR

    from data.download_ptbxl import load_ptbxl, load_signal

    df = load_ptbxl(sampling_rate=sampling_rate)
    renderer = ECGRenderer()

    os.makedirs(output_dir, exist_ok=True)
    count = 0

    for ecg_id, row in df.iterrows():
        if count >= num_images:
            break
        try:
            signal = load_signal(row["signal_file"], sampling_rate)
            record_id = f"ecg_{ecg_id:05d}"
            renderer.render(
                signal, sampling_rate,
                output_dir=output_dir,
                record_id=record_id,
            )
            count += 1
            if count % 10 == 0:
                print(f"  Rendered {count}/{num_images} images")
        except Exception as e:
            print(f"  Skipping ecg_id={ecg_id}: {e}")

    print(f"Done. Rendered {count} images to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render synthetic ECG images")
    parser.add_argument("--num_images", type=int, default=100)
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()
    render_dataset(args.num_images, args.output_dir)
