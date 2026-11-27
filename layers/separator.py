"""
layers/separator.py
===================
Layer separation: split an ECG image into grid, text, and trace layers.

Two modes:
  - Synthetic (exact):  layers are produced by the renderer with perfect
                        ground truth — just load the saved layers.
  - Real-scan (approx): deskew, detect grid by autocorrelation, OCR for
                        text, U-Net for trace mask, quality gate.

The quality gate re-renders from estimated parameters and checks the
background residual; images with large residual are routed to fallback.
"""

import os
import json
import numpy as np
import cv2
from typing import Dict, Optional, Tuple

import torch


class SyntheticSeparator:
    """
    Load pre-separated layers for synthetic images.
    The renderer already provides exact grid, text, trace, and mask.
    """

    def separate(self, image_dir: str, record_id: str) -> Dict:
        """
        Load all layers from disk.

        Returns
        -------
        result : dict with keys:
            composite, grid, text, trace, mask, metadata
        """
        prefix = os.path.join(image_dir, record_id)

        composite = np.array(
            cv2.imread(f"{prefix}_composite.png", cv2.IMREAD_COLOR)
        )
        composite = cv2.cvtColor(composite, cv2.COLOR_BGR2RGB)

        grid = np.array(
            cv2.imread(f"{prefix}_grid.png", cv2.IMREAD_COLOR)
        )
        grid = cv2.cvtColor(grid, cv2.COLOR_BGR2RGB)

        text = np.array(
            cv2.imread(f"{prefix}_text.png", cv2.IMREAD_COLOR)
        )
        text = cv2.cvtColor(text, cv2.COLOR_BGR2RGB)

        trace = np.array(
            cv2.imread(f"{prefix}_trace.png", cv2.IMREAD_COLOR)
        )
        trace = cv2.cvtColor(trace, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(f"{prefix}_mask.png", cv2.IMREAD_GRAYSCALE)

        with open(f"{prefix}_metadata.json", "r") as f:
            metadata = json.load(f)

        return {
            "composite": composite,
            "grid": grid,
            "text": text,
            "trace": trace,
            "mask": mask,
            "metadata": metadata,
            "mode": "synthetic",
            "quality_ok": True,
        }


class RealScanSeparator:
    """
    Approximate layer separation for real scanned ECG images.

    Pipeline:
      1. Deskew by Hough line detection
      2. Estimate grid pitch/offset from autocorrelation of grid-colour map
      3. Estimate grid colour and width as robust medians
      4. OCR for text labels (uses simple template matching or pytesseract)
      5. Predict trace mask with small U-Net
      6. Quality gate: re-render layers, check background residual
    """

    def __init__(self, unet_weights_path: Optional[str] = None, device: str = "cpu"):
        self.device = device
        self.unet = None
        if unet_weights_path and os.path.exists(unet_weights_path):
            from models.unet import SmallUNet
            self.unet = SmallUNet(in_channels=3, out_channels=1)
            self.unet.load_state_dict(
                torch.load(unet_weights_path, map_location=device)
            )
            self.unet.eval()
            self.unet.to(device)

    def deskew(self, image: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Deskew image using Hough line detection to find the dominant
        near-horizontal angle.

        Returns (deskewed_image, angle_degrees).
        """
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180, threshold=100,
            minLineLength=100, maxLineGap=10
        )

        if lines is None:
            return image, 0.0

        # Compute angles of detected lines
        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            if abs(angle) < 10:  # near-horizontal lines
                angles.append(angle)

        if not angles:
            return image, 0.0

        median_angle = np.median(angles)
        h, w = image.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), median_angle, 1.0)
        deskewed = cv2.warpAffine(
            image, M, (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE
        )
        return deskewed, median_angle

    def estimate_grid(self, image: np.ndarray) -> Dict:
        """
        Estimate grid parameters from the autocorrelation of a
        grid-colour channel map.

        Returns dict with pitch, offset, colour, line_width.
        """
        # Convert to HSV; grid lines are typically coloured (pink/red)
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

        # Detect reddish/pinkish pixels (grid colour)
        # Hue range for red: 0-10 and 170-180, Saturation > 30
        mask1 = cv2.inRange(hsv, (0, 30, 100), (10, 255, 255))
        mask2 = cv2.inRange(hsv, (170, 30, 100), (180, 255, 255))
        grid_mask = mask1 | mask2

        if grid_mask.sum() == 0:
            # Fallback: try detecting any non-white, non-black regular pattern
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            grid_mask = ((gray > 180) & (gray < 250)).astype(np.uint8) * 255

        # Autocorrelation along x and y to find periodicity
        def find_pitch(projection: np.ndarray) -> int:
            projection = projection.astype(float)
            projection -= projection.mean()
            if projection.std() < 1e-6:
                return 40  # default
            corr = np.correlate(projection, projection, mode="full")
            corr = corr[len(corr) // 2:]  # positive lags only
            # Find first peak after lag 10
            from scipy.signal import find_peaks
            peaks, _ = find_peaks(corr, distance=10)
            if len(peaks) > 0:
                return int(peaks[0])
            return 40  # default

        # Project grid mask along each axis
        proj_x = grid_mask.sum(axis=0)  # column sums
        proj_y = grid_mask.sum(axis=1)  # row sums

        pitch_x = find_pitch(proj_x)
        pitch_y = find_pitch(proj_y)

        # Grid colour: median colour of grid pixels
        grid_pixels = image[grid_mask > 0]
        if len(grid_pixels) > 0:
            grid_colour = tuple(int(c) for c in np.median(grid_pixels, axis=0))
        else:
            grid_colour = (255, 200, 200)

        return {
            "pitch_x": pitch_x,
            "pitch_y": pitch_y,
            "colour": grid_colour,
            "line_width": 1,
        }

    def predict_trace_mask(self, image: np.ndarray) -> np.ndarray:
        """
        Predict the trace mask using the U-Net model.
        Falls back to colour-based thresholding if no model is loaded.
        """
        if self.unet is not None:
            # Normalise and run U-Net
            img_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            img_tensor = img_tensor.unsqueeze(0).to(self.device)

            with torch.no_grad():
                pred = self.unet(img_tensor)

            mask = (pred.squeeze().cpu().numpy() > 0.5).astype(np.uint8) * 255
            return mask

        # Fallback: detect dark pixels that are likely trace
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        # Trace is dark (black) on lighter background
        _, mask = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY_INV)

        # Remove grid-coloured pixels from the mask
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        grid_mask = cv2.inRange(hsv, (0, 30, 100), (10, 255, 255))
        grid_mask |= cv2.inRange(hsv, (170, 30, 100), (180, 255, 255))
        mask[grid_mask > 0] = 0

        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        return mask

    def extract_envelopes(
        self, mask: np.ndarray
    ) -> Dict[str, Dict[str, Dict[int, int]]]:
        """
        Extract per-column envelopes from the trace mask.
        Groups connected components as separate leads.

        Returns dict mapping lead labels to {a: {x: y_top}, b: {x: y_bot}}.
        """
        # Find connected components
        num_labels, labels = cv2.connectedComponents(mask)

        envelopes = {}
        for label_id in range(1, num_labels):
            component = (labels == label_id).astype(np.uint8)
            ys, xs = np.nonzero(component)
            if len(xs) == 0:
                continue

            # Compute envelope
            a_env = {}
            b_env = {}
            for x, y in zip(xs, ys):
                x = int(x)
                y = int(y)
                if x not in a_env:
                    a_env[x] = y
                    b_env[x] = y
                else:
                    a_env[x] = min(a_env[x], y)
                    b_env[x] = max(b_env[x], y)

            lead_name = f"lead_{label_id}"
            envelopes[lead_name] = {"a": a_env, "b": b_env}

        return envelopes

    def quality_gate(
        self,
        original: np.ndarray,
        grid: np.ndarray,
        text: np.ndarray,
        trace: np.ndarray,
        threshold: float = 0.05,
    ) -> bool:
        """
        Check quality by measuring background residual after re-rendering
        the separated layers.

        Returns True if quality is acceptable (residual below threshold).
        """
        h, w = original.shape[:2]

        # Composite the layers
        recomposed = grid.copy()
        text_pixels = np.any(text != 255, axis=2)
        recomposed[text_pixels] = text[text_pixels]
        trace_pixels = np.any(trace != 255, axis=2)
        recomposed[trace_pixels] = trace[trace_pixels]

        # Compute residual
        diff = np.abs(original.astype(float) - recomposed.astype(float))
        residual = diff.mean() / 255.0

        return residual < threshold

    def separate(self, image: np.ndarray) -> Dict:
        """
        Separate a real scanned ECG image into layers.

        Parameters
        ----------
        image : np.ndarray (H, W, 3) RGB

        Returns
        -------
        result : dict
        """
        # 1. Deskew
        deskewed, angle = self.deskew(image)

        # 2. Estimate grid
        grid_params = self.estimate_grid(deskewed)

        # 3. Predict trace mask
        mask = self.predict_trace_mask(deskewed)

        # 4. Build trace layer (trace pixels on white bg)
        h, w = deskewed.shape[:2]
        trace_layer = np.full((h, w, 3), 255, dtype=np.uint8)
        trace_pixels = mask > 0
        trace_layer[trace_pixels] = deskewed[trace_pixels]

        # 5. Build grid layer (re-render from estimated params)
        from data.render_ecg import ECGRenderer
        from config import RenderConfig
        cfg = RenderConfig(
            image_width=w, image_height=h,
            grid_colour=tuple(grid_params["colour"]),
            grid_line_width=grid_params["line_width"],
        )
        renderer = ECGRenderer(cfg)
        grid_layer = renderer._draw_grid(w, h)

        # 6. Text layer: remaining non-grid, non-trace content
        text_layer = np.full((h, w, 3), 255, dtype=np.uint8)
        grid_mask_2d = np.any(grid_layer != 255, axis=2)
        remaining = ~trace_pixels & ~grid_mask_2d
        non_white = np.any(deskewed < 240, axis=2)
        text_pixels = remaining & non_white
        text_layer[text_pixels] = deskewed[text_pixels]

        # 7. Extract envelopes
        envelopes = self.extract_envelopes(mask)

        # 8. Quality gate
        quality_ok = self.quality_gate(
            deskewed, grid_layer, text_layer, trace_layer
        )

        metadata = {
            "deskew_angle": float(angle),
            "grid": grid_params,
            "envelopes": {
                k: {
                    "a": {str(kk): int(vv) for kk, vv in v["a"].items()},
                    "b": {str(kk): int(vv) for kk, vv in v["b"].items()},
                }
                for k, v in envelopes.items()
            },
            "mode": "real_scan",
        }

        return {
            "composite": deskewed,
            "grid": grid_layer,
            "text": text_layer,
            "trace": trace_layer,
            "mask": mask,
            "metadata": metadata,
            "mode": "real_scan",
            "quality_ok": quality_ok,
        }
