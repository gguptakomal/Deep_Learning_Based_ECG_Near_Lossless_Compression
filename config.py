"""
config.py
=========
Central configuration for the ECG near-lossless compression project.
All tuneable hyper-parameters, paths, and constants live here so that
every other module imports from a single place.
"""

import os
from dataclasses import dataclass, field
from typing import List, Tuple

# ── Paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PTBXL_DIR = os.path.join(DATA_DIR, "ptb-xl")
RENDERED_DIR = os.path.join(DATA_DIR, "rendered")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")


@dataclass
class RenderConfig:
    """Parameters for the synthetic ECG image renderer."""
    # Image dimensions
    image_width: int = 2200          # pixels
    image_height: int = 1700         # pixels
    dpi: int = 200

    # Grid
    grid_colour: Tuple[int, int, int] = (255, 200, 200)   # light red/pink
    grid_line_width: int = 1
    grid_pitch_mm: float = 5.0       # 5 mm major grid
    grid_minor_divisions: int = 5    # minor grid lines per major

    # Standard ECG calibration
    speed_mm_per_s: float = 25.0     # paper speed
    gain_mm_per_mV: float = 10.0     # amplitude gain

    # Trace
    trace_colour: Tuple[int, int, int] = (0, 0, 0)        # black
    trace_line_width: int = 2

    # Text / labels
    text_colour: Tuple[int, int, int] = (0, 0, 0)
    font_size: int = 14

    # Layout: 3×4 + rhythm strip (standard clinical layout)
    layout: str = "3x4+rhythm"      # "3x4+rhythm", "6x2", "12x1"
    n_leads: int = 12
    lead_names: List[str] = field(default_factory=lambda: [
        "I", "II", "III", "aVR", "aVL", "aVF",
        "V1", "V2", "V3", "V4", "V5", "V6"
    ])
    record_duration_s: float = 10.0
    strip_duration_s: float = 2.5    # each column in 3×4 layout


@dataclass
class TraceCoderConfig:
    """Hyper-parameters for the learned trace coder."""
    # CompressAI hyper-prior architecture
    n_channels: int = 128            # latent channels (N in the paper)
    n_hyper_channels: int = 128      # hyper-latent channels (M)

    # Trace-weighted loss (Eq. 3-4 of the paper)
    alpha: float = 10.0              # weight multiplier for trace pixels
    rho: int = 3                     # dilation radius around trace mask
    lambdas: List[float] = field(default_factory=lambda: [
        0.001, 0.005, 0.01, 0.05, 0.1
    ])

    # Training
    learning_rate: float = 1e-4
    batch_size: int = 8
    num_epochs: int = 100
    patch_size: int = 256            # random crop for training strips
    num_workers: int = 2
    seed: int = 42


@dataclass
class CorrectionConfig:
    """Parameters for the correction layer."""
    tau: int = 0                     # tolerance in pixels (0 = exact-trace)
    entropy_coder: str = "golomb"    # "golomb" or "arithmetic"
    golomb_m: int = 4                # Golomb-Rice parameter


@dataclass
class ContainerConfig:
    """Binary container format constants."""
    magic: bytes = b"ECGC"           # 4-byte magic number
    version: int = 1
    # Segment type IDs
    SEG_GRID: int = 0x01
    SEG_TEXT: int = 0x02
    SEG_TRACE: int = 0x03
    SEG_CORRECTION: int = 0x04
    SEG_FALLBACK: int = 0x05


@dataclass
class EvalConfig:
    """Evaluation protocol settings."""
    # Dataset splits (PTB-XL patient-stratified)
    train_folds: List[int] = field(default_factory=lambda: list(range(1, 9)))
    val_fold: int = 9
    test_fold: int = 10

    # Tau values to sweep for size-error curve
    tau_values: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 5])

    # Clinical evaluation
    qrs_tolerance_ms: float = 150.0  # ±150 ms for R-peak matching
    snr_reference: str = "source"    # compare against source signal

    # Baselines
    jpeg_qualities: List[int] = field(default_factory=lambda: [
        10, 20, 30, 50, 70, 85, 95
    ])


# ── Singleton instances (importable everywhere) ──
render_cfg = RenderConfig()
trace_coder_cfg = TraceCoderConfig()
correction_cfg = CorrectionConfig()
container_cfg = ContainerConfig()
eval_cfg = EvalConfig()
