"""
evaluation/metrics.py
=====================
Evaluation metrics at all levels (Table II from the paper):

  Level           Measure                     Purpose
  ─────────────   ─────────────────────────   ─────────────────
  File size       bytes, compression ratio    Efficiency
  Trace error     max/mean pixel deviation    Verify τ
  Signal error    SNR after extraction        Waveform fidelity
  Clinical error  R-peak F1, PR/QRS/QT, ST   Diagnosis change
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy import signal as sp_signal


# ═══════════════════════════════════════════════════════════════════════
#  Level 1: File Size
# ═══════════════════════════════════════════════════════════════════════

def file_size_metrics(original_bytes: int, compressed_bytes: int) -> Dict:
    """
    Compute file size metrics.

    Returns dict with:
        original_bytes, compressed_bytes, compression_ratio, space_saving
    """
    ratio = original_bytes / compressed_bytes if compressed_bytes > 0 else float("inf")
    saving = 1.0 - (compressed_bytes / original_bytes) if original_bytes > 0 else 0.0
    return {
        "original_bytes": original_bytes,
        "compressed_bytes": compressed_bytes,
        "compression_ratio": ratio,
        "space_saving": saving,
    }


# ═══════════════════════════════════════════════════════════════════════
#  Level 2: Trace Error
# ═══════════════════════════════════════════════════════════════════════

def trace_error_metrics(
    original_a: Dict[int, int],
    original_b: Dict[int, int],
    decoded_a: Dict[int, int],
    decoded_b: Dict[int, int],
) -> Dict:
    """
    Compute trace envelope error metrics.

    D∞ = max over all columns of max(|a - ã|, |b - b̃|)

    Returns dict with:
        d_inf, mean_error, missing_columns, extra_columns
    """
    orig_cols = set(original_a.keys())
    dec_cols = set(decoded_a.keys())

    missing = orig_cols - dec_cols
    extra = dec_cols - orig_cols
    common = orig_cols & dec_cols

    errors = []
    for x in common:
        ea = abs(original_a[x] - decoded_a.get(x, original_a[x]))
        eb = abs(original_b[x] - decoded_b.get(x, original_b[x]))
        errors.append(max(ea, eb))

    d_inf = max(errors) if errors else 0
    mean_err = float(np.mean(errors)) if errors else 0.0

    return {
        "d_inf": d_inf,
        "mean_error": mean_err,
        "missing_columns": len(missing),
        "extra_columns": len(extra),
        "n_common_columns": len(common),
    }


def pixel_error_metrics(
    original: np.ndarray,
    reconstructed: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Dict:
    """
    Compute pixel-level error metrics between original and reconstructed images.

    Parameters
    ----------
    original, reconstructed : np.ndarray (H, W, 3) uint8
    mask : optional np.ndarray (H, W) — if given, compute errors only on masked pixels

    Returns dict with:
        psnr, ssim_approx, mae, max_abs_error, trace_psnr (if mask given)
    """
    orig = original.astype(np.float64)
    recon = reconstructed.astype(np.float64)

    diff = orig - recon
    mse = np.mean(diff ** 2)
    mae = np.mean(np.abs(diff))
    max_err = np.max(np.abs(diff))

    psnr = 10 * np.log10(255.0 ** 2 / mse) if mse > 0 else float("inf")

    result = {
        "psnr": psnr,
        "mae": mae,
        "max_abs_error": max_err,
        "mse": mse,
    }

    if mask is not None:
        mask_bool = mask > 0
        if mask_bool.any():
            # Expand mask to 3 channels
            if len(mask_bool.shape) == 2:
                mask_3d = np.stack([mask_bool] * 3, axis=2)
            else:
                mask_3d = mask_bool

            trace_diff = diff[mask_3d]
            trace_mse = np.mean(trace_diff ** 2) if len(trace_diff) > 0 else 0
            trace_psnr = (
                10 * np.log10(255.0 ** 2 / trace_mse) if trace_mse > 0 else float("inf")
            )
            result["trace_psnr"] = trace_psnr
            result["trace_mse"] = trace_mse
            result["trace_mae"] = np.mean(np.abs(trace_diff)) if len(trace_diff) > 0 else 0

    return result


# ═══════════════════════════════════════════════════════════════════════
#  Level 3: Signal Error
# ═══════════════════════════════════════════════════════════════════════

def signal_snr(
    original_signal: np.ndarray,
    reconstructed_signal: np.ndarray,
) -> float:
    """
    Compute SNR between original and reconstructed ECG signals.

    SNR = 10 · log10( Σ x² / Σ (x − x̂)² )
    """
    signal_power = np.sum(original_signal ** 2)
    noise_power = np.sum((original_signal - reconstructed_signal) ** 2)
    if noise_power == 0:
        return float("inf")
    return 10 * np.log10(signal_power / noise_power)


def per_lead_snr(
    original: np.ndarray,
    reconstructed: np.ndarray,
) -> Dict[str, float]:
    """
    Compute SNR per lead.

    Parameters
    ----------
    original, reconstructed : np.ndarray (n_samples, 12)

    Returns dict mapping lead index to SNR.
    """
    lead_names = ["I", "II", "III", "aVR", "aVL", "aVF",
                  "V1", "V2", "V3", "V4", "V5", "V6"]
    result = {}
    for i in range(min(12, original.shape[1])):
        snr = signal_snr(original[:, i], reconstructed[:, i])
        result[lead_names[i]] = snr
    result["mean"] = np.mean([v for v in result.values() if v != float("inf")])
    return result


# ═══════════════════════════════════════════════════════════════════════
#  Level 4: Clinical Error
# ═══════════════════════════════════════════════════════════════════════

def detect_r_peaks(
    ecg_signal: np.ndarray,
    sampling_rate: int = 500,
) -> np.ndarray:
    """
    Detect R-peaks using a simple Pan-Tompkins-inspired approach.

    Parameters
    ----------
    ecg_signal : np.ndarray (n_samples,) — single-lead signal
    sampling_rate : int

    Returns
    -------
    r_peaks : np.ndarray — sample indices of R-peaks
    """
    try:
        import neurokit2 as nk
        signals, info = nk.ecg_peaks(ecg_signal, sampling_rate=sampling_rate)
        return np.array(info["ECG_R_Peaks"])
    except ImportError:
        # Fallback: simple peak detection
        # Bandpass filter (5-15 Hz)
        nyq = sampling_rate / 2
        b, a = sp_signal.butter(2, [5 / nyq, 15 / nyq], btype="band")
        filtered = sp_signal.filtfilt(b, a, ecg_signal)

        # Square and smooth
        squared = filtered ** 2
        window = int(0.12 * sampling_rate)
        smoothed = np.convolve(squared, np.ones(window) / window, mode="same")

        # Find peaks
        threshold = 0.5 * np.max(smoothed)
        min_distance = int(0.3 * sampling_rate)
        peaks, _ = sp_signal.find_peaks(
            smoothed, height=threshold, distance=min_distance
        )
        return peaks


def r_peak_f1(
    true_peaks: np.ndarray,
    pred_peaks: np.ndarray,
    tolerance_samples: int = 75,  # ±150 ms at 500 Hz
) -> Dict:
    """
    Compute F1 score for R-peak detection.

    Parameters
    ----------
    true_peaks, pred_peaks : arrays of sample indices
    tolerance_samples : matching window in samples

    Returns dict with: tp, fp, fn, precision, recall, f1
    """
    tp = 0
    matched_true = set()

    for pp in pred_peaks:
        dists = np.abs(true_peaks.astype(int) - int(pp))
        if len(dists) > 0:
            best_idx = np.argmin(dists)
            if dists[best_idx] <= tolerance_samples and best_idx not in matched_true:
                tp += 1
                matched_true.add(best_idx)

    fp = len(pred_peaks) - tp
    fn = len(true_peaks) - tp

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
    }


def measure_intervals(
    ecg_signal: np.ndarray,
    r_peaks: np.ndarray,
    sampling_rate: int = 500,
) -> Dict:
    """
    Measure basic ECG intervals from R-peaks.

    Returns dict with mean RR, HR, and estimated QRS duration.
    """
    if len(r_peaks) < 2:
        return {"rr_mean_ms": 0, "hr_bpm": 0, "qrs_est_ms": 0}

    # RR intervals
    rr_intervals = np.diff(r_peaks) / sampling_rate * 1000  # ms
    rr_mean = np.mean(rr_intervals)
    hr = 60000 / rr_mean if rr_mean > 0 else 0

    # Simple QRS width estimation (width at half maximum around R-peak)
    qrs_widths = []
    for peak in r_peaks:
        start = max(0, peak - int(0.1 * sampling_rate))
        end = min(len(ecg_signal), peak + int(0.1 * sampling_rate))
        segment = ecg_signal[start:end]
        if len(segment) == 0:
            continue

        half_max = np.max(segment) / 2
        above = segment > half_max
        width = np.sum(above) / sampling_rate * 1000  # ms
        qrs_widths.append(width)

    qrs_mean = np.mean(qrs_widths) if qrs_widths else 0

    return {
        "rr_mean_ms": float(rr_mean),
        "hr_bpm": float(hr),
        "qrs_est_ms": float(qrs_mean),
    }


def clinical_error(
    original_signal: np.ndarray,
    reconstructed_signal: np.ndarray,
    sampling_rate: int = 500,
    lead_idx: int = 1,   # Lead II by default
) -> Dict:
    """
    Compute clinical error metrics between original and reconstructed.

    Uses Lead II (index 1) for R-peak detection by default.

    Returns dict with:
        r_peak_f1, rr_diff_ms, hr_diff_bpm, qrs_diff_ms
    """
    orig_lead = original_signal[:, lead_idx]
    recon_lead = reconstructed_signal[:, lead_idx]

    # R-peaks
    orig_peaks = detect_r_peaks(orig_lead, sampling_rate)
    recon_peaks = detect_r_peaks(recon_lead, sampling_rate)

    # F1
    f1_result = r_peak_f1(orig_peaks, recon_peaks, tolerance_samples=int(
        0.15 * sampling_rate  # ±150 ms
    ))

    # Intervals
    orig_intervals = measure_intervals(orig_lead, orig_peaks, sampling_rate)
    recon_intervals = measure_intervals(recon_lead, recon_peaks, sampling_rate)

    return {
        "r_peak_f1": f1_result,
        "rr_diff_ms": abs(
            orig_intervals["rr_mean_ms"] - recon_intervals["rr_mean_ms"]
        ),
        "hr_diff_bpm": abs(
            orig_intervals["hr_bpm"] - recon_intervals["hr_bpm"]
        ),
        "qrs_diff_ms": abs(
            orig_intervals["qrs_est_ms"] - recon_intervals["qrs_est_ms"]
        ),
        "original_intervals": orig_intervals,
        "reconstructed_intervals": recon_intervals,
    }


# ═══════════════════════════════════════════════════════════════════════
#  Aggregate all metrics
# ═══════════════════════════════════════════════════════════════════════

def compute_all_metrics(
    original_image: np.ndarray,
    reconstructed_image: np.ndarray,
    original_bytes: int,
    compressed_bytes: int,
    trace_mask: Optional[np.ndarray] = None,
    original_signal: Optional[np.ndarray] = None,
    reconstructed_signal: Optional[np.ndarray] = None,
    sampling_rate: int = 500,
) -> Dict:
    """
    Compute all evaluation metrics at once.
    """
    result = {}

    # Level 1: File size
    result["file_size"] = file_size_metrics(original_bytes, compressed_bytes)

    # Level 2: Pixel error
    result["pixel_error"] = pixel_error_metrics(
        original_image, reconstructed_image, trace_mask
    )

    # Level 3 & 4: Signal and clinical error (if signals available)
    if original_signal is not None and reconstructed_signal is not None:
        result["signal_snr"] = per_lead_snr(original_signal, reconstructed_signal)
        result["clinical"] = clinical_error(
            original_signal, reconstructed_signal, sampling_rate
        )

    return result
