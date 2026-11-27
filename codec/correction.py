"""
codec/correction.py
===================
Correction layer (Algorithm 1 from the paper, Section IV-D).

Computed per image at encoding time (NOT trained). The encoder decodes
its own stream, compares original and decoded trace envelopes, and stores
sparse corrections for columns where the error exceeds τ.

Guarantees:
  - Proposition 1: After correction, D∞ ≤ τ
  - Proposition 2: At τ = 0, the decoded trace equals the original exactly
  - Proposition 3: Correction size is monotone non-increasing in τ

Encoding format:
  1. Support patch S: run-length encoded list of column ranges where
     support(decoded) ≠ support(original)
  2. Flagged set F: columns where max(|r_a|, |r_b|) > τ, encoded as gaps
     using adaptive Golomb-Rice coding
  3. Symbols Q: for each flagged column and each violating envelope,
     the shrunk residual sgn(r)(|r| − τ)
"""

import struct
import numpy as np
from typing import Dict, List, Tuple, Optional


# ── Golomb-Rice coding ────────────────────────────────────────────────

def golomb_rice_encode(values: List[int], m: int = 4) -> bytes:
    """
    Encode a list of non-negative integers using Golomb-Rice coding.

    Parameters
    ----------
    values : list of int (non-negative)
    m : int — Rice parameter (power of 2)

    Returns
    -------
    data : bytes
    """
    if not values:
        return b""

    k = int(np.log2(m)) if m > 0 else 0
    bits = []

    for v in values:
        v = abs(v)
        q = v >> k       # quotient
        r = v & (m - 1)  # remainder

        # Unary code for quotient: q ones followed by a zero
        bits.extend([1] * q)
        bits.append(0)

        # Binary code for remainder: k bits
        for i in range(k - 1, -1, -1):
            bits.append((r >> i) & 1)

    # Pack bits into bytes
    # Pad to byte boundary
    while len(bits) % 8 != 0:
        bits.append(0)

    result = bytearray()
    for i in range(0, len(bits), 8):
        byte = 0
        for j in range(8):
            if i + j < len(bits):
                byte = (byte << 1) | bits[i + j]
            else:
                byte <<= 1
        result.append(byte)

    return bytes(result)


def golomb_rice_decode(data: bytes, n_values: int, m: int = 4) -> List[int]:
    """
    Decode Golomb-Rice encoded values.

    Parameters
    ----------
    data : bytes
    n_values : int — number of values to decode
    m : int — Rice parameter

    Returns
    -------
    values : list of int
    """
    if n_values == 0 or not data:
        return []

    k = int(np.log2(m)) if m > 0 else 0

    # Unpack bytes to bits
    bits = []
    for byte in data:
        for i in range(7, -1, -1):
            bits.append((byte >> i) & 1)

    values = []
    pos = 0

    for _ in range(n_values):
        if pos >= len(bits):
            break

        # Decode unary (quotient)
        q = 0
        while pos < len(bits) and bits[pos] == 1:
            q += 1
            pos += 1
        pos += 1  # skip the terminating 0

        # Decode binary (remainder)
        r = 0
        for _ in range(k):
            if pos < len(bits):
                r = (r << 1) | bits[pos]
                pos += 1

        values.append(q * m + r)

    return values


# ── Run-length encoding for support patches ───────────────────────────

def rle_encode(runs: List[Tuple[int, int]]) -> bytes:
    """
    Run-length encode a list of (start, length) pairs.

    Format: [n_runs: uint16] [start: uint16, length: uint16] ...
    """
    parts = [struct.pack("<H", len(runs))]
    for start, length in runs:
        parts.append(struct.pack("<HH", start, length))
    return b"".join(parts)


def rle_decode(data: bytes) -> List[Tuple[int, int]]:
    """Decode run-length encoded pairs."""
    n_runs = struct.unpack_from("<H", data, 0)[0]
    runs = []
    offset = 2
    for _ in range(n_runs):
        start, length = struct.unpack_from("<HH", data, offset)
        runs.append((start, length))
        offset += 4
    return runs


# ── Main correction layer ─────────────────────────────────────────────

def compute_correction(
    original_a: Dict[int, int],
    original_b: Dict[int, int],
    decoded_a: Dict[int, int],
    decoded_b: Dict[int, int],
    tau: int = 0,
    golomb_m: int = 4,
) -> Dict:
    """
    Compute the correction layer for one lead (Algorithm 1).

    Parameters
    ----------
    original_a, original_b : dict {x: y}
        Original trace envelopes (top and bottom).
    decoded_a, decoded_b : dict {x: y}
        Decoded trace envelopes from the learned coder.
    tau : int
        Error tolerance in pixels.
    golomb_m : int
        Golomb-Rice parameter.

    Returns
    -------
    correction : dict with keys:
        'support_patch'   : bytes — RLE of support mismatches
        'flagged_columns' : bytes — Golomb-encoded gaps of flagged set F
        'symbols'         : bytes — Golomb-encoded shrunk residuals
        'n_flagged'       : int
        'n_support_fixes' : int
        'total_bytes'     : int
    """
    original_cols = set(original_a.keys())
    decoded_cols = set(decoded_a.keys())

    # Step 1: Support patch — columns where support disagrees
    support_missing = sorted(original_cols - decoded_cols)  # in original, not decoded
    support_extra = sorted(decoded_cols - original_cols)    # in decoded, not original

    # Build RLE for support fixes
    def columns_to_runs(cols: List[int]) -> List[Tuple[int, int]]:
        if not cols:
            return []
        runs = []
        start = cols[0]
        length = 1
        for i in range(1, len(cols)):
            if cols[i] == cols[i - 1] + 1:
                length += 1
            else:
                runs.append((start, length))
                start = cols[i]
                length = 1
        runs.append((start, length))
        return runs

    missing_runs = columns_to_runs(support_missing)
    extra_runs = columns_to_runs(support_extra)

    support_patch = rle_encode(missing_runs) + rle_encode(extra_runs)

    # Step 2: Flagged set and symbols — for columns in common support
    common_cols = sorted(original_cols & decoded_cols)

    flagged_set = []
    symbols_a = []
    symbols_b = []

    for x in common_cols:
        ra = original_a[x] - decoded_a[x]
        rb = original_b[x] - decoded_b[x]

        if abs(ra) > tau or abs(rb) > tau:
            flagged_set.append(x)

            # Shrunk residuals: sgn(r)(|r| − τ)
            if abs(ra) > tau:
                qa = int(np.sign(ra)) * (abs(ra) - tau)
                symbols_a.append(qa)
            else:
                symbols_a.append(0)

            if abs(rb) > tau:
                qb = int(np.sign(rb)) * (abs(rb) - tau)
                symbols_b.append(qb)
            else:
                symbols_b.append(0)

    # Encode flagged columns as gaps (differences between consecutive)
    if flagged_set:
        gaps = [flagged_set[0]]
        for i in range(1, len(flagged_set)):
            gaps.append(flagged_set[i] - flagged_set[i - 1])
    else:
        gaps = []

    flagged_bytes = golomb_rice_encode(gaps, golomb_m)

    # Encode symbols: map signed to unsigned (zigzag encoding)
    def zigzag(v):
        return (v << 1) ^ (v >> 31) if v >= 0 else ((-v) << 1) - 1

    all_symbols = [zigzag(s) for s in symbols_a + symbols_b]
    symbols_bytes = golomb_rice_encode(all_symbols, golomb_m)

    # Pack header
    header = struct.pack("<HH", len(flagged_set), len(support_missing) + len(support_extra))

    total = len(header) + len(support_patch) + len(flagged_bytes) + len(symbols_bytes)

    return {
        "header": header,
        "support_patch": support_patch,
        "flagged_bytes": flagged_bytes,
        "symbols_bytes": symbols_bytes,
        "n_flagged": len(flagged_set),
        "n_support_fixes": len(support_missing) + len(support_extra),
        "total_bytes": total,
        "flagged_set": flagged_set,       # kept for verification
        "symbols_a": symbols_a,
        "symbols_b": symbols_b,
    }


def apply_correction(
    decoded_a: Dict[int, int],
    decoded_b: Dict[int, int],
    correction: Dict,
    tau: int = 0,
) -> Tuple[Dict[int, int], Dict[int, int]]:
    """
    Apply correction at the decoder side (Eq. 6).

    For flagged columns:
        ã = â + sgn(r_a)(|r_a| − τ)   if flagged
        ã = â                           otherwise

    Parameters
    ----------
    decoded_a, decoded_b : decoded envelopes
    correction : dict from compute_correction
    tau : int

    Returns
    -------
    corrected_a, corrected_b : corrected envelopes
    """
    corrected_a = dict(decoded_a)
    corrected_b = dict(decoded_b)

    flagged_set = correction["flagged_set"]
    symbols_a = correction["symbols_a"]
    symbols_b = correction["symbols_b"]

    for i, x in enumerate(flagged_set):
        if x in corrected_a:
            corrected_a[x] = corrected_a[x] + symbols_a[i]
        if x in corrected_b:
            corrected_b[x] = corrected_b[x] + symbols_b[i]

    return corrected_a, corrected_b


def verify_correction(
    original_a: Dict[int, int],
    original_b: Dict[int, int],
    corrected_a: Dict[int, int],
    corrected_b: Dict[int, int],
    tau: int = 0,
) -> Dict:
    """
    Verify that the correction satisfies the τ-bound (Proposition 1).

    Returns
    -------
    result : dict with 'max_error', 'mean_error', 'all_within_bound'
    """
    errors = []
    common_cols = set(original_a.keys()) & set(corrected_a.keys())

    for x in common_cols:
        ea = abs(original_a[x] - corrected_a[x])
        eb = abs(original_b[x] - corrected_b[x])
        errors.append(max(ea, eb))

    if not errors:
        return {"max_error": 0, "mean_error": 0.0, "all_within_bound": True}

    max_err = max(errors)
    mean_err = float(np.mean(errors))

    return {
        "max_error": max_err,
        "mean_error": mean_err,
        "all_within_bound": max_err <= tau,
        "n_columns": len(errors),
    }


if __name__ == "__main__":
    # Test with synthetic data
    np.random.seed(42)

    # Simulate original and decoded envelopes
    cols = list(range(100))
    orig_a = {x: int(50 + 20 * np.sin(x * 0.1)) for x in cols}
    orig_b = {x: orig_a[x] + 3 for x in cols}

    # Decoded with some error
    dec_a = {x: orig_a[x] + np.random.randint(-3, 4) for x in cols}
    dec_b = {x: orig_b[x] + np.random.randint(-3, 4) for x in cols}

    for tau in [0, 1, 2]:
        corr = compute_correction(orig_a, orig_b, dec_a, dec_b, tau=tau)
        ca, cb = apply_correction(dec_a, dec_b, corr, tau=tau)
        verify = verify_correction(orig_a, orig_b, ca, cb, tau=tau)

        print(f"\nτ = {tau}:")
        print(f"  Flagged columns: {corr['n_flagged']}")
        print(f"  Correction bytes: {corr['total_bytes']}")
        print(f"  Max error after: {verify['max_error']}")
        print(f"  Within bound: {verify['all_within_bound']}")
