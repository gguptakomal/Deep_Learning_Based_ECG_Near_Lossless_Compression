"""
data/download_ptbxl.py
======================
Download and prepare the PTB-XL dataset.

PTB-XL is a large publicly available dataset of 21,799 clinical 12-lead
ECG recordings (Wagner et al., Scientific Data 2020).

Usage:
    python -m data.download_ptbxl
"""

import os
import sys
import ast
import numpy as np
import pandas as pd
import wfdb

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PTBXL_DIR, DATA_DIR, eval_cfg


def download_ptbxl(target_dir: str = PTBXL_DIR):
    """
    Download PTB-XL dataset using the wfdb library.

    The dataset is ~2 GB. Signals are stored at 500 Hz (high-res)
    and 100 Hz (low-res). We use 500 Hz for maximum fidelity.
    """
    os.makedirs(target_dir, exist_ok=True)

    metadata_file = os.path.join(target_dir, "ptbxl_database.csv")
    if os.path.exists(metadata_file):
        print(f"PTB-XL metadata already exists at {metadata_file}")
        print("Skipping download. Delete the folder to re-download.")
        return

    print("Downloading PTB-XL dataset (this may take several minutes)...")
    print(f"Target directory: {target_dir}")
    wfdb.dl_database("ptb-xl", dl_dir=target_dir)
    print("Download complete.")


def load_ptbxl(target_dir: str = PTBXL_DIR, sampling_rate: int = 500):
    """
    Load PTB-XL metadata and signals.

    Parameters
    ----------
    target_dir : str
        Path to the PTB-XL dataset directory.
    sampling_rate : int
        500 (high-res) or 100 (low-res).

    Returns
    -------
    df : pd.DataFrame
        Metadata with columns: ecg_id, patient_id, strat_fold, scp_codes, ...
    """
    metadata_file = os.path.join(target_dir, "ptbxl_database.csv")
    if not os.path.exists(metadata_file):
        raise FileNotFoundError(
            f"PTB-XL metadata not found at {metadata_file}. "
            f"Run download_ptbxl() first."
        )

    df = pd.read_csv(metadata_file, index_col="ecg_id")
    df.scp_codes = df.scp_codes.apply(lambda x: ast.literal_eval(x))

    # Build the correct filename column based on sampling rate
    if sampling_rate == 500:
        df["filename_hr"] = df["filename_hr"].apply(
            lambda f: os.path.join(target_dir, f)
        )
        df["signal_file"] = df["filename_hr"]
    else:
        df["filename_lr"] = df["filename_lr"].apply(
            lambda f: os.path.join(target_dir, f)
        )
        df["signal_file"] = df["filename_lr"]

    return df


def load_signal(record_path: str, sampling_rate: int = 500) -> np.ndarray:
    """
    Load a single ECG signal from a wfdb record.

    Parameters
    ----------
    record_path : str
        Path to the record (without extension).
    sampling_rate : int
        Expected sampling rate.

    Returns
    -------
    signal : np.ndarray
        Shape (n_samples, 12) — 12-lead ECG signal in mV.
    """
    record = wfdb.rdrecord(record_path)
    signal = record.p_signal  # (n_samples, n_leads)
    return signal


def get_split(df: pd.DataFrame, fold: int) -> pd.DataFrame:
    """Return records belonging to a specific stratified fold."""
    return df[df["strat_fold"] == fold]


def get_train_val_test(df: pd.DataFrame):
    """
    Split dataset using the patient-stratified folds recommended
    by the PTB-XL authors.

    Returns
    -------
    train_df, val_df, test_df : pd.DataFrame
    """
    train_df = df[df["strat_fold"].isin(eval_cfg.train_folds)]
    val_df = df[df["strat_fold"] == eval_cfg.val_fold]
    test_df = df[df["strat_fold"] == eval_cfg.test_fold]
    return train_df, val_df, test_df


if __name__ == "__main__":
    download_ptbxl()
    df = load_ptbxl()
    train, val, test = get_train_val_test(df)
    print(f"\nDataset loaded: {len(df)} records total")
    print(f"  Train: {len(train)}  (folds {eval_cfg.train_folds})")
    print(f"  Val:   {len(val)}   (fold {eval_cfg.val_fold})")
    print(f"  Test:  {len(test)}  (fold {eval_cfg.test_fold})")
