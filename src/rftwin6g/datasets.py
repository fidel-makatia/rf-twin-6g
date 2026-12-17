# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""Loader and metadata auditor for physical 3.5 GHz Ampleon GaN PA 200 MHz measurements (OpenDPDv2 APA_200MHz)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np


@dataclass(frozen=True)
class APADatasetSplit:
    """Time-aligned baseband I/Q capture splits from the physical 3.5 GHz Ampleon GaN PA."""

    dataset_name: str
    carrier_freq_ghz: float
    bandwidth_mhz: float
    sample_rate_hz: float
    avg_output_power_dbm: float
    papr_db: float
    modulation: str
    train_in: np.ndarray
    train_out: np.ndarray
    val_in: np.ndarray
    val_out: np.ndarray
    test_in: np.ndarray
    test_out: np.ndarray
    spec: dict[str, Any]
    sha256_manifest: dict[str, str]


def _default_dataset_dir() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    candidate = repo_root / "datasets" / "APA_200MHz"
    if candidate.is_dir():
        return candidate
    raise FileNotFoundError(
        f"APA_200MHz dataset directory not found at {candidate}. "
        "Pass `dataset_dir=...` pointing to an APA_200MHz folder."
    )


def _read_iq_csv(path: Path) -> tuple[np.ndarray, str]:
    raw_bytes = path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    arr = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected 2-column I,Q CSV in {path}, got shape {arr.shape}.")
    iq = (arr[:, 0] + 1j * arr[:, 1]).astype(np.complex128)
    if not np.isfinite(iq).all():
        raise ValueError(f"Non-finite I/Q samples detected in {path}.")
    return iq, digest


def load_apa_200mhz(
    dataset_dir: Optional[str | Path] = None,
    *,
    normalize_rms: Optional[float] = None,
) -> APADatasetSplit:
    """Load the physical 3.5 GHz Ampleon GaN PA 200 MHz 256-QAM OFDM dataset (`APA_200MHz`).

    Domain note: This capture was measured on a physical 3.5 GHz (3GPP Band n78)
    Ampleon GaN auxiliary power amplifier at 41.5 dBm average output power,
    200 MHz occupied bandwidth (5 x 20 MHz 256-QAM LTE TM3.1a carriers at 40 MHz
    spacing), 10.0 dB PAPR, and 983.04 MS/s capture rate (98,304 total samples:
    58,980 train / 19,662 val / 19,662 test). Models fitted to this dataset are
    strictly 3.5 GHz measurement-calibrated behavioral PA models.
    """
    base = _default_dataset_dir() if dataset_dir is None else Path(dataset_dir)
    spec_path = base / "spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    hashes: dict[str, str] = {
        "spec.json": hashlib.sha256(spec_path.read_bytes()).hexdigest()
    }

    splits: dict[str, np.ndarray] = {}
    for name in (
        "train_input",
        "train_output",
        "val_input",
        "val_output",
        "test_input",
        "test_output",
    ):
        csv_file = base / f"{name}.csv"
        iq, sha = _read_iq_csv(csv_file)
        splits[name] = iq
        hashes[f"{name}.csv"] = sha

    if normalize_rms is not None:
        if normalize_rms <= 0.0:
            raise ValueError("`normalize_rms` must be positive.")
        in_rms = float(np.sqrt(np.mean(np.abs(splits["train_input"]) ** 2)))
        out_rms = float(np.sqrt(np.mean(np.abs(splits["train_output"]) ** 2)))
        for k in ("train_input", "val_input", "test_input"):
            splits[k] = splits[k] * (normalize_rms / in_rms)
        for k in ("train_output", "val_output", "test_output"):
            splits[k] = splits[k] * (normalize_rms / out_rms)

    return APADatasetSplit(
        dataset_name="APA_200MHz",
        carrier_freq_ghz=3.5,
        bandwidth_mhz=float(spec.get("bw_main_ch", 200e6)) / 1e6,
        sample_rate_hz=float(spec.get("input_signal_fs", 983.04e6)),
        avg_output_power_dbm=41.5,
        papr_db=float(spec.get("papr_db", 10.0)),
        modulation=str(spec.get("modulation", "256QAM")),
        train_in=splits["train_input"],
        train_out=splits["train_output"],
        val_in=splits["val_input"],
        val_out=splits["val_output"],
        test_in=splits["test_input"],
        test_out=splits["test_output"],
        spec=spec,
        sha256_manifest=hashes,
    )
