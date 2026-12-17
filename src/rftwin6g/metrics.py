# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""RF and end-to-end link performance metrics (NMSE, ACLR, EVM, BER, BLER, Wilson 95% CIs)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import signal


class RFMetrics:
    """Standardized RF waveform distortion and coded/uncoded wireless link metrics."""

    @staticmethod
    def nmse_db(reference: np.ndarray, measured: np.ndarray, *, align_gain: bool = True) -> float:
        """Return Normalized Mean Square Error in dB (`10 log10(||y - g x||^2 / ||g x||^2)`)."""
        ref = np.asarray(reference, dtype=np.complex128).reshape(-1)
        meas = np.asarray(measured, dtype=np.complex128).reshape(-1)
        if ref.shape != meas.shape:
            raise ValueError(f"Shape mismatch: {ref.shape} vs {meas.shape}.")
        if align_gain:
            denom_g = float(np.vdot(ref, ref).real)
            gain = complex(np.vdot(ref, meas) / max(denom_g, 1e-30))
            target = gain * ref
        else:
            target = ref
        err = float(np.sum(np.abs(meas - target) ** 2))
        pwr = float(np.sum(np.abs(target) ** 2))
        return float(10.0 * np.log10(max(err, 1e-30) / max(pwr, 1e-30)))

    @staticmethod
    def evm_pct(tx_symbols: np.ndarray, rx_symbols: np.ndarray, *, equalize_scalar: bool = True) -> float:
        """Return RMS Error Vector Magnitude (%) on active QAM subcarriers."""
        tx = np.asarray(tx_symbols, dtype=np.complex128).reshape(-1)
        rx = np.asarray(rx_symbols, dtype=np.complex128).reshape(-1)
        if equalize_scalar:
            g = complex(np.vdot(tx, rx) / max(float(np.vdot(tx, tx).real), 1e-30))
            rx_eq = rx / g if abs(g) > 1e-15 else rx
        else:
            rx_eq = rx
        err_rms = math.sqrt(float(np.mean(np.abs(rx_eq - tx) ** 2)))
        ref_rms = math.sqrt(float(np.mean(np.abs(tx) ** 2)))
        return float(100.0 * err_rms / max(ref_rms, 1e-30))

    @staticmethod
    def aclr_dbc(
        waveform: np.ndarray,
        *,
        fs_hz: float = 983.04e6,
        bw_main_hz: float = 200e6,
        adj_offset_hz: float = 200e6,
        adj_bw_hz: float = 180e6,
        nperseg: int = 4096,
    ) -> dict[str, float]:
        """Compute lower, upper, and worst-case Adjacent Channel Leakage Ratio (dBc)."""
        x = np.asarray(waveform, dtype=np.complex128).reshape(-1)
        nseg = min(int(nperseg), len(x))
        freqs, psd = signal.welch(
            x,
            fs=fs_hz,
            window="hann",
            nperseg=nseg,
            noverlap=nseg // 2,
            return_onesided=False,
            scaling="density",
        )
        freqs = np.fft.fftshift(freqs)
        psd = np.fft.fftshift(psd)
        df = float(freqs[1] - freqs[0])

        main_mask = np.abs(freqs) <= (0.5 * bw_main_hz)
        low_mask = (freqs >= (-adj_offset_hz - 0.5 * adj_bw_hz)) & (
            freqs <= (-adj_offset_hz + 0.5 * adj_bw_hz)
        )
        high_mask = (freqs >= (adj_offset_hz - 0.5 * adj_bw_hz)) & (
            freqs <= (adj_offset_hz + 0.5 * adj_bw_hz)
        )

        p_main = float(np.sum(psd[main_mask]) * df)
        p_low = float(np.sum(psd[low_mask]) * df)
        p_high = float(np.sum(psd[high_mask]) * df)

        aclr_low = float(10.0 * np.log10(max(p_low, 1e-30) / max(p_main, 1e-30)))
        aclr_high = float(10.0 * np.log10(max(p_high, 1e-30) / max(p_main, 1e-30)))
        return {
            "aclr_lower_dbc": aclr_low,
            "aclr_upper_dbc": aclr_high,
            "aclr_worst_dbc": max(aclr_low, aclr_high),
        }

    @staticmethod
    def psd_welch_db(
        waveform: np.ndarray,
        *,
        fs_hz: float = 983.04e6,
        nperseg: int = 4096,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(freq_mhz, normalized_psd_db)` centered at 0 MHz."""
        x = np.asarray(waveform, dtype=np.complex128).reshape(-1)
        nseg = min(int(nperseg), len(x))
        freqs, psd = signal.welch(
            x,
            fs=fs_hz,
            window="hann",
            nperseg=nseg,
            noverlap=nseg // 2,
            return_onesided=False,
            scaling="density",
        )
        freqs = np.fft.fftshift(freqs) / 1e6
        psd = np.fft.fftshift(psd)
        psd_db = 10.0 * np.log10(np.maximum(psd, 1e-30))
        inband = np.abs(freqs) <= 90.0
        ref_db = float(np.median(psd_db[inband])) if np.any(inband) else float(np.max(psd_db))
        return freqs, psd_db - ref_db

    @staticmethod
    def wilson_ci95(errors: int, total: int) -> tuple[float, float]:
        """Exact two-sided 95% Wilson score confidence interval for BER or BLER."""
        if total <= 0:
            return 0.0, 1.0
        z = 1.959963984540054
        p = float(errors) / float(total)
        n = float(total)
        z2 = z * z
        denom = 1.0 + z2 / n
        center = (p + z2 / (2.0 * n)) / denom
        half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
        return max(0.0, center - half), min(1.0, center + half)

    @staticmethod
    def summarize_waveform(
        tx_ref: np.ndarray,
        pa_out: np.ndarray,
        *,
        fs_hz: float = 983.04e6,
        bw_main_hz: float = 200e6,
        adj_offset_hz: float = 200e6,
        adj_bw_hz: float = 180e6,
    ) -> dict[str, Any]:
        """Compute joint NMSE, time-domain EVM equivalent, and ACLR summary."""
        nmse = RFMetrics.nmse_db(tx_ref, pa_out, align_gain=True)
        aclr = RFMetrics.aclr_dbc(
            pa_out,
            fs_hz=fs_hz,
            bw_main_hz=bw_main_hz,
            adj_offset_hz=adj_offset_hz,
            adj_bw_hz=adj_bw_hz,
        )
        return {
            "nmse_db": nmse,
            "td_evm_pct": float(100.0 * (10.0 ** (nmse / 20.0))),
            **aclr,
        }
