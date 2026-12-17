# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""Autonomous RF impairment detector and adaptive self-healing DPD controller."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from .dpd import DVRDPD
from .metrics import RFMetrics


@dataclass(frozen=True)
class ImpairmentReport:
    """Diagnostic telemetry from one coupler feedback observation window."""

    nmse_db: float
    td_evm_pct: float
    aclr_lower_dbc: float
    aclr_upper_dbc: float
    aclr_worst_dbc: float
    gain_compression_db: float
    iq_image_leakage_db: float
    degraded: bool
    severity: str
    trigger_reason: str
    observation_samples: int
    observation_window_us: float
    detection_compute_us: float


class AdaptiveRFController:
    """Closed-loop RF health monitor and runtime DPD adaptation controller.

    Separates and explicitly reports all timing components (never conflating
    host adaptation compute with FPGA streaming latency!):
      1. `observation_window_us`: physical coupler capture time `N_obs / f_s`.
      2. `detection_compute_us`: host / Cortex-A53 impairment classification time.
      3. `calibration_solve_us`: 52x52 damped Cholesky ILA DPD update time.
    """

    def __init__(
        self,
        *,
        aclr_threshold_dbc: float = -37.0,
        nmse_threshold_db: float = -27.0,
        sample_rate_hz: float = 983.04e6,
    ) -> None:
        self.aclr_threshold_dbc = float(aclr_threshold_dbc)
        self.nmse_threshold_db = float(nmse_threshold_db)
        self.sample_rate_hz = float(sample_rate_hz)

    def observe(
        self,
        x_ref: np.ndarray,
        y_pa: np.ndarray,
        *,
        x_dpd_in: Optional[np.ndarray] = None,
    ) -> ImpairmentReport:
        """Inspect coupler feedback `(x_ref, y_pa)` and classify RF health."""
        t0 = time.perf_counter()
        x = np.asarray(x_ref, dtype=np.complex128).reshape(-1)
        y = np.asarray(y_pa, dtype=np.complex128).reshape(-1)
        n_obs = len(x)

        nmse = RFMetrics.nmse_db(x, y, align_gain=True)
        aclr = RFMetrics.aclr_dbc(y, fs_hz=self.sample_rate_hz)

        # Estimate peak-to-small-signal gain compression (top 5% vs middle 30-50% envelope)
        mag_x = np.abs(x)
        mag_y = np.abs(y)
        mid_mask = (mag_x >= np.quantile(mag_x, 0.30)) & (mag_x <= np.quantile(mag_x, 0.55))
        pk_mask = mag_x >= np.quantile(mag_x, 0.96)
        g_mid = float(np.median(mag_y[mid_mask] / np.maximum(mag_x[mid_mask], 1e-9)))
        g_pk = float(np.median(mag_y[pk_mask] / np.maximum(mag_x[pk_mask], 1e-9)))
        comp_db = float(20.0 * np.log10(max(g_pk, 1e-12) / max(g_mid, 1e-12)))

        # Estimate conjugate I/Q image correlation against x*
        g_lin = complex(np.vdot(x, y) / max(float(np.vdot(x, x).real), 1e-30))
        resid = y - g_lin * x
        g_conj = complex(np.vdot(np.conj(x), resid) / max(float(np.vdot(x, x).real), 1e-30))
        iq_leak_db = float(20.0 * np.log10(max(abs(g_conj), 1e-15) / max(abs(g_lin), 1e-15)))
        del x_dpd_in

        reasons: list[str] = []
        if aclr["aclr_worst_dbc"] > self.aclr_threshold_dbc:
            reasons.append(
                f"ACLR={aclr['aclr_worst_dbc']:.2f} dBc > {self.aclr_threshold_dbc:.1f} dBc"
            )
        if nmse > self.nmse_threshold_db:
            reasons.append(f"NMSE={nmse:.2f} dB > {self.nmse_threshold_db:.1f} dB")

        degraded = len(reasons) > 0
        if not degraded:
            severity = "healthy"
            reason_str = "within_mask"
        elif aclr["aclr_worst_dbc"] > -28.0 or nmse > -19.0:
            severity = "critical_compression_or_drift"
            reason_str = "; ".join(reasons)
        else:
            severity = "moderate_drift"
            reason_str = "; ".join(reasons)

        det_us = (time.perf_counter() - t0) * 1e6
        obs_us = (float(n_obs) / self.sample_rate_hz) * 1e6

        return ImpairmentReport(
            nmse_db=nmse,
            td_evm_pct=float(100.0 * (10.0 ** (nmse / 20.0))),
            aclr_lower_dbc=aclr["aclr_lower_dbc"],
            aclr_upper_dbc=aclr["aclr_upper_dbc"],
            aclr_worst_dbc=aclr["aclr_worst_dbc"],
            gain_compression_db=comp_db,
            iq_image_leakage_db=iq_leak_db,
            degraded=degraded,
            severity=severity,
            trigger_reason=reason_str,
            observation_samples=n_obs,
            observation_window_us=obs_us,
            detection_compute_us=det_us,
        )

    def update(
        self,
        dpd: DVRDPD,
        x_in: np.ndarray,
        y_pa: np.ndarray,
        *,
        pa_callable: Optional[object] = None,
        num_ila_iters: int = 2,
        ridge_lambda: float = 1e-5,
    ) -> dict[str, Any]:
        """Re-solve 52-tap DVR+I/Q DPD coefficients and return timing telemetry."""
        t0 = time.perf_counter()
        dpd.fit_ila(
            x_in,
            y_pa,
            pa_callable=pa_callable,
            num_ila_iters=num_ila_iters,
            ridge_lambda=ridge_lambda,
        )
        solve_us = (time.perf_counter() - t0) * 1e6
        w_re, w_im = dpd.quantized_weights_q213()
        return {
            "updated": True,
            "calibration_solve_us": solve_us,
            "num_complex_taps": dpd.num_complex_taps,
            "weight_bytes_q213": int(w_re.nbytes + w_im.nbytes),
            "max_abs_weight_q213": int(
                max(np.max(np.abs(w_re.astype(np.int32))), np.max(np.abs(w_im.astype(np.int32))))
            ),
        }
