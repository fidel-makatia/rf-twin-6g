# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""Differentiable RF transceiver hardware impairments: IQImbalance, PhaseNoise, and ThermalDriftPA."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch

from .pa import MeasuredPA


class IQImbalance(torch.nn.Module):
    r"""Differentiable frequency-flat or 2-tap modulator I/Q amplitude and phase mismatch.

    Models physical quadrature upconverter imbalance:
    :math:`y[n] = \alpha x[n] + \beta x^*[n]`
    where :math:`\alpha = \frac{1}{2}(1 + g e^{j\phi})` and
    :math:`\beta = \frac{1}{2}(1 - g e^{-j\phi})`, with amplitude mismatch
    `gain_imbalance_db` (:math:`20 \log_{10} g`) and quadrature phase error
    `phase_imbalance_deg` (:math:`\phi`). An image rejection ratio (IRR) of
    ~25--30 dB corresponds to `0.35 dB` gain / `2.5 deg` phase imbalance.
    """

    def __init__(
        self,
        gain_imbalance_db: float = 0.35,
        phase_imbalance_deg: float = 2.5,
    ) -> None:
        super().__init__()
        self.gain_imbalance_db = float(gain_imbalance_db)
        self.phase_imbalance_deg = float(phase_imbalance_deg)

    def coefficients(self) -> tuple[complex, complex]:
        g = 10.0 ** (self.gain_imbalance_db / 20.0)
        phi = math.radians(self.phase_imbalance_deg)
        alpha = 0.5 * (1.0 + g * complex(math.cos(phi), math.sin(phi)))
        beta = 0.5 * (1.0 - g * complex(math.cos(-phi), math.sin(-phi)))
        return alpha, beta

    def image_rejection_db(self) -> float:
        alpha, beta = self.coefficients()
        return float(20.0 * math.log10(max(abs(alpha), 1e-15) / max(abs(beta), 1e-15)))

    def forward(self, x: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
        alpha, beta = self.coefficients()
        if isinstance(x, np.ndarray):
            arr = np.asarray(x, dtype=np.complex128)
            return alpha * arr + beta * np.conj(arr)
        a_t = torch.tensor(alpha, dtype=x.dtype, device=x.device)
        b_t = torch.tensor(beta, dtype=x.dtype, device=x.device)
        return a_t * x + b_t * torch.conj(x)


class PhaseNoise(torch.nn.Module):
    r"""Differentiable Wiener + flicker-corner local-oscillator phase noise impairment.

    Synthesizes realistic PLL / free-running VCO phase noise :math:`e^{j \theta[n]}`
    parameterized by single-sideband phase noise `pn_dbc_hz` (dBc/Hz) at offset
    `offset_hz` (e.g. `-95 dBc/Hz` at `100 kHz` offset) and sampling rate `fs_hz`.
    """

    def __init__(
        self,
        pn_dbc_hz: float = -95.0,
        *,
        offset_hz: float = 100e3,
        fs_hz: float = 983.04e6,
        pll_bw_hz: float = 200e3,
        seed: int = 2026,
    ) -> None:
        super().__init__()
        self.pn_dbc_hz = float(pn_dbc_hz)
        self.offset_hz = float(offset_hz)
        self.fs_hz = float(fs_hz)
        self.pll_bw_hz = float(pll_bw_hz)
        self.seed = int(seed)

    def rms_jitter_deg(self) -> float:
        # Integrated 1-pole PLL + 1/f^2 phase variance approximation
        l_f = 10.0 ** (self.pn_dbc_hz / 10.0)
        var_rad2 = 4.0 * (math.pi**2) * (self.offset_hz**2) * l_f / max(
            2.0 * math.pi * self.pll_bw_hz,
            1.0,
        )
        return float(math.degrees(math.sqrt(max(var_rad2, 0.0))))

    def sample_phase_trajectory(self, length: int, *, seed_offset: int = 0) -> np.ndarray:
        rng = np.random.default_rng(self.seed + int(seed_offset))
        l_f = 10.0 ** (self.pn_dbc_hz / 10.0)
        # Step variance of discrete Wiener increment filtered by 1st-order PLL loop
        sigma_step = 2.0 * math.pi * self.offset_hz * math.sqrt(2.0 * l_f / self.fs_hz)
        pole = math.exp(-2.0 * math.pi * self.pll_bw_hz / self.fs_hz)
        inc = rng.normal(0.0, sigma_step, size=int(length))
        theta = np.zeros(int(length), dtype=np.float64)
        acc = 0.0
        for idx in range(int(length)):
            acc = pole * acc + inc[idx]
            theta[idx] = acc
        return theta

    def forward(
        self,
        x: torch.Tensor | np.ndarray,
        *,
        seed_offset: int = 0,
    ) -> torch.Tensor | np.ndarray:
        n_len = int(x.shape[-1])
        theta = self.sample_phase_trajectory(n_len, seed_offset=seed_offset)
        phasor = np.exp(1j * theta)
        if isinstance(x, np.ndarray):
            return np.asarray(x, dtype=np.complex128) * phasor
        p_t = torch.from_numpy(phasor).to(device=x.device, dtype=x.dtype)
        return x * p_t


class ThermalDriftPA(torch.nn.Module):
    r"""Time-varying GaN PA wrapper modeling die self-heating, compression drift, and I/Q mismatch.

    Models junction temperature elevation :math:`\Delta T = T_{\mathrm{junction}} - 25^\circ\mathrm{C}`
    and input drive compression backoff changes on top of a physical `MeasuredPA`:

    - Small-signal GaN transconductance droop (`-0.018 dB/degC`) and AM/PM thermal
      phase rotation (`+0.085 deg/degC`).
    - Knee-voltage / saturation threshold compression shift (`compression_drive_db`)
      increasing odd-order and piecewise kink distortion as the PA is driven into
      deep AB/saturation or experiences VSWR / supply sag.
    - Optional pre-PA quadrature modulator `IQImbalance` and `PhaseNoise`.
    """

    def __init__(
        self,
        base_pa: MeasuredPA,
        *,
        temp_c: float = 25.0,
        compression_drive_db: float = 0.0,
        iq_imbalance: Optional[IQImbalance] = None,
        phase_noise: Optional[PhaseNoise] = None,
    ) -> None:
        super().__init__()
        self.base_pa = base_pa
        self.temp_c = float(temp_c)
        self.compression_drive_db = float(compression_drive_db)
        self.iq_imbalance = iq_imbalance
        self.phase_noise = phase_noise

    def set_operating_point(
        self,
        *,
        temp_c: float,
        compression_drive_db: float,
        gain_imbalance_db: Optional[float] = None,
        phase_imbalance_deg: Optional[float] = None,
    ) -> None:
        self.temp_c = float(temp_c)
        self.compression_drive_db = float(compression_drive_db)
        if (
            gain_imbalance_db is not None
            or phase_imbalance_deg is not None
        ):
            g_db = (
                0.0
                if gain_imbalance_db is None
                else float(gain_imbalance_db)
            )
            p_deg = (
                0.0
                if phase_imbalance_deg is None
                else float(phase_imbalance_deg)
            )
            self.iq_imbalance = IQImbalance(g_db, p_deg)

    def forward(
        self,
        x: torch.Tensor | np.ndarray,
        *,
        seed_offset: int = 0,
    ) -> torch.Tensor | np.ndarray:
        delta_t = self.temp_c - 25.0
        drive_lin = 10.0 ** (self.compression_drive_db / 20.0)
        # Thermal knee droop increases effective normalized compression by 0.25% per degC
        thermal_comp = 1.0 + max(0.0, delta_t) * 0.0025
        eff_drive = drive_lin * thermal_comp

        pa_y = self.base_pa(x, drive_scale=eff_drive)

        # Post-PA small-signal gain droop (-0.018 dB/C) & AM/PM drift (+0.085 deg/C) + memory tilt
        droop_lin = (10.0 ** ((-0.018 * delta_t) / 20.0)) / max(thermal_comp, 1e-6)
        phi_rad = math.radians(0.085 * delta_t)
        rot = droop_lin * complex(math.cos(phi_rad), math.sin(phi_rad))

        # Thermal trapping memory term (1-sample delayed dispersive tail scaled by delta_t)
        trap_alpha = 0.0006 * delta_t * complex(0.8, -0.6)
        if isinstance(pa_y, np.ndarray):
            delayed = np.concatenate([np.zeros(1, dtype=np.complex128), pa_y[:-1]])
            out = rot * (pa_y + trap_alpha * delayed)
        else:
            rot_t = torch.tensor(rot, dtype=pa_y.dtype, device=pa_y.device)
            trap_t = torch.tensor(trap_alpha, dtype=pa_y.dtype, device=pa_y.device)
            pad = torch.zeros((*pa_y.shape[:-1], 1), dtype=pa_y.dtype, device=pa_y.device)
            delayed_t = torch.cat([pad, pa_y[..., :-1]], dim=-1)
            out = rot_t * (pa_y + trap_t * delayed_t)

        if self.iq_imbalance is not None:
            # Conjugate I/Q image mixing scaled to PA output envelope
            _, beta = self.iq_imbalance.coefficients()
            if isinstance(out, np.ndarray):
                out = out + beta * np.conj(out)
            else:
                b_t = torch.tensor(beta, dtype=out.dtype, device=out.device)
                out = out + b_t * torch.conj(out)
        if self.phase_noise is not None:
            out = self.phase_noise(out, seed_offset=seed_offset)
        return out
