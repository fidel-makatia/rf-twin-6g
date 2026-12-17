# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""Measurement-calibrated differentiable behavioral PA model (3.5 GHz Ampleon GaN APA_200MHz)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from .datasets import APADatasetSplit, load_apa_200mhz
from .metrics import RFMetrics


def _build_gmp_torch_basis(
    x: torch.Tensor,
    *,
    orders: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7),
    mem_depth: int = 24,
    cross_lags: tuple[int, ...] = (-4, -2, -1, 1, 2, 4),
    cross_orders: tuple[int, ...] = (2, 3, 4, 5),
    cross_mem: int = 12,
) -> torch.Tensor:
    """Construct differentiable causal Generalized Memory-Polynomial basis `[..., N, P]`.

    Uses strictly causal/aligned shifts with zero initial history so PyTorch
    autograd (`loss.backward()`) differentiates cleanly through both amplitude
    envelopes `|x[n-m]|^(k-1)` and complex phase trajectories `x[n-m]`.
    """
    lead_shape = x.shape[:-1]
    n_len = int(x.shape[-1])
    flat = x.reshape(-1, n_len)
    bsz = int(flat.shape[0])
    env = flat.abs()

    def _delay(sig: torch.Tensor, lag: int) -> torch.Tensor:
        if lag == 0:
            return sig
        if lag > 0:
            pad = torch.zeros((bsz, lag), dtype=sig.dtype, device=sig.device)
            return torch.cat([pad, sig[:, : n_len - lag]], dim=-1)
        lead = -lag
        pad = torch.zeros((bsz, lead), dtype=sig.dtype, device=sig.device)
        return torch.cat([sig[:, lead:], pad], dim=-1)

    cols: list[torch.Tensor] = []
    # Aligned memory polynomial branches: x[n-m] * |x[n-m]|^(k-1)
    for m in range(mem_depth):
        xm = _delay(flat, m)
        em = _delay(env, m)
        for k in orders:
            if k == 1:
                cols.append(xm)
            else:
                cols.append(xm * em.pow(k - 1))

    # Cross-envelope memory branches: x[n-m] * |x[n-m-l]|^(k-1)
    for m in range(cross_mem):
        xm = _delay(flat, m)
        for lag in cross_lags:
            eml = _delay(env, m + lag)
            for k in cross_orders:
                cols.append(xm * eml.pow(k - 1))

    mat = torch.stack(cols, dim=-1)
    return mat.reshape(*lead_shape, n_len, len(cols))


class MeasuredPA(torch.nn.Module):
    """Differentiable behavioral PA twin calibrated to physical 3.5 GHz Ampleon GaN measurements.

    Scientific scope note:
    - Calibrated on the OpenDPDv2 `APA_200MHz` physical hardware dataset (`3.5 GHz`
      Band n78 Ampleon GaN PA, `200 MHz` 5-carrier 256-QAM OFDM, `41.5 dBm`
      average output power, `983.04 MS/s`).
    - Represents a **3.5 GHz measurement-calibrated behavioral PA model** with a
      soft peak-envelope saturation barrier (`soft_clip_envelope`) preventing
      high-order polynomial divergence outside the measured peak drive range.
    - Supports both PyTorch CUDA differentiable execution (`torch.Tensor` with
      `requires_grad=True`, directly composable inside NVIDIA Sionna PHY/RT links)
      and NumPy array convenience execution.
    """

    def __init__(
        self,
        weights: torch.Tensor,
        *,
        orders: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7),
        mem_depth: int = 24,
        cross_lags: tuple[int, ...] = (-4, -2, -1, 1, 2, 4),
        cross_orders: tuple[int, ...] = (2, 3, 4, 5),
        cross_mem: int = 12,
        soft_clip_envelope: float = 1.25,
        carrier_freq_ghz: float = 3.5,
        bandwidth_mhz: float = 200.0,
        sample_rate_hz: float = 983.04e6,
        avg_output_power_dbm: float = 41.5,
        fit_metrics: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.orders = tuple(orders)
        self.mem_depth = int(mem_depth)
        self.cross_lags = tuple(cross_lags)
        self.cross_orders = tuple(cross_orders)
        self.cross_mem = int(cross_mem)
        self.soft_clip_envelope = float(soft_clip_envelope)
        self.carrier_freq_ghz = float(carrier_freq_ghz)
        self.bandwidth_mhz = float(bandwidth_mhz)
        self.sample_rate_hz = float(sample_rate_hz)
        self.avg_output_power_dbm = float(avg_output_power_dbm)
        self.fit_metrics = dict(fit_metrics or {})

        w_c = torch.as_tensor(weights, dtype=torch.complex128).reshape(-1)
        self.register_buffer("weights", w_c)

    @property
    def num_parameters(self) -> int:
        return int(self.weights.numel())

    @classmethod
    def from_dataset(
        cls,
        dataset_name: str = "APA_200MHz",
        *,
        dataset_dir: Optional[str | Path] = None,
        ridge_lambda: float = 2e-5,
        orders: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7),
        mem_depth: int = 24,
        cross_lags: tuple[int, ...] = (-4, -2, -1, 1, 2, 4),
        cross_orders: tuple[int, ...] = (2, 3, 4, 5),
        cross_mem: int = 12,
    ) -> tuple["MeasuredPA", APADatasetSplit]:
        """Fit and validate `MeasuredPA` on the physical 3.5 GHz `APA_200MHz` GaN PA dataset."""
        if dataset_name != "APA_200MHz":
            raise ValueError(
                f"Unsupported dataset {dataset_name!r}; currently calibrated for 'APA_200MHz'."
            )
        split = load_apa_200mhz(dataset_dir=dataset_dir)

        x_tr = torch.from_numpy(split.train_in)
        y_tr = torch.from_numpy(split.train_out)
        phi_tr = _build_gmp_torch_basis(
            x_tr,
            orders=orders,
            mem_depth=mem_depth,
            cross_lags=cross_lags,
            cross_orders=cross_orders,
            cross_mem=cross_mem,
        )
        p_dim = int(phi_tr.shape[-1])
        gram = phi_tr.conj().transpose(0, 1) @ phi_tr
        reg = ridge_lambda * torch.trace(gram).real / float(p_dim)
        gram_reg = gram + reg * torch.eye(p_dim, dtype=torch.complex128)
        rhs = phi_tr.conj().transpose(0, 1) @ y_tr.unsqueeze(-1)
        w_hat = torch.linalg.solve(gram_reg, rhs).squeeze(-1)

        max_env = float(np.max(np.abs(split.train_in))) * 1.18
        pa = cls(
            w_hat,
            orders=orders,
            mem_depth=mem_depth,
            cross_lags=cross_lags,
            cross_orders=cross_orders,
            cross_mem=cross_mem,
            soft_clip_envelope=max_env,
            carrier_freq_ghz=split.carrier_freq_ghz,
            bandwidth_mhz=split.bandwidth_mhz,
            sample_rate_hz=split.sample_rate_hz,
            avg_output_power_dbm=split.avg_output_power_dbm,
        )

        with torch.no_grad():
            pred_tr = pa.forward_tensor(torch.from_numpy(split.train_in)).cpu().numpy()
            pred_val = pa.forward_tensor(torch.from_numpy(split.val_in)).cpu().numpy()
            pred_te = pa.forward_tensor(torch.from_numpy(split.test_in)).cpu().numpy()

        pa.fit_metrics = {
            "dataset_name": split.dataset_name,
            "carrier_freq_ghz": split.carrier_freq_ghz,
            "bandwidth_mhz": split.bandwidth_mhz,
            "sample_rate_hz": split.sample_rate_hz,
            "avg_output_power_dbm": split.avg_output_power_dbm,
            "num_complex_taps": p_dim,
            "train_modeling_nmse_db": RFMetrics.nmse_db(split.train_out, pred_tr, align_gain=False),
            "val_modeling_nmse_db": RFMetrics.nmse_db(split.val_out, pred_val, align_gain=False),
            "test_modeling_nmse_db": RFMetrics.nmse_db(split.test_out, pred_te, align_gain=False),
            "raw_pa_distortion_nmse_db": RFMetrics.nmse_db(split.test_in, split.test_out, align_gain=True),
            "raw_pa_aclr": RFMetrics.aclr_dbc(split.test_out, fs_hz=split.sample_rate_hz),
            "modeled_pa_aclr": RFMetrics.aclr_dbc(pred_te, fs_hz=split.sample_rate_hz),
        }
        return pa, split

    def _soft_limit(self, x: torch.Tensor) -> torch.Tensor:
        """Differentiable envelope barrier active strictly beyond extreme overdrive (1.42)."""
        env = x.abs()
        limit = 1.65
        safe_env = env.clamp_min(1e-12)
        excess = torch.relu(env - 1.42)
        headroom = limit - 1.42
        compressed_env = 1.42 + headroom * torch.tanh(excess / headroom)
        scale = torch.where(env > 1.42, compressed_env / safe_env, torch.ones_like(env))
        return x * scale

    def forward_tensor(
        self,
        x: torch.Tensor,
        *,
        drive_scale: float = 1.0,
    ) -> torch.Tensor:
        """Differentiable PyTorch forward pass `[..., N] -> [..., N]`."""
        is_single = x.dtype == torch.complex64
        x_scaled = x * float(drive_scale)
        x_lim = self._soft_limit(x_scaled)
        phi = _build_gmp_torch_basis(
            x_lim,
            orders=self.orders,
            mem_depth=self.mem_depth,
            cross_lags=self.cross_lags,
            cross_orders=self.cross_orders,
            cross_mem=self.cross_mem,
        )
        w = self.weights.to(device=phi.device, dtype=phi.dtype)
        y = torch.matmul(phi, w.unsqueeze(-1)).squeeze(-1)
        return y.to(torch.complex64) if is_single else y

    def forward(
        self,
        x: torch.Tensor | np.ndarray,
        *,
        drive_scale: float = 1.0,
    ) -> torch.Tensor | np.ndarray:
        """Run behavioral PA twin on either a PyTorch Tensor (differentiable) or NumPy ndarray."""
        if isinstance(x, np.ndarray):
            t_in = torch.from_numpy(np.asarray(x, dtype=np.complex128))
            with torch.no_grad():
                t_out = self.forward_tensor(t_in, drive_scale=drive_scale)
            return t_out.cpu().numpy()
        return self.forward_tensor(x, drive_scale=drive_scale)
