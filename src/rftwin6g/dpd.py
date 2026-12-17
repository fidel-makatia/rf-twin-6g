# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""Open-literature Digital Predistortion models: DVRDPD (Zhu TMTT 2015), GMPDPD, and NeuralDPD.

Dissertation IP Protection Note:
All predistorters in `rftwin6g` strictly implement published, open-literature
behavioral & neural DPD formulations:
  1. `DVRDPD`: Decomposed Vector Rotation piecewise-linear behavioral DPD
     (A. Zhu, "Decomposed Vector Rotation-Based Behavioral Modeling for Digital
     Predistortion of RF Power Amplifiers," IEEE Trans. Microwave Theory Techn.,
     vol. 63, no. 2, pp. 737-744, Feb. 2015) augmented with a 1-tap conjugate
     widely-linear branch for joint PA nonlinearity + modulator I/Q imbalance
     mitigation (`52` complex taps = `52 x 4 + 8 = 216` multipliers in hardware).
  2. `GMPDPD`: Generalized Memory Polynomial DPD (D. R. Morgan et al., IEEE
     Trans. Signal Process., vol. 54, no. 10, pp. 3852-3860, Oct. 2006).
  3. `NeuralDPD`: Real-Valued Time-Delay Neural Network (`RVTDNN` / `MLP`) DPD
     (M. Rawat et al., IEEE Trans. Microw. Theory Techn., 2010; OpenDPD baseline).
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch

from .pa import _build_gmp_torch_basis

Q213_ONE = 8192
Q213_MIN = -32768
Q213_MAX = 32767

# 8 fixed piecewise radial thresholds beta_k in Q2.13 (0.125 .. 1.000 in steps of 0.125)
DVR_THRESHOLDS_FLOAT: tuple[float, ...] = (
    0.125,
    0.250,
    0.375,
    0.500,
    0.625,
    0.750,
    0.875,
    1.000,
)
DVR_THRESHOLDS_Q213: tuple[int, ...] = tuple(
    int(round(th * Q213_ONE)) for th in DVR_THRESHOLDS_FLOAT
)


def quantize_q213(values: np.ndarray) -> np.ndarray:
    """Quantize real or complex array to signed 16-bit Q2.13 integer range `[-32768, 32767]`."""
    arr = np.asarray(values)
    if np.iscomplexobj(arr):
        re = np.clip(np.round(arr.real * Q213_ONE), Q213_MIN, Q213_MAX).astype(np.int16)
        im = np.clip(np.round(arr.imag * Q213_ONE), Q213_MIN, Q213_MAX).astype(np.int16)
        return re, im
    return np.clip(np.round(arr * Q213_ONE), Q213_MIN, Q213_MAX).astype(np.int16)


def _approx_abs_q213_int(xr_s16: np.ndarray, xi_s16: np.ndarray) -> np.ndarray:
    """Hardware-exact division-free 2-segment alpha-max-plus-beta-min envelope `|x|` in Q2.13.

    Uses shift-add constants (`max_val`, `min_val`) with max error < 0.95%:
      cand0 = max_val + (min_val >> 2)
      cand1 = max_val - (max_val >> 4) + (min_val >> 1)
      |x|   = max(cand0, cand1)
    Zero multipliers, zero square-roots, zero CORDIC iterations -> 1 register stage in RTL!
    """
    ax = np.abs(xr_s16.astype(np.int32))
    ay = np.abs(xi_s16.astype(np.int32))
    mx = np.maximum(ax, ay)
    mn = np.minimum(ax, ay)
    cand0 = mx + (mn >> 2)
    cand1 = mx - (mx >> 4) + (mn >> 1)
    env = np.maximum(cand0, cand1)
    return np.clip(env, Q213_MIN, Q213_MAX).astype(np.int16)


# 6 piecewise squared-envelope thresholds beta_k^2 in [0, 1] (zero LUT staircase!)
DVR_R2_THRESHOLDS_FLOAT: tuple[float, ...] = (
    0.03125,
    0.09375,
    0.18750,
    0.31250,
    0.46875,
    0.65625,
)
DVR_R2_THRESHOLDS_Q213: tuple[int, ...] = tuple(
    int(round(th * Q213_ONE)) for th in DVR_R2_THRESHOLDS_FLOAT
)

# Sparse multi-scale memory tap delays spanning 24 samples (~24.4 ns at 983.04 MS/s)
DVR_LINEAR_TAPS: tuple[int, ...] = (0, 1, 2, 3, 4, 6, 9, 12, 16, 20, 24)
DVR_ALIGNED_TAPS: tuple[int, ...] = (0, 1, 3, 7, 15)
DVR_ALIGNED_THRESH_IDX: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
DVR_CONJ_HINGE_THRESH_IDX: tuple[int, ...] = (0, 2, 4)
DVR_CROSS_PAIRS: tuple[tuple[int, int, int], ...] = (
    # Symmetric lead/lag envelope cross-memory pairs (sig_delay, env_delay, thresh_idx)
    (0, 1, 0),
    (0, 1, 2),
    (1, 0, 0),
    (1, 0, 2),
    (1, 4, 1),
    (4, 1, 1),
)


def build_dvr52_basis_float(x: np.ndarray) -> np.ndarray:
    """Build 52-tap floating-point Widely-Linear DVR basis `[N, 52]` (Zhu TMTT 2015 + WL-DPD).

    52 complex basis functions ordered identically to the Simulink/FPGA datapath:
      - Taps  0..10 (11 taps): Multi-scale Linear FIR memory `x[n-m]`,
                               `m in (0, 1, 2, 3, 4, 6, 9, 12, 16, 20, 24)`
      - Taps 11..12 ( 2 taps): Linear conjugate I/Q branch `x*[n]`, `x*[n-1]`
      - Taps 13..15 ( 3 taps): Nonlinear conjugate DVR branch `max(|x[n]|^2 - gamma_k, 0) * x*[n]`
                               (`k in (0, 2, 4)` — cancels pre-PA modulator I/Q + PA cross-products!)
      - Taps 16..45 (30 taps): Multi-scale Aligned piecewise DVR basis
                               `max(|x[n-m]|^2 - gamma_k, 0) * x[n-m]`,
                               `m in (0, 1, 3, 7, 15)`, `k = 0..5` (`5 x 6 = 30` taps)
      - Taps 46..51 ( 6 taps): Symmetric lead/lag Cross DVR basis
                               `max(|x[n-me]|^2 - gamma_k, 0) * x[n-mx]`
    Total = `11 + 2 + 3 + 30 + 6 = 52` complex basis taps (`39` piecewise hinges)!
    """
    sig = np.asarray(x, dtype=np.complex128).reshape(-1)
    r2 = sig.real * sig.real + sig.imag * sig.imag

    def _dly(arr: np.ndarray, m: int) -> np.ndarray:
        if m == 0:
            return arr
        out = np.zeros_like(arr)
        out[m:] = arr[:-m]
        return out

    x_d = {m: _dly(sig, m) for m in range(25)}
    e_d = {m: _dly(r2, m) for m in range(25)}
    x0_conj = np.conj(x_d[0])

    cols: list[np.ndarray] = []
    for m in DVR_LINEAR_TAPS:
        cols.append(x_d[m])
    cols.append(x0_conj)
    cols.append(np.conj(x_d[1]))
    for k_idx in DVR_CONJ_HINGE_THRESH_IDX:
        th = DVR_R2_THRESHOLDS_FLOAT[k_idx]
        cols.append(np.maximum(e_d[0] - th, 0.0) * x0_conj)
    for m in DVR_ALIGNED_TAPS:
        for k_idx in DVR_ALIGNED_THRESH_IDX:
            th = DVR_R2_THRESHOLDS_FLOAT[k_idx]
            cols.append(np.maximum(e_d[m] - th, 0.0) * x_d[m])
    for mx_lag, me_lag, k_idx in DVR_CROSS_PAIRS:
        th = DVR_R2_THRESHOLDS_FLOAT[k_idx]
        cols.append(np.maximum(e_d[me_lag] - th, 0.0) * x_d[mx_lag])

    assert len(cols) == 52
    return np.column_stack(cols)


def _isotropic_r2_q213(xr_s16: np.ndarray, xi_s16: np.ndarray) -> np.ndarray:
    """Exact isotropic squared envelope `(|I|^2 + |Q|^2) >> 13` in Q2.13 using 2 DSP48E2s."""
    r2 = (xr_s16.astype(np.int64) ** 2 + xi_s16.astype(np.int64) ** 2) >> 13
    return np.clip(r2, 0, Q213_MAX).astype(np.int16)


def build_dvr52_basis_q213(
    xr_s16: np.ndarray,
    xi_s16: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Hardware bit-exact Q2.13 52-tap Widely-Linear DVR basis `(phi_re_s16, phi_im_s16)`."""
    xr = np.asarray(xr_s16, dtype=np.int16).reshape(-1)
    xi = np.asarray(xi_s16, dtype=np.int16).reshape(-1)
    env = _isotropic_r2_q213(xr, xi)

    def _dly_i16(arr: np.ndarray, m: int) -> np.ndarray:
        if m == 0:
            return arr.copy()
        out = np.zeros_like(arr)
        out[m:] = arr[:-m]
        return out

    def _mul_q213(a_s16: np.ndarray, b_s16: np.ndarray) -> np.ndarray:
        prod = (a_s16.astype(np.int32) * b_s16.astype(np.int32)) >> 13
        return np.clip(prod, Q213_MIN, Q213_MAX).astype(np.int16)

    xr_d = {m: _dly_i16(xr, m) for m in range(25)}
    xi_d = {m: _dly_i16(xi, m) for m in range(25)}
    e_d = {m: _dly_i16(env, m) for m in range(25)}
    xi0_neg = np.clip(-xi_d[0].astype(np.int32), Q213_MIN, Q213_MAX).astype(np.int16)
    xi1_neg = np.clip(-xi_d[1].astype(np.int32), Q213_MIN, Q213_MAX).astype(np.int16)

    re_cols: list[np.ndarray] = []
    im_cols: list[np.ndarray] = []

    for m in DVR_LINEAR_TAPS:
        re_cols.append(xr_d[m])
        im_cols.append(xi_d[m])
    re_cols.append(xr_d[0])
    im_cols.append(xi0_neg)
    re_cols.append(xr_d[1])
    im_cols.append(xi1_neg)
    for k_idx in DVR_CONJ_HINGE_THRESH_IDX:
        th_q = DVR_R2_THRESHOLDS_Q213[k_idx]
        hk = np.maximum(e_d[0].astype(np.int32) - th_q, 0).astype(np.int16)
        re_cols.append(_mul_q213(hk, xr_d[0]))
        im_cols.append(_mul_q213(hk, xi0_neg))
    for m in DVR_ALIGNED_TAPS:
        for k_idx in DVR_ALIGNED_THRESH_IDX:
            th_q = DVR_R2_THRESHOLDS_Q213[k_idx]
            hk = np.maximum(e_d[m].astype(np.int32) - th_q, 0).astype(np.int16)
            re_cols.append(_mul_q213(hk, xr_d[m]))
            im_cols.append(_mul_q213(hk, xi_d[m]))
    for mx_lag, me_lag, k_idx in DVR_CROSS_PAIRS:
        th_q = DVR_R2_THRESHOLDS_Q213[k_idx]
        hk = np.maximum(e_d[me_lag].astype(np.int32) - th_q, 0).astype(np.int16)
        re_cols.append(_mul_q213(hk, xr_d[mx_lag]))
        im_cols.append(_mul_q213(hk, xi_d[mx_lag]))

    assert len(re_cols) == 52
    return np.column_stack(re_cols), np.column_stack(im_cols)


class DVRDPD(torch.nn.Module):
    """Open-literature 52-tap Decomposed Vector Rotation + Widely-Linear DPD (Zhu TMTT 2015).

    Supports:
      - Indirect Learning Architecture (ILA) closed-form Cholesky calibration (`fit_ila`)
        with damped iterative refinement (`num_ila_iters = 2`) and peak back-off
        safety clamping (`clip_limit`).
      - Both floating-point execution and bit-exact Q2.13 fixed-point execution
        matching the Simulink HDL Coder & AUP-ZU3 FPGA accelerator.
    """

    def __init__(
        self,
        weights: Optional[np.ndarray] = None,
        *,
        clip_limit: float = 1.18,
    ) -> None:
        super().__init__()
        if weights is None:
            w = np.zeros(52, dtype=np.complex128)
            w[0] = 1.0 + 0.0j
        else:
            w = np.asarray(weights, dtype=np.complex128).reshape(52).copy()
        self.weights = w
        self.clip_limit = float(clip_limit)

    @property
    def num_complex_taps(self) -> int:
        return 52

    def quantized_weights_q213(self) -> tuple[np.ndarray, np.ndarray]:
        """Return `(w_re_s16, w_im_s16)` clipped to signed Q2.13 `[-32768, 32767]`."""
        return quantize_q213(self.weights)

    def fit_ila(
        self,
        x_in: np.ndarray,
        y_pa: np.ndarray,
        *,
        pa_callable: Optional[object] = None,
        num_ila_iters: int = 2,
        ridge_lambda: float = 1e-5,
        damping: float = 0.75,
    ) -> "DVRDPD":
        """Identify DVR-52 DPD weights via damped Indirect Learning Architecture (Cholesky solve)."""
        x = np.asarray(x_in, dtype=np.complex128).reshape(-1)
        y = np.asarray(y_pa, dtype=np.complex128).reshape(-1)

        # Normalize PA output by small-signal complex linear gain G0 so u_norm ~ x
        g0 = complex(np.vdot(x, y) / max(float(np.vdot(x, x).real), 1e-30))
        if abs(g0) < 1e-12:
            raise ValueError("PA output has near-zero linear correlation with input.")

        # Iteration 1: post-inverse fit x ~ Phi(y / G0) w
        y_norm = y / g0
        phi_y = build_dvr52_basis_float(y_norm)
        gram = phi_y.conj().T @ phi_y
        reg = ridge_lambda * float(np.trace(gram).real) / 52.0
        w_new = np.linalg.solve(gram + reg * np.eye(52, dtype=np.complex128), phi_y.conj().T @ x)
        # Enforce Q2.13 dynamic-range bound (|Re(w)|, |Im(w)| <= 3.95) via higher ridge if needed
        if max(np.max(np.abs(w_new.real)), np.max(np.abs(w_new.imag))) > 3.85:
            reg_hi = max(reg * 25.0, 5e-4 * float(np.trace(gram).real) / 52.0)
            w_new = np.linalg.solve(
                gram + reg_hi * np.eye(52, dtype=np.complex128),
                phi_y.conj().T @ x,
            )
        self.weights = w_new

        # Optional Iteration 2+: closed-loop ILA refinement around actual predistorted operating trajectory
        if pa_callable is not None and num_ila_iters >= 2:
            for _ in range(1, int(num_ila_iters)):
                u_pred = self.forward_float(x)
                y_cl = np.asarray(pa_callable(u_pred), dtype=np.complex128).reshape(-1)
                y_cl_norm = y_cl / g0
                phi_cl = build_dvr52_basis_float(y_cl_norm)
                err = u_pred - self.forward_float(y_cl_norm, apply_clip=False)
                gram_cl = phi_cl.conj().T @ phi_cl
                reg_cl = max(ridge_lambda * 5.0, 2e-4) * float(np.trace(gram_cl).real) / 52.0
                dw = np.linalg.solve(
                    gram_cl + reg_cl * np.eye(52, dtype=np.complex128),
                    phi_cl.conj().T @ err,
                )
                cand = self.weights + float(damping) * dw
                if max(np.max(np.abs(cand.real)), np.max(np.abs(cand.imag))) <= 3.85:
                    self.weights = cand
        return self

    def forward_float(self, x: np.ndarray, *, apply_clip: bool = True) -> np.ndarray:
        phi = build_dvr52_basis_float(x)
        u = phi @ self.weights
        if apply_clip and self.clip_limit > 0.0:
            mag = np.abs(u)
            mask = mag > self.clip_limit
            if np.any(mask):
                u = u.copy()
                u[mask] = u[mask] * (self.clip_limit / mag[mask])
        return u

    def forward(self, x: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
        if isinstance(x, np.ndarray):
            return self.forward_float(x)
        arr = x.detach().cpu().numpy()
        out = self.forward_float(arr)
        return torch.from_numpy(out).to(device=x.device, dtype=x.dtype)


class GMPDPD(torch.nn.Module):
    """Open-literature Generalized Memory Polynomial DPD baseline (Morgan et al., IEEE TSP 2006)."""

    def __init__(
        self,
        *,
        orders: tuple[int, ...] = (1, 3, 5, 7),
        mem_depth: int = 16,
        cross_lags: tuple[int, ...] = (-2, -1, 1, 2),
        cross_orders: tuple[int, ...] = (3, 5),
        cross_mem: int = 6,
        clip_limit: float = 1.18,
    ) -> None:
        super().__init__()
        self.orders = tuple(orders)
        self.mem_depth = int(mem_depth)
        self.cross_lags = tuple(cross_lags)
        self.cross_orders = tuple(cross_orders)
        self.cross_mem = int(cross_mem)
        self.clip_limit = float(clip_limit)
        p_dim = len(self.orders) * self.mem_depth + len(self.cross_lags) * len(self.cross_orders) * self.cross_mem
        w = np.zeros(p_dim, dtype=np.complex128)
        w[0] = 1.0 + 0.0j
        self.weights = w

    def _basis(self, x: np.ndarray) -> np.ndarray:
        t_x = torch.from_numpy(np.asarray(x, dtype=np.complex128).reshape(-1))
        with torch.no_grad():
            phi = _build_gmp_torch_basis(
                t_x,
                orders=self.orders,
                mem_depth=self.mem_depth,
                cross_lags=self.cross_lags,
                cross_orders=self.cross_orders,
                cross_mem=self.cross_mem,
            )
        return phi.numpy()

    def fit_ila(
        self,
        x_in: np.ndarray,
        y_pa: np.ndarray,
        *,
        pa_callable: Optional[object] = None,
        num_ila_iters: int = 2,
        ridge_lambda: float = 2e-5,
        damping: float = 0.7,
    ) -> "GMPDPD":
        x = np.asarray(x_in, dtype=np.complex128).reshape(-1)
        y = np.asarray(y_pa, dtype=np.complex128).reshape(-1)
        g0 = complex(np.vdot(x, y) / max(float(np.vdot(x, x).real), 1e-30))
        y_norm = y / g0
        phi = self._basis(y_norm)
        p_dim = phi.shape[1]
        gram = phi.conj().T @ phi
        reg = ridge_lambda * float(np.trace(gram).real) / float(p_dim)
        self.weights = np.linalg.solve(gram + reg * np.eye(p_dim, dtype=np.complex128), phi.conj().T @ x)

        if pa_callable is not None and num_ila_iters >= 2:
            for _ in range(1, int(num_ila_iters)):
                u_pred = self.forward_float(x)
                y_cl = np.asarray(pa_callable(u_pred), dtype=np.complex128).reshape(-1)
                y_cl_norm = y_cl / g0
                phi_cl = self._basis(y_cl_norm)
                err = u_pred - (phi_cl @ self.weights)
                gram_cl = phi_cl.conj().T @ phi_cl
                reg_cl = max(ridge_lambda * 5.0, 2e-4) * float(np.trace(gram_cl).real) / float(p_dim)
                dw = np.linalg.solve(
                    gram_cl + reg_cl * np.eye(p_dim, dtype=np.complex128),
                    phi_cl.conj().T @ err,
                )
                self.weights = self.weights + float(damping) * dw
        return self

    def forward_float(self, x: np.ndarray) -> np.ndarray:
        u = self._basis(x) @ self.weights
        if self.clip_limit > 0.0:
            mag = np.abs(u)
            mask = mag > self.clip_limit
            if np.any(mask):
                u = u.copy()
                u[mask] = u[mask] * (self.clip_limit / mag[mask])
        return u

    def forward(self, x: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
        if isinstance(x, np.ndarray):
            return self.forward_float(x)
        out = self.forward_float(x.detach().cpu().numpy())
        return torch.from_numpy(out).to(device=x.device, dtype=x.dtype)


class NeuralDPD(torch.nn.Module):
    """Open-literature Real-Valued Time-Delay Neural Network (RVTDNN) DPD baseline.

    Maps causal sliding window `[I(n-m), Q(n-m), |x(n-m)|, |x(n-m)|^3]_{m=0}^{M-1}`
    through a residual 2-hidden-layer Tanh/GELU MLP (`input -> 48 -> 48 -> 2`)
    trained via PyTorch backpropagationeither offline (ILA) or end-to-end
    through differentiable `MeasuredPA` (Direct Learning Architecture, DLA).
    """

    def __init__(
        self,
        *,
        memory_taps: int = 16,
        hidden_dim: int = 64,
        clip_limit: float = 1.18,
        seed: int = 2026,
    ) -> None:
        super().__init__()
        self.memory_taps = int(memory_taps)
        self.hidden_dim = int(hidden_dim)
        self.clip_limit = float(clip_limit)
        in_dim = 4 * self.memory_taps

        gen = torch.Generator().manual_seed(int(seed))
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, self.hidden_dim),
            torch.nn.GELU(),
            torch.nn.Linear(self.hidden_dim, self.hidden_dim),
            torch.nn.GELU(),
            torch.nn.Linear(self.hidden_dim, 2),
        )
        with torch.no_grad():
            for mod in self.net:
                if isinstance(mod, torch.nn.Linear):
                    torch.nn.init.xavier_uniform_(mod.weight, gain=0.25, generator=gen)
                    mod.bias.zero_()
            # Start near identity residual `u = x + delta_nn(x)`
            last = self.net[-1]
            assert isinstance(last, torch.nn.Linear)
            last.weight.mul_(0.05)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        n_len = int(x.shape[-1])
        flat = x.reshape(-1, n_len)
        bsz = int(flat.shape[0])
        feats = []
        for m in range(self.memory_taps):
            if m == 0:
                xm = flat
            else:
                pad = torch.zeros((bsz, m), dtype=flat.dtype, device=flat.device)
                xm = torch.cat([pad, flat[:, : n_len - m]], dim=-1)
            env = xm.abs()
            feats.extend([xm.real, xm.imag, env, env.pow(3)])
        return torch.stack(feats, dim=-1).to(torch.float32)

    def forward_tensor(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        flat = x.reshape(-1, int(x.shape[-1]))
        feat = self._features(flat)
        delta = self.net(feat)
        u = flat + torch.complex(
            delta[..., 0].to(flat.real.dtype),
            delta[..., 1].to(flat.real.dtype),
        )
        if self.clip_limit > 0.0:
            mag = u.abs().clamp_min(1e-12)
            scale = torch.where(
                mag > self.clip_limit,
                self.clip_limit / mag,
                torch.ones_like(mag),
            )
            u = u * scale
        return u.reshape(orig_shape)

    def fit_dla(
        self,
        x_train: np.ndarray,
        pa_model: MeasuredPA,
        *,
        epochs: int = 120,
        batch_len: int = 4096,
        lr: float = 3e-3,
        device: str = "cpu",
    ) -> "NeuralDPD":
        """Train NeuralDPD end-to-end by backpropagating directly through differentiable `MeasuredPA`!"""
        dev = torch.device(device)
        self.to(dev)
        pa_dev = pa_model.to(dev)

        x_np = np.asarray(x_train, dtype=np.complex128).reshape(-1)
        with torch.no_grad():
            y0 = pa_dev.forward_tensor(torch.from_numpy(x_np).to(dev)).cpu().numpy()
        g0 = complex(np.vdot(x_np, y0) / max(float(np.vdot(x_np, x_np).real), 1e-30))
        target_np = g0 * x_np

        x_t = torch.from_numpy(x_np).to(device=dev, dtype=torch.complex128)
        tgt_t = torch.from_numpy(target_np).to(device=dev, dtype=torch.complex128)

        opt = torch.optim.Adam(self.parameters(), lr=float(lr))
        n_total = int(x_t.shape[0])
        self.train()
        for _ in range(int(epochs)):
            for start in range(0, n_total, int(batch_len)):
                end = min(n_total, start + int(batch_len))
                xb = x_t[start:end]
                tb = tgt_t[start:end]
                ub = self.forward_tensor(xb)
                yb = pa_dev.forward_tensor(ub)
                diff = yb - tb
                loss = (diff.real.square() + diff.imag.square()).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        self.eval()
        self.to("cpu")
        pa_model.to("cpu")
        return self

    def forward(self, x: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
        if isinstance(x, np.ndarray):
            t_in = torch.from_numpy(np.asarray(x, dtype=np.complex128))
            with torch.no_grad():
                t_out = self.forward_tensor(t_in)
            return t_out.cpu().numpy()
        return self.forward_tensor(x)
