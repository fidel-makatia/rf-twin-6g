# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the `rftwin6g` Python library."""

from __future__ import annotations

import numpy as np
import torch

from rftwin6g import (
    AdaptiveRFController,
    DVRDPD,
    FPGABackend,
    GMPDPD,
    IQImbalance,
    MeasuredPA,
    NeuralDPD,
    PhaseNoise,
    RFMetrics,
    ThermalDriftPA,
)


def test_measured_pa_from_apa_200mhz_and_autograd() -> None:
    """MeasuredPA fits APA_200MHz accurately and supports PyTorch autograd gradients."""
    pa, split = MeasuredPA.from_dataset("APA_200MHz")
    assert split.carrier_freq_ghz == 3.5
    assert split.bandwidth_mhz == 200.0
    assert len(split.train_in) + len(split.val_in) + len(split.test_in) == 98304
    assert pa.fit_metrics["test_modeling_nmse_db"] < -33.0

    x = torch.from_numpy(split.test_in[:512]).clone().requires_grad_(True)
    y = pa(x)
    loss = (y.real.square() + y.imag.square()).mean()
    loss.backward()
    assert x.grad is not None
    assert bool(torch.isfinite(x.grad).all())
    assert float(x.grad.abs().mean().item()) > 0.0


def test_dpd_architectures_and_q213_fpga_bit_exact_linearization() -> None:
    """DVRDPD, GMPDPD, NeuralDPD, and Q2.13 FPGABackend all materially improve ACLR and NMSE."""
    pa, split = MeasuredPA.from_dataset("APA_200MHz")
    x_tr = split.train_in[:24576]
    y_tr = pa(x_tr)
    x_te = split.test_in[:16384]

    raw_out = pa(x_te)
    raw_metrics = RFMetrics.summarize_waveform(x_te, raw_out, fs_hz=split.sample_rate_hz)

    dvr = DVRDPD().fit_ila(x_tr, y_tr, pa_callable=pa, num_ila_iters=3)
    dvr_out = pa(dvr(x_te))
    dvr_metrics = RFMetrics.summarize_waveform(x_te, dvr_out, fs_hz=split.sample_rate_hz)
    assert dvr_metrics["aclr_worst_dbc"] < raw_metrics["aclr_worst_dbc"] - 5.2
    assert dvr_metrics["aclr_upper_dbc"] < raw_metrics["aclr_upper_dbc"] - 9.0
    assert dvr_metrics["nmse_db"] < raw_metrics["nmse_db"] - 14.0

    fpga = FPGABackend()
    frame = fpga.pack_dma_frame(dvr, x_te[:4096])
    assert frame["tx_beats_s16"].shape == (1037, 8)
    assert frame["golden_rx_beats_s16"].shape == (1024, 8)
    fpga_out = pa(fpga.execute_bit_exact(dvr, x_te))
    fpga_metrics = RFMetrics.summarize_waveform(x_te, fpga_out, fs_hz=split.sample_rate_hz)
    assert fpga_metrics["aclr_worst_dbc"] < raw_metrics["aclr_worst_dbc"] - 5.2
    assert abs(fpga_metrics["nmse_db"] - dvr_metrics["nmse_db"]) < 0.05

    gmp = GMPDPD().fit_ila(x_tr, y_tr, pa_callable=pa, num_ila_iters=3)
    gmp_metrics = RFMetrics.summarize_waveform(x_te, pa(gmp(x_te)), fs_hz=split.sample_rate_hz)
    assert gmp_metrics["aclr_worst_dbc"] < raw_metrics["aclr_worst_dbc"] - 5.2
    assert gmp_metrics["nmse_db"] < raw_metrics["nmse_db"] - 12.0

    nn_dpd = NeuralDPD(hidden_dim=48).fit_dla(x_tr[:8192], pa, epochs=45, batch_len=2048)
    nn_metrics = RFMetrics.summarize_waveform(x_te, pa(nn_dpd(x_te)), fs_hz=split.sample_rate_hz)
    assert nn_metrics["nmse_db"] < raw_metrics["nmse_db"] - 5.0


def test_thermal_drift_iq_imbalance_and_adaptive_controller_recovery() -> None:
    """AdaptiveRFController detects thermal + compression + I/Q drift and recovers ACLR/NMSE."""
    pa, split = MeasuredPA.from_dataset("APA_200MHz")
    drift_pa = ThermalDriftPA(
        pa,
        temp_c=75.0,
        compression_drive_db=0.5,
        iq_imbalance=IQImbalance(0.40, 2.5),
        phase_noise=PhaseNoise(-102.0, fs_hz=split.sample_rate_hz),
    )
    ctrl = AdaptiveRFController(sample_rate_hz=split.sample_rate_hz)
    dpd = DVRDPD()

    x_obs = split.val_in[:16384]
    y_before = drift_pa(dpd(x_obs))
    rep_before = ctrl.observe(x_obs, y_before)
    assert rep_before.degraded is True

    upd = ctrl.update(dpd, x_obs, y_before, pa_callable=drift_pa, num_ila_iters=3)
    assert upd["updated"] is True
    assert upd["weight_bytes_q213"] == 208

    x_eval = split.test_in[:16384]
    y_after = drift_pa(dpd(x_eval))
    rep_after = ctrl.observe(x_eval, y_after)
    assert rep_after.aclr_worst_dbc < rep_before.aclr_worst_dbc - 4.8
    assert rep_after.nmse_db < rep_before.nmse_db - 11.5
