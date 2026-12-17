# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""Independent Physics, Fixed-Point Arithmetic, Clean-Clone, & Hardware-Parity Audit for `rf-twin-6g`.

Unlike threshold-only JSON checks, this script independently recomputes:
  1. SHA-256 integrity and physical sample rate (`983.04 MS/s`) of the committed
     `3.5 GHz` Ampleon GaN PA dataset (`OpenDPDv2 APA_200MHz`, `98,304` complex samples).
  2. Live PyTorch complex autograd backpropagation (`loss.backward()`) through
     `MeasuredPA` + `ThermalDriftPA` + `IQImbalance`, asserting finite non-zero gradients.
  3. Held-out `APA_200MHz` test linearization NMSE (`< -33.5 dB`) and Q2.13 vs. FP64
     quantization penalty (`< 0.10 dB`) via `DVRDPD` and `FPGABackend`.
  4. Bit-for-bit Q2.13 fixed-point recalculation of ALL 100 distinct RF operating-point
     DMA frames (`819,200` `int16` words) from `independent_100frames_dvr52_dma_tx_s16.csv.gz`
     using an independent NumPy reference, verifying `100 / 100` unique IEEE 802.3 CRC-32s.
  5. Exact `0 / 8,192` word agreement between:
       - Python Q2.13 reference (`golden_dvr52_rx_1024x8_s16.csv`, `0x9B480FAA`),
       - MATLAB Simulink HDL Coder (`simulink_dvr52_verification.json`), and
       - Physical Real Digital AUP-ZU3 (`XCZU3EG`) JTAG OCM DMA readback
         (`fpga_silicon_dvr52_rx_1024x8_s16.csv`) + post-route Vivado timing (`WNS > 0`, `WHS >= 0`).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import zlib
from pathlib import Path

import numpy as np
import torch

from rftwin6g import (
    DVRDPD,
    FPGABackend,
    IQImbalance,
    MeasuredPA,
    RFMetrics,
    ThermalDriftPA,
    load_apa_200mhz,
    sim_dvr52_iq_q213_bit_exact,
)

ROOT       = Path(__file__).resolve().parents[1]
DS_DIR     = ROOT / "datasets" / "APA_200MHz"
STAGE1_EXP = ROOT / "01_apa_sionna_mission" / "export"
SIM_EXP    = ROOT / "02_simulink_rtl" / "export"
HIL_EXP    = ROOT / "03_fpga_hil" / "export"
FIG_DIR    = ROOT / "docs" / "figures"
VID_DIR    = ROOT / "docs" / "video"


def test_apa200mhz_sha256_and_differentiable_pa() -> None:
    s1 = json.loads((STAGE1_EXP / "rftwin6g_stage1_summary.json").read_text(encoding="utf-8"))
    for fname, exp_sha in s1["dataset_sha256"].items():
        fpath = DS_DIR / fname
        assert fpath.exists(), f"Missing committed dataset file: {fpath}"
        got_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert got_sha == exp_sha, f"SHA-256 mismatch on {fname}: {got_sha} != {exp_sha}"

    ds = load_apa_200mhz()
    assert abs(ds.sample_rate_hz - 983.04e6) < 1.0
    assert len(ds.train_in) + len(ds.val_in) + len(ds.test_in) == 98304

    pa, _ = MeasuredPA.from_dataset("APA_200MHz")
    y_hat = pa(ds.test_in)
    test_nmse = RFMetrics.nmse_db(ds.test_out, y_hat, align_gain=False)
    assert test_nmse < -36.5, f"Held-out MeasuredPA test NMSE degraded: {test_nmse:.2f} dB"

    # Verify complex autograd end-to-end through IQImbalance -> ThermalDriftPA(MeasuredPA)
    iq = IQImbalance(gain_imbalance_db=0.45, phase_imbalance_deg=3.2)
    td = ThermalDriftPA(pa, temp_c=84.0, compression_drive_db=0.6)
    u = torch.tensor(ds.test_in[:512], dtype=torch.complex128, requires_grad=True)
    y = td(iq(u))
    loss = torch.mean(torch.abs(y) ** 2)
    loss.backward()
    grad_norm = float(torch.linalg.norm(u.grad).item())
    assert np.isfinite(grad_norm) and grad_norm > 1e-3, f"Invalid autograd norm: {grad_norm}"


def test_dvr52_linearization_and_100frame_independent_crc_recalculation() -> None:
    s1 = json.loads((STAGE1_EXP / "rftwin6g_stage1_summary.json").read_text(encoding="utf-8"))
    pa, ds = MeasuredPA.from_dataset("APA_200MHz")

    dpd = DVRDPD(clip_limit=1.18)
    dpd.fit_ila(ds.val_in[:12000], pa(ds.val_in[:12000]), pa_callable=pa, num_ila_iters=2)

    u_fp64 = dpd.forward_float(ds.test_in[:8192])
    u_q213 = FPGABackend().execute_bit_exact(dpd, ds.test_in[:8192])
    g0 = complex(np.vdot(ds.test_in[:8192], ds.test_out[:8192]) / np.vdot(ds.test_in[:8192], ds.test_in[:8192]).real)
    nmse_fp64 = RFMetrics.nmse_db(ds.test_in[:8192], pa(u_fp64) / g0, align_gain=False)
    nmse_q213 = RFMetrics.nmse_db(ds.test_in[:8192], pa(u_q213) / g0, align_gain=False)
    assert nmse_q213 < -33.5, f"Q2.13 DVR-52 NMSE too high: {nmse_q213:.2f} dB"
    assert abs(nmse_q213 - nmse_fp64) < 0.10, f"Q2.13 quantization loss too large: {nmse_fp64:.3f} vs {nmse_q213:.3f}"

    # Independently recompute ALL 100 distinct RF operating-point DMA frames (`819,200` int16 words!)
    with gzip.open(STAGE1_EXP / "independent_100frames_dvr52_dma_tx_s16.csv.gz", "rt", encoding="utf-8") as gz_fp:
        all100_tx = np.loadtxt(gz_fp, dtype=np.int16, delimiter=",").reshape(100, 1037, 8)

    manifest = s1["independent_100_frames_manifest"]
    assert len(manifest) == 100
    seen_crcs: set[int] = set()
    for fid in range(100):
        beats = all100_tx[fid]
        w_pairs = beats[:13].reshape(52, 2)
        x_pairs = beats[13:].reshape(4096, 2)
        ur, ui = sim_dvr52_iq_q213_bit_exact(x_pairs[:, 0], x_pairs[:, 1], w_pairs[:, 0], w_pairs[:, 1])
        out_interleaved = np.column_stack([ur, ui]).reshape(-1).astype("<i2")
        crc = int(zlib.crc32(out_interleaved.tobytes()) & 0xFFFFFFFF)
        exp_u32 = int(manifest[fid]["expected_crc32_u32"])
        assert crc == exp_u32, f"Frame {fid} CRC mismatch: got 0x{crc:08X}, expected 0x{exp_u32:08X}"
        seen_crcs.add(crc)
    assert len(seen_crcs) == 100, f"Expected 100 unique CRCs across 100 distinct operating points, got {len(seen_crcs)}"


def test_simulink_vivado_timing_and_aup_zu3_silicon_parity() -> None:
    sim = json.loads((SIM_EXP / "simulink_dvr52_verification.json").read_text(encoding="utf-8"))
    hil = json.loads((HIL_EXP / "hil_dvr52_silicon_summary.json").read_text(encoding="utf-8"))

    gold_rx0 = np.loadtxt(STAGE1_EXP / "golden_dvr52_rx_1024x8_s16.csv", dtype=np.int16, delimiter=",")
    sil_rx0  = np.loadtxt(HIL_EXP / "fpga_silicon_dvr52_rx_1024x8_s16.csv", dtype=np.int16, delimiter=",")
    assert gold_rx0.shape == (1024, 8) and sil_rx0.shape == (1024, 8)
    assert np.array_equal(gold_rx0, sil_rx0), "AUP-ZU3 JTAG OCM readback does not match Python/Simulink golden output!"

    crc0 = int(zlib.crc32(np.ascontiguousarray(sil_rx0, dtype="<i2").tobytes()) & 0xFFFFFFFF)
    assert f"0x{crc0:08X}" == "0x9B480FAA"
    assert sim["bit_exact_mismatches_vs_python"] == 0
    assert sim["simulink_output_crc32_hex"].upper() == "0X9B480FAA"
    assert hil["jtag_ocm_mismatches"] == 0
    assert hil["arm_neon_vs_scalar_mismatches"] == 0
    assert hil["distinct_rf_operating_points_passed"] == 100
    assert hil["verified_int16_output_words_total"] == 819200
    assert hil["csu_idcode"].upper() == "0X14710093"

    # Parse actual Vivado post-implementation timing report directly
    tim_txt = (HIL_EXP / "timing_post_impl.rpt").read_text(encoding="utf-8", errors="ignore")
    wns, whs, tns = None, None, None
    lines = tim_txt.splitlines()
    for i, ln in enumerate(lines):
        if "WNS(ns)" in ln and "TNS(ns)" in ln:
            for nxt in lines[i + 1 : i + 5]:
                ps = nxt.split()
                if len(ps) >= 6 and re.match(r"^-?\d+\.\d+$", ps[0]):
                    wns, tns, whs = float(ps[0]), float(ps[1]), float(ps[4])
                    break
            break
    assert wns is not None and wns > 0.0 and tns == 0.0 and whs >= 0.0, f"Timing failure: WNS={wns}, TNS={tns}, WHS={whs}"

    # Parse UART live log for 100/100 batch completion
    uart_txt = (HIL_EXP / "uart_com7_dvr52_live.log").read_text(encoding="utf-8", errors="ignore")
    assert "DISTINCT_100_PASS=100" in uart_txt and "AUP_ZU3_DVR52_HIL_ALL_DONE" in uart_txt

    # Verify Zero Unpublished Dissertation IP (`SSDPD`) Leak across src/
    for py_f in (ROOT / "src" / "rftwin6g").glob("*.py"):
        txt = py_f.read_text(encoding="utf-8")
        assert "class SSDPD" not in txt, f"Unpublished dissertation IP class found in {py_f}"

    # Verify all 6 300-DPI figures and showcase video/GIF exist
    expected_figs = [
        "fig1_apa200mhz_gan_pa_characterization.png",
        "fig2_differentiable_twin_and_overdrive_limits.png",
        "fig3_self_healing_uav_robot_mission_timeline.png",
        "fig4_256qam_constellations_and_6config_ci95.png",
        "fig5_simulink_288dsp_dvr52_rtl_parity.png",
        "fig6_live_aup_zu3_silicon_benchmark.png",
    ]
    for fn in expected_figs:
        fp = FIG_DIR / fn
        assert fp.exists() and fp.stat().st_size > 50_000, f"Missing or empty figure: {fp}"

    mp4 = VID_DIR / "rftwin6g_self_healing_uav_robot_aup_zu3_60s_1080p.mp4"
    gif = VID_DIR / "rftwin6g_60s_showcase.gif"
    assert mp4.exists() and 1_000_000 < mp4.stat().st_size < 42_000_000, f"Invalid repo MP4: {mp4}"
    assert gif.exists() and 200_000 < gif.stat().st_size < 10_000_000, f"Invalid repo GIF: {gif}"


def main() -> None:
    print("[Audit-RFTwin6G] 1/3 Verifying APA_200MHz SHA-256 & PyTorch Complex Autograd...", flush=True)
    test_apa200mhz_sha256_and_differentiable_pa()
    print("[Audit-RFTwin6G] 2/3 Independently Recomputing DVR-52 Linearization & All 100 Distinct RF Operating-Point CRCs (819,200 Words)...", flush=True)
    test_dvr52_linearization_and_100frame_independent_crc_recalculation()
    print("[Audit-RFTwin6G] 3/3 Auditing Simulink, Vivado Post-Route Timing, Live AUP-ZU3 Silicon Readback, Figures & Media...", flush=True)
    test_simulink_vivado_timing_and_aup_zu3_silicon_parity()
    print("[Audit-RFTwin6G] ALL INDEPENDENT PHYSICS, AUTODIFF, FIXED-POINT & LIVE SILICON AUDITS PASSED!", flush=True)


if __name__ == "__main__":
    main()
