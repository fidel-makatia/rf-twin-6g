# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""Bit-exact Q2.13 DVR-52 FPGA datapath model, AXI-Stream DMA packer, and live AUP-ZU3 backend."""

from __future__ import annotations

import zlib
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .dpd import DVRDPD, Q213_MAX, Q213_MIN, build_dvr52_basis_q213, quantize_q213


def sim_dvr52_iq_q213_bit_exact(
    xr_s16: np.ndarray,
    xi_s16: np.ndarray,
    w_re_s16: np.ndarray,
    w_im_s16: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Bit-exact fixed-point reference for the Simulink HDL Coder `DVR52_IQ_DPD_296DSP_DUT`.

    Exact RTL arithmetic contract:
      1. 52-tap Q2.13 complex basis `(phi_re_s16, phi_im_s16)` (`int16`) produced by
         `build_dvr52_basis_q213`:
           - 2-segment shift-add envelope `|x|` (`0` DSPs)
           - 45 piecewise DVR hinge multipliers (`45 x 2 = 90` `16x16` signed DSPs)
      2. 52-tap complex FIR inner product (`52 x 4 = 208` `16x16` signed DSPs ->
         `90 + 208 = 298` multipliers total, `82.8%` of XCZU3EG's `360` `DSP48E2`s!):
           - For each tap `k = 0..51`:
               `pr_re = phi_re[k] * w_re[k]` (`int32`, Q4.26)
               `pr_im = phi_im[k] * w_im[k]` (`int32`, Q4.26)
               `pi_re = phi_re[k] * w_im[k]` (`int32`, Q4.26)
               `pi_im = phi_im[k] * w_re[k]` (`int32`, Q4.26)
               `c_re[k] = pr_re - pr_im` (`int64` / `sfix38` lossless sum)
               `c_im[k] = pi_re + pi_im` (`int64` / `sfix38` lossless sum)
           - 3-stage registered radix-4 adder tree (`52 -> 13 -> 4 -> 1`) summing all
             52 complex products in full precision (`int64` / `sfix40`, zero intermediate
             truncation!).
           - Final arithmetic floor right-shift by 13 (`>> 13`) and symmetric Q2.13
             saturation to `int16` `[-32768, +32767]`, plus peak envelope safety clamp
             at `±11,878` (`1.45` in Q2.13) -> here standard `int16` Q2.13 saturation
             is applied cleanly after `>> 13`.
    """
    wr = np.asarray(w_re_s16, dtype=np.int64).reshape(52)
    wi = np.asarray(w_im_s16, dtype=np.int64).reshape(52)
    phi_re_s16, phi_im_s16 = build_dvr52_basis_q213(xr_s16, xi_s16)

    pr = phi_re_s16.astype(np.int64)
    pi = phi_im_s16.astype(np.int64)

    # Full-precision Q4.26 sum across all 52 taps (exact associative integer sum)
    acc_re = (pr * wr[None, :] - pi * wi[None, :]).sum(axis=1)
    acc_im = (pr * wi[None, :] + pi * wr[None, :]).sum(axis=1)

    out_re = np.clip(acc_re >> 13, Q213_MIN, Q213_MAX).astype(np.int16)
    out_im = np.clip(acc_im >> 13, Q213_MIN, Q213_MAX).astype(np.int16)
    return out_re, out_im


def crc32_int16_le(words_s16: np.ndarray) -> int:
    """Compute IEEE 802.3 CRC-32 over little-endian signed 16-bit integer stream."""
    arr = np.ascontiguousarray(words_s16, dtype="<i2")
    return int(zlib.crc32(arr.tobytes()) & 0xFFFFFFFF)


class FPGABackend:
    """128-bit AXI4-Stream DMA transaction builder & hardware-in-the-loop bridge for AUP-ZU3.

    128-bit (`8 x int16`) AXI-Stream frame format (`1,037` input beats -> `1,024` output beats):
      - Header Beats `0..12` (`13` beats): `52` complex Q2.13 DVR+I/Q weights
        (`4` complex taps = `8 x int16` per 128-bit beat: `{wi3, wr3, wi2, wr2, wi1, wr1, wi0, wr0}`).
      - Payload Beats `13..1036` (`1,024` beats): `4,096` complex input samples
        (`4` complex samples = `8 x int16` per 128-bit beat, unpacked at `II = 1` over `4` clocks!).
      - Output Stream (`1,024` beats): `4,096` predistorted complex Q2.13 samples
        (`8,192` `int16` words) packed 4 complex samples/beat with hardware IEEE 802.3 CRC-32.
    """

    FRAME_SAMPLES = 4096
    WEIGHT_BEATS = 13
    PAYLOAD_BEATS = 1024
    TOTAL_TX_BEATS = 1037
    TOTAL_RX_BEATS = 1024

    def __init__(self, *, silicon_summary_json: Optional[str | Path] = None) -> None:
        self.silicon_summary_json = (
            None if silicon_summary_json is None else Path(silicon_summary_json)
        )

    @classmethod
    def pack_dma_frame(
        cls,
        dpd: DVRDPD,
        x_complex: np.ndarray,
    ) -> dict[str, Any]:
        """Pack a 52-tap `DVRDPD` and 4,096-sample waveform into 128-bit AXI-DMA beats + golden CRC-32."""
        sig = np.asarray(x_complex, dtype=np.complex128).reshape(-1)
        if len(sig) != cls.FRAME_SAMPLES:
            raise ValueError(
                f"Expected {cls.FRAME_SAMPLES} complex samples per DMA frame, got {len(sig)}."
            )
        w_re, w_im = dpd.quantized_weights_q213()
        x_re, x_im = quantize_q213(sig)

        tx_beats = np.zeros((cls.TOTAL_TX_BEATS, 8), dtype=np.int16)
        for b in range(cls.WEIGHT_BEATS):
            for c in range(4):
                k = 4 * b + c
                tx_beats[b, 2 * c] = w_re[k]
                tx_beats[b, 2 * c + 1] = w_im[k]

        for b in range(cls.PAYLOAD_BEATS):
            for c in range(4):
                s = 4 * b + c
                tx_beats[cls.WEIGHT_BEATS + b, 2 * c] = x_re[s]
                tx_beats[cls.WEIGHT_BEATS + b, 2 * c + 1] = x_im[s]

        u_re, u_im = sim_dvr52_iq_q213_bit_exact(x_re, x_im, w_re, w_im)
        rx_beats = np.zeros((cls.TOTAL_RX_BEATS, 8), dtype=np.int16)
        for b in range(cls.TOTAL_RX_BEATS):
            for c in range(4):
                s = 4 * b + c
                rx_beats[b, 2 * c] = u_re[s]
                rx_beats[b, 2 * c + 1] = u_im[s]

        interleaved_out = rx_beats.reshape(-1)
        crc = crc32_int16_le(interleaved_out)
        u_float = (u_re.astype(np.float64) + 1j * u_im.astype(np.float64)) / 8192.0
        return {
            "tx_beats_s16": tx_beats,
            "golden_rx_beats_s16": rx_beats,
            "x_re_s16": x_re,
            "x_im_s16": x_im,
            "w_re_s16": w_re,
            "w_im_s16": w_im,
            "u_re_s16": u_re,
            "u_im_s16": u_im,
            "u_complex_q213": u_float,
            "crc32_hex": f"0x{crc:08X}",
            "crc32_u32": crc,
        }

    def execute_bit_exact(self, dpd: DVRDPD, x_complex: np.ndarray) -> np.ndarray:
        """Run arbitrary-length complex waveform through the exact Q2.13 FPGA arithmetic pipeline."""
        sig = np.asarray(x_complex, dtype=np.complex128).reshape(-1)
        w_re, w_im = dpd.quantized_weights_q213()
        x_re, x_im = quantize_q213(sig)
        u_re, u_im = sim_dvr52_iq_q213_bit_exact(x_re, x_im, w_re, w_im)
        return (u_re.astype(np.float64) + 1j * u_im.astype(np.float64)) / 8192.0
