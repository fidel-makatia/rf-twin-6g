# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""rftwin6g: Differentiable RF Hardware Digital Twin & FPGA-Accelerated Self-Healing DPD (Compatible with NVIDIA Sionna)."""

from .controller import AdaptiveRFController, ImpairmentReport
from .datasets import APADatasetSplit, load_apa_200mhz
from .dpd import DVRDPD, GMPDPD, NeuralDPD, build_dvr52_basis_q213, quantize_q213
from .fpga import FPGABackend, sim_dvr52_iq_q213_bit_exact
from .impairments import IQImbalance, PhaseNoise, ThermalDriftPA
from .metrics import RFMetrics
from .pa import MeasuredPA

__version__ = "1.0.0"

__all__ = [
    "APADatasetSplit",
    "AdaptiveRFController",
    "DVRDPD",
    "FPGABackend",
    "GMPDPD",
    "IQImbalance",
    "ImpairmentReport",
    "MeasuredPA",
    "NeuralDPD",
    "PhaseNoise",
    "RFMetrics",
    "ThermalDriftPA",
    "build_dvr52_basis_q213",
    "load_apa_200mhz",
    "quantize_q213",
    "sim_dvr52_iq_q213_bit_exact",
]
