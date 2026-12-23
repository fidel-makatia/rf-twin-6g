# `rf-twin-6g` (`rftwin6g`): Differentiable 3.5 GHz GaN RF Hardware Digital Twin & Self-Healing Zynq UltraScale+ FPGA Predistortion for Autonomous Machines

**Compatible with NVIDIA Sionna™ (`sionna.rt` / PyTorch CUDA)** · **Calibrated on Measured 3.5 GHz Ampleon GaN PA Captures (`OpenDPDv2 APA_200MHz`)** · **Verified Bit-Exact on Live Real Digital AUP-ZU3 (`XCZU3EG`) Silicon**

> *Disclaimer:* `rftwin6g` is an independent open-source research library (Apache-2.0) designed for interoperability with NVIDIA Sionna and PyTorch CUDA workflows. It is not an official NVIDIA product.

![60-Second 1080p Blender 5.2 Cycles OptiX Showcase](docs/video/rftwin6g_60s_showcase.gif)

- **Full 60-Second `1920×1080` Photorealistic Blender 5.2 Cycles OptiX Film (In-Repo):** [`docs/video/rftwin6g_self_healing_uav_robot_aup_zu3_60s_1080p.mp4`](docs/video/rftwin6g_self_healing_uav_robot_aup_zu3_60s_1080p.mp4) *(High-bitrate `CRF-16` master attached to GitHub Release `v1.0.0`)*
- **Companion Upstream Benchmark Contribution (`NVlabs/sionna-bench`):** [`fidel-makatia/sionna-bench@add-neumann2018-mmse-estimator`](https://github.com/fidel-makatia/sionna-bench/tree/add-neumann2018-mmse-estimator) implementing Neumann, Wiese & Utschick (*IEEE TSP* 2018) MMSE learning for multi-user MIMO-OFDM channel estimation.

---

## 1. Research Motivation & Central Question

AI-native 5G/6G receivers and Physical-AI autonomy stacks are overwhelmingly trained and evaluated assuming ideal linear RF front-ends or static memoryless Rapp clippers. Physical wideband Gallium Nitride (GaN) power amplifiers and quadrature modulators exhibit **24+ ns dispersive electro-thermal memory, AM/AM compression, AM/PM phase rotation, asymmetric adjacent-channel spectral regrowth, junction heating, and conjugate I/Q imbalance**.

**Central Research Question:** *Can an autonomous wireless machine (`1 Airborne Relay UAV + 1 Industrial Ground Robot`) detect progressive degradation in its own RF transmitter hardware and execute closed-loop fixed-point FPGA predistortion updates before link collapse forces an emergency physical mission halt?*

---

## 2. Strict Domain Separation & Claim Qualification

Every headline metric in this repository is explicitly tagged by physical verification domain so measured RF captures, ray-traced channel simulations, and digital FPGA silicon measurements are never conflated:

| Verification Domain | Physical Source / Apparatus | Key Headline Metrics | Scope & Qualification |
| :--- | :--- | :--- | :--- |
| **`[MEASURED PA DATASET (3.5 GHz)]`** | **OpenDPDv2 `APA_200MHz`** (Ampleon `3.5 GHz` Band `n78` Doherty GaN PA, `200 MHz` `5×20 MHz` 256-QAM OFDM, `41.5 dBm` avg output, `983.04 MS/s`, `98,304` complex I/Q samples, Apache-2.0) | Held-out `MeasuredPA` Twin NMSE = **`-37.96 dB`** (`-31.38 dBc` measured ACLR vs. `-31.56 dBc` twin ACLR = **`0.18 dB` match**) | Strictly evaluated at the physical **`3.5 GHz`** carrier (`983.04 MS/s`). Linearized results (`-34.60 dB` NMSE) are evaluated through the measurement-calibrated behavioral PA twin; physical over-the-air RF re-injection requires a live VSA/VSG RF bench. |
| **`[SIMULATED 3.5 GHz SIONNA RT]`** | **NVIDIA Sionna RT 2.2.1 CUDA** (`3.5 GHz`, industrial concrete/metal facility, 30 waypoints, `518,400` 256-QAM bits & `1,080` packets/config) + `ThermalDriftPA` (`28 -> 92 °C`) + `IQImbalance` (`0.58 dB / 4.0°`) | Uncompensated: **`9.34%` EVM**, **`74.1%` BLER**, **`30/30` safe stops (`0%` availability)** $\rightarrow$ Self-Healing AUP-ZU3 `DVR-52`: **`2.91%` EVM**, **`0.83%` BLER**, **`0/30` safe stops (`100%` availability, `43.11 m`)** | Closed-loop digital twin evaluation coupling `3.5 GHz` Sionna RT multipath with `rftwin6g` hardware impairments and bit-exact Q2.13 FPGA predistortion. |
| **`[MEASURED ZYNQ ULTRASCALE+ SILICON]`** | **Live Real Digital AUP-ZU3** (`xczu3eg-sfvc784-2-e`, `CSU_IDCODE = 0x14710093`), MATLAB R2025a Simulink HDL Coder $\rightarrow$ Vivado 2026.1 (`150.0 MHz`, `WNS = +0.920 ns`) over `128-bit` `AXI-DMA` | **`353 / 360` `DSP48E2`s (`98.1%`)**, **`0 / 8,192`** JTAG bit mismatches (`0x9B480FAA`), **`100 / 100`** distinct RF operating-point CRCs (**`819,200` verified `int16` words**), **`29.97 µs`** DMA latency (**`113.47×`** vs. L1/L2-cached ARMv8 NEON) | Physical digital hardware execution on Zynq UltraScale+ silicon. Single-lane `II = 1` streaming sustains **`136.69 MS/s`**; full `983.04 MS/s` wide-band DAC feed requires `8×` Super-Sample-Rate (SSR) polyphase replication on larger RFSoC fabric. |

---

## 3. Installable `rftwin6g` Python Library Quickstart

`rftwin6g` is a clean, pip-installable (`pip install -e .`) PyTorch + NumPy library containing **strictly open-literature** RF impairment and predistortion blocks (zero proprietary/unpublished dissertation IP):

```bash
git clone https://github.com/fidel-makatia/rf-twin-6g.git
cd rf-twin-6g
pip install -e .
python tests/verify_rftwin6g_end_to_end.py
```

```python
import torch
from rftwin6g import (
    AdaptiveRFController,
    DVRDPD,
    FPGABackend,
    IQImbalance,
    MeasuredPA,
    RFMetrics,
    ThermalDriftPA,
    load_apa_200mhz,
)

# 1. Fit differentiable 3.5 GHz Ampleon GaN PA twin (-37.96 dB held-out test NMSE)
pa, ds = MeasuredPA.from_dataset("APA_200MHz")

# 2. Inject realistic modulator I/Q mismatch + 88 C GaN thermal & compression drift
iq = IQImbalance(gain_imbalance_db=0.58, phase_imbalance_deg=4.0)
drifted_pa = ThermalDriftPA(pa, temp_c=88.0, compression_drive_db=0.75)

# 3. End-to-end PyTorch complex autograd through the impaired RF chain
u = torch.tensor(ds.test_in[:2048], dtype=torch.complex128, requires_grad=True)
y_rf = drifted_pa(iq(u))
loss = torch.mean(torch.abs(y_rf) ** 2)
loss.backward()  # Exact analytical complex Wirtinger gradients!

# 4. Autonomous impairment detection & 52-tap Widely-Linear DVR calibration (Zhu TMTT 2015)
dpd = DVRDPD(clip_limit=1.18)
ctrl = AdaptiveRFController(aclr_threshold_dbc=-35.5, nmse_threshold_db=-29.5, sample_rate_hz=ds.sample_rate_hz)
hw_chain = lambda wf: drifted_pa(iq(torch.tensor(wf, dtype=torch.complex128))).detach().numpy()

x_frame = ds.test_in[:4096]
obs = ctrl.observe(x_frame, hw_chain(dpd.forward_float(x_frame)))
if obs.degraded:
    ctrl.update(dpd, x_frame, hw_chain(x_frame), pa_callable=hw_chain)

# 5. Pack 1,037-beat 128-bit AXI-DMA transaction & execute bit-exact Q2.13 FPGA pipeline
fpga = FPGABackend()
dma_pkt = fpga.pack_dma_frame(dpd, x_frame)
print(" Predistorted Frame CRC-32:", dma_pkt["crc32_hex"])
```

### Package Architecture (`src/rftwin6g/`)

| Module | Class / Function | Open-Literature Reference & Role |
| :--- | :--- | :--- |
| `rftwin6g.datasets` | `load_apa_200mhz` | Loads & SHA-256-verifies `OpenDPDv2 APA_200MHz` (`3.5 GHz` Ampleon GaN PA, `983.04 MS/s`, `98,304` complex samples). |
| `rftwin6g.pa` | `MeasuredPA` | 24-sample (`24.4 ns`) even+odd Generalized Memory Polynomial PyTorch `nn.Module` (`-37.96 dB` held-out test NMSE, full complex autograd). |
| `rftwin6g.impairments` | `ThermalDriftPA`, `IQImbalance`, `PhaseNoise` | Differentiable electro-thermal gain droop, AM/PM drift, soft compression, conjugate Widely-Linear I/Q imbalance, and Wiener oscillator phase noise. |
| `rftwin6g.dpd` | `DVRDPD`, `GMPDPD`, `NeuralDPD` | **Open-literature DPDs:** 52-tap Widely-Linear Decomposed Vector Rotation (A. Zhu, *IEEE TMTT* 2015), GMP (Morgan et al., *IEEE TSP* 2006), and RVTDNN/MLP (Rawat et al., *IEEE TMTT* 2010). |
| `rftwin6g.controller` | `AdaptiveRFController` | Monitors ACLR/NMSE degradation and triggers damped 2-iteration Indirect Learning Architecture (`52×52` Cholesky) recalibration. |
| `rftwin6g.fpga` | `FPGABackend`, `sim_dvr52_iq_q213_bit_exact` | Bit-exact Q2.13 fixed-point model (`0 / 8,192` mismatches vs. Simulink HDL Coder & AUP-ZU3 silicon) + `1,037`-beat `128-bit` AXI-DMA packer. |

---

## 4. Scientific Results & 300-DPI IEEE Figure Suite

### 4.1 Measured `3.5 GHz` Ampleon GaN PA Characterization & Linearization (`APA_200MHz`)

![Measured 3.5 GHz Ampleon GaN PA Characterization](docs/figures/fig1_apa200mhz_gan_pa_characterization.png)

| Predistortion Configuration (`APA_200MHz` Held-Out Test Split, `19,661` Samples @ `983.04 MS/s`) | Linearization NMSE (dB) | Time-Domain EVM (%) | Lower / Upper ACLR (dBc) | Parameter / Storage Footprint |
| :--- | :---: | :---: | :---: | :---: |
| **Raw Measured Ampleon GaN PA Capture (No DPD)** | `-19.64` | `10.42%` | `-31.38 / -31.62` | — |
| **Uncompensated `MeasuredPA` Behavioral Twin** | `-19.69` | `10.36%` | `-31.56 / -31.74` | 456 complex taps (twin) |
| **Open-Literature `GMPDPD` (`FP64`)** | `-32.00` | `2.51%` | `-37.76 / -41.30` | 112 complex taps (1,792 B) |
| **Open-Literature `NeuralDPD` (`RVTDNN FP32`)** | `-31.67` | `2.61%` | `-41.50 / -42.45` | 2,818 float32 params (11.3 KB) |
| **Widely-Linear `DVR-52` (`FP64` Reference)** | **`-34.61`** | **`1.86%`** | `-37.00 / -41.25` | 52 complex taps (832 B) |
| **AUP-ZU3 Fixed-Point `DVR-52` (`Q2.13` Silicon)** | **`-34.60`** | **`1.86%`** | `-36.99 / -41.25` | **52 complex Q2.13 taps (`208 B`, `< 0.01 dB` loss!)** |

### 4.2 Differentiable Autograd Verification & Honest Hard-Saturation Failure Boundary

![Differentiable Twin and Overdrive Saturation Limits](docs/figures/fig2_differentiable_twin_and_overdrive_limits.png)

> **Honest Physical Limitation:** Pre-inverse DPD cannot exceed the hard physical voltage/current rail of the GaN transistor. As shown in Fig. 2(b), `Q2.13 DVR-52` maintains `< 3.5%` 256-QAM EVM up to **`+1.0 dB`** overdrive beyond the `41.5 dBm` operating point (`NMSE = -29.18 dB`), beyond which hard peak clipping (`+1.5 .. +4.0 dB`) fundamentally requires Crest Factor Reduction (CFR) or carrier power back-off.

### 4.3 Self-Healing `3.5 GHz` Airborne UAV Relay $\rightarrow$ Autonomous Ground Robot Mission

![Self-Healing UAV-Robot Mission Timeline](docs/figures/fig3_self_healing_uav_robot_mission_timeline.png)

![256-QAM Constellations and 6-Config Wilson 95% CIs](docs/figures/fig4_256qam_constellations_and_6config_ci95.png)

Across 30 Sionna RT `3.5 GHz` industrial corridor waypoints (`518,400` 256-QAM bits = `1,080` control/telemetry packets per configuration) under progressive GaN PA heating (`28 -> 92 °C`), `+0.75 dB` compression drift, and `0.58 dB / 4.0°` modulator I/Q drift:

| RF Front-End & Compensation Configuration | Median / P90 256-QAM EVM | Uncoded 256-QAM BER (Wilson 95% CI) | Packet BLER (Wilson 95% CI) | Emergency Safe-Stops | Robot Distance Completed |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Ideal Linear RF Baseline** | `2.48% / 3.26%` | `0.000231` (`[0.000194, 0.000277]`) | `0.0000` (`[0.0000, 0.0035]`) | **`0 / 30` (`100.0%`)** | **`43.11 m`** |
| **2. Impaired GaN PA + I/Q Drift (No DPD)** | `9.34% / 10.14%` | `0.043592` (`[0.043039, 0.044151]`) | `0.7407` (`[0.7138, 0.7660]`) | **`30 / 30` (`0.0%`)** | **`0.00 m` (Halted)** |
| **3. Static `25 °C`-Calibrated `GMPDPD`** | `5.92% / 7.02%` | `0.013787` (`[0.013473, 0.014108]`) | `0.3120` (`[0.2851, 0.3403]`) | `16 / 30` (`46.7%`) | `19.27 m` |
| **4. Static `25 °C`-Calibrated `NeuralDPD`** | `5.78% / 6.73%` | `0.012216` (`[0.011921, 0.012519]`) | `0.2463` (`[0.2215, 0.2729]`) | `15 / 30` (`50.0%`) | `20.79 m` |
| **5. Adaptive Self-Healing `DVR-52` (`FP64`)** | `2.91% / 3.99%` | `0.001811` (`[0.001699, 0.001931]`) | `0.0083` (`[0.0044, 0.0158]`) | **`0 / 30` (`100.0%`)** | **`43.11 m`** |
| **6. Adaptive Self-Healing AUP-ZU3 `DVR-52` (`Q2.13`)** | **`2.91% / 3.99%`** | **`0.001848`** (`[0.001735, 0.001969]`) | **`0.0083`** (`[0.0044, 0.0158]`) | **`0 / 30` (`100.0%`)** | **`43.11 m`** |

---

## 5. Simulink HDL Coder `288-Multiplier` Architecture & Live AUP-ZU3 Silicon Verification

![Simulink 288-DSP DVR-52 RTL Parity](docs/figures/fig5_simulink_288dsp_dvr52_rtl_parity.png)

![Live AUP-ZU3 Silicon Benchmark](docs/figures/fig6_live_aup_zu3_silicon_benchmark.png)

### 5.1 Division-Free, BRAM-LUT-Free `DVR-52` Hardware Datapath (`II = 1`, `10` Cycles)

- **Exact Isotropic Squared Envelope (`2` `DSP48E2`s, `0` BRAMs):** `env_q213 = sat16((I^2 + Q^2) >> 13)`, eliminating polygonal shift-add harmonic spurs and RAM LUT quantization staircases.
- **52 Widely-Linear Complex Basis Taps (`78` Hinge `DSP48E2`s):**
  - `11` Multi-scale Linear FIR taps `x[n - m]`, `m in (0, 1, 2, 3, 4, 6, 9, 12, 16, 20, 24)` (`24.4 ns` span at `983.04 MS/s`);
  - `2` Linear Conjugate taps `x*[n], x*[n - 1]` + `3` Nonlinear Conjugate DVR taps `max(env[n] - gamma_k, 0) * x*[n]` (`6` DSPs) canceling joint modulator I/Q + PA cross-products;
  - `30` Multi-scale Aligned DVR taps (`m in (0, 1, 3, 7, 15)` × `6` radial thresholds, `60` DSPs) + `6` Symmetric Lead/Lag Cross DVR taps (`12` DSPs).
- **52-Tap Parallel Complex MAC (`208` `DSP48E2`s) + Balanced 3-Stage Registered Radix-4 Adder Tree (`52 -> 13 -> 4 -> 1` in `sfix40`):** Prevents long `PCOUT -> PCIN` combinational DSP cascades, closing `150.0 MHz` timing with **`WNS = +0.920 ns`** (`Fmax_est = 174.0 MHz`).
- **Algorithmic vs. Implemented DSP Count:** The arithmetic datapath instantiates **`288`** signed `16×16` multipliers (`2 + 6 + 60 + 12 + 208`); Vivado post-route implementation maps **`353 / 360` `DSP48E2` slices (`98.1%`)**.

### 5.2 Separated Control-Plane vs. Data-Plane Hardware Timing & Fair CPU/NEON Baselines

| Hardware / Software Stage on Live AUP-ZU3 (`CSU_IDCODE = 0x14710093`) | Measured Duration (`µs`) | Role & Benchmark Configuration |
| :--- | :---: | :--- |
| **1. Directional Coupler Observation Window (`4,096` @ `983.04 MS/s`)** | `4.167 µs` | Physical RF capture time base (control plane, asynchronous to datapath). |
| **2. Cortex-A53 On-Chip `52×52` Hermitian Cholesky ILA Solve** | `270.01 µs` | EL3 MMU + L1/L2 Write-Back D-Cache + hardware `fsqrt` FPU calibration solve. |
| **3. In-Band `13-Beat` `128-bit` AXI-DMA Weight Update (`208 B`)** | `0.0867 µs` | Local PL coefficient register reload at `150.0 MHz` (`13` clocks). |
| **4. `II = 1` PL `DVR-52` Core Streaming (`4,096` Samples)** | **`27.474 µs`** | `4121` active PL cycles at `150.0 MHz`. |
| **5. End-to-End `128-bit` OCM $\leftrightarrow$ `AXI-DMA` Round-Trip (`4,096` Samples)** | **`29.966 µs`** | Sustained **`136.69 MS/s`** (`113.47×` faster than L1/L2-cached NEON). |
| **6. Fair Baseline A — ARMv8 Cortex-A53 `128-bit` NEON SIMD (`L1/L2$ -O3`)** | `3400.39 µs` | Hand-vectorized `<arm_neon.h>` `vmull_s16` + `vpadalq_s32`, EL3 MMU + D-Cache ON (`0 / 8,192` errors). |
| **7. Fair Baseline B — ARMv8 Cortex-A53 `float32` FPU (`L1/L2$ -O3`)** | `2490.76 µs` | Hardware single-precision FPU with L1/L2 D-Cache ON (`83.12×` slower than FPGA DMA). |
| **8. Fair Baseline C — ARMv8 Cortex-A53 Scalar `Q2.13` (`L1/L2$ -O3`)** | `3452.22 µs` | Scalar 64-bit integer accumulators with L1/L2 D-Cache ON (`115.2×` slower than FPGA DMA). |
| **9. Diagnostic Baseline D — ARMv8 Cortex-A53 Uncached Scalar** | `100182.28 µs` | D-Cache disabled diagnostic reference (`3343.2×` slower than FPGA DMA). |

### 5.3 Multi-Stage Bit-Exact & 100-Operating-Point Silicon Parity

- **Frame-0 Bit-Exact Checksum (`4,096` complex samples = `8,192` `int16` words):**
  - Python `rftwin6g` Q2.13 Golden Reference: **`0x9B480FAA`**
  - MATLAB R2025a Simulink `dvr52_iq_dpd_288dsp.slx`: **`0x9B480FAA`** (`0 / 8,192` mismatches)
  - Vivado 2026.1 `xsim` RTL Testbench (`tb_dvr52_axis_dma.sv`): **`0x9B480FAA`** (`0 / 8,192` mismatches)
  - Physical AUP-ZU3 PL Streaming Hardware CRC & JTAG OCM Readback: **`0x9B480FAA`** (`0 / 8,192` mismatches)
- **100 Distinct RF Operating Points (`independent_100frames_dvr52_dma_tx_s16.csv.gz`):** Every frame combines an independently drawn `200 MHz` 256-QAM OFDM waveform and distinct `{Temp (25..95 °C), Compression (-0.4..+0.9 dB), I/Q Imbalance}` calibrated `DVR-52` weight vector (`100 / 100` unique CRC-32s, **`819,200` verified `int16` silicon output words**).

---

## 6. Repository Structure & Full Reproducibility

```text
rf-twin-6g/
├── pyproject.toml                         # Editable pip package (`pip install -e .`)
├── LICENSE                                # Apache-2.0 License + OpenDPDv2 attribution
├── datasets/APA_200MHz/                   # Real 3.5 GHz Ampleon GaN PA 200 MHz captures (98,304 samples)
├── src/rftwin6g/                          # Reusable Differentiable RF Twin + Open-Literature DPD + FPGA API
├── 01_apa_sionna_mission/                 # Stage 1: APA_200MHz benchmark, 3.5 GHz Sionna RT mission & 100 DMA vectors
├── 02_simulink_rtl/                       # Stage 2: Programmatic MATLAB R2025a Simulink 288-DSP model & HDL Coder RTL
├── 03_fpga_hil/                           # Stage 3: 128-bit AXI-DMA RTL, xsim TB, Vivado 150 MHz TCL & Live AUP-ZU3 HIL
├── 04_figures_audit/                      # Stage 4: 300-DPI IEEE Figure Suite & README generator
├── 05_blender_60s_film/                   # Stage 5: 60s 1080p Blender 5.2 Cycles OptiX 3D renderer & HUD pipeline
├── docs/figures/                          # 6 publication-grade 300-DPI PNG figures
├── docs/video/                            # 60s 1080p MP4 showcase & inline animated GIF
└── tests/                                 # Unit tests + end-to-end independent physics, autodiff & 100-CRC audit
```

---

## 7. Key Literature References & Attribution

1. **OpenDPDv2 Measured GaN PA Dataset:** Y. Wu *et al.*, *"OpenDPDv2: An Open-Source End-to-End Learning & Benchmarking Framework for Wideband Power Amplifier Modeling and Digital Predistortion,"* 2025 (`arXiv:2507.06849`, Apache-2.0 `APA_200MHz` dataset).
2. **Decomposed Vector Rotation (DVR) DPD:** A. Zhu, *"Decomposed Vector Rotation-Based Behavioral Modeling for Digital Predistortion of RF Power Amplifiers,"* *IEEE Trans. Microw. Theory Techn.*, vol. 63, no. 2, pp. 737–744, Feb. 2015.
3. **Generalized Memory Polynomial (GMP):** D. R. Morgan, Z. Ma, J. Kim, M. G. Zierdt, and J. Pastalan, *"A Generalized Memory Polynomial Model for Digital Predistortion of RF Power Amplifiers,"* *IEEE Trans. Signal Process.*, vol. 54, no. 10, pp. 3852–3860, Oct. 2006.
4. **Widely-Linear Joint PA + I/Q Predistortion:** L. Anttila, P. Handel, and M. Valkama, *"Joint Mitigation of Power Amplifier and I/Q Modulator Impairments in Broadband Direct-Conversion Transmitters,"* *IEEE Trans. Microw. Theory Techn.*, vol. 58, no. 4, pp. 730–739, Apr. 2010.
5. **NVIDIA Sionna Ray Tracing:** J. Hoydis *et al.*, *"Sionna RT: Differentiable Ray Tracing for Radio Propagation Modeling,"* *IEEE Globecom Workshops*, 2023.

---

<!-- NVIDIA_AERIAL_VALIDATION_START -->
## Official NVIDIA Aerial Ecosystem Validation (`gpu3gppchan` · `aerial-lls` · `aerial-sls`)

In addition to site-specific **NVIDIA Sionna RT** ray tracing and live **Real Digital `AUP-ZU3` (`XCZU3EG`)** FPGA silicon verification, this repository is validated end-to-end against NVIDIA's official **Aerial CUDA-Accelerated RAN** Python simulation suite on **`NVIDIA GeForce RTX 4070 Laptop GPU` (`PyTorch 2.16.0+cu135`)**:

![Official NVIDIA Aerial Ecosystem Validation](docs/figures/nvidia_aerial_ecosystem_validation.png)

| NVIDIA Aerial Library | Validation Scope (`3.50 GHz`, `30 km/h`) | Baseline Result | Proposed Hardware-Aware Result | Verified Status |
| :--- | :--- | :--- | :--- | :--- |
| **[`gpu3gppchan` (`v0.1.7`)](https://github.com/NVIDIA/aerial-cuda-accelerated-ran)** | Standardized 3GPP TR 38.901 `CDL-C` (`100 ns`, $f_d = 97.3\text{ Hz}$, $\mu = 1$) @ `22 dB` SNR | `50.4134` (`Compressed GaN PA Without DPD`) | **`21.9116`** (`Self-Healing Q2.13 DVR-52 FPGA DPD`) | `CDL-C Equalized EVM_pct (lower better)` |
| **[`aerial-lls` (`v0.1.0`)](https://docs.nvidia.com/aerial/lls/overview)** | Official `cuPHY` Link-Level `PUSCH` (`7018`) & `PDSCH` (`3001`) + `Q2.13` Fixed-Point Grid Audit on `cuda:0` | `PUSCH` `0 / 32` bit err | **`PDSCH` `0` detect err · `Q2.13` EVM = `0.0027%`** | `100% cuPHY Pass` |
| **[`aerial-sls` (`v0.1.0`)](https://docs.nvidia.com/aerial/sls/index)** | Multi-Cell (`3` Cells, `24` UEs, `4×4` UPA) Scheduling + `dump_lls()` Bridge | `0.459 Gbps/cell` (`45.1 Mbps` med UE) | **`0.697 Gbps/cell` (`+51.8%`, `69.4 Mbps` med UE)** | `SLS→LLS Bridge (41 allocs)` |

```powershell
pip install aerial-lls aerial-sls gpu3gppchan --extra-index-url https://download.pytorch.org/whl/cu135
python aerial_validation/run_nvidia_aerial_benchmark.py
python tests/test_nvidia_aerial_validation.py
```
<!-- NVIDIA_AERIAL_VALIDATION_END -->
