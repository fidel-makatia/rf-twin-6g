"""
Stage 5B (Deliverable 2: `rf-twin-6g` / `rftwin6g`) — Low-RAM RTX 4070 OptiX
180-Frame Chunk Render Driver, 6-Act Triple-Domain Scientific Telemetry HUD
Compositor, & Multi-Target Video Encoder:
  1. Master CRF-16 1080p MP4 -> `C:/Users/fidel/Downloads/rftwin6g_self_healing_uav_robot_aup_zu3_60s_1080p.mp4`
  2. GitHub Repo CRF-24 1080p MP4 (<40 MB) -> `docs/video/rftwin6g_self_healing_uav_robot_aup_zu3_60s_1080p.mp4`
  3. Inline README Animated Showcase GIF (<9.5 MB) -> `docs/video/rftwin6g_60s_showcase.gif`
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE       = Path(__file__).resolve().parent
ROOT       = HERE.parent
STAGE1_EXP = ROOT / "01_apa_sionna_mission" / "export"
SIM_EXP    = ROOT / "02_simulink_rtl" / "export"
HIL_EXP    = ROOT / "03_fpga_hil" / "export"
VID_DIR    = ROOT / "docs" / "video"

BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")
if not BLENDER_EXE.exists():
    cands = sorted(Path(r"C:\Program Files\Blender Foundation").glob("Blender*/blender.exe"))
    if cands:
        BLENDER_EXE = cands[-1]

DOWNLOADS_MP4 = Path(r"C:\Users\fidel\Downloads\rftwin6g_self_healing_uav_robot_aup_zu3_60s_1080p.mp4")


def find_ffmpeg() -> str:
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    raise RuntimeError("ffmpeg executable not found")


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = ["consolab.ttf", "segoeuib.ttf", "arialbd.ttf"] if bold else ["consola.ttf", "segoeui.ttf", "arial.ttf"]
    for nm in names:
        p = Path(r"C:\Windows\Fonts") / nm
        if p.exists():
            return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


def precompute_256qam_clouds() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20261217)
    pam = np.arange(-15, 16, 2, dtype=np.float64)
    grid = np.array([i + 1j * q for i in pam for q in pam], dtype=np.complex128)
    grid /= np.sqrt(np.mean(np.abs(grid) ** 2))
    syms = grid[rng.integers(0, 256, size=360)]

    # Nominal / Recovered ~2.9% EVM cloud
    n_good = (rng.standard_normal(360) + 1j * rng.standard_normal(360)) * (0.029 / np.sqrt(2.0))
    pts_good = syms + n_good

    # Act II Degraded ~9.4% EVM + compression + 4 deg I/Q phase skew cloud
    mag = np.abs(syms)
    comp_syms = syms * (1.0 - 0.11 * (mag ** 2)) * np.exp(1j * 0.10 * (mag ** 2))
    iq_syms = comp_syms + 0.042 * np.conj(comp_syms)
    n_bad = (rng.standard_normal(360) + 1j * rng.standard_normal(360)) * (0.068 / np.sqrt(2.0))
    pts_bad = iq_syms + n_bad
    return grid, pts_good, pts_bad


def draw_hud_on_frame(
    img: Image.Image,
    fr: int,
    s1: dict,
    sim: dict,
    hil: dict,
    traj: list[dict],
    psd_rows: list[dict],
    clouds: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> Image.Image:
    rgba = img.convert("RGBA")
    ov = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
    drw = ImageDraw.Draw(ov)

    f_title = load_font(20, bold=True)
    f_sub   = load_font(15, bold=True)
    f_mono  = load_font(14, bold=False)
    f_small = load_font(13, bold=False)

    sec = (fr - 1) / 24.0
    act_idx = min((fr - 1) // 240, 5)
    wp_idx  = min(int((fr - 1) * len(traj) / 1440.0), len(traj) - 1)
    wp      = traj[wp_idx]

    act_titles = [
        "ACT I (0-10s): NOMINAL 3.5 GHz (n78) AIRBORNE UAV RELAY -> GROUND ROBOT 200 MHz 256-QAM MISSION",
        "ACT II (10-20s): AMPLEON GaN PA THERMAL (88-92C) & I/Q DRIFT -> SPECTRAL REGROWTH & BASELINE SAFE-STOP!",
        "ACT III (20-30s): AUTONOMOUS RF CONTROLLER -> 52x52 CHOLESKY SOLVE -> AUP-ZU3 DVR-52 SELF-HEALING!",
        "ACT IV (30-40s): 52-TAP WIDELY-LINEAR DECOMPOSED VECTOR ROTATION (DVR-52, ZHU TMTT 2015) SPECTRUM",
        "ACT V (40-50s): LIVE PHYSICAL AUP-ZU3 (XCZU3EG) — 288 MULTS, 128b AXI-DMA & 100 OPERATING POINTS",
        "ACT VI (50-60s): HONEST LATENCY BREAKDOWN, SATURATION BOUNDS, & FULL 43.11 m MISSION COMPLETION",
    ]

    drw.rounded_rectangle([24, 18, 1896, 92], radius=10, fill=(8, 14, 24, 208), outline=(45, 220, 145, 215), width=2)
    drw.text((40, 26), "RFTWIN6G: DIFFERENTIABLE 3.5 GHz GaN RF HARDWARE TWIN & SELF-HEALING AUP-ZU3 FPGA PHYSICAL AI", font=f_title, fill=(238, 248, 255, 255))
    drw.text((40, 56), act_titles[act_idx], font=f_sub, fill=(255, 188, 78, 255))
    drw.text((1685, 56), f"T = {sec:05.2f} / 60.00 s", font=f_sub, fill=(115, 250, 175, 255))

    mp = s1["measured_pa_fit"]
    b1 = s1["apa_200mhz_test_benchmark"]
    m6 = s1["mission_6config_summary"]

    drw.rounded_rectangle([24, 830, 1085, 1058], radius=10, fill=(8, 14, 24, 204), outline=(70, 145, 195, 195), width=2)
    drw.text((40, 840), "[MEASURED 3.5 GHz GaN PA DATASET (OpenDPDv2 APA_200MHz) + SIONNA RT 2.2 MISSION]", font=f_sub, fill=(95, 215, 255, 255))
    drw.text(
        (40, 864),
        f"3.5 GHz Ampleon GaN (200M): Twin Test NMSE={mp['test_modeling_nmse_db']:.2f} dB | Raw PA NMSE={b1['no_dpd_measured_capture']['nmse_db']:.2f} dB -> Q2.13 DVR-52={b1['dvr52_dpd_q213_fpga']['nmse_db']:.2f} dB",
        font=f_mono, fill=(225, 235, 245, 255),
    )
    drw.text(
        (40, 886),
        f"Waypoint {wp_idx:02d}/29 Telemetry  : PA Temp={wp['pa_temp_c']:.1f} C | Drive={wp['compression_drive_db']:+.2f} dB | I/Q Skew={wp['iq_phase_deg']:.2f} deg | Range={wp['slant_range_m']:.1f} m",
        font=f_mono, fill=(255, 214, 125, 255),
    )
    drw.text(
        (40, 908),
        f"Mission 256-QAM Outcome   : No-DPD={m6['impaired_no_dpd']['safe_stop_waypoints']}/30 Stops (BLER {m6['impaired_no_dpd']['packet_bler']*100:.1f}%) -> AUP-ZU3 DVR-52=0/30 Stops (EVM {m6['adaptive_dvr52_fpga_q213']['median_evm_pct']:.2f}%, 43.11 m)",
        font=f_mono, fill=(135, 255, 180, 255),
    )

    drw.text((40, 940), "[MEASURED PHYSICAL ZYNQ ULTRASCALE+ SILICON DOMAIN — LIVE REAL DIGITAL AUP-ZU3]", font=f_sub, fill=(115, 255, 158, 255))
    drw.text(
        (40, 964),
        f"Silicon ID & Utilization  : CSU_IDCODE={hil['csu_idcode']} | DSP48E2={hil['post_impl_dsp48e2_used']}/360 ({hil['post_impl_dsp48e2_pct']:.1f}%) | Fclk={hil['pl_clock_mhz']:.1f} MHz (WNS {hil['wns_ns']:+.3f} ns)",
        font=f_mono, fill=(225, 245, 230, 255),
    )
    drw.text(
        (40, 986),
        f"100 Distinct RF Op-Points : {hil['distinct_rf_operating_points_passed']}/100 Unique CRCs ({hil['verified_int16_output_words_total']:,} Int16 Words, 0 Mismatches) | Frame0={hil['frame0_fpga_crc32']}",
        font=f_mono, fill=(225, 245, 230, 255),
    )
    lb = hil["latency_breakdown_us"]
    drw.text(
        (40, 1008),
        f"Separated Timing Audit    : Capture={lb['coupler_observation_window_4096_at_983p04msps_us']:.2f} us | A53 Chol52={lb['host_a53_cholesky52_ila_solve_us']:.1f} us | WtDMA={lb['inband_13beat_dma_weight_update_us']:.3f} us | PL DMA={hil['fpga_dma_latency_us']:.2f} us ({hil['speedup_vs_cached_neon']}x NEON)",
        font=f_mono, fill=(130, 255, 170, 255),
    )

    bx0, by0, bx1, by1 = 1485, 780, 1896, 1058
    drw.rounded_rectangle([bx0, by0, bx1, by1], radius=10, fill=(8, 14, 24, 210), outline=(255, 165, 60, 195), width=2)

    grid, pts_good, pts_bad = clouds
    if act_idx in (0, 1, 2):
        is_deg = (act_idx == 1)
        pts = pts_bad if is_deg else pts_good
        p_col = (255, 95, 75, 230) if is_deg else (85, 248, 155, 235)
        evm_now = wp["impaired_no_dpd"]["evm_pct"] if is_deg else wp["adaptive_dvr52_fpga_q213"]["evm_pct"]
        st_lbl = "UNCOMPENSATED: SAFE-STOP!" if is_deg else "SELF-HEALED Q2.13 DVR-52: OK"
        drw.text((bx0 + 14, by0 + 10), "LIVE 3.5 GHz 256-QAM RELAY", font=f_sub, fill=(255, 195, 88, 255))
        drw.text((bx0 + 14, by0 + 32), f"{st_lbl} (EVM {evm_now:.2f}%)", font=f_small, fill=p_col)
        cx0, cy0, rad = (bx0 + bx1) // 2, by0 + 158, 88
        drw.rectangle([cx0 - rad - 10, cy0 - rad - 10, cx0 + rad + 10, cy0 + rad + 10], outline=(85, 115, 145, 185), width=1)
        for g_pt in grid:
            gx = cx0 + int((g_pt.real / 1.48) * rad)
            gy = cy0 - int((g_pt.imag / 1.48) * rad)
            drw.point((gx, gy), fill=(110, 130, 150, 140))
        for pt in pts:
            px = cx0 + int((pt.real / 1.48) * rad)
            py = cy0 - int((pt.imag / 1.48) * rad)
            if (cx0 - rad - 8) <= px <= (cx0 + rad + 8) and (cy0 - rad - 8) <= py <= (cy0 + rad + 8):
                drw.ellipse([px - 1, py - 1, px + 2, py + 2], fill=p_col)
    elif act_idx == 3:
        drw.text((bx0 + 14, by0 + 10), "APA_200MHz 3.5 GHz PSD (dB)", font=f_sub, fill=(95, 215, 255, 255))
        drw.text((bx0 + 14, by0 + 32), "Red: Raw PA | Green: Q2.13 DVR-52", font=f_small, fill=(135, 255, 180, 255))
        px0, py0, pw, ph = bx0 + 20, by0 + 64, 370, 188
        drw.rectangle([px0, py0, px0 + pw, py0 + ph], outline=(85, 115, 145, 185), width=1)
        step_s = max(len(psd_rows) // 180, 1)
        raw_xy, dpd_xy = [], []
        for r in psd_rows[::step_s]:
            fm = float(r["freq_mhz"])
            if -450.0 <= fm <= 450.0:
                xx = px0 + int(((fm + 450.0) / 900.0) * pw)
                y_r = py0 + ph - int(((min(max(float(r["measured_pa_db"]), -65.0), 2.0) + 65.0) / 67.0) * ph)
                y_d = py0 + ph - int(((min(max(float(r["fpga_dvr52_db"]), -65.0), 2.0) + 65.0) / 67.0) * ph)
                raw_xy.append((xx, y_r))
                dpd_xy.append((xx, y_d))
        if len(raw_xy) >= 2:
            drw.line(raw_xy, fill=(255, 95, 75, 235), width=2)
            drw.line(dpd_xy, fill=(65, 245, 155, 245), width=2)
    else:
        drw.text((bx0 + 14, by0 + 10), "AUP-ZU3 4,096-SMP LATENCY", font=f_sub, fill=(115, 255, 158, 255))
        neon_u = float(hil["arm_cached_neon_simd_us"])
        chol_u = float(lb["host_a53_cholesky52_ila_solve_us"])
        fpga_u = float(hil["fpga_dma_latency_us"])
        max_u  = max(neon_u, chol_u, fpga_u)
        bars = [
            (f"A53 NEON (L1/L2$) : {neon_u:.1f} us", neon_u, (235, 90, 85, 240)),
            (f"A53 52x52 Cholesky: {chol_u:.1f} us", chol_u, (245, 185, 75, 235)),
            (f"ZU3 128b AXI-DMA  : {fpga_u:.2f} us ({hil['speedup_vs_cached_neon']}x)", fpga_u, (55, 235, 165, 255)),
        ]
        for bi, (blbl, val, bcol) in enumerate(bars):
            yy = by0 + 50 + bi * 68
            drw.text((bx0 + 18, yy), blbl, font=f_small, fill=(235, 242, 250, 255))
            bw = max(int((min(val, max_u) / max_u) * 365), 8)
            drw.rectangle([bx0 + 18, yy + 22, bx0 + 18 + bw, yy + 44], fill=bcol)

    return Image.alpha_composite(rgba, ov).convert("RGB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag-only", action="store_true")
    ap.add_argument("--samples", type=int, default=14)
    ap.add_argument("--chunk-size", type=int, default=180)
    ap.add_argument("--out-mp4", type=str, default=str(DOWNLOADS_MP4))
    args = ap.parse_args()
    out_mp4 = Path(args.out_mp4)

    render_script = HERE / "render_rftwin6g_60s_cycles.py"
    tmp_root = Path(tempfile.gettempdir()) / "rftwin6g_60s_film_work"
    optix_cache = tmp_root / "optix_cache"
    optix_cache.mkdir(parents=True, exist_ok=True)
    os.environ["OPTIX_CACHE_PATH"] = str(optix_cache)
    raw_dir  = tmp_root / "raw_frames"
    hud_dir  = tmp_root / "hud_frames"
    diag_dir = tmp_root / "diag_stills"
    raw_dir.mkdir(parents=True, exist_ok=True)
    hud_dir.mkdir(parents=True, exist_ok=True)
    diag_dir.mkdir(parents=True, exist_ok=True)

    if args.diag_only:
        for d_fr in (120, 360, 840, 1080):
            subprocess.run([
                str(BLENDER_EXE), "-b", "-P", str(render_script),
                "--", "--out-dir", str(diag_dir), "--samples", str(args.samples), "--single", str(d_fr),
            ], check=True)
        print(f"[RFTwin6G-Film] Diagnostic stills saved in {diag_dir}", flush=True)
        return

    t0 = time.time()
    total_frames = 1440
    for s_fr in range(1, total_frames + 1, args.chunk_size):
        e_fr = min(s_fr + args.chunk_size - 1, total_frames)
        if all((raw_dir / f"frame_{k:04d}.png").exists() for k in range(s_fr, e_fr + 1)):
            print(f"[RFTwin6G-Film] Chunk {s_fr}..{e_fr} already rendered, skipping...", flush=True)
            continue
        print(f"[RFTwin6G-Film] Launching RTX 4070 OptiX chunk {s_fr}..{e_fr} ({args.samples} samples + OptiX Denoiser)...", flush=True)
        subprocess.run([
            str(BLENDER_EXE), "-b", "-P", str(render_script),
            "--", "--out-dir", str(raw_dir), "--start", str(s_fr), "--end", str(e_fr), "--samples", str(args.samples),
        ], check=True)

    s1   = json.loads((STAGE1_EXP / "rftwin6g_stage1_summary.json").read_text(encoding="utf-8"))
    sim  = json.loads((SIM_EXP / "simulink_dvr52_verification.json").read_text(encoding="utf-8"))
    hil  = json.loads((HIL_EXP / "hil_dvr52_silicon_summary.json").read_text(encoding="utf-8"))
    traj = json.loads((STAGE1_EXP / "mission_trajectory_6configs.json").read_text(encoding="utf-8"))
    with (STAGE1_EXP / "apa200mhz_psd_comparison.csv").open("r", encoding="utf-8") as fp:
        psd_rows = list(csv.DictReader(fp))
    clouds = precompute_256qam_clouds()

    print("[RFTwin6G-Film] Compositing 1,440 6-Act Triple-Domain Telemetry HUD frames...", flush=True)
    for fr in range(1, total_frames + 1):
        with Image.open(raw_dir / f"frame_{fr:04d}.png") as im:
            out_im = draw_hud_on_frame(im, fr, s1, sim, hil, traj, psd_rows, clouds)
            out_im.save(hud_dir / f"hud_{fr:04d}.png", compress_level=1)
            if fr in (120, 360, 840, 1080):
                out_im.save(tmp_root / f"verify_rftwin6g_hud_{fr:04d}.png")

    ffmpeg_exe = find_ffmpeg()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        ffmpeg_exe, "-y",
        "-framerate", "24",
        "-i", str(hud_dir / "hud_%04d.png"),
        "-c:v", "libx264",
        "-preset", "slow",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_mp4),
    ], check=True)

    VID_DIR.mkdir(parents=True, exist_ok=True)
    repo_mp4 = VID_DIR / "rftwin6g_self_healing_uav_robot_aup_zu3_60s_1080p.mp4"
    repo_gif = VID_DIR / "rftwin6g_60s_showcase.gif"
    subprocess.run([
        ffmpeg_exe, "-y",
        "-i", str(out_mp4),
        "-c:v", "libx264",
        "-preset", "slow",
        "-crf", "24",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(repo_mp4),
    ], check=True)
    subprocess.run([
        ffmpeg_exe, "-y",
        "-i", str(out_mp4),
        "-vf", "setpts=0.18*PTS,fps=8,scale=680:-2:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4",
        "-loop", "0",
        str(repo_gif),
    ], check=True)

    shutil.rmtree(raw_dir, ignore_errors=True)
    shutil.rmtree(hud_dir, ignore_errors=True)
    print(
        f"[RFTwin6G-Film] COMPLETE in {time.time() - t0:.1f}s -> Master: {out_mp4} ({out_mp4.stat().st_size / 1e6:.1f} MB) | "
        f"Repo MP4: {repo_mp4.stat().st_size / 1e6:.2f} MB | Repo GIF: {repo_gif.stat().st_size / 1e6:.2f} MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
