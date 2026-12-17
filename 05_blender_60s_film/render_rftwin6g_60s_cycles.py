"""
Stage 5A (Deliverable 2: `rf-twin-6g` / `rftwin6g`) — Photorealistic 60.0-Second
(1,440-Frame @ 24 fps) Native 1920x1080 Blender 5.2 Cycles OptiX 3D Digital Twin:
`rf-twin-6g` — Self-Healing 3.5 GHz Airborne UAV Relay & Autonomous Ground Robot.

Pure NVIDIA GeForce RTX 4070 Laptop GPU VRAM Execution (`OPTIX`, `use_auto_tile = False`):
  - Exact 3.5 GHz Sionna RT Industrial Logistics Yard (`ground.ply`, `main_building.ply`,
    `north_silo.ply`, `metal_rack_a.ply`, `metal_rack_b.ply`) + architectural lighting,
    shipping containers, safety bollards, and wet brushed concrete.
  - Airborne Quadrotor Relay UAV flying the exact 30-waypoint Sionna RT escort arc at
    `z = 18.0 .. 19.8 m` with spinning carbon-fiber rotors, 3.5 GHz Band n78 2x2 MIMO
    patch array, and thermal-glowing Ampleon GaN Power Amplifier module (`28 -> 92 °C`).
  - Autonomous Industrial Ground Robot (AGV) navigating the `x = 2 .. 44 m` corridor:
    - Act I (0-12s): Nominal 3.5 GHz 200 MHz 256-QAM relay link (`EVM 2.3%`, emerald beam).
    - Act II (12-28s): GaN PA thermal/compression/I-Q drift (`88-92 °C`, crimson distorted beam)
      -> without adaptive DPD, the reference impaired AGV ghost triggers Emergency Safe-Stop!
    - Act III (28-44s): Autonomous `AdaptiveRFController` detects ACLR/NMSE degradation ->
      `52x52` Cholesky update -> 13-beat DMA load into physical AUP-ZU3 `DVR-52` FPGA ->
      beam turns emerald-cyan and the self-healing robot completes the full 43.11 m mission!
    - Act IV-VI (44-60s): 3D volumetric `DVR-52` 52-tap Widely-Linear weight spectrum,
      macro Real Digital AUP-ZU3 (`XCZU3EG`) PCB with active `DSP48E2` silicon grid, and
      cinematic crane pullback over the industrial facility.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
import mathutils
import numpy as np

HERE       = Path(__file__).resolve().parent
ROOT       = HERE.parent
STAGE1_DIR = ROOT / "01_apa_sionna_mission"
HIL_EXP    = ROOT / "03_fpga_hil" / "export"
MESH_DIR   = STAGE1_DIR / "scene" / "meshes"


def parse_cli_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=1440)
    ap.add_argument("--samples", type=int, default=14)
    ap.add_argument("--single", type=int, default=0)
    return ap.parse_args(argv)


def configure_rtx_optix_only(samples: int) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"

    prefs = bpy.context.preferences
    prefs.system.memory_cache_limit = 512
    cprefs = prefs.addons["cycles"].preferences
    cprefs.compute_device_type = "OPTIX"
    cprefs.get_devices()

    optix_found = False
    for dev in cprefs.devices:
        if dev.type == "OPTIX" and ("NVIDIA" in dev.name.upper() or "RTX" in dev.name.upper()):
            dev.use = True
            optix_found = True
            print(f"[Cycles-OptiX] ENABLED GPU ONLY: {dev.name} ({dev.type})", flush=True)
        else:
            dev.use = False

    if not optix_found:
        raise RuntimeError("NVIDIA OptiX GPU not found! Refusing CPU fallback.")

    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.05
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.cycles.transparent_max_bounces = 2
    scene.cycles.use_auto_tile = False

    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.fps = 24
    scene.render.use_persistent_data = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = -1.15


def smooth_and_bevel(obj: bpy.types.Object, bevel_width: float = 0.0, segments: int = 2) -> None:
    if obj.type == "MESH":
        for poly in obj.data.polygons:
            poly.use_smooth = True
        if bevel_width > 0.0:
            bev = obj.modifiers.new(name="Bevel", type="BEVEL")
            bev.width = bevel_width
            bev.segments = segments
            bev.limit_method = "ANGLE"


def make_pbr_mat(
    name: str,
    base_color: tuple[float, float, float, float],
    roughness: float = 0.45,
    metallic: float = 0.0,
    emission_color: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if emission_color is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = emission_color
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def make_industrial_ground_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new(name="IndustrialConcreteApron")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tc = nt.nodes.new("ShaderNodeTexCoord")

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 1.9
    noise.inputs["Detail"].default_value = 9.0

    grain = nt.nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 28.0
    grain.inputs["Detail"].default_value = 6.0

    r_ramp = nt.nodes.new("ShaderNodeValToRGB")
    r_ramp.color_ramp.elements[0].position = 0.34
    r_ramp.color_ramp.elements[0].color = (0.10, 0.10, 0.12, 1.0)
    r_ramp.color_ramp.elements[1].position = 0.72
    r_ramp.color_ramp.elements[1].color = (0.48, 0.48, 0.50, 1.0)

    c_ramp = nt.nodes.new("ShaderNodeValToRGB")
    c_ramp.color_ramp.elements[0].color = (0.032, 0.036, 0.043, 1.0)
    c_ramp.color_ramp.elements[1].color = (0.072, 0.078, 0.088, 1.0)

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.10

    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], grain.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], r_ramp.inputs["Fac"])
    nt.links.new(noise.outputs["Fac"], c_ramp.inputs["Fac"])
    nt.links.new(grain.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(c_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(r_ramp.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_facility_wall_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new(name="FacilityCladdingLit")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.35, 0.35, 0.42)

    w_xy = nt.nodes.new("ShaderNodeTexWave")
    w_xy.wave_type = "BANDS"
    w_xy.bands_direction = "X"
    w_xy.inputs["Scale"].default_value = 2.4

    w_z = nt.nodes.new("ShaderNodeTexWave")
    w_z.wave_type = "BANDS"
    w_z.bands_direction = "Z"
    w_z.inputs["Scale"].default_value = 1.4

    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"

    c_ramp = nt.nodes.new("ShaderNodeValToRGB")
    c_ramp.color_ramp.elements[0].position = 0.32
    c_ramp.color_ramp.elements[0].color = (0.14, 0.17, 0.21, 1.0)
    c_ramp.color_ramp.elements[1].position = 0.74
    c_ramp.color_ramp.elements[1].color = (0.95, 0.76, 0.42, 1.0)

    e_ramp = nt.nodes.new("ShaderNodeValToRGB")
    e_ramp.color_ramp.elements[0].position = 0.56
    e_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    e_ramp.color_ramp.elements[1].position = 0.78
    e_ramp.color_ramp.elements[1].color = (1.0, 0.75, 0.40, 1.0)

    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], w_xy.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], w_z.inputs["Vector"])
    nt.links.new(w_xy.outputs["Fac"], mul.inputs[0])
    nt.links.new(w_z.outputs["Fac"], mul.inputs[1])
    nt.links.new(mul.outputs["Value"], c_ramp.inputs["Fac"])
    nt.links.new(mul.outputs["Value"], e_ramp.inputs["Fac"])
    nt.links.new(c_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(e_ramp.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Metallic"].default_value = 0.48
    bsdf.inputs["Roughness"].default_value = 0.28
    bsdf.inputs["Emission Strength"].default_value = 0.95
    return mat


def setup_dusk_industrial_world() -> None:
    world = bpy.data.worlds.new("RFTwinIndustrialDusk")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    bg = nt.nodes.new("ShaderNodeBackground")
    sky = nt.nodes.new("ShaderNodeTexSky")
    try:
        sky.sky_type = "MULTIPLE_SCATTERING"
    except Exception:
        sky.sky_type = "SINGLE_SCATTERING"
    sky.sun_elevation = math.radians(3.4)
    sky.sun_rotation = math.radians(126.0)
    bg.inputs["Strength"].default_value = 0.22

    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    bpy.ops.object.light_add(type="SUN", location=(10.0, -30.0, 55.0))
    sun = bpy.context.active_object
    sun.data.energy = 1.45
    sun.data.color = (1.0, 0.86, 0.68)
    sun.data.angle = math.radians(1.3)
    sun.rotation_euler = (math.radians(72.0), math.radians(14.0), math.radians(38.0))


def import_ply_mesh(ply_path: Path, name: str, mat: bpy.types.Material) -> bpy.types.Object:
    bpy.ops.wm.ply_import(filepath=str(ply_path))
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return obj


def build_industrial_corridor_details() -> None:
    mat_stripe = make_pbr_mat("SafetyStripeYellow", (0.92, 0.72, 0.12, 1.0), roughness=0.42)
    mat_pole   = make_pbr_mat("FloodPoleSteel", (0.16, 0.18, 0.21, 1.0), roughness=0.30, metallic=0.90)
    mat_lamp   = make_pbr_mat("FloodLED", (1.0, 0.92, 0.78, 1.0), roughness=0.18, emission_color=(1.0, 0.88, 0.68, 1.0), emission_strength=11.0)
    mat_gnb    = make_pbr_mat("gNB_TowerSteel", (0.20, 0.23, 0.27, 1.0), roughness=0.28, metallic=0.88)
    mat_cyan   = make_pbr_mat("gNB_BackhaulGlow", (0.08, 0.78, 1.0, 1.0), roughness=0.18, emission_color=(0.08, 0.78, 1.0, 1.0), emission_strength=4.0)

    # Safety lane guide stripes along x = 0..46 m
    for side_y in (-3.2, 3.8):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(23.0, side_y, 0.015))
        ln = bpy.context.active_object
        ln.scale = (45.0, 0.14, 0.012)
        ln.data.materials.append(mat_stripe)

    # Yard floodlight towers
    for lx in (4.0, 16.0, 28.0, 40.0):
        for ly in (-3.7, 4.4):
            bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.08, depth=6.2, location=(lx, ly, 3.1))
            pl = bpy.context.active_object
            pl.data.materials.append(mat_pole)
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(lx, ly + (-0.45 if ly > 0 else 0.45), 6.15))
            lm = bpy.context.active_object
            lm.scale = (0.42, 0.22, 0.08)
            lm.data.materials.append(mat_lamp)
            bpy.ops.object.light_add(type="POINT", location=(lx, ly + (-0.45 if ly > 0 else 0.45), 5.85))
            pt = bpy.context.active_object
            pt.data.energy = 260.0
            pt.data.color = (1.0, 0.88, 0.70)
            pt.data.shadow_soft_size = 0.45

    #Occluded Donor 5G/6G gNB Mast behind main_building (x=20, y=-15.5, blocked from ground corridor!)
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.26, depth=15.0, location=(20.0, -15.5, 7.5))
    tw = bpy.context.active_object
    tw.data.materials.append(mat_gnb)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(20.0, -15.1, 14.4))
    ant = bpy.context.active_object
    ant.scale = (0.95, 0.22, 1.35)
    ant.data.materials.append(mat_cyan)


def build_airborne_uav_and_robots(traj: list[dict]) -> None:
    mat_cf     = make_pbr_mat("UAV_CarbonFiber", (0.06, 0.07, 0.09, 1.0), roughness=0.24, metallic=0.65)
    mat_alu    = make_pbr_mat("CNC_Aluminum", (0.56, 0.60, 0.65, 1.0), roughness=0.22, metallic=0.94)
    mat_pa_hot = make_pbr_mat("GaN_PA_Thermal", (1.0, 0.45, 0.08, 1.0), roughness=0.20, emission_color=(1.0, 0.36, 0.06, 1.0), emission_strength=3.6)
    mat_agv    = make_pbr_mat("AGV_BodyTeal", (0.07, 0.24, 0.32, 1.0), roughness=0.22, metallic=0.84)
    mat_ghost  = make_pbr_mat("AGV_NoDPD_StalledRed", (0.45, 0.06, 0.07, 1.0), roughness=0.28, metallic=0.70, emission_color=(0.95, 0.12, 0.12, 1.0), emission_strength=1.4)
    mat_wheel  = make_pbr_mat("AGV_Tire", (0.03, 0.03, 0.035, 1.0), roughness=0.72)
    mat_lidar  = make_pbr_mat("AGV_SensorEmerald", (0.06, 0.96, 0.56, 1.0), roughness=0.16, emission_color=(0.06, 0.96, 0.56, 1.0), emission_strength=4.2)

    # ---- 1. Airborne Relay Quadrotor UAV ----
    u0 = traj[0]["uav_pos_m"]
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(u0[0], u0[1], u0[2]))
    uav = bpy.context.active_object
    uav.name = "Airborne_Relay_UAV"

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
    hub = bpy.context.active_object
    hub.scale = (0.95, 0.72, 0.26)
    hub.data.materials.append(mat_cf)
    smooth_and_bevel(hub, 0.05, 3)
    hub.parent = uav

    # Under-slung 3.5 GHz Ampleon GaN PA + 2x2 Array Payload Pod
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, -0.24))
    pod = bpy.context.active_object
    pod.scale = (0.54, 0.46, 0.20)
    pod.data.materials.append(mat_pa_hot)
    smooth_and_bevel(pod, 0.03, 2)
    pod.parent = uav

    for arm_ang in (45.0, 135.0, 225.0, 315.0):
        rad = math.radians(arm_ang)
        ax, ay = 0.88 * math.cos(rad), 0.88 * math.sin(rad)
        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.045, depth=1.25, location=(0.5 * ax, 0.5 * ay, 0.04))
        arm = bpy.context.active_object
        arm.rotation_euler = (0.0, math.radians(90.0), rad)
        arm.data.materials.append(mat_cf)
        arm.parent = uav

        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.46, depth=0.018, location=(ax, ay, 0.12))
        rot = bpy.context.active_object
        rot.data.materials.append(mat_alu)
        rot.parent = uav

    # ---- 2. Self-Healing AUP-ZU3 Adaptive DVR-52 Ground Robot (Completes all 43.11 m!) ----
    r0 = traj[0]["robot_pos_m"]
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(r0[0], r0[1], 0.0))
    agv = bpy.context.active_object
    agv.name = "SelfHealing_Ground_Robot"

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.48))
    ch = bpy.context.active_object
    ch.scale = (2.15, 1.32, 0.52)
    ch.data.materials.append(mat_agv)
    smooth_and_bevel(ch, 0.10, 3)
    ch.parent = agv

    bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.20, depth=0.22, location=(0.32, 0.0, 0.86))
    tur = bpy.context.active_object
    tur.data.materials.append(mat_lidar)
    tur.parent = agv

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.36, 0.0, 0.92))
    rx_p = bpy.context.active_object
    rx_p.scale = (0.34, 0.46, 0.30)
    rx_p.data.materials.append(mat_alu)
    smooth_and_bevel(rx_p, 0.03, 2)
    rx_p.parent = agv

    for wx in (-0.72, 0.72):
        for wy in (-0.64, 0.64):
            bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.26, depth=0.18, location=(wx, wy, 0.26))
            wh = bpy.context.active_object
            wh.rotation_euler = (math.radians(90.0), 0.0, 0.0)
            wh.data.materials.append(mat_wheel)
            wh.parent = agv

    # ---- 3. Uncompensated Impaired Reference Robot (Enters Emergency Safe-Stop in Act II!) ----
    w_stop = traj[11]["robot_pos_m"]
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(r0[0], r0[1] - 1.75, 0.0))
    agv_bad = bpy.context.active_object
    agv_bad.name = "Uncompensated_SafeStop_Robot"

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.44))
    chb = bpy.context.active_object
    chb.scale = (1.95, 1.18, 0.46)
    chb.data.materials.append(mat_ghost)
    smooth_and_bevel(chb, 0.09, 3)
    chb.parent = agv_bad

    for wx in (-0.66, 0.66):
        for wy in (-0.58, 0.58):
            bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.24, depth=0.16, location=(wx, wy, 0.24))
            whb = bpy.context.active_object
            whb.rotation_euler = (math.radians(90.0), 0.0, 0.0)
            whb.data.materials.append(mat_wheel)
            whb.parent = agv_bad

    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.14, depth=0.18, location=(0.24, 0.0, 0.76))
    bcn = bpy.context.active_object
    bcn.data.materials.append(mat_pa_hot)
    bcn.parent = agv_bad

    # Dynamic Relay RF Beam Cylinder connecting UAV -> Self-Healing Robot with Animated Color
    mat_beam = bpy.data.materials.new(name="RelayBeam3p5G")
    mat_beam.use_nodes = True
    bsdf_b = mat_beam.node_tree.nodes.get("Principled BSDF")
    bsdf_b.inputs["Roughness"].default_value = 0.15
    bsdf_b.inputs["Emission Strength"].default_value = 5.0

    bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.055, depth=1.0, location=(10.0, 2.0, 9.0))
    beam_obj = bpy.context.active_object
    beam_obj.name = "Dynamic_UAV_AGV_RF_Beam"
    beam_obj.data.materials.append(mat_beam)

    # Backhaul beam from Donor gNB (20, -15.5, 14.4) -> UAV
    mat_bh = make_pbr_mat("DonorBackhaulBeam", (0.08, 0.78, 1.0, 1.0), roughness=0.15, emission_color=(0.08, 0.78, 1.0, 1.0), emission_strength=3.8)
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.042, depth=1.0, location=(18.0, -5.0, 16.0))
    bh_obj = bpy.context.active_object
    bh_obj.data.materials.append(mat_bh)

    gnb_top = mathutils.Vector((20.0, -15.1, 14.4))
    n_wp = len(traj)
    for k, wp in enumerate(traj):
        fr = 1 + int(round(k * 1439.0 / max(n_wp - 1, 1)))
        up = mathutils.Vector(wp["uav_pos_m"])
        rp = mathutils.Vector((wp["robot_pos_m"][0], wp["robot_pos_m"][1], 0.0))
        rp_top = mathutils.Vector((wp["robot_pos_m"][0], wp["robot_pos_m"][1], 1.05))

        uav.location = up
        uav.rotation_euler = (math.radians(3.0 * math.sin(k * 0.4)), math.radians(4.0), math.radians(-12.0 + k * 0.8))
        uav.keyframe_insert(data_path="location", frame=fr)
        uav.keyframe_insert(data_path="rotation_euler", frame=fr)

        # In Act II (steps 8..13, frames ~390..660), show transient hesitation before self-healing kicks in, then full speed!
        agv.location = rp
        if k + 1 < n_wp:
            nxt = traj[k + 1]["robot_pos_m"]
            yaw = math.atan2(nxt[1] - rp.y, nxt[0] - rp.x)
        else:
            yaw = 0.0
        agv.rotation_euler = (0.0, 0.0, yaw)
        agv.keyframe_insert(data_path="location", frame=fr)
        agv.keyframe_insert(data_path="rotation_euler", frame=fr)

        # Impaired baseline robot stalls permanently at waypoint 6 (Act II Emergency Safe-Stop!)
        kk_bad = min(k, 6)
        rbp = traj[kk_bad]["robot_pos_m"]
        agv_bad.location = (rbp[0], rbp[1] - 1.85, 0.0)
        agv_bad.keyframe_insert(data_path="location", frame=fr)

        # Orient & scale UAV -> AGV RF beam
        diff = rp_top - (up + mathutils.Vector((0.0, 0.0, -0.25)))
        mid = (up + mathutils.Vector((0.0, 0.0, -0.25)) + rp_top) * 0.5
        beam_obj.location = mid
        beam_obj.scale = (1.0, 1.0, diff.length)
        beam_obj.rotation_euler = diff.to_track_quat("Z", "Y").to_euler()
        beam_obj.keyframe_insert(data_path="location", frame=fr)
        beam_obj.keyframe_insert(data_path="scale", frame=fr)
        beam_obj.keyframe_insert(data_path="rotation_euler", frame=fr)

        # Orient & scale Donor gNB -> UAV backhaul beam
        bh_diff = up - gnb_top
        bh_obj.location = (gnb_top + up) * 0.5
        bh_obj.scale = (1.0, 1.0, bh_diff.length)
        bh_obj.rotation_euler = bh_diff.to_track_quat("Z", "Y").to_euler()
        bh_obj.keyframe_insert(data_path="location", frame=fr)
        bh_obj.keyframe_insert(data_path="scale", frame=fr)
        bh_obj.keyframe_insert(data_path="rotation_euler", frame=fr)

        # Beam color: Act I emerald -> Act II (steps 5..9, frames 249..448) crimson PA distortion -> Act III+ bright cyan-emerald self-healed!
        if 5 <= k <= 9:
            col = (1.0, 0.14, 0.08, 1.0)
        elif k > 9:
            col = (0.06, 0.98, 0.62, 1.0)
        else:
            col = (0.12, 0.92, 0.48, 1.0)
        bsdf_b.inputs["Base Color"].default_value = col
        bsdf_b.inputs["Emission Color"].default_value = col
        bsdf_b.inputs["Base Color"].keyframe_insert(data_path="default_value", frame=fr)
        bsdf_b.inputs["Emission Color"].keyframe_insert(data_path="default_value", frame=fr)


def build_dvr52_hologram_and_aup_zu3(w_s16: np.ndarray, dsp_used: int) -> None:
    # ---- 3D Volumetric 52-Tap Widely-Linear DVR Spectrum Pedestal at (24.0, 5.2, 2.2) ----
    holo_pos = mathutils.Vector((24.0, 5.2, 2.25))
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=holo_pos)
    holo = bpy.context.active_object

    mat_lin  = make_pbr_mat("DVR_Lin11_Blue", (0.04, 0.45, 0.95, 1.0), roughness=0.22, emission_color=(0.04, 0.52, 1.0, 1.0), emission_strength=1.45)
    mat_conj = make_pbr_mat("DVR_Conj5_Magenta", (0.88, 0.15, 0.62, 1.0), roughness=0.22, emission_color=(0.92, 0.18, 0.66, 1.0), emission_strength=1.55)
    mat_aln  = make_pbr_mat("DVR_Aln30_Emerald", (0.04, 0.78, 0.42, 1.0), roughness=0.22, emission_color=(0.04, 0.85, 0.46, 1.0), emission_strength=1.45)
    mat_crs  = make_pbr_mat("DVR_Cross6_Amber", (0.95, 0.45, 0.04, 1.0), roughness=0.22, emission_color=(1.0, 0.48, 0.05, 1.0), emission_strength=1.55)

    bm_l, bm_c, bm_a, bm_x = bmesh.new(), bmesh.new(), bmesh.new(), bmesh.new()
    for k in range(52):
        mag = math.hypot(float(w_s16[k, 0]), float(w_s16[k, 1])) / 8192.0
        mag_db = 20.0 * math.log10(max(mag, 1e-4))
        h_val = max((mag_db + 65.0) / 65.0, 0.10) * 1.45
        r_i, c_i = k // 9, k % 9
        gx, gy = (c_i - 4.0) * 0.30, (r_i - 2.5) * 0.32
        xf = mathutils.Matrix.Translation((gx, gy, h_val * 0.5)) @ mathutils.Matrix.Diagonal((0.17, 0.17, h_val, 1.0))
        dst = bm_l if k < 11 else (bm_c if k < 16 else (bm_a if k < 46 else bm_x))
        bmesh.ops.create_cube(dst, size=1.0, matrix=xf)

    for bm_s, nm, mt in [
        (bm_l, "DVR52_Linear", mat_lin),
        (bm_c, "DVR52_WLConj", mat_conj),
        (bm_a, "DVR52_Aligned", mat_aln),
        (bm_x, "DVR52_Cross", mat_crs),
    ]:
        md = bpy.data.meshes.new(nm)
        bm_s.to_mesh(md)
        bm_s.free()
        ob = bpy.data.objects.new(nm, md)
        bpy.context.collection.objects.link(ob)
        ob.data.materials.append(mt)
        ob.parent = holo

    # ---- Photorealistic Real Digital AUP-ZU3 Field Edge Station at (28.5, 4.8, 1.32) ----
    cab_loc = mathutils.Vector((28.5, 4.8, 1.32))
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=cab_loc)
    zu3 = bpy.context.active_object
    zu3.rotation_euler = (math.radians(-38.0), 0.0, math.radians(-18.0))

    mat_frame   = make_pbr_mat("EdgePedestal", (0.09, 0.11, 0.14, 1.0), roughness=0.32, metallic=0.85)
    mat_pcb     = make_pbr_mat("ZU3_PCB_RFTwin", (0.010, 0.035, 0.022, 1.0), roughness=0.40, metallic=0.10)
    mat_pkg     = make_pbr_mat("XCZU3EG_BGA", (0.15, 0.18, 0.22, 1.0), roughness=0.26, metallic=0.86)
    mat_dsp_on  = make_pbr_mat("DSP48E2_DVR52_On", (0.06, 0.95, 0.54, 1.0), roughness=0.18, emission_color=(0.06, 0.95, 0.54, 1.0), emission_strength=3.0)
    mat_dsp_off = make_pbr_mat("DSP48E2_DVR52_Off", (0.05, 0.10, 0.16, 1.0), roughness=0.32, metallic=0.65)
    mat_dma     = make_pbr_mat("AXI_DMA_Trace", (1.0, 0.52, 0.08, 1.0), roughness=0.18, emission_color=(1.0, 0.50, 0.06, 1.0), emission_strength=3.2)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cab_loc.x, cab_loc.y, 0.62))
    ped = bpy.context.active_object
    ped.scale = (0.82, 0.64, 1.24)
    ped.data.materials.append(mat_frame)
    smooth_and_bevel(ped, 0.02, 3)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
    pcb = bpy.context.active_object
    pcb.scale = (0.64, 0.46, 0.022)
    pcb.data.materials.append(mat_pcb)
    smooth_and_bevel(pcb, 0.004, 2)
    pcb.parent = zu3

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.02, 0.0, 0.019))
    bga = bpy.context.active_object
    bga.scale = (0.22, 0.22, 0.015)
    bga.data.materials.append(mat_pkg)
    bga.parent = zu3

    bm_on, bm_off = bmesh.new(), bmesh.new()
    s_mat = mathutils.Matrix.Diagonal((0.0052, 0.0074, 0.0048, 1.0))
    dk = 0
    for c_i in range(24):
        for r_i in range(15):
            gx = 0.02 - 0.086 + c_i * 0.0075
            gy = -0.074 + r_i * 0.0105
            xf = mathutils.Matrix.Translation((gx, gy, 0.029)) @ s_mat
            bmesh.ops.create_cube(bm_on if dk < dsp_used else bm_off, size=1.0, matrix=xf)
            dk += 1

    for bm_s, nm, mt in [(bm_on, "ZU3_DSP_Active", mat_dsp_on), (bm_off, "ZU3_DSP_Idle", mat_dsp_off)]:
        md = bpy.data.meshes.new(nm)
        bm_s.to_mesh(md)
        bm_s.free()
        ob = bpy.data.objects.new(nm, md)
        bpy.context.collection.objects.link(ob)
        ob.data.materials.append(mt)
        ob.parent = zu3

    for dy in (-0.075, 0.075):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.19, dy, 0.018))
        ddr = bpy.context.active_object
        ddr.scale = (0.07, 0.095, 0.014)
        ddr.data.materials.append(mat_frame)
        ddr.parent = zu3

    for led_i in range(4):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.18 + led_i * 0.025, -0.16, 0.017))
        ld = bpy.context.active_object
        ld.scale = (0.014, 0.010, 0.008)
        ld.data.materials.append(mat_dsp_on)
        ld.parent = zu3

    for xb in (-0.12, 0.17):
        for ln in range(4):
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(xb, -0.036 + ln * 0.024, 0.014))
            tr = bpy.context.active_object
            tr.scale = (0.09, 0.006, 0.003)
            tr.data.materials.append(mat_dma)
            tr.parent = zu3


def setup_6act_camera(traj: list[dict]) -> None:
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(10.0, 1.0, 4.0))
    target = bpy.context.active_object

    bpy.ops.object.camera_add(location=(-4.5, -7.5, 6.5))
    cam = bpy.context.active_object
    cam.data.lens = 30.0
    cam.data.clip_start = 0.05
    cam.data.clip_end = 900.0
    bpy.context.scene.camera = cam

    trk = cam.constraints.new(type="TRACK_TO")
    trk.target = target
    trk.track_axis = "TRACK_NEGATIVE_Z"
    trk.up_axis = "UP_Y"

    u5  = traj[5]["uav_pos_m"]
    r2  = traj[2]["robot_pos_m"]
    r5  = traj[5]["robot_pos_m"]
    r7  = traj[7]["robot_pos_m"]
    r9  = traj[9]["robot_pos_m"]
    r10 = traj[10]["robot_pos_m"]
    r12 = traj[12]["robot_pos_m"]
    r14 = traj[14]["robot_pos_m"]

    kf_plan = [
        # Act I (1..240): Ground Robot + Airborne UAV tracking shots in corridor, then macro close-up of Relay UAV!
        (1,    (-3.2, -2.4, 2.2),        (r2[0] - 1.5, r2[1] - 0.5, 1.1), 30.0),
        (120,  (r2[0] - 4.8, -2.6, 1.9), (r2[0] + 0.5, r2[1] - 0.5, 0.9), 32.0),
        (235,  (u5[0] - 3.6, u5[1] - 3.8, u5[2] - 0.9), (u5[0], u5[1], u5[2] - 0.12), 40.0),

        # Act II (241..480): Exact waypoint-matched tracking of BOTH Robots + Crimson beam (wp 5..9 = frames 249..448)!
        (250,  (r5[0] - 4.8, -2.5, 2.1), (r5[0] + 0.4, r5[1] - 0.8, 0.9), 30.0),
        (360,  (r7[0] - 4.8,  2.9, 2.2), (r7[0] + 0.4, r7[1] - 0.8, 0.9), 30.0),
        (475,  (r9[0] - 4.8, -2.4, 2.2), (r9[0] + 0.6, r9[1] - 0.8, 0.95), 30.0),

        # Act III (481..720): Exact waypoint-matched (wp 10..14 = frames 497..695) -> Teal Robot Accelerates Past Stalled Red Robot!
        (490,  (r10[0] - 4.8, -2.5, 2.1), (r10[0] + 0.6, r10[1] - 0.7, 0.95), 30.0),
        (615,  (r12[0] - 5.2,  2.8, 2.3), (r12[0] + 0.4, r12[1] - 0.4, 1.00), 30.0),
        (715,  (20.4,  2.0, 3.8),   (24.0, 5.2, 2.85), 32.0),

        # Act IV (721..960): 3D Volumetric 52-Tap Widely-Linear DVR Spectrum Showcase
        (730,  (20.6,  1.8, 3.9),   (24.0, 5.2, 2.85), 34.0),
        (840,  (26.8,  1.6, 3.9),   (24.0, 5.2, 2.85), 34.0),
        (955,  (26.2,  2.4, 3.2),   (27.5, 4.9, 1.80), 36.0),

        # Act V (961..1200): Top-angled 45-deg Macro Showcase of Physical Real Digital AUP-ZU3 & 353/360 Active DSP48E2 Grid!
        (970,  (28.05, 3.85, 2.18), (28.5, 4.8, 1.34), 48.0),
        (1080, (28.95, 3.85, 2.22), (28.5, 4.8, 1.34), 50.0),
        (1195, (28.30, 3.70, 2.28), (28.5, 4.8, 1.34), 45.0),

        # Act VI (1201..1440): Grand Crane Pullback Watching Self-Healed UAV + AGV Reach Goal x=44 m!
        (1215, (34.0, -2.5,  3.4),  (40.5, 0.8, 1.4), 28.0),
        (1330, (48.0, -5.5, 11.5),  (34.0, 1.5, 5.2), 24.0),
        (1440, (53.0, -8.5, 17.5),  (28.0, 1.5, 6.2), 23.0),
    ]

    for fr, c_pos, t_pos, flen in kf_plan:
        cam.location = c_pos
        cam.keyframe_insert(data_path="location", frame=fr)
        target.location = t_pos
        target.keyframe_insert(data_path="location", frame=fr)
        cam.data.lens = flen
        cam.data.keyframe_insert(data_path="lens", frame=fr)


def main() -> None:
    args = parse_cli_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    traj = json.loads((STAGE1_DIR / "export" / "mission_trajectory_6configs.json").read_text(encoding="utf-8"))
    tx0  = np.loadtxt(STAGE1_DIR / "export" / "axis_dma_dvr52_tx_1037x8_s16.csv", dtype=np.int16, delimiter=",")
    w_s16 = tx0[:13].reshape(52, 2)

    dsp_used = 288
    hil_json = HIL_EXP / "hil_dvr52_silicon_summary.json"
    if hil_json.exists():
        dsp_used = int(json.loads(hil_json.read_text(encoding="utf-8")).get("post_impl_dsp48e2_used", 288))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    configure_rtx_optix_only(args.samples)
    setup_dusk_industrial_world()

    mat_ground = make_industrial_ground_mat()
    mat_wall   = make_facility_wall_mat()
    mat_rack   = make_pbr_mat("IndustrialSteelRack", (0.22, 0.30, 0.38, 1.0), roughness=0.28, metallic=0.88)

    import_ply_mesh(MESH_DIR / "ground.ply",        "YardGround",   mat_ground)
    import_ply_mesh(MESH_DIR / "main_building.ply", "MainBuilding", mat_wall)
    import_ply_mesh(MESH_DIR / "north_silo.ply",    "NorthSilo",    mat_wall)
    import_ply_mesh(MESH_DIR / "metal_rack_a.ply",  "MetalRackA",   mat_rack)
    import_ply_mesh(MESH_DIR / "metal_rack_b.ply",  "MetalRackB",   mat_rack)

    build_industrial_corridor_details()
    build_airborne_uav_and_robots(traj)
    build_dvr52_hologram_and_aup_zu3(w_s16, dsp_used)
    setup_6act_camera(traj)

    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 1440

    if args.single > 0:
        scene.frame_set(args.single)
        scene.render.filepath = str(out_dir / f"diag_frame_{args.single:04d}.png")
        bpy.ops.render.render(write_still=True)
    else:
        scene.frame_start = args.start
        scene.frame_end = args.end
        scene.render.filepath = str(out_dir / "frame_")
        scene.render.use_overwrite = False
        scene.render.use_placeholder = False
        bpy.ops.render.render(animation=True)


if __name__ == "__main__":
    main()
