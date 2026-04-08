"""
scene_utils.py
==============
Pure geometry utilities for the HX5-D20 assembly scene.
NO simulation loop, NO actuator commands.

Run this FIRST to verify that all positions are correct before any movement.

Usage:
    python3 scripts/scene_utils.py

Expected output:
    - Bolt world positions (verify against your XML mentally)
    - Hand base rotation matrix (so you know exactly how slide joints map to world)
    - Fingertip world positions at rest pose
    - Required slide-joint targets to place index tip above bolt 1
    - Distance from each fingertip to bolt 1 at rest
"""

import mujoco
import numpy as np
import os

# ---------------------------------------------------------------------------
# PATH SETUP
# ---------------------------------------------------------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT   = os.path.dirname(SCRIPT_DIR)
SCENE_XML   = os.path.join(REPO_ROOT, "simulation", "scene_assembly.xml")


# ---------------------------------------------------------------------------
# LOAD MODEL (passive — no simulation, just kinematics)
# ---------------------------------------------------------------------------

def load_model():
    model = mujoco.MjModel.from_xml_path(SCENE_XML)
    data  = mujoco.MjData(model)
    # Forward kinematics only — put everything in rest pose
    mujoco.mj_kinematics(model, data)
    return model, data


# ---------------------------------------------------------------------------
# 1. BOLT WORLD POSITIONS
# ---------------------------------------------------------------------------

def get_bolt_positions(model, data):
    """
    Returns dict: bolt_name -> world xyz of bolt HEAD (top of bolt1_head geom).

    bolt_plate is at z=0.51
    each bolt body is offset by [±0.04, ±0.04, 0.005]
    bolt head geom center is at pos z=0.034 within bolt body
    so bolt head world z = 0.51 + 0.005 + 0.034 = 0.549
    """
    bolt_names = ["bolt1", "bolt2", "bolt3", "bolt4"]
    positions  = {}

    for name in bolt_names:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id == -1:
            raise RuntimeError(f"Body '{name}' not found in model. Check XML.")

        # data.xpos[body_id] = world position of body origin
        body_world = data.xpos[body_id].copy()

        # The bolt head geom is at local pos [0, 0, 0.034] inside the bolt body
        # We add that offset (bolt bodies have no rotation, so it's just +z)
        bolt_head_world = body_world + np.array([0.0, 0.0, 0.034])
        positions[name] = bolt_head_world

    return positions


# ---------------------------------------------------------------------------
# 2. HAND BASE ROTATION MATRIX
# ---------------------------------------------------------------------------

def get_hand_rotation_matrix(model, data):
    """
    Returns the 3x3 rotation matrix of hand_base in world frame.

    This tells us how hand-local axes map to world axes.
    Slide joints hand_tx/ty/tz move along hand-local X/Y/Z.
    Each column of R is where that local axis points in world.
    """
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand_base")
    if body_id == -1:
        raise RuntimeError("Body 'hand_base' not found in model.")

    # data.xmat[body_id] is the 9-element row-major rotation matrix
    R = data.xmat[body_id].reshape(3, 3).copy()
    return R


def world_delta_to_slide_targets(delta_world, R):
    """
    Given a desired displacement in WORLD coordinates,
    compute the required slide joint targets (hand_tx, hand_ty, hand_tz).

    delta_world: np.array([dx, dy, dz]) in world frame
    R:           hand_base rotation matrix (3x3)

    Slide joints move along hand-local axes.
    hand-local axis i maps to world direction R[:, i].
    So:  delta_world = R @ delta_local
    =>   delta_local = R.T @ delta_world   (R is orthogonal, so inv = transpose)
    """
    delta_local = R.T @ delta_world
    return delta_local  # [tx, ty, tz] slide joint targets


# ---------------------------------------------------------------------------
# 3. FINGERTIP SITE WORLD POSITIONS
# ---------------------------------------------------------------------------

def get_fingertip_positions(model, data):
    """
    Returns dict: site_name -> world xyz, read directly from MuJoCo site data.
    This is ground truth — always use this, never compute manually.
    """
    site_names = ["thumb_tip_site", "index_tip_site"]
    positions  = {}

    for name in site_names:
        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
        if site_id == -1:
            raise RuntimeError(f"Site '{name}' not found in model. Check XML.")
        positions[name] = data.site_xpos[site_id].copy()

    return positions


# ---------------------------------------------------------------------------
# 4. DISTANCE CHECK
# ---------------------------------------------------------------------------

def fingertip_to_bolt_distance(fingertip_pos, bolt_pos):
    """Euclidean distance between a fingertip site and a bolt head."""
    return float(np.linalg.norm(fingertip_pos - bolt_pos))


# ---------------------------------------------------------------------------
# 5. COMPUTE SLIDE TARGETS TO REACH A BOLT
# ---------------------------------------------------------------------------

def compute_reach_targets(model, data, bolt_pos, finger="index", hover_z_offset=0.05):
    """
    Computes hand_tx/ty/tz slide joint targets such that the fingertip
    is positioned directly above the bolt at a hover height.

    finger:          "index" uses index_tip_site, "thumb" uses thumb_tip_site
    hover_z_offset:  how many metres above the bolt head to hover (world z)

    Returns:
        (tx, ty, tz)  — slide joint target values to command
    """
    R = get_hand_rotation_matrix(model, data)

    site_name   = "index_tip_site" if finger == "index" else "thumb_tip_site"
    fingertip   = get_fingertip_positions(model, data)[site_name]
    hand_origin = data.xpos[
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand_base")
    ].copy()

    # Target world position: above the bolt
    target_world = bolt_pos.copy()
    target_world[2] += hover_z_offset  # hover above bolt head

    # Current fingertip offset from hand_base origin
    # We want: hand_base_new_pos + R @ local_finger_offset = target_world
    # Since slide joints shift hand_base, and finger offset in local frame
    # stays the same, we need to shift hand_base by:
    #   delta_hand_world = target_world - fingertip_current_world
    # (because moving hand_base by delta moves all sites by the same delta)

    delta_world = target_world - fingertip

    # Convert world delta to slide joint space
    slide_targets = world_delta_to_slide_targets(delta_world, R)

    return slide_targets, target_world


# ---------------------------------------------------------------------------
# MAIN: VERIFICATION PRINTOUT
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  scene_utils.py — Geometry Verification")
    print("=" * 60)

    model, data = load_model()
    print(f"\n[OK] Model loaded: {SCENE_XML}")
    print(f"     nq={model.nq}  nv={model.nv}  nu={model.nu}  nsite={model.nsite}")

    # ── 1. Bolt positions ──────────────────────────────────────────
    print("\n── Bolt Head World Positions ──")
    bolts = get_bolt_positions(model, data)
    for name, pos in bolts.items():
        print(f"  {name}: [{pos[0]:+.4f}, {pos[1]:+.4f}, {pos[2]:+.4f}]")

    # Sanity check bolt1 manually:
    # bolt_plate z=0.51 + bolt1 body z=0.005 + head geom z=0.034 = 0.549
    # bolt1 x=-0.04, y=0.04
    expected_bolt1 = np.array([-0.04, 0.04, 0.549])
    err = np.linalg.norm(bolts["bolt1"] - expected_bolt1)
    status = "PASS" if err < 1e-4 else f"FAIL (err={err:.4f})"
    print(f"\n  [Sanity bolt1] Expected {expected_bolt1} → {status}")

    # ── 2. Hand rotation matrix ────────────────────────────────────
    print("\n── Hand Base Rotation Matrix (world frame) ──")
    R = get_hand_rotation_matrix(model, data)
    print(f"  R =\n{np.array2string(R, precision=4, suppress_small=True, prefix='      ')}")
    print("\n  Slide joint axes in world frame:")
    labels = ["hand_tx (local X)", "hand_ty (local Y)", "hand_tz (local Z)"]
    for i, label in enumerate(labels):
        print(f"    {label} → world [{R[0,i]:+.4f}, {R[1,i]:+.4f}, {R[2,i]:+.4f}]")

    # ── 3. Fingertip positions at rest ─────────────────────────────
    print("\n── Fingertip World Positions (rest pose, all joints = 0) ──")
    tips = get_fingertip_positions(model, data)
    for name, pos in tips.items():
        print(f"  {name}: [{pos[0]:+.4f}, {pos[1]:+.4f}, {pos[2]:+.4f}]")

    # ── 4. Distance to bolt 1 at rest ─────────────────────────────
    print("\n── Fingertip → Bolt 1 Distance (rest pose) ──")
    bolt1 = bolts["bolt1"]
    for name, pos in tips.items():
        d = fingertip_to_bolt_distance(pos, bolt1)
        print(f"  {name} to bolt1: {d:.4f} m")

    # ── 5. Required slide targets to hover index above bolt 1 ──────
    print("\n── Required Slide Targets: index hover above bolt 1 ──")
    slide, target = compute_reach_targets(
        model, data, bolt1, finger="index", hover_z_offset=0.05
    )
    print(f"  Target world pos (hover): [{target[0]:+.4f}, {target[1]:+.4f}, {target[2]:+.4f}]")
    print(f"  hand_tx target: {slide[0]:+.6f}")
    print(f"  hand_ty target: {slide[1]:+.6f}")
    print(f"  hand_tz target: {slide[2]:+.6f}")
    print(f"\n  (These are the values to command act_hand_tx/ty/tz)")

    # ── 6. Slide joint ranges check ────────────────────────────────
    print("\n── Slide Joint Range Check ──")
    slide_joint_names = ["hand_tx", "hand_ty", "hand_tz"]
    slide_labels       = ["tx", "ty", "tz"]
    all_in_range = True
    for i, (jname, slabel, sval) in enumerate(zip(slide_joint_names, slide_labels, slide)):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        lo  = model.jnt_range[jid, 0]
        hi  = model.jnt_range[jid, 1]
        ok  = lo <= sval <= hi
        flag = "OK" if ok else "OUT OF RANGE"
        print(f"  {slabel}: {sval:+.4f}  range=[{lo}, {hi}]  [{flag}]")
        if not ok:
            all_in_range = False

    if all_in_range:
        print("\n  [PASS] All slide targets are within joint limits.")
    else:
        print("\n  [WARN] Some targets are out of range — hover_z_offset may need adjustment.")

    print("\n" + "=" * 60)
    print("  Verification complete. If all checks passed,")
    print("  proceed to assembly_controller.py.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()