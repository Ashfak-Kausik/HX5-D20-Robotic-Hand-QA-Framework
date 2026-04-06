import mujoco
import mujoco.viewer
import numpy as np
import csv
import os
from datetime import datetime

MODEL_PATH = os.path.expanduser(
    "~/robotis_hand/simulation/scene_assembly.xml")

# Correct actuator indices from model inspection
IDX_J    = list(range(0, 20))   # finger joints j1-j20
IDX_TX   = 20
IDX_TY   = 21
IDX_TZ   = 22
IDX_BOLT = list(range(23, 27))  # bolt1-4

# Bolt world positions (x, y) — from mj_forward inspection
BOLTS = {
    "bolt1": {"xy": (-0.04,  0.04), "ctrl_idx": 23},
    "bolt2": {"xy": ( 0.04,  0.04), "ctrl_idx": 24},
    "bolt3": {"xy": (-0.04, -0.04), "ctrl_idx": 25},
    "bolt4": {"xy": ( 0.04, -0.04), "ctrl_idx": 26},
}

# Z offsets relative to hand mount (hand_base z=0.76)
# bolt heads at z=0.549, index tip at z=0.563 at rest
# so we need tz = -0.02 to bring fingers just above bolt head
HOVER_Z = -0.15   # above bolt
GRASP_Z = -0.22   # near contact

# Finger poses — 20 joints
# thumb(4) + index(4) + middle(4) + ring(4) + pinky(4)
OPEN_POSE = np.zeros(20)

# Pinch: thumb + index close around bolt head
# bolt head radius = 0.008m, fingers need to curl inward
PINCH_POSE = np.array([
    0.3,  -1.2,  0.6,  0.4,   # thumb (less aggressive)
    0.0,   1.2,  0.8,  0.5,   # index (controlled closing)
    0.0,   0.4,  0.2,  0.0,
    0.0,   0.4,  0.2,  0.0,
    0.0,   0.4,  0.2,  0.0,
])

# Logging
LOG_DIR  = os.path.expanduser("~/robotis_hand/data")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR,
    f"assembly_trial_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
log_rows = []

def log_state(model, data, phase, bolt, action):
    row = {
        "time":    round(float(data.time), 4),
        "phase":   phase,
        "bolt":    bolt,
        "action":  action,
        "hand_tx": round(float(data.qpos[model.joint('hand_tx').qposadr[0]]), 5),
        "hand_ty": round(float(data.qpos[model.joint('hand_ty').qposadr[0]]), 5),
        "hand_tz": round(float(data.qpos[model.joint('hand_tz').qposadr[0]]), 5),
    }
    for i in range(1, 21):
        row[f"j{i}"] = round(float(
            data.qpos[model.joint(f"finger_r_joint{i}").qposadr[0]]), 5)
    for i in range(1, 5):
        row[f"bolt{i}_rot"] = round(float(
            data.qpos[model.joint(f"bolt{i}_joint").qposadr[0]]), 5)
    # actuator forces
    for i in range(1, 21):
        row[f"f_j{i}"] = round(float(data.actuator_force[i-1]), 5)
    log_rows.append(row)

def set_hand(data, tx, ty, tz):
    data.ctrl[IDX_TX] = tx
    data.ctrl[IDX_TY] = ty
    data.ctrl[IDX_TZ] = tz

def set_fingers(data, pose):
    for i, v in enumerate(pose):
        data.ctrl[IDX_J[i]] = v

def set_bolt(data, idx, val):
    data.ctrl[IDX_BOLT[idx]] = val

def step(model, data, viewer, seconds):
    n = int(seconds / model.opt.timestep)
    for _ in range(n):
        mujoco.mj_step(model, data)
        viewer.sync()

def run(model, data, viewer):
    bolt_names = ["bolt1", "bolt2", "bolt3", "bolt4"]
    bolt_rot   = [0.0, 0.0, 0.0, 0.0]
    TIGHTEN    = -6.28   # one full CW turn
    LOOSEN     =  6.28   # one full CCW turn

    # ── PHASE 1: TIGHTEN ─────────────────────────────────────────────────
    print("\n=== PHASE 1: TIGHTENING ===")
    for idx, bname in enumerate(bolt_names):
        bx, by = BOLTS[bname]["xy"]
        print(f"  [{idx+1}/4] {bname}  target=({bx}, {by})")

        # Move to hover above bolt (open hand)
        print(f"        hover...")
        set_hand(data, bx + 0.005, by, HOVER_Z)
        set_fingers(data, OPEN_POSE)
        step(model, data, viewer, 1.5)
        log_state(model, data, "tighten", bname, "hover")

        # Lower to bolt head
        print(f"        lower...")
        set_hand(data, bx, by, GRASP_Z)
        step(model, data, viewer, 1.0)
        log_state(model, data, "tighten", bname, "lower")

        # Pre-grasp (align fingers BEFORE closing)
        set_fingers(data, OPEN_POSE * 0.5)  # half open
        step(model, data, viewer, 0.5)

        # Then close
        print(f"        grasp...")
        set_fingers(data, PINCH_POSE)
        step(model, data, viewer, 1.0)
        log_state(model, data, "tighten", bname, "grasp")

        # Tighten bolt
        print(f"        tighten...")
        bolt_rot[idx] += TIGHTEN
        set_bolt(data, idx, bolt_rot[idx])
        step(model, data, viewer, 2.0)
        log_state(model, data, "tighten", bname, "tighten")
        print(f"        bolt{idx+1} → {bolt_rot[idx]:.2f} rad")

        # Release and rise
        set_fingers(data, OPEN_POSE)
        set_hand(data, bx, by, HOVER_Z)
        step(model, data, viewer, 1.0)
        log_state(model, data, "tighten", bname, "release")

    # ── PAUSE ─────────────────────────────────────────────────────────────
    print("\n=== PAUSE 5s ===")
    set_hand(data, 0.0, 0.0, HOVER_Z)
    set_fingers(data, OPEN_POSE)
    step(model, data, viewer, 5.0)

    # ── PHASE 2: LOOSEN ───────────────────────────────────────────────────
    print("\n=== PHASE 2: LOOSENING ===")
    for idx, bname in reversed(list(enumerate(bolt_names))):
        bx, by = BOLTS[bname]["xy"]
        print(f"  [{4-idx}/4] {bname}  target=({bx}, {by})")

        print(f"        hover...")
        set_hand(data, bx + 0.005, by, HOVER_Z)
        set_fingers(data, OPEN_POSE)
        step(model, data, viewer, 1.5)
        log_state(model, data, "loosen", bname, "hover")

        print(f"        lower...")
        set_hand(data, bx, by, GRASP_Z)
        step(model, data, viewer, 1.0)
        log_state(model, data, "loosen", bname, "lower")

        print(f"        grasp...")
        set_fingers(data, PINCH_POSE)
        step(model, data, viewer, 1.0)
        log_state(model, data, "loosen", bname, "grasp")

        print(f"        loosen...")
        bolt_rot[idx] += LOOSEN
        set_bolt(data, idx, bolt_rot[idx])
        step(model, data, viewer, 2.0)
        log_state(model, data, "loosen", bname, "loosen")
        print(f"        bolt{idx+1} → {bolt_rot[idx]:.2f} rad")

        set_fingers(data, OPEN_POSE)
        set_hand(data, bx, by, HOVER_Z)
        step(model, data, viewer, 1.0)
        log_state(model, data, "loosen", bname, "release")

    # ── RETURN TO CENTRE ──────────────────────────────────────────────────
    print("\n=== COMPLETE — returning to centre ===")
    set_hand(data, 0.0, 0.0, HOVER_Z)
    set_fingers(data, OPEN_POSE)
    step(model, data, viewer, 2.0)

    # ── SAVE DATA ─────────────────────────────────────────────────────────
    if log_rows:
        with open(LOG_FILE, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=log_rows[0].keys())
            writer.writeheader()
            writer.writerows(log_rows)
        print(f"\n  Data → {LOG_FILE}")

def main():
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data  = mujoco.MjData(model)
    print("Settling physics (3s)...")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        step(model, data, viewer, 3.0)
        run(model, data, viewer)
        print("Done. Close viewer to exit.")
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()

if __name__ == "__main__":
    main()
