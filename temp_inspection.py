import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path("/home/user/robotis_hand/simulation/scene_assembly.xml")
data  = mujoco.MjData(model)
mujoco.mj_kinematics(model, data)

bodies = ["hand_base", "finger_r_link4", "finger_r_link8", 
          "bolt_plate", "bolt1", "bolt2", "bolt3", "bolt4"]

print("=== WORLD POSITIONS (at rest, zero joints) ===")
for b in bodies:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b)
    print(f"  {b:20s}  {data.xpos[bid]}")

print("\n=== HAND BASE ROTATION MATRIX ===")
hand_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand_base")
print(data.xmat[hand_id].reshape(3,3))

print("\n=== ACTUATOR LIST ===")
for i in range(model.nu):
    print(f"  [{i:2d}] {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)}")