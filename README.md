# HX5-D20 Robotic Hand — Precision Assembly Simulation Framework

A simulation framework for dexterous robotic manipulation using the ROBOTIS HX5-D20 
5-finger, 20-DoF robotic hand, focused on precision assembly tasks in manufacturing 
environments — specifically bolt tightening and loosening operations.

This project is being developed as part of a research paper.

---

## Research Overview

The core research question this project addresses:

> How can a 20-DoF dexterous robotic hand be simulated, controlled, and evaluated 
> for precision assembly tasks such as bolt tightening and loosening — and what 
> quality metrics meaningfully characterize its performance in such environments?

The ROBOTIS HX5-D20 hand serves as the experimental platform. The scientific 
contribution is the simulation architecture, task definition, control pipeline, 
and quality evaluation framework built on top of it — not the hand itself.

---

## Platform & Attribution

This repository builds upon the official ROBOTIS Hand ROS 2 packages:

- **Original ROS 2 Packages:** [ROBOTIS-GIT/robotis_hand](https://github.com/ROBOTIS-GIT/robotis_hand) by ROBOTIS Co., Ltd.
- **MuJoCo Menagerie:** [ROBOTIS-GIT/robotis_mujoco_menagerie](https://github.com/ROBOTIS-GIT/robotis_mujoco_menagerie) by ROBOTIS Co., Ltd.

These are used as simulation infrastructure in the same way research papers 
cite Gazebo, MoveIt2, or Isaac Sim as tools — not as contributions.

---

## Repository Structure

HX5-D20-Robotic-Hand-QA-Framework/
│
├── robotis_hand/                    # Meta-package
├── robotis_hand_description/        # URDF/xacro definitions, STL meshes, launch files
│   ├── urdf/                        # Xacro files (rev1 + rev2, left + right variants)
│   ├── meshes/                      # STL mesh files for all finger/palm links
│   ├── gazebo/                      # Gazebo-specific xacro extensions
│   ├── ros2_control/                # ros2_control hardware interface xacros
│   └── launch/                      # ROS 2 launch files
├── robotis_hand_bringup/            # Launch files to bring up the full hand stack
├── robotis_hand_moveit_config/      # MoveIt2 config: planning groups, kinematics solver
├── docker/                          # Docker image for reproducible environment
├── .github/workflows/               # CI/CD
│
├── simulation/                      # MuJoCo scene files and simulation scripts
│   ├── hx5_d20_right.xml            # MuJoCo model converted from URDF
│   ├── scene_stable.xml             # Stable base scene with actuators (Phase 1)
│   └── scene_assembly.xml           # Assembly task scene: table, bolts (Phase 2+)
│
├── scripts/                         # Python control and data collection scripts
│   └── (Phase 2+)
│
├── data/                            # Collected simulation data, logs
│   └── (Phase 3+)
│
└── docs/                            # Research documentation
├── PHASE1.md
└── PHASE2.md (coming)

---

## System Requirements

| Component | Version |
|-----------|---------|
| OS | Ubuntu 22.04 (Jammy) |
| ROS 2 | Humble Hawksbill |
| Python | 3.10 |
| MuJoCo | 3.6.0 |
| colcon | latest |
| GPU | Not required (Intel Arc / CPU rendering supported) |

---

## Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/Ashfak-Kausik/HX5-D20-Robotic-Hand-QA-Framework.git
cd HX5-D20-Robotic-Hand-QA-Framework
```

### 2. Source ROS 2
```bash
source /opt/ros/humble/setup.bash
```

### 3. Install MuJoCo
```bash
pip3 install mujoco --break-system-packages
```

### 4. Build ROS 2 description package
```bash
colcon build --packages-select robotis_hand_description --symlink-install
source install/setup.bash
```

### 5. Generate URDF from xacro
```bash
xacro robotis_hand_description/urdf/hx5_d20_rev2/hx5_d20_right.urdf.xacro \
  > /tmp/hx5_d20_right.urdf
```

### 6. Fix mesh paths and convert to MuJoCo XML
```bash
MESH_DIR="install/robotis_hand_description/share/robotis_hand_description/meshes/hx5_d20_rev2/hx5_d20_right"

python3 -c "
with open('/tmp/hx5_d20_right.urdf') as f: content = f.read()
content = content.replace(
    'package://robotis_hand_description/meshes/hx5_d20_rev2/hx5_d20_right//',
    './')
with open('${MESH_DIR}/hx5_d20_right.urdf', 'w') as f: f.write(content)
"

cd $MESH_DIR
python3 -c "
import mujoco
model = mujoco.MjModel.from_xml_path('./hx5_d20_right.urdf')
mujoco.mj_saveLastXML('./hx5_d20_right.xml', model)
"
```

### 7. Run the simulation
```bash
DISPLAY=:0 python3 -m mujoco.viewer --mjcf=simulation/scene_stable.xml
```

---

## Phase Status

| Phase | Description | Status |
|-------|-------------|--------|
| 1 | Environment setup, URDF pipeline, stable MuJoCo simulation | ✅ Complete |
| 2 | Assembly scene: table, bolt plate, screw geometry, fixed wrist mount | 🔄 In Progress |
| 3 | Control policy: tightening and loosening sequence scripting | ⏳ Planned |
| 4 | Data collection: torque, time, accuracy, repeatability metrics | ⏳ Planned |
| 5 | Analysis and paper writing | ⏳ Planned |

---

## Conference Target

**QUATIC 2026**
- Full name: 19th International Conference on the Quality of Information and Communications Technology
- Venue: Genova, Italy
- Dates: September 9–11, 2026
- Submission deadline: April 29, 2026
- Publisher: Springer LNCS
- Target track: Quality in the Age of AI / Verification, Validation and Testing
