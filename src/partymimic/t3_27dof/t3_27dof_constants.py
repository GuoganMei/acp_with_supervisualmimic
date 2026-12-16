from __future__ import annotations

import json
import os
from pathlib import Path

import mujoco
import numpy as np
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from partymimic.dr import DomainRandCfg
from partymimic.motion import load_npz
from partymimic.robot import RobotSpec

REPO = Path(__file__).resolve().parents[3]
ASSET_DIR = Path(os.environ.get("PARTYMIMIC_T3_ASSET_DIR", REPO / "assets/t3_27dof"))
MJCF_PATH = ASSET_DIR / "t3_27.xml"
CONTROL = json.loads((ASSET_DIR / "control_metadata_1102233007.json").read_text())
BY_NAME = {name: i for i, name in enumerate(CONTROL["joint_names"])}
MODEL = mujoco.MjModel.from_xml_path(str(MJCF_PATH))
JOINT_NAMES = tuple(MODEL.joint(i).name for i in range(MODEL.njnt)
                    if MODEL.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE)
if len(JOINT_NAMES) != 27 or set(JOINT_NAMES) != set(BY_NAME):
    raise ValueError("T3 MJCF and control metadata must describe the same 27 joints")

TRACKED_BODIES = (
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "waist_yaw_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_roll_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_roll_link",
)
FOOT_GEOMS = r"^(left|right)_foot[2-8]_collision$"
DEFAULT_JOINT_POS = {n: CONTROL["default_joint_pos"][BY_NAME[n]] for n in JOINT_NAMES}
ARMATURE_BY_JOINT_TYPE = {
    "hip_pitch": 0.038,
    "hip_roll": 0.038,
    "hip_yaw": 0.021,
    "knee": 0.021,
    "waist_yaw": 0.021,
    "ankle_pitch": 0.014,
    "ankle_roll": 0.014,
    "shoulder_pitch": 0.007,
    "shoulder_roll": 0.007,
    "shoulder_yaw": 0.007,
    "elbow": 0.007,
    "wrist_pitch": 0.007,
    "wrist_roll": 0.007,
    "wrist_yaw": 0.007,
}


def get_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(MJCF_PATH))
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for pair in list(spec.pairs):
        if "floor" in (pair.geomname1, pair.geomname2):
            spec.delete(pair)
    spec.delete(spec.geom("floor"))
    for geom in spec.geoms:
        if geom.name.endswith("_collision"):
            geom.contype, geom.conaffinity, geom.group = 0, 1, 3
            geom.condim, geom.priority = 3, 1
            geom.friction[:] = [1.0, 0.005, 0.0001]
            geom.solref[:] = [0.02, 1.0]
            geom.solimp[:] = [0.9, 0.95, 0.001, 0.5, 2.0]
        elif geom.type == mujoco.mjtGeom.mjGEOM_MESH:
            geom.group = 2
    return spec


def get_robot_cfg() -> EntityCfg:
    actuators = tuple(
        BuiltinPositionActuatorCfg(
            target_names_expr=(n,), stiffness=CONTROL["joint_stiffness"][BY_NAME[n]],
            damping=CONTROL["joint_damping"][BY_NAME[n]], effort_limit=CONTROL["joint_effort"][BY_NAME[n]],
            armature=ARMATURE_BY_JOINT_TYPE[n.removeprefix("left_").removeprefix("right_").removesuffix("_joint")],
        ) for n in JOINT_NAMES
    )
    return EntityCfg(
        spec_fn=get_spec,
        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 0.9), joint_pos=DEFAULT_JOINT_POS, joint_vel={".*": 0.0}),
        articulation=EntityArticulationInfoCfg(actuators=actuators, soft_joint_pos_limit_factor=0.9),
    )


def _mirror_signs() -> tuple[float, ...]:
    data = mujoco.MjData(MODEL)
    mujoco.mj_kinematics(MODEL, data)
    reflection = np.array([1.0, -1.0, 1.0])
    signs = []
    for name in JOINT_NAMES:
        partner = name.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
        axis = reflection * data.xaxis[MODEL.joint(name).id]
        other = data.xaxis[MODEL.joint(partner).id]
        if np.allclose(other, -axis, atol=1e-6):
            signs.append(1.0)
        elif np.allclose(other, axis, atol=1e-6):
            signs.append(-1.0)
        else:
            raise ValueError(f"T3 joint axes are not mirror symmetric: {name}, {partner}")
    return tuple(signs)


SPEC = RobotSpec(
    name="t3_27dof", mjcf_path=str(MJCF_PATH), joint_names=JOINT_NAMES, tracked_bodies=TRACKED_BODIES,
    default_joint_pos=DEFAULT_JOINT_POS,
    action_scale={n: CONTROL["action_scale"][BY_NAME[n]] for n in JOINT_NAMES},
    com_body="torso_link", com_range=((-0.05, 0.05),) * 3, robot_cfg=get_robot_cfg,
    motion_dir=os.environ.get("PARTYMIMIC_T3_MOTION_DIR", str(REPO / "data/motions/t3_27dof_soma06/clips")),
    motion_glob="*.npz", load_motion=load_npz,
    dr=DomainRandCfg(friction_range=(0.5, 1.2), friction_geoms=FOOT_GEOMS, joint_offset={".*": 0.02}),
    mirror_sign=_mirror_signs(), njmax=500, nconmax=256,
)
