"""Offline analysis of motion-free and paired T3 flat rollouts at 50 Hz.

Use rigid motion of one material point, not CoP travel. A stationary foot can
transfer load from heel to toe without sliding.
"""
import mujoco as mj
import numpy as np

from partymimic.acp.labels import MIN_HOLD
from partymimic.motion import CONTROL_DT


def sustained(loads):
    """Return both stance intervals and new contacts. The initial contact has unknown onset."""
    mask = np.zeros_like(loads, dtype=bool)
    for side, load in enumerate(loads.T):
        changes = np.diff(np.r_[False, load > 1., False].astype(np.int8))
        for start, end in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1), strict=True):
            if end - start >= MIN_HOLD:
                mask[start:end, side] = True
    return mask, np.nonzero(mask[1:] & ~mask[:-1])


def slip_speed(origin, rotation, cop):
    """Tangential speed on the floor, measured at the current tick's loaded point."""
    # Express the current CoP on the rigid foot, then locate that material
    # point in the preceding frame. This removes changes of pressure distribution.
    local = np.einsum("...ji,...j->...i", rotation[1:], cop[1:] - origin[1:])
    previous = origin[:-1] + np.einsum("...ij,...j->...i", rotation[:-1], local)
    return np.linalg.norm((cop[1:] - previous)[..., :2], axis=-1) / CONTROL_DT


def flat_gait(p, poses, centers, forces, expected=None):
    # FK is separate from the simulated state and never feeds back into the policy.
    d = mj.MjData(p.model)
    ids = [p.model.geom_bodyid[np.flatnonzero(p.groups == k)[0]] for k in (0, 1)]
    origin = np.empty((len(poses), 2, 3))
    rotation = np.empty((len(poses), 2, 3, 3))
    for i, qpos in enumerate(poses):
        d.qpos[:] = qpos
        mj.mj_kinematics(p.model, d)
        origin[i] = d.xpos[ids]
        rotation[i] = d.xmat[ids].reshape(2, 3, 3)
    stance, (ticks, sides) = sustained(np.asarray(forces)[:, :2])
    slide = slip_speed(origin, rotation, np.asarray(centers)[:, :2])
    active = slide[stance[1:] & stance[:-1]]
    changes = int(np.count_nonzero(np.diff(sides)))
    duration = (ticks[-1] - ticks[0]) * CONTROL_DT if len(ticks) else 0.
    result = dict(loaded_intervals=len(active), slip_m_s=float(active.mean()) if len(active) else None,
                  slip_p95_m_s=float(np.quantile(active, .95)) if len(active) else None,
                  footfalls=len(ticks), alternating=changes, double_support=float(stance.all(-1).mean()),
                  flight=float((~stance).all(-1).mean()),
                  cadence_spm=float(60 * (len(ticks)-1) / duration) if duration and len(ticks) >= 4 else None)
    if expected is not None:
        q, ref = poses[:, 7:], expected[:, 7:]
        def rms(x):
            return float(np.sqrt(np.mean(x*x)))
        # Two phase-independent diagnostics, alongside the time-aligned joint RMSE.
        result.update(mean_pose_rmse_rad=rms(q.mean(0)-ref.mean(0)),
                      joint_std_rmse_rad=rms(q.std(0)-ref.std(0)))
        # Use MJCF joint names, not assumed action indices. Include signed mean
        # offsets to identify persistent posture changes independent of step phase.
        result["joint_bias_rad"] = dict(zip(p.robot.joint_names, (q.mean(0)-ref.mean(0)).tolist(), strict=True))
        result["body_rmse_rad"] = {}
        for group, parts in (("legs", ("hip", "knee", "ankle")), ("waist", ("waist",)),
                             ("arms", ("shoulder", "elbow", "wrist"))):
            ids = [i for i, name in enumerate(p.robot.joint_names) if any(part in name for part in parts)]
            result["body_rmse_rad"][group] = rms(q[:, ids] - ref[:, ids])
    return result
