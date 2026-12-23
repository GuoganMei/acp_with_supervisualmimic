"""Build the T3 MuJoCo plant with the training contacts, actuators and solver."""

import numpy as np


def build_model(robot, boxes=(), *, passive_door=False, acp_box=False):
    import mujoco as mj
    from mjlab.scene import Scene

    from partymimic.env import make_scene_cfg, make_sim

    scene = Scene(make_scene_cfg(robot, 1), "cpu")
    for i, (pos, size) in enumerate(boxes):
        scene.spec.worldbody.add_geom(name=f"step_{i}", type=mj.mjtGeom.mjGEOM_BOX, pos=pos, size=size)
    if acp_box:
        body = scene.spec.worldbody.add_body(name="box58", mocap=True, pos=(0., 0., -10.))
        body.add_geom(name="support_box", type=mj.mjtGeom.mjGEOM_BOX, size=(.8, .4575, .29),
                      contype=1, conaffinity=1, condim=3, rgba=(.35, .48, .64, 1.))
    if passive_door:
        from partymimic.door import add_to_spec
        add_to_spec(scene.spec)
    model = scene.compile()
    make_sim(robot).mujoco.apply(model)
    names = [model.joint(i).name.split("/")[-1] for i in range(1, model.njnt - int(passive_door))]
    if names != list(robot.joint_names) or not np.array_equal(model.actuator_trnid[:, 0], np.arange(1, 28)):
        raise ValueError("T3 training plant joint or actuator order mismatch")
    return model
