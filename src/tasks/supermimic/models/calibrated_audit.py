"""Read-back checks of the actual batched MuJoCo plant at startup."""
import torch

from .calibrated_actuator import CalibratedAnkleActuator
from .motor_calibration import ANKLE_REFERENCE, R2_PD, calibration_metadata, motor_for_joint, reflected_inertia


def audit_calibrated_plant(env):
  if env.foundation_config.physics_profile != "amp_r2_calibrated":
    raise ValueError("Audit requires calibrated R2 profile")
  random = env.foundation_config.randomization
  low, high = (.8, 1.2) if random else (1., 1.)
  result = {"passed": True, "calibration": calibration_metadata(), "randomization": random,
            "num_envs": env.num_envs, "actuators": []}
  robot = env.robot
  model = env.sim.model
  for wrapper in robot.actuators:
    a = wrapper.base_actuator
    motor = motor_for_joint(a.target_names[0])
    dofs = robot.indexing.joint_v_adr[a.target_ids]
    assert (model.dof_frictionloss[:, dofs] == 0).all()
    assert (model.dof_damping[:, dofs] == 0).all()
    draws = {}
    for name, center in (("motor_inertia", motor.inertia), ("coulomb_Nm", motor.coulomb),
                         ("viscous_Nms", motor.viscous)):
      values = getattr(a, name)
      assert torch.isfinite(values).all()
      assert ((values >= center * low - 1e-7) & (values <= center * high + 1e-7)).all()
      draws[name] = [float(values.min()), float(values.max())]
    gains = []
    for j, name in enumerate(a.target_names):
      axis = name.removeprefix("joint_left_").removeprefix("joint_right_")
      kp, kd = R2_PD[axis]
      for values, nominal in ((a.stiffness[:, j], kp), (a.damping[:, j], kd)):
        assert ((values >= nominal * low - 1e-4) & (values <= nominal * high + 1e-4)).all()
      joint = env.sim.mj_model.joint("robot/" + name)
      assert not env.sim.mj_model.jnt_actfrclimited[joint.id]
      gains.append({"joint": name, "nominal_kp_kd": [kp, kd]})
    for actuator in a._mjs_actuators:
      assert not env.sim.mj_model.actuator_forcelimited[actuator.id]
      assert not env.sim.mj_model.actuator_ctrllimited[actuator.id]
    if isinstance(a, CalibratedAnkleActuator):
      tr = a.transmission
      q = torch.tensor(ANKLE_REFERENCE, device=env.device).expand_as(tr.ratio)
      jac = tr.geometry.jacobian(q) * tr.ratio.unsqueeze(-1)
      diagonal = reflected_inertia(jac, a.motor_inertia).diagonal(dim1=-2, dim2=-1)
      expected = torch.empty_like(a.stiffness)
      expected[:, a.q_ids] = diagonal
      draws["transmission"] = {key: [float(getattr(tr,key).min()),float(getattr(tr,key).max())]
                               for key in ("ratio", "strength", "response_time")}
    else:
      expected = a.motor_inertia
    torch.testing.assert_close(model.dof_armature[:, dofs], expected, rtol=2e-6, atol=1e-8)
    result["actuators"].append({"motor": motor.model, "gains": gains, "draws": draws,
       "native_armature": [float(expected.min()), float(expected.max())]})
  return result
