"""BSRL-specific dynamics events shared with the SuperMimic environment."""

import torch
from mjlab.entity import Entity
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg


def randomize_r2_default_position(env, env_ids, half_width):
  """AMP randomizes target/observation offsets, not the CAD joint zero (qpos0)."""
  asset = env.scene["robot"]
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  if not hasattr(asset, "_r2_nominal_default_joint_pos"):
    asset._r2_nominal_default_joint_pos = asset.data.default_joint_pos.clone()
  nominal = asset._r2_nominal_default_joint_pos[env_ids]
  asset.data.default_joint_pos[env_ids] = nominal + torch.empty_like(nominal).uniform_(-half_width, half_width)
  action = env.action_manager.get_term("joint_pos")
  action._offset[env_ids] = asset.data.default_joint_pos[env_ids][:, action._target_ids]


def randomize_r2_transmission(env, env_ids, **ranges):
  from ..models.reduced_ankle import ReducedAnkleActuator
  for actuator in env.scene["robot"].actuators:
    base = getattr(actuator, "base_actuator", actuator)
    if isinstance(base, ReducedAnkleActuator):
      base.transmission.randomize(env_ids, **ranges)
      return
  raise ValueError("R2 transmission event requires the R2 ankle actuator")


def randomize_r2_delays(env, env_ids, lag_range):
  """One lag per AMP actuator group: large motors, hip yaw, parallel ankles."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  lags = {group: torch.randint(lag_range[0], lag_range[1] + 1,
          (len(env_ids),), device=env.device) for group in ("large", "yaw", "ankle")}
  for actuator in env.scene["robot"].actuators:
    name = actuator.target_names[0]
    group = "ankle" if "ankle" in name else "yaw" if "yaw" in name else "large"
    actuator.set_lags(lags[group], env_ids)


@requires_model_fields("dof_armature", "dof_frictionloss", "dof_damping",
                       recompute=RecomputeLevel.set_const_0)
def randomize_calibrated_parameters(env, env_ids, inertia_scale=(.8, 1.2),
                                    coulomb_scale=(.8, 1.2), viscous_scale=(.8, 1.2)):
  """Independent absolute motor-coordinate draws, after transmission ratio DR."""
  from ..models.calibrated_actuator import CalibratedAnkleActuator
  from ..models.motor_calibration import ANKLE_REFERENCE, motor_for_joint, reflected_inertia
  bounds = (inertia_scale, coulomb_scale, viscous_scale)
  for low, high in bounds:
    if not 0 < low <= high:
      raise ValueError("Calibrated parameter scales must be positive and ordered")
  asset = env.scene["robot"]
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  for wrapper in asset.actuators:
    actuator = wrapper.base_actuator
    motor = motor_for_joint(actuator.target_names[0])
    for values, nominal, interval in zip(
      (actuator.motor_inertia, actuator.coulomb_Nm, actuator.viscous_Nms),
      (motor.inertia, motor.coulomb, motor.viscous), bounds):
      values[env_ids] = nominal * torch.empty_like(values[env_ids]).uniform_(*interval)
    if isinstance(actuator, CalibratedAnkleActuator):
      tr = actuator.transmission
      q = torch.tensor(ANKLE_REFERENCE, device=env.device).expand_as(tr.ratio[env_ids])
      jac = tr.geometry.jacobian(q) * tr.ratio[env_ids].unsqueeze(-1)
      mapped = reflected_inertia(jac, actuator.motor_inertia[env_ids]).diagonal(dim1=-2, dim2=-1)
      armature = torch.empty((len(env_ids), len(actuator.target_names)), device=env.device)
      armature[:, actuator.q_ids] = mapped
    else:
      armature = actuator.motor_inertia[env_ids]
    dofs = asset.indexing.joint_v_adr[actuator.target_ids]
    env.sim.model.dof_armature[env_ids[:, None], dofs] = armature
    env.sim.model.dof_frictionloss[env_ids[:, None], dofs] = 0.
    env.sim.model.dof_damping[env_ids[:, None], dofs] = 0.


@requires_model_fields(
  "body_mass", "body_inertia", recompute=RecomputeLevel.set_const
)
def scale_body_mass_and_inertia(
  env,
  env_ids: torch.Tensor | None,
  scale_range: tuple[float, float],
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
  """Uniformly scale each body's mass and inertia as Bipedal_AMP does."""
  asset: Entity = env.scene[asset_cfg.name]
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
  else:
    env_ids = env_ids.to(env.device, dtype=torch.long)
  local_ids = asset_cfg.body_ids
  global_ids = asset.indexing.body_ids[local_ids]
  if global_ids.ndim == 0:
    global_ids = global_ids[None]
  scale = torch.empty(
    (len(env_ids), len(global_ids), 1), device=env.device
  ).uniform_(*scale_range)
  default_mass = env.sim.get_default_field("body_mass")[global_ids]
  default_inertia = env.sim.get_default_field("body_inertia")[global_ids]
  env.sim.model.body_mass[env_ids[:, None], global_ids] = default_mass * scale[..., 0]
  env.sim.model.body_inertia[env_ids[:, None], global_ids] = default_inertia * scale
