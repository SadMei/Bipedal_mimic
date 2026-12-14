"""mjlab adapter for AMP R2 analytical transmission and physical-step delays."""

from dataclasses import dataclass

import torch
from mjlab.actuator import DelayedActuator, DelayedActuatorCfg, IdealPdActuator, IdealPdActuatorCfg

from ..config.physics_cfg import R2_PD
from .r2_ankle_transmission import AnkleTransmission


@dataclass(kw_only=True)
class PhysicsStepDelayedActuatorCfg(DelayedActuatorCfg):
  def build(self, entity, target_ids, target_names):
    return PhysicsStepDelayedActuator(
      self, self.base_cfg.build(entity, target_ids, target_names)
    )


class PhysicsStepDelayedActuator(DelayedActuator):
  """Reset/kinematic forward writes must not advance delays or response lag."""

  def initialize(self, mj_model, model, data, device):
    super().initialize(mj_model, model, data, device)
    self._physics_step_pending = False
    self._last_effort = torch.zeros((data.nworld, len(self.target_names)), device=device)

  def begin_physics_step(self):
    self._physics_step_pending = True

  def compute(self, cmd):
    if self._physics_step_pending:
      self._physics_step_pending = False
      self._last_effort.copy_(super().compute(cmd))
    return self._last_effort

  def reset(self, env_ids=None):
    super().reset(env_ids)
    self._last_effort[slice(None) if env_ids is None else env_ids] = 0


@dataclass(kw_only=True)
class ReducedAnkleActuatorCfg(IdealPdActuatorCfg):
  physics_dt: float = 0.005
  motor_effort: float = 112.0
  motor_speed: float = 26.17993877991494
  motor_power: float = 1250.0

  def build(self, entity, target_ids, target_names):
    return ReducedAnkleActuator(self, entity, target_ids, target_names)


class ReducedAnkleActuator(IdealPdActuator):
  def initialize(self, mj_model, model, data, device):
    super().initialize(mj_model, model, data, device)
    names = self.target_names
    if set(names) != {f"joint_{s}_ankle_{a}" for s in ("left", "right") for a in ("pitch", "roll")}:
      raise ValueError("R2 actuator requires exactly four semantic ankle joints")
    self.q_ids = torch.tensor([[names.index(f"joint_{s}_ankle_{a}")
                               for a in ("pitch", "roll")] for s in ("left", "right")], device=device)
    for j, name in enumerate(names):
      kp, kd = R2_PD["ankle_pitch" if name.endswith("pitch") else "ankle_roll"]
      self.stiffness[:, j] = kp
      self.damping[:, j] = kd
    self.default_stiffness.copy_(self.stiffness)
    self.default_damping.copy_(self.damping)
    self.transmission = AnkleTransmission(data.nworld, device=device, dt=self.cfg.physics_dt,
      effort=self.cfg.motor_effort, speed=self.cfg.motor_speed, power=self.cfg.motor_power)
    self.output = torch.zeros_like(self.stiffness)
    self.valid_since_audit = torch.ones((data.nworld, 2), dtype=torch.bool, device=device)

  def compute(self, cmd):
    requested = (self.stiffness * (cmd.position_target - cmd.pos)
                 + self.damping * (cmd.velocity_target - cmd.vel) + cmd.effort_target)
    self.output[:, self.q_ids] = self.transmission.compute(
      cmd.pos[:, self.q_ids], cmd.vel[:, self.q_ids], requested[:, self.q_ids])
    self.valid_since_audit.logical_and_(self.transmission.valid)
    # No second joint-side motor-rating clamp: the transmission owns limits.
    return self.output

  def reset(self, env_ids=None):
    self.transmission.reset(env_ids)
    self.output[slice(None) if env_ids is None else env_ids] = 0

  def audit(self):
    if not bool(self.valid_since_audit.all()):
      raise RuntimeError("R2 ankle geometry became unreachable or singular")
    self.valid_since_audit.fill_(True)
