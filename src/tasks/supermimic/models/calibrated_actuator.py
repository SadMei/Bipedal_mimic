"""Opt-in Scheme C plant for mjlab; historical R2 remains unchanged.

Passive output-shaft friction follows motor saturation. Native friction/damping
are zero; armature is sampled in motor coordinates and then reflected at q_ref.
Finite ankle geometry failures are latched until the environment terminates.
"""
from dataclasses import dataclass

import torch

from .calibrated_ankle_faults import AnkleFaultTracker
from .calibrated_ankle_transmission import AnkleTransmission, matvec2
from .motor_calibration import (
  Z70, ANKLE_REFERENCE, FRICTION_VELOCITY, friction_torque, reflected_inertia,
)
from .power_limited_actuator import PowerLimitedPdActuator, PowerLimitedPdActuatorCfg
from .reduced_ankle import ReducedAnkleActuator, ReducedAnkleActuatorCfg


def disable_native_effort_clamps(actuator):
  # The custom actuator limits DRIVE effort. Native clamps would also clip the
  # passive friction, which is not subject to the motor's electromagnetic cap.
  for spec_actuator in actuator._mjs_actuators:
    spec_actuator.forcelimited = False
    spec_actuator.ctrllimited = False


@dataclass(kw_only=True)
class CalibratedMotorActuatorCfg(PowerLimitedPdActuatorCfg):
  coulomb: float
  viscous: float

  def build(self, entity, target_ids, target_names):
    return CalibratedMotorActuator(self, entity, target_ids, target_names)


class CalibratedMotorActuator(PowerLimitedPdActuator):
  def edit_spec(self, spec, target_names):
    super().edit_spec(spec, target_names)
    disable_native_effort_clamps(self)

  def initialize(self, mj_model, model, data, device):
    super().initialize(mj_model, model, data, device)
    self.motor_inertia = torch.full_like(self.stiffness, self.cfg.armature)
    self.coulomb_Nm = torch.full_like(self.stiffness, self.cfg.coulomb)
    self.viscous_Nms = torch.full_like(self.stiffness, self.cfg.viscous)
    self.motor_effort = torch.zeros_like(self.stiffness)
    self.passive_effort = torch.zeros_like(self.stiffness)
    self.numeric_failure = torch.zeros((), dtype=torch.bool, device=device)

  def compute(self, cmd):
    self.motor_effort.copy_(super().compute(cmd))
    self.passive_effort.copy_(friction_torque(cmd.vel, self.coulomb_Nm, self.viscous_Nms))
    result = self.motor_effort + self.passive_effort
    self.numeric_failure.logical_or_(~torch.isfinite(result).all())
    for value in (cmd.pos, cmd.vel, cmd.position_target, cmd.velocity_target, cmd.effort_target):
      self.numeric_failure.logical_or_(~torch.isfinite(value).all())
    return result

  def audit(self):
    if self.numeric_failure.item():
      raise FloatingPointError("Global numerical failure: nonfinite calibrated motor effort")


@dataclass(kw_only=True)
class CalibratedAnkleActuatorCfg(ReducedAnkleActuatorCfg):
  def build(self, entity, target_ids, target_names):
    return CalibratedAnkleActuator(self, entity, target_ids, target_names)


class CalibratedAnkleActuator(ReducedAnkleActuator):
  def edit_spec(self, spec, target_names):
    super().edit_spec(spec, target_names)
    disable_native_effort_clamps(self)
    from .r2_ankle_geometry import CADAnkleGeometry
    q = torch.tensor([ANKLE_REFERENCE, ANKLE_REFERENCE], dtype=torch.float64)
    diagonal = reflected_inertia(CADAnkleGeometry(dtype=torch.float64).jacobian(q)).diagonal(dim1=-2, dim2=-1)
    for i, side in enumerate(("left", "right")):
      for j, axis in enumerate(("pitch", "roll")):
        spec.joint(f"joint_{side}_ankle_{axis}").armature = float(diagonal[i, j])

  def initialize(self, mj_model, model, data, device):
    super().initialize(mj_model, model, data, device)
    self.transmission = AnkleTransmission(data.nworld, device=device, dt=self.cfg.physics_dt,
      effort=self.cfg.motor_effort, speed=self.cfg.motor_speed, power=self.cfg.motor_power)
    tr = self.transmission
    tr.fault_tracker = AnkleFaultTracker(tr.ratio)
    self.motor_inertia = torch.full_like(tr.ratio, Z70.inertia)
    self.coulomb_Nm = torch.full_like(tr.ratio, Z70.coulomb)
    self.viscous_Nms = torch.full_like(tr.ratio, Z70.viscous)
    self.motor_friction = torch.zeros_like(tr.ratio)
    self.joint_friction = torch.zeros_like(tr.ratio)
    self.numeric_failure = torch.zeros((), dtype=torch.bool, device=device)
    self.envelope_failure = torch.zeros_like(self.numeric_failure)

  def compute(self, cmd):
    super().compute(cmd)
    tr = self.transmission
    active = tr.valid & ~tr.fault_tracker.pending.any(-1, keepdim=True)
    jac = tr.geometry.jacobian(cmd.pos[:, self.q_ids]) * tr.ratio.unsqueeze(-1)
    jac = torch.where(active[..., None, None], jac, 0.)
    self.motor_friction.copy_(friction_torque(tr.motor_velocity, self.coulomb_Nm, self.viscous_Nms))
    self.joint_friction.copy_(matvec2(jac.transpose(-1, -2), self.motor_friction))
    tr.joint_torque.add_(self.joint_friction)
    self.output[:, self.q_ids] = tr.joint_torque
    self.numeric_failure.logical_or_(~torch.isfinite(self.output).all())
    power = tr.motor_torque * tr.motor_velocity
    self.envelope_failure.logical_or_(
      (tr.motor_torque.abs() > tr.effort * tr.strength + 1e-3).any()
      | (power.abs() > tr.power * tr.strength + 1e-2).any()
      | ((tr.motor_velocity.abs() >= tr.speed) & (power > 1e-3)).any())
    return self.output

  def audit(self):
    # Local finite IK/singularity is handled by SuperMimicEnv termination.
    # A recovered substep cannot hide a nonfinite input or envelope violation.
    if (self.numeric_failure | self.transmission.fault_tracker.nonfinite.any()).item():
      raise FloatingPointError("Global numerical failure: nonfinite calibrated ankle input/effort")
    if self.envelope_failure.item():
      raise RuntimeError("Calibrated ankle motor envelope invariant failed")
