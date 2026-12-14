"""Experimental EnLNN-inspired floating-base dynamics with a GRU residual.

This is NOT a reproduction of Wu et al.'s two-DOF FNN/CouplingNet model.
The conservative Lagrangian is a reduced, separable approximation, not full
articulated-body dynamics. Joint coupling is retained through an SPD
trigonometric mass matrix. Contact, actuation and omitted base/joint coupling
are learned by a history-conditioned nonconservative acceleration branch.
Only the virtual conservative trajectory receives an energy constraint.
"""

from functools import lru_cache

import torch
from torch import nn

from ..config.task_cfg import STEP_DT
from ..mdp.state import (
  quat_apply, quat_inverse_apply, quat_mul, quat_normalize, rotvec_to_quat,
)
from .execution import run_mlp
from .normalization import RunningNorm
from .world_model import WorldModel, encode_state


@lru_cache(maxsize=1)
def _bsrl_nominal():
  """Use MuJoCo only at construction to extract fixed nominal coefficients."""
  import mujoco
  import numpy as np
  from mjlab.entity import Entity
  from ..config.robot_cfg import get_supermimic_robot_cfg

  robot = Entity(get_supermimic_robot_cfg("bsrl_12dof"))
  model = robot.spec.compile()
  data = mujoco.MjData(model)
  if model.nkey:
    mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  mass = np.zeros((model.nv, model.nv))
  mujoco.mj_fullM(model, data, mass)
  ids = [model.joint(name).id for name in robot.joint_names]
  dofs = model.jnt_dofadr[ids]
  return {
    "names": tuple(robot.joint_names),
    "mass": float(model.body_mass.sum()),
    "inertia": torch.tensor(np.diag(mass)[3:6].copy(), dtype=torch.float32),
    "joint_inertia": torch.tensor(np.diag(mass)[dofs].copy(), dtype=torch.float32).clamp_min(0.02),
    "gravity_torque": torch.tensor(data.qfrc_bias[dofs].copy(), dtype=torch.float32),
  }


class ConservativeLagrangian(nn.Module):
  """L = m|v_world|²/2 + w_bodyᵀ I w_body/2 + qdᵀ M(q) qd/2 - V.

  M_ij = diag(d)_ij + (U Uᵀ)_ij cos(q_i-q_j) is SPD: the second
  term is a sum of two Gram matrices. d and I stay within 0.5..2 times
  their nominal values. Analytical derivatives avoid nested Hessian graphs.
  V = mgz + sum a_i(1-cos(r_i)) + b_i sin(r_i), r=q-q_default.
  """

  def __init__(self, metadata):
    super().__init__()
    nominal = _bsrl_nominal()
    if tuple(metadata["joint_names"]) != nominal["names"]:
      raise ValueError("EnLNN experiment currently supports serial BSRL coordinates only")
    self.register_buffer("mass", torch.tensor(nominal["mass"]))
    self.register_buffer("nominal_inertia", nominal["inertia"].clone())
    self.register_buffer("nominal_joint_inertia", nominal["joint_inertia"].clone())
    self.register_buffer("nominal_gravity_torque", nominal["gravity_torque"].clone())
    self.register_buffer("default_q", metadata["default_q"].float().clone())
    self.inertia_raw = nn.Parameter(torch.zeros(3))
    self.joint_inertia_raw = nn.Parameter(torch.zeros(12))
    # Nonzero deterministic initialization avoids a zero derivative of U Uᵀ.
    self.coupling_raw = nn.Parameter(torch.sin(torch.arange(36).reshape(12, 3).float() + 1) * 0.01)
    self.potential_raw = nn.Parameter(torch.zeros(2, 12))

  def coefficients(self):
    inertia = self.nominal_inertia * torch.exp(0.69314718 * self.inertia_raw.tanh())
    diagonal = self.nominal_joint_inertia * torch.exp(0.69314718 * self.joint_inertia_raw.tanh())
    u = self.nominal_joint_inertia.sqrt()[:, None] * 0.25 * self.coupling_raw.tanh()
    coupling = u @ u.T
    scale = self.nominal_gravity_torque.abs() + 1.0
    a = scale * self.potential_raw[0].tanh()
    b = self.nominal_gravity_torque + scale * self.potential_raw[1].tanh()
    return inertia, diagonal, coupling, a, b

  def mass_matrix(self, q):
    _, d, c, _, _ = self.coefficients()
    return torch.diag_embed(d).expand(*q.shape[:-1], 12, 12) + c * (q[..., :, None] - q[..., None, :]).cos()

  def energy(self, state):
    q, qd = state[..., 7:19], state[..., 25:37]
    velocity = state[..., 19:22]
    w = quat_inverse_apply(state[..., 3:7], state[..., 22:25])
    inertia, _, _, a, b = self.coefficients()
    kinetic = 0.5 * (self.mass * velocity.square().sum(-1) + (inertia * w.square()).sum(-1))
    kinetic = kinetic + 0.5 * (qd * (self.mass_matrix(q) @ qd.unsqueeze(-1)).squeeze(-1)).sum(-1)
    r = q - self.default_q
    potential = self.mass * 9.81 * state[..., 2] + (a * (1-r.cos()) + b * r.sin()).sum(-1)
    return kinetic + potential

  def acceleration(self, state):
    q, qd = state[..., 7:19], state[..., 25:37]
    w = quat_inverse_apply(state[..., 3:7], state[..., 22:25])
    inertia, _, coupling, a, b = self.coefficients()
    # Exact Euler-Lagrange Coriolis term for C_ij cos(q_i-q_j).
    coriolis = (coupling * (q[..., :, None]-q[..., None, :]).sin() * qd.square().unsqueeze(-2)).sum(-1)
    r = q - self.default_q
    force = -coriolis - a * r.sin() - b * r.cos()
    joint_acc = torch.linalg.solve_ex(self.mass_matrix(q), force.unsqueeze(-1), check_errors=False)[0].squeeze(-1)
    angular_acc = -torch.linalg.cross(w, inertia * w, dim=-1) / inertia
    gravity = quat_inverse_apply(state[..., 3:7], state.new_tensor([0., 0., -9.81]))
    return torch.cat((gravity, angular_acc, joint_acc), -1)

  def anchor_loss(self):
    # Fix the energy scale and discourage a degenerate conservative branch.
    return sum(p.square().mean() for p in self.parameters())


def integrate_acceleration(state, acceleration, dt=STEP_DT):
  """Constant-acceleration step; accelerations use current body coordinates."""
  linear, angular, joint = acceleration.split((3, 3, 12), -1)
  quat = quat_normalize(state[..., 3:7])
  velocity, omega, qd = state[..., 19:22], state[..., 22:25], state[..., 25:37]
  linear_world, angular_world = quat_apply(quat, linear), quat_apply(quat, angular)
  w_body = quat_inverse_apply(quat, omega)
  return torch.cat((
    state[..., :3] + velocity * dt + 0.5 * linear_world * dt**2,
    quat_normalize(quat_mul(quat, rotvec_to_quat(w_body * dt + 0.5 * angular * dt**2))),
    state[..., 7:19] + qd * dt + 0.5 * joint * dt**2,
    velocity + linear_world * dt,
    omega + angular_world * dt,
    qd + joint * dt,
  ), -1)


class EnergyConstrainedWorldModel(WorldModel):
  """Drop-in state/history/task interface with an acceleration dynamics head."""

  def __init__(self, metadata, hidden_dims=(84, 403), *args, **kwargs):
    if len(metadata["joint_names"]) != 12:
      raise ValueError("EnLNN experiment supports BSRL 12-DOF only")
    if kwargs.get("world_prediction", "state_delta") != "state_delta":
      raise ValueError("EnLNN uses its own acceleration integrator; select state_delta interface")
    super().__init__(metadata, hidden_dims, *args, world_model_type="gru", **kwargs)
    self.world_model_type = "enlnn_gru"
    self.conservative = ConservativeLagrangian(metadata)
    self.dynamics[-1] = nn.Linear(hidden_dims[-1], 18)
    nn.init.zeros_(self.dynamics[-1].weight)
    nn.init.zeros_(self.dynamics[-1].bias)
    self.out_norm = RunningNorm(18, eps=1e-4) if self.world_model_normalization else nn.Identity()
    # Velocity increments normalized by the existing state-loss scales.
    self.correction_scale = torch.tensor([1.] * 3 + [3.14] * 3 + [5.] * 12) / STEP_DT
    names = metadata["joint_names"]
    self.register_buffer("kp", torch.as_tensor(metadata.get("nominal_kp", [200. if "knee" in n else 100. if "ankle" in n else 150. for n in names]), dtype=torch.float32).clone())
    self.register_buffer("kd", torch.as_tensor(metadata.get("nominal_kd", [1. if "ankle" in n else 2. for n in names]), dtype=torch.float32).clone())
    self.action_scale = float(metadata.get("action_scale", 0.25))
    self.register_buffer("effort_limit", torch.tensor([112. if "ankle" in n or "yaw" in n else 216. for n in names]))

  def features(self, state, action, context):
    # A smooth nominal torque estimate, NOT the simulator's actual delayed torque.
    # The GRU receives past estimates and learns delay/power/contact effects.
    target = self.kinematics.default_q + self.action_scale * action
    raw = self.kp * (target - state[..., 7:19] - context[..., 1:13]) - self.kd * state[..., 25:37]
    torque = (raw / self.effort_limit).tanh()
    return torch.cat((encode_state(state), torque, context), -1)

  def targets(self, state, next_state):
    quat = state[..., 3:7]
    total = torch.cat((
      quat_inverse_apply(quat, next_state[..., 19:22] - state[..., 19:22]),
      quat_inverse_apply(quat, next_state[..., 22:25] - state[..., 22:25]),
      next_state[..., 25:37] - state[..., 25:37],
    ), -1) / STEP_DT
    # Fixed gravity reference keeps running statistics independent of learned
    # conservative coefficients. Supervision still uses full integrated state.
    gravity = quat_inverse_apply(quat, state.new_tensor([0., 0., -9.81]))
    return total - torch.cat((gravity, torch.zeros_like(total[..., 3:])), -1)

  def step(self, state, action, context, history):
    expected = (len(state), self.history_length - 1, len(self.input_mean))
    if history.shape != expected:
      raise ValueError(f"Expected world history {expected}, got {tuple(history.shape)}")
    features = self.normalize_features(self.features(state, action, context))
    window = torch.cat((history, features[:, None]), 1)
    # Native eval backend preserves action gradients; same guard as legacy GRU.
    from contextlib import nullcontext
    backend = torch.backends.cudnn.flags(enabled=False) if window.is_cuda and torch.is_grad_enabled() and not self.gru.training else nullcontext()
    with backend:
      encoded, _ = self.gru(window)
    residual = run_mlp(self.dynamics, encoded[:, -1], self.amp)
    residual = self.out_norm.denormalize(residual) if self.world_model_normalization else residual * self.correction_scale
    acceleration = self.conservative.acceleration(state) + residual
    return integrate_acceleration(state, acceleration), window[:, 1:]

  def auxiliary_loss(self, prediction, batch, energy_weight, residual_weight, anchor_weight):
    state, mask = batch["state"][:, 0], batch["mask"][:, 0]
    conservative = self.conservative.acceleration(state)
    virtual = integrate_acceleration(state, conservative)
    # Fixed scale prevents learned energy magnitude from normalizing itself away.
    scale = self.conservative.mass * 9.81 * 0.5
    energy = (((self.conservative.energy(virtual)-self.conservative.energy(state)) / scale).square() * mask).sum() / mask.sum().clamp_min(1)
    predicted = prediction["next_state"][:, 0]
    total = torch.cat((
      quat_inverse_apply(state[:, 3:7], predicted[:, 19:22]-state[:, 19:22]),
      quat_inverse_apply(state[:, 3:7], predicted[:, 22:25]-state[:, 22:25]),
      predicted[:, 25:37]-state[:, 25:37],
    ), -1) / STEP_DT
    residual = (((total-conservative) / self.correction_scale).square().mean(-1) * mask).sum() / mask.sum().clamp_min(1)
    anchor = self.conservative.anchor_loss()
    parts = {"enlnn_energy": energy, "enlnn_residual": residual, "enlnn_anchor": anchor}
    return energy_weight*energy + residual_weight*residual + anchor_weight*anchor, parts
