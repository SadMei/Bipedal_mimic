"""mjlab collection environment with synchronized, pre-reset transitions."""

import math
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from torch import Tensor

from .config.morphology import motion_anchor_index, tracked_bodies
from .config.robot_cfg import foot_collision_expr
from .config.task_cfg import FoundationConfig
from .config.physics_cfg import CALIBRATED_PROFILE, R2_PROFILES
from .data.motion_library import MotionLibrary
from .env_cfg import make_env_cfg
from .mdp.reset_sampler import ResetSampler
from .mdp.resets import reference_reset_state
from .mdp.rewards import tracking_reward
from .mdp.state import (
  ObservationHistory,
  add_sensor_noise,
  motion_anchor_ori_b,
  observe,
)
from .mdp.terminations import failure_terms
from .models.closed_ankle import BSRL_SEMANTIC_JOINTS, ClosedAnkleGeometry


class SuperMimicEnv(ManagerBasedRlEnv):
  def __init__(
    self, config: FoundationConfig, device: str = "cuda:0", render_mode=None,
    diagnostics_dir: str | Path | None = None,
  ):
    self.foundation_config = config
    self.diagnostics_dir = Path(diagnostics_dir) if diagnostics_dir else None
    self.layout = config.layout
    self.tracked_bodies = tracked_bodies(config.robot)
    self.motion_anchor_index = motion_anchor_index(config.robot)
    super().__init__(make_env_cfg(config), device=device, render_mode=render_mode)
    self.robot = self.scene["robot"]
    self.semantic_joint_names = (
      BSRL_SEMANTIC_JOINTS
      if config.robot == "bsrl_closed_ankle"
      else tuple(self.robot.joint_names)
    )
    self.semantic_joint_ids = torch.tensor(
      [self.robot.joint_names.index(name) for name in self.semantic_joint_names],
      dtype=torch.long,
      device=device,
    )
    self.default_joint_pos = self.robot.data.default_joint_pos[
      :, self.semantic_joint_ids
    ]
    if config.physics_profile in R2_PROFILES:
      # The differentiable observation decoder also uses nominal default_q.
      # Encode each plant's target offset in context so real/imagined inputs agree.
      self.default_joint_pos = self.robot._r2_nominal_default_joint_pos[:, self.semantic_joint_ids]
    self.closed_ankle_geometry = (
      ClosedAnkleGeometry(device) if config.robot == "bsrl_closed_ankle" else None
    )
    if self.closed_ankle_geometry is not None:
      self.ankle_ids = torch.tensor(
        [
          [
            self.semantic_joint_names.index(f"joint_{side}_ankle_{axis}")
            for axis in ("pitch", "roll")
          ]
          for side in ("right", "left")
        ],
        dtype=torch.long,
        device=device,
      )
      self.motor_joint_ids = torch.tensor(
        [
          self.robot.joint_names.index(f"motor_{side}_{branch}")
          for side in ("right", "left")
          for branch in ("1", "2")
        ],
        dtype=torch.long,
        device=device,
      )
      self.rod_joint_ids = torch.tensor(
        [
          self.robot.joint_names.index(f"rod_ball_{side}_{branch}_{axis}")
          for side in ("right", "left")
          for branch in ("1", "2")
          for axis in "xy"
        ],
        dtype=torch.long,
        device=device,
      )
      rod_sites = [
        f"rod_end_{side}_{branch}"
        for side in ("right", "left")
        for branch in ("1", "2")
      ]
      foot_sites = [name.replace("rod_end", "foot_end") for name in rod_sites]
      self.rod_site_ids = torch.tensor(
        [self.robot.site_names.index(name) for name in rod_sites], device=device
      )
      self.foot_site_ids = torch.tensor(
        [self.robot.site_names.index(name) for name in foot_sites], device=device
      )
    self.library = self._load_library(config, device)
    if tuple(self.action_manager.get_term("joint_pos").target_names) != tuple(
      self.semantic_joint_names
    ):
      raise ValueError("PD action order must match robot joint/state order")
    self.body_ids = torch.tensor(
      [self.robot.body_names.index(b) for b in self.tracked_bodies], device=device
    )
    foot_ids, _ = self.robot.find_geoms(foot_collision_expr(config.robot))
    if not foot_ids:
      raise ValueError("Robot foot collision geometry not found")
    self.foot_geom_id = int(self.robot.indexing.geom_ids[foot_ids[0]])
    self.torso_id = int(
      self.robot.indexing.body_ids[
        self.robot.body_names.index(self.layout.motion_anchor_body)
      ]
    )
    self.sampler = (
      ResetSampler(self.library.lengths, mode=config.sampling, seed=config.seed)
      if self.library is not None
      else None
    )
    self.generator = torch.Generator(device=device).manual_seed(config.seed)
    self.motion_id = torch.zeros(self.num_envs, dtype=torch.long, device=device)
    self.frame_id = torch.zeros_like(self.motion_id)
    self.episode_id = torch.full_like(self.motion_id, -1)
    self.previous_action = torch.zeros(
      self.num_envs, self.layout.num_joints, device=device
    )
    self.context = torch.zeros(self.num_envs, self.layout.context_dim, device=device)
    self.history = ObservationHistory(
      self.num_envs, config.history_length, device, config.observation_dim
    )
    self.clean_history = ObservationHistory(
      self.num_envs, config.history_length, device, config.observation_dim
    )
    self.current_observation = torch.zeros(
      self.num_envs, config.observation_dim, device=device
    )
    self.clean_observation = torch.zeros_like(self.current_observation)
    self.episode_start_frame = torch.zeros_like(self.frame_id)
    self.episode_reward_sum = torch.zeros(self.num_envs, device=device)
    self.episode_discounted_return = torch.zeros_like(self.episode_reward_sum)
    self._initialize_task()
    self.reset()

  def _load_library(self, config, device):
    return MotionLibrary(
      config.manifest,
      self.semantic_joint_names,
      self.tracked_bodies,
      device=device,
      clips=config.clips,
      motion=config.motion,
      motion_dir=config.motion_dir,
    )

  def _initialize_task(self):
    pass

  def read_state(self) -> Tensor:
    data = self.robot.data
    return torch.cat(
      (
        data.root_link_pos_w - self.scene.env_origins,
        data.root_link_quat_w,
        data.joint_pos[:, self.semantic_joint_ids],
        data.root_link_lin_vel_w,
        data.root_link_ang_vel_w,
        data.joint_vel[:, self.semantic_joint_ids],
      ),
      dim=-1,
    )

  def check_simulation_capacity(self) -> None:
    data, storage = self.sim.data, self.sim.wp_data
    overflow = (
      (data.ncollision > storage.naconmax)
      | (data.nacon > storage.naconmax)
      | (data.nefc > storage.njmax).any()
    )
    if bool(overflow.any()):
      raise RuntimeError(
        "MuJoCo Warp collision/constraint capacity exceeded; increase nconmax/njmax before collecting data"
      )

  def read_bodies(self) -> dict[str, Tensor]:
    data = self.robot.data
    return {
      "body_pos_w": data.body_link_pos_w[:, self.body_ids]
      - self.scene.env_origins[:, None],
      "body_quat_w": data.body_link_quat_w[:, self.body_ids],
      "body_lin_vel_w": data.body_link_lin_vel_w[:, self.body_ids],
      "body_ang_vel_w": data.body_link_ang_vel_w[:, self.body_ids],
    }

  def _observations(
    self, state: Tensor, reference: dict | None = None
  ) -> tuple[Tensor, Tensor]:
    reference_quat = anchor_orientation = None
    if reference is None and (
      self.foundation_config.relative_orientation
      or self.foundation_config.motion_anchor_ori_b
    ):
      reference = self.library.get_frame(self.motion_id, self.frame_id)
    if self.foundation_config.relative_orientation:
      reference_quat = reference["body_quat_w"][..., 0, :]
    if self.foundation_config.motion_anchor_ori_b:
      anchor_orientation = motion_anchor_ori_b(
        self.robot.data.body_link_quat_w[:, self.body_ids[self.motion_anchor_index]],
        reference["body_quat_w"][..., self.motion_anchor_index, :],
      )
    clean = observe(
      state,
      self.previous_action,
      self.default_joint_pos,
      self.context,
      reference_quat,
      anchor_orientation,
    )
    noisy = (
      add_sensor_noise(clean, self.generator, self.layout.num_joints)
      if self.foundation_config.sensor_noise
      else clean.clone()
    )
    return clean, noisy

  def policy_input(self) -> dict:
    return {
      "history": self.history.data.clone(),
      "future_reference": self.library.get_future(
        self.motion_id, self.frame_id, self.foundation_config.future_length
      ),
    }

  def replay_frame(self, motion_id: int, frame_id: int) -> dict[str, Tensor]:
    """Kinematic preview only: write a reference pose, without physics stepping."""
    motions = torch.full_like(self.motion_id, motion_id)
    frames = torch.full_like(self.frame_id, frame_id)
    reference = self.library.get_frame(motions, frames)
    root = self.library.root_state(motions, frames)
    root[:, :3] += self.scene.env_origins
    self._write_semantic_joint_state(reference["joint_pos"], reference["joint_vel"])
    self.robot.write_root_state_to_sim(root)
    self.scene.write_data_to_sim()
    self.sim.forward()
    return self.read_bodies()

  def reset(self, *, seed=None, env_ids=None, options=None):
    """Optional options={'motion_id': tensor, 'frame_id': tensor} fixes starts."""
    if seed is not None:
      self.seed(seed)
      self.generator.manual_seed(seed)
      self.sampler.generator.manual_seed(seed)
    if env_ids is None:
      env_ids = torch.arange(self.num_envs, device=self.device)
    else:
      env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
    options = options or {}
    if "motion_id" in options:
      motion = torch.as_tensor(
        options["motion_id"], dtype=torch.long, device=self.device
      ).expand(len(env_ids))
      frame = torch.as_tensor(
        options.get("frame_id", 0), dtype=torch.long, device=self.device
      ).expand(len(env_ids))
      self.library.get_frame(motion, frame)  # validate before changing simulation
      if (frame >= self.library.lengths[motion] - 1).any():
        raise ValueError("Reset needs a reference frame with a successor")
    else:
      motion, frame = self.sampler.sample(len(env_ids))
    super()._reset_idx(env_ids)
    self.motion_id[env_ids], self.frame_id[env_ids] = motion, frame
    self.episode_start_frame[env_ids] = frame
    self.episode_reward_sum[env_ids] = 0
    self.episode_discounted_return[env_ids] = 0
    self.episode_id[env_ids] += 1
    self.previous_action[env_ids] = 0
    reference = self.library.get_frame(motion, frame)
    root = self.library.root_state(motion, frame)
    root, joint_pos, joint_vel = reference_reset_state(
      root,
      reference["joint_pos"],
      reference["joint_vel"],
      self.robot.data.joint_pos_limits[env_ids][:, self.semantic_joint_ids],
      perturb=self.foundation_config.reset_noise,
      generator=self.generator,
    )
    self._apply_reset_state(env_ids, root, joint_pos, joint_vel)
    clean, noisy = self._observations(self.read_state())
    self.clean_observation[env_ids], self.current_observation[env_ids] = (
      clean[env_ids],
      noisy[env_ids],
    )
    self.history.reset(env_ids, noisy[env_ids])
    self.clean_history.reset(env_ids, clean[env_ids])
    self.obs_buf = self.policy_input()
    return self.obs_buf, self.extras

  def _apply_reset_state(self, env_ids, root, joint_pos, joint_vel):
    """Common simulator reset writes/context refresh for both task interfaces."""
    root = root.clone()
    root[:, :3] += self.scene.env_origins[env_ids]
    self._write_semantic_joint_state(joint_pos, joint_vel, env_ids)
    self.robot.write_root_state_to_sim(root, env_ids=env_ids)
    self.robot.clear_state(env_ids)
    self.robot.set_joint_position_target(
      joint_pos, joint_ids=self.semantic_joint_ids, env_ids=env_ids[:, None]
    )
    model = self.sim.model
    self.context[env_ids, 0] = model.geom_friction[env_ids, self.foot_geom_id, 0]
    self.context[env_ids, 1 : 1 + self.layout.num_joints] = (
      self.robot.data.encoder_bias[env_ids][:, self.semantic_joint_ids]
    )
    if self.foundation_config.physics_profile in R2_PROFILES:
      self.context[env_ids, 1 : 1 + self.layout.num_joints] += (
        self.default_joint_pos[env_ids]
        - self.robot.data.default_joint_pos[env_ids][:, self.semantic_joint_ids]
      )
    original_com = torch.as_tensor(
      self.sim.mj_model.body_ipos[self.torso_id].copy(),
      dtype=self.context.dtype,
      device=self.device,
    )
    self.context[env_ids, 1 + self.layout.num_joints :] = (
      model.body_ipos[env_ids, self.torso_id] - original_com
    )
    self.scene.write_data_to_sim()
    self.sim.forward()
    self.sim.sense()
    self.check_simulation_capacity()

  def _write_semantic_joint_state(
    self, joint_pos: Tensor, joint_vel: Tensor, env_ids=None
  ) -> None:
    """Write policy coordinates and initialize hidden closure coordinates."""
    self.robot.write_joint_state_to_sim(
      joint_pos,
      joint_vel,
      joint_ids=self.semantic_joint_ids,
      env_ids=env_ids,
    )
    if self.closed_ankle_geometry is None:
      return
    ankle_pos = joint_pos[:, self.ankle_ids]
    ankle_vel = joint_vel[:, self.ankle_ids]
    motor_pos, motor_vel, rod_pos, rod_vel, valid = (
      self.closed_ankle_geometry.reset_coordinates(ankle_pos, ankle_vel)
    )
    if not bool(valid.all()):
      raise ValueError("Reference/reset ankle pose is outside the closed linkage workspace")
    self.robot.write_joint_state_to_sim(
      motor_pos.flatten(1),
      motor_vel.flatten(1),
      joint_ids=self.motor_joint_ids,
      env_ids=env_ids,
    )
    self.robot.write_joint_state_to_sim(
      rod_pos.flatten(1),
      rod_vel.flatten(1),
      joint_ids=self.rod_joint_ids,
      env_ids=env_ids,
    )

  def closure_error(self) -> Tensor:
    if self.closed_ankle_geometry is None:
      return torch.zeros(self.num_envs, device=self.device)
    sites = self.robot.data.site_pose_w[..., :3]
    gap = sites[:, self.rod_site_ids] - sites[:, self.foot_site_ids]
    return torch.linalg.vector_norm(gap, dim=-1).amax(-1)

  def _step_physics(self, action):
    self.action_manager.process_action(action)
    for _ in range(self.cfg.decimation):
      self._sim_step_counter += 1
      self.action_manager.apply_action()
      if self.foundation_config.physics_profile in R2_PROFILES:
        for actuator in self.robot.actuators:
          actuator.begin_physics_step()
      self.scene.write_data_to_sim()
      self.sim.step()
      self.check_simulation_capacity()
      self.scene.update(dt=self.physics_dt)
    if self.foundation_config.physics_profile == CALIBRATED_PROFILE:
      self._ankle_fault_tracker().write_first(self._ankle_diagnostics_dir())
    if self.foundation_config.physics_profile in R2_PROFILES:
      for actuator in self.robot.actuators:
        if hasattr(actuator.base_actuator, "audit"):
          actuator.base_actuator.audit()
    self.sim.forward()
    self.sim.sense()
    self.check_simulation_capacity()
    state = self.read_state()
    if not torch.isfinite(state).all():
      raise FloatingPointError("Nonfinite simulator state")
    return state

  def _ankle_fault_tracker(self):
    from .models.calibrated_actuator import CalibratedAnkleActuator
    return next(a.base_actuator.transmission.fault_tracker for a in self.robot.actuators
                if isinstance(a.base_actuator, CalibratedAnkleActuator))

  def _ankle_diagnostics_dir(self):
    if self.diagnostics_dir is None:
      # A standalone caller still retains evidence; never overwrite an old run.
      import tempfile
      self.diagnostics_dir = Path(tempfile.mkdtemp(prefix="supermimic_ankle_fault_"))
    return self.diagnostics_dir

  @torch.no_grad()
  def step(self, action: Tensor):
    if (
      action.shape != (self.num_envs, self.layout.num_joints)
      or not torch.isfinite(action).all()
    ):
      raise ValueError("Expected finite normalized actions matching robot joint count")
    action = action.to(self.device).clone()
    if self.foundation_config.action_clip is not None:
      action.clamp_(
        -self.foundation_config.action_clip, self.foundation_config.action_clip
      )
    transition = {
      "state": self.read_state().clone(),
      "action": action.clone(),
      "previous_action": self.previous_action.clone(),
      "observation": self.current_observation.clone(),
      "clean_observation": self.clean_observation.clone(),
      "context": self.context.clone(),
      "motion_id": self.motion_id.clone(),
      "frame_id": self.frame_id.clone(),
      "episode_id": self.episode_id.clone(),
      "episode_step": self.episode_length_buf.clone(),
    }
    next_state = self._step_physics(action)
    next_frame = (self.frame_id + 1).minimum(self.library.lengths[self.motion_id] - 1)
    reference = self.library.get_frame(self.motion_id, next_frame)
    reward, metrics = tracking_reward(
      next_state,
      self.read_bodies(),
      reference,
      action,
      self.previous_action,
      self.robot.data.soft_joint_pos_limits[:, self.semantic_joint_ids],
    )
    if self.closed_ankle_geometry is not None:
      metrics["closure_error"] = self.closure_error()
    failure = failure_terms(next_state, reference)
    terminated = failure["height_failure"] | failure["tilt_failure"]
    if not self.foundation_config.terminate_on_failure:
      terminated = torch.zeros_like(terminated)
    if self.foundation_config.physics_profile == CALIBRATED_PROFILE:
      tracker = self._ankle_fault_tracker()
      ankle_failure = tracker.pending.any(-1)
      failure["ankle_failure"] = ankle_failure
      terminated |= ankle_failure
      metrics["ankle_fault_total_leg_incidents"] = tracker.count.sum().float()
    self.episode_length_buf += 1
    self.common_step_counter += 1
    time_out = self.episode_length_buf >= math.ceil(
      self.foundation_config.episode_length_s / self.step_dt
    )
    motion_end = next_frame == self.library.lengths[self.motion_id] - 1
    done = terminated | time_out | motion_end
    self.previous_action.copy_(action)
    clean, noisy = self._observations(next_state, reference)
    transition.update(
      {
        "next_state": next_state.clone(),
        "next_observation": noisy.clone(),
        "next_clean_observation": clean.clone(),
        "reward": reward.clone(),
        "terminated": terminated.clone(),
        "time_out": time_out.clone(),
        "motion_end": motion_end.clone(),
      }
    )
    self.clean_observation.copy_(clean)
    self.current_observation.copy_(noisy)
    self.history.append(noisy)
    self.clean_history.append(clean)
    self.episode_reward_sum += reward
    self.episode_discounted_return += (
      self.sampler.gamma ** transition["episode_step"] * reward
    )
    reset_ids = done.nonzero(as_tuple=False).flatten()
    episode_stats = {
      "steps": self.episode_length_buf[reset_ids].clone(),
      "return": self.episode_reward_sum[reset_ids].clone(),
      "terminated": terminated[reset_ids].clone(),
      "time_out": time_out[reset_ids].clone(),
      "motion_end": motion_end[reset_ids].clone(),
    }
    if self.foundation_config.sampling == "return":
      self.sampler.update_episodes(
        self.motion_id[reset_ids],
        self.episode_start_frame[reset_ids],
        self.episode_discounted_return[reset_ids],
        self.episode_reward_sum[reset_ids],
        self.episode_length_buf[reset_ids],
        terminated[reset_ids],
      )
    self.frame_id.copy_(next_frame)
    self.reset_buf = done.clone()
    self.reset_terminated = terminated.clone()
    self.reset_time_outs = (time_out | motion_end).clone()
    if reset_ids.numel():
      self.reset(env_ids=reset_ids)
    self.reward_buf = reward
    self.obs_buf = self.policy_input()
    # Base reset mutates manager buffers: return owned task flags and transition.
    self.extras = {
      "transition": transition,
      "metrics": {k: v.clone() for k, v in (metrics | failure).items()},
      "episodes": episode_stats,
    }
    return self.obs_buf, reward, terminated, time_out | motion_end, self.extras
