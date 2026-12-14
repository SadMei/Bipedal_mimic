"""Physical identities, input gradients, legacy isolation and portable weights."""

import tempfile
import unittest
from pathlib import Path

import torch

from src.tasks.supermimic.config.rl_cfg import OnlineConfig
from src.tasks.supermimic.data.motion_library import MotionLibrary
from src.tasks.supermimic.data.replay_buffer import ReplayBuffer
from src.tasks.supermimic.models.enlnn import ConservativeLagrangian, integrate_acceleration
from src.tasks.supermimic.models.kinematics import G1Kinematics, robot_metadata
from src.tasks.supermimic.models.policy import MotionActor, MotionCritic
from src.tasks.supermimic.models.world_model import WorldModel
from src.tasks.supermimic.models.world_model_factory import build_world_model
from src.tasks.supermimic.rl.imagination import frozen_parameters, imagine
from src.tasks.supermimic.rl.inference import load_world_model
from src.tasks.supermimic.rl.world_model_training import rollout, world_model_loss
from tests.supermimic_fixtures import make_replay


class EnLNNTests(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    torch.set_num_threads(4)
    cls.metadata = robot_metadata("bsrl_12dof")
    cls.directory = tempfile.TemporaryDirectory()
    cls.manifest, replay, _ = make_replay(Path(cls.directory.name), cls.metadata)
    cls.replay = ReplayBuffer.from_state_dict(torch.load(replay, weights_only=True)["replay"])

  @classmethod
  def tearDownClass(cls):
    cls.directory.cleanup()

  def model(self, device="cpu"):
    torch.manual_seed(73)
    model = build_world_model(self.metadata, (16,), world_model_type="enlnn_gru",
      world_model_normalization=True, world_gru_hidden_size=16, world_gru_layers=2)
    torch.nn.init.normal_(model.dynamics[-1].weight, std=0.0003)
    return model.to(device)

  def library(self, device="cpu"):
    return MotionLibrary(self.manifest, self.metadata["joint_names"],
      G1Kinematics(self.metadata).body_names, device=device)

  def test_analytic_joint_acceleration_satisfies_euler_lagrange(self):
    model = ConservativeLagrangian(self.metadata).double()
    with torch.no_grad():
      model.coupling_raw.uniform_(-1, 1)
      model.potential_raw.uniform_(-0.2, 0.2)
    q = torch.linspace(-0.5, 0.8, 12, dtype=torch.float64, requires_grad=True)
    v = torch.linspace(0.8, -0.3, 12, dtype=torch.float64, requires_grad=True)

    def lagrangian(q, v):
      state = torch.cat((q.new_tensor([0,0,0.8,1,0,0,0]), q, q.new_zeros(6), v))
      # E=T+V; rebuild L=T-V independently through zero-velocity energy.
      potential = model.energy(torch.cat((state[:25], torch.zeros_like(v))))
      return model.energy(state) - 2*potential

    dldv = torch.autograd.functional.jacobian(lambda vel: lagrangian(q, vel), v, create_graph=True)
    mass = torch.stack([torch.autograd.grad(x, v, retain_graph=True)[0] for x in dldv])
    cross = torch.stack([torch.autograd.grad(x, q, retain_graph=True)[0] for x in dldv])
    dldq = torch.autograd.grad(lagrangian(q, v), q)[0]
    expected = torch.linalg.solve(mass, dldq-cross @ v)
    state = torch.cat((q.new_tensor([0,0,0.8,1,0,0,0]),q,q.new_zeros(6),v))
    torch.testing.assert_close(model.acceleration(state)[6:], expected, atol=1e-9, rtol=1e-9)
    self.assertGreater(float(torch.linalg.eigvalsh(mass).min()), 0)

  def test_conservative_energy_rate_vanishes_and_real_forcing_is_unconstrained(self):
    model = ConservativeLagrangian(self.metadata).double()
    state = self.replay.data["state"][0, :1].double().clone()
    state[:,19:] = torch.linspace(-0.3,0.4,18,dtype=torch.float64)
    acceleration = model.acceleration(state)
    dt = 1e-5
    rate = (model.energy(integrate_acceleration(state,acceleration,dt))-model.energy(integrate_acceleration(state,acceleration,-dt))) / (2*dt)
    self.assertLess(float(rate.abs().max()), 1e-5)
    forced = acceleration.clone(); forced[:,0] += 10
    forced_rate = (model.energy(integrate_acceleration(state,forced,dt))-model.energy(integrate_acceleration(state,forced,-dt))) / (2*dt)
    self.assertGreater(float(forced_rate.abs().max()), 1)

  def test_eight_step_training_and_auxiliary_losses_have_finite_gradients(self):
    model = self.model()
    batch = self.replay.gather_windows(torch.tensor([[35,0],[47,1]]), 8, world_history_length=32)
    result = rollout(model,batch,self.library())
    loss,_ = world_model_loss(result,batch,analytic_losses=False)
    auxiliary,parts = model.auxiliary_loss(result,batch,0.2,1e-4,1e-4)
    (loss+auxiliary).backward()
    self.assertTrue(all(torch.isfinite(x) for x in parts.values()))
    for name, parameter in model.named_parameters():
      self.assertIsNotNone(parameter.grad, name)
      self.assertTrue(torch.isfinite(parameter.grad).all(), name)
    self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.gru.parameters()),0)
    torch.testing.assert_close(result["next_state"][1],result["next_state"][1,:1].expand(8,-1))

  def bptt(self, device, eval_mode=False):
    model = self.model(device)
    if eval_mode:
      model.eval()
    actor = MotionActor(self.metadata["default_q"],(16,)).to(device)
    critic = MotionCritic(self.metadata["default_q"],(16,)).to(device)
    replay = ReplayBuffer.from_state_dict(self.replay.state_dict(),device=device)
    library = self.library(device)
    starts = replay.sample_starts(2,horizon=32,clip_lengths=library.lengths,world_history_length=32)
    with frozen_parameters(model,critic):
      result = imagine(actor,model,critic,library,starts,horizon=32,sensor_noise=False)
      result["actions"][0].retain_grad()
      result["states"][:,-1].square().mean().backward()
    grad = result["actions"][0].grad
    self.assertTrue(torch.isfinite(grad).all())
    self.assertGreater(float(grad.abs().sum()),0)
    self.assertTrue(all(p.grad is None for p in model.parameters()))

  def test_cpu_32_step_action_gradient(self):
    self.bptt("cpu")

  @unittest.skipUnless(torch.cuda.is_available(),"CUDA required")
  def test_cuda_32_step_action_gradient(self):
    self.bptt("cuda:0")
    self.bptt("cuda:0",eval_mode=True)

  def test_checkpoint_roundtrip(self):
    model = self.model().eval()
    config = dict(world_dims=(16,),world_model_type="enlnn_gru",world_history_length=32,
      world_gru_hidden_size=16,world_gru_layers=2,world_prediction="state_delta",world_model_normalization=True)
    with tempfile.TemporaryDirectory() as folder:
      path=Path(folder)/"world.pt"
      torch.save(dict(kind="supermimic_world_model",schema_version=1,config=config,
        robot_metadata=self.metadata,simulation={},clips=[],world=model.state_dict()),path)
      restored,_=load_world_model(path,None,"cpu")
    batch=self.replay.sample_windows(2,world_history_length=32)
    torch.testing.assert_close(rollout(model,batch,self.library())["next_state"],
      rollout(restored,batch,self.library())["next_state"],rtol=0,atol=0)

  def test_equal_parameters_and_legacy_constructor_is_identical(self):
    new=build_world_model(self.metadata,(84,403),world_model_type="enlnn_gru",
      world_model_normalization=True,world_gru_hidden_size=960)
    self.assertEqual(sum(p.numel() for p in new.parameters()),8612197)
    for kind in ("mlp","gru"):
      kwargs=dict(world_model_type=kind,world_gru_hidden_size=16)
      torch.manual_seed(5);old=WorldModel(self.metadata,(16,),**kwargs)
      torch.manual_seed(5);factory=build_world_model(self.metadata,(16,),**kwargs)
      for key,value in old.state_dict().items():
        torch.testing.assert_close(value,factory.state_dict()[key],rtol=0,atol=0)
    self.assertEqual(OnlineConfig().world_model_type,"mlp")
    with self.assertRaisesRegex(ValueError,"serial"):
      OnlineConfig(world_model_type="enlnn_gru",compile=False,robot="g1_29dof")


if __name__ == "__main__":
  unittest.main()
