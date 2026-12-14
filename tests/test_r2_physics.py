"""Physical invariants and compatibility for the opt-in AMP R2 plant."""
import importlib.util
import sys
import types
import unittest
from pathlib import Path

import torch

from src.tasks.supermimic.config.physics_cfg import R2_PD, R2_TRANSMISSION
from src.tasks.supermimic.config.task_cfg import FoundationConfig
from src.tasks.supermimic.env_cfg import make_env_cfg
from src.tasks.supermimic.models.kinematics import robot_metadata
from src.tasks.supermimic.models.r2_ankle_transmission import AnkleTransmission, matvec2


class R2PhysicsTests(unittest.TestCase):
  def test_unsaturated_virtual_work_and_pd(self):
    tr = AnkleTransmission(128, dtype=torch.float64)
    torch.manual_seed(72)
    q = torch.rand(128, 2, 2, dtype=torch.float64) * .2 - .1
    dq = torch.randn_like(q)
    requested = torch.randn_like(q)
    actual = tr.compute(q, dq, requested)
    self.assertTrue(tr.valid.all())
    torch.testing.assert_close(actual, requested, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close((actual*dq).sum(-1),
                              (tr.motor_torque*tr.motor_velocity).sum(-1))

  def test_saturation_overspeed_filter_and_reset(self):
    tr = AnkleTransmission(20)
    tr.randomize(**R2_TRANSMISSION)
    q = torch.zeros(20,2,2)
    tr.compute(q, torch.zeros_like(q), torch.full_like(q, 1000))
    tr.compute(q, torch.full_like(q, 200), torch.full_like(q, 1000))
    self.assertTrue((tr.motor_torque.abs() <= 112*tr.strength + 1e-4).all())
    self.assertTrue(((tr.motor_torque*tr.motor_velocity).abs() <= 1250*tr.strength + 1e-3).all())
    fast = tr.motor_velocity.abs() >= tr.speed
    self.assertTrue(((tr.motor_torque*tr.motor_velocity)[fast] <= 0).all())
    before = tr.motor_torque.clone()
    ratio = tr.ratio.clone()
    tr.reset(torch.tensor([1,5]))
    torch.testing.assert_close(tr.motor_torque[0], before[0])
    self.assertEqual(tr.motor_torque[[1,5]].abs().sum(), 0)
    torch.testing.assert_close(tr.ratio, ratio)

  def test_plant_ratio_does_not_cancel(self):
    tr = AnkleTransmission(2, dtype=torch.float64)
    tr.randomize(ratio_range=(1.03,1.03))
    q = torch.zeros(2,2,2, dtype=torch.float64)
    requested = torch.ones_like(q)
    torch.testing.assert_close(tr.compute(q,q,requested),1.03*requested)

  def test_full_urdf_ankle_range_is_reachable(self):
    tr=AnkleTransmission(1681)
    grid=torch.cartesian_prod(torch.linspace(-.6,.6,41),torch.linspace(-.52,.52,41))
    q=grid[:,None,:].expand(-1,2,-1)
    tr.compute(q,torch.zeros_like(q),torch.zeros_like(q))
    self.assertTrue(tr.valid.all())

  def test_exact_amp_reference_rollout(self):
    source=Path(__file__).resolve().parents[2]/'Bipedal_AMP/source/legged_lab/legged_lab/assets'
    if not source.is_dir():
      self.skipTest('Independent AMP source checkout unavailable')
    name='_r2_amp_reference_geometry'
    spec=importlib.util.spec_from_file_location(name,source/'bsrl_closed_ankle_geometry.py')
    geom=importlib.util.module_from_spec(spec)
    sys.modules[name]=geom
    try:
      spec.loader.exec_module(geom)
      module=types.ModuleType('_r2_amp_reference_transmission')
      code=(source/'bsrl_ankle_transmission.py').read_text().replace(
        'from legged_lab.assets.bsrl_closed_ankle_geometry import (',f'from {name} import (')
      exec(compile(code,str(source/'bsrl_ankle_transmission.py'),'exec'),module.__dict__)
      ours, reference=AnkleTransmission(32),module.AnkleTransmission(32)
      for tr in (ours,reference):
        torch.manual_seed(137)
        tr.randomize(**R2_TRANSMISSION)
      for _ in range(50):
        q=torch.rand(32,2,2)*.4-.2
        dq=torch.randn_like(q)*25
        torque=torch.randn_like(q)*300
        torch.testing.assert_close(ours.compute(q,dq,torque),reference.compute(q,dq,torque),rtol=0,atol=0)
    finally:
      sys.modules.pop(name,None)

  def test_profile_is_opt_in_and_legacy_metadata_unchanged(self):
    old=make_env_cfg(FoundationConfig(robot='bsrl_12dof'))
    new=make_env_cfg(FoundationConfig.training(robot='bsrl_12dof',physics_profile='amp_r2'))
    self.assertEqual(old.actions['joint_pos'].scale,{'.*':.25})
    self.assertEqual(new.actions['joint_pos'].scale,{'.*':.1})
    self.assertNotIn('ankle_transmission',old.events)
    self.assertEqual(new.events['push_robot'].interval_range_s,(2.5,5.0))
    model=new.scene.entities['robot'].spec_fn().compile()
    import mujoco
    for name in ('joint_left_ankle_pitch','joint_left_ankle_roll','joint_right_ankle_pitch','joint_right_ankle_roll'):
      self.assertFalse(model.jnt_actfrclimited[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,name)])
    self.assertEqual(robot_metadata('bsrl_12dof')['signature'],
      'c742cdd94add77bfaf1baaf4a6145ba8b7680d3467f2da7318172ac078b6c2a6')
    with self.assertRaises(ValueError):
      FoundationConfig(robot='g1_29dof',physics_profile='amp_r2')


if __name__=='__main__':
  unittest.main()
