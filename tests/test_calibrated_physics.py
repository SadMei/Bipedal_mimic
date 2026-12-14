"""Independent physical energy/passivity and compatibility checks for Scheme C."""
import torch
from src.tasks.supermimic.models import motor_calibration as cal
from src.tasks.supermimic.models import r2_ankle_geometry as geometry


def test_user_confirmed_hardware_and_units():
    for side in ("left", "right"):
        for axis in ("hip_pitch", "hip_roll", "knee_pitch"):
            assert cal.motor_for_joint(f"joint_{side}_{axis}") == cal.Z90
        for axis in ("hip_yaw", "ankle_pitch", "ankle_roll"):
            assert cal.motor_for_joint(f"joint_{side}_{axis}") == cal.Z70
    assert cal.Z90.inertia == .02844967
    assert cal.Z70.inertia == .00846365
    assert cal.Z90.peak_torque == 216.


def test_friction_passivity_symmetry_and_high_speed_limit():
    v = torch.linspace(-30, 30, 1001, dtype=torch.float64)
    for motor in (cal.Z70, cal.Z90):
        loss = cal.friction_torque(v, motor.coulomb, motor.viscous)
        assert (loss * v).max() <= 1e-12
        torch.testing.assert_close(loss, -cal.friction_torque(-v, motor.coulomb, motor.viscous))
        at_ten = cal.friction_torque(torch.tensor(10.), motor.coulomb, motor.viscous)
        torch.testing.assert_close(at_ten, torch.tensor(-motor.coulomb - 10 * motor.viscous))


def test_reflected_inertia_energy_and_not_equal_pitch_roll():
    geo = geometry.CADAnkleGeometry(dtype=torch.float64)
    q = torch.tensor([[[-.2, 0.], [-.2, 0.]]], dtype=torch.float64)
    jac = geo.jacobian(q)
    matrix = cal.reflected_inertia(jac)
    velocity = torch.tensor([[[.6, -.3], [-.4, .7]]], dtype=torch.float64)
    motor_rate = (jac @ velocity.unsqueeze(-1)).squeeze(-1)
    energy = .5 * torch.einsum("...i,...ij,...j->...", velocity, matrix, velocity)
    torch.testing.assert_close(energy, .5 * cal.Z70.inertia * motor_rate.square().sum(-1))
    assert torch.linalg.eigvalsh(matrix).min() > 0
    assert .0169 < matrix[0, 0, 0, 0] < .0171
    assert .0019 < matrix[0, 0, 1, 1] < .0020


def test_transmission_ratio_changes_inertia_quadratically():
    geo = geometry.CADAnkleGeometry(dtype=torch.float64)
    jac = geo.jacobian(torch.zeros(4, 2, 2, dtype=torch.float64))
    torch.testing.assert_close(cal.reflected_inertia(jac * 1.03),
                               cal.reflected_inertia(jac) * 1.03**2)
    unequal = torch.tensor([.008, .009], dtype=torch.float64)
    expected = jac.transpose(-1, -2) @ torch.diag(unequal) @ jac
    torch.testing.assert_close(cal.reflected_inertia(jac, unequal), expected)


def test_ankle_friction_mapping_preserves_virtual_power():
    geo = geometry.CADAnkleGeometry(dtype=torch.float64)
    q = (torch.rand(300, 2, 2, dtype=torch.float64) - .5) * .6
    dq = torch.randn_like(q)
    ratio = torch.rand_like(q) * .06 + .97
    jac = geo.jacobian(q) * ratio.unsqueeze(-1)
    mv = (jac @ dq.unsqueeze(-1)).squeeze(-1)
    mf = cal.friction_torque(mv, cal.Z70.coulomb, cal.Z70.viscous)
    jf = (jac.transpose(-1, -2) @ mf.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close((jf * dq).sum(-1), (mf * mv).sum(-1))
    assert (jf * dq).sum(-1).max() <= 1e-10

from src.tasks.supermimic.models.calibrated_ankle_transmission import AnkleTransmission as Transmission
from src.tasks.supermimic.models import calibrated_ankle_faults as faults


def make_transmission():
    tr = Transmission(3)
    tr.fault_tracker = faults.AnkleFaultTracker(tr.ratio)
    return tr


def test_transient_fault_latches_exact_input_and_isolates_environment(tmp_path):
    tr = make_transmission()
    q = torch.zeros(3, 2, 2)
    dq = torch.ones_like(q)
    request = torch.full_like(q, 12.)
    inverse = tr.geometry.inverse_kinematics
    def fail_one(pose):
        motor, valid = inverse(pose)
        valid[1, 0] = False
        return motor, valid
    tr.geometry.inverse_kinematics = fail_one
    tr.compute(q, dq, request)
    tracker = tr.fault_tracker
    assert tracker.pending.any(-1).tolist() == [False, True, False]
    assert torch.count_nonzero(tr.joint_torque[1]) == 0
    assert torch.count_nonzero(tr.joint_torque[[0, 2]]) > 0
    tr.geometry.inverse_kinematics = inverse
    tr.compute(q + .01, dq * 2, request * 2)
    assert tr.valid.all()  # geometric recovery cannot erase the episode failure
    assert tracker.pending[1, 0]
    assert tracker.first_step[1, 0] == 1
    torch.testing.assert_close(tracker.first["q"][1, 0], q[1, 0])
    torch.testing.assert_close(tracker.first["dq"][1, 0], dq[1, 0])
    assert torch.count_nonzero(tr.joint_torque[1]) == 0
    tracker.write_first(tmp_path)
    saved = (tmp_path / "first_ankle_fault.json").read_bytes()
    tr.reset(torch.tensor([1]))
    assert not tracker.pending.any()
    assert tracker.first_step[1, 0] == 1
    tr.compute(q, dq, request)
    assert torch.count_nonzero(tr.joint_torque[1]) > 0
    tracker.write_first(tmp_path)
    assert (tmp_path / "first_ankle_fault.json").read_bytes() == saved


# Use the repository's unittest runner; no extra test dependency is required.
import unittest
import tempfile
from pathlib import Path

class CalibratedPhysicsTests(unittest.TestCase):
  def test_physical_invariants(self):
    for name, function in list(globals().items()):
      if name.startswith("test_"):
        with self.subTest(check=name):
          if "tmp_path" in function.__code__.co_varnames:
            with tempfile.TemporaryDirectory() as directory:
              function(Path(directory))
          else:
            function()
