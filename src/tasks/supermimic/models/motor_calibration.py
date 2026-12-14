"""Scheme C, output-shaft units; user-corrected hardware map (2026-12-07).

Pure Torch helpers, also usable by deployment and offline audits. These values
already include the confirmed RMS-to-peak conversion. Do not multiply by sqrt(2)
or the gearbox ratio again. Jout includes the internal rotating assembly; it is
not link/CAD inertia and Jout/N**2 is not an additional inertia.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import torch


@dataclass(frozen=True)
class MotorCalibration:
    model: str
    ratio: int
    inertia: float
    coulomb: float
    viscous: float
    kt_apeak: float
    continuous_arms: float
    peak_torque: float
    peak_speed: float
    peak_power: float


Z70 = MotorCalibration("SETZ70-1EB-J", 16, .00846365, .492394, .01677001,
                       1.26, 9., 112., 250. * 2 * math.pi / 60, 1250.)
Z90 = MotorCalibration("SETZ90-1FF-J", 18, .02844967, .891132, .11444466,
                       2.16, 10., 216., 144.5 * 2 * math.pi / 60, 1050.)
R2_PD = {"hip_yaw": (200., 2.), "hip_roll": (200., 2.),
         "hip_pitch": (300., 2.), "knee_pitch": (300., 2.),
         "ankle_pitch": (120., 0.), "ankle_roll": (40., 0.)}
ANKLE_REFERENCE = (-.2, 0.)
FRICTION_VELOCITY = .1  # numerical regularization [rad/s], NOT an identified parameter


def motor_for_joint(name):
    if name.endswith(("_hip_pitch", "_hip_roll", "_knee_pitch")):
        return Z90
    if name.endswith(("_hip_yaw", "_ankle_pitch", "_ankle_roll")):
        return Z70
    raise ValueError(f"No confirmed motor assignment for {name}")


def friction_torque(velocity, coulomb, viscous, regularization=FRICTION_VELOCITY):
    """Passive output-shaft torque; smooth kinetic friction, not static stiction."""
    # Tensor coefficients are validated once by the startup randomization event;
    # avoid synchronizing CUDA on every 5 ms actuator evaluation.
    if (regularization <= 0
            or (not isinstance(coulomb, torch.Tensor) and coulomb < 0)
            or (not isinstance(viscous, torch.Tensor) and viscous < 0)):
        raise ValueError("Invalid friction parameters")
    return -coulomb * torch.tanh(velocity / regularization) - viscous * velocity


def reflected_inertia(jacobian, motor_inertia=Z70.inertia):
    """Full J.T diag(Jout) J; J maps joint rates to gearbox-output rates."""
    inertia = torch.as_tensor(motor_inertia, device=jacobian.device, dtype=jacobian.dtype)
    # Avoid tiny GEMMs/einsum: global PPO TF32 must not round a physical inertia
    # differently in the startup writer and the read-back audit.
    outer = jacobian.unsqueeze(-1) * jacobian.unsqueeze(-2)
    weighted = outer * (inertia[..., None, None] if inertia.ndim else inertia)
    return weighted.sum(dim=-3)


def calibration_metadata():
    return {"version": "scheme_c_dr_localreset_20261208", "Z70": asdict(Z70), "Z90": asdict(Z90),
            "hardware_map": {"hip_pitch": "Z90", "hip_yaw": "Z70", "hip_roll": "Z90",
                             "knee_pitch": "Z90", "ankle_motors": "Z70"},
            "sqrt2_already_applied": True, "independent_torque_calibration": False,
            "peak_envelope": "nameplate; not q1000 or current-derived alternative",
            "friction_model": "-c*tanh(output_velocity/0.1)-b*output_velocity",
            "friction_regularization_rad_s": FRICTION_VELOCITY,
            "identified_parameter_randomization": {
                "distribution": "uniform", "inertia_scale": [.8, 1.2],
                "coulomb_scale": [.8, 1.2], "viscous_scale": [.8, 1.2],
                "sampling": "independent per environment and motor at startup; persists across reset",
                "basis": "R2 armature relative range; engineering uncertainty, not a fitted confidence interval"},
            "ankle_failure_policy": "first-input capture; local geometry terminates episode; nonfinite aborts run",
            "ankle_inertia_model": "constant diagonal of J_ref.T diag(Jout) J_ref",
            "ankle_reference_pitch_roll": ANKLE_REFERENCE,
            "ankle_inertia_limitations": "reference linearization; omits off-diagonal and pose variation",
            "r2_pd": R2_PD}
