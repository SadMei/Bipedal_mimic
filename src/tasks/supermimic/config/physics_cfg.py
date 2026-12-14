"""Versioned physical contracts; missing fields in old runs mean legacy."""

CALIBRATED_PROFILE = "amp_r2_calibrated"
R2_PROFILES = ("amp_r2", CALIBRATED_PROFILE)
PHYSICS_PROFILES = ("legacy", *R2_PROFILES)
R2_RUN = "2026-09-28_15-29-53_accad34_scale01_deploypd_robust_r2_ankle_transmission_40000it_8192env_20260928_1531"
R2_PD = {
  "hip_yaw": (200.0, 2.0), "hip_roll": (200.0, 2.0),
  "hip_pitch": (300.0, 2.0), "knee_pitch": (300.0, 2.0),
  "ankle_pitch": (120.0, 0.0), "ankle_roll": (40.0, 0.0),
}
R2_TRANSMISSION = {
  "ratio_range": (0.97, 1.03), "strength_range": (0.9, 1.0),
  "response_time_range": (0.0, 0.005),
}
R2_PUSH = {"x": (-0.3, 0.3), "y": (-0.3, 0.3), "yaw": (-0.2, 0.2)}


def validate_physics_profile(robot, profile):
  if profile not in PHYSICS_PROFILES:
    raise ValueError(f"Unknown physics profile: {profile}")
  if profile in R2_PROFILES and robot != "bsrl_12dof":
    raise ValueError("amp_r2 requires the BSRL serial skeleton with analytical transmission")
