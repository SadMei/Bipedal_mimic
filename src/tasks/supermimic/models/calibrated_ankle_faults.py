"""Latched analytical-ankle failures, captured before torque masking/reset.

Finite geometric failures terminate only the affected episode. Nonfinite plant
state/commands remain fatal. No closed-chain bodies or validity bypasses.
"""
from pathlib import Path
import json
import torch


class AnkleFaultTracker:
    def __init__(self, template):
        self.pending = torch.zeros_like(template[..., 0], dtype=torch.bool)
        self.nonfinite = torch.zeros_like(self.pending)
        self.first_step = torch.full_like(self.pending, -1, dtype=torch.long)
        self.count = torch.zeros_like(self.first_step)
        self.first = {name: torch.zeros_like(template) for name in (
            "q", "dq", "requested_joint_torque", "motor_angles", "ratio", "strength", "response_time")}
        self.first["jacobian"] = torch.zeros_like(template.unsqueeze(-1).expand(*template.shape, 2))
        self.reason = torch.zeros_like(self.first_step)
        self.step = 0
        self.record_written = False

    def observe(self, q, dq, request, motor, jac, reachable, invertible, tr):
        self.step += 1
        finite = (torch.isfinite(q).all(-1) & torch.isfinite(dq).all(-1)
                  & torch.isfinite(request).all(-1))
        bad = ~(reachable & invertible & finite)
        first = bad & (self.first_step < 0)
        self.count.add_((bad & ~self.pending).long())
        self.first_step.copy_(torch.where(first, self.step, self.first_step))
        reason = (~reachable).long() + 2 * (~invertible).long() + 4 * (~finite).long()
        self.reason.copy_(torch.where(first, reason, self.reason))
        values = dict(q=q, dq=dq, requested_joint_torque=request, motor_angles=motor,
                      jacobian=jac, ratio=tr.ratio, strength=tr.strength, response_time=tr.response_time)
        for name, value in values.items():
            mask = first.reshape(*first.shape, *([1] * (value.ndim - first.ndim)))
            self.first[name].copy_(torch.where(mask, value, self.first[name]))
        self.pending.logical_or_(bad)
        self.nonfinite.logical_or_(~finite)

    def reset(self, env_ids=None):
        rows = slice(None) if env_ids is None else env_ids
        self.pending[rows] = False
        self.nonfinite[rows] = False
        # Lifetime first evidence/counts survive episode resets.

    def write_first(self, directory):
        if self.record_written or not self.pending.any().item():
            return
        first_step = self.first_step[self.first_step >= 0].min()
        selected = self.first_step == first_step
        indices = selected.nonzero().cpu().tolist()
        snapshot = {name: value[selected].detach().cpu() for name, value in self.first.items()}
        snapshot.update(env_leg=indices, physics_step=int(first_step), reason=self.reason[selected].cpu())
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(snapshot, directory / "first_ankle_fault.pt")
        summary = {key: value.tolist() if isinstance(value, torch.Tensor) else value
                   for key, value in snapshot.items()}
        summary.update(reason_bits={"unreachable": 1, "singular_jacobian": 2, "nonfinite_input": 4},
                       capture_time="first invalid physics input, before masking and episode reset")
        (directory / "first_ankle_fault.json").write_text(json.dumps(summary, indent=2) + "\n")
        self.record_written = True
        print(f"[AnkleFault] first physics_step={int(first_step)} env_leg={indices}; "
              f"evidence={directory / 'first_ankle_fault.json'}", flush=True)
