"""Feetech HD-1910 BAM M6 actuator for mjlab GPU training.

Subclasses ``BacklashEncoderBamActuator`` so the same actuator works on both
backlash and non-backlash robot XMLs (encoder-through-backlash feedback
auto-disables when no ``passive_*_backlash`` joints exist).

Why a subclass is needed for Feetech STS/HD-1910 models:
``bam.actuators.STS3215Actuator.compute_control`` rate-limits targets through a
mutable ``self.q_target_smooth`` tensor. Stock ``BamActuator`` never initializes
or resets ``q_target_smooth``, causing an ``AttributeError`` on the first step
and cross-episode state leakage on partial env resets. Here we allocate a
``(num_envs, num_joints)`` tensor and lazily sync ``q_target_smooth[env_ids]``
to the post-reset joint angles on the first ``compute()`` after each reset.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from mjlab.actuator.actuator import ActuatorCmd

from mjlab_microduck.actuator.friction_dr_bam import (
    BacklashEncoderBamActuator,
    BacklashEncoderBamActuatorCfg,
)

HD1910_BAM_JSON: Path = (
    Path(__file__).resolve().parent.parent / "robot" / "hd1910" / "1910_m6.json"
)


class FeetechBamActuator(BacklashEncoderBamActuator):
    """BacklashEncoderBamActuator with per-env STS3215 ``q_target_smooth`` management."""

    def initialize(self, mj_model, model, data, device) -> None:
        super().initialize(mj_model, model, data, device)
        act = self._bam_model.actuator
        self._has_smooth_target = type(act).__name__ == "STS3215Actuator" or hasattr(
            act, "q_target_smooth"
        )
        if self._has_smooth_target:
            num_envs = data.nworld
            num_joints = len(self._dof_ids)
            act.q_target_smooth = torch.zeros(
                num_envs, num_joints, dtype=torch.float32, device=device
            )
            self._smooth_needs_sync = torch.ones(
                num_envs, dtype=torch.bool, device=device
            )
        else:
            self._smooth_needs_sync = None

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        if self._smooth_needs_sync is None:
            return
        if env_ids is None:
            self._smooth_needs_sync.fill_(True)
        else:
            self._smooth_needs_sync[env_ids] = True

    def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
        if self._smooth_needs_sync is not None and bool(self._smooth_needs_sync.any()):
            mask = self._smooth_needs_sync
            self._bam_model.actuator.q_target_smooth[mask] = cmd.pos[mask].detach()
            self._smooth_needs_sync[mask] = False
        return super().compute(cmd)


@dataclass(kw_only=True)
class FeetechBamActuatorCfg(BacklashEncoderBamActuatorCfg):
    """BAM M6 actuator config pre-populated for Feetech HD-1910 servos."""

    json_path: str | None = str(HD1910_BAM_JSON)
    target_names_expr: tuple[str, ...] = (r"^(?!passive_).*",)
    kp_fw: float | None = 5.0
    vin_range: tuple[float, float] | None = (7.4, 8.0)
    vin_drop_gain_range: tuple[float, float] | None = (0.0, 0.2)
    vin_min: float | None = 7.0
    delay_min_lag: int = 3
    delay_max_lag: int = 6

    def build(self, entity, target_ids, target_names) -> FeetechBamActuator:
        return FeetechBamActuator(self, entity, target_ids, target_names)
