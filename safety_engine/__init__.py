"""Pure-NumPy safety geometry rules, alert persistence, and dataset audit package."""

from .alerts import AlertStore
from .rules import (
    FrameRiskSummary,
    audit_yolo_dataset,
    check_dangerous_pose,
    compute_iou,
    summarize_frame_risk,
    torso_angle_from_vertical,
)

__all__ = [
    "AlertStore",
    "FrameRiskSummary",
    "audit_yolo_dataset",
    "check_dangerous_pose",
    "compute_iou",
    "summarize_frame_risk",
    "torso_angle_from_vertical",
]
