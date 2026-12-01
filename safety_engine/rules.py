"""Pure-NumPy safety geometry, 17-keypoint COCO posture rules, and YOLO dataset audit."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def keypoint_xyc(keypoints: Any) -> np.ndarray:
    """Normalize Ultralytics Keypoints tensor or plain array/list to shape (N, 3)."""
    if not isinstance(keypoints, np.ndarray) and hasattr(keypoints, "data") and hasattr(keypoints.data, "detach"):
        data = keypoints.data.detach().cpu().numpy()
    else:
        data = np.asarray(keypoints, dtype=np.float32)
    if data.ndim == 3:
        data = data[0]
    return data


def visible_points(kps: np.ndarray, indices: list[int], min_conf: float = 0.35) -> list[np.ndarray]:
    points: list[np.ndarray] = []
    for index in indices:
        if index < len(kps) and kps[index][2] >= min_conf:
            points.append(kps[index])
    return points


def midpoint(points: list[np.ndarray]) -> np.ndarray | None:
    if not points:
        return None
    return np.mean(np.array([[p[0], p[1]] for p in points], dtype=np.float64), axis=0)


def torso_angle_from_vertical(shoulder_center: np.ndarray, hip_center: np.ndarray) -> float:
    dx = abs(float(shoulder_center[0] - hip_center[0]))
    dy = abs(float(shoulder_center[1] - hip_center[1]))
    if dy < 1e-6:
        return 90.0
    return float(np.degrees(np.arctan(dx / dy)))


def check_dangerous_pose(
    keypoints: Any,
    frame_height: int,
    bend_angle_threshold: float,
    fall_angle_threshold: float,
    fall_ratio_threshold: float,
) -> tuple[bool, str, float]:
    """Classify 17-keypoint COCO pose into normal, dangerous bending, or suspected fall."""
    kps = keypoint_xyc(keypoints)
    if len(kps) < 17:
        return False, "正常姿态", 0.0

    shoulders = visible_points(kps, [5, 6], 0.35)
    hips = visible_points(kps, [11, 12], 0.35)
    core_points = visible_points(kps, [5, 6, 11, 12], 0.35)
    all_visible = visible_points(kps, list(range(17)), 0.30)
    if len(core_points) < 3 or len(all_visible) < 5:
        return False, "正常姿态", 0.0

    shoulder_center = midpoint(shoulders)
    hip_center = midpoint(hips)
    if shoulder_center is None or hip_center is None:
        return False, "正常姿态", 0.0

    torso_angle = torso_angle_from_vertical(shoulder_center, hip_center)
    xy = np.array([[p[0], p[1]] for p in all_visible], dtype=np.float64)
    width = float(np.max(xy[:, 0]) - np.min(xy[:, 0]))
    height = float(np.max(xy[:, 1]) - np.min(xy[:, 1]))
    ratio = width / max(height, 1.0)

    nose = kps[0] if len(kps) > 0 and kps[0][2] >= 0.30 else None
    ankle_points = visible_points(kps, [15, 16], 0.30)
    knee_points = visible_points(kps, [13, 14], 0.30)
    foot_center = midpoint(ankle_points or knee_points)

    is_fallen = torso_angle >= fall_angle_threshold and ratio >= fall_ratio_threshold
    if foot_center is not None and nose is not None:
        vertical_span = abs(float(foot_center[1] - nose[1]))
        is_fallen = is_fallen or (ratio >= fall_ratio_threshold and vertical_span < frame_height * 0.35)
    if is_fallen:
        return True, "疑似倒地/跌倒", torso_angle

    is_bending = torso_angle >= bend_angle_threshold
    if nose is not None:
        is_bending = is_bending and (nose[1] >= shoulder_center[1] or shoulder_center[1] < frame_height * 0.35)
    if is_bending:
        return True, "危险俯身/临边探空", torso_angle

    return False, "正常姿态", torso_angle


def compute_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    """Compute intersection-over-union for two (x1, y1, x2, y2) bounding boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


@dataclass(frozen=True)
class FrameRiskSummary:
    level: str  # NORMAL | WARNING | CRITICAL
    helmet_count: int
    no_helmet_count: int
    pose_alerts: tuple[str, ...]


def summarize_frame_risk(
    helmet_labels: list[str],
    pose_alerts: list[str],
) -> FrameRiskSummary:
    """Aggregate helmet detection labels and pose alerts into deterministic site risk level."""
    helmets = sum(1 for lbl in helmet_labels if str(lbl).strip().lower() == "helmet")
    heads = sum(1 for lbl in helmet_labels if str(lbl).strip().lower() in {"head", "no_helmet", "no-helmet"})
    alerts = tuple(a for a in pose_alerts if a and a != "正常姿态")
    has_fall = any("倒地" in a or "跌倒" in a for a in alerts)
    if has_fall or (heads > 0 and alerts):
        level = "CRITICAL"
    elif heads > 0 or alerts:
        level = "WARNING"
    else:
        level = "NORMAL"
    return FrameRiskSummary(level=level, helmet_count=helmets, no_helmet_count=heads, pose_alerts=alerts)


def audit_yolo_dataset(dataset_root: Path, valid_classes: set[int] | None = None) -> dict[str, Any]:
    """Validate YOLO split directories (train/valid/test) and label coordinate bounds [0, 1]."""
    valid_classes = valid_classes if valid_classes is not None else {0, 1}
    root = Path(dataset_root)
    splits: dict[str, Any] = {}
    errors: list[str] = []

    for split in ("train", "valid", "test"):
        img_dir = root / split / "images"
        lbl_dir = root / split / "labels"
        if not img_dir.is_dir():
            continue
        imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
        lbls = sorted(lbl_dir.glob("*.txt")) if lbl_dir.is_dir() else []
        class_counts: dict[int, int] = {c: 0 for c in valid_classes}
        box_count = 0
        for lf in lbls:
            for lineno, raw in enumerate(lf.read_text("utf-8", errors="replace").splitlines(), 1):
                line = raw.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 5:
                    errors.append(f"{lf.name}:{lineno} expected 5 columns, got {len(parts)}")
                    continue
                try:
                    cid = int(parts[0])
                    coords = [float(x) for x in parts[1:]]
                except ValueError:
                    errors.append(f"{lf.name}:{lineno} non-numeric token")
                    continue
                if cid not in valid_classes:
                    errors.append(f"{lf.name}:{lineno} unknown class_id {cid}")
                    continue
                if any(v < 0.0 or v > 1.0 for v in coords):
                    errors.append(f"{lf.name}:{lineno} out-of-range coord {coords}")
                    continue
                class_counts[cid] = class_counts.get(cid, 0) + 1
                box_count += 1
        splits[split] = {
            "images": len(imgs),
            "label_files": len(lbls),
            "boxes": box_count,
            "class_counts": class_counts,
        }

    return {"dataset_root": str(root), "splits": splits, "error_count": len(errors), "errors": errors[:20]}
