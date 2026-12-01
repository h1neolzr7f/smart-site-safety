"""Automated unit & dataset integrity tests for smart-site-safety."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from safety_engine.cli import _synthetic_pose, main as cli_main
from safety_engine.rules import (
    audit_yolo_dataset,
    check_dangerous_pose,
    compute_iou,
    summarize_frame_risk,
    torso_angle_from_vertical,
)


def test_torso_angle_cardinal_and_diagonal() -> None:
    assert torso_angle_from_vertical(np.array([100.0, 100.0]), np.array([100.0, 200.0])) == pytest.approx(0.0)
    assert torso_angle_from_vertical(np.array([200.0, 100.0]), np.array([100.0, 100.0])) == pytest.approx(90.0)
    assert torso_angle_from_vertical(np.array([200.0, 100.0]), np.array([100.0, 200.0])) == pytest.approx(45.0)


def test_pose_rules_upright_fallen_bending() -> None:
    flag_up, lbl_up, ang_up = check_dangerous_pose(_synthetic_pose("upright"), 720, 38.0, 58.0, 1.15)
    assert flag_up is False and lbl_up == "正常姿态" and ang_up < 5.0

    flag_fall, lbl_fall, ang_fall = check_dangerous_pose(_synthetic_pose("fallen"), 720, 38.0, 58.0, 1.15)
    assert flag_fall is True and "倒地" in lbl_fall and ang_fall > 75.0

    flag_bend, lbl_bend, ang_bend = check_dangerous_pose(_synthetic_pose("bending"), 720, 38.0, 58.0, 1.15)
    assert flag_bend is True and "俯身" in lbl_bend and ang_bend >= 38.0


def test_pose_rules_sparse_or_short_keypoints_return_normal() -> None:
    assert check_dangerous_pose(np.zeros((5, 3)), 720, 38.0, 58.0, 1.15) == (False, "正常姿态", 0.0)
    assert check_dangerous_pose(np.zeros((17, 3)), 720, 38.0, 58.0, 1.15) == (False, "正常姿态", 0.0)


def test_compute_iou_exact_and_disjoint() -> None:
    assert compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == pytest.approx(0.0)
    assert compute_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50.0 / 150.0)


def test_summarize_frame_risk_levels() -> None:
    assert summarize_frame_risk(["helmet", "helmet"], ["正常姿态"]).level == "NORMAL"
    assert summarize_frame_risk(["helmet", "head"], ["正常姿态"]).level == "WARNING"
    assert summarize_frame_risk(["helmet"], ["危险俯身/临边探空"]).level == "WARNING"
    assert summarize_frame_risk(["helmet"], ["疑似倒地/跌倒"]).level == "CRITICAL"
    assert summarize_frame_risk(["head"], ["危险俯身/临边探空"]).level == "CRITICAL"


def test_audit_yolo_dataset_catches_bad_boxes(tmp_path: Path) -> None:
    (tmp_path / "train" / "images").mkdir(parents=True)
    (tmp_path / "train" / "labels").mkdir(parents=True)
    (tmp_path / "train" / "images" / "a.jpg").write_bytes(b"\xff\xd8\xff")
    (tmp_path / "train" / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n1 1.5 0.5 0.2 0.2\n", encoding="utf-8")
    report = audit_yolo_dataset(tmp_path)
    assert report["splits"]["train"]["boxes"] == 1
    assert report["error_count"] == 1


def test_bundled_dataset_audit_and_cli() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ds = repo_root / "data" / "HelmetHead"
    if ds.is_dir():
        res = audit_yolo_dataset(ds)
        assert res["error_count"] == 0
    assert cli_main(["bench", "-n", "100"]) == 0
