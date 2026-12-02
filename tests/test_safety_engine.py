"""Automated unit & dataset integrity tests for smart-site-safety."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from safety_engine.alerts import AlertStore
from safety_engine.cli import _synthetic_pose, inspect_pose_batch, main as cli_main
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


def test_alert_store_lifecycle_and_safe_exports(tmp_path: Path) -> None:
    db = tmp_path / "alerts.sqlite3"
    store = AlertStore(db)
    a1 = store.record_alert(camera_id="cam-north", level="CRITICAL", reason="疑似倒地/跌倒", torso_angle=82.5)
    a2 = store.record_alert(camera_id="=SUM(1,2)", level="WARNING", reason="未佩戴安全帽", torso_angle=12.0)

    assert store.summary()["total"] == 2
    assert store.summary()["unacknowledged"] == 2
    assert store.acknowledge(a1, "safety-lead", "现场已核查") is True
    assert store.summary()["unacknowledged"] == 1
    assert len(store.list_alerts(level="CRITICAL", acknowledged=True)) == 1

    csv_path = tmp_path / "report.csv"
    csv_text = store.export_csv(csv_path)
    assert "'=SUM(1,2)" in csv_text
    assert csv_path.is_file()

    md_path = tmp_path / "report.md"
    md_text = store.export_markdown_report(md_path)
    assert "智慧工地安全告警巡检报告" in md_text and "safety-lead" in md_text
    assert a2 > a1


def test_cli_inspect_poses_and_report_alerts(tmp_path: Path) -> None:
    payload = [
        {"camera_id": "cam-01", "image_height": 720, "detections": ["helmet"], "poses": [_synthetic_pose("upright").tolist()]},
        {"camera_id": "cam-02", "image_height": 720, "detections": ["head"], "poses": [_synthetic_pose("fallen").tolist()]},
    ]
    in_json = tmp_path / "batch.json"
    in_json.write_text(json.dumps(payload), encoding="utf-8")
    db = tmp_path / "cli_alerts.sqlite3"
    out_md = tmp_path / "shift.md"

    res = inspect_pose_batch(in_json, db)
    assert res["frames"] == 2
    assert res["alerts_persisted"] == 1
    assert res["results"][1]["level"] == "CRITICAL"

    assert cli_main(["report-alerts", "--db", str(db), "--format", "md", "--out", str(out_md)]) == 0
    assert "cam-02" in out_md.read_text(encoding="utf-8")
