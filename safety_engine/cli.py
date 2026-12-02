"""Headless CLI for smart-site-safety dataset auditing, batch pose inspection, alert reporting & benchmarking."""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from .alerts import AlertStore
from .rules import audit_yolo_dataset, check_dangerous_pose, summarize_frame_risk


def _synthetic_pose(mode: str) -> np.ndarray:
    kps = np.zeros((17, 3), dtype=np.float32)
    if mode == "upright":
        pts = {0: (200, 100), 5: (180, 160), 6: (220, 160), 11: (185, 320), 12: (215, 320), 15: (185, 500), 16: (215, 500)}
    elif mode == "fallen":
        pts = {0: (100, 420), 5: (170, 415), 6: (175, 430), 11: (320, 420), 12: (325, 435), 15: (460, 425), 16: (465, 435)}
    else:  # bending
        pts = {0: (330, 260), 5: (270, 230), 6: (280, 240), 11: (180, 320), 12: (190, 330), 15: (185, 500), 16: (195, 500)}
    for idx, (x, y) in pts.items():
        kps[idx] = [x, y, 0.92]
    return kps


def run_benchmark(iterations: int = 20000) -> dict:
    poses = [_synthetic_pose("upright"), _synthetic_pose("fallen"), _synthetic_pose("bending")]
    for p in poses:
        check_dangerous_pose(p, 720, 38.0, 58.0, 1.15)
    t0 = time.perf_counter()
    alerts = 0
    for i in range(iterations):
        flag, _, _ = check_dangerous_pose(poses[i % 3], 720, 38.0, 58.0, 1.15)
        if flag:
            alerts += 1
    elapsed = time.perf_counter() - t0
    return {
        "runtime": f"Python {platform.python_version()} ({platform.system()}/{platform.machine()})",
        "iterations": iterations,
        "alerts_triggered": alerts,
        "avg_us": round((elapsed * 1e6) / iterations, 2),
        "poses_per_sec": round(iterations / elapsed, 1),
    }


def inspect_pose_batch(input_json: Path, db_path: Path | None = None) -> dict:
    """Evaluate a JSON list of frame pose/helmet payloads and optionally persist alerts to SQLite."""
    frames = json.loads(input_json.read_text(encoding="utf-8"))
    store = AlertStore(db_path) if db_path else None
    results = []
    persisted = 0
    for idx, frame in enumerate(frames):
        cam = str(frame.get("camera_id", "cam-01"))
        img_h = int(frame.get("image_height", 720))
        helmets = list(frame.get("detections", []))
        pose_labels: list[str] = []
        max_angle = 0.0
        for kp in frame.get("poses", []):
            arr = np.asarray(kp, dtype=np.float32)
            _flag, lbl, ang = check_dangerous_pose(arr, img_h, 38.0, 58.0, 1.15)
            pose_labels.append(lbl)
            max_angle = max(max_angle, float(ang))
        summary = summarize_frame_risk(helmets, pose_labels)
        if store is not None and summary.level != "NORMAL":
            reason = ", ".join(p for p in pose_labels if p != "正常姿态") or "未佩戴安全帽"
            store.record_alert(
                camera_id=cam,
                level=summary.level,
                reason=reason,
                torso_angle=max_angle,
                details={"frame_index": idx, "detections": helmets, "poses": pose_labels},
            )
            persisted += 1
        results.append({
            "frame_index": idx,
            "camera_id": cam,
            "level": summary.level,
            "max_angle": round(max_angle, 1),
            "pose_labels": pose_labels,
        })
    return {"frames": len(frames), "alerts_persisted": persisted, "results": results}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m safety_engine.cli", description="智慧工地安全规则引擎与告警 CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_aud = sub.add_parser("audit-dataset", help="校验 YOLO 数据集标注格式与坐标范围")
    p_aud.add_argument("--root", type=Path, default=Path("data/HelmetHead"))

    p_b = sub.add_parser("bench", help="运行 17 关键点姿态风险判定规则微基准")
    p_b.add_argument("-n", "--iterations", type=int, default=20000)

    p_ins = sub.add_parser("inspect-poses", help="批量离线评估关键点 JSON 并持久化告警到 SQLite")
    p_ins.add_argument("input_json", type=Path)
    p_ins.add_argument("--db", type=Path, default=None)

    p_rep = sub.add_parser("report-alerts", help="导出持久化安全告警报告 (json/csv/md)")
    p_rep.add_argument("--db", type=Path, required=True)
    p_rep.add_argument("--format", choices=["json", "csv", "md"], default="md")
    p_rep.add_argument("--out", type=Path, default=None)

    args = ap.parse_args(argv)
    if args.cmd == "audit-dataset":
        res = audit_yolo_dataset(args.root)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["error_count"] == 0 else 1
    if args.cmd == "bench":
        print(json.dumps(run_benchmark(args.iterations), indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "inspect-poses":
        res = inspect_pose_batch(args.input_json, args.db)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "report-alerts":
        store = AlertStore(args.db)
        if args.format == "csv":
            out = store.export_csv(args.out)
        elif args.format == "md":
            out = store.export_markdown_report(args.out)
        else:
            out = json.dumps({"summary": store.summary(), "alerts": store.list_alerts()}, indent=2, ensure_ascii=False)
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(out, encoding="utf-8")
        if not args.out:
            print(out)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
