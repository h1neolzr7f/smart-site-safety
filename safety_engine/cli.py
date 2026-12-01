"""Headless CLI for smart-site-safety dataset auditing and pose-rule benchmarking."""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from .rules import audit_yolo_dataset, check_dangerous_pose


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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m safety_engine.cli", description="智慧工地安全规则引擎 CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_aud = sub.add_parser("audit-dataset", help="校验 YOLO 数据集标注格式与坐标范围")
    p_aud.add_argument("--root", type=Path, default=Path("data/HelmetHead"))
    p_b = sub.add_parser("bench", help="运行 17 关键点姿态风险判定规则微基准")
    p_b.add_argument("-n", "--iterations", type=int, default=20000)

    args = ap.parse_args(argv)
    if args.cmd == "audit-dataset":
        res = audit_yolo_dataset(args.root)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["error_count"] == 0 else 1
    if args.cmd == "bench":
        print(json.dumps(run_benchmark(args.iterations), indent=2, ensure_ascii=False))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
