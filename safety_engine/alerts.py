"""SQLite WAL persistent alert store and CSV/Markdown incident report generator."""
from __future__ import annotations

import csv
import io
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _safe_csv_cell(value: Any) -> str:
    s = "" if value is None else str(value)
    if s and s[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + s
    return s


class AlertStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS safety_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    level TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    torso_angle REAL NOT NULL DEFAULT 0.0,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    acknowledged INTEGER NOT NULL DEFAULT 0,
                    acknowledged_by TEXT NOT NULL DEFAULT '',
                    ack_note TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_alerts_level_time ON safety_alerts (level, created_at)"
            )

    def record_alert(
        self,
        *,
        camera_id: str,
        level: str,
        reason: str,
        torso_angle: float = 0.0,
        details: dict[str, Any] | None = None,
        created_at: str | None = None,
    ) -> int:
        lvl = level.upper().strip()
        if lvl not in {"NORMAL", "WARNING", "CRITICAL"}:
            raise ValueError(f"Unsupported alert level: {level}")
        ts = created_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO safety_alerts (created_at, camera_id, level, reason, torso_angle, details_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (ts, camera_id.strip() or "cam-01", lvl, reason.strip(), float(torso_angle), json.dumps(details or {}, ensure_ascii=False)),
            )
            return int(cur.lastrowid)

    def acknowledge(self, alert_id: int, operator: str, note: str = "") -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE safety_alerts
                SET acknowledged = 1, acknowledged_by = ?, ack_note = ?
                WHERE id = ?
                """,
                (operator.strip() or "operator", note.strip(), int(alert_id)),
            )
            return cur.rowcount > 0

    def list_alerts(
        self,
        *,
        level: str | None = None,
        camera_id: str | None = None,
        acknowledged: bool | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if level:
            clauses.append("level = ?")
            params.append(level.upper().strip())
        if camera_id:
            clauses.append("camera_id = ?")
            params.append(camera_id.strip())
        if acknowledged is not None:
            clauses.append("acknowledged = ?")
            params.append(1 if acknowledged else 0)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM safety_alerts {where} ORDER BY id DESC LIMIT ?"
        params.append(max(1, int(limit)))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["acknowledged"] = bool(d["acknowledged"])
            d["details"] = json.loads(d.pop("details_json") or "{}")
            out.append(d)
        return out

    def summary(self) -> dict[str, Any]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM safety_alerts").fetchone()[0]
            by_level = dict(
                conn.execute("SELECT level, COUNT(*) FROM safety_alerts GROUP BY level").fetchall()
            )
            unacked = conn.execute(
                "SELECT COUNT(*) FROM safety_alerts WHERE acknowledged = 0"
            ).fetchone()[0]
        return {
            "total": int(total),
            "unacknowledged": int(unacked),
            "by_level": {k: int(v) for k, v in sorted(by_level.items())},
        }

    def export_csv(self, out_path: str | Path | None = None) -> str:
        alerts = self.list_alerts(limit=10000)
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(["id", "created_at", "camera_id", "level", "reason", "torso_angle", "acknowledged", "acknowledged_by", "ack_note"])
        for a in alerts:
            writer.writerow([
                a["id"],
                _safe_csv_cell(a["created_at"]),
                _safe_csv_cell(a["camera_id"]),
                _safe_csv_cell(a["level"]),
                _safe_csv_cell(a["reason"]),
                f"{a['torso_angle']:.1f}",
                "yes" if a["acknowledged"] else "no",
                _safe_csv_cell(a["acknowledged_by"]),
                _safe_csv_cell(a["ack_note"]),
            ])
        text = buf.getvalue()
        if out_path is not None:
            p = Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
        return text

    def export_markdown_report(self, out_path: str | Path | None = None) -> str:
        s = self.summary()
        alerts = self.list_alerts(limit=500)
        lines = [
            "# 智慧工地安全告警巡检报告",
            "",
            f"- 告警总数：**{s['total']}**",
            f"- 待确认告警：**{s['unacknowledged']}**",
            f"- 级别分布：`{json.dumps(s['by_level'], ensure_ascii=False)}`",
            "",
            "| ID | 时间 (UTC) | 机位 | 级别 | 风险原因 | 躯干倾角 | 确认状态 |",
            "|---:|---|---|---|---|---:|---|",
        ]
        for a in alerts:
            ack = f"已确认 ({a['acknowledged_by']})" if a["acknowledged"] else "待处理"
            lines.append(
                f"| {a['id']} | {a['created_at']} | {a['camera_id']} | **{a['level']}** | {a['reason']} | {a['torso_angle']:.1f}° | {ack} |"
            )
        text = "\n".join(lines) + "\n"
        if out_path is not None:
            p = Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
        return text
