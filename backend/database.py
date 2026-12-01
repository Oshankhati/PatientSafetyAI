import sqlite3
import json
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import Any

DATABASE_PATH = Path(__file__).resolve().parent.parent / "patientsafetyai.db"


def get_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def _ensure_column(connection: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    columns = {
        row["name"]
        for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
    }
    if column not in columns:
        connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def initialize_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS staff (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                staff_id TEXT NOT NULL UNIQUE COLLATE NOCASE,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                role TEXT NOT NULL DEFAULT 'Nurse',
                department TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS app_settings (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                settings_json TEXT NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS event_acknowledgements (
                event_id TEXT PRIMARY KEY,
                staff_id TEXT NOT NULL,
                acknowledged_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                alert_id TEXT PRIMARY KEY,
                event_id TEXT NOT NULL UNIQUE,
                person_id INTEGER,
                event_type TEXT NOT NULL,
                risk_level TEXT NOT NULL,
                risk_score REAL,
                zone TEXT,
                room_id TEXT,
                patient_id TEXT,
                timestamp TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('ACTIVE', 'ACKNOWLEDGED', 'RESOLVED')),
                acknowledged_by TEXT,
                acknowledged_at TEXT,
                escalation_level INTEGER NOT NULL DEFAULT 0,
                escalated_by TEXT,
                created_at TEXT NOT NULL,
                resolved_by TEXT,
                resolved_at TEXT,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                is_test INTEGER NOT NULL DEFAULT 0
            )
        """)
        _ensure_column(connection, "alerts", "is_test", "INTEGER NOT NULL DEFAULT 0")
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_alerts_created_at
            ON alerts(created_at DESC)
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_alerts_status
            ON alerts(status, created_at DESC)
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS notification_devices (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                device_token TEXT NOT NULL,
                platform TEXT NOT NULL CHECK (platform IN ('web', 'android')),
                device_name TEXT NOT NULL DEFAULT '',
                enabled INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL
            )
        """)
        connection.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_notification_devices_user_token
            ON notification_devices(user_id, device_token)
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_notification_devices_enabled
            ON notification_devices(enabled, last_seen_at DESC)
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS notification_logs (
                notification_id TEXT PRIMARY KEY,
                alert_id TEXT,
                channel TEXT NOT NULL CHECK (channel IN ('email', 'sms', 'push')),
                recipient TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('PENDING', 'SENT', 'FAILED')),
                provider TEXT NOT NULL,
                attempted_at TEXT NOT NULL,
                sent_at TEXT,
                failure_reason TEXT,
                is_test INTEGER NOT NULL DEFAULT 0,
                escalation_level INTEGER NOT NULL DEFAULT 0
            )
        """)
        _ensure_column(
            connection,
            "notification_logs",
            "escalation_level",
            "INTEGER NOT NULL DEFAULT 0",
        )
        connection.execute("""
            CREATE TABLE IF NOT EXISTS alert_escalations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                alert_id TEXT NOT NULL,
                level INTEGER NOT NULL CHECK (level IN (2, 3)),
                scheduled_at TEXT NOT NULL,
                executed_at TEXT,
                cancelled_at TEXT,
                status TEXT NOT NULL CHECK (
                    status IN ('SCHEDULED', 'EXECUTED', 'CANCELLED', 'FAILED')
                ),
                failure_reason TEXT,
                UNIQUE(alert_id, level)
            )
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_alert_escalations_due
            ON alert_escalations(status, scheduled_at)
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS notification_settings (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                settings_json TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                updated_by TEXT NOT NULL
            )
        """)
        connection.execute("DROP INDEX IF EXISTS idx_notification_alert_delivery")
        connection.execute("""
            CREATE UNIQUE INDEX idx_notification_alert_delivery
            ON notification_logs(alert_id, channel, recipient, escalation_level)
            WHERE alert_id IS NOT NULL
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_notification_logs_attempted
            ON notification_logs(attempted_at DESC)
        """)
        connection.commit()


def _alert_from_row(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    alert = dict(row)
    alert["metadata"] = json.loads(alert.pop("metadata_json"))
    alert["acknowledged"] = alert["acknowledged_at"] is not None
    alert["is_test"] = bool(alert.get("is_test", 0))
    return alert


def create_alert_if_new(
    alert: dict[str, Any],
    dedup_seconds: int,
) -> dict[str, Any] | None:
    """Persist an alert unless its event or same-person/type cooldown is a duplicate."""
    now = datetime.now(timezone.utc)
    cutoff = (now.timestamp() - max(0, dedup_seconds))
    cutoff_iso = datetime.fromtimestamp(cutoff, timezone.utc).isoformat()
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        existing = connection.execute(
            """
            SELECT * FROM alerts
            WHERE event_id = ?
               OR (
                    is_test = 0
                    AND person_id IS ?
                    AND event_type = ?
                    AND created_at >= ?
               )
            ORDER BY created_at DESC LIMIT 1
            """,
            (
                alert["event_id"],
                alert.get("person_id"),
                alert["event_type"],
                cutoff_iso,
            ),
        ).fetchone()
        if existing is not None:
            connection.commit()
            return None

        connection.execute(
            """
            INSERT INTO alerts (
                alert_id, event_id, person_id, event_type, risk_level, risk_score,
                zone, room_id, patient_id, timestamp, status, acknowledged_by,
                acknowledged_at, escalation_level, created_at, resolved_by,
                resolved_at, metadata_json, is_test
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?, NULL, ?, ?, ?)
            """,
            (
                alert["alert_id"],
                alert["event_id"],
                alert.get("person_id"),
                alert["event_type"],
                alert["risk_level"],
                alert.get("risk_score"),
                alert.get("zone"),
                alert.get("room_id"),
                alert.get("patient_id"),
                alert["timestamp"],
                alert.get("status", "ACTIVE"),
                int(alert.get("escalation_level", 0)),
                alert.get("created_at", now.isoformat()),
                alert.get("resolved_at"),
                json.dumps(alert.get("metadata") or {}),
                int(bool(alert.get("is_test", False))),
            ),
        )
        connection.commit()
        return get_alert(alert["alert_id"])


def get_alert(alert_id: str) -> dict[str, Any] | None:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)
        ).fetchone()
    return _alert_from_row(row)


def list_alerts(
    *,
    active_only: bool = False,
    limit: int = 200,
    event_type: str | None = None,
    risk_level: str | None = None,
    person_id: int | None = None,
    zone: str | None = None,
    status: str | None = None,
    since: str | None = None,
    until: str | None = None,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    values: list[Any] = []
    if active_only:
        clauses.append("status != 'RESOLVED'")
    if event_type:
        clauses.append("event_type = ?")
        values.append(event_type)
    if risk_level:
        clauses.append("risk_level = ?")
        values.append(risk_level)
    if person_id is not None:
        clauses.append("person_id = ?")
        values.append(person_id)
    if zone:
        clauses.append("zone = ?")
        values.append(zone)
    if status:
        clauses.append("status = ?")
        values.append(status)
    if since:
        clauses.append("created_at >= ?")
        values.append(since)
    if until:
        clauses.append("created_at <= ?")
        values.append(until)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with get_connection() as connection:
        rows = connection.execute(
            f"SELECT * FROM alerts {where} ORDER BY created_at DESC LIMIT ?",
            (*values, max(1, min(int(limit), 1000))),
        ).fetchall()
    return [alert for row in rows if (alert := _alert_from_row(row)) is not None]


def update_alert_status(
    alert_id: str,
    action: str,
    staff_id: str,
) -> tuple[dict[str, Any] | None, bool]:
    if action not in ("acknowledge", "resolve"):
        raise ValueError(f"Unsupported alert action: {action}")
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)
        ).fetchone()
        if row is None:
            connection.commit()
            return None, False

        current = _alert_from_row(row)
        if action == "acknowledge":
            if current["status"] == "RESOLVED":
                connection.commit()
                return current, False
            if current["status"] == "ACKNOWLEDGED":
                connection.commit()
                return current, False
            connection.execute(
                """
                UPDATE alerts SET status = 'ACKNOWLEDGED',
                    acknowledged_by = ?, acknowledged_at = ?
                WHERE alert_id = ?
                """,
                (staff_id, now, alert_id),
            )
        else:
            if current["status"] == "RESOLVED":
                connection.commit()
                return current, False
            connection.execute(
                """
                UPDATE alerts SET status = 'RESOLVED', resolved_by = ?,
                    resolved_at = ?
                WHERE alert_id = ?
                """,
                (staff_id, now, alert_id),
            )
        connection.execute(
            """
            UPDATE alert_escalations
            SET status = 'CANCELLED', cancelled_at = ?
            WHERE alert_id = ? AND status = 'SCHEDULED'
            """,
            (now, alert_id),
        )
        connection.commit()
    return get_alert(alert_id), True


def escalate_alert(
    alert_id: str,
    staff_id: str,
) -> tuple[dict[str, Any] | None, bool]:
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)
        ).fetchone()
        if row is None:
            connection.commit()
            return None, False
        current = _alert_from_row(row)
        if current["status"] == "RESOLVED":
            connection.commit()
            return current, False
        connection.execute(
            """
            UPDATE alerts SET escalation_level = escalation_level + 1,
                escalated_by = ?
            WHERE alert_id = ?
            """,
            (staff_id, alert_id),
        )
        connection.commit()
    return get_alert(alert_id), True


def set_alert_escalation_level(
    alert_id: str,
    level: int,
    staff_id: str,
) -> tuple[dict[str, Any] | None, bool]:
    if level not in (2, 3):
        raise ValueError("Automatic escalation level must be 2 or 3.")
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT * FROM alerts WHERE alert_id = ?",
            (alert_id,),
        ).fetchone()
        if row is None:
            connection.commit()
            return None, False
        current = _alert_from_row(row)
        if (
            current["status"] != "ACTIVE"
            or int(current["escalation_level"]) >= level
        ):
            connection.commit()
            return current, False
        connection.execute(
            """
            UPDATE alerts SET escalation_level = ?, escalated_by = ?
            WHERE alert_id = ?
            """,
            (level, staff_id, alert_id),
        )
        connection.commit()
    return get_alert(alert_id), True


def schedule_alert_escalation(
    alert_id: str,
    level: int,
    scheduled_at: str,
) -> bool:
    if level not in (2, 3):
        raise ValueError("Escalation level must be 2 or 3.")
    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT OR IGNORE INTO alert_escalations (
                alert_id, level, scheduled_at, status
            ) VALUES (?, ?, ?, 'SCHEDULED')
            """,
            (alert_id, level, scheduled_at),
        )
        connection.commit()
    return cursor.rowcount > 0


def get_due_alert_escalations(now: str) -> list[dict[str, Any]]:
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT * FROM alert_escalations
            WHERE status = 'SCHEDULED' AND scheduled_at <= ?
            ORDER BY scheduled_at, alert_id, level
            """,
            (now,),
        ).fetchall()
    return [dict(row) for row in rows]


def execute_alert_escalation(
    alert_id: str,
    level: int,
    *,
    now: str,
    level_3_delay_seconds: int,
) -> dict[str, Any] | None:
    """Atomically execute one due escalation and schedule its successor."""
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        schedule = connection.execute(
            """
            SELECT * FROM alert_escalations
            WHERE alert_id = ? AND level = ? AND status = 'SCHEDULED'
            """,
            (alert_id, level),
        ).fetchone()
        if schedule is None or schedule["scheduled_at"] > now:
            connection.commit()
            return None

        row = connection.execute(
            "SELECT * FROM alerts WHERE alert_id = ?",
            (alert_id,),
        ).fetchone()
        if row is None:
            connection.execute(
                """
                UPDATE alert_escalations
                SET status = 'CANCELLED', cancelled_at = ?
                WHERE alert_id = ? AND status = 'SCHEDULED'
                """,
                (now, alert_id),
            )
            connection.commit()
            return None

        alert = _alert_from_row(row)
        if alert["status"] != "ACTIVE" or alert["is_test"]:
            connection.execute(
                """
                UPDATE alert_escalations
                SET status = 'CANCELLED', cancelled_at = ?
                WHERE alert_id = ? AND status = 'SCHEDULED'
                """,
                (now, alert_id),
            )
            connection.commit()
            return None

        if int(alert["escalation_level"]) >= level:
            connection.execute(
                """
                UPDATE alert_escalations
                SET status = 'CANCELLED', cancelled_at = ?
                WHERE alert_id = ? AND level = ? AND status = 'SCHEDULED'
                """,
                (now, alert_id, level),
            )
            connection.commit()
            return None

        connection.execute(
            """
            UPDATE alerts SET escalation_level = ?, escalated_by = 'system'
            WHERE alert_id = ?
            """,
            (level, alert_id),
        )
        connection.execute(
            """
            UPDATE alert_escalations
            SET status = 'EXECUTED', executed_at = ?
            WHERE alert_id = ? AND level = ? AND status = 'SCHEDULED'
            """,
            (now, alert_id, level),
        )
        if level == 2:
            next_time = (
                datetime.fromisoformat(now)
                + timedelta(seconds=level_3_delay_seconds)
            ).isoformat()
            connection.execute(
                """
                INSERT OR IGNORE INTO alert_escalations (
                    alert_id, level, scheduled_at, status
                ) VALUES (?, 3, ?, 'SCHEDULED')
                """,
                (alert_id, next_time),
            )
        connection.commit()
    return get_alert(alert_id)


def cancel_pending_alert_escalations(
    alert_id: str,
    *,
    now: str | None = None,
) -> int:
    cancelled_at = now or datetime.now(timezone.utc).isoformat()
    with get_connection() as connection:
        cursor = connection.execute(
            """
            UPDATE alert_escalations
            SET status = 'CANCELLED', cancelled_at = ?
            WHERE alert_id = ? AND status = 'SCHEDULED'
            """,
            (cancelled_at, alert_id),
        )
        connection.commit()
    return cursor.rowcount


def cancel_all_pending_alert_escalations(
    *,
    now: str | None = None,
) -> int:
    cancelled_at = now or datetime.now(timezone.utc).isoformat()
    with get_connection() as connection:
        cursor = connection.execute(
            """
            UPDATE alert_escalations
            SET status = 'CANCELLED', cancelled_at = ?
            WHERE status = 'SCHEDULED'
            """,
            (cancelled_at,),
        )
        connection.commit()
    return cursor.rowcount


def fail_alert_escalation(
    alert_id: str,
    level: int,
    reason: str,
    *,
    now: str | None = None,
) -> None:
    with get_connection() as connection:
        connection.execute(
            """
            UPDATE alert_escalations
            SET status = 'FAILED', executed_at = ?, failure_reason = ?
            WHERE alert_id = ? AND level = ? AND status = 'SCHEDULED'
            """,
            (now or datetime.now(timezone.utc).isoformat(), reason, alert_id, level),
        )
        connection.commit()


def latest_production_alert() -> dict[str, Any] | None:
    with get_connection() as connection:
        row = connection.execute(
            """
            SELECT * FROM alerts
            WHERE is_test = 0
            ORDER BY created_at DESC
            LIMIT 1
            """
        ).fetchone()
    return _alert_from_row(row)


def get_notification_settings() -> dict[str, Any] | None:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT settings_json FROM notification_settings WHERE id = 1"
        ).fetchone()
    return None if row is None else json.loads(row["settings_json"])


def save_notification_settings(
    settings: dict[str, Any],
    *,
    updated_by: str,
) -> None:
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO notification_settings (id, settings_json, updated_at, updated_by)
            VALUES (1, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                settings_json = excluded.settings_json,
                updated_at = excluded.updated_at,
                updated_by = excluded.updated_by
            """,
            (
                json.dumps(settings),
                datetime.now(timezone.utc).isoformat(),
                updated_by,
            ),
        )
        connection.commit()


def count_notification_failures() -> int:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT COUNT(*) AS count FROM notification_logs WHERE status = 'FAILED'"
        ).fetchone()
    return int(row["count"])


def resolve_active_alerts(
    event_type: str,
    *,
    resolved_by: str | None = None,
) -> list[dict[str, Any]]:
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT * FROM alerts
            WHERE event_type = ? AND status != 'RESOLVED'
            """,
            (event_type,),
        ).fetchall()
        connection.execute(
            """
            UPDATE alerts SET status = 'RESOLVED', resolved_by = ?, resolved_at = ?
            WHERE event_type = ? AND status != 'RESOLVED'
            """,
            (resolved_by, now, event_type),
        )
        connection.commit()
    return [alert for row in rows if (alert := _alert_from_row(row)) is not None]


def get_staff_by_staff_id(staff_id):
    with get_connection() as connection:
        return connection.execute(
            "SELECT * FROM staff WHERE staff_id = ?",
            (staff_id,)
        ).fetchone()


def create_staff(
    full_name,
    staff_id,
    email,
    role,
    department,
    password_hash
):
    with get_connection() as connection:
        cursor = connection.execute("""
            INSERT INTO staff (
                full_name,
                staff_id,
                email,
                role,
                department,
                password_hash
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            full_name,
            staff_id,
            email,
            role,
            department,
            password_hash
        ))

        connection.commit()
        return cursor.lastrowid


def get_app_settings():
    with get_connection() as connection:
        row = connection.execute(
            "SELECT settings_json FROM app_settings WHERE id = 1"
        ).fetchone()
    return None if row is None else json.loads(row["settings_json"])


def save_app_settings(settings):
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO app_settings (id, settings_json, updated_at)
            VALUES (1, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(id) DO UPDATE SET
                settings_json = excluded.settings_json,
                updated_at = CURRENT_TIMESTAMP
            """,
            (json.dumps(settings),),
        )
        connection.commit()


def get_event_acknowledgements():
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT a.event_id, a.staff_id, s.full_name, a.acknowledged_at
            FROM event_acknowledgements AS a
            LEFT JOIN staff AS s ON s.staff_id = a.staff_id
            """
        ).fetchall()
    return {
        row["event_id"]: {
            "staff_id": row["staff_id"],
            "staff_name": row["full_name"] or row["staff_id"],
            "acknowledged_at": row["acknowledged_at"],
        }
        for row in rows
    }


def register_notification_device(
    user_id: str,
    device_token: str,
    platform: str,
    device_name: str,
) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO notification_devices (
                user_id, device_token, platform, device_name, enabled,
                created_at, last_seen_at
            ) VALUES (?, ?, ?, ?, 1, ?, ?)
            ON CONFLICT(user_id, device_token) DO UPDATE SET
                platform = excluded.platform,
                device_name = excluded.device_name,
                enabled = 1,
                last_seen_at = excluded.last_seen_at
            """,
            (user_id, device_token, platform, device_name, now, now),
        )
        row = connection.execute(
            """
            SELECT id, user_id, platform, device_name, enabled, created_at, last_seen_at
            FROM notification_devices
            WHERE user_id = ? AND device_token = ?
            """,
            (user_id, device_token),
        ).fetchone()
        connection.commit()
    return dict(row)


def list_notification_devices(
    *,
    user_id: str | None = None,
    enabled_only: bool = False,
    include_token: bool = False,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    values: list[Any] = []
    if user_id is not None:
        clauses.append("user_id = ?")
        values.append(user_id)
    if enabled_only:
        clauses.append("enabled = 1")
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    columns = (
        "id, user_id, device_token, platform, device_name, enabled, created_at, last_seen_at"
        if include_token
        else "id, user_id, platform, device_name, enabled, created_at, last_seen_at"
    )
    with get_connection() as connection:
        rows = connection.execute(
            f"SELECT {columns} FROM notification_devices {where} ORDER BY created_at DESC",
            values,
        ).fetchall()
    return [dict(row) for row in rows]


def disable_notification_device(
    device_id: int,
    *,
    user_id: str | None = None,
) -> bool:
    query = "UPDATE notification_devices SET enabled = 0 WHERE id = ?"
    values: list[Any] = [device_id]
    if user_id is not None:
        query += " AND user_id = ?"
        values.append(user_id)
    with get_connection() as connection:
        cursor = connection.execute(query, values)
        connection.commit()
    return cursor.rowcount > 0


def create_notification_log(
    *,
    alert_id: str | None,
    channel: str,
    recipient: str,
    provider: str,
    is_test: bool = False,
    escalation_level: int = 0,
) -> tuple[dict[str, Any], bool]:
    from uuid import uuid4

    notification_id = str(uuid4())
    attempted_at = datetime.now(timezone.utc).isoformat()
    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT OR IGNORE INTO notification_logs (
                notification_id, alert_id, channel, recipient, status,
                provider, attempted_at, is_test, escalation_level
            ) VALUES (?, ?, ?, ?, 'PENDING', ?, ?, ?, ?)
            """,
            (
                notification_id,
                alert_id,
                channel,
                recipient,
                provider,
                attempted_at,
                int(is_test),
                escalation_level,
            ),
        )
        created = cursor.rowcount > 0
        if created:
            row = connection.execute(
                "SELECT * FROM notification_logs WHERE notification_id = ?",
                (notification_id,),
            ).fetchone()
        else:
            row = connection.execute(
                """
                SELECT * FROM notification_logs
                WHERE alert_id = ? AND channel = ? AND recipient = ?
                    AND escalation_level = ?
                """,
                (alert_id, channel, recipient, escalation_level),
            ).fetchone()
        connection.commit()
    return dict(row), created


def update_notification_log(
    notification_id: str,
    status: str,
    *,
    sent_at: str | None = None,
    failure_reason: str | None = None,
) -> None:
    if status not in {"PENDING", "SENT", "FAILED"}:
        raise ValueError(f"Unsupported notification status: {status}")
    with get_connection() as connection:
        connection.execute(
            """
            UPDATE notification_logs
            SET status = ?, sent_at = ?, failure_reason = ?
            WHERE notification_id = ?
            """,
            (status, sent_at, failure_reason, notification_id),
        )
        connection.commit()


def list_notification_logs(limit: int = 100) -> list[dict[str, Any]]:
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT * FROM notification_logs
            ORDER BY attempted_at DESC
            LIMIT ?
            """,
            (max(1, min(int(limit), 500)),),
        ).fetchall()
    return [dict(row) for row in rows]


def acknowledge_event(event_id, staff_id):
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO event_acknowledgements (event_id, staff_id)
            VALUES (?, ?)
            ON CONFLICT(event_id) DO NOTHING
            """,
            (event_id, staff_id),
        )
        row = connection.execute(
            """
            SELECT a.event_id, a.staff_id, s.full_name, a.acknowledged_at
            FROM event_acknowledgements AS a
            LEFT JOIN staff AS s ON s.staff_id = a.staff_id
            WHERE a.event_id = ?
            """,
            (event_id,),
        ).fetchone()
        connection.commit()
    return {
        "event_id": row["event_id"],
        "staff_id": row["staff_id"],
        "staff_name": row["full_name"] or row["staff_id"],
        "acknowledged_at": row["acknowledged_at"],
    }