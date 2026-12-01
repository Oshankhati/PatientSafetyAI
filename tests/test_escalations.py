"""Persistence and timing tests for automatic alert escalation and health checks."""

from __future__ import annotations

import asyncio
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture
def isolated_database(monkeypatch, tmp_path):
    from backend import database

    monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "escalations.sqlite")
    database.initialize_database()
    return database


def _fall_alert(manager):
    alert = manager.create_from_event(
        {
            "event_id": "escalation-fall",
            "event_type": "FALL_DETECTED",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "patient_id": "Patient 01",
            "person_id": 2,
            "confidence": 0.9,
            "risk_score": 0.94,
            "room_id": "ICU-101",
            "zone": "floor_zone",
        }
    )
    assert alert is not None
    return alert


class RecordingNotifications:
    def __init__(self):
        self.deliveries = []

    def enqueue_escalation(self, alert, level):
        self.deliveries.append((alert["alert_id"], level))


def test_level_two_timer_starts_at_alert_creation(isolated_database):
    from backend.alert_manager import AlertManager
    from backend.escalations import EscalationScheduler

    alert = _fall_alert(AlertManager())
    settings = {
        "escalation_enabled": True,
        "escalation_level_2_seconds": 30,
        "escalation_level_3_seconds": 60,
    }
    scheduler = EscalationScheduler(
        RecordingNotifications(),
        lambda _message: asyncio.sleep(0),
        lambda: settings,
    )

    assert scheduler.schedule_alert(alert)
    with isolated_database.get_connection() as connection:
        scheduled_at = connection.execute(
            "SELECT scheduled_at FROM alert_escalations WHERE alert_id = ?",
            (alert["alert_id"],),
        ).fetchone()["scheduled_at"]
    expected = datetime.fromisoformat(alert["created_at"]) + timedelta(seconds=30)
    assert datetime.fromisoformat(scheduled_at) == expected


def test_due_escalation_persists_level_three_delay_and_survives_restart(
    isolated_database,
):
    from backend.alert_manager import AlertManager
    from backend.escalations import EscalationScheduler

    alert = _fall_alert(AlertManager())
    notifications = RecordingNotifications()
    messages = []
    settings = {
        "escalation_enabled": True,
        "escalation_level_2_seconds": 30,
        "escalation_level_3_seconds": 60,
    }

    with isolated_database.get_connection() as connection:
        connection.execute(
            """
            INSERT INTO alert_escalations (alert_id, level, scheduled_at, status)
            VALUES (?, 2, ?, 'SCHEDULED')
            """,
            (
                alert["alert_id"],
                (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(),
            ),
        )
        connection.commit()

    async def broadcast(message):
        messages.append(message)

    scheduler = EscalationScheduler(notifications, broadcast, lambda: settings)
    item = isolated_database.get_due_alert_escalations(
        datetime.now(timezone.utc).isoformat()
    )[0]
    asyncio.run(scheduler._execute(item))

    escalated = isolated_database.get_alert(alert["alert_id"])
    assert escalated["escalation_level"] == 2
    assert notifications.deliveries == [(alert["alert_id"], 2)]
    assert messages[0]["type"] == "alert_escalated"

    with isolated_database.get_connection() as connection:
        level_three = connection.execute(
            """
            SELECT scheduled_at, status FROM alert_escalations
            WHERE alert_id = ? AND level = 3
            """,
            (alert["alert_id"],),
        ).fetchone()
        level_two = connection.execute(
            """
            SELECT executed_at FROM alert_escalations
            WHERE alert_id = ? AND level = 2
            """,
            (alert["alert_id"],),
        ).fetchone()
    assert level_three["status"] == "SCHEDULED"
    actual_delay = (
        datetime.fromisoformat(level_three["scheduled_at"])
        - datetime.fromisoformat(level_two["executed_at"])
    ).total_seconds()
    assert actual_delay == pytest.approx(60, abs=0.01)

    restarted_scheduler = EscalationScheduler(
        notifications, broadcast, lambda: settings
    )
    assert restarted_scheduler is not scheduler
    due_at = datetime.fromisoformat(level_three["scheduled_at"])
    assert isolated_database.get_due_alert_escalations(
        (due_at - timedelta(seconds=1)).isoformat()
    ) == []
    assert isolated_database.get_due_alert_escalations(
        due_at.isoformat()
    )[0]["level"] == 3


def test_acknowledgement_cancels_pending_escalations(isolated_database):
    from backend.alert_manager import AlertManager

    alert = _fall_alert(AlertManager())
    scheduled_at = (
        datetime.now(timezone.utc) + timedelta(seconds=30)
    ).isoformat()
    assert isolated_database.schedule_alert_escalation(
        alert["alert_id"], 2, scheduled_at
    )

    updated, changed = isolated_database.update_alert_status(
        alert["alert_id"], "acknowledge", "STAFF-1"
    )
    assert changed
    assert updated["status"] == "ACKNOWLEDGED"

    with isolated_database.get_connection() as connection:
        state = connection.execute(
            "SELECT status FROM alert_escalations WHERE alert_id = ?",
            (alert["alert_id"],),
        ).fetchone()["status"]
    assert state == "CANCELLED"
    assert isolated_database.cancel_pending_alert_escalations(alert["alert_id"]) == 0


def test_watchdog_creates_offline_and_inference_alerts_then_camera_recovery(
    monkeypatch, tmp_path,
):
    monkeypatch.setenv(
        "PATIENTSAFETYAI_SECRET_KEY",
        "health-test-secret-that-is-over-32-bytes",
    )
    from backend import database

    monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "health.sqlite")
    database.initialize_database()

    from backend import main
    from backend.alert_manager import AlertManager

    manager = AlertManager()
    monkeypatch.setattr(main, "_alert_manager", manager)
    monkeypatch.setattr(main, "_notification_manager", None)
    monkeypatch.setattr(main, "_escalation_scheduler", None)
    monkeypatch.setattr(main, "_ws_clients", [])
    monkeypatch.setattr(
        main,
        "_system_settings",
        {
            "camera_frame_timeout_seconds": 2,
            "ai_inference_timeout_seconds": 2,
        },
    )
    old = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
    monkeypatch.setattr(
        main,
        "_camera_status",
        {
            "running": True,
            "last_frame_at": old,
            "started_at": old,
            "started_monotonic": time.monotonic() - 5,
            "offline_alert_active": False,
            "source": 0,
            "frames_processed": 0,
            "last_error": None,
        },
    )
    monkeypatch.setattr(
        main,
        "_system_metrics",
        {
            "last_processed_frame": None,
            "last_successful_inference": None,
            "fps": None,
            "last_inference_monotonic": None,
            "last_frame_number": None,
            "inference_warning_active": False,
        },
    )

    class StopAfterOneCycle(Exception):
        pass

    async def stop_after_cycle(_seconds):
        raise StopAfterOneCycle

    monkeypatch.setattr(main.asyncio, "sleep", stop_after_cycle)
    with pytest.raises(StopAfterOneCycle):
        asyncio.run(main._system_watchdog())

    alerts = database.list_alerts()
    assert {alert["event_type"] for alert in alerts} == {
        "CAMERA_OFFLINE",
        "SYSTEM_HEALTH_WARNING",
    }
    assert main._camera_status["offline_alert_active"]
    resolved, recovered = manager.recover_camera(metadata={"source": 0})
    assert resolved
    assert recovered["event_type"] == "CAMERA_RECOVERED"
