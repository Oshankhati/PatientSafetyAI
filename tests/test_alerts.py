"""Persistence, deduplication, lifecycle, authorization, and websocket alert tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture()
def client(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "PATIENTSAFETYAI_SECRET_KEY",
        "alert-test-secret-that-is-over-32-bytes",
    )
    from backend import database

    monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "alerts.db")
    from fastapi.testclient import TestClient

    from backend.main import app

    with TestClient(app) as test_client:
        yield test_client


def _login(client) -> str:
    client.post(
        "/auth/signup",
        json={
            "full_name": "Alert Tester",
            "staff_id": "ALERT-100",
            "email": "alert.tester@example.com",
            "department": "ICU",
            "password": "test-password-123",
        },
    )
    return client.post(
        "/auth/login",
        json={"staff_id": "ALERT-100", "password": "test-password-123"},
    ).json()["access_token"]


def _event(event_id: str, person_id: int, event_type: str = "FALL_DETECTED"):
    from datetime import datetime, timezone

    return {
        "event_id": event_id,
        "event_type": event_type,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "patient_id": "Patient 01",
        "person_id": person_id,
        "confidence": 0.9,
        "risk_score": 0.94,
        "room_id": "ICU-101",
        "zone": "floor_zone",
        "frame_number": 25,
    }


def test_alert_persistence_and_per_person_deduplication(monkeypatch, tmp_path):
    from backend import database
    from backend.alert_manager import AlertManager

    monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "direct.db")
    database.initialize_database()
    manager = AlertManager(dedup_seconds=30)

    first = manager.create_from_event(_event("fall-one", 2))
    duplicate = manager.create_from_event(_event("fall-two", 2))
    duplicate_event_id = manager.create_from_event(_event("fall-one", 9))
    other_person = manager.create_from_event(_event("fall-three", 3))

    assert first is not None
    assert duplicate is None
    assert duplicate_event_id is None
    assert other_person is not None
    assert first["event_type"] == "FALL_CONFIRMED"
    assert first["person_id"] == 2
    assert database.get_alert(first["alert_id"])["event_id"] == "fall-one"
    assert [alert["person_id"] for alert in database.list_alerts()] == [3, 2]


def test_system_alert_and_camera_recovery_are_persisted(monkeypatch, tmp_path):
    from backend import database
    from backend.alert_manager import AlertManager

    monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "system-alerts.db")
    database.initialize_database()
    manager = AlertManager(dedup_seconds=30)

    offline = manager.create_system_alert(
        "CAMERA_OFFLINE",
        metadata={"source": 0, "message": "camera unavailable"},
    )
    warning = manager.create_system_alert(
        "SYSTEM_HEALTH_WARNING",
        metadata={"component": "camera"},
    )
    resolved, recovered = manager.recover_camera(metadata={"source": 0})

    assert offline is not None
    assert warning is not None
    assert resolved[0]["alert_id"] == offline["alert_id"]
    assert resolved[0]["status"] == "RESOLVED"
    assert recovered is not None
    assert recovered["event_type"] == "CAMERA_RECOVERED"
    assert recovered["status"] == "RESOLVED"


def test_alert_websocket_acknowledge_resolve_and_authorization(client, monkeypatch):
    from backend import main

    assert client.get("/api/alerts").status_code == 401
    token = _login(client)
    headers = {"Authorization": f"Bearer {token}"}

    monkeypatch.setattr(
        main._monitor,
        "process_pose_frame",
        lambda pose: {
            "events": [_event("ws-fall-2", 2), _event("ws-fall-3", 3)],
            "people": [],
        },
    )

    with client.websocket_connect(f"/ws/monitor?token={token}") as socket:
        assert socket.receive_json()["type"] == "snapshot"
        response = client.post(
            "/predict/frame",
            json={"frame_number": 25, "timestamp": 1.0, "persons": []},
        )
        assert response.status_code == 200
        created = [socket.receive_json(), socket.receive_json()]
        assert {message["type"] for message in created} == {"alert_created"}
        assert {message["alert"]["person_id"] for message in created} == {2, 3}
        assert socket.receive_json()["type"] == "update"

        alerts = client.get("/api/alerts", headers=headers).json()["alerts"]
        assert {alert["person_id"] for alert in alerts} == {2, 3}
        fall = next(alert for alert in alerts if alert["person_id"] == 2)

        escalated = client.post(
            f"/api/alerts/{fall['alert_id']}/escalate", headers=headers
        )
        assert escalated.status_code == 200
        escalation_message = socket.receive_json()
        assert escalation_message["type"] == "alert_escalated"
        assert escalation_message["alert"]["escalation_level"] == 1

        acknowledged = client.post(
            f"/api/alerts/{fall['alert_id']}/acknowledge", headers=headers
        )
        assert acknowledged.status_code == 200
        ack_message = socket.receive_json()
        assert ack_message["type"] == "alert_acknowledged"
        assert ack_message["alert"]["acknowledged_by"] == "ALERT-100"

        resolved = client.post(
            f"/api/alerts/{fall['alert_id']}/resolve", headers=headers
        )
        assert resolved.status_code == 200
        resolve_message = socket.receive_json()
        assert resolve_message["type"] == "alert_resolved"
        assert resolve_message["alert"]["status"] == "RESOLVED"

    history = client.get("/api/alerts/history", headers=headers).json()["alerts"]
    assert len(history) == 2
    assert client.get(f"/api/alerts/{fall['alert_id']}", headers=headers).json()[
        "alert"
    ]["resolved_by"] == "ALERT-100"
    assert client.post(
        f"/api/alerts/{fall['alert_id']}/acknowledge", headers=headers
    ).status_code == 409


def test_alert_api_rejects_unauthorized_lifecycle_operations(client):
    from backend import main

    alert = main.get_alert_manager().create_from_event(_event("auth-fall", 4))
    assert alert is not None
    assert client.get("/api/alerts/history").status_code == 401
    assert client.post(
        f"/api/alerts/{alert['alert_id']}/acknowledge"
    ).status_code == 401
    assert client.post(
        f"/api/alerts/{alert['alert_id']}/resolve"
    ).status_code == 401
    assert client.post(
        f"/api/alerts/{alert['alert_id']}/escalate"
    ).status_code == 401


def test_notification_settings_and_demo_alert_controls_are_admin_only(client):
    from backend import database, main

    token = _login(client)
    headers = {"Authorization": f"Bearer {token}"}
    assert client.get("/api/notification-settings", headers=headers).status_code == 403
    assert client.put(
        "/api/notification-settings",
        headers=headers,
        json={"email_enabled": True},
    ).status_code == 403
    assert client.post(
        "/api/admin/test-alerts/FALL_CONFIRMED", headers=headers
    ).status_code == 403

    with database.get_connection() as connection:
        connection.execute(
            "UPDATE staff SET role = 'Admin' WHERE staff_id = 'ALERT-100'"
        )
        connection.commit()

    settings_response = client.get("/api/notification-settings", headers=headers)
    assert settings_response.status_code == 200
    settings = settings_response.json()["settings"]
    settings["email_recipients"] = ["alerts@example.com"]
    saved = client.put(
        "/api/notification-settings",
        headers=headers,
        json=settings,
    )
    assert saved.status_code == 200
    assert saved.json()["settings"]["email_recipients"] == ["alerts@example.com"]
    assert main.get_notification_manager().config.email_recipients == (
        "alerts@example.com",
    )

    response = client.post(
        "/api/admin/test-alerts/FALL_CONFIRMED", headers=headers
    )
    assert response.status_code == 200
    alert = response.json()["alert"]
    assert alert["is_test"]
    assert alert["person_id"] == 2
    assert database.latest_production_alert() is None
    assert database.list_notification_logs() == []

    escalated = client.post("/api/admin/test-escalation", headers=headers)
    assert escalated.status_code == 200
    assert escalated.json()["alert"]["is_test"]
    assert escalated.json()["alert"]["escalation_level"] == 3
    assert database.latest_production_alert() is None


def test_system_health_is_staff_authenticated(client):
    assert client.get("/api/system/health").status_code == 401
    token = _login(client)
    response = client.get(
        "/api/system/health",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    health = response.json()
    assert health["database"] == "healthy"
    assert health["camera"] == "idle"
    assert health["ai"] == "idle"
    assert "notification_failures" in health
