"""Provider isolation, routing, device ownership, and notification API tests."""

from __future__ import annotations

import asyncio
import json
import smtplib
import ssl
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class FakeProvider:
    def __init__(self, error: Exception | None = None):
        self.error = error
        self.calls = []

    def send(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.error is not None:
            raise self.error


def _alert(event_type: str = "FALL_CONFIRMED", alert_id: str = "alert-one"):
    return {
        "alert_id": alert_id,
        "event_id": f"event-{alert_id}",
        "event_type": event_type,
        "person_id": 2,
        "risk_level": "HIGH" if event_type != "MEDIUM_RISK" else "MEDIUM",
        "risk_score": 0.91,
        "zone": "Room 101",
        "room_id": "ICU-101",
        "timestamp": "2026-12-01T10:00:00+00:00",
    }


@pytest.fixture
def isolated_database(monkeypatch, tmp_path):
    from backend import database

    monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "notifications.sqlite")
    database.initialize_database()
    return database


def test_sms_timeout_does_not_block_email_or_leave_pending_logs(isolated_database):
    from backend.notifications import NotificationConfig, NotificationManager

    email = FakeProvider()
    sms = FakeProvider(TimeoutError("secret or recipient is not logged"))
    manager = NotificationManager(
        NotificationConfig(
            email_enabled=True,
            sms_enabled=True,
            email_recipients=("staff@example.com",),
            sms_recipients=("+919876543210",),
        ),
        email_provider=email,
        sms_provider=sms,
    )

    manager.dispatch_alert(_alert())

    logs = {entry["channel"]: entry for entry in isolated_database.list_notification_logs()}
    assert logs["email"]["status"] == "SENT"
    assert logs["sms"]["status"] == "FAILED"
    assert logs["sms"]["failure_reason"] == "Provider request timed out."
    assert len(email.calls) == len(sms.calls) == 1


def test_notification_rules_and_duplicate_alert_suppression(isolated_database):
    from backend.notifications import NotificationConfig, NotificationManager

    email = FakeProvider()
    manager = NotificationManager(
        NotificationConfig(
            email_enabled=True,
            email_on_medium_risk=False,
            email_recipients=("staff@example.com",),
        ),
        email_provider=email,
    )

    manager.dispatch_alert(_alert())
    manager.dispatch_alert(_alert())
    manager.dispatch_alert(_alert("MEDIUM_RISK", "medium-alert"))

    logs = isolated_database.list_notification_logs()
    assert len(logs) == 1
    assert logs[0]["status"] == "SENT"
    assert len(email.calls) == 1


def test_high_risk_channel_rules_and_multiple_person_alerts(isolated_database):
    from backend.notifications import NotificationConfig, NotificationManager

    email = FakeProvider()
    sms = FakeProvider()
    manager = NotificationManager(
        NotificationConfig(
            email_enabled=True,
            sms_enabled=False,
            email_on_high_risk=True,
            email_recipients=("staff@example.com",),
            sms_recipients=("+919876543210",),
        ),
        email_provider=email,
        sms_provider=sms,
    )
    second_person = _alert("HIGH_RISK", "high-risk-person-3")
    second_person["person_id"] = 3

    manager.dispatch_alert(_alert("HIGH_RISK", "high-risk-person-2"))
    manager.dispatch_alert(second_person)

    logs = isolated_database.list_notification_logs()
    assert len(logs) == 2
    assert {row["channel"] for row in logs} == {"email"}
    assert {row["alert_id"] for row in logs} == {
        "high-risk-person-2",
        "high-risk-person-3",
    }
    assert len(email.calls) == 2
    assert sms.calls == []


def test_invalid_email_configuration_is_logged_without_blocking_sms(
    isolated_database, caplog
):
    from backend.notifications import (
        NotificationConfig,
        NotificationManager,
        SMTPEmailProvider,
    )

    config = NotificationConfig(
        email_enabled=True,
        sms_enabled=True,
        email_recipients=("staff@example.com",),
        sms_recipients=("+919876543210",),
    )
    sms = FakeProvider()
    manager = NotificationManager(
        config,
        email_provider=SMTPEmailProvider(config),
        sms_provider=sms,
    )

    manager.dispatch_alert(_alert())

    logs = {row["channel"]: row for row in isolated_database.list_notification_logs()}
    assert logs["email"]["status"] == "FAILED"
    assert "SMTP_HOST" in logs["email"]["failure_reason"]
    assert logs["sms"]["status"] == "SENT"
    assert len(sms.calls) == 1
    assert "Email notification configuration incomplete" in caplog.text
    assert "SMTP_PASSWORD" in caplog.text


def test_email_disabled_does_not_attempt_delivery(isolated_database):
    from backend.notifications import NotificationConfig, NotificationManager

    email = FakeProvider()
    manager = NotificationManager(
        NotificationConfig(
            email_enabled=False,
            email_recipients=("staff@example.com",),
        ),
        email_provider=email,
    )

    manager.dispatch_alert(_alert())

    assert email.calls == []
    assert isolated_database.list_notification_logs() == []


def test_demo_mode_blocks_external_alerts_and_manual_test_notifications(
    isolated_database,
):
    from backend.notifications import NotificationConfig, NotificationManager

    email = FakeProvider()
    manager = NotificationManager(
        NotificationConfig(
            email_enabled=True,
            email_on_fall=True,
            email_recipients=("staff@example.com",),
            demo_mode=True,
        ),
        email_provider=email,
    )

    manager.dispatch_alert(_alert())
    result = manager.send_test("email")

    assert email.calls == []
    assert result["blocked"]
    assert result["attempted"] == 0
    assert isolated_database.list_notification_logs() == []


def test_escalation_deliveries_are_deduplicated_per_level(isolated_database):
    from backend.notifications import NotificationConfig, NotificationManager

    email = FakeProvider()
    manager = NotificationManager(
        NotificationConfig(
            email_enabled=True,
            email_recipients=("staff@example.com",),
        ),
        email_provider=email,
    )
    manager.dispatch_alert({**_alert(), "_notification_escalation_level": 1})
    manager.dispatch_alert({**_alert(), "_notification_escalation_level": 1})
    manager.dispatch_alert({**_alert(), "_notification_escalation_level": 2})

    logs = isolated_database.list_notification_logs()
    assert len(logs) == 2
    assert {row["escalation_level"] for row in logs} == {1, 2}
    assert len(email.calls) == 2


def test_gmail_smtp_test_and_fall_dispatch_use_starttls_and_safe_content(
    isolated_database, monkeypatch
):
    from backend.notifications import NotificationConfig, NotificationManager

    sent_messages = []
    smtp_calls = []

    class MockSMTP:
        def __init__(self, host, port, timeout):
            smtp_calls.append((host, port, timeout))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def starttls(self, *, context):
            assert context is not None

        def login(self, username, password):
            assert username == "codecollab18@gmail.com"
            assert password == "test-only-not-a-real-app-password"

        def send_message(self, message):
            sent_messages.append(message)

    monkeypatch.setattr(smtplib, "SMTP", MockSMTP)
    config = NotificationConfig(
        email_enabled=True,
        smtp_host="smtp.gmail.com",
        smtp_port=587,
        smtp_username="codecollab18@gmail.com",
        smtp_password="test-only-not-a-real-app-password",
        email_from="codecollab18@gmail.com",
        email_recipients=("codecollab18@gmail.com",),
    )
    manager = NotificationManager(config)

    test_result = manager.send_test("email")
    manager.dispatch_alert(_alert())

    assert test_result["sent"] == 1
    assert smtp_calls == [("smtp.gmail.com", 587, 10)] * 2
    test_message, fall_message = sent_messages
    assert test_message["Subject"] == "[PatientSafetyAI] Test Email Notification"
    assert "Email channel: Gmail SMTP" in test_message.get_content()
    assert "Sender: codecollab18@gmail.com" in test_message.get_content()
    assert "Recipient: codecollab18@gmail.com" in test_message.get_content()
    assert "Status: Test notification requested successfully." in test_message.get_content()
    assert "PatientSafetyAI Alert" in fall_message.get_content()
    assert "Event: FALL DETECTED" in fall_message.get_content()
    assert "Person ID: 2" in fall_message.get_content()
    assert "Risk Level: HIGH" in fall_message.get_content()
    assert "Room 101" in fall_message.get_content()
    assert "Alert ID: alert-one" in fall_message.get_content()
    logs = isolated_database.list_notification_logs()
    assert {row["status"] for row in logs} == {"SENT"}
    assert len(logs) == 2


def test_smtp_authentication_failure_is_sanitized_and_sms_still_sends(
    isolated_database, monkeypatch, caplog
):
    from backend.notifications import NotificationConfig, NotificationManager

    class AuthFailureSMTP:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def starttls(self, **kwargs):
            pass

        def login(self, *args):
            raise smtplib.SMTPAuthenticationError(535, b"private server detail")

    monkeypatch.setattr(smtplib, "SMTP", AuthFailureSMTP)
    config = NotificationConfig(
        email_enabled=True,
        sms_enabled=True,
        smtp_host="smtp.gmail.com",
        smtp_port=587,
        smtp_username="codecollab18@gmail.com",
        smtp_password="test-only-not-a-real-app-password",
        email_from="codecollab18@gmail.com",
        email_recipients=("codecollab18@gmail.com",),
        sms_recipients=("+919876543210",),
    )
    sms = FakeProvider()
    manager = NotificationManager(config, sms_provider=sms)

    manager.dispatch_alert(_alert())

    logs = {row["channel"]: row for row in isolated_database.list_notification_logs()}
    assert logs["email"]["status"] == "FAILED"
    assert logs["email"]["failure_reason"] == (
        "SMTP authentication failed. Check Gmail App Password and SMTP configuration."
    )
    assert logs["sms"]["status"] == "SENT"
    assert "private server detail" not in caplog.text
    assert len(sms.calls) == 1


def test_smtp_connection_and_tls_failures_return_safe_messages(
    isolated_database, monkeypatch
):
    from backend.notifications import NotificationConfig, NotificationManager

    class ConnectionFailureSMTP:
        def __init__(self, *args, **kwargs):
            raise OSError("private connection detail")

    monkeypatch.setattr(smtplib, "SMTP", ConnectionFailureSMTP)
    config = NotificationConfig(
        email_enabled=True,
        smtp_host="smtp.gmail.com",
        smtp_port=587,
        smtp_username="sender@example.com",
        smtp_password="test-only-not-a-real-app-password",
        email_from="sender@example.com",
        email_recipients=("recipient@example.com",),
    )
    manager = NotificationManager(config)
    manager.dispatch_alert(_alert())
    failure = isolated_database.list_notification_logs()[0]["failure_reason"]
    assert failure == (
        "Could not connect to the SMTP server. Check network access and SMTP host/port."
    )
    assert "private connection detail" not in failure

    class TLSFailureSMTP:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def starttls(self, **kwargs):
            raise ssl.SSLError("private TLS detail")

    monkeypatch.setattr(smtplib, "SMTP", TLSFailureSMTP)
    manager.dispatch_alert(_alert(alert_id="tls-alert"))
    logs = {
        row["alert_id"]: row
        for row in isolated_database.list_notification_logs()
    }
    tls_failure = logs["tls-alert"]["failure_reason"]
    assert tls_failure == (
        "SMTP TLS negotiation failed. Check Gmail SMTP host, port, and TLS settings."
    )

    class InvalidRecipientSMTP:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def starttls(self, **kwargs):
            pass

        def login(self, *args):
            pass

        def send_message(self, message):
            raise smtplib.SMTPRecipientsRefused(
                {"recipient@example.com": (550, b"private recipient detail")}
            )

    monkeypatch.setattr(smtplib, "SMTP", InvalidRecipientSMTP)
    manager.dispatch_alert(_alert(alert_id="recipient-alert"))
    logs = {
        row["alert_id"]: row
        for row in isolated_database.list_notification_logs()
    }
    assert logs["recipient-alert"]["failure_reason"] == (
        "SMTP rejected the recipient. Check ALERT_EMAIL_RECIPIENTS."
    )


def test_missing_msg91_credentials_are_logged_as_failure(isolated_database):
    from backend.notifications import NotificationConfig, NotificationManager

    manager = NotificationManager(
        NotificationConfig(
            sms_enabled=True,
            sms_recipients=("+919876543210",),
        ),
    )
    manager.dispatch_alert(_alert())

    sms_log = isolated_database.list_notification_logs()[0]
    assert sms_log["channel"] == "sms"
    assert sms_log["status"] == "FAILED"
    assert "MSG91_AUTH_KEY" in sms_log["failure_reason"]


def test_push_fans_out_to_multiple_devices_and_disables_expired_subscription(
    isolated_database,
):
    from backend.notifications import NotificationConfig, NotificationManager

    dead_subscription = json.dumps({
        "endpoint": "https://fcm.googleapis.com/fcm/send/dead",
        "keys": {"p256dh": "key", "auth": "auth"},
    })
    live_subscription = json.dumps({
        "endpoint": "https://fcm.googleapis.com/fcm/send/live",
        "keys": {"p256dh": "key", "auth": "auth"},
    })
    dead = isolated_database.register_notification_device(
        "NURSE-1", dead_subscription, "android", "Android Chrome"
    )
    live = isolated_database.register_notification_device(
        "NURSE-1", live_subscription, "web", "Desktop Chrome"
    )

    class PushProvider:
        def __init__(self):
            self.calls = []

        def send(self, device_token, alert, *, is_test=False):
            self.calls.append(device_token)
            if "dead" in device_token:
                error = RuntimeError("push endpoint expired")
                error.status_code = 410
                raise error

    push = PushProvider()
    manager = NotificationManager(
        NotificationConfig(push_enabled=True),
        push_provider=push,
    )
    manager.dispatch_alert(_alert())

    devices = {
        device["id"]: device
        for device in isolated_database.list_notification_devices(
            user_id="NURSE-1"
        )
    }
    assert devices[dead["id"]]["enabled"] == 0
    assert devices[live["id"]]["enabled"] == 1
    assert len(push.calls) == 2
    assert {row["status"] for row in isolated_database.list_notification_logs()} == {
        "FAILED",
        "SENT",
    }


def test_webpush_payload_preserves_alert_identity_and_zone(monkeypatch):
    import pywebpush

    from backend.notifications import NotificationConfig, WebPushProvider

    sent = {}

    def fake_webpush(**kwargs):
        sent.update(kwargs)

    monkeypatch.setattr(pywebpush, "webpush", fake_webpush)
    provider = WebPushProvider(
        NotificationConfig(
            vapid_public_key="public",
            vapid_private_key="private",
            vapid_subject="mailto:admin@example.com",
        )
    )
    subscription = json.dumps({
        "endpoint": "https://fcm.googleapis.com/fcm/send/test",
        "keys": {"p256dh": "key", "auth": "auth"},
    })
    provider.send(subscription, _alert())

    payload = json.loads(sent["data"])
    assert payload["title"] == "🚨 PatientSafetyAI — Fall Detected"
    assert "Person ID 2" in payload["body"]
    assert "Room 101" in payload["body"]
    assert payload["data"]["alert_id"] == "alert-one"
    assert payload["data"]["person_id"] == 2
    assert payload["data"]["zone"] == "Room 101"


def test_queued_delivery_runs_separately_and_finishes(isolated_database):
    from backend.notifications import NotificationConfig, NotificationManager

    email = FakeProvider()
    manager = NotificationManager(
        NotificationConfig(
            email_enabled=True,
            email_recipients=("staff@example.com",),
        ),
        email_provider=email,
    )

    async def dispatch():
        manager.start()
        manager.enqueue_alert(_alert())
        await asyncio.wait_for(manager._queue.join(), timeout=2)
        await manager.stop()

    asyncio.run(dispatch())
    assert len(email.calls) == 1
    assert isolated_database.list_notification_logs()[0]["status"] == "SENT"


def test_device_and_admin_test_apis_are_authorized_and_do_not_expose_tokens(
    monkeypatch, tmp_path
):
    monkeypatch.setenv(
        "PATIENTSAFETYAI_SECRET_KEY",
        "notification-test-secret-that-is-long-enough",
    )
    from backend import database

    monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "api-notifications.sqlite")
    from fastapi.testclient import TestClient

    from backend import auth, main
    from backend.notifications import NotificationConfig

    smtp_messages = []

    class MockSMTP:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def starttls(self, **kwargs):
            pass

        def login(self, *args):
            pass

        def send_message(self, message):
            smtp_messages.append(message)

    monkeypatch.setattr(smtplib, "SMTP", MockSMTP)

    with TestClient(main.app) as client:
        database.create_staff(
            "Nurse", "NURSE-1", "nurse@example.com", "Nurse", "Ward", "unused"
        )
        database.create_staff(
            "Admin", "ADMIN-1", "admin@example.com", "Admin", "IT", "unused"
        )
        nurse_token = auth.create_access_token("NURSE-1")
        admin_token = auth.create_access_token("ADMIN-1")
        nurse_headers = {"Authorization": f"Bearer {nurse_token}"}
        admin_headers = {"Authorization": f"Bearer {admin_token}"}

        manager = main.get_notification_manager()
        manager.config = NotificationConfig(
            email_enabled=True,
            smtp_host="smtp.gmail.com",
            smtp_port=587,
            smtp_username="admin@example.com",
            smtp_password="test-only-not-a-real-app-password",
            email_from="admin@example.com",
            email_recipients=("admin@example.com",),
            sms_recipients=("+919876543210",),
            push_enabled=True,
            vapid_public_key="public-key",
            vapid_private_key="private-key",
            vapid_subject="mailto:admin@example.com",
        )
        from backend.notifications import MSG91SMSProvider, SMTPEmailProvider

        manager.email_provider = SMTPEmailProvider(manager.config)
        manager.sms_provider = MSG91SMSProvider(manager.config)
        manager.push_provider = FakeProvider()

        assert client.get("/api/notifications/devices").status_code == 401
        assert client.post(
            "/api/notifications/test/email",
            headers=nurse_headers,
        ).status_code == 403
        test_response = client.post(
            "/api/notifications/test/email",
            headers=admin_headers,
        )
        assert test_response.status_code == 200
        assert test_response.json()["success"] is True
        assert test_response.json()["test"] is True
        assert test_response.json()["sent"] == 1
        assert len(smtp_messages) == 1
        assert smtp_messages[0]["Subject"] == "[PatientSafetyAI] Test Email Notification"
        assert "Gmail SMTP" in smtp_messages[0].get_content()

        from backend.notifications import NotificationDeliveryError

        manager.email_provider = FakeProvider(error=NotificationDeliveryError(
            "SMTP authentication failed. Check Gmail App Password and SMTP configuration."
        ))
        failed_test = client.post(
            "/api/notifications/test/email",
            headers=admin_headers,
        )
        assert failed_test.status_code == 502
        assert failed_test.json() == {
            "success": False,
            "channel": "email",
            "error": (
                "SMTP authentication failed. Check Gmail App Password and SMTP configuration."
            ),
        }
        sms_test = client.post(
            "/api/notifications/test/sms",
            headers=admin_headers,
        )
        assert sms_test.status_code == 200
        assert sms_test.json()["test"] is True
        assert sms_test.json()["failed"] == 1

        subscription = json.dumps({
            "endpoint": "https://fcm.googleapis.com/fcm/send/test-token",
            "keys": {"p256dh": "public", "auth": "secret"},
        })
        registered = client.post(
            "/api/notifications/devices/register",
            headers=nurse_headers,
            json={
                "device_token": subscription,
                "platform": "android",
                "device_name": "Android Chrome",
            },
        )
        assert registered.status_code == 200
        device_id = registered.json()["device"]["id"]
        listed = client.get(
            "/api/notifications/devices",
            headers=nurse_headers,
        )
        assert listed.status_code == 200
        assert len(listed.json()["devices"]) == 1
        assert "device_token" not in listed.json()["devices"][0]
        push_test = client.post(
            "/api/notifications/test/push",
            headers=admin_headers,
        )
        assert push_test.status_code == 200
        assert push_test.json()["test"] is True
        assert push_test.json()["sent"] == 1

        invalid = client.post(
            "/api/notifications/devices/register",
            headers=nurse_headers,
            json={
                "device_token": json.dumps({
                    "endpoint": "http://127.0.0.1/private",
                    "keys": {"p256dh": "public", "auth": "secret"},
                }),
                "platform": "web",
            },
        )
        assert invalid.status_code == 422
        assert client.delete(
            f"/api/notifications/devices/{device_id}",
            headers=nurse_headers,
        ).json() == {"ok": True}
