"""Provider-backed notifications queued after alerts have been persisted."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import smtplib
import ssl
import urllib.error
import urllib.request
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from email.message import EmailMessage
from typing import Any, Callable, Protocol

from backend.database import (
    create_notification_log,
    disable_notification_device,
    list_notification_devices,
    update_notification_log,
)

logger = logging.getLogger("backend.notifications")


class EmailSender(Protocol):
    def send(self, alert: dict[str, Any], recipient: str, *, is_test: bool = False) -> None: ...


class SMSSender(Protocol):
    def send(self, alert: dict[str, Any], recipient: str, *, is_test: bool = False) -> None: ...


class PushSender(Protocol):
    def send(self, device_token: str, alert: dict[str, Any], *, is_test: bool = False) -> None: ...


class NotificationConfigurationError(Exception):
    """A provider is enabled but not configured with the required settings."""


@dataclass(frozen=True)
class NotificationConfig:
    email_enabled: bool = False
    sms_enabled: bool = False
    push_enabled: bool = False
    email_on_medium_risk: bool = False
    email_on_high_risk: bool = True
    email_on_fall: bool = True
    sms_on_medium_risk: bool = False
    sms_on_high_risk: bool = True
    sms_on_fall: bool = True
    push_on_medium_risk: bool = False
    push_on_high_risk: bool = True
    push_on_fall: bool = True
    push_on_recovery: bool = False
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_username: str = ""
    smtp_password: str = ""
    email_from: str = ""
    email_recipients: tuple[str, ...] = ()
    demo_mode: bool = False
    demo_allow_external_notifications: bool = False
    sms_provider: str = "msg91"
    msg91_auth_key: str = ""
    msg91_template_id: str = ""
    msg91_sender_id: str = ""
    sms_recipients: tuple[str, ...] = ()
    vapid_public_key: str = ""
    vapid_private_key: str = ""
    vapid_subject: str = ""

    @classmethod
    def from_env(cls) -> "NotificationConfig":
        return cls(
            email_enabled=_env_bool("EMAIL_ENABLED", False),
            sms_enabled=_env_bool("SMS_ENABLED", False),
            push_enabled=_env_bool("PUSH_ENABLED", False),
            email_on_medium_risk=_env_bool("EMAIL_ON_MEDIUM_RISK", False),
            email_on_high_risk=_env_bool("EMAIL_ON_HIGH_RISK", True),
            email_on_fall=_env_bool("EMAIL_ON_FALL", True),
            sms_on_medium_risk=_env_bool("SMS_ON_MEDIUM_RISK", False),
            sms_on_high_risk=_env_bool("SMS_ON_HIGH_RISK", True),
            sms_on_fall=_env_bool("SMS_ON_FALL", True),
            push_on_medium_risk=_env_bool("PUSH_ON_MEDIUM_RISK", False),
            push_on_high_risk=_env_bool("PUSH_ON_HIGH_RISK", True),
            push_on_fall=_env_bool("PUSH_ON_FALL", True),
            push_on_recovery=_env_bool("PUSH_ON_RECOVERY", False),
            smtp_host=os.getenv("SMTP_HOST", "").strip(),
            smtp_port=_env_int("SMTP_PORT", 587),
            smtp_username=os.getenv("SMTP_USERNAME", ""),
            smtp_password=os.getenv("SMTP_PASSWORD", ""),
            email_from=os.getenv("ALERT_EMAIL_FROM", "").strip(),
            email_recipients=_env_list("ALERT_EMAIL_RECIPIENTS"),
            demo_mode=_env_bool("DEMO_MODE", False),
            demo_allow_external_notifications=_env_bool(
                "DEMO_ALLOW_EXTERNAL_NOTIFICATIONS",
                False,
            ),
            sms_provider=os.getenv("SMS_PROVIDER", "msg91").strip().lower(),
            msg91_auth_key=os.getenv("MSG91_AUTH_KEY", ""),
            msg91_template_id=os.getenv("MSG91_TEMPLATE_ID", "").strip(),
            msg91_sender_id=os.getenv("MSG91_SENDER_ID", "").strip(),
            sms_recipients=_env_list("ALERT_SMS_RECIPIENTS"),
            vapid_public_key=os.getenv("VAPID_PUBLIC_KEY", "").strip(),
            vapid_private_key=os.getenv("VAPID_PRIVATE_KEY", "").strip(),
            vapid_subject=os.getenv("VAPID_SUBJECT", "").strip(),
        )


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value.")


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer.") from exc
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero.")
    return value


def _env_list(name: str) -> tuple[str, ...]:
    return tuple(value.strip() for value in os.getenv(name, "").split(",") if value.strip())


def _email_missing_settings(config: NotificationConfig) -> list[str]:
    missing = []
    if not config.smtp_host:
        missing.append("SMTP_HOST")
    if not isinstance(config.smtp_port, int) or not 1 <= config.smtp_port <= 65535:
        missing.append("SMTP_PORT")
    if not config.smtp_username:
        missing.append("SMTP_USERNAME")
    if not config.smtp_password:
        missing.append("SMTP_PASSWORD")
    if not config.email_from:
        missing.append("ALERT_EMAIL_FROM")
    if not config.email_recipients:
        missing.append("ALERT_EMAIL_RECIPIENTS")
    return missing


def _score_text(alert: dict[str, Any]) -> str:
    try:
        score = float(alert.get("risk_score"))
    except (TypeError, ValueError):
        return "—"
    if 0 <= score <= 1:
        score *= 100
    return f"{round(score)}%"


def _event_name(alert: dict[str, Any]) -> str:
    return {
        "FALL_CONFIRMED": "Fall Detected",
        "HIGH_RISK": "High Risk",
        "MEDIUM_RISK": "Medium Risk",
        "RECOVERY": "Recovery",
    }.get(str(alert.get("event_type")), "Safety Alert")


def _person(alert: dict[str, Any]) -> str:
    person_id = alert.get("person_id")
    return "System" if person_id is None else str(person_id)


def _location(alert: dict[str, Any]) -> str:
    return str(alert.get("zone") or alert.get("room_id") or "Unknown")


def _email_subject(alert: dict[str, Any]) -> str:
    subject_type = {
        "FALL_CONFIRMED": "FALL ALERT",
        "HIGH_RISK": "HIGH RISK ALERT",
        "MEDIUM_RISK": "MEDIUM RISK ALERT",
        "RECOVERY": "RECOVERY",
    }.get(str(alert.get("event_type")), "SAFETY ALERT")
    return f"[PatientSafetyAI] {subject_type} - Person {_person(alert)}"


def _email_body(
    alert: dict[str, Any],
    *,
    is_test: bool,
    email_from: str = "",
    recipient: str = "",
    smtp_host: str = "",
) -> str:
    if is_test:
        return (
            "PatientSafetyAI Email Notification Test\n\n"
            "This is a test notification from the PatientSafetyAI alert system.\n\n"
            f"Email channel: {'Gmail SMTP' if smtp_host.lower() == 'smtp.gmail.com' else 'SMTP'}\n"
            f"Sender: {email_from}\n"
            f"Recipient: {recipient}\n"
            f"Time: {datetime.now(timezone.utc).isoformat()}\n\n"
            "Status: Test notification requested successfully.\n\n"
            "No patient information is included."
        )
    return "\n".join(
        [
            "PatientSafetyAI Alert",
            "",
            "Event: FALL DETECTED"
            if alert.get("event_type") == "FALL_CONFIRMED"
            else f"Event: {_event_name(alert)}",
            f"Person ID: {_person(alert)}",
            f"Risk Level: {alert.get('risk_level') or '—'}",
            f"Risk Score: {_score_text(alert)}",
            f"Zone: {_location(alert)}",
            f"Time: {alert.get('timestamp') or '—'}",
            f"Alert ID: {alert.get('alert_id') or '—'}",
            "",
            "Please check the PatientSafetyAI dashboard immediately.",
        ]
    )


def _sms_body(alert: dict[str, Any], *, is_test: bool) -> str:
    if is_test:
        return "TEST ONLY: PatientSafetyAI SMS provider configuration check. No patient event occurred."
    return (
        f"PatientSafetyAI ALERT: {_event_name(alert)}. "
        f"Person ID {_person(alert)}, {_location(alert)}, "
        f"Risk {_score_text(alert)}. Please check immediately."
    )


def _push_payload(alert: dict[str, Any], *, is_test: bool) -> dict[str, Any]:
    if is_test:
        return {
            "title": "PatientSafetyAI — TEST notification",
            "body": "Test notification only. No patient event occurred.",
            "data": {"type": "notification_test", "url": "/?page=alerts"},
        }
    return {
        "title": "🚨 PatientSafetyAI — Fall Detected"
        if alert.get("event_type") == "FALL_CONFIRMED"
        else f"PatientSafetyAI — {_event_name(alert)}",
        "body": (
            f"Person ID {_person(alert)} detected with "
            f"{alert.get('risk_level') or 'UNKNOWN'} fall risk in {_location(alert)}."
        ),
        "data": {
            "alert_id": alert.get("alert_id"),
            "event_type": alert.get("event_type"),
            "person_id": alert.get("person_id"),
            "risk_level": alert.get("risk_level"),
            "zone": alert.get("zone"),
            "timestamp": alert.get("timestamp"),
            "url": f"/?page=alerts&alertId={alert.get('alert_id')}",
        },
    }


class SMTPEmailProvider:
    def __init__(self, config: NotificationConfig):
        self.config = config

    def send(self, alert: dict[str, Any], recipient: str, *, is_test: bool = False) -> None:
        config = self.config
        missing = _email_missing_settings(config)
        if missing:
            raise NotificationConfigurationError(
                f"Email notification configuration incomplete. Missing: {', '.join(missing)}"
            )

        message = EmailMessage()
        message["Subject"] = (
            "[PatientSafetyAI] Test Email Notification"
            if is_test
            else _email_subject(alert)
        )
        message["From"] = config.email_from
        message["To"] = recipient
        message.set_content(
            _email_body(
                alert,
                is_test=is_test,
                email_from=config.email_from,
                recipient=recipient,
                smtp_host=config.smtp_host,
            )
        )

        try:
            if config.smtp_port == 465:
                client = smtplib.SMTP_SSL(
                    config.smtp_host,
                    config.smtp_port,
                    timeout=10,
                    context=ssl.create_default_context(),
                )
            else:
                client = smtplib.SMTP(config.smtp_host, config.smtp_port, timeout=10)
            with client:
                if config.smtp_port != 465:
                    client.starttls(context=ssl.create_default_context())
                client.login(config.smtp_username, config.smtp_password)
                client.send_message(message)
        except smtplib.SMTPAuthenticationError as exc:
            raise NotificationDeliveryError(
                "SMTP authentication failed. Check Gmail App Password and SMTP configuration."
            ) from exc
        except smtplib.SMTPRecipientsRefused as exc:
            raise NotificationDeliveryError(
                "SMTP rejected the recipient. Check ALERT_EMAIL_RECIPIENTS."
            ) from exc
        except smtplib.SMTPSenderRefused as exc:
            raise NotificationDeliveryError(
                "SMTP rejected the sender. Check ALERT_EMAIL_FROM."
            ) from exc
        except (ssl.SSLError, smtplib.SMTPNotSupportedError) as exc:
            raise NotificationDeliveryError(
                "SMTP TLS negotiation failed. Check Gmail SMTP host, port, and TLS settings."
            ) from exc
        except TimeoutError as exc:
            raise NotificationDeliveryError("SMTP request timed out.") from exc
        except (
            smtplib.SMTPConnectError,
            smtplib.SMTPServerDisconnected,
            ConnectionError,
            OSError,
        ) as exc:
            raise NotificationDeliveryError(
                "Could not connect to the SMTP server. Check network access and SMTP host/port."
            ) from exc
        except smtplib.SMTPException as exc:
            raise NotificationDeliveryError(
                "SMTP delivery failed. Check the Gmail SMTP configuration."
            ) from exc


class MSG91SMSProvider:
    endpoint = "https://control.msg91.com/api/v5/flow"

    def __init__(self, config: NotificationConfig):
        self.config = config

    def send(self, alert: dict[str, Any], recipient: str, *, is_test: bool = False) -> None:
        config = self.config
        if config.sms_provider != "msg91":
            raise NotificationConfigurationError(
                f"Unsupported SMS_PROVIDER: {config.sms_provider or '(empty)'}."
            )
        if not (config.msg91_auth_key and config.msg91_template_id and config.msg91_sender_id):
            raise NotificationConfigurationError(
                "MSG91_AUTH_KEY, MSG91_TEMPLATE_ID, and MSG91_SENDER_ID are required."
            )

        phone = "".join(character for character in recipient if character.isdigit())
        if not 10 <= len(phone) <= 15:
            raise NotificationConfigurationError(
                "SMS recipient must include a country code and valid phone number."
            )
        values = {
            "template_id": config.msg91_template_id,
            "sender": config.msg91_sender_id,
            "short_url": "0",
            "recipients": [
                {
                    "mobiles": phone,
                    "var1": "TEST ONLY" if is_test else _event_name(alert),
                    "var2": "No event" if is_test else f"Person {_person(alert)}",
                    "var3": "No patient event" if is_test else _location(alert),
                    "var4": "—" if is_test else _score_text(alert),
                }
            ],
        }
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(values).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "authkey": config.msg91_auth_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                if not 200 <= response.status < 300:
                    raise NotificationDeliveryError(
                        f"MSG91 returned HTTP {response.status}."
                    )
                response_body = response.read()
                if response_body:
                    result = json.loads(response_body)
                    response_type = str(result.get("type", "")).lower()
                    if response_type and response_type != "success":
                        raise NotificationDeliveryError("MSG91 rejected the SMS request.")
        except urllib.error.HTTPError as exc:
            raise NotificationDeliveryError(
                f"MSG91 returned HTTP {exc.code}."
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise TimeoutError("MSG91 request timed out.") from exc
            raise NotificationDeliveryError("MSG91 could not be reached.") from exc


class NotificationDeliveryError(Exception):
    """Provider delivery failed with a sanitized, non-secret reason."""


class WebPushProvider:
    def __init__(self, config: NotificationConfig):
        self.config = config

    def send(
        self,
        device_token: str,
        alert: dict[str, Any],
        *,
        is_test: bool = False,
    ) -> None:
        config = self.config
        if not (config.vapid_public_key and config.vapid_private_key and config.vapid_subject):
            raise NotificationConfigurationError(
                "VAPID_PUBLIC_KEY, VAPID_PRIVATE_KEY, and VAPID_SUBJECT are required."
            )
        try:
            from pywebpush import webpush
        except ImportError as exc:
            raise NotificationConfigurationError(
                "Install the pywebpush dependency to enable browser push."
            ) from exc
        try:
            subscription = json.loads(device_token)
        except json.JSONDecodeError as exc:
            raise NotificationConfigurationError(
                "Stored browser subscription is invalid."
            ) from exc

        webpush(
            subscription_info=subscription,
            data=json.dumps(_push_payload(alert, is_test=is_test)),
            vapid_private_key=config.vapid_private_key,
            vapid_claims={"sub": config.vapid_subject},
            ttl=60,
            timeout=10,
        )


class NotificationManager:
    """Queues provider deliveries away from inference and websocket handling."""

    def __init__(
        self,
        config: NotificationConfig | None = None,
        *,
        email_provider: EmailSender | None = None,
        sms_provider: SMSSender | None = None,
        push_provider: PushSender | None = None,
    ):
        self.config = config or NotificationConfig.from_env()
        self.email_provider = email_provider or SMTPEmailProvider(self.config)
        self.sms_provider = sms_provider or MSG91SMSProvider(self.config)
        self.push_provider = push_provider or WebPushProvider(self.config)
        self._queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._worker: asyncio.Task[None] | None = None
        if self.config.email_enabled:
            missing = self.email_configuration_missing()
            if missing:
                logger.warning(
                    "Email notification configuration incomplete. Missing: %s",
                    ", ".join(missing),
                )

    def email_configuration_missing(self) -> list[str]:
        return _email_missing_settings(self.config)

    @property
    def push_configured(self) -> bool:
        return bool(
            self.config.push_enabled
            and self.config.vapid_public_key
            and self.config.vapid_private_key
            and self.config.vapid_subject
        )

    def start(self) -> None:
        if self._worker is None:
            self._worker = asyncio.create_task(self._run(), name="notification-dispatcher")

    async def stop(self) -> None:
        if self._worker is None:
            return
        try:
            await asyncio.wait_for(self._queue.join(), timeout=2)
        except TimeoutError:
            logger.warning("Notification queue still has pending deliveries at shutdown.")
        self._worker.cancel()
        try:
            await self._worker
        except asyncio.CancelledError:
            pass
        self._worker = None

    def enqueue_alert(self, alert: dict[str, Any]) -> None:
        if self._worker is None:
            logger.error("Notification queue is not running; alert delivery was not queued.")
            return
        self._queue.put_nowait(alert)

    def enqueue_escalation(self, alert: dict[str, Any], level: int) -> None:
        if self._worker is None:
            logger.error("Notification queue is not running; escalation was not queued.")
            return
        self._queue.put_nowait({
            **alert,
            "_notification_escalation_level": level,
        })

    def apply_runtime_settings(self, settings: dict[str, Any]) -> None:
        fields = {
            "email_enabled": bool(settings["email_enabled"]),
            "sms_enabled": bool(settings["sms_enabled"]),
            "push_enabled": bool(settings["push_enabled"]),
            "email_on_medium_risk": bool(settings["email_on_medium_risk"]),
            "email_on_high_risk": bool(settings["email_on_high_risk"]),
            "email_on_fall": bool(settings["email_on_fall"]),
            "sms_on_medium_risk": bool(settings["sms_on_medium_risk"]),
            "sms_on_high_risk": bool(settings["sms_on_high_risk"]),
            "sms_on_fall": bool(settings["sms_on_fall"]),
            "push_on_medium_risk": bool(settings["push_on_medium_risk"]),
            "push_on_high_risk": bool(settings["push_on_high_risk"]),
            "push_on_fall": bool(settings["push_on_fall"]),
            "push_on_recovery": bool(settings["push_on_recovery"]),
            "email_recipients": tuple(settings["email_recipients"]),
            "sms_recipients": tuple(settings["sms_recipients"]),
        }
        self.config = replace(self.config, **fields)
        if isinstance(self.email_provider, SMTPEmailProvider):
            self.email_provider.config = self.config
        if isinstance(self.sms_provider, MSG91SMSProvider):
            self.sms_provider.config = self.config
        if isinstance(self.push_provider, WebPushProvider):
            self.push_provider.config = self.config

    async def _run(self) -> None:
        while True:
            alert = await self._queue.get()
            try:
                await asyncio.to_thread(self.dispatch_alert, alert)
            except Exception as exc:
                logger.error(
                    "Notification dispatch failed unexpectedly (%s).",
                    type(exc).__name__,
                )
            finally:
                self._queue.task_done()

    def _rule_enabled(self, channel: str, event_type: str) -> bool:
        rule_suffix = {
            "FALL_CONFIRMED": "fall",
            "HIGH_RISK": "high_risk",
            "MEDIUM_RISK": "medium_risk",
            "RECOVERY": "recovery",
        }.get(event_type)
        if rule_suffix is None:
            return False
        if channel == "push" and rule_suffix == "recovery":
            return self.config.push_on_recovery
        return bool(getattr(self.config, f"{channel}_on_{rule_suffix}", False))

    def dispatch_alert(self, alert: dict[str, Any]) -> None:
        if (
            self.config.demo_mode
            and not self.config.demo_allow_external_notifications
        ):
            logger.info("External notification delivery suppressed in demo mode.")
            return
        event_type = str(alert.get("event_type") or "")
        escalation_level = int(alert.get("_notification_escalation_level", 0))
        if self.config.email_enabled and self._rule_enabled("email", event_type):
            for recipient in self.config.email_recipients:
                self._deliver(
                    alert,
                    channel="email",
                    recipient=recipient,
                    provider="smtp",
                    escalation_level=escalation_level,
                    send=lambda recipient=recipient: self.email_provider.send(alert, recipient),
                )
        if self.config.sms_enabled and self._rule_enabled("sms", event_type):
            for recipient in self.config.sms_recipients:
                self._deliver(
                    alert,
                    channel="sms",
                    recipient=recipient,
                    provider=self.config.sms_provider,
                    escalation_level=escalation_level,
                    send=lambda recipient=recipient: self.sms_provider.send(alert, recipient),
                )
        if self.config.push_enabled and self._rule_enabled("push", event_type):
            for device in list_notification_devices(enabled_only=True, include_token=True):
                self._deliver(
                    alert,
                    channel="push",
                    recipient=f"device:{device['id']}",
                    provider="webpush",
                    escalation_level=escalation_level,
                    send=lambda device=device: self.push_provider.send(
                        device["device_token"], alert
                    ),
                    device_id=device["id"],
                )

    def send_test(self, channel: str) -> dict[str, Any]:
        if channel not in {"email", "sms", "push"}:
            raise ValueError(f"Unsupported notification channel: {channel}")
        if (
            self.config.demo_mode
            and not self.config.demo_allow_external_notifications
        ):
            return {
                "test": True,
                "channel": channel,
                "attempted": 0,
                "sent": 0,
                "failed": 0,
                "blocked": True,
                "results": [],
                "message": (
                    "Demo mode blocks external test notifications. "
                    "Enable DEMO_ALLOW_EXTERNAL_NOTIFICATIONS explicitly to send."
                ),
            }
        alert = {
            "alert_id": None,
            "event_type": "TEST_NOTIFICATION",
            "person_id": None,
            "risk_level": None,
            "risk_score": None,
            "zone": None,
            "room_id": None,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if channel == "email":
            recipients = list(self.config.email_recipients)
            provider = "smtp"
            deliveries = [
                (recipient, lambda recipient=recipient: self.email_provider.send(
                    alert, recipient, is_test=True
                ), None)
                for recipient in recipients
            ]
        elif channel == "sms":
            recipients = list(self.config.sms_recipients)
            provider = self.config.sms_provider
            deliveries = [
                (recipient, lambda recipient=recipient: self.sms_provider.send(
                    alert, recipient, is_test=True
                ), None)
                for recipient in recipients
            ]
        else:
            devices = list_notification_devices(enabled_only=True, include_token=True)
            provider = "webpush"
            deliveries = [
                (
                    f"device:{device['id']}",
                    lambda device=device: self.push_provider.send(
                        device["device_token"], alert, is_test=True
                    ),
                    device["id"],
                )
                for device in devices
            ]

        results = [
            self._deliver_test(channel, recipient, provider, send, device_id)
            for recipient, send, device_id in deliveries
        ]
        return {
            "test": True,
            "channel": channel,
            "attempted": len(results),
            "sent": sum(result["status"] == "SENT" for result in results),
            "failed": sum(result["status"] == "FAILED" for result in results),
            "results": results,
            "message": (
                "No enabled browser devices are registered."
                if channel == "push" and not results
                else (
                    "No recipients are configured."
                    if channel != "push" and not results
                    else "Test delivery completed."
                )
            ),
        }

    def _deliver_test(
        self,
        channel: str,
        recipient: str,
        provider: str,
        send: Callable[[], None],
        device_id: int | None,
    ) -> dict[str, str]:
        return self._deliver(
            {"alert_id": None},
            channel=channel,
            recipient=recipient,
            provider=provider,
            send=send,
            is_test=True,
            device_id=device_id,
        )

    def _deliver(
        self,
        alert: dict[str, Any],
        *,
        channel: str,
        recipient: str,
        provider: str,
        send: Callable[[], None],
        is_test: bool = False,
        device_id: int | None = None,
        escalation_level: int = 0,
    ) -> dict[str, str]:
        log_entry, created = create_notification_log(
            alert_id=alert.get("alert_id"),
            channel=channel,
            recipient=recipient,
            provider=provider,
            is_test=is_test,
            escalation_level=escalation_level,
        )
        if not created:
            return {"status": log_entry["status"], "message": "Duplicate delivery suppressed."}
        try:
            send()
        except Exception as exc:
            status_code = getattr(exc, "status_code", None)
            if device_id is not None and status_code in {404, 410}:
                disable_notification_device(device_id)
            reason = _failure_reason(exc)
            update_notification_log(
                log_entry["notification_id"],
                "FAILED",
                failure_reason=reason,
            )
            logger.error(
                "Notification delivery failed channel=%s provider=%s reason=%s",
                channel,
                provider,
                reason,
            )
            return {"status": "FAILED", "message": reason}

        sent_at = datetime.now(timezone.utc).isoformat()
        update_notification_log(
            log_entry["notification_id"],
            "SENT",
            sent_at=sent_at,
        )
        return {"status": "SENT", "message": "Delivery accepted by provider."}


def _failure_reason(error: Exception) -> str:
    if isinstance(error, NotificationDeliveryError):
        return str(error)
    status_code = getattr(error, "status_code", None)
    if status_code is not None:
        return f"Provider returned HTTP {status_code}."
    if isinstance(error, NotificationConfigurationError):
        return str(error)
    if isinstance(error, TimeoutError):
        return "Provider request timed out."
    if type(error).__name__ in {"Timeout", "ConnectTimeout", "ReadTimeout"}:
        return "Provider request timed out."
    if isinstance(error, urllib.error.HTTPError):
        return f"Provider returned HTTP {error.code}."
    if isinstance(error, urllib.error.URLError):
        return "Provider could not be reached."
    return f"Provider delivery failed ({type(error).__name__})."
