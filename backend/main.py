"""FastAPI inference / event service for PatientSafetyAI."""

from __future__ import annotations
from starlette.concurrency import run_in_threadpool
import asyncio
import json
import logging
import os
import re
import sqlite3
import threading
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, EmailStr, Field, ValidationError, field_validator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from backend.alert_manager import AlertManager
from backend.auth import get_staff_from_token, require_admin, require_staff, router as auth_router
from backend.database import (
    acknowledge_event,
    cancel_all_pending_alert_escalations,
    cancel_pending_alert_escalations,
    count_notification_failures,
    disable_notification_device,
    execute_alert_escalation,
    escalate_alert,
    fail_alert_escalation,
    get_connection,
    get_alert,
    get_app_settings,
    get_event_acknowledgements,
    get_notification_settings,
    get_due_alert_escalations,
    initialize_database,
    latest_production_alert,
    list_alerts,
    list_notification_devices,
    list_notification_logs,
    register_notification_device,
    save_notification_settings,
    save_app_settings,
    schedule_alert_escalation,
    set_alert_escalation_level,
    update_alert_status,
)
from backend.escalations import EscalationScheduler
from backend.notifications import NotificationManager
from backend.schemas import (
    FramePredictRequest,
    HealthResponse,
    PredictResponse,
    RoomConfig,
    VideoPredictRequest,
)
from src.pipeline.monitor import FrameMonitor
from src.pose.pose_detector import PoseDetector
from src.pose.schemas import BoundingBox, FramePoseResult, PersonPose
from src.utils.config_loader import load_config
from src.utils.logging_config import setup_logging
from src.utils.paths import resolve_path

setup_logging()
logger = logging.getLogger("backend")

_monitor: FrameMonitor | None = None
_detector: PoseDetector | None = None
_rooms: list[dict[str, Any]] = []
_patients: list[dict[str, Any]] = []
_ws_clients: list[WebSocket] = []
_camera_thread: threading.Thread | None = None
_camera_stop_event: threading.Event | None = None
_alert_manager: AlertManager | None = None
_notification_manager: NotificationManager | None = None
_camera_status: dict[str, Any] = {
    "running": False,
    "frames_processed": 0,
    "last_error": None,
    "last_frame_at": None,
    "offline_alert_active": False,
    "source": None,
}
_escalation_scheduler: EscalationScheduler | None = None
_background_tasks: list[asyncio.Task] = []
_system_settings: dict[str, Any] = {}
_system_metrics: dict[str, Any] = {
    "last_processed_frame": None,
    "last_successful_inference": None,
    "fps": None,
    "last_inference_monotonic": None,
    "last_frame_number": None,
    "inference_warning_active": False,
}


class NotificationSettingsPayload(BaseModel):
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
    email_recipients: list[EmailStr] = Field(default_factory=list, max_length=50)
    sms_recipients: list[str] = Field(default_factory=list, max_length=50)
    escalation_enabled: bool = True
    escalation_level_2_seconds: int = Field(default=30, ge=1, le=3600)
    escalation_level_3_seconds: int = Field(default=60, ge=1, le=3600)
    camera_frame_timeout_seconds: int = Field(default=10, ge=2, le=600)
    ai_inference_timeout_seconds: int = Field(default=30, ge=2, le=600)

    @field_validator("sms_recipients")
    @classmethod
    def validate_sms_recipients(cls, recipients: list[str]) -> list[str]:
        normalized = [value.strip() for value in recipients]
        if any(not re.fullmatch(r"\+?\d{10,15}", value) for value in normalized):
            raise ValueError("SMS recipients must be valid phone numbers with country code.")
        return normalized


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value.")


def _env_positive_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer.") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be greater than zero.")
    return parsed


def _default_notification_settings() -> dict[str, Any]:
    config = get_notification_manager().config
    return NotificationSettingsPayload(
        email_enabled=config.email_enabled,
        sms_enabled=config.sms_enabled,
        push_enabled=config.push_enabled,
        email_on_medium_risk=config.email_on_medium_risk,
        email_on_high_risk=config.email_on_high_risk,
        email_on_fall=config.email_on_fall,
        sms_on_medium_risk=config.sms_on_medium_risk,
        sms_on_high_risk=config.sms_on_high_risk,
        sms_on_fall=config.sms_on_fall,
        push_on_medium_risk=config.push_on_medium_risk,
        push_on_high_risk=config.push_on_high_risk,
        push_on_fall=config.push_on_fall,
        push_on_recovery=config.push_on_recovery,
        email_recipients=list(config.email_recipients),
        sms_recipients=list(config.sms_recipients),
        escalation_enabled=_env_bool("ESCALATION_ENABLED", True),
        escalation_level_2_seconds=_env_positive_int(
            "ESCALATION_LEVEL_2_SECONDS", 30
        ),
        escalation_level_3_seconds=_env_positive_int(
            "ESCALATION_LEVEL_3_SECONDS", 60
        ),
        camera_frame_timeout_seconds=_env_positive_int(
            "CAMERA_FRAME_TIMEOUT_SECONDS", 10
        ),
        ai_inference_timeout_seconds=_env_positive_int(
            "AI_INFERENCE_TIMEOUT_SECONDS", 30
        ),
    ).model_dump(mode="json")


def _load_notification_settings() -> dict[str, Any]:
    defaults = _default_notification_settings()
    saved = get_notification_settings()
    if saved is None:
        return defaults
    try:
        return NotificationSettingsPayload.model_validate(
            {**defaults, **saved}
        ).model_dump(mode="json")
    except (ValidationError, ValueError) as exc:
        logger.warning(
            "Saved notification settings are invalid; using environment defaults (%s).",
            type(exc).__name__,
        )
        return defaults


def _apply_notification_settings(settings: dict[str, Any]) -> None:
    global _system_settings
    _system_settings = NotificationSettingsPayload.model_validate(
        settings
    ).model_dump(mode="json")
    if _notification_manager is not None:
        _notification_manager.apply_runtime_settings(_system_settings)


def _notification_settings_response() -> dict[str, Any]:
    manager = get_notification_manager()
    return {
        **_system_settings,
        "demo_mode": manager.config.demo_mode,
        "demo_external_notifications_allowed": (
            manager.config.demo_allow_external_notifications
        ),
    }


def _record_inference_health(result: dict[str, Any]) -> None:
    now = datetime.now(timezone.utc)
    monotonic_now = time.monotonic()
    prior = _system_metrics["last_inference_monotonic"]
    fps = result.get("fps")
    try:
        fps = float(fps)
    except (TypeError, ValueError):
        fps = None
    if fps is None and prior is not None:
        interval = monotonic_now - prior
        fps = 1.0 / interval if interval > 0 else None
    _system_metrics["last_processed_frame"] = {
        "frame_number": result.get("frame_number"),
        "processed_at": now.isoformat(),
    }
    _system_metrics["last_frame_number"] = result.get("frame_number")
    _system_metrics["last_successful_inference"] = now.isoformat()
    _system_metrics["last_inference_monotonic"] = monotonic_now
    _system_metrics["fps"] = round(fps, 2) if fps is not None else None
    _system_metrics["inference_warning_active"] = False


def _seconds_since(value: str | None) -> float | None:
    if not value:
        return None
    try:
        timestamp = datetime.fromisoformat(value)
    except ValueError:
        return None
    return max(0.0, (datetime.now(timezone.utc) - timestamp).total_seconds())


async def _system_watchdog() -> None:
    while True:
        settings = _system_settings
        if _camera_status.get("running"):
            last_frame = _camera_status.get("last_frame_at")
            reference = last_frame or _camera_status.get("started_at")
            age = _seconds_since(reference)
            if (
                age is not None
                and age > settings["camera_frame_timeout_seconds"]
                and not _camera_status.get("offline_alert_active")
            ):
                _camera_status["offline_alert_active"] = True
                _camera_status["last_error"] = "No camera frames received before timeout."
                alert = get_alert_manager().create_system_alert(
                    "CAMERA_OFFLINE",
                    metadata={
                        "source": _camera_status.get("source"),
                        "timeout_seconds": settings["camera_frame_timeout_seconds"],
                    },
                )
                await _publish_system_alert(alert)

            last_inference_age = (
                time.monotonic() - _system_metrics["last_inference_monotonic"]
                if _system_metrics["last_inference_monotonic"] is not None
                else time.monotonic() - _camera_status.get(
                    "started_monotonic",
                    time.monotonic(),
                )
            )
            if (
                last_inference_age > settings["ai_inference_timeout_seconds"]
                and not _system_metrics["inference_warning_active"]
            ):
                _system_metrics["inference_warning_active"] = True
                alert = get_alert_manager().create_system_alert(
                    "SYSTEM_HEALTH_WARNING",
                    metadata={
                        "component": "inference",
                        "timeout_seconds": settings["ai_inference_timeout_seconds"],
                    },
                )
                await _publish_system_alert(alert)
        await asyncio.sleep(1)


class DeviceRegistrationRequest(BaseModel):
    device_token: str = Field(min_length=30, max_length=8192)
    platform: Literal["web", "android"]
    device_name: str | None = Field(default=None, max_length=120)


def _validated_push_subscription(token: str) -> str:
    try:
        subscription = json.loads(token)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail="Device token must be a browser push subscription.") from exc
    if not isinstance(subscription, dict):
        raise HTTPException(status_code=422, detail="Device token must be a browser push subscription.")

    endpoint = subscription.get("endpoint")
    keys = subscription.get("keys")
    if not isinstance(endpoint, str) or not isinstance(keys, dict):
        raise HTTPException(status_code=422, detail="Push subscription is missing its endpoint or keys.")
    parsed = urlsplit(endpoint)
    try:
        port = parsed.port
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Push subscription endpoint is invalid.") from exc
    hostname = (parsed.hostname or "").lower()
    allowed_host = (
        hostname in {
            "fcm.googleapis.com",
            "fcmregistrations.googleapis.com",
            "updates.push.services.mozilla.com",
            "web.push.apple.com",
        }
        or hostname.endswith(".notify.windows.com")
    )
    if (
        parsed.scheme != "https"
        or port not in (None, 443)
        or parsed.username
        or parsed.password
        or not allowed_host
    ):
        raise HTTPException(status_code=422, detail="Push subscription endpoint is not supported.")
    if not all(isinstance(keys.get(name), str) and keys[name] for name in ("p256dh", "auth")):
        raise HTTPException(status_code=422, detail="Push subscription keys are invalid.")
    return json.dumps(subscription, separators=(",", ":"))


def get_monitor() -> FrameMonitor:
    if _monitor is None:
        raise HTTPException(status_code=503, detail="Monitor not initialized")
    return _monitor


def get_alert_manager() -> AlertManager:
    if _alert_manager is None:
        raise HTTPException(status_code=503, detail="Alert manager not initialized")
    return _alert_manager


def get_notification_manager() -> NotificationManager:
    if _notification_manager is None:
        raise HTTPException(status_code=503, detail="Notification manager not initialized.")
    return _notification_manager


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _monitor, _rooms, _patients, _alert_manager, _notification_manager
    global _escalation_scheduler, _background_tasks, _camera_status, _system_metrics
    global _system_settings
    initialize_database()
    cfg = load_config()
    _monitor = FrameMonitor(cfg)
    _alert_manager = AlertManager()
    _notification_manager = NotificationManager()
    _system_settings = _load_notification_settings()
    _notification_manager.apply_runtime_settings(_system_settings)
    _notification_manager.start()
    _camera_status = {
        "running": False,
        "frames_processed": 0,
        "last_error": None,
        "last_frame_at": None,
        "offline_alert_active": False,
        "source": None,
        "started_at": None,
        "started_monotonic": None,
    }
    _system_metrics = {
        "last_processed_frame": None,
        "last_successful_inference": None,
        "fps": None,
        "last_inference_monotonic": None,
        "last_frame_number": None,
        "inference_warning_active": False,
    }
    _escalation_scheduler = EscalationScheduler(
        _notification_manager,
        _broadcast,
        lambda: _system_settings,
    )
    _background_tasks = [
        asyncio.create_task(_escalation_scheduler.run(), name="alert-escalation-worker"),
        asyncio.create_task(_system_watchdog(), name="system-health-watchdog"),
    ]
    if not _monitor.lstm.available:
        health_alert = _alert_manager.create_system_alert(
            "SYSTEM_HEALTH_WARNING",
            metadata={
                "component": "LSTM",
                "message": _monitor.lstm.load_error or "LSTM model unavailable",
            },
        )
        await _publish_system_alert(health_alert)
#     # _rooms = list(cfg.get("rooms") or [{"id": "ICU-101", "name": "ICU Bay 101"}])
#     default_rooms = [{"id": "ICU-101", "name": "ICU Bay 101"}]
# global_zones = cfg.get("zones") or {}

# _rooms = [
#     {
#         **room,
#         "zones": room.get("zones") or global_zones
#     }
#     for room in (cfg.get("rooms") or default_rooms)
# ]


    default_rooms = [{"id": "ICU-101", "name": "ICU Bay 101"}]
    global_zones = cfg.get("zones") or {}

    _rooms = [
        {
            **room,
            "zones": room.get("zones") or global_zones
        }
        for room in (cfg.get("rooms") or default_rooms)
    ]

    _patients = list(
        cfg.get("patients")
        or [{"id": "Patient 01", "room_id": "ICU-101", "status": "MONITORING"}]
    )
    logger.info("API ready | LSTM available=%s", _monitor.lstm.available)
    try:
        yield
    finally:
        for task in _background_tasks:
            task.cancel()
        if _background_tasks:
            await asyncio.gather(*_background_tasks, return_exceptions=True)
        _background_tasks = []
        _escalation_scheduler = None
        if _notification_manager is not None:
            await _notification_manager.stop()
        _notification_manager = None


app = FastAPI(
    title="PatientSafetyAI",
    description="Privacy-conscious fall-risk monitoring prototype (academic).",
    version="0.3.0",
    lifespan=lifespan,
)
app.include_router(auth_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        "http://localhost:5175",
        "http://127.0.0.1:5175",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    cfg = load_config()
    mon = get_monitor()
    return HealthResponse(
        status="ok",
        project=cfg.get("project", {}).get("name", "PatientSafetyAI"),
        lstm_available=mon.lstm.available,
        yolo_model=str(cfg.get("pose", {}).get("model_path", "")),
    )


@app.get("/api/system/health")
def system_health(staff: dict = Depends(require_staff)) -> dict[str, Any]:
    database_status = "healthy"
    try:
        with get_connection() as connection:
            connection.execute("SELECT 1").fetchone()
    except sqlite3.Error:
        logger.error("System health check could not reach SQLite.")
        database_status = "unavailable"

    frame_age = _seconds_since(_camera_status.get("last_frame_at"))
    inference_monotonic = _system_metrics["last_inference_monotonic"]
    inference_age = (
        None
        if inference_monotonic is None
        else max(0.0, time.monotonic() - inference_monotonic)
    )
    camera_running = bool(_camera_status.get("running"))
    if _camera_status.get("offline_alert_active") and (
        camera_running or _camera_status.get("last_error")
    ):
        camera_status_value = "offline"
    elif camera_running and frame_age is not None and (
        frame_age > _system_settings["camera_frame_timeout_seconds"]
    ):
        camera_status_value = "offline"
    elif camera_running and frame_age is None:
        camera_status_value = "starting"
    elif camera_running:
        camera_status_value = "online"
    else:
        camera_status_value = "idle"

    if camera_running and _system_metrics["inference_warning_active"]:
        ai_status = "warning"
    elif camera_running and inference_age is not None and (
        inference_age <= _system_settings["ai_inference_timeout_seconds"]
    ):
        ai_status = "running"
    elif camera_running:
        ai_status = "starting"
    else:
        ai_status = "idle"

    manager = _notification_manager
    worker_running = bool(
        manager is not None
        and manager._worker is not None
        and not manager._worker.done()
    )
    failure_count = count_notification_failures() if database_status == "healthy" else None
    last_failed = None
    if database_status == "healthy":
        last_failed = next(
            (
                item
                for item in list_notification_logs(500)
                if item["status"] == "FAILED"
            ),
            None,
        )
    latest_alert = latest_production_alert() if database_status == "healthy" else None

    return {
        "backend": "healthy",
        "database": database_status,
        "camera": camera_status_value,
        "ai": ai_status,
        "websocket": {
            "status": "connected" if _ws_clients else "disconnected",
            "connected_clients": len(_ws_clients),
        },
        "notifications": (
            "unavailable"
            if not worker_running
            else "degraded"
            if failure_count
            else "healthy"
        ),
        "notification_failures": failure_count,
        "last_notification_failure": (
            None
            if last_failed is None
            else {
                "channel": last_failed["channel"],
                "attempted_at": last_failed["attempted_at"],
            }
        ),
        "last_processed_frame": _system_metrics["last_processed_frame"],
        "last_successful_inference": _system_metrics[
            "last_successful_inference"
        ],
        "last_alert": (
            None
            if latest_alert is None
            else {
                "alert_id": latest_alert["alert_id"],
                "event_type": latest_alert["event_type"],
                "created_at": latest_alert["created_at"],
                "person_id": latest_alert["person_id"],
            }
        ),
        "fps": _system_metrics["fps"],
        "camera_frames_processed": _camera_status["frames_processed"],
        "camera_last_error": (
            _camera_status.get("last_error")
            if str(staff.get("role", "")).strip().lower() == "admin"
            else None
        ),
        "notification_queue_size": manager._queue.qsize() if manager else None,
        "demo_mode": bool(manager and manager.config.demo_mode),
    }


@app.get("/risk")
@app.get("/monitor/state")
def get_risk(staff: dict = Depends(require_staff)) -> dict[str, Any]:
    mon = get_monitor()
    if mon.last_status is not None:
        return mon.last_status
    if mon.last_risk is None:
        return {
            "risk": None,
            "message": "No frames processed yet.",
            "skeleton": None,
            "people": [],
            "tracked_person_count": 0,
        }
    return {
        "patient_id": mon.patient_id,
        "room_id": mon.room_id,
        "risk": mon.last_risk.to_dict(),
        "signals": None if mon.last_signals is None else mon.last_signals.to_dict(),
        "skeleton": None
        if mon.last_person is None
        else {
            "format": "coco17",
            "keypoints_normalized": mon.last_person.keypoints_normalized.tolist(),
            "keypoint_confidence": mon.last_person.keypoint_confidence.tolist(),
        },
    }


@app.get("/events")
def get_events(staff: dict = Depends(require_staff)) -> dict[str, Any]:
    return {"events": get_monitor().events.all()}


@app.get("/events/latest")
def get_events_latest(n: int = 20, staff: dict = Depends(require_staff)) -> dict[str, Any]:
    return {"events": get_monitor().events.latest(n)}


@app.get("/patients")
def get_patients(staff: dict = Depends(require_staff)) -> dict[str, Any]:
    return {"patients": _patients}


@app.get("/rooms")
def get_rooms(staff: dict = Depends(require_staff)) -> dict[str, Any]:
    return {"rooms": _rooms}


@app.post("/rooms")
def post_room(room: RoomConfig, staff: dict = Depends(require_staff)) -> dict[str, Any]:
    entry = room.model_dump()
    _rooms.append(entry)
    return {"ok": True, "room": entry}


@app.get("/settings")
def read_settings(staff: dict = Depends(require_staff)) -> dict[str, Any]:
    settings = get_app_settings()
    if settings is None:
        settings = {
            "ai": {
                "yolo": "0.50",
                "medium": "0.40",
                "high": "0.70",
                "fall": "0.90",
                "seqLen": "20",
                "stride": "5",
                "minFrames": "3",
            },
            "camera": {
                "source": "RTSP stream",
                "cameraId": "",
                "resolution": "1920 × 1080",
                "fps": "",
            },
        }
    return {"settings": settings}


@app.put("/settings")
def write_settings(
    payload: dict[str, Any],
    staff: dict = Depends(require_staff),
) -> dict[str, Any]:
    settings = payload.get("settings")
    if not isinstance(settings, dict) or not isinstance(settings.get("ai"), dict) or not isinstance(settings.get("camera"), dict):
        raise HTTPException(status_code=422, detail="Settings must include ai and camera objects.")
    save_app_settings(settings)
    return {"ok": True, "settings": settings}


@app.get("/api/notification-settings")
def read_notification_settings(
    staff: dict = Depends(require_admin),
) -> dict[str, Any]:
    return {"settings": _notification_settings_response()}


@app.put("/api/notification-settings")
def write_notification_settings(
    payload: NotificationSettingsPayload,
    staff: dict = Depends(require_admin),
) -> dict[str, Any]:
    settings = payload.model_dump(mode="json")
    save_notification_settings(settings, updated_by=staff["staff_id"])
    _apply_notification_settings(settings)
    if not settings["escalation_enabled"]:
        cancel_all_pending_alert_escalations()
    if _notification_manager is not None and _notification_manager.config.email_enabled:
        missing = _notification_manager.email_configuration_missing()
        if missing:
            logger.warning(
                "Email notification configuration incomplete. Missing: %s",
                ", ".join(missing),
            )
    return {"ok": True, "settings": _notification_settings_response()}


@app.get("/events/acknowledgements")
def read_acknowledgements(staff: dict = Depends(require_staff)) -> dict[str, Any]:
    return {"acknowledgements": get_event_acknowledgements()}


@app.post("/events/{event_id}/acknowledge")
def write_acknowledgement(
    event_id: str,
    staff: dict = Depends(require_staff),
) -> dict[str, Any]:
    if not event_id.strip():
        raise HTTPException(status_code=422, detail="Event ID cannot be empty.")
    return {
        "acknowledgement": acknowledge_event(event_id, staff["staff_id"]),
        "staff": staff,
    }


@app.get("/api/alerts")
def read_active_alerts(
    limit: int = 200,
    staff: dict = Depends(require_staff),
) -> dict[str, Any]:
    return {"alerts": list_alerts(active_only=True, limit=limit)}


@app.get("/api/alerts/history")
def read_alert_history(
    limit: int = 200,
    event_type: str | None = None,
    risk_level: str | None = None,
    person_id: int | None = None,
    zone: str | None = None,
    status: str | None = None,
    since: str | None = None,
    until: str | None = None,
    staff: dict = Depends(require_staff),
) -> dict[str, Any]:
    return {
        "alerts": list_alerts(
            limit=limit,
            event_type=event_type,
            risk_level=risk_level,
            person_id=person_id,
            zone=zone,
            status=status,
            since=since,
            until=until,
        )
    }


@app.get("/api/alerts/{alert_id}")
def read_alert(
    alert_id: str,
    staff: dict = Depends(require_staff),
) -> dict[str, Any]:
    alert = get_alert(alert_id)
    if alert is None:
        raise HTTPException(status_code=404, detail="Alert not found.")
    return {"alert": alert}


@app.post("/api/alerts/{alert_id}/acknowledge")
async def acknowledge_alert(
    alert_id: str,
    staff: dict = Depends(require_staff),
) -> dict[str, Any]:
    alert, changed = update_alert_status(
        alert_id, "acknowledge", staff["staff_id"]
    )
    if alert is None:
        raise HTTPException(status_code=404, detail="Alert not found.")
    if alert["status"] == "RESOLVED":
        raise HTTPException(status_code=409, detail="Resolved alerts cannot be acknowledged.")
    if changed:
        await _broadcast({"type": "alert_acknowledged", "alert": alert})
    return {"alert": alert}


@app.post("/api/alerts/{alert_id}/resolve")
async def resolve_alert(
    alert_id: str,
    staff: dict = Depends(require_staff),
) -> dict[str, Any]:
    alert, changed = update_alert_status(alert_id, "resolve", staff["staff_id"])
    if alert is None:
        raise HTTPException(status_code=404, detail="Alert not found.")
    if changed:
        await _broadcast({"type": "alert_resolved", "alert": alert})
    return {"alert": alert}


@app.post("/api/alerts/{alert_id}/escalate")
async def escalate_staff_alert(
    alert_id: str,
    staff: dict = Depends(require_staff),
) -> dict[str, Any]:
    alert, changed = escalate_alert(alert_id, staff["staff_id"])
    if alert is None:
        raise HTTPException(status_code=404, detail="Alert not found.")
    if alert["status"] == "RESOLVED":
        raise HTTPException(status_code=409, detail="Resolved alerts cannot be escalated.")
    if changed:
        await _broadcast({"type": "alert_escalated", "alert": alert})
    return {"alert": alert}


@app.get("/api/notifications/push/public-key")
def read_push_public_key(staff: dict = Depends(require_staff)) -> dict[str, Any]:
    manager = get_notification_manager()
    return {
        "public_key": manager.config.vapid_public_key if manager.push_configured else "",
        "enabled": manager.push_configured,
    }


@app.post("/api/notifications/devices/register")
def register_push_device(
    request: DeviceRegistrationRequest,
    staff: dict = Depends(require_staff),
) -> dict[str, Any]:
    manager = get_notification_manager()
    if not manager.push_configured:
        raise HTTPException(status_code=503, detail="Browser push is not configured.")
    token = _validated_push_subscription(request.device_token)
    device = register_notification_device(
        staff["staff_id"],
        token,
        request.platform,
        (request.device_name or "").strip(),
    )
    return {"device": device}


@app.get("/api/notifications/devices")
def read_push_devices(staff: dict = Depends(require_staff)) -> dict[str, Any]:
    return {
        "devices": list_notification_devices(user_id=staff["staff_id"]),
    }


@app.delete("/api/notifications/devices/{device_id}")
def disable_push_device(
    device_id: int,
    staff: dict = Depends(require_staff),
) -> dict[str, bool]:
    disabled = disable_notification_device(device_id, user_id=staff["staff_id"])
    if not disabled:
        raise HTTPException(status_code=404, detail="Notification device not found.")
    return {"ok": True}


@app.get("/api/notifications/history")
def read_notification_history(
    limit: int = 100,
    staff: dict = Depends(require_admin),
) -> dict[str, Any]:
    return {"notifications": list_notification_logs(limit)}


@app.post("/api/notifications/test/email")
async def test_email_notification(
    staff: dict = Depends(require_admin),
):
    manager = get_notification_manager()
    result = await run_in_threadpool(manager.send_test, "email")
    if result.get("blocked"):
        return JSONResponse(
            status_code=403,
            content={
                "success": False,
                "channel": "email",
                "error": result["message"],
            },
        )
    if result["failed"]:
        failure = next(
            item["message"]
            for item in result["results"]
            if item["status"] == "FAILED"
        )
        return JSONResponse(
            status_code=502,
            content={
                "success": False,
                "channel": "email",
                "error": failure,
            },
        )
    if not result["attempted"]:
        missing = manager.email_configuration_missing()
        error = (
            f"Email notification configuration incomplete. Missing: {', '.join(missing)}"
            if missing
            else "No email recipients are configured."
        )
        return JSONResponse(
            status_code=503,
            content={"success": False, "channel": "email", "error": error},
        )
    return {"success": True, **result}


@app.post("/api/notifications/test/sms")
async def test_sms_notification(
    staff: dict = Depends(require_admin),
) -> dict[str, Any]:
    manager = get_notification_manager()
    result = await run_in_threadpool(manager.send_test, "sms")
    if result.get("blocked"):
        return JSONResponse(
            status_code=403,
            content={
                "success": False,
                "channel": "sms",
                "error": result["message"],
            },
        )
    return result


@app.post("/api/notifications/test/push")
async def test_push_notification(
    staff: dict = Depends(require_admin),
) -> dict[str, Any]:
    manager = get_notification_manager()
    result = await run_in_threadpool(manager.send_test, "push")
    if result.get("blocked"):
        return JSONResponse(
            status_code=403,
            content={
                "success": False,
                "channel": "push",
                "error": result["message"],
            },
        )
    return result


@app.post("/api/admin/test-alerts/{event_type}")
async def test_alert(
    event_type: str,
    staff: dict = Depends(require_admin),
) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    if event_type == "CAMERA_OFFLINE":
        alert = get_alert_manager().create_system_alert(
            "CAMERA_OFFLINE",
            metadata={"test": True, "source": "demo"},
            is_test=True,
        )
    else:
        source_types = {
            "MEDIUM_RISK": "PRE_FALL",
            "HIGH_RISK": "HIGH_RISK",
            "FALL_CONFIRMED": "FALL_DETECTED",
            "RECOVERY": "RECOVERY",
        }
        source_type = source_types.get(event_type)
        if source_type is None:
            raise HTTPException(status_code=422, detail="Unsupported test alert type.")
        alert = get_alert_manager().create_from_event(
            {
                "event_id": f"test-{uuid4()}",
                "event_type": source_type,
                "timestamp": now,
                "patient_id": "DEMO",
                "person_id": 2,
                "confidence": 1.0,
                "risk_score": 0.95 if source_type == "FALL_DETECTED" else 0.75,
                "room_id": "DEMO-ROOM",
                "zone": "demo_zone",
                "is_test": True,
            }
        )
    if alert is None:
        raise HTTPException(status_code=409, detail="Test alert could not be created.")
    await _publish_alert(alert)
    return {"test": True, "alert": alert}


@app.post("/api/admin/test-escalation")
async def test_escalation(
    staff: dict = Depends(require_admin),
) -> dict[str, Any]:
    test_response = await test_alert("FALL_CONFIRMED", staff)
    alert = test_response["alert"]
    for level in (2, 3):
        alert, changed = set_alert_escalation_level(
            alert["alert_id"],
            level,
            staff["staff_id"],
        )
        if changed:
            await _broadcast({"type": "alert_escalated", "alert": alert})
    return {"test": True, "alert": alert}


def _person_from_request(item, frame_number: int, timestamp: float) -> PersonPose:
    import numpy as np

    kxy = np.asarray(item.keypoints_normalized, dtype=np.float32)
    if kxy.shape != (17, 2):
        raise HTTPException(status_code=400, detail="keypoints_normalized must be 17x2")
    conf = (
        np.ones(17, dtype=np.float32)
        if item.keypoint_confidence is None
        else np.asarray(item.keypoint_confidence, dtype=np.float32)
    )
    if conf.shape != (17,):
        raise HTTPException(status_code=400, detail="keypoint_confidence must have length 17")
    if item.bbox and len(item.bbox) == 4:
        x1, y1, x2, y2 = item.bbox
    else:
        x1, y1, x2, y2 = 0.0, 0.0, 1.0, 1.0
    return PersonPose(
        person_id=item.person_id,
        bounding_box=BoundingBox(x1, y1, x2, y2, item.detection_confidence),
        keypoints=kxy,
        keypoint_confidence=conf,
        keypoints_normalized=kxy,
        frame_number=frame_number,
        timestamp=timestamp,
        detection_confidence=item.detection_confidence,
    )


# @app.post("/predict", response_model=PredictResponse)
# @app.post("/predict/frame", response_model=PredictResponse)
# def predict_frame(body: FramePredictRequest) -> PredictResponse:
#     if not body.persons:
#         raise HTTPException(status_code=400, detail="No persons provided")
#     persons = [
#         _person_from_request(p, body.frame_number, body.timestamp) for p in body.persons
#     ]
#     pose = FramePoseResult(
#         frame_number=body.frame_number,
#         timestamp=body.timestamp,
#         persons=persons,
#     )
#     mon = get_monitor()
#     if body.patient_id:
#         mon.patient_id = body.patient_id
#     if body.room_id:
#         mon.room_id = body.room_id
#     result = mon.process_pose_frame(pose)
#     _broadcast({"type": "update", "result": result})
#     return PredictResponse(ok=True, result=result)

@app.post("/predict", response_model=PredictResponse)
@app.post("/predict/frame", response_model=PredictResponse)
async def predict_frame(body: FramePredictRequest) -> PredictResponse:
    person_ids = [person.person_id for person in body.persons]
    if len(person_ids) != len(set(person_ids)):
        raise HTTPException(
            status_code=422,
            detail="Each person in a frame must have a unique tracking ID.",
        )

    persons = [
        _person_from_request(p, body.frame_number, body.timestamp)
        for p in body.persons
    ]

    pose = FramePoseResult(
        frame_number=body.frame_number,
        timestamp=body.timestamp,
        persons=persons,
    )

    mon = get_monitor()

    if body.patient_id:
        mon.patient_id = body.patient_id
    if body.room_id:
        mon.room_id = body.room_id

    result = await run_in_threadpool(mon.process_pose_frame, pose)

    await _publish_result(result)

    return PredictResponse(ok=True, result=result)
# def _broadcast(payload: dict[str, Any]) -> None:
#     if not _ws_clients:
#         return
#     try:
#         loop = asyncio.get_running_loop()
#     except RuntimeError:
#         return
#     for ws in list(_ws_clients):
#         loop.create_task(_safe_send(ws, payload))

async def _broadcast(payload: dict[str, Any]) -> None:
    for ws in list(_ws_clients):
        try:
            await ws.send_json(payload)
        except Exception:
            if ws in _ws_clients:
                _ws_clients.remove(ws)


async def _publish_result(result: dict[str, Any]) -> None:
    _record_inference_health(result)
    alerts = get_alert_manager().handle_events(result.get("events") or [])
    for alert in alerts:
        await _publish_alert(alert)
    await _broadcast({"type": "update", "result": result})


async def _publish_alert(alert: dict[str, Any]) -> None:
    manager = _notification_manager
    if _escalation_scheduler is not None and not alert.get("is_test"):
        try:
            _escalation_scheduler.schedule_alert(alert)
        except sqlite3.Error:
            logger.exception("Could not schedule alert escalation.")
    if manager is not None and not alert.get("is_test"):
        manager.enqueue_alert(alert)
    await _broadcast({"type": "alert_created", "alert": alert})


async def _publish_system_alert(alert: dict[str, Any] | None) -> None:
    if alert is not None:
        await _publish_alert(alert)


def _schedule_system_alert(
    loop: asyncio.AbstractEventLoop,
    event_type: str,
    metadata: dict[str, Any],
) -> None:
    alert = get_alert_manager().create_system_alert(event_type, metadata=metadata)
    if alert is not None:
        asyncio.run_coroutine_threadsafe(_publish_system_alert(alert), loop)

async def _safe_send(ws: WebSocket, payload: dict[str, Any]) -> None:
    try:
        await ws.send_json(payload)
    except Exception:
        if ws in _ws_clients:
            _ws_clients.remove(ws)

def _camera_worker(
    source: int,
    stop_event: threading.Event,
    loop: asyncio.AbstractEventLoop,
) -> None:
    global _camera_status

    try:
        detector = _detector
        monitor = get_monitor()

        if detector is None:
            raise RuntimeError("YOLO detector is not initialized")

        first_frame = True
        for frame, pose in detector.process_webcam(
            source=source,
            display=False,
        ):
            if stop_event.is_set():
                break

            _camera_status["last_frame_at"] = datetime.now(timezone.utc).isoformat()
            _camera_status["frames_processed"] = pose.frame_number + 1
            if first_frame:
                first_frame = False
                resolved, recovered = get_alert_manager().recover_camera(
                    metadata={"source": source},
                )
                _camera_status["offline_alert_active"] = False
                _camera_status["last_error"] = None
                for alert in resolved:
                    asyncio.run_coroutine_threadsafe(
                        _broadcast({"type": "alert_resolved", "alert": alert}),
                        loop,
                    )
                if recovered is not None:
                    asyncio.run_coroutine_threadsafe(
                        _publish_system_alert(recovered),
                        loop,
                    )

            result = monitor.process_pose_frame(
                pose,
                frame_shape=frame.shape,
            )

            try:
                asyncio.run_coroutine_threadsafe(
                    _publish_result(result),
                    loop,
                )
            except RuntimeError:
                logger.exception("Could not send camera update")

    except Exception as exc:
        logger.exception("Camera worker failed")
        _camera_status["last_error"] = str(exc)
        if not stop_event.is_set():
            _camera_status["offline_alert_active"] = True
            _schedule_system_alert(
                loop,
                "CAMERA_OFFLINE",
                {"source": source, "message": str(exc)},
            )
            _schedule_system_alert(
                loop,
                "SYSTEM_HEALTH_WARNING",
                {"component": "camera", "message": str(exc)},
            )

    finally:
        if not stop_event.is_set() and _camera_status.get("last_error") is None:
            _camera_status["last_error"] = "Camera stream ended unexpectedly."
            _camera_status["offline_alert_active"] = True
            _schedule_system_alert(
                loop,
                "CAMERA_OFFLINE",
                {"source": source, "message": _camera_status["last_error"]},
            )
        _camera_status["running"] = False


def _initialize_detector() -> None:
    global _detector

    if _detector is None:
        _detector = PoseDetector.from_config(load_config())

    _detector.load_model()


@app.post("/camera/start")
async def start_camera(
    source: int = 0,
    patient_id: str = "Patient 01",
    room_id: str = "ICU-101",
    staff: dict = Depends(require_staff),
) -> dict[str, Any]:
    global _camera_thread, _camera_stop_event, _camera_status

    if _camera_thread is not None and _camera_thread.is_alive():
        return {"ok": True, "message": "Camera is already running"}

    try:
        await run_in_threadpool(_initialize_detector)
    except Exception as exc:
        await _publish_system_alert(
            get_alert_manager().create_system_alert(
                "CAMERA_OFFLINE",
                metadata={"source": source, "message": str(exc)},
            )
        )
        await _publish_system_alert(
            get_alert_manager().create_system_alert(
                "SYSTEM_HEALTH_WARNING",
                metadata={"component": "camera", "message": str(exc)},
            )
        )
        raise HTTPException(
            status_code=500,
            detail=f"Could not initialize YOLO: {exc}",
        ) from exc

    monitor = get_monitor()
    monitor.patient_id = patient_id
    monitor.room_id = room_id

    _camera_stop_event = threading.Event()
    loop = asyncio.get_running_loop()

    _camera_status = {
        "running": True,
        "frames_processed": 0,
        "last_error": None,
        "last_frame_at": None,
        "offline_alert_active": False,
        "source": source,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "started_monotonic": time.monotonic(),
    }

    _camera_thread = threading.Thread(
        target=_camera_worker,
        args=(source, _camera_stop_event, loop),
        daemon=True,
    )
    _camera_thread.start()

    return {"ok": True, "message": "Camera starting"}


@app.post("/camera/stop")
async def stop_camera(staff: dict = Depends(require_staff)) -> dict[str, Any]:
    global _camera_status

    if _camera_stop_event is not None:
        _camera_stop_event.set()

    if _camera_thread is not None and _camera_thread.is_alive():
        await run_in_threadpool(_camera_thread.join, 5)

    return {"ok": True, "camera": _camera_status}


@app.get("/camera/status")
def camera_status(staff: dict = Depends(require_staff)) -> dict[str, Any]:
    return _camera_status
def _process_video_request(body: VideoPredictRequest) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    path = resolve_path(body.video_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Video not found: {path}")

    global _detector
    cfg = load_config()
    if _detector is None:
        try:
            _detector = PoseDetector.from_config(cfg)
            _detector.load_model()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"YOLO Pose failed: {exc}") from exc

    mon = FrameMonitor(
        cfg,
        patient_id=body.patient_id,
        room_id=body.room_id,
    )
    last: dict[str, Any] | None = None
    new_alerts: list[dict[str, Any]] = []
    n = 0
    try:
        for frame, pose in _detector.process_video(
            path,
            max_frames=body.max_frames,
            frame_skip=body.frame_skip,
            display=False,
        ):
            last = mon.process_pose_frame(pose, frame_shape=frame.shape)
            new_alerts.extend(
                get_alert_manager().handle_events(last.get("events") or [])
            )
            n += 1
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return (
        {
            "frames_processed": n,
            "last": last,
            "events": mon.events.all(),
            "lstm_available": mon.lstm.available,
        },
        new_alerts,
    )


@app.post("/predict/video", response_model=PredictResponse)
async def predict_video(
    body: VideoPredictRequest,
    staff: dict = Depends(require_staff),
) -> PredictResponse:
    result, alerts = await run_in_threadpool(_process_video_request, body)
    for alert in alerts:
        await _publish_alert(alert)
    if result["last"] is not None:
        _record_inference_health(result["last"])
        await _broadcast({"type": "update", "result": result["last"]})
    return PredictResponse(ok=True, result=result)


@app.websocket("/ws/monitor")
async def ws_monitor(ws: WebSocket) -> None:
    token = ws.query_params.get("token")
    if not token:
        await ws.close(code=4401, reason="Authentication required")
        return
    try:
        get_staff_from_token(token)
    except HTTPException:
        await ws.close(code=4401, reason="Invalid or expired access token")
        return

    await ws.accept()
    _ws_clients.append(ws)
    try:
        mon = get_monitor()
        await ws.send_json(
            {
                "type": "snapshot",
                "result": mon.last_status,
                "risk": None if mon.last_risk is None else mon.last_risk.to_dict(),
                "events": mon.events.latest(10),
                "alerts": list_alerts(active_only=True),
            }
        )
        while True:
            await ws.receive_text()
            await ws.send_json(
                {
                    "type": "snapshot",
                    "result": mon.last_status,
                    "risk": None if mon.last_risk is None else mon.last_risk.to_dict(),
                    "events": mon.events.latest(10),
                    "alerts": list_alerts(active_only=True),
                }
            )
    except WebSocketDisconnect:
        if ws in _ws_clients:
            _ws_clients.remove(ws)
