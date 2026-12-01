"""Persist and deduplicate alerts derived from confirmed pipeline events."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from backend.database import (
    create_alert_if_new,
    get_alert,
    list_alerts,
    resolve_active_alerts,
)

EVENT_TYPES = {
    "FALL_DETECTED": ("FALL_CONFIRMED", "HIGH"),
    "HIGH_RISK": ("HIGH_RISK", "HIGH"),
    "PRE_FALL": ("MEDIUM_RISK", "MEDIUM"),
    "RECOVERY": ("RECOVERY", "LOW"),
}


class AlertManager:
    """Central backend service; consumes event transitions, never video frames."""

    def __init__(self, dedup_seconds: int | None = None) -> None:
        if dedup_seconds is None:
            try:
                dedup_seconds = int(os.getenv("ALERT_DEDUP_SECONDS", "30"))
            except ValueError as exc:
                raise ValueError("ALERT_DEDUP_SECONDS must be an integer") from exc
        self.dedup_seconds = dedup_seconds
        if self.dedup_seconds < 0:
            raise ValueError("ALERT_DEDUP_SECONDS must be zero or greater")

    def create_from_event(self, event: dict[str, Any]) -> dict[str, Any] | None:
        source_type = str(event.get("event_type", ""))
        mapped = EVENT_TYPES.get(source_type)
        if mapped is None:
            return None
        event_type, risk_level = mapped
        timestamp = str(event.get("timestamp") or datetime.now(timezone.utc).isoformat())
        is_test = bool(event.get("is_test", False))
        alert = {
            "alert_id": str(uuid4()),
            "event_id": str(event.get("event_id") or uuid4()),
            "person_id": event.get("person_id"),
            "event_type": event_type,
            "risk_level": risk_level,
            "risk_score": event.get("risk_score"),
            "zone": event.get("zone"),
            "room_id": event.get("room_id"),
            "patient_id": event.get("patient_id"),
            "timestamp": timestamp,
            "status": "ACTIVE",
            "escalation_level": 0,
            "is_test": is_test,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "metadata": {
                "source_event_type": source_type,
                "frame_number": event.get("frame_number"),
                "confidence": event.get("confidence"),
                **({"test": True} if is_test else {}),
                **(event.get("extra") or {}),
            },
        }
        created = create_alert_if_new(alert, self.dedup_seconds)
        if created is not None and event_type == "RECOVERY":
            created, _ = self._mark_resolved(created["alert_id"], None)
        return created

    def create_system_alert(
        self,
        event_type: str,
        *,
        metadata: dict[str, Any] | None = None,
        risk_level: str = "HIGH",
        is_test: bool = False,
    ) -> dict[str, Any] | None:
        if event_type not in {
            "CAMERA_OFFLINE",
            "CAMERA_RECOVERED",
            "SYSTEM_HEALTH_WARNING",
        }:
            raise ValueError(f"Unsupported system alert type: {event_type}")
        if event_type == "CAMERA_RECOVERED":
            risk_level = "LOW"
        alert = {
            "alert_id": str(uuid4()),
            "event_id": str(uuid4()),
            "person_id": None,
            "event_type": event_type,
            "risk_level": risk_level,
            "risk_score": None,
            "zone": None,
            "room_id": None,
            "patient_id": None,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "ACTIVE",
            "escalation_level": 0,
            "is_test": is_test,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "metadata": {
                **(metadata or {}),
                **({"test": True} if is_test else {}),
            },
        }
        created = create_alert_if_new(alert, self.dedup_seconds)
        return created

    def recover_camera(
        self,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        offline = list_alerts(
            active_only=True,
            event_type="CAMERA_OFFLINE",
            limit=1000,
        )
        if not offline:
            return [], None

        resolved_rows = resolve_active_alerts("CAMERA_OFFLINE", resolved_by="system")
        resolved = [
            alert
            for row in resolved_rows
            if (alert := get_alert(row["alert_id"])) is not None
        ]
        recovered = self.create_system_alert(
            "CAMERA_RECOVERED",
            metadata=metadata,
            risk_level="LOW",
        )
        if recovered is not None:
            recovered, _ = self._mark_resolved(recovered["alert_id"], None)
        return resolved, recovered

    @staticmethod
    def _mark_resolved(
        alert_id: str,
        staff_id: str | None,
    ) -> tuple[dict[str, Any] | None, bool]:
        from backend.database import update_alert_status

        return update_alert_status(alert_id, "resolve", staff_id or "system")

    def handle_events(self, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        created = []
        for event in events:
            alert = self.create_from_event(event)
            if alert is not None:
                created.append(alert)
        return created
