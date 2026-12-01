"""Persistent timer worker for automatic alert escalation."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable

from backend.database import (
    cancel_pending_alert_escalations,
    execute_alert_escalation,
    fail_alert_escalation,
    get_due_alert_escalations,
    schedule_alert_escalation,
)

logger = logging.getLogger("backend.escalations")


class EscalationScheduler:
    def __init__(
        self,
        notification_manager: Any,
        broadcast: Callable[[dict[str, Any]], Awaitable[None]],
        get_settings: Callable[[], dict[str, Any]],
    ) -> None:
        self.notification_manager = notification_manager
        self.broadcast = broadcast
        self.get_settings = get_settings

    def schedule_alert(self, alert: dict[str, Any]) -> bool:
        settings = self.get_settings()
        if (
            not settings.get("escalation_enabled")
            or alert.get("is_test")
            or alert.get("event_type") not in {"FALL_CONFIRMED", "HIGH_RISK"}
        ):
            return False
        seconds = max(1, int(settings["escalation_level_2_seconds"]))
        created_at = datetime.fromisoformat(
            alert.get("created_at") or datetime.now(timezone.utc).isoformat()
        )
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        scheduled_at = (created_at + timedelta(seconds=seconds)).isoformat()
        return schedule_alert_escalation(alert["alert_id"], 2, scheduled_at)

    async def run(self) -> None:
        while True:
            now = datetime.now(timezone.utc).isoformat()
            due = get_due_alert_escalations(now)
            for item in due:
                await self._execute(item)
            await asyncio.sleep(0.5)

    async def _execute(self, item: dict[str, Any]) -> None:
        settings = self.get_settings()
        alert_id = item["alert_id"]
        level = int(item["level"])
        if not settings.get("escalation_enabled"):
            cancel_pending_alert_escalations(alert_id)
            return
        try:
            alert = execute_alert_escalation(
                alert_id,
                level,
                now=datetime.now(timezone.utc).isoformat(),
                level_3_delay_seconds=max(
                    1,
                    int(settings["escalation_level_3_seconds"]),
                ),
            )
            if alert is None:
                return
            await self.broadcast({"type": "alert_escalated", "alert": alert})
            self.notification_manager.enqueue_escalation(alert, level)
        except Exception as exc:
            fail_alert_escalation(
                alert_id,
                level,
                f"Escalation worker failed ({type(exc).__name__}).",
            )
            logger.error(
                "Escalation processing failed alert_id=%s level=%s error_type=%s",
                alert_id,
                level,
                type(exc).__name__,
            )
