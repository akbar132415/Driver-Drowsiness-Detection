import json
import os
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any


class DispatcherNotifier:
    """Stores alerts locally and optionally forwards them to a dispatcher webhook."""

    def __init__(self, alert_log_path: Path):
        self.alert_log_path = alert_log_path
        self.alert_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.webhook_url = os.getenv("DISPATCH_WEBHOOK_URL")

    def send(self, payload: dict[str, Any]) -> None:
        enriched = {
            "sent_at": datetime.now().isoformat(timespec="seconds"),
            **payload,
        }
        with self.alert_log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(enriched) + "\n")

        if not self.webhook_url:
            return

        data = json.dumps(enriched).encode("utf-8")
        request = urllib.request.Request(
            self.webhook_url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(request, timeout=2).close()
        except Exception:
            # Local logging is the source of truth for the prototype.
            pass
