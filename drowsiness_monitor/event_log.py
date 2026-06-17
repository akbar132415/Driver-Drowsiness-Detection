import csv
from datetime import datetime
from pathlib import Path
from typing import Iterable


FIELDNAMES = [
    "timestamp",
    "driver_id",
    "vehicle_id",
    "event_type",
    "severity",
    "risk_score",
    "ear",
    "mar",
    "head_drop",
    "details",
]


class EventLogger:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self._needs_header():
            self._archive_legacy_log()
            with self.path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
                writer.writeheader()

    def _needs_header(self) -> bool:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return True
        with self.path.open("r", encoding="utf-8") as file:
            first_line = file.readline().strip()
        return first_line != ",".join(FIELDNAMES)

    def _archive_legacy_log(self) -> None:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return
        backup = self.path.with_suffix(".legacy.csv")
        counter = 1
        while backup.exists():
            backup = self.path.with_suffix(f".legacy-{counter}.csv")
            counter += 1
        self.path.rename(backup)

    def append(
        self,
        driver_id: str,
        vehicle_id: str,
        event_type: str,
        severity: str,
        risk_score: float,
        ear: float,
        mar: float,
        head_drop: float,
        details: Iterable[str],
    ) -> None:
        with self.path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
            writer.writerow(
                {
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "driver_id": driver_id,
                    "vehicle_id": vehicle_id,
                    "event_type": event_type,
                    "severity": severity,
                    "risk_score": round(risk_score, 1),
                    "ear": round(ear, 3),
                    "mar": round(mar, 3),
                    "head_drop": round(head_drop, 3),
                    "details": "; ".join(details),
                }
            )
