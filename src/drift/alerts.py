# alerts.py
# figures out what alert level to assign based on the drift scores
# I went with 4 levels: OK, INFO, WARNING, CRITICAL
# took a while to tune these thresholds so they don't fire too much on normal variation

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional


# thresholds - I tuned these by looking at what values come out for normal vs degraded responses
INFO_UPPER = 0.75        # above this = OK
INFO_LOWER = 0.65        # between 0.65 and 0.75 = INFO
WARNING_LOWER = 0.50     # below 0.65 = WARNING (if detectors also fired)
CRITICAL_CONSECUTIVE = 5 # how many bad responses in a row before CRITICAL

LEVEL_OK = "OK"
LEVEL_INFO = "INFO"
LEVEL_WARNING = "WARNING"
LEVEL_CRITICAL = "CRITICAL"


@dataclass
class DriftAlert:
    # stores info about a single drift event
    # using dataclass because it's cleaner than a regular dict

    level: str
    score: float
    ewma_triggered: bool
    cusum_triggered: bool
    consecutive: int
    session_id: str = "default"
    model_id: str = "unknown"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    message: str = ""

    def to_dict(self):
        return {
            "level": self.level,
            "score": round(self.score, 4),
            "ewma_triggered": self.ewma_triggered,
            "cusum_triggered": self.cusum_triggered,
            "consecutive": self.consecutive,
            "session_id": self.session_id,
            "model_id": self.model_id,
            "timestamp": self.timestamp,
            "message": self.message,
        }


def compute_alert_level(score, ewmaFired, cusumFired, consecutive_count):
    # decides the alert level based on score + which detectors fired
    # evaluates top-down, first match wins

    # worst case - been below threshold for a long time
    if score < WARNING_LOWER and consecutive_count >= CRITICAL_CONSECUTIVE:
        return LEVEL_CRITICAL

    # both detectors fired, score is pretty low
    if score < INFO_LOWER and (ewmaFired or cusumFired):
        return LEVEL_WARNING

    # slightly below baseline, worth noting but not alarming
    if score < INFO_UPPER:
        return LEVEL_INFO

    return LEVEL_OK


def build_alert(score, ewma_triggered, cusum_triggered, consecutive, session_id="default", model_id="unknown"):
    # builds a DriftAlert object if there's something worth reporting
    # returns None if everything looks OK (level == OK)

    level = compute_alert_level(score, ewma_triggered, cusum_triggered, consecutive)

    if level == LEVEL_OK:
        return None

    # write a human readable message for each level
    if level == LEVEL_INFO:
        msg = f"Similarity slightly below baseline ({score:.3f}). Monitoring."
    elif level == LEVEL_WARNING:
        msg = f"EWMA + CUSUM both triggered. Score {score:.3f} -- possible drift."
    elif level == LEVEL_CRITICAL:
        msg = f"CRITICAL: {consecutive} consecutive low-similarity responses (score {score:.3f}). Sustained output drift detected."
    else:
        msg = ""

    print(f"[alerts] {level} -- score={score:.3f} ewma={ewma_triggered} cusum={cusum_triggered} consecutive={consecutive}")

    return DriftAlert(
        level=level,
        score=score,
        ewma_triggered=ewma_triggered,
        cusum_triggered=cusum_triggered,
        consecutive=consecutive,
        session_id=session_id,
        model_id=model_id,
        message=msg,
    )
