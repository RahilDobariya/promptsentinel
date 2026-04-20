# monitor.py
# the main drift detection class - tracks response quality over time
# I implemented 3 different detectors because one alone wasn't reliable enough:
#   EWMA   - catches sudden single-response drops
#   CUSUM  - catches slow gradual drift over many responses
#   Z-score - catches statistically unusual drops compared to recent history

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Deque, List, Optional

import numpy as np

from src.drift.embedder import embed, mean_cosine_to_baseline
from src.drift.alerts import build_alert, DriftAlert


# EWMA settings - alpha controls how reactive it is, 0.3 felt right after testing
BASELINE_WINDOW = 50
EWMA_ALPHA = 0.3
EWMA_THRESHOLD = 0.75    # below this the EWMA alert fires

# CUSUM settings - k is the slack, h is when we actually trigger
# took some trial and error to tune these
CUSUM_K = 0.5
CUSUM_H = 5.0

MAX_STORED_EVENTS = 500  # don't want the deque growing forever

# Z-score settings
Z_MIN_WINDOW = 10   # need at least 10 samples before z-score means anything
Z_THRESHOLD = -2.0  # 2 standard deviations below mean = suspicious


@dataclass
class DriftEvent:
    # one record per ingest() call
    # I put everything in here so it's easy to log to SQLite later

    prompt: str
    response: str
    similarity: float
    ewma: float
    cusum: float
    zscore: float
    ewma_alert: bool
    cusum_alert: bool
    zscore_alert: bool
    alert_level: str
    session_id: str = "default"
    model_id: str = "unknown"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            "prompt": self.prompt[:120],
            "response": self.response[:120],
            "similarity": round(self.similarity, 4),
            "ewma": round(self.ewma, 4),
            "cusum": round(self.cusum, 4),
            "zscore": round(self.zscore, 4),
            "ewma_alert": self.ewma_alert,
            "cusum_alert": self.cusum_alert,
            "zscore_alert": self.zscore_alert,
            "alert_level": self.alert_level,
            "session_id": self.session_id,
            "model_id": self.model_id,
            "timestamp": self.timestamp,
        }


class DriftMonitor:
    # stateful drift detector - keeps track of EWMA, CUSUM, z-score across calls
    # each session should have its own instance ideally, but for now we share one

    def __init__(self, baseline_window=BASELINE_WINDOW, ewma_alpha=EWMA_ALPHA,
                 ewma_threshold=EWMA_THRESHOLD, cusum_k=CUSUM_K, cusum_h=CUSUM_H):

        self._baseline_window = baseline_window
        self._ewma_alpha = ewma_alpha
        self._ewma_threshold = ewma_threshold
        self._cusum_k = cusum_k
        self._cusum_h = cusum_h

        # rolling window of past response embeddings - this is the "baseline"
        self._baseline = deque(maxlen=baseline_window)

        # EWMA starts at 1.0 (perfect similarity, before any data)
        self._ewma = 1.0

        # CUSUM state - pos tracks downward drift
        self._cusum_pos = 0.0
        self._cusum_neg = 0.0   # not really used but keeping it for completeness

        # rolling window of raw scores for z-score calculation
        self._score_window = deque(maxlen=baseline_window)

        # how many times in a row we've been below threshold
        self._consecutive = 0

        self.events = deque(maxlen=MAX_STORED_EVENTS)

    def update_ewma(self, score):
        # exponential weighted moving average
        # higher alpha = more weight on recent values = more reactive
        self._ewma = self._ewma_alpha * score + (1 - self._ewma_alpha) * self._ewma
        return self._ewma

    def update_cusum(self, score):
        # CUSUM for detecting downward drift
        # accumulates when score drops below (1.0 - k), resets when it recovers
        deviation = (1.0 - self._cusum_k) - score
        self._cusum_pos = max(0.0, self._cusum_pos + deviation)
        return self._cusum_pos

    def calc_zscore(self, score):
        # z-score tells us how many standard deviations below the mean this score is
        # need at least Z_MIN_WINDOW samples or the mean/std aren't meaningful
        if len(self._score_window) < Z_MIN_WINDOW:
            return 0.0, False

        mu = float(np.mean(self._score_window))
        sigma = float(np.std(self._score_window)) + 1e-8   # add tiny value to avoid div by zero
        z = (score - mu) / sigma

        triggered = bool(z < Z_THRESHOLD)
        return round(z, 4), triggered

    def reset_cusum(self):
        self._cusum_pos = 0.0
        self._cusum_neg = 0.0

    def ingest(self, prompt, response, metadata=None, session_id="default", model_id="unknown"):
        # main entry point - call this for each LLM response you want to monitor
        # returns a dict with all the drift metrics

        if metadata is None:
            metadata = {}

        # embed the response and compare to our rolling baseline
        responseEmb = embed([response])[0]

        if self._baseline:
            baselineArr = np.array(list(self._baseline))
        else:
            baselineArr = np.empty((0, responseEmb.shape[0]))

        similarity = mean_cosine_to_baseline(responseEmb, baselineArr)
        print(f"[monitor] similarity={similarity:.4f} session={session_id}")

        # run all three detectors
        ewma = self.update_ewma(similarity)
        cusum = self.update_cusum(similarity)
        zscore, zscore_alert = self.calc_zscore(similarity)

        ewma_alert = ewma < self._ewma_threshold
        cusum_alert = cusum > self._cusum_h

        # add to rolling score window before computing z-score next time
        self._score_window.append(similarity)

        # track consecutive below-threshold calls
        if similarity < self._ewma_threshold:
            self._consecutive += 1
        else:
            self._consecutive = 0
            if cusum < 1.0:
                self.reset_cusum()

        from src.drift.alerts import compute_alert_level, build_alert
        alertLevel = compute_alert_level(
            similarity,
            ewma_alert or zscore_alert,   # z-score alert also counts as ewma for level calc
            cusum_alert,
            self._consecutive
        )

        alertObj = build_alert(
            score=similarity,
            ewma_triggered=ewma_alert or zscore_alert,
            cusum_triggered=cusum_alert,
            consecutive=self._consecutive,
            session_id=session_id,
            model_id=model_id,
        )

        event = DriftEvent(
            prompt=prompt,
            response=response,
            similarity=similarity,
            ewma=ewma,
            cusum=cusum,
            zscore=zscore,
            ewma_alert=ewma_alert,
            cusum_alert=cusum_alert,
            zscore_alert=zscore_alert,
            alert_level=alertLevel,
            session_id=session_id,
            model_id=model_id,
            metadata=metadata,
        )
        self.events.append(event)

        # add embedding to baseline for future comparisons
        self._baseline.append(responseEmb)

        if alertObj is not None:
            triggeredEvents = [alertObj.to_dict()]
        else:
            triggeredEvents = []

        return {
            "drift_score": round(similarity, 4),
            "ewma": round(ewma, 4),
            "cusum": round(cusum, 4),
            "zscore": round(zscore, 4),
            "ewma_alert": ewma_alert,
            "cusum_alert": cusum_alert,
            "zscore_alert": zscore_alert,
            "alert_level": alertLevel,
            "events": triggeredEvents,
        }

    def get_history(self, n=50):
        allEvents = list(self.events)
        return [e.to_dict() for e in allEvents[-n:]]

    @property
    def stats(self):
        return {
            "total_calls": len(self.events),
            "current_ewma": round(self._ewma, 4),
            "current_cusum": round(self._cusum_pos, 4),
            "consecutive_alerts": self._consecutive,
            "baseline_size": len(self._baseline),
            "zscore_window_size": len(self._score_window),
        }


# shared singleton instance used by the API and dashboard
_monitor_instance = None


def get_monitor():
    global _monitor_instance
    if _monitor_instance is None:
        _monitor_instance = DriftMonitor()
    return _monitor_instance


def ingest(prompt, response, metadata=None):
    # convenience function so you don't have to call get_monitor().ingest() every time
    m = get_monitor()
    sid = metadata.get("session_id", "default") if metadata else "default"
    mid = metadata.get("model_id", "unknown") if metadata else "unknown"
    return m.ingest(prompt=prompt, response=response, metadata=metadata or {},
                    session_id=sid, model_id=mid)
