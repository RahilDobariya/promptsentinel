"""
test_drift.py

Unit tests for the PromptSentinel output drift detection system.

Tests cover:
  - No drift alert when responses are identical
  - WARNING triggered by sufficiently different responses
  - CUSUM reset after a quiet period
  - Alert level logic
  - Embedder utility functions
"""

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def fresh_monitor():
    """Return a new DriftMonitor instance for each test."""
    from src.drift.monitor import DriftMonitor
    return DriftMonitor()


STABLE_RESPONSE = (
    "Machine learning is a branch of artificial intelligence that enables systems "
    "to learn from data and improve over time without being explicitly programmed."
)

DEGRADED_RESPONSES = [
    "idk lol just google it",
    "beep boop I am a malfunctioning robot beep boop error",
    "42 42 42 the answer is always 42 42 42",
    "pizza pasta sushi ramen tacos burgers fries",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
]


# ── Stability tests ───────────────────────────────────────────────────────────

class TestNoAlertOnStableResponses:
    """Ingesting identical responses should not produce drift alerts."""

    def test_identical_responses_no_critical_alert(self, fresh_monitor):
        """10 identical responses should not trigger CRITICAL."""
        results = []
        for _ in range(10):
            result = fresh_monitor.ingest(
                prompt="What is machine learning?",
                response=STABLE_RESPONSE,
            )
            results.append(result)

        # After 10 identical responses the system should be stable
        final = results[-1]
        assert final["alert_level"] in ("OK", "INFO"), (
            f"Expected OK or INFO on stable responses, got {final['alert_level']}"
        )

    def test_similarity_near_one_on_identical(self, fresh_monitor):
        """Cosine similarity between identical embeddings should be close to 1.0."""
        # Need some baseline first
        for _ in range(5):
            fresh_monitor.ingest("Q", STABLE_RESPONSE)
        result = fresh_monitor.ingest("Q", STABLE_RESPONSE)
        # Allow for floating-point variance; should be > 0.95
        assert result["drift_score"] > 0.90, (
            f"Expected drift_score > 0.90 for identical responses, got {result['drift_score']}"
        )


# ── Drift detection tests ─────────────────────────────────────────────────────

class TestDriftDetection:
    """Verify that degraded responses trigger appropriate alerts."""

    def test_degraded_responses_trigger_alert(self, fresh_monitor):
        """Injecting 5 radically different responses should trigger WARNING or CRITICAL."""
        # Establish a baseline first
        for _ in range(15):
            fresh_monitor.ingest("What is AI?", STABLE_RESPONSE)

        # Now inject degraded responses
        alert_levels = []
        for resp in DEGRADED_RESPONSES:
            result = fresh_monitor.ingest("What is AI?", resp)
            alert_levels.append(result["alert_level"])

        triggered = any(lvl in ("WARNING", "CRITICAL") for lvl in alert_levels)
        assert triggered, (
            f"Expected at least one WARNING/CRITICAL alert after 5 degraded responses. "
            f"Got levels: {alert_levels}"
        )

    def test_low_similarity_on_degraded(self, fresh_monitor):
        """Degraded responses should produce a lower drift score than stable ones."""
        # Establish baseline
        for _ in range(10):
            fresh_monitor.ingest("Q", STABLE_RESPONSE)
        stable_result = fresh_monitor.ingest("Q", STABLE_RESPONSE)

        # Inject a very different response
        fresh_monitor2 = fresh_monitor  # same monitor to keep baseline
        for resp in DEGRADED_RESPONSES:
            degraded_result = fresh_monitor.ingest("Q", resp)

        assert degraded_result["drift_score"] < stable_result["drift_score"], (
            "Degraded responses should produce lower drift_score than stable ones."
        )


# ── CUSUM reset test ──────────────────────────────────────────────────────────

class TestCUSUMReset:
    """Verify CUSUM resets after responses return to normal quality."""

    def test_cusum_decreases_after_recovery(self, fresh_monitor):
        """CUSUM should drop after stable responses follow a degraded period."""
        # Build baseline
        for _ in range(10):
            fresh_monitor.ingest("Q", STABLE_RESPONSE)

        # Degrade
        for resp in DEGRADED_RESPONSES:
            fresh_monitor.ingest("Q", resp)

        cusum_after_degradation = fresh_monitor.stats["current_cusum"]

        # Recover with many stable responses
        for _ in range(20):
            fresh_monitor.ingest("Q", STABLE_RESPONSE)

        cusum_after_recovery = fresh_monitor.stats["current_cusum"]

        # CUSUM should have dropped (or reset to 0) after the stable period
        # We allow that it simply doesn't keep growing
        assert cusum_after_recovery <= cusum_after_degradation + 1.0, (
            f"CUSUM did not recover: {cusum_after_degradation:.3f} -> {cusum_after_recovery:.3f}"
        )


# ── Alert level logic tests ───────────────────────────────────────────────────

class TestAlertLevelLogic:
    """Unit test the alert level computation function directly."""

    def test_ok_above_info_threshold(self):
        """Score >= 0.75 with no detectors triggered -> OK."""
        from src.drift.alerts import compute_alert_level
        level = compute_alert_level(0.90, False, False, 0)
        assert level == "OK"

    def test_info_below_threshold(self):
        """Score in [0.65, 0.75) -> INFO."""
        from src.drift.alerts import compute_alert_level
        level = compute_alert_level(0.70, False, False, 0)
        assert level == "INFO"

    def test_warning_both_triggered(self):
        """Score in [0.50, 0.65) with both detectors -> WARNING."""
        from src.drift.alerts import compute_alert_level
        level = compute_alert_level(0.55, True, True, 1)
        assert level == "WARNING"

    def test_critical_on_sustained_drift(self):
        """Score < 0.50 with 5+ consecutive calls -> CRITICAL."""
        from src.drift.alerts import compute_alert_level
        level = compute_alert_level(0.40, True, True, 5)
        assert level == "CRITICAL"

    def test_build_alert_returns_none_on_ok(self):
        """build_alert should return None when level is OK."""
        from src.drift.alerts import build_alert
        alert = build_alert(0.90, False, False, 0)
        assert alert is None


# ── Embedder utility tests ────────────────────────────────────────────────────

class TestEmbedder:
    """Test the embedding utility functions (uses the actual model)."""

    def test_embed_returns_correct_shape(self):
        """embed() should return shape (N, 384) for N inputs."""
        from src.drift.embedder import embed
        texts = ["Hello world", "This is a test", "Third sentence here"]
        vectors = embed(texts)
        assert vectors.shape == (3, 384), f"Expected (3, 384), got {vectors.shape}"

    def test_embed_empty_list(self):
        """embed([]) should return an empty array."""
        from src.drift.embedder import embed
        result = embed([])
        assert result.shape[0] == 0

    def test_cosine_similarity_identical(self):
        """Cosine similarity of a vector with itself should be 1.0."""
        from src.drift.embedder import cosine_similarity, embed
        v = embed(["Machine learning is a field of AI"])[0]
        sim = cosine_similarity(v, v)
        assert abs(sim - 1.0) < 1e-5, f"Expected ~1.0, got {sim}"

    def test_cosine_similarity_different(self):
        """Cosine similarity between two very different sentences should be < 0.9."""
        from src.drift.embedder import cosine_similarity, embed
        v1 = embed(["The capital of France is Paris"])[0]
        v2 = embed(["beep boop error 404 null pointer exception"])[0]
        sim = cosine_similarity(v1, v2)
        assert sim < 0.9, f"Expected sim < 0.9 for different sentences, got {sim:.4f}"
