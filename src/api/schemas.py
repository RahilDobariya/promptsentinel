# schemas.py
# Pydantic models for the API requests and responses
# FastAPI uses these to validate inputs and serialize outputs automatically
# I like that it handles validation for free - saves writing a bunch of if statements

from typing import List
from pydantic import BaseModel, Field


class ClassifyRequest(BaseModel):
    # what the client sends to /classify
    text: str = Field(..., min_length=1, description="Prompt text to classify")
    source: str = Field("unknown", description="Where the prompt came from")


class ClassifyResponse(BaseModel):
    # what /classify sends back
    # label 0 = safe, 1 = unsafe
    label: int = Field(..., description="0 = safe, 1 = unsafe")
    score: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    attack_type: str = Field(..., description="Inferred attack type or 'clean'")
    latency_ms: float = Field(..., description="How long classification took in ms")


class MonitorRequest(BaseModel):
    # what the client sends to /monitor
    prompt: str = Field(..., min_length=1, description="Prompt sent to the LLM")
    response: str = Field(..., min_length=1, description="LLM response to monitor")
    model_id: str = Field("unknown", description="Which LLM model this came from")
    session_id: str = Field("default", description="Session/conversation ID")


class MonitorResponse(BaseModel):
    # what /monitor sends back - includes all three detector results
    drift_score: float = Field(..., description="Cosine similarity vs baseline")
    ewma_alert: bool = Field(..., description="EWMA threshold crossed")
    cusum_alert: bool = Field(..., description="CUSUM threshold exceeded")
    alert_level: str = Field(..., description="OK / INFO / WARNING / CRITICAL")
    events: List[dict] = Field(default_factory=list, description="Alert details")
    zscore: float = Field(default=0.0, description="Z-score of current similarity")
    zscore_alert: bool = Field(default=False, description="Z-score threshold crossed")


class StatusResponse(BaseModel):
    # response for GET /status - shows what the system has processed so far
    model_loaded: bool
    total_classified: int
    total_monitored: int
    unsafe_count: int
    alert_counts: dict
