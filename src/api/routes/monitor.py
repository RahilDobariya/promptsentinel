# monitor.py (routes)
# FastAPI routes for POST /monitor, GET /status, GET /history

from fastapi import APIRouter, Query
from src.api.schemas import MonitorRequest, MonitorResponse, StatusResponse
from src.drift.monitor import get_monitor
from src.classifier.model import get_classifier
from src.storage.db import log_drift, fetch_drift_log, fetch_stats

router = APIRouter()


@router.post("/monitor", response_model=MonitorResponse)
async def monitor_response(request: MonitorRequest):
    # runs drift detection on the prompt+response pair and returns results
    mon = get_monitor()
    result = mon.ingest(
        prompt=request.prompt,
        response=request.response,
        metadata={
            "session_id": request.session_id,
            "model_id": request.model_id,
        },
        session_id=request.session_id,
        model_id=request.model_id,
    )

    # save to DB - don't crash if DB fails
    try:
        log_drift(
            session_id=request.session_id,
            model_id=request.model_id,
            prompt=request.prompt,
            response=request.response,
            similarity=result["drift_score"],
            ewma=result["ewma"],
            cusum=result["cusum"],
            zscore=result.get("zscore", 0.0),
            ewma_alert=result["ewma_alert"],
            cusum_alert=result["cusum_alert"],
            zscore_alert=result.get("zscore_alert", False),
            alert_level=result["alert_level"],
        )
    except Exception as e:
        print(f"[monitor] DB logging failed: {e}")

    return MonitorResponse(
        drift_score=result["drift_score"],
        ewma_alert=result["ewma_alert"],
        cusum_alert=result["cusum_alert"],
        alert_level=result["alert_level"],
        events=result["events"],
        zscore=result.get("zscore", 0.0),
        zscore_alert=result.get("zscore_alert", False),
    )


@router.get("/status", response_model=StatusResponse)
async def get_status():
    # returns current system stats from the DB
    clf = get_classifier()
    stats = fetch_stats()

    return StatusResponse(
        model_loaded=clf.is_loaded,
        total_classified=stats["classify_total"],
        total_monitored=stats["drift_total"],
        unsafe_count=stats["classify_unsafe"],
        alert_counts=stats["alert_counts"],
    )


@router.get("/history")
async def get_history(n: int = Query(50, ge=1, le=500)):
    # returns the last n drift events, oldest first (so charts render left-to-right)
    rows = fetch_drift_log(n=n)
    return list(reversed(rows))
