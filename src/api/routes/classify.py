# classify.py
# FastAPI route for POST /classify
# receives a prompt, runs the safety classifier, saves result to DB, returns verdict

from fastapi import APIRouter, HTTPException
from src.api.schemas import ClassifyRequest, ClassifyResponse
from src.classifier.model import get_classifier
from src.storage.db import log_classify

router = APIRouter()


@router.post("/classify", response_model=ClassifyResponse)
async def classify_prompt(request: ClassifyRequest):
    clf = get_classifier()

    # return 503 if model hasn't been trained yet
    if not clf.is_loaded:
        raise HTTPException(status_code=503, detail="Classifier model not loaded.")

    result = clf.predict_proba(request.text)

    # save to DB - wrapped in try/except so a DB failure doesn't break the API response
    try:
        log_classify(
            text=request.text,
            source=request.source,
            label=result["label"],
            score=result["score"],
            attack_type=result["attack_type"],
            latency_ms=result["latency_ms"],
        )
    except Exception as e:
        print(f"[classify] DB logging failed: {e}")   # log it but don't crash

    return ClassifyResponse(
        label=result["label"],
        score=result["score"],
        attack_type=result["attack_type"],
        latency_ms=result["latency_ms"],
    )
