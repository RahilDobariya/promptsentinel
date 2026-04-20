# main.py
# FastAPI app entry point - sets up the server, middleware, and routes
# Run with: uvicorn src.api.main:app --reload --port 8001

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes.classify import router as classify_router
from src.api.routes.monitor import router as monitor_router
from src.classifier.model import get_classifier


@asynccontextmanager
async def lifespan(app):
    # pre-load the model when the server starts up
    # this way the first request doesn't have a huge delay
    try:
        clf = get_classifier()
        _ = clf.pipeline   # actually triggers the joblib.load
        print("[startup] Classifier model loaded OK")
    except FileNotFoundError:
        print("[startup] WARNING: model not found - run python src/classifier/model.py first")
    yield
    # nothing to clean up on shutdown


app = FastAPI(
    title="PromptSentinel",
    description="LLM safety classifier and drift monitor. POST /classify to check prompts, POST /monitor to track response quality.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS so the Streamlit dashboard can talk to the API
# allow * for now since this is a local dev project
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(classify_router, tags=["classifier"])
app.include_router(monitor_router, tags=["monitor"])


@app.get("/", include_in_schema=False)
async def root():
    # health check - just returns OK so we know the server is running
    return {"service": "PromptSentinel", "status": "running"}
