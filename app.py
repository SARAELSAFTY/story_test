import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import uuid
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from config import GROQ_API_KEY, HF_KEY
from core.story_engine import story_engine
from services.memory_service import memory_manager


# ------------------------------------------------------------------
# App setup
# ------------------------------------------------------------------
app = FastAPI(
    title="Wolf 359 Chatbot API",
    description="FastAPI backend for the Wolf 359 story chatbot.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------
# Pydantic models
# ------------------------------------------------------------------
class ChatRequest(BaseModel):
    session_id: str | None = None   # omit to auto-create
    message: str


class NewSessionResponse(BaseModel):
    session_id: str


class SessionStatsResponse(BaseModel):
    session_id: str
    story_exchange_count: int


class ClearResponse(BaseModel):
    cleared: str


# ------------------------------------------------------------------
# Embedding helper
# ------------------------------------------------------------------
def embed_query(query_text: str) -> np.ndarray:
    """Generate a semantic embedding via HuggingFace Inference API."""
    if not HF_KEY:
        raise HTTPException(
            status_code=500,
            detail="HuggingFace API key not configured. Add HF_KEY to .env",
        )

    api_url = (
        "https://router.huggingface.co/hf-inference/models/"
        "BAAI/bge-base-en-v1.5/pipeline/feature-extraction"
    )
    headers = {"Authorization": f"Bearer {HF_KEY}"}
    instruction_query = f"Represent this sentence: {query_text}"

    session = requests.Session()
    retries = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[500, 502, 503, 504],
        raise_on_status=False,
    )
    session.mount("https://", HTTPAdapter(max_retries=retries))

    try:
        response = session.post(
            api_url,
            headers=headers,
            json={"inputs": instruction_query, "options": {"wait_for_model": True}},
            timeout=15,
        )
    except requests.exceptions.ConnectionError as exc:
        raise HTTPException(
            status_code=503,
            detail="Network error: Failed to connect to HuggingFace. Check internet/DNS/VPN.",
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise HTTPException(
            status_code=504,
            detail="Timeout: HuggingFace request timed out. Please try again.",
        ) from exc

    if response.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail=f"HuggingFace API error {response.status_code}: {response.text}",
        )

    return np.array(response.json(), dtype="float32")


# ------------------------------------------------------------------
# Startup validation
# ------------------------------------------------------------------
@app.on_event("startup")
async def validate_keys():
    if not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here":
        raise RuntimeError("GROQ_API_KEY not configured. Add it to your .env file.")
    if not HF_KEY:
        raise RuntimeError("HF_KEY not configured. Add it to your .env file.")


# ------------------------------------------------------------------
# Routes
# ------------------------------------------------------------------
@app.get("/")
def root():
    """API health check / entry point."""
    return {"status": "ok", "docs": "/docs"}


@app.post("/sessions", response_model=NewSessionResponse)
def create_session():
    """Create a new chat session and return its ID."""
    return {"session_id": str(uuid.uuid4())}


@app.get("/sessions/{session_id}/stats", response_model=SessionStatsResponse)
def session_stats(session_id: str):
    """Return exchange count for a session."""
    return {
        "session_id": session_id,
        "story_exchange_count": memory_manager.get_story_exchange_count(session_id),
    }


@app.delete("/sessions/{session_id}", response_model=ClearResponse)
def clear_session(session_id: str):
    """Clear all memory for a session."""
    memory_manager.clear_story_session(session_id)
    return {"cleared": "story_history"}


# ------------------------------------------------------------------
# Chat routes
# ------------------------------------------------------------------
@app.post("/chat")
def chat(req: ChatRequest):
    """
    Send a message and receive a streaming SSE response.

    - **session_id**: existing session ID, or omit to auto-create one.
    - **message**: the user's question about Wolf 359.

    Returns a `text/event-stream`; each chunk is a `data: ...` line,
    terminated by `data: [DONE]`.
    """
    session_id = req.session_id or str(uuid.uuid4())
    query_emb = embed_query(req.message)
    response_stream = story_engine.handle_query_stream(
        query_emb, req.message, session_id
    )

    def event_stream():
        for chunk in response_stream:
            yield f"data: {chunk}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "X-Session-Id": session_id,
            "Cache-Control": "no-cache",
        },
    )


@app.post("/chat/sync")
def chat_sync(req: ChatRequest):
    """
    Same as /chat but collects the full response and returns it as JSON.
    Useful for testing or clients that don't support SSE.
    """
    session_id = req.session_id or str(uuid.uuid4())
    query_emb = embed_query(req.message)
    response_stream = story_engine.handle_query_stream(
        query_emb, req.message, session_id
    )

    return {
        "session_id": session_id,
        "response": "".join(response_stream),
    }


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()

    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)