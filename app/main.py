"""FastAPI backend:  uvicorn app.main:app --reload"""
import logging
from contextlib import asynccontextmanager

import math

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from .chain import SchemeChat
from .config import settings
from .models import get_llm
from .ratelimit import RateLimiter
from .retriever import SchemeRetriever
from .schemas import ChatRequest, ChatResponse

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    llm = get_llm()
    app.state.chat = SchemeChat(SchemeRetriever(llm), llm)
    yield


app = FastAPI(title="Government Scheme Finder", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins,
                   allow_methods=["*"], allow_headers=["*"])


limiter = RateLimiter(settings.rate_limit_requests, settings.rate_limit_window_s)


def rate_limit(request: Request) -> None:
    """Per-client-IP limit. Behind a reverse proxy run uvicorn with --proxy-headers so the real IP is seen."""
    retry = limiter.check(request.client.host if request.client else "unknown")
    if retry is not None:
        raise HTTPException(429, "Too many requests. Please slow down.",
                            headers={"Retry-After": str(math.ceil(retry))})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(rate_limit)])
async def chat(req: ChatRequest) -> ChatResponse:
    try:
        return await run_in_threadpool(app.state.chat.ask, req.question, req.session_id)
    except Exception as e:                                       # noqa: BLE001
        logging.getLogger("api").exception("chat failed")
        raise HTTPException(status_code=502, detail="Upstream model/retrieval error") from e
