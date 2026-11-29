"""FastAPI app for Vercel (also runs locally:  uvicorn main:app --reload).

Vercel detects FastAPI and runs `app` from this file. The web page lives in public/index.html.
"""

from pathlib import Path

import env  # noqa: F401  (loads .env for local runs)
import webcore
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from guard import build_source
from pydantic import BaseModel, Field

app = FastAPI(title="Guarded Agent")
source = build_source()  # reused across warm invocations


class RunBody(BaseModel):
    task: str = Field(min_length=1, max_length=2000)
    user: str = Field(default="alice", min_length=1, max_length=64)
    role: str = "trial"


class ApproveBody(BaseModel):
    state: str = Field(max_length=2_000_000)
    approve: bool


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "flag_source": "offline-mock" if source.is_mock else "flagsmith",
        "state_signing_secret_set": webcore.signing_is_secure(),
    }


@app.get("/api/flags")
def flags(user: str = "alice", role: str = "trial"):
    try:
        return {"mock": source.is_mock, "flags": webcore.flag_snapshot(user[:64], role, source)}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/run")
def run(body: RunBody):
    try:
        return webcore.run_task(body.task.strip(), body.user.strip(), body.role, source)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/approve")
def approve(body: ApproveBody):
    try:
        return webcore.resume(body.state, body.approve, source)
    except ValueError as e:
        raise HTTPException(400, str(e))


# Local fallback: on Vercel the file in public/ is served directly from the CDN.
@app.get("/", response_class=HTMLResponse)
def home():
    page = Path(__file__).resolve().parent / "public" / "index.html"
    return page.read_text() if page.exists() else "<h1>Guarded Agent API</h1><p>public/index.html not found.</p>"
