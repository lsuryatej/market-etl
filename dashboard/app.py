"""
Dashboard Application
======================

Wires the FastAPI app together: static files, the Jinja2 template for the
single HTML page, a global exception handler so an unexpected error in a
route renders as a small JSON message instead of a raw traceback, and the
JSON routes defined in `api.py`.

Run it with:

    /Users/suryatejlalam/market-etl/venv/bin/python3 scripts/run_dashboard.py

or directly with uvicorn:

    /Users/suryatejlalam/market-etl/venv/bin/python3 -m uvicorn dashboard.app:app --reload
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from dashboard.api import router

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="market-etl research dashboard",
    description=(
        "Local, read-only dashboard over the backtest, portfolio risk, "
        "daily brief, and agent evaluation modules. Research and signals "
        "only -- see the footer note on every page."
    ),
)

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

app.include_router(router)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """
    Last-resort safety net. Every route already catches the errors it
    expects (unknown ticker, malformed weights, ...) and raises a proper
    HTTPException; this only fires for a genuine bug, and its job is to
    keep that bug from ever showing a raw Python traceback in the browser
    or the JSON response -- "readable message, not a stack trace" applies
    even to the failure modes nobody anticipated.
    """
    return JSONResponse(
        status_code=500,
        content={"error": "unexpected server error", "detail": str(exc)},
    )


@app.get("/")
def index(request: Request):
    """Serve the single dashboard page. All data on it loads client-side
    via fetch() against the /api/* routes, so this route itself never
    touches src/ and never fails because data/ is empty."""
    return templates.TemplateResponse(request, "index.html", {})
