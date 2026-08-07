"""
Run the research dashboard.

Starts the FastAPI app in dashboard/app.py with uvicorn, with auto-reload
on so editing dashboard/*.py or dashboard/templates/*.html picks up
immediately. This is a thin wrapper so "start the dashboard" is one
command from the repo root rather than requiring the uvicorn import path
to be remembered:

    /Users/suryatejlalam/market-etl/venv/bin/python3 scripts/run_dashboard.py

Equivalent direct uvicorn invocation, if you prefer it:

    /Users/suryatejlalam/market-etl/venv/bin/python3 -m uvicorn dashboard.app:app --reload
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import uvicorn


def main():
    uvicorn.run(
        "dashboard.app:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        reload_dirs=[str(REPO_ROOT / "dashboard")],
        app_dir=str(REPO_ROOT),
    )


if __name__ == "__main__":
    main()
