"""
Dashboard Route Tests
======================

What these tests guard
------------------------
The dashboard (dashboard/app.py, dashboard/api.py) is a thin JSON layer
over modules that already have their own test coverage (backtest.py,
metrics.py, portfolio/risk.py, brief.py, agent/store.py, ...). These tests
do not re-verify that math; they verify the wrapper: every route returns
something, the JSON shape a panel expects is actually there, bad input
produces a clean 4xx with a readable message rather than a 500 stack
trace, and a fresh install with no data/ files still renders every panel
instead of crashing.

Staying offline
-----------------
The suite this file joins runs fully offline in a few seconds; nothing
here may change that. `no_network` below is an autouse fixture that
replaces dashboard.api.download_data with a stub that raises instead of
calling yfinance, for every test in this file. That stub is also exactly
what "nonexistent ticker" tests need: load_price_data() catches whatever
the download raises and turns it into a TickerNotFoundError, so the stub
doubles as both the network guard and the unknown-ticker fixture, with no
real network call ever attempted.

Staying self-contained
----------------------
data/ is gitignored, so a fresh clone or a CI runner has no price files or
prediction database. `local_data` below is an autouse fixture that points
dashboard.api at a temporary directory holding synthetic AAPL and SPY
Parquet files and a small resolved prediction log, so these tests never
depend on (or touch) whatever is in the real data/ directory.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pytest
from fastapi.testclient import TestClient

import dashboard.api as api
from agent import store as agent_store
from agent.schema import Thesis
from dashboard.app import app


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Block every download attempt in this file. Also serves as the
    "download failed" stub for the nonexistent-ticker tests below."""

    def _blocked(*args, **kwargs):
        raise RuntimeError("network access attempted during tests; this should never happen")

    monkeypatch.setattr(api, "download_data", _blocked)


@pytest.fixture(autouse=True)
def local_data(monkeypatch, tmp_path, random_walk_ohlcv):
    """Point the dashboard at synthetic data in a temporary directory.
    Tests for the fresh-install case override these paths themselves."""
    data_dir = tmp_path / "synthetic_data"
    data_dir.mkdir()
    prices = {
        "AAPL": random_walk_ohlcv(n=750, seed=1),
        "SPY": random_walk_ohlcv(n=750, seed=2, daily_vol=0.01),
    }
    for ticker, df in prices.items():
        df.to_parquet(data_dir / f"{ticker.lower()}.parquet")

    db_path = data_dir / "agent_eval.db"
    horizon = 5
    close = prices["AAPL"]["Close"]
    conn = agent_store.get_connection(str(db_path))
    try:
        for analyst, direction in (("AlwaysUp", "up"), ("AlwaysDown", "down")):
            for i in range(0, 100, horizon):
                realized = float(close.iloc[i + horizon] / close.iloc[i] - 1)
                thesis_id = agent_store.log_thesis(conn, Thesis(
                    ticker="AAPL",
                    as_of=close.index[i].date(),
                    horizon_days=horizon,
                    direction=direction,
                    confidence=0.6,
                    expected_move_pct=1.0 if direction == "up" else -1.0,
                    analyst_name=analyst,
                ))
                agent_store.mark_resolved(
                    conn, thesis_id, realized, (realized > 0) == (direction == "up")
                )
    finally:
        conn.close()

    monkeypatch.setattr(api, "DATA_DIR", data_dir)
    monkeypatch.setattr(api, "AGENT_DB_PATHS", {
        "main": db_path,
        "claude_pilot": data_dir / "agent_eval_claude_pilot.db",
    })


@pytest.fixture()
def client():
    return TestClient(app)


NONEXISTENT_TICKER = "ZZZZ_NOT_A_REAL_TICKER"


# ---------------------------------------------------------------------------
# Every route returns 200 for well-formed requests
# ---------------------------------------------------------------------------

def test_index_route_200(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "market-etl" in response.text


def test_meta_route_200(client):
    response = client.get("/api/meta")
    assert response.status_code == 200
    body = response.json()
    for key in ("tickers", "strategies", "cost_models", "agent_dbs", "data_dir_exists"):
        assert key in body


@pytest.mark.parametrize("mode", ["compare", "sweep", "walk-forward", "cost-impact"])
def test_backtest_route_200_every_mode(client, mode):
    response = client.post(
        "/api/backtest",
        json={"ticker": "aapl", "strategy": "macd", "cost_model": "us", "mode": mode},
    )
    assert response.status_code == 200, response.text


def test_portfolio_route_200(client):
    response = client.post("/api/portfolio", json={"tickers": ["AAPL", "SPY"]})
    assert response.status_code == 200, response.text


def test_brief_route_200(client):
    response = client.post("/api/brief", json={"tickers": ["AAPL", "SPY"]})
    assert response.status_code == 200, response.text


def test_agent_theses_route_200(client):
    response = client.get("/api/agent/theses?db=main")
    assert response.status_code == 200, response.text


# ---------------------------------------------------------------------------
# Backtest endpoint: expected JSON keys for a known local Parquet
# ---------------------------------------------------------------------------

EXPECTED_BACKTEST_KEYS = {
    "table", "equity_curve", "turnover", "total_cost_drag", "notes",
    "ticker", "strategy", "cost_model", "mode", "n_rows", "date_start", "date_end",
}


def test_backtest_compare_mode_has_expected_keys(client):
    response = client.post(
        "/api/backtest",
        json={"ticker": "aapl", "strategy": "macd", "cost_model": "us", "mode": "compare"},
    )
    assert response.status_code == 200
    body = response.json()
    assert EXPECTED_BACKTEST_KEYS.issubset(body.keys())
    assert body["ticker"] == "AAPL"
    assert body["n_rows"] > 0

    assert isinstance(body["table"], list) and len(body["table"]) == 6  # one row per strategy
    assert {"strategy", "sharpe_ratio", "annualized_return", "max_drawdown"}.issubset(body["table"][0].keys())

    curve = body["equity_curve"]
    assert set(curve["series"].keys()) == {"strategy", "buy_and_hold"}
    assert len(curve["dates"]) == len(curve["series"]["strategy"]) == body["n_rows"]

    assert {"total_turnover", "annualized_turnover", "n_trades", "avg_holding_periods"} <= body["turnover"].keys()
    assert isinstance(body["total_cost_drag"], float)


def test_backtest_sweep_mode_includes_best_params(client):
    response = client.post(
        "/api/backtest",
        json={"ticker": "aapl", "strategy": "sma_ema", "cost_model": "us", "mode": "sweep"},
    )
    assert response.status_code == 200
    body = response.json()
    assert "best_params" in body
    assert set(body["best_params"].keys()) == {"sma_window", "ema_window"}


def test_backtest_walk_forward_mode_reports_overfitting_gap(client):
    response = client.post(
        "/api/backtest",
        json={"ticker": "aapl", "strategy": "macd", "cost_model": "us", "mode": "walk-forward", "splits": 3},
    )
    assert response.status_code == 200
    body = response.json()
    assert "overfitting_gap" in body
    assert body["turnover"] is None  # not computed for the stitched walk-forward series


def test_backtest_cost_impact_mode_has_three_equity_series(client):
    response = client.post(
        "/api/backtest",
        json={"ticker": "aapl", "strategy": "macd", "cost_model": "india", "mode": "cost-impact"},
    )
    assert response.status_code == 200
    body = response.json()
    assert set(body["equity_curve"]["series"].keys()) == {
        "strategy_with_costs", "strategy_no_costs", "buy_and_hold",
    }
    rows_by_metric = {row["metric"]: row for row in body["table"]}
    assert "annualized_return" in rows_by_metric
    assert rows_by_metric["annualized_return"]["delta"] is not None


def test_backtest_unknown_strategy_is_clean_400(client):
    response = client.post("/api/backtest", json={"ticker": "aapl", "strategy": "not_a_strategy"})
    assert response.status_code == 400
    assert "Traceback" not in response.text
    assert "not_a_strategy" in response.json()["detail"]


def test_backtest_unknown_mode_is_clean_400(client):
    response = client.post("/api/backtest", json={"ticker": "aapl", "strategy": "macd", "mode": "not_a_mode"})
    assert response.status_code == 400
    assert "Traceback" not in response.text


def test_backtest_unknown_cost_model_is_clean_400(client):
    response = client.post("/api/backtest", json={"ticker": "aapl", "strategy": "macd", "cost_model": "yen"})
    assert response.status_code == 400
    assert "Traceback" not in response.text


# ---------------------------------------------------------------------------
# Portfolio endpoint: weight validation
# ---------------------------------------------------------------------------

def test_portfolio_rejects_weights_not_summing_to_one(client):
    response = client.post(
        "/api/portfolio",
        json={"tickers": ["AAPL", "SPY"], "weights": [0.6, 0.6]},
    )
    assert response.status_code == 400
    assert "Traceback" not in response.text
    assert "sum to 1" in response.json()["detail"]


def test_portfolio_accepts_weights_summing_to_one(client):
    response = client.post(
        "/api/portfolio",
        json={"tickers": ["AAPL", "SPY"], "weights": [0.6, 0.4]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["weights"] == {"AAPL": 0.6, "SPY": 0.4}


def test_portfolio_equal_weights_when_omitted(client):
    response = client.post("/api/portfolio", json={"tickers": ["AAPL", "SPY"]})
    assert response.status_code == 200
    body = response.json()
    assert body["weights"]["AAPL"] == pytest.approx(0.5)
    assert body["weights"]["SPY"] == pytest.approx(0.5)


def test_portfolio_rejects_mismatched_weight_count(client):
    response = client.post(
        "/api/portfolio",
        json={"tickers": ["AAPL", "SPY"], "weights": [1.0]},
    )
    assert response.status_code == 400
    assert "Traceback" not in response.text


def test_portfolio_response_has_expected_shape(client):
    response = client.post("/api/portfolio", json={"tickers": ["AAPL", "SPY"], "weights": [0.5, 0.5]})
    body = response.json()
    assert {"tickers", "weights", "report", "top_risk_contributors", "correlation"} <= body.keys()
    report = body["report"]
    for key in ("annualized_volatility", "var", "cvar", "max_drawdown", "effective_n", "mean_correlation"):
        assert key in report
    assert body["correlation"]["labels"] == ["AAPL", "SPY"]
    assert len(body["correlation"]["matrix"]) == 2


# ---------------------------------------------------------------------------
# Clean errors for a nonexistent ticker, across every endpoint that takes one
# ---------------------------------------------------------------------------

def test_backtest_nonexistent_ticker_is_clean_error(client):
    response = client.post("/api/backtest", json={"ticker": NONEXISTENT_TICKER, "strategy": "macd"})
    assert response.status_code == 404
    assert "Traceback" not in response.text
    body = response.json()
    assert "detail" in body
    assert NONEXISTENT_TICKER in body["detail"]


def test_portfolio_nonexistent_ticker_is_clean_error(client):
    response = client.post("/api/portfolio", json={"tickers": ["AAPL", NONEXISTENT_TICKER]})
    assert response.status_code == 404
    assert "Traceback" not in response.text
    assert NONEXISTENT_TICKER in response.json()["detail"]


def test_brief_nonexistent_ticker_is_clean_error(client):
    response = client.post("/api/brief", json={"tickers": [NONEXISTENT_TICKER]})
    assert response.status_code == 404
    assert "Traceback" not in response.text
    assert NONEXISTENT_TICKER in response.json()["detail"]


# ---------------------------------------------------------------------------
# Brief endpoint
# ---------------------------------------------------------------------------

def test_brief_response_has_expected_shape(client):
    response = client.post("/api/brief", json={"tickers": ["AAPL", "SPY"]})
    assert response.status_code == 200
    body = response.json()
    assert "brief" in body and "markdown" in body
    for key in ("as_of", "movers", "signals", "portfolio", "theses"):
        assert key in body["brief"]
    assert body["markdown"].startswith("# Daily Portfolio Brief")
    assert "informational only" in body["markdown"]


def test_brief_rejects_empty_watchlist(client):
    response = client.post("/api/brief", json={"tickers": []})
    assert response.status_code == 400
    assert "Traceback" not in response.text


def test_brief_with_portfolio_weights_and_agent_db(client):
    response = client.post(
        "/api/brief",
        json={"tickers": ["AAPL", "SPY"], "weights": {"AAPL": 0.5, "SPY": 0.5}, "agent_db": "main"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["brief"]["portfolio"] is not None


# ---------------------------------------------------------------------------
# Agent theses endpoint
# ---------------------------------------------------------------------------

def test_agent_theses_known_db_has_comparison_table(client):
    response = client.get("/api/agent/theses?db=main")
    assert response.status_code == 200
    body = response.json()
    assert body["available"] is True
    assert len(body["compare_table"]) > 0
    row = body["compare_table"][0]
    for key in ("analyst", "n_resolved", "directional_accuracy", "brier_score", "calibration_error"):
        assert key in row
    assert set(body["calibration"].keys()) == {r["analyst"] for r in body["compare_table"]}


def test_agent_theses_unknown_db_is_clean_400(client):
    response = client.get("/api/agent/theses?db=not_a_real_db")
    assert response.status_code == 400
    assert "Traceback" not in response.text


def test_agent_theses_missing_db_file_reports_unavailable(client, monkeypatch, tmp_path):
    """Simulates the fresh-install case for this one panel: no database
    file on disk should render an explanatory message, not an error."""
    monkeypatch.setitem(api.AGENT_DB_PATHS, "main", tmp_path / "does_not_exist.db")
    response = client.get("/api/agent/theses?db=main")
    assert response.status_code == 200
    body = response.json()
    assert body["available"] is False
    assert "message" in body


# ---------------------------------------------------------------------------
# Fresh install: no data/ directory at all
# ---------------------------------------------------------------------------

def test_panels_render_with_no_local_data(client, monkeypatch, tmp_path):
    """Every panel's dropdown/empty-state data must still come back clean
    when data/ is empty, the fresh-install case the empty states exist
    for. This does not touch the real data/ directory -- DATA_DIR and the
    agent db paths are monkeypatched to an empty tmp_path for the
    duration of the test only."""
    empty_dir = tmp_path / "data"
    empty_dir.mkdir()
    monkeypatch.setattr(api, "DATA_DIR", empty_dir)
    monkeypatch.setattr(api, "AGENT_DB_PATHS", {
        "main": empty_dir / "agent_eval.db",
        "claude_pilot": empty_dir / "agent_eval_claude_pilot.db",
    })

    response = client.get("/")
    assert response.status_code == 200

    response = client.get("/api/meta")
    assert response.status_code == 200
    body = response.json()
    assert body["tickers"] == []
    assert body["agent_dbs"] == {"main": False, "claude_pilot": False}

    response = client.get("/api/agent/theses?db=main")
    assert response.status_code == 200
    assert response.json()["available"] is False


def test_list_local_tickers_missing_data_dir_returns_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "DATA_DIR", tmp_path / "does_not_exist")
    assert api.list_local_tickers() == []
