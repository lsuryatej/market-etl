"""
Currency Effects for an Indian Resident Holding US Equities
=============================================================

Why this module exists
-----------------------
An Indian resident who buys US stocks is making two bets, whether they
mean to or not: a bet on the stocks, and a bet on the rupee weakening
against the dollar. The second bet is silent. It does not show up as a
line item anywhere in a typical brokerage statement, but it changes the
INR-denominated return every single time, because a US dollar return has
to be translated back into rupees to mean anything to someone who spends
in rupees.

Historically, the rupee has depreciated against the dollar most years.
That has meant the currency leg has, on average, *added* to INR returns
for a US equity holder over long horizons: even a flat-in-dollars US
portfolio would have shown a positive INR return purely from currency
drift. That tailwind is not guaranteed to continue, and treating it as
part of "the strategy's return" rather than as a separate, unhedged
currency position is a common way investors overstate how much of their
gain came from picking good stocks versus from a macro bet they never
explicitly chose to take. `currency_attribution` exists to make that
split visible.

The other, more mechanical thing this module gets right is compounding.
A USD return and an FX return do not add; they compound, because the FX
conversion happens on the *already-grown* USD position, not on the
original principal. See `convert_returns` for the arithmetic and why the
naive sum is wrong by a term that matters.

Finally, `lrs_cost_estimate` covers a cost that has nothing to do with
trading at all: the forex conversion markup charged when money crosses
the border under India's Liberalised Remittance Scheme (LRS). It is a
cost on *capital deployed*, charged once per remittance, not on turnover,
and for a typical retail LRS transfer it is commonly larger than every
per-trade cost in `costs.py` combined for that same capital's entire
holding period.
"""

import time

import numpy as np
import pandas as pd
import yfinance as yf

USDINR_TICKER = "USDINR=X"


def fetch_usdinr(start, end, max_retries=3, retry_delay=5):
    """
    Download the daily USD/INR exchange rate from yfinance.

    Args:
        start: Start date, "YYYY-MM-DD" or any pandas-parseable value
        end: End date, "YYYY-MM-DD" or any pandas-parseable value
        max_retries: Maximum download attempts before giving up
        retry_delay: Seconds to wait between retries

    Returns:
        Series of USD/INR closing levels (rupees per dollar), named
        "USDINR", indexed by date

    Raises:
        RuntimeError: If every attempt fails or returns no data. The
            message includes the underlying error so a network outage
            versus a bad date range are distinguishable.
    """
    last_error = None
    for attempt in range(max_retries):
        try:
            df = yf.download(
                USDINR_TICKER, start=start, end=end,
                auto_adjust=True, progress=False,
            )
            if df.empty:
                raise ValueError(
                    f"No {USDINR_TICKER} data returned for {start}..{end}"
                )
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [c[0] for c in df.columns]
            return df["Close"].astype(float).rename("USDINR")
        except Exception as exc:  # noqa: BLE001 -- retried below, re-raised above
            last_error = exc
            if attempt < max_retries - 1:
                time.sleep(retry_delay)

    raise RuntimeError(
        f"Failed to fetch {USDINR_TICKER} after {max_retries} attempts: {last_error}"
    ) from last_error


def _fx_returns(fx_rates):
    """Per-period fractional change in the FX rate."""
    return pd.Series(fx_rates).astype(float).pct_change()


def convert_returns(usd_returns, fx_rates):
    """
    Convert a USD return series into INR-denominated returns.

    The correct formula compounds rather than adds:

        inr_return = (1 + usd_return) * (1 + fx_return) - 1

    Not `usd_return + fx_return`. The difference is the interaction term
    `usd_return * fx_return`, which is small period to period but is not
    zero, and simply summing the two legs silently drops it. A concrete
    example: +10% in the stock and +5% rupee depreciation against the
    dollar (fx_return = +0.05, INR getting weaker) compounds to +15.5% in
    INR, not +15%.

    Args:
        usd_returns: Series of per-period USD-denominated returns
        fx_rates: Series of USD/INR *levels* (rupees per dollar), same
            convention as `fetch_usdinr`; the function computes the
            period-over-period FX return internally

    Returns:
        Series of per-period INR-denominated returns, named
        "inr_return", restricted to dates present in both inputs (the
        first date is necessarily dropped since an FX return needs a
        prior level to compare against)
    """
    usd = pd.Series(usd_returns).astype(float)
    fx_ret = _fx_returns(fx_rates)

    df = pd.DataFrame({"usd": usd, "fx": fx_ret}).dropna()
    inr = (1 + df["usd"]) * (1 + df["fx"]) - 1
    return inr.rename("inr_return")


def currency_attribution(usd_returns, fx_rates):
    """
    Decompose the INR return into its three additive pieces: the asset
    return, the currency return, and the interaction between them.

    Because (1+a)(1+b) - 1 = a + b + a*b exactly, these three columns sum
    to the total INR return with no residual. That reconstruction is the
    point: it lets you say precisely how much of a US holding's rupee
    return came from stock-picking (asset_return) versus from the rupee's
    move against the dollar (currency_return), rather than lumping both
    into one number and unintentionally crediting a currency bet to a
    stock-picking decision.

    Args:
        usd_returns: Series of per-period USD-denominated returns
        fx_rates: Series of USD/INR levels (rupees per dollar)

    Returns:
        DataFrame with columns "asset_return", "currency_return",
        "interaction", and "total_inr_return", indexed by date
    """
    usd = pd.Series(usd_returns).astype(float)
    fx_ret = _fx_returns(fx_rates)

    df = pd.DataFrame({"asset": usd, "currency": fx_ret}).dropna()
    interaction = df["asset"] * df["currency"]
    total = df["asset"] + df["currency"] + interaction

    return pd.DataFrame({
        "asset_return": df["asset"],
        "currency_return": df["currency"],
        "interaction": interaction,
        "total_inr_return": total,
    })


def lrs_cost_estimate(amount_inr, forex_markup_pct=0.5):
    """
    Estimate the forex conversion drag on capital remitted abroad under
    India's Liberalised Remittance Scheme (LRS).

    This is a cost on the *capital being deployed*, charged once when the
    money crosses the border, not a per-trade or per-turnover cost like
    everything in `costs.py`. For a typical retail LRS remittance, a
    0.5%-1.0% forex markup on the full amount commonly dwarfs the total
    trading costs that same capital will pay over years of holding: a
    $10,000 remittance at a 0.5% markup loses $50 before a single share
    is bought, versus a few dollars of spread and slippage on any one
    trade.

    Args:
        amount_inr: Amount being remitted, in rupees
        forex_markup_pct: Forex conversion markup charged by the bank or
            broker, as a percent (0.5 means 0.5%, not 0.005)

    Returns:
        Dict with "amount_inr", "forex_markup_pct", "cost_inr" (the
        rupee amount lost to the markup), and "net_deployed_inr" (what
        actually reaches the US brokerage account after the markup)
    """
    cost = amount_inr * (forex_markup_pct / 100.0)
    return {
        "amount_inr": float(amount_inr),
        "forex_markup_pct": float(forex_markup_pct),
        "cost_inr": float(cost),
        "net_deployed_inr": float(amount_inr - cost),
    }
