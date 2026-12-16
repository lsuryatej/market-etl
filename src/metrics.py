"""
Performance and Risk Metrics
============================

Why this module exists
----------------------
The Sharpe ratio is the default way people summarize a strategy, and it is
wrong often enough to be dangerous. Three specific failures matter here, and
this module has a tool for each.

**1. Sharpe assumes returns are roughly normal.** Strategies that sell
volatility, or that hold through crashes, produce returns with negative skew
and fat tails: many small gains, occasional catastrophic losses. Sharpe reads
the small gains as consistency and barely registers the tail. Two strategies
with identical Sharpe can have completely different odds of ruin. The
Probabilistic Sharpe Ratio (`probabilistic_sharpe_ratio`) explicitly corrects
for skew and kurtosis.

**2. Sharpe ignores how many strategies you tried.** If you test 100 random
strategies on the same data, the best one will show a good Sharpe by luck
alone. Reporting only the winner without disclosing the search is the single
most common way backtests mislead -- and it is usually accidental. The
Deflated Sharpe Ratio (`deflated_sharpe_ratio`) asks: given that I ran N
trials, how surprising is my best result *really*?

**3. Sharpe says nothing about sample size.** A 2.0 Sharpe over three months
is noise. Over ten years it is a business. `minimum_track_record_length`
answers "how long must this run before I can claim the edge is real?"

Everything in this module works on a *return series* -- a per-period
fractional change. Metrics that need annualizing take a `periods_per_year`
argument (252 for daily US equity data, 52 weekly, 12 monthly).

References
----------
Bailey, D. and Lopez de Prado, M. (2012). "The Sharpe Ratio Efficient
Frontier." Journal of Risk. -- Probabilistic Sharpe Ratio, Minimum Track
Record Length.

Bailey, D. and Lopez de Prado, M. (2014). "The Deflated Sharpe Ratio:
Correcting for Selection Bias, Backtest Overfitting and Non-Normality."
Journal of Portfolio Management.
"""

import numpy as np
import pandas as pd
from scipy import stats

EULER_MASCHERONI = 0.5772156649015329
TRADING_DAYS_PER_YEAR = 252


def _clean(returns):
    """Coerce input to a float Series with NaNs dropped."""
    return pd.Series(returns).astype(float).dropna()


def annualized_return(returns, periods_per_year=TRADING_DAYS_PER_YEAR):
    """
    Geometric (compound) annualized return.

    Uses the compound growth rate rather than the arithmetic mean, because
    returns compound multiplicatively: +50% followed by -50% is not zero, it
    is -25%. The arithmetic mean would report 0% and be badly wrong.

    Args:
        returns: Series of per-period fractional returns
        periods_per_year: Number of return periods in a year

    Returns:
        Annualized return as a fraction, or NaN if the series is empty or
        the strategy lost everything
    """
    r = _clean(returns)
    if r.empty:
        return np.nan

    growth = float((1 + r).prod())
    if growth <= 0:
        return np.nan  # total loss; a growth rate is not meaningful

    years = len(r) / periods_per_year
    if years <= 0:
        return np.nan

    return growth ** (1 / years) - 1


def annualized_volatility(returns, periods_per_year=TRADING_DAYS_PER_YEAR):
    """
    Annualized standard deviation of returns.

    Scales by sqrt(periods_per_year) because variance grows linearly with
    time under the (imperfect) assumption that returns are independent
    across periods.

    Args:
        returns: Series of per-period fractional returns
        periods_per_year: Number of return periods in a year

    Returns:
        Annualized volatility as a fraction
    """
    r = _clean(returns)
    if len(r) < 2:
        return np.nan
    return float(r.std(ddof=1)) * np.sqrt(periods_per_year)


def sharpe_ratio(returns, risk_free_rate=0.0, periods_per_year=TRADING_DAYS_PER_YEAR):
    """
    Annualized Sharpe ratio: excess return per unit of total volatility.

    Args:
        returns: Series of per-period fractional returns
        risk_free_rate: Annualized risk-free rate as a fraction
        periods_per_year: Number of return periods in a year

    Returns:
        Annualized Sharpe ratio, or NaN if volatility is zero
    """
    r = _clean(returns)
    if len(r) < 2:
        return np.nan

    excess = r - risk_free_rate / periods_per_year
    sd = excess.std(ddof=1)
    if sd == 0:
        return np.nan

    return float(excess.mean() / sd) * np.sqrt(periods_per_year)


def sortino_ratio(returns, target=0.0, periods_per_year=TRADING_DAYS_PER_YEAR):
    """
    Annualized Sortino ratio: excess return per unit of *downside* volatility.

    Sharpe penalizes upside and downside deviation equally, which is odd --
    nobody complains about unexpected gains. Sortino divides by downside
    deviation only, so a strategy with violent upside and calm downside
    scores better than Sharpe would suggest.

    Args:
        returns: Series of per-period fractional returns
        target: Annualized minimum acceptable return as a fraction
        periods_per_year: Number of return periods in a year

    Returns:
        Annualized Sortino ratio, or NaN if there is no downside deviation
    """
    r = _clean(returns)
    if len(r) < 2:
        return np.nan

    period_target = target / periods_per_year
    excess = r - period_target

    downside = np.minimum(excess, 0.0)
    downside_dev = np.sqrt((downside ** 2).mean())
    if downside_dev == 0:
        return np.nan

    return float(excess.mean() / downside_dev) * np.sqrt(periods_per_year)


def equity_curve(returns, initial_capital=1.0):
    """
    Compound a return series into an equity curve.

    Args:
        returns: Series of per-period fractional returns
        initial_capital: Starting value

    Returns:
        Series of portfolio values
    """
    r = _clean(returns)
    return initial_capital * (1 + r).cumprod()


def max_drawdown(returns):
    """
    Largest peak-to-trough decline, as a negative fraction.

    Drawdown is the metric that actually governs whether a human keeps
    following a strategy. A 60% drawdown is not "a rough patch" -- it
    requires a 150% gain just to break even, and most people abandon the
    system before that happens.

    Args:
        returns: Series of per-period fractional returns

    Returns:
        Maximum drawdown as a negative fraction (e.g. -0.35 for -35%)
    """
    r = _clean(returns)
    if r.empty:
        return np.nan

    equity = (1 + r).cumprod()
    running_peak = equity.cummax()
    return float((equity / running_peak - 1).min())


def calmar_ratio(returns, periods_per_year=TRADING_DAYS_PER_YEAR):
    """
    Annualized return divided by the absolute maximum drawdown.

    A return-per-unit-of-pain measure. Unlike Sharpe, it cares about the
    worst single outcome rather than average variability.

    Args:
        returns: Series of per-period fractional returns
        periods_per_year: Number of return periods in a year

    Returns:
        Calmar ratio, or NaN if there was no drawdown
    """
    mdd = max_drawdown(returns)
    if np.isnan(mdd) or mdd == 0:
        return np.nan
    return annualized_return(returns, periods_per_year) / abs(mdd)


def value_at_risk(returns, confidence=0.95):
    """
    Historical Value at Risk: the loss threshold exceeded only
    (1 - confidence) of the time.

    This is the *empirical* quantile, not a normal approximation, so it
    inherits whatever fat tails the data actually had.

    Args:
        returns: Series of per-period fractional returns
        confidence: Confidence level, e.g. 0.95

    Returns:
        VaR as a positive fraction representing a loss
    """
    r = _clean(returns)
    if r.empty:
        return np.nan
    return float(-np.percentile(r, (1 - confidence) * 100))


def conditional_value_at_risk(returns, confidence=0.95):
    """
    Conditional VaR (expected shortfall): the average loss on the days when
    losses exceeded VaR.

    VaR tells you the threshold; CVaR tells you how bad it gets once you are
    past it. CVaR is the more honest tail measure, because VaR is blind to
    the shape of the tail beyond its cutoff.

    Args:
        returns: Series of per-period fractional returns
        confidence: Confidence level, e.g. 0.95

    Returns:
        CVaR as a positive fraction representing a loss
    """
    r = _clean(returns)
    if r.empty:
        return np.nan

    threshold = np.percentile(r, (1 - confidence) * 100)
    tail = r[r <= threshold]
    if tail.empty:
        return np.nan
    return float(-tail.mean())


def alpha_beta(returns, benchmark_returns, risk_free_rate=0.0,
               periods_per_year=TRADING_DAYS_PER_YEAR):
    """
    CAPM alpha and beta from regressing excess strategy returns on excess
    benchmark returns.

    Beta is how much of the strategy's movement is just the market moving.
    Alpha is what is left over -- the part the strategy actually added.

    This distinction is the whole game. A strategy that returns 15% while
    holding beta of 1.5 against a market that returned 10% has produced
    *zero* alpha: you could have replicated it by holding 1.5x the index.
    Comparing raw returns to a benchmark without adjusting for beta
    systematically flatters leveraged and high-beta strategies.

    Args:
        returns: Series of per-period strategy returns
        benchmark_returns: Series of per-period benchmark returns, aligned
            to the same index
        risk_free_rate: Annualized risk-free rate as a fraction
        periods_per_year: Number of return periods in a year

    Returns:
        Dict with annualized alpha, beta, r_squared, and n_observations
    """
    df = pd.DataFrame({
        "strategy": pd.Series(returns).astype(float),
        "benchmark": pd.Series(benchmark_returns).astype(float),
    }).dropna()

    if len(df) < 3:
        return {"alpha": np.nan, "beta": np.nan, "r_squared": np.nan,
                "n_observations": len(df)}

    period_rf = risk_free_rate / periods_per_year
    y = df["strategy"] - period_rf
    x = df["benchmark"] - period_rf

    var_x = x.var(ddof=1)
    if var_x == 0:
        return {"alpha": np.nan, "beta": np.nan, "r_squared": np.nan,
                "n_observations": len(df)}

    beta = float(x.cov(y) / var_x)
    alpha_period = float(y.mean() - beta * x.mean())

    corr = float(x.corr(y))
    r_squared = corr ** 2 if not np.isnan(corr) else np.nan

    return {
        "alpha": alpha_period * periods_per_year,
        "beta": beta,
        "r_squared": r_squared,
        "n_observations": len(df),
    }


def information_ratio(returns, benchmark_returns,
                      periods_per_year=TRADING_DAYS_PER_YEAR):
    """
    Annualized active return divided by tracking error.

    Where Sharpe measures return per unit of total risk, information ratio
    measures *outperformance* per unit of deviation from the benchmark. It
    is the right metric when the honest alternative to your strategy is
    simply holding the index.

    Args:
        returns: Series of per-period strategy returns
        benchmark_returns: Series of per-period benchmark returns
        periods_per_year: Number of return periods in a year

    Returns:
        Annualized information ratio, or NaN if tracking error is zero
    """
    df = pd.DataFrame({
        "strategy": pd.Series(returns).astype(float),
        "benchmark": pd.Series(benchmark_returns).astype(float),
    }).dropna()

    if len(df) < 2:
        return np.nan

    active = df["strategy"] - df["benchmark"]
    tracking_error = active.std(ddof=1)
    if tracking_error == 0:
        return np.nan

    return float(active.mean() / tracking_error) * np.sqrt(periods_per_year)


def _sharpe_moments(returns):
    """
    Per-period Sharpe ratio plus the higher moments needed by PSR/DSR.

    Returns:
        Tuple of (sharpe_per_period, skewness, kurtosis_non_excess, n_obs)
        where kurtosis is on the scale where a normal distribution is 3.0
    """
    r = _clean(returns)
    n = len(r)
    if n < 3:
        return np.nan, np.nan, np.nan, n

    sd = r.std(ddof=1)
    if sd == 0:
        return np.nan, np.nan, np.nan, n

    sr = float(r.mean() / sd)
    skew = float(stats.skew(r, bias=False))
    kurt = float(stats.kurtosis(r, fisher=False, bias=False))

    return sr, skew, kurt, n


def probabilistic_sharpe_ratio(returns, benchmark_sharpe=0.0,
                               periods_per_year=TRADING_DAYS_PER_YEAR):
    """
    Probability that the strategy's true Sharpe ratio exceeds a benchmark
    Sharpe, correcting for skewness, fat tails, and sample size.

    Read the output as a confidence level. PSR of 0.95 means "95% confident
    the real edge beats the benchmark." PSR of 0.6 means the observed Sharpe
    is barely distinguishable from the benchmark given how noisy the sample
    is -- even if the raw Sharpe looked impressive.

    The correction matters most exactly where naive Sharpe is most
    misleading: negative skew and fat tails both *reduce* PSR, because they
    mean the observed track record understates how bad things can get.

    Args:
        returns: Series of per-period fractional returns
        benchmark_sharpe: Annualized Sharpe ratio to beat (0.0 tests only
            whether the strategy is better than nothing)
        periods_per_year: Number of return periods in a year

    Returns:
        Probability in [0, 1], or NaN if the sample is too small
    """
    sr, skew, kurt, n = _sharpe_moments(returns)
    if np.isnan(sr):
        return np.nan

    sr_benchmark = benchmark_sharpe / np.sqrt(periods_per_year)

    denominator_variance = 1 - skew * sr + ((kurt - 1) / 4) * sr ** 2
    if denominator_variance <= 0:
        return np.nan

    z = (sr - sr_benchmark) * np.sqrt(n - 1) / np.sqrt(denominator_variance)
    return float(stats.norm.cdf(z))


def expected_max_sharpe(n_trials, trial_sharpe_variance):
    """
    Expected maximum Sharpe ratio obtainable from N independent trials of a
    strategy that has *no real edge*.

    This is the null hypothesis that a deflated Sharpe ratio tests against.
    Search hard enough over random noise and something will look good; this
    quantifies how good, so you can tell whether your winner beat luck.

    Args:
        n_trials: Number of strategy configurations tested
        trial_sharpe_variance: Variance of the per-period Sharpe ratios
            observed across those trials

    Returns:
        Expected maximum per-period Sharpe ratio under the null
    """
    if n_trials < 2 or trial_sharpe_variance <= 0:
        return 0.0

    gamma = EULER_MASCHERONI
    term_1 = (1 - gamma) * stats.norm.ppf(1 - 1 / n_trials)
    term_2 = gamma * stats.norm.ppf(1 - 1 / (n_trials * np.e))

    return float(np.sqrt(trial_sharpe_variance) * (term_1 + term_2))


def deflated_sharpe_ratio(returns, n_trials, trial_sharpes=None,
                          periods_per_year=TRADING_DAYS_PER_YEAR):
    """
    Probabilistic Sharpe Ratio measured against the Sharpe you would expect
    to achieve by luck alone after `n_trials` attempts.

    This is the honest answer to "is my backtest real?" when you have tried
    more than one idea. If you tested 20 parameter combinations and are
    reporting the best, the bar is not zero -- it is the best of 20 draws
    from noise, which is meaningfully above zero.

    Interpretation: DSR above ~0.95 is a strategy that survived correction
    for the search you performed. DSR near 0.5 means your winner is
    indistinguishable from the luckiest of N coin flips.

    Args:
        returns: Series of per-period returns for the selected strategy
        n_trials: Total number of strategy variants tested during research.
            Be honest here -- every parameter tweak counts.
        trial_sharpes: Optional list of annualized Sharpe ratios from all
            trials. If omitted, their variance is estimated from the
            selected strategy's own sampling variance, which is a rough
            approximation.
        periods_per_year: Number of return periods in a year

    Returns:
        Deflated Sharpe ratio as a probability in [0, 1]
    """
    sr, skew, kurt, n = _sharpe_moments(returns)
    if np.isnan(sr):
        return np.nan

    if trial_sharpes is not None and len(trial_sharpes) > 1:
        per_period = np.asarray(trial_sharpes, dtype=float) / np.sqrt(periods_per_year)
        variance = float(np.var(per_period, ddof=1))
    else:
        # Fall back on the asymptotic sampling variance of a single Sharpe
        # estimate. Cruder, but better than pretending the search was free.
        variance = (1 - skew * sr + ((kurt - 1) / 4) * sr ** 2) / (n - 1)

    sr_threshold = expected_max_sharpe(n_trials, variance)

    return probabilistic_sharpe_ratio(
        returns,
        benchmark_sharpe=sr_threshold * np.sqrt(periods_per_year),
        periods_per_year=periods_per_year,
    )


def minimum_track_record_length(returns, benchmark_sharpe=0.0, confidence=0.95,
                                periods_per_year=TRADING_DAYS_PER_YEAR):
    """
    Number of periods required before the observed Sharpe can be called
    statistically significant at the requested confidence level.

    Answers "how long do I have to run this before I am allowed to believe
    it?" If the answer exceeds the data you have, your backtest is
    suggestive at best -- regardless of how good the Sharpe looks.

    Args:
        returns: Series of per-period fractional returns
        benchmark_sharpe: Annualized Sharpe ratio to beat
        confidence: Required confidence level, e.g. 0.95
        periods_per_year: Number of return periods in a year

    Returns:
        Required number of periods, or NaN if the observed Sharpe does not
        exceed the benchmark at all (in which case no amount of data helps)
    """
    sr, skew, kurt, n = _sharpe_moments(returns)
    if np.isnan(sr):
        return np.nan

    sr_benchmark = benchmark_sharpe / np.sqrt(periods_per_year)
    edge = sr - sr_benchmark
    if edge <= 0:
        return np.nan  # no observed edge to confirm

    z = stats.norm.ppf(confidence)
    variance_term = 1 - skew * sr + ((kurt - 1) / 4) * sr ** 2
    if variance_term <= 0:
        return np.nan

    return float(1 + variance_term * (z / edge) ** 2)


def summarize(returns, benchmark_returns=None, risk_free_rate=0.0,
              n_trials=1, trial_sharpes=None,
              periods_per_year=TRADING_DAYS_PER_YEAR):
    """
    Compute the full metric suite for a return series.

    Args:
        returns: Series of per-period strategy returns
        benchmark_returns: Optional benchmark return series for alpha, beta,
            and information ratio
        risk_free_rate: Annualized risk-free rate as a fraction
        n_trials: Number of strategy variants tested, for the deflated Sharpe
        trial_sharpes: Optional annualized Sharpe ratios from all trials
        periods_per_year: Number of return periods in a year

    Returns:
        Dict of metric name to value
    """
    r = _clean(returns)

    result = {
        "n_periods": len(r),
        "total_return": float((1 + r).prod() - 1) if not r.empty else np.nan,
        "annualized_return": annualized_return(r, periods_per_year),
        "annualized_volatility": annualized_volatility(r, periods_per_year),
        "sharpe_ratio": sharpe_ratio(r, risk_free_rate, periods_per_year),
        "sortino_ratio": sortino_ratio(r, risk_free_rate, periods_per_year),
        "max_drawdown": max_drawdown(r),
        "calmar_ratio": calmar_ratio(r, periods_per_year),
        "var_95": value_at_risk(r, 0.95),
        "cvar_95": conditional_value_at_risk(r, 0.95),
        "skewness": float(stats.skew(r, bias=False)) if len(r) > 2 else np.nan,
        "excess_kurtosis": float(stats.kurtosis(r, bias=False)) if len(r) > 3 else np.nan,
        "probabilistic_sharpe": probabilistic_sharpe_ratio(
            r, 0.0, periods_per_year
        ),
        "deflated_sharpe": deflated_sharpe_ratio(
            r, n_trials, trial_sharpes, periods_per_year
        ),
        "min_track_record_periods": minimum_track_record_length(
            r, 0.0, 0.95, periods_per_year
        ),
    }

    if benchmark_returns is not None:
        ab = alpha_beta(r, benchmark_returns, risk_free_rate, periods_per_year)
        result["alpha"] = ab["alpha"]
        result["beta"] = ab["beta"]
        result["r_squared"] = ab["r_squared"]
        result["information_ratio"] = information_ratio(
            r, benchmark_returns, periods_per_year
        )

    return result


def format_summary(summary, title="Performance Summary"):
    """
    Render a metric dict as an aligned, human-readable block of text.

    Args:
        summary: Dict produced by summarize()
        title: Heading to print above the metrics

    Returns:
        Formatted multi-line string
    """
    percent_keys = {
        "total_return", "annualized_return", "annualized_volatility",
        "max_drawdown", "var_95", "cvar_95", "alpha",
    }
    labels = {
        "n_periods": "Periods",
        "total_return": "Total return",
        "annualized_return": "Annualized return",
        "annualized_volatility": "Annualized volatility",
        "sharpe_ratio": "Sharpe ratio",
        "sortino_ratio": "Sortino ratio",
        "max_drawdown": "Max drawdown",
        "calmar_ratio": "Calmar ratio",
        "var_95": "VaR (95%)",
        "cvar_95": "CVaR (95%)",
        "skewness": "Skewness",
        "excess_kurtosis": "Excess kurtosis",
        "probabilistic_sharpe": "Probabilistic Sharpe",
        "deflated_sharpe": "Deflated Sharpe",
        "min_track_record_periods": "Min track record (periods)",
        "alpha": "Alpha (annualized)",
        "beta": "Beta",
        "r_squared": "R-squared",
        "information_ratio": "Information ratio",
    }

    lines = [title, "-" * len(title)]
    for key, label in labels.items():
        if key not in summary:
            continue
        value = summary[key]
        if value is None or (isinstance(value, float) and np.isnan(value)):
            rendered = "n/a"
        elif key == "n_periods":
            rendered = f"{int(value)}"
        elif key == "min_track_record_periods":
            rendered = f"{value:,.0f}"
        elif key in percent_keys:
            rendered = f"{value:.2%}"
        else:
            rendered = f"{value:.3f}"
        lines.append(f"  {label:<28}{rendered:>12}")

    return "\n".join(lines)
