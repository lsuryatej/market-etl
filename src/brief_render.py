"""
Daily Portfolio Brief: Rendering
==================================

brief.py builds plain data structures; this module turns them into text a
person actually reads. Two renderers, `render_markdown` and `render_text`,
share the same section order and the same underlying numbers, so the choice
between them is purely about output medium (a file to check into notes vs.
a terminal), not about content.

Ordering follows one rule: lead with what changed and what needs attention,
push reference tables below it. A reader should be able to stop after the
first section on a quiet day and not miss anything that mattered.

This module never issues an instruction. A crossed MACD line is rendered as
"MACD crossed above signal," never as "buy" or "consider buying" -- the
underlying data from brief.py is already phrased this way, and every string
built here follows the same discipline. Every rendered brief ends with a
standing note that it is informational, not advice.
"""

from __future__ import annotations

import numpy as np

DISCLAIMER = (
    "This brief is informational only. It describes what changed in the "
    "data available at the time it was generated; it is not investment "
    "advice, and nothing in it is a recommendation to buy, sell, or hold "
    "any security. Signals and theses are provisional and can reverse "
    "before any horizon they reference has elapsed."
)


def _is_missing(value):
    return value is None or (isinstance(value, float) and np.isnan(value))


def _fmt_pct(value, digits=2):
    if _is_missing(value):
        return "n/a"
    return f"{value:+.{digits}%}"


def _fmt_num(value, digits=2):
    if _is_missing(value):
        return "n/a"
    return f"{value:.{digits}f}"


def _fmt_signed(value, digits=2):
    if _is_missing(value):
        return "n/a"
    return f"{value:+.{digits}f}"


# ---------------------------------------------------------------------------
# Attention (lead section, shared logic, format-agnostic bullet text)
# ---------------------------------------------------------------------------

def _attention_bullets(brief):
    """
    Build the lead bullets: the handful of facts worth reading even if
    nothing else in the brief gets opened today.
    """
    movers = brief.get("movers") or []
    signals = brief.get("signals") or []
    portfolio = brief.get("portfolio")
    theses = brief.get("theses") or []

    bullets = []

    if movers:
        top = movers[0]
        bullets.append(
            f"Biggest standardized move: {top['ticker']} {_fmt_pct(top['move_pct'])} "
            f"({_fmt_signed(top['std_move'])} standard deviations versus its own "
            "recent volatility)."
        )

    if signals:
        nearest = signals[0]
        bullets.append(f"Closest to triggering: {nearest['description']}")

    if portfolio is not None:
        dd = portfolio.get("current_drawdown")
        eff_n = portfolio.get("effective_n")
        bullets.append(
            f"Portfolio is {_fmt_pct(dd)} from its recent peak "
            f"(effective holdings: {_fmt_num(eff_n)})."
        )
        contributors = portfolio.get("top_risk_contributors") or []
        if contributors:
            lead = contributors[0]
            bullets.append(
                f"Largest risk contributor: {lead['ticker']} "
                f"({_fmt_num(lead['contribution'], 4)})."
            )

    if theses:
        nearest_thesis = theses[0]
        bullets.append(
            f"{len(theses)} open thesis/theses in progress (provisional); nearest "
            f"resolves in {nearest_thesis['days_remaining']} trading day(s): "
            f"{nearest_thesis['ticker']} ({nearest_thesis['direction']}, "
            f"tracking {nearest_thesis['tracking']})."
        )

    if not bullets:
        bullets.append(
            "Quiet day: no notable movers, no signals near trigger, no portfolio "
            "configured, and no open theses."
        )

    return bullets


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

def _md_movers_table(movers):
    if not movers:
        return ["No notable movers."]
    lines = [
        "| Ticker | Move | Std Move | Daily Vol |",
        "|---|---|---|---|",
    ]
    for m in movers:
        lines.append(
            f"| {m['ticker']} | {_fmt_pct(m['move_pct'])} | "
            f"{_fmt_signed(m['std_move'])} | {_fmt_pct(m['daily_vol'])} |"
        )
    return lines


def _md_signals_table(signals):
    if not signals:
        return ["No signals near trigger."]
    lines = [
        "| Ticker | Strategy | Distance | Detail |",
        "|---|---|---|---|",
    ]
    for s in signals:
        lines.append(
            f"| {s['ticker']} | {s['strategy']} | {s['distance']:.3f} | "
            f"{s['description']} |"
        )
    return lines


def _md_portfolio_block(portfolio):
    if portfolio is None:
        return ["No portfolio configured."]

    lines = [
        f"- Holdings: {portfolio.get('n_assets')} "
        f"(effective N: {_fmt_num(portfolio.get('effective_n'))})",
        f"- Annualized volatility: {_fmt_pct(portfolio.get('annualized_volatility'))}",
        f"- Current drawdown: {_fmt_pct(portfolio.get('current_drawdown'))} "
        f"(worst on record: {_fmt_pct(portfolio.get('max_drawdown'))})",
        f"- VaR (95%): {_fmt_pct(portfolio.get('var'))}   "
        f"CVaR (95%): {_fmt_pct(portfolio.get('cvar'))}",
        f"- Mean pairwise correlation: {_fmt_num(portfolio.get('mean_correlation'))}",
    ]
    if "beta" in portfolio:
        lines.append(f"- Beta vs benchmark: {_fmt_num(portfolio.get('beta'))}")

    lines.append("")
    lines.append("Top risk contributors:")
    contributors = portfolio.get("top_risk_contributors") or []
    if not contributors:
        lines.append("- n/a")
    else:
        for c in contributors:
            lines.append(f"- {c['ticker']}: {_fmt_num(c['contribution'], 4)}")
    return lines


def _md_theses_table(theses):
    if not theses:
        return ["No open theses."]

    lines = [
        "Provisional: these are in-progress predictions, not resolved outcomes. "
        "A move tracking toward or against the call today is not a score -- "
        "only the realized outcome at the end of the horizon is.",
        "",
        "| Ticker | Direction | Confidence | Days Elapsed/Remaining | Move So Far | Tracking |",
        "|---|---|---|---|---|---|",
    ]
    for t in theses:
        lines.append(
            f"| {t['ticker']} | {t['direction']} | {t['confidence']:.2f} | "
            f"{t['days_elapsed']}/{t['days_remaining']} | "
            f"{_fmt_pct(t['move_so_far'])} | {t['tracking']} |"
        )
    return lines


def render_markdown(brief):
    """
    Render a brief dict (from brief.generate_brief, or any dict with the
    same shape) as a scannable markdown document.

    Section order is deliberate: Attention first (what a reader needs even
    if they read nothing else), then the reference tables lower down.

    Args:
        brief: Dict with keys as_of, movers, signals, portfolio, theses.
            Missing keys are treated as empty/None so a partially built
            brief still renders.

    Returns:
        A markdown string, always non-empty (even for an entirely empty
        brief, which renders as a quiet-day notice plus the standing
        disclaimer).
    """
    as_of = brief.get("as_of")
    title = f"# Daily Portfolio Brief -- {as_of}" if as_of else "# Daily Portfolio Brief"

    lines = [title, ""]

    lines.append("## Attention")
    for bullet in _attention_bullets(brief):
        lines.append(f"- {bullet}")
    lines.append("")

    lines.append("## Movers")
    lines.extend(_md_movers_table(brief.get("movers") or []))
    lines.append("")

    lines.append("## Signals Near Trigger")
    lines.extend(_md_signals_table(brief.get("signals") or []))
    lines.append("")

    lines.append("## Portfolio Snapshot")
    lines.extend(_md_portfolio_block(brief.get("portfolio")))
    lines.append("")

    lines.append("## Open Theses (provisional)")
    lines.extend(_md_theses_table(brief.get("theses") or []))
    lines.append("")

    lines.append("---")
    lines.append("")
    lines.append(DISCLAIMER)

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Plain text
# ---------------------------------------------------------------------------

def _text_header(title):
    return [title.upper(), "-" * len(title)]


def _text_movers(movers):
    if not movers:
        return ["No notable movers."]
    lines = []
    for m in movers:
        lines.append(
            f"  {m['ticker']:<8} move {_fmt_pct(m['move_pct']):>9}   "
            f"std move {_fmt_signed(m['std_move']):>7}   "
            f"daily vol {_fmt_pct(m['daily_vol'])}"
        )
    return lines


def _text_signals(signals):
    if not signals:
        return ["No signals near trigger."]
    lines = []
    for s in signals:
        lines.append(f"  [{s['strategy']}] distance {s['distance']:.3f}  {s['description']}")
    return lines


def _text_portfolio(portfolio):
    if portfolio is None:
        return ["No portfolio configured."]

    lines = [
        f"  Holdings: {portfolio.get('n_assets')}  "
        f"(effective N: {_fmt_num(portfolio.get('effective_n'))})",
        f"  Annualized volatility: {_fmt_pct(portfolio.get('annualized_volatility'))}",
        f"  Current drawdown: {_fmt_pct(portfolio.get('current_drawdown'))}  "
        f"(worst on record: {_fmt_pct(portfolio.get('max_drawdown'))})",
        f"  VaR (95%): {_fmt_pct(portfolio.get('var'))}   "
        f"CVaR (95%): {_fmt_pct(portfolio.get('cvar'))}",
    ]
    if "beta" in portfolio:
        lines.append(f"  Beta vs benchmark: {_fmt_num(portfolio.get('beta'))}")

    lines.append("  Top risk contributors:")
    contributors = portfolio.get("top_risk_contributors") or []
    if not contributors:
        lines.append("    n/a")
    else:
        for c in contributors:
            lines.append(f"    {c['ticker']:<8} {_fmt_num(c['contribution'], 4)}")
    return lines


def _text_theses(theses):
    if not theses:
        return ["No open theses."]
    lines = [
        "  Provisional: in-progress predictions, not resolved outcomes.",
    ]
    for t in theses:
        lines.append(
            f"  {t['ticker']:<8} {t['direction']:<5} conf {t['confidence']:.2f}  "
            f"day {t['days_elapsed']}/{t['days_elapsed'] + t['days_remaining']}  "
            f"move {_fmt_pct(t['move_so_far'])}  tracking {t['tracking']}"
        )
    return lines


def render_text(brief):
    """
    Render a brief dict as plain text for a terminal, mirroring
    render_markdown's section order and content without markdown syntax.

    Args:
        brief: Dict with keys as_of, movers, signals, portfolio, theses.
            Missing keys are treated as empty/None so a partially built
            brief still renders.

    Returns:
        A plain-text string, always non-empty.
    """
    as_of = brief.get("as_of")
    title = f"Daily Portfolio Brief -- {as_of}" if as_of else "Daily Portfolio Brief"

    lines = [title, "=" * len(title), ""]

    lines.extend(_text_header("Attention"))
    for bullet in _attention_bullets(brief):
        lines.append(f"  * {bullet}")
    lines.append("")

    lines.extend(_text_header("Movers"))
    lines.extend(_text_movers(brief.get("movers") or []))
    lines.append("")

    lines.extend(_text_header("Signals Near Trigger"))
    lines.extend(_text_signals(brief.get("signals") or []))
    lines.append("")

    lines.extend(_text_header("Portfolio Snapshot"))
    lines.extend(_text_portfolio(brief.get("portfolio")))
    lines.append("")

    lines.extend(_text_header("Open Theses (provisional)"))
    lines.extend(_text_theses(brief.get("theses") or []))
    lines.append("")

    lines.append("-" * 70)
    lines.append(DISCLAIMER)

    return "\n".join(lines) + "\n"
