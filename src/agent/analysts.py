"""
Analysts
========

Every analyst below implements the same interface -- `analyze(context) ->
Thesis` -- so the eval harness can compare them on equal footing. That
uniformity is the point: an LLM's predictions are only interesting relative
to what a baseline achieves on the same data, at the same horizon, evaluated
the same way.

The baselines are not filler. `AlwaysUpAnalyst` in particular is the bar
that matters most: US equities drift upward over time (the long-run base
rate for a daily "up" close is roughly 53-55%), so any analyst -- LLM or
otherwise -- that cannot beat "always predict up" has demonstrated nothing,
no matter how sophisticated its reasoning reads. If ClaudeAnalyst loses to
AlwaysUpAnalyst on directional accuracy, that is the headline finding, not
a footnote.
"""

from __future__ import annotations

import hashlib
import random
from abc import ABC, abstractmethod

from .context import Context
from .schema import Thesis

DEFAULT_PROMPT_VERSION = "v1"


class BaseAnalyst(ABC):
    """
    Common interface every analyst implements.

    Subclasses own their own source of "intelligence" (a coin flip, a fixed
    rule, a hash-derived pseudo-LLM, or an actual LLM call) but must always
    return a validated Thesis grounded in the given context -- never in
    information the context doesn't contain.
    """

    #: Human-readable name recorded on every Thesis this analyst produces.
    name: str = "BaseAnalyst"

    @abstractmethod
    def analyze(self, context: Context) -> Thesis:
        """
        Produce a thesis from a point-in-time context.

        Args:
            context: Context built by context.build_context(). Must not be
                mutated.

        Returns:
            A validated Thesis.
        """
        raise NotImplementedError

    def _thesis(self, context: Context, **kwargs) -> Thesis:
        """Shared helper: fill in the fields every analyst has to set the
        same way (ticker, as_of, horizon, provenance) so subclasses only
        have to supply the actual prediction fields."""
        kwargs.setdefault("model", "heuristic")
        kwargs.setdefault("prompt_version", DEFAULT_PROMPT_VERSION)
        return Thesis(
            ticker=context.ticker,
            as_of=context.as_of,
            horizon_days=context.horizon_days,
            analyst_name=self.name,
            **kwargs,
        )


class RandomAnalyst(BaseAnalyst):
    """
    Coin-flip baseline: 50/50 direction, fixed confidence of exactly 0.5.

    This is the floor, not a strategy. Confidence of 0.5 means prob_up is
    always 0.5 regardless of the direction drawn, which is the honest
    representation of "no information" -- a random direction with high
    confidence would be a worse baseline, because it would look informative
    on any metric that only checks calibration, not accuracy.

    Seeded so the same (ticker, as_of) always draws the same call across
    runs, which matters for reproducible eval sweeps.
    """

    name = "RandomAnalyst"

    def __init__(self, seed: int | None = None):
        self._seed = seed

    def analyze(self, context: Context) -> Thesis:
        rng = random.Random(self._make_seed(context))
        direction = rng.choice(("up", "down"))
        return self._thesis(
            context,
            direction=direction,
            confidence=0.5,
            expected_move_pct=0.0,
            key_claims=["No directional signal used; call is a coin flip."],
            risks=["This prediction carries no information."],
            evidence=[],
        )

    def _make_seed(self, context: Context) -> int:
        if self._seed is None:
            return random.SystemRandom().randint(0, 2**32 - 1)
        # Derive a per-call seed from the base seed plus (ticker, as_of) so
        # a fixed RandomAnalyst(seed=0) is reproducible across an entire
        # eval sweep without every ticker/date drawing the identical coin.
        key = f"{self._seed}:{context.ticker}:{context.as_of.isoformat()}"
        return int(hashlib.sha256(key.encode()).hexdigest(), 16) % (2**32)


class AlwaysUpAnalyst(BaseAnalyst):
    """
    Always predicts "up". The baseline that matters most.

    US equity indices close up on roughly 53-55% of trading days over long
    samples -- a simple consequence of long-run positive drift, not skill.
    Any analyst, LLM-based or otherwise, that cannot beat this on
    directional accuracy has not demonstrated forecasting ability; it has
    at best rediscovered that stocks go up more often than they go down.
    Every evaluation report this package produces should show this baseline
    next to the analyst under test, not as an afterthought.

    Confidence is fixed slightly above the floor (0.55) rather than at 1.0,
    matching the actual historical base rate rather than overclaiming
    certainty the strategy does not have.
    """

    name = "AlwaysUpAnalyst"
    BASE_RATE_CONFIDENCE = 0.55

    def analyze(self, context: Context) -> Thesis:
        return self._thesis(
            context,
            direction="up",
            confidence=self.BASE_RATE_CONFIDENCE,
            expected_move_pct=round(0.05 * context.horizon_days, 2),
            key_claims=[
                "No stock-specific signal used; equities drift upward on "
                "the majority of trading days over the long run."
            ],
            risks=["Underperforms in any downtrend or bear regime."],
            evidence=[],
        )


class MomentumAnalyst(BaseAnalyst):
    """
    Predicts continuation of the recent trend.

    Direction follows the sign of the trailing 21-day return (roughly one
    trading month); confidence scales with how strong that trend is,
    clamped to [0.5, 0.95] so it never claims near-certainty from a
    momentum signal alone. Falls back to the 5-day return if 21-day history
    is not yet available (early in a series).
    """

    name = "MomentumAnalyst"
    MAX_CONFIDENCE = 0.95
    #: Trend-strength scaling: a trailing move of this magnitude (in
    #: percent) maps to maximum confidence. Chosen so a "normal" strong
    #: monthly move (~10%) sits well inside the confidence band rather
    #: than immediately saturating it.
    SATURATION_MOVE_PCT = 15.0

    def analyze(self, context: Context) -> Thesis:
        trend_pct = context.recent_returns.get("21d")
        window_label = "21d"
        if trend_pct is None:
            trend_pct = context.recent_returns.get("5d")
            window_label = "5d"
        if trend_pct is None:
            trend_pct = 0.0
            window_label = None

        direction = "up" if trend_pct >= 0 else "down"
        strength = min(abs(trend_pct) / self.SATURATION_MOVE_PCT, 1.0)
        confidence = 0.5 + strength * (self.MAX_CONFIDENCE - 0.5)

        claims = []
        if window_label:
            claims.append(
                f"Trailing {window_label} return is {trend_pct:+.2f}%, "
                f"predicting continuation."
            )
        else:
            claims.append("Insufficient trailing history; defaulting to no-trend call.")

        return self._thesis(
            context,
            direction=direction,
            confidence=round(confidence, 4),
            expected_move_pct=round(trend_pct * (context.horizon_days / 21.0), 2)
            if window_label == "21d"
            else round(trend_pct * (context.horizon_days / 5.0), 2)
            if window_label == "5d"
            else 0.0,
            key_claims=claims,
            risks=["Momentum can reverse sharply, especially after extended runs."],
            evidence=[f"recent_returns={context.recent_returns}"],
        )


class MeanReversionAnalyst(BaseAnalyst):
    """
    Predicts reversal of the recent trend -- the mirror image of
    MomentumAnalyst, included for contrast.

    Direction is the *opposite* of the trailing 21-day trend; confidence
    scales with RSI's distance from neutral (50) when available, since RSI
    is the indicator most directly built to flag overbought/oversold
    conditions, and falls back to trend-strength scaling otherwise.
    """

    name = "MeanReversionAnalyst"
    MAX_CONFIDENCE = 0.95

    def analyze(self, context: Context) -> Thesis:
        trend_pct = context.recent_returns.get("21d") or context.recent_returns.get("5d") or 0.0
        # Reversal: fade the trend.
        direction = "down" if trend_pct >= 0 else "up"

        rsi = context.indicators.get("RSI")
        if rsi is not None:
            # RSI runs 0-100 with 50 neutral; distance from neutral, scaled
            # to [0, 1], drives confidence directly.
            strength = min(abs(rsi - 50) / 50.0, 1.0)
            claim = f"RSI is {rsi:.1f}, indicating {'overbought' if rsi > 50 else 'oversold'} conditions."
        else:
            strength = min(abs(trend_pct) / 15.0, 1.0)
            claim = f"Trailing return is {trend_pct:+.2f}%; fading the move."

        confidence = 0.5 + strength * (self.MAX_CONFIDENCE - 0.5)

        return self._thesis(
            context,
            direction=direction,
            confidence=round(confidence, 4),
            expected_move_pct=round(-trend_pct * 0.5, 2),
            key_claims=[claim],
            risks=["Trends can persist longer than a reversion signal expects."],
            evidence=[f"RSI={rsi}", f"recent_returns={context.recent_returns}"],
        )


class MockLLMAnalyst(BaseAnalyst):
    """
    Deterministic pseudo-LLM.

    Produces theses that are varied and internally plausible-looking (a
    real direction call, a magnitude, several claims drawn from the actual
    context) without calling any API. Every field is derived from a hash of
    the context, so the same context always produces the same thesis --
    this is what makes the whole pipeline runnable and testable with no API
    key, and it is the default analyst for exactly that reason.

    "Deterministic" is the operative word: this is not trying to be a good
    forecaster, only a stand-in that exercises every code path (schema
    validation, storage, scoring) the way a real LLM analyst would.
    """

    name = "MockLLMAnalyst"

    _CLAIM_TEMPLATES = (
        "Price is {pct_high:+.1f}% from its 52-week high, suggesting {high_read}.",
        "RSI reads {rsi:.1f}, which is {rsi_read}.",
        "MACD histogram is {macd_hist:.4f}, indicating {macd_read} momentum.",
        "Trailing 21-day return is {r21:+.2f}%.",
        "Realized volatility (21d, annualized) is {vol:.1f}%.",
    )

    def analyze(self, context: Context) -> Thesis:
        digest = hashlib.sha256(
            f"{context.ticker}|{context.as_of.isoformat()}|{context.horizon_days}".encode()
        ).digest()
        rng = random.Random(digest)

        # Let the hash's low bits pick the direction so it is still
        # deterministic, but bias it slightly using real context (a "mock"
        # LLM that ignored the data entirely wouldn't exercise the claim
        # templates meaningfully).
        rsi = context.indicators.get("RSI")
        macd_hist = context.indicators.get("MACD_Histogram")
        pct_high = context.pct_from_52w_high
        r21 = context.recent_returns.get("21d")
        vol = context.realized_vol_21d

        lean_up_votes = 0
        lean_down_votes = 0
        if rsi is not None:
            lean_down_votes += rsi > 65
            lean_up_votes += rsi < 35
        if macd_hist is not None:
            lean_up_votes += macd_hist > 0
            lean_down_votes += macd_hist <= 0
        if r21 is not None:
            lean_up_votes += r21 > 0
            lean_down_votes += r21 <= 0

        if lean_up_votes == lean_down_votes:
            direction = rng.choice(("up", "down"))
        else:
            direction = "up" if lean_up_votes > lean_down_votes else "down"

        confidence = round(0.5 + rng.random() * 0.4, 4)  # [0.5, 0.9)
        expected_move_pct = round(
            (1 if direction == "up" else -1) * rng.uniform(0.5, 4.0), 2
        )

        claims = [
            self._CLAIM_TEMPLATES[0].format(
                pct_high=pct_high if pct_high is not None else 0.0,
                high_read="fading momentum near highs" if (pct_high or 0) > -2 else "room to run before resistance",
            ),
        ]
        if rsi is not None:
            claims.append(
                self._CLAIM_TEMPLATES[1].format(
                    rsi=rsi,
                    rsi_read="overbought" if rsi > 65 else "oversold" if rsi < 35 else "neutral",
                )
            )
        if macd_hist is not None:
            claims.append(
                self._CLAIM_TEMPLATES[2].format(
                    macd_hist=macd_hist,
                    macd_read="positive" if macd_hist > 0 else "negative",
                )
            )
        if r21 is not None:
            claims.append(self._CLAIM_TEMPLATES[3].format(r21=r21))

        risks = [
            "This is a deterministic mock, not a real forecast; treat "
            "results as a pipeline test fixture, not investment advice.",
        ]
        evidence = []
        if vol is not None:
            evidence.append(self._CLAIM_TEMPLATES[4].format(vol=vol))
        evidence.append(f"indicators={context.indicators}")

        return self._thesis(
            context,
            direction=direction,
            confidence=confidence,
            expected_move_pct=expected_move_pct,
            key_claims=claims,
            risks=risks,
            evidence=evidence,
            model="mock-llm-v1",
        )


class ClaudeAnalyst(BaseAnalyst):
    """
    The real analyst: calls the Anthropic API and parses a structured
    thesis out of the response.

    The `anthropic` package is an optional dependency (see requirements.txt)
    and no API key is configured in this environment by default. Both the
    import and the client construction happen lazily, inside `analyze()`,
    specifically so that importing this module -- and running the rest of
    the test suite -- never requires the SDK or a key. If either is
    missing, `analyze()` raises a clear, actionable error instead of an
    opaque ImportError or authentication stack trace.
    """

    name = "ClaudeAnalyst"
    DEFAULT_MODEL = "claude-sonnet-5"

    # Structured-output schemas do not accept numeric bounds: sending
    # `minimum`/`maximum` on a number returns
    #     400 output_config.format.schema: For 'number' type, properties
    #     maximum, minimum are not supported
    # so `confidence` is declared as a bare number and its [0.5, 1.0] range
    # is enforced client-side instead (see _normalize_confidence and
    # Thesis.__post_init__). The prompt still states the range, which is
    # what actually steers the model; the schema only guarantees the shape.
    OUTPUT_SCHEMA = {
        "type": "object",
        "properties": {
            "direction": {"type": "string", "enum": ["up", "down"]},
            "confidence": {"type": "number"},
            "expected_move_pct": {"type": "number"},
            "key_claims": {"type": "array", "items": {"type": "string"}},
            "risks": {"type": "array", "items": {"type": "string"}},
            "evidence": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "direction", "confidence", "expected_move_pct",
            "key_claims", "risks", "evidence",
        ],
        "additionalProperties": False,
    }

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        max_retries: int = 2,
        prompt_version: str = "claude-v1",
    ):
        self.model = model
        self.api_key = api_key
        self.max_retries = max_retries
        self.prompt_version = prompt_version

    def analyze(self, context: Context) -> Thesis:
        """
        Args:
            context: Point-in-time context to analyze.

        Returns:
            A validated Thesis parsed from the model's structured output.

        Raises:
            ImportError: If the `anthropic` package is not installed.
            RuntimeError: If no API key is available, or if the model's
                response could not be parsed into a valid Thesis after
                `max_retries` attempts.
        """
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError(
                "ClaudeAnalyst requires the `anthropic` package, which is an "
                "optional dependency of this project (see the commented-out "
                "line in requirements.txt). Install it with:\n\n"
                "    pip install anthropic>=0.40.0\n\n"
                "Every other analyst in this module works without it."
            ) from exc

        try:
            client = anthropic.Anthropic(api_key=self.api_key)
        except anthropic.AnthropicError as exc:
            raise RuntimeError(
                "Could not construct an Anthropic client. Set the "
                "ANTHROPIC_API_KEY environment variable, or pass "
                "api_key=... explicitly to ClaudeAnalyst()."
            ) from exc

        prompt = self._build_prompt(context)

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = client.messages.create(
                    model=self.model,
                    max_tokens=1024,
                    system=(
                        "You are a disciplined equity research analyst. "
                        "You only use the evidence provided in the prompt -- "
                        "you have no other information about this ticker "
                        "or date. Every claim you make must be falsifiable "
                        "and checkable against what actually happens."
                    ),
                    messages=[{"role": "user", "content": prompt}],
                    output_config={
                        "format": {"type": "json_schema", "schema": self.OUTPUT_SCHEMA}
                    },
                )
            except anthropic.AuthenticationError as exc:
                raise RuntimeError(
                    "Anthropic API authentication failed. Check that "
                    "ANTHROPIC_API_KEY is set to a valid key."
                ) from exc
            except anthropic.APIConnectionError as exc:
                raise RuntimeError(
                    "Could not reach the Anthropic API (network error). "
                    f"Underlying error: {exc}"
                ) from exc
            except anthropic.APIStatusError as exc:
                raise RuntimeError(
                    f"Anthropic API returned an error (status "
                    f"{exc.status_code}): {exc.message}"
                ) from exc

            try:
                return self._parse_response(response, context)
            except (ValueError, KeyError) as exc:
                last_error = exc
                continue

        raise RuntimeError(
            f"Failed to parse a valid Thesis from the model's response after "
            f"{self.max_retries + 1} attempts. Last error: {last_error}"
        )

    def _build_prompt(self, context: Context) -> str:
        return (
            f"{context.to_prompt_text()}\n\n"
            "Based only on the evidence above, produce a directional thesis "
            f"for {context.ticker} over the next {context.horizon_days} "
            "trading days. State falsifiable claims -- things that will "
            "provably turn out true or false -- not vague sentiment."
        )

    @staticmethod
    def _normalize_confidence(direction, confidence):
        """
        Coerce a (direction, confidence) pair into the canonical form where
        confidence always sits in [0.5, 1.0].

        A model that answers "up" with confidence 0.3 has not given an
        invalid answer, it has given a coherent one in the wrong frame: it
        believes the move is more likely down, at 0.7. Flipping the pair
        preserves exactly that belief, which is the number every downstream
        metric consumes via `Thesis.prob_up`. Discarding the response and
        retrying would instead throw away a usable prediction and bias the
        sample toward whatever the model happens to phrase conventionally.

        Args:
            direction: "up" or "down" as returned by the model
            confidence: The model's stated confidence, any value in [0, 1]

        Returns:
            Tuple of (direction, confidence) with confidence in [0.5, 1.0]

        Raises:
            ValueError: If confidence falls outside [0, 1] entirely, which
                is not a frame problem but a malformed answer
        """
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(
                f"confidence {confidence} is outside [0, 1]; not a probability"
            )

        if confidence < 0.5:
            flipped = "down" if direction == "up" else "up"
            return flipped, 1.0 - confidence

        return direction, confidence

    def _parse_response(self, response, context: Context) -> Thesis:
        import json

        text_blocks = [block.text for block in response.content if block.type == "text"]
        if not text_blocks:
            raise ValueError("model response contained no text content")

        payload = json.loads(text_blocks[0])
        direction, confidence = self._normalize_confidence(
            payload["direction"], payload["confidence"]
        )

        return Thesis(
            ticker=context.ticker,
            as_of=context.as_of,
            horizon_days=context.horizon_days,
            direction=direction,
            confidence=confidence,
            expected_move_pct=payload["expected_move_pct"],
            key_claims=payload.get("key_claims", []),
            risks=payload.get("risks", []),
            evidence=payload.get("evidence", []),
            analyst_name=self.name,
            model=self.model,
            prompt_version=self.prompt_version,
        )
