"""
Thesis Schema
=============

Why a structured prediction format at all
------------------------------------------
"I think NVDA goes up" is not a claim you can score. It has no horizon (up by
when?), no magnitude (up how much?), no falsifiable content (what would prove
it wrong?), and no timestamp separating what was known from what was hoped.
An LLM asked to "analyze this stock" will happily produce a page of fluent,
unfalsifiable prose that sounds like analysis and resolves to nothing.

`Thesis` forces every prediction into a shape that can later be checked
against reality: a specific ticker, a specific date the call was made, a
specific horizon, a specific direction, and a confidence the scoring code can
turn into a probability. `key_claims` exists separately from `evidence` and
`risks` for the same reason -- claims are the things that should be checked
against what actually happened; evidence and risks are the analyst's
reasoning, not the object being graded.

`__post_init__` validates on construction rather than leaving bad data to be
discovered at scoring time, weeks later, mixed in with a hundred other
predictions.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date, datetime

VALID_DIRECTIONS = ("up", "down")
MIN_CONFIDENCE = 0.5
MAX_CONFIDENCE = 1.0


@dataclass
class Thesis:
    """
    A single, falsifiable, timestamped prediction about one ticker.

    Attributes:
        ticker: Symbol the prediction is about (e.g. "AAPL")
        as_of: Date the prediction was made. Everything the analyst saw to
            produce this thesis must be dated on or before this day --
            see context.py for how that constraint is enforced upstream.
        horizon_days: Number of trading days after `as_of` the prediction
            resolves over. Must be positive; a prediction with no horizon
            can never be marked right or wrong.
        direction: "up" or "down" -- the predicted sign of the move.
        confidence: Confidence in `direction`, in [0.5, 1.0]. The floor at
            0.5 is deliberate: below 0.5 confidence in "up" is just
            confidence in "down" restated, so the (direction, confidence)
            pair would stop being a unique representation of a belief.
        expected_move_pct: Expected magnitude of the move over the horizon,
            as a signed percentage (e.g. 3.5 for "+3.5%", -2.0 for "-2%").
            Signed so it can be cross-checked against `direction` --
            a thesis claiming "up" with a negative expected move is
            internally inconsistent, which is exactly the kind of thing a
            structured format should make detectable.
        key_claims: Falsifiable statements the thesis rests on (e.g. "RSI
            is below 30, indicating oversold conditions"). These are what
            evaluation should eventually check, not just the direction call.
        risks: Named ways the thesis could be wrong.
        evidence: Specific facts from the context that motivated the call
            (indicator values, price levels, news items).
        analyst_name: Which analyst produced this (e.g. "MockLLMAnalyst").
        model: Underlying model identifier, e.g. "claude-sonnet-5" or
            "heuristic" for non-LLM analysts. Kept distinct from
            `analyst_name` because the same analyst class can be
            re-pointed at different models.
        prompt_version: Version tag for the prompt/logic that produced this
            thesis, so a later prompt change doesn't retroactively blur
            which predictions were made under which methodology.
    """

    ticker: str
    as_of: date
    horizon_days: int
    direction: str
    confidence: float
    expected_move_pct: float
    key_claims: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    analyst_name: str = "unknown"
    model: str = "unknown"
    prompt_version: str = "v1"

    def __post_init__(self):
        """
        Validate on construction.

        Raises:
            ValueError: If direction is not "up"/"down", confidence is
                outside [0.5, 1.0], or horizon_days is not positive.
        """
        if self.direction not in VALID_DIRECTIONS:
            raise ValueError(
                f"direction must be one of {VALID_DIRECTIONS}, got {self.direction!r}"
            )
        if not (MIN_CONFIDENCE <= self.confidence <= MAX_CONFIDENCE):
            raise ValueError(
                f"confidence must be in [{MIN_CONFIDENCE}, {MAX_CONFIDENCE}], "
                f"got {self.confidence}"
            )
        if self.horizon_days <= 0:
            raise ValueError(f"horizon_days must be positive, got {self.horizon_days}")

        # Coerce a string as_of (e.g. from JSON) into a real date so every
        # downstream consumer can rely on it being a date, not sometimes a
        # string and sometimes a date depending on where the Thesis came from.
        if isinstance(self.as_of, str):
            self.as_of = date.fromisoformat(self.as_of)
        elif isinstance(self.as_of, datetime):
            self.as_of = self.as_of.date()

    @property
    def prob_up(self) -> float:
        """
        Convert (direction, confidence) into a single probability of upward
        movement.

        Every scoring metric downstream -- Brier score, log loss, calibration
        curves -- needs a single number in [0, 1] to compare against the
        realized outcome. Storing direction and confidence separately in the
        schema keeps the analyst's output human-readable ("up, 70% confident"
        reads naturally; "probability 0.70" does not, for a "down" call), but
        every consumer that scores predictions wants the unified form.

        Returns:
            Probability the ticker finishes up over the horizon, in [0, 1].
        """
        if self.direction == "up":
            return self.confidence
        return 1.0 - self.confidence

    def to_dict(self) -> dict:
        """
        Serialize to a plain dict with JSON-safe values (date -> ISO string).

        Returns:
            Dict representation of this thesis.
        """
        data = asdict(self)
        data["as_of"] = self.as_of.isoformat()
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "Thesis":
        """
        Reconstruct a Thesis from a dict produced by `to_dict` (or any dict
        with equivalent keys).

        Args:
            data: Dict with the same keys as `to_dict()`'s output. Extra
                keys are ignored so a slightly wider row (e.g. a SQLite
                result carrying outcome columns) can be passed directly.

        Returns:
            A validated Thesis instance.
        """
        field_names = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in field_names}
        return cls(**filtered)

    def to_json(self) -> str:
        """
        Serialize to a JSON string.

        Returns:
            JSON string representation of this thesis.
        """
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_json(cls, payload: str) -> "Thesis":
        """
        Reconstruct a Thesis from a JSON string produced by `to_json`.

        Args:
            payload: JSON string.

        Returns:
            A validated Thesis instance.

        Raises:
            json.JSONDecodeError: If `payload` is not valid JSON.
            ValueError: If the decoded object fails Thesis validation.
        """
        return cls.from_dict(json.loads(payload))
