"""
Agentic Research-Analyst Framework
===================================

An LLM analyst produces structured, falsifiable predictions about stocks
(schema.Thesis) from a strictly point-in-time evidence packet
(context.build_context). Every prediction is logged to an append-only store
(store.py) before anything about the outcome is known, so it can later be
scored honestly against what actually happened.

The value proposition here is not "an AI that picks stocks" -- it is a
system that measures, without the ability to fudge the record after the
fact, whether an AI can pick stocks. The eval harness that consumes this
package's output is built to let the answer be no.

Modules:
    schema:   The Thesis dataclass -- the structured prediction format.
    context:  Point-in-time evidence packet construction. Read this one
              first; it is the module the whole package's honesty depends
              on.
    analysts: BaseAnalyst and its implementations, from a coin flip up to
              a real Claude-backed analyst.
    store:    Append-only SQLite prediction log.
    runner:   Orchestration -- walk dates, build context, call the
              analyst, log the result. Also the CLI entry point.
"""

from .analysts import (
    AlwaysUpAnalyst,
    BaseAnalyst,
    ClaudeAnalyst,
    MeanReversionAnalyst,
    MockLLMAnalyst,
    MomentumAnalyst,
    RandomAnalyst,
)
from .context import Context, assert_no_lookahead, build_context
from .schema import Thesis

__all__ = [
    "Thesis",
    "Context",
    "build_context",
    "assert_no_lookahead",
    "BaseAnalyst",
    "RandomAnalyst",
    "AlwaysUpAnalyst",
    "MomentumAnalyst",
    "MeanReversionAnalyst",
    "MockLLMAnalyst",
    "ClaudeAnalyst",
]
