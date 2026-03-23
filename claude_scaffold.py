"""Claude API scaffold — Sonnet 4.6 extended thinking + Pydantic structured output."""

import json
from typing import TypeVar

from anthropic import Anthropic
from pydantic import BaseModel, Field

T = TypeVar("T", bound=BaseModel)

client = Anthropic()  # reads ANTHROPIC_API_KEY from env

MODEL = "claude-sonnet-4-6-20250514"
THINKING_BUDGET = 10_000
MAX_TOKENS = 16_000  # must exceed budget_tokens + expected output


# ── Core ─────────────────────────────────────────────────────────────────


def schema_to_tool(cls: type[T]) -> dict:
    """Pydantic model -> Anthropic tool definition."""
    schema = cls.model_json_schema()
    return {
        "name": cls.__name__,
        "description": schema.get("description", cls.__name__),
        "input_schema": schema,
    }


def call(
    prompt: str,
    schema: type[T],
    *,
    system: str = "Respond using the provided tool.",
    thinking_budget: int = THINKING_BUDGET,
    max_tokens: int = MAX_TOKENS,
) -> tuple[T, str | None]:
    """Call Claude with extended thinking, force structured output via tool_use.

    Returns (parsed_result, thinking_text).
    """
    response = client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        thinking={"type": "enabled", "budget_tokens": thinking_budget},
        system=system,
        tools=[schema_to_tool(schema)],
        tool_choice={"type": "tool", "name": schema.__name__},
        messages=[{"role": "user", "content": prompt}],
    )

    thinking_text = None
    result = None

    for block in response.content:
        if block.type == "thinking":
            thinking_text = block.thinking
        elif block.type == "tool_use":
            result = schema.model_validate(block.input)

    if result is None:
        raise ValueError(f"No tool_use block in response: {response.content}")

    return result, thinking_text


def call_raw(
    prompt: str,
    *,
    system: str = "",
    thinking_budget: int = THINKING_BUDGET,
    max_tokens: int = MAX_TOKENS,
) -> tuple[str, str | None]:
    """Call without structured output. Returns (text, thinking_text)."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        thinking={"type": "enabled", "budget_tokens": thinking_budget},
        **({"system": system} if system else {}),
        messages=[{"role": "user", "content": prompt}],
    )

    thinking_text = None
    text = ""

    for block in response.content:
        if block.type == "thinking":
            thinking_text = block.thinking
        elif block.type == "text":
            text += block.text

    return text, thinking_text


# ── Your schemas ─────────────────────────────────────────────────────────


class Analysis(BaseModel):
    """Structured analysis of a claim."""

    claim: str = Field(description="Core claim or thesis")
    evidence: list[str] = Field(description="Supporting evidence")
    counterarguments: list[str] = Field(description="Key counterarguments")
    confidence: float = Field(ge=0, le=1, description="Confidence 0-1")


# ── Usage ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    result, thinking = call(
        "Does extended thinking improve structured output quality in LLMs?",
        Analysis,
    )

    if thinking:
        print(f"[thinking] {len(thinking)} chars")
    print(result.model_dump_json(indent=2))
