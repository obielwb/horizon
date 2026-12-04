"""The scripted LLM must behave like a real CrewAI model for the parts that matter."""

from __future__ import annotations

import pytest

from horizon.domain.models import MarketReport
from horizon.fake_llm import (
    CONTEXT_HEADER,
    FEEDBACK_HEADER,
    ScriptedLLM,
    Turn,
    act,
    finish,
    json_objects,
)


def turn(*messages: dict[str, str]) -> Turn:
    return Turn(task="t", agent="a", messages=tuple(messages))


def test_act_and_finish_follow_the_react_format() -> None:
    assert act("web_search", "Look.", query="ai") == (
        'Thought: Look.\nAction: web_search\nAction Input: {"query": "ai"}'
    )
    answer = finish(MarketReport(summary="s"))
    assert answer.startswith("Thought: I now know the final answer\nFinal Answer: {")
    assert json_objects(answer) == [{"summary": "s", "findings": []}]


def test_json_objects_skips_broken_json() -> None:
    assert json_objects('x {"a": 1} {broken {"b": [1, {"c": 2}]}') == [
        {"a": 1},
        {"b": [1, {"c": 2}]},
    ]


def test_turn_reads_observations_sources_context_and_feedback() -> None:
    t = turn(
        {
            "role": "user",
            "content": f"Do it.\n{CONTEXT_HEADER}\n{FEEDBACK_HEADER}\nQuote better.\n### more\n"
            '{"startups": []}',
        },
        {
            "role": "assistant",
            "content": "Thought: x\nObservation: Results\n"
            '<source url="https://a.example" title="A">\nAurora sees crops.\n</source>',
        },
    )
    assert t.observations[0].startswith("Results")
    assert [(s.url, s.text) for s in t.sources] == [("https://a.example", "Aurora sees crops.")]
    assert t.feedback == "Quote better."
    assert t.context_objects() == [{"startups": []}]


def test_scripted_llm_routes_by_task_then_role_and_counts_tokens() -> None:
    class Task:
        name = "market_analysis_task"

    llm = ScriptedLLM(
        {"market_analysis_task": lambda t: "by task", "Analyst": lambda t: "by role"},
        usd_per_1k_tokens=2.0,
    )
    assert llm.call("hello", from_task=Task()) == "by task"
    system = {"role": "system", "content": "You are Analyst. Be careful."}
    assert llm.call([system]) == "by role"
    assert len(llm.turns) == 2

    usage = llm.get_token_usage_summary()
    assert usage.successful_requests == 2
    assert usage.prompt_tokens > 0
    assert llm.cost_usd(500, 500) == pytest.approx(2.0)
    assert llm.supports_function_calling() is False


def test_scripted_llm_fails_loudly_without_a_responder() -> None:
    with pytest.raises(LookupError, match="no scripted responder"):
        ScriptedLLM({}).call("hi")
