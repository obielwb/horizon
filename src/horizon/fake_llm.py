"""A scripted stand-in LLM for tests and the offline demo.

:class:`ScriptedLLM` is a real CrewAI ``BaseLLM``: the crew, its agents, tools,
guardrails and callbacks run exactly as with a hosted model. Only the text
generation is replaced by *responders*, plain functions chosen by task name (or
agent role) that read the conversation and write the next message.

Tools work through CrewAI's text protocol (ReAct). A custom ``BaseLLM`` does not
support native function calling, so CrewAI describes the tools in the system
prompt and parses replies such as::

    Thought: I should search first.
    Action: web_search
    Action Input: {"query": "AI startups Brazil"}

It then runs the tool and appends ``Observation: <result>`` to the conversation
before calling the model again. Responders therefore see every tool result,
including the ``<source>`` blocks, and can quote real text from them. Use
:func:`act` to call a tool and :func:`finish` to give the final answer.

Token usage is estimated (four characters per token) and reported to CrewAI,
so run manifests and budget limits behave as they would with a priced model.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from crewai.llms.base_llm import BaseLLM
from pydantic import BaseModel, Field, PrivateAttr

CHARS_PER_TOKEN = 4
CONTEXT_HEADER = "This is the context you're working with:"
FEEDBACK_HEADER = "### Previous attempt failed validation:"

_SOURCE_BLOCK = re.compile(r'<source url="([^"]+)"[^>]*>\n(.*?)\n</source>', re.DOTALL)
_ROLE = re.compile(r"^You are (.+?)\.", re.MULTILINE)


@dataclass(frozen=True)
class SourceBlock:
    """A ``<source>`` block a tool returned earlier in the conversation."""

    url: str
    text: str


@dataclass(frozen=True)
class Turn:
    """Everything a responder needs to write the next message of one agent."""

    task: str
    agent: str
    messages: tuple[Mapping[str, Any], ...]

    def contents(self, role: str | None = None) -> list[str]:
        return [
            str(m.get("content") or "")
            for m in self.messages
            if role is None or m.get("role") == role
        ]

    @property
    def observations(self) -> list[str]:
        """Tool results so far, oldest first."""
        return [
            content.split("Observation:", 1)[1].strip()
            for content in self.contents("assistant")
            if "Observation:" in content
        ]

    @property
    def sources(self) -> list[SourceBlock]:
        """Every ``<source>`` block in the tool results, oldest first."""
        return [
            SourceBlock(url, text)
            for observation in self.observations
            for url, text in _SOURCE_BLOCK.findall(observation)
        ]

    @property
    def context(self) -> str:
        """The outputs of the context tasks (or, on a retry, the previous attempt)."""
        prompt = "\n".join(self.contents("user"))
        return prompt.split(CONTEXT_HEADER, 1)[1] if CONTEXT_HEADER in prompt else ""

    @property
    def feedback(self) -> str | None:
        """The guardrail's feedback when this is a retry of a failed attempt."""
        context = self.context
        if FEEDBACK_HEADER not in context:
            return None
        return context.split(FEEDBACK_HEADER, 1)[1].split("###", 1)[0].strip()

    def context_objects(self) -> list[dict[str, Any]]:
        """Every top-level JSON object in the context, in order."""
        return json_objects(self.context)


Responder = Callable[[Turn], str]


def act(tool: str, thought: str = "I need more evidence.", **arguments: Any) -> str:
    """A reply that calls ``tool`` with ``arguments``."""
    return f"Thought: {thought}\nAction: {tool}\nAction Input: {json.dumps(arguments)}"


def finish(answer: BaseModel | Mapping[str, Any]) -> str:
    """A reply that ends the task with ``answer`` as JSON."""
    body = answer.model_dump_json() if isinstance(answer, BaseModel) else json.dumps(answer)
    return f"Thought: I now know the final answer\nFinal Answer: {body}"


def json_objects(text: str) -> list[dict[str, Any]]:
    """Decode every top-level JSON object embedded in ``text``."""
    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    index = text.find("{")
    while index != -1:
        try:
            value, end = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            index = text.find("{", index + 1)
            continue
        if isinstance(value, dict):
            found.append(value)
        index = text.find("{", end)
    return found


class ScriptedLLM(BaseLLM):
    """A ``BaseLLM`` whose replies come from responders keyed by task or agent.

    Lookup order: the task's name (``discovery_task``), then the agent's role.
    CrewAI omits the task when it forces a final answer after ``max_iter``, so
    the role is also read from the system prompt ("You are <role>.").
    """

    responders: dict[str, Responder] = Field(default_factory=dict, exclude=True)
    usd_per_1k_tokens: float = 0.0
    _turns: list[Turn] = PrivateAttr(default_factory=list)

    def __init__(
        self,
        responders: Mapping[str, Responder],
        *,
        model: str = "scripted",
        usd_per_1k_tokens: float = 0.0,
    ) -> None:
        super().__init__(
            model=model, responders=dict(responders), usd_per_1k_tokens=usd_per_1k_tokens
        )

    @property
    def turns(self) -> list[Turn]:
        """Every call received, in order."""
        return list(self._turns)

    def call(
        self,
        messages: str | list[Any],
        tools: list[dict[str, Any]] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> str:
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        turn = Turn(
            task=str(getattr(from_task, "name", "") or ""),
            agent=self._role(from_agent, messages),
            messages=tuple(messages),
        )
        self._turns.append(turn)
        reply = self._responder(turn)(turn)
        prompt_tokens = self.get_input_tokens_count(messages)
        completion_tokens = -(-len(reply) // CHARS_PER_TOKEN)
        self._track_token_usage_internal(
            {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            }
        )
        return reply

    def supports_function_calling(self) -> bool:
        """False: tools go through CrewAI's ReAct text protocol (see module docs)."""
        return False

    def get_input_tokens_count(
        self,
        messages: str | list[Any],
        tools: list[dict[str, Any]] | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> int:
        """Four characters per token, without CrewAI's "approximate count" warning."""
        text = (
            messages
            if isinstance(messages, str)
            else "".join(Turn("", "", tuple(messages)).contents())
        )
        return -(-len(text) // CHARS_PER_TOKEN)

    def cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Fake price, so budget limits can be exercised offline."""
        return (prompt_tokens + completion_tokens) / 1000 * self.usd_per_1k_tokens

    def _responder(self, turn: Turn) -> Responder:
        for key in (turn.task, turn.agent):
            if key and key in self.responders:
                return self.responders[key]
        raise LookupError(f"no scripted responder for task {turn.task!r} / agent {turn.agent!r}")

    @staticmethod
    def _role(agent: Any, messages: list[Any]) -> str:
        role = getattr(agent, "role", None)
        if role:
            return str(role).strip()
        system = next((str(m.get("content")) for m in messages if m.get("role") == "system"), "")
        match = _ROLE.search(system)
        return match.group(1).strip() if match else ""
