from __future__ import annotations

import re
from dataclasses import dataclass

from .intent import IntentRouter
from .tools import CalculatorTool, KnowledgeSearchTool, Tool, UnitConverterTool

_STEP_SPLIT = re.compile(r"\bthen\b", flags=re.IGNORECASE)


@dataclass
class StepResult:
    query: str
    tool_used: str | None
    confidence: float
    result: str


@dataclass
class AgentResponse:
    steps: list[StepResult]

    @property
    def text(self) -> str:
        return "\n".join(step.result for step in self.steps)


def default_tools() -> list[Tool]:
    return [CalculatorTool(), UnitConverterTool(), KnowledgeSearchTool()]


class PlanningAgent:
    """Splits a query into sequential steps on 'then', routes each step to a
    tool via IntentRouter, and executes them in order."""

    def __init__(self, tools: list[Tool] | None = None, router: IntentRouter | None = None) -> None:
        self.tools = tools or default_tools()
        self.router = router or IntentRouter(self.tools)

    def run(self, query: str) -> AgentResponse:
        steps = [s.strip() for s in _STEP_SPLIT.split(query) if s.strip()]
        results = [self._run_step(step) for step in steps]
        return AgentResponse(steps=results)

    def _run_step(self, step_query: str) -> StepResult:
        tool, confidence = self.router.route(step_query)
        if tool is None:
            return StepResult(step_query, None, confidence, "I'm not confident which tool handles that.")
        result = tool.run(step_query)
        return StepResult(step_query, tool.name, confidence, result)
