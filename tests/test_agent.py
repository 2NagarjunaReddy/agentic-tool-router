import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agentic import PlanningAgent  # noqa: E402
from agentic.tools import CalculatorTool, KnowledgeSearchTool, UnitConverterTool  # noqa: E402

AGENT = PlanningAgent()


def test_calculator_tool_evaluates_expression():
    result = CalculatorTool().run("what is 12 * 4")
    assert "48" in result


def test_calculator_tool_rejects_unsafe_input():
    result = CalculatorTool().run("what is __import__('os')")
    assert "48" not in result


def test_unit_converter_km_to_miles():
    result = UnitConverterTool().run("convert 10 km to miles")
    assert "6.214" in result


def test_knowledge_search_answers_known_topic():
    result = KnowledgeSearchTool().run("what is milvus")
    assert "vector database" in result.lower()


def test_agent_routes_calculator_query():
    response = AGENT.run("what is 5 + 3")
    assert len(response.steps) == 1
    assert response.steps[0].tool_used == "calculator"
    assert "8" in response.steps[0].result


def test_agent_handles_multi_step_query():
    response = AGENT.run("what is 12 * 4 then convert 10 km to miles")
    assert len(response.steps) == 2
    assert response.steps[0].tool_used == "calculator"
    assert response.steps[1].tool_used == "unit_converter"


def test_agent_low_confidence_query_returns_no_tool():
    response = AGENT.run("asdkjfh qpwoeiru")
    assert response.steps[0].tool_used is None
