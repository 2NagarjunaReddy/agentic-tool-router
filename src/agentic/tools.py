from __future__ import annotations

import ast
import operator
import re
from abc import ABC, abstractmethod

_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"unsupported expression: {ast.dump(node)}")


class Tool(ABC):
    name: str
    description: str
    examples: list[str]

    @abstractmethod
    def run(self, query: str) -> str: ...


class CalculatorTool(Tool):
    name = "calculator"
    description = "Evaluates arithmetic expressions like '12 * (4 + 3)'."
    examples = [
        "what is 12 * 4",
        "calculate 5 + 3 - 2",
        "how much is 100 / 4",
        "what's 2 to the power of 10",
    ]

    _EXPR_PATTERN = re.compile(r"[-+*/().\d\s]*\d[-+*/().\d\s]*")

    def run(self, query: str) -> str:
        match = self._EXPR_PATTERN.search(query.replace("^", "**"))
        if not match or not match.group(0).strip():
            return "I couldn't find a valid arithmetic expression in that."
        expr = match.group(0).strip()
        try:
            tree = ast.parse(expr, mode="eval").body
            result = _safe_eval(tree)
        except (ValueError, SyntaxError, ZeroDivisionError) as exc:
            return f"Couldn't evaluate '{expr}': {exc}"
        return f"{expr} = {result}"


class UnitConverterTool(Tool):
    name = "unit_converter"
    description = "Converts between common units: km/miles, kg/lb, celsius/fahrenheit."
    examples = [
        "convert 10 km to miles",
        "how many pounds is 5 kg",
        "convert 100 fahrenheit to celsius",
        "what is 20 celsius in fahrenheit",
    ]

    _CONVERSIONS = {
        ("km", "miles"): lambda v: v * 0.621371,
        ("miles", "km"): lambda v: v / 0.621371,
        ("kg", "lb"): lambda v: v * 2.20462,
        ("lb", "kg"): lambda v: v / 2.20462,
        ("celsius", "fahrenheit"): lambda v: v * 9 / 5 + 32,
        ("fahrenheit", "celsius"): lambda v: (v - 32) * 5 / 9,
    }

    _UNIT_ALIASES = {
        "kilometers": "km", "kilometer": "km", "km": "km",
        "miles": "miles", "mile": "miles",
        "kg": "kg", "kilograms": "kg", "kilogram": "kg",
        "lb": "lb", "lbs": "lb", "pounds": "lb", "pound": "lb",
        "celsius": "celsius", "c": "celsius",
        "fahrenheit": "fahrenheit", "f": "fahrenheit",
    }

    def run(self, query: str) -> str:
        numbers = re.findall(r"-?\d+\.?\d*", query)
        if not numbers:
            return "I need a number to convert."
        value = float(numbers[0])

        words = re.findall(r"[a-zA-Z]+", query.lower())
        found_units = [self._UNIT_ALIASES[w] for w in words if w in self._UNIT_ALIASES]
        if len(found_units) < 2:
            return "Tell me both the source and target unit, e.g. '10 km to miles'."

        source, target = found_units[0], found_units[1]
        converter = self._CONVERSIONS.get((source, target))
        if converter is None:
            return f"I don't know how to convert {source} to {target} yet."
        return f"{value} {source} = {round(converter(value), 3)} {target}"


class KnowledgeSearchTool(Tool):
    name = "knowledge_search"
    description = "Answers questions about GraphRAG, Neo4j, and Milvus from a small local knowledge base."
    examples = [
        "what is milvus",
        "explain graphrag",
        "how does neo4j store data",
        "what is a vector database",
    ]

    _FAQ = {
        "milvus": "Milvus is a vector database for storing and searching high-dimensional embeddings at scale.",
        "neo4j": "Neo4j is a graph database that models data as nodes and relationships, queried with Cypher.",
        "graphrag": "GraphRAG combines a knowledge graph with vector search so retrieval can follow entity relationships, not just semantic similarity.",
        "vector database": "A vector database indexes embeddings and retrieves the ones closest to a query embedding, typically by cosine similarity.",
        "embedding": "An embedding is a numeric vector representation of text that places semantically similar text close together in vector space.",
    }

    def run(self, query: str) -> str:
        query_lower = query.lower()
        for key, answer in self._FAQ.items():
            if key in query_lower:
                return answer
        return "I don't have an answer for that in my local knowledge base."
