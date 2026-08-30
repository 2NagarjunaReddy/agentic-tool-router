# agentic-tool-router

A small multi-agent orchestration layer: a planning agent splits a query into steps, an embedding-based intent router picks which tool handles each step, and each tool executes and returns a result. No external LLM API is required — routing runs on local sentence embeddings, and each tool is a small deterministic function, so it's cheap to run and easy to test.

## Why this design

Production agent systems (the kind referenced by "agentic AI orchestration" or "tool-augmented generation" on a resume) usually have three separable concerns:

1. **Planning** — break a request into steps.
2. **Routing** — decide which capability handles each step.
3. **Execution** — run that capability and return a result.

This project keeps those as three separate, independently testable pieces (`agent.py`, `intent.py`, `tools.py`) instead of one large prompt-and-hope loop, so each part can be reasoned about and tested on its own.

## How routing works

Each `Tool` declares a handful of example utterances it should handle (`tools.py`). `IntentRouter` (`intent.py`) embeds every example once at startup with `sentence-transformers`, then at query time embeds the incoming query and routes it to whichever tool has the closest example by cosine similarity. If nothing clears a similarity threshold, the agent reports it isn't confident rather than guessing.

## Multi-step queries

`PlanningAgent.run()` splits a query on the word "then" and routes each piece independently, so a query like:

```
what is 12 * 4 then convert 10 km to miles then what is graphrag
```

runs three tool calls in sequence — calculator, unit converter, knowledge search — and returns one result per step.

## Tools included

- **calculator** — evaluates arithmetic via a restricted `ast` parse (no `eval()`).
- **unit_converter** — km/miles, kg/lb, celsius/fahrenheit.
- **knowledge_search** — answers questions from a small local FAQ about GraphRAG/Neo4j/Milvus concepts.

Adding a tool means writing a `Tool` subclass with a few example utterances — the router picks it up automatically.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python scripts/run_agent.py
```

Streams each step's response word-by-word, the same shape an SSE handler would forward to a client.

## Tests

```bash
pytest
```
