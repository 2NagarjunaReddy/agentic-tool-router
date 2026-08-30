from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from .tools import Tool


class IntentRouter:
    """Embeds each tool's example utterances and routes a query to whichever
    tool has the closest example, by cosine similarity."""

    def __init__(self, tools: list[Tool], model_name: str = "all-MiniLM-L6-v2", threshold: float = 0.35) -> None:
        self.tools = {t.name: t for t in tools}
        self.threshold = threshold
        self.model = SentenceTransformer(model_name)

        self._example_texts: list[str] = []
        self._example_tool_names: list[str] = []
        for tool in tools:
            for example in tool.examples:
                self._example_texts.append(example)
                self._example_tool_names.append(tool.name)

        self._example_vectors = self.model.encode(
            self._example_texts, normalize_embeddings=True, show_progress_bar=False
        )

    def route(self, query: str) -> tuple[Tool | None, float]:
        query_vector = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        scores = self._example_vectors @ query_vector
        best_index = int(np.argmax(scores))
        best_score = float(scores[best_index])

        if best_score < self.threshold:
            return None, best_score
        return self.tools[self._example_tool_names[best_index]], best_score
