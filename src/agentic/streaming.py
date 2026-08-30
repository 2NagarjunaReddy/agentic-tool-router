from __future__ import annotations

from collections.abc import Iterator


def stream_text(text: str) -> Iterator[str]:
    """Yield a response word by word, the same shape an SSE handler would
    forward to a client for a streaming chat response."""
    words = text.split(" ")
    for i, word in enumerate(words):
        yield word if i == len(words) - 1 else word + " "
