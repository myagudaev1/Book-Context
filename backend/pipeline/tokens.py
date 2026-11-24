"""Token counting for sampling and chunking.

Uses tiktoken's cl100k_base as a provider-neutral estimate. Claude and Gemini
tokenizers differ by roughly 10 to 20 percent, which is fine for "about 8k tokens".
"""

from functools import lru_cache


@lru_cache(maxsize=1)
def _encoder():
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # no cached vocabulary and no network
        return None


def count_tokens(text: str) -> int:
    encoder = _encoder()
    if encoder is None:
        return max(1, len(text) // 3)  # deliberately high so chunks stay under the limit
    return len(encoder.encode(text, disallowed_special=()))
