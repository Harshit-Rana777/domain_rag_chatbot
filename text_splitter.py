"""Module 3: sentence-aware chunking with overlap (no external dependency)."""
import re

DEFAULT_CHUNK_SIZE = 800     # characters (spec suggests 700-1000)
DEFAULT_OVERLAP = 120        # characters (spec suggests 100-150)


def _units(text: str, chunk_size: int) -> list:
    """Split into sentences/lines; hard-split any unit longer than chunk_size."""
    units = []
    for part in re.split(r"(?<=[.!?])\s+|\n+", text):
        part = part.strip()
        while len(part) > chunk_size:
            cut = part.rfind(" ", 0, chunk_size)
            cut = cut if cut > 0 else chunk_size
            units.append(part[:cut].strip())
            part = part[cut:].strip()
        if part:
            units.append(part)
    return units


def split_text(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP) -> list:
    """Pack sentences into chunks of at most ~chunk_size characters.

    The last sentences of each chunk (up to `overlap` characters) are repeated at the start
    of the next one, so connected ideas are not separated completely.
    """
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Need chunk_size > 0 and 0 <= overlap < chunk_size.")
    chunks, cur = [], []

    def length(items):
        return sum(len(x) for x in items) + max(len(items) - 1, 0)

    for unit in _units(text, chunk_size):
        if cur and length(cur) + 1 + len(unit) > chunk_size:
            chunks.append(" ".join(cur))
            keep, size = [], 0
            for prev in reversed(cur):               # carry over a tail for context
                if size + len(prev) + 1 > overlap:
                    break
                keep.insert(0, prev)
                size += len(prev) + 1
            while keep and length(keep) + 1 + len(unit) > chunk_size:
                keep.pop(0)
            cur = keep
        cur.append(unit)
    if cur:
        chunks.append(" ".join(cur))
    return chunks
