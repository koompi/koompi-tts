import re

# Khmer full stop (khan) U+17D4, plus universal sentence-enders
_SENTENCE_END = re.compile(r"([។!?]+)")

MAX_CHUNK_CHARS = 500


def split_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """
    Split text at Khmer/universal sentence boundaries, keeping chunks
    under max_chars characters for reliable TTS quality.
    """
    text = text.strip()
    if not text:
        return []

    # Split at sentence boundaries, keeping the punctuation attached
    parts = _SENTENCE_END.split(text)
    sentences: list[str] = []
    i = 0
    while i < len(parts):
        chunk = parts[i].strip()
        if i + 1 < len(parts) and _SENTENCE_END.fullmatch(parts[i + 1]):
            chunk += parts[i + 1]
            i += 2
        else:
            i += 1
        if chunk:
            sentences.append(chunk)

    # Merge short adjacent sentences; force-split sentences that are too long
    result: list[str] = []
    current = ""
    for sentence in sentences:
        if len(current) + len(sentence) <= max_chars:
            current = f"{current} {sentence}".strip() if current else sentence
        else:
            if current:
                result.append(current)
            if len(sentence) <= max_chars:
                current = sentence
            else:
                for sub in _force_split(sentence, max_chars):
                    result.append(sub)
                current = ""
    if current:
        result.append(current)

    return [s for s in result if s.strip()]


def _force_split(text: str, max_chars: int) -> list[str]:
    """Split a single over-long sentence at the nearest pause character."""
    if len(text) <= max_chars:
        return [text]

    pause_chars = "،,، "
    mid = len(text) // 2

    for direction in (range(mid, len(text)), range(mid, -1, -1)):
        for i in direction:
            if text[i] in pause_chars:
                left, right = text[:i + 1].strip(), text[i + 1:].strip()
                return _force_split(left, max_chars) + _force_split(right, max_chars)

    # Hard midpoint split as last resort
    return [text[:mid].strip(), text[mid:].strip()]
