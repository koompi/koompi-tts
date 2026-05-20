import shutil
import tempfile
from pathlib import Path

from .client import VoxCPMClient
from .mixer import concat_audio
from .splitter import split_text

# Silence between sentences (intra-paragraph)
SILENCE_SENTENCE_MS = 350
# Silence at paragraph breaks (blank line)
SILENCE_PARAGRAPH_MS = 900
# Silence at chapter breaks (--- or *** or ════ dividers)
SILENCE_CHAPTER_MS = 2000

_CHAPTER_DIVIDERS = ("---", "***", "===", "────", "════")


def _parse_paragraphs(text: str) -> list[tuple[str, int]]:
    """
    Return list of (text, silence_after_ms) for each paragraph.
    Chapter dividers produce a chapter-length silence and no audio.
    """
    paragraphs: list[tuple[str, int]] = []
    blocks = [b.strip() for b in text.split("\n\n") if b.strip()]

    for i, block in enumerate(blocks):
        is_last = i == len(blocks) - 1

        # Chapter divider: no audio, just a long pause inserted into prev segment
        if any(block.startswith(d) or block == d for d in _CHAPTER_DIVIDERS):
            if paragraphs:
                prev_text, _ = paragraphs[-1]
                paragraphs[-1] = (prev_text, SILENCE_CHAPTER_MS)
            continue

        silence = 0 if is_last else SILENCE_PARAGRAPH_MS
        paragraphs.append((block, silence))

    return paragraphs


class Narrator:
    """Single-narrator audiobook/story generator."""

    def __init__(self, space_id: str):
        self._client = VoxCPMClient(space_id)

    def generate(
        self,
        text_path: str,
        output_path: str,
        voice: str = "",
        cfg_value: float = 2.0,
        max_chars: int = 150,
    ) -> None:
        text = Path(text_path).read_text(encoding="utf-8")
        paragraphs = _parse_paragraphs(text)

        tmpdir = tempfile.mkdtemp(prefix="voxcpm_narrate_")
        ref_path: str | None = None
        total_chunks = sum(len(split_text(p, max_chars)) for p, _ in paragraphs)
        print(f"Narrating {len(paragraphs)} paragraph(s) → {total_chunks} chunk(s)")

        try:
            segments: list[dict] = []
            chunk_n = 0

            for para_idx, (para_text, para_silence_ms) in enumerate(paragraphs):
                chunks = split_text(para_text, max_chars)
                if not chunks:
                    continue

                for c_idx, chunk in enumerate(chunks):
                    chunk_n += 1
                    is_last_chunk_of_para = c_idx == len(chunks) - 1
                    out = str(Path(tmpdir) / f"seg_{para_idx:04d}_{c_idx:03d}.wav")

                    print(f"  [{chunk_n}/{total_chunks}] {'clone' if ref_path else 'design'}: {chunk[:70]}…")
                    audio = self._client.generate(
                        text=chunk,
                        ref_audio_path=ref_path,
                        voice_prompt=voice if not ref_path else "",
                        cfg_value=cfg_value,
                    )
                    shutil.copy(audio, out)

                    if ref_path is None:
                        ref_path = str(Path(tmpdir) / "ref_narrator.wav")
                        shutil.copy(out, ref_path)
                        print("  ✓ narrator voice locked")

                    if is_last_chunk_of_para:
                        silence_ms = para_silence_ms
                    else:
                        silence_ms = SILENCE_SENTENCE_MS

                    segments.append({"path": out, "silence_after_ms": silence_ms})

            concat_audio(segments, output_path)
            print(f"\nDone → {output_path}")
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
            self._client.cleanup()
