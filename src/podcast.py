import shutil
import tempfile
from pathlib import Path

import yaml

from .client import VoxCPMClient
from .mixer import concat_audio
from .splitter import split_text

# Silence between adjacent chunks from same speaker (intra-sentence pause)
SILENCE_INTRA_MS = 300
# Silence at speaker change
SILENCE_TURN_MS = 800
# Silence between same-speaker consecutive lines
SILENCE_SAME_SPEAKER_MS = 400


class PodcastGenerator:
    def __init__(self, space_id: str):
        self._client = VoxCPMClient(space_id)
        # speaker name → path to reference WAV established by first chunk
        self._refs: dict[str, str] = {}

    def generate(self, script_path: str, output_path: str) -> None:
        with open(script_path) as f:
            script = yaml.safe_load(f)

        speakers: dict = script.get("speakers", {})
        lines: list = script.get("script", [])

        tmpdir = tempfile.mkdtemp(prefix="voxcpm_podcast_")
        try:
            segments = self._render(speakers, lines, tmpdir)
            concat_audio(segments, output_path)
            print(f"\nDone → {output_path}")
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
            self._client.cleanup()

    def _render(self, speakers: dict, lines: list, tmpdir: str) -> list[dict]:
        segments: list[dict] = []

        for line_idx, line in enumerate(lines):
            speaker: str = line["speaker"]
            text: str = line["text"].strip()
            voice_prompt: str = speakers.get(speaker, {}).get("voice", "")
            is_last_line = line_idx == len(lines) - 1

            chunks = split_text(text)
            print(f"\n[{speaker}] {len(chunks)} chunk(s)")

            for chunk_idx, chunk in enumerate(chunks):
                is_last_chunk = chunk_idx == len(chunks) - 1
                out = str(Path(tmpdir) / f"seg_{line_idx:03d}_{chunk_idx:03d}.wav")

                ref = self._refs.get(speaker)
                prompt = "" if ref else voice_prompt

                print(f"  {'cloning' if ref else 'designing'}: {chunk[:60]}…")
                audio = self._client.generate(
                    text=chunk,
                    ref_audio_path=ref,
                    voice_prompt=prompt,
                    cfg_value=2.0,
                )

                shutil.copy(audio, out)

                # Establish voice reference from first generated chunk per speaker
                if speaker not in self._refs:
                    ref_path = str(Path(tmpdir) / f"ref_{speaker}.wav")
                    shutil.copy(out, ref_path)
                    self._refs[speaker] = ref_path
                    print(f"  ✓ reference locked for [{speaker}]")

                # Determine trailing silence
                if not is_last_chunk:
                    silence_ms = SILENCE_INTRA_MS
                elif is_last_line:
                    silence_ms = 0
                else:
                    next_speaker = lines[line_idx + 1]["speaker"]
                    silence_ms = SILENCE_TURN_MS if next_speaker != speaker else SILENCE_SAME_SPEAKER_MS

                segments.append({"path": out, "silence_after_ms": silence_ms})

        return segments
