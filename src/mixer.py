import os
import subprocess
import tempfile

SAMPLE_RATE = 48000


def concat_audio(segments: list[dict], output_path: str) -> None:
    """
    Concatenate audio segments with optional silence gaps.

    Each segment is a dict:
        {"path": str, "silence_after_ms": int}
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        concat_file = os.path.join(tmpdir, "list.txt")
        normalized: list[str] = []

        for i, seg in enumerate(segments):
            norm = os.path.join(tmpdir, f"n{i:04d}.wav")
            _normalize_wav(seg["path"], norm)
            normalized.append(norm)

            ms = seg.get("silence_after_ms", 0)
            if ms > 0:
                silence = os.path.join(tmpdir, f"s{i:04d}.wav")
                _make_silence(ms, silence)
                normalized.append(silence)

        with open(concat_file, "w") as f:
            for path in normalized:
                f.write(f"file '{path}'\n")

        _run(["ffmpeg", "-y",
              "-f", "concat", "-safe", "0",
              "-i", concat_file,
              "-c", "copy",
              output_path])


def _normalize_wav(src: str, dst: str) -> None:
    _run(["ffmpeg", "-y", "-i", src,
          "-ar", str(SAMPLE_RATE), "-ac", "1",
          "-acodec", "pcm_s16le", dst])


def _make_silence(duration_ms: int, dst: str) -> None:
    _run(["ffmpeg", "-y",
          "-f", "lavfi",
          "-i", f"anullsrc=r={SAMPLE_RATE}:cl=mono",
          "-t", f"{duration_ms / 1000:.3f}",
          dst])


def _run(cmd: list[str]) -> None:
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg error: {result.stderr.decode()[-500:]}"
        )
