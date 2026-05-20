import re
import shutil
import subprocess
import tempfile
import time
from typing import Optional

import gradio as gr
from gradio_client import Client, handle_file

# ── Voice presets ──────────────────────────────────────────────────────────
VOICE_PRESETS = {
    "ស្ងប់ស្ងាត់": "calm female Khmer narrator, warm and natural, gentle conversational pace, human breathing, no AI tone",
    "សារព័ត៌មាន": "mature female broadcaster, professional and grounded, clear Khmer articulation, natural emphasis, human delivery",
    "បុរសសប្បុរស": "calm male narrator, deep resonant voice, measured natural Khmer speech, human warmth, relaxed",
    "អ្នកអាន": "professional male news anchor, authoritative clear Khmer, natural pauses and intonation, real human voice",
    "រីករាយ": "young energetic female voice, friendly natural Khmer, upbeat human tone, conversational and lively",
}
CUSTOM_KEY = "Custom"
ALL_KEYS = list(VOICE_PRESETS.keys()) + [CUSTOM_KEY]

OFFICIAL_SPACE = "openbmb/VoxCPM-Demo"
_api_client: Optional[Client] = None


def _get_client() -> Client:
    global _api_client
    if _api_client is None:
        _api_client = Client(OFFICIAL_SPACE)
    return _api_client


# ── Text splitter (Khmer-aware, 500 char chunks) ───────────────────────────
_SENT_END = re.compile(r"([។!?]+)")
MAX_CHUNK = 500


def _split(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    parts = _SENT_END.split(text)
    sentences: list[str] = []
    i = 0
    while i < len(parts):
        s = parts[i].strip()
        if i + 1 < len(parts) and _SENT_END.fullmatch(parts[i + 1]):
            s += parts[i + 1]
            i += 2
        else:
            i += 1
        if s:
            sentences.append(s)

    result: list[str] = []
    current = ""
    for s in sentences:
        if len(current) + len(s) + 1 <= MAX_CHUNK:
            current = f"{current} {s}".strip() if current else s
        else:
            if current:
                result.append(current)
            current = s[:MAX_CHUNK] if len(s) > MAX_CHUNK else s
    if current:
        result.append(current)
    return [s for s in result if s.strip()]


# ── Audio concat via ffmpeg ────────────────────────────────────────────────
SR = 48_000


def _norm(src: str, dst: str) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-i", src, "-ar", str(SR), "-ac", "1", "-acodec", "pcm_s16le", dst],
        capture_output=True, check=True,
    )


def _silence(ms: int, dst: str) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", f"anullsrc=r={SR}:cl=mono",
         "-t", f"{ms/1000:.3f}", dst],
        capture_output=True, check=True,
    )


def _concat(segs: list[str], pause_ms: int, out: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        files: list[str] = []
        for i, seg in enumerate(segs):
            n = f"{tmp}/n{i:04d}.wav"
            _norm(seg, n)
            files.append(n)
            if i < len(segs) - 1:
                s = f"{tmp}/s{i:04d}.wav"
                _silence(pause_ms, s)
                files.append(s)
        lst = f"{tmp}/list.txt"
        with open(lst, "w") as f:
            for p in files:
                f.write(f"file '{p}'\n")
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out],
            capture_output=True, check=True,
        )


# ── Core generate function ─────────────────────────────────────────────────
def generate(
    text: str,
    voice_key: str,
    custom_voice: str,
    cfg: float,
    progress=gr.Progress(),
) -> str:
    voice = custom_voice.strip() if voice_key == CUSTOM_KEY else VOICE_PRESETS.get(voice_key, "")
    if not voice:
        voice = list(VOICE_PRESETS.values())[0]

    chunks = _split(text)
    if not chunks:
        raise gr.Error("សូមបញ្ចូលអត្ថបទ — please enter some text.")

    client = _get_client()
    tmpdir = tempfile.mkdtemp(prefix="kv_")
    ref_path: Optional[str] = None
    segs: list[str] = []

    try:
        for i, chunk in enumerate(chunks):
            progress(i / len(chunks), desc=f"កំពុងបង្កើត {i+1} / {len(chunks)} chunks…")
            out = f"{tmpdir}/seg_{i:04d}.wav"
            result = client.predict(
                text_input=chunk,
                control_instruction=voice if ref_path is None else "",
                reference_wav_path_input=handle_file(ref_path) if ref_path else None,
                use_prompt_text=False,
                prompt_text_input="",
                cfg_value_input=cfg,
                do_normalize=True,
                denoise=False,
                api_name="/generate",
            )
            shutil.copy(result, out)
            if ref_path is None:
                ref_path = out
            segs.append(out)

        progress(1.0, desc="កំពុងភ្ជាប់សំឡេង…")
        final = f"{tmpdir}/output.wav"
        if len(segs) == 1:
            shutil.copy(segs[0], final)
        else:
            _concat(segs, 400, final)

        dst = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        shutil.copy(final, dst)
        return dst
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def on_voice_change(key: str):
    if key == CUSTOM_KEY:
        return gr.update(visible=True, value="")
    return gr.update(visible=False, value=VOICE_PRESETS.get(key, ""))


# ── New helpers: voice resolution, interview parsing, generators ───────────
# Matches: **Name (Role)៖** or **Name:** (markdown bold, role optional; Khmer ៖, fullwidth ：, or ASCII colon)
_SPEAKER_MD = re.compile(
    r"^\*\*\s*([^*(៖：:\[\n]+?)(?:\s*\([^)]*\))?\s*[៖：:]\*?\*?\s*(.*)"
)
# Matches: [Name]: text
_SPEAKER_BRACKET = re.compile(r"^\[([^\]]+)\]\s*[៖：:]\s*(.*)")
# Strips inline stage directions like *(text)*
_INLINE_STAGE = re.compile(r"\*\([^)]*\)\*")
# Lines to skip entirely
_SKIP_LINE = re.compile(r"^\s*(?:#{1,6}\s|---+|\*{1,2}[^*]|\s*[–—]\s|>\s|\*\s+)")


def _find_cloned(name: str, cloned_voices: list[dict]) -> Optional[dict]:
    for v in cloned_voices or []:
        if v.get("name") == name:
            return v
    return None


def _resolve_voice(
    voice_key: str,
    custom_voice: str,
    cloned_voices: list[dict],
) -> tuple[str, Optional[str]]:
    """Return (description, reference_path). One of them is populated."""
    if voice_key == CUSTOM_KEY:
        desc = (custom_voice or "").strip() or list(VOICE_PRESETS.values())[0]
        return desc, None
    if voice_key in VOICE_PRESETS:
        return VOICE_PRESETS[voice_key], None
    cv = _find_cloned(voice_key, cloned_voices)
    if cv:
        return cv.get("description", ""), cv.get("path")
    return list(VOICE_PRESETS.values())[0], None


def parse_interview(text: str) -> list[tuple[str, str]]:
    """Parse podcast/interview scripts into (speaker_name, dialogue_text) pairs.

    Handles **Name (Role)：** and [Name]: formats. Strips inline *(stage)* directions.
    Speaker names are extracted without their role suffix.
    """
    out: list[tuple[str, str]] = []
    cur_speaker: Optional[str] = None
    cur_buf: list[str] = []

    def flush():
        if cur_speaker and cur_buf:
            out.append((cur_speaker, " ".join(cur_buf).strip()))

    for raw in (text or "").splitlines():
        # Try bold markdown format first, then bracket format
        m = _SPEAKER_MD.match(raw) or _SPEAKER_BRACKET.match(raw)
        if m:
            flush()
            cur_speaker = m.group(1).strip()
            tail = _INLINE_STAGE.sub("", m.group(2)).strip()
            cur_buf = [tail] if tail else []
            continue

        line = raw.strip()
        if not line:
            continue

        # Skip structural/stage-direction lines when no speaker is active
        if _SKIP_LINE.match(raw):
            continue

        # Continuation of current speaker's dialogue
        if cur_speaker is not None:
            cleaned = _INLINE_STAGE.sub("", line).strip()
            if cleaned:
                cur_buf.append(cleaned)

    flush()
    return [(sp, tx) for sp, tx in out if tx]


def _all_voice_keys(cloned_voices: list[dict]) -> list[str]:
    extras = [v["name"] for v in (cloned_voices or []) if v.get("name")]
    return list(VOICE_PRESETS.keys()) + extras + [CUSTOM_KEY]


def on_voice_select(key: str, cloned_voices: list[dict]):
    if key == CUSTOM_KEY:
        custom_update = gr.update(visible=True, value="")
        desc_html = '<div class="voice-desc">Describe a voice in plain English below.</div>'
        return custom_update, gr.update(value=desc_html)

    if key in VOICE_PRESETS:
        desc = VOICE_PRESETS[key]
    else:
        cv = _find_cloned(key, cloned_voices)
        desc = (cv or {}).get("description", "Cloned voice") if cv else ""

    return (
        gr.update(visible=False, value=""),
        gr.update(value=f'<div class="voice-desc">{desc}</div>'),
    )


def save_cloned_voice(
    name: str,
    audio_path: Optional[str],
    cloned_voices: list[dict],
):
    name = (name or "").strip()
    if not name:
        raise gr.Error("Give the voice a name first.")
    if not audio_path:
        raise gr.Error("Upload a reference audio clip first.")

    # Persist the upload to a stable temp path
    dst = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    shutil.copy(audio_path, dst)

    new_voices = list(cloned_voices or [])
    # Replace by name if it already exists
    new_voices = [v for v in new_voices if v.get("name") != name]
    new_voices.append({
        "name": name,
        "path": dst,
        "description": f"Cloned voice: {name}",
    })

    keys = _all_voice_keys(new_voices)
    return (
        new_voices,
        gr.update(choices=keys, value=name),
        gr.update(value=""),
        gr.update(value=None),
        gr.update(choices=keys),
        gr.update(choices=keys),
        gr.update(choices=keys),
    )


def _tts_segment(
    client: Client,
    text: str,
    description: str,
    ref_path: Optional[str],
    cfg: float,
    out_path: str,
) -> str:
    result = client.predict(
        text_input=text,
        control_instruction=description if ref_path is None else "",
        reference_wav_path_input=handle_file(ref_path) if ref_path else None,
        use_prompt_text=False,
        prompt_text_input="",
        cfg_value_input=cfg,
        do_normalize=True,
        denoise=False,
        api_name="/generate",
    )
    shutil.copy(result, out_path)
    return out_path


def do_narrate(
    text: str,
    voice_key: str,
    custom_voice: str,
    cloned_voices: list[dict],
    cfg: float,
    progress=gr.Progress(),
) -> str:
    description, ref_path = _resolve_voice(voice_key, custom_voice, cloned_voices)

    chunks = _split(text)
    if not chunks:
        raise gr.Error("សូមបញ្ចូលអត្ថបទ — please enter some text.")

    client = _get_client()
    tmpdir = tempfile.mkdtemp(prefix="kv_")
    cur_ref = ref_path
    segs: list[str] = []

    try:
        for i, chunk in enumerate(chunks):
            progress(i / len(chunks), desc=f"កំពុងបង្កើត {i+1} / {len(chunks)} chunks…")
            out = f"{tmpdir}/seg_{i:04d}.wav"
            _tts_segment(client, chunk, description, cur_ref, cfg, out)
            if cur_ref is None:
                cur_ref = out
            segs.append(out)

        progress(1.0, desc="កំពុងភ្ជាប់សំឡេង…")
        final = f"{tmpdir}/output.wav"
        if len(segs) == 1:
            shutil.copy(segs[0], final)
        else:
            _concat(segs, 400, final)

        dst = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        shutil.copy(final, dst)
        return dst
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def do_interview(
    script: str,
    sp1_name: str,
    sp1_voice: str,
    sp2_name: str,
    sp2_voice: str,
    sp3_name: str,
    sp3_voice: str,
    cloned_voices: list[dict],
    cfg: float,
    progress=gr.Progress(),
) -> str:
    speakers = []
    for name, voice in [(sp1_name, sp1_voice), (sp2_name, sp2_voice), (sp3_name, sp3_voice)]:
        nm = (name or "").strip()
        if not nm:
            continue
        desc, ref = _resolve_voice(voice, "", cloned_voices)
        speakers.append({"name": nm, "desc": desc, "ref": ref})

    if not speakers:
        raise gr.Error("Add at least one speaker name.")

    turns = parse_interview(script)
    if not turns:
        raise gr.Error("Write the script as [Speaker]: text lines.")

    # Map turn speaker names to configured speakers (case-insensitive fallback)
    by_name = {s["name"]: s for s in speakers}
    lc = {s["name"].lower(): s for s in speakers}

    client = _get_client()
    tmpdir = tempfile.mkdtemp(prefix="kvi_")
    # Track first-output ref per speaker so subsequent turns clone from it
    speaker_state: dict[str, dict] = {s["name"]: {"ref": s["ref"]} for s in speakers}
    segs: list[str] = []

    try:
        total = len(turns)
        for i, (sp_name, line) in enumerate(turns):
            progress(i / total, desc=f"កំពុងបង្កើត {i+1} / {total}…")
            speaker = by_name.get(sp_name) or lc.get(sp_name.lower())
            if speaker is None:
                # Unknown speaker label, fall back to first speaker
                speaker = speakers[0]
            state = speaker_state[speaker["name"]]
            out = f"{tmpdir}/turn_{i:04d}.wav"
            _tts_segment(client, line, speaker["desc"], state["ref"], cfg, out)
            if state["ref"] is None:
                state["ref"] = out
            segs.append(out)

        progress(1.0, desc="កំពុងភ្ជាប់សំឡេង…")
        final = f"{tmpdir}/output.wav"
        if len(segs) == 1:
            shutil.copy(segs[0], final)
        else:
            _concat(segs, 600, final)

        dst = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        shutil.copy(final, dst)
        return dst
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ── CSS ────────────────────────────────────────────────────────────────────
CSS = """
:root {
  --bg: oklch(98.5% 0.005 150);
  --surface: oklch(100% 0 0);
  --surface-2: oklch(97% 0.008 150);
  --border: oklch(92% 0.008 150);
  --border-soft: oklch(94.5% 0.006 150);
  --text: oklch(22% 0.02 150);
  --text-soft: oklch(48% 0.015 150);
  --text-muted: oklch(60% 0.012 150);
  --matcha: oklch(52% 0.13 152);
  --matcha-d: oklch(42% 0.13 152);
  --matcha-tint: oklch(94% 0.04 152);
  --matcha-tint-2: oklch(90% 0.06 152);
}

html, body, .gradio-container {
  background: var(--bg) !important;
  color: var(--text) !important;
  font-family: system-ui, -apple-system, "Segoe UI", "Noto Sans Khmer", sans-serif !important;
}

.gradio-container {
  max-width: 100% !important;
  width: 100% !important;
  padding: 0 !important;
  margin: 0 !important;
}

.gradio-container > .main, .gradio-container .contain {
  max-width: 100% !important;
  padding: 0 !important;
}

footer, .footer { display: none !important; }

/* Header */
.kv-header {
  height: 52px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0 1rem;
  border-bottom: 1px solid var(--border);
  background: var(--surface);
}
.kv-header .brand {
  display: flex;
  align-items: center;
  gap: 0.625rem;
  font-weight: 600;
  font-size: 0.95rem;
  color: var(--text);
}
.kv-header .brand .dot {
  width: 10px; height: 10px; border-radius: 999px;
  background: var(--matcha);
}
.kv-header .meta {
  font-size: 0.75rem;
  color: var(--text-muted);
}

/* Main row */
#app-row {
  display: flex !important;
  flex-wrap: nowrap !important;
  gap: 0 !important;
  align-items: flex-start !important;
}

#voice-panel {
  background: var(--surface);
  border-right: 1px solid var(--border);
  padding: 0 !important;
  display: flex;
  flex-direction: column;
  overflow: hidden;
  min-width: 260px;
  max-width: 320px;
  width: 320px;
}

/* Prevent accordion content from stretching the panel width */
#voice-panel .accordion > div,
#voice-panel .accordion .inner,
#voice-panel .accordion [data-testid="block"],
#voice-panel .accordion .block {
  min-width: 0 !important;
  max-width: 100% !important;
  overflow: hidden !important;
  box-sizing: border-box !important;
}

#main-panel {
  background: var(--bg);
  padding: 1rem 1.25rem 1.5rem !important;
  display: flex;
  flex-direction: column;
  gap: 0.75rem;
}

.panel-title {
  font-size: 0.78rem;
  font-weight: 600;
  letter-spacing: 0.02em;
  color: var(--text-soft);
  padding: 0.875rem 1rem 0.5rem;
}

/* Voice list as inbox rows */
.voice-list {
  border: none !important;
  background: transparent !important;
  padding: 0 !important;
  margin: 0 !important;
}
.voice-list .wrap, .voice-list > div {
  display: flex !important;
  flex-direction: column !important;
  gap: 0 !important;
  max-height: 280px;
  overflow-y: auto;
  padding: 0 !important;
}
.voice-list label {
  width: 100% !important;
  margin: 0 !important;
  padding: 0 1rem !important;
  height: 42px;
  display: flex !important;
  align-items: center;
  gap: 0.625rem;
  font-size: 0.875rem !important;
  color: var(--text);
  border: none !important;
  border-bottom: 1px solid var(--border-soft) !important;
  border-radius: 0 !important;
  background: transparent !important;
  cursor: pointer;
  transition: background 0.12s ease;
}
.voice-list label:hover {
  background: var(--surface-2) !important;
}
.voice-list label input[type="radio"] {
  appearance: none;
  width: 6px;
  height: 6px;
  border-radius: 999px;
  background: var(--border);
  border: none;
  margin: 0;
}
.voice-list label:has(input:checked) {
  background: var(--matcha-tint) !important;
  color: var(--matcha-d) !important;
  font-weight: 600;
}
.voice-list label:has(input:checked) input[type="radio"] {
  background: var(--matcha) !important;
}

.voice-desc-area {
  padding: 0.625rem 0.875rem !important;
  font-size: 0.78rem;
  color: var(--text-soft);
  min-height: 2.5rem;
  border-bottom: 1px solid var(--border-soft);
}
.voice-desc {
  line-height: 1.45;
}

/* Clone accordion */
#voice-panel .label-wrap, #voice-panel button.label-wrap {
  font-size: 0.82rem !important;
  font-weight: 500 !important;
  color: var(--text-soft) !important;
  padding: 0.625rem 1rem !important;
}
#voice-panel .accordion {
  border: none !important;
  border-top: 1px solid var(--border-soft) !important;
  background: transparent !important;
  border-radius: 0 !important;
  margin-top: auto;
}

/* Main area: tabs */
#mode-tabs {
  flex: 1;
  display: flex;
  flex-direction: column;
}
#mode-tabs .tab-nav, #mode-tabs > div > .tab-nav {
  border-bottom: 1px solid var(--border) !important;
  background: transparent !important;
  padding-left: 0 !important;
}
#mode-tabs .tab-nav button.selected {
  color: var(--matcha-d) !important;
  border-bottom: 2px solid var(--matcha) !important;
  font-weight: 600 !important;
  background: transparent !important;
}
#mode-tabs .tab-nav button {
  color: var(--text-muted) !important;
  background: transparent !important;
  font-size: 0.9rem !important;
  padding: 0.625rem 1rem !important;
}

/* Audio player */
.kv-audio {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  padding: 0.75rem !important;
}
.kv-audio canvas {
  min-height: 80px !important;
}
.kv-audio audio { width: 100% !important; }

/* Audio player control bar: align everything on one row */
.kv-audio .controls,
.kv-audio [class*="controls"] {
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  gap: 0.75rem !important;
  flex-wrap: nowrap !important;
}
/* 1x speed — realign it with the other buttons */
.kv-audio .speed,
.kv-audio button.speed,
.kv-audio [class*="speed"] {
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  align-self: center !important;
  height: 2rem !important;
  padding: 0 0.5rem !important;
  border: 1px solid var(--border) !important;
  border-radius: 6px !important;
  font-size: 0.78rem !important;
  color: var(--text-soft) !important;
  background: var(--surface) !important;
}
/* Play / pause button — matcha green */
.kv-audio button.play-pause,
.kv-audio [aria-label="Play"],
.kv-audio [aria-label="Pause"],
.kv-audio .play-pause-button,
.kv-audio button[class*="play-pause"] {
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  width: 2.5rem !important;
  height: 2.5rem !important;
  border-radius: 50% !important;
  background: oklch(50% 0.19 152) !important;
  border: none !important;
  color: oklch(99% 0.004 150) !important;
  box-shadow: 0 2px 6px oklch(50% 0.19 152 / 0.35) !important;
}
.kv-audio button.play-pause svg,
.kv-audio [aria-label="Play"] svg,
.kv-audio [aria-label="Pause"] svg,
.kv-audio .play-pause-button svg,
.kv-audio button[class*="play-pause"] svg {
  fill: oklch(99% 0.004 150) !important;
  color: oklch(99% 0.004 150) !important;
  width: 16px !important;
  height: 16px !important;
}
/* Fallback: force any SVG path inside audio controls to show */
.kv-audio button.play-pause path,
.kv-audio button[class*="play-pause"] path {
  fill: oklch(99% 0.004 150) !important;
  stroke: oklch(99% 0.004 150) !important;
}
/* Rewind / skip buttons — matcha tint */
.kv-audio [aria-label*="rewind"],
.kv-audio [aria-label*="skip"],
.kv-audio button[class*="skip"],
.kv-audio button[class*="rewind"] {
  color: var(--matcha-d) !important;
}
.kv-audio [aria-label*="rewind"] svg,
.kv-audio [aria-label*="skip"] svg { fill: var(--matcha-d) !important; }
/* Duration: give it breathing room so it's not covered by download icons */
.kv-audio .timestamps,
.kv-audio [class*="timestamps"],
.kv-audio .time-container {
  padding-right: 4.5rem !important;
}
/* Download/share icons: keep them from floating over the time */
.kv-audio .icon-button-wrapper,
.kv-audio [class*="icon-button-wrapper"],
.kv-audio .action-buttons {
  top: 0.5rem !important;
  right: 0.5rem !important;
}

/* Textareas / inputs */
#main-panel textarea, #main-panel input[type="text"] {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
  color: var(--text) !important;
  font-family: inherit !important;
  font-size: 0.92rem !important;
  padding: 0.75rem 0.875rem !important;
  line-height: 1.55 !important;
}
#main-panel textarea:focus, #main-panel input[type="text"]:focus {
  outline: none !important;
  border-color: var(--matcha) !important;
  box-shadow: 0 0 0 3px var(--matcha-tint) !important;
}

/* Bottom bar */
#narrate-bar, #interview-bar {
  display: flex !important;
  align-items: center;
  gap: 0.75rem;
  padding-top: 0.5rem;
}
.cfg-accordion {
  flex: 1;
  background: transparent !important;
  border: none !important;
}
.cfg-accordion .label-wrap, .cfg-accordion button.label-wrap {
  font-size: 0.8rem !important;
  color: var(--text-muted) !important;
  padding: 0.5rem 0.75rem !important;
  background: transparent !important;
  border: 1px solid var(--border) !important;
  border-radius: 8px !important;
}

/* Primary button — Gradio 5 renders the button itself with .kv-btn, not a wrapper */
button.kv-btn, .kv-btn button {
  height: 44px !important;
  background: oklch(50% 0.19 152) !important;
  color: oklch(99% 0.004 150) !important;
  border: none !important;
  border-radius: 10px !important;
  font-weight: 650 !important;
  font-size: 0.95rem !important;
  letter-spacing: -0.01em !important;
  padding: 0 1.5rem !important;
  cursor: pointer;
  box-shadow: 0 2px 8px oklch(50% 0.19 152 / 0.38), 0 1px 2px oklch(50% 0.19 152 / 0.2) !important;
  transition: background 0.12s ease, box-shadow 0.12s ease, transform 0.07s ease !important;
}
button.kv-btn:hover, .kv-btn button:hover {
  background: oklch(44% 0.2 152) !important;
  box-shadow: 0 4px 16px oklch(50% 0.19 152 / 0.45), 0 2px 4px oklch(50% 0.19 152 / 0.25) !important;
}
button.kv-btn:active, .kv-btn button:active { transform: translateY(1px) !important; }
button.kv-btn:disabled, .kv-btn button:disabled { background: oklch(82% 0.008 150) !important; color: var(--text-muted) !important; opacity: 1; cursor: not-allowed; box-shadow: none !important; }
.kv-btn button:active { transform: translateY(1px) !important; box-shadow: 0 1px 4px oklch(50% 0.19 152 / 0.3) !important; }
.kv-btn button:disabled { background: oklch(82% 0.008 150) !important; color: var(--text-muted) !important; opacity: 1; cursor: not-allowed; box-shadow: none !important; }

/* Speaker config */
.speaker-config-label {
  font-size: 0.78rem;
  font-weight: 600;
  color: var(--text-soft);
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  margin-bottom: 0.5rem;
}
.speaker-cols-header {
  display: flex;
  gap: 0.5rem;
  font-size: 0.7rem;
  font-weight: 500;
  color: var(--text-muted);
  letter-spacing: 0.04em;
  text-transform: uppercase;
}
.speaker-cols-header span:first-child { flex: 1; min-width: 0; }
.speaker-cols-header span:last-child { flex: 2; min-width: 0; }

#speakers-form {
  --block-background-fill: transparent;
  --block-border-color: transparent;
  --block-border-width: 0px;
  --block-shadow: none;
  --block-padding: 0px;
  border: none !important;
  background: transparent !important;
  box-shadow: none !important;
  padding: 0 !important;
  gap: 0 !important;
}
#speakers-form .block,
#speakers-form > div,
#speakers-form > div > div {
  border: none !important;
  background: transparent !important;
  box-shadow: none !important;
  padding: 0 !important;
  margin: 0 !important;
}
#speakers-form > .gap { gap: 0 !important; }

.speaker-row {
  align-items: center !important;
  gap: 0.5rem !important;
  padding: 0.3rem 0 !important;
  border-bottom: 1px solid var(--border-soft) !important;
  margin: 0 !important;
}
.speaker-row:last-child { border-bottom: none !important; }

/* Name textarea — render as single-line input */
#speakers-form textarea {
  resize: none !important;
  overflow: hidden !important;
  height: 36px !important;
  min-height: 36px !important;
  max-height: 36px !important;
  padding: 0 0.75rem !important;
  line-height: 36px !important;
  border: 1px solid var(--border) !important;
  border-radius: 7px !important;
  background: var(--surface) !important;
  font-size: 0.875rem !important;
  font-family: inherit !important;
  color: var(--text) !important;
}
#speakers-form textarea:focus {
  outline: none !important;
  border-color: var(--matcha) !important;
  box-shadow: 0 0 0 2px var(--matcha-tint) !important;
}

/* Dropdown — clean, no outer border wrapper */
#speakers-form select,
#speakers-form .wrap-inner,
#speakers-form .secondary-wrap {
  height: 36px !important;
  border: 1px solid var(--border) !important;
  border-radius: 7px !important;
  background: var(--surface) !important;
  font-size: 0.875rem !important;
  font-family: inherit !important;
  color: var(--text) !important;
  padding: 0 0.75rem !important;
}

/* Dropdowns */
#main-panel .wrap-inner, #main-panel select, #main-panel .secondary-wrap {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 8px !important;
}

/* Form labels (kept minimal) */
#main-panel label > span, #main-panel .label > span {
  font-size: 0.78rem !important;
  color: var(--text-soft) !important;
  font-weight: 500 !important;
}

/* Hide empty filler labels on textareas with label="" */
#main-panel label[for] > span:empty { display: none !important; }

/* Script markdown editor (CodeMirror / gr.Code) */
#script-editor {
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
  overflow: hidden !important;
  box-shadow: none !important;
}
#script-editor .block {
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
  border-radius: 10px !important;
  overflow: hidden !important;
}
#script-editor .cm-editor {
  border-radius: 10px !important;
  font-size: 0.875rem !important;
  background: var(--surface) !important;
}
#script-editor .cm-editor.cm-focused {
  outline: none !important;
  box-shadow: 0 0 0 3px var(--matcha-tint) !important;
}
#script-editor .cm-content {
  font-family: system-ui, -apple-system, "Noto Sans Khmer", sans-serif !important;
  line-height: 1.65 !important;
  padding: 0.75rem 1rem !important;
  caret-color: var(--matcha) !important;
}
#script-editor .cm-gutters {
  background: var(--surface-2) !important;
  border-right: 1px solid var(--border-soft) !important;
  color: var(--text-muted) !important;
  font-size: 0.75rem !important;
}
#script-editor .cm-activeLineGutter,
#script-editor .cm-activeLine {
  background: var(--matcha-tint) !important;
}
/* Markdown bold (**speaker**) gets a subtle highlight */
#script-editor .ͼb { color: var(--matcha-d) !important; font-weight: 600 !important; }
#script-editor .ͼe { color: var(--text-soft) !important; font-style: italic !important; }
"""

HEADER = """
<div class="kv-header">
  <div class="brand">
    <span class="dot"></span>
    <span>KOOMPI TTS</span>
  </div>
  <div class="meta">powered by VoxCPM2</div>
</div>
"""

INITIAL_DESC = f'<div class="voice-desc">{VOICE_PRESETS[ALL_KEYS[0]]}</div>'


with gr.Blocks(css=CSS, title="KOOMPI TTS · powered by VoxCPM2", theme=gr.themes.Base()) as demo:
    cloned_voices = gr.State(value=[])

    gr.HTML(HEADER)

    with gr.Row(elem_id="app-row"):
        with gr.Column(scale=3, min_width=260, elem_id="voice-panel"):
            gr.HTML('<div class="panel-title">Voices</div>')
            voice_radio = gr.Radio(
                choices=ALL_KEYS,
                value=ALL_KEYS[0],
                show_label=False,
                container=False,
                elem_classes="voice-list",
            )
            voice_desc = gr.HTML(value=INITIAL_DESC, elem_classes="voice-desc-area")

            with gr.Accordion("+ Clone a voice", open=False):
                clone_audio = gr.Audio(
                    type="filepath",
                    label="Reference audio (5 to 30 seconds)",
                    sources=["upload", "microphone"],
                )
                clone_name = gr.Textbox(
                    label="Voice name",
                    placeholder="e.g. My Voice",
                    lines=1,
                )
                clone_btn = gr.Button("Save voice", size="sm", elem_classes="kv-btn", interactive=False)

        with gr.Column(scale=7, elem_id="main-panel"):
            with gr.Tabs(elem_id="mode-tabs"):
                with gr.Tab("ថតសំឡេង"):
                    audio_out = gr.Audio(
                        type="filepath",
                        show_label=False,
                        interactive=False,
                        elem_classes="kv-audio",
                    )
                    text_in = gr.Textbox(
                        label="",
                        lines=6,
                        max_lines=20,
                        show_label=False,
                        placeholder="បញ្ចូលអត្ថបទខ្មែររបស់អ្នកនៅទីនេះ…",
                    )
                    custom_voice = gr.Textbox(
                        label="",
                        lines=1,
                        visible=False,
                        show_label=False,
                        placeholder="Describe your voice in plain English…",
                    )
                    with gr.Row(elem_id="narrate-bar"):
                        with gr.Accordion("Advanced", open=False, elem_classes="cfg-accordion"):
                            cfg_in = gr.Slider(
                                1.0, 3.0, value=1.5, step=0.1,
                                label="Voice adherence",
                            )
                        narrate_btn = gr.Button(
                            "បង្កើតសំឡេង",
                            variant="primary",
                            elem_classes="kv-btn",
                            scale=2,
                        )

                with gr.Tab("ការសម្ភាស"):
                    audio_out_iv = gr.Audio(
                        type="filepath",
                        show_label=False,
                        interactive=False,
                        elem_classes="kv-audio",
                    )
                    gr.HTML("""
<div class="speaker-config-label">
  Speakers
  <span class="speaker-cols-header"><span>Name</span><span>Voice</span></span>
</div>
""")
                    with gr.Column(elem_id="speakers-form"):
                        with gr.Row(elem_classes="speaker-row"):
                            sp1_name = gr.Textbox(
                                show_label=False, placeholder="ចំណិត", lines=1, scale=1,
                                container=False,
                            )
                            sp1_voice = gr.Dropdown(
                                choices=ALL_KEYS, value=ALL_KEYS[2],
                                show_label=False, scale=2, container=False,
                            )
                        with gr.Row(elem_classes="speaker-row"):
                            sp2_name = gr.Textbox(
                                show_label=False, placeholder="ភ្ញៀវ", lines=1, scale=1,
                                container=False,
                            )
                            sp2_voice = gr.Dropdown(
                                choices=ALL_KEYS, value=ALL_KEYS[0],
                                show_label=False, scale=2, container=False,
                            )
                        with gr.Row(elem_classes="speaker-row"):
                            sp3_name = gr.Textbox(
                                show_label=False, placeholder="optional", lines=1, scale=1,
                                container=False,
                            )
                            sp3_voice = gr.Dropdown(
                                choices=ALL_KEYS, value=ALL_KEYS[0],
                                show_label=False, scale=2, container=False,
                            )
                    script_in = gr.Code(
                        label="Script",
                        language="markdown",
                        lines=12,
                        value="",
                        elem_id="script-editor",
                    )
                    with gr.Row(elem_id="interview-bar"):
                        with gr.Accordion("Advanced", open=False, elem_classes="cfg-accordion"):
                            cfg_in_iv = gr.Slider(
                                1.0, 3.0, value=1.5, step=0.1,
                                label="Voice adherence",
                            )
                        interview_btn = gr.Button(
                            "បង្កើតសំឡេង",
                            variant="primary",
                            elem_classes="kv-btn",
                            scale=2,
                        )

    # ── Event wiring ───────────────────────────────────────────────────────
    voice_radio.change(
        fn=on_voice_select,
        inputs=[voice_radio, cloned_voices],
        outputs=[custom_voice, voice_desc],
    )

    clone_name.change(
        fn=lambda name: gr.update(interactive=bool((name or "").strip())),
        inputs=[clone_name],
        outputs=[clone_btn],
    )

    clone_btn.click(
        fn=save_cloned_voice,
        inputs=[clone_name, clone_audio, cloned_voices],
        outputs=[
            cloned_voices,
            voice_radio,
            clone_name,
            clone_audio,
            sp1_voice,
            sp2_voice,
            sp3_voice,
        ],
    )

    narrate_btn.click(
        fn=lambda: gr.update(value=None),
        outputs=[audio_out],
    ).then(
        fn=do_narrate,
        inputs=[text_in, voice_radio, custom_voice, cloned_voices, cfg_in],
        outputs=[audio_out],
        api_name="generate",
    )

    interview_btn.click(
        fn=lambda: gr.update(value=None),
        outputs=[audio_out_iv],
    ).then(
        fn=do_interview,
        inputs=[
            script_in,
            sp1_name, sp1_voice,
            sp2_name, sp2_voice,
            sp3_name, sp3_voice,
            cloned_voices,
            cfg_in_iv,
        ],
        outputs=[audio_out_iv],
    )


if __name__ == "__main__":
    demo.queue(max_size=5).launch()
