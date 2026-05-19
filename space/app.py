import tempfile
from typing import Optional
import gradio as gr
import soundfile as sf

_model = None


def _get_model():
    global _model
    if _model is None:
        from voxcpm import VoxCPM
        _model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
    return _model


def generate(text: str, ref_audio: Optional[str], voice_prompt: str, cfg_value: float) -> str:
    model = _get_model()
    if ref_audio:
        wav = model.generate(
            text=text,
            reference_wav_path=ref_audio,
            cfg_value=cfg_value,
            inference_timesteps=10,
        )
    else:
        final_text = f"({voice_prompt}){text}" if voice_prompt else text
        wav = model.generate(
            text=final_text,
            cfg_value=cfg_value,
            inference_timesteps=10,
        )
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    sf.write(tmp.name, wav, model.tts_model.sample_rate)
    return tmp.name


CSS = """
/* ── Tokens ────────────────────────────────────────────────────── */
:root {
    --bg:           oklch(97.5% 0.009 148);
    --panel-l:      oklch(99.5% 0.004 148);
    --panel-r:      oklch(95%   0.02  148);
    --border:       oklch(86%   0.02  148);
    --border-soft:  oklch(91%   0.014 148);
    --text:         oklch(17%   0.008 148);
    --text-mid:     oklch(45%   0.019 148);
    --text-soft:    oklch(62%   0.015 148);
    --matcha:       oklch(55%   0.12  152);
    --matcha-d:     oklch(48%   0.12  152);
    --matcha-tint:  oklch(55%   0.12  152 / 0.1);
    --matcha-ring:  oklch(55%   0.12  152 / 0.22);
    --matcha-light: oklch(92%   0.03  148);
}

/* ── Shell ─────────────────────────────────────────────────────── */
body, .gradio-container {
    background: var(--bg) !important;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", system-ui, sans-serif !important;
}
.gradio-container {
    max-width: 1280px !important;
    padding: 0 1.25rem 2.5rem !important;
}
.main, .contain, #root > div {
    max-width: 1280px !important;
}
footer, .built-with { display: none !important; }

/* ── Header ────────────────────────────────────────────────────── */
.kv-header {
    display: flex;
    align-items: center;
    gap: 0.875rem;
    padding: 1.875rem 0 1.625rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1.5rem;
}
.kv-icon {
    width: 38px; height: 38px; flex-shrink: 0;
    background: var(--matcha);
    border-radius: 9px;
    display: flex; align-items: center; justify-content: center;
    font-size: 18px;
    box-shadow: 0 1px 4px oklch(55% 0.12 152 / 0.28);
}
.kv-header h1 {
    font-size: 1.125rem !important;
    font-weight: 650 !important;
    color: var(--text) !important;
    letter-spacing: -0.018em !important;
    margin: 0 0 0.15rem !important;
    line-height: 1.2 !important;
}
.kv-header p {
    font-size: 0.8rem !important;
    color: var(--text-soft) !important;
    margin: 0 !important;
}

/* ── Two-column dashboard ──────────────────────────────────────── */
#input-panel {
    background: var(--panel-l) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px 0 0 14px !important;
    padding: 1.5rem !important;
    gap: 0 !important;
}
#output-panel {
    background: var(--panel-r) !important;
    border: 1px solid var(--border) !important;
    border-left: none !important;
    border-radius: 0 14px 14px 0 !important;
    padding: 1.5rem !important;
    display: flex !important;
    flex-direction: column !important;
}

/* Panel headings */
.panel-head {
    font-size: 0.6875rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-soft);
    margin: 0 0 1rem;
}
.panel-head.output { color: var(--matcha); }

/* ── Section labels inside input panel ─────────────────────────── */
.kv-label {
    font-size: 0.6875rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--text-soft);
    margin: 1.375rem 0 0.5rem;
}
.kv-label.first { margin-top: 0; }

/* ── Or divider ────────────────────────────────────────────────── */
.kv-or {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    margin: 0.875rem 0;
    font-size: 0.75rem;
    font-weight: 500;
    color: var(--text-soft);
}
.kv-or::before, .kv-or::after {
    content: "";
    flex: 1;
    height: 1px;
    background: var(--border-soft);
}

/* ── Component resets ──────────────────────────────────────────── */
.block {
    background: transparent !important;
    border-color: var(--border) !important;
    border-radius: 8px !important;
    box-shadow: none !important;
}
.block:has(textarea):focus-within,
.block:has(input):focus-within {
    border-color: var(--matcha) !important;
    box-shadow: 0 0 0 3px var(--matcha-ring) !important;
}

/* Input backgrounds */
textarea, input[type="text"] {
    background: var(--panel-l) !important;
    color: var(--text) !important;
    font-size: 0.9rem !important;
    line-height: 1.65 !important;
    border: none !important;
}
textarea::placeholder { color: var(--text-soft) !important; }

/* Labels */
label span, .label-wrap span {
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    color: var(--text-mid) !important;
    letter-spacing: -0.003em !important;
}

/* Slider accent */
input[type="range"] { accent-color: var(--matcha) !important; }

/* Accordion */
details > summary, .accordion > .label-wrap {
    background: transparent !important;
    border: none !important;
    padding: 0.4rem 0 !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    color: var(--text-soft) !important;
    cursor: pointer !important;
}
.accordion .block {
    border: none !important;
    box-shadow: none !important;
}

/* ── Generate button ───────────────────────────────────────────── */
.kv-btn button {
    height: 46px !important;
    width: 100% !important;
    background: var(--matcha) !important;
    border-color: var(--matcha) !important;
    color: oklch(98% 0.004 148) !important;
    font-size: 0.9rem !important;
    font-weight: 650 !important;
    letter-spacing: -0.008em !important;
    border-radius: 8px !important;
    margin-top: 1.25rem !important;
    transition: background 150ms cubic-bezier(0.16,1,0.3,1),
                box-shadow 150ms cubic-bezier(0.16,1,0.3,1),
                transform 80ms ease-out !important;
    box-shadow: 0 1px 3px oklch(55% 0.12 152 / 0.3) !important;
}
.kv-btn button:hover {
    background: var(--matcha-d) !important;
    border-color: var(--matcha-d) !important;
    box-shadow: 0 3px 10px oklch(55% 0.12 152 / 0.28) !important;
}
.kv-btn button:active { transform: translateY(1px) !important; }

/* ── Output panel audio ────────────────────────────────────────── */
.kv-audio .block {
    background: var(--panel-l) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    padding: 1rem 1rem 0.75rem !important;
    flex: 1 !important;
}
.kv-audio audio { width: 100% !important; }

/* Output caption */
.kv-caption {
    margin-top: 1.25rem;
    padding-top: 1.125rem;
    border-top: 1px solid var(--border-soft);
    font-size: 0.775rem;
    color: var(--text-soft);
    line-height: 1.6;
}
.kv-caption strong { color: var(--text-mid); font-weight: 600; }

/* Info text */
span.info { font-size: 0.75rem !important; color: var(--text-soft) !important; }
"""

HEADER = """
<div class="kv-header">
  <div class="kv-icon">🍵</div>
  <div>
    <h1>Khmer Voice</h1>
    <p>Natural speech synthesis in Khmer and 29 other languages &middot; VoxCPM2 &middot; KOOMPI</p>
  </div>
</div>
"""

OUTPUT_CAPTION = """
<div class="kv-caption">
  <strong>Voice design:</strong> describe a voice in the prompt field, leave reference audio empty.<br>
  <strong>Voice cloning:</strong> upload a reference clip; voice prompt is ignored.<br>
  Supports Khmer, English, Chinese, Japanese, Vietnamese and 25 more languages.
</div>
"""

with gr.Blocks(css=CSS, title="Khmer Voice · KOOMPI") as demo:
    gr.HTML(HEADER)

    with gr.Row(equal_height=True):

        # ── Left: inputs ──────────────────────────────────────────
        with gr.Column(scale=5, elem_id="input-panel"):
            gr.HTML('<div class="panel-head">Input</div>')

            gr.HTML('<div class="kv-label first">Script</div>')
            text_in = gr.Textbox(
                label="Text to speak",
                lines=7,
                max_lines=20,
                placeholder=(
                    "ខ្មែរ: សួស្តី! ខ្ញុំឈ្មោះ KOOMPI AI ។\n"
                    "English: Hello, welcome to our podcast...\n"
                    "中文: 你好，欢迎来到我们的节目..."
                ),
            )

            gr.HTML('<div class="kv-label">Voice</div>')
            voice_prompt_in = gr.Textbox(
                label="Describe a voice",
                placeholder='e.g. "Warm female broadcaster, calm pace" or "ស្ត្រី ធម្មជាតិ ថ្នមៗ"',
                lines=2,
                info="Describe any voice. Leave empty for the default.",
            )

            gr.HTML('<div class="kv-or">or clone from audio</div>')

            ref_audio_in = gr.Audio(
                label="Reference audio — WAV or MP3, under 50 s",
                type="filepath",
                sources=["upload"],
            )

            with gr.Accordion("Advanced settings", open=False):
                cfg_in = gr.Slider(
                    minimum=1.0, maximum=3.0, value=2.0, step=0.1,
                    label="Voice adherence",
                    info="How strictly output follows the voice description. 2.0 recommended.",
                )

            btn = gr.Button("Generate Audio", variant="primary", elem_classes="kv-btn")

        # ── Right: output ─────────────────────────────────────────
        with gr.Column(scale=4, elem_id="output-panel"):
            gr.HTML('<div class="panel-head output">Result</div>')

            audio_out = gr.Audio(
                label="Generated audio",
                type="filepath",
                show_label=False,
                interactive=False,
                elem_classes="kv-audio",
            )

            gr.HTML(OUTPUT_CAPTION)

    btn.click(
        fn=generate,
        inputs=[text_in, ref_audio_in, voice_prompt_in, cfg_in],
        outputs=[audio_out],
        api_name="generate",
    )

demo.queue(max_size=5).launch()
