import shutil
import tempfile
import time
from pathlib import Path

from gradio_client import Client, handle_file

OFFICIAL_SPACE = "openbmb/VoxCPM-Demo"


class VoxCPMClient:
    """Calls the official VoxCPM-Demo Space — no GPU required on our end."""

    def __init__(self, space_id: str = OFFICIAL_SPACE):
        self._client = Client(space_id)
        self._tmpdir = Path(tempfile.mkdtemp(prefix="voxcpm_client_"))

    def generate(
        self,
        text: str,
        ref_audio_path: str | None = None,
        voice_prompt: str = "",
        cfg_value: float = 2.0,
        retries: int = 3,
    ) -> str:
        """
        Call /generate on the Space.
        Returns a local path to the downloaded WAV (owned by this client).
        """
        for attempt in range(retries):
            try:
                result = self._client.predict(
                    text_input=text,
                    control_instruction=voice_prompt,
                    reference_wav_path_input=handle_file(ref_audio_path) if ref_audio_path else None,
                    use_prompt_text=False,
                    prompt_text_input="",
                    cfg_value_input=cfg_value,
                    do_normalize=True,
                    denoise=False,
                    api_name="/generate",
                )
                dst = self._tmpdir / f"gen_{int(time.time() * 1000)}.wav"
                shutil.copy(result, dst)
                return str(dst)
            except Exception as exc:
                if attempt == retries - 1:
                    raise
                wait = 2 ** (attempt + 1)
                print(f"  [retry {attempt + 1}/{retries}] {exc} — waiting {wait}s")
                time.sleep(wait)

    def cleanup(self) -> None:
        shutil.rmtree(self._tmpdir, ignore_errors=True)
