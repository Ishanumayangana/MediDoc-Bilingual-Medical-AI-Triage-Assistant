from __future__ import annotations

import os
from typing import Optional

from google import genai
from google.genai import types


def _get_api_key() -> Optional[str]:
    return os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")


def transcribe_audio_bytes(audio_bytes: bytes, mime_type: str, language: str = "Auto") -> str:
    """Transcribe browser-recorded audio using Gemini.

    The transcript preserves the original spoken language so the app can
    support both English and Sinhala inputs.
    """
    api_key = _get_api_key()
    if not api_key or not audio_bytes:
        return ""

    client = genai.Client(api_key=api_key)
    language_hint = (language or "Auto").strip().lower()

    if language_hint.startswith("sinh"):
        prompt = (
            "Transcribe this audio into Sinhala script only. "
            "Return only the transcript, with no explanation."
        )
    elif language_hint.startswith("english"):
        prompt = (
            "Transcribe this audio into English only. "
            "Return only the transcript, with no explanation."
        )
    else:
        prompt = (
            "Transcribe this audio exactly and preserve the original language. "
            "Return only the transcript, with no explanation."
        )

    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        contents=[
            prompt,
            types.Part.from_bytes(data=audio_bytes, mime_type=mime_type or "audio/webm"),
        ],
    )

    transcript = (response.text or "").strip()
    return transcript
