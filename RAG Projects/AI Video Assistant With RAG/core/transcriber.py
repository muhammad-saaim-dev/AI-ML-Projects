import base64
import mimetypes
import os
import time

import requests
import whisper
from dotenv import load_dotenv

load_dotenv()

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")

_model = None


def load_model():
    """Load and cache the Whisper model configured by WHISPER_MODEL."""
    global _model
    if _model is None:
        print(f"Loading Whisper model: {WHISPER_MODEL}...")
        _model = whisper.load_model(WHISPER_MODEL)
        print("Whisper model loaded successfully")
    return _model


def transcribe_chunk(
    chunk_path: str,
    translate: bool = False,
    use_gemini: bool = False,
    roman_urdu: bool = True,
) -> str:
    """Transcribe (or translate to English) a single audio chunk via Gemini or Whisper."""
    if use_gemini:
        return transcribe_audio_gemini(
            chunk_path, translate=translate, roman_urdu=roman_urdu
        )

    model = load_model()
    task = "translate" if translate else "transcribe"
    result = model.transcribe(chunk_path, task=task)
    return result["text"].strip()


def transcribe_all(
    chunks: list,
    translate: bool = False,
    language: str = "auto",
    roman_urdu: bool = True,
) -> str:
    """Transcribe all audio chunks using Gemini for Hindi/Urdu or Whisper otherwise."""
    use_gemini = is_hindi_or_urdu(language)
    full_transcript = ""

    for i, chunk in enumerate(chunks):
        print(f"Transcribing chunk {i + 1} ")
        text = transcribe_chunk(
            chunk, translate=translate, use_gemini=use_gemini, roman_urdu=roman_urdu
        )
        full_transcript += text + " "

    print("Transcription Completed")
    return full_transcript.strip()


# ── Gemini API fallback for Hindi / Urdu audio & video ───────────────────────
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_UPLOAD_URL = "https://generativelanguage.googleapis.com/upload/v1beta/files"
GEMINI_FALLBACK_MODELS = ("gemini-3-flash-preview", "gemini-flash-latest")
HINDI_URDU_LANGUAGES = {"hi", "ur", "hindi", "urdu", "hinglish", "hi-in", "ur-in", "ur-pk"}
INLINE_MAX_BYTES = 15 * 1024 * 1024


def is_hindi_or_urdu(language: str | None) -> bool:
    """Return True if the language name or ISO/BCP-47 code indicates Hindi or Urdu."""
    if not language:
        return False
    normalized = language.strip().lower()
    return normalized in HINDI_URDU_LANGUAGES or normalized.startswith(("hi-", "ur-"))


def _get_gemini_api_key() -> str:
    """Fetch Gemini API key from environment or raise a clear error."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY or GOOGLE_API_KEY in environment.")
    return api_key


def _gemini_generate(parts: list[dict], generation_config: dict | None = None) -> str:
    """Send a generateContent request to Gemini with retry/fallback on transient errors."""
    api_key = _get_gemini_api_key()
    payload: dict = {"contents": [{"parts": parts}]}
    if generation_config:
        payload["generationConfig"] = generation_config

    models = [GEMINI_MODEL] + [m for m in GEMINI_FALLBACK_MODELS if m != GEMINI_MODEL]
    last_error = "Gemini API request failed"

    for model_name in models:
        for attempt in range(2):
            response = requests.post(
                f"{GEMINI_BASE_URL}/models/{model_name}:generateContent",
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                json=payload,
                timeout=300,
            )
            if response.ok:
                data = response.json()
                candidates = data.get("candidates") or []
                if not candidates:
                    raise RuntimeError(f"Gemini API returned no candidates: {data}")
                response_parts = candidates[0].get("content", {}).get("parts", [])
                return "".join(
                    part.get("text", "")
                    for part in response_parts
                    if "text" in part and not part.get("thought")
                ).strip()

            last_error = f"Gemini API error on {model_name} ({response.status_code}): {response.text[:400]}"
            if response.status_code == 404:
                break
            if response.status_code in (429, 500, 502, 503, 504):
                if attempt == 0:
                    time.sleep(2)
                continue
            raise RuntimeError(last_error)

    raise RuntimeError(last_error)


def _transcription_prompt(translate: bool, roman_urdu: bool = True) -> str:
    """Build the Gemini transcription/translation prompt."""
    if translate:
        return (
            "Transcribe the full spoken content accurately and translate it into English. "
            "Return only the English transcript text without extra commentary."
        )
    if roman_urdu:
        return (
            "Transcribe the full spoken Hindi/Urdu content accurately in Roman Urdu "
            "(using Latin/English letters only, e.g., 'Main arz karoon ga...'). "
            "Do not use Urdu/Arabic or Devanagari script. "
            "Return only the Roman Urdu transcript text without extra commentary."
        )
    return (
        "Transcribe the full spoken content accurately in its original language "
        "(Urdu, Hindi, or English). Return only the transcript text without extra commentary."
    )


def detect_youtube_language(url: str) -> str:
    """Detect the primary spoken ISO-639-1 language code of a YouTube video via Gemini."""
    code = _gemini_generate(
        [
            {"fileData": {"fileUri": url}},
            {
                "text": (
                    "What is the main spoken language in this video? "
                    "Reply with ONLY the two-letter lowercase ISO-639-1 code (e.g., en, hi, ur, ar, es)."
                )
            },
        ],
        generation_config={"temperature": 0, "maxOutputTokens": 16},
    )
    return code.strip().lower().strip(".,:;\"' ")


def transcribe_youtube_gemini(
    url: str, translate: bool = False, roman_urdu: bool = True
) -> str:
    """Transcribe (or translate to English) a YouTube video directly via Gemini API."""
    return _gemini_generate(
        [
            {"fileData": {"fileUri": url}},
            {"text": _transcription_prompt(translate, roman_urdu=roman_urdu)},
        ]
    )


def _upload_gemini_file(file_path: str, mime_type: str) -> tuple[str, str]:
    """Upload a local audio file via Gemini resumable Files API and return (name, uri)."""
    api_key = _get_gemini_api_key()
    file_size = os.path.getsize(file_path)

    start_resp = requests.post(
        GEMINI_UPLOAD_URL,
        headers={
            "x-goog-api-key": api_key,
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(file_size),
            "X-Goog-Upload-Header-Content-Type": mime_type,
            "Content-Type": "application/json",
        },
        json={"file": {"display_name": os.path.basename(file_path)}},
        timeout=60,
    )
    if not start_resp.ok:
        raise RuntimeError(f"Gemini upload init failed ({start_resp.status_code}): {start_resp.text[:300]}")

    upload_url = start_resp.headers["x-goog-upload-url"]
    with open(file_path, "rb") as fh:
        upload_resp = requests.post(
            upload_url,
            headers={
                "Content-Length": str(file_size),
                "X-Goog-Upload-Offset": "0",
                "X-Goog-Upload-Command": "upload, finalize",
            },
            data=fh,
            timeout=300,
        )
    if not upload_resp.ok:
        raise RuntimeError(f"Gemini upload failed ({upload_resp.status_code}): {upload_resp.text[:300]}")

    file_info = upload_resp.json()["file"]
    file_name = file_info["name"]

    while file_info.get("state") == "PROCESSING":
        time.sleep(2)
        status_resp = requests.get(
            f"{GEMINI_BASE_URL}/{file_name}",
            headers={"x-goog-api-key": api_key},
            timeout=30,
        )
        if not status_resp.ok:
            break
        file_info = status_resp.json()

    return file_name, file_info["uri"]


def _delete_gemini_file(file_name: str) -> None:
    """Best-effort deletion of a temporary file uploaded to Gemini Files API."""
    try:
        requests.delete(
            f"{GEMINI_BASE_URL}/{file_name}",
            headers={"x-goog-api-key": _get_gemini_api_key()},
            timeout=15,
        )
    except requests.RequestException:
        pass


def transcribe_audio_gemini(
    audio_path: str, translate: bool = False, roman_urdu: bool = True
) -> str:
    """Transcribe (or translate to English) a local audio file via Gemini API."""
    mime_type = mimetypes.guess_type(audio_path)[0] or "audio/wav"
    prompt = _transcription_prompt(translate, roman_urdu=roman_urdu)

    if os.path.getsize(audio_path) <= INLINE_MAX_BYTES:
        with open(audio_path, "rb") as fh:
            encoded = base64.b64encode(fh.read()).decode("ascii")
        return _gemini_generate(
            [
                {"inlineData": {"mimeType": mime_type, "data": encoded}},
                {"text": prompt},
            ]
        )

    file_name, file_uri = _upload_gemini_file(audio_path, mime_type)
    try:
        return _gemini_generate(
            [
                {"fileData": {"mimeType": mime_type, "fileUri": file_uri}},
                {"text": prompt},
            ]
        )
    finally:
        _delete_gemini_file(file_name)


def transcribe_video(
    source: str,
    translate: bool = False,
    language: str = "auto",
    roman_urdu: bool = True,
) -> str:
    """Transcribe a YouTube link or local file, routing Hindi/Urdu videos to Gemini API."""
    if source.startswith(("http://", "https://")):
        if is_hindi_or_urdu(language):
            print("Hindi/Urdu video link selected. Transcribing with Gemini API...")
            return transcribe_youtube_gemini(
                source, translate=translate, roman_urdu=roman_urdu
            )

        if language.strip().lower() == "auto":
            detected = detect_youtube_language(source)
            if is_hindi_or_urdu(detected):
                print(
                    f"Detected Hindi/Urdu video ({detected}). Transcribing with Gemini API..."
                )
                return transcribe_youtube_gemini(
                    source, translate=translate, roman_urdu=roman_urdu
                )

    from utils.audio_processor import process_input

    chunks = process_input(source)
    return transcribe_all(
        chunks, translate=translate, language=language, roman_urdu=roman_urdu
    )
