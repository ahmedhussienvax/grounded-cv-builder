"""
cv_engine/ocr.py
────────────────
Image OCR for Arabic & English documents.

Dual strategy:
  1. PRIMARY: LLM vision API (GPT-4o, Gemini, Claude all read Arabic natively)
  2. FALLBACK: Tesseract OCR with ara+eng language packs (offline, free)

Supports: .jpg, .jpeg, .png, .bmp, .tiff, .webp
"""

from __future__ import annotations

from .diagnostics import log_message

import base64
import contextvars
from pathlib import Path

from . import config
from .budget import get_job_budget
from .diagnostics import format_safe_error


_ocr_call_count: contextvars.ContextVar[int] = contextvars.ContextVar("ocr_call_count", default=0)


def reset_ocr_count() -> None:
    _ocr_call_count.set(0)


def get_ocr_count() -> int:
    return _ocr_call_count.get()


SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def _image_to_base64(path: Path) -> str:
    """Read an image file and return its base64-encoded string."""
    data = path.read_bytes()
    return base64.b64encode(data).decode("utf-8")


def _mime_type(path: Path) -> str:
    ext = path.suffix.lower()
    mapping = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".bmp": "image/bmp",
        ".tiff": "image/tiff",
        ".tif": "image/tiff",
        ".webp": "image/webp",
    }
    return mapping.get(ext, "image/png")


# ── OCR prompt (bilingual) ────────────────────────────────────────────────────

OCR_PROMPT = (
    "Extract ALL text from this image exactly as written. "
    "The document may be in Arabic, English, or a mix of both.\n\n"
    "Rules:\n"
    "1. Preserve the original language — do NOT translate.\n"
    "2. Maintain the document structure (headings, bullet points, tables).\n"
    "3. For Arabic text, keep the original Arabic script.\n"
    "4. If the image contains a CV/resume, extract all sections including "
    "name, contact info, experience, education, skills, and certifications.\n"
    "5. If the image contains a certificate, extract the certificate title, "
    "issuing body, recipient name, date, and any ID numbers.\n"
    "6. Output plain text only, no markdown formatting.\n"
    "7. If any text is unclear, mark it as [unclear] rather than guessing."
)


# ── LLM Vision OCR ───────────────────────────────────────────────────────────

def _ocr_openai(image_path: Path, cfg: config.EngineConfig | None = None) -> str:
    cfg = cfg or config.get_config()
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("openai package required. Run: pip install openai")

    provider = cfg.llm_provider
    api_key = cfg.get_provider_key(provider)
    base_url = cfg.get_provider_base_url(provider)
    vision_model = cfg.get_vision_model(provider)

    budget = get_job_budget()
    req_timeout = budget.bound_read_timeout(cfg.read_timeout) if budget else cfg.read_timeout

    client_kwargs = {
        "api_key": api_key,
        "timeout": req_timeout,
        "max_retries": 0,
    }
    if base_url:
        client_kwargs["base_url"] = base_url

    client = OpenAI(**client_kwargs)
    b64 = _image_to_base64(image_path)
    mime = _mime_type(image_path)

    response = client.chat.completions.create(
        model=vision_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": OCR_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime};base64,{b64}",
                            "detail": "high",
                        },
                    },
                ],
            }
        ],
        max_tokens=4096,
    )
    return response.choices[0].message.content or ""


def _ocr_gemini(image_path: Path, cfg: config.EngineConfig | None = None) -> str:
    cfg = cfg or config.get_config()

    # Isolated per-request REST API call (no process-global configure)
    try:
        import requests
    except ImportError:
        raise ImportError("requests required for Gemini provider")

    b64 = _image_to_base64(image_path)
    mime = _mime_type(image_path)
    model_name = cfg.get_vision_model("gemini")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": cfg.gemini_api_key,
    }
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": OCR_PROMPT},
                    {"inlineData": {"mimeType": mime, "data": b64}},
                ]
            }
        ],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 4096},
    }

    budget = get_job_budget()
    req_timeout = budget.bound_timeout(cfg.connect_timeout, cfg.read_timeout) if budget else (cfg.connect_timeout, cfg.read_timeout)

    resp = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=req_timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    candidates = data.get("candidates", [])
    if candidates:
        parts = candidates[0].get("content", {}).get("parts", [])
        if parts:
            return parts[0].get("text", "")
    return ""


def _ocr_anthropic(image_path: Path, cfg: config.EngineConfig | None = None) -> str:
    cfg = cfg or config.get_config()
    try:
        import anthropic
    except ImportError:
        raise ImportError("anthropic package required. Run: pip install anthropic")

    budget = get_job_budget()
    req_timeout = budget.bound_read_timeout(cfg.read_timeout) if budget else cfg.read_timeout

    client = anthropic.Anthropic(api_key=cfg.anthropic_api_key, timeout=req_timeout, max_retries=0)
    b64 = _image_to_base64(image_path)
    mime = _mime_type(image_path)

    message = client.messages.create(
        model=cfg.get_vision_model("claude"),
        max_tokens=4096,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": mime,
                            "data": b64,
                        },
                    },
                    {"type": "text", "text": OCR_PROMPT},
                ],
            }
        ],
    )
    return message.content[0].text if message.content else ""


def _ocr_ollama(image_path: Path, cfg: config.EngineConfig | None = None) -> str:
    """Ollama vision models (llava, llama3.2-vision, etc.)"""
    cfg = cfg or config.get_config()
    try:
        import requests
    except ImportError:
        raise ImportError("requests required. Run: pip install requests")

    budget = get_job_budget()
    req_timeout = budget.bound_timeout(cfg.connect_timeout, cfg.read_timeout) if budget else (cfg.connect_timeout, cfg.read_timeout)

    b64 = _image_to_base64(image_path)

    resp = requests.post(
        f"{cfg.ollama_base_url}/api/chat",
        json={
            "model": cfg.get_vision_model("ollama"),
            "messages": [
                {
                    "role": "user",
                    "content": OCR_PROMPT,
                    "images": [b64],
                }
            ],
            "stream": False,
        },
        timeout=req_timeout,
    )
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "")


_OCR_DISPATCH = {
    "openai":      _ocr_openai,
    "custom":      _ocr_openai,
    "agentrouter": _ocr_openai,
    "openrouter":  _ocr_openai,
    "gemini":      _ocr_gemini,
    "claude":      _ocr_anthropic,
    "ollama":      _ocr_ollama,
}


# ── Tesseract fallback ────────────────────────────────────────────────────────

def _ocr_tesseract(image_path: Path, timeout: float | None = None) -> str:
    """
    Fallback OCR using Tesseract with Arabic + English language packs.
    Requires: pip install pytesseract Pillow
    And Tesseract installed with ara language data.
    """
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        raise ImportError(
            "Tesseract fallback requires: pip install pytesseract Pillow\n"
            "Plus Tesseract-OCR installed: https://github.com/UB-Mannheim/tesseract/wiki"
        )

    img = Image.open(image_path)
    kwargs = {}
    if timeout is not None:
        kwargs["timeout"] = max(0.001, float(timeout))

    # Try Arabic + English first, fall back to English only
    try:
        text = pytesseract.image_to_string(img, lang="ara+eng", **kwargs)
    except pytesseract.TesseractError:
        log_message("    [ocr] Arabic language pack not found, using English only.")
        log_message("    To add Arabic: download ara.traineddata from tessdata and place in Tesseract/tessdata/")
        text = pytesseract.image_to_string(img, lang="eng", **kwargs)

    return text


# ── Public API ────────────────────────────────────────────────────────────────

def ocr_image(image_path: Path, use_llm: bool = True, cfg: config.EngineConfig | None = None) -> str:
    """
    Extract text from an image file.
    Supports Arabic and English documents.

    Args:
        image_path: Path to the image file
        use_llm: If True, use the configured LLM vision API (recommended).
                 If False, use Tesseract OCR as fallback.
        cfg: Optional request-scoped EngineConfig. Defaults to current context config.

    Returns:
        Extracted text string.
    """
    cfg = cfg or config.get_config()
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not is_image_file(image_path):
        raise ValueError(f"Not a supported image format: {image_path.suffix}")

    log_message(f"    [ocr] Processing: {image_path.name}")

    budget = get_job_budget()
    if budget is not None:
        # Check monotonic deadline before starting OCR
        budget.check_deadline("OCR start")
        if not budget.can_make_ocr_call():
            log_message(f"    [ocr] [WARN] Maximum OCR calls budget ({budget.max_ocr_calls}) reached. Skipping {image_path.name}")
            return ""
        budget.record_ocr_call()
    else:
        cnt = _ocr_call_count.get()
        if cnt >= cfg.max_ocr_calls:
            log_message(f"    [ocr] [WARN] Maximum OCR calls budget ({cfg.max_ocr_calls}) reached. Skipping {image_path.name}")
            return ""
        _ocr_call_count.set(cnt + 1)

    if use_llm:
        fn = _OCR_DISPATCH.get(cfg.llm_provider)
        if not cfg.get_vision_model():
            log_message("Vision model is not configured; trying local Tesseract.", component="ocr", code="VISION_UNAVAILABLE")
            fn = None
        if fn:
            try:
                text = fn(image_path, cfg=cfg)
                # Monotonic deadline check after OCR completion (Finding 2: reject late results)
                if budget is not None and budget.is_expired():
                    raise TimeoutError(f"OCR call finished after overall execution deadline of {budget.overall_timeout:.2f}s expired")

                if text.strip():
                    log_message(f"    [ocr] Extracted {len(text.split())} words via {cfg.llm_provider} vision")
                    return text
                else:
                    log_message("    [ocr] LLM returned empty — falling back to Tesseract")
            except TimeoutError:
                raise
            except Exception as exc:
                if budget is not None and budget.is_expired():
                    raise TimeoutError(f"Job execution deadline of {budget.overall_timeout:.2f}s exceeded during OCR call") from exc
                safe_err = format_safe_error(exc, provider=cfg.llm_provider)
                log_message(f"    [ocr] LLM vision failed ({safe_err}) — falling back to Tesseract")

    # Tesseract fallback
    if budget is not None and budget.is_expired():
        raise TimeoutError(f"Job execution deadline of {budget.overall_timeout:.2f}s exceeded before Tesseract fallback")

    tess_timeout = budget.remaining_time() if budget else None
    try:
        text = _ocr_tesseract(image_path, timeout=tess_timeout)
        if budget is not None and budget.is_expired():
            raise TimeoutError(f"Tesseract OCR finished after overall execution deadline of {budget.overall_timeout:.2f}s expired")
        log_message(f"    [ocr] Extracted {len(text.split())} words via Tesseract")
        return text
    except TimeoutError:
        raise
    except ImportError as exc:
        safe_err = format_safe_error(exc, provider="tesseract")
        log_message(f"    [ocr] [FAIL] {safe_err}")
        return ""
    except Exception as exc:
        if budget is not None and budget.is_expired():
            raise TimeoutError(f"Job execution deadline of {budget.overall_timeout:.2f}s exceeded during Tesseract OCR") from exc
        safe_err = format_safe_error(exc, provider="tesseract")
        log_message(f"    [ocr] [FAIL] Tesseract failed: {safe_err}")
        return ""


def ocr_folder(folder: Path, use_llm: bool = True, cfg: config.EngineConfig | None = None) -> list[tuple[str, str]]:
    """
    OCR all image files in a folder.
    Returns list of (filename, extracted_text) tuples.
    """
    cfg = cfg or config.get_config()
    folder = Path(folder)
    if not folder.exists() or not folder.is_dir():
        return []

    results: list[tuple[str, str]] = []
    for f in sorted(folder.iterdir()):
        if is_image_file(f):
            text = ocr_image(f, use_llm=use_llm, cfg=cfg)
            if text.strip():
                results.append((f.name, text))

    return results
