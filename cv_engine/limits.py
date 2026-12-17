"""
cv_engine/limits.py
───────────────────
Resource-bounded ingestion and document validation contracts (G07).

Enforces hard bounds on:
- Request and per-file bytes.
- Total files and multipart form fields per request/job.
- PDF page counts and encryption validation.
- Decoded image dimensions, pixel counts, and decoding integrity.
- Archive entry counts, uncompressed byte expansion, and compression ratios (zip-bomb defense).
- Extracted character count bounds.
- Hard killable subprocess parser execution timeouts.
- Deterministic collision-proof certificate file naming.
"""

from __future__ import annotations

import io
import os
import re
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path


# ── Custom Ingestion Exceptions ───────────────────────────────────────────────

class IngestionError(Exception):
    """Base class for ingestion, parsing, or resource limit failures."""
    code: str = "INGESTION_ERROR"
    status_code: int = 400


class PayloadTooLargeError(IngestionError):
    """Raised when an uploaded request, file, or field exceeds configured byte bounds."""
    code: str = "PAYLOAD_TOO_LARGE"
    status_code: int = 413


class InvalidDocumentFormatError(IngestionError):
    """Raised when a file has an invalid structure, magic bytes, or unsupported format (e.g. .doc)."""
    code: str = "INVALID_DOCUMENT_FORMAT"
    status_code: int = 400


class SuspiciousArchiveError(IngestionError):
    """Raised when an archive exhibits zip bomb characteristics (excessive ratio, entries, or size)."""
    code: str = "SUSPICIOUS_ARCHIVE"
    status_code: int = 400


class ImageDecodeError(IngestionError):
    """Raised when an image fails decoding or exceeds dimension / pixel count limits."""
    code: str = "INVALID_IMAGE"
    status_code: int = 400


class ParserTimeoutError(IngestionError):
    """Raised when parsing or document extraction exceeds the hard execution deadline."""
    code: str = "PARSER_TIMEOUT"
    status_code: int = 408


# ── Configurable Limits Dataclass ─────────────────────────────────────────────

@dataclass(frozen=True)
class IngestionLimits:
    """Configurable resource bounds for incoming files, images, archives, and forms."""
    max_request_bytes: int = 25 * 1024 * 1024          # 25 MB total request payload
    max_file_bytes: int = 10 * 1024 * 1024             # 10 MB per individual file
    max_files_per_job: int = 15                        # 1 CV, 1 JD, up to 13 certs
    max_multipart_fields: int = 40                     # max form/file fields
    max_pdf_pages: int = 50                            # max pages parsed from PDF
    max_image_pixels: int = 25_000_000                 # max 25M pixels (e.g. 5000x5000)
    max_image_dimension: int = 6000                    # max width or height in px
    max_archive_entries: int = 250                     # max entries in DOCX zip
    max_archive_expanded_bytes: int = 30 * 1024 * 1024 # max 30MB decompressed size
    max_compression_ratio: float = 50.0                # suspicious decompression expansion ratio
    max_extracted_chars: int = 250_000                 # max extracted characters from document
    max_parse_time_s: float = 30.0                     # max parsing duration per document

    @classmethod
    def from_env(cls) -> IngestionLimits:
        """Construct limits from environment variables with safe fallbacks."""
        return cls(
            max_request_bytes=int(os.getenv("CV_ENGINE_MAX_UPLOAD_SIZE", str(25 * 1024 * 1024))),
            max_file_bytes=int(os.getenv("CV_ENGINE_MAX_FILE_BYTES", str(10 * 1024 * 1024))),
            max_files_per_job=int(os.getenv("CV_ENGINE_MAX_FILES_PER_JOB", "15")),
            max_multipart_fields=int(os.getenv("CV_ENGINE_MAX_MULTIPART_FIELDS", "40")),
            max_pdf_pages=int(os.getenv("CV_ENGINE_MAX_PDF_PAGES", "50")),
            max_image_pixels=int(os.getenv("CV_ENGINE_MAX_IMAGE_PIXELS", "25000000")),
            max_image_dimension=int(os.getenv("CV_ENGINE_MAX_IMAGE_DIMENSION", "6000")),
            max_archive_entries=int(os.getenv("CV_ENGINE_MAX_ARCHIVE_ENTRIES", "250")),
            max_archive_expanded_bytes=int(os.getenv("CV_ENGINE_MAX_ARCHIVE_EXPANDED_BYTES", str(30 * 1024 * 1024))),
            max_compression_ratio=float(os.getenv("CV_ENGINE_MAX_COMPRESSION_RATIO", "50.0")),
            max_extracted_chars=int(os.getenv("CV_ENGINE_MAX_EXTRACTED_CHARS", "250000")),
            max_parse_time_s=float(os.getenv("CV_ENGINE_MAX_PARSE_TIME_S", "30.0")),
        )


DEFAULT_LIMITS = IngestionLimits()


# ── File & Format Validators ──────────────────────────────────────────────────

_MAGIC_PDF = b"%PDF-"
_MAGIC_ZIP = b"PK\x03\x04"
_MAGIC_PNG = b"\x89PNG\r\n\x1a\n"
_MAGIC_JPEG = b"\xff\xd8\xff"
_MAGIC_GIF = b"GIF8"
_MAGIC_BMP = b"BM"
_MAGIC_TIFF_LE = b"II*\x00"
_MAGIC_TIFF_BE = b"MM\x00*"
_MAGIC_WEBP = b"RIFF"


def validate_file_bytes_limit(
    data: bytes,
    filename: str,
    max_bytes: int | None = None,
    limits: IngestionLimits | None = None,
) -> None:
    """Ensure file bytes do not exceed per-file limits."""
    lim = limits or DEFAULT_LIMITS
    limit = max_bytes if max_bytes is not None else lim.max_file_bytes
    if len(data) > limit:
        raise PayloadTooLargeError(
            f"File '{filename}' exceeds maximum allowed size of {limit:,} bytes "
            f"({limit // (1024 * 1024)} MB). Actual: {len(data):,} bytes."
        )


def validate_document_header(data: bytes, filename: str) -> None:
    """Enforce basic file header integrity and reject unsupported legacy formats (.doc)."""
    if len(data) == 0:
        raise InvalidDocumentFormatError(f"Empty file: '{filename}'")

    ext = Path(filename).suffix.lower()
    if ext == ".doc":
        raise InvalidDocumentFormatError(
            f"Legacy .doc format is not supported for '{filename}'. Please convert to .docx or .pdf."
        )

    if ext == ".pdf":
        if not data.startswith(_MAGIC_PDF):
            raise InvalidDocumentFormatError(f"Invalid PDF file (bad magic header): '{filename}'")
    elif ext == ".docx":
        if not data.startswith(_MAGIC_ZIP):
            raise InvalidDocumentFormatError(f"Invalid DOCX file (bad zip header): '{filename}'")
    elif ext in {".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".gif", ".webp"}:
        # Image header verification
        valid = (
            data.startswith(_MAGIC_PNG) or
            data.startswith(_MAGIC_JPEG) or
            data.startswith(_MAGIC_GIF) or
            data.startswith(_MAGIC_BMP) or
            data.startswith(_MAGIC_TIFF_LE) or
            data.startswith(_MAGIC_TIFF_BE) or
            (data.startswith(_MAGIC_WEBP) and b"WEBP" in data[:16])
        )
        if not valid:
            raise InvalidDocumentFormatError(f"Invalid image file (bad magic header): '{filename}'")


def _validate_docx_archive_local(
    data_or_path: bytes | Path,
    limits: IngestionLimits | None = None,
    filename: str = "document.docx",
) -> None:
    """
    Validate actual DOCX archive structure and protect against zip decompression bombs.
    Checks entry counts, uncompressed byte totals, compression ratio, and Office XML roots.
    """
    lim = limits or DEFAULT_LIMITS
    stream = io.BytesIO(data_or_path) if isinstance(data_or_path, bytes) else data_or_path

    try:
        with zipfile.ZipFile(stream, "r") as zf:
            infolist = zf.infolist()
            if len(infolist) > lim.max_archive_entries:
                raise SuspiciousArchiveError(
                    f"DOCX archive '{filename}' contains {len(infolist)} entries, "
                    f"exceeding the limit of {lim.max_archive_entries} entries."
                )

            total_uncompressed = 0
            total_compressed = 0
            has_content_types = False
            has_word_doc = False

            for info in infolist:
                # Disallow directory traversal names
                if ".." in info.filename or info.filename.startswith(("/", "\\")):
                    raise SuspiciousArchiveError(f"DOCX archive contains unsafe path traversal: '{info.filename}'")

                total_uncompressed += info.file_size
                total_compressed += info.compress_size

                # Check individual entry ratio for large uncompressed entries
                if info.file_size > 100_000 and info.compress_size > 0:
                    entry_ratio = info.file_size / info.compress_size
                    if entry_ratio > lim.max_compression_ratio:
                        raise SuspiciousArchiveError(
                            f"DOCX entry '{info.filename}' has suspicious compression ratio "
                            f"({entry_ratio:.1f}:1). Possible zip bomb."
                        )

                if info.filename == "[Content_Types].xml":
                    has_content_types = True
                elif info.filename == "word/document.xml":
                    has_word_doc = True

            if total_uncompressed > lim.max_archive_expanded_bytes:
                raise SuspiciousArchiveError(
                    f"DOCX archive '{filename}' total decompressed size ({total_uncompressed:,} bytes) "
                    f"exceeds the limit of {lim.max_archive_expanded_bytes:,} bytes."
                )

            if total_compressed > 0 and total_uncompressed > 500_000:
                overall_ratio = total_uncompressed / total_compressed
                if overall_ratio > lim.max_compression_ratio:
                    raise SuspiciousArchiveError(
                        f"DOCX archive '{filename}' has suspicious overall compression ratio "
                        f"({overall_ratio:.1f}:1). Decompression withheld."
                    )

            if not has_content_types or not has_word_doc:
                raise InvalidDocumentFormatError(
                    f"DOCX archive '{filename}' lacks required Office XML structures ([Content_Types].xml or word/document.xml)."
                )

    except zipfile.BadZipFile as exc:
        raise InvalidDocumentFormatError(f"Corrupt or malformed DOCX archive '{filename}'") from exc


def _validate_image_decode_local(
    data_or_path: bytes | Path,
    limits: IngestionLimits | None = None,
    filename: str = "image.png",
) -> tuple[int, int]:
    """
    Validate that an image actually decodes and does not exceed dimensions or pixel bounds.
    Returns (width, height).
    """
    lim = limits or DEFAULT_LIMITS
    raw_data = data_or_path.read_bytes() if isinstance(data_or_path, Path) else data_or_path

    try:
        from PIL import Image
    except ImportError:
        raise ImageDecodeError("Image decoding requires the Pillow package")

    try:
        # Load and verify structure
        stream = io.BytesIO(raw_data)
        with Image.open(stream) as img:
            img.verify()

        # Re-open for dimension inspection and decode check (verify closes the stream)
        stream.seek(0)
        with Image.open(stream) as img:
            width, height = img.size
            if width > lim.max_image_dimension or height > lim.max_image_dimension:
                raise ImageDecodeError(
                    f"Image '{filename}' dimension ({width}x{height}) exceeds maximum "
                    f"allowed dimension of {lim.max_image_dimension}px."
                )

            total_pixels = width * height
            if total_pixels > lim.max_image_pixels:
                raise ImageDecodeError(
                    f"Image '{filename}' pixel count ({total_pixels:,}) exceeds maximum "
                    f"allowed limit of {lim.max_image_pixels:,} pixels."
                )

            # Force actual raster decoding of a small sample to catch decompression bombs or corrupt streams
            try:
                img.load()
            except Exception as decode_exc:
                raise ImageDecodeError(f"Image '{filename}' failed pixel decoding") from decode_exc

            return (width, height)

    except ImageDecodeError:
        raise
    except Exception as exc:
        raise ImageDecodeError(f"Failed to decode image '{filename}'") from exc


def _validate_pdf_limits_local(
    data_or_path: bytes | Path,
    limits: IngestionLimits | None = None,
    filename: str = "document.pdf",
) -> int:
    """
    Validate PDF page limits and detect encryption / corruption early.
    Returns page count.
    """
    lim = limits or DEFAULT_LIMITS
    raw_data = data_or_path.read_bytes() if isinstance(data_or_path, Path) else data_or_path

    if not raw_data.startswith(_MAGIC_PDF):
        raise InvalidDocumentFormatError(f"Invalid PDF file (missing %PDF- header): '{filename}'")

    try:
        import pdfplumber
        stream = io.BytesIO(raw_data)
        with pdfplumber.open(stream) as pdf:
            page_count = len(pdf.pages)
            if page_count > lim.max_pdf_pages:
                raise PayloadTooLargeError(
                    f"PDF '{filename}' contains {page_count} pages, which exceeds the "
                    f"maximum allowed limit of {lim.max_pdf_pages} pages."
                )
            return page_count
    except PayloadTooLargeError:
        raise
    except Exception as exc:
        # Fallback to pypdfium2 if available
        try:
            import pypdfium2 as pdfium
            doc = pdfium.PdfDocument(raw_data)
            page_count = len(doc)
            if page_count > lim.max_pdf_pages:
                raise PayloadTooLargeError(
                    f"PDF '{filename}' contains {page_count} pages, which exceeds the "
                    f"maximum allowed limit of {lim.max_pdf_pages} pages."
                )
            return page_count
        except PayloadTooLargeError:
            raise
        except Exception:
            pass

        # If both fail to open, check for encryption flag
        if b"/Encrypt" in raw_data:
            raise InvalidDocumentFormatError(f"Encrypted PDF documents are not supported: '{filename}'")
        raise InvalidDocumentFormatError(f"Corrupt or unreadable PDF document '{filename}'") from exc


def validate_extracted_text_limit(
    text: str,
    limits: IngestionLimits | None = None,
    source_name: str = "",
    filename: str = "",
    is_required: bool = False,
) -> str:
    """
    Ensure extracted character counts do not exceed bounds (Finding 7).
    Rejects oversized required inputs (CV / JD) cleanly with PayloadTooLargeError.
    Truncates optional documents (e.g. certificates) cleanly with an explicit diagnostic marker.
    """
    lim = limits or DEFAULT_LIMITS
    name = filename or source_name or "document"
    if len(text) > lim.max_extracted_chars:
        if is_required:
            raise PayloadTooLargeError(
                f"Required document '{name}' ({len(text):,} characters) exceeds "
                f"the maximum allowed limit of {lim.max_extracted_chars:,} characters."
            )
        # Keep within max_extracted_chars with an explicit marker
        truncated = text[:lim.max_extracted_chars]
        return truncated + f"\n\n[TRUNCATED: Document {name} exceeded {lim.max_extracted_chars:,} characters limit]"
    return text


# ── Collision-Proof Filename Allocation ───────────────────────────────────────

def safe_cert_filename(original_name: str, index: int, existing_names: set[str] | None = None) -> str:
    """
    Generate a deterministic, collision-proof internal certificate filename
    while retaining the original name in metadata.
    Avoids collisions when multiple certificates have identical names (e.g. 'cert.pdf').
    """
    existing = existing_names or set()
    clean_base = re.sub(r"[^\w\-.]+", "_", Path(original_name).name).strip("._")
    if not clean_base:
        clean_base = "certificate"
    stem = Path(clean_base).stem
    suffix = Path(clean_base).suffix.lower()
    if not suffix:
        suffix = ".pdf"

    # Allocate indexed filename
    candidate = f"cert_{index:03d}_{stem}{suffix}"
    ctr = 1
    while candidate in existing:
        candidate = f"cert_{index:03d}_{stem}_{ctr}{suffix}"
        ctr += 1

    return candidate


# ── Hard Killable Subprocess Runner ───────────────────────────────────────────

def run_with_hard_timeout(
    cmd_args: list[str],
    timeout_s: float,
    stdin_data: bytes | None = None,
    cwd: Path | None = None,
    operation_name: str = "",
    env: dict[str, str] | None = None,
) -> tuple[int, bytes, bytes]:
    """
    Run a parser or extraction command in an isolated killable subprocess.
    If the timeout expires, the operating system process is forcefully killed (SIGKILL/TerminateProcess).
    A thread timeout alone cannot cancel stuck C-extensions or tight loops; process killing can.
    """
    try:
        proc = subprocess.Popen(
            cmd_args,
            stdin=subprocess.PIPE if stdin_data is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(cwd) if cwd else None,
            env=env,
        )
    except Exception as exc:
        raise ParserTimeoutError(f"Failed to launch isolated parser subprocess: {exc}") from exc

    try:
        stdout, stderr = proc.communicate(input=stdin_data, timeout=timeout_s)
        return proc.returncode, stdout, stderr
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()  # Clean up zombie/file handles
        raise ParserTimeoutError(
            f"Parser subprocess timed out after {timeout_s:.1f}s and was forcefully terminated."
        )
    except BaseException:
        if proc.poll() is None:
            proc.kill()
        proc.communicate()
        raise


def validate_docx_archive(data_or_path: bytes | Path, limits: IngestionLimits | None = None, filename: str = "document.docx") -> None:
    """Validate untrusted Office metadata in a killable, credential-free child."""
    from .parser_process import run_native_operation
    run_native_operation("validate_docx", data_or_path, limits or DEFAULT_LIMITS, filename=filename)


def validate_image_decode(data_or_path: bytes | Path, limits: IngestionLimits | None = None, filename: str = "image.png") -> tuple[int, int]:
    """Decode image pixels in a child bounded by the configured native deadline."""
    from .parser_process import run_native_operation
    return tuple(run_native_operation("validate_image", data_or_path, limits or DEFAULT_LIMITS, filename=filename))


def validate_pdf_limits(data_or_path: bytes | Path, limits: IngestionLimits | None = None, filename: str = "document.pdf") -> int:
    """Inspect PDF pages/encryption in an isolated child before job admission."""
    from .parser_process import run_native_operation
    return run_native_operation("validate_pdf", data_or_path, limits or DEFAULT_LIMITS, filename=filename)
