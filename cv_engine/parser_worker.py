"""Private native-parser process. Reads credential-free JSON, emits bounded results.

No configuration/auth loader or provider adapter is imported in this process.
"""
from __future__ import annotations
import base64
import contextlib
import io
import json
from pathlib import Path
import sys
from .limits import (
    IngestionLimits, IngestionError, PayloadTooLargeError, InvalidDocumentFormatError,
    ImageDecodeError, _validate_docx_archive_local, _validate_image_decode_local,
    _validate_pdf_limits_local, validate_extracted_text_limit,
)
from .provenance import SourceRecord, SourceCoordinates, ExtractionMethod, generate_record_id, compute_content_hash

def extract_docx(
    path: Path,
    source_role: str,
    limits,
) -> tuple[str, list[SourceRecord], list[str]]:
    try:
        from docx import Document
    except ImportError:
        raise ImportError("python-docx is required to parse DOCX files. Run: pip install python-docx")

    from docx.table import Table
    from docx.text.paragraph import Paragraph

    _validate_docx_archive_local(path, limits, filename=path.name)

    doc = Document(path)
    records: list[SourceRecord] = []
    warnings: list[str] = []
    file_name = path.name

    # Check for textboxes, shapes, or drawings in document body
    try:
        xml_str = doc.element.body.xml
        if "<w:drawing" in xml_str or "<w:txbxContent" in xml_str or "<v:shape" in xml_str:
            warnings.append(
                f"{file_name}: Document contains drawings, shapes, or text boxes that may not be fully extracted."
            )
    except Exception:
        pass

    block_idx = 0

    # 1. Headers & Footers
    seen_headers_footers = set()
    for s_idx, section in enumerate(doc.sections, 1):
        for hf_name, hf in [("Header", section.header), ("Footer", section.footer)]:
            try:
                hf_text = "\n".join(p.text.strip() for p in hf.paragraphs if p.text.strip())
                if hf_text and hf_text not in seen_headers_footers:
                    seen_headers_footers.add(hf_text)
                    coords = SourceCoordinates(block_index=block_idx, section_heading=f"{hf_name} Section {s_idx}")
                    rec = SourceRecord(
                        record_id=generate_record_id(file_name, source_role, coords, hf_text),
                        source_role=source_role,
                        source_file=file_name,
                        content_hash=compute_content_hash(hf_text),
                        text=hf_text,
                        extraction_method=ExtractionMethod.NATIVE_TEXT.value,
                        coordinates=coords,
                    )
                    records.append(rec)
                    block_idx += 1
            except Exception:
                pass

    def _extract_para_text(p: Paragraph) -> str:
        base_text = p.text.strip()
        links: list[str] = []
        try:
            for elem in p._element.xpath(".//w:hyperlink"):
                r_id = elem.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
                if r_id and r_id in p.part.rels:
                    rel = p.part.rels[r_id]
                    if "hyperlink" in getattr(rel, "reltype", ""):
                        target = getattr(rel, "target_ref", "")
                        if target and target not in base_text and target not in links:
                            links.append(target)
        except Exception:
            pass
        if links:
            return f"{base_text} ({', '.join(links)})" if base_text else ", ".join(links)
        return base_text

    def _extract_table_rows(table: Table) -> list[str]:
        lines: list[str] = []
        seen_tcs = set()
        for row in table.rows:
            cell_texts = []
            for cell in row.cells:
                if cell._tc in seen_tcs:
                    continue
                seen_tcs.add(cell._tc)
                parts = []
                for child in cell._tc.iterchildren():
                    if child.tag.endswith("}p"):
                        text = _extract_para_text(Paragraph(child, cell))
                        if text:
                            parts.append(text)
                    elif child.tag.endswith("}tbl"):
                        parts.extend(_extract_table_rows(Table(child, cell)))
                if parts:
                    cell_texts.append("\n".join(parts))
            if cell_texts:
                lines.append(" | ".join(cell_texts))
        return lines

    # Document body elements in order
    for child in doc.element.body.iterchildren():
        if child.tag.endswith("}p"):
            p = Paragraph(child, doc)
            text = _extract_para_text(p)
            if text:
                coords = SourceCoordinates(block_index=block_idx, line_start=block_idx + 1)
                rec = SourceRecord(
                    record_id=generate_record_id(file_name, source_role, coords, text),
                    source_role=source_role,
                    source_file=file_name,
                    content_hash=compute_content_hash(text),
                    text=text,
                    extraction_method=ExtractionMethod.NATIVE_TEXT.value,
                    coordinates=coords,
                )
                records.append(rec)
                block_idx += 1
        elif child.tag.endswith("}tbl"):
            tbl = Table(child, doc)
            rows = _extract_table_rows(tbl)
            if rows:
                tbl_text = "\n".join(rows)
                coords = SourceCoordinates(block_index=block_idx, line_start=block_idx + 1)
                rec = SourceRecord(
                    record_id=generate_record_id(file_name, source_role, coords, tbl_text),
                    source_role=source_role,
                    source_file=file_name,
                    content_hash=compute_content_hash(tbl_text),
                    text=tbl_text,
                    extraction_method=ExtractionMethod.NATIVE_TEXT.value,
                    coordinates=coords,
                )
                records.append(rec)
                block_idx += 1

    full_text = "\n".join(r.text for r in records if r.text.strip())
    validate_extracted_text_limit(full_text, limits, filename=path.name, is_required=True)
    return {"text": full_text, "records": [r.to_dict() for r in records], "warnings": warnings}

def dispatch(request):
    limits = IngestionLimits(**request["limits"])
    source = request["source"]
    path = Path(source["path"]) if "path" in source else None
    value = path if path else base64.b64decode(source["bytes"], validate=True)
    size = path.stat().st_size if path else len(value)
    if size > limits.max_file_bytes:
        raise PayloadTooLargeError("Document exceeds the configured native parser byte limit")
    operation = request["operation"]
    options = request.get("options", {})
    filename = request.get("filename", "document")
    if operation == "validate_pdf":
        return _validate_pdf_limits_local(value, limits, filename)
    if operation == "validate_docx":
        return _validate_docx_archive_local(value, limits, filename)
    if operation == "validate_image":
        return _validate_image_decode_local(value, limits, filename)
    if path is None:
        raise InvalidDocumentFormatError("Native extraction requires a source path")
    if operation == "docx_extract":
        return extract_docx(path, options["source_role"], limits)
    if operation not in {"pdf_extract", "pdf_render"}:
        raise InvalidDocumentFormatError("Unsupported native parser operation")
    import pdfplumber
    with pdfplumber.open(path) as pdf:
        if len(pdf.pages) > limits.max_pdf_pages:
            raise PayloadTooLargeError("PDF exceeds configured page count")
        if operation == "pdf_extract":
            pages = []
            character_count = 0
            for page in pdf.pages:
                text = page.extract_text() or ""
                character_count += len(text)
                if character_count > limits.max_extracted_chars:
                    raise PayloadTooLargeError("PDF exceeds configured extracted character limit")
                pages.append(text)
            return {"pages": pages}
        index = options["page_number"] - 1
        page = pdf.pages[index]
        width = int(page.width * 200 / 72) + 1
        height = int(page.height * 200 / 72) + 1
        if max(width, height) > limits.max_image_dimension or width * height > limits.max_image_pixels:
            raise ImageDecodeError("Rendered PDF page exceeds configured pixel/dimension limit")
        image = page.to_image(resolution=200).original
        image.save(options["render_path"], format="PNG")
        return {"rendered": True}


def main():
    try:
        request = json.load(sys.stdin)
        # Third-party parser chatter must not corrupt the IPC protocol.
        with contextlib.redirect_stdout(io.StringIO()):
            result = dispatch(request)
        response = {"ok": True, "result": result}
    except IngestionError as exc:
        response = {"ok": False, "error_type": type(exc).__name__, "error": str(exc)}
    except Exception as exc:
        response = {"ok": False, "error_type": "InvalidDocumentFormatError",
                    "error": "Native document parsing failed (" + type(exc).__name__ + ")."}
    sys.stdout.write(json.dumps(response))


if __name__ == "__main__":
    main()
