"""Semantic Markdown CV formatting with explicit direction and faithful visible text."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from urllib.parse import urlsplit

from . import config
from .diagnostics import log_message
from .language import canonical_heading, has_arabic, text_direction, normalize_numbers
from .pdf_backend import PDFConversionError, PDFDependencyMissingError, convert_docx_to_pdf

__all__ = ["md_to_docx", "docx_to_pdf", "PDFConversionError", "PDFDependencyMissingError", "visible_draft_text"]

_SECTIONS = {
    "professional summary", "summary", "executive summary", "profile", "key competencies", "competencies",
    "professional experience", "experience", "employment", "work history", "employment history",
    "certifications", "certifications credentials", "certifications and credentials", "education", "academic background",
    "technical proficiency", "skills", "technical skills", "training", "projects", "academic projects", "publications",
}
_INLINE = re.compile(r"(\*\*[^*]+\*\*|\[[^\]]+\]\([^)]+\)|https?://[^\s|]+|[\w.+-]+@[\w.-]+\.\w{2,}|\+\d[\d ()-]{7,}\d)")


@dataclass(frozen=True)
class DraftBlock:
    kind: str
    text: str
    level: int = 0


def parse_markdown_draft(markdown: str) -> list[DraftBlock]:
    blocks = []
    header_open = True
    for raw in markdown.splitlines():
        line = raw.strip()
        if not line or re.fullmatch(r"[-*_]{3,}", line):
            continue
        heading = re.match(r"^(#{1,6})\s+(.+)", line)
        text = heading.group(2) if heading else line
        known_section = canonical_heading(text) in _SECTIONS
        bullet = re.match(r"^[-*•]\s+(.+)", line)
        numbered = re.match(r"^\d+[.)]\s+(.+)", line)
        if known_section:
            block = DraftBlock("section", text, 1)
            header_open = False
        elif not blocks and (heading or not bullet and not numbered):
            block = DraftBlock("name", text)
        elif header_open and re.search(r"@|https?://|linkedin\.com|\+\d[\d ()-]{6,}", text):
            block = DraftBlock("contact", text)
        elif heading:
            block = DraftBlock("subheading", text, min(heading.end(1), 3))
            header_open = False
        elif bullet or numbered:
            block = DraftBlock("bullet" if bullet else "numbered", (bullet or numbered).group(1))
            header_open = False
        else:
            block = DraftBlock("paragraph", text)
            header_open = False
        blocks.append(block)
    return blocks


def _visible_inline(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return re.sub(r"\*\*([^*]+)\*\*", r"\1", text)


def visible_draft_text(markdown: str) -> str:
    return "\n".join(_visible_inline(block.text) for block in parse_markdown_draft(markdown))


def _xml_property(parent, name: str, value: str):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    node = parent.find(qn(name))
    if node is None:
        node = OxmlElement(name)
        parent.append(node)
    node.set(qn("w:val"), value)
    return node


def _style_run(run, arabic: bool) -> None:
    from docx.oxml.ns import qn
    run.font.name = "Arial"
    properties = run._r.get_or_add_rPr()
    fonts = properties.get_or_add_rFonts()
    fonts.set(qn("w:cs"), "Noto Sans Arabic")
    _xml_property(properties, "w:rtl", "1" if arabic else "0")
    if arabic:
        _xml_property(properties, "w:lang", "ar-EG")
        language = properties.find(qn("w:lang"))
        language.set(qn("w:bidi"), "ar-EG")


def _append_text(paragraph, text: str, bold: bool = False) -> None:
    for span in re.split(r"([A-Za-z0-9@:/?.+%=&_()\-]+)", text):
        if not span:
            continue
        run = paragraph.add_run(span)
        if bold:
            run.bold = True
        _style_run(run, has_arabic(span))


def _hyperlink(paragraph, label: str, url: str) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.opc.constants import RELATIONSHIP_TYPE
    if urlsplit(url).scheme not in {"https", "http", "mailto", "tel"}:
        _append_text(paragraph, label + " (" + url + ")")
        return
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), paragraph.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True))
    run = OxmlElement("w:r")
    properties = OxmlElement("w:rPr")
    _xml_property(properties, "w:rStyle", "Hyperlink")
    left_to_right = not has_arabic(label) or label.startswith(("+", "http"))
    _xml_property(properties, "w:rtl", "0" if left_to_right else "1")
    run.append(properties)
    content = OxmlElement("w:t")
    content.text = "\u200e" + label + "\u200e" if left_to_right else label
    run.append(content)
    link.append(run)
    paragraph._p.append(link)


def _inline_content(paragraph, text: str) -> None:
    cursor = 0
    for match in _INLINE.finditer(text):
        _append_text(paragraph, text[cursor:match.start()])
        span = match.group()
        link = re.fullmatch(r"\[([^\]]+)\]\(([^)]+)\)", span)
        if link:
            _hyperlink(paragraph, link.group(1), link.group(2))
        elif span.startswith("**"):
            _append_text(paragraph, span[2:-2], True)
        elif span.startswith("http"):
            _hyperlink(paragraph, span, span)
        elif "@" in span:
            _hyperlink(paragraph, span, "mailto:" + span)
        elif span.startswith("+"):
            _hyperlink(paragraph, span, "tel:" + re.sub(r"[^+\d]", "", normalize_numbers(span)))
        cursor = match.end()
    _append_text(paragraph, text[cursor:])


def _document_styles(document) -> None:
    from docx.shared import Pt, RGBColor, Inches
    section = document.sections[0]
    section.page_width, section.page_height = Inches(8.27), Inches(11.69)
    section.top_margin = section.bottom_margin = Inches(.65)
    section.left_margin = section.right_margin = Inches(.75)
    for name, size in (("Normal", 11), ("Title", 22), ("Heading 1", 12), ("Heading 2", 11), ("Heading 3", 11)):
        style = document.styles[name]
        style.font.name = "Arial"
        style.font.size = Pt(size)
        _xml_property(style.element.get_or_add_rPr(), "w:szCs", str(size * 2))
        style.font.color.rgb = RGBColor.from_string("172B4D")
        style.paragraph_format.space_after = Pt(4)
        style.paragraph_format.widow_control = True
        if name != "Normal":
            style.paragraph_format.keep_with_next = True
    for border in document.styles["Title"].element.xpath(".//w:pBdr"):
        border.getparent().remove(border)
    document.styles["Title"].font.color.rgb = RGBColor.from_string("111111")
    document.styles["Normal"].paragraph_format.line_spacing = 1.15


def _paragraph_for_block(document, block: DraftBlock, direction: str, document_flow: str):
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt, Inches
    styles = {"name": "Title", "section": "Heading 1", "subheading": "Heading 2",
              "bullet": "List Bullet", "numbered": "List Number"}
    paragraph = document.add_paragraph(style=styles.get(block.kind, "Normal"))
    if block.kind == "subheading":
        paragraph.style = f"Heading {max(2, block.level)}"
    rtl = text_direction(block.text, direction) == "rtl" or (direction == "auto" and document_flow == "rtl" and has_arabic(block.text))
    if block.kind == "contact":
        rtl = False
    _xml_property(paragraph._p.get_or_add_pPr(), "w:bidi", "1" if rtl else "0")
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT if rtl else WD_ALIGN_PARAGRAPH.LEFT
    if rtl:
        _xml_property(paragraph._p.get_or_add_pPr(), "w:jc", "start")
    elif block.kind == "contact" and document_flow == "rtl":
        paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    paragraph.paragraph_format.widow_control = True
    paragraph.paragraph_format.line_spacing = 1.35 if has_arabic(block.text) else 1.15
    if block.kind in {"name", "section", "subheading", "contact"}:
        paragraph.paragraph_format.keep_with_next = True
    if block.kind == "contact":
        paragraph.paragraph_format.space_after = Pt(7)
    if block.kind in {"bullet", "numbered"} and rtl:
        paragraph.paragraph_format.right_indent = Inches(.2)
        paragraph.paragraph_format.left_indent = Inches(0)
    _inline_content(paragraph, block.text)
    return paragraph


def md_to_docx(md_text: str, output_path: Path) -> Path:
    from docx import Document
    active = config.get_config()
    document = Document()
    _document_styles(document)
    document.core_properties.author = ""
    document.core_properties.last_modified_by = ""
    direction = text_direction(md_text, active.direction)
    _xml_property(document.sections[0]._sectPr, "w:bidi", "1" if direction == "rtl" else "0")
    for block in parse_markdown_draft(md_text):
        _paragraph_for_block(document, block, active.direction, direction)
    output_path = Path(output_path)
    document.save(str(output_path))
    reopened = Document(str(output_path))
    actual = "\n".join(paragraph.text for paragraph in reopened.paragraphs if paragraph.text)
    expected = visible_draft_text(md_text)
    if " ".join(actual.replace("\u200e", "").split()) != " ".join(expected.replace("\u200e", "").split()):
        raise ValueError("Formatted DOCX text does not match the approved draft.")
    log_message(f"DOCX created with {len(reopened.paragraphs)} paragraphs.", component="formatter")
    return output_path


def docx_to_pdf(docx_path: Path) -> Path:
    return convert_docx_to_pdf(Path(docx_path), config.get_config())
