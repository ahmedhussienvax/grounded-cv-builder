"""Create only synthetic DOCX/PDF fixtures and page PNGs for local visual QA."""

import argparse
from dataclasses import replace
from contextlib import closing
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cv_engine import config
from cv_engine.formatter import md_to_docx, docx_to_pdf, visible_draft_text
from cv_engine.pdf_backend import pdf_capabilities


ARABIC = """# أحمد حسن
ahmed@example.test | +٢٠١٠١٢٣٤٥٦٧٨ | القاهرة، مصر
## الملخص المهني
مهندس برمجيات يطور تطبيقات موثوقة ويدعم فريق العمل.
## الخبرات المهنية
الشركة: شركة المثال | المسمى الوظيفي: مهندس برمجيات | الفترة: يناير ٢٠٢٠ - يناير ٢٠٢٤
- خفض وقت المعالجة بنسبة ١٠٪.
- طور تطبيقات Python وSQL وكتب وثائق التشغيل للفريق.
## التعليم
بكالوريوس علوم الحاسب، جامعة المثال، ٢٠١٩
## المهارات
Python، SQL، إدارة المشاريع
"""


def fixtures():
    header = "# Example Candidate\nexample@example.test | +201012345678\n## Professional Summary\nEngineer building reliable applications.\n"
    examples = {"arabic": ARABIC, "mixed": ARABIC + "\n## Projects\n- Built a Python API and documented deployment for the support team.\n"}
    for identity, count in (("one-page", 8), ("two-page", 28), ("three-page", 48)):
        examples[identity] = header + "## Professional Experience\n### Engineer at Example Company\n" + "\n".join(
            f"- Delivered synthetic project {index + 1} with clear handover documentation, reliable tests, and support training for the team." for index in range(count)
        ) + "\n## Education\nBachelor of Science, Example University\n## Skills\nPython, SQL"
    return examples


def render_pages(pdf, prefix):
    if shutil.which("pdftoppm"):
        subprocess.run(["pdftoppm", "-r", "110", "-png", str(pdf), str(prefix)], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        return "poppler"
    import pypdfium2 as pdfium
    with pdfium.PdfDocument(pdf) as document:
        for index in range(len(document)):
            with closing(document[index]) as page, closing(page.render(scale=110 / 72)) as bitmap:
                bitmap.to_pil().save(prefix.with_name(f"{prefix.name}-{index + 1}.png"))
    return "pdfium"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(".qa/documents"))
    parser.add_argument("--backend", choices=["auto", "libreoffice", "word"], help="Override the configured PDF backend")
    arguments = parser.parse_args()
    output = arguments.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    configured = config.EngineConfig.from_env()
    if arguments.backend:
        configured = replace(configured, pdf_backend=arguments.backend)
    capability = pdf_capabilities(configured.pdf_backend)
    if not capability["available"]:
        raise SystemExit(capability.get("reason", "The selected PDF backend is disabled."))
    import pdfplumber
    report = []
    for identity, markdown in fixtures().items():
        cfg = replace(configured, output_language="ar" if identity == "arabic" else "mixed" if identity == "mixed" else "en")
        token = config.set_config(cfg)
        try:
            docx = md_to_docx(markdown, output / f"{identity}.docx")
            original_hash = hashlib.sha256(docx.read_bytes()).hexdigest()
            pdf = docx_to_pdf(docx)
        finally:
            config.reset_config(token)
        with pdfplumber.open(pdf) as document:
            text = "\n".join(page.extract_text() or "" for page in document.pages)
            if not text.strip():
                raise AssertionError("Converted PDF contains no extractable text.")
            page_count = len(document.pages)
        if hashlib.sha256(docx.read_bytes()).hexdigest() != original_hash:
            raise AssertionError("PDF conversion changed the original DOCX.")
        renderer = render_pages(pdf, output / identity)
        report.append({"fixture": identity, "pages": page_count, "docx_bytes": docx.stat().st_size, "pdf_bytes": pdf.stat().st_size,
                       "approved_words": len(visible_draft_text(markdown).split()), "pdf_text_chars": len(text),
                       "backend": capability["backend"], "renderer": renderer, "docx_unchanged": True})
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
