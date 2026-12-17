"""Deterministic labels and number/date normalization without translating candidate facts."""

from __future__ import annotations

import re
import unicodedata


_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٪٫٬", "01234567890123456789%.,")
SECTION_LABELS = {
    "الملخص المهني": "professional summary", "نبذة مهنية": "professional summary", "الملخص": "summary",
    "الخبرة المهنية": "professional experience", "الخبرات المهنية": "professional experience",
    "الخبرات العملية": "professional experience", "الخبرة العملية": "professional experience", "الخبرات": "experience",
    "التعليم": "education", "المؤهلات العلمية": "education", "المؤهلات الأكاديمية": "education",
    "المهارات": "skills", "المهارات التقنية": "technical skills", "الكفاءات": "key competencies",
    "الشهادات": "certifications", "الشهادات المهنية": "certifications", "الدورات التدريبية": "training",
    "المشاريع": "projects", "المشروعات": "projects", "المشاريع الأكاديمية": "academic projects",
}
FIELD_LABELS = {
    "الاسم": "Name", "الاسم الكامل": "Full name", "الشركة": "Organization", "المؤسسة": "Organization",
    "جهة العمل": "Organization", "المسمى الوظيفي": "Title", "الوظيفة": "Title", "الدور": "Role",
    "الفترة": "Period", "المدة": "Period", "التواريخ": "Dates", "الموقع": "Location",
    "العنوان": "Location", "المدينة": "Location", "المهارات": "Skills", "الهاتف": "Phone",
}
MONTHS = {
    "يناير": "Jan", "فبراير": "Feb", "مارس": "Mar", "أبريل": "Apr", "ابريل": "Apr",
    "مايو": "May", "يونيو": "Jun", "يوليو": "Jul", "أغسطس": "Aug", "اغسطس": "Aug",
    "سبتمبر": "Sep", "أكتوبر": "Oct", "اكتوبر": "Oct", "نوفمبر": "Nov", "ديسمبر": "Dec",
    "الحالي": "present", "الآن": "present", "حتى الآن": "present",
}


def has_arabic(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]", text))


def canonical_heading(text: str) -> str:
    clean = re.sub(r"[^\w\s]", "", text.strip().lstrip("#").casefold()).strip()
    return SECTION_LABELS.get(clean, clean)


def normalize_numbers(text: str) -> str:
    return text.translate(_DIGITS)


def canonical_line(text: str) -> str:
    text = normalize_numbers(text)
    for label, english in FIELD_LABELS.items():
        text = re.sub(rf"(^|\|)\s*{re.escape(label)}\s*:", rf"\1{english}:", text)
    for month, english in sorted(MONTHS.items(), key=lambda pair: -len(pair[0])):
        if english == "present":
            text = re.sub(rf"([-–—]\s*){re.escape(month)}(?!\w)", rf"\1{english}", text)
        else:
            text = re.sub(rf"(?<!\w){re.escape(month)}(?=\s+(?:19|20)\d{{2}}\b)", english, text)
    return text


def canonical_document(text: str) -> str:
    lines = []
    for line in text.splitlines():
        heading = canonical_heading(line)
        lines.append(heading if heading in SECTION_LABELS.values() else canonical_line(line))
    return "\n".join(lines)


def text_direction(text: str, preferred: str = "auto") -> str:
    if preferred in {"ltr", "rtl"}:
        return preferred
    for character in text:
        bidi = unicodedata.bidirectional(character)
        if bidi in {"R", "AL"}:
            return "rtl"
        if bidi == "L":
            return "ltr"
    return "ltr"


ARABIC_QUESTIONS = {
    "Full name": ("الاسم الكامل", "ما الاسم الكامل الذي تريد عرضه في السيرة الذاتية؟"),
    "Email address": ("البريد الإلكتروني", "ما بريد التواصل؟"),
    "Phone number": ("رقم الهاتف", "ما رقم الهاتف مع رمز الدولة؟"),
    "Location": ("الموقع", "ما المدينة والدولة؟"),
    "LinkedIn profile URL": ("رابط LinkedIn", "أضف رابط حسابك إن وجد، أو اكتب غير متاح."),
    "Job titles / roles": ("المسميات الوظيفية", "اذكر المسميات الفعلية لكل جهة عمل، أو اكتب لا ينطبق للطلاب."),
    "Employment dates": ("تواريخ العمل", "اذكر تاريخ البداية والنهاية لكل وظيفة دون تخمين."),
    "Quantifiable achievements / metrics": ("إنجازات قابلة للقياس", "أضف الأرقام الموثقة فقط، أو اكتب غير متاح."),
    "Education": ("التعليم", "اذكر الدرجة والجهة والتاريخ إن توفرت."),
    "Skills / technical proficiency": ("المهارات", "ما المهارات التي يمكنك تأكيدها؟"),
    "Sufficient detail (>150 words in old CV)": ("تفاصيل إضافية", "أضف تفاصيل واقعية مفيدة عن أعمالك أو مشاريعك إن توفرت."),
    "Job description provided": ("الوصف الوظيفي المستهدف", "أضف نص الوظيفة المستهدفة. هذه المتطلبات ليست دليلاً على خبراتك."),
}


def questionnaire_entry(check, language: str) -> dict:
    label, question = ARABIC_QUESTIONS.get(check.field_name, (check.field_name, check.question)) if language == "ar" else (check.field_name, check.question)
    return {"field_name": check.field_name, "field_id": re.sub(r"[^a-z0-9]+", "_", check.field_name.lower()).strip("_"),
            "label": label, "question": question}
