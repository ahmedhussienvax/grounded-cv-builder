"""
cv_engine/intake.py
───────────────────
Phase 1.5 — Intake triage & questionnaire generation.

Runs after parsers, BEFORE the LLM rewrite.
Checks whether the client's drop folder contains enough information
to produce a high-quality CV. If not, generates a structured
questionnaire (markdown) and halts the pipeline.
"""

from __future__ import annotations

from .language import canonical_document, canonical_heading, has_arabic

import re
import json
from dataclasses import dataclass, field
from pathlib import Path

from .provenance import is_jd_field, is_preference_field


# ── What we need to know ─────────────────────────────────────────────────────

@dataclass
class IntakeCheck:
    """A single item we verify in the client's materials."""
    field_name: str
    question: str           # what to ask if missing
    found: bool = False
    extracted_value: str = ""
    is_required: bool = True
    status: str = "missing"  # "found", "missing", "optional", "not_applicable"


@dataclass
class IntakeReport:
    checks: list[IntakeCheck] = field(default_factory=list)
    ready: bool = False      # True = enough info to proceed
    questionnaire_path: str = ""
    profile_type: str = "experienced"  # "student_graduate", "experienced", "sparse_history"

    @property
    def missing(self) -> list[IntakeCheck]:
        return [c for c in self.checks if not c.found and c.status != "not_applicable"]

    @property
    def completeness_pct(self) -> float:
        if not self.checks:
            return 0.0
        applicable = [c for c in self.checks if c.status != "not_applicable"]
        if not applicable:
            return 100.0
        found = [c for c in applicable if c.found]
        return round(len(found) / len(applicable) * 100, 1)

    def summary(self) -> str:
        lines = [f"Intake completeness: {self.completeness_pct}% (profile: {self.profile_type})"]
        if self.missing:
            lines.append(f"Missing fields ({len(self.missing)}):")
            for c in self.missing:
                req_tag = "required" if c.is_required else "optional"
                lines.append(f"  • {c.field_name} [{req_tag}]")
        else:
            lines.append("All required fields present.")
        return "\n".join(lines)


# ── Detection helpers ─────────────────────────────────────────────────────────

_FORBIDDEN_NAME_WORDS = {
    "curriculum", "vitae", "resume", "cv", "page", "employment", "experience",
    "education", "skills", "summary", "profile", "contact", "references",
    "job", "description", "period", "organization", "company", "developer",
    "engineer", "manager", "lead", "senior", "junior", "analyst", "corp",
    "corporation", "inc", "llc", "ltd", "university", "college", "school",
    "professional", "history", "information", "statement", "objective",
    "bachelor", "master", "phd", "doctorate", "diploma", "degree", "bsc", "msc",
    "mba", "bpharm", "pharmd", "science", "arts", "business", "administration",
    "engineering", "computer", "technology", "software",
}
_FORBIDDEN_NAME_WORDS.update({"مهندس", "مهندسة", "مدير", "مديرة", "مطور", "مطورة", "محلل", "شركة", "جامعة", "خبرات", "سيرة", "ذاتية"})

_SECTION_BREAK_WORDS = {
    "education", "professional experience", "work experience", "experience",
    "employment history", "skills", "technical skills", "key competencies",
    "certifications", "projects", "references", "publications",
}

_NA_ANSWERS = {
    "n/a", "na", "none", "not applicable", "student", "fresh graduate",
    "entry level", "entry-level", "no experience", "nil", "not available",
    "لا ينطبق", "غير متاح", "لا يوجد", "خريج", "طالب",
}


def _has_email(text: str) -> str:
    m = re.search(r"[\w.+-]+@[\w.-]+\.\w{2,}", text)
    return m.group(0) if m else ""


def _has_phone(text: str) -> str:
    """Extract a plausible phone number, strictly rejecting date ranges and years."""
    for line in canonical_document(text).splitlines():
        line_strip = line.strip()
        if not line_strip:
            continue
        # Discard lines explicitly labeled as employment periods or years
        lower = line_strip.lower()
        if re.search(r"\b(?:employment|period|dates?|years?)\s*:\s*\d{4}\b", lower):
            continue

        # Find phone candidate patterns (requiring 7 to 15 digits)
        for m in re.finditer(r"(?:\+\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)?\d{3,4}[\s.-]?\d{3,4}", line_strip):
            val = m.group(0).strip()
            # Reject date ranges (e.g. 2020 - 2024, 2020-2024, 2018/2022, 2020 2024)
            if re.fullmatch(r"(?:19|20)\d{2}\s*[-–—/\s]\s*(?:19|20)\d{2}", val):
                continue
            digits = re.sub(r"\D", "", val)
            if 7 <= len(digits) <= 15:
                # Reject two 4-digit years masquerading as an 8-digit number
                if len(digits) == 8 and (digits.startswith("19") or digits.startswith("20")):
                    if re.search(r"[-–—/\s]", val) or digits[4:].startswith("19") or digits[4:].startswith("20"):
                        continue
                return val
    return ""


def _validate_name_answer(ans: str) -> str:
    """Validate a structured answer for candidate name using field rules."""
    ans = ans.strip().strip('"\'')
    if not ans or ans.lower() in _NA_ANSWERS:
        return ""
    # Strip any accidental prefix like "Full name:" or "Name:"
    ans = re.sub(r"^(?:full\s+)?name\s*:\s*", "", ans, flags=re.IGNORECASE).strip()
    extracted = _has_name(ans)
    if extracted:
        return extracted
    title_ans = ans.title()
    if _has_name(title_ans):
        return title_ans
    return ""


def _has_name(text: str) -> str:
    """Find candidate's full legal name, requiring plausible alphabetic letters and rejecting dates/numbers."""
    for line in text.splitlines():
        line = line.lstrip("#").strip()
        line = re.sub(r"^(?:الاسم(?: الكامل)?|(?:full\s+)?name)\s*:\s*", "", line, flags=re.I)
        if not line:
            continue
        clean_heading = canonical_heading(line)
        if clean_heading in _SECTION_BREAK_WORDS:
            # Stop searching: candidate names appear in the header before major sections
            break
        # Pure numeric strings, lines with digits, colons, or email markers are not names
        if any(c.isdigit() for c in line) or ":" in line or "@" in line:
            continue
        # If line contains contact separators like '|', look at the first section
        name_candidate = line.split("|")[0].strip()
        words = name_candidate.split()
        if not (2 <= len(words) <= 5):
            continue
        # Every word must contain alphabetic characters
        if not all(any(c.isalpha() for c in w) for w in words):
            continue
        # Words must start with uppercase letter
        if not all(w[0].isupper() or has_arabic(w) for w in words):
            continue
        # Exclude common CV section headings or company/role suffixes
        lower_words = {w.lower() for w in words}
        if lower_words & _FORBIDDEN_NAME_WORDS:
            continue
        return name_candidate
    return ""


def _has_linkedin(text: str) -> str:
    m = re.search(r"linkedin\.com/in/[\w-]+", text, re.IGNORECASE)
    return m.group(0) if m else ""


def _has_location(text: str) -> str:
    text = canonical_document(text)
    # 1. Look for explicit location label
    m = re.search(r"(?:location|address|city|country|based in|residing in)\s*:\s*([^\n|]+)", text, re.IGNORECASE)
    if m:
        val = m.group(1).strip()
        if len(val) >= 3:
            return val

    # 2. Look for City, Country pattern in header lines
    for line in text.splitlines()[:15]:
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in re.split(r"[|•]", line)]
        for part in parts:
            if re.fullmatch(r"[A-Z][a-zA-Z\s.-]+,\s*[A-Z]{2,}(?:[a-zA-Z\s.-]+)?", part):
                if not re.search(r"\b(?:university|college|school|engineer|developer|manager|specialist|analyst|bachelor|master)\b", part, re.I):
                    return part
    return ""


_EDUCATION_SECTION_HEADINGS = {
    "education", "academic background", "academics", "qualifications",
    "academic qualifications", "degrees", "education training", "education and training",
    "education qualifications", "education and qualifications",
}

_EXPERIENCE_SECTION_HEADINGS = {
    "professional experience", "work experience", "experience",
    "employment history", "work history", "career history", "professional background",
    "employment", "relevant experience", "work background",
}

_EMPLOYMENT_DATE_RANGE_RE = re.compile(
    r"\b(?:\d{4}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}|\d{1,2}/\d{4})"
    r"\s*[-–—/]\s*"
    r"(?:\d{4}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}|\d{1,2}/\d{4}|present|current|now)\b",
    re.IGNORECASE,
)


def _has_job_titles(text: str) -> bool:
    """Check if text contains at least one job title / role heading."""
    role_patterns = [
        r"\b(?:senior|junior|lead|head|manager|director|specialist|engineer|developer|analyst|consultant|coordinator)\b",
        r"\b(?:work experience|professional experience|employment history|work history|professional background)\b",
        r"\b(?:مهندس|مطور|مدير|محلل|منسق|استشاري|أخصائي|مهندسة|مطورة|مديرة)\b|(?:Title|Role)\s*:",
    ]
    for pat in role_patterns:
        if re.search(pat, text, re.IGNORECASE):
            return True
    return False


def _extract_non_education_text(text: str) -> str:
    """Extract candidate text outside of education sections and degree lines."""
    non_edu_lines: list[str] = []
    in_education = False
    for line in canonical_document(text).splitlines():
        line_strip = line.strip()
        if not line_strip:
            continue
        clean_heading = re.sub(r"[^\w\s]", "", line_strip.lstrip("#").strip().lower()).strip()
        if clean_heading in _EDUCATION_SECTION_HEADINGS:
            in_education = True
            continue
        elif clean_heading in _EXPERIENCE_SECTION_HEADINGS or clean_heading in _SECTION_BREAK_WORDS:
            in_education = False

        if in_education:
            continue

        # If a standalone line looks like an educational degree/institution, skip it
        if _has_education(line_strip) and not _has_job_titles(line_strip):
            continue

        non_edu_lines.append(line_strip)

    return "\n".join(non_edu_lines)


def _has_employment_dates(text: str) -> bool:
    """Check for date ranges that indicate employment history timeline (strictly distinguishing education dates)."""
    # 1. Look for explicit employment-labeled dates (e.g. "Period: 2020-2024", "Employment: 2020 - 2024")
    text = canonical_document(text)
    for line in text.splitlines():
        lower = line.strip().lower()
        if re.search(r"\b(?:employment|period|dates?\s+of\s+employment|work\s+dates?)\b", lower):
            if _EMPLOYMENT_DATE_RANGE_RE.search(line):
                return True

    # 2. Check non-education text for employment date ranges
    non_edu = _extract_non_education_text(text)
    return bool(_EMPLOYMENT_DATE_RANGE_RE.search(non_edu))


def _has_dates(text: str) -> bool:
    """Check for date ranges (indicates work history timeline)."""
    return _has_employment_dates(text)


def _has_metrics(text: str) -> bool:
    text = canonical_document(text)
    """Check if text includes quantifiable achievements."""
    patterns = [
        r"\d+\s*%",
        r"[\$€£¥₹]\s*[\d,.]+",
        r"\d+\s*(?:users|clients|projects|team|staff|people|employees|requests|servers)",
        r"(?:reduced|increased|improved|saved|generated|managed)\s+.*?\d+",
    ]
    for pat in patterns:
        if re.search(pat, text, re.IGNORECASE):
            return True
    return False


def _has_education(text: str) -> bool:
    patterns = [
        r"\b(?:bachelor|master|phd|doctorate|diploma|degree|bsc|msc|mba|b\.a\.|m\.a\.|pharm\.?d|md)\b",
        r"\b(?:university|college|institute|faculty|school of)\b",
        r"\b(?:education|academic|qualification|graduated)\b",
        r"بكالوريوس|ماجستير|دكتوراه|دبلوم|ليسانس|جامعة|كلية|التعليم|المؤهلات",
    ]
    for pat in patterns:
        if re.search(pat, text, re.IGNORECASE):
            return True
    return False


def _is_na_or_placeholder(val: str) -> bool:
    """Check if a trimmed field value represents an N/A answer or template placeholder."""
    clean = val.strip().strip("'\"()").rstrip(".")
    if not clean:
        return True
    lower = clean.lower()
    if lower in _NA_ANSWERS:
        return True
    if lower in {"(type your answer here)", "type your answer here", "none provided", "n.a.", "n / a", "n/a"}:
        return True
    return False


_SKILL_HEADING_RE = re.compile(
    r"^(?:[-*•]\s*)?(?:#{1,4}\s*)?(?:\d+\.\s*)?"
    r"(?:skills\s*(?:/\s*technical\s+proficiency|\s*(?:&|and)\s*(?:competencies|tools))?"
    r"|technical\s+proficiency"
    r"|technical\s+skills"
    r"|key\s+competencies"
    r"|core\s+competencies"
    r"|competencies"
    r"|proficiencies"
    r"|areas\s+of\s+expertise"
    r"|tools\s*(?:&|and)\s*technologies)"
    r"(?:\s*\([^)]*\))?"
    r"\s*(?::|-)?\s*",
    re.IGNORECASE,
)

_QUESTIONNAIRE_PROMPT_PREFIXES = (
    "please list", "separate by category", "**your answer:**", "your answer:",
    "what degrees", "what is the", "for each role", "where is the", "what are your",
    "field:", "answer:", "```", "---",
)


def _has_skills_section(text: str) -> bool:
    """
    Check if text contains a genuine skills section or list.
    Separates headings and body content, recognizing N/A only on exact trimmed matches
    without searching ordinary skill text for N/A substrings.
    """
    lines = canonical_document(text).splitlines()
    for i, line in enumerate(lines):
        line_strip = line.strip()
        if not line_strip:
            continue

        m = _SKILL_HEADING_RE.match(line_strip)
        if not m:
            continue

        inline_body = line_strip[m.end():].strip()

        # If there is inline content after the heading (e.g. "Skills: Financial analysis")
        if inline_body:
            if not _is_na_or_placeholder(inline_body):
                lower_body = inline_body.lower()
                if not any(lower_body.startswith(p) for p in _QUESTIONNAIRE_PROMPT_PREFIXES):
                    return True
            continue

        # Standalone heading (e.g. "SKILLS", "## Technical Skills"): check following lines
        for j in range(i + 1, min(i + 20, len(lines))):
            next_line = lines[j].strip()
            if not next_line:
                continue

            # If we hit another section heading, the skills section ended without content
            clean_heading = re.sub(r"[^\w\s]", "", next_line.lstrip("#").strip().lower()).strip()
            if (
                clean_heading in _SECTION_BREAK_WORDS
                or clean_heading in _EDUCATION_SECTION_HEADINGS
                or clean_heading in _EXPERIENCE_SECTION_HEADINGS
            ):
                break

            # Skip questionnaire prompt / instruction / fence lines
            lower_next = next_line.lower()
            if any(lower_next.startswith(p) for p in _QUESTIONNAIRE_PROMPT_PREFIXES):
                continue

            # Strip markdown bullets like "-", "*", "•"
            content = re.sub(r"^[-*•]\s*", "", next_line).strip()
            if _is_na_or_placeholder(content):
                continue

            # If content has letters, genuine skills are found
            if any(c.isalpha() for c in content):
                return True

    return False


def _count_words(text: str) -> int:
    return len(text.split())


# ── Core triage logic ─────────────────────────────────────────────────────────

MINIMUM_READY_THRESHOLD = 70  # Retained for backwards compatibility reference


def assess_inputs(
    old_cv_text: str,
    jd_text: str,
    certificates: list[str] | None = None,
    new_experiences: str = "",
    answers: dict[str, str] | str | None = None,
) -> IntakeReport:
    """
    Analyse the unified candidate materials and determine what is missing.
    Distinguishes essential requirements from optional enrichment,
    and supports student/graduate, experienced, and sparse-history profiles.
    """
    certs_text = "\n\n".join(certificates) if certificates else ""

    # Parse questionnaire answers if present
    structured_answers: dict[str, str] = {}
    if isinstance(answers, dict):
        structured_answers = {k: v.strip() for k, v in answers.items() if isinstance(v, str) and v.strip()}
    elif isinstance(answers, str) and answers.strip():
        structured_answers = questionnaire_fields_from_text(answers)

    if not structured_answers:
        structured_answers = questionnaire_fields_from_text(old_cv_text)

    # Unified candidate evidence view across all submitted candidate materials
    candidate_parts = [old_cv_text, new_experiences, certs_text]
    if structured_answers:
        # Include answer values (excluding question labels and N/A) so labels don't trigger detectors
        candidate_answers_body = "\n\n".join(
            v for k, v in structured_answers.items()
            if not _is_na_or_placeholder(v) and k not in _NON_CANDIDATE_ANSWER_FIELDS
        )
        if candidate_answers_body:
            candidate_parts.append(candidate_answers_body)

    all_candidate_text = "\n\n".join(part for part in candidate_parts if part.strip())

    # ── Field extractions with unified evidence & answer override ────────────
    raw_name_ans = structured_answers.get("Full name", "").strip()
    valid_name_ans = _validate_name_answer(raw_name_ans) if raw_name_ans else ""
    name_extracted = valid_name_ans or _has_name(all_candidate_text)

    raw_email_ans = structured_answers.get("Email address", "").strip()
    email_na = raw_email_ans.lower() in _NA_ANSWERS
    valid_email_ans = _has_email(raw_email_ans) if (raw_email_ans and not email_na) else ""
    email_extracted = valid_email_ans or _has_email(all_candidate_text)

    raw_phone_ans = structured_answers.get("Phone number", "").strip()
    phone_na = raw_phone_ans.lower() in _NA_ANSWERS
    valid_phone_ans = _has_phone(raw_phone_ans) if (raw_phone_ans and not phone_na) else ""
    phone_extracted = valid_phone_ans or _has_phone(all_candidate_text)

    raw_loc_ans = structured_answers.get("Location", "").strip()
    loc_na = raw_loc_ans.lower() in _NA_ANSWERS
    loc_extracted = "" if loc_na else (raw_loc_ans or _has_location(all_candidate_text))

    raw_li_ans = structured_answers.get("LinkedIn profile URL", "").strip()
    li_na = raw_li_ans.lower() in _NA_ANSWERS
    li_extracted = "" if li_na else (raw_li_ans or _has_linkedin(all_candidate_text))

    non_edu_text = _extract_non_education_text(all_candidate_text)

    # Answer acknowledgements for optional / history fields
    roles_answer = structured_answers.get("Job titles / roles", "").strip()
    roles_na = roles_answer.lower() in _NA_ANSWERS
    roles_found = roles_na or (bool(roles_answer) and not roles_na) or _has_job_titles(non_edu_text)

    dates_answer = structured_answers.get("Employment dates", "").strip()
    dates_na = dates_answer.lower() in _NA_ANSWERS
    dates_found = dates_na or (bool(dates_answer) and not dates_na) or _has_employment_dates(all_candidate_text)

    metrics_answer = structured_answers.get("Quantifiable achievements / metrics", "").strip()
    metrics_na = metrics_answer.lower() in _NA_ANSWERS
    metrics_found = metrics_na or (bool(metrics_answer) and not metrics_na) or _has_metrics(all_candidate_text)

    edu_answer = structured_answers.get("Education", "").strip()
    edu_na = edu_answer.lower() in _NA_ANSWERS
    edu_found = (bool(edu_answer) and not edu_na) or _has_education(all_candidate_text) or bool(certs_text)

    skills_answer = structured_answers.get("Skills / technical proficiency", "").strip()
    skills_na = _is_na_or_placeholder(skills_answer)
    skills_found = (bool(skills_answer) and not skills_na) or _has_skills_section(all_candidate_text)

    word_count = _count_words(all_candidate_text)
    jd_words = _count_words(jd_text)

    # ── Profile classification ───────────────────────────────────────────────
    # A graduate/student profile has education, lacks corporate roles/dates,
    # or explicitly indicates entry-level/graduate in text or answers.
    is_graduate_or_sparse = (
        (edu_found and not _has_job_titles(non_edu_text) and not _has_employment_dates(all_candidate_text))
        or roles_na
        or bool(re.search(r"\b(?:fresh graduate|student|entry level|intern|recent graduate)\b", all_candidate_text, re.I))
    )
    profile_type = "student_graduate" if is_graduate_or_sparse else "experienced"

    # ── Build structured checks ──────────────────────────────────────────────
    checks: list[IntakeCheck] = []
    has_valid_contact = bool(email_extracted or phone_extracted)

    # 1. Full name (essential)
    checks.append(IntakeCheck(
        field_name="Full name",
        question="What is the client's full legal name (as they want it on the CV)?",
        found=bool(name_extracted),
        extracted_value=name_extracted,
        is_required=True,
        status="found" if name_extracted else "missing",
    ))

    # 2. Email address (essential contact: email OR phone required)
    if email_extracted:
        email_status = "found"
        email_req = True
    elif has_valid_contact:
        email_status = "not_applicable" if email_na else "optional"
        email_req = False
    else:
        email_status = "missing"
        email_req = True

    checks.append(IntakeCheck(
        field_name="Email address",
        question="What is the client's professional email address?",
        found=bool(email_extracted),
        extracted_value=email_extracted,
        is_required=email_req,
        status=email_status,
    ))

    # 3. Phone number (essential contact: email OR phone required)
    if phone_extracted:
        phone_status = "found"
        phone_req = True
    elif has_valid_contact:
        phone_status = "not_applicable" if phone_na else "optional"
        phone_req = False
    else:
        phone_status = "missing"
        phone_req = True

    checks.append(IntakeCheck(
        field_name="Phone number",
        question="What is the client's phone number (with country code)?",
        found=bool(phone_extracted),
        extracted_value=phone_extracted,
        is_required=phone_req,
        status=phone_status,
    ))

    # 4. Location (recommended enrichment)
    checks.append(IntakeCheck(
        field_name="Location",
        question="Where is the client located? (City, Country)",
        found=bool(loc_extracted),
        extracted_value=loc_extracted,
        is_required=False,
        status="not_applicable" if loc_na else ("found" if loc_extracted else "optional"),
    ))

    # 5. LinkedIn profile URL (optional enrichment)
    checks.append(IntakeCheck(
        field_name="LinkedIn profile URL",
        question="What is the client's LinkedIn profile URL? (e.g. linkedin.com/in/yourname)",
        found=bool(li_extracted),
        extracted_value=li_extracted,
        is_required=False,
        status="not_applicable" if li_na else ("found" if li_extracted else "optional"),
    ))

    # 6. Job titles / roles (required for experienced, optional for graduate)
    checks.append(IntakeCheck(
        field_name="Job titles / roles",
        question=(
            "Please list all relevant job titles held, with the company name for each.\n"
            "Format: Job Title — Company Name (Start Year – End Year)\n"
            "If entry-level or student with no prior roles, type 'N/A'."
        ),
        found=roles_found,
        is_required=not is_graduate_or_sparse,
        status="not_applicable" if roles_na else ("found" if roles_found else ("optional" if is_graduate_or_sparse else "missing")),
    ))

    # 7. Employment dates (required for experienced, optional for graduate)
    checks.append(IntakeCheck(
        field_name="Employment dates",
        question=(
            "For each role listed, what were the start and end dates?\n"
            "Format: Month Year – Month Year (or 'Present' if current)\n"
            "If entry-level or student, type 'N/A'."
        ),
        found=dates_found,
        is_required=not is_graduate_or_sparse,
        status="not_applicable" if dates_na else ("found" if dates_found else ("optional" if is_graduate_or_sparse else "missing")),
    ))

    # 8. Quantifiable achievements / metrics (optional enrichment)
    checks.append(IntakeCheck(
        field_name="Quantifiable achievements / metrics",
        question=(
            "For each role, please provide measurable achievements if available.\n"
            "Examples:\n"
            "  - Reduced processing time by 40%\n"
            "  - Managed a team of 12 engineers\n"
            "  - Increased revenue by $150K annually\n"
            "Measurable achievements strengthen a CV. If not applicable (e.g. entry-level, non-metric, or confidential role), you may leave this blank or type 'N/A'."
        ),
        found=metrics_found,
        is_required=False,
        status="not_applicable" if metrics_na else ("found" if metrics_found else "optional"),
    ))

    # 9. Education (essential for graduate, optional for experienced with roles)
    edu_required = is_graduate_or_sparse or not roles_found
    if edu_found:
        edu_status = "found"
    elif edu_required:
        edu_status = "missing"
    else:
        edu_status = "not_applicable" if edu_na else "optional"

    checks.append(IntakeCheck(
        field_name="Education",
        question=(
            "What degrees or diplomas does the client hold?\n"
            "Format: Degree — Institution — Year"
        ),
        found=edu_found,
        is_required=edu_required,
        status=edu_status,
    ))

    # 10. Skills / technical proficiency (essential for all profiles)
    checks.append(IntakeCheck(
        field_name="Skills / technical proficiency",
        question=(
            "Please list the client's key technical skills, tools, and technologies.\n"
            "Separate by category if possible (e.g. Programming, Cloud, Tools, Soft Skills)."
        ),
        found=skills_found,
        is_required=True,
        status="found" if skills_found else "missing",
    ))

    # 11. CV length check (enrichment)
    checks.append(IntakeCheck(
        field_name="Sufficient detail (>150 words in old CV)",
        question=(
            f"The provided CV is very short ({word_count} words). "
            "Please provide more detail about your background, "
            "responsibilities, coursework, or achievements."
        ),
        found=word_count > 150 or is_graduate_or_sparse,
        is_required=False,
        status="found" if (word_count > 150 or is_graduate_or_sparse) else "optional",
    ))

    # 12. Job description quality (essential hard requirement)
    checks.append(IntakeCheck(
        field_name="Job description provided",
        question=(
            "Please provide the full job description / posting for the target role.\n"
            "Include: job title, company name, responsibilities, requirements, "
            "and preferred qualifications."
        ),
        found=jd_words > 50,
        is_required=True,
        status="found" if jd_words > 50 else "missing",
    ))

    # ── Policy-based readiness gate ──────────────────────────────────────────
    report = IntakeReport(checks=checks, profile_type=profile_type)

    # Required fields that are not found and not excused as not_applicable block readiness
    missing_required = [
        c for c in checks
        if c.is_required and not c.found and c.status != "not_applicable"
    ]
    report.ready = (len(missing_required) == 0)

    return report


# ── Questionnaire generation ─────────────────────────────────────────────────

def generate_questionnaire(report: IntakeReport, output_path: Path) -> Path:
    """
    Writes a client-facing questionnaire markdown file for any
    missing fields. Returns the path to the generated file.
    """
    missing = report.missing
    if not missing:
        return output_path

    lines = [
        "# Client Intake Questionnaire",
        "",
        "> **Instructions:** The CV engine could not find the following information",
        "> in your uploaded files. Please answer each question below, then save this",
        "> file back into your drop folder as `questionnaire_answers.txt` and re-run",
        "> the pipeline.",
        "",
        f"**Completeness:** {report.completeness_pct}% (profile: {report.profile_type}) — "
        f"{len(missing)} field(s) need your input.",
        "",
        "---",
        "",
    ]

    for i, check in enumerate(missing, 1):
        req_label = "Required" if check.is_required else "Optional"
        lines += [
            f"## {i}. {check.field_name} ({req_label})",
            "",
            check.question,
            "",
            "**Your answer:**",
            "",
            "```",
            "(type your answer here)",
            "```",
            "",
            "---",
            "",
        ]

    # Also add optional enrichment questions that always improve CV quality
    lines += [
        "## Bonus Questions (optional but highly recommended)",
        "",
        "### What is your target job title?",
        "If different from the JD title, what title do you actually want on your CV?",
        "",
        "**Your answer:**",
        "```",
        "(type your answer here)",
        "```",
        "",
        "### What are your top 3 career achievements you're most proud of?",
        "These don't have to be from the JD — just your strongest selling points.",
        "",
        "**Your answer:**",
        "```",
        "(type your answer here)",
        "```",
        "",
        "### Are there any gaps in your employment history that need explaining?",
        "(e.g. career break, parental leave, study period, freelancing)",
        "",
        "**Your answer:**",
        "```",
        "(type your answer here)",
        "```",
        "",
        "### Anything you do NOT want mentioned on the CV?",
        "(e.g. specific roles, companies, or topics to avoid)",
        "",
        "**Your answer:**",
        "```",
        "(type your answer here)",
        "```",
    ]

    content = "\n".join(lines)
    output_path.write_text(content, encoding="utf-8")

    return output_path


def parse_questionnaire_answers(answers_path: Path) -> str:
    """
    Read the client's filled-in questionnaire answers and return
    them as supplementary text that gets merged into the rewriter input.
    Excludes non-candidate fields like target role or exclusions.
    """
    if not answers_path.exists():
        return ""

    text = answers_path.read_text(encoding="utf-8", errors="replace")

    structured = parse_questionnaire_fields(answers_path)
    if structured:
        return "\n\n".join(
            f"{field}: {answer}"
            for field, answer in structured.items()
            if not is_jd_field(field) and not is_preference_field(field)
        )

    # Extract content between ``` blocks (the file questionnaire format)
    answers = re.findall(r"```\n(.*?)```", text, re.DOTALL)
    filtered = [
        a.strip() for a in answers
        if a.strip() and a.strip() != "(type your answer here)"
    ]

    if not filtered:
        return ""

    return "\n\n".join(filtered)


def parse_questionnaire_fields(answers_path: Path) -> dict[str, str]:
    """Read structured dashboard answers or the generated Markdown questionnaire."""
    if not answers_path.exists():
        return {}
    text = answers_path.read_text(encoding="utf-8", errors="replace")
    return questionnaire_fields_from_text(text)


def questionnaire_fields_from_text(text: str) -> dict[str, str]:
    if text.lstrip().startswith("{"):
        answers = json.loads(text)
        if not isinstance(answers, dict) or not all(
            isinstance(key, str) and isinstance(value, str) for key, value in answers.items()
        ):
            raise ValueError("Questionnaire answers must map field names to text")
        return {key: value.strip() for key, value in answers.items() if value.strip()}
    dashboard_matches = re.finditer(
        r"^Field:\s*(?P<field>.+?)\s*\nAnswer:\s*(?P<answer>.*?)(?=\n\s*Field:|\Z)",
        text,
        re.IGNORECASE | re.MULTILINE | re.DOTALL,
    )
    fields = {
        match.group("field").strip(): match.group("answer").strip()
        for match in dashboard_matches
        if match.group("answer").strip() and match.group("answer").strip() != "(type your answer here)"
    }
    fenced_matches = re.finditer(
        r"^#{2,3}\s+(?:\d+\.\s+)?(?P<field>[^\n(]+)(?:\s*\([^)]*\))?\s*\n(?:(?!^#{2,3}\s).)*?```\s*\n(?P<answer>.*?)```",
        text,
        re.MULTILINE | re.DOTALL,
    )
    for match in fenced_matches:
        answer = match.group("answer").strip()
        if answer and answer != "(type your answer here)":
            fields.setdefault(match.group("field").strip(), answer)
    return fields


_NON_CANDIDATE_ANSWER_FIELDS = {
    "Job description provided",
    "What is your target job title?",
    "Anything you do NOT want mentioned on the CV?",
}
