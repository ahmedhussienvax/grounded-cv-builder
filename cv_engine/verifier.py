"""Deterministic factual verification for generated CV markdown.

This gate compares claims with a client-provided source line. It deliberately
does not use an LLM as a verifier: generated opinion is not evidence.
"""

from __future__ import annotations

from collections import Counter
import re
from dataclasses import dataclass, field

from .provenance import (
    SourceRecord,
    compute_content_hash,
    compute_draft_revision,
    compute_source_revision,
    is_candidate_evidence,
    validate_record_integrity,
)
from .rewriter import build_exclusion_regex, parse_actionable_exclusions
from .language import canonical_heading, canonical_line, normalize_numbers


@dataclass
class Claim:
    category: str
    value: str
    line_number: int = 0
    verified: bool = False
    source_match: str = ""
    confidence: float = 0.0
    source_record_id: str = ""
    source_file: str = ""
    source_location: str = ""
    is_suggestion: bool = False
    is_machine_extracted: bool = False
    reason: str = ""
    claim_context: dict[str, str] = field(default_factory=dict)

    @property
    def status(self) -> str:
        return "VERIFIED" if self.verified else "MANUAL REVIEW REQUIRED"


@dataclass
class VerificationReport:
    claims: list[Claim] = field(default_factory=list)
    hallucinations: list[Claim] = field(default_factory=list)
    warnings: list[Claim] = field(default_factory=list)
    passed: bool = False
    coverage_ok: bool = True
    coverage_message: str = ""
    draft_revision: str = ""
    source_revision: str = ""

    def summary(self) -> str:
        verified = sum(claim.verified for claim in self.claims)
        verdict = "PASSED" if self.passed else "BLOCKED FOR MANUAL REVIEW"
        return f"Verification Report: {verified}/{len(self.claims)} claims verified — {verdict}"


@dataclass
class ProvenanceLine:
    text: str
    record: SourceRecord | None = None
    line_offset: int = 0
    line_number: int = 0


@dataclass
class ParsedEntry:
    entry_id: str
    organization: str
    title: str
    dates: str
    lines: list[ProvenanceLine] = field(default_factory=list)
    line_numbers: list[int] = field(default_factory=list)
    is_ambiguous: bool = False
    ambiguity_reason: str = ""


_SECTION_HEADINGS = {
    "professional summary", "summary", "executive summary", "key competencies", "competencies",
    "professional experience", "experience", "employment", "work history", "employment history",
    "certifications", "certifications credentials", "certifications and credentials", "education",
    "technical proficiency", "skills", "technical skills", "training", "projects", "academic projects",
}
_EXP_HEADINGS = {
    "professional experience", "experience", "employment", "work history", "employment history"
}
_SKILL_HEADINGS = {"key competencies", "technical proficiency", "skills", "technical skills"}
_CREDENTIAL_PATTERN = re.compile(
    r"\b(?:aws|azure|google|gcp|comptia|cisco|pmp|prince2|cissp|cism|cisa|"
    r"scrum master|csm|safe|togaf|six sigma|iso|itil|ceh|oscp)\b[^\n|;]*",
    re.IGNORECASE,
)
_DEGREE_PATTERN = re.compile(
    r"\b(?:bachelor(?:'s)?|master(?:'s)?|phd|doctorate|diploma|b\.?sc|m\.?sc|"
    r"mba|b\.?a|m\.?a|pharm\.?d|m\.?d|bpharm|بكالوريوس|ماجستير|دكتوراه|دبلوم|ليسانس)\b[^\n|;]*", re.IGNORECASE,
)
_DATE_PATTERN = re.compile(
    r"\b(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{4}|\d{4})"
    r"\s*[-–—]\s*(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{4}|\d{4}|present|current|now)\b",
    re.IGNORECASE,
)

_CURRENCY_SYMBOLS = r"[\$€£¥₹]"
_CURRENCY_CODES = r"\b(?:USD|EUR|GBP|EGP|CAD|AUD|JPY)\b"
_CURRENCY_PATTERN = rf"(?:{_CURRENCY_SYMBOLS}|{_CURRENCY_CODES})"
_UNIT_NOUNS = (
    r"(?:staff|team|people|engineers?|developers?|employees?|users?|clients?|customers?|"
    r"projects?|transactions?|hours?|days?|weeks?|months?|years?|requests?|servers?|"
    r"services?|members?|endpoints?|queries|databases?)"
)

_MINUS_CHARS = ("-", "\u2212", "–", "—", "\ufe63", "\uff0d")
_PLUS_CHARS = ("+", "\ufe62", "\uff0b")
_MINUS_PATTERN = r"[-\u2212\u2013\u2014\ufe63\uff0d]"
_PLUS_PATTERN = r"[+\ufe62\uff0b]"
_SIGN_PATTERN = rf"(?:{_PLUS_PATTERN}|{_MINUS_PATTERN})"

_DATE_RANGE_RE = re.compile(
    r"\b((?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+)?(?:19|20)\d{2})"
    r"\s*[-–—/]\s*"
    r"((?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+)?(?:19|20)\d{2}|present|current|now)\b",
    re.IGNORECASE,
)


def _normalize_date_ranges(text: str) -> str:
    """Normalize date-range separators and spacing independently from numeric metrics."""
    def repl(m: re.Match) -> str:
        start = re.sub(r"\s+", " ", m.group(1).strip())
        end = re.sub(r"\s+", " ", m.group(2).strip())
        return f"{start}-{end}"
    return _DATE_RANGE_RE.sub(repl, text)


_METRIC_PATTERN = re.compile(
    rf"(?:{_CURRENCY_PATTERN}\s*{_SIGN_PATTERN}?\s*[\d,.]+\s*[kmb]?(?:\s*{_UNIT_NOUNS})?|"
    rf"{_SIGN_PATTERN}?\s*{_CURRENCY_PATTERN}\s*[\d,.]+\s*[kmb]?(?:\s*{_UNIT_NOUNS})?|"
    rf"{_SIGN_PATTERN}?\s*\d+(?:[.,]\d+)?\s*(?:%|x\b)|"
    rf"\b\d+(?:[.,]\d+)?\s*%\s*(?:[-–—\u2212]|to)\s*\d+(?:[.,]\d+)?\s*%|"
    rf"{_SIGN_PATTERN}?\s*\b\d[\d,.]*\+?\s*{_UNIT_NOUNS})",
    re.IGNORECASE,
)

_INCREASE_WORDS = {
    "increase", "increased", "increasing", "increases",
    "grow", "grew", "growing", "grown", "growth",
    "boost", "boosted", "boosting", "boosts",
    "raise", "raised", "raising", "raises",
    "expand", "expanded", "expanding", "expands", "expansion",
    "surge", "surged", "surging", "surges",
    "gain", "gained", "gaining", "gains",
    "accelerate", "accelerated", "accelerating",
    "improve", "improved", "improving", "improvement",
}

_DECREASE_WORDS = {
    "decrease", "decreased", "decreasing", "decreases",
    "reduce", "reduced", "reducing", "reduces", "reduction",
    "cut", "cuts", "cutting",
    "drop", "dropped", "dropping", "drops",
    "fall", "fell", "falling", "falls",
    "shrink", "shrank", "shrinking", "shrinks", "shrinkage",
    "lower", "lowered", "lowering", "lowers",
    "decline", "declined", "declining", "declines",
    "curb", "curbed", "curbing",
}
_INCREASE_WORDS.update({"زاد", "زيادة", "زادت", "رفع", "ارتفع", "ارتفعت", "حسن", "تحسين"})
_DECREASE_WORDS.update({"خفض", "خفضت", "انخفض", "تقليل", "قلل", "تقليص", "انخفضت"})


@dataclass(frozen=True)
class ParsedMetric:
    raw: str
    sign: str  # "+", "-", or ""
    number_str: str
    value: float | None
    range_bounds: tuple[float, float] | None
    currency: str
    is_percentage: bool
    multiplier: bool
    unit: str
    is_ambiguous: bool = False


_STRUCTURED_METRIC_RE = re.compile(
    r"(?P<range>"
      r"(?:(?P<r_curr_pre>[\$€£¥₹]|USD\b|EUR\b|GBP\b|EGP\b)\s*)?"
      r"(?P<r_sign1>[-+\u2212\u2013\u2014\ufe63\uff0d\ufe62\uff0b])?\s*"
      r"(?P<r_num1>\d+(?:[.,]\d+)*(?:\s*[kmb]|thousand|million)?)\s*"
      r"(?P<r_pct1>%|percent)?\s*"
      r"(?:[-–—\u2212]|to)\s*"
      r"(?:(?P<r_curr_mid>[\$€£¥₹]|USD\b|EUR\b|GBP\b|EGP\b)\s*)?"
      r"(?P<r_sign2>[-+\u2212\u2013\u2014\ufe63\uff0d\ufe62\uff0b])?\s*"
      r"(?P<r_num2>\d+(?:[.,]\d+)*(?:\s*[kmb]|thousand|million)?)\s*"
      r"(?P<r_pct2>%|percent)?\s*"
      r"(?P<r_unit>hours?|days?|weeks?|months?|years?|engineers?|developers?|users?|clients?|customers?|projects?|staff|team|people|employees?|transactions?|services?|servers?|requests?)?"
    r")|(?P<single>"
      r"(?:(?P<s_curr_pre>[\$€£¥₹]|USD\b|EUR\b|GBP\b|EGP\b)\s*)?"
      r"(?P<s_sign>[-+\u2212\u2013\u2014\ufe63\uff0d\ufe62\uff0b])?\s*"
      r"(?:(?P<s_curr_mid>[\$€£¥₹]|USD\b|EUR\b|GBP\b|EGP\b)\s*)?"
      r"(?P<s_num>\d+(?:[.,]\d+)*(?:\s*[kmb]|thousand|million)?)\s*"
      r"(?:(?P<s_curr_post>[\$€£¥₹]|USD\b|EUR\b|GBP\b|EGP\b)\s*)?"
      r"(?P<s_pct>%|percent)?\s*"
      r"(?P<s_mult>x\b)?\s*"
      r"(?P<s_unit>hours?|days?|weeks?|months?|years?|engineers?|developers?|users?|clients?|customers?|projects?|staff|team|people|employees?|transactions?|services?|servers?|requests?)?"
    r")",
    re.IGNORECASE,
)


def _parse_number_value(num_str: str) -> tuple[float | None, bool]:
    clean = num_str.strip().lower()
    mult = 1.0
    if clean.endswith("k") or clean.endswith("thousand"):
        clean = re.sub(r"(?:k|thousand)$", "", clean).strip()
        mult = 1000.0
    elif clean.endswith("m") or clean.endswith("million"):
        clean = re.sub(r"(?:m|million)$", "", clean).strip()
        mult = 1000000.0
    elif clean.endswith("b") or clean.endswith("billion"):
        clean = re.sub(r"(?:b|billion)$", "", clean).strip()
        mult = 1000000000.0

    is_ambiguous = bool(re.fullmatch(r"\d{1,3}\.\d{3}", clean))

    if "," in clean and "." not in clean:
        clean = clean.replace(",", "")
    elif "," in clean and "." in clean:
        if clean.rfind(".") > clean.rfind(","):
            clean = clean.replace(",", "")
        else:
            is_ambiguous = True
            clean = clean.replace(".", "").replace(",", ".")

    try:
        val = float(clean) * mult
        return val, is_ambiguous
    except ValueError:
        return None, True


def _canonical_sign(sign_raw: str | None) -> str:
    if not sign_raw:
        return ""
    if sign_raw in _MINUS_CHARS:
        return "-"
    if sign_raw in _PLUS_CHARS:
        return "+"
    return ""


def _extract_metrics(text: str) -> list[ParsedMetric]:
    text = normalize_numbers(text)
    metrics: list[ParsedMetric] = []
    for m in _STRUCTURED_METRIC_RE.finditer(text):
        gd = m.groupdict()
        if gd.get("range"):
            r_num1 = gd.get("r_num1") or ""
            r_num2 = gd.get("r_num2") or ""
            if (
                re.fullmatch(r"(?:19|20)\d{2}", r_num1)
                and re.fullmatch(r"(?:19|20)\d{2}", r_num2)
                and not gd.get("r_pct1")
                and not gd.get("r_pct2")
                and not gd.get("r_curr_pre")
                and not gd.get("r_curr_mid")
                and not gd.get("r_unit")
            ):
                continue

            v1, amb1 = _parse_number_value(r_num1)
            v2, amb2 = _parse_number_value(r_num2)
            s1 = _canonical_sign(gd.get("r_sign1"))
            s2 = _canonical_sign(gd.get("r_sign2"))
            if v1 is not None and s1 == "-":
                v1 = -v1
            if v2 is not None and s2 == "-":
                v2 = -v2
            bounds = (v1, v2) if (v1 is not None and v2 is not None) else None
            currency = (gd.get("r_curr_pre") or gd.get("r_curr_mid") or "").strip()
            is_pct = bool(gd.get("r_pct1") or gd.get("r_pct2"))
            unit = (gd.get("r_unit") or "").strip().lower()
            metrics.append(ParsedMetric(
                raw=m.group(0).strip(),
                sign=s1,
                number_str=f"{r_num1}-{r_num2}",
                value=None,
                range_bounds=bounds,
                currency=currency,
                is_percentage=is_pct,
                multiplier=False,
                unit=unit,
                is_ambiguous=amb1 or amb2,
            ))
        elif gd.get("single"):
            s_num = gd.get("s_num") or ""
            currency = (gd.get("s_curr_pre") or gd.get("s_curr_mid") or gd.get("s_curr_post") or "").strip()
            is_pct = bool(gd.get("s_pct"))
            mult = bool(gd.get("s_mult"))
            unit = (gd.get("s_unit") or "").strip().lower()
            sign = _canonical_sign(gd.get("s_sign"))

            if (
                re.fullmatch(r"(?:19|20)\d{2}", s_num)
                and not currency
                and not is_pct
                and not mult
                and not unit
                and not sign
            ):
                continue

            v, amb = _parse_number_value(s_num)
            if v is not None and sign == "-":
                v = -v
            metrics.append(ParsedMetric(
                raw=m.group(0).strip(),
                sign=sign,
                number_str=s_num,
                value=v,
                range_bounds=None,
                currency=currency,
                is_percentage=is_pct,
                multiplier=mult,
                unit=unit,
                is_ambiguous=amb,
            ))
    return metrics


def _metrics_match(target: ParsedMetric, source: ParsedMetric) -> bool:
    if (target.sign == "-") != (source.sign == "-"):
        return False
    if target.sign == "+" and source.sign == "-":
        return False
    if target.sign == "-" and source.sign == "+":
        return False

    if target.currency.upper() != source.currency.upper():
        return False

    if target.is_percentage != source.is_percentage:
        return False

    if target.multiplier != source.multiplier:
        return False

    if target.unit and source.unit:
        t_unit = target.unit.lower().rstrip("s")
        s_unit = source.unit.lower().rstrip("s")
        if t_unit != s_unit:
            return False
    elif target.unit != source.unit:
        return False

    if target.is_ambiguous or source.is_ambiguous:
        if target.number_str != source.number_str:
            return False

    if target.range_bounds is not None and source.range_bounds is not None:
        return (
            abs(target.range_bounds[0] - source.range_bounds[0]) < 1e-6
            and abs(target.range_bounds[1] - source.range_bounds[1]) < 1e-6
        )
    if (target.range_bounds is not None) != (source.range_bounds is not None):
        return False

    if target.value is not None and source.value is not None:
        return abs(target.value - source.value) < 1e-6

    return target.number_str == source.number_str


def _get_direction(text: str) -> str:
    tokens = set(re.findall(r"\b\w+\b", text.lower()))
    has_inc = bool(tokens & _INCREASE_WORDS)
    has_dec = bool(tokens & _DECREASE_WORDS)
    if has_inc and not has_dec:
        return "increase"
    if has_dec and not has_inc:
        return "decrease"
    return "neutral"


def _normalise(value: str) -> str:
    value = canonical_line(value)
    heading = canonical_heading(value)
    if heading in _SECTION_HEADINGS:
        value = heading
    value = re.sub(r"^[\s\-\*•]+\s*", "", value)
    value = _normalize_date_ranges(value)
    value = value.casefold().replace("c++", "cplusplus").replace("c#", "csharp")

    value = re.sub(r"(^|[^\w\d])([-\u2212\u2013\u2014\ufe63\uff0d])\s*(\d|[\$€£¥₹])", r"\1-\3", value)
    value = re.sub(r"(^|[^\w\d])([+\ufe62\uff0b])\s*(\d|[\$€£¥₹])", r"\1+\3", value)
    value = re.sub(r"([\$€£¥₹])\s+(\d)", r"\1\2", value)
    value = re.sub(r"(\d)\s+%", r"\1%", value)
    value = re.sub(r"(?<=\d)\s*[-–—\u2212]\s*(?=\d)", "-", value)

    tokens = re.findall(
        r"[+\-]?(?:[\$€£¥₹])?\d+(?:[.,]\d+)*(?:-[+\-]?(?:[\$€£¥₹])?\d+(?:[.,]\d+)*)?%?x?|\w+[+#]*",
        value,
        flags=re.UNICODE,
    )
    return " ".join(tokens)


def _orgs_match(org_a: str, org_b: str) -> bool:
    norm_a = _normalise(org_a)
    norm_b = _normalise(org_b)
    if not norm_a or not norm_b:
        return False
    if norm_a == norm_b:
        return True
    if norm_a in norm_b or norm_b in norm_a:
        if min(len(norm_a), len(norm_b)) >= 4:
            return True
    return False


_TITLE_ALIASES = {
    "sr": "senior",
    "jr": "junior",
    "dev": "developer",
    "eng": "engineer",
    "engr": "engineer",
    "sw": "software",
    "hw": "hardware",
    "mgr": "manager",
    "dir": "director",
    "vp": "vice president",
    "tech": "technical",
    "admin": "administrator",
    "qa": "quality assurance",
}

_TITLE_STOPWORDS = {"of", "and", "the", "&"}


def _canonical_title_tokens(title: str) -> list[str]:
    norm = _normalise(title)
    if not norm:
        return []
    tokens: list[str] = []
    for tok in norm.split():
        if tok in _TITLE_STOPWORDS:
            continue
        tok = _TITLE_ALIASES.get(tok, tok)
        if " " in tok:
            tokens.extend(tok.split())
        else:
            tokens.append(tok)
    return tokens


def _titles_match(title_a: str, title_b: str) -> bool:
    """
    Verify title equivalence without similarity-based authorization (Finding 1).
    Allows exact matches, case/punctuation variants, and validated aliases.
    Rejects unsupported additions of seniority, leadership, scope, or modifiers
    (e.g. Senior, Lead, Principal, Head).
    """
    norm_a = _normalise(title_a)
    norm_b = _normalise(title_b)
    if not norm_a or not norm_b:
        return False
    if norm_a == norm_b:
        return True

    toks_a = _canonical_title_tokens(title_a)
    toks_b = _canonical_title_tokens(title_b)
    if not toks_a or not toks_b:
        return False

    return Counter(toks_a) == Counter(toks_b)


def _dates_match(dates_a: str, dates_b: str) -> bool:
    norm_a = _normalise(dates_a)
    norm_b = _normalise(dates_b)
    if not norm_a or not norm_b:
        return False
    return norm_a == norm_b or norm_a in norm_b or norm_b in norm_a


# ── Experience Entry Parsing (Finding 1) ──────────────────────────────────────

_COMPANY_INDICATORS = {
    "inc", "corp", "corporation", "llc", "ltd", "limited", "company", "co", "technologies",
    "systems", "group", "labs", "solutions", "bank", "hospital", "services", "industries",
}

_TITLE_INDICATORS = {
    "engineer", "developer", "lead", "architect", "manager", "director", "officer", "vp",
    "consultant", "analyst", "specialist", "administrator", "head", "intern", "associate",
    "fellow", "assistant", "instructor", "designer", "coordinator", "representative",
}


def _parse_experience_entries(lines: list[ProvenanceLine]) -> list[ParsedEntry]:
    """Parse candidate source lines or draft lines into discrete, bound experience entries."""
    entries: list[ParsedEntry] = []
    in_exp = False
    current_section = ""
    current_employer = ""
    current_entry: ParsedEntry | None = None
    pending_header_line: ProvenanceLine | None = None
    pending_header_text: str = ""

    def finish_current_entry():
        nonlocal current_entry
        if current_entry:
            entries.append(current_entry)
            current_entry = None

    for idx, pline in enumerate(lines):
        raw_text = pline.text.strip()
        if not raw_text or re.fullmatch(r"[-*_]{3,}", raw_text):
            continue

        clean_heading = _normalise(raw_text.lstrip("#").strip(" :"))
        if clean_heading in _SECTION_HEADINGS:
            current_section = clean_heading
            in_exp = clean_heading in _EXP_HEADINGS
            if not in_exp:
                finish_current_entry()
                current_employer = ""
                pending_header_line = None
                pending_header_text = ""
            continue

        plain = canonical_line(raw_text.replace("**", "").replace("*", ""))
        is_bullet = bool(re.match(r"^[\-\*•\d+\.]\s+", raw_text))

        m_org_label = re.search(r"(?:organization|company|employer|client)\s*:\s*([^|;\n]+)", plain, re.I)
        m_title_label = re.search(r"(?:title|role|position)\s*:\s*([^|;\n]+)", plain, re.I)
        m_date_label = re.search(r"(?:dates?|period)\s*:\s*([^|;\n]+)", plain, re.I)
        m_date = _DATE_RANGE_RE.search(plain) or _DATE_PATTERN.search(plain)
        m_at = re.search(r"(?P<title>.+?)\s+\b(?:at|with)\s+(?P<org>[A-Z][\w&.'-]*(?:\s+[A-Z][\w&.'-]*){0,4})", plain)

        # Only infer in_exp before any section heading has been seen
        if not in_exp:
            w_plain = set(_normalise(plain).split())
            if not current_section and (
                m_org_label
                or m_at
                or (m_date and not is_bullet)
                or (bool(w_plain & _COMPANY_INDICATORS) and not is_bullet)
                or (bool(w_plain & _TITLE_INDICATORS) and not is_bullet)
            ):
                in_exp = True
                current_section = "experience"
            else:
                continue

        # 1. Labeled lines: "Organization: Alpha Corp | Period: 2020-2022"
        if m_org_label:
            finish_current_entry()
            org = m_org_label.group(1).strip()
            title = m_title_label.group(1).strip() if m_title_label else pending_header_text
            dates = m_date_label.group(1).strip() if m_date_label else (m_date.group(0).strip() if m_date else "")

            entry_lines = [pending_header_line, pline] if pending_header_line else [pline]
            entry_numbers = [pending_header_line.line_number or pending_header_line.line_offset + 1, pline.line_number or (idx + 1)] if pending_header_line else [pline.line_number or (idx + 1)]

            pending_header_line = None
            pending_header_text = ""
            current_employer = org
            current_entry = ParsedEntry(
                entry_id=f"entry_{len(entries)+1}",
                organization=org,
                title=title,
                dates=dates,
                lines=entry_lines,
                line_numbers=entry_numbers,
            )
            continue

        if current_entry and (m_title_label or m_date_label):
            if m_title_label:
                current_entry.title = m_title_label.group(1).strip()
            if m_date_label:
                current_entry.dates = m_date_label.group(1).strip()
            current_entry.lines.append(pline)
            current_entry.line_numbers.append(pline.line_number or (idx + 1))
            continue

        # 2. Ordinary headings without explicit "Organization:" label
        if not is_bullet:
            date_str = m_date.group(0).strip() if m_date else ""
            line_no_date = plain[:m_date.start()] + plain[m_date.end():] if m_date else plain
            clean_text = line_no_date.lstrip("#").strip(" ()|,-•\t")

            # Look ahead: if next line has m_org_label, this line is the title of that upcoming entry
            next_line = canonical_line(lines[idx + 1].text.strip()) if idx + 1 < len(lines) else ""
            if re.search(r"(?:organization|company|employer|client)\s*:\s*", next_line, re.I):
                pending_header_line = pline
                pending_header_text = m_title_label.group(1).strip() if m_title_label else clean_text
                continue

            # Pipe layout: "Title | Company | Dates" or "Company | Title | Dates"
            if "|" in clean_text:
                parts = [p.strip() for p in clean_text.split("|") if p.strip()]
                if len(parts) >= 2:
                    finish_current_entry()
                    p0, p1 = parts[0], parts[1]
                    p0_w = set(_normalise(p0).split())
                    p1_w = set(_normalise(p1).split())
                    if p0_w & _COMPANY_INDICATORS or not (p0_w & _TITLE_INDICATORS) and (p1_w & _TITLE_INDICATORS):
                        org, title = p0, p1
                    elif p1_w & _COMPANY_INDICATORS or not (p1_w & _TITLE_INDICATORS) and (p0_w & _TITLE_INDICATORS):
                        org, title = p1, p0
                    elif _orgs_match(p0, current_employer):
                        org, title = p0, p1
                    elif _orgs_match(p1, current_employer):
                        org, title = p1, p0
                    else:
                        title, org = p0, p1

                    current_employer = org
                    current_entry = ParsedEntry(
                        entry_id=f"entry_{len(entries)+1}",
                        organization=org,
                        title=title,
                        dates=date_str,
                        lines=[pline],
                        line_numbers=[pline.line_number or (idx + 1)],
                    )
                    pending_header_line = None
                    pending_header_text = ""
                    continue

            # "Title at Company"
            if m_at:
                finish_current_entry()
                org = m_at.group("org").strip(" ,|")
                title = m_at.group("title").strip(" ,|")
                current_employer = org
                current_entry = ParsedEntry(
                    entry_id=f"entry_{len(entries)+1}",
                    organization=org,
                    title=title,
                    dates=date_str,
                    lines=[pline],
                    line_numbers=[pline.line_number or (idx + 1)],
                )
                pending_header_line = None
                pending_header_text = ""
                continue

            # Line with date: "Acme Corp (2020 - 2024)" or "Senior Engineer | 2020 - 2024"
            if date_str and clean_text:
                finish_current_entry()
                w = set(_normalise(clean_text).split())
                if w & _COMPANY_INDICATORS or not current_employer:
                    org = clean_text
                    title = pending_header_text
                    current_employer = org
                else:
                    org = current_employer
                    title = clean_text

                entry_lines = [pending_header_line, pline] if pending_header_line else [pline]
                entry_numbers = [pending_header_line.line_number or (pending_header_line.line_offset + 1), pline.line_number or (idx + 1)] if pending_header_line else [pline.line_number or (idx + 1)]

                pending_header_line = None
                pending_header_text = ""
                current_entry = ParsedEntry(
                    entry_id=f"entry_{len(entries)+1}",
                    organization=org,
                    title=title,
                    dates=date_str,
                    lines=entry_lines,
                    line_numbers=entry_numbers,
                )
                continue

            # Standalone line with only dates: "2020 - 2024" or "2020-2021"
            if date_str and not clean_text:
                if current_entry:
                    if not current_entry.dates:
                        current_entry.dates = date_str
                    current_entry.lines.append(pline)
                    current_entry.line_numbers.append(pline.line_number or (idx + 1))
                    continue
                elif current_employer or pending_header_text:
                    finish_current_entry()
                    entry_lines = [pending_header_line, pline] if pending_header_line else [pline]
                    entry_numbers = [pending_header_line.line_number or (pending_header_line.line_offset + 1), pline.line_number or (idx + 1)] if pending_header_line else [pline.line_number or (idx + 1)]
                    current_entry = ParsedEntry(
                        entry_id=f"entry_{len(entries)+1}",
                        organization=current_employer,
                        title=pending_header_text,
                        dates=date_str,
                        lines=entry_lines,
                        line_numbers=entry_numbers,
                    )
                    pending_header_line = None
                    pending_header_text = ""
                    continue

            # Standalone line without date: employer heading or title heading
            if clean_text and len(clean_text) < 80 and not clean_text.endswith("."):
                lower_clean = clean_text.lower()
                if lower_clean.startswith(("skills", "education", "certifications", "interests", "languages", "publications", "awards")):
                    finish_current_entry()
                    pending_header_line = None
                    pending_header_text = ""
                    continue
                w = set(_normalise(clean_text).split())
                if w & _COMPANY_INDICATORS:
                    finish_current_entry()
                    current_employer = clean_text
                    continue
                else:
                    pending_header_line = pline
                    pending_header_text = clean_text
                    continue

        # 3. Bullets and narrative lines
        if is_bullet:
            if current_entry:
                current_entry.lines.append(pline)
                current_entry.line_numbers.append(pline.line_number or (idx + 1))
            else:
                finish_current_entry()
                entry_lines = [pending_header_line, pline] if pending_header_line else [pline]
                entry_numbers = [pending_header_line.line_number or (pending_header_line.line_offset + 1), pline.line_number or (idx + 1)] if pending_header_line else [pline.line_number or (idx + 1)]
                current_entry = ParsedEntry(
                    entry_id=f"entry_{len(entries)+1}",
                    organization=current_employer,
                    title=pending_header_text,
                    dates="",
                    lines=entry_lines,
                    line_numbers=entry_numbers,
                    is_ambiguous=not current_employer,
                    ambiguity_reason="Ambiguous experience segmentation: bullet found before any defined role entry" if not current_employer else "",
                )
                pending_header_line = None
                pending_header_text = ""
            continue

        if current_entry:
            current_entry.lines.append(pline)
            current_entry.line_numbers.append(pline.line_number or (idx + 1))

    finish_current_entry()
    return entries


def _match_source_entry(
    draft_entry: ParsedEntry,
    source_entries: list[ParsedEntry],
    all_source_lines: list[ProvenanceLine] | None = None,
) -> tuple[ParsedEntry | None, str]:
    """Match a draft entry against candidate source entries."""
    if draft_entry.is_ambiguous:
        if len(source_entries) == 1:
            return source_entries[0], ""
        return None, draft_entry.ambiguity_reason or "Ambiguous experience segmentation: cannot verify claim across entries"

    if not draft_entry.organization:
        if draft_entry.title:
            title_matches = [se for se in source_entries if _titles_match(draft_entry.title, se.title)]
            if len(title_matches) == 1:
                return title_matches[0], ""
        if len(source_entries) == 1:
            return source_entries[0], ""
        return None, "Draft entry lacks evidenced employer organization"

    # If source_entries is empty (e.g. flat unheaded source text), check if company is evidenced in all_source_lines
    if not source_entries and all_source_lines:
        for pl in all_source_lines:
            if _orgs_match(draft_entry.organization, pl.text):
                return ParsedEntry(
                    entry_id="source_fallback_1",
                    organization=draft_entry.organization,
                    title="",
                    dates="",
                    lines=all_source_lines,
                    line_numbers=[p.line_number for p in all_source_lines],
                ), ""

    org_matches = [se for se in source_entries if _orgs_match(draft_entry.organization, se.organization)]
    if not org_matches:
        if len(source_entries) == 1 and not source_entries[0].organization and all_source_lines:
            if any(_orgs_match(draft_entry.organization, pl.text) for pl in all_source_lines):
                source_entries[0].organization = draft_entry.organization
                return source_entries[0], ""
        return None, f"Company '{draft_entry.organization}' is not evidenced in candidate source materials"

    if len(org_matches) == 1 and not draft_entry.title:
        return org_matches[0], ""

    for se in org_matches:
        if draft_entry.title and _titles_match(draft_entry.title, se.title):
            return se, ""
        if draft_entry.dates and _dates_match(draft_entry.dates, se.dates):
            return se, ""

    if len(org_matches) == 1:
        se = org_matches[0]
        if not se.title:
            return se, ""
        return None, f"Role '{draft_entry.title}' ({draft_entry.dates}) at '{draft_entry.organization}' does not match evidenced role '{se.title}' ({se.dates})"

    return None, f"Role '{draft_entry.title}' at '{draft_entry.organization}' does not match any evidenced role in candidate source materials"


# ── Credential & Skill Status Preservations (Finding 2) ────────────────────────

def _get_credential_status_in_text(text: str) -> str:
    """Return status described in the given text: pending, expired, denied, uncertain, or held."""
    lower = text.lower()
    if re.search(r"قيد الدراسة|قيد التقدم|قيد الإعداد|مخطط|متوقع|لم يحصل", lower):
        return "pending" if "لم يحصل" not in lower else "denied"
    if re.search(r"منتهي|منتهية|انتهت|غير سارية", lower):
        return "expired"
    if re.search(r"غير مؤكد|غير موثق", lower):
        return "uncertain"
    if re.search(
        r"\b(?:pending|provisional|in[- ]training|taking\s+exam|exam\s+pending|pursuing|candidate|in\s+progress|studying\s+for|enrolled|scheduled|target|planned|expected)\b",
        lower,
    ):
        return "pending"
    if re.search(r"\b(?:expired|lapsed|former|past|inactive|retired)\b", lower):
        return "expired"
    if re.search(r"\b(?:failed|not\s+certified|unsuccessful|denied)\b", lower):
        return "denied"
    if re.search(r"\b(?:uncertain|unverified|claimed|alleged)\b", lower):
        return "uncertain"
    return "held"


_SKILL_NEGATION_PATTERNS = [
    re.compile(r"(?:لا (?:توجد|يوجد|أملك|امتلك)|ليس لدي|بدون)\s*(?:خبرة\s*)?(?:في|مع|باستخدام|ب)\s*([^\n،,;]+)", re.I),
    re.compile(r"\b(?:no|zero|none|minimal|lack(?:s|ing|ed)?)\s+(?:hands[- ]on\s+)?(?:prior\s+)?(?:production\s+)?(?:work\s+)?experience\s+(?:in|with|using)\s+([A-Za-z0-9#+.]+(?:\s+(?:or|and)\s+[A-Za-z0-9#+.]+|(?:\s+[A-Za-z0-9#+.]+)){0,3})", re.I),
    re.compile(r"\b(?:no|zero)\s+(?:hands[- ]on\s+)?experience\s+with\s+([A-Za-z0-9#+.]+(?:\s+(?:or|and)\s+[A-Za-z0-9#+.]+|(?:\s+[A-Za-z0-9#+.]+)){0,3})", re.I),
    re.compile(r"\b(?:not\s+familiar\s+with|never\s+used|never\s+worked\s+with|have\s+not\s+(?:used|worked\s+with))\s+([A-Za-z0-9#+.]+(?:\s+(?:or|and)\s+[A-Za-z0-9#+.]+|(?:\s+[A-Za-z0-9#+.]+)){0,3})", re.I),
    re.compile(r"\b(?:do\s+not\s+know|not\s+proficient\s+in|unfamiliar\s+with|without\s+experience\s+in)\s+([A-Za-z0-9#+.]+(?:\s+(?:or|and)\s+[A-Za-z0-9#+.]+|(?:\s+[A-Za-z0-9#+.]+)){0,3})", re.I),
    re.compile(r"\b(?:excluding|avoid|not)\s+([A-Za-z0-9#+.]+(?:\s+(?:or|and)\s+[A-Za-z0-9#+.]+|(?:\s+[A-Za-z0-9#+.]+)){0,3})", re.I),
    re.compile(r"\b(?:evaluated\s+but\s+did\s+not\s+adopt|interested\s+in\s+learning)\s+([A-Za-z0-9#+.]+(?:\s+(?:or|and)\s+[A-Za-z0-9#+.]+|(?:\s+[A-Za-z0-9#+.]+)){0,3})", re.I),
]


def _is_negated_skill_in_text(skill_norm: str, text: str) -> bool:
    for pat in _SKILL_NEGATION_PATTERNS:
        m = pat.search(text)
        if m:
            phrase = m.group(1)
            parts = [re.sub(r"^[^\w#+.]+|[^\w#.]+$", "", s).lower() for s in re.split(r"\b(?:or|and|,)\b", phrase) if s.strip()]
            for p in parts:
                if p and (p == skill_norm or p in skill_norm or skill_norm in p):
                    return True
    for clause in re.split(r"(?<!\d)[;.!?](?!\d)|,\s+(?=[A-Za-z\u0600-\u06ff])", text):
        normalized = _normalise(clause)
        if re.search(rf"\b(?:no|not|without|lacks?|lacking|never)\s+(?:\w+\s+){{0,6}}{re.escape(skill_norm)}(?!\w)", normalized):
            return True
        if re.search(rf"(?:لا|ليس|بدون|لم)\s+(?:\w+\s+){{0,6}}{re.escape(skill_norm)}(?!\w)", normalized):
            return True
    return False


# ── Structured Claims Extraction ──────────────────────────────────────────────

def _extract_structured_claims(
    text: str,
    draft_entries: list[ParsedEntry],
) -> list[tuple[str, str, int, ParsedEntry | None]]:
    claims: list[tuple[str, str, int, ParsedEntry | None]] = []
    skill_section = False
    experience_section = False

    entry_by_line: dict[int, ParsedEntry] = {}
    for entry in draft_entries:
        for lnum in entry.line_numbers:
            entry_by_line[lnum] = entry

    lines = text.splitlines()
    for idx, raw_line in enumerate(lines):
        number = idx + 1
        line = canonical_line(raw_line.strip())
        if not line:
            continue
        heading = _normalise(line.lstrip("#").strip(" :"))
        if heading in _SECTION_HEADINGS:
            skill_section = heading in _SKILL_HEADINGS
            experience_section = heading in _EXP_HEADINGS
            continue

        plain_line = line.replace("**", "").replace("*", "")
        enclosing_entry = entry_by_line.get(number)

        for match in re.finditer(r"(?:organization|company|employer|client)\s*:\s*([^|;\n]+)", plain_line, re.I):
            claims.append(("company", match.group(1).strip(), number, enclosing_entry))
        for match in re.finditer(r"(?:title|role|position)\s*:\s*([^|;\n]+)", plain_line, re.I):
            claims.append(("title", match.group(1).strip(), number, enclosing_entry))
        for match in re.finditer(r"(?:dates?|period)\s*:\s*([^|;\n]+)", plain_line, re.I):
            claims.append(("date", match.group(1).strip(), number, enclosing_entry))

        for match in _DATE_PATTERN.finditer(line):
            claims.append(("date", match.group(0).strip(), number, enclosing_entry))

        if _METRIC_PATTERN.search(line):
            claims.append(("metric", line, number, enclosing_entry))

        for pattern, category in ((_CREDENTIAL_PATTERN, "certification"), (_DEGREE_PATTERN, "degree")):
            for match in pattern.finditer(line):
                claims.append((category, match.group(0).strip(), number, enclosing_entry))

        if skill_section:
            candidate = line.split(":", 1)[-1].strip(" -•")
            for skill in re.split(r"[,،|;/]", candidate):
                s_clean = skill.strip()
                if len(_normalise(s_clean)) >= 2:
                    claims.append(("skill", s_clean, number, enclosing_entry))

        if line.isupper() and 3 <= len(line) <= 100 and heading not in _SECTION_HEADINGS:
            claims.append(("title", line, number, enclosing_entry))

        if (experience_section or enclosing_entry is not None) and (
            re.match(r"^[\-*•\d+\.]\s+", line)
            or re.search(
                r"\b(?:led|managed|built|developed|delivered|reduced|increased|improved|created|designed|"
                r"implemented|collaborated|supported|responsible|experience)\b",
                line,
                re.IGNORECASE,
            )
        ):
            claims.append(("experience", line, number, enclosing_entry))

    return _deduplicate_claims(claims)


def _deduplicate_claims(extracted: list[tuple[str, str, int, ParsedEntry | None]]) -> list[tuple[str, str, int, ParsedEntry | None]]:
    seen: set[tuple[str, str, int, str, str]] = set()
    unique: list[tuple[str, str, int, ParsedEntry | None]] = []
    for category, value, number, entry in extracted:
        org = entry.organization if entry else ""
        title = entry.title if entry else ""
        key = category, _normalise(value), number, _normalise(org), _normalise(title)
        if value and key not in seen:
            seen.add(key)
            unique.append((category, value, number, entry))
    return unique


def _uncovered_narrative_lines(
    text: str,
    extracted: list[tuple[str, str, int, ParsedEntry | None]],
    draft_entries: list[ParsedEntry],
) -> list[tuple[str, int, ParsedEntry | None]]:
    claims_by_line: dict[int, list[str]] = {}
    for category, value, line_number, entry in extracted:
        claims_by_line.setdefault(line_number, []).append(value)

    entry_by_line: dict[int, ParsedEntry] = {}
    for entry in draft_entries:
        for lnum in entry.line_numbers:
            entry_by_line[lnum] = entry

    narratives: list[tuple[str, int, ParsedEntry | None]] = []
    lines = text.splitlines()
    for idx, raw_line in enumerate(lines):
        number = idx + 1
        line = canonical_line(raw_line.strip())
        heading = _normalise(line.lstrip("#").strip(" :"))
        if heading in _SECTION_HEADINGS or not line or re.fullmatch(r"[|\s:-]+", line):
            continue

        enclosing_entry = entry_by_line.get(number)
        remainder = line.lstrip("#").strip()
        for value in sorted(claims_by_line.get(number, []), key=len, reverse=True):
            remainder = re.sub(re.escape(value), "", remainder, flags=re.IGNORECASE)
        remainder = re.sub(r"\b(?:organization|company|employer|client|period|dates?|title|role)\b\s*:?", "", remainder, flags=re.I)
        remainder = remainder.strip(" |:;-*•\t")
        if _normalise(remainder):
            narratives.append((remainder, number, enclosing_entry))
    return narratives


# ── Verification Core ─────────────────────────────────────────────────────────

def _best_source_line(value: str, source_lines: list[str]) -> str:
    tokens = set(_normalise(value).split())
    return max(source_lines, key=lambda line: len(tokens & set(_normalise(line).split())), default="")


def _verify_exact(value: str, source_lines: list[ProvenanceLine]) -> tuple[bool, ProvenanceLine | None, str]:
    target = _normalise(value)
    target_metrics = _extract_metrics(value)
    target_dir = _get_direction(value)
    for pline in source_lines:
        source_line = pline.text
        source = _normalise(source_line)
        negated = _is_negated_skill_in_text(target, source_line)
        if target and not negated and f" {target} " in f" {source} ":
            if target_metrics:
                source_dir = _get_direction(source_line)
                if (target_dir == "increase" and source_dir == "decrease") or (
                    target_dir == "decrease" and source_dir == "increase"
                ):
                    continue
                source_metrics = _extract_metrics(source_line)
                all_matched = True
                for tm in target_metrics:
                    if not any(_metrics_match(tm, sm) for sm in source_metrics):
                        all_matched = False
                        break
                if not all_matched:
                    continue
            return True, pline, source_line
    return False, None, _best_source_line(value, [p.text for p in source_lines])


def _verify_metric(value: str, source_lines: list[ProvenanceLine]) -> tuple[bool, ProvenanceLine | None, str]:
    target_metrics = _extract_metrics(value)
    target_dir = _get_direction(value)
    for pline in source_lines:
        source_line = pline.text
        source_dir = _get_direction(source_line)
        if (target_dir == "increase" and source_dir == "decrease") or (
            target_dir == "decrease" and source_dir == "increase"
        ):
            continue

        source_metrics = _extract_metrics(source_line)
        if target_metrics:
            all_matched = True
            for tm in target_metrics:
                if not any(_metrics_match(tm, sm) for sm in source_metrics):
                    all_matched = False
                    break
            if not all_matched:
                continue

        exact, _, _ = _verify_exact(value, [pline])
        if exact:
            return True, pline, source_line

    return False, None, _best_source_line(value, [p.text for p in source_lines])


def _extract_evidence_context(
    original_sources: str | list[SourceRecord],
) -> tuple[
    list[ParsedEntry],
    list[ProvenanceLine],
    set[str],
    set[str],
    set[str],
    dict[str, set[str]],
    set[str],
    str,
]:
    all_source_lines: list[ProvenanceLine] = []
    inferred_target_role = ""

    if isinstance(original_sources, str):
        for line_idx, raw in enumerate(original_sources.splitlines()):
            s_line = raw.strip()
            if s_line:
                all_source_lines.append(ProvenanceLine(text=s_line, record=None, line_offset=line_idx, line_number=line_idx + 1))
    elif isinstance(original_sources, list):
        for r in original_sources:
            validate_record_integrity(r)
            if r.source_role in ("preference", "jd"):
                lower_txt = r.text.lower()
                m_t = re.search(r"(?:target\s+(?:job\s+)?title|target\s+role)\s*:\s*([^\n,]+)", lower_txt)
                if m_t:
                    inferred_target_role = m_t.group(1).strip()
            if is_candidate_evidence(r):
                for line_idx, line in enumerate(r.text.splitlines()):
                    s_line = line.strip()
                    if s_line:
                        all_source_lines.append(ProvenanceLine(text=s_line, record=r, line_offset=line_idx, line_number=line_idx + 1))

    source_entries = _parse_experience_entries(all_source_lines)
    if not source_entries and all_source_lines:
        source_entries = [
            ParsedEntry(
                entry_id="source_entry_1",
                organization="",
                title="",
                dates="",
                lines=all_source_lines,
                line_numbers=[p.line_number for p in all_source_lines],
            )
        ]

    negated_skills: set[str] = set()
    affirmed_skills: set[str] = set()
    cred_statuses: dict[str, set[str]] = {}

    in_skills_section = False
    for pline in all_source_lines:
        text = pline.text
        norm_h = _normalise(text.lstrip("#").strip(" :"))
        if norm_h in _SECTION_HEADINGS:
            in_skills_section = norm_h in _SKILL_HEADINGS
            continue

        for pat in _SKILL_NEGATION_PATTERNS:
            for m in pat.finditer(text):
                phrase = m.group(1)
                for part in re.split(r"\b(?:or|and|,)\b", phrase):
                    c = re.sub(r"^[^\w#+.]+|[^\w#.]+$", "", part).lower()
                    if len(c) >= 2:
                        negated_skills.add(c)

        if in_skills_section:
            cand = text.split(":", 1)[-1].strip(" -•")
            for s in re.split(r"[,،|;/]", cand):
                s_norm = _normalise(s)
                if len(s_norm) >= 2 and not _is_negated_skill_in_text(s_norm, text):
                    affirmed_skills.add(s_norm)
        else:
            m_aff = re.search(r"\b(?:\d+\+?\s+years?(?:\s+of)?|proficient\s+in|expert\s+in|experience\s+with)\s+([A-Za-z0-9#+.]+(?:\s+[A-Za-z0-9#+.]+){0,2})", text, re.I)
            if m_aff:
                aff_norm = _normalise(m_aff.group(1))
                if aff_norm and not _is_negated_skill_in_text(aff_norm, text):
                    affirmed_skills.add(aff_norm)

        for m in _CREDENTIAL_PATTERN.finditer(text):
            raw_cred = m.group(0)
            clean_cred = re.sub(r"\s*\([^)]*\)", "", raw_cred)
            clean_cred = re.sub(r"\b(?:pending|expired|denied|uncertain|provisional|in[- ]progress|in[- ]training)\b", "", clean_cred, flags=re.I)
            cred_val = _normalise(clean_cred)
            if cred_val:
                stat = _get_credential_status_in_text(text)
                cred_statuses.setdefault(cred_val, set()).add(stat)

    conflicting_skills = negated_skills & affirmed_skills
    conflicting_credentials = {cred for cred, stats in cred_statuses.items() if len(stats) > 1}

    return (
        source_entries,
        all_source_lines,
        negated_skills,
        affirmed_skills,
        conflicting_skills,
        cred_statuses,
        conflicting_credentials,
        inferred_target_role,
    )


def _verify_single_claim(
    category: str,
    value: str,
    draft_entry: ParsedEntry | None,
    source_entries: list[ParsedEntry],
    all_source_lines: list[ProvenanceLine],
    negated_skills: set[str],
    conflicting_skills: set[str],
    cred_statuses: dict[str, set[str]],
    conflicting_credentials: set[str],
    target_role: str = "",
) -> Claim:
    norm_val = _normalise(value)

    # 1. Skill Verification (Finding 2)
    if category == "skill":
        for conf in conflicting_skills:
            if conf and (conf == norm_val or conf in norm_val or norm_val in conf):
                return Claim(
                    category=category,
                    value=value,
                    line_number=0,
                    verified=False,
                    source_match=_best_source_line(value, [p.text for p in all_source_lines]),
                    confidence=0.0,
                    is_suggestion=True,
                    reason=f"Conflicting evidence for skill '{value}' in candidate sources (both affirmed and negated); requires manual review",
                )
        for neg in negated_skills:
            if neg and (neg == norm_val or neg in norm_val or norm_val in neg):
                return Claim(
                    category=category,
                    value=value,
                    line_number=0,
                    verified=False,
                    source_match=_best_source_line(value, [p.text for p in all_source_lines]),
                    confidence=0.0,
                    is_suggestion=True,
                    reason=f"Skill '{value}' is explicitly negated in candidate source evidence",
                )

    # 2. Credential Status Verification (Finding 2)
    if category == "certification":
        for cred, stats in cred_statuses.items():
            if cred and (cred in norm_val or norm_val in cred):
                if cred in conflicting_credentials:
                    return Claim(
                        category=category,
                        value=value,
                        line_number=0,
                        verified=False,
                        source_match=_best_source_line(value, [p.text for p in all_source_lines]),
                        confidence=0.0,
                        is_suggestion=True,
                        reason=f"Conflicting evidence for credential '{value}' in candidate sources ({', '.join(sorted(stats))}); requires manual review",
                    )
                source_stat = next(iter(stats))
                if source_stat in ("pending", "expired", "denied", "uncertain"):
                    draft_claim_stat = _get_credential_status_in_text(value)
                    if draft_claim_stat != source_stat:
                        return Claim(
                            category=category,
                            value=value,
                            line_number=0,
                            verified=False,
                            source_match=_best_source_line(value, [p.text for p in all_source_lines]),
                            confidence=0.0,
                            is_suggestion=True,
                            reason=f"Credential '{value}' claimed as {draft_claim_stat}, but candidate source evidence indicates {source_stat} status",
                        )

    # 3. Claims within an identifiable Experience Entry (Finding 1)
    if draft_entry is not None:
        matched_source_entry, match_err = _match_source_entry(draft_entry, source_entries, all_source_lines)
        if matched_source_entry is None:
            return Claim(
                category=category,
                value=value,
                line_number=0,
                verified=False,
                source_match=_best_source_line(value, [p.text for p in all_source_lines]),
                confidence=0.0,
                is_suggestion=True,
                reason=match_err,
            )

        # Check company matching
        if category == "company":
            if _orgs_match(value, matched_source_entry.organization) or any(
                _orgs_match(value, pl.text) for pl in matched_source_entry.lines
            ):
                matched_pl = next((pl for pl in matched_source_entry.lines if _orgs_match(value, pl.text)), matched_source_entry.lines[0] if matched_source_entry.lines else None)
                rec = matched_pl.record if matched_pl else None
                loc_str = rec.location_at_line_offset(matched_pl.line_offset) if (rec and matched_pl) else ""
                return Claim(
                    category=category,
                    value=value,
                    line_number=0,
                    verified=True,
                    source_match=matched_source_entry.organization,
                    confidence=1.0,
                    source_record_id=rec.record_id if rec else "",
                    source_file=rec.source_file if rec else "",
                    source_location=loc_str,
                    is_suggestion=False,
                    is_machine_extracted=rec.is_machine_extracted if rec else False,
                )
            return Claim(
                category=category,
                value=value,
                line_number=0,
                verified=False,
                source_match=matched_source_entry.organization,
                confidence=0.0,
                is_suggestion=True,
                reason=f"Company '{value}' does not match evidenced company '{matched_source_entry.organization}'",
            )

        # Check title substitution
        if category == "title":
            is_match = False
            matched_pl = None
            if matched_source_entry.title and _titles_match(value, matched_source_entry.title):
                is_match = True
                matched_pl = matched_source_entry.lines[0] if matched_source_entry.lines else None
            elif not matched_source_entry.title:
                matched_pl = next(
                    (pl for pl in matched_source_entry.lines if not pl.text.strip().startswith(("-", "*", "•")) and _titles_match(value, pl.text)),
                    None,
                )
                if matched_pl:
                    is_match = True

            if is_match:
                pl = matched_pl or (matched_source_entry.lines[0] if matched_source_entry.lines else None)
                rec = pl.record if pl else None
                loc_str = rec.location_at_line_offset(pl.line_offset) if (rec and pl) else ""
                return Claim(
                    category=category,
                    value=value,
                    line_number=0,
                    verified=True,
                    source_match=matched_source_entry.title or (pl.text if pl else ""),
                    confidence=1.0,
                    source_record_id=rec.record_id if rec else "",
                    source_file=rec.source_file if rec else "",
                    source_location=loc_str,
                    is_suggestion=False,
                    is_machine_extracted=rec.is_machine_extracted if rec else False,
                )
            norm_target = _normalise(target_role) if target_role else ""
            if norm_target and (_normalise(value) == norm_target or norm_target in _normalise(value)):
                return Claim(
                    category=category,
                    value=value,
                    line_number=0,
                    verified=False,
                    source_match=matched_source_entry.title,
                    confidence=0.0,
                    is_suggestion=True,
                    reason=f"Historical title at '{draft_entry.organization}' replaced with target role '{value}' without source evidence",
                )
            return Claim(
                category=category,
                value=value,
                line_number=0,
                verified=False,
                source_match=matched_source_entry.title,
                confidence=0.0,
                is_suggestion=True,
                reason=f"Historical title '{value}' at '{draft_entry.organization}' does not match source evidence '{matched_source_entry.title}'",
            )

        # Check date substitution
        if category == "date":
            matched_pl = next((pl for pl in matched_source_entry.lines if _dates_match(value, pl.text)), None)
            if matched_pl or _dates_match(value, matched_source_entry.dates):
                pl = matched_pl or (matched_source_entry.lines[0] if matched_source_entry.lines else None)
                rec = pl.record if pl else None
                loc_str = rec.location_at_line_offset(pl.line_offset) if (rec and pl) else ""
                return Claim(
                    category=category,
                    value=value,
                    line_number=0,
                    verified=True,
                    source_match=matched_source_entry.dates or (pl.text if pl else ""),
                    confidence=1.0,
                    source_record_id=rec.record_id if rec else "",
                    source_file=rec.source_file if rec else "",
                    source_location=loc_str,
                    is_suggestion=False,
                    is_machine_extracted=rec.is_machine_extracted if rec else False,
                )
            return Claim(
                category=category,
                value=value,
                line_number=0,
                verified=False,
                source_match=matched_source_entry.dates,
                confidence=0.0,
                is_suggestion=True,
                reason=f"Dates '{value}' do not match source evidence '{matched_source_entry.dates}' for role '{matched_source_entry.title}' at '{draft_entry.organization}'",
            )

        # Check metrics and experience narrative lines bound strictly to target_source_entry
        verified, matched_pline, source_match = (
            _verify_metric(value, matched_source_entry.lines)
            if category == "metric"
            else _verify_exact(value, matched_source_entry.lines)
        )
        if verified:
            rec = matched_pline.record if matched_pline else None
            loc_str = rec.location_at_line_offset(matched_pline.line_offset) if (rec and matched_pline) else ""
            return Claim(
                category=category,
                value=value,
                line_number=0,
                verified=True,
                source_match=source_match,
                confidence=1.0,
                source_record_id=rec.record_id if rec else "",
                source_file=rec.source_file if rec else "",
                source_location=loc_str,
                is_suggestion=False,
                is_machine_extracted=rec.is_machine_extracted if rec else False,
            )

        # Fact was not in target entry: check cross-role / cross-employer movement!
        for other_entry in source_entries:
            if other_entry.entry_id != matched_source_entry.entry_id:
                o_ver, _, o_match = (
                    _verify_metric(value, other_entry.lines)
                    if category == "metric"
                    else _verify_exact(value, other_entry.lines)
                )
                if o_ver:
                    if _orgs_match(other_entry.organization, matched_source_entry.organization):
                        return Claim(
                            category=category,
                            value=value,
                            line_number=0,
                            verified=False,
                            source_match=o_match,
                            confidence=0.0,
                            is_suggestion=True,
                            reason=f"Cross-role conflict: claim grounded in '{other_entry.title}' at '{other_entry.organization}', not '{draft_entry.title}' (cross-role fact movement within employer is forbidden)",
                        )
                    else:
                        return Claim(
                            category=category,
                            value=value,
                            line_number=0,
                            verified=False,
                            source_match=o_match,
                            confidence=0.0,
                            is_suggestion=True,
                            reason=f"Cross-role conflict: claim grounded in '{other_entry.organization}', not '{draft_entry.organization}' (cross-employer fact movement is forbidden)",
                        )

        return Claim(
            category=category,
            value=value,
            line_number=0,
            verified=False,
            source_match=source_match,
            confidence=0.0,
            is_suggestion=True,
            reason=f"Claim lacks matching candidate source evidence under '{draft_entry.organization}'",
        )

    # 4. General Verification (outside experience sections: education, certifications, summaries)
    if category == "company":
        for pline in all_source_lines:
            if _orgs_match(value, pline.text):
                rec = pline.record
                loc_str = rec.location_at_line_offset(pline.line_offset) if rec else ""
                return Claim(
                    category=category,
                    value=value,
                    line_number=0,
                    verified=True,
                    source_match=pline.text,
                    confidence=1.0,
                    source_record_id=rec.record_id if rec else "",
                    source_file=rec.source_file if rec else "",
                    source_location=loc_str,
                    is_suggestion=False,
                    is_machine_extracted=rec.is_machine_extracted if rec else False,
                )

    if category == "title":
        # Check title equivalence against evidenced titles only (Finding 1)
        # Never match narrative bullet points or substrings
        for se in source_entries:
            if se.title and _titles_match(value, se.title):
                pl = se.lines[0] if se.lines else None
                rec = pl.record if pl else None
                loc_str = rec.location_at_line_offset(pl.line_offset) if (rec and pl) else ""
                return Claim(
                    category=category,
                    value=value,
                    line_number=0,
                    verified=True,
                    source_match=se.title,
                    confidence=1.0,
                    source_record_id=rec.record_id if rec else "",
                    source_file=rec.source_file if rec else "",
                    source_location=loc_str,
                    is_suggestion=False,
                    is_machine_extracted=rec.is_machine_extracted if rec else False,
                )
        for pl in all_source_lines:
            txt = pl.text.strip()
            if not txt.startswith(("-", "*", "•")) and _titles_match(value, txt):
                rec = pl.record
                loc_str = rec.location_at_line_offset(pl.line_offset) if rec else ""
                return Claim(
                    category=category,
                    value=value,
                    line_number=0,
                    verified=True,
                    source_match=txt,
                    confidence=1.0,
                    source_record_id=rec.record_id if rec else "",
                    source_file=rec.source_file if rec else "",
                    source_location=loc_str,
                    is_suggestion=False,
                    is_machine_extracted=rec.is_machine_extracted if rec else False,
                )
        return Claim(
            category=category,
            value=value,
            line_number=0,
            verified=False,
            source_match=_best_source_line(value, [p.text for p in all_source_lines]),
            confidence=0.0,
            is_suggestion=True,
            reason=f"Title '{value}' is not evidenced in candidate source materials",
        )

    verified, matched_pline, source_match = (
        _verify_metric(value, all_source_lines) if category == "metric" else _verify_exact(value, all_source_lines)
    )
    if verified:
        rec = matched_pline.record if matched_pline else None
        loc_str = rec.location_at_line_offset(matched_pline.line_offset) if (rec and matched_pline) else ""
        return Claim(
            category=category,
            value=value,
            line_number=0,
            verified=True,
            source_match=source_match,
            confidence=1.0,
            source_record_id=rec.record_id if rec else "",
            source_file=rec.source_file if rec else "",
            source_location=loc_str,
            is_suggestion=False,
            is_machine_extracted=rec.is_machine_extracted if rec else False,
        )
    return Claim(
        category=category,
        value=value,
        line_number=0,
        verified=False,
        source_match=source_match,
        confidence=0.0,
        is_suggestion=True,
        reason="Claim lacks matching candidate source evidence",
    )


def verify_cv(
    rewritten_cv: str,
    original_sources: str | list[SourceRecord],
    strict: bool = True,
    draft_revision: str = "",
    source_revision: str = "",
    target_role: str = "",
    exclusions: list[str] | str | None = None,
) -> VerificationReport:
    """Require each extracted fact to have a matching candidate evidence source line.

    Deterministic lexical verification bound to discrete experience entries.
    Ambiguous prose and unsupported claims remain blocked for a human reviewer.
    Non-candidate records (JD, preference, research) never establish factual verification.
    """
    (
        source_entries,
        all_prov_lines,
        neg_skills,
        aff_skills,
        conf_skills,
        cred_stats,
        conf_creds,
        inferred_target,
    ) = _extract_evidence_context(original_sources)

    effective_target_role = target_role or inferred_target
    if not effective_target_role:
        lines = [l.strip() for l in rewritten_cv.splitlines() if l.strip()]
        for line in lines[:5]:
            if line.isupper() and 4 <= len(line) <= 60 and _normalise(line) not in _SECTION_HEADINGS:
                effective_target_role = line
                break

    if not source_revision:
        if isinstance(original_sources, str):
            source_revision = compute_content_hash(original_sources)[:16]
        elif isinstance(original_sources, list):
            candidate_records = [r for r in original_sources if is_candidate_evidence(r)]
            source_revision = compute_source_revision(candidate_records)

    if not draft_revision:
        draft_revision = compute_draft_revision(rewritten_cv)

    draft_prov_lines = [
        ProvenanceLine(text=line, line_offset=idx, line_number=idx + 1)
        for idx, line in enumerate(rewritten_cv.splitlines())
    ]
    draft_entries = _parse_experience_entries(draft_prov_lines)

    claims: list[Claim] = []

    # 1. Actionable Exclusions Gate (Finding 4 & 6)
    actionable_targets, ambiguous_constraints = parse_actionable_exclusions(exclusions)
    for target in actionable_targets:
        t_clean = target.strip()
        if not t_clean:
            continue
        pat = build_exclusion_regex(t_clean)
        for idx, line in enumerate(rewritten_cv.splitlines()):
            if pat.search(line):
                claims.append(
                    Claim(
                        category="exclusion",
                        value=t_clean,
                        line_number=idx + 1,
                        verified=False,
                        confidence=0.0,
                        is_suggestion=True,
                        reason=f"Candidate-excluded employer/topic '{t_clean}' found in output",
                    )
                )
                break

    # 2. Structured Claims
    extracted = _extract_structured_claims(rewritten_cv, draft_entries)
    for category, value, line_number, enclosing_entry in extracted:
        checked = _verify_single_claim(
            category=category,
            value=value,
            draft_entry=enclosing_entry,
            source_entries=source_entries,
            all_source_lines=all_prov_lines,
            negated_skills=neg_skills,
            conflicting_skills=conf_skills,
            cred_statuses=cred_stats,
            conflicting_credentials=conf_creds,
            target_role=effective_target_role,
        )
        checked.line_number = line_number
        if enclosing_entry:
            checked.claim_context = {"organization": enclosing_entry.organization, "title": enclosing_entry.title, "dates": enclosing_entry.dates}
        claims.append(checked)

    # 3. Narrative remainder lines
    for value, line_number, enclosing_entry in _uncovered_narrative_lines(rewritten_cv, extracted, draft_entries):
        checked = _verify_single_claim(
            category="narrative",
            value=value,
            draft_entry=enclosing_entry,
            source_entries=source_entries,
            all_source_lines=all_prov_lines,
            negated_skills=neg_skills,
            conflicting_skills=conf_skills,
            cred_statuses=cred_stats,
            conflicting_credentials=conf_creds,
            target_role=effective_target_role,
        )
        checked.line_number = line_number
        if enclosing_entry:
            checked.claim_context = {"organization": enclosing_entry.organization, "title": enclosing_entry.title, "dates": enclosing_entry.dates}
        claims.append(checked)

    coverage_ok = bool(claims)
    coverage_message = "" if coverage_ok else (
        "No factual claims were extracted from the rewritten CV even though the source contains factual evidence. "
        "Review the CV manually; the verifier cannot establish coverage."
    )
    if not coverage_ok:
        claims.append(Claim("coverage", "Factual-claim extraction coverage", 0, False, is_suggestion=True, reason="Zero claims extracted"))

    warnings: list[Claim] = []
    for ambig in ambiguous_constraints:
        warnings.append(
            Claim(
                category="exclusion_ambiguity",
                value=ambig,
                line_number=0,
                verified=False,
                confidence=0.0,
                is_suggestion=True,
                reason=f"Unresolved free-form exclusion constraint '{ambig}' requires manual review",
            )
        )

    unverified = [claim for claim in claims if not claim.verified]
    return VerificationReport(
        claims=claims,
        hallucinations=unverified,
        warnings=warnings,
        passed=not strict or (coverage_ok and not unverified),
        coverage_ok=coverage_ok,
        coverage_message=coverage_message,
        draft_revision=draft_revision,
        source_revision=source_revision,
    )


def generate_verification_report_md(report: VerificationReport) -> str:
    """Return a downloadable audit that states the deterministic verifier's limits and provenance."""
    lines = [
        "# CV Fact-Check Verification Report", "",
        f"**Total claims checked:** {len(report.claims)}",
        f"**Verified:** {sum(claim.verified for claim in report.claims)}",
        f"**Manual review required:** {len(report.hallucinations)}",
        f"**Extraction coverage:** {'sufficient' if report.coverage_ok else 'insufficient'}",
        f"**Result:** {'PASSED' if report.passed else 'BLOCKED FOR MANUAL REVIEW'}",
    ]
    if report.draft_revision:
        lines.append(f"**Draft revision:** `{report.draft_revision}`")
    if report.source_revision:
        lines.append(f"**Source revision:** `{report.source_revision}`")
    lines.extend([
        "",
        "This deterministic check requires a matching client-provided source line for each extracted fact. "
        "It cannot prove real-world truth, interpret ambiguous wording, or detect facts the extractor cannot recognize.",
        "Candidate evidence is strictly isolated from job descriptions, preferences, and research context.",
        "",
    ])
    if report.coverage_message:
        lines.extend([f"**Coverage note:** {report.coverage_message}", ""])

    verified_claims = [c for c in report.claims if c.verified]
    if verified_claims:
        lines.extend([
            "## Verified claims", "",
            "| Category | Claim | CV line | Source file | Location | Source evidence |",
            "|---|---|---:|---|---|---|",
        ])
        for c in verified_claims:
            loc = c.source_location or "-"
            s_file = c.source_file or "-"
            match = c.source_match.replace("|", "\\|") if c.source_match else "-"
            lines.append(f"| {c.category} | {c.value} | {c.line_number or '-'} | {s_file} | {loc} | {match} |")
        lines.append("")

    if report.hallucinations:
        lines.extend([
            "## Claims requiring manual review (unverified suggestions)", "",
            "The following claims could not be verified against candidate evidence. "
            "Closest source matches are suggestions for review only and do not establish factual proof.", "",
            "| Category | Claim | CV line | Reason | Suggestion (closest source line) |",
            "|---|---|---:|---|---|",
        ])
        for claim in report.hallucinations:
            match = claim.source_match.replace("|", "\\|") if claim.source_match else "none"
            reason = claim.reason.replace("|", "\\|") if getattr(claim, "reason", "") else "Unverified claim"
            lines.append(f"| {claim.category} | {claim.value} | {claim.line_number or '-'} | {reason} | {match} |")
        lines.append("")
    return "\n".join(lines)
