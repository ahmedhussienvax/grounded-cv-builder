"""
cv_engine/ats.py
-----------------
Phase 2 -- ATS keyword extraction & CV scoring.
No LLM needed -- pure text analysis, fast and free.

Hardened:
  - Word-boundary matching (no more "api" matching "capital")
  - Synonym expansion (K8s = Kubernetes, ML = Machine Learning, etc.)
  - Short-keyword protection (< 4 chars require exact word match)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


# -- Curated skill taxonomy ------------------------------------------------
# Extend these lists freely. Matching is case-insensitive.
HARD_SKILLS: list[str] = [
    # Cloud & DevOps
    "aws", "azure", "gcp", "docker", "kubernetes", "terraform", "ci/cd",
    "github actions", "jenkins", "ansible", "linux", "bash",
    # Data & AI
    "python", "sql", "postgresql", "mysql", "mongodb", "redis",
    "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch",
    "llm", "gpt", "langchain", "rag", "vector database", "embeddings",
    "machine learning", "deep learning", "nlp", "computer vision",
    # Automation & workflow
    "n8n", "zapier", "power automate", "airflow",
    "rest api", "graphql", "webhook", "integration",
    # Compliance & GRC
    "iso 27001", "iso 9001", "gdpr", "hipaa", "sox", "pci dss",
    "nist", "risk assessment", "audit", "compliance", "grc",
    "regulatory", "policy", "incident response",
    "business continuity", "disaster recovery",
    # Product & Project
    "agile", "scrum", "kanban", "jira", "confluence", "product roadmap",
    "stakeholder management", "requirements gathering",
    # Health / public health
    "surveillance", "vaccination", "cold chain",
    "immunization", "epidemiology", "public health", "digital health",
    "ehr", "emr", "fhir", "hl7",
    # General engineering
    "javascript", "typescript", "react", "node.js", "html", "css",
    "git", "microservices", "architecture",
]

SOFT_SKILLS: list[str] = [
    "leadership", "team management", "cross-functional", "stakeholder",
    "communication", "analytical", "problem-solving", "strategic",
    "mentoring", "coaching", "negotiation", "presentation",
    "detail-oriented", "self-starter", "collaborative",
]

CERT_KEYWORDS: list[str] = [
    "pmp", "prince2", "cissp", "cism", "cisa", "comptia", "aws certified",
    "google cloud certified", "azure certified", "six sigma", "lean",
    "scrum master", "csm", "safe", "togaf", "itil",
]


# -- Synonym map -----------------------------------------------------------
# key = canonical term, value = list of equivalent aliases.
# Matching ANY alias counts as matching the canonical term.
SYNONYMS: dict[str, list[str]] = {
    "kubernetes":          ["k8s", "kube"],
    "machine learning":    ["ml", "m.l."],
    "artificial intelligence": ["ai", "a.i."],
    "deep learning":       ["dl"],
    "natural language processing": ["nlp"],
    "javascript":          ["js"],
    "typescript":          ["ts"],
    "ci/cd":               ["continuous integration", "continuous deployment",
                            "continuous delivery", "cicd"],
    "docker":              ["containerization", "containerisation", "containers"],
    "rest api":            ["restful api", "restful", "rest apis"],
    "postgresql":          ["postgres"],
    "mongodb":             ["mongo"],
    "node.js":             ["nodejs", "node"],
    "react":               ["reactjs", "react.js"],
    "gcp":                 ["google cloud", "google cloud platform"],
    "aws":                 ["amazon web services"],
    "azure":               ["microsoft azure"],
    "disaster recovery":   ["dr"],
    "business continuity": ["bcp", "bc"],
    "key performance indicator": ["kpi", "kpis"],
    "objectives and key results": ["okr", "okrs"],
    "python":              ["py"],
    "scikit-learn":        ["sklearn"],
    "large language model": ["llm", "llms"],
    "retrieval augmented generation": ["rag"],
    "electronic health record": ["ehr"],
    "electronic medical record": ["emr"],
    "information technology infrastructure library": ["itil"],
    "six sigma":           ["6 sigma", "sixsigma"],
    "project management professional": ["pmp"],
    "scrum master":        ["csm"],
    "epidemiology":        ["epi"],
}


def _build_expanded_vocab() -> dict[str, list[str]]:
    """Build a lookup: canonical_term -> [canonical, alias1, alias2, ...]"""
    expanded: dict[str, list[str]] = {}
    all_skills = HARD_SKILLS + SOFT_SKILLS + CERT_KEYWORDS
    for skill in all_skills:
        aliases = [skill]
        if skill in SYNONYMS:
            aliases.extend(SYNONYMS[skill])
        expanded[skill] = aliases
    return expanded


HARD_SKILLS.extend([
    "bookkeeping", "accounts payable", "accounts receivable", "bank reconciliation",
    "financial reporting", "payroll", "budgeting", "quickbooks", "excel",
    "scheduling", "records management", "data entry", "customer service",
    "patient care", "infection control", "first aid", "medication administration",
    "electrical installation", "plumbing", "welding", "carpentry", "hvac",
    "المحاسبة", "إدارة المشاريع", "خدمة العملاء", "رعاية المرضى", "تحليل البيانات",
])
SYNONYMS.update({
    "excel": ["microsoft excel"],
    "scaled agile framework": ["SAFe"],
    "patient care": ["رعاية المرضى"],
    "customer service": ["خدمة العملاء"],
})
_ALIAS_CANONICAL = {alias.lower(): term for term, aliases in SYNONYMS.items() for alias in aliases}
_AMBIGUOUS_ALIASES = {"py", "bc", "dr", "epi", "node", "dl"}


def canonical_keyword(keyword: str) -> str:
    return _ALIAS_CANONICAL.get(keyword.lower(), keyword.lower())


EXPANDED_VOCAB = {
    term: [term, *SYNONYMS.get(term, [])]
    for term in dict.fromkeys(canonical_keyword(term) for term in HARD_SKILLS + SOFT_SKILLS + CERT_KEYWORDS + list(SYNONYMS))
    if term != "safe"
}


class JDKeywords(list):
    def __init__(self, requirements: list[dict]):
        super().__init__(entry["term"] for entry in requirements)
        self.requirements = requirements


@dataclass
class ATSReport:
    jd_keywords:      list[str] = field(default_factory=list)
    cv_matched:       list[str] = field(default_factory=list)
    missing:          list[str] = field(default_factory=list)
    match_score_pct:  float     = 0.0
    top_jd_terms:     list[tuple[str, int]] = field(default_factory=list)
    explanations: list[dict] = field(default_factory=list)

    @property
    def sufficient_terms(self) -> bool:
        return bool(self.jd_keywords)

    def to_dict(self) -> dict:
        return {
            "status": "available" if self.sufficient_terms else "insufficient_terms",
            "score_pct": self.match_score_pct if self.sufficient_terms else None,
            "denominator": len(self.jd_keywords),
            "weighting": "Each canonical concept counts once; all terms have equal weight.",
            "terms": self.explanations,
        }

    def __str__(self) -> str:
        lines = [
            f"JD keyword coverage: {self.match_score_pct:.1f}%" if self.sufficient_terms else "JD keyword coverage: insufficient recognized terms",
            f"Matched keywords ({len(self.cv_matched)}): {', '.join(self.cv_matched[:15])}{'...' if len(self.cv_matched) > 15 else ''}",
            f"Not evidenced in this CV ({len(self.missing)}): {', '.join(self.missing)}",
            "",
            "Top JD terms by frequency:",
        ]
        for term, count in self.top_jd_terms[:10]:
            lines.append(f"  {term:30s} x{count}")
        return "\n".join(lines)


# -- Internal helpers ------------------------------------------------------

def _normalise(text: str) -> str:
    return text.lower()


def _word_boundary_match(keyword: str, text: str) -> bool:
    """
    Match a keyword in text using word boundaries.
    Handles multi-word phrases and special characters (/, ., +, #).
    """
    # Escape regex special chars in the keyword, but keep it readable
    escaped = re.escape(keyword)
    # For multi-word phrases, allow flexible whitespace
    escaped = re.sub(r'\\ ', r'\\s+', escaped)
    pattern = rf'(?<!\w){escaped}(?!\w)'
    return bool(re.search(pattern, text, re.IGNORECASE))


def _keyword_in_text(keyword: str, text_lower: str) -> bool:
    """
    Check if a keyword (or any of its synonyms) appears in text.
    Uses word-boundary matching to prevent false positives.
    """
    return _keyword_evidence(canonical_keyword(keyword), text_lower)[0] == "matched"


def _extract_known_keywords(text: str, vocabulary: list[str]) -> list[str]:
    """Return vocabulary terms that appear in text (word-boundary, synonym-aware)."""
    norm = _normalise(text)
    return [kw for kw in vocabulary if _keyword_in_text(kw, norm)]


def _keyword_evidence(term: str, text: str) -> tuple[str, str, str]:
    negative = ("not_evidenced", "", "")
    for sentence in re.split(r"[\n;!?]|\.(?:\s|$)|\bbut\b", text):
        for alias in EXPANDED_VOCAB.get(term, [term]):
            if alias.lower() in _AMBIGUOUS_ALIASES:
                continue
            if alias == "SAFe" and not re.search(r"\bSAFe\b", sentence):
                continue
            match = re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", sentence, re.I)
            if not match:
                continue
            prefix = sentence[:match.start()]
            suffix = sentence[match.end():]
            negated = re.search(r"\b(?:no|not|without|lack\w*|never)\b[^,]*$|(?:لا|لم|ليس|بدون)[^،]*$", prefix, re.I)
            negated = negated or re.match(r"\s+(?:is\s+)?not\s+(?:required|needed|known)", suffix, re.I)
            if negated:
                negative = ("negated", match.group(), sentence.strip())
            else:
                return "matched", match.group(), sentence.strip()
    return negative


def extract_requirements(jd_text: str) -> list[dict]:
    requirements = []
    for term in EXPANDED_VOCAB:
        status, alias, span = _keyword_evidence(term, jd_text)
        if status != "matched":
            continue
        preferred = re.search(r"preferred|desirable|nice.to.have|يفضل", span, re.I)
        required = re.search(r"required|must|essential|مطلوب|يجب", span, re.I)
        requirements.append({
            "term": term, "jd_span": span, "jd_alias": alias,
            "importance": "preferred" if preferred else "required" if required else "unspecified",
        })
    return requirements


# -- Public API ------------------------------------------------------------

def extract_jd_keywords(jd_text: str) -> list[str]:
    """
    Extract all skill-relevant keywords from the job description.
    Combines curated vocabulary matching + frequency-based ngram extraction.
    """
    return JDKeywords(extract_requirements(jd_text))


def score_cv_against_jd(cv_text: str, jd_keywords: list[str]) -> ATSReport:
    """
    Score the CV against JD keywords. Returns an ATSReport with the
    matched keywords, missing keywords, and an overall score.
    Uses word-boundary matching and synonym expansion.
    """
    keywords = list(dict.fromkeys(canonical_keyword(keyword) for keyword in jd_keywords))
    requirement_map = {entry["term"]: entry for entry in getattr(jd_keywords, "requirements", [])}
    explanations = []
    for keyword in keywords:
        status, alias, excerpt = _keyword_evidence(keyword, cv_text)
        explanations.append({
            **requirement_map.get(keyword, {"term": keyword, "jd_span": keyword, "importance": "unspecified"}),
            "status": status, "cv_alias": alias, "cv_excerpt": excerpt,
            "gap_kind": "confirmed_missing" if status == "negated" else "not_evidenced" if status != "matched" else "evidenced",
        })
    matched = [entry["term"] for entry in explanations if entry["status"] == "matched"]
    missing = [keyword for keyword in keywords if keyword not in matched]
    score = len(matched) / len(keywords) * 100 if keywords else 0.0

    return ATSReport(
        jd_keywords=keywords,
        cv_matched=matched,
        missing=missing,
        match_score_pct=round(score, 1),
        explanations=explanations,
    )
