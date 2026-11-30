import csv
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.agent import SKILLS, context_similarity, extract_skills


DATA_DIR = Path(__file__).resolve().parent / "data"
TRAINING_DATA = DATA_DIR / "role_training.csv"
JOB_CATALOG = DATA_DIR / "job_catalog.json"

ROLE_LABELS = {
    "ai_ml": "AI / Machine Learning",
    "data_analytics": "Data Analytics",
    "backend": "Backend Engineering",
    "frontend": "Frontend Engineering",
    "data_engineering": "Data Engineering",
}

DEGREE_PATTERN = re.compile(
    r"\b(?:B\.?\s?Tech|M\.?\s?Tech|B\.?\s?E\.?|M\.?\s?E\.?|"
    r"B\.?\s?Sc\.?|M\.?\s?Sc\.?|B\.?\s?CA|M\.?\s?CA|"
    r"Bachelor(?:'s)?|Master(?:'s)?|Ph\.?D\.?)\b",
    re.IGNORECASE,
)
EMAIL_PATTERN = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
PHONE_PATTERN = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{8,}\d)(?!\w)")
YEAR_PATTERN = re.compile(r"\b(?:19|20)\d{2}\b")
URL_PATTERN = re.compile(r"(?:https?://)?(?:www\.)?(?:linkedin\.com|github\.com)/[^\s,;]+", re.I)


def parse_resume(text: str) -> dict[str, Any]:
    lines = [line.strip(" \t•*-") for line in text.splitlines() if line.strip()]
    email = EMAIL_PATTERN.search(text)
    phone = PHONE_PATTERN.search(text)
    links = list(dict.fromkeys(match.group(0).rstrip(".,)") for match in URL_PATTERN.finditer(text)))
    skills = extract_skills(text)
    education = []
    for line in lines:
        degree_match = DEGREE_PATTERN.search(line)
        if degree_match:
            years = [int(year) for year in YEAR_PATTERN.findall(line)]
            education.append(
                {
                    "degree": degree_match.group(0).replace(" ", ""),
                    "graduation_year": max(years) if years else None,
                }
            )
    graduation_years = [
        item["graduation_year"] for item in education if item["graduation_year"] is not None
    ]
    sections = _extract_sections(lines)
    experience_years = [
        float(match.group(1))
        for match in re.finditer(r"\b(\d+(?:\.\d+)?)\+?\s+years?\s+(?:of\s+)?(?:professional\s+)?experience\b", text, re.I)
    ]
    return {
        "name": lines[0][:100] if lines and len(lines[0]) <= 100 else None,
        "email": email.group(0) if email else None,
        "phone": phone.group(0).strip() if phone else None,
        "links": links,
        "education": education[:8],
        "graduation_year": max(graduation_years) if graduation_years else None,
        "experience_years": max(experience_years) if experience_years else None,
        "skills": skills,
        "projects": sections.get("projects", [])[:8],
        "experience": sections.get("experience", [])[:8],
        "section_names": sorted(sections),
        "signals": {
            "has_contact": bool(email or phone),
            "has_education": bool(education),
            "has_projects": bool(sections.get("projects")),
            "has_experience": bool(sections.get("experience")),
            "has_online_portfolio": bool(links),
        },
    }


def _extract_sections(lines: list[str]) -> dict[str, list[str]]:
    aliases = {
        "experience": {"experience", "work experience", "professional experience", "employment"},
        "projects": {"projects", "academic projects", "personal projects", "selected projects"},
    }
    active: str | None = None
    sections: dict[str, list[str]] = {}
    for line in lines:
        heading = re.sub(r"[^a-z ]", "", line.lower()).strip()
        if heading in {"education", "skills", "certifications", "summary", "profile", "objective"}:
            active = None
            continue
        matching_section = next((name for name, names in aliases.items() if heading in names), None)
        if matching_section:
            active = matching_section
            sections.setdefault(active, [])
            continue
        if active and not DEGREE_PATTERN.search(line):
            sections[active].append(line[:240])
    return sections


@lru_cache(maxsize=1)
def load_role_model() -> Pipeline:
    examples: list[str] = []
    labels: list[str] = []
    with TRAINING_DATA.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            examples.append(row["text"])
            labels.append(row["role_family"])
    if not examples or len(set(labels)) < 2:
        raise RuntimeError("The role-classifier training dataset needs examples for multiple roles.")
    return build_role_model(examples, labels)


def build_role_model(examples: list[str], labels: list[str]) -> Pipeline:
    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    stop_words="english",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=1,
                ),
            ),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )
    model.fit(examples, labels)
    return model


def _load_jobs() -> list[dict[str, Any]]:
    with JOB_CATALOG.open(encoding="utf-8") as file:
        return json.load(file)


def recommend_jobs(
    resume_text: str,
    resume_profile: dict[str, Any] | None = None,
    *,
    limit: int = 5,
) -> dict[str, Any]:
    profile = resume_profile or parse_resume(resume_text)
    skills = set(profile["skills"])
    model = load_role_model()
    probabilities = model.predict_proba([resume_text])[0]
    classifier = model.named_steps["classifier"]
    role_probabilities = {
        role: float(probability)
        for role, probability in zip(classifier.classes_, probabilities, strict=True)
    }
    catalog = _load_jobs()
    ranked = []
    excluded = []
    for job in catalog:
        reasons = []
        grad_year = profile.get("graduation_year")
        if grad_year is not None:
            minimum = job.get("graduation_year_min")
            maximum = job.get("graduation_year_max")
            if minimum is not None and grad_year < minimum:
                reasons.append(f"Graduation year {grad_year} is earlier than the eligible range.")
            if maximum is not None and grad_year > maximum:
                reasons.append(f"Graduation year {grad_year} is later than the eligible range.")
        years = profile.get("experience_years")
        maximum_experience = job.get("max_experience_years")
        if years is not None and maximum_experience is not None and years > maximum_experience:
            reasons.append(f"{years:g} years of experience exceeds the role's {maximum_experience:g}-year limit.")
        if reasons:
            excluded.append({"job_id": job["id"], "reasons": reasons})
            continue

        required = job["required_skills"]
        matched = [skill for skill in required if skill in skills]
        coverage = len(matched) / len(required) if required else 0
        role_probability = role_probabilities.get(job["role_family"], 0)
        similarity = context_similarity(resume_text, job["description"]) / 100
        score = 100 * (0.50 * role_probability + 0.35 * coverage + 0.15 * similarity)
        why = []
        if matched:
            why.append(f"Your resume mentions {', '.join(matched[:3])}.")
        why.append(
            f"The role classifier assigns a {role_probability:.0%} score to {ROLE_LABELS[job['role_family']]}."
        )
        if len(matched) < len(required):
            missing = [skill for skill in required if skill not in skills]
            why.append(f"Build evidence for {', '.join(missing[:3])}.")
        ranked.append(
            {
                **job,
                "match_score": round(score),
                "skill_coverage": round(coverage * 100),
                "role_model_score": round(role_probability * 100),
                "context_similarity": round(similarity * 100),
                "matched_skills": matched,
                "missing_skills": [skill for skill in required if skill not in skills],
                "explanation": why,
            }
        )
    ranked.sort(key=lambda job: (-job["match_score"], job["id"]))
    probabilities_by_name = {
        ROLE_LABELS[role]: round(probability * 100)
        for role, probability in sorted(role_probabilities.items(), key=lambda item: -item[1])
    }
    return {
        "recommendations": ranked[: max(1, min(limit, 10))],
        "excluded_jobs": excluded,
        "role_scores": probabilities_by_name,
        "model": "TF-IDF + LogisticRegression",
        "ranking_method": "50% role-classifier score + 35% skill coverage + 15% TF-IDF context similarity",
        "catalog_notice": "Illustrative, curated demo opportunities — not live job postings.",
        "catalog_size": len(catalog),
    }
