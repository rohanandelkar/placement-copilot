import re
from datetime import datetime, timezone
from uuid import uuid4

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.providers import InsightProvider


SKILLS: dict[str, tuple[str, ...]] = {
    "Python": ("python",),
    "SQL": ("sql", "structured query language"),
    "Machine Learning": ("machine learning", "ml"),
    "Deep Learning": ("deep learning",),
    "Natural Language Processing": ("natural language processing", "nlp"),
    "Generative AI": ("generative ai", "gen ai", "llm", "large language model"),
    "Agentic AI": ("agentic ai", "ai agent", "ai agents", "agentic"),
    "RAG": ("retrieval augmented generation", "rag"),
    "LangChain": ("langchain",),
    "Vector Databases": ("vector database", "vector databases", "vector store"),
    "PyTorch": ("pytorch",),
    "TensorFlow": ("tensorflow",),
    "scikit-learn": ("scikit-learn", "scikit learn", "sklearn"),
    "pandas": ("pandas",),
    "NumPy": ("numpy",),
    "Data Analysis": ("data analysis", "data analytics", "data analyst"),
    "Statistics": ("statistics", "statistical analysis"),
    "Data Visualization": ("data visualization", "data visualisation", "tableau", "power bi"),
    "Docker": ("docker", "containerization", "containerisation"),
    "Kubernetes": ("kubernetes", "k8s"),
    "AWS": ("aws", "amazon web services"),
    "Azure": ("azure",),
    "Google Cloud": ("google cloud", "gcp"),
    "Git": ("git", "github"),
    "FastAPI": ("fastapi",),
    "REST APIs": ("rest api", "rest apis", "restful api", "api development"),
    "Java": ("java",),
    "JavaScript": ("javascript", "js"),
    "TypeScript": ("typescript", "ts"),
    "React": ("react", "react.js", "reactjs"),
    "Communication": ("communication", "communicate effectively"),
    "Problem Solving": ("problem solving", "problem-solving", "analytical thinking"),
    "Leadership": ("leadership", "lead a team", "team lead"),
}


def extract_skills(text: str) -> list[str]:
    found = []
    normalized = text.lower()
    for skill, aliases in SKILLS.items():
        for alias in aliases:
            pattern = rf"(?<!\w){re.escape(alias)}(?!\w)"
            if re.search(pattern, normalized):
                found.append(skill)
                break
    return found


def context_similarity(resume_text: str, job_description: str) -> int:
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    try:
        vectors = vectorizer.fit_transform([resume_text, job_description])
    except ValueError:
        return 0
    return round(float(cosine_similarity(vectors[0:1], vectors[1:2])[0][0]) * 100)


def build_plan(missing: list[str]) -> list[dict[str, str]]:
    actions = {
        "Machine Learning": "Train and evaluate a small model; compare it with a simple baseline.",
        "Deep Learning": "Build a compact neural-network project and document the evaluation.",
        "Natural Language Processing": "Create a text-processing project and measure its results.",
        "Generative AI": "Build a grounded LLM feature and evaluate its output quality.",
        "Agentic AI": "Implement a tool-using workflow with bounded steps and visible traces.",
        "RAG": "Create a small retrieval-augmented Q&A demo with citations to source chunks.",
        "SQL": "Practice joins, aggregations, and window functions against a sample dataset.",
        "Docker": "Containerize one project and document its local run instructions.",
        "Cloud": "Deploy a small service and document the architecture and cost controls.",
        "Communication": "Prepare a concise walkthrough of a project, your decisions, and trade-offs.",
    }
    return [
        {
            "week": f"Week {index // 2 + 1}",
            "skill": skill,
            "action": actions.get(
                skill,
                f"Complete a focused {skill} exercise and add a concrete artifact to your portfolio.",
            ),
        }
        for index, skill in enumerate(missing[:6])
    ]


class PlacementAgent:
    def __init__(self, provider: InsightProvider) -> None:
        self.provider = provider

    def analyze(self, resume_text: str, job_description: str) -> dict:
        resume_skills = extract_skills(resume_text)
        required_skills = extract_skills(job_description)
        similarity = context_similarity(resume_text, job_description)
        matched = [skill for skill in required_skills if skill in resume_skills]
        missing = [skill for skill in required_skills if skill not in resume_skills]
        score = round(100 * len(matched) / len(required_skills)) if required_skills else 0
        summary = self.provider.summarize(matched, missing, score)
        trace = [
            {"step": "extract", "detail": f"Found {len(resume_skills)} resume skills and {len(required_skills)} role skills."},
            {"step": "context similarity", "detail": f"TF-IDF found {similarity}% lexical overlap between the two descriptions."},
            {"step": "match", "detail": f"Matched {len(matched)} of {len(required_skills)} role skills."},
            {"step": "gap analysis", "detail": f"Identified {len(missing)} skill gaps."},
            {"step": "plan", "detail": f"Created {min(len(missing), 6)} focused preparation actions."},
        ]
        if not required_skills:
            trace[2]["detail"] = "No recognized role skills found; add more specific skill requirements."
        return {
            "id": str(uuid4()),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "match_score": score,
            "context_similarity": similarity,
            "resume_skills": resume_skills,
            "required_skills": required_skills,
            "matched_skills": matched,
            "missing_skills": missing,
            "summary": summary,
            "plan": build_plan(missing),
            "agent_trace": trace,
            "provider": self.provider.name,
        }
