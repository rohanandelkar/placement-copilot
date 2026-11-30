import re
from collections.abc import Callable
from datetime import datetime, timezone
from time import perf_counter
from typing import TypeVar
from uuid import uuid4

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.providers import InsightProvider

ToolOutput = TypeVar("ToolOutput")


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
    "Excel": ("excel", "spreadsheets"),
    "Power BI": ("power bi", "powerbi"),
    "Tableau": ("tableau",),
    "Airflow": ("airflow", "apache airflow"),
    "Apache Spark": ("apache spark", "pyspark", "spark"),
    "dbt": ("dbt", "data build tool"),
    "Kafka": ("kafka", "apache kafka"),
    "Node.js": ("node.js", "nodejs"),
    "CSS": ("css", "css3"),
    "HTML": ("html", "html5"),
    "Spring Boot": ("spring boot",),
    "Go": ("golang",),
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


def build_interview_prep(missing: list[str], matched: list[str]) -> list[dict[str, str]]:
    focus_skills = missing[:3] or matched[:3] or ["project experience"]
    return [
        {
            "skill": skill,
            "question": f"Tell me about a project or experience where you used {skill}.",
            "coach_note": (
                "Be candid about your current level, then outline how you would build evidence."
                if skill in missing
                else "Use a specific example: your contribution, a decision you made, and the result."
            ),
        }
        for skill in focus_skills
    ]


class PlacementAgent:
    def __init__(self, provider: InsightProvider) -> None:
        self.provider = provider

    def analyze(self, resume_text: str, job_description: str) -> dict:
        trace = []

        def run_tool(
            name: str,
            detail: Callable[[ToolOutput], str],
            tool: Callable[[], ToolOutput],
        ) -> ToolOutput:
            started = perf_counter()
            output = tool()
            trace.append(
                {
                    "tool": name,
                    "detail": detail(output),
                    "duration_ms": round((perf_counter() - started) * 1000, 2),
                }
            )
            return output

        resume_skills = run_tool(
            "resume_skill_extractor",
            lambda output: f"Extracted {len(output)} normalized skills from the resume.",
            lambda: extract_skills(resume_text),
        )
        required_skills = run_tool(
            "job_requirement_extractor",
            lambda output: f"Identified {len(output)} recognized requirements in the job post.",
            lambda: extract_skills(job_description),
        )
        similarity = run_tool(
            "tfidf_similarity",
            lambda output: f"Measured {output}% lexical context similarity.",
            lambda: context_similarity(resume_text, job_description),
        )
        matched, missing = run_tool(
            "evidence_matcher",
            lambda output: f"Matched {len(output[0])} of {len(required_skills)} role skills.",
            lambda: (
                [skill for skill in required_skills if skill in resume_skills],
                [skill for skill in required_skills if skill not in resume_skills],
            ),
        )
        score = round(100 * len(matched) / len(required_skills)) if required_skills else 0
        summary = self.provider.summarize(matched, missing, score)
        plan = run_tool(
            "preparation_planner",
            lambda output: f"Generated {len(output)} bounded, skill-focused preparation actions.",
            lambda: build_plan(missing),
        )
        interview_prep = run_tool(
            "interview_coach",
            lambda output: f"Prepared {len(output)} role-specific practice questions.",
            lambda: build_interview_prep(missing, matched),
        )
        if not required_skills:
            trace[3]["detail"] = "No recognized role skills found; add specific requirements to the job description."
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
            "plan": plan,
            "interview_prep": interview_prep,
            "agent_trace": trace,
            "provider": self.provider.name,
        }
