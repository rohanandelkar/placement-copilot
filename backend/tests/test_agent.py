from app.agent import PlacementAgent, build_plan, context_similarity, extract_skills
from app.providers import DemoProvider
from app.recommender import parse_resume, recommend_jobs


def test_extract_skills_normalizes_aliases_and_avoids_partial_matches():
    assert extract_skills("Sklearn, Python, and NLP. I enjoy pythonic code.") == [
        "Python",
        "Natural Language Processing",
        "scikit-learn",
    ]


def test_agent_returns_explainable_score_gaps_and_plan():
    result = PlacementAgent(DemoProvider()).analyze(
        "Built a Python and pandas data analysis project using SQL.",
        "Seeking Python, SQL, machine learning, Docker and communication skills for this role.",
    )

    assert result["match_score"] == 40
    assert result["matched_skills"] == ["Python", "SQL"]
    assert result["missing_skills"] == ["Machine Learning", "Docker", "Communication"]
    assert len(result["agent_trace"]) == 6
    assert 0 <= result["context_similarity"] <= 100
    assert result["plan"][0]["skill"] == "Machine Learning"
    assert len(result["interview_prep"]) == 3
    assert result["agent_trace"][0]["tool"] == "resume_skill_extractor"
    assert all(step["duration_ms"] >= 0 for step in result["agent_trace"])


def test_empty_skill_match_is_explicit_and_never_divides_by_zero():
    result = PlacementAgent(DemoProvider()).analyze(
        "A detailed resume without listed technical keywords or named skills.",
        "This role description has no recognized skills, but enough text to be valid.",
    )
    assert result["match_score"] == 0
    assert result["required_skills"] == []
    assert result["plan"] == []
    assert "No recognized role skills" in result["agent_trace"][3]["detail"]


def test_tfidf_similarity_handles_shared_context_and_empty_vocabulary():
    assert context_similarity(
        "Python machine learning projects", "Python machine learning role"
    ) > context_similarity("Python machine learning projects", "History literature essay")
    assert context_similarity("!!!", "???") == 0


def test_preparation_plan_is_bounded():
    plan = build_plan(["Python", "SQL", "Docker", "AWS", "React", "Git", "RAG"])
    assert len(plan) == 6
    assert plan[0]["week"] == "Week 1"
    assert plan[2]["week"] == "Week 2"


def test_resume_intelligence_extracts_skills_education_and_sections():
    profile = parse_resume(
        "Asha Student\nasha@example.test\n"
        "Education\nB.Tech Computer Science, 2027\n"
        "Skills\nPython, SQL, FastAPI\n"
        "Projects\nCampus analytics dashboard with Python and SQL\n"
        "Experience\nBackend intern building REST APIs"
    )
    assert profile["email"] == "asha@example.test"
    assert profile["graduation_year"] == 2027
    assert {"Python", "SQL", "FastAPI"}.issubset(profile["skills"])
    assert profile["projects"] == ["Campus analytics dashboard with Python and SQL"]
    assert profile["experience"] == ["Backend intern building REST APIs"]


def test_role_classifier_ranks_related_jobs_and_explains_its_signals():
    resume = (
        "Python machine learning engineer with scikit-learn and pandas projects. "
        "Trained classification models and evaluated precision and recall."
    )
    result = recommend_jobs(resume)
    assert result["model"] == "TF-IDF + LogisticRegression"
    assert result["recommendations"][0]["role_family"] == "ai_ml"
    assert result["recommendations"][0]["explanation"]
    assert "Illustrative" in result["catalog_notice"]


def test_recommender_respects_explicit_eligibility_filters():
    profile = {
        "graduation_year": 2035,
        "experience_years": 0,
        "skills": ["Python", "Machine Learning"],
    }
    result = recommend_jobs(
        "Python machine learning projects", profile
    )
    assert result["recommendations"] == []
    assert len(result["excluded_jobs"]) == result["catalog_size"]
