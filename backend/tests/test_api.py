from fastapi.testclient import TestClient

from app.main import create_app


def test_analyze_persists_results_and_supports_history(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "demo")
    app = create_app(tmp_path / "test.db")
    payload = {
        "resume_text": "I built projects using Python and SQL, with data analysis.",
        "job_description": "We need Python, SQL, Docker, and communication skills for this role.",
    }
    with TestClient(app) as client:
        response = client.post("/api/analyze", json=payload)
        assert response.status_code == 200
        result = response.json()
        assert result["match_score"] == 50
        assert client.get("/api/analyses").json()[0]["id"] == result["id"]
        assert client.get(f"/api/analyses/{result['id']}").json()["id"] == result["id"]


def test_analyze_validates_short_inputs(tmp_path):
    with TestClient(create_app(tmp_path / "test.db")) as client:
        response = client.post(
            "/api/analyze",
            json={"resume_text": "too short", "job_description": "also too short"},
        )
        assert response.status_code == 422
