from io import BytesIO
import sqlite3
from uuid import uuid4

from fastapi.testclient import TestClient
from pypdf import PdfWriter

from app.main import create_app

WORKSPACE_ID = str(uuid4())
WORKSPACE_HEADERS = {"X-Workspace-ID": WORKSPACE_ID}


def make_text_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream",
    ]
    document = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(document))
        document.extend(f"{index} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref_offset = len(document)
    document.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        document.extend(f"{offset:010d} 00000 n \n".encode())
    document.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode()
    )
    return bytes(document)


def test_analyze_persists_results_and_supports_history(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "demo")
    app = create_app(tmp_path / "test.db")
    payload = {
        "resume_text": "asha@example.test I built projects using Python and SQL, with data analysis.",
        "job_description": "We need Python, SQL, Docker, and communication skills for this role.",
    }
    with TestClient(app) as client:
        response = client.post("/api/analyze", json=payload, headers=WORKSPACE_HEADERS)
        assert response.status_code == 200
        result = response.json()
        assert result["match_score"] == 50
        assert result["resume_profile"]["skills"] == ["Python", "SQL", "Data Analysis"]
        assert result["recommendations"]
        assert result["recommendations"][0]["source"] == "illustrative_demo"
        assert result["recommendations"][0]["role_model_score"] >= 0
        assert result["role_scores"]
        assert "role-classifier score" in result["ranking_method"]
        assert result["agent_trace"][-1]["tool"] == "ml_job_ranker"
        assert "asha@example.test" not in response.text
        assert client.get("/api/analyses", headers=WORKSPACE_HEADERS).json()[0]["id"] == result["id"]
        saved = client.get(
            f"/api/analyses/{result['id']}", headers=WORKSPACE_HEADERS
        )
        assert saved.json()["id"] == result["id"]
        assert "asha@example.test" not in saved.text
        other_workspace = {"X-Workspace-ID": str(uuid4())}
        assert client.get("/api/analyses", headers=other_workspace).json() == []
        assert client.get(
            f"/api/analyses/{result['id']}", headers=other_workspace
        ).status_code == 404


def test_job_recommendation_endpoint_supports_graduation_filter(tmp_path):
    with TestClient(create_app(tmp_path / "test.db")) as client:
        response = client.post(
            "/api/jobs/recommend",
            json={
                "resume_text": "Python machine learning projects with enough detail for a candidate profile.",
                "graduation_year": 2035,
            },
        )
    assert response.status_code == 200
    assert response.json()["recommendations"] == []
    assert response.json()["excluded_jobs"]


def test_resume_intelligence_returns_structured_non_contact_signals(tmp_path):
    with TestClient(create_app(tmp_path / "test.db")) as client:
        response = client.post(
            "/api/resume/intelligence",
            json={
                "resume_text": (
                    "Asha Student\nasha@example.test\nEducation\nB.Tech Computer Science, 2027\n"
                    "Skills\nPython, SQL\nProjects\nA data analysis capstone project."
                )
            },
        )
    assert response.status_code == 200
    profile = response.json()
    assert profile["graduation_year"] == 2027
    assert profile["education"] == [{"degree": "B.Tech", "graduation_year": 2027}]
    assert profile["skills"] == ["Python", "SQL", "Data Analysis"]
    assert profile["project_count"] == 1
    assert "email" not in profile


def test_existing_analysis_database_adds_workspace_partition(tmp_path):
    database = tmp_path / "legacy.db"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """CREATE TABLE analyses (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                match_score INTEGER NOT NULL,
                result_json TEXT NOT NULL
            )"""
        )
    with TestClient(create_app(database)) as client:
        response = client.get("/api/analyses", headers=WORKSPACE_HEADERS)
        assert response.status_code == 200
        assert response.json() == []


def test_analyze_validates_short_inputs(tmp_path):
    with TestClient(create_app(tmp_path / "test.db")) as client:
        response = client.post(
            "/api/analyze",
            json={"resume_text": "too short", "job_description": "also too short"},
            headers=WORKSPACE_HEADERS,
        )
        assert response.status_code == 422


def test_pdf_upload_rejects_scanned_document_with_clear_message(tmp_path):
    buffer = BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    writer.write(buffer)
    with TestClient(create_app(tmp_path / "test.db")) as client:
        response = client.post(
            "/api/resume/parse",
            files={"file": ("resume.pdf", buffer.getvalue(), "application/pdf")},
        )
    assert response.status_code == 422
    assert "Scanned PDFs need OCR" in response.json()["detail"]


def test_resume_parser_rejects_non_pdf_upload(tmp_path):
    with TestClient(create_app(tmp_path / "test.db")) as client:
        response = client.post(
            "/api/resume/parse",
            files={"file": ("resume.txt", b"plain text", "text/plain")},
        )
    assert response.status_code == 415


def test_resume_parser_extracts_text_without_persisting_document(tmp_path):
    with TestClient(create_app(tmp_path / "test.db")) as client:
        response = client.post(
            "/api/resume/parse",
            files={
                "file": (
                    "resume.pdf",
                    make_text_pdf("Python SQL FastAPI machine learning project experience"),
                    "application/pdf",
                )
            },
        )
    assert response.status_code == 200
    assert "Python SQL FastAPI" in response.json()["text"]
    assert response.json()["pages"] == 1
