import json
import os
from io import BytesIO
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator
from uuid import UUID

from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PdfReadError
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import SQLAlchemyError

from app.agent import PlacementAgent
from app.providers import get_provider


DEFAULT_DB = Path(__file__).resolve().parents[1] / "data" / "placement_copilot.db"
MAX_RESUME_PDF_BYTES = 8 * 1024 * 1024


class AnalyzeRequest(BaseModel):
    resume_text: str = Field(min_length=30, max_length=20_000)
    job_description: str = Field(min_length=30, max_length=20_000)


def create_app(db_path: Path | None = None) -> FastAPI:
    database_url = os.getenv("DATABASE_URL")
    if database_url and db_path is None:
        if database_url.startswith("postgres://"):
            database_url = database_url.replace("postgres://", "postgresql+psycopg://", 1)
        elif database_url.startswith("postgresql://"):
            database_url = database_url.replace("postgresql://", "postgresql+psycopg://", 1)
        engine = create_engine(database_url, pool_pre_ping=True)
    else:
        database_path = db_path or Path(os.getenv("DATABASE_PATH", str(DEFAULT_DB)))
        database_path.parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(
            f"sqlite:///{database_path}",
            connect_args={"check_same_thread": False},
        )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        with engine.begin() as connection:
            connection.execute(
                text("""CREATE TABLE IF NOT EXISTS analyses (
                    id TEXT PRIMARY KEY,
                    workspace_id VARCHAR(36) NOT NULL,
                    created_at TEXT NOT NULL,
                    match_score INTEGER NOT NULL,
                    result_json TEXT NOT NULL
                )""")
            )
            columns = {column["name"] for column in inspect(connection).get_columns("analyses")}
            if "workspace_id" not in columns:
                connection.execute(
                    text("ALTER TABLE analyses ADD COLUMN workspace_id VARCHAR(36) NOT NULL DEFAULT ''")
                )
            connection.execute(
                text("CREATE INDEX IF NOT EXISTS ix_analyses_workspace_created ON analyses (workspace_id, created_at)")
            )
        yield
        engine.dispose()

    limiter = Limiter(key_func=get_remote_address)
    app = FastAPI(
        title="Placement Copilot API",
        description="Explainable job-fit analysis with a tool-traced career preparation agent.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    cors_origins = [
        origin.strip()
        for origin in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")
        if origin.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        try:
            with engine.connect() as connection:
                connection.execute(text("SELECT 1"))
        except SQLAlchemyError as error:
            raise HTTPException(status_code=503, detail="Database is unavailable.") from error
        return {"status": "ok", "database": "connected"}

    @app.post("/api/resume/parse")
    @limiter.limit("5/minute")
    async def parse_resume(
        request: Request,
        file: UploadFile = File(...),
    ) -> dict[str, str | int]:
        filename = (file.filename or "").lower()
        if not filename.endswith(".pdf") or file.content_type not in (
            "application/pdf",
            "application/octet-stream",
        ):
            raise HTTPException(status_code=415, detail="Upload a PDF resume.")
        contents = await file.read(MAX_RESUME_PDF_BYTES + 1)
        if len(contents) > MAX_RESUME_PDF_BYTES:
            raise HTTPException(status_code=413, detail="PDF must be 8 MB or smaller.")
        if not contents.startswith(b"%PDF-"):
            raise HTTPException(status_code=422, detail="The uploaded file is not a valid PDF.")
        try:
            reader = PdfReader(BytesIO(contents), strict=False)
            if reader.is_encrypted:
                raise HTTPException(
                    status_code=422,
                    detail="Password-protected PDFs are not supported. Upload an unlocked copy.",
                )
            extracted = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
        except (FileNotDecryptedError, PdfReadError, ValueError) as error:
            raise HTTPException(status_code=422, detail="The PDF could not be read.") from error
        if len(extracted) < 30:
            raise HTTPException(
                status_code=422,
                detail="No readable text found. Scanned PDFs need OCR before upload.",
            )
        return {"text": extracted[:20_000], "pages": len(reader.pages)}

    @app.post("/api/analyze")
    @limiter.limit("10/minute")
    def analyze(
        request: Request,
        payload: AnalyzeRequest,
        workspace_id: UUID = Header(alias="X-Workspace-ID"),
    ) -> dict:
        try:
            result = PlacementAgent(get_provider()).analyze(
                payload.resume_text, payload.job_description
            )
        except RuntimeError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error
        with engine.begin() as connection:
            connection.execute(
                text("INSERT INTO analyses (id, workspace_id, created_at, match_score, result_json) VALUES (:id, :workspace_id, :created_at, :match_score, :result_json)"),
                {
                    "id": result["id"],
                    "workspace_id": str(workspace_id),
                    "created_at": result["created_at"],
                    "match_score": result["match_score"],
                    "result_json": json.dumps(result),
                },
            )
        return result

    @app.get("/api/analyses")
    def list_analyses(workspace_id: UUID = Header(alias="X-Workspace-ID")) -> list[dict]:
        with engine.connect() as connection:
            rows = connection.execute(
                text("SELECT result_json FROM analyses WHERE workspace_id = :workspace_id ORDER BY created_at DESC LIMIT 20"),
                {"workspace_id": str(workspace_id)},
            ).fetchall()
        return [json.loads(row.result_json) for row in rows]

    @app.get("/api/analyses/{analysis_id}")
    def get_analysis(
        analysis_id: str,
        workspace_id: UUID = Header(alias="X-Workspace-ID"),
    ) -> dict:
        with engine.connect() as connection:
            row = connection.execute(
                text("SELECT result_json FROM analyses WHERE id = :analysis_id AND workspace_id = :workspace_id"),
                {"analysis_id": analysis_id, "workspace_id": str(workspace_id)},
            ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Analysis not found.")
        return json.loads(row.result_json)

    return app


app = create_app()
