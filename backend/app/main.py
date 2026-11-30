import json
import os
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.agent import PlacementAgent
from app.providers import get_provider


DEFAULT_DB = Path(__file__).resolve().parents[1] / "data" / "placement_copilot.db"


class AnalyzeRequest(BaseModel):
    resume_text: str = Field(min_length=30, max_length=20_000)
    job_description: str = Field(min_length=30, max_length=20_000)


def create_app(db_path: Path | None = None) -> FastAPI:
    database_path = db_path or Path(os.getenv("DATABASE_PATH", str(DEFAULT_DB)))

    def connect() -> sqlite3.Connection:
        database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(database_path)
        connection.row_factory = sqlite3.Row
        return connection

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        with connect() as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS analyses (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    match_score INTEGER NOT NULL,
                    result_json TEXT NOT NULL
                )"""
            )
        yield

    app = FastAPI(title="Placement Copilot API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:3000").split(","),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/analyze")
    def analyze(request: AnalyzeRequest) -> dict:
        try:
            result = PlacementAgent(get_provider()).analyze(
                request.resume_text, request.job_description
            )
        except RuntimeError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error
        with connect() as connection:
            connection.execute(
                "INSERT INTO analyses (id, created_at, match_score, result_json) VALUES (?, ?, ?, ?)",
                (
                    result["id"],
                    result["created_at"],
                    result["match_score"],
                    json.dumps(result),
                ),
            )
        return result

    @app.get("/api/analyses")
    def list_analyses() -> list[dict]:
        with connect() as connection:
            rows = connection.execute(
                "SELECT result_json FROM analyses ORDER BY created_at DESC LIMIT 20"
            ).fetchall()
        return [json.loads(row["result_json"]) for row in rows]

    @app.get("/api/analyses/{analysis_id}")
    def get_analysis(analysis_id: str) -> dict:
        with connect() as connection:
            row = connection.execute(
                "SELECT result_json FROM analyses WHERE id = ?", (analysis_id,)
            ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Analysis not found.")
        return json.loads(row["result_json"])

    return app


app = create_app()
