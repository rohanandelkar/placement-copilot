# Placement Copilot

An agentic AI placement assistant that turns a resume and job description into an explainable match score, skill-gap analysis, and focused preparation plan.

## What it demonstrates

- **Agentic workflow:** a visible sequence of skill extraction, evidence matching, gap analysis, and plan generation.
- **Applied ML/NLP:** TF-IDF cosine similarity for resume/job context, plus a normalized skill taxonomy, alias matching, and explainable scoring.
- **LLM integration:** a provider interface with a deterministic demo provider and an optional OpenAI-compatible provider.
- **Full-stack engineering:** Next.js UI, FastAPI service, SQLite persistence, and automated tests.

## Run locally

### API

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

The API is available at `http://localhost:8000`; interactive docs are at `/docs`.

### Web app

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000`. The app uses `http://localhost:8000` by default; set `NEXT_PUBLIC_API_BASE_URL` to override it.

## Optional LLM provider

Demo mode is the default and needs no credentials. To enable OpenAI-compatible summaries, set these variables for the API process:

```bash
export LLM_PROVIDER=openai
export LLM_API_KEY=your_api_key
export LLM_MODEL=gpt-4o-mini
# Optional for compatible gateways:
export LLM_BASE_URL=https://api.openai.com/v1
```

Only the extracted skill lists and analysis findings are sent to the configured provider—not the original resume or job-description text. Original input text is not persisted; analysis results are stored in SQLite. Provider failures are returned explicitly rather than silently switching modes.

## Test

```bash
cd backend
pytest
```

## Project structure

```text
backend/   FastAPI API, agent pipeline, optional LLM provider, and tests
frontend/  Next.js application
```
