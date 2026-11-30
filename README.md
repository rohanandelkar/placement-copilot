# Placement Copilot

**A recruiter-ready, agentic AI career workspace** that turns a resume and job posting into an explainable match report, role-specific preparation plan, and interview practice kit.

## Product highlights

- **Six observable agent tools:** resume skill extraction, role requirement extraction, TF-IDF similarity, evidence matching, preparation planning, and interview coaching. Each run exposes tool outputs and measured latency.
- **Applied ML/NLP:** TF-IDF word-and-bigram vectors with cosine similarity, paired with a normalized skills taxonomy and an explainable requirement-coverage score.
- **Useful end-to-end flows:** paste a resume or upload a text-based PDF, analyze a role, revisit recent reports, and print a recruiter-friendly report.
- **LLM option:** deterministic demo mode is the default; an OpenAI-compatible provider can add a coaching summary. Only extracted skill findings—not the original documents—are sent to the configured LLM.
- **Privacy by default:** original resume and job text are processed in memory and not stored. Analysis reports are scoped to a random browser workspace ID.
- **Production foundations:** PostgreSQL on Render, a Next.js frontend on Vercel, per-IP API rate limits, health checks, and GitHub Actions CI.

The fit percentage is the share of recognized role skills present in the resume text. TF-IDF measures lexical context overlap, not semantic understanding. Neither metric is a hiring probability or a measure of proficiency.

This showcase has no account login. A random browser workspace ID separates anonymous report histories, but it is not user authentication. Do not upload sensitive personal data; add real authentication and retention controls before using this as a production service.

## Resume Intelligence + ML Job Recommendation milestone

The first ML milestone extracts contact and links in memory, degree/year signals, project/experience sections and skills. Analysis/report APIs return and save only a privacy-filtered summary (degree/year, skill names, section counts, and optional experience years); names, email, phone, links, raw resume text, and raw job text are not included in reports. The PDF parsing endpoint returns extracted text to the browser so the candidate can review it; the server does not persist that text. PDF extraction accepts text-based PDFs up to 8 MB; scanned and password-protected PDFs are rejected with an actionable message.

Job families are predicted by a fitted scikit-learn `TfidfVectorizer` + `LogisticRegression` pipeline using the hand-authored examples in `backend/app/data/role_training.csv`. Listings are clearly marked illustrative and use the local `job_catalog.json`, not scraped vacancies. Ranking combines the classifier's **uncalibrated role score**, required-skill coverage, and TF-IDF job-description similarity; graduation-year and experience filters exclude roles only when a value is known.

Reproduce the model and retrieval evaluation:

```bash
cd backend
python ../ml/train_and_evaluate.py
```

The current run produced the following **smoke-test-only** results:

| Evaluation | Result | Test set |
|---|---:|---:|
| Logistic Regression accuracy / macro F1 | 1.00 / 1.00 | 10 hand-authored holdout examples (2 per family) |
| TF-IDF nearest-example baseline accuracy / macro F1 | 1.00 / 1.00 | Same 10 examples |
| Mean job ranking NDCG@5 | 1.00 | 5 hand-labeled queries over 10 demo listings |

These intentionally small, curated examples make the task easy and are **not a credible estimate of real-world performance**. The identical baseline score also means this run does not show that Logistic Regression outperforms nearest-neighbor TF-IDF. The reproducible output, class-level metrics, data provenance, and limitations are in `ml/reports/latest.json`. Before publishing accuracy claims, replace the example data with appropriately licensed, representative data; deduplicate by source; define a leakage-safe test protocol; and evaluate on a sufficiently large, independently labeled set.

## Run locally

### API (SQLite by default)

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
npm ci
npm run dev
```

Open `http://localhost:3000`. Set `NEXT_PUBLIC_API_BASE_URL` to override the default API address. The browser creates a random workspace ID so recent reports are only visible to that browser workspace.

## Deploy: Vercel + Render

1. In Render, create a **Blueprint** from this repository and approve `render.yaml`. It creates a Free FastAPI web service and uses SQLite; no paid database or LLM key is required.
2. In Vercel, import the same repository and set the **Root Directory** to `frontend`.
3. Set the Vercel environment variable `NEXT_PUBLIC_API_BASE_URL` to the deployed Render API origin, for example `https://placement-copilot-api.onrender.com` (no trailing slash). Redeploy the frontend after adding it.
4. Update the Render service's `CORS_ORIGINS` value to the exact Vercel production origin, for example `https://placement-copilot.vercel.app`. Add a comma-separated origin if using a custom domain.
5. Open the Vercel site and use **Explore the live demo** to verify the API connection and full report.

This setup uses Vercel Hobby and Render Free only; confirm both dashboards still show free plans before approving deployment. Render's free service can sleep when idle and its local SQLite file is ephemeral, so the first request may be slow and recent report history can be lost after a restart or redeploy. Vercel previews use their own origins and need to be added to `CORS_ORIGINS` if they must call the API.

## Optional LLM provider

Demo mode is the default and needs no credentials. To enable OpenAI-compatible summaries on the API service:

```text
LLM_PROVIDER=openai
LLM_API_KEY=<secret configured in hosting dashboard>
LLM_MODEL=gpt-4o-mini
LLM_BASE_URL=https://api.openai.com/v1
```

Configure secrets in the Render dashboard, never in the repository. Provider failures are surfaced to the UI; the API does not silently switch modes.

## Tests and CI

```bash
cd backend
pytest -q

cd ../frontend
npm ci
npm run lint
npm run build
```

GitHub Actions runs the backend suite, frontend lint, and production build on pull requests and pushes to `main`.

## Architecture

```text
frontend/                     Next.js 15 recruiter-facing workspace
backend/app/agent.py          Tool-orchestrated analysis and measured trace
backend/app/recommender.py    Resume profile, role classifier, and job ranker
backend/app/data/             Hand-authored role examples and demo job catalog
backend/app/providers.py      Demo and OpenAI-compatible insight providers
ml/train_and_evaluate.py      Reproducible classifier and ranking evaluation
ml/reports/latest.json        Metrics, provenance, and evaluation limitations
backend/app/main.py           FastAPI, PDF parsing, rate limits, and persistence
render.yaml                   Render API + managed PostgreSQL Blueprint
.github/workflows/ci.yml      Tests, model evaluation, and frontend verification
```
