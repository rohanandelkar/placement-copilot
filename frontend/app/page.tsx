"use client";

import { FormEvent, useState } from "react";

type PlanItem = { week: string; skill: string; action: string };
type TraceItem = { step: string; detail: string };
type Analysis = {
  id: string;
  match_score: number;
  context_similarity: number;
  resume_skills: string[];
  required_skills: string[];
  matched_skills: string[];
  missing_skills: string[];
  summary: string;
  plan: PlanItem[];
  agent_trace: TraceItem[];
  provider: string;
};

const API_URL = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";
const sampleResume =
  "Computer science graduate with hands-on projects in Python, SQL, pandas, and scikit-learn. Built a text classification API with FastAPI, used Git for collaboration, and presented model results through clear data visualizations.";
const sampleJob =
  "We are looking for an AI engineer with Python, SQL, machine learning, natural language processing, RAG, Docker, and communication skills. Experience with FastAPI and Git is a plus.";

function SkillPill({ children, tone = "neutral" }: { children: string; tone?: "good" | "gap" | "neutral" }) {
  return <span className={`skill-pill ${tone}`}>{children}</span>;
}

export default function Home() {
  const [resume, setResume] = useState("");
  const [job, setJob] = useState("");
  const [result, setResult] = useState<Analysis | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function analyze(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");
    setLoading(true);
    setResult(null);
    try {
      const response = await fetch(`${API_URL}/api/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ resume_text: resume, job_description: job }),
      });
      if (!response.ok) {
        const body = await response.json();
        throw new Error(body.detail ?? "Analysis failed. Please try again.");
      }
      setResult(await response.json());
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not reach the analysis API.");
    } finally {
      setLoading(false);
    }
  }

  function loadSample() {
    setResume(sampleResume);
    setJob(sampleJob);
    setResult(null);
    setError("");
  }

  return (
    <main className="shell">
      <header className="topbar">
        <a className="brand" href="#" aria-label="Placement Copilot home">
          <span className="brand-mark">P</span>
          <span>placement<span className="brand-light">copilot</span></span>
        </a>
        <div className="topbar-right">
          <span className="status-dot" />
          <span>AI career workspace</span>
          <span className="avatar">PC</span>
        </div>
      </header>

      <section className="hero">
        <div className="eyebrow"><span className="eyebrow-line" /> YOUR NEXT MOVE, MADE CLEAR</div>
        <h1>Turn a job post into<br /><span className="gradient-text">your game plan.</span></h1>
        <p>Get an honest skill match, spot the gaps that matter, and know exactly what to work on next.</p>
        <div className="hero-proof">
          <span>✦ Explainable AI</span><i />
          <span>◎ Built for your goals</span><i />
          <span>↗ Action over guesswork</span>
        </div>
      </section>

      <section className="workspace">
        <form className="input-card" onSubmit={analyze}>
          <div className="card-heading">
            <div>
              <span className="step-label">STEP 01</span>
              <h2>Bring your context</h2>
              <p>We compare your experience with what the role actually asks for.</p>
            </div>
            <button type="button" className="sample-button" onClick={loadSample}>Try a sample <span>↗</span></button>
          </div>
          <div className="fields">
            <label className="field">
              <span className="field-title">YOUR RESUME <span>Paste the text, not the file</span></span>
              <textarea value={resume} onChange={(event) => setResume(event.target.value)} minLength={30} maxLength={20000} placeholder="Paste your resume or a summary of your projects, skills, and experience..." required />
              <span className="char-count">{resume.length.toLocaleString()} / 20,000</span>
            </label>
            <label className="field">
              <span className="field-title">THE JOB DESCRIPTION <span>What are they looking for?</span></span>
              <textarea value={job} onChange={(event) => setJob(event.target.value)} minLength={30} maxLength={20000} placeholder="Paste the role description, required skills, and what success looks like..." required />
              <span className="char-count">{job.length.toLocaleString()} / 20,000</span>
            </label>
          </div>
          {error && <div className="error-box" role="alert">{error}</div>}
          <div className="form-footer">
            <span className="privacy-note"><span>◈</span> Original resume and job text are not saved.</span>
            <button className="analyze-button" type="submit" disabled={loading || resume.length < 30 || job.length < 30}>
              {loading ? <><span className="spinner" /> Analyzing</> : <>Analyze my fit <span>→</span></>}
            </button>
          </div>
        </form>

        {result ? (
          <section className="results" aria-live="polite">
            <div className="results-heading">
              <div><span className="step-label">YOUR READOUT</span><h2>A clear picture of your fit.</h2></div>
              <span className="provider-tag">{result.provider} mode</span>
            </div>
            <div className="result-grid">
              <article className="score-card">
                <span className="section-kicker">SKILL ALIGNMENT</span>
                <div className="score-number">{result.match_score}<span>%</span></div>
                <div className="score-track"><span style={{ width: `${result.match_score}%` }} /></div>
                <p>{result.summary}</p>
                <div className="context-score"><span>TF-IDF context similarity</span><strong>{result.context_similarity}%</strong></div>
              </article>
              <article className="skills-card">
                <span className="section-kicker">SKILL SIGNALS</span>
                <h3>{result.matched_skills.length} strengths <span>·</span> {result.missing_skills.length} to build</h3>
                <div className="skill-list">
                  {result.matched_skills.map((skill) => <SkillPill key={skill} tone="good">{skill}</SkillPill>)}
                  {result.missing_skills.map((skill) => <SkillPill key={skill} tone="gap">{skill}</SkillPill>)}
                  {result.required_skills.length === 0 && <span className="muted">No recognized skills found in this job post.</span>}
                </div>
                <div className="legend"><span><i className="legend-good" /> In your resume</span><span><i className="legend-gap" /> Worth building</span></div>
              </article>
            </div>
            <article className="plan-card">
              <div className="plan-heading"><div><span className="section-kicker">YOUR PREPARATION PLAN</span><h3>Small steps. Real progress.</h3></div><span className="plan-count">{result.plan.length} ACTIONS</span></div>
              {result.plan.length ? (
                <div className="plan-list">{result.plan.map((item, index) => (
                  <div className="plan-row" key={`${item.skill}-${index}`}>
                    <span className="plan-index">{String(index + 1).padStart(2, "0")}</span>
                    <span className="plan-week">{item.week}</span>
                    <div className="plan-copy"><strong>{item.skill}</strong><p>{item.action}</p></div>
                    <span className="plan-arrow">↗</span>
                  </div>
                ))}</div>
              ) : <p className="empty-plan">Add specific skills to the job description to get targeted preparation actions.</p>}
            </article>
            <details className="trace-card">
              <summary><span>◉</span> How the agent reached this result <span className="trace-toggle">+</span></summary>
              <div className="trace-list">{result.agent_trace.map((item, index) => (
                <div className="trace-row" key={item.step}><span className="trace-number">0{index + 1}</span><strong>{item.step}</strong><span>{item.detail}</span></div>
              ))}</div>
            </details>
          </section>
        ) : (
          <section className="how-it-works">
            <span className="section-kicker">A BETTER WAY TO PREPARE</span>
            <div className="steps">
              <div><span className="step-number">01</span><strong>Find your overlap</strong><p>See which of the role&apos;s skills already show up in your experience.</p></div>
              <div><span className="step-number">02</span><strong>Understand the gaps</strong><p>Get a clear, honest view of what the role asks for that you have not listed.</p></div>
              <div><span className="step-number">03</span><strong>Make a focused plan</strong><p>Turn each gap into a practical next step you can act on.</p></div>
            </div>
            <div className="agent-note"><span className="agent-orb">✳</span><span><strong>Not another black-box score.</strong><br />Every recommendation comes with a reason—and a next step.</span><span className="agent-note-arrow">↗</span></div>
          </section>
        )}
      </section>
      <footer className="footer"><span>PLACEMENT COPILOT</span><span>Built for clarity, not shortcuts.</span></footer>
    </main>
  );
}
