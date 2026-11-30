"use client";

import { ChangeEvent, FormEvent, useEffect, useRef, useState } from "react";

type PlanItem = { week: string; skill: string; action: string };
type InterviewPrompt = { skill: string; question: string; coach_note: string };
type TraceItem = { tool: string; detail: string; duration_ms: number };
type JobRecommendation = {
  id: string;
  title: string;
  company: string;
  location: string;
  match_score: number;
  skill_coverage: number;
  role_model_score: number;
  context_similarity: number;
  matched_skills: string[];
  missing_skills: string[];
  explanation: string[];
  source: string;
};
type Analysis = {
  id: string;
  created_at: string;
  match_score: number;
  context_similarity: number;
  resume_skills: string[];
  required_skills: string[];
  matched_skills: string[];
  missing_skills: string[];
  summary: string;
  plan: PlanItem[];
  interview_prep: InterviewPrompt[];
  agent_trace: TraceItem[];
  provider: string;
  resume_profile: {
    graduation_year: number | null;
    experience_years: number | null;
    education: { degree: string; graduation_year: number | null }[];
    skills: string[];
    project_count: number;
    experience_entry_count: number;
    section_names: string[];
    signals: Record<string, boolean>;
  };
  recommendations: JobRecommendation[];
  excluded_jobs: { job_id: string; reasons: string[] }[];
  role_scores: Record<string, number>;
  ranking_method: string;
  catalog_notice: string;
  catalog_size: number;
};
type HistoryItem = Pick<Analysis, "id" | "created_at" | "match_score">;

const API_URL = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";
const sampleResume =
  "Computer science graduate, B.Tech 2027, 0 years of professional experience. Hands-on projects in Python, SQL, pandas, and scikit-learn. Built a text classification API with FastAPI, used Git for collaboration, and presented model results through clear data visualizations.";
const sampleJob =
  "We are looking for an AI engineer with Python, SQL, machine learning, natural language processing, RAG, Docker, and communication skills. Experience with FastAPI and Git is a plus.";

function workspaceHeaders(): Record<string, string> {
  const key = "placement-copilot-workspace-id";
  let workspaceId = window.localStorage.getItem(key);
  if (!workspaceId) {
    workspaceId = window.crypto.randomUUID();
    window.localStorage.setItem(key, workspaceId);
  }
  return { "X-Workspace-ID": workspaceId };
}

function dateLabel(value: string) {
  return new Intl.DateTimeFormat("en", { month: "short", day: "numeric" }).format(new Date(value));
}

function shortId(value: string) {
  return value.slice(0, 8).toUpperCase();
}

function normalizeAnalysis(
  value: Partial<Analysis> & { role_predictions?: Record<string, number> },
): Analysis {
  const profile = value.resume_profile;
  return {
    id: value.id ?? "",
    created_at: value.created_at ?? new Date().toISOString(),
    match_score: value.match_score ?? 0,
    context_similarity: value.context_similarity ?? 0,
    resume_skills: value.resume_skills ?? [],
    required_skills: value.required_skills ?? [],
    matched_skills: value.matched_skills ?? [],
    missing_skills: value.missing_skills ?? [],
    summary: value.summary ?? "This saved report predates the current analysis format.",
    plan: value.plan ?? [],
    interview_prep: value.interview_prep ?? [],
    agent_trace: (value.agent_trace ?? []).map((item, index) => ({
      tool: item.tool ?? (item as TraceItem & { step?: string }).step ?? `agent_step_${index + 1}`,
      detail: item.detail ?? "",
      duration_ms: item.duration_ms ?? 0,
    })),
    provider: value.provider ?? "demo",
    resume_profile: {
      graduation_year: profile?.graduation_year ?? null,
      experience_years: profile?.experience_years ?? null,
      education: profile?.education ?? [],
      skills: profile?.skills ?? value.resume_skills ?? [],
      project_count: profile?.project_count ?? 0,
      experience_entry_count: profile?.experience_entry_count ?? 0,
      section_names: profile?.section_names ?? [],
      signals: profile?.signals ?? {},
    },
    recommendations: (value.recommendations ?? []).map((job) => ({
      ...job,
      role_model_score:
        job.role_model_score ??
        (job as JobRecommendation & { role_probability?: number }).role_probability ??
        0,
    })),
    excluded_jobs: value.excluded_jobs ?? [],
    role_scores: value.role_scores ?? value.role_predictions ?? {},
    ranking_method: value.ranking_method ?? "Recommendation details are not available for this older report.",
    catalog_notice: value.catalog_notice ?? "This saved report predates the current job catalog.",
    catalog_size: value.catalog_size ?? 0,
  };
}

export default function Home() {
  const [resume, setResume] = useState("");
  const [job, setJob] = useState("");
  const [graduationYear, setGraduationYear] = useState("");
  const [experienceYears, setExperienceYears] = useState("");
  const [result, setResult] = useState<Analysis | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");
  const [historyError, setHistoryError] = useState("");
  const [apiStatus, setApiStatus] = useState<"checking" | "online" | "offline">("checking");
  const [activeAnalysis, setActiveAnalysis] = useState("");
  const resultsRef = useRef<HTMLElement>(null);
  const resumeFileRef = useRef<HTMLInputElement>(null);

  async function refreshHistory() {
    const response = await fetch(`${API_URL}/api/analyses`, { headers: workspaceHeaders() });
    if (!response.ok) throw new Error("Could not load recent analyses.");
    setHistory(await response.json());
  }

  useEffect(() => {
    let active = true;
    fetch(`${API_URL}/api/health`)
      .then((response) => {
        if (!response.ok) throw new Error("API unavailable");
        return response.json();
      })
      .then(() => active && setApiStatus("online"))
      .catch(() => active && setApiStatus("offline"));
    refreshHistory()
      .then(() => active && setHistoryError(""))
      .catch((reason: unknown) => active && setHistoryError(reason instanceof Error ? reason.message : "History unavailable."));
    return () => { active = false; };
  }, []);

  async function runAnalysis(
    resumeText: string,
    jobText: string,
    eligibility?: { graduationYear?: string; experienceYears?: string },
  ) {
    setError("");
    setLoading(true);
    setResult(null);
    setActiveAnalysis("");
    try {
      const response = await fetch(`${API_URL}/api/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json", ...workspaceHeaders() },
        body: JSON.stringify({
          resume_text: resumeText,
          job_description: jobText,
          ...((eligibility?.graduationYear ?? graduationYear) ? { graduation_year: Number(eligibility?.graduationYear ?? graduationYear) } : {}),
          ...((eligibility?.experienceYears ?? experienceYears) ? { experience_years: Number(eligibility?.experienceYears ?? experienceYears) } : {}),
        }),
      });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail ?? "Analysis failed. Please try again.");
      const analysis = normalizeAnalysis(body);
      setResult(analysis);
      setActiveAnalysis(analysis.id);
      setResume(resumeText);
      setJob(jobText);
      setGraduationYear(analysis.resume_profile.graduation_year?.toString() ?? "");
      setExperienceYears(analysis.resume_profile.experience_years?.toString() ?? "");
      try {
        await refreshHistory();
        setHistoryError("");
      } catch (reason) {
        setHistoryError(reason instanceof Error ? reason.message : "Could not refresh recent analyses.");
      }
      window.setTimeout(() => resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 80);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not reach the analysis API.");
    } finally {
      setLoading(false);
    }
  }

  async function analyze(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    await runAnalysis(resume, job);
  }

  async function runDemo() {
    await runAnalysis(sampleResume, sampleJob, { graduationYear: "2027", experienceYears: "0" });
  }

  async function uploadResume(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;
    setError("");
    setUploading(true);
    try {
      const form = new FormData();
      form.append("file", file);
      const response = await fetch(`${API_URL}/api/resume/parse`, { method: "POST", body: form });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail ?? "Could not read this PDF.");
      setResume(body.text);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not parse this PDF.");
    } finally {
      setUploading(false);
      event.target.value = "";
    }
  }

  async function openAnalysis(id: string) {
    setError("");
    setActiveAnalysis(id);
    try {
      const response = await fetch(`${API_URL}/api/analyses/${id}`, { headers: workspaceHeaders() });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail ?? "Could not open this report.");
      const analysis = normalizeAnalysis(body);
      setResult(analysis);
      setResume("");
      setJob("");
      setGraduationYear(analysis.resume_profile.graduation_year?.toString() ?? "");
      setExperienceYears(analysis.resume_profile.experience_years?.toString() ?? "");
      window.setTimeout(() => resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 80);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not open this report.");
    }
  }

  function startFresh() {
    setResult(null);
    setActiveAnalysis("");
    setResume("");
    setJob("");
    setGraduationYear("");
    setExperienceYears("");
    setError("");
    document.getElementById("analyzer")?.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="#" aria-label="Placement Copilot home">
          <span className="brand-mark"><span /></span>
          <span>placement<span className="brand-light">copilot</span></span>
        </a>
        <div className="topbar-right">
          <span className={`service-status ${apiStatus}`}><i />{apiStatus === "checking" ? "Connecting" : apiStatus === "online" ? "Systems online" : "API offline"}</span>
          <span className="topbar-divider" />
          <span className="topbar-label">AI CAREER WORKSPACE</span>
          <span className="avatar">PC</span>
        </div>
      </header>

      <section className="hero">
        <div className="hero-copy">
          <span className="eyebrow"><i /> YOUR CAREER, WITH A CLEAR SIGNAL</span>
          <h1>Make your next move<br /><span>make sense.</span></h1>
          <p>Evidence-led job matching, skill-gap intelligence, and interview prep — all in one focused workspace.</p>
          <div className="hero-actions">
            <button type="button" className="primary-button" onClick={runDemo} disabled={loading}>
              {loading ? <><span className="spinner" /> Building your readout</> : <>Explore the live demo <span>↗</span></>}
            </button>
            <span className="no-signup">No sign-up · Sample data</span>
          </div>
          <div className="hero-metrics">
            <div><strong>7</strong><span>agent tools</span></div>
            <i />
            <div><strong>2</strong><span>ML signals</span></div>
            <i />
            <div><strong>100%</strong><span>explainable</span></div>
          </div>
        </div>
        <aside className="agent-panel">
          <div className="agent-panel-top"><span className="agent-icon">✳</span><span className="agent-live"><i /> AGENT READY</span></div>
          <span className="agent-panel-label">PLACEMENT INTELLIGENCE</span>
          <h2>More than a<br />keyword checker.</h2>
          <p>A transparent tool-using workflow that connects your experience to a role, then turns gaps into next steps.</p>
          <div className="agent-capabilities">
            <span><i>01</i> Resume signal extraction</span>
            <span><i>02</i> TF-IDF context scoring</span>
            <span><i>03</i> Evidence-based gap plan</span>
          </div>
          <div className="agent-panel-foot"><span>DEMO MODE</span><span>NO RAW TEXT SAVED</span></div>
        </aside>
      </section>

      <div className="workspace-layout">
        <aside className="sidebar">
          <span className="sidebar-title">WORKSPACE</span>
          <a className="nav-item active" href="#analyzer"><span>◫</span> Job analysis <i>↗</i></a>
          <a className="nav-item" href="#recent"><span>◷</span> Recent reports <small>{history.length}</small></a>
          <div className="sidebar-rule" />
          <div className="sidebar-note">
            <span className="sidebar-note-icon">◎</span>
            <strong>Clear signals.<br />No black boxes.</strong>
            <p>Your fit score is based on recognized role skills. Every gap has a practical next step.</p>
          </div>
          <div className="sidebar-stack">
            <span className="sidebar-title">BUILT WITH</span>
            <div><b>ML</b> TF-IDF + cosine similarity</div>
            <div><b>AI</b> Optional LLM insights</div>
            <div><b>API</b> FastAPI + PostgreSQL</div>
          </div>
        </aside>

        <div className="main-column">
          <section className="analyzer-section" id="analyzer">
            <div className="section-heading">
              <div><span className="section-kicker">01 / ROLE MATCH</span><h2>Put the opportunity in focus.</h2><p>Bring your resume and the role. The agent handles the comparison.</p></div>
              <button type="button" className="text-button" onClick={startFresh}>↻ New analysis</button>
            </div>

            <form className="input-card" onSubmit={analyze}>
              <div className="fields">
                <label className="field">
                  <span className="field-title">YOUR EXPERIENCE <span>{resume.length.toLocaleString()} / 20,000</span></span>
                  <textarea value={resume} onChange={(event) => setResume(event.target.value)} minLength={30} maxLength={20000} placeholder="Paste your resume or summarize your skills, projects, and experience..." required />
                  <span className="upload-row">
                    <button type="button" className="upload-button" onClick={() => resumeFileRef.current?.click()} disabled={uploading}>
                      {uploading ? <><span className="spinner dark" /> Reading PDF</> : <>↑ Upload resume PDF</>}
                    </button>
                    <span>Text extraction only · max 8 MB</span>
                    <input ref={resumeFileRef} type="file" accept="application/pdf,.pdf" onChange={uploadResume} hidden />
                  </span>
                </label>
                <label className="field">
                  <span className="field-title">THE ROLE <span>{job.length.toLocaleString()} / 20,000</span></span>
                  <textarea value={job} onChange={(event) => setJob(event.target.value)} minLength={30} maxLength={20000} placeholder="Paste the job description, required skills, and what success looks like..." required />
                  <span className="input-hint">Add the complete posting for the strongest requirement signals.</span>
                </label>
              </div>
              <div className="candidate-controls">
                <span>OPTIONAL ELIGIBILITY FILTERS</span>
                <label>Graduation year<input type="number" min="2000" max="2100" placeholder="From resume" value={graduationYear} onChange={(event) => setGraduationYear(event.target.value)} /></label>
                <label>Experience (years)<input type="number" min="0" max="60" step="0.5" placeholder="From resume" value={experienceYears} onChange={(event) => setExperienceYears(event.target.value)} /></label>
                <small>Leave blank to use values detected in your resume.</small>
              </div>
              {error && <div className="error-box" role="alert">{error}</div>}
              <div className="form-footer">
                <span className="privacy-note"><span>◈</span> Original resume and job text are never saved.</span>
                <button className="analyze-button" type="submit" disabled={loading || uploading || resume.length < 30 || job.length < 30 || apiStatus === "offline"}>
                  {loading ? <><span className="spinner" /> Agent at work</> : <>Run analysis <span>→</span></>}
                </button>
              </div>
            </form>

            <div className="signal-strip">
              <div><span className="signal-icon">⌕</span><span><b>Skill alignment</b><small>Matched requirements ÷ recognized requirements</small></span></div>
              <div><span className="signal-icon">◉</span><span><b>Context similarity</b><small>TF-IDF weighted lexical overlap</small></span></div>
              <div><span className="signal-icon">↗</span><span><b>Personalized next steps</b><small>Plans + practice prompts from role gaps</small></span></div>
            </div>
          </section>

          {result ? (
            <section className="results-section" ref={resultsRef} aria-live="polite">
              <div className="section-heading results-heading">
                <div><span className="section-kicker">02 / YOUR READOUT</span><h2>A stronger way to prepare.</h2><p>Analysis <code>{shortId(result.id)}</code> · {dateLabel(result.created_at)}</p></div>
                <div className="report-actions"><span className="provider-tag">{result.provider} insights</span><button type="button" className="export-button" onClick={() => window.print()}>↓ Export report</button></div>
              </div>

              <div className="result-grid">
                <article className="score-card">
                  <div className="card-overline"><span>SKILL ALIGNMENT</span><span className="score-mark">01</span></div>
                  <div className="score-number">{result.match_score}<span>%</span></div>
                  <div className="score-track"><span style={{ width: `${result.match_score}%` }} /></div>
                  <p>{result.summary}</p>
                  <div className="score-foot"><span>Recognized requirements met</span><b>{result.matched_skills.length} / {result.required_skills.length}</b></div>
                </article>
                <article className="context-card">
                  <div className="card-overline"><span>CONTEXT SIMILARITY</span><span className="score-mark">02</span></div>
                  <div className="context-value">{result.context_similarity}<span>%</span></div>
                  <div className="context-graphic"><span style={{ width: `${result.context_similarity}%` }} /></div>
                  <p>TF-IDF cosine similarity measures shared language across both texts. It complements skill matching; it is not a hiring probability.</p>
                  <div className="score-foot"><span>Signal</span><b>TF-IDF · word + bigram</b></div>
                </article>
              </div>

              <article className="profile-summary">
                <div className="profile-avatar">CV</div>
                <div className="profile-main"><span className="section-kicker">RESUME INTELLIGENCE</span><strong>Profile signals extracted</strong><small>{result.resume_profile.project_count} project entries · {result.resume_profile.experience_entry_count} experience entries · {result.resume_profile.skills.length} normalized skills</small></div>
                <div className="profile-facts">
                  {result.resume_profile.education.map((item, index) => <span key={`${item.degree}-${index}`}>{item.degree}{item.graduation_year ? ` · ${item.graduation_year}` : ""}</span>)}
                  <span>{result.resume_profile.graduation_year ? `Class of ${result.resume_profile.graduation_year}` : "Graduation year not detected"}</span>
                  <span>{result.resume_profile.experience_years !== null ? `${result.resume_profile.experience_years} yrs experience` : "Experience years not detected"}</span>
                </div>
              </article>

              <article className="recommendations-card">
                <div className="content-card-heading">
                  <div><span className="section-kicker">ML JOB RECOMMENDATIONS</span><h3>Opportunities that fit your signal.</h3><p>{result.catalog_notice}</p></div>
                  <span className="evidence-count">{result.recommendations.length} / {result.catalog_size} RANKED</span>
                </div>
                <div className="role-predictions">
                  <span>PROFILE ROLE SCORES · NOT CALIBRATED</span>
                  {Object.entries(result.role_scores).slice(0, 3).map(([role, score]) => <span className="role-prediction" key={role}>{role}<b>{score}%</b></span>)}
                </div>
                <div className="job-list">{result.recommendations.map((item, index) => (
                  <article className="job-card" key={item.id}>
                    <span className="job-rank">{String(index + 1).padStart(2, "0")}</span>
                    <div className="job-main"><span className="job-title">{item.title}</span><span className="job-company">{item.company} <i>·</i> {item.location}</span><span className="job-explanation">{item.explanation[0]}</span></div>
                    <div className="job-score"><strong>{item.match_score}<i>%</i></strong><span>match signal</span></div>
                    <details className="job-detail"><summary>Why this role?</summary><div>{item.explanation.map((reason) => <p key={reason}>{reason}</p>)}<small>Skills {item.skill_coverage}% · Classifier score {item.role_model_score}% · Text similarity {item.context_similarity}%</small></div></details>
                  </article>
                ))}</div>
                <div className="ranking-note"><span>MODEL</span> {result.ranking_method}</div>
                {result.excluded_jobs.length > 0 && <p className="excluded-note">{result.excluded_jobs.length} sample roles were excluded by the graduation-year or experience filter.</p>}
              </article>

              <article className="skills-card">
                <div className="content-card-heading"><div><span className="section-kicker">THE EVIDENCE</span><h3>Where you align — and where to grow.</h3></div><span className="evidence-count">{result.required_skills.length} ROLE SIGNALS</span></div>
                <div className="skills-layout">
                  <div className="skill-column"><span className="skill-column-title"><i className="legend-good" /> ALREADY IN YOUR PROFILE <b>{result.matched_skills.length}</b></span><div className="skill-list">{result.matched_skills.length ? result.matched_skills.map((skill) => <span className="skill-pill good" key={skill}>{skill}<i>✓</i></span>) : <span className="empty-skills">No direct skill matches found yet.</span>}</div></div>
                  <div className="skill-column"><span className="skill-column-title"><i className="legend-gap" /> OPPORTUNITIES TO BUILD <b>{result.missing_skills.length}</b></span><div className="skill-list">{result.missing_skills.length ? result.missing_skills.map((skill) => <span className="skill-pill gap" key={skill}>{skill}<i>↗</i></span>) : <span className="empty-skills">No recognized skill gaps for this role.</span>}</div></div>
                </div>
              </article>

              <article className="plan-card">
                <div className="content-card-heading"><div><span className="section-kicker">03 / YOUR ACTION PLAN</span><h3>Turn the gap into momentum.</h3><p>Small, portfolio-ready actions — ordered into a practical sequence.</p></div><span className="plan-count">{result.plan.length} ACTIONS</span></div>
                {result.plan.length ? <div className="plan-list">{result.plan.map((item, index) => (
                  <div className="plan-row" key={`${item.skill}-${index}`}><span className="plan-index">{String(index + 1).padStart(2, "0")}</span><span className="plan-week">{item.week}</span><div className="plan-copy"><strong>{item.skill}</strong><p>{item.action}</p></div><span className="plan-arrow">↗</span></div>
                ))}</div> : <p className="empty-plan">Your recognized skills cover the listed role requirements. Use the interview prompts below to practice explaining your experience.</p>}
              </article>

              <article className="interview-card">
                <div className="content-card-heading"><div><span className="section-kicker">04 / INTERVIEW STUDIO</span><h3>Walk in with a point of view.</h3><p>Practice prompts grounded in this role’s signals — not generic interview advice.</p></div><span className="interview-icon">✳</span></div>
                <div className="interview-list">{result.interview_prep.map((prompt, index) => (
                  <details className="interview-prompt" key={`${prompt.skill}-${index}`}>
                    <summary><span className="prompt-index">0{index + 1}</span><span>{prompt.question}</span><i>＋</i></summary>
                    <p>{prompt.coach_note}</p>
                  </details>
                ))}</div>
              </article>

              <details className="trace-card">
                <summary><span>◉</span><span><b>Agent execution trace</b><small>Tool names, outputs, and measured latency</small></span><span className="trace-badge">{result.agent_trace.length} TOOLS</span><i className="trace-toggle">＋</i></summary>
                <div className="trace-list">{result.agent_trace.map((item, index) => (
                  <div className="trace-row" key={item.tool}><span className="trace-number">0{index + 1}</span><strong>{item.tool}</strong><span>{item.detail}</span><code>{item.duration_ms.toFixed(1)} ms</code></div>
                ))}</div>
              </details>
              <p className="score-disclaimer">A transparent decision-support tool, not a hiring prediction. Skill matches are based on explicit text evidence and do not assess proficiency or experience quality.</p>
            </section>
          ) : (
            <section className="empty-state" ref={resultsRef}>
              <span className="empty-state-orb">✳</span><span className="section-kicker">YOUR NEXT STEP</span><h2>Clarity beats guesswork.</h2><p>Run a real analysis or explore the live demo to see the complete agent workflow, scored signals, and interview practice prompts.</p><button type="button" className="secondary-button" onClick={runDemo} disabled={loading}>{loading ? "Agent at work…" : "Load recruiter-ready demo →"}</button>
            </section>
          )}

          <section className="history-section" id="recent">
            <div className="section-heading history-heading"><div><span className="section-kicker">YOUR WORKSPACE</span><h2>Recent reports.</h2><p>Analysis results only — original input text is not retained.</p></div><span className="history-total">{history.length} / 20</span></div>
            {historyError && <p className="history-error" role="status">{historyError}</p>}
            {history.length ? <div className="history-list">{history.map((item) => (
              <button type="button" className={`history-row ${activeAnalysis === item.id ? "selected" : ""}`} key={item.id} onClick={() => openAnalysis(item.id)}>
                <span className="history-symbol">↗</span><span className="history-details"><b>Job analysis</b><small>{dateLabel(item.created_at)} · {shortId(item.id)}</small></span><span className="history-score">{item.match_score}<i>%</i></span><span className="history-arrow">→</span>
              </button>
            ))}</div> : <div className="history-empty">Your saved analysis reports will appear here.</div>}
          </section>
        </div>
      </div>
      <footer className="footer"><span>PLACEMENT COPILOT <i>✳</i></span><span>Built for clarity, backed by evidence.</span><a href={`${API_URL}/docs`} target="_blank" rel="noreferrer">API documentation ↗</a></footer>
    </main>
  );
}
