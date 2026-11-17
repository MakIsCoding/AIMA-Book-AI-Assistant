import { useState } from "react";
import { api, emptyFilters, pagesLabel, type QuizResult, type SourceMeta } from "../api";
import { ChapterBadge, useBook } from "../book";
import { Markdown } from "../components/Markdown";
import { Passage } from "../components/Passage";
import { SourceDrawer } from "../components/SourceDrawer";
import { href } from "../router";

const TYPES = [
  { id: "mcq", label: "Multiple choice" },
  { id: "true_false", label: "True / false" },
  { id: "short", label: "Short answer" },
];

export function PracticePage({ initialChapter = "", tab = "quiz" }: { initialChapter?: string; tab?: string }) {
  const { book } = useBook();
  const [chapter, setChapter] = useState(initialChapter);
  const [n, setN] = useState(5);
  const [difficulty, setDifficulty] = useState("mixed");
  const [types, setTypes] = useState(["mcq", "true_false"]);
  const [topic, setTopic] = useState("");
  const [quiz, setQuiz] = useState<QuizResult | null>(null);
  const [exercises, setExercises] = useState<SourceMeta[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const filters = () => {
    const f = emptyFilters();
    f.books = [book.book_id];
    if (chapter) f.chapters = [chapter];
    return f;
  };

  async function makeQuiz() {
    if (!chapter && !topic.trim()) {
      setError("Choose a chapter (or type a topic under More options).");
      return;
    }
    setBusy(true);
    setError("");
    setQuiz(null);
    try {
      const q = await api.quiz({ topic, filters: filters(), n, types, difficulty });
      if (q.not_in_book || !q.questions.length) setError(q.message || "Couldn't make questions from that part of the book.");
      else setQuiz({ ...q, sources: q.sources.map((s, i) => ({ ...s, label: s.label ?? `S${i + 1}` })) });
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function loadExercises() {
    setBusy(true);
    setError("");
    try {
      setExercises(await api.exercises(filters()));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const chapterSelect = (
    <label className="field">
      <span>Chapter</span>
      <select value={chapter} onChange={(e) => { setChapter(e.target.value); setExercises(null); }}>
        <option value="">Choose a chapter…</option>
        {book.chapters.map((c) => (
          <option key={c.id} value={c.number}>
            {c.number}. {c.title}
          </option>
        ))}
      </select>
    </label>
  );

  return (
    <div className="page narrow">
      <h1 className="page-title">Practice</h1>
      <nav className="tabs">
        <a className={tab === "quiz" ? "on" : ""} href={href("practice", { ch: chapter })}>
          Quiz me
        </a>
        <a className={tab === "exercises" ? "on" : ""} href={href("practice/exercises", { ch: chapter })}>
          Book exercises
        </a>
      </nav>

      {tab === "quiz" && !quiz && (
        <div className="panel">
          <p className="muted">Questions are written from the chosen chapter only, and each answer links back to the page it came from.</p>
          {chapterSelect}
          <div className="field">
            <span>How many questions</span>
            <div className="seg">
              {[5, 10, 15].map((v) => (
                <button key={v} type="button" className={n === v ? "on" : ""} onClick={() => setN(v)}>
                  {v}
                </button>
              ))}
            </div>
          </div>
          <div className="field">
            <span>Difficulty</span>
            <div className="seg">
              {["mixed", "easy", "medium", "hard"].map((v) => (
                <button key={v} type="button" className={difficulty === v ? "on" : ""} onClick={() => setDifficulty(v)}>
                  {v[0].toUpperCase() + v.slice(1)}
                </button>
              ))}
            </div>
          </div>
          <details className="more">
            <summary>More options</summary>
            <label className="field">
              <span>Focus on a topic (optional)</span>
              <input value={topic} onChange={(e) => setTopic(e.target.value)} placeholder="e.g. alpha–beta pruning" />
            </label>
            <div className="field">
              <span>Question types</span>
              <div className="checks">
                {TYPES.map((t) => (
                  <label key={t.id} className="check">
                    <input type="checkbox" checked={types.includes(t.id)} onChange={(e) => setTypes(e.target.checked ? [...types, t.id] : types.filter((x) => x !== t.id))} />
                    {t.label}
                  </label>
                ))}
              </div>
            </div>
          </details>
          {error && <div className="notice error">{error}</div>}
          <button className="btn primary wide" type="button" disabled={busy || !types.length} onClick={makeQuiz}>
            {busy ? "Writing your questions…" : "Start quiz"}
          </button>
        </div>
      )}

      {tab === "quiz" && quiz && <Quiz quiz={quiz} onRestart={() => setQuiz(null)} />}

      {tab === "exercises" && (
        <div className="panel">
          <p className="muted">The end-of-chapter exercises exactly as the book prints them.</p>
          {chapterSelect}
          {error && <div className="notice error">{error}</div>}
          <button className="btn primary wide" type="button" disabled={busy || !chapter} onClick={loadExercises}>
            {busy ? "Loading…" : "Show exercises"}
          </button>
        </div>
      )}
      {tab === "exercises" && exercises && (
        <ol className="exercise-list">
          {exercises.length === 0 && <p className="muted">No exercises found for this chapter.</p>}
          {exercises.map((x) => (
            <li key={x.chunk_id}>
              <Passage chunk={x} />
              <div className="muted small">{pagesLabel(x.pages)}</div>
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}

function Quiz({ quiz, onRestart }: { quiz: QuizResult; onRestart: () => void }) {
  const { color } = useBook();
  const [answers, setAnswers] = useState<Record<number, string>>({});
  const [checked, setChecked] = useState<Record<number, boolean>>({});
  const [open, setOpen] = useState<SourceMeta | null>(null);
  const byLabel = new Map(quiz.sources.map((s) => [s.label!, s]));
  const norm = (s?: string) => (s ?? "").trim().toLowerCase().replace(/[.\s]+$/, "");
  const gradable = quiz.questions.filter((q, i) => checked[i] && q.type !== "short");
  const right = quiz.questions.filter((q, i) => checked[i] && q.type !== "short" && norm(answers[i]) === norm(q.answer)).length;
  const finished = quiz.questions.every((_, i) => checked[i]);

  return (
    <div className="quiz">
      <div className="quiz-bar">
        <span>
          {Object.keys(checked).length} of {quiz.questions.length} answered
          {gradable.length > 0 && <> · <strong>{right}/{gradable.length} correct</strong></>}
        </span>
        <button type="button" className="link" onClick={onRestart}>
          New quiz
        </button>
      </div>
      <ol className="questions">
        {quiz.questions.map((q, i) => {
          const isChecked = checked[i];
          const correct = isChecked && q.type !== "short" && norm(answers[i]) === norm(q.answer);
          const options = q.type === "true_false" ? ["True", "False"] : q.options ?? [];
          const src = q.sources.map((l) => byLabel.get(l)).filter(Boolean) as SourceMeta[];
          return (
            <li key={i} className={`question ${isChecked ? (q.type === "short" ? "revealed" : correct ? "right" : "wrong") : ""}`}>
              <div className="q-num">Question {i + 1}</div>
              <Markdown text={q.question} equations={quiz.equations} />
              {options.length > 0 ? (
                <div className="options">
                  {options.map((o, j) => {
                    const chosen = answers[i] === o;
                    const isAnswer = isChecked && norm(o) === norm(q.answer);
                    return (
                      <button
                        key={j}
                        type="button"
                        disabled={isChecked}
                        className={`option ${chosen ? "chosen" : ""} ${isAnswer ? "is-answer" : ""} ${isChecked && chosen && !isAnswer ? "is-wrong" : ""}`}
                        onClick={() => setAnswers({ ...answers, [i]: o })}
                      >
                        <span className="opt-key">{q.type === "true_false" ? "" : String.fromCharCode(65 + j)}</span>
                        <Markdown text={o} />
                      </button>
                    );
                  })}
                </div>
              ) : (
                <textarea rows={2} placeholder="Write your answer, then check it" value={answers[i] ?? ""} disabled={isChecked} onChange={(e) => setAnswers({ ...answers, [i]: e.target.value })} />
              )}
              {!isChecked ? (
                <button type="button" className="btn" disabled={options.length > 0 && !answers[i]} onClick={() => setChecked({ ...checked, [i]: true })}>
                  Check answer
                </button>
              ) : (
                <div className="explain">
                  <div className="verdict">{q.type === "short" ? "Model answer" : correct ? "Correct" : "Not quite"}</div>
                  {q.type === "short" && <Markdown text={q.answer} equations={quiz.equations} />}
                  <Markdown text={q.explanation} equations={quiz.equations} />
                  <div className="from-line">
                    <span className="muted small">From</span>
                    {src.map((s) => (
                      <button key={s.chunk_id} type="button" className="chip-ch" style={{ ["--c" as string]: color(s.chapter.number) }} onClick={() => setOpen(s)}>
                        <ChapterBadge num={s.chapter.number} /> {s.section.number} {s.section.title} · {pagesLabel(s.pages)}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </li>
          );
        })}
      </ol>
      {finished && (
        <div className="panel result">
          <h2>{gradable.length ? `You got ${right} of ${gradable.length}` : "All done"}</h2>
          <button type="button" className="btn primary" onClick={onRestart}>
            Try another quiz
          </button>
        </div>
      )}
      {open && <SourceDrawer source={open} onClose={() => setOpen(null)} />}
    </div>
  );
}
