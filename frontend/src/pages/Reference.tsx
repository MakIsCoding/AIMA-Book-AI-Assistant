import { useEffect, useState } from "react";
import { api, type Equation, type GlossaryEntry } from "../api";
import { ChapterBadge, useBook } from "../book";
import { EquationCard } from "../components/EquationCard";
import { Markdown } from "../components/Markdown";
import { href } from "../router";

export function FormulasPanel() {
  const { book } = useBook();
  const [chapter, setChapterRaw] = useState("");
  const [q, setQ] = useState("");
  const [all, setAll] = useState(false); // whole book: numbered equations; one chapter: every equation
  const setChapter = (c: string) => {
    setChapterRaw(c);
    setAll(!!c);
  };
  const [items, setItems] = useState<Equation[] | null>(null);

  useEffect(() => {
    setItems(null);
    const t = setTimeout(() => api.equations(book.book_id, { chapter, numbered: !all, q }).then(setItems).catch(() => setItems([])), 200);
    return () => clearTimeout(t);
  }, [book.book_id, chapter, q, all]);

  return (
    <div className="ref">
      <div className="toolbar">
        <select value={chapter} onChange={(e) => setChapter(e.target.value)} aria-label="Chapter">
          <option value="">All chapters</option>
          {book.chapters.map((c) => (
            <option key={c.id} value={c.number}>
              Chapter {c.number}: {c.title}
            </option>
          ))}
        </select>
        <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Find a formula (e.g. utility, γ, 17.5)" />
        <label className="check">
          <input type="checkbox" checked={!all} onChange={(e) => setAll(!e.target.checked)} /> Numbered equations only
        </label>
      </div>
      {items === null ? (
        <div className="thinking"><span className="dot" />Loading…</div>
      ) : items.length === 0 ? (
        <p className="muted">{all ? "No equations match." : "No numbered equations here. Untick “Numbered equations only” to see all of them."}</p>
      ) : (
        <div className="formula-list">
          {items.slice(0, 150).map((e) => (
            <div key={e.eq_id} className="formula-item">
              <a className="formula-where" href={href(`read/${e.section_id}`)}>
                {e.section_number} {e.section_title}
              </a>
              <EquationCard eq={e} />
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function GlossaryPanel() {
  const { book } = useBook();
  const [q, setQ] = useState("");
  const [items, setItems] = useState<GlossaryEntry[] | null>(null);
  useEffect(() => {
    const t = setTimeout(() => api.glossary(book.book_id, q).then(setItems).catch(() => setItems([])), 200);
    return () => clearTimeout(t);
  }, [book.book_id, q]);
  return (
    <div className="ref">
      <div className="toolbar">
        <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Find a key term (e.g. heuristic, utility, entropy)" autoFocus />
      </div>
      <p className="muted small">These are the terms the book itself highlights in its margins, each with the sentence that introduces it.</p>
      {items === null && <div className="thinking"><span className="dot" />Loading…</div>}
      <dl className="terms">
        {items?.slice(0, 300).map((t) => {
          const o = t.occurrences[0];
          const ch = o.section.split(".")[0].replace(/[^0-9A-Z]/g, "");
          return (
            <div key={t.term} className="term">
              <dt>{t.term}</dt>
              <dd>
                <Markdown text={o.sentence} sourceText />
                <span className="term-where">
                  <ChapterBadge num={ch} /> §{o.section} · p. {o.page.label} ·{" "}
                  <a href={href(`read/${o.section_id}`)}>read</a> ·{" "}
                  <a href={href("ask", { q: `What is ${t.term}?` })}>explain</a>
                </span>
              </dd>
            </div>
          );
        })}
      </dl>
    </div>
  );
}
