import { useEffect, useMemo, useState } from "react";
import { api, type ReadPage as ReadData, type SectionBrief } from "../api";
import { ChapterBadge, splitPart, useBook } from "../book";
import { Passage } from "../components/Passage";
import { href } from "../router";
import { FormulasPanel, GlossaryPanel } from "./Reference";

/* ------------------------------------------------------------------ contents */
export function ContentsPage({ tab }: { tab: string }) {
  const { book, color } = useBook();
  const parts = useMemo(() => {
    const m = new Map<string, typeof book.chapters>();
    for (const c of book.chapters) m.set(c.part || "Other", [...(m.get(c.part || "Other") ?? []), c]);
    return [...m.entries()];
  }, [book]);
  return (
    <div className="page">
      <h1 className="page-title">The book</h1>
      <nav className="tabs" aria-label="Book sections">
        <a className={tab === "" ? "on" : ""} href={href("read")}>
          Chapters
        </a>
        <a className={tab === "formulas" ? "on" : ""} href={href("read/formulas")}>
          Formulas
        </a>
        <a className={tab === "glossary" ? "on" : ""} href={href("read/glossary")}>
          Key terms
        </a>
      </nav>
      {tab === "formulas" && <FormulasPanel />}
      {tab === "glossary" && <GlossaryPanel />}
      {tab === "" &&
        parts.map(([part, chapters]) => {
          const { num, name } = splitPart(part);
          return (
            <section key={part} className="part" style={{ ["--c" as string]: color(chapters[0].number) }}>
              <h2 className="part-head">
                {num && <span className="part-num">Part {num}</span>}
                {name}
              </h2>
              <ol className="chapter-list">
                {chapters.map((c) => (
                  <li key={c.id}>
                    <a className="chapter-row" href={href(`read/${c.id}`)}>
                      <ChapterBadge num={c.number} size="lg" />
                      <span className="chapter-text">
                        <span className="chapter-title">{c.title}</span>
                        {c.epigraph && <span className="chapter-epi">{c.epigraph}</span>}
                      </span>
                      <span className="chapter-pages">p. {c.start?.label}</span>
                    </a>
                  </li>
                ))}
              </ol>
            </section>
          );
        })}
    </div>
  );
}

/* ------------------------------------------------------------------ reader */
export function ReaderPage({ sectionId }: { sectionId: string }) {
  const { book, color, chapter: chapterInfo } = useBook();
  const [data, setData] = useState<ReadData | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let alive = true;
    setData(null);
    setError("");
    api.read(book.book_id, sectionId).then((d) => alive && setData(d)).catch((e) => alive && setError(e.message));
    return () => {
      alive = false;
    };
  }, [book.book_id, sectionId]);

  useEffect(() => {
    if (data && data.target !== data.unit.id) {
      document.getElementById(anchor(data.target))?.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }, [data]);

  if (error) return <div className="page notice error">{error}</div>;
  if (!data) return <div className="page thinking"><span className="dot" />Opening…</div>;

  const u = data.unit;
  const chNum = data.chapter?.number ?? "";
  const isChapter = u.level === 1;
  const c = color(chNum);
  const { num: partNum, name: partName } = splitPart(u.part || chapterInfo(chNum)?.part || "");
  const chapterSections = isChapter ? data.sections : [];

  return (
    <div className="reader" style={{ ["--c" as string]: c }}>
      <article className="reader-main">
        <nav className="crumbs" aria-label="Location in the book">
          <a href={href("read")}>Contents</a>
          {partName && <span>Part {partNum} · {partName}</span>}
          {!isChapter && data.chapter && (
            <a href={href(`read/${data.chapter.id}`)}>
              Chapter {data.chapter.number} · {data.chapter.title}
            </a>
          )}
        </nav>

        <header className="reader-head">
          {isChapter ? (
            <>
              <div className="chapter-kicker">Chapter {u.number}</div>
              <h1>{u.title}</h1>
              {u.epigraph && <p className="epigraph">{u.epigraph}</p>}
            </>
          ) : (
            <>
              <div className="section-kicker">{u.number ? `Section ${u.number}` : `Chapter ${chNum}`}</div>
              <h1>{u.title}</h1>
            </>
          )}
          <div className="reader-meta">
            <span>{u.start && u.end ? (u.start.label === u.end.label ? `Page ${u.start.label}` : `Pages ${u.start.label}–${u.end.label}`) : ""}</span>
            <a className="link" href={href("ask", { mode: "notes", sec: u.id, q: `Study notes: ${u.number} ${u.title}` })}>
              Summarize {isChapter ? "chapter" : "section"}
            </a>
            <a className="link" href={href("practice", { ch: chNum })}>
              Quiz me
            </a>
          </div>
        </header>

        {data.blocks.map((b) => (
          <section key={b.section.id} id={anchor(b.section.id)} className="read-block">
            {b.section.id !== u.id && (
              <h2 className={`sub-h level-${b.section.level}`}>
                <span className="sub-num">{b.section.number}</span> {b.section.title}
              </h2>
            )}
            {b.chunks.map((ch) => (
              <div key={ch.chunk_id} className="read-chunk">
                <Passage chunk={ch} equations={data.equations} figures={data.figures} />
              </div>
            ))}
          </section>
        ))}

        {chapterSections.length > 0 && (
          <section className="in-chapter">
            <h2>In this chapter</h2>
            <ol>
              {chapterSections.map((s) => (
                <li key={s.id}>
                  <a href={href(`read/${s.id}`)}>
                    <span className="sub-num">{s.number}</span>
                    <span>{s.title}</span>
                    <span className="muted small">p. {s.start?.label}</span>
                  </a>
                </li>
              ))}
            </ol>
          </section>
        )}

        <PrevNext prev={data.prev} next={data.next} />
      </article>

      {data.outline.length > 1 && (
        <aside className="outline" aria-label="On this page">
          <div className="eyebrow">On this page</div>
          <ul>
            {data.outline.map((s) => (
              <li key={s.id} className={`level-${s.level}`}>
                <a href={`#${anchor(s.id)}`} onClick={(e) => { e.preventDefault(); document.getElementById(anchor(s.id))?.scrollIntoView({ behavior: "smooth" }); }}>
                  <span className="sub-num">{s.number}</span> {s.title}
                </a>
              </li>
            ))}
          </ul>
        </aside>
      )}
    </div>
  );
}

function PrevNext({ prev, next }: { prev: SectionBrief | null; next: SectionBrief | null }) {
  const label = (s: SectionBrief) => (s.level === 1 ? `Chapter ${s.number} · ${s.title}` : `${s.number} ${s.title}`);
  return (
    <nav className="prevnext" aria-label="Continue reading">
      {prev ? (
        <a className="pn prev" href={href(`read/${prev.id}`)}>
          <span className="pn-dir">← Previous</span>
          <span className="pn-title">{label(prev)}</span>
        </a>
      ) : <span />}
      {next && (
        <a className="pn next" href={href(`read/${next.id}`)}>
          <span className="pn-dir">Next →</span>
          <span className="pn-title">{label(next)}</span>
        </a>
      )}
    </nav>
  );
}

function anchor(id: string) {
  return "s-" + id.replace(/[^A-Za-z0-9]+/g, "-");
}
