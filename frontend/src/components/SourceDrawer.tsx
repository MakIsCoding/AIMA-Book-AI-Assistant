import { useEffect, useState } from "react";
import { api, pagesLabel, type Equation, type Figure, type SourceMeta } from "../api";
import { ChapterBadge, useBook } from "../book";
import { href } from "../router";
import { Passage } from "./Passage";

type Detail = SourceMeta & { equations: Record<string, Equation>; figures: Record<string, Figure> };

/** Side drawer showing one source passage: where it is, what it says, and a way into the book. */
export function SourceDrawer({ source, onClose }: { source: SourceMeta; onClose: () => void }) {
  const { book } = useBook();
  const [detail, setDetail] = useState<Detail | null>(null);
  const [showPage, setShowPage] = useState(false);

  useEffect(() => {
    let alive = true;
    setDetail(null);
    setShowPage(false);
    api.chunk(source.chunk_id).then((d) => alive && setDetail(d)).catch(() => undefined);
    const esc = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", esc);
    return () => {
      alive = false;
      window.removeEventListener("keydown", esc);
    };
  }, [source.chunk_id, onClose]);

  const s = detail ?? source;
  const firstPage = s.pages[0];
  return (
    <>
      <div className="scrim" onClick={onClose} />
      <aside className="drawer" aria-label="Source passage">
        <header className="drawer-head">
          <div className="drawer-where">
            <ChapterBadge num={s.chapter.number} />
            <div>
              <div className="eyebrow">
                Chapter {s.chapter.number} · {s.chapter.title}
              </div>
              <h3>
                {s.section.number} {s.section.title}
              </h3>
              <div className="muted small">
                {pagesLabel(s.pages)}
                {s.siblings > 1 ? ` · passage ${s.ordinal} of ${s.siblings} in this section` : ""}
              </div>
            </div>
          </div>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Close">
            ✕
          </button>
        </header>
        <div className="drawer-body">
          <Passage chunk={s} equations={detail?.equations} figures={detail?.figures} />
        </div>
        <footer className="drawer-foot">
          <a className="btn primary" href={href(`read/${s.section.id}`)} onClick={onClose}>
            Read this section in the book →
          </a>
          {firstPage && (
            <button type="button" className="btn" onClick={() => setShowPage(!showPage)}>
              {showPage ? "Hide page" : `See page ${firstPage.label}`}
            </button>
          )}
        </footer>
        {showPage && firstPage && <img className="page-img" src={api.pageUrl(book.book_id, firstPage.pdf)} alt={`Page ${firstPage.label} of the book`} />}
      </aside>
    </>
  );
}
