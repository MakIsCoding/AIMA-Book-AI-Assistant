import { createContext, useContext } from "react";
import type { BookInfo, ChapterInfo } from "./api";

/** Each Part of the book gets one colour, used everywhere that chapter appears. */
const PART_COLORS = ["#6d5bd0", "#2f7dd1", "#13896f", "#b7791f", "#c2410c", "#be3a6b", "#4d7c0f", "#475569"];

export type BookCtx = {
  book: BookInfo;
  chapter: (num: string) => ChapterInfo | undefined;
  color: (chapterNum: string) => string;
  partOf: (chapterNum: string) => string;
};

export const BookContext = createContext<BookCtx | null>(null);

export function makeBookCtx(book: BookInfo): BookCtx {
  const parts = [...new Set(book.chapters.map((c) => c.part || "Other"))];
  const byNum = new Map(book.chapters.map((c) => [c.number, c]));
  const partOf = (n: string) => byNum.get(n)?.part || "Other";
  return {
    book,
    chapter: (n) => byNum.get(n),
    partOf,
    color: (n) => PART_COLORS[Math.max(0, parts.indexOf(partOf(n))) % PART_COLORS.length],
  };
}

export function useBook(): BookCtx {
  const ctx = useContext(BookContext);
  if (!ctx) throw new Error("BookContext missing");
  return ctx;
}

/** "IV Uncertain knowledge and reasoning" -> { num: "IV", name: "Uncertain knowledge and reasoning" } */
export function splitPart(part: string): { num: string; name: string } {
  const m = part.match(/^([IVXLC]+)\s+(.*)$/);
  return m ? { num: m[1], name: m[2] } : { num: "", name: part };
}

export function ChapterBadge({ num, size = "sm" }: { num: string; size?: "sm" | "lg" }) {
  const { color } = useBook();
  if (!num) return null;
  return (
    <span className={`ch-badge ${size}`} style={{ ["--c" as string]: color(num) }} aria-label={`Chapter ${num}`}>
      {num}
    </span>
  );
}
