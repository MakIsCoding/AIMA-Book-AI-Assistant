import type { Equation, Figure, SourceMeta } from "../api";
import { FigureCard } from "./FigureCard";
import { Markdown } from "./Markdown";

/** Swap each displayed equation in a passage for its stored, verified equation card. */
function linkEquations(text: string, equations?: Record<string, Equation>): string {
  const eqs = Object.values(equations ?? {}).filter(Boolean);
  const byNum = new Map(eqs.filter((e) => e.number).map((e) => [e.number, e.eq_id]));
  const byLatex = new Map(eqs.map((e) => [e.latex.trim(), e.eq_id]));
  return text.replace(/\$\$\s*([\s\S]*?)\s*\$\$/g, (_m, body: string) => {
    const tag = body.match(/\\tag\{([^}]*)\}/);
    const latex = body.replace(/\\tag\{[^}]*\}/, "").trim();
    const id = (tag && byNum.get(tag[1])) || byLatex.get(latex);
    // display math must sit on its own lines to render as a block
    if (id) return `\n\n[[eq:${id}]]\n\n`;
    const math = /&|\\\\/.test(latex) && !/\\begin\{/.test(latex) ? `\\begin{aligned}${latex}\\end{aligned}` : latex;
    return `\n\n$$\n${math}${tag ? ` \\tag{${tag[1]}}` : ""}\n$$\n\n`;
  });
}

/** One passage of the book, rendered according to what it is. */
export function Passage({ chunk, equations, figures }: { chunk: SourceMeta; equations?: Record<string, Equation>; figures?: Record<string, Figure> }) {
  if (chunk.kind === "figure") {
    const figs = chunk.figure_ids.map((id) => figures?.[id]).filter(Boolean) as Figure[];
    if (figs.length) return <FigureCard fig={figs[0]} />;
  }
  const text = linkEquations(chunk.text, equations);
  if (chunk.kind === "exercise") {
    const m = text.match(/^\s*((?:\d+|[A-Z])\.\d+)\s+([\s\S]*)$/);
    return (
      <div className="exercise">
        <div className="exercise-label">Exercise {m?.[1] ?? ""}</div>
        <Markdown text={m ? m[2] : text} equations={equations} figures={figures} sourceText />
      </div>
    );
  }
  return <Markdown text={text} equations={equations} figures={figures} sourceText keyTerms={chunk.key_terms} />;
}
