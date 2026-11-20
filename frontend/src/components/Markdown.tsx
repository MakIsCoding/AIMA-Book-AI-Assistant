import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import type { Equation, Figure } from "../api";
import { EquationCard } from "./EquationCard";
import { FigureCard } from "./FigureCard";

type Props = {
  text: string;
  equations?: Record<string, Equation>;
  figures?: Record<string, Figure>;
  onCite?: (label: string) => void;
  citeColor?: (label: string) => string | undefined;
  citeNumber?: (label: string) => string | undefined; // display number for a source label
  sourceText?: boolean; // book text: turn bare x^{2} / U_{i} notation into math
  keyTerms?: string[]; // highlight the first mention of each key term
};

const BLOCK_RE = /\[\[(eq|fig):([^\]]+)\]\]/g;

function splitProtected(text: string, fn: (plain: string) => string): string {
  return text
    .split(/(\$\$[\s\S]*?\$\$|```[\s\S]*?```|\$[^$\n]+\$)/g)
    .map((part) => (part.startsWith("$") || part.startsWith("```") ? part : fn(part)))
    .join("");
}

/** Bare script notation from the PDF text layer (b^{d+1}, U_i(s)) becomes inline math. */
function mathify(text: string): string {
  return splitProtected(text, (p) =>
    p
      .replace(
        /([A-Za-zα-ωΑ-Ω0-9′)\]]+(?:[\^_](?:\{[^}\s][^}]*\}|[A-Za-z0-9∗*′]))+(?:\([^()\s]{1,20}\))?)/g,
        (m) => `$${m.replace(/∗/g, "*").replace(/′/g, "'")}$`,
      )
      .replace(/\$\$/g, "$ $"), // two adjacent fragments must not form a display-math delimiter
  );
}

function highlightTerms(text: string, terms: string[]): string {
  let out = text;
  for (const t of terms) {
    if (t.length < 3) continue;
    const rx = new RegExp(`(^|[^\\w*])(${t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")})(?=[^\\w]|$)`, "i");
    let done = false;
    out = splitProtected(out, (p) => {
      if (done) return p;
      return p.replace(rx, (_m, pre, word) => {
        done = true;
        return `${pre}**${word}**`;
      });
    });
  }
  return out;
}

export function Markdown({ text, equations = {}, figures = {}, onCite, citeColor, citeNumber, sourceText, keyTerms }: Props) {
  const segments: { kind: "md" | "eq" | "fig"; value: string }[] = [];
  let last = 0;
  for (const m of text.matchAll(BLOCK_RE)) {
    if (m.index! > last) segments.push({ kind: "md", value: text.slice(last, m.index) });
    segments.push({ kind: m[1] as "eq" | "fig", value: m[2] });
    last = m.index! + m[0].length;
  }
  if (last < text.length) segments.push({ kind: "md", value: text.slice(last) });

  return (
    <div className={`prose ${sourceText ? "book-text" : ""}`}>
      {segments.map((s, i) => {
        if (s.kind === "eq") return equations[s.value] ? <EquationCard key={i} eq={equations[s.value]} /> : null;
        if (s.kind === "fig") return figures[s.value] ? <FigureCard key={i} fig={figures[s.value]} /> : null;
        let md = s.value;
        if (sourceText) md = mathify(md);
        if (keyTerms?.length) md = highlightTerms(md, keyTerms);
        // keep a run of citation badges (and the word before it) on one line: "possible ①②③", never "possible ① / ②③"
        md = md
          .replace(/ +(?=\[S\d+\])/g, " ")
          .replace(/(?:\[S\d+\])+/g, (run) => `[cite](#cite-${[...run.matchAll(/S\d+/g)].map((m) => m[0]).join(".")})`);
        return (
          <ReactMarkdown
            key={i}
            remarkPlugins={[remarkGfm, remarkMath]}
            rehypePlugins={[[rehypeKatex, { throwOnError: false, strict: false }]]}
            components={{
              a: ({ href, children }) => {
                if (href?.startsWith("#cite-")) {
                  // one group per run of citations, so the badges never wrap apart
                  return (
                    <span className="cite-group">
                      {href.slice(6).split(".").map((label) => (
                        <button
                          key={label}
                          type="button"
                          className="cite"
                          style={{ ["--c" as string]: citeColor?.(label) }}
                          onClick={() => onCite?.(label)}
                          aria-label={`Source ${citeNumber?.(label) ?? label.slice(1)}`}
                        >
                          {citeNumber?.(label) ?? label.slice(1)}
                        </button>
                      ))}
                    </span>
                  );
                }
                return (
                  <a href={href} target="_blank" rel="noreferrer">
                    {children}
                  </a>
                );
              },
              table: ({ children }) => (
                <div className="table-wrap">
                  <table>{children}</table>
                </div>
              ),
            }}
          >
            {md}
          </ReactMarkdown>
        );
      })}
    </div>
  );
}
