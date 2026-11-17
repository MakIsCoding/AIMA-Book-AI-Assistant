import katex from "katex";
import { useMemo, useState } from "react";
import type { Equation } from "../api";

function render(latex: string, number: string) {
  const tag = number && !latex.includes("\\tag") ? ` \\tag{${number}}` : "";
  const attempts = [latex + tag];
  // multi-line OCR output often uses & and \\ without the environment that defines them
  if (/&|\\\\/.test(latex) && !/\\begin\{/.test(latex)) attempts.push(`\\begin{aligned}${latex}\\end{aligned}${tag}`);
  for (const tex of attempts) {
    try {
      return katex.renderToString(tex, { displayMode: true, throwOnError: true, strict: false });
    } catch {
      /* try the next form */
    }
  }
  return null;
}

/** An equation as stored from the book: rendered first, provenance in a quiet footer. */
export function EquationCard({ eq }: { eq: Equation }) {
  const [showOriginal, setShowOriginal] = useState(false);
  const html = useMemo(() => render(eq.latex, eq.number), [eq.latex, eq.number]);
  const original = showOriginal || !html;
  return (
    <figure className="eq-card">
      {original && eq.image_url ? (
        <img className="eq-img" src={eq.image_url} alt={`Equation ${eq.number} as printed on page ${eq.page.label}`} loading="lazy" />
      ) : html ? (
        <div className="eq-body" dangerouslySetInnerHTML={{ __html: html }} />
      ) : (
        <pre className="eq-raw">{eq.text_layer}</pre>
      )}
      <figcaption className="eq-foot">
        <span>
          {eq.number ? `Equation (${eq.number})` : "Equation"} · p. {eq.page.label}
        </span>
        {eq.verified ? (
          <span className="tag ok" title="Every symbol was checked against the book">
            ✓ exact
          </span>
        ) : (
          <span className="tag warn" title="Could not be checked automatically. Compare with the original.">
            check original
          </span>
        )}
        {eq.image_url && html && (
          <button type="button" className="link" onClick={() => setShowOriginal(!showOriginal)}>
            {showOriginal ? "Show typeset" : "Show original"}
          </button>
        )}
      </figcaption>
    </figure>
  );
}
