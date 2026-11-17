import { useState } from "react";
import type { Figure } from "../api";

/** A figure, table or algorithm from the book. Algorithms show readable pseudocode; the
 *  original print is one click away. */
export function FigureCard({ fig }: { fig: Figure }) {
  const isCode = fig.kind === "algorithm" && !!fig.text;
  const [showImage, setShowImage] = useState(!isCode);
  const word = fig.kind === "table" ? "Table" : "Figure";
  return (
    <figure className={`fig-card ${fig.kind}`}>
      {isCode && !showImage && <pre className="pseudocode">{fig.text}</pre>}
      {showImage && fig.image_url && <img src={fig.image_url} alt={`${word} ${fig.number}: ${fig.caption}`} loading="lazy" />}
      <figcaption>
        <span className="fig-label">
          {fig.kind === "algorithm" ? "Algorithm · " : ""}
          {word} {fig.number}
        </span>{" "}
        {fig.caption}
        <span className="fig-meta">
          p. {fig.page.label}
          {isCode && (
            <button type="button" className="link" onClick={() => setShowImage(!showImage)}>
              {showImage ? "Show as text" : "Show original"}
            </button>
          )}
        </span>
      </figcaption>
    </figure>
  );
}
