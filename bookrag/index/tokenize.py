"""BM25 tokenizer that understands textbook notation and structure references.

Used for both documents and queries, so "A*", "A* search" and "astar" meet in the same
token, "Equation (17.5)" and "equation 17.5" both produce eq17_5, and "breadth-first"
matches "breadth first" as well as "breadthfirst".
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

try:
    import Stemmer

    _stem = Stemmer.Stemmer("english").stemWord
except Exception:  # pragma: no cover
    def _stem(w: str) -> str:
        return w

STOPWORDS = set("""
a about above after again against all am an and any are as at be because been before being below between both but by
can could did do does doing down during each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just me more most my myself no nor not of off on once only or other our
ours ourselves out over own same she should so some such than that the their theirs them themselves then there these
they this those through to too under until up very was we were what when where which while who whom why will with you
your yours yourself yourselves also us may might must shall would let
""".split())

GREEK = {
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "ϵ": "epsilon", "ζ": "zeta", "η": "eta",
    "θ": "theta", "ϑ": "theta", "ι": "iota", "κ": "kappa", "λ": "lambda", "μ": "mu", "ν": "nu", "ξ": "xi", "π": "pi",
    "ρ": "rho", "σ": "sigma", "τ": "tau", "υ": "upsilon", "φ": "phi", "ϕ": "phi", "χ": "chi", "ψ": "psi", "ω": "omega",
    "Γ": "gamma", "Δ": "delta", "Θ": "theta", "Λ": "lambda", "Ξ": "xi", "Π": "pi", "Σ": "sigma", "Φ": "phi",
    "Ψ": "psi", "Ω": "omega",
}
LATEX_GREEK = re.compile(r"\\(alpha|beta|gamma|delta|epsilon|varepsilon|zeta|eta|theta|vartheta|iota|kappa|lambda|mu|nu|xi|pi|rho|sigma|tau|upsilon|phi|varphi|chi|psi|omega)\b", re.I)

PHRASES = [
    (re.compile(r"\b([a-z]{1,4})\s*\*", re.I), lambda m: f" {m.group(1).lower()}star "),  # A*, IDA*, SMA*
    (re.compile(r"\balpha\s*[-–—]\s*beta\b", re.I), lambda m: " alphabeta "),
    (re.compile(r"\bα\s*[-–—]\s*β"), lambda m: " alphabeta "),
    (re.compile(r"\btd\s*\(\s*(λ|lambda)\s*\)", re.I), lambda m: " tdlambda "),
    (re.compile(r"\btd\s*\(\s*0\s*\)", re.I), lambda m: " tdzero "),
    (re.compile(r"\b(equations?|eqs?\.?)\s*\(?((?:\d+|[A-Z])\.\d+[a-z]?)\)?", re.I), lambda m: f" eq{_n(m.group(2))} equation "),
    (re.compile(r"\((\d+\.\d+[a-z]?)\)"), lambda m: f" eq{_n(m.group(1))} "),
    (re.compile(r"\\tag\{([^}]*)\}"), lambda m: f" eq{_n(m.group(1))} "),
    (re.compile(r"\b(figures?|figs?\.?)\s+((?:\d+|[A-Z])\.\d+)", re.I), lambda m: f" fig{_n(m.group(2))} figure "),
    (re.compile(r"\b(tables?)\s+((?:\d+|[A-Z])\.\d+)", re.I), lambda m: f" tab{_n(m.group(2))} table "),
    (re.compile(r"\b(exercises?)\s+((?:\d+|[A-Z])\.\d+)", re.I), lambda m: f" ex{_n(m.group(2))} exercise "),
    (re.compile(r"\b(sections?|§)\s*((?:\d+|[A-Z])(?:\.\d+)+)", re.I), lambda m: " " + _sec_tokens(m.group(2)) + " section "),
    (re.compile(r"\b(chapter|appendix)\s+(\d+|[A-Z])\b", re.I), lambda m: f" ch{m.group(2).lower()} {m.group(1).lower()} "),
]


def _n(num: str) -> str:
    return num.lower().replace(".", "_")


def _sec_tokens(num: str) -> str:
    parts = num.split(".")
    return " ".join("s" + "_".join(parts[: i + 1]).lower() for i in range(len(parts)))


@lru_cache(maxsize=200_000)
def _stem_cached(w: str) -> str:
    return _stem(w)


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    text = unicodedata.normalize("NFKC", text)
    text = LATEX_GREEK.sub(lambda m: f" {m.group(1).lower().replace('var', '')} ", text)
    for rx, fn in PHRASES:
        text = rx.sub(fn, text)
    text = "".join(f" {GREEK[c]} " if c in GREEK else c for c in text)
    text = text.lower()
    tokens: list[str] = []
    for raw in re.findall(r"[a-z0-9_]+(?:-[a-z0-9_]+)*", text):
        pieces = raw.split("-")
        if len(pieces) > 1:
            tokens.append("".join(pieces))
        for w in pieces:
            if not w or (not keep_stopwords and w in STOPWORDS):
                continue
            if re.fullmatch(r"(eq|fig|tab|ex|s|ch)[0-9a-z_]+", w) and ("_" in w or w.startswith("ch")):
                tokens.append(w)  # structural token, never stemmed
            elif len(w) == 1 and not w.isdigit():
                tokens.append(w)  # single-letter variables (n, h, U) matter in formulas
            else:
                tokens.append(_stem_cached(w))
    return tokens


def structural_tokens(chunk: dict) -> list[str]:
    """Tokens derived from chunk metadata so location queries hit even if the text never says them."""
    out = []
    sec = chunk.get("section_id", "").split(":", 1)[-1]
    if re.match(r"^(?:\d+|[A-Z])(?:\.\d+)*$", sec):
        out.extend(_sec_tokens(sec).split())
    if chunk.get("chapter_number"):
        out.append(f"ch{chunk['chapter_number'].lower()}")
    for e in chunk.get("equation_ids", []):
        num = e.split(":eq:")[-1]
        if re.match(r"^(?:\d+|[A-Z])\.\d+", num):
            out.append("eq" + _n(num.split("@")[0]))
    for f in chunk.get("figure_ids", []):
        kind, num = f.split(":")[-2], f.split(":")[-1].split("@")[0]
        out.append(("tab" if kind == "tab" else "fig") + _n(num))
    for p in chunk.get("pages", []):
        out.append(f"p{p['label']}".lower())
    if chunk.get("kind") == "exercise":
        m = re.search(r"\b((?:\d+|[A-Z])\.\d+)\b", chunk.get("text", ""))
        if m:
            out.append("ex" + _n(m.group(1)))
    return out
