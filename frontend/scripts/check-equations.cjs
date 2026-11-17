// QA: render every stored equation the way EquationCard does and report failures.
// Usage: node scripts/check-equations.cjs ../data/books/aima3/equations.json
const katex = require("katex");
const fs = require("fs");

const file = process.argv[2] || "../data/books/aima3/equations.json";
const eqs = JSON.parse(fs.readFileSync(file, "utf8"));

function render(latex, number) {
  const tag = number && !latex.includes("\\tag") ? ` \\tag{${number}}` : "";
  const attempts = [latex + tag];
  if (/&|\\\\/.test(latex) && !/\\begin\{/.test(latex)) attempts.push(`\\begin{aligned}${latex}\\end{aligned}${tag}`);
  let last = "";
  for (const tex of attempts) {
    try {
      katex.renderToString(tex, { displayMode: true, throwOnError: true, strict: false });
      return null;
    } catch (e) {
      last = e.message;
    }
  }
  return last;
}

const bad = [];
for (const e of eqs) {
  const err = render(e.latex, e.number);
  if (err) bad.push({ id: e.eq_id, source: e.latex_source, verified: e.verified, err: err.slice(0, 100) });
}
console.log(`equations: ${eqs.length}, render failures: ${bad.length} (verified among them: ${bad.filter((b) => b.verified).length})`);
for (const b of bad.slice(0, 20)) console.log("-", b.id, b.source, "|", b.err);
