const form = document.querySelector("#question-form");
const questionInput = document.querySelector("#question-input");
const askButton = document.querySelector("#ask-button");
const statusMessage = document.querySelector("#status-message");
const answerSection = document.querySelector("#answer-section");
const emptyState = document.querySelector("#empty-state");
const loadingSkeleton = document.querySelector("#loading-skeleton");
const answerText = document.querySelector("#answer-text");
const answerStatus = document.querySelector("#answer-status");
const citationsList = document.querySelector("#citations-list");
const practiceSection = document.querySelector("#practice-section");
const practiceList = document.querySelector("#practice-list");
const copyAnswerBtn = document.querySelector("#copy-answer-btn");
const themeToggle = document.querySelector("#theme-toggle");
const indexStatusText = document.querySelector("#index-status-text");
const indexIndicator = document.querySelector("#index-indicator");
const historySection = document.querySelector("#history-section");
const historyList = document.querySelector("#history-list");

// Session history cache: question -> answerPayload
const sessionHistory = new Map();
let currentRawMarkdown = "";

// Configure Marked options
if (typeof marked !== "undefined") {
  marked.setOptions({
    gfm: true,
    breaks: true,
    smartypants: true,
  });
}

// KaTeX render options
const katexOptions = {
  delimiters: [
    { left: "$$", right: "$$", display: true },
    { left: "\\[", right: "\\]", display: true },
    { left: "$", right: "$", display: false },
    { left: "\\(", right: "\\)", display: false },
  ],
  throwOnError: false,
};

function renderMathInElementSafely(el) {
  if (typeof renderMathInElement === "function" && el) {
    try {
      renderMathInElement(el, katexOptions);
    } catch (e) {
      console.warn("KaTeX render error:", e);
    }
  }
}

function addText(parent, tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  element.textContent = text;
  parent.append(element);
  return element;
}

function renderCitation(citation) {
  const card = document.createElement("article");
  card.className = "citation-card";
  const meta = document.createElement("div");
  meta.className = "citation-meta";
  addText(meta, "div", "citation-path", citation.breadcrumb);
  addText(meta, "div", "citation-pages", `BOOK PAGES: ${citation.pages.join(", ")}`);
  card.append(meta);

  if (citation.key_quote_or_formula) {
    const quoteEl = document.createElement("blockquote");
    quoteEl.className = "citation-quote";
    quoteEl.textContent = citation.key_quote_or_formula;
    card.append(quoteEl);
    renderMathInElementSafely(quoteEl);
  }

  if (citation.image_paths && citation.image_paths.length) {
    const images = document.createElement("div");
    images.className = "citation-images";
    for (const sourceImage of citation.images || []) {
      const figure = document.createElement("figure");
      figure.className = "citation-figure";
      const image = document.createElement("img");
      image.src = sourceImage.url;
      image.alt = sourceImage.alt;
      image.loading = "lazy";
      image.addEventListener("error", () => figure.remove(), { once: true });
      figure.append(image);
      addText(figure, "figcaption", "image-caption", `SOURCE PAGE ${sourceImage.page}`);
      images.append(figure);
    }
    if (images.childElementCount) card.append(images);
  }
  return card;
}

function renderAnswer(response) {
  currentRawMarkdown = response.explanation_markdown || "";

  // Render Markdown securely
  if (typeof marked !== "undefined" && typeof DOMPurify !== "undefined") {
    const rawHtml = marked.parse(currentRawMarkdown);
    answerText.innerHTML = DOMPurify.sanitize(rawHtml);
  } else {
    answerText.textContent = currentRawMarkdown;
  }

  // Render mathematical notation with KaTeX
  renderMathInElementSafely(answerText);

  // Status indicator
  answerStatus.textContent = response.is_answered_by_book ? "GROUNDED IN TEXTBOOK" : "NOT FOUND IN RETRIEVED TEXT";
  answerStatus.classList.toggle("unanswered", !response.is_answered_by_book);

  // Citations
  citationsList.replaceChildren(...(response.citations || []).map(renderCitation));

  // Practice questions
  practiceList.replaceChildren();
  for (const question of response.practice_questions || []) {
    const li = addText(practiceList, "li", "", question);
    renderMathInElementSafely(li);
  }
  practiceSection.hidden = !response.practice_questions || response.practice_questions.length === 0;

  // Reveal answer view
  loadingSkeleton.hidden = true;
  answerSection.hidden = false;
  emptyState.hidden = true;
}

function updateHistoryList() {
  if (sessionHistory.size === 0) {
    historySection.hidden = true;
    return;
  }
  historySection.hidden = false;
  historyList.replaceChildren();

  const keys = Array.from(sessionHistory.keys()).reverse();
  keys.forEach((q, idx) => {
    const item = document.createElement("button");
    item.type = "button";
    item.className = "history-item";
    item.innerHTML = `<span class="history-bullet">&bull;</span><span class="history-text">${q}</span>`;
    item.addEventListener("click", () => {
      questionInput.value = q;
      renderAnswer(sessionHistory.get(q));
    });
    historyList.append(item);
  });
}

async function ask(question) {
  const cleanedQuestion = question.trim();
  if (cleanedQuestion.length < 3) return;

  questionInput.value = cleanedQuestion;

  // Check in-memory session cache
  if (sessionHistory.has(cleanedQuestion)) {
    renderAnswer(sessionHistory.get(cleanedQuestion));
    statusMessage.textContent = "Loaded from current session history.";
    setTimeout(() => { statusMessage.textContent = ""; }, 2500);
    return;
  }

  askButton.disabled = true;
  statusMessage.textContent = "";
  emptyState.hidden = true;
  answerSection.hidden = true;
  loadingSkeleton.hidden = false;

  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: cleanedQuestion }),
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "The answer request failed.");
    }

    sessionHistory.set(cleanedQuestion, payload);
    updateHistoryList();
    renderAnswer(payload);
    statusMessage.textContent = "";
  } catch (error) {
    loadingSkeleton.hidden = true;
    statusMessage.textContent = error.message || "Could not reach the study service.";
    answerSection.hidden = true;
    emptyState.hidden = false;
  } finally {
    askButton.disabled = false;
  }
}

// Copy Answer Button
if (copyAnswerBtn) {
  copyAnswerBtn.addEventListener("click", async () => {
    if (!currentRawMarkdown) return;
    try {
      await navigator.clipboard.writeText(currentRawMarkdown);
      const label = copyAnswerBtn.querySelector("span");
      const prev = label.textContent;
      label.textContent = "Copied!";
      setTimeout(() => { label.textContent = prev; }, 1800);
    } catch (e) {
      console.warn("Clipboard copy failed:", e);
    }
  });
}

// Form Handlers
form.addEventListener("submit", (event) => {
  event.preventDefault();
  ask(questionInput.value);
});

questionInput.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    form.requestSubmit();
  }
});

for (const button of document.querySelectorAll(".quick-question")) {
  button.addEventListener("click", () => ask(button.dataset.question));
}

// Dark Mode Toggle
function initTheme() {
  const saved = localStorage.getItem("aima-theme");
  const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  if (saved === "dark" || (!saved && prefersDark)) {
    document.documentElement.setAttribute("data-theme", "dark");
  } else {
    document.documentElement.setAttribute("data-theme", "light");
  }
}

if (themeToggle) {
  themeToggle.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme");
    const next = current === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("aima-theme", next);
  });
}

initTheme();

// Live Health Check
async function checkIndexHealth() {
  try {
    const res = await fetch("/health");
    if (res.ok) {
      const data = await res.json();
      if (data.status === "ok") {
        indexStatusText.textContent = "ONLINE & READY";
        indexIndicator.classList.add("healthy");
        return;
      }
    }
  } catch (e) {
    // server might still be warming up
  }
  indexStatusText.textContent = "OFFLINE";
  indexIndicator.classList.remove("healthy");
}

checkIndexHealth();
