"""Plain HTML privacy policy and terms pages (Google sign-in publishing requires public links)."""
from __future__ import annotations

from html import escape

from .config import settings

STYLE = """
<style>
  :root { color-scheme: light dark; }
  body { margin: 0; padding: 2rem 1.25rem 4rem; font: 16px/1.65 system-ui, -apple-system, "Segoe UI", sans-serif;
         background: #faf8f4; color: #1c1b18; }
  @media (prefers-color-scheme: dark) { body { background: #141517; color: #ece8df; } a { color: #5fbfb3; } }
  main { max-width: 720px; margin: 0 auto; }
  h1 { font: 500 2rem/1.2 Georgia, serif; } h2 { font-size: 1.1rem; margin-top: 2rem; }
  a { color: #0f6b62; } li { margin: .3rem 0; }
</style>
"""


def _contact() -> str:
    return settings.admin_emails[0] if settings.admin_emails else "the site owner"


def privacy_html() -> str:
    c = escape(_contact())
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Privacy policy · Study companion</title>{STYLE}</head><body><main>
<h1>Privacy policy</h1>
<p>This study companion helps you study a textbook. This page explains what it stores and why.</p>
<h2>What we store when you sign in with Google</h2>
<ul>
  <li>Your Google account ID, email address, name and profile picture URL, to identify your account.</li>
  <li>Your settings (for example the colour theme).</li>
  <li>If you choose to save one, your own Gemini API key, stored encrypted and used only for your questions.</li>
  <li>The questions you ask and quizzes you start (your history, up to the latest 500), so you can revisit them.</li>
  <li>Usage records (time, type of request, which AI model answered, whether it succeeded). IP addresses are not
      stored; only an irreversible hash is kept to apply fair-use limits.</li>
</ul>
<p>We never see or store your Google password.</p>
<h2>Questions and answers, to improve the answers</h2>
<p>Every question asked here is kept together with the answer it received, which passages of the book were used, how
long it took, and your rating and comment if you give one (the 👍 / 👎 under each answer). We use this only to find
answers that were wrong, incomplete or unhelpful, and to improve how the service searches the book and writes
answers. It is linked to your account: the site owner can see which account (name and email) asked each question,
to keep the service for genuine users and stop abuse. If you are not signed in, it is stored without any account.
Please don't type personal information into questions.</p>
<p>These records are kept for as long as they help improve the service. Deleting your account deletes them;
clearing your history removes it from your view but not from these records.</p>
<h2>How it is used</h2>
<p>Only to run and improve the service: signing you in, answering your questions, showing your history, improving
answer quality, preventing abuse and understanding overall usage. We do not sell or share your data, and we do not
use it for advertising.</p>
<h2>Services involved</h2>
<ul>
  <li><strong>Google</strong>: sign-in, and the Gemini API, which receives your question together with passages from the book to
      write the answer.</li>
  <li><strong>Neon</strong>: the database that stores the account data above.</li>
  <li><strong>Hugging Face</strong>: hosting of the application.</li>
</ul>
<h2>Your choices</h2>
<ul>
  <li>Clear your history or delete your account at any time from the account menu ("Your questions").
      Deleting the account removes your settings, saved key, history and the questions and answers kept with it.</li>
  <li>To ask for any of your data to be removed or corrected, contact us at the address below.</li>
  <li>Remove a saved Gemini key at any time in Settings.</li>
</ul>
<h2>Contact</h2>
<p>Questions about this policy: {c}.</p>
<p><a href="/">Back to the app</a> · <a href="/terms">Terms of use</a></p>
</main></body></html>"""


def terms_html() -> str:
    c = escape(_contact())
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Terms of use · Study companion</title>{STYLE}</head><body><main>
<h1>Terms of use</h1>
<ul>
  <li>This is a free study aid, provided as is, without warranties. Answers are generated with AI from the book's
      text and can contain mistakes; check important points against the book.</li>
  <li>Use it for personal study. Do not attempt to copy or redistribute the book's content through the service.</li>
  <li>Do not abuse the service (automated scraping, attempts to bypass limits or access other users' data).
      Accounts that do may be blocked.</li>
  <li>The service may change, be limited or stop at any time.</li>
</ul>
<p>Contact: {c}.</p>
<p><a href="/">Back to the app</a> · <a href="/privacy">Privacy policy</a></p>
</main></body></html>"""
