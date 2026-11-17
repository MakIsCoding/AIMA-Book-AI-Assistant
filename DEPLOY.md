# Deploying and updating

Target: an always-on free server (Oracle Cloud Always Free, ARM, 2 CPU / 12 GB RAM as of June 2026),
HTTPS through Cloudflare Tunnel (free, no open ports), Google sign-in for users.

The app needs about **3 GB RAM** (bge-m3 embedder + a small reranker), which rules out 512 MB free tiers
such as Render and Koyeb. Hugging Face Docker Spaces now require a paid plan to create.

## How API keys work

| Who is asking | Key used | Limits |
|---|---|---|
| A signed-in user who saved their own Gemini key | their key (stored encrypted, never shown again) | none |
| A visitor who pasted a key in Settings without signing in | that key (kept only in their browser) | none |
| Everyone else | your `GEMINI_API_KEY` | `RATE_LIMIT_PER_MINUTE` / `RATE_LIMIT_PER_DAY` per user (or per IP) |

When every free model is out of quota, users still get the relevant book passages, without the AI summary.

## 1. One-time: Google sign-in

1. Open https://console.cloud.google.com, create a project (free).
2. **APIs & Services → OAuth consent screen**: External, app name, your email. Add yourself as a test user
   while testing; click **Publish app** when you go live. Only the basic `email`/`profile` scopes are used,
   so no Google review is needed.
3. **APIs & Services → Credentials → Create credentials → OAuth client ID → Web application.**
   *Authorized JavaScript origins*: `http://localhost:8000` and later `https://study.your-domain.com`.
   No redirect URI is needed (the app uses Google's sign-in button and verifies the ID token on the server).
4. Copy the **Client ID** into `.env` as `GOOGLE_CLIENT_ID=...`. The Client ID is not a secret.

Locally, open **http://localhost:8000** (not 127.0.0.1); Google only accepts the origins you listed.

Privacy options in `.env`:
- `REQUIRE_LOGIN=true`: nothing in the book is visible until a user signs in.
- `ALLOWED_EMAILS=a@gmail.com,b@gmail.com` and/or `ALLOWED_DOMAINS=school.edu`: invite-only.

Users can clear their history or delete their account (everything stored for them) from the account menu.

## 2. One-time: the user database (Neon)

Users, settings, encrypted keys, question history and usage stats live in **Neon** (managed Postgres, free
tier). The answer cache stays local on the server, because it is disposable.

1. Sign up at https://neon.tech and create a project (pick the region closest to your server).
2. Click **Connect**, choose the default branch and database, and copy the connection string
   (`postgresql://user:password@...neon.tech/neondb?sslmode=require`).
3. Put it in `.env` as `DATABASE_URL=...`. It is a password: never paste it into chats, issues or commits.
   Tables are created automatically on first start.
4. Set `ADMIN_EMAILS=you@gmail.com` (your Google sign-in email) to see **Admin** in the account menu:
   users, activity, shared-key usage, block/unblock/delete, CSV export.

Without `DATABASE_URL` the app uses a local SQLite file instead (fine for development on your PC).
In Neon's dashboard (**Tables**) you can browse the same data directly.

## 3. One-time: the server

1. Create an Oracle Cloud account. Launch **Compute → Instance**, shape **Ampere A1 (2 OCPU, 12 GB)**,
   Ubuntu 24.04. Add your SSH key. If capacity is unavailable, retry later or try another availability domain.
2. SSH in and install Docker and git:
   ```bash
   curl -fsSL https://get.docker.com | sudo sh && sudo usermod -aG docker $USER && newgrp docker
   sudo apt-get install -y git
   ```
3. Get the code (your GitHub repo):
   ```bash
   git clone https://github.com/<you>/<repo>.git book-study && cd book-study
   ```
4. Copy the built book data from your PC. It is not in git: it contains the book's text. From PowerShell
   on your PC:
   ```powershell
   scp -r "D:\AI Book RAG\data\books" ubuntu@<server-ip>:~/book-study/data/
   ```
5. Create `.env` on the server (`nano .env`), based on `.env.example`:
   ```
   GEMINI_API_KEY=...
   GOOGLE_CLIENT_ID=...
   SESSION_SECRET=<python -c "import secrets; print(secrets.token_urlsafe(48))">
   DATABASE_URL=postgresql://...neon.tech/neondb?sslmode=require
   ADMIN_EMAILS=you@gmail.com
   REQUIRE_LOGIN=true
   SERVE_PDF_PAGES=false
   CORS_ORIGINS=https://study.your-domain.com
   ```
6. Start it: `docker compose up -d --build` (first build ~10 minutes; it bakes the models into the image).
   Check: `curl http://127.0.0.1:8000/api/health`.
7. HTTPS with Cloudflare Tunnel (needs a domain on Cloudflare; free plan is fine):
   ```bash
   sudo mkdir -p --mode=0755 /usr/share/keyrings
   curl -fsSL https://pkg.cloudflare.com/cloudflare-main.gpg | sudo tee /usr/share/keyrings/cloudflare-main.gpg >/dev/null
   echo "deb [signed-by=/usr/share/keyrings/cloudflare-main.gpg] https://pkg.cloudflare.com/cloudflared any main" | sudo tee /etc/apt/sources.list.d/cloudflared.list
   sudo apt-get update && sudo apt-get install -y cloudflared
   cloudflared tunnel login
   cloudflared tunnel create study
   cloudflared tunnel route dns study study.your-domain.com
   sudo cloudflared service install   # after writing ~/.cloudflared/config.yml (below)
   ```
   `~/.cloudflared/config.yml`:
   ```yaml
   tunnel: study
   credentials-file: /home/ubuntu/.cloudflared/<tunnel-id>.json
   ingress:
     - hostname: study.your-domain.com
       service: http://127.0.0.1:8000
     - service: http_status:404
   ```
8. Add `https://study.your-domain.com` to the Google OAuth client's JavaScript origins.
9. Oracle may reclaim Always Free instances that sit idle (very low CPU) for a week. Upgrading the account to
   Pay-As-You-Go keeps the same free allowance at $0 and avoids reclamation; set a $1 budget alert.

## 4. Every update afterwards

On your PC:
1. Make and check the change locally (`start.bat`, open http://localhost:8000).
2. Commit and push with git.
3. **Only if the book data changed** (re-ingested or a new book), upload it again:
   `scp -r "D:\AI Book RAG\data\books" ubuntu@<server-ip>:~/book-study/data/`

On the server:
```bash
cd ~/book-study && bash deploy/update.sh
```
That pulls the code, rebuilds the image, restarts the container and checks health. Users stay signed in and
keep their saved keys and history: those live in the `cache` Docker volume, which updates don't touch.
To roll back: `git checkout <previous-commit> && docker compose up -d --build` (return with `git checkout main`).

## Rights

The ingested data contains the book's full text, equations and figure crops. For a commercially published
textbook, keep the site private (`REQUIRE_LOGIN=true` plus `ALLOWED_EMAILS`/`ALLOWED_DOMAINS`) and keep
`SERVE_PDF_PAGES=false`, or use books whose licence allows sharing.
