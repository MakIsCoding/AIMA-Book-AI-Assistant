#!/usr/bin/env bash
# Update the live site: pull the latest code, rebuild, restart, check health.
# User accounts, saved keys and the answer cache live in the Docker volume and are kept.
set -euo pipefail
cd "$(dirname "$0")/.."
git pull --ff-only
docker compose up -d --build
for i in $(seq 1 60); do
  if curl -fs http://127.0.0.1:8000/api/health >/dev/null; then
    echo "Live: $(git log -1 --format='%h %s')"
    docker image prune -f >/dev/null
    exit 0
  fi
  sleep 5
done
echo "Health check failed. Logs:"; docker compose logs --tail 80 app; exit 1
