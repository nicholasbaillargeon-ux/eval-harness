#!/usr/bin/env bash
# Serve the evalh showcase on http://<this host>:${PORT:-8120}. Re-run to recreate the container.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
docker rm -f evalh-site >/dev/null 2>&1 || true
docker run -d --name evalh-site --restart unless-stopped \
  --user "$(id -u):$(id -g)" \
  -p "${PORT:-8120}:8080" \
  -v "$here/site:/srv/site:ro" \
  -v "$here/deploy/nginx.conf:/etc/nginx/conf.d/default.conf:ro" \
  nginxinc/nginx-unprivileged:1.27-alpine
