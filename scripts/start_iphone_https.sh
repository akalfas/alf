#!/usr/bin/env bash
# Starts Vite dev server (if not already running on :5173) and opens a trusted
# Cloudflare Quick Tunnel (`https://*.trycloudflare.com`) so iOS Safari can access
# `getUserMedia`, `AudioWorklet`, and `WakeLock` without self-signed cert warnings.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WEB_DIR="$ROOT_DIR/web"

cleanup() {
  if [[ -n "${VITE_PID:-}" ]]; then
    kill "$VITE_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if ! lsof -iTCP:5173 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "[Alf HTTPS] Starting Vite dev server on http://127.0.0.1:5173 ..."
  (cd "$WEB_DIR" && npm run dev >/tmp/alf-vite.log 2>&1) &
  VITE_PID=$!
  sleep 1.5
else
  echo "[Alf HTTPS] Reusing running Vite server on port 5173."
fi

echo ""
echo "[Alf HTTPS] Opening Cloudflare HTTPS tunnel for iPhone Safari..."
echo "  Once the https://*.trycloudflare.com URL appears below, open on iPhone:"
echo "    1) Collector (record Indoor + Outdoor):  <URL>/collector.html"
echo "    2) Live 2-Stage Voice Lab with Alf:      <URL>/voice-lab"
echo ""

cd "$WEB_DIR"
npx --yes cloudflared tunnel --url http://127.0.0.1:5173
