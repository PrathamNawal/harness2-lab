#!/usr/bin/env bash
# Put the support agent on a free public URL from your Mac, via a Cloudflare Tunnel.
#
#   ./scripts/share.sh            # uses harness/
#   HARNESS=harness_v1 ./scripts/share.sh
#
# Needs: Python deps installed (pip install -r requirements.txt),
#        cloudflared (brew install cloudflared),
#        GROQ_API_KEY exported (free key from console.groq.com/keys).
# The URL works only while this script runs and your Mac is awake.
set -euo pipefail
cd "$(dirname "$0")/.."

PORT="${PORT:-7777}"
[ -n "${GROQ_API_KEY:-}" ] || echo "Warning: GROQ_API_KEY is not set. Get a free key at https://console.groq.com/keys"
command -v cloudflared >/dev/null || { echo "cloudflared not found. Install it: brew install cloudflared"; exit 1; }

# The URL is public, so every request must carry this key, or anyone could spend your Claude credits.
if [ -z "${OS_SECURITY_KEY:-}" ]; then
  if [ -f .security_key ]; then OS_SECURITY_KEY="$(cat .security_key)"; else
    OS_SECURITY_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
    echo "$OS_SECURITY_KEY" > .security_key && chmod 600 .security_key
  fi
fi
export OS_SECURITY_KEY HOST=127.0.0.1 PORT

python3 -m agent.serve &
AGENT_PID=$!
trap 'kill $AGENT_PID 2>/dev/null' EXIT

for _ in $(seq 1 30); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break; sleep 1; done

echo
echo "Agent running locally on port $PORT."
echo "Security key (paste into os.agno.com when adding the endpoint): $OS_SECURITY_KEY"
echo "Starting Cloudflare Tunnel. Look for the https://<random>.trycloudflare.com URL below."
echo "Ctrl+C stops both."
echo
cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:$PORT"
