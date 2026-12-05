"""Serve the support agent with Agno's AgentOS, so you can chat in a web UI.

    python -m agent.serve                       # default harness/
    python -m agent.serve --harness harness_v1

Then open https://os.agno.com, sign in (free), and add the endpoint
http://localhost:7777. Your data and API key stay on your machine; the web UI
talks to this local server from your browser.

Note: all UI chats share one mock backend here, so the action log printed at
/actions covers every chat since the server started.

Deployed (Docker / Cloudflare Containers) it is configured by env vars instead:
  HARNESS           harness folder (default harness/)
  HOST, PORT        default localhost / 7777 (the container uses 0.0.0.0 / 8080)
  OS_SECURITY_KEY   if set, every AgentOS route (and /actions) needs
                    "Authorization: Bearer <key>". Always set it on a public URL.
"""

import argparse
import os
import secrets

from fastapi import Header, HTTPException

from agno.os import AgentOS

from .agent import build_agent
from .backend import StoreBackend
from .harness import load_harness

parser = argparse.ArgumentParser()
parser.add_argument("--harness", default=os.getenv("HARNESS"))
parser.add_argument("--host", default=os.getenv("HOST", "localhost"))
parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "7777")))
args, _ = parser.parse_known_args()

harness = load_harness(args.harness) if args.harness else load_harness()
backend = StoreBackend()
agent = build_agent(harness, backend)
agent.id = "kestrel-support"

agent_os = AgentOS(name="Kestrel Goods support", agents=[agent])
app = agent_os.get_app()


@app.get("/actions")
def actions(authorization: str | None = Header(default=None)):
    """Everything the agent has done (returns, cancellations, ...) since startup."""
    key = os.getenv("OS_SECURITY_KEY")
    if key and not secrets.compare_digest(authorization or "", f"Bearer {key}"):
        raise HTTPException(status_code=401, detail="Missing or wrong security key")
    return backend.actions


if __name__ == "__main__":
    agent_os.serve(app="agent.serve:app", host=args.host, port=args.port)
