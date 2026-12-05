"""Chat with the support agent in your terminal.

    python -m agent.chat                     # default harness/
    python -m agent.chat --harness harness_v1
    python -m agent.chat --quiet             # hide tool calls
"""

import argparse
import json

from .agent import SupportSession
from .harness import load_harness

DIM, CYAN, YELLOW, RESET = "\033[2m", "\033[36m", "\033[33m", "\033[0m"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--harness", default=None, help="harness folder (default: harness/)")
    p.add_argument("--quiet", action="store_true", help="don't print tool calls")
    args = p.parse_args()

    harness = load_harness(args.harness) if args.harness else load_harness()
    session = SupportSession(harness)
    print(f"{DIM}Kestrel Goods support (Agno) · harness '{harness.name}' · model {harness.config['model']}")
    print(f"Try: 'Hi, I'm maya.fernandes@example.com and want to return my earbuds'. Ctrl+C to quit.{RESET}\n")

    shown = 0
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        reply = session.send(text)
        if not args.quiet:
            for step in session.trace[shown:]:
                if step["type"] == "tool_call":
                    flag = " (error)" if step["is_error"] else ""
                    print(f"{YELLOW}  ⚙ {step['name']}({json.dumps(step['input'])}){flag}{RESET}")
        shown = len(session.trace)
        print(f"{CYAN}agent>{RESET} {reply}\n")

    print(f"\n{DIM}Actions taken: {json.dumps(session.actions, indent=2)}")
    print(f"Usage: {session.usage}{RESET}")


if __name__ == "__main__":
    main()
