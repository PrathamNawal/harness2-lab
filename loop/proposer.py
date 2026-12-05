"""The proposer: an LLM that reads the failures and suggests ONE harness edit.

This is the "meta" model in Harness². It never sees the eval checks' answers
directly as rules to copy; it sees what the agent did (tool calls, actions,
replies) and which checks failed, and must explain *why* before editing.

Edits are small find/replace operations, not full rewrites, so every change is
a readable diff and can't silently wipe the harness. What it may edit:
  system_prompt.md   find/replace or append
  memory.md          append a lesson (or find/replace)
  tools.json         a tool's description (never its name or input schema)
config.json (model, tools switched on) is off limits to the proposer.
"""

import json
import os
import re

PROPOSER_MODEL = os.environ.get("PROPOSER_MODEL", "openai/gpt-oss-120b")

SYSTEM = """You improve the HARNESS of a customer-support AI agent. The model is fixed; you may only change the text around it.
You get: the current harness (system prompt, memory, tool descriptions), the eval cases that failed (what the customer said, what the agent did, which checks failed), and edits that were already tried and rejected.

Work like an engineer:
1. Diagnose the single most important root cause shared by the failures. Point to evidence in the traces.
2. Propose ONE focused fix for it. Prefer general rules over rules that name a specific order, customer or test case (the agent will be judged on unseen cases too). Don't break what already passes.
3. Keep edits small. Do not repeat a rejected idea.

Allowed edits (a JSON list, 1 to 3 items):
  {"file": "system_prompt.md", "op": "replace", "find": "<exact existing text>", "replace": "<new text>"}
  {"file": "system_prompt.md", "op": "append", "text": "<new lines>"}
  {"file": "memory.md", "op": "append", "text": "- <a lesson, one line>"}
  {"file": "tools.json", "op": "describe", "tool": "<tool name>", "description": "<full new description>"}
The system prompt must keep the {store_date} placeholder.

Reply with JSON only:
{"diagnosis": "<2-3 sentences: what goes wrong and why>",
 "hypothesis": "<1 sentence: why your change should fix it>",
 "change_summary": "<under 15 words, for a changelog>",
 "edits": [ ... ]}"""


class InvalidProposal(ValueError):
    pass


def failure_report(run: dict, max_reply=500) -> str:
    """A compact, readable summary of failing cases for the proposer (keeps tokens low)."""
    lines = []
    failing = [r for r in run["results"] if not r["all_passed"]]
    passing = [r["id"] for r in run["results"] if r["all_passed"]]
    for r in failing:
        lines.append(f"### Case {r['id']}: {r['description']}  (score {r['score']:.2f})")
        for step in r["trace"]:
            if step["type"] == "user":
                lines.append(f"CUSTOMER: {step['text']}")
            elif step["type"] == "tool_call":
                lines.append(f"  tool {step['name']}({json.dumps(step['input'])[:200]}){' -> ERROR' if step.get('is_error') else ''}")
            elif step["type"] == "assistant":
                lines.append(f"AGENT: {step['text'][-max_reply:]}")
        lines.append(f"Actions taken: {json.dumps(r['actions'])[:400] or 'none'}")
        for c in r["checks"]:
            if not c["passed"]:
                lines.append(f"FAILED CHECK: {c['check']}")
        if r.get("error"):
            lines.append(f"ERROR: {r['error'][:300]}")
        lines.append("")
    lines.append(f"Cases that pass (don't break them): {', '.join(passing) or 'none'}")
    return "\n".join(lines)


def build_prompt(files: dict, run: dict, rejected: list[dict]) -> str:
    tools = {t["name"]: t["description"] for t in json.loads(files["tools.json"])}
    tried = "\n".join(f"- {r['change_summary']} (score {r.get('score')} vs parent {r.get('parent_score')})"
                      for r in rejected) or "none"
    return (f"## Current system_prompt.md\n{files['system_prompt.md']}\n\n"
            f"## Current memory.md\n{files.get('memory.md', '')}\n\n"
            f"## Current tool descriptions\n{json.dumps(tools, indent=1)}\n\n"
            f"## Failing eval cases\n{failure_report(run)}\n\n"
            f"## Already tried and rejected\n{tried}")


def call_llm(system: str, user: str, model: str = PROPOSER_MODEL, client=None) -> tuple[str, dict]:
    """Ask Groq for a JSON proposal. Returns (text, usage)."""
    if client is None:
        from groq import Groq
        client = Groq(max_retries=8)  # waits on 429s using Groq's retry-after header
    resp = client.chat.completions.create(
        model=model, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        response_format={"type": "json_object"}, reasoning_effort="medium", max_completion_tokens=4096,
    )
    u = resp.usage
    return resp.choices[0].message.content, {"input_tokens": u.prompt_tokens, "output_tokens": u.completion_tokens}


def propose(files: dict, run: dict, rejected: list[dict], llm=call_llm) -> dict:
    """Returns {"diagnosis", "hypothesis", "change_summary", "edits", "usage", "prompt"}."""
    prompt = build_prompt(files, run, rejected)
    text, usage = llm(SYSTEM, prompt)
    try:
        p = json.loads(re.sub(r"^```(json)?|```$", "", text.strip()))
    except ValueError as e:
        raise InvalidProposal(f"Proposer did not return JSON: {text[:300]}") from e
    for k in ("diagnosis", "change_summary", "edits"):
        if k not in p:
            raise InvalidProposal(f"Proposal is missing '{k}'.")
    p.setdefault("hypothesis", "")
    p["usage"] = usage
    p["prompt"] = prompt
    return p


def apply_edits(files: dict, edits: list[dict]) -> dict:
    """Apply proposer edits to a copy of the harness files. Raises InvalidProposal if an edit can't apply."""
    if not isinstance(edits, list) or not 1 <= len(edits) <= 3:
        raise InvalidProposal("Proposal must contain 1 to 3 edits.")
    new = dict(files)
    for e in edits:
        f, op = e.get("file"), e.get("op")
        if f in ("system_prompt.md", "memory.md"):
            if op == "replace":
                if not e.get("find") or e["find"] not in new[f]:
                    raise InvalidProposal(f"'find' text not found in {f}: {str(e.get('find'))[:80]!r}")
                new[f] = new[f].replace(e["find"], e.get("replace", ""), 1)
            elif op == "append":
                new[f] = new.get(f, "").rstrip("\n") + "\n" + e["text"].strip("\n") + "\n"
            else:
                raise InvalidProposal(f"Unknown op {op!r} for {f}.")
        elif f == "tools.json" and op == "describe":
            tools = json.loads(new["tools.json"])
            match = [t for t in tools if t["name"] == e.get("tool")]
            if not match:
                raise InvalidProposal(f"No tool named {e.get('tool')!r}.")
            if not e.get("description") or len(e["description"]) > 1024:
                raise InvalidProposal("Tool description must be 1 to 1024 characters.")
            match[0]["description"] = e["description"]
            new["tools.json"] = json.dumps(tools, indent=2) + "\n"
        else:
            raise InvalidProposal(f"Edit not allowed: file={f!r} op={op!r}. Only the prompt, memory and tool descriptions may change.")

    if "{store_date}" not in new["system_prompt.md"]:
        raise InvalidProposal("The system prompt lost its {store_date} placeholder.")
    if len(new["system_prompt.md"]) > len(files["system_prompt.md"]) + 3000:
        raise InvalidProposal("Edit grows the system prompt by over 3,000 characters.")
    return new
