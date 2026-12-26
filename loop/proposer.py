"""The proposer: an LLM that reads the failures and suggests a few different harness edits.

It sees what the agent did and the facts its tools returned, grouped by what went
wrong, and must write general policy rules. Edits are small find/replace operations:
  system_prompt.md   find/replace or append
  memory.md          append a lesson (or find/replace)
  tools.json         a tool's description (never its name or input schema)
config.json (model, tools switched on) is off limits, and so is any new text that
names a customer, email, order or product from the store data.

PROPOSER_URL (an OpenAI-compatible /v1 address) and PROPOSER_MODEL choose who does
this job; without PROPOSER_URL it is Groq.
"""

import json
import os
import re
from pathlib import Path

PROPOSER_URL = os.environ.get("PROPOSER_URL", "").rstrip("/")
PROPOSER_MODEL = os.environ.get("PROPOSER_MODEL", "gpt-oss-20b" if PROPOSER_URL else "openai/gpt-oss-120b")
DATA = Path(__file__).resolve().parent.parent / "data"

SYSTEM = """You improve the HARNESS of a customer-support AI agent. The model is fixed; you may only change the text around it.
You get: the current harness, how the failures group together, what each failing conversation looked like (including the facts the agent's tools returned), and edits already tried and rejected.

Work like an engineer:
1. Diagnose the root causes. Compare what the tools told the agent with what it then did.
2. Propose DIFFERENT candidate fixes, each a separate idea that will be tested on its own.
3. Write general policy rules. Never name a customer, email address, order id, product or SKU: the agent is judged on other cases, and such edits are thrown away.
4. Keep edits small, don't break what passes, don't repeat a rejected idea.

Allowed edits (1 to 3 per candidate):
  {"file": "system_prompt.md", "op": "replace", "find": "<exact existing text>", "replace": "<new text>"}
  {"file": "system_prompt.md", "op": "append", "text": "<new lines>"}
  {"file": "memory.md", "op": "append", "text": "- <a rule, one line>"}
  {"file": "tools.json", "op": "describe", "tool": "<tool name>", "description": "<full new description>"}
The system prompt must keep the {store_date} placeholder.

Reply with JSON only:
{"diagnosis": "<2-3 sentences>",
 "candidates": [{"hypothesis": "<1 sentence>", "change_summary": "<under 15 words>", "edits": [ ... ]}]}"""


class InvalidProposal(ValueError):
    pass


class QuotaExceeded(RuntimeError):
    """The proposer (or agent) model can't be called right now: quota or server down. Resume later."""


def is_quota(err) -> bool:
    text = f"{type(err).__name__}: {err}"
    return bool(re.search(r"429|rate.?limit|quota|per day|\bTPD\b|\bRPD\b|DailyLimit|Connection ?Error|ConnectError|"
                          r"Connection refused|Timeout|503|overloaded", text, re.I))


# ----- what the proposer is shown -----

def _group_key(check: dict) -> str:
    m = re.search(r'"type": "(\w+)"', check["check"])
    return f"{check.get('kind', 'check')}: {m.group(1) if m else check['check']}"


def failure_report(run: dict, max_cases=8, max_reply=400, max_fact=900) -> str:
    """run["results"] holds one result per case per repeat."""
    by_case: dict = {}
    for r in run["results"]:
        by_case.setdefault(r["id"], []).append(r)
    failing = {c: rs for c, rs in by_case.items() if not all(r["all_passed"] for r in rs)}
    passing = [c for c in by_case if c not in failing]

    groups: dict = {}
    for c, rs in failing.items():
        for r in rs:
            for k in r["checks"]:
                if not k["passed"]:
                    groups.setdefault(_group_key(k), set()).add(c)
    lines = ["Failures grouped by what went wrong (cases affected):"]
    lines += [f"- {k}: {len(v)} case(s): {', '.join(sorted(v))}" for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1]))]
    lines.append("")

    seen_facts: set = set()
    worst = sorted(failing, key=lambda c: sum(r["all_passed"] for r in failing[c]) / len(failing[c]))[:max_cases]
    for c in worst:
        rs = failing[c]
        r = next(x for x in rs if not x["all_passed"])
        lines.append(f"### Case {c}: {r.get('description', '')} (failed {sum(not x['all_passed'] for x in rs)} of {len(rs)} tries)")
        for s in r["trace"]:
            if s["type"] == "user":
                lines.append(f"CUSTOMER: {s['text']}")
            elif s["type"] == "assistant":
                lines.append(f"AGENT: {s['text'][-max_reply:]}")
            elif s["type"] == "tool_call":
                lines.append(f"  tool {s['name']}({json.dumps(s.get('input'))[:200]}){' -> ERROR' if s.get('is_error') else ''}")
                out = str(s.get("output") or "")[:max_fact]
                if out and out not in seen_facts:
                    seen_facts.add(out)
                    lines.append(f"    returned: {out}")
        lines.append(f"Actions taken: {json.dumps(r.get('actions'))[:300]}")
        lines += [f"FAILED CHECK: {k['check']}" for k in r["checks"] if not k["passed"]]
        lines.append("")
    lines.append(f"Cases that pass (don't break them): {', '.join(passing) or 'none'}")
    return "\n".join(lines)


def build_prompt(files: dict, run: dict, rejected: list[dict], n: int) -> str:
    tools = {t["name"]: t["description"] for t in json.loads(files["tools.json"])}
    tried = "\n".join(f"- {r['change_summary']}: {r.get('why', 'rejected')}"
                      + (f" It broke: {', '.join(r['broke'])}." if r.get("broke") else "")
                      for r in rejected[-8:]) or "none"
    return (f"## Current system_prompt.md\n{files['system_prompt.md']}\n\n"
            f"## Current memory.md\n{files.get('memory.md', '')}\n\n"
            f"## Current tool descriptions\n{json.dumps(tools, indent=1)}\n\n"
            f"## Failing eval cases\n{failure_report(run)}\n\n"
            f"## Already tried and rejected\n{tried}\n\n"
            f"Give {n} different candidates.")


# ----- calling the model and reading its answer -----

def call_llm(system: str, user: str, model: str = PROPOSER_MODEL, client=None, url: str = PROPOSER_URL) -> tuple[str, dict]:
    """Ask for a JSON proposal. Returns (text, usage)."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        if url and client is None:
            import httpx
            resp = httpx.post(f"{url}/chat/completions", timeout=7200, json={"chat_template_kwargs": {"reasoning_effort": "low"},
                "model": model, "messages": messages, "response_format": {"type": "json_object"},
                "max_tokens": 4096, "temperature": 0.7})
            resp.raise_for_status()
            d = resp.json()
            u = d.get("usage") or {}
            return d["choices"][0]["message"].get("content") or "", {
                "input_tokens": u.get("prompt_tokens", 0), "output_tokens": u.get("completion_tokens", 0)}
        if client is None:
            from groq import Groq
            client = Groq(max_retries=8)  # waits on 429s using Groq's retry-after header
        r = client.chat.completions.create(model=model, messages=messages, response_format={"type": "json_object"},
                                           reasoning_effort="medium", max_completion_tokens=4096)
        return r.choices[0].message.content, {"input_tokens": r.usage.prompt_tokens, "output_tokens": r.usage.completion_tokens}
    except Exception as e:
        if is_quota(e):
            raise QuotaExceeded(f"proposer: {type(e).__name__}: {e}") from e
        raise


def parse_json(text: str) -> dict:
    """Read the first JSON object, forgiving what small models get wrong: code fences, thinking
    text, raw newlines in strings, trailing commas, and a reply cut off before its last brackets."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    start = text.find("{")
    if start < 0:
        raise InvalidProposal(f"Proposer did not return JSON: {text[:300]}")
    out, stack, in_str, esc = [], [], False, False
    for ch in text[start:]:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            while out and out[-1] in " \t\r\n,":   # trailing comma
                out.pop()
            if stack:
                stack.pop()
        out.append(ch)
        if not stack:
            break
    body = "".join(out)
    if in_str:
        body += '"'
    if stack:
        body = body.rstrip(" \t\r\n,") + "".join(reversed(stack))
    try:
        return json.loads(body, strict=False)
    except ValueError as e:
        raise InvalidProposal(f"Proposer did not return JSON: {text[:300]}") from e


def propose(files: dict, run: dict, rejected: list[dict], llm=call_llm, n=3) -> dict:
    """Returns {"diagnosis", "candidates": [{hypothesis, change_summary, edits}], "usage"}."""
    text, usage = llm(SYSTEM, build_prompt(files, run, rejected, n))
    p = parse_json(text)
    cands = p.get("candidates") or ([p] if p.get("edits") else [])
    cands = [{"hypothesis": str(c.get("hypothesis", "")), "change_summary": str(c.get("change_summary") or "(no summary)"),
              "edits": c.get("edits")} for c in cands if isinstance(c, dict) and c.get("edits")]
    if not cands:
        raise InvalidProposal(f"Proposal has no candidates with edits: {text[:300]}")
    return {"diagnosis": str(p.get("diagnosis", "")), "candidates": cands[:n], "usage": usage}


# ----- checking and applying edits -----

def forbidden_terms(data: Path = DATA) -> list[str]:
    """Every customer, email, order id and product in the store data the test cases use."""
    load = lambda name: json.loads((Path(data) / name).read_text())
    terms = set()
    for c in load("customers.json"):
        terms |= {c["name"], c["email"], c["customer_id"], *c["name"].split()}
    terms |= {o["order_id"] for o in load("orders.json")}
    for p in load("products.json"):
        words = [w for w in re.findall(r"[A-Za-z0-9,-]+", p["name"])]
        terms |= {p["sku"], p["name"], " ".join(words[-2:])}
        # the everyday noun too ("Webcam", "Sweater"), not words any policy rule might use ("Set", "Cover")
        terms |= {w for w in words[1:] if len(w) >= 5 and w.isalpha() and w.lower() not in ("cover", "power", "queen")}
    everyday = {"grace", "stand", "print", "board", "holder", "digital", "portable"}   # words a policy rule may need
    return sorted((t for t in terms if len(t) >= 3 and t.lower() not in everyday), key=len, reverse=True)


def _count(term: str, text: str) -> int:
    return len(re.findall(rf"(?<![\w]){re.escape(term)}s?(?![\w])", text, re.I))


def check_general(old: str, new: str, terms: list[str]):
    """Refuse text that adds a name, address, order or product (mentions already there may stay)."""
    for pat in (r"ORD-\d+", r"[\w.+-]+@[\w-]+\.\w+"):
        if len(re.findall(pat, new)) > len(re.findall(pat, old)):
            raise InvalidProposal("Edit names a specific order or email; write a general rule.")
    for t in terms:
        if _count(t, new) > _count(t, old):
            raise InvalidProposal(f"Edit names {t!r} from the store data; write a general rule.")


def apply_edits(files: dict, edits: list[dict], terms: list[str] | None = None) -> dict:
    """Apply proposer edits to a copy of the harness files. Raises InvalidProposal if an edit can't apply."""
    if not isinstance(edits, list) or not 1 <= len(edits) <= 3 or not all(isinstance(e, dict) for e in edits):
        raise InvalidProposal("Proposal must contain 1 to 3 edits.")
    new = dict(files)
    for e in edits:
        f, op = e.get("file"), e.get("op")
        if f in ("system_prompt.md", "memory.md"):
            if op == "replace":
                find = e.get("find")
                if not isinstance(find, str) or not find or find not in new[f]:
                    raise InvalidProposal(f"'find' text not found in {f}: {str(find)[:80]!r}")
                new[f] = new[f].replace(find, str(e.get("replace", "")), 1)
            elif op == "append":
                if not isinstance(e.get("text"), str) or not e["text"].strip():
                    raise InvalidProposal(f"'append' to {f} has no text.")
                new[f] = new.get(f, "").rstrip("\n") + "\n" + e["text"].strip("\n") + "\n"
            else:
                raise InvalidProposal(f"Unknown op {op!r} for {f}.")
        elif f == "tools.json" and op == "describe":
            tools = json.loads(new["tools.json"])
            match = [t for t in tools if t["name"] == e.get("tool")]
            if not match:
                raise InvalidProposal(f"No tool named {e.get('tool')!r}.")
            d = e.get("description")
            if not isinstance(d, str) or not d or len(d) > 1024:
                raise InvalidProposal("Tool description must be 1 to 1024 characters.")
            match[0]["description"] = d
            new["tools.json"] = json.dumps(tools, indent=2) + "\n"
        else:
            raise InvalidProposal(f"Edit not allowed: file={f!r} op={op!r}. Only the prompt, memory and tool descriptions may change.")

    if "{store_date}" not in new["system_prompt.md"]:
        raise InvalidProposal("The system prompt lost its {store_date} placeholder.")
    if len(new["system_prompt.md"]) + len(new.get("memory.md", "")) > len(files["system_prompt.md"]) + len(files.get("memory.md", "")) + 3000:
        raise InvalidProposal("Edit grows the prompt and memory by over 3,000 characters.")
    terms = forbidden_terms() if terms is None else terms
    for f in ("system_prompt.md", "memory.md", "tools.json"):
        check_general(files.get(f, ""), new.get(f, ""), terms)
    return new
