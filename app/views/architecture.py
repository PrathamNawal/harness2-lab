"""Section 1: how the agent is built. One big diagram, then each part explained with its real files."""

import json

import streamlit as st

from common import ROOT, SUBSETS, explain, load_cases, load_results, versions
from agent.harness import load_harness

h = load_harness()
cases = load_cases()
vers = versions()
n_acc = sum(m["status"] == "accepted" for m in vers)
live = h.name
model = h.config["model"]
n_tools = len(h.active_tools())
n_runs = len(load_results())

from ui import next_step, step_bar  # noqa: E402

PAGE = "views/architecture.py"
step_bar(PAGE)
st.title("🏗️ How Kit works")
st.caption("You just chatted with Kit. Here is everything behind that chat, top to bottom: the app you're in, the agent runtime, "
           "Kit's **playbook** (the harness), the store's tools and data, and the grading and self-improvement around it. "
           "Read the diagram, then open the parts below for plain-words explanations and the real files.")
explain("<b>The big idea (Harness²):</b> keep the AI model fixed, and treat everything <i>around</i> it "
        "(its instructions, tool descriptions, memory and settings) as a <b>harness</b> that can be rewritten. "
        "An outer loop reads where the agent fails, proposes a harness edit, re-runs the evals, and keeps the edit "
        "only if the score goes up. The agent gets better without any training.")

DIAGRAM = """
<html><head><style>
*{box-sizing:border-box;font-family:Inter,-apple-system,Segoe UI,Helvetica,Arial,sans-serif}
body{margin:0;background:#fff;color:#14213d}
h1{font-size:30px;margin:6px 0 0;text-align:center;letter-spacing:-.5px}
h1 span{color:#257de0}
.sub{text-align:center;color:#444;margin:4px 0 14px;font-size:14px}
.grid{display:grid;grid-template-columns:220px 1fr 230px;gap:14px;align-items:start}
.card{border-radius:12px;border:1.5px solid #cfdcf3;background:#f7faff;overflow:hidden}
.hd{padding:8px 12px;font-weight:700;color:#fff;font-size:15px}
.item{padding:7px 12px;border-top:1px solid #e4ebf7;font-size:12.5px}
.item b{display:block;font-size:13px}
.item small{color:#556}
.layer{border-radius:12px;border:1.5px solid;padding:9px 12px 11px;position:relative}
.lt{font-weight:700;font-size:16px;margin-bottom:7px;display:flex;align-items:center;gap:8px}
.lt small{font-weight:400;color:#556;font-size:12.5px}
.row{display:flex;gap:8px}
.box{flex:1;background:#fff;border:1px solid #d9e1ee;border-radius:9px;padding:7px 8px;font-size:12px;line-height:1.35}
.box b{font-size:12.5px;display:block;margin-bottom:2px}
.box ul{margin:2px 0 0 14px;padding:0;color:#445}
.arrow{display:flex;align-items:center;gap:8px;margin:5px 0 5px 40px;font-size:12.5px;color:#333}
.arrow .ln{width:2px;height:20px;background:#333;position:relative}
.arrow .ln:after{content:"";position:absolute;bottom:-4px;left:-4px;border:5px solid transparent;border-top:6px solid #333}
.num{display:inline-flex;width:22px;height:22px;border-radius:50%;background:#257de0;color:#fff;font-weight:700;
     font-size:12px;align-items:center;justify-content:center;flex:none}
.badge{display:inline-block;padding:1px 7px;border-radius:10px;font-size:11px;font-weight:700;background:#257de0;color:#fff}
.edit{border:2px dashed #6a4ce2;background:#f6f3ff}
.lock{color:#888;font-size:11px}
.loop{margin-top:14px;border:1.5px solid #f0b48f;background:#fff8f3;border-radius:12px;padding:10px 12px}
.stages{display:flex;align-items:stretch;gap:6px;margin-top:6px}
.stage{flex:1;background:#fff;border:1px solid #f2c9ae;border-radius:9px;padding:7px;font-size:12px;line-height:1.35}
.stage b{display:block;font-size:13px}
.chev{align-self:center;font-weight:700;color:#f47230}
.flow{margin-top:14px;border:1.5px solid #cfdcf3;border-radius:12px;padding:9px 12px;display:flex;flex-wrap:wrap;align-items:center;gap:8px 10px}
.flow .ttl{font-weight:700;font-size:15px;color:#fff;background:#257de0;padding:8px 12px;border-radius:9px;white-space:nowrap}
.step{display:flex;align-items:center;gap:6px;font-size:12px;line-height:1.25;flex:1;min-width:190px}
.flow .ra{display:none}
.ra{color:#999}
</style></head><body>
<h1>Kestrel Support Agent <span>Harness²</span> — Architecture</h1>
<div class="sub">A fixed model, a harness it can rewrite, and evals that decide which rewrites stay · live harness <span class="badge">__LIVE__</span></div>
<div class="grid">

<!-- LEFT: who + capabilities -->
<div>
 <div class="card"><div class="hd" style="background:#257de0">👥 Who talks to it</div>
  <div class="item"><b>You (section 2)</b><small>chat as a customer</small></div>
  <div class="item"><b>Eval scripts (section 4)</b><small>__NCASES__ scripted customers</small></div>
  <div class="item"><b>The proposer (section 3)</b><small>an LLM that edits the harness</small></div>
 </div>
 <div class="card" style="margin-top:12px;border-color:#d6cdfa;background:#faf8ff"><div class="hd" style="background:#6a4ce2">✨ Key capabilities</div>
  <div class="item"><b>Swappable harness</b><small>4 plain files, one folder</small></div>
  <div class="item"><b>Tool use</b><small>__NTOOLS__ tools on a mock store</small></div>
  <div class="item"><b>Policy-grounded actions</b><small>returns, claims, escalations</small></div>
  <div class="item"><b>Action log</b><small>what the agent <i>did</i>, not said</small></div>
  <div class="item"><b>Deterministic evals</b><small>5 kinds of checks</small></div>
  <div class="item"><b>Self-improvement loop</b><small>propose → test → keep/reject</small></div>
  <div class="item"><b>Version history</b><small>__NVERS__ versions, __NACC__ kept</small></div>
  <div class="item"><b>Free stack</b><small>Groq free tier, runs on your Mac</small></div>
 </div>
</div>

<!-- CENTER: layers -->
<div>
 <div class="layer" style="border-color:#9ec3f0;background:#f2f8ff">
  <div class="lt">🖥️ Streamlit app <small>(this UI)</small></div>
  <div class="row">
   <div class="box"><b>1 · How it's built</b>this diagram + real files</div>
   <div class="box"><b>2 · Chat</b>live agent, tool calls shown</div>
   <div class="box"><b>3 · Self-improve</b>the loop, live diffs</div>
   <div class="box"><b>4 · Evals</b>cases, scores, charts</div>
  </div>
 </div>
 <div class="arrow"><div class="ln"></div><span class="num">1</span> customer message (from you or an eval script)</div>

 <div class="layer" style="border-color:#93d5b4;background:#f1fbf5">
  <div class="lt">⚙️ Agent runtime <small>(Agno · agent/agent.py)</small></div>
  <div class="row">
   <div class="box"><b>Load harness</b><ul><li>read harness/</li><li>fill {store_date}</li><li>add memory</li></ul></div>
   <div class="box"><b>Build request</b><ul><li>system prompt, verbatim</li><li>tool schemas</li><li>chat history</li></ul></div>
   <div class="box"><b>Model call</b><ul><li>Groq __MODEL__</li><li>reply or tool call</li></ul></div>
   <div class="box"><b>Tool loop</b><ul><li>run tool</li><li>feed result back</li><li>up to __ROUNDS__ rounds</li></ul></div>
   <div class="box"><b>Trace</b><ul><li>reply + tool calls</li><li>tokens, latency</li></ul></div>
  </div>
 </div>
 <div class="arrow"><div class="ln"></div><span class="num">2</span> reads its instructions from</div>

 <div class="layer edit">
  <div class="lt">🧩 The harness <small>(harness/ · the ONLY thing the loop may change)</small> <span class="badge" style="background:#6a4ce2">__LIVE__</span></div>
  <div class="row">
   <div class="box"><b>system_prompt.md</b>how to work: identify, look up, read policy, then act<br><span class="lock">✏️ loop can edit</span></div>
   <div class="box"><b>tools.json</b>names, descriptions, input schemas<br><span class="lock">✏️ descriptions only</span></div>
   <div class="box"><b>memory.md</b>lessons carried into every chat<br><span class="lock">✏️ loop can append</span></div>
   <div class="box"><b>config.json</b>model, effort, limits, tools on<br><span class="lock">🔒 fixed for the loop</span></div>
  </div>
 </div>
 <div class="arrow"><div class="ln"></div><span class="num">3</span> tool calls go to</div>

 <div class="layer" style="border-color:#c9cfd9;background:#f8f9fb">
  <div class="lt">🏪 Mock store backend <small>(agent/backend.py · fixed, never edited)</small></div>
  <div class="row">
   <div class="box"><b>Read tools</b><ul><li>lookup_customer</li><li>get_order · list_customer_orders</li><li>get_policy_document · search_policies</li></ul></div>
   <div class="box"><b>Write tools</b><ul><li>create_return_request · cancel_order</li><li>open_lost_package_investigation</li><li>open_warranty_claim · escalate_to_human</li></ul></div>
   <div class="box"><b>Action log</b><ul><li>every write is logged</li><li>data files never change</li><li>evals read this log</li></ul></div>
  </div>
 </div>
 <div class="arrow"><div class="ln"></div><span class="num">4</span> reads</div>

 <div class="layer" style="border-color:#e3c58a;background:#fffaf0">
  <div class="lt">🗄️ Data <small>(data/ · store date fixed at 2026-12-03)</small></div>
  <div class="row">
   <div class="box"><b>customers.json</b>10 customers, standard &amp; Gold</div>
   <div class="box"><b>orders.json</b>17 orders, one per scenario</div>
   <div class="box"><b>products.json</b>12 products, some final sale</div>
   <div class="box"><b>policies/*.md</b>returns, refunds, shipping, warranty, membership</div>
  </div>
 </div>
</div>

<!-- RIGHT: model + evals -->
<div>
 <div class="card" style="border-color:#f3c3a4;background:#fff8f3"><div class="hd" style="background:#f47230">⚡ Groq (free tier)</div>
  <div class="item"><b>__MODEL__</b><small>the agent's brain (fixed)</small></div>
  <div class="item"><b>__PMODEL__</b><small>the proposer that edits the harness</small></div>
  <div class="item"><b>Limits</b><small>≈8K tokens/min, 200K/day. Cached prompt tokens don't count. 429s are retried.</small></div>
 </div>
 <div class="card" style="margin-top:12px;border-color:#a8dccb;background:#f2fbf8"><div class="hd" style="background:#00a888">📏 Evals &amp; logs</div>
  <div class="item"><b>evals/cases.jsonl</b><small>__NCASES__ cases: quick __NQUICK__ · holdout __NHOLD__</small></div>
  <div class="item"><b>Checks</b><small>must look up · must do · must not do · must say · must not say</small></div>
  <div class="item"><b>evals/results/</b><small>__NRUNS__ saved runs, full traces</small></div>
  <div class="item"><b>harness_history/</b><small>every version + why it was kept</small></div>
  <div class="item"><b>loop_runs/</b><small>event log, replayable</small></div>
 </div>
</div>
</div>

<div class="loop">
 <div class="lt">🔁 Harness² outer loop <small>(loop/outer_loop.py · section 3)</small></div>
 <div class="stages">
  <div class="stage"><b>1 · Diagnose</b>read the failing eval cases of the current version</div><div class="chev">›</div>
  <div class="stage"><b>2 · Propose</b>proposer LLM explains the root cause, suggests 1–3 small edits</div><div class="chev">›</div>
  <div class="stage"><b>3 · Validate</b>edits must apply cleanly and stay inside the rules</div><div class="chev">›</div>
  <div class="stage"><b>4 · Evaluate</b>re-run the same cases on the candidate</div><div class="chev">›</div>
  <div class="stage"><b>5 · Decide</b>score up → <b style="display:inline;color:#008a17">✓ keep</b> as new live harness; else <b style="display:inline;color:#c62828">✗ reject</b>, remember the idea</div>
 </div>
</div>

<div class="flow"><div class="ttl">🧭 End-to-end flow</div>
 <div class="step"><span class="num">1</span>Customer sends a message</div><span class="ra">→</span>
 <div class="step"><span class="num">2</span>Agno loads the live harness</div><span class="ra">→</span>
 <div class="step"><span class="num">3</span>Groq replies or calls a tool</div><span class="ra">→</span>
 <div class="step"><span class="num">4</span>Backend runs it, logs actions</div><span class="ra">→</span>
 <div class="step"><span class="num">5</span>Evals score actions + words</div><span class="ra">→</span>
 <div class="step"><span class="num">6</span>Loop proposes a harness edit</div><span class="ra">→</span>
 <div class="step"><span class="num">7</span>Kept only if the score rises</div>
</div>
</body></html>
"""

from loop.proposer import PROPOSER_MODEL  # noqa: E402

repl = {"__LIVE__": live, "__MODEL__": model, "__PMODEL__": PROPOSER_MODEL, "__NCASES__": str(len(cases)),
        "__NTOOLS__": str(n_tools), "__NVERS__": str(len(vers)), "__NACC__": str(n_acc),
        "__ROUNDS__": str(h.config.get("max_tool_rounds", 12)), "__NRUNS__": str(n_runs),
        "__NQUICK__": str(len(SUBSETS["quick"])), "__NHOLD__": str(len(SUBSETS["holdout"]))}
page = DIAGRAM
for k, v in repl.items():
    page = page.replace(k, v)
if hasattr(st, "iframe"):          # Streamlit 1.5x+
    st.iframe(page, height=1290)
else:
    import streamlit.components.v1 as components
    components.html(page, height=1290, scrolling=True)

st.header("Each part, in plain words")
st.caption("Open a part to see what it does and the real file behind it. These are the live files, so they change as the loop improves the harness.")

with st.expander("🧩 The harness: the four files the loop is allowed to change", expanded=True):
    st.markdown("Think of the harness as the agent's **job description and toolbox labels**. "
                "The model never changes; what changes is what it's told. A better harness = a better agent, for free.")
    t1, t2, t3, t4 = st.tabs(["system_prompt.md", "tools.json", "memory.md", "config.json"])
    t1.markdown("**The instructions.** Sent verbatim as the system message on every request.")
    t1.code(h.system_prompt, language="markdown")
    t2.markdown("**What each tool is for.** The model picks tools by reading these descriptions, so a clearer description "
                "changes behaviour. The loop may rewrite descriptions, never names, schemas or the code behind them.")
    t2.dataframe([{"tool": t["name"], "description": t["description"]} for t in h.tools], width="stretch", hide_index=True)
    t3.markdown("**Lessons learned.** Appended to the system prompt under *Memory*. The loop often writes here: one-line rules it discovered from failures.")
    t3.code(h.memory or "(empty)", language="markdown")
    t4.markdown("**Settings.** Which model, how hard it thinks, which tools are switched on. Locked for the loop, so improvements come from better instructions, not a different model.")
    t4.code(json.dumps({k: v for k, v in h.config.items() if not k.startswith("_")}, indent=2), language="json")

with st.expander("⚙️ The agent runtime (Agno)"):
    st.markdown("""
[Agno](https://github.com/agno-agi/agno) runs the **tool loop**: send the conversation to the model, and if the model asks for a tool,
run it, send the result back, and repeat until the model answers. We turned off Agno's own memory and learning features so that
**the harness files are the only prompt** — nothing hidden. A test checks that the request sent to Groq matches the harness exactly.

Each turn becomes a **trace**: the customer message, every tool call with its input and output, and the reply. Chat shows it live;
evals score it; the proposer reads it to find out *why* a case failed.
""")
    st.code((ROOT / "agent" / "agent.py").read_text().split("def build_agent")[1].split("class SupportSession")[0], language="python")

with st.expander("🏪 The mock store and its action log"):
    st.markdown("""
The backend is a fake shop with real rules. **Read tools** return data. **Write tools** (return, cancel, warranty claim,
lost-package investigation, escalate) don't change any file; they append to an **action log**.

Write tools are deliberately **permissive**: the backend will happily create a return that breaks policy, like many real internal APIs.
That makes following policy the *agent's* job — which is exactly what the harness can improve and the evals can measure.
""")
    pol = st.selectbox("Read a policy", ["returns", "refunds", "shipping", "warranty", "membership"])
    st.markdown((ROOT / "data" / "policies" / f"{pol}.md").read_text())

with st.expander("📏 The evals (more in section 4)"):
    st.markdown(f"""
{len(cases)} scripted conversations. Each one is a customer request plus a list of **checks** on what the agent *did*
(its actions) and, a little, what it *said*. Score = share of checks passed. Because the checks are deterministic, the
score is cheap, repeatable, and safe for an automatic loop to optimise.

The loop scores on the **quick** set ({len(SUBSETS['quick'])} cases) to fit Groq's free limits. The **holdout** set
({len(SUBSETS['holdout'])} different cases) is never shown to the proposer: run it in section 4 to check an improvement is real,
not just tuned to the quick set.
""")

with st.expander("🔁 The self-improvement loop (more in section 3)"):
    st.markdown("""
The outer loop is a second LLM — the **proposer** — acting like an engineer on call:

1. **Diagnose** — read the transcripts of the failing cases and the checks they failed.
2. **Propose** — state the root cause and a hypothesis, then make 1–3 small edits (find/replace in the prompt, a memory lesson, or a tool description).
3. **Validate** — the edits must apply cleanly, keep `{store_date}`, and stay inside the allowed files.
4. **Evaluate** — run the same cases on the candidate.
5. **Decide** — keep it if the score went up (or held with ≥15% fewer tokens). Rejected ideas are fed back so it doesn't repeat them.

Every version is a folder in `harness_history/`, so you can diff any two, chat with any of them, and see the whole lineage.
""")

with st.expander("🧠 Why this matters (the interview version)"):
    st.markdown("""
- **Harness engineering beats model swapping for many failures.** Most agent bugs here are *instruction* bugs: it skipped reading the policy, mis-read Gold membership, refunded when it should escalate. Those are fixable in text.
- **Evals are the steering wheel.** The loop is only as good as what it's scored on. Score actions, keep a holdout set, and watch for overfitting.
- **Everything is auditable.** Each change has a diagnosis, a hypothesis, a diff, and a before/after score — the same discipline as a good PR.
- **Limits:** scripted customers only, small eval set, model randomness can make a lucky run look like an improvement. Re-run the holdout before trusting a gain.
""")

next_step(PAGE, "You know the parts. Now see how Kit is graded and where it still slips.")
