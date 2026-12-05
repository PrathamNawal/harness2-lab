# Harness² Lab

A customer-support agent that **improves its own harness**, and a Streamlit app that lets you watch it happen.

Inspired by Google Research's *Harness²* idea: keep the model fixed, and treat everything around it (system prompt, tool descriptions, memory, settings) as a **harness** that an outer loop can rewrite. The loop reads where the agent fails, proposes a small edit, re-runs the evals, and keeps the edit only if the score goes up.

![Architecture](docs/architecture.png)

## What's inside

| Part | What it is |
|---|---|
| `harness/` | The harness: `system_prompt.md`, `tools.json`, `memory.md`, `config.json`. The only thing the loop may change. |
| `agent/` | The agent ([Agno](https://github.com/agno-agi/agno) tool loop on Groq `openai/gpt-oss-120b`) and a mock online store with 10 tools. |
| `evals/` | 17 scripted customer conversations, scored on what the agent *did* (returns, escalations, claims) and a little on what it said. |
| `loop/` | The outer loop: diagnose → propose → validate → evaluate → keep or reject. Every version lands in `harness_history/`. |
| `app/` | The Streamlit **Harness² Lab**: how it's built, chat with any version, watch the loop live (or replay it), and eval charts. |

## Run it

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py     # paste a free Groq key (console.groq.com/keys) in the sidebar
```

Or from the terminal:

```bash
export GROQ_API_KEY=gsk_...
python -m evals.run_evals --subset quick
python -m loop.outer_loop --iterations 2
python -m pytest tests -q              # offline tests, no key needed
```

## Hosting (Streamlit Community Cloud, free)

Deploy `app/streamlit_app.py` from this repo. Visitors paste their own Groq key, so nobody spends yours. Optional secrets:

```toml
GITHUB_TOKEN  = "github_pat_..."   # fine-grained, this repo only, Contents: read and write
GITHUB_REPO   = "owner/harness2-lab"
LAB_PASSCODE  = "..."              # only people with this can run the loop or evals
```

With the GitHub secrets set, the app saves its history (harness versions, loop runs, eval results) to the `lab-history` branch and restores it after a restart, because Community Cloud doesn't keep files written at runtime.

`CLAUDE.md` has the full design notes and decisions.
