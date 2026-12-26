# Harness² Lab

A customer support agent that rewrites its own playbook, and a guided app where you can watch it happen.

**▶ Live demo: [https://kestrel-harness-lab.streamlit.app/](https://kestrel-harness-lab.streamlit.app/)** · bring a free Groq key ([get one in a minute](https://console.groq.com/keys)); chatting is open to everyone, running the loop is owner-only.

![Architecture](docs/architecture.png)

## The problem

Most teams shipping an LLM agent don't own the model. What they own is everything around it: the system prompt, the tool descriptions, the notes the agent carries, the settings. Google Research calls that the **harness**. When the agent gets something wrong, someone reads a transcript, guesses a fix, edits the prompt, and hopes it didn't break something else. It's slow, it doesn't scale with the number of failure cases, and nobody can say whether the agent actually got better.

The Harness² idea is to turn that manual loop into an automated one: keep the model fixed, let an outer loop read the failures, propose a small harness edit, re-score it, and keep it only if the score goes up.

I built this to understand that idea properly, by applying it end to end to an agent I could control and measure.

**Why the harness and not fine-tuning?** Fine-tuning needs training data, model access and a retraining cycle, and you can't read what changed. A harness edit is a few lines of text: free to try, instant to roll back, reviewable as a diff, and portable to the next model. For most product teams the harness is the lever they actually have.

## What I built

**Kit**, a support agent for a made-up online store, **Kestrel Goods**. It handles returns, refunds, cancellations, lost packages and warranty claims against written policies, using 10 mock tools over mock customers and orders.

| Piece | What it does |
|---|---|
| **The harness** (`harness/`) | One folder of plain files: `system_prompt.md`, `tools.json` (tool descriptions), `memory.md`, `config.json`. The only thing the loop may change. |
| **The report card** (`evals/`) | 61 scripted customer conversations (25 to practise on, 36 the loop never sees), with answers checked by a plain-code policy solver. Scored on what Kit *did* (did it start a return? escalate?), not on how it phrased things. |
| **The coach** (`loop/`) | The outer loop: diagnose failing cases → ask an LLM for 1–3 small edits → validate → re-score → keep or reject. Every version is saved with its scores and reasoning. |
| **The Lab** (`app/`) | A self-serve Streamlit tour: chat with Kit as a real customer, see how it's built, read its report card, then see whether it got better, what it changed, and replay every step. |

## Results so far

*26 December 2026. First finished run: 3 rounds, 9 proposed changes, 1 kept. **It did not improve the agent.***

| Harness | Practice cases (25, 3 tries each) | Unseen cases (36, 3 tries each) |
|---|---|---|
| Starting version | 64% | **75%** |
| After the loop (one added sentence) | 77% | **64%** |
| Change | +13 points (95% interval +1 to +27) | **-11 points (95% interval -21 to -2)** |

The loop kept a sentence telling Kit to ignore fake "system notices" in customer messages. It looked like a clear gain on practice and was a loss on cases the loop never saw. The held-out set did its job; the keep rule did not. The starting harness stays the one to ship.

The model here is the free `gpt-oss-20b`, not the hosted app's `gpt-oss-120b`, so none of this is about the live demo.

**What it took to get a finished round.** The earlier loop never completed one: it hit free-tier limits or stopped part way, and judged a change on one noisy run of 5 cases. Now it runs on a free local model, scores on free GitHub runners, resumes after a stop, repeats every case, and keeps a change only if the gain is larger than luck.

**The failure that started it.** A customer with 3 refunds in 90 days asks to return a smartwatch. Policy says a person must decide. Kit read the *returns* policy, saw the watch was inside its window, and started a return: the escalation rule lives in the *refunds* policy, which it never opened.

## Key decisions and trade-offs

| Decision | Why | What it costs |
|---|---|---|
| **Score actions, not wording** | What the agent *did* (refunded or escalated) is what hurts a business, and it's cheap and objective to check. | Tone and helpfulness aren't graded yet. |
| **Small, typed edits only** (find/replace or append in the prompt, append to memory, rewrite a tool description) | Every change is a readable diff, nothing can wipe the harness, and proposals stay cheap. | The loop can't try big restructures. |
| **Model and settings locked** (`config.json` is off limits) | Otherwise the "improvement" could just be "use a bigger model", which teaches nothing about the harness. | Leaves easy gains on the table, on purpose. |
| **Practise on 25 cases, check on 36 it never sees** | The coach only sees the practice set. The held-out set tells you whether a fix generalises or just memorises the test. | Scoring takes hundreds of conversations, hence the free runners. |
| **Keep only a gain larger than luck** (paired 95% interval over repeated runs, and nothing that always passed now always fails) | Model runs are noisy; one lucky run should not change the playbook. | Real but small gains get rejected. |
| **Mock backend that doesn't enforce policy** | If the tools refused bad actions, the agent's judgement would be invisible. Here following policy is Kit's job, so the score measures it. | Less realistic than a real backend. |
| **Free stack** (Groq free tier, Streamlit Community Cloud, history saved to a git branch, visitors bring their own key) | Anyone can run it, and I don't pay for strangers' usage. | Groq's ~8K tokens/minute limit shapes everything: the 5-case training set, one-at-a-time evals, retries. |

## What I've learned

- **The harness is a product surface.** The refund failure isn't a model problem. A sentence telling the agent which policy to check would likely fix it, which is a writing and information-design problem as much as an engineering one.
- **You can't improve what you can't score.** Most of the work was the report card, not the loop. Designing cases that test one rule each, and checks on actions rather than words, is what makes "better" mean something.
- **LLM evals are noisy, so the decision rule matters.** The same harness scored 0.867 and 0.767 on the same five cases. A naive "keep if higher" loop would happily keep noise.
- **Free-tier limits are a design constraint, not a footnote.** A rate-limited run once came back scoring 0.333 with zero tokens used: a broken API looked like a broken agent. Now any run that errored or used no tokens counts as an error, never as a score, and the loop re-runs a baseline like that instead of comparing against it.

## What's next

- [x] Finish a run and score it once on unseen cases: it was worse.
- [ ] Make a kept change pass a second, fresh practice run before keeping it, then test on new unseen cases.
- [ ] Repeat on the hosted model.
- [x] Treat rate-limited runs as errors, never as low scores.
- [x] Run each eval more than once, to beat the noise.
- [ ] A simulated customer (a second model) instead of scripted turns, and an LLM judge for tone.

---

## What the app shows

- **Self-improvement, "What happened":** for any loop run, the score before and after on cases the loop never saw, with the margin of error in plain words; every idea tried, kept or rejected, and why; and the exact text that changed in Kit's playbook. It says "no improvement found" when that is the result, and for a paused run it shows how to continue it (a command, or a button for the owner).
- **Report card:** handles cases run several times, charts one model at a time, and warns before comparing runs of different models.
- Runs saved by the earlier version of the loop (the `lab-history` branch) still open; they have no before/after check, and the page says so.

## Checks

Every pull request runs all offline tests on a free GitHub runner ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)), with no API keys and the exact package versions in `.github/constraints.txt`. `tests/test_app.py` renders every page with Streamlit's `AppTest` on made-up run files.

## Run it yourself

Needs Python 3.10+ and a free [Groq API key](https://console.groq.com/keys).

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py     # paste your Groq key in the sidebar
```

Or from the terminal:

```bash
export GROQ_API_KEY=gsk_...
python -m pytest tests -q              # offline tests, no key needed
python -m agent.chat                   # talk to Kit
python -m evals.run_evals --subset quick
scripts/local_model.sh gpt-oss-20b       # or a free local model, no key
PROPOSER_URL=http://127.0.0.1:8099/v1 python -m loop.outer_loop --provider local --model gpt-oss-20b
python -m loop.final_check --before v000 --after live --provider local --model gpt-oss-20b
```

## Repo map

```
harness/          the playbook the loop edits (prompt, tool descriptions, memory, config)
agent/            Agno agent + mock store backend and its action log
data/             mock customers, orders, products, and policy documents
evals/            61 test conversations, train and heldout sets, scorer
loop/             outer loop, proposer prompt and edit rules, version history
app/              the Streamlit Harness² Lab
tests/            offline tests with scripted model replies
```

## Hosting (Streamlit Community Cloud, free)

Deploy `app/streamlit_app.py` from this repo. Optional secrets:

```toml
GITHUB_TOKEN  = "github_pat_..."   # fine-grained, this repo only, Contents: read and write
GITHUB_REPO   = "owner/harness2-lab"
LAB_PASSCODE  = "..."              # only people with this can run the loop or evals
```

Community Cloud doesn't keep files written at runtime, so with the GitHub secrets set the app saves harness versions, loop runs and eval results to the `lab-history` branch and restores them on start-up.

Built on [Agno](https://github.com/agno-agi/agno) and Groq `openai/gpt-oss-120b`. Inspired by Google Research's Harness² work; this is an independent learning project, not affiliated with it. Full design notes and the decision log are in [`CLAUDE.md`](CLAUDE.md).
