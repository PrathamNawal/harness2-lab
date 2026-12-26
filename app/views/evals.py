"""Section 4: how the evals are defined and scored, and how scores move across runs and harness versions."""

import json
import threading

from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import (agent_model_factory, can_write, run_is_usable, versions, AQUA, BAD, BLUE, CHECK_WORDS, GOOD, MUTED, ORANGE, SUBSETS, VIOLET, explain, harness_choices,
                    has_key, load_cases, load_results, SET_NAMES, by_case, case_shares, difference_words, model_of, pass_rate)
from agent.harness import load_harness
from evals import stats
from evals.run_evals import DailyLimitReached, evaluate
from evals.run_evals import load_cases as eval_cases

from ui import next_step, step_bar  # noqa: E402

PAGE = "views/evals.py"
step_bar(PAGE)
st.title("📊 Kit's report card (the evals)")
explain("An <b>eval case</b> is a scripted customer conversation plus <b>checks</b> on what the agent did. "
        "A run's <b>pass rate</b> is the share of cases that passed every check, averaged over repeats when each case was "
        "run several times. The self-improvement loop optimises this, so how it's defined decides what 'better' means.")

def _thread_safe(fn):
    """Let a progress callback draw even when it is called from a worker thread.

    Streamlit only lets the script's own thread draw. Running evals may call our
    callback from a thread pool (and a long-running server can keep an older copy of
    evals/run_evals.py loaded), so attach this script's context to whatever thread calls us."""
    ctx = get_script_run_ctx()

    def wrapped(*a, **k):
        if get_script_run_ctx() is None and ctx is not None:
            add_script_run_ctx(threading.current_thread(), ctx)
        with _draw_lock:
            return fn(*a, **k)
    return wrapped


_draw_lock = threading.Lock()


cases = load_cases()
runs = load_results()
# ---------------------------------------------------------------- report card summary
st.markdown("#### 📋 Latest grades")
if runs:
    latest = {}
    for r in runs:
        key = (model_of(r["summary"]), r["summary"]["subset"])
        latest.pop(key, None)  # keep the newest last
        latest[key] = r
    shown = list(latest.items())[-3:]
    if len({m for (m, _), _r in shown}) > 1:
        st.warning("These grades come from **different models**. Each card names its model; only compare cards of the same one.")
    cols = st.columns(len(shown))
    for col, ((model, sub_name), r) in zip(cols, shown):
        shares = case_shares(r["results"])
        reps = len(r["results"]) // max(1, len(shares))
        col.metric(f"{sub_name} set · playbook {r['summary']['harness']}", f"{pass_rate(r['results']):.0%} passed",
                   f"{len(shares)} cases" + (f" × {reps} repeats" if reps > 1 else ""), delta_color="off")
        col.caption(f"model `{model}`")
        fails = [(cid, x) for cid, x in by_case(r["results"]).items() if shares[cid] < 1]
        for cid, x in fails[:4]:
            often = f" (failed {sum(not y['all_passed'] for y in x)} of {len(x)} tries)" if len(x) > 1 else ""
            col.markdown(f"❌ **{cid}** — {x[0]['description']}{often}")
        if not fails:
            col.markdown("✅ Every situation passed.")
    st.caption("Each ❌ is a situation Kit gets wrong. Those are exactly what the self-improvement loop (Step 4) tries to fix. "
               "Open *Inspect a run* to read the conversation and see which check failed.")
else:
    st.info("No grades yet. Use **Run the report card** below (owner) to grade Kit, or start the self-improvement loop in Step 4.")

tab_def, tab_charts, tab_run, tab_detail = st.tabs(["📐 How grading works", "📈 Scores over time", "▶️ Run the report card", "🔍 Inspect a run"])

# ---------------------------------------------------------------- definitions
with tab_def:
    st.markdown("#### The five kinds of check")
    st.dataframe([{"check": k, "in plain words": v[0], "what it means": v[1]} for k, v in CHECK_WORDS.items()],
                 width="stretch", hide_index=True)
    st.markdown("Checks score **actions over wording** on purpose: whether the agent *refunded* or *escalated* is what matters, "
                "and it's cheap and deterministic to check. Tone and helpfulness aren't scored (an LLM judge could add that later).")

    st.markdown("#### The cases")
    def groups(cid):
        return ", ".join(g for g in SET_NAMES[:-1] if cid in SUBSETS[g]) or "full only"
    st.dataframe([{"id": c["id"], "scenario": c["description"], "sets": groups(c["id"]),
                   "checks": sum(len(v) for v in c["checks"].values()), "turns": len(c["turns"])} for c in cases],
                 width="stretch", hide_index=True)
    st.caption("The loop may learn from its practice set (train, or quick in older runs). Held-out sets (heldout, holdout) are "
               "never shown to it and check that a gain generalises. all = every case.")

    cid = st.selectbox("Open a case", [c["id"] for c in cases])
    case = next(c for c in cases if c["id"] == cid)
    a, b = st.columns([1.1, 1])
    with a:
        st.markdown(f"**{case['description']}**")
        for t in case["turns"]:
            with st.chat_message("user"):
                st.write(t)
        st.caption("The customer's turns are fixed: the same words every run, so scores are comparable.")
    with b:
        st.markdown("**Checks**")
        for kind, items in case["checks"].items():
            for it in items:
                st.markdown(f"- **{CHECK_WORDS[kind][0]}:** `{json.dumps(it) if isinstance(it, dict) else it}`")
        st.markdown("**How it scored in each saved run**")
        hist = [(r["summary"], reps[cid]) for r in runs for reps in [by_case(r["results"])] if cid in reps]
        if hist:
            for h, x in hist[-8:]:
                ok = sum(bool(y["all_passed"]) for y in x)
                mark = "✅" if ok == len(x) else "❌" if ok == 0 else "🟡"
                st.markdown(f"{mark} `{h['harness']}` · `{model_of(h)}` · {h['started_at']} · passed {ok} of {len(x)}")
        else:
            st.caption("Not run yet.")
    with st.expander("Raw JSON of this case (evals/cases.jsonl)"):
        st.code(json.dumps(case, indent=2), language="json")

# ---------------------------------------------------------------- charts
with tab_charts:
    if not runs:
        st.info("No eval runs saved yet. Run one in the **Run evals** tab, or start the loop in section 3. "
                "Every run lands in `evals/results/` and shows up here.")
    else:
        df = pd.DataFrame([{**r["summary"], "file": r["file"], "model": model_of(r["summary"]),
                            "pass rate": pass_rate(r["results"]), "cases": len(case_shares(r["results"])),
                            "tokens": r["summary"].get("input_tokens", 0) + r["summary"].get("output_tokens", 0)} for r in runs])
        models = list(dict.fromkeys(df["model"]))
        model = models[-1]
        if len(models) > 1:
            model = st.selectbox("Model", models, index=len(models) - 1,
                                 help="Different models score differently with the same playbook, so charts show one at a time.")
            st.warning(f"Charts show only runs of `{model}`. {(df['model'] != model).sum()} run(s) of other models are left out.")
        else:
            st.caption(f"All saved runs used the model `{model}`.")
        df = df[df["model"] == model]
        subs = sorted(df["subset"].unique())
        sub = st.radio("Eval set", subs, index=subs.index("quick") if "quick" in subs else 0, horizontal=True,
                       help="Only compare scores on the same set of cases.")
        d = df[df["subset"] == sub].copy()
        d["run #"] = range(1, len(d) + 1)
        chosen = [r for r in runs if model_of(r["summary"]) == model and r["summary"]["subset"] == sub]

        k1, k2, k3, k4 = st.columns(4)
        best = d.loc[d["pass rate"].idxmax()]
        first, last = d.iloc[0]["pass rate"], d.iloc[-1]["pass rate"]
        k1.metric("Runs on this set", len(d))
        k2.metric("Best pass rate", f"{best['pass rate']:.0%}", help=f"playbook {best['harness']}")
        k3.metric("Latest pass rate", f"{last:.0%}", f"{(last - first) * 100:+.0f} points since first", delta_color="off")
        k4.metric("Cases in the set", int(d.iloc[-1]["cases"]))

        # 1. score over runs, coloured by what kind of run it was
        kind_color = {"loop-baseline": BLUE, "loop-candidate": ORANGE, "manual": AQUA}
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=d["run #"], y=d["pass rate"], mode="lines", line=dict(color="#c8ccd4", width=2),
                                 hoverinfo="skip", showlegend=False))
        for kind, g in d.groupby("kind"):
            fig.add_trace(go.Scatter(x=g["run #"], y=g["pass rate"], mode="markers+text", name=kind,
                                     marker=dict(size=12, color=kind_color.get(kind, VIOLET), line=dict(color="white", width=2)),
                                     text=g["harness"], textposition="top center", textfont=dict(size=10, color="#444"),
                                     customdata=g[["harness", "cases", "started_at"]],
                                     hovertemplate="run %{x} · %{customdata[0]}<br>passed %{y:.0%} of %{customdata[1]} cases<br>%{customdata[2]}<extra></extra>"))
        fig.update_layout(title="Pass rate of every run (labels = playbook version)", height=360, plot_bgcolor="white",
                          yaxis=dict(range=[0, 1.08], title="pass rate", tickformat=".0%", gridcolor="#eee"), xaxis=dict(title="run", dtick=1),
                          margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")
        st.caption("blue = a version's first score in a loop run · orange = a candidate the loop tested · aqua = a run you started by hand.")

        # 2. best score per harness version
        per_v = d.groupby("harness", sort=False)["pass rate"].max().reset_index()
        status = {m["id"]: m["status"] for m in versions()}
        per_v["status"] = per_v["harness"].map(lambda v: status.get(v, "other"))
        fig2 = px.bar(per_v, x="harness", y="pass rate", color="status", text=per_v["pass rate"].map(lambda v: f"{v:.0%}"),
                      color_discrete_map={"baseline": BLUE, "accepted": GOOD, "rejected": MUTED, "other": VIOLET})
        fig2.update_traces(width=0.5, hovertemplate="%{x}: best pass rate %{y:.0%}<extra></extra>")
        fig2.update_layout(title="Best pass rate per playbook version", height=300, plot_bgcolor="white",
                           yaxis=dict(range=[0, 1.1], title="pass rate", tickformat=".0%", gridcolor="#eee"), margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig2, width="stretch")
        st.caption("blue = baseline · green = kept by the loop · grey = rejected by the loop (it stays in history).")

        # 3. heatmap: which cases pass in which run
        rows = {}
        labels = []
        for r in chosen:
            lab = f"{r['summary']['harness']} · {r['summary']['started_at'][5:]}"
            labels.append(lab)
            for cid, share in case_shares(r["results"]).items():
                rows.setdefault(cid, {})[lab] = share
        hm = pd.DataFrame(rows).T.reindex(columns=labels)
        fig3 = go.Figure(go.Heatmap(z=hm.values, x=hm.columns, y=hm.index, zmin=0, zmax=1,
                                    colorscale=[[0, "#f28b8b"], [0.5, "#f7d77a"], [1, "#2f9e44"]], xgap=2, ygap=2,
                                    colorbar=dict(title="share passed", tickformat=".0%"),
                                    hovertemplate="%{y}<br>%{x}<br>passed %{z:.0%} of tries<extra></extra>"))
        fig3.update_layout(title="Which cases pass, run by run", height=120 + 28 * len(hm), plot_bgcolor="white",
                           margin=dict(l=10, r=10, t=40, b=10), xaxis=dict(tickangle=-30))
        st.plotly_chart(fig3, width="stretch")
        st.caption("Green = passed every time, red = never, amber = sometimes. Read across a row to see a case get fixed (or broken) as the harness changes.")

        # 4. tokens
        fig4 = px.bar(d, x="run #", y="tokens", hover_data=["harness"])
        fig4.update_traces(marker_color=MUTED, hovertemplate="run %{x} · %{customdata[0]}<br>%{y:,} tokens<extra></extra>")
        fig4.update_layout(title="Tokens used per run (cost)", height=260, plot_bgcolor="white",
                           yaxis=dict(gridcolor="#eee"), margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig4, width="stretch")
        with st.expander("Table view"):
            st.dataframe(d[["run #", "started_at", "harness", "model", "kind", "pass rate", "cases", "tokens", "file"]],
                         width="stretch", hide_index=True)

# ---------------------------------------------------------------- run
with tab_run:
    st.markdown("Score any harness version on any set of cases. Use a **held-out** set after a loop run to check the gain is real.")
    ch = harness_choices()
    label = st.selectbox("Harness", list(ch))
    sub = st.selectbox("Cases", SET_NAMES, key="run-sub")
    todo = eval_cases(subset=sub)
    st.caption(f"{len(todo)} cases, run one at a time to respect Groq's free limits.")
    if not has_key():
        st.warning("Add your Groq key in the sidebar to run evals.")
    if not can_write():
        st.info("🔒 On this hosted copy, only the owner can run this (it changes the shared history). Enter the owner passcode in the sidebar, or replay past runs and charts freely.")
    if st.button("▶️ Run the report card", type="primary", disabled=not (has_key() and can_write())):
        h = load_harness(ch[label])
        bar = st.progress(0.0, text="Starting…")
        log = st.container()
        done = []

        def on_case(r):
            done.append(r)
            bar.progress(len(done) / len(todo), text=f"{len(done)}/{len(todo)} · {r['id']}")
            log.markdown(f"{'✅' if r['all_passed'] else '❌'} `{r['id']}` {r['score']:.2f}"
                         + ("".join(f"  \n  ✗ {c['check']}" for c in r["checks"] if not c["passed"]))
                         + (f"  \n  ⚠️ {r['error'][:200]}" if r["error"] else ""))
        try:
            out = evaluate(h, todo, on_case=_thread_safe(on_case), subset=sub, kind="manual", model_factory=agent_model_factory())
            s = out["summary"]
            if not run_is_usable(s):
                st.warning(f"{s['errors']} of {s['cases']} cases hit errors (usually Groq's rate limit), so this run's score "
                           "isn't meaningful and is left out of the charts. Wait a minute and try again.")
            else:
                st.success(f"{h.name}: {s['cases_passed']}/{s['cases']} passed · mean score {s['mean_score']:.3f} · "
                           f"{s['input_tokens'] + s['output_tokens']:,} tokens. Saved to evals/results/.")
        except DailyLimitReached as e:
            st.error(f"Groq's daily free quota is used up; try again tomorrow. ({e})")
        import persist
        msg = persist.push_safely(f"Eval run: {h.name} on {sub}")
        if msg:
            st.caption(msg)
        st.cache_data.clear()

# ---------------------------------------------------------------- detail
with tab_detail:
    if not runs:
        st.info("No runs yet.")
    else:
        by_file = {r["file"]: r for r in runs}
        name = {f: f"{r['summary']['harness']} · {r['summary']['subset']} · {model_of(r['summary'])} · {f[:15]}" for f, r in by_file.items()}
        files = list(reversed(by_file))
        with st.expander("⚖️ Compare two runs (is the difference real?)"):
            c1, c2 = st.columns(2)
            after = c2.selectbox("After", files, format_func=name.get, key="cmp-after")
            a_run = by_file[after]
            kin = lambda f: (by_file[f]["summary"]["subset"], model_of(by_file[f]["summary"]))
            others = sorted((f for f in files if f != after), key=lambda f: kin(f) != kin(after))  # like with like first
            before = c1.selectbox("Before", others, format_func=name.get, key="cmp-before")
            if before:
                b_run = by_file[before]
                mb, ma = model_of(b_run["summary"]), model_of(a_run["summary"])
                if ma != mb:
                    st.warning(f"**Different models** (`{mb}` vs `{ma}`): this difference mixes the model and the playbook.")
                try:
                    diff, low, high = stats.paired_diff(stats.outcomes(b_run), stats.outcomes(a_run))
                    st.markdown(f"Pass rate {pass_rate(b_run['results']):.0%} → {pass_rate(a_run['results']):.0%}. "
                                + difference_words(diff, low, high))
                except ValueError as e:
                    st.info(f"These two can't be compared: {e}")

        pick = st.selectbox("Run", files, format_func=name.get)
        r = by_file[pick]
        s = r["summary"]
        st.markdown(f"**{s['harness']}** · {s['subset']} · model `{model_of(s)}` · pass rate **{pass_rate(r['results']):.0%}** · "
                    f"{s.get('input_tokens', 0) + s.get('output_tokens', 0):,} tokens")
        for cid, reps in by_case(r["results"]).items():
            ok = sum(bool(y["all_passed"]) for y in reps)
            mark = "✅" if ok == len(reps) else "❌" if ok == 0 else "🟡"
            with st.expander(f"{mark} {cid} · passed {ok} of {len(reps)} · {reps[0]['description']}"):
                k = 0
                if len(reps) > 1:
                    k = st.radio("Try", range(len(reps)), horizontal=True, key=f"try-{pick}-{cid}",
                                 format_func=lambda i: f"{i + 1} {'✅' if reps[i]['all_passed'] else '❌'}")
                x = reps[k]
                c1, c2 = st.columns([1.3, 1])
                with c1:
                    st.markdown("**Transcript**")
                    for step in x["trace"]:
                        if step["type"] == "user":
                            st.markdown(f"🧑 **Customer:** {step['text']}")
                        elif step["type"] == "tool_call":
                            st.markdown(f"&nbsp;&nbsp;🔧 `{step['name']}({json.dumps(step['input'])[:160]})`" + (" ⚠️" if step.get("is_error") else ""))
                        elif step["type"] == "assistant":
                            st.markdown(f"🤖 **Agent:** {step['text']}")
                with c2:
                    st.markdown("**Checks**")
                    for c in x["checks"]:
                        st.markdown(f"{'✅' if c['passed'] else '❌'} {c['check']}")
                    st.markdown("**Actions logged**")
                    st.code(json.dumps(x["actions"], indent=1) if x["actions"] else "none", language="json")
                    if x.get("error"):
                        st.error(x["error"])

next_step(PAGE, "Watch the loop read these failures and rewrite Kit's playbook to fix them.")
