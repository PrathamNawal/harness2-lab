"""Step 4: what a loop run did (did Kit get better?), the loop running live, replays and every playbook version."""

import html
import json
import threading

from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx

import plotly.graph_objects as go
import streamlit as st

from common import (agent_model_factory, proposer_llm, can_write, run_is_usable, BAD, BLUE, GOOD, MUTED, SET_NAMES, SUBSETS,
                    diff_html, difference_words, explain, has_key, points, versions)
from loop import versions as V
from loop.outer_loop import STAGES, Loop, list_runs

import story

from ui import next_step, step_bar  # noqa: E402

PAGE = "views/self_improve.py"
step_bar(PAGE)
st.title("🔁 Watch Kit improve itself")
explain("Kit follows a written <b>playbook</b>. A <b>coach</b> (a second AI) reads the report-card situations Kit failed, "
        "suggests an edit to the playbook, and Kit is graded again. An edit is <b>kept</b> only if Kit does better with it. "
        "At the end, the old and new playbook are both graded on cases the loop <b>never saw</b>, to check the gain is real.")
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


STAGE_TXT = {"diagnose": "Read failing cases", "propose": "LLM suggests an edit", "validate": "Edit applies cleanly?",
             "evaluate": "Re-run the evals", "decide": "Keep or reject"}


def stage_bar(current: str | None, done: set):
    cells = []
    for i, s in enumerate(STAGES, 1):
        if s == current:
            style = f"background:{BLUE};color:#fff;border-color:{BLUE};box-shadow:0 0 0 4px #257de033"
        elif s in done:
            style = "background:#eef5ff;color:#14213d;border-color:#9ec3f0"
        else:
            style = "background:#fafafa;color:#888;border-color:#e2e2e2"
        cells.append(f'<div style="flex:1;border:1.5px solid;border-radius:10px;padding:8px 10px;{style}">'
                     f'<div style="font-weight:700">{i} · {s.title()}</div><div style="font-size:12px">{STAGE_TXT[s]}</div></div>')
    st.markdown('<div style="display:flex;gap:8px;margin:6px 0 12px">' + '<div style="align-self:center;color:#aaa">›</div>'.join(cells) + "</div>",
                unsafe_allow_html=True)


def render(events: list[dict], box, where: str = "live"):
    """Draw a loop run (live or replayed) from its events."""
    with box.container():
        start = next((e for e in events if e["type"] == "loop_start"), None)
        if not start:
            st.info("Waiting for the loop to start…")
            return
        st.caption(f"Run `{start['run_id']}` · subset **{start['subset']}** ({len(start['cases'])} cases) · "
                   f"agent `{start['model']}` · proposer `{start['proposer_model']}` · starts from **{start['parent']}**")

        last_stage = next((e for e in reversed(events) if e["type"] == "stage"), None)
        it = last_stage["iteration"] if last_stage else 0
        done = {e["stage"] for e in events if e["type"] == "stage" and e["iteration"] == it}
        ended = any(e["type"] == "loop_end" for e in events)
        stage_bar(None if ended else (last_stage or {}).get("stage"), done if not ended else set(STAGES))

        base = next((e for e in events if e["type"] == "eval_reused"
                     or (e["type"] == "eval_done" and e.get("kind") == "loop-baseline")), None)
        if base:
            s = base["summary"]
            st.markdown(f"**Starting point:** {base['version']} passes {s['cases_passed']}/{s['cases']} cases · pass rate **{s['mean_score']:.0%}**"
                        + (" (reused a saved eval, no tokens spent)" if base["type"] == "eval_reused" else ""))
            if not run_is_usable(s):
                st.warning("This starting score isn't real: the baseline eval hit Groq's rate limit and used no tokens, "
                           "so only checks that pass by default counted. Newer versions of the loop re-run such a "
                           "baseline instead of comparing against it.")

        for i in sorted({e["iteration"] for e in events if e.get("iteration")}):
            evs = [e for e in events if e.get("iteration") == i]
            dec = next((e for e in evs if e["type"] == "decision"), None)
            inv = next((e for e in evs if e["type"] == "proposal_invalid"), None)
            stop = next((e for e in events if e["type"] == "stopped"), None)
            head = (f"Idea {i} · " + (("✓ KEPT " if dec["accepted"] else "✗ REJECTED ") + dec["version"] if dec
                                           else "⚠️ invalid proposal" if inv
                                           else "⏹ stopped, not judged" if stop else "⏳ running…"))
            with st.expander(head, expanded=(i == it)):
                diag = next((e for e in evs if e["type"] == "stage" and e["stage"] == "diagnose"), None)
                if diag:
                    st.markdown(f"**1 · Diagnose** — {diag['text']}  Failing: " + ", ".join(f"`{c}`" for c in diag.get("failing", [])))
                prop = next((e for e in evs if e["type"] == "proposal"), None)
                if prop:
                    st.markdown("**2 · Propose**")
                    st.markdown(f'<div style="border:1px solid #f2c9ae;background:#fff8f3;border-radius:10px;padding:10px 14px">'
                                f'<b>Diagnosis:</b> {html.escape(prop["diagnosis"])}<br><b>Hypothesis:</b> {html.escape(prop.get("hypothesis", ""))}'
                                f'<br><b>Change:</b> {html.escape(prop["change_summary"])}</div>', unsafe_allow_html=True)
                if inv:
                    st.error(f"**3 · Validate** — rejected before testing: {inv['text']}")
                cand = next((e for e in evs if e["type"] == "candidate"), None)
                if cand:
                    st.markdown(f"**3 · Validate** — edits applied → candidate **{cand['version']}** (parent {cand['parent']}). The harness diff:")
                    for d in cand["diff"]:
                        st.markdown(f"`{d['file']}` · +{d['added']} / −{d['removed']} lines")
                        st.markdown(diff_html(d["diff"]), unsafe_allow_html=True)
                cases = [e for e in evs if e["type"] == "case_done"]
                if cases or any(e["type"] == "stage" and e["stage"] == "evaluate" for e in evs):
                    tries = {}
                    for c in cases:
                        tries.setdefault(c["case"], []).append(c)
                    st.markdown(f"**4 · Evaluate** — {len(tries)}/{len(start['cases'])} cases started")
                    for cid, cs in tries.items():
                        ok = sum(c["passed"] for c in cs)
                        mark = "✅" if ok == len(cs) else "❌" if ok == 0 else "🟡"
                        bad = next((c for c in cs if not c["passed"]), None)
                        extra = (" · failed: " + "; ".join(bad["failed"])) if bad and bad["failed"] else ""
                        err = next((c["error"] for c in cs if c.get("error")), None)
                        st.markdown(f"{mark} `{cid}` passed {ok} of {len(cs)} · tools: {' → '.join(cs[-1]['tools']) or 'none'}{extra}"
                                    + (f" · ⚠️ {err[:120]}" if err else ""))
                if dec:
                    color = GOOD if dec["accepted"] else BAD
                    st.markdown(f"**5 · Decide**")
                    st.markdown(f'<div style="border:2px solid {color};border-radius:10px;padding:10px 14px">'
                                f'<b style="color:{color}">{"✓ KEPT — now the live harness" if dec["accepted"] else "✗ REJECTED — stays in history only"}</b><br>'
                                f'{html.escape(dec["text"])}<br>'
                                f'Newly passing: {", ".join(dec["fixed"]) or "none"} · Newly failing: {", ".join(dec["broken"]) or "none"} · '
                                f'tokens {dec["parent_tokens"]:,} → {dec["tokens"]:,}</div>', unsafe_allow_html=True)
                    fig = go.Figure(go.Bar(x=[dec["parent"], dec["version"]], y=[dec["parent_score"], dec["score"]],
                                           marker_color=[MUTED, color], text=[f"{dec['parent_score']:.0%}", f"{dec['score']:.0%}"],
                                           textposition="outside", width=0.45,
                                           hovertemplate="%{x}: score %{y:.0%}<extra></extra>"))
                    fig.update_layout(height=220, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(range=[0, 1.15], title="score", tickformat=".0%"),
                                      plot_bgcolor="white")
                    st.plotly_chart(fig, width="stretch", key=f"bar-{where}-{start['run_id']}-{i}-{len(events)}")

        for e in events:
            if e["type"] == "converged":
                st.success(f"🎯 {e['text']}")
            elif e["type"] == "resumed":
                st.info(f"▶️ {e['text']}")
            elif e["type"] == "stopped":
                (st.warning if e.get("status") == "paused" else st.error)(f"⏹ {e['text']}")
        end = next((e for e in events if e["type"] == "loop_end"), None)
        if end and end.get("status", "finished") == "finished":
            st.success(f"Loop finished. Kit's live playbook is now **{end['live']}**.")


def save_history(message: str):
    import persist
    msg = persist.push_safely(message)
    if msg:
        st.caption(msg)
    st.cache_data.clear()


def flags(t: dict) -> str:
    """The provider and model the run used, so a suggested command repeats them."""
    return "".join(f" --{k} {t['params'][k]}" for k in ("provider", "model") if t["params"].get(k))


def resume_run(run_id: str):
    """Owner only: continue a paused run from the app (the hosted copy has no terminal)."""
    if not st.button("▶️ Continue this run here", key=f"resume-{run_id}", disabled=not (has_key() and can_write()),
                     help="Needs the owner passcode and a Groq key."):
        return
    box = st.empty()
    try:
        Loop(on_event=_thread_safe(lambda ev: box.caption(f"Working… {ev['type']} {ev.get('case', '')}")),
             model_factory=agent_model_factory(), llm=proposer_llm()).run(resume=run_id)
    except Exception as e:
        st.error(f"The loop stopped with an error: {type(e).__name__}: {e}")
        return
    save_history(f"Resumed loop run {run_id}: live harness {V.live_version(V.HISTORY)}")
    st.success("Done. Reload the page to see the result.")


def resume_help(run_id: str):
    st.markdown("**How to continue it:** nothing already tested is lost or paid for twice. On the machine that holds this "
                "run, once the model is available again, run:")
    st.code(f"python -m loop.outer_loop --resume {run_id}", language="bash")
    resume_run(run_id)


def run_banner(t: dict):
    reason = f" Reason: {t['reason']}" if t["reason"] else ""
    if t["status"] == "paused":
        st.warning(f"⏸️ **This run is paused, not finished.**{reason}")
        resume_help(t["run_id"])
    elif t["status"] == "running":
        st.info("⏳ **This run has not finished.** It is either still working or was cut off.")
        if t["resumable"]:
            resume_help(t["run_id"])
    elif t["status"] == "failed":
        st.error(f"⏹ **This run failed before finishing.**{reason}")
        if t["resumable"]:
            resume_help(t["run_id"])
    elif t["status"] == "stopped":
        st.error(f"⏹ **This run stopped early.**{reason} It was saved by an older version of the loop, so it can't be "
                 "continued; start a new run instead.")


def headline(t: dict):
    """Did Kit get better? Only the final check on unseen cases can say yes."""
    st.markdown("### Did Kit get better?")
    f, kept = t["final"], sum(x["outcome"] == "kept" for x in t["ideas"])
    done = t["status"] == "finished"
    if done and not t["ideas"]:
        why = next((e["text"] for e in t["events"] if e["type"] == "converged"), "")
        st.info(f"**This run tried no edits**, so there is nothing to compare. {why}")
    elif done and not kept:
        st.warning(f"**No improvement found.** The loop tried {len(t['ideas'])} idea(s) and kept none, so Kit's playbook "
                   "is exactly as it started. That is a real result: none of the edits did better than what Kit had.")
    if f and f.get("status") == "done":
        verdict = f["verdict"]
        if kept or not done:
            if verdict == "better":
                st.success("**Yes.** Kit does better with the new playbook, on cases the loop never saw.")
            elif verdict == "worse":
                st.error("**No, it got worse** on cases the loop never saw, even though the edits looked good in practice.")
            else:
                st.warning("**No clear improvement found.** On cases the loop never saw, the difference is within the margin of error.")
        c1, c2 = st.columns(2)
        c1.metric(f"Before · playbook {f['before']}", f"{f['before_rate']:.0%}")
        c2.metric(f"After · playbook {f['after']}", f"{f['after_rate']:.0%}", f"{points(f['diff'])} points",
                  delta_color="off" if verdict == "no clear difference" else "normal")
        st.markdown(difference_words(f["diff"], f["low"], f["high"]))
        st.caption(f"Score = share of cases where Kit passed every check. Measured on {f['cases']} unseen cases "
                   f"(`{f['subset']}` set), each run {f['repeats']} time(s), model `{f['model']}`.")
        model = (t["start"] or {}).get("model")
        if model and f["model"] != model:
            st.warning(f"**Different models:** the loop ran on `{model}` but this check used `{f['model']}`.")
    elif f:
        st.warning(f"⏸️ The final check on unseen cases is paused: {f.get('reason', '')} Run it again to finish it:")
        st.code(f"python -m loop.final_check --before {f['before']} --after {f['after']} --subset {f['subset']} "
                f"--repeats {f['repeats']}{flags(t)}", language="bash")
    elif kept:
        st.info(f"**Not proven yet.** The loop kept {kept} edit(s) because they did better on the practice cases, but "
                f"{t['before']} and {t['after']} have not been compared on unseen cases. To measure it:")
        st.code(f"python -m loop.final_check --before {t['before']} --after {t['after']} --subset "
                f"{'heldout' if 'heldout' in SUBSETS else 'holdout'} --repeats 3{flags(t)}", language="bash")
    elif not done:
        st.info("No result yet: no edit has been kept, and the run has not finished.")


def ideas_tried(t: dict):
    st.markdown("### Each idea the coach tried")
    if not t["ideas"]:
        st.caption("None yet: the run ended before the coach suggested an edit.")
    label = {"kept": "✅ Kept", "rejected": "❌ Rejected", "unusable": "⚠️ Not usable", "not judged": "⏸️ Not judged"}
    for x in t["ideas"]:
        with st.container(border=True):
            st.markdown(f"**Idea {x['number']} · {label[x['outcome']]}** — {x['change']}")
            if x["diagnosis"]:
                st.markdown(f"*The problem it tried to fix:* {x['diagnosis']}")
            d = x["decision"]
            st.markdown(f"*Why it was {x['outcome']}:* {x['why']}")
            if d:
                notes = [f"Score on practice cases: {d['parent_score']:.0%} → {d['score']:.0%}"]
                if d.get("low") is not None:
                    notes.append(f"likely change {points(d['low'])} to {points(d['high'])} points")
                if d.get("screened_out"):
                    notes.append("dropped after a quick first test on a few cases")
                if d.get("fixed"):
                    notes.append("newly passing: " + ", ".join(d["fixed"]))
                if d.get("broken"):
                    notes.append("newly failing: " + ", ".join(d["broken"]))
                st.caption(" · ".join(notes))
            if x["diff"] and x["outcome"] != "kept":
                with st.popover("See the edit that was not kept"):
                    for f in x["diff"]:
                        st.markdown(f"`{f['file']}`")
                        st.markdown(diff_html(f["diff"]), unsafe_allow_html=True)


def playbook_changes(t: dict):
    st.markdown("### What changed in Kit's playbook")
    kept = [x for x in t["ideas"] if x["outcome"] == "kept"]
    if not kept:
        st.markdown("**Nothing.** No edit was kept.")
        return
    folders = [V.HISTORY / str(t["before"]), V.HISTORY / str(t["after"])]
    if all(p.is_dir() for p in folders):
        diffs = V.diff(*[V.read_files(p) for p in folders])
    else:
        diffs = [d for x in kept for d in x["diff"]]
    st.caption(f"Exact text, {t['before']} → {t['after']}. Green lines were added, red struck-through lines were removed.")
    for d in diffs:
        st.markdown(f"`harness/{d['file']}` · +{d['added']} / −{d['removed']} lines")
        st.markdown(diff_html(d["diff"]), unsafe_allow_html=True)


def meta_of(version: str) -> dict:
    try:
        return V.load_meta(version, V.HISTORY)
    except (OSError, ValueError):
        return {}


runs = list_runs(story.RUNS)
tab_story, tab_live, tab_replay, tab_lineage = st.tabs(["📖 What happened", "▶️ Run the loop live", "⏪ Step by step", "🌳 Version lineage"])

with tab_story:
    if not runs:
        st.info("The loop has not run yet, so there is no result to show. The owner can start it in **Run the loop live**.")
    else:
        stories = [story.run_story(story.RUNS, r, meta_of) for r in runs]
        words = {"finished": "finished", "paused": "paused", "failed": "failed", "stopped": "stopped early", "running": "not finished"}
        i = st.selectbox("Which run", range(len(runs)), index=story.pick_default(stories), key="story-run",
                         format_func=lambda i: f"{runs[i]} · {words.get(stories[i]['status'], stories[i]['status'])} · "
                                               f"{len(stories[i]['ideas'])} idea(s)")
        t = stories[i]
        if t["start"]:
            st.caption(f"Started from playbook **{t['before']}** · model `{t['start']['model']}` · practised on "
                       f"{len(t['start']['cases'])} cases (`{t['start']['subset']}` set)")
        run_banner(t)
        headline(t)
        ideas_tried(t)
        playbook_changes(t)

with tab_live:
    c1, c2, c3 = st.columns(3)
    iters = c1.number_input("Rounds", 1, 6, 2, help="Each round the coach suggests a few ideas, and each one is tested.")
    subset = c2.selectbox("Practise on", [x for x in ("train", "quick") if x in SUBSETS],
                          help="Held-out cases are not offered here: the loop must never learn from them.")
    n = len(SUBSETS[subset])
    c3.metric("Cases per eval", n)
    st.caption("Each case is graded several times, so a run costs many model requests. On Groq's free tier expect it to hit "
               "the limit and **pause**; continue it later from **What happened** without repeating finished cases.")
    if not has_key():
        st.warning("Add your Groq key in the sidebar to run the loop. You can still replay past runs.")
    if not can_write():
        st.info("🔒 On this hosted copy, only the owner can run this (it changes the shared history). Enter the owner passcode in the sidebar, or replay past runs and charts freely.")
    go_btn = st.button("🚀 Start the self-improvement loop", type="primary", disabled=not (has_key() and can_write()))
    st.caption("Leave this tab open while it runs. Stopping midway is safe; the half-tested candidate is marked 'abandoned'.")
    live_box = st.empty()
    if go_btn:
        events: list[dict] = []

        def on_event(ev):
            events.append(ev)
            if ev["type"] in ("stage", "case_done", "proposal", "candidate", "decision", "proposal_invalid",
                              "eval_done", "eval_reused", "converged", "stopped", "loop_end", "loop_start", "resumed"):
                render(events, live_box)
        try:
            Loop(on_event=_thread_safe(on_event), model_factory=agent_model_factory(), llm=proposer_llm()).run(int(iters), subset)
        except Exception as e:
            st.error(f"The loop stopped with an error: {type(e).__name__}: {e}")
        save_history(f"Loop run {events[0]['run_id'] if events else ''}: live harness {V.live_version(V.HISTORY)}")

with tab_replay:
    if not runs:
        st.info("No loop runs yet. Every event of a run is saved and can be replayed here without spending tokens.")
    else:
        rid = st.selectbox("Loop run", runs)
        evs = story.read_events(story.RUNS, rid)
        if not evs:
            st.info("This run has no events.")
        else:
            step = st.slider("Step through the run", 1, len(evs), len(evs), help="Drag to replay the loop event by event.") if len(evs) > 1 else 1
            st.caption(f"Event {step}/{len(evs)}: `{evs[step - 1]['type']}` at {evs[step - 1]['t']}")
            render(evs[:step], st.empty(), where="replay")

with tab_lineage:
    vers = versions()
    if not vers:
        st.info("No versions yet. The first loop run snapshots the current harness as v000.")
    else:
        st.markdown("Every harness the loop has tried. **✓ kept** versions became the live harness in turn; "
                    "**✗ rejected** ones stay here so you can see what didn't work.")
        # which model scored each version (from the loop run that made it; v000 takes the first run's)
        started = {r: next((e for e in story.read_events(story.RUNS, r) if e["type"] == "loop_start"), {}) for r in runs}
        first = next((started[r].get("model") for r in reversed(runs) if started[r]), "unknown model")
        model_for = {m["id"]: started.get(m.get("loop_run"), {}).get("model", first) for m in vers}
        models = list(dict.fromkeys(model_for.values()))
        shown = vers
        if len(models) > 1:
            model = st.selectbox("Model", models, index=len(models) - 1, key="lin-model")
            st.warning(f"Scores from different models aren't comparable, so the chart shows only versions scored on `{model}`.")
            shown = [m for m in vers if model_for[m["id"]] == model]
        sub = st.selectbox("Score shown", SET_NAMES, key="lin-sub",
                           index=next((i for i, n in enumerate(SET_NAMES) if any(n in m.get("scores", {}) for m in shown)), 0))
        xs, ys, cols, texts = [], [], [], []
        for m in shown:
            sc = m.get("scores", {}).get(sub, {}).get("mean_score")
            if sc is None:
                continue
            xs.append(m["id"]); ys.append(sc)
            cols.append({"accepted": GOOD, "rejected": BAD, "baseline": BLUE}.get(m["status"], MUTED))
            texts.append(f"{m['status']}: {m.get('change_summary', '')}")
        if xs:
            fig = go.Figure()
            kept = [(x, y) for x, y, m in zip(xs, ys, [m for m in shown if m.get('scores', {}).get(sub, {}).get('mean_score') is not None]) if m["status"] in ("baseline", "accepted")]
            if kept:
                fig.add_trace(go.Scatter(x=[k[0] for k in kept], y=[k[1] for k in kept], mode="lines", line=dict(color=BLUE, width=2),
                                         name="live harness over time", hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", marker=dict(size=13, color=cols, line=dict(color="white", width=2)),
                                     text=texts, name="versions", hovertemplate="%{x} · %{y:.0%}<br>%{text}<extra></extra>"))
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), yaxis=dict(range=[0, 1.05], title=f"score ({sub})", tickformat=".0%"),
                              plot_bgcolor="white", title="Score of every version", showlegend=True,
                              legend=dict(orientation="h", y=-0.2))
            st.plotly_chart(fig, width="stretch")
            st.caption("Dot colour: blue = baseline, green ✓ = kept, red ✗ = rejected. The line follows the live harness.")
        st.dataframe([{"version": m["id"], "parent": m.get("parent"), "status": m["status"], "model": model_for[m["id"]],
                       "score": m.get("score", m.get("scores", {}).get(sub, {}).get("mean_score")),
                       "parent score": m.get("parent_score"), "change": m.get("change_summary"),
                       "why": m.get("decision") or m.get("error", "")} for m in vers],
                     width="stretch", hide_index=True)
        a, b = st.columns(2)
        ids = [m["id"] for m in vers]
        va = a.selectbox("Compare from", ids, index=0)
        vb = b.selectbox("to", ids, index=len(ids) - 1)
        d = V.diff(V.read_files(V.HISTORY / va), V.read_files(V.HISTORY / vb))
        if not d:
            st.caption("No differences.")
        for x in d:
            st.markdown(f"`{x['file']}` · +{x['added']} / −{x['removed']}")
            st.markdown(diff_html(x["diff"]), unsafe_allow_html=True)
        m = next(m for m in vers if m["id"] == vb)
        if m.get("diagnosis"):
            st.markdown(f"**Why {vb} was proposed:** {m['diagnosis']}")

next_step(PAGE)
