# What the loop writes (for the app)

## Run state: `loop_runs/<run_id>.state.json`
`{"run_id", "status": "running"|"finished"|"paused"|"failed", "reason": str, "updated_at", "params": {...}}`
`running` with no live process means it was killed: `python -m loop.outer_loop --resume <run_id>`.

## Event log: `loop_runs/<run_id>.jsonl`
Every line: `{"t", "run_id", "type", ...}`. `iteration` numbers each candidate tried (1, 2, 3, ...); `round` is the proposer call it came from.

| type | fields |
|---|---|
| `loop_start` | iterations (= rounds), subset, parent, cases[ids], model, proposer_model, repeats, screen_repeats, candidates |
| `eval_start` | version, kind (`loop-baseline`/`loop-screen`/`loop-candidate`), iteration, cases |
| `case_done` | version, iteration, kind, case, repeat, score, passed, error, failed[checks], tools[names] |
| `eval_done` / `eval_reused` | version, kind, iteration, summary, result_path. summary: cases, cases_passed (passed every repeat), mean_score (pass rate), repeats, errors, input_tokens, output_tokens |
| `stage` | iteration, round, stage (diagnose/propose/validate/evaluate/decide), text; diagnose adds parent, parent_score, failing[]; evaluate adds version |
| `proposal` | iteration, round, diagnosis, hypothesis, change_summary, edits, usage |
| `proposal_invalid` | iteration, round, text, version? |
| `candidate` | iteration, round, version, parent, diff[{file, diff, added, removed}] |
| `screen` | iteration, version, promising, diff, low, high, cases |
| `decision` | iteration, version, parent, accepted, text, parent_score, score, diff, low, high, fixed[], broken[], parent_tokens, tokens, screened_out |
| `converged` | version, text |
| `resumed` | text |
| `stopped` | status (`paused`/`failed`), reason (`quota`/`eval_errors`/`interrupted`/`error`), text |
| `loop_end` | live, status (`finished`/`paused`/`failed`) |

`diff`, `low`, `high`: candidate minus parent pass rate with its 95% paired bootstrap interval (0..1). For `screened_out` decisions they cover only the screen cases.
A round validates all its candidates, then scores them together, then decides each; at most one (the best that cleared the bar) is `accepted`.
`eval_done.result_path` is null for screens. Full evals are saved to `evals/results/<run_id>_<version>_<subset>.json`; there `summary.mean_score` is the share of checks passed (as in manual evals) and `summary.pass_rate` is the loop's score.

A resumed run drops the old `stopped`/`loop_end` lines and appends.

## Version: `harness_history/<vNNN>/meta.json`
id, parent, status (`baseline`/`accepted`/`rejected`/`invalid`/`evaluating`/`error`/`abandoned`), created_at, iteration, loop_run, change_summary, diagnosis, hypothesis, edits, decision (why), parent_score, score, interval [low, high], error,
scores: {subset: {mean_score, cases_passed, cases, repeats, input_tokens, output_tokens, errors, result_path}}

## Final check: `loop_runs/final_check-<hash>.json`
`python -m loop.final_check --before v000 --after live --subset heldout --repeats N`
`{"id", "status": "done"|"paused", "reason", "created_at", "before", "after", "subset", "repeats", "cases", "model",`
` "before_rate", "after_rate", "diff", "low", "high", "verdict": "better"|"worse"|"no clear difference"}`
`before`/`after` are version ids (`live` is resolved; `unversioned-<hash>` if live/ was hand-edited).
The rate and interval fields are present only when status is `done`. No per-case results, so heldout stays unread.

## Plugging in other runners
`--remote [--model NAME]` on both commands scores on the free GitHub runners (`loop/remote.py`); a resumed run keeps that choice.
`Loop(evaluate=f)` and `final_check.check(evaluate=f)`: `f(jobs)`, `jobs = [(harness_dir: Path, case_ids: list[str], repeats: int), ...]`, returns one `{"results": [...]}` per job, in order. Each result is `evals.run_evals.run_case()`'s dict plus `"repeat"`; a failed case sets `error` (never score it). Raise `loop.proposer.QuotaExceeded` to pause the run. `f` should save its own progress so a resumed run does not repeat finished work, and should not reuse one sample for two different case-id lists (screen vs full). The default is `loop.evaluator.LocalEvaluator`.
