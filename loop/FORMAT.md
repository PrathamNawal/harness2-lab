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
A resumed run drops the old `stopped`/`loop_end` lines and appends.

## Version: `harness_history/<vNNN>/meta.json`
id, parent, status (`baseline`/`accepted`/`rejected`/`invalid`/`evaluating`/`error`/`abandoned`), created_at, iteration, loop_run, change_summary, diagnosis, hypothesis, edits, decision (why), parent_score, score, interval [low, high], error,
scores: {subset: {mean_score, cases_passed, cases, repeats, input_tokens, output_tokens, errors, result_path}}

## Final check: `loop_runs/final_check-<hash>.json`
`python -m loop.final_check --before v000 --after live --subset heldout --repeats N`
`{"id", "status": "done"|"paused", "reason", "created_at", "before", "after", "subset", "repeats", "cases", "model",`
` "before_rate", "after_rate", "diff", "low", "high", "verdict": "better"|"worse"|"no clear difference"}`
The rate and interval fields are present only when status is `done`. No per-case results, so heldout stays unread.
