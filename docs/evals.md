# Evals: tooling, run history and notes

The README has the evaluator table and the latest results. This note has the
rest: how the local tooling works, what each run changed, and what online
evals would add.

## Running the suite

- `just eval` runs ten evaluators over every row. `just eval <prefix>` names
  the experiment. Results are written to `data/experiments/`.
- `just eval-device <id>` and `just eval-category <name>` run only one
  device's rows or one category's.
- `just eval` needs every device ingested. Rows for a manual that exists
  only on another machine are set aside and named.
- An eleventh evaluator, `extraction_line_recall`, checks that each extractor
  recovers the ground-truth lines in `evals/extraction/cases.yaml`. It runs
  with `just eval-extraction` and needs the local manuals and their
  transcription caches.
- The dataset's categories are troubleshooting, procedure, spec, diagram,
  ambiguous device, not in home, not in manual and follow-up (rows that
  carry earlier turns as `history`).

## Showing that a change helped

LangSmith is off, so the comparison tooling is local:

```bash
just eval before            # run, change something, run again
just eval after
just eval-compare before after
```

- **`just eval`** exits 1 when an evaluator's mean is below its value in
  [`evals/thresholds.yaml`](../evals/thresholds.yaml) or a row ends without
  an outcome.
- **`just eval-compare`** prints both runs' means, every row that flipped
  between pass and fail, verdicts lost to judge errors, and rows or
  evaluators present in only one run. It exits 1 when a row goes from pass to
  fail.
- **Judge errors are counted.** A local judge sometimes writes its analysis
  as prose and never records a verdict. That verdict is asked for once more
  (a typed schema, then a follow-up asking the judge to record the verdict
  its own analysis reached). Whatever is still missing is listed by row at
  the end of the run.
- **Real questions become eval rows.** `just ask` logs each question, device,
  outcome and node path to `data/asks.jsonl` (local, not in git).
  `just promote-ask` turns one into a draft row. The draft fails the dataset
  tests until a person has checked the answer against the page and set
  `checked_by`.
- **Human review.** `just review-sample` prints rows to check against the
  manual pages, and `just mark-reviewed <key> <name>` records that someone
  did.

## Run history

Each change was measured with `just eval-compare`.

| Run | Rows | Change | Effect |
|---|---|---|---|
| `present-008-a5fe464d` | 40 | baseline | 8 judge verdicts lost to errors |
| `phase1-7009a9a1` | 40 | judge retry, thresholds | 0 flips; all 8 verdicts recovered |
| `phase3-4475e86c` | 66 | room matching, Graywind rows added | 0 flips in the 40; 14 of 24 Graywind rows miss, 2 of them wrong refusals |
| `phase4-cc01ccd6` | 66 | keyword search merged with the embedding search | In the 40, none went from pass to fail and one from fail to pass (a rewrite no longer needed). 11 of 24 Graywind rows miss, no wrong refusals |
| `phase5-412f59d0` | 71 | follow-ups, chat | 0 flips in the 40; 12 of 24 Graywind rows miss; 4 of 5 follow-up rows pass |

Two of those lines need a caution:

- Between `phase4` and `phase5` one Graywind row went from pass to fail with
  no change to its code path (a shorter answer the judge called incomplete).
  With local models at this size, one row either way is noise.
- The keyword search made two Graywind answers worse while their scores got
  better. "Reset the motor" and "wake from sleep" now name the wrong control.
  `correctness` passed both, and `groundedness` caught them.

Evaluator means on the long manual's 24 rows in `phase5-412f59d0`:
`correctness` 0.77, `trajectory` 0.79, `groundedness` 0.83, `must_include`
0.88, `citations` 0.89, and 1.00 for `device_resolution`, `refusal` and
`retrieval_relevance`. Its one diagram row fails. Causes are in
[long-manual-results.md](long-manual-results.md).

The one follow-up row that failed in `phase5-412f59d0` asked "which device?"
over the word "light". After the fix all five pass (`followups-57602d49`).

## Notes

- The two judge misses on the short manuals are the same two rows in every
  run: "How do I skip to the next song" (groundedness) and "Which top button
  is the microphone" (correctness). Their answers were checked against the
  manual pages, and the judge is wrong on both.
- A judge sometimes gives no verdict even after the retry: 2 of 150 verdicts
  in the latest run. They are listed by row at the end of the run and left
  out of the averages.
- Qwen led or tied Gemma as the answering model on every code evaluator
  (`full-qwen3.8-v3` vs `full-gemma4-v3`, 40 rows; one Gemma miss was a
  since-fixed resolver crash).
- The judge model is from a different model family than the answering model.
  On Ollama, structured output uses tool calling, because the `json_schema`
  method hung on long prompts.
- Time to an answer with the models already loaded, one run each: 5 to 9
  seconds for a text answer, 18 for a diagram answer, 9 for a refusal after
  two rewrites.
- The groundedness judge can't see the page image, so it is switched off for
  diagram answers.
- The search variants for the long manual were compared on the same
  questions they are scored on, so that gain is optimistic.

## Online evals (planned, not built)

The suite above is offline: known questions, reference answers. With real
users you also want checks on runs nobody predicted:

- Trace every run with the device, outcome and model as metadata.
- Run the reference-free code checks on every run: `citations` (the cited
  page belongs to the resolved device) and `trajectory` (refusals took
  exactly two rewrites; not-in-home never retrieved).
- Run `groundedness` and `retrieval_relevance` on a sample of answers, with
  the judge in another model family.
- Send failing and down-voted runs to an annotation queue. Each reviewed run
  becomes a new row in the offline dataset.
- Alert when the clarify rate jumps (a missing alias), the refusal rate jumps
  (a missing or changed manual), or a new manual's extraction recall falls
  below 0.9.
