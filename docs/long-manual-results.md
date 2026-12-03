# One full-length manual: what broke, what was changed

The first five manuals are short: about 25 chunks in all. This note records
what happened when a 46-page manual was added (Graywind smart blinds, device
`graywind-blinds`), which change was made because of it, and what is still
wrong.

## Setup

- 24 dataset rows were written from the rendered page images before the agent
  was run on the manual: 22 answerable, 2 not in the manual.
- The manual is local only (no public URL is registered), so these rows run
  only where the PDF has been added with `just add-source`.
- Runs, all on the default local models:

| Run | Search | Rows |
|---|---|---|
| `phase3-4475e86c` | embedding search only | 66 (40 original, 2 room, 24 Graywind) |
| `phase4-cc01ccd6` | embedding search merged with keyword search | the same 66 |
| `phase5-412f59d0` | the same, after follow-up questions were added | 71 (5 follow-up rows added) |

## Ingest

| Measure | Value |
|---|---|
| Pages read from the page image instead of the PDF text layer | 46 of 46 (the text layer is corrupt; no flag was needed) |
| Line recall on two hand-transcribed pages (`just eval-extraction`) | 1.00 from the image; 0.57 and 0.60 from the text layer |
| Cold ingest time | about 16 minutes over the crashed run and its resume: one transcription and one diagram call per page |
| Chunks | 80: 46 page-text chunks, 34 picture descriptions |
| Chunk size, characters | minimum 96, median 469, maximum 2,444 |
| Index on disk | 1.3 MB before, 2.4 MB after |
| Pages with no diagram verdict from the vision model | 1 (page 25), indexed as text only |
| Time to an answer, models loaded, one run each | 7 s and 9 s for two text answers on this manual; 9 s for a refusal after two rewrites. For comparison: 5 s for a text answer on a one-page manual |

The first ingest crashed after ten minutes on page 25, when the vision model
returned no diagram verdict. A page like that is now retried once, indexed as
text only, and reported.

## Baseline: embedding search only

14 of the 24 Graywind rows had at least one miss. The first search held every
expected page in its four chunks for 11 of the 22 answerable questions. On
the other manuals the same measure is 28 of 28.

Two answerable questions were refused ("flashing orange", "group control"),
and four more were answered only after a rewrite. Pages of look-alike steps
("hold for 6s, the blind jogs 1x") are close together for the embedding
model, and four pages (3, 9, 27 and 45) came back for many unrelated
questions.

## The change: keyword search beside the embedding search

A search now ranks the device's chunks twice, by embedding similarity and by
BM25 over the words of the question (stop words left out), and merges the two
rankings by reciprocal rank (`src/hma/index.py`).

Variants were compared offline on the 22 answerable questions, counting how
often every expected page is in the first four chunks:

| Variant | Graywind | Other manuals |
|---|---|---|
| Embedding search (before) | 11 of 22 | 28 of 28 |
| Keyword ranking alone, stop words left out | 19 of 22 | 28 of 28 |
| **Merged (landed)** | **16 of 22** | **28 of 28** |
| Merged, with the embedding model's query and document prefixes (stop words kept) | 18 of 22 | 28 of 28 |
| Embedding search with `k` raised from 4 to 8 | 17 of 22 | 28 of 28 |

Three cautions about that table:

- The variants were chosen on the same 22 questions they are scored on, so
  the gain is optimistic.
- Keyword ranking alone scores highest, but the questions were written by
  someone looking at the pages, so they share the manual's words more than a
  real question would. The merge was landed because it doesn't depend on
  that.
- The prefixes need the whole index re-embedded and a setting per embedding
  model. They were measured, not landed.

### Result on the full suite

`just eval-compare phase3 phase4`:

- Original 40 rows: no row went from pass to fail. One improved: the
  original Roam's "flashing orange" question no longer needs a rewrite.
- Graywind rows with a miss: 14 before, 11 after.
- Wrong refusals: 2 before, 0 after.

| Evaluator | Before | After |
|---|---|---|
| `must_include` | 0.94 | 0.97 |
| `correctness` | 0.84 | 0.89 |
| `refusal` | 0.97 | 1.00 |
| `citations` | 0.94 | 0.95 |
| `trajectory` | 0.85 | 0.92 |
| `retrieval_relevance` | 0.95 | 1.00 |
| `groundedness` | 0.97 | 0.90 |
| `diagram` | 0.80 | 0.80 |

Rows the change was meant to fix, and what happened:

| Row | Before | After |
|---|---|---|
| Flashing orange light | refused after two rewrites | answered from page 6, all checks pass |
| Remote setting mode | "the manual does not provide the steps" | answered from page 32, all checks pass |
| Delete both limits | answered after a rewrite | answered on the first search |
| Wake from sleep | answered after a rewrite | first search finds the page; **the answer is now wrong** (see below) |
| Reset the motor | right answer, by way of the picture | first search finds the page; **the answer is now wrong** (see below) |
| App option by motor type | named one of two options | names both |
| Group control | refused | answered after two rewrites, steps incomplete |
| Add a second remote | answered after a rewrite | still needs a rewrite |

`groundedness` fell because of the two wrong answers and the battery row. In
all three the retrieved page was right and the answer added something the
page text doesn't say.

## What is still wrong (11 rows in `phase4-cc01ccd6`)

**1. The page shows what to press; the transcription doesn't say (3 rows).**

- *Reset the motor.* The page prints "Hold for 16s" under a drawing of a
  finger on the motor's button. The transcription keeps the words and loses
  the object. The answer borrowed the buttons from the "Unpair" procedure
  above it on the same page: wrong. Before the change this question went to
  the diagram node, which looks at the page image, and was answered
  correctly. The comparison scores this row as improved (path and citations
  now pass). It got worse.
- *Wake from sleep.* Same cause: "Hold for 2s" under a drawing. The answer
  says to hold "1" on the remote; the page shows the motor's button. The
  picture description for this page is wrong too (it describes a hand holding
  a remote).
- *Remote battery.* The answer says two CR2450 cells. The page shows one; the
  "x2" beside it belongs to the screws.
- The `correctness` judge passed both wrong button answers. `groundedness`
  caught them.
- Next change this points to: a transcription prompt that writes down what a
  drawing shows being pressed or held. Giving text answers the page's picture
  description would fix the reset row (that description is right) and not
  the wake-up row (that one is wrong).

**2. Right page, answered through the diagram node (3 rows).** Bottom limit,
bracket spacing, inside mount. The first two answers are right; the third
stops before the steps on page 18 (see 4). The rows expect the text path, so
`trajectory` misses. Nearly every page of this manual has a drawing, so
whenever the grader says a picture would help, one is available.

**3. Page 5 is never retrieved (2 rows).**

- "My new blinds don't respond to anything out of the box" shares no words
  with the page, whose text is a warning line and four part labels. The
  answer talks about charging instead of the signal blocker.
- "Where is the reset button on the motor?" ranks page 5 third by keywords
  and 37th by embedding, so the merge leaves it out. The diagram node then
  shows another page's drawing.

**4. A procedure that runs over two pages (1 row, and part of another).**
Group control is on pages 33–34. Page 33 is found after two rewrites; page
34, with the steps that add a channel and finish, is not. Inside mount
(pages 17–18) has the same shape: page 18 is not retrieved.

**5. The citation check, not the answer (1 row).** The app-option answer is
right and cites the right two pages. The check wants half the key words of
the reference's first sentence on each cited page, and that sentence is "It
depends on the motor."

**6. A wrong reference (1 row).** The second-remote reference said how to put
the new remote into setting mode. Its cited page only says "refer to Page 28"
for that step. The reference was corrected after this run; it is the only
reference row changed.

## The later full run

`phase5-412f59d0` ran the same search on the same 24 rows after the
follow-up work, with the corrected second-remote reference.

- 12 of the 24 rows had a miss, against 11 in `phase4`.
- The second-remote answer now passes `correctness`. It still needs a rewrite
  first, so the row still misses `trajectory`.
- "Remote setting mode" went from pass to fail: the answer left out choosing
  the channel first, and the judge called it incomplete. Nothing on that
  row's path changed between the runs. Treat one row either way as noise at
  this size.
- The other ten rows missed for the same reasons as before.

## Icon fidelity

Checked by hand on the remote-programming rows.

- Where the page prints the button's symbol, the answer names the right
  button: ♡ and ↓ for the bottom limit, ♡ and □ for the favorite position,
  ↑ for speed, □ for direction and for the paired remote, ◀ ▶ and "P" for
  the new remote.
- Answers repeat the symbol and never say "Stop" or "Favorite". The remote's
  legend is on page 9; it is not used to name buttons.
- Where the page only draws what to press, the answer is wrong or vague (see
  1 above; method 2 of "reverse the direction" says "hold the button" with
  no object).

## Other things the run showed

- Answers sometimes showed the user pieces of the model's own answer
  format: `<answer>` tags, a "Cited excerpts:" line, a JSON copy. Four
  diagram answers did in the first two runs. A fix for those four shapes
  went in before the third run, which then showed two more (an empty
  `<excerpts>` block, and a tool call whose answer field ended with part of
  the schema). All six are now stripped from every answer, each with a test.
  No evaluator looks for this, so a seventh shape would go unnoticed.
- The diagram node takes the highest-ranked retrieved page that has a
  drawing. On a manual where most pages have one, that is whatever page
  ranks first, which may not be the one asked about.

## Not done

- No reranking step, no change to `k`, no chunking by section, no neighbour
  pages. The misses in 3 and 4 are where those would be tried next.
- Variant mix-ups could not be tested: which motor is installed isn't
  recorded, so the row that depends on it expects both options.
