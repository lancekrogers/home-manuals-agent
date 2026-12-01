# home-manuals-agent

A LangGraph agent that answers troubleshooting questions about the devices in
one smart home, from each device's own manuals. Manuals come in whatever form
they exist in: PDF (including image-only PDFs), support web pages, or photos of
a paper insert. Every answer cites its source and page. When the answer
depends on a diagram, the agent answers from the page image and returns it.

It is built around the questions a real home raises: *which* light? (it asks),
a device that isn't registered (it says so), and a question the manual doesn't
cover (it refuses instead of guessing).

Models run locally on Ollama by default (no API cost). LangSmith evals run
offline until a key is added (see [Configuration](#configuration)).

## Quick start

```bash
just setup                                   # uv sync; creates .env from .env.example
just smoke                                   # one model call + embeddings
# manuals/ and data/ are gitignored: fetch PDFs/photos per manuals/MANIFEST.md
# (URL + sha256 for each), then ingest:
just add-source govee-ceiling-light          # ingest every source in the registry for a device
just add-source sonos-roam-2                 # the source the two questions below use
just ask "The Roam won't pair with my phone" --trace   # asks which Roam, then answers
just ask "Where is the USB-C port on the Roam 2?" --open   # answers from the diagram, opens it
just studio                                  # LangGraph Studio (qa and ingest graphs)
just test                                    # unit tests: no models, no network
just eval full                               # full experiment, 10 evaluators
```

## How it works

### Question graph (`src/hma/qa/`)

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	resolve_device(resolve_device)
	clarify(clarify)
	not_in_home(not_in_home)
	retrieve(retrieve)
	grade(grade)
	rewrite(rewrite)
	answer(answer)
	diagram(diagram)
	refuse(refuse)
	__end__([<p>__end__</p>]):::last
	__start__ --> resolve_device;
	clarify --> retrieve;
	grade -.-> answer;
	grade -.-> diagram;
	grade -.-> refuse;
	grade -.-> rewrite;
	resolve_device -.-> clarify;
	resolve_device -.-> not_in_home;
	resolve_device -.-> retrieve;
	retrieve --> grade;
	rewrite --> retrieve;
	answer --> __end__;
	diagram --> __end__;
	not_in_home --> __end__;
	refuse --> __end__;
```

| Node | What it does |
|---|---|
| `resolve_device` | Matches the question against the device registry (names, models, aliases). Falls back to an LLM limited to the registry's ids. |
| `clarify` | `interrupt()` with the candidates when more than one device matches. Resume with `Command(resume=device_id)`. |
| `not_in_home` | No registered device matches. No retrieval. |
| `retrieve` | Chroma search, always filtered to the resolved device. |
| `grade` | The judge model decides whether the excerpts answer the question, and whether the answer needs a picture. |
| `rewrite` | Rewrites the search query from the grader's reason. At most 2 times. |
| `answer` | Structured answer. Citations are limited to excerpts that were actually retrieved. |
| `diagram` | Answers from the page image plus excerpts and returns the image path. |
| `refuse` | Deterministic. Never invents an answer, and says what it searched for. |

### Ingest graph (`src/hma/ingest/graph.py`)

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	validate(validate)
	extract_pdf(extract_pdf)
	extract_web(extract_web)
	extract_photo(extract_photo)
	diagrams(diagrams)
	index(index)
	__end__([<p>__end__</p>]):::last
	__start__ --> validate;
	diagrams --> index;
	extract_pdf -.-> __end__;
	extract_pdf -.-> diagrams;
	extract_photo -.-> __end__;
	extract_photo -.-> diagrams;
	extract_web -.-> __end__;
	extract_web -.-> diagrams;
	validate -.-> __end__;
	validate -.-> extract_pdf;
	validate -.-> extract_photo;
	validate -.-> extract_web;
	index --> __end__;
```

- **PDF:** text layer; the vision model transcribes pages without one, or
  every page when a source sets `vision: true` because its text layer is
  incomplete.
- **Web:** trafilatura main content, split by headings; an HTML snapshot is
  kept.
- **Photos:** ordered by file name, rotated upright from EXIF, transcribed.
- **`diagrams`:** flags pages with diagrams and indexes a text description
  next to the page text.
- **Re-adding a source** replaces its chunks; there are no duplicates.

### Devices (`registry/home.yaml`)

| Device | Source |
|---|---|
| Govee ceiling light (H60A1) | PDF with no text layer (vision) |
| Sonos Roam 2 | Quick start PDF whose text layer drops the setup steps (`vision: true`) |
| Sonos Roam | Web guide + photographed quick start (a stand-in photo) |
| Philips Hue Bridge v2 | Support web page |
| IKEA SYMFONISK table lamp | None. Questions about it are refused. |

## Evals (`evals/`)

The dataset (`evals/dataset.jsonl`) was written from the manual pages before
the code it tests. Categories: troubleshooting, procedure, spec, diagram,
ambiguous device, not in home, not in manual.

| Evaluator | Kind | Checks |
|---|---|---|
| `must_include` | code | Exact facts in troubleshooting and spec answers |
| `device_resolution` | code | Right device, or asked with the right candidates, or reported not-in-home |
| `refusal` | code | Refused exactly when the manuals don't cover it |
| `citations` | code | Cited page text (looked up in the index) belongs to the device and supports the answer |
| `diagram` | code | Returned the page image and cited the diagram page |
| `trajectory` | code (agentevals) | Strict match of the node path, e.g. two rewrites then refuse |
| `refusal_names_search` | code | Refusals name the queries they tried |
| `correctness` | LLM judge (openevals) | Answer vs reference |
| `groundedness` | LLM judge (openevals) | No claims beyond the retrieved text |
| `retrieval_relevance` | LLM judge (openevals) | Retrieved text relates to the question |
| `extraction_line_recall` | code | Each extractor recovers the ground-truth lines (`evals/extraction/cases.yaml`) |

Latest full run (`full-final-ec96fb5e`, 40 rows, local models): the code
evaluators (must_include, device_resolution, refusal, citations, diagram) score
1.00, trajectory 0.97, correctness 0.97, groundedness 0.95, retrieval relevance
1.00. The two judge misses were checked against the manual pages and are judge errors; the
trajectory miss is a real extra rewrite. The run after the pairing changes
(`present-008-a5fe464d`, 2026-12-01) repeats those numbers with the added
`refusal_names_search` evaluator (0.83 over 6 rows; the miss is a "no manual"
refusal that never rewrote — a calibration note for the pairing session). Qwen led or tied Gemma as the answering model
on every code evaluator (`full-qwen3.8-v3` vs `full-gemma4-v3`; one Gemma miss was a since-fixed resolver crash).

Known gap: in diagram answers, an extra unsupported detail isn't measured.
The groundedness judge can't see the page image, so it's switched off for
image answers.

The judge model is a different model family from the answering model. On
Ollama, structured output uses tool calling: the `json_schema` method hung
on long prompts.

## Beyond one home

The same shape fits a fleet of field equipment, such as ATMs. Each site has
its own mix of machine models, the documentation arrives as vendor PDFs,
scanned bulletins and web pages, and a technician's question has to resolve to
the machine actually at that site before any retrieval. The registry plays the
site's asset inventory, clarify becomes "the lobby ATM or the drive-up one?",
and not-in-home becomes "that model isn't deployed here".

### Online evals (not built)

The suite above is offline: known questions, reference answers. With real
users you also want checks on runs nobody predicted:
- Trace every run with the device, outcome and model as metadata.
- Run the reference-free code checks on every run: `citations` (the cited
  page belongs to the resolved device) and `trajectory` (refusals took
  exactly two rewrites; not-in-home never retrieved).
- Run `groundedness` and `retrieval_relevance` on a sample of answers, with
  the judge in another model family.
- Send failing and down-voted runs to an annotation queue; each reviewed run
  becomes a new row in the offline dataset.
- Alert when the clarify rate jumps (a missing alias), the refusal rate jumps
  (a missing or changed manual), or a new manual's extraction recall falls
  below 0.9.

## Known limits

- The dataset is 40 rows over about 25 chunks, and its references were
  checked by the author, not an independent reviewer.
- The photo source is a stand-in made from a rendered page
  (`scripts/make_photo_standin.py`); real photos of paper inserts (glare,
  curl, perspective) are untested.
- The Govee model (H60A1) is assumed; the light didn't answer on the LAN.
- A web page without headings is one section, so its citations point at the
  page, not the exact passage. The original Roam's "flashing orange" question
  needs a rewrite because of it.
- Diagram answers can add a detail the page doesn't support, and no evaluator
  measures that (see Evals).

## Configuration

`.env` (created by `just setup`). Models are `provider:model` strings:

```
HMA_CHAT_MODEL=ollama:qwen3.8:27b-mlx
HMA_VISION_MODEL=ollama:qwen3.8:27b-mlx
HMA_EMBED_MODEL=ollama:embeddinggemma-2:740m
HMA_JUDGE_MODEL=ollama:gemma4:26b-mlx
LANGSMITH_TRACING=false          # offline: nothing leaves the machine
LANGSMITH_TEST_TRACKING=false
```

- **Hosted models:** run `uv sync --extra openai` (or `anthropic`), change
  the prefixes and add the key.
- **LangSmith:** set `LANGSMITH_TRACING=true`, `LANGSMITH_TEST_TRACKING=true`
  and `LANGSMITH_API_KEY`. The same experiments then upload, so traces and
  comparisons appear in the UI.
- **Offline is enforced by a test.** `tests/test_offline_no_upload.py`
  records HTTP sends and fails if an offline eval run tries to upload.

## Layout

```
src/hma/   config, records, registry, index, app (wiring), cli
           extract/{pdf,web,photo,vision,diagrams}.py
           ingest/graph.py   qa/{state,nodes,graph}.py
evals/     dataset.jsonl, extraction/cases.yaml, target.py, evaluators.py,
           run.py, extraction_quality.py, sync_dataset.py, test_*.py
tests/     unit tests with fakes (no models, no network)
manuals/   MANIFEST.md only; PDFs and photos stay local (gitignored)
```

Manuals are the manufacturers' own free downloads (Govee CDN, sonos.com,
philips-hue.com). They aren't committed; `manuals/MANIFEST.md` lists URLs and
checksums.
