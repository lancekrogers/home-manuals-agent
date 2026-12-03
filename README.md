<p align="center">
  <img src="docs/images/logo.png" alt="Home-Manuals Agent logo" width="180" height="180">
</p>

# Home-Manuals Agent

[![Built with Festival](https://img.shields.io/badge/built%20with-Festival-2ea44f)](https://github.com/Obedience-Corp/festival)
![tests](https://img.shields.io/badge/tests-311%20passing-brightgreen)
[![Python](https://img.shields.io/badge/python-3.13-3776AB)](https://www.python.org)
[![evals](https://img.shields.io/badge/evals-40%20rows%20%C2%B7%2010%20evaluators-1f6feb)](#-evals)
[![models](https://img.shields.io/badge/models-Ollama%20local-8957e5)](https://ollama.com)
![LangSmith](https://img.shields.io/badge/LangSmith-offline-lightgrey)

**Troubleshooting answers from your devices' own manuals — cited to the page,
and honest when the manual is silent.**

A LangGraph agent for one smart home. Manuals come in whatever form they
exist in — PDFs (including image-only scans), support web pages, and photos
of a paper insert — and the agent answers strictly from them:

| | | |
|---|---|---|
| 📎 **Cited answers**<br>Every answer points to the exact page it came from | 🖼️ **Diagram answers**<br>Answers from the page image and returns it | ❓ **Asks, never guesses**<br>Several devices match? It asks which one |
| 🚫 **Refuses honestly**<br>Not in the manual? It says so and lists the queries it tried | 🏠 **Knows your home**<br>An unregistered device is reported, not invented | 🖥️ **Local by default**<br>Ollama models, no API cost; LangSmith stays offline ([Configuration](#-configuration)) |

## 👀 See it in action

Real `just ask` sessions on local models — clarify, answer with citations,
refuse with the queries it tried, return the diagram, and report an
unregistered device (4–19 s per question):

![Terminal session: clarify, cited answer, refusal, diagram answer, not-in-home](docs/images/demo-session.png)

<details>
<summary><b>Raw transcript</b></summary>

```text
$ just ask "The Roam won't pair with my phone"
Which device do you mean?
  1. Sonos Roam 2 (sonos-roam-2)
  2. Sonos Roam (sonos-roam)
Number: 1

To pair Sonos Roam 2 with your phone via Bluetooth:

1. Press and hold the Bluetooth button on the back of Roam 2 until the status
   light turns blue (flashing blue means it's in Bluetooth pairing mode).
2. On your phone, open your Bluetooth settings and connect to "Roam 2" from
   the list of available devices.
...
  source: roam2.pdf#p1 (page 1)
outcome: answered

$ just ask "Is the Roam 2 waterproof?"
The Sonos Roam 2 manual I have doesn't cover that. I searched for:
Is the Roam 2 waterproof?; Roam 2 water resistance IP rating; Roam 2 waterproof
rating.
outcome: refused

$ just ask "Where is the USB-C port on the Roam 2?" --open
The USB-C port is on the back/side of the Sonos Roam 2, located at the bottom
of the left edge, below the Power button and the Bluetooth button.
  source: roam2.pdf#p1 (page 1)
  diagram: data/pages/e2f52380bb7012e1/p1.png
outcome: answered

$ just ask "My thermostat shows E3"
I couldn't find a registered device for that question ("My thermostat shows E3").
This home has manuals for: light, lighting hub, portable speaker, speaker lamp.
outcome: not_in_home
```

</details>

`--trace` prints each node's decision on the way
(`[resolve_device] … [grade] …`); `--open` opens the returned diagram.

## 🚀 Quick start

> [!NOTE]
> Requires [`uv`](https://docs.astral.sh/uv/), [`just`](https://github.com/casey/just),
> and [Ollama](https://ollama.com) serving the models your `.env` names —
> `just smoke` verifies all of it.

Pull the three default models first. The two `-mlx` builds are about 18 GB
each and need Apple Silicon; on other hardware, name other models in `.env`
([Configuration](#-configuration)).

```bash
ollama pull qwen3.8:27b-mlx          # answers, page transcription, diagrams
ollama pull gemma4:26b-mlx           # retrieval grader and eval judge
ollama pull embeddinggemma-2:740m    # embeddings
```

Then, from a fresh clone:

```bash
just setup                           # uv sync; creates .env from .env.example
just smoke                           # one model call + embeddings
just add-source hue-bridge           # fetch and index the Hue Bridge support page
just ask "What does the middle light on the Hue Bridge mean?"
```

The Hue Bridge manual is a web page, so this works with nothing downloaded.
The PDF and photo manuals have to be fetched first (see the note below).

| Command | What it does |
|---|---|
| `just setup` | Install dependencies and create `.env` from `.env.example` |
| `just smoke` | One model call and an embedding — verifies Ollama and the models work |
| `just add-device <id> --name … --type … --manufacturer … --model …` | Register a device (`--alias`, `--room` optional). No YAML editing |
| `just add-source <device> [source]` | Extract and index a manual: a PDF path, a URL (PDF or web page) or a folder of photos. Without a source, every source the registry lists for the device |
| `just devices` | Every device, its sources, and whether each one is indexed |
| `just fetch-manuals` | Download the PDFs the registry lists and this clone lacks, checked against their sha256 |
| `just refresh <device>` | Re-fetch a device's web pages and say whether they changed |
| `just remove-source <device> <source>` | Unregister a source and delete its chunks |
| `just ask "<question>"` | Ask the agent: `--trace` shows each node's decision, `--open` opens the returned diagram, `--device <id>` skips device matching |
| `just studio` | LangGraph Studio — the `qa` and `ingest` graphs |
| `just test` | Unit tests — no models, no network |
| `just lint` | Ruff check and format check |
| `just eval` | Full experiment — 40 rows, 10 evaluators ([Evals](#-evals)). Needs every device ingested. Exits 1 below the thresholds |
| `just eval-compare <a> <b>` | Two experiments side by side: means, rows that flipped, verdicts lost to judge errors |
| `just promote-ask` | Turn a question you asked into a draft dataset row |
| `just eval-extraction` | Extraction recall per source. Needs the local manuals and their transcription caches |

`hma` works from any directory: paths in the registry and the index are
relative to the project, and the CLI switches to it (`HMA_HOME` overrides
where that is). A file path you type is read from the directory you are in.

> [!IMPORTANT]
> `manuals/` and `data/` are gitignored — a fresh clone has no manuals.
> `just fetch-manuals` downloads the PDFs that have a URL in the registry and
> checks each against its recorded sha256; then `just add-source <device>`
> indexes them. A manual with no URL (a file someone gave you, photos of a
> paper insert) exists only where it was added: `just devices` shows which
> those are ([`manuals/MANIFEST.md`](manuals/MANIFEST.md)).

### Adding your own device

```bash
just add-device graywind-blinds --name "Graywind smart blinds" --type blinds \
    --manufacturer Graywind --model 58509 --alias blinds --room Office
just add-source graywind-blinds ~/Downloads/blinds-guide.pdf   # a file
just add-source graywind-blinds https://example.com/guide.pdf  # or a URL
just add-source graywind-blinds ~/Pictures/blinds-insert/      # or phone photos
just ask "How do I change the blind's speed?"
```

- A file from outside the project is copied into `manuals/<device>/`, so the
  registry holds only project-relative paths.
- A URL is fetched once. If it serves a PDF, the PDF is saved and its URL and
  sha256 are recorded; otherwise it is indexed as a web page.
- `add-device` refuses an id that exists, and a name or alias that already
  picks out another device (it would turn that device's questions into
  "which one do you mean?"). `--allow-shared` accepts that.
- iPhone photos are HEIC and need an optional decoder: `uv sync --extra heic`.
  It is optional because its wheels bundle LGPL and GPL libraries
  (libheif, libde265, x265).

## 🏗️ How it works

```mermaid
flowchart LR
    subgraph sources["Manual sources"]
        PDF["PDF manuals<br/>+ image-only scans"]
        WEB["Web support<br/>pages"]
        PHOTO["Photos of<br/>paper inserts"]
    end

    subgraph ing["Ingest graph"]
        EX["extract → diagrams<br/>(vision model)"]
    end

    REG[("Registry<br/>devices + sources")]
    IDX[("Chroma index<br/>per device")]

    subgraph qag["Question graph"]
        QA["resolve → retrieve → grade<br/>→ answer · diagram · refuse<br/>(judge model)"]
    end

    OUT(["Cited answer,<br/>diagram, or refusal"])

    PDF --> EX
    WEB --> EX
    PHOTO --> EX
    REG -->|"validate device + source"| EX
    EX --> IDX
    REG -->|"which devices exist"| QA
    IDX -->|"pages for one device"| QA
    QA --> OUT

    style sources fill:#f8fafc,stroke:#cbd5e1,color:#475569
    style ing fill:#f8fafc,stroke:#cbd5e1,color:#475569
    style qag fill:#f8fafc,stroke:#cbd5e1,color:#475569
    classDef store fill:#f0f9ff,stroke:#0284c7,color:#0c4a6e
    classDef goal fill:#ecfdf5,stroke:#059669,color:#065f46
    class REG,IDX store
    class OUT goal
```

Every model call — vision, grading, answering — runs on Ollama locally by
default (LangSmith off). The two graphs below are the moving parts:

### ❓ Question graph (`src/hma/qa/`)

```mermaid
flowchart TD
    S([start]) --> RD{"Resolve device"}
    RD -->|"no match"| NIH["Not in this home"]
    RD -->|"several match"| CL{"Which one?"}
    RD -->|"one match"| RET["Retrieve pages<br/>for that device"]
    CL -->|"user picks"| RET
    RET --> GR{"Answers the question?"}
    GR -->|"yes, needs a picture"| DIAG["Diagram answer<br/>+ page image"]
    GR -->|"yes"| ANS["Answer + citations"]
    GR -->|"no, try another query"| RW["Rewrite the query<br/>(max 2)"]
    RW --> RET
    GR -->|"no, nothing left to try"| REF["Refuse<br/>lists what it tried"]
    ANS --> E([end])
    DIAG --> E
    REF --> E
    NIH --> E

    classDef ask fill:#fffbeb,stroke:#d97706,color:#78350f
    classDef good fill:#ecfdf5,stroke:#059669,color:#065f46
    classDef stop fill:#fef2f2,stroke:#dc2626,color:#7f1d1d
    classDef rerun fill:#eff6ff,stroke:#2563eb,color:#1e3a8a
    classDef plain fill:#f8fafc,stroke:#94a3b8,color:#334155

    class RD,CL,GR ask
    class ANS,DIAG good
    class NIH,REF stop
    class RW rerun
    class RET plain
```

| Node | What it does |
|---|---|
| `resolve_device` | Matches the question against the device registry (names, models, aliases). A room a device is registered in narrows the match: "the speaker in the main bedroom" is the device registered there, not every speaker. Falls back to an LLM limited to the registry's ids, which is told each device's room. |
| `clarify` | `interrupt()` with the candidates when more than one device matches. Resume with `Command(resume=device_id)`. |
| `not_in_home` | No registered device matches. No retrieval. |
| `retrieve` | Chroma search, always filtered to the resolved device. |
| `grade` | The judge model decides whether the excerpts answer the question, and whether the answer needs a picture. |
| `rewrite` | Rewrites the search query from the grader's reason. At most 2 times. |
| `answer` | Structured answer. Citations are limited to excerpts that were actually retrieved. |
| `diagram` | Answers from the page image plus excerpts and returns the image path. |
| `refuse` | Deterministic. Never invents an answer, and says what it searched for. |

### 📥 Ingest graph (`src/hma/ingest/graph.py`)

```mermaid
flowchart TD
    S([start]) --> V{"Validate"}
    V -->|"error"| E([end])
    V -->|"ok"| A{"Acquire<br/>fetch URL / copy file in"}
    A -->|"error"| E
    A -->|"pdf"| PDF["extract_pdf<br/>text layer; vision if missing or corrupt"]
    A -->|"web"| WEB["extract_web<br/>main content, split by headings"]
    A -->|"photo"| PHOTO["extract_photo<br/>EXIF rotate, transcribe"]
    PDF -->|"ok"| DG["diagrams<br/>flag + describe page images"]
    WEB -->|"ok"| DG
    PHOTO -->|"ok"| DG
    DG --> IX["index<br/>re-adding a source replaces it"]
    IX --> E

    classDef ask fill:#fffbeb,stroke:#d97706,color:#78350f
    classDef good fill:#ecfdf5,stroke:#059669,color:#065f46
    classDef plain fill:#f8fafc,stroke:#94a3b8,color:#334155

    class V,A ask
    class IX good
    class PDF,WEB,PHOTO,DG plain
```

Any error (unknown device, missing file, failed download, a source with no
text, extraction failure) ends the run without indexing.

- **Acquire:** a URL is fetched and routed by what it serves (PDF or web
  page); a local file is copied into `manuals/<device>/`.
- **PDF:** text layer, when it can be trusted. The vision model transcribes a
  page that has no text layer, every page when a source sets `vision: true`,
  and pages whose text layer is corrupt: unmapped characters (which send the
  whole document), empty quotes where a symbol was printed, or no
  recognisable words. `add-source` prints how many pages were read from the
  image.
- **Web:** trafilatura main content, split by headings; an HTML snapshot is
  kept.
- **Photos:** ordered by file name, rotated upright from EXIF, transcribed.
- **`diagrams`:** flags pages with diagrams and indexes a text description
  next to the page text.
- **Re-adding a source** replaces its chunks; there are no duplicates.

### 🏠 Devices (`registry/home.yaml`)

| Device | Source |
|---|---|
| 💡 Govee ceiling light (H60A1) | PDF with no text layer (vision) |
| 🔊 Sonos Roam 2 | Quick start PDF whose text layer drops the setup steps (`vision: true`) |
| 🔊 Sonos Roam | Web guide + photographed quick start (a stand-in photo) |
| 📡 Philips Hue Bridge v2 | Support web page |
| 💡 IKEA SYMFONISK table lamp | None. Questions about it are refused. |

## 🧪 Evals

The suite lives in `evals/`. Its dataset (`evals/dataset.jsonl`) was written
from the manual pages before the code it tests. Categories: troubleshooting, procedure, spec, diagram,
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

`just eval` runs the first ten over every row (`just eval <prefix>` names the
experiment); `extraction_line_recall` runs with `just eval-extraction`.

### 🔁 Showing that a change helped

LangSmith is off, so the comparison tooling is local:

```bash
just eval before            # run, change something, run again
just eval after
just eval-compare before after
```

- **`just eval` fails loudly.** It exits 1 when an evaluator's mean is below
  its value in [`evals/thresholds.yaml`](evals/thresholds.yaml) or a row ends
  without an outcome.
- **`just eval-compare`** prints both runs' means, every row that flipped
  between pass and fail, verdicts lost to judge errors, and rows or
  evaluators present in only one run. It exits 1 on a pass → fail flip.
- **Judge errors are counted, not hidden.** A local judge sometimes writes
  its analysis as prose and never records a verdict. That verdict is asked
  for once more (a typed schema, then a follow-up asking the judge to record
  the verdict its own analysis reached). Whatever is still missing is listed
  by row at the end of the run.
- **Real questions become eval rows.** `just ask` logs each question, device,
  outcome and node path to `data/asks.jsonl` (local, not in git).
  `just promote-ask` turns one into a draft row; the draft fails the dataset
  tests until a person has checked the answer against the page and set
  `checked_by`.
- **Human review.** `just review-sample` prints rows to check against the
  manual pages, and `just mark-reviewed <key> <name>` records that someone
  did.

### 📊 Results

Latest full run — `present-008-a5fe464d` (40 rows, local models, 2026-12-01):

![Score bars: all evaluators 0.95–1.00 except refusal_names_search at 0.83](docs/images/eval-scores.svg)

The earlier run `full-final-ec96fb5e` scored identically before
`refusal_names_search` was added.

- The two judge misses are the same two rows in both runs — "How do I
  skip to the next song" (groundedness) and "Which top button is the
  microphone" (correctness). Their answers were checked against the manual
  pages: judge errors, not agent errors. The `trajectory` miss is a real
  extra rewrite.
- The `refusal_names_search` miss is a "no manual" refusal that never
  rewrote — the obvious calibration target.
- Both runs recorded judge `TypeError`s (stored as `None`, excluded from the
  averages): 8 in this run, all in `groundedness` and `retrieval_relevance`.
- Qwen led or tied Gemma as the answering model on every code evaluator
  (`full-qwen3.8-v3` vs `full-gemma4-v3`; one Gemma miss was a since-fixed
  resolver crash).
- The judge model is a different model family from the answering model. On
  Ollama, structured output uses tool calling: the `json_schema` method hung
  on long prompts.

<details>
<summary><b>Online evals — planned, not built</b></summary>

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

</details>

## 🌍 Beyond one home

The same shape fits a fleet of field equipment, such as ATMs. Each site has
its own mix of machine models, the documentation arrives as vendor PDFs,
scanned bulletins and web pages, and a technician's question has to resolve to
the machine actually at that site before any retrieval:

| One home | A fleet of ATMs |
|---|---|
| `registry/home.yaml` | The site's asset inventory |
| “Which Roam do you mean?” | “The lobby ATM or the drive-up one?” |
| *not in this home* | *that model isn't deployed here* |

## ⚠️ Known limits

- The dataset is 40 rows over about 25 chunks. Its reference answers were
  written and checked by the coding agent against the page images; no person
  has reviewed them yet.
- The photo source is a stand-in made from a rendered page
  (`scripts/make_photo_standin.py`); real photos of paper inserts (glare,
  curl, perspective) are untested.
- The Govee model (H60A1) is assumed; the light didn't answer on the LAN.
- A web page without headings is one section, so its citations point at the
  page, not the exact passage. The original Roam's "flashing orange" question
  needs a rewrite because of it.
- Diagram answers can add a detail the page doesn't support, and no
  evaluator measures that. The groundedness judge can't see the page image,
  so it's switched off for image answers.

## ⚙️ Configuration

`.env` (created by `just setup`). Models are `provider:model` strings:

```
HMA_CHAT_MODEL=ollama:qwen3.8:27b-mlx
HMA_VISION_MODEL=ollama:qwen3.8:27b-mlx
HMA_EMBED_MODEL=ollama:embeddinggemma-2:740m
HMA_JUDGE_MODEL=ollama:gemma4:26b-mlx
LANGSMITH_TRACING=false          # offline: nothing leaves the machine
LANGSMITH_TEST_TRACKING=false
```

- **Model failures:** a model call is abandoned after `HMA_MODEL_TIMEOUT`
  seconds (default 300), and a node whose call fails because the model
  server was unreachable, timed out or crashed is retried twice. If it still
  fails, `hma` prints one line saying so and exits 1.
- **Hosted models:** run `uv sync --extra openai` (or `anthropic`), change
  the prefixes and add the key. This path is untested: every run so far used
  Ollama.
- **LangSmith:** set `LANGSMITH_TRACING=true`, `LANGSMITH_TEST_TRACKING=true`
  and `LANGSMITH_API_KEY`. The same experiments then upload, so traces and
  comparisons appear in the UI.
- **Offline is enforced by a test.** `tests/test_offline_no_upload.py`
  records HTTP sends and fails if an offline eval run tries to upload.

## 📂 Layout

```
src/hma/   config, records, registry, index, manage, app (wiring), cli
           extract/{pdf,web,photo,vision,diagrams}.py
           ingest/graph.py   qa/{state,nodes,graph}.py
evals/     dataset.jsonl, thresholds.yaml, extraction/cases.yaml, target.py,
           evaluators.py, run.py, compare.py, promote.py, review.py,
           extraction_quality.py, sync_dataset.py, test_*.py
tests/     unit tests with fakes (no models, no network)
docs/      graph diagram sources, README images
manuals/   MANIFEST.md only; PDFs and photos stay local (gitignored)
.github/   CI workflow (manual trigger): just test, just lint
```