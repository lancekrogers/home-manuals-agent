<p align="center">
  <img src="docs/images/logo.png" alt="Home-Manuals Agent logo" width="180" height="180">
</p>

# Home-Manuals Agent

[![Built with Festival](https://img.shields.io/badge/built%20with-Festival-2ea44f)](https://github.com/Obedience-Corp/festival)
![tests](https://img.shields.io/badge/tests-730%20passing-brightgreen)
[![Python](https://img.shields.io/badge/python-3.13-3776AB)](https://www.python.org)
[![evals](https://img.shields.io/badge/evals-71%20rows%20%C2%B7%2010%20evaluators-1f6feb)](#evals)
[![models](https://img.shields.io/badge/models-Ollama%20local-8957e5)](https://ollama.com)
![LangSmith](https://img.shields.io/badge/LangSmith-offline-lightgrey)

Home-Manuals Agent answers troubleshooting questions about the devices in one
home, using only those devices' manuals.

It is a LangGraph agent. You register your devices and add their manuals as
PDFs (including image-only scans), support web pages or photos of a paper
insert. When you ask a question, it works out which device you mean, searches
that device's manual and answers from what it finds.

- Every answer cites the page it came from.
- When the answer is in a drawing, it answers from the page image and returns
  the image.
- When several devices match the question, it asks which one you mean.
- When the manual doesn't cover the question, it says so and lists the
  searches it tried.
- A device that isn't registered is reported as not in this home.
- `just chat` takes follow-up questions and keeps the conversation between
  runs.
- Every model runs locally on Ollama by default, with LangSmith tracing off,
  so there is no API cost and nothing is uploaded.
- An offline eval suite of 71 questions and 10 evaluators measures each
  change.

## Demo

`just ask` sessions on local models, 4 to 19 seconds per question: a
clarifying question, a cited answer, a refusal, a diagram answer and an
unregistered device.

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

<details>
<summary><b>A conversation with <code>just chat</code>, closed and reopened</b></summary>

```text
$ just chat --new --session bridge
Session 'bridge'. Ask about a device. /new starts a fresh conversation, /quit leaves.
> The third light on my Hue Bridge won't turn on. How do I fix it?
  ... searching the Philips Hue Bridge manual

The third light on your Philips Hue Bridge won't turn on if the Bridge isn't
running the latest software. To fix it, update the Bridge's software:
1. Go to Settings > Software update and follow the app's instructions to
   update the Bridge's software (you may need to repeat this step).
2. Once updated, the third light should turn on.
...
  source: https://www.philips-hue.com/en-us/support/article/why-isnt-the-third-light-on-my-bridge-on/000005#why-isn-t-the-third-light-on-my-bridge-on (page 1)
  (Philips Hue Bridge, answered)
> I did that and the third light is still off. Is there anything else to try?
  ... searching the Philips Hue Bridge manual

If the software update steps didn't solve the issue, the manual recommends
contacting the Philips Hue support team for further assistance.
  (Philips Hue Bridge, answered)
> /quit

$ just chat --session bridge
Session 'bridge'. Ask about a device. /new starts a fresh conversation, /quit leaves.
Continuing: 2 earlier questions, the last about the Philips Hue Bridge.
> What do the other lights on it mean?
  ... searching the Philips Hue Bridge manual

The lights on the Philips Hue Bridge, from left to right, mean:
1. Left light: Bridge is connected to power
2. Middle light: Bridge is connected to the network (through a router or modem)
3. Right light: Bridge is connected to the Hue internet services
4. Round light around the button: Bridge is producing a Zigbee signal
  (Philips Hue Bridge, answered)
```

The second question names no device, and the word "light" also fits two other
devices in this home. The third comes from a new process. The `source:` lines
of the second and third answers are left out here; they cite the same page.

</details>

## Quick start

Requires [`uv`](https://docs.astral.sh/uv/), [`just`](https://github.com/casey/just)
and [Ollama](https://ollama.com). The two `-mlx` models are about 18 GB each
and need Apple Silicon. On other hardware, name other models in `.env`
([Configuration](#configuration)).

```bash
ollama pull qwen3.8:27b-mlx          # answers, page transcription, diagrams
ollama pull gemma4:26b-mlx           # retrieval grader and eval judge
ollama pull embeddinggemma-2:740m    # embeddings

just setup                           # uv sync; creates .env from .env.example
just smoke                           # checks Ollama and the models
just add-source hue-bridge           # fetch and index the Hue Bridge support page
just ask "What does the middle light on the Hue Bridge mean?"
```

The Hue Bridge manual is a web page, so this works with nothing downloaded.

> [!IMPORTANT]
> `manuals/` and `data/` are gitignored, so a fresh clone has no manuals.
> `just fetch-manuals` downloads the PDFs that have a URL in the registry,
> and `just add-source <device>` indexes them. A manual with no URL exists
> only on the machine where it was added. `just devices` shows which those
> are.

## Commands

| Command | What it does |
|---|---|
| `just ask "<question>"` | Ask one question. `--trace` shows each node's decision, `--open` opens the returned diagram, `--device <id>` skips device matching |
| `just chat` | A conversation with follow-ups, kept between runs. `--new` starts over, `--session <name>` keeps separate ones |
| `just add-device <id> [options]` | Register a device without editing YAML |
| `just add-source <device> [source]` | Index a manual: a PDF path, a URL or a folder of photos. With no source, every source the registry lists for the device |
| `just devices` | List every device, its sources and whether each one is indexed |
| `just fetch-manuals` | Download the registry's PDFs, checked against their sha256 |
| `just refresh <device>` | Re-fetch a device's web pages and report whether they changed |
| `just remove-source <device> <source>` | Unregister a source and delete its chunks |
| `just studio` | Open both graphs in LangGraph Studio |
| `just test` | Unit tests (no models, no network) |
| `just lint` | Ruff check and format check |
| `just eval` | Run the eval suite. Exits 1 below the thresholds |
| `just eval-compare <a> <b>` | Compare two eval runs |

`just --list` shows the rest. `hma` works from any directory, and `HMA_HOME`
overrides where the project is.

### Adding your own device

```bash
just add-device graywind-blinds --name "Graywind smart blinds" --type blinds \
    --manufacturer Graywind --model 58509 --alias blinds --room Office
just add-source graywind-blinds ~/Downloads/blinds-guide.pdf   # a file
just add-source graywind-blinds https://example.com/guide.pdf  # or a URL
just add-source graywind-blinds ~/Pictures/blinds-insert/      # or phone photos
just ask "How do I change the blind's speed?"
```

- A file from outside the project is copied into `manuals/<device>/`. A URL
  is fetched once and indexed as a PDF or a web page, whichever it serves.
- `add-device` refuses a name or alias that already picks out another
  device, because that would turn the other device's questions into "which
  one do you mean?". `--allow-shared` accepts it.
- iPhone photos are HEIC and need an optional decoder
  (`uv sync --extra heic`). It is optional because its wheels bundle LGPL and
  GPL libraries.

## How it works

Manuals go through an ingest graph into a per-device index. Questions go
through a second graph that reads the device registry and that index.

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

### Question graph (`src/hma/qa/`)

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
| `resolve_device` | Matches the question against the registry's names, models, aliases and rooms. Falls back to an LLM that can only pick from the registered ids. |
| `clarify` | `interrupt()` with the candidates when more than one device matches. Resumes with `Command(resume=device_id)`. |
| `not_in_home` | No registered device matches. Nothing is retrieved. |
| `retrieve` | Ranks the device's chunks by Chroma embedding search and by BM25 keywords, and merges the two rankings. Another device's manual is never searched. |
| `grade` | The judge model decides whether the excerpts answer the question and whether the answer needs a picture. |
| `rewrite` | Rewrites the search query from the grader's reason, at most twice. |
| `answer` | Structured answer. Citations are limited to excerpts that were retrieved. |
| `diagram` | Answers from the page image plus the excerpts and returns the image path. |
| `refuse` | Deterministic. Never invents an answer, and says what it searched for. |

**Follow-up questions.** A thread can hold several questions, and each
finished turn is appended to `history`. A question that names no device
continues with the previous turn's device. A device named in the question
always wins. When the question uses only a word several devices share ("the
light"), the resolver LLM decides, and the graph asks when it can't tell. No
node was added for this, so a single question takes the same path as before.
`just chat` keeps its thread in SQLite, so a conversation survives closing
the terminal.

### Ingest graph (`src/hma/ingest/graph.py`)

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

- **PDF:** the text layer is used when it can be trusted. The vision model
  transcribes pages with no text layer or a corrupt one, and every page of a
  source marked `vision: true`.
- **Web:** trafilatura extracts the main content, split by headings.
- **Photos:** ordered by file name, rotated upright from EXIF, transcribed.
- **Diagrams:** pages with drawings are flagged, and a text description of
  each is indexed next to the page text.
- Any error ends the run without indexing. Re-adding a source replaces its
  chunks.

### Devices (`registry/home.yaml`)

| Device | Source |
|---|---|
| Govee ceiling light (H60A1) | PDF with no text layer (vision) |
| Sonos Roam 2 | Quick start PDF whose text layer drops the setup steps (`vision: true`) |
| Sonos Roam | Web guide and a photographed quick start (a stand-in photo) |
| Philips Hue Bridge v2 | Support web page |
| IKEA SYMFONISK table lamp | None. Questions about it are refused. |
| Graywind smart blinds (58509) | 46-page PDF whose text layer is corrupt, so every page is read from its image. Local only (no download URL) |

## Evals

The suite lives in `evals/`. Its dataset (`evals/dataset.jsonl`, 71 rows) was
written from the manual pages before the code it tests. LangSmith is off, so
runs and comparisons are local.

| Evaluator | Kind | Checks |
|---|---|---|
| `must_include` | code | Exact facts in troubleshooting and spec answers |
| `device_resolution` | code | Right device, or asked with the right candidates, or reported not-in-home |
| `refusal` | code | Refused exactly when the manuals don't cover it |
| `citations` | code | Cited page text belongs to the device and supports the answer |
| `diagram` | code | Returned the page image and cited the diagram page |
| `trajectory` | code (agentevals) | Strict match of the node path, e.g. two rewrites then refuse |
| `refusal_names_search` | code | Refusals name the queries they tried |
| `correctness` | LLM judge (openevals) | Answer vs reference |
| `groundedness` | LLM judge (openevals) | No claims beyond the retrieved text |
| `retrieval_relevance` | LLM judge (openevals) | Retrieved text relates to the question |

```bash
just eval before            # run, change something, run again
just eval after
just eval-compare before after
```

`just eval` exits 1 when an evaluator's mean is below its value in
[`evals/thresholds.yaml`](evals/thresholds.yaml). `just eval-compare` lists
every row that flipped between pass and fail and exits 1 when a row goes from
pass to fail. The rest of the tooling, the run history and the plan for
online evals are in [docs/evals.md](docs/evals.md).

### Results

The latest full run is `phase5-412f59d0` (71 rows, local models, 2026-12-03).
`just eval` exits 1 on it. The long manual is below the thresholds, which
were set on the short manuals and left there.

| Rows | Count | Every check passes | What misses |
|---|---|---|---|
| The five short manuals | 40 | 38 | Two judge errors, the same two rows in every run. Meets every threshold as a set |
| Room questions | 2 | 2 | |
| 46-page Graywind manual | 24 | 12 | See [docs/long-manual-results.md](docs/long-manual-results.md) |
| Follow-up questions | 5 | 4 | One asked "which device?" over the word "light". Fixed, and all five pass in `followups-57602d49` |

Merging keyword search into the embedding search took the long manual from
14 rows with a miss to 11, with no row of the original 40 going from pass to
fail. It also made two answers worse while their scores improved: "reset the
motor" and "wake from sleep" now name the wrong control. `correctness`
passed both, and `groundedness` caught them.

![Score bars for the 40-row baseline: all evaluators 0.95 to 1.00 except refusal_names_search at 0.83](docs/images/eval-scores.svg)

*The chart is the 40-row baseline `present-008-a5fe464d`, before the long
manual and follow-ups were added.*

## Beyond one home

The same design fits a fleet of field equipment, such as ATMs. Each site has
its own mix of machine models, the documentation arrives as vendor PDFs,
scanned bulletins and web pages, and a technician's question has to resolve
to the machine at that site before anything is retrieved.

| One home | A fleet of ATMs |
|---|---|
| `registry/home.yaml` | The site's asset inventory |
| "Which Roam do you mean?" | "The lobby ATM or the drive-up one?" |
| Not in this home | That model isn't deployed here |

## Known limits

- No person has reviewed the reference answers yet. The coding agent wrote
  them and checked them against the page images (`just review-sample`).
- Long manuals are not at the bar of the short ones: 12 of 24 rows on the
  46-page manual miss a check
  ([docs/long-manual-results.md](docs/long-manual-results.md)).
  - When a page only draws what to press, the transcription drops it and the
    answer can name the wrong control.
  - A procedure that runs over two pages is answered from the one page that
    was found.
- The Graywind manual has no download URL, so its eval rows run only where
  the PDF was added. Elsewhere `just eval` sets them aside and says so.
- Only rooms a device is registered in are recognised. "The light in the
  garage" still asks which light.
- `just chat` prints each answer in one piece. It does not stream, and
  nothing prunes its SQLite history.
- Photo ingest is tested on a stand-in made from a rendered page. Real
  photos of paper inserts (glare, curl, perspective) are untested.
- The Govee model (H60A1) is assumed. The light didn't answer on the LAN.
- A web page without headings is one section, so its citations point at the
  page, not the exact passage.
- An answer can carry pieces of the model's own answer format, such as a
  stray `<excerpts>` tag. The six shapes seen so far are stripped. A new one
  would get through, and no evaluator looks for it.
- Diagram answers can add a detail the page doesn't support, and no
  evaluator measures that.
- Hosted models (OpenAI, Anthropic) are untested. Every run so far used
  Ollama.

## Configuration

`.env` is created by `just setup`. Models are `provider:model` strings:

```
HMA_CHAT_MODEL=ollama:qwen3.8:27b-mlx
HMA_VISION_MODEL=ollama:qwen3.8:27b-mlx
HMA_EMBED_MODEL=ollama:embeddinggemma-2:740m
HMA_JUDGE_MODEL=ollama:gemma4:26b-mlx
LANGSMITH_TRACING=false          # offline: nothing leaves the machine
LANGSMITH_TEST_TRACKING=false
```

- **Model failures:** a call is abandoned after `HMA_MODEL_TIMEOUT` seconds
  (default 300). A node whose call times out, or whose model server is
  unreachable or crashes, is retried twice. If it still fails, `hma` prints
  one line saying so and exits 1.
- **Hosted models:** run `uv sync --extra openai` (or `anthropic`), change
  the prefixes and add the key.
- **LangSmith:** set `LANGSMITH_TRACING=true`, `LANGSMITH_TEST_TRACKING=true`
  and `LANGSMITH_API_KEY`. The same experiments then upload.
  `tests/test_offline_no_upload.py` fails if an offline eval run tries to.

## Layout

```
src/hma/   config, records, registry, index, manage, threads, app (wiring), cli
           extract/{pdf,web,photo,vision,diagrams}.py
           ingest/graph.py   qa/{state,nodes,graph}.py
evals/     dataset.jsonl, thresholds.yaml, extraction/cases.yaml, target.py,
           evaluators.py, run.py, compare.py, promote.py, review.py,
           extraction_quality.py, sync_dataset.py, test_*.py
tests/     unit tests with fakes (no models, no network)
docs/      eval notes, long-manual results, graph diagram sources, README images
manuals/   MANIFEST.md only; PDFs and photos stay local (gitignored)
.github/   CI workflow (manual trigger): just test, just lint
```
