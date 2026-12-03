# Recipes that take your text (a question, a path) pass it through as typed,
# so quotes, spaces, $ and & are safe: see [positional-arguments] and "$@".

# List recipes
default:
    @just --list

# Install dependencies and create .env from .env.example if missing
setup:
    uv sync
    @test -f .env || (cp .env.example .env && echo "created .env from .env.example")

# Run unit tests (no models, no network)
test:
    uv run pytest -q

# Lint and check formatting
lint:
    uv run ruff check .
    uv run ruff format --check .

# One chat call and one embedding: checks the model server and the models
smoke:
    uv run python -m hma.config --smoke

# Ask the agent a question, e.g. just ask "Wi-Fi won't connect" --device govee-ceiling-light --trace
[positional-arguments]
ask q *flags:
    uv run python -m hma.cli ask "$@"

# Extract and index a device's manuals (all registry sources, or one path)
[positional-arguments]
add-source device *src:
    uv run python -m hma.cli add-source "$@"

# Several questions in one conversation, kept between runs: just chat [--new] [--session name]
[positional-arguments]
chat *args:
    uv run python -m hma.cli chat "$@"

# Register a device, e.g. just add-device graywind-blinds --name "Graywind smart blinds" --type blinds --manufacturer Graywind --model 58509
[positional-arguments]
add-device *args:
    uv run python -m hma.cli add-device "$@"

# Registered devices, their sources and what is indexed
devices:
    uv run python -m hma.cli devices

# Unregister a source and delete its chunks from the index
[positional-arguments]
remove-source device src:
    uv run python -m hma.cli remove-source "$@"

# Download the manual files the registry lists and this clone lacks
fetch-manuals:
    uv run python -m hma.cli fetch-manuals

# Re-fetch a device's web sources and report whether they changed
[positional-arguments]
refresh device:
    uv run python -m hma.cli refresh "$@"

# Baseline experiment on the thin-slice split (real models; minutes)
eval-thin prefix="thin":
    uv run python -m evals.run --split thin --prefix {{prefix}}

# Extraction quality per source (offline: vision cache and web snapshots)
eval-extraction:
    uv run python -m evals.extraction_quality

# Pytest evals with @pytest.mark.langsmith (real models)
eval-pytest:
    uv run pytest evals -q

# Full experiment: every dataset row; the argument is the experiment name prefix
eval prefix="full":
    uv run python -m evals.run --split full --prefix {{prefix}}

# Only the rows for one device, e.g. just eval-device graywind-blinds blinds
eval-device device prefix="device":
    uv run python -m evals.run --split full --device {{device}} --prefix {{prefix}}

# Only the rows of one category, e.g. just eval-category follow-up
eval-category category prefix="category":
    uv run python -m evals.run --split full --category {{category}} --prefix {{prefix}}

# Compare two experiments in data/experiments (name, unique prefix or path)
[positional-arguments]
eval-compare a b:
    uv run python -m evals.compare "$@"

# Turn a logged question into a draft dataset row: n-th most recent, or "list"
promote-ask which="1":
    uv run python -m evals.promote "{{which}}"

# Print dataset rows for a person to check against the manual pages
review-sample n="10":
    uv run python -m evals.review sample {{n}}

# Record that a person checked a dataset row
[positional-arguments]
mark-reviewed key name:
    uv run python -m evals.review mark "$@"

# Open LangGraph Studio
studio:
    uv run langgraph dev
