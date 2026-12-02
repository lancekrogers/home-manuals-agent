<p align="center">
  <img src="docs/images/logo.png" alt="Home-Manuals Agent logo" width="180" height="180">
</p>

# Home-Manuals Agent

[![Built with Festival](https://img.shields.io/badge/built%20with-Festival-2ea44f)](https://github.com/Obedience-Corp/festival)
![tests](https://img.shields.io/badge/tests-311%20passing-brightgreen)
[![Python](https://img.shields.io/badge/python-3.13-3776AB)](https://www.python.org)
[![evals](https://img.shields.io/badge/evals-40%20rows%20%C2%B7%2010%20evaluators-1f6feb)](#evals)
[![models](https://img.shields.io/badge/models-Ollama%20local-8957e5)](https://ollama.com)
![LangSmith](https://img.shields.io/badge/LangSmith-offline-lightgrey)

**Troubleshooting answers from your devices' own manuals — cited to the page,
and honest when the manual is silent.**

A LangGraph agent for one smart home. Manuals come in whatever form they
exist in — PDFs (including image-only scans), support web pages, and photos
of a paper insert — and the agent answers strictly from them:

- **Every answer cites its source and page**, limited to excerpts that were
  actually retrieved.
- **When the answer depends on a diagram**, it answers from the page image
  and hands you the image.
- **The three cases a real home raises**: several devices match → it asks
  which one; nothing is registered → it says so; the manual doesn't cover it
  → it refuses instead of guessing.
- **Local by default** — Ollama models, no API cost. LangSmith stays offline
  until a key is added ([Configuration](#configuration)).

## See it in action

Real `just ask` sessions on local models — clarify, answer with citations,
refuse with the queries it tried, return the diagram, and report an
unregistered device (4–19 s per question):

![Terminal session: clarify, cited answer, refusal, diagram answer, not-in-home](docs/images/demo-session.png)

<details>
<summary><b>Raw transcript</b></summary>

```text
$ just ask "The Roam won't pair with my phone"
Which device do you mean?
  1. Sonos Roam 2 (son…
