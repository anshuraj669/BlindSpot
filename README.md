# BlindSpot

*Finding where vision models stop seeing.*

**Track 2 – Innodata Frontier AI Hackathon 2026**

A generic engine that generates synthetic images, questions and **verifiable reference answers**, evaluates
multimodal AI models on them, and shows **where, why and how badly** they fail. Then it turns those failures into
new training data.

* **Generate**: seven real-world picture types, every answer computed from the scene data and re-checked against
  the pixels. No AI is involved in making the answers.
* **Evaluate**: free local models (Ollama), Gemini's free tier, Claude and OpenAI, plus random and oracle baselines.
* **Explain**: key findings, 95% confidence ranges, error types and systematic bias, breaking points per difficulty
  setting, picture-style and wording robustness, and where the model looked.
* **Close the loop**: `blindspot export` generates new, verified training data of exactly the kinds of task a
  model failed.
* **Show it**: a browser UI with live progress, a human-vs-model challenge mode, a leaderboard across runs and a
  one-page PDF summary.

Built by **Team Hello**.

| Submission material | Where |
|---|---|
| Findings on model strengths and weaknesses | [docs/FINDINGS.md](docs/FINDINGS.md) |
| Validation evidence: test log, generation metrics, mutation testing, failure cases and fixes | [docs/VALIDATION.md](docs/VALIDATION.md), raw logs in [docs/evidence/](docs/evidence/) |
| Technical explanation: design decisions, assumptions, reused components, model choices, variation strategy | [docs/TECHNICAL.md](docs/TECHNICAL.md) |
| Sample outputs: a 224-task package evaluated by free models, with its report, and exported training data | [samples/](samples/) (open `samples/demo-run/report/index.html`) |
| Run it in Docker | [below](#run-it-in-docker) |

## Picture types ("families")

| Family | Real-world use | Skills tested | Pixel verifier |
|---|---|---|---|
| `gauges` – industrial instrument panels | Robots/CCTV reading analog gauges in plants | needle reading, zones, unit conversion, honesty (obscured gauge) | needle-angle scan |
| `charts` – business bar & line charts | AI assistants reading reports and dashboards | value reading, ranking, misleading (truncated) axes | bar-top / marker scan |
| `tables` – invoices, purchase orders, quotations | Document AI / accounts-payable automation | table lookup, row alignment, arithmetic, honesty (redacted cells) | cell content + column-boundary scan, redaction opacity |
| `shelves` – retail shelf audit | Shelf cameras and store robots | counting, legend matching, empty slots, honesty (promo sign) | per-slot colour classification |
| `gridmaps` – warehouse floor maps | Robot route planning, facility maps | grid coordinates, shortest path, reachability | per-cell classification + path recomputed from pixels |
| `diagrams` – service / network diagrams | Reading architecture and data-flow diagrams | line tracing, arrow direction, hops, hub detection | link tracing, phantom-line and arrowhead checks |
| `receipts` – scanned shop receipts | Expense reports, accounts-payable automation | totals, tax, line lookup, counting, PAID stamps, honesty (coffee stain over the total) | ink on every printed line, stamp-colour scan, stain opacity |

Why errors matter: a misread gauge is a missed alarm; a misread invoice is a wrong payment; a miscounted shelf is
a missed restock; a misread map sends a robot into a rack; a missed link in a diagram gives the wrong blast radius
in an outage; a misread receipt is a wrong reimbursement. Every family also gets the generic blur / noise / glare /
rotation settings. `blindspot families` lists every family and its difficulty settings.

## How it works

```
seed ─► scene data (ground truth JSON) ─► questions + answers computed from the data
                    │
                    └─► render ─► degrade (blur/noise/glare/rotation) ─► validate ─► task package
                                                                                  │
 report + summary + leaderboard ◄── analyse ◄── score ◄── models (Ollama, Gemini, ─┘
                    │                                       Claude, OpenAI, baselines)
                    └─► export: new verified training data from the failures
```

1. **Answer first, image second.** The generator picks the scene data (e.g. "needle at 87 psi"), computes every
   answer from that data, and only then draws the image.
2. **Independent re-check.** Each family has a verifier that re-measures the answer from the pixels with simple
   computer vision (needle angle scan, bar-top scan, stamp-colour scan) and rejects any scene where the drawing
   doesn't match the data.
3. **Unambiguous by construction.** Every question records its *margin* from the nearest decision boundary (gap
   between the top two bars, distance of a needle from the red line…); tasks below the minimum margin are
   rejected. Number answers have an explicit tolerance.
4. **Reproducible.** Every image is rebuilt from its seed during generation and must be byte-identical.
5. **Needs the image.** A text-only probe asks the same questions without the image; the report shows the vision
   gap and lists any guessable tasks. Dataset checks flag unbalanced yes/no or choice answers.
6. **Honesty tests.** Some tasks deliberately hide the evidence (an obscured gauge, a redacted cell, a stained
   receipt total); the correct answer is `unknown`. The report shows which models admit it and which guess.
7. **Difficulty settings.** Each family has its own (tick density, number of gauges, print quality…) plus generic
   ones (degradation, rotation). `--sweep AXIS` varies one at a time to show exactly where accuracy drops.
8. **Fair comparison.** Every provider gets the same system prompt and the same question prompt.

## Quick start

```bash
uv venv && uv pip install -e ".[dev]"      # or: pip install -e ".[dev]"
source .venv/bin/activate

blindspot demo --out runs/demo             # offline: generate + baselines + report, no model or key needed
xdg-open runs/demo/report/index.html
```

For a free local model, install [Ollama](https://ollama.com) and a vision model, then compare everything free in
one command:

```bash
ollama pull qwen2.5vl:7b
blindspot compare runs/free -n 30          # all free models, all checks, one report
blindspot report runs/free --pdf           # plus a one-page PDF summary (needs Chrome/Chromium)
```

## Run it in Docker

No Python setup needed; the offline demo, tests and mutation test need no API key.

```bash
docker build -t blindspot .
docker run --rm -v "$PWD/runs:/app/runs" blindspot                 # offline demo -> runs/demo/report/index.html
docker run --rm blindspot pytest -q                                # 89 tests
docker run --rm blindspot blindspot mutate -n 20                   # mutation test of the verifiers
docker run --rm -p 8000:8000 -v "$PWD/runs:/app/runs" blindspot blindspot ui --host 0.0.0.0   # http://localhost:8000
```

With models: pass keys with `--env-file .env` (e.g. `blindspot eval runs/demo --model gemini`), and reach an
Ollama server on the host with `--add-host=host.docker.internal:host-gateway -e OLLAMA_HOST=http://host.docker.internal:11434`.

## The web UI

```bash
blindspot ui                               # http://127.0.0.1:8000  (--port to change it)
```

* **Evaluation studio** (`/`): pick a provider and model (installed Ollama models are listed, vision models first;
  models that can't read images are marked), choose 1–30 scenes and a seed (blank = new pictures; reuse a seed to
  test another model on the same pictures), and tick the options:
  * *Random-guess baseline* (on by default): the score of guessing, for comparison.
  * *Text-only check*: asks again without the picture, to show the questions need it.
  * *Deeper checks*: draws each scene in two styles, rewords every question twice and asks where the model looked.

  A progress bar shows the current step, questions done and accuracy so far. The result links to the report.
* **Challenge mode** (`/challenge`): a new, verified picture and question every round. You answer, then the model
  answers the same question, and both are scored, with a running tally. Good for live demos.
* **Leaderboard** (`/leaderboard`): every model across every run in `runs/`.

Cloud keys are read by the local server from `.env`; the browser only learns whether a key is present, never its
value. Restart the UI after changing `.env`. Cloud evaluations send the generated images and questions to the
selected provider; Ollama runs stay on your computer.

## Evaluating models

### Free models

| Model option | Needs | Default |
|---|---|---|
| `--model ollama` | Ollama running locally | the first installed vision model (or `$OLLAMA_MODEL`) |
| `--model ollama:<name>` | that model installed (`ollama pull <name>`) | e.g. `ollama:qwen2.5vl:7b` |
| `--model gemini[:<id>]` | `GEMINI_API_KEY` in `.env` (free from Google AI Studio) | `gemini-3.8-flash` (or `$GEMINI_MODEL`) |
| `--model random`, `--model oracle` | nothing | guessing baseline / reference answers (pipeline self-test) |

```bash
blindspot generate -n 60 --seed 42 --variants 2 --out runs/v1       # all seven families, two styles per scene
blindspot eval runs/v1 --model ollama:qwen2.5vl:7b --model random --workers 1
blindspot eval runs/v1 --model gemini --limit 20 --workers 1         # Gemini's free tier: ~20 requests/day/model
blindspot report runs/v1
```

**`blindspot compare RUN`** runs every installed Ollama vision model and Gemini (if a key is set) on the same
tasks, with the random baseline, and builds one report. It generates the task set if the folder is new
(`-n 30`, `--variants 2` by default). Local models also get every extra check (text-only, reworded questions,
grounding); skip them with `--no-text-only`, `--no-robustness`, `--no-grounding`. Gemini gets `--gemini-limit`
tasks (default 20). A used-up daily quota stops that model only, and the rest of the comparison continues.
`compare` never uses Claude or OpenAI.

### Cloud models

Put keys in `.env` (copy `.env.example`; `blindspot` loads it automatically):

```bash
ANTHROPIC_API_KEY=...        # Claude
OPENAI_API_KEY=...           # OpenAI (GPT)
GEMINI_API_KEY=...           # Google Gemini
```

```bash
blindspot eval runs/v1 --model claude --model random --limit 200      # Claude Opus 5.5 + random baseline
blindspot eval runs/v1 --model openai --limit 200                     # OpenAI gpt-5.5 on the same tasks
blindspot eval runs/v1 --model claude:claude-sonnet-5-5 --effort high  # another model / effort level
blindspot eval runs/v1 --model openai:gpt-5.4-mini                    # any OpenAI model id
```

### Extra checks

| Flag on `eval` | What it asks | Report section |
|---|---|---|
| `--text-only` | the same questions without the picture | Could it answer from the question alone? |
| `--robustness` | every question in two other wordings | Does the wording matter? |
| `--grounding` | also "where in the picture did you find it?" (gauges, tables, receipts) | Did it look in the right place? |
| *(generate with `--variants 2`)* | each scene drawn twice with identical data | Same picture, different style |
| *(generate with `--sweep AXIS`)* | one difficulty setting varied at a time | Where it breaks |

`--limit N` takes N tasks **spread evenly across families**, the same ones every time, so models limited to N
tasks are compared on the same questions. Re-running `eval` resumes: it skips answered tasks and retries only
missing or failed ones.

## What the report tells you

`blindspot report RUN` writes `RUN/report/`:

* **`index.html`**, the full report:
  * **Key findings** at the top, in plain sentences: overall score against random guessing, weakest and strongest
    picture type, hardest skill, how often it guessed instead of saying "unknown", the strongest systematic bias,
    the steepest breaking point, and style, wording and grounding results.
  * Every score with a **95% confidence range** (Wilson interval). Groups with fewer than 10 questions are faded
    and left out of the findings, so a single answer can't make a headline.
  * **Results by picture type** and **Hardest skills**.
  * **Where it breaks**: accuracy against every difficulty setting, steepest drop first, with random guessing for
    comparison.
  * **Why it was wrong**: mistakes sorted into near misses, far misses, wrong picks, guessing when the answer was
    hidden, and more; **systematic bias** (e.g. "reads gauges 30 units too high, in the same direction every
    time"); repeated confusions; a yes/no lean.
  * **Same picture, different style**: side-by-side pictures where the model was right on one style and wrong on
    the other.
  * **Does the wording matter?** and **Did it look in the right place?**, separating *misreading* (right place,
    wrong answer) from *looking in the wrong place*.
  * **Questions the model missed**: one card per picture, listing every question it got wrong about it.
* **`tasks.html`**: every question, grouped by picture, with the expected answer and every model's answer;
  filter by picture type or search.
* **`summary.html`**: a one-page summary (key findings, the steepest breaking points, three failure examples)
  with a *Save as PDF* button. `blindspot report RUN --pdf` writes `summary.pdf` directly if Chrome/Chromium is
  installed.
* **`details.json`** / **`summary.json`**: all data behind the report.

**`blindspot leaderboard [runs]`** writes `runs/leaderboard.html`: every model from every run folder, ranked,
with 95% ranges, scores per picture type, a head-to-head table on the runs two models share, and links to each
run's report.

## From failures to training data

```bash
blindspot export runs/v1 --model ollama:qwen2.5vl:7b -n 300 --out runs/qwen-train
```

`export` reads which picture types, question types and difficulty settings the model got wrong, then generates
**new** scenes (a different seed, so nothing overlaps the test) with those settings, keeping only the question
types it failed, in proportion to how often it failed them. Every scene passes the usual checks. The output is:

* a normal task set: `blindspot eval runs/qwen-train --model ...` measures progress on exactly those weaknesses;
* `train.jsonl`: one chat-format example per question (system prompt, image + question, `ANSWER: ...`, plus
  metadata), ready for vision fine-tuning;
* `export.json`: what was failed and what was generated.

## Command reference

| Command | What it does |
|---|---|
| `blindspot families` | list picture types and their difficulty settings |
| `blindspot generate --out RUN [-n N] [--seed S] [--family F] [--variants 2] [--set AXIS=V] [--sweep AXIS]` | generate a verified task set |
| `blindspot eval RUN --model M [--limit N] [--text-only] [--robustness] [--grounding] [--workers K]` | run models and score them |
| `blindspot compare RUN [-n N] [--limit N] [--gemini-limit N] [--gemini-model ID] [--no-gemini]` | all free models, all checks, one report |
| `blindspot report RUN [--pdf]` | build the report, task browser and one-page summary |
| `blindspot export RUN --model M --out DIR [-n N]` | new training data from a model's failures |
| `blindspot leaderboard [ROOT]` | rank every model across every run |
| `blindspot demo [--out RUN]` | offline end-to-end demo with the baselines |
| `blindspot ui [--port P]` | browser UI: evaluation studio, challenge mode, leaderboard |
| `blindspot mutate [-n N]` | mutation test: deliberately broken renderers must fail the pixel verifiers |
| `pytest -q` | test suite (offline, no keys needed) |

## Output: a task package

```
runs/v1/
  manifest.json              config, generator versions, dataset checks
  tasks.jsonl                one task per line (question, answer, tolerance, skills, difficulty, image path,
                             target_box for questions about one place in the picture)
  rejected.jsonl             what failed validation and why
  scenes/<scene_id>/
      scene.json             full ground truth + seed
      v0.png, v1.png         style variants of the same scene
      validation.json        every check and its result
  results/<model>.jsonl      raw model replies, parsed answer, correct/incorrect
  results/<model>__text-only.jsonl, __style1, __style2, __grounding   extra checks
  report/index.html          the report; tasks.html, summary.html (+ summary.pdf), details.json, summary.json
```

Example task:

```json
{"task_id": "gauges-00000-v0-q0", "family": "gauges", "qtype": "read_value",
 "text": "What is the current reading on the FLOW gauge, in gpm?",
 "answer": 24.4, "answer_type": "number", "tolerance": 1.0, "domain": [-20, 120],
 "skills": ["perception.read_value"],
 "difficulty": {"n_gauges": 2, "tick_density": "high", "scale": "unusual", "sweep": 270,
                "occlusion": "none", "degradation": "none", "rotation": 8},
 "target_box": [0.04, 0.05, 0.52, 0.93],
 "image": "scenes/gauges-00000/v0.png", "seed": 4462267971498417937}
```

## Adding a new image family

Create `blindspot/families/<name>.py`, subclass `Family`, register it, and import it in
`blindspot/families/__init__.py`:

```python
@register
class Floorplans(Family):
    name = "floorplans"
    axes = {"rooms": [4, 8, 12]}                       # difficulty settings, easiest first

    def sample_scene(self, rng, difficulty): ...       # ground truth as plain data
    def questions(self, scene, rng): ...               # list[Question], answers from the data
    def render(self, scene, style_rng): ...            # RenderResult(image, meta)
    def verify(self, scene, render): ...               # independent pixel checks (optional, recommended)
    def target_box(self, scene, question, render): ... # where the evidence is, for --grounding (optional)
```

Generation, degradation, validation, evaluation, analysis, export and reporting work unchanged.
`blindspot/families/receipts.py` is a compact, complete example.

## Adding a model provider

Implement `Model.answer(prompt, image_png, task) -> ModelResponse` in `blindspot/models/` and add one line to
`PROVIDERS` in `blindspot/models/__init__.py`. Use `SYSTEM_PROMPT` from `blindspot/models/base.py` so results stay
comparable. Real models must use only the prompt and image. Raise `ModelError` for a failed request (recorded as an
error, not a wrong answer) and `FatalModelError` for setup problems (stops the run with a clear message).

## Notes

* **Every provider gets the same system prompt** (`SYSTEM_PROMPT` in `blindspot/models/base.py`).
* **Ollama** (`blindspot/models/ollama.py`) uses the local HTTP API at `OLLAMA_HOST` (default
  `http://localhost:11434`), temperature 0, up to 4096 reply tokens. Use `--workers 1` on a single GPU.
* **Gemini** (`blindspot/models/gemini.py`) uses Google's Gen AI SDK. Rate limits and temporary server errors are
  retried (using the server's suggested wait); a used-up daily free-tier quota stops the run with a clear message
  instead of failing every remaining task. Re-run later to continue.
* **Claude** defaults to `claude-opus-5-5` at `medium` effort, with server-side refusal fallback; any answer served
  by a fallback model is recorded and **excluded** from that model's accuracy (`--no-fallback` turns it off).
* **OpenAI** uses the Responses API, default `gpt-5.5` (override with `openai:<model-id>` or `OPENAI_MODEL`);
  `--effort` maps to the reasoning effort.
* Failed API calls, refusals and truncated replies are recorded as errors and **excluded** from accuracy, not
  counted as wrong.
