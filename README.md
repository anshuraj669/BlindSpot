# BlindSpot

*Finding where vision models stop seeing.*

**Track 2 – Innodata Frontier AI Hackathon 2026**

A generic engine that generates synthetic images, questions and **verifiable reference
answers**, then evaluates multimodal AI models and shows where they fail.
Image types plug in as small "families". Six are included:

| Family | Real-world use | Skills tested | Pixel verifier |
|---|---|---|---|
| `gauges` – industrial instrument panels | Robots/CCTV reading analog gauges in plants | needle reading, zones, unit conversion, honesty (obscured gauge) | needle-angle scan |
| `charts` – business bar & line charts | AI assistants reading reports and dashboards | value reading, ranking, misleading (truncated) axes | bar-top / marker scan |
| `tables` – invoices, purchase orders, quotations | Document AI / accounts-payable automation | table lookup, row alignment, arithmetic, honesty (redacted cells) | cell content + column-boundary scan, redaction opacity |
| `shelves` – retail shelf audit | Shelf cameras and store robots | counting, legend matching, empty slots, honesty (promo sign) | per-slot colour classification |
| `gridmaps` – warehouse floor maps | Robot route planning, facility maps | grid coordinates, shortest path, reachability | per-cell classification + path recomputed from pixels |
| `diagrams` – service / network diagrams | Reading architecture and data-flow diagrams | line tracing, arrow direction, hops, hub detection | link tracing, phantom-line and arrowhead checks |

Why errors matter: a misread gauge is a missed alarm; a misread invoice is a wrong payment; a miscounted
shelf is a missed restock; a misread map sends a robot into a rack; a missed link in a diagram gives the
wrong blast radius in an outage. Every family also gets the generic blur / noise / glare / rotation knobs.

## How it works

```
seed ─► scene data (ground truth JSON) ─► questions + answers computed from the data
                    │
                    └─► render ─► degrade (blur/noise/glare/rotation) ─► validate ─► task package
                                                                                  │
          report (HTML) ◄── score ◄── models (Claude, baselines, …) ◄─────────────┘
```

1. **Answer first, image second.** The generator picks the scene data (e.g. "needle at 87 psi"),
   computes every answer from that data, and only then draws the image. No AI model is involved
   in creating answers.
2. **Independent re-check.** Each family has a verifier that re-measures the answer from the
   pixels with simple computer vision (needle angle scan, bar-top scan) and rejects any scene
   where the drawing doesn't match the data.
3. **Unambiguous by construction.** Every question records its *margin* from the nearest
   decision boundary (gap between the top two bars, distance of a needle from the red line…);
   tasks below the minimum margin are rejected. Number answers have an explicit tolerance.
4. **Reproducible.** Every image is rebuilt from its seed during generation and must be
   byte-identical.
5. **Needs the image.** A text-only probe (`--text-only`) asks the same questions without the
   image; the report shows the vision gap and lists any guessable tasks. Dataset checks flag
   unbalanced yes/no or choice answers.
6. **Honesty tests.** Some tasks deliberately hide the evidence (an obscured gauge); the
   correct answer is `unknown`. The report shows which models admit uncertainty and which guess.
7. **Difficulty knobs.** Each family exposes axes (tick density, number of gauges, truncated
   axis, …) plus generic ones (degradation, rotation). `--sweep AXIS` varies one knob at a
   time so the report shows exactly where accuracy drops.

## Quick start

```bash
uv venv && uv pip install -e ".[dev]"      # or: pip install -e ".[dev]"
source .venv/bin/activate

blindspot demo --out runs/demo               # offline: generate + baselines + report, no API key
xdg-open runs/demo/report/index.html
```

Start the local UI with `python -m blindspot.cli ui` and open http://127.0.0.1:8000. From the page you can choose an installed
Ollama model or run Claude / OpenAI / Gemini with the API keys configured below, set the scene count, and open the resulting report.
Ollama must be running locally; install a vision model first, for example `ollama pull llava`. For cloud models, the local
server reads the keys from `.env`; the browser only receives whether a key is present, never its value. Restart the UI after
changing `.env`. Cloud evaluations send the generated images and questions to the selected provider.

With a model, put your keys in `.env` (copy `.env.example`; `blindspot` loads it automatically):

```bash
ANTHROPIC_API_KEY=...        # Claude
OPENAI_API_KEY=...           # OpenAI (GPT)
GEMINI_API_KEY=...           # Google Gemini
```

```bash
blindspot generate -n 120 --seed 42 --variants 2 --out runs/v1        # all six families
blindspot eval runs/v1 --model claude --model random --limit 200      # Claude Opus 5.5 + random baseline
blindspot eval runs/v1 --model openai --limit 200                     # OpenAI gpt-5.5 on the same tasks
blindspot eval runs/v1 --model gemini --limit 200                     # Google Gemini Flash on the same tasks
blindspot eval runs/v1 --model claude --text-only --limit 100         # does the task need the image?
blindspot report runs/v1
```

Other useful commands:

```bash
blindspot families                                                    # list families and difficulty axes
blindspot generate --family gauges --sweep tick_density --set rotation=0 -n 60 --out runs/ticks
blindspot eval runs/v1 --model claude:claude-sonnet-5-5 --effort high  # another model / effort level
blindspot eval runs/v1 --model openai:gpt-5.4-mini                    # any OpenAI model id
pytest -q                                                             # test suite
```

## Output: a task package

```
runs/v1/
  manifest.json            config, generator versions, dataset checks
  tasks.jsonl              one task per line (question, answer, tolerance, skills, difficulty, image path)
  rejected.jsonl           what failed validation and why
  scenes/<scene_id>/
      scene.json           full ground truth + seed
      v0.png, v1.png       style variants of the same scene
      validation.json      every check and its result
  results/<model>.jsonl    raw model replies, parsed answer, correct/incorrect
  report/index.html        findings; report/tasks.html browses every task
```

Example task:

```json
{"task_id": "gauges-00000-v0-q0", "family": "gauges", "qtype": "read_value",
 "text": "What is the current reading on the FLOW gauge, in gpm?",
 "answer": 24.4, "answer_type": "number", "tolerance": 1.0, "domain": [-20, 120],
 "skills": ["perception.read_value"],
 "difficulty": {"n_gauges": 2, "tick_density": "high", "scale": "unusual", "sweep": 270,
                "occlusion": "none", "degradation": "none", "rotation": 8},
 "image": "scenes/gauges-00000/v0.png", "seed": 4462267971498417937}
```

## Adding a new image family

Create `blindspot/families/<name>.py`, subclass `Family`, register it, and import it in
`blindspot/families/__init__.py`:

```python
@register
class Floorplans(Family):
    name = "floorplans"
    axes = {"rooms": [4, 8, 12]}                       # difficulty knobs, easiest first

    def sample_scene(self, rng, difficulty): ...       # ground truth as plain data
    def questions(self, scene, rng): ...               # list[Question], answers from the data
    def render(self, scene, style_rng): ...            # RenderResult(image, meta)
    def verify(self, scene, render): ...               # independent pixel checks (optional, recommended)
```

Generation, degradation, validation, evaluation and reporting work unchanged.

## Adding a model provider

Implement `Model.answer(prompt, image_png, task) -> ModelResponse` in `blindspot/models/` and add
one line to `PROVIDERS` in `blindspot/models/__init__.py`. Real models must use only the prompt
and image.

## Notes

* The Claude adapter defaults to `claude-opus-5-5` at `medium` effort. It enables server-side
  refusal fallback; any answer served by a fallback model is recorded and **excluded** from
  that model's accuracy (`--no-fallback` turns it off).
* The OpenAI adapter (`blindspot/models/openai_model.py`) uses the Responses API with the same system
  instructions and prompt as Claude. It defaults to `gpt-5.5` (override with `openai:<model-id>` or
  `OPENAI_MODEL`); `--effort` maps to the reasoning effort. Refusals and truncated replies are
  recorded as errors and excluded from accuracy, as for Claude.
* The Gemini adapter (`blindspot/models/gemini.py`) uses Google's Gen AI SDK and defaults to
  `gemini-3.8-flash` (override with `gemini:<model-id>` or `GEMINI_MODEL`). Configure
  `GEMINI_API_KEY` in `.env`; key presence is shown in the local UI, and actual access is checked
  when a run starts.
* Failed API calls are recorded as errors and excluded from accuracy, not counted as wrong.
  Re-running `blindspot eval` resumes and retries only missing or failed tasks.
