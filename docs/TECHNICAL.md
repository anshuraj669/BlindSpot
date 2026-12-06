# Technical explanation

**BlindSpot**, Team Hello. Innodata Frontier AI Hackathon 2026, Track 2: Visual Problem & Model Evaluation.

## 1. The problem

Vision-language models are being put to work reading things that matter in the physical and business world:
gauges in plants, invoices in accounts payable, shelves in stores, floor maps for robots. Their mistakes there
are costly (a missed alarm, a wrong payment, a robot sent into a rack), and existing benchmarks don't say
*where* a model stops being reliable. Real images also come without trustworthy answers at scale, and using
another AI to grade answers just moves the error somewhere else.

BlindSpot generates the pictures *and* answers that are correct by construction, then measures where, why and
how badly a model fails, and turns those failures into new training data.

## 2. Architecture

![architecture](architecture.png)

```
seed → scene data (ground truth) → questions + answers computed from the data
            └→ render → degrade (blur/noise/glare/rotation) → verify → task package
task package → models (Ollama, Gemini, Claude, OpenAI, baselines) → score → analyse → report / leaderboard
                                                                          └→ export: training data from failures
```

| Module | Role |
|---|---|
| `blindspot/core/family.py` | Plug-in interface: `sample_scene`, `render`, `questions`, `verify`, optional `target_box`; registry |
| `blindspot/families/*.py` | The 7 picture families |
| `blindspot/core/generate.py` | Seeds, difficulty sampling/sweeps, style variants, validation gates, task packages |
| `blindspot/core/augment.py` | Generic degradation and rotation (and mapping evidence boxes through the rotation) |
| `blindspot/core/validate.py` | Margin, image and dataset checks |
| `blindspot/core/scoring.py` | Prompt building (3 wordings, grounding), answer parsing, tolerance scoring |
| `blindspot/models/` | Providers with one shared system prompt; random and oracle baselines |
| `blindspot/eval/runner.py` | Parallel evaluation, resumable result files, probes, progress callbacks |
| `blindspot/report/` | Metrics with confidence intervals, failure analysis, HTML report, PDF summary, leaderboard |
| `blindspot/export.py` | Failure profile → targeted generation → chat-format JSONL |
| `blindspot/mutation.py` | Mutation test of the verifiers |
| `blindspot/web.py`, `challenge.py` | Browser UI and the human-vs-model challenge |

## 3. Design decisions

1. **Answer first, image second.** Every family samples plain JSON scene data, computes each answer from that
   data, and only then draws. The answer never depends on what the drawing turned out to be.
2. **An independent second opinion from the pixels.** Each family's verifier re-reads the answer-bearing content
   with simple computer vision (needle-angle scan, bar-top scan, colour classification, line tracing) and
   compares it with the scene data. It doesn't reuse the drawing code. Mutation testing showed this matters: it
   caught a chart verifier that compared with the renderer's own record instead of the ground truth (see
   [VALIDATION.md](VALIDATION.md)).
3. **One right answer, by margin.** Each question records how far its answer is from the nearest decision
   boundary; questions below the minimum are rejected. Numeric answers carry an explicit tolerance.
4. **Deterministic.** Everything derives from SHA-256-based seeds; every image is rebuilt and must be
   byte-identical. Any task can be regenerated from `(seed, family, index)`.
5. **Honesty tests.** Some scenes deliberately hide the evidence (obscured gauge, redacted cell, promo sign over
   a shelf, coffee stain on a receipt total). The correct answer is `unknown`, which separates "can't see" from
   "won't admit it".
6. **No AI in the loop of truth.** No model writes questions, answers or grades. Models are only evaluated.
7. **Fair comparison.** Every provider gets the same system prompt and question prompt; API errors, refusals and
   truncated replies are recorded and excluded from accuracy rather than counted as wrong.
8. **Statistics before claims.** Wilson 95% intervals everywhere; groups under 10 questions are faded and never
   used for key findings; abstention findings need at least 5 hidden-answer questions.
9. **Plug-in families.** A new picture type is one file implementing four methods; generation, validation,
   evaluation, reporting and export are generic.
10. **Free models first.** Ollama (local) and Gemini's free tier are first-class; the whole demo, tests and
    mutation test run offline with no API key.

## 4. Variation strategy

Tasks differ in content, difficulty, appearance and phrasing, not just wording:

| Dimension | How it varies |
|---|---|
| Picture type | 7 families from different domains (instruments, business charts, documents, retail, robotics maps, system diagrams, receipts) |
| Question type | 5–6 per family (41 in total) testing different skills: reading values, counting, lookup, arithmetic, comparison, thresholds, unit conversion, line tracing, path planning, existence, honesty |
| Difficulty | Family-specific settings (tick density, number of gauges, bars, table rows, shelf slots, grid size, node count, print quality, stamp position…) plus generic degradation and rotation; `--sweep AXIS` varies one at a time |
| Scene content | Values, labels, layouts and products are sampled per scene from the seed; yes/no answers are stratified so they stay balanced |
| Appearance | `--variants N` draws the same scene in N cosmetic styles (colours, fonts, jitter) with identical answers, verified to look different |
| Phrasing | 3 wordings of each prompt for the robustness probe |
| Targeting | `export` generates new scenes concentrated on the question types and difficulty a model failed |

## 5. Assumptions

* Synthetic pictures isolate specific skills; real photos add lighting, perspective and clutter that we only
  approximate with blur, noise, glare and rotation. Failures here transfer to real use; passing here is necessary,
  not sufficient.
* Tolerances reflect how precisely a careful human could read the picture (for gauges, a fraction of a minor tick).
* A model's final answer is the last `ANSWER:` line; replies without one are counted as "format lost".
* Pillow's bundled default font is used so the images are identical on every machine. Exact image hashes may
  differ across Pillow major versions, but every answer is still verified per image.

## 6. Reused components

| Component | Used for |
|---|---|
| Python 3.10+ standard library | CLI (`argparse`), web UI (`http.server`), threading, hashing, JSON |
| [Pillow](https://python-pillow.org) | Drawing every picture and the pixel verifiers |
| [NumPy](https://numpy.org) | Degradation (noise, blur, glare) |
| [google-genai](https://pypi.org/project/google-genai/) | Gemini provider |
| [Ollama](https://ollama.com) HTTP API | Local vision models (no SDK) |
| anthropic, openai SDKs | Optional Claude and OpenAI providers |
| pytest | Tests |
| Chrome/Chromium (optional) | Printing the one-page summary to PDF |

All the generation, verification, scoring and analysis code is our own.

## 7. Model choices

**Evaluated models** (the subjects of the study, not part of the pipeline):

* `qwen2.5vl:7b` via Ollama: a strong open vision model that runs on a laptop GPU, free and reproducible.
* `gemini-3.5-flash-lite` via Gemini's free tier: a hosted model anyone can try without paying.
* Random baseline (answers uniformly from each question's domain or choices) and oracle (the reference answer),
  to anchor the scale and test the scorer.
* Claude (`claude-opus-5-5`) and OpenAI (`gpt-5.5`) providers are implemented for teams with keys; they were not
  used for the published findings.

**No model is used to create tasks, answers or grades.**

**Tools used to build BlindSpot:** AI coding assistants (Anthropic Claude Code, and OpenAI Codex for some
earlier work) helped write and review code, tests and documentation. Every result in this repository is
produced by the deterministic pipeline described above.

## 8. How to reproduce

```bash
pip install -e ".[dev]"          # or: docker build -t blindspot .
pytest -q                        # 89 tests
blindspot demo --out runs/demo   # offline end to end: generate, baselines, report
blindspot mutate -n 30           # mutation test of the verifiers
```

The exact commands behind the committed samples are in [`samples/README.md`](../samples/README.md).
