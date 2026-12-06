# Sample outputs

Real outputs of the pipeline, committed so they can be inspected without running anything.
Nothing here was edited by hand. The findings drawn from them are in [docs/FINDINGS.md](../docs/FINDINGS.md).

## `demo-run/`: a task package evaluated by free models

21 scenes (3 per family, all 7 families) × 2 picture styles = **224 verified tasks**, seed 7.

| Path | Contents |
|---|---|
| `tasks.jsonl` | One task per line: question, reference answer, answer type, tolerance, margin, skills, difficulty, image path and SHA-256, evidence box |
| `scenes/<id>/scene.json` | The ground-truth scene data the answers were computed from |
| `scenes/<id>/validation.json` | Every validation check and its result for that scene |
| `scenes/<id>/v0.png`, `v1.png` | The picture in two styles |
| `manifest.json` | Generator config, difficulty settings, counts, answer-balance checks |
| `rejected.jsonl` | Scenes/questions that failed validation (empty for this run) |
| `results/ollama_qwen2.5vl_7b.jsonl` | qwen2.5vl:7b: every reply, parsed answer and score |
| `results/ollama_qwen2.5vl_7b__text-only.jsonl` | Same questions without the image |
| `results/ollama_qwen2.5vl_7b__style1.jsonl`, `__style2.jsonl` | Same questions in two other wordings |
| `results/ollama_qwen2.5vl_7b__grounding.jsonl` | Answers plus "where did you look?" coordinates |
| `results/gemini-3.5-flash-lite.jsonl` | Gemini on 20 family-balanced tasks (free-tier daily quota) |
| `results/random-baseline.jsonl` | Random guessing baseline |
| `report/index.html` | Full report: key findings, error types, breaking points, robustness, grounding, missed questions |
| `report/tasks.html` | Every task with its picture and every model's answer |
| `report/summary.html`, `summary.pdf` | One-page summary |
| `report/details.json`, `summary.json` | All metrics as data |

How it was made:

```bash
blindspot compare runs/blindspot-demo -n 21 --seed 7        # generate + random, qwen2.5vl:7b (with text-only, wording and grounding probes)
blindspot eval runs/blindspot-demo --model gemini:gemini-3.5-flash-lite --limit 20
blindspot report runs/blindspot-demo --pdf
```

Regenerate the identical task set: `blindspot generate --family charts --family diagrams --family gauges
--family gridmaps --family receipts --family shelves --family tables -n 21 --seed 7 --variants 2 --out runs/check`.

## `training-export/`: new training data from qwen's failures

`blindspot export runs/blindspot-demo --model ollama:qwen2.5vl:7b -n 120 --out runs/qwen-train`

| Path | Contents |
|---|---|
| `export.json` | qwen's failure profile (failed question types per family) that drove the generation |
| `train.jsonl` | **119** chat-format training examples (system, user with image + question, assistant answer) |
| `tasks.jsonl`, `scenes/`, `manifest.json` | The new, verified scenes; a different seed from the test set, so they never overlap |

(`source_run` in `export.json` shows the original folder name, `runs/blindspot-demo`.)
