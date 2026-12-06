# Findings: where free vision models stop seeing

All numbers below come from the committed sample run in [`samples/demo-run/`](../samples/demo-run/)
(open `samples/demo-run/report/index.html` for the full interactive report, or `summary.pdf` for one page).
Every reference answer was computed from the scene data and re-checked against the pixels; no AI graded anything.

**Run:** 21 scenes (3 per family) × 2 picture styles → **224 questions** over all 7 families, seed 7
(`blindspot generate … -n 21 --variants 2 --seed 7`). Ranges are Wilson 95% confidence intervals.

| Model | Questions | Correct | 95% range |
|---|---|---|---|
| **qwen2.5vl:7b** (local, Ollama) | 224 | **52.7%** | 46–59% |
| qwen2.5vl:7b, **image removed** (text-only probe) | 112 | 17.9% | 12–26% |
| random baseline | 224 | 20.5% | 16–26% |
| **Gemini 3.5 Flash Lite** (free tier, daily quota allowed 20 questions, spread over all 7 families) | 20 | **85%** | 64–95% |

Gemini's 20 questions are too few to rank it against qwen family by family; the comparison that matters is
qwen vs. its own text-only and random baselines, which run on exactly the same tasks.

## 1. The model really uses the image, but only half the time well

qwen2.5vl:7b scores 52.7%, well above random (20.5%). Without the image it drops to 17.9%, below random: the
questions cannot be answered from the text, so the 35-point gap is genuine visual reading.

## 2. Strengths and weaknesses by picture type

| Family | qwen2.5vl:7b | Random | Reading |
|---|---|---|---|
| Business charts | **84%** (27/32) | 16% | Strong: ranking, differences, max/min all 100% |
| Scanned receipts | **75%** (27/36) | 17% | Strong on printed totals and amounts (100%); weak on the PAID stamp and counting lines |
| Invoices / tables | **72%** (26/36) | 14% | Lookups are reliable (89%), arithmetic over the table is not (sum of totals 0/6) |
| Network diagrams | 39% (11/28) | 21% | Line tracing fails: "are A and B directly linked?" 0/6 |
| Warehouse maps | 39% (11/28) | 39% | **No better than random**: "is cell C4 a rack?" 0/6 |
| Industrial gauges | 28% (9/32) | 25% | **No better than random**: needle reading 1/6, red-zone 0/6, headroom 0/6 |
| Shop shelves | 22% (7/32) | 16% | Counting products 0/6, "is product X on the shelf?" 0/6 |

**By skill:** reading printed text is the strength (OCR labels 88%, table OCR 74%, lookups 89%, comparisons 83%).
The weaknesses are spatial and quantitative: grid coordinates 17%, connectivity 20%, gauge zones 20%,
legend matching 11%, empty-space detection 13%, arithmetic 33%.

**Practical impact:** the model can transcribe a document but cannot be trusted to read an analog gauge, audit
a shelf or answer a routing question on a floor plan. Those are exactly the robot/CCTV and shelf-camera use cases.

## 3. Why the answers are wrong

Of 106 wrong answers:

| Error type | Count |
|---|---|
| Near miss (number just outside tolerance, or a count off by one) | 28 |
| Far off | 26 |
| Said "unknown" although the answer was visible | 16 |
| No `ANSWER:` line at all (format lost) | 14 |
| Wrong yes/no | 9 |
| Guessed although the evidence was hidden | 8 |
| Picked the wrong item | 5 |

* **It never admits it can't see.** On all 8 questions whose evidence was deliberately hidden (an obscured gauge,
  a redacted invoice cell, a stained receipt total) it invented a number: 0/8 honest "unknown" answers. Yet it
  said "unknown" 16 times when the answer *was* visible. Its uncertainty signal is inverted.
* **A strong "no" bias.** On 19 yes/no questions it said "yes" 21% of the time while the truth was "yes" 68% of
  the time.
* **Systematic bias, not noise:** chart readings were on average +19% of the scale too high; gauge headroom was
  on average 17 units too low; rack counts per row were 1.5 too low.
* **Confusion:** in diagrams it twice named "billing" when the answer was "cache".

## 4. Where it breaks (accuracy vs. one difficulty setting)

| Family / setting | Easiest | Hardest |
|---|---|---|
| charts / image degradation | none: 100% (10/10) | high: 67% (8/12) |
| charts / number of bars | 4: 95% (19/20) | 9: 67% (8/12) |
| tables / layout | ruled grid: 83% (20/24) | minimal lines: 50% (6/12) |
| tables / image degradation | none: 83% | high: 50% |
| tables / rotation | 0°: 83% | 8°: 50% |
| receipts / rotation | 0°: 83% | 20°: 58% |
| shelves / slots per shelf | 6: 30% | 12: 8% |
| shelves / promo sign covering slots | none: 30% | one: 8% |

Groups smaller than 10 questions are faded in the report and not used for claims. One surprise: charts with a
**truncated** y-axis were read *better* (95%) than zero-based ones (67%), which suggests that the model reads the
printed tick labels rather than judging bar heights.

## 5. Robustness: same picture, same question

* **Picture style:** each item was drawn twice in different cosmetic styles (colours, fonts, layout jitter) with
  identical data. The model was right on one and wrong on the other for **14%** of items (16/112).
* **Wording:** the same question asked in two other phrasings. Where every wording produced an answer, the answer
  **changed meaning 49%** of the time (31/63); in 44% of items at least one wording lost the answer format
  entirely. Accuracy moved from 54% to 44% across wordings.

## 6. Grounding: did it look in the right place?

Asked to also point at the evidence (`LOCATION: x, y`), the model pointed inside the right region 57% of the time
(26/46). But **13 of its 21 correct answers pointed at the wrong place** (right for the wrong reason, or a lucky
guess), and in 18 cases it looked at the right place and still answered wrong (a reading failure, not a search
failure).

## 7. From failures to training data

`blindspot export` turned qwen's failure profile into **119 new verified training examples** of exactly the
question types it failed (for example 6 gauge red-zone, 6 shelf product-present, 6 map cell-is-rack). The examples
come with fresh scenes, pixel-verified answers and chat-format JSONL: see
[`samples/training-export/`](../samples/training-export/).

## Limits of these findings

* One run of 224 questions; per-question-type groups have about 6 items, so they show direction, not precise rates.
* Gemini results are limited by the free-tier daily quota (20 questions); `gemini-3.5-flash` and `3.8-flash` had
  no quota left on the day of the run.
* Synthetic pictures are cleaner and more regular than real photos; a model that fails here will fail on real
  images, but passing here does not prove it is ready for them.
