# Validation evidence

How we know every reference answer is right, and how we know our checks would catch it if it weren't.
Raw logs are in [`docs/evidence/`](evidence/).

## 1. Test suite

**89 tests pass** (`pytest -v`, Python 3.13, 45 s). Full log: [`evidence/pytest-log.txt`](evidence/pytest-log.txt).
The same suite passes inside the Docker image (`docker run --rm blindspot pytest -q`: 89 passed in 55 s).

They cover: every family's generator and verifier, determinism from the seed, answer balance, scoring and
answer parsing (numbers, units, yes/no, choices, `unknown`), the margin and tolerance rules, each model provider
with mocked APIs (retries, daily-quota stop, truncated replies), the evaluation runner and its probes (text-only,
wording, grounding), the report and its analyses, export, leaderboard, challenge mode, the web UI routes and
progress polling, and the mutation test below.

## 2. Validation built into every generated task

Every scene goes through these gates before any task is written; a failing scene is logged in `rejected.jsonl`
with the reason:

| Gate | What it checks |
|---|---|
| Answer first | The answer is computed from the scene data before anything is drawn |
| Margin check | Each question records its distance from the nearest decision boundary (gap between the top two bars, needle distance from the red line…) and must exceed a minimum, so exactly one answer is right |
| Pixel verifier | A per-family computer-vision check re-reads the answer-bearing content from the pixels and compares it with the scene data (table below) |
| Image check | Minimum image size and minimum text height in pixels, so the content stays legible |
| Determinism | The image is rebuilt from its seed and must be byte-identical (SHA-256) |
| Dataset checks | Answer balance and duplicates per question type (no answer may dominate), so guessing the majority answer doesn't score |
| Text-only probe | The same questions without the image; a question a model answers without seeing it is flagged as guessable |

| Family | What its verifier re-reads from the pixels |
|---|---|
| gauges | Needle angle scan → value, compared within ¼ of a minor tick; hidden needles must really be hidden |
| charts | Bar-top / line-marker scan → value through the axis scale, compared with the scene data |
| tables | Ink in every visible cell, no text crossing a column boundary, redaction bars fully opaque |
| shelves | Each slot classified by colour (product or empty), compared with the planogram; sign fully covers its slots |
| gridmaps | Each cell classified (floor/rack/robot/dock); shortest paths recomputed from the pixel-read grid |
| diagrams | Every pair of nodes traced: lines exist exactly where the links are, no phantom lines, arrowheads at the target |
| receipts | Ink on every printed line, PAID-stamp red present exactly when paid, coffee stain fully covers the total |

## 3. Generation metrics

A larger run, `blindspot generate` with all 7 families, **210 scenes, seed 42**:

| Metric | Value |
|---|---|
| Tasks produced | **1,109** (gauges 152, charts 169, tables 180, shelves 171, gridmaps 135, diagrams 122, receipts 180) |
| Honesty tasks (correct answer `unknown`) | 70 (6.3%) |
| Scenes rejected by the verifiers | 0 |
| Wall time | 57 s on a laptop CPU (≈ 0.27 s per scene, including drawing every image twice for the determinism check) |
| Answer-balance checks | all passed |

The sample run in `samples/demo-run/` (21 scenes, 224 tasks) also had 0 rejections. Zero rejections means the
scene samplers already avoid unsafe layouts (for example links overlapping other links or nodes) and too-small margins.
That alone doesn't prove the verifiers work, which is why we mutation-test them.

## 4. Mutation testing: do the verifiers catch a broken renderer?

`blindspot mutate` ([`blindspot/mutation.py`](../blindspot/mutation.py)) simulates renderer bugs. It draws the
picture from a deliberately altered copy of the scene (needle moved, bar raised, link dropped, PAID stamp added…)
while the ground truth stays the original, then runs the family's verifier. A mutant is **killed** when a check
fails, meaning generation would have rejected the broken picture instead of shipping a wrong reference answer.

30 scenes per family (`blindspot mutate -n 30`, log: [`evidence/mutation-log.txt`](evidence/mutation-log.txt),
data: [`evidence/mutation-results.json`](evidence/mutation-results.json)):

| Family | Mutant (simulated renderer bug) | Applied | Killed | Kill rate |
|---|---|---|---|---|
| charts | one value off by 3 grid steps | 30 | 30 | 100% |
| charts | two values swapped | 30 | 30 | 100% |
| diagrams | link missing | 30 | 30 | 100% |
| diagrams | extra link drawn | 30 | 30 | 100% |
| diagrams | arrow drawn backwards | 18 | 18 | 100% |
| gauges | needle moved by 15% of the scale | 29 | 29 | 100% |
| gauges | hidden needle drawn visible | 7 | 7 | 100% |
| gridmaps | floor/rack cell flipped | 30 | 30 | 100% |
| gridmaps | robot drawn in the wrong cell | 30 | 30 | 100% |
| receipts | PAID stamp flipped | 30 | 30 | 100% |
| receipts | coffee stain not drawn | 8 | 8 | 100% |
| shelves | wrong product in a slot | 30 | 30 | 100% |
| shelves | promo sign not drawn | 4 | 4 | 100% |
| tables | a table cell left empty | 30 | 30 | 100% |
| tables | redacted cell left readable | 3 | 3 | 100% |
| **all, except the documented gaps below** | | **339** | **339** | **100%** |
| tables | a price printed wrong (known gap) | 30 | 0 | 0% |
| receipts | a line amount printed wrong (known gap) | 30 | 0 | 0% |

(Mutants apply only where they make sense: "hidden needle drawn visible" needs a scene with a hidden needle.)

**Known gap, stated openly:** the table and receipt verifiers check layout, ink, stamps, stains and redactions,
but don't OCR the digits, so a renderer that printed a wrong number in a cell would pass. The risk is low because
the text is drawn directly from the scene value with `fmt_num` (no computation in between), and the answers
are computed from the same scene values. An OCR-based verifier is the next step.

`tests/test_mutation.py` runs this on every test run and fails if any non-gap mutant survives.

## 5. Failure cases found, and fixes made

### Found by mutation testing

* **Chart verifier trusted the renderer.** The first mutation run killed only 2/10 "value off by 3 grid steps"
  mutants and 0/10 "values swapped" mutants. The chart verifier compared the measured bar heights with the
  renderer's *own record* of the values (`render.meta`) instead of the ground truth, so a renderer that drew the
  wrong value and recorded it would pass. **Fix:** compare with `scene["values"]`, and fail if the number of
  bars differs. After the fix: 60/60 killed.
* **An "equivalent" mutant.** One "extra link" mutant survived: the added link ran exactly through a third node
  that was already linked to both ends, so the picture really is identical. The generator rejects such layouts
  (a link may not pass through another node), so the mutant was restricted to links the generator could draw.

### Found while building and evaluating (all fixed)

| Problem | Effect | Fix |
|---|---|---|
| Receipt verifier counted the brown coffee stain as stamp red | Stained, unpaid receipts were rejected | Tighter red predicate: R > 140, R−G > 90, R−B > 80 |
| PAID stamp could overlap the header; "faded" print streaks could erase text | Some answers not readable from the picture | Margin stamp placed below the footer; fade streaks no longer cover text; verifier checks ink on every line |
| `eval --limit N` took the first N tasks | A "sample" contained only the first family | Family-balanced, deterministic sampling |
| Robustness metric counted a missing answer as a changed answer | Reported "68% changed", inflated | Split into *answer changed* (only where every wording answered, compared by meaning: 3 = 3.0, yes = true) and *format lost* |
| Breaking-point charts dropped levels with few samples and changed colours between charts | Misleading curves | Every level kept, one stable colour per model, series with fewer than 2 well-sampled levels hidden |
| Abstention finding reported from 1–2 hidden-answer questions | Over-claimed | Requires at least 5 hidden-answer questions |
| Gemini model id returned 404; free-tier quota ran out mid-run | Every remaining task logged as an error | Retries with the server's suggested wait; a used-up daily quota stops the run with a clear message, results so far are kept |
| Ollama replies cut off at the token limit | Unparseable answers | Up to 4096 reply tokens; a truncated reply is recorded as an error, not scored as wrong |

### Manual fixes to outputs

None. No generated task, answer or result file was edited by hand; every committed output is reproducible
from its seed with the commands in [`samples/README.md`](../samples/README.md).
