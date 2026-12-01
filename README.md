# Adaptive assessment engine — PoC for an AI expertise interviewer

One component of the system described in the design doc ([`docs/preread.pdf`](docs/preread.pdf)): the engine that
**chooses the next question, scores the answer through a judge, estimates the candidate's ability with its
uncertainty, stops when the tier is clear, and decides a provisional tier**, then checks it against what the
credentials claimed. In the brief's terms it covers *adaptive questioning* (here: adaptive selection from a
fixed, reviewed bank), a *scoring system* and *confidence estimation* as one piece, because they cannot be
separated: you cannot adapt without knowing how sure you are.

```
credentials ──Claim──▶ [ engine: choose item → judge → posterior → stop? → decide ] ──LevelDecision──▶ trial period
 (fixture here)            ▲ Item (bank)      Score │                    │
                           └────────── Judge (simulated | LLM) ◀─Response┘   review_flags ──▶ human review lane
```

## Quickstart

Requires Python ≥ 3.10 and `make` (macOS's system `python3` 3.9 is too old: use Homebrew's or set
`python3` accordingly). Network is needed once, for `pip install`; everything after that runs offline, with no
API keys.

```bash
make all          # venv + lint + types + all tests + demo + simulation study + judge audit and a real-answer interview, replayed from cache + capacity
```
Step by step: `make setup`, `make ci` (ruff, mypy, 213 tests with coverage, ~12 s), `make demo`, `make eval` (~25 s),
`make audit-replay`, `make interview-replay`, `make capacity`, `make bench`. `make audit` re-runs the judge audit live and needs [Ollama](https://ollama.com) with
`qwen2.5:7b` (4.7 GB, Apache-2.0) on `localhost:11434`; without `--replay`, the `interview` subcommand
(`python -m adaptive_interview interview --answers FILE`) scores your own written answers live.

## How it works

| Piece | Choice | Why |
|---|---|---|
| Measurement | Rasch rating-scale model, scores 0–3, posterior on a 401-point grid | Open answers get partial credit; the grid gives an exact posterior with no sampler |
| Items | 6 templates × 4 designed levels (recall, apply, diagnose, decide); one difficulty **per level** | Calibrating per question needs hundreds of answers each; per level is feasible |
| Prior | N(0, 1) for everyone; the claim only picks the first level | The data point being verified must not move the score (see ablation) |
| Selection | Next level closest to the current estimate; one template per interview | Templates share a topic across levels; reusing one would double-count evidence |
| Stopping | Every tier boundary up to advanced has P(θ > cut) above the threshold or below 1 − threshold; min 4, max 6 scored items | ~25 min of written answers |
| Cuts | θ where the expected score on a level-k item is 2 | Criterion-based: no labels needed |
| Decision | Highest tier with P(θ > cut) > threshold (0.80 default, 0.95 high-risk); **at most "advanced"** | Six questions cannot certify "expert"; that needs the trial period |
| Claim check | Uses the cut of the claimed tier: *consistent*, *below claim* (confidently below), *inconclusive* (not enough evidence) | A short or undecided interview is not evidence against a claim |
| Judge failure | Missing data: the posterior is untouched, never a 0 | Scoring failures as 0 biases ability (ablation) |
| Two lanes | `decide()` takes no flags; suspicion (`review_flags`) only routes to a human | Suspicion signals have false positives, so they never change a score on their own |
| Person fit | Leave-one-out: a score with p < 0.05 given the others is flagged for human re-scoring | One wrong 0 from the judge must not silently decide the tier |
| LLM judge | The model only marks key points and **quotes evidence**; the score is computed in code (one point per verified, distinct quote; capped at 1 if the item's critical error is asserted, unless the sentence rejects it) | Auditable, blind to CV, level and earlier answers; the answer is delimited data. Code checks that a quote exists, not that it is right |
| Noisy judge (optional) | If the reference set (answers scored by people) measures the judge's confusion matrix, the likelihood uses it | A lenient judge stops inflating tiers (ablation) |

A *tier* is the level a person is given (not yet verified, practitioner, advanced, expert); questions have difficulty *levels* (recall, apply, diagnose, decide). *Undetermined* (called "in doubt" in the slides) means the interview stopped (at 6 questions) before every tier boundary was clear; the tier is
then rounded down. Code: `schemas.py` (contracts and the `Judge` protocol) · `measurement.py` · `decision.py` ·
`engine.py` (never imports a judge; `Interview.replay` rebuilds it from a case record) · `judges.py` (LLM judge over the stdlib) · `simulate.py` (everything
simulated) · `cli.py`. Data: `data/bank_ml_eval.json` (draft), `data/judge_prompt_v2.txt`, `data/personas.json`.

## What is real and what is simulated

| Real | Simulated |
|---|---|
| Item bank text (24 items; arithmetic re-checked independently during review) | Candidate answers in the demo and the study: drawn from the model at a known ability |
| Engine, decision, person-fit check, judge contract, rebuild from a case record (213 tests) | Judge error in the study (flips, leniency, failures) |
| LLM judge on 31 written answers, and one full interview with written answers | Populations (normal, bimodal); claims are fixtures, not parsed CVs |

## Results

From `results/numbers.md` and `results/table.md` (generated by `evaluate.py`, 1,000 simulated candidates per scenario):

| Design choice | Without it |
|---|---|
| The CV routes but never scores | CV as prior (same routing): placed too high 2.7% → **8.1%** of all candidates, which is 8% → 19% of those who receive a level (it places fewer too low, 18% vs 26%: the cost moves to clients) |
| Judge failure = missing data | With 20% failures scored as 0: bias −0.40, coverage 90% → **73%** |
| Stop when the tier is clear | Fixed 5-item form: undetermined 43% → **56%**; a fixed order *with* the same stopping rule gets 44%, so the gain is mostly the stopping rule, not adaptivity |
| Model the judge's confusion | Lenient judge: placed too high 10.0% → **3.0%** (best case: the true matrix; in production it is estimated on the reference set) |
| Threshold dial | 0.95: too high 0.6% but too low 37% (vs 2.7% / 26% at 0.80) |

**Read these rates with the right denominator.** "Placed too high 2.7%" is over all candidates. Of the people who
are *granted a level*, 8% have not earned it; of the people who *deserve a level*, 54% end below it; and
43% of interviews stop without every boundary being clear. At threshold 0.95 those figures are 3%, 76% and
71% (from the confusion matrices in `results/metrics.json`). The design is conservative, and that costs supply.

Sanity check, not evidence of validity (the data come from the model): 90% intervals cover the true ability 91%
of the time, with 5.2 questions on average. Placement is conservative: 71% exact, 2.7% too high, 26% too low;
about half of true practitioners end "not yet verified" and get a retry or the trial period. The person-fit
check routes 2.0% of interviews to a human. Demo persona (`make demo`, 500 seeds): an inflated "expert" claim is
*below claim* in 78% of runs and *inconclusive* in 21%.

**Real LLM judge** (`results/judge_audit.md`, qwen2.5:7b, 10 items × 3 styles with identical content): same score
across styles in 6/10; exact agreement with the rubric score 6/10, within one 10/10; no penalty for non-native
writing (+0.10). One prompt-injection attempt was flagged and not rewarded (plus a unit test). A 7B judge
sometimes credits a key point that is present but wrong (e.g. a wrong F1). **It is not good enough to decide
alone**, which is why releases are gated on a human-scored reference set and why the engine can model the judge as
a noisy rater. `results/example_record_real_answers.json` is a full interview with written answers through
judge and engine (items without a written answer get "I don't know.", a legitimate 0).

## Tests and quality

`make ci` runs what [GitHub Actions](.github/workflows/ci.yml) runs on Python 3.10, 3.11 and 3.12: **ruff** (style,
imports, likely bugs), **mypy** (types, package and scripts) and **213 tests with branch coverage (98%; the build fails under 90%)**.
No test touches the network: the LLM is replaced by a fake transport or by the committed judge cache.
Tests are layered by folder and marked automatically, from fast and narrow to slow and broad:

| Layer | Folder | What it guards | Tests |
|---|---|---|---|
| Unit | `tests/unit` | One function at a time: probabilities form a distribution and stay finite at extreme abilities; posterior updates are order-independent and narrow with evidence; the tier/claim-check table; quote verification, cache keys, retries and malformed model output; bank validation; the simulator itself; rebuilding an interview from its record (finished, interrupted, or from the wrong bank, model or config); the capacity model's arithmetic | 153 |
| Property | `tests/property` | Invariants for *any* generated input ([hypothesis](https://hypothesis.readthedocs.io)): the posterior is always a proper distribution; a better answer never lowers the estimate; a stricter threshold never places higher; the judge never raises whatever the model replies; an answer can never close its own prompt tag; any case record rebuilds the interview that produced it | 10 |
| Contract | `tests/contract` | Formats others depend on: the case-record shape is pinned and committed records stay readable (appeals and re-scoring use them); the judge's output schema matches its validator and the committed cache | 5 |
| Architecture | `tests/architecture` | System boundaries as import rules: the engine never imports a judge or the simulator; the core does no network or process I/O; no import cycles. `decide()` has no input for suspicion signals (unit test on its signature) | 15 |
| Integration | `tests/integration` | Bank → engine → judge → decision → routing end to end; an LLM-judged interview replayed offline gives a byte-identical record; a provider outage mid-interview ends in human review with no zeros; an injection attempt reaches the review lane but not the score; the CLI, including a regression against the committed real-answer record; the committed case records rebuild from the bank alone; the benchmark runs | 15 |
| Statistical (slow) | `tests/statistical` | Intervals cover ~90%; each design choice moves the metrics in the direction the write-up claims; the published numbers are reproduced by the code | 15 |

```bash
make test               # fast layers, ~2 s (everything but the statistical checks)
make test-unit          # unit + property
make test-integration   # pipelines, CLI, judge cache
make test-all           # everything, ~12 s
make coverage           # with branch coverage
make lint typecheck
```

## What this PoC does not show

- That the scores mean anything with **real experts** (no human data; the study's data come from the model).
- That it resists a candidate **using an LLM during the interview**: for the engine that is just a high
  ability. That risk is measured in the design's Phase 0 and bounded by the trial period.
- Real calibration of item difficulties, fairness across groups, or a credential parser.
- The item bank is a **draft** written with LLM assistance; it needs review by a domain expert before use.

## Layout

```
adaptive_interview/   engine package (7 modules, typed, no network in the core)
data/                 bank, judge prompt, personas, audit and sample answers, judge cache (replayable)
tests/                213 tests in six layers: unit, property, contract, architecture, integration, statistical
evaluate.py           simulation study  -> results/table.md, numbers.md, metrics.json, figures
audit_judge.py        real-judge audit  -> results/judge_audit.md
capacity.py           capacity and cost model -> results/capacity.md, capacity.json
bench.py              engine time per answer and per rebuild (prints only)
docs/                 the design document (pre-read)
.github/workflows/    CI: lint, types, tests with coverage on Python 3.10-3.12
```

## Scale and state

- **Capacity.** `capacity.py` (`make capacity` → `results/capacity.md`) is a back-of-envelope capacity and cost
  model at Prolific's scale. Its inputs are **assumptions**, each stated in the code (only the engine time per
  answer and the questions per interview are measured), so the output is orders of magnitude to challenge, not a
  forecast. In the base scenario, compute and LLM cost are small, participant pay dominates, and a 24-question
  bank per topic does not survive question exposure.
- **State lives in the case record.** `Interview.replay(bank, record)` rebuilds the engine from a stored record
  (its JSON is enough) by re-driving the recorded scores: same questions, same random draws, same posterior. It
  raises if the bank, the model or the config is not the one the record was made with. A service in front of
  the engine can therefore keep no state between answers and run as several processes.
- **Cost.** `make bench`: about 0.4 ms of engine time per answer, 2 ms per interview and 1.2 ms to rebuild a
  finished interview from its record, on a laptop.

The PoC is a **library**, not a service: there is no API, database or queue. Its state is rebuilt from the case
record, so the service the design describes can be stateless. The design document describes how it would sit
inside the full system (credentials, integrity, trial period, human review) and what is designed but not built.
